"""Benchmark one cached u_ovvv layout for complete RCCD and RCCSD stages."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_residual_baseline import (
    SEED, _memory, _start_peak_measurement,
)
from dev.benchmark_closed_shell_cc_stages import (
    METHODS, Stage, _evaluate, _stages, _verify_pair,
)
from manybody_lib.coupled_cluster.closed_shell import PreparedResidualIntegrals


def _emit(**record):
    print(json.dumps(record), flush=True)


def _water(basis, threads):
    from pyscf import ao2mo, gto, lib, scf

    from dev.benchmark_closed_shell_cc_df_ladder import WATER_BOHR

    lib.num_threads(threads)
    molecule = gto.M(atom=WATER_BOHR, basis=basis, unit="Bohr", verbose=0)
    rhf = scf.RHF(molecule).set(conv_tol=1e-12).run()
    if not rhf.converged:
        raise RuntimeError("Conventional water RHF failed to converge")
    norb = molecule.nao
    nocc = molecule.nelectron // 2
    nvir = norb - nocc
    with molecule.with_integral_screen(1e-16):
        atomic_integrals = molecule.intor("int2e", aosym="s8")
    chemist_integrals = ao2mo.restore(
        1, ao2mo.incore.full(atomic_integrals, rhf.mo_coeff), norb,
    )
    u = np.ascontiguousarray(
        chemist_integrals.transpose(0, 2, 1, 3), dtype=np.complex128,
    )
    del atomic_integrals, chemist_integrals
    # The pair-sector preparation requires bitwise exchange symmetry.
    exchange_error = 0.0
    for p in range(norb):
        for q in range(p + 1):
            block, exchanged = u[p, q], u[q, p].T
            exchange_error = max(exchange_error, float(np.max(np.abs(block - exchanged))))
            average = 0.5 * (block + exchanged)
            u[p, q], u[q, p] = average, average.T
    if exchange_error > 1e-10:
        raise ValueError(
            f"Water integrals violate simultaneous electron exchange by {exchange_error:g}"
        )
    # Apply an exact complex phase to one occupied and one virtual orbital.
    _phase_orbital(u, 0, 1j)
    _phase_orbital(u, nocc, 1j)
    fock = np.diag(rhf.mo_energy).astype(np.complex128)

    rng = np.random.default_rng(SEED)

    def sample(shape):
        return 0.02 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    def amplitudes():
        singles = sample((nvir, nocc))
        doubles = sample((nvir, nvir, nocc, nocc))
        return singles, 0.5 * (doubles + doubles.transpose(1, 0, 3, 2))

    t, l = amplitudes(), amplitudes()
    stages = (
        Stage(fock, t, l),
        Stage(
            fock, tuple((0.87 + 0.11j) * block for block in t),
            tuple((1.03 - 0.09j) * block for block in l),
        ),
    )
    return stages, u, nocc, nvir


def _phase_orbital(u, orbital, phase):
    for axis in range(4):
        np.moveaxis(u, axis, 0)[orbital] *= phase.conjugate() if axis < 2 else phase


def _benchmark_mode(method, stages, u, nocc, repeats, ladder, moving):
    variants = ("stock", "cached")
    samples = {variant: [] for variant in variants}
    fixed = {}
    mode = "rebuilt" if moving else "fixed"

    def prepare(variant):
        return PreparedResidualIntegrals(u, nocc, ladder=ladder, pack_ovvv=variant == "cached")

    if not moving:
        for variant in variants:
            start = perf_counter()
            fixed[variant] = prepare(variant)
            _emit(
                event="prepare", method=method, variant=variant,
                seconds=perf_counter() - start, packed_bytes=fixed[variant].nbytes,
            )
        stock, cached = (
            _evaluate(METHODS[method], "joint", stages[0], fixed[variant])
            for variant in variants
        )
        _verify_pair(cached, stock)
        del stock, cached

    previous_stage = 0
    for repetition in range(repeats):
        index = repetition % len(stages)
        if moving and index != previous_stage:
            # A change in the input integral tensor, outside the timer.
            # Include rebuilding the snapshot in every timed moving stage.
            _phase_orbital(u, nocc + 1, 1j if index else -1j)
            previous_stage = index
        order = variants if (repetition // len(stages)) % len(variants) == 0 else variants[::-1]
        results = {}
        for variant in order:
            _start_peak_measurement()
            start = perf_counter()
            snapshot = prepare(variant) if moving else fixed[variant]
            prepared = perf_counter()
            result = _evaluate(METHODS[method], "joint", stages[index], snapshot)
            complete = perf_counter()
            results[variant] = result
            sample = dict(
                prepare_s=prepared - start if moving else 0.0,
                evaluation_s=complete - prepared,
                total_s=complete - start,
            )
            _emit(
                event="sample", method=method, mode=mode, variant=variant,
                repeat=repetition + 1, packed_bytes=snapshot.nbytes,
                peak_kib=_memory()["VmHWM"] if moving else None, **sample,
            )
            samples[variant].append(sample)
            del snapshot, result
        error = _verify_pair(results["cached"], results["stock"])
        _emit(event="validation", method=method, mode=mode, stage=index, max_error=error)
        del results
    if moving and previous_stage:
        _phase_orbital(u, nocc + 1, -1j)
    for variant, group in samples.items():
        _emit(
            event="summary", method=method, mode=mode, variant=variant,
            **{key: median(row[key] for row in group) for key in group[0]},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", help="use conventional water integrals in this basis")
    parser.add_argument("--nocc", type=int, default=16)
    parser.add_argument("--nvir", type=int, default=87)
    parser.add_argument("--method", choices=("both", *METHODS), default="both")
    parser.add_argument("--ladder", choices=("gemm", "pairs"), default="pairs")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trace-packing", action="store_true")
    args = parser.parse_args()
    if min(args.nocc, args.repeats) < 1 or args.nvir < 2:
        parser.error("use at least one occupied and two virtual orbitals and one repeat")
    cpus = sorted(os.sched_getaffinity(0))
    if args.basis is None:
        nocc, nvir = args.nocc, args.nvir
        stages, u = _stages(nocc, nvir, False, "rccsd")
    else:
        stages, u, nocc, nvir = _water(args.basis, len(cpus))
    _emit(
        event="setup", basis=args.basis, nocc=nocc, nvir=nvir, ladder=args.ladder,
        dtype=str(u.dtype), cpus=cpus, blas=threadpool_info(),
        energy_preference=[
            Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip() for cpu in cpus
        ],
    )
    methods = METHODS if args.method == "both" else (args.method,)
    for method in methods:
        active = stages
        if method == "rccd":
            active = tuple(Stage(stage.fock, stage.right[1:], stage.left[1:]) for stage in stages)
        if args.trace_packing:
            from dev.benchmark_closed_shell_cc_accumulation import _trace_packing

            for cached in (False, True):
                snapshot = PreparedResidualIntegrals(
                    u, nocc, ladder=args.ladder, pack_ovvv=cached,
                )
                _emit(event="trace_variant", method=method, cached=cached)
                _trace_packing(METHODS[method], active[0], snapshot)
                del snapshot
        else:
            for moving in (False, True):
                _benchmark_mode(method, active, u, nocc, args.repeats, args.ladder, moving)


if __name__ == "__main__":
    main()
