"""Test a compiled pair-sector packing loop for changing orbital integrals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import get_num_threads, njit, prange
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_residual_baseline import (
    SEED, _as_blocks, _inputs, _memory, _start_peak_measurement,
)
from manybody_lib.coupled_cluster.closed_shell import (
    PreparedResidualIntegrals, _particle_ladder, ccd, ccsd,
)


@njit(parallel=True, nogil=True)
def _fill(u, row, column, antisymmetric, out):
    for ab in prange(row.size):
        a, b = row[ab], column[ab]
        for cd in range(row.size):
            c, d = row[cd], column[cd]
            value = u[a, b, c, d]
            if c != d:
                if antisymmetric:
                    value -= u[a, b, d, c]
                else:
                    value += u[a, b, d, c]
            out[ab, cd] = value


def _compiled_operator(u, antisymmetric):
    first, second = np.tril_indices(u.shape[0], k=-1 if antisymmetric else 0)
    out = np.empty((first.size, first.size), dtype=u.dtype)
    _fill(u, first, second, antisymmetric, out)
    return out


def _prepare(u, nocc, variant):
    if variant == "dense":
        return u
    if variant == "gemm":
        return PreparedResidualIntegrals(u, nocc, ladder="gemm")
    if variant == "pairs":
        return PreparedResidualIntegrals(u, nocc, ladder="pairs")
    with patch.object(_particle_ladder, "_pair_operator", _compiled_operator):
        return PreparedResidualIntegrals(u, nocc, ladder="pairs")


def _pairs(f, u, t, l):
    return (
        ("rccd", ccd.compute_rhs_pair(f, u, t[1], l[1])),
        ("rccsd", ccsd.compute_rhs_pair(f, u, *t, *l)),
    )


def _compare(actual, expected):
    errors = []
    for (actual_method, sides), (expected_method, reference) in zip(
        actual, expected, strict=True,
    ):
        assert actual_method == expected_method
        for side, ref_side in zip(sides, reference, strict=True):
            for block, ref in zip(_as_blocks(side), _as_blocks(ref_side), strict=True):
                np.testing.assert_allclose(block, ref, atol=2e-12, rtol=2e-12)
                errors.append(float(np.max(np.abs(block - ref))))
    return max(errors)


def _config(args, repeats):
    cpu_root = Path("/sys/devices/system/cpu")
    cpus = sorted(os.sched_getaffinity(0))
    return {
        "event": "setup",
        "occupied": args.nocc,
        "virtual": args.nvir,
        "mode": "prepare_only" if args.prepare_only else "moving_residual",
        "seed": SEED,
        "repeats": repeats,
        "cpu_affinity": cpus,
        "energy_preference": [
            (cpu_root / f"cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip() for cpu in cpus
        ],
        "numba_threads": get_num_threads(),
        "blas_pools": threadpool_info(),
    }


def _emit(**row):
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1:
        parser.error("orbital counts and repeats must be positive")

    _emit(**_config(args, args.repeats))
    start = perf_counter()
    # The virtual block is strided even when the original u is contiguous.
    rng = np.random.default_rng(SEED)
    small = rng.normal(size=(4,) * 4) + 1j * rng.normal(size=(4,) * 4)
    small = small[:3, :3, :3, :3]
    for antisymmetric in (False, True):
        expected = _particle_ladder._pair_operator(small, antisymmetric)
        actual = _compiled_operator(small, antisymmetric)
        np.testing.assert_array_equal(actual, expected)
    _emit(event="jit_verified", elapsed_s=perf_counter() - start)

    (f, _), u, t, l = _inputs(args.nocc, args.nvir, False)
    index = (args.nocc,) * 4
    base_integral = u[index]
    changed_fock = f + 0.005 * np.eye(f.shape[0])
    stages = (
        (f, t, l),
        (changed_fock, tuple(0.9 * amp for amp in t), tuple(0.8 * amp for amp in l)),
    )

    variants = ("pairs", "compiled_pairs") if args.prepare_only else (
        "dense", "gemm", "pairs", "compiled_pairs",
    )
    for stage, state in enumerate(stages[:1] if args.prepare_only else stages):
        fock, right, left = state
        u[index] = base_integral + (0.2j if stage else 0)
        reference = (
            _prepare(u, args.nocc, "pairs") if args.prepare_only
            else _pairs(fock, u, right, left)
        )
        for variant in variants:
            if variant == "dense":
                continue
            trial = _prepare(u, args.nocc, variant)
            if args.prepare_only:
                # Compare one row at a time to avoid full-size comparison scratch.
                for name in ("_symmetric", "_antisymmetric"):
                    before = getattr(reference._ladder, name)
                    after = getattr(trial._ladder, name)
                    for row, check in zip(before, after, strict=True):
                        np.testing.assert_array_equal(row, check)
                error = 0.0
            else:
                error = _compare(_pairs(fock, trial, right, left), reference)
            _emit(event="validation", variant=variant, stage=stage, max_error=error)
            del trial
        if args.prepare_only:
            del before, after
        del reference

    for repeat in range(args.repeats):
        stage = repeat % 2
        fock, right, left = stages[stage]
        u[index] = base_integral + (0.2j if stage else 0)
        offset = repeat % len(variants)
        order = variants[offset:] + variants[:offset]
        if repeat // len(variants) % 2:
            order = order[::-1]
        for variant in order:
            resident = _start_peak_measurement()
            start = perf_counter()
            prepared = _prepare(u, args.nocc, variant)
            prep_s = perf_counter() - start
            times = {}
            if not args.prepare_only:
                start = perf_counter()
                ret = ccd.compute_rhs_pair(fock, prepared, right[1], left[1])
                times["rccd"] = perf_counter() - start
                del ret
                start = perf_counter()
                ret = ccsd.compute_rhs_pair(fock, prepared, *right, *left)
                times["rccsd"] = perf_counter() - start
                del ret
            _emit(
                event="sample", variant=variant, stage=stage, repeat=repeat + 1,
                prepare_s=prep_s, evaluation_s=times, resident_kib=resident,
                peak_kib=_memory()["VmHWM"],
            )
            del prepared


if __name__ == "__main__":
    main()
