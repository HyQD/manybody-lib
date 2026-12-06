"""Benchmark RCCD and optimized RCCSD residual pairs on the local CPU."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import importlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import opt_einsum
from threadpoolctl import threadpool_info

from manybody_lib.coupled_cluster.closed_shell import _contractions, ccd, ccsd


SEED = 20261205


def _inputs(nocc, nvir, real_integrals):
    rng = np.random.default_rng(SEED)
    norb = nocc + nvir

    def sample(shape, scale, dtype=np.complex128):
        array = np.empty(shape, dtype=dtype)
        values = array.view(np.float64).ravel()
        rng.standard_normal(out=values)
        values *= scale
        return array

    f = sample((norb, norb), 0.05)
    f = 0.5 * (f + f.conj().T)
    dtype = np.float64 if real_integrals else np.complex128
    u = sample((norb,) * 4, 0.05, dtype)
    # Enforce simultaneous electron exchange using only two-index scratch.
    for p in range(norb):
        u[p, p] = 0.5 * (u[p, p] + u[p, p].T)
        for q in range(p):
            block = 0.5 * (u[p, q] + u[q, p].T)
            u[p, q] = block
            u[q, p] = block.T
    f_stage = f
    if real_integrals:
        # Two stages use different complex Fock matrices and the same u.
        field = sample(f.shape, 0.01)
        f_stage = f + 0.5 * (field + field.conj().T)
    t1, l1 = (sample((nvir, nocc), 0.02) for _ in range(2))
    t2, l2 = (sample((nvir, nvir, nocc, nocc), 0.02) for _ in range(2))
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    l2 = 0.5 * (l2 + l2.transpose(1, 0, 3, 2))
    return (f, f_stage), u, (t1, t2), (l1, l2)


def _calls(f, u, t, l):
    return {
        "rccd": (
            partial(ccd.compute_rhs_t, f, u, t[1]),
            partial(ccd.compute_rhs_l, f, u, t[1], l[1]),
        ),
        "rccsd": (
            partial(ccsd.compute_rhs_t, f, u, *t),
            partial(ccsd.compute_rhs_l, f, u, *t, *l),
        ),
    }


def _memory():
    return {
        key: int(value.split()[0])
        for line in Path("/proc/self/status").read_text().splitlines()
        for key, _, value in (line.partition(":"),)
        if key in {"VmRSS", "VmHWM"}
    }


def _start_peak_measurement():
    clear_refs = Path("/proc/self/clear_refs")
    clear_refs.write_text("5\n")
    return _memory()["VmRSS"]


def _as_blocks(residual):
    return residual if isinstance(residual, tuple) else (residual,)


def _check_blocks(residual, nocc, nvir):
    blocks = _as_blocks(residual)
    for block in blocks:
        if block.dtype != np.complex128 or not np.isfinite(block).all():
            raise ValueError("Expected finite complex128 residuals")
    doubles = blocks[-1]
    if doubles.shape != (nvir, nvir, nocc, nocc):
        raise ValueError(f"Unexpected doubles shape {doubles.shape}")
    if len(blocks) == 2 and blocks[0].shape != (nvir, nocc):
        raise ValueError(f"Unexpected singles shape {blocks[0].shape}")
    exchanged = doubles.transpose(1, 0, 3, 2)
    np.testing.assert_allclose(doubles, exchanged, atol=2e-12, rtol=2e-12)
    return float(np.max(np.abs(doubles - exchanged)))


class _Profile:
    """Attribute contraction time while preserving the installed NumPy lowering."""

    def __init__(self, u, nvir):
        virtual = slice(-nvir, None)
        self.four_virtual = u[virtual, virtual, virtual, virtual]
        self.times = defaultdict(float)
        self.dot_seconds = 0.0
        self.ladder_times = defaultdict(float)

    def run(self, call):
        contract_module = importlib.import_module("opt_einsum.contract")
        numpy_numeric = importlib.import_module(
            np.tensordot.__wrapped__.__globals__["__name__"]
        )
        contract = _contractions._contract
        tensordot = contract_module._tensordot
        dot = numpy_numeric.dot
        self.times.clear()
        self.ladder_times.clear()
        self.dot_seconds = 0.0

        def measure_dot(*args, **kwargs):
            start = perf_counter()
            value = dot(*args, **kwargs)
            self.dot_seconds += perf_counter() - start
            return value

        def measure_tensordot(*args, **kwargs):
            initial_dot = self.dot_seconds
            start = perf_counter()
            value = tensordot(*args, **kwargs)
            self.times["tensordot_s"] += perf_counter() - start
            self.times["tensordot_dot_s"] += self.dot_seconds - initial_dot
            return value

        def measure_contract(subscripts, operands):
            is_ladder = any(
                operand.shape == self.four_virtual.shape
                and np.shares_memory(operand, self.four_virtual)
                for operand in operands
            )
            other_before = self.times["tensordot_s"] - self.times["tensordot_dot_s"]
            start = perf_counter()
            value = contract(subscripts, operands)
            duration = perf_counter() - start
            prefix = "ladder" if is_ladder else "other"
            self.times[f"{prefix}_contract_s"] += duration
            other_after = self.times["tensordot_s"] - self.times["tensordot_dot_s"]
            self.times[f"{prefix}_tensordot_nondot_s"] += other_after - other_before
            if is_ladder:
                self.ladder_times[subscripts] += duration
            return value

        with (
            patch.object(_contractions, "_contract", measure_contract),
            patch.object(contract_module, "_tensordot", measure_tensordot),
            patch.object(numpy_numeric, "dot", measure_dot),
        ):
            start = perf_counter()
            result = call()
            whole = perf_counter() - start
        self.times["outer_s"] = (
            whole - self.times["ladder_contract_s"] - self.times["other_contract_s"]
        )
        return result, {
            **self.times,
            "wall_s": whole,
            "ladder_expressions_s": dict(self.ladder_times),
        }


def _array_description(a):
    return {"dtype": str(a.dtype), "shape": a.shape, "strides": a.strides}


def _emit(**fields):
    print(json.dumps(fields), flush=True)


def benchmark(args):
    mask = sorted(os.sched_getaffinity(0))
    setup_start = perf_counter()
    f, u, t, l = _inputs(args.nocc, args.nvir, args.real_integrals)
    calls = tuple(_calls(stage_f, u, t, l) for stage_f in f)
    setup_seconds = perf_counter() - setup_start
    cpu_root = Path("/sys/devices/system/cpu")
    input_names = ("f", "u", "t1", "t2", "l1", "l2")
    _emit(
        event="setup",
        mode="fixed_real_u" if args.real_integrals else "complex",
        nocc=args.nocc,
        nvir=args.nvir,
        cpus=mask,
        energy_preference=[
            (cpu_root / f"cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip()
            for cpu in mask
        ],
        openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        omp_num_threads=os.getenv("OMP_NUM_THREADS"),
        blas_pools=threadpool_info(),
        python=platform.python_version(),
        numpy=np.__version__,
        opt_einsum=opt_einsum.__version__,
        seed=SEED,
        input_setup_s=setup_seconds,
        inputs={
            name: _array_description(array)
            for name, array in zip(input_names, (f[0], u, *t, *l), strict=True)
        },
    )
    for method, sides in calls[0].items():
        start = perf_counter()
        pair_errors = [
            _check_blocks(call(), args.nocc, args.nvir) for call in sides
        ]
        _emit(
            event="warmup", method=method, elapsed_s=perf_counter() - start,
            pair_errors=pair_errors,
        )

    for repeat in range(args.repeats):
        stage = repeat % len(calls) if args.real_integrals else 0
        methods = tuple(calls[stage].items())
        if (repeat + len(mask)) % 2:
            methods = methods[::-1]
        for method, sides in methods:
            resident_kib = _start_peak_measurement()
            samples = {}
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for side in order:
                cpu_start = process_time()
                start = perf_counter()
                result = sides[side]()
                elapsed = perf_counter() - start
                samples["right" if side == 0 else "left"] = {
                    "wall_s": elapsed,
                    "cpu_s": process_time() - cpu_start,
                }
                del result
            _emit(
                event="sample", method=method, repeat=repeat + 1, stage=stage,
                pair_s=sum(sample["wall_s"] for sample in samples.values()),
                resident_kib=resident_kib, peak_kib=_memory()["VmHWM"], sides=samples,
            )

    if args.profile:
        profiler = _Profile(u, args.nvir)
        for method, sides in calls[0].items():
            for side, call in zip(("right", "left"), sides, strict=True):
                result, profile = profiler.run(call)
                expected = call()
                worst = 0.0
                for actual, reference in zip(
                    _as_blocks(result), _as_blocks(expected), strict=True,
                ):
                    np.testing.assert_allclose(
                        actual, reference, atol=2e-12, rtol=2e-12,
                    )
                    worst = max(worst, float(np.max(np.abs(actual - reference))))
                del result, expected
                _emit(
                    event="profile", method=method, side=side,
                    max_difference=worst, **profile,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--real-integrals", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1:
        parser.error("orbital dimensions and repeat count must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
