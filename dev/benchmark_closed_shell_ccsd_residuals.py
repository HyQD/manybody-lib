"""Compare closed-shell CCSD residuals, optionally including legacy RCCSD."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from manybody_lib.coupled_cluster.closed_shell import ccsd
from manybody_lib.coupled_cluster.closed_shell.ccsd import rhs_l_ref, rhs_t_ref

from .benchmark_closed_shell_cc import _SEED, _inputs


_CALLS = ("rhs_t_reference", "rhs_t_optimized", "rhs_l_reference", "rhs_l_optimized")


def _calls(inputs):
    f, u, t, l = inputs
    return dict(zip(_CALLS, (
        partial(rhs_t_ref.compute_rhs_t, f, u, *t),
        partial(ccsd.compute_rhs_t, f, u, *t),
        partial(rhs_l_ref.compute_rhs_l, f, u, *t, *l),
        partial(ccsd.compute_rhs_l, f, u, *t, *l),
    ), strict=True))


def _legacy_calls(inputs, root):
    root = root.resolve()
    sources = root / "coupled_cluster" / "rccsd"
    expected = tuple(sources / name for name in ("rhs_t.py", "rhs_l.py"))
    if not all(path.is_file() for path in expected):
        raise FileNotFoundError(f"Cannot find legacy RCCSD sources under {sources}")
    sys.path.insert(0, str(root))
    try:
        from coupled_cluster.rccsd import rhs_l, rhs_t
    finally:
        sys.path.pop(0)
    imported = tuple(Path(module.__file__).resolve() for module in (rhs_t, rhs_l))
    if imported != tuple(path.resolve() for path in expected):
        raise ImportError(f"Legacy RCCSD imported from {imported}, expected {expected}")

    f, u, t, l = inputs
    nocc = t[0].shape[1]
    o, v = slice(0, nocc), slice(nocc, None)
    # Legacy Lambda arrays store occupied indices first. Use transpose views,
    # keeping the HJO coefficients themselves unchanged.
    left = l[0].T, l[1].transpose(2, 3, 0, 1)

    def right_residual():
        return (
            rhs_t.compute_t_1_amplitudes(f, u, *t, o, v, np),
            rhs_t.compute_t_2_amplitudes(f, u, *t, o, v, np),
        )

    def left_residual():
        r1 = rhs_l.compute_l_1_amplitudes(f, u, *t, *left, o, v, np)
        r2 = rhs_l.compute_l_2_amplitudes(f, u, *t, *left, o, v, np)
        return r1.T, r2.transpose(2, 3, 0, 1)

    return {"rhs_t_legacy": right_residual, "rhs_l_legacy": left_residual}, tuple(
        str(path) for path in imported
    )


def _check(calls):
    versions = {"optimized": "max_absolute_error"}
    if "rhs_t_legacy" in calls:
        versions["legacy"] = "legacy_max_absolute_error"
    errors = {key: {} for key in versions.values()}
    for side in ("rhs_t", "rhs_l"):
        expanded = calls[f"{side}_reference"]()
        for version, key in versions.items():
            result = calls[f"{side}_{version}"]()
            errors[key][side] = {}
            for rank, actual, expected in zip(
                ("singles", "doubles"), result, expanded, strict=True
            ):
                np.testing.assert_allclose(
                    actual, expected, atol=1e-12, rtol=1e-12, err_msg=f"{version} {side} {rank}"
                )
                errors[key][side][rank] = float(np.max(np.abs(actual - expected)))
    return errors


def _timings(calls, warmups, repeats):
    errors = _check(calls)
    for _ in range(warmups):
        for call in calls.values():
            call()
    seconds = {name: [] for name in calls}
    order = tuple(calls)
    for repeat in range(repeats):
        # Both implementations see the same data and rotate through the run order.
        start = repeat % len(order)
        for name in order[start:] + order[:start]:
            now = perf_counter()
            result = calls[name]()
            seconds[name].append(perf_counter() - now)
            del result
    return {
        "median_seconds": {name: median(values) for name, values in seconds.items()},
        "seconds": seconds,
        **errors,
    }


def _status_memory_kib():
    return {
        key: int(value.split()[0])
        for key, _, value in (
            line.partition(":") for line in Path("/proc/self/status").read_text().splitlines()
        )
        if key in ("VmRSS", "VmHWM")
    }


def _memory(call, warmups):
    for _ in range(warmups):
        call()
    # Reset the high-water mark after inputs and warm-up have populated RSS.
    Path("/proc/self/clear_refs").write_text("5\n")
    baseline = _status_memory_kib()["VmRSS"]
    result = call()
    peak = _status_memory_kib()["VmHWM"]
    del result
    return {
        "baseline_kib": baseline,
        "peak_kib": peak,
        "extra_kib": max(0, peak - baseline),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--memory", choices=_CALLS, help="measure one call's peak RSS on Linux")
    parser.add_argument(
        "--legacy-root", type=Path, help="include RCCSD from this coupled-cluster checkout"
    )
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1 or args.warmups < 0:
        parser.error("orbital dimensions and repeats must be positive; warmups cannot be negative")

    inputs = _inputs(args.nocc, args.nvir)
    calls = _calls(inputs)
    report = {
        "nocc": args.nocc,
        "nvir": args.nvir,
        "dtype": str(inputs[0].dtype),
        "seed": _SEED,
        "warmups": args.warmups,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    if args.legacy_root is not None:
        legacy_calls, sources = _legacy_calls(inputs, args.legacy_root)
        calls.update(legacy_calls)
        report["legacy_sources"] = sources
    if args.memory is None:
        report.update(repeats=args.repeats, **_timings(calls, args.warmups, args.repeats))
    else:
        report.update(call=args.memory, **_memory(calls[args.memory], args.warmups))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
