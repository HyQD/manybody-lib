"""Time the original-integral closed-shell CC residuals and full densities."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import platform
from statistics import median
from time import perf_counter

import numpy as np
import opt_einsum

from manybody_lib.coupled_cluster.closed_shell import ccd, ccs, ccsd
from manybody_lib.coupled_cluster.closed_shell.ccsd import rhs_l_ref, rhs_t_ref


_METHODS = {"ccs": (ccs, (0,)), "ccd": (ccd, (1,)), "ccsd": (ccsd, (0, 1))}
_SEED = 20261204


def _inputs(nocc, nvir):
    rng = np.random.default_rng(_SEED)
    norb = nocc + nvir

    def sample(shape):
        data = rng.standard_normal(shape).astype(np.complex128)
        data.imag = rng.standard_normal(shape)
        return data

    def pair_symmetric(data):
        return 0.5 * (data + data.transpose(1, 0, 3, 2))

    f = sample((norb, norb))
    f = 0.5 * (f + f.conj().T)
    u = pair_symmetric(sample((norb,) * 4))
    u = 0.5 * (u + u.conj().transpose(2, 3, 0, 1))
    t1, l1 = (0.02 * sample((nvir, nocc)) for _ in range(2))
    t2, l2 = (
        0.02 * pair_symmetric(sample((nvir, nvir, nocc, nocc))) for _ in range(2)
    )
    return f, u, (t1, t2), (l1, l2)


def _benchmark(kernel, active, inputs, repeats, warmups, *, reference_ccsd):
    f, u, t, l = inputs
    amplitudes = tuple(t[index] for index in active)
    multipliers = tuple(l[index] for index in active)
    if reference_ccsd and kernel is ccsd:
        rhs_t, rhs_l = rhs_t_ref.compute_rhs_t, rhs_l_ref.compute_rhs_l
    else:
        rhs_t, rhs_l = kernel.compute_rhs_t, kernel.compute_rhs_l
    calls = (
        ("rhs_t", partial(rhs_t, f, u, *amplitudes)),
        ("rhs_l", partial(rhs_l, f, u, *amplitudes, *multipliers)),
        ("one_rdm", partial(kernel.compute_one_rdm, *amplitudes, *multipliers)),
        ("two_rdm", partial(kernel.compute_two_rdm, *amplitudes, *multipliers)),
    )
    for _ in range(warmups):
        for _, call in calls:
            call()

    seconds = {name: [] for name, _ in calls}
    for repeat in range(repeats):
        offset = repeat % len(calls)
        # Rotate the operation order to reduce systematic timing bias.
        for name, call in calls[offset:] + calls[:offset]:
            started = perf_counter()
            value = call()
            seconds[name].append(perf_counter() - started)
            del value
    return {
        "median_seconds": {name: median(times) for name, times in seconds.items()},
        "seconds": seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--method", choices=("all", *_METHODS), default="all")
    parser.add_argument(
        "--ccsd-residuals", choices=("optimized", "reference"), default="optimized"
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1 or args.warmups < 0:
        parser.error("orbital dimensions and repeats must be positive; warmups cannot be negative")

    inputs = _inputs(args.nocc, args.nvir)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    metadata = {
        "nocc": args.nocc,
        "nvir": args.nvir,
        "dtype": str(inputs[0].dtype),
        "seed": _SEED,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "ccsd_residuals": args.ccsd_residuals,
        "affinity": affinity,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opt_einsum": opt_einsum.__version__,
    }
    print(json.dumps(metadata), flush=True)
    methods = _METHODS if args.method == "all" else (args.method,)
    for method in methods:
        kernel, active = _METHODS[method]
        result = _benchmark(
            kernel, active, inputs, args.repeats, args.warmups,
            reference_ccsd=args.ccsd_residuals == "reference",
        )
        print(json.dumps({"method": method, **result}), flush=True)


if __name__ == "__main__":
    main()
