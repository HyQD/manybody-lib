"""Compare threaded GEMM to concurrent one-BLAS-thread output tiles."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from queue import SimpleQueue
from statistics import median
from threading import Barrier
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from dev.benchmark_closed_shell_cc_residual_baseline import (
    SEED, _inputs, _memory, _start_peak_measurement,
)


def _emit(**record):
    print(json.dumps(record), flush=True)


def _pin_worker(available_cpus, start_barrier):
    os.sched_setaffinity(0, {available_cpus.get()})
    start_barrier.wait()


def _tiles(matrix, amplitudes, out, slices, executor):
    def contract(rows):
        np.matmul(matrix[rows], amplitudes, out=out[rows])

    for _ in executor.map(contract, slices):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        parser.error("pin this comparison to two or more physical P-cores")
    if min(args.nocc, args.nvir, args.repeats) < 1 or args.nvir**2 < len(cpus):
        parser.error("use positive orbital dimensions with a row for every worker")

    _, u, (_, t2), (_, l2) = _inputs(args.nocc, args.nvir, False)
    nv, no = args.nvir, args.nocc
    virtual = slice(-nv, None)
    matrix = np.ascontiguousarray(u[virtual, virtual, virtual, virtual]).reshape(nv**2, nv**2)
    right = t2.reshape(nv**2, no**2)
    left = l2.reshape(nv**2, no**2)
    del u, t2, l2
    operations = ((matrix, right), (matrix.T, left))
    output = [np.empty_like(a) for _, a in operations]

    edges = np.linspace(0, len(matrix), len(cpus) + 1, dtype=int)
    slices = tuple(slice(start, stop) for start, stop in zip(edges[:-1], edges[1:], strict=True))
    available_cpus = SimpleQueue()
    for cpu in cpus:
        available_cpus.put(cpu)
    _emit(
        event="setup", nocc=no, nvir=nv, cpus=cpus, seed=SEED,
        blas_pools=threadpool_info(), dtype=str(matrix.dtype),
    )

    with ThreadPoolExecutor(
        max_workers=len(cpus), initializer=_pin_worker,
        initargs=(available_cpus, Barrier(len(cpus))),
    ) as executor:
        with threadpool_limits(limits=len(cpus), user_api="blas"):
            references = tuple(operator @ amplitudes for operator, amplitudes in operations)
        with threadpool_limits(limits=1, user_api="blas"):
            for (operator, amplitudes), out, reference in zip(
                operations, output, references, strict=True,
            ):
                _tiles(operator, amplitudes, out, slices, executor)
                np.testing.assert_allclose(out, reference, atol=2e-12, rtol=2e-12)
        del references

        variants = ("allocating_gemm", "threaded_gemm", "concurrent_tiles")
        samples = {variant: [] for variant in variants}
        for repeat in range(args.repeats):
            offset = repeat % len(variants)
            order = variants[offset:] + variants[:offset]
            for variant in order:
                team_size = 1 if variant == "concurrent_tiles" else len(cpus)
                with threadpool_limits(limits=team_size, user_api="blas"):
                    resident = _start_peak_measurement()
                    times = []
                    for (operator, amplitudes), out in zip(
                        operations, output, strict=True,
                    ):
                        start = perf_counter()
                        if variant == "concurrent_tiles":
                            _tiles(operator, amplitudes, out, slices, executor)
                        elif variant == "threaded_gemm":
                            np.matmul(operator, amplitudes, out=out)
                        else:
                            product = operator @ amplitudes
                        times.append(perf_counter() - start)
                        if variant == "allocating_gemm":
                            del product
                    sample = {
                        "right_s": times[0], "left_s": times[1],
                        "pair_s": sum(times), "resident_kib": resident,
                        "peak_kib": _memory()["VmHWM"],
                    }
                    samples[variant].append(sample)
                    _emit(event="sample", variant=variant, repeat=repeat + 1, **sample)
        for variant, group in samples.items():
            _emit(
                event="summary", variant=variant,
                median_pair_s=median(row["pair_s"] for row in group),
                max_peak_kib=max(row["peak_kib"] for row in group),
            )


if __name__ == "__main__":
    main()
