"""Compare destination updates for the full RCCD and RCCSD residual pair."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from importlib import import_module
import json
from math import prod
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import get_num_threads, njit, prange
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_residual_baseline import (
    _memory,
    _start_peak_measurement,
)
from dev.benchmark_closed_shell_cc_stages import (
    METHODS,
    _evaluate,
    _stages,
    _verify_pair,
)
from manybody_lib.coupled_cluster.closed_shell import (
    PreparedResidualIntegrals,
    _contractions,
    _residual_contractions,
)


@njit(parallel=True, nogil=True)
def _linear_combination(out, value, scale):
    for ab in prange(out.shape[0] * out.shape[1]):
        a, b = ab // out.shape[1], ab % out.shape[1]
        for i in range(out.shape[2]):
            for j in range(out.shape[3]):
                out[a, b, i, j] += scale * value[a, b, i, j]


@njit(parallel=True, nogil=True)
def _accumulate_exchange(out, pair):
    for ab in prange(out.shape[0] * out.shape[1]):
        a, b = ab // out.shape[1], ab % out.shape[1]
        for i in range(out.shape[2]):
            for j in range(out.shape[3]):
                out[a, b, i, j] += pair[a, b, i, j]
                out[a, b, i, j] += pair[b, a, j, i]


class Trial:
    def __init__(self, method, variant, threshold, integrals):
        self.method = method
        self.variant = variant
        self.threshold = threshold
        self.integrals = integrals
        self.scratch = {}
        self.time = defaultdict(float)
        self.counts = defaultdict(int)
        self.profile = False
        self.stock_evaluate = _residual_contractions.ResidualContractions.evaluate

    def _profile_start(self):
        return perf_counter() if self.profile else None

    def _profile_stop(self, key, start):
        if start is not None:
            self.time[key] += perf_counter() - start
            self.counts[key] += 1

    def _jit_ok(self, out, value):
        return (
            self.variant == "jit"
            and out.ndim == 4
            and out.size >= self.threshold
            and value.shape == out.shape
            and out.dtype == value.dtype == np.complex128
            and out.flags.c_contiguous
            and out.flags.aligned and value.flags.aligned
        )

    def _add_scaled(self, out, value, scale):
        start = self._profile_start()
        if self.variant == "stock":
            out += scale * value
        elif self._jit_ok(out, value):
            _linear_combination(out, value, scale)
        elif scale == 1:
            np.add(out, value, out=out)
        elif scale == -1:
            np.subtract(out, value, out=out)
        else:
            key = value.shape, np.result_type(value, scale)
            if key not in self.scratch:
                self.scratch[key] = np.empty(key[0], dtype=key[1])
            scratch = self.scratch[key]
            np.multiply(value, scale, out=scratch)
            np.add(out, scratch, out=out)
        self._profile_stop("scaled_update", start)

    def add_terms(self, out, terms, get_operand, *, slab_size=None, ladder=None):
        if not out.size:
            return
        for numerator, denominator, subscripts, names in terms:
            scale = numerator / denominator
            if ladder is not None and len(names) == 2 and names[1] == "u_vvvv":
                start = self._profile_start()
                product = ladder.apply(
                    get_operand(names[0]),
                    transpose=_contractions._LADDER_TRANSPOSE[subscripts],
                )
                self._profile_stop("ladder_contract", start)
                start = self._profile_start()
                if scale != 1:
                    product *= scale
                out += product
                self._profile_stop("ladder_update", start)
                continue
            operands = tuple(get_operand(name) for name in names)
            if any(not operand.size for operand in operands):
                continue
            if slab_size is not None and out.shape[0] > slab_size:
                start = self._profile_start()
                _contractions._add_slabs(out, subscripts, operands, scale, slab_size)
                self._profile_stop("slab", start)
            else:
                start = self._profile_start()
                value = _contractions._contract(subscripts, operands)
                self._profile_stop("other_contract", start)
                self._add_scaled(out, value, scale)
                del value

    def evaluate(self, context, terms, shape, *, pair_terms=()):
        if self.variant != "jit" and not self.profile:
            return self.stock_evaluate(context, terms, shape, pair_terms=pair_terms)
        result = np.zeros(shape, dtype=context._dtype)
        self.add_terms(result, terms, context._operand, ladder=context._ladder)
        if pair_terms and result.size:
            pair = np.zeros_like(result)
            self.add_terms(pair, pair_terms, context._operand, ladder=context._ladder)
            start = self._profile_start()
            if self._jit_ok(result, pair):
                _accumulate_exchange(result, pair)
            else:
                result += pair
                result += pair.transpose(1, 0, 3, 2)
            self._profile_stop("pair_update", start)
        return result[()] if shape == () else result

    def run(self, stage, *, profile=False):
        self.profile = profile
        self.time.clear()
        self.counts.clear()
        self.scratch.clear()
        start = perf_counter()
        try:
            with ExitStack() as stack:
                if self.variant != "stock" or profile:
                    stack.enter_context(
                        patch.object(_residual_contractions, "add_terms", self.add_terms)
                    )
                if self.variant == "jit" or profile:
                    trial = self

                    def evaluate(context, terms, shape, *, pair_terms=()):
                        return trial.evaluate(
                            context, terms, shape, pair_terms=pair_terms,
                        )

                    stack.enter_context(
                        patch.object(
                            _residual_contractions.ResidualContractions, "evaluate", evaluate,
                        )
                    )
                result = _evaluate(METHODS[self.method], "joint", stage, self.integrals)
            elapsed = perf_counter() - start
            self.maximum_scratch_bytes = sum(
                block.nbytes for block in self.scratch.values()
            )
            return result, elapsed
        finally:
            self.scratch.clear()


def _emit(**record):
    print(json.dumps(record), flush=True)


def _trace_packing(method, stage, prepared):
    """Count bytes in reshape copies forced by the observed operand strides."""
    backend = import_module("opt_einsum.contract")
    tensordot = backend._tensordot
    names = {id(block): f"u_{name}" for name, block in prepared._blocks.items()}
    by_operand = Counter()
    by_layout = Counter()

    def instrument(left, right, axes, **kwargs):
        for side, (array, shared) in enumerate(zip((left, right), axes, strict=True)):
            shared = tuple(axis % array.ndim for axis in shared)
            free = tuple(axis for axis in range(array.ndim) if axis not in shared)
            order = (*shared, *free) if side else (*free, *shared)
            shape = (
                prod(array.shape[axis] for axis in free),
                prod(array.shape[axis] for axis in shared),
            )
            if side:
                shape = shape[::-1]
            try:
                array.transpose(order).reshape(shape, copy=False)
            except ValueError:
                name = names.get(id(array), "other")
                by_operand[name] += array.nbytes
                by_layout[name, order] += 1
        return tensordot(left, right, axes=axes, **kwargs)

    with patch.object(backend, "_tensordot", instrument):
        _evaluate(method, "joint", stage, prepared)
    _emit(
        event="packing_trace", forced_copy_bytes=sum(by_operand.values()),
        by_operand_bytes=dict(by_operand),
        layouts=[
            {"operand": name, "permutation": order, "occurrences": count}
            for (name, order), count in by_layout.most_common()
        ],
    )


def _arguments():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="rccsd")
    parser.add_argument("--nocc", type=int, default=16)
    parser.add_argument("--nvir", type=int, default=87)
    parser.add_argument("--ladder", choices=("gemm", "pairs", "real"), default="pairs")
    parser.add_argument("--real-integrals", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--jit-threshold", type=int, default=131_072)
    parser.add_argument("--variants", nargs="+", choices=("stock", "numpy", "jit"),
                        default=("stock", "numpy", "jit"))
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--packing-only", action="store_true")
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats, args.jit_threshold) < 1:
        parser.error("orbital counts, repeats, and JIT threshold must be positive")
    if args.ladder == "real" and not args.real_integrals:
        parser.error("the real ladder requires --real-integrals")
    if "stock" not in args.variants:
        parser.error("include stock for validation and timing")
    return args


def main():
    args = _arguments()
    stages, dense_u = _stages(args.nocc, args.nvir, args.real_integrals, args.method)
    prepared = PreparedResidualIntegrals(dense_u, args.nocc, ladder=args.ladder)
    trials = {
        v: Trial(args.method, v, args.jit_threshold, prepared) for v in args.variants
    }
    _emit(
        event="setup", method=args.method, nocc=args.nocc, nvir=args.nvir,
        ladder=args.ladder, integral_dtype=str(dense_u.dtype),
        jit_threshold=args.jit_threshold, numba_threads=get_num_threads(),
        affinity=sorted(os.sched_getaffinity(0)), thread_pools=threadpool_info(),
    )
    if args.packing_only:
        _trace_packing(METHODS[args.method], stages[0], prepared)
        return
    reference = [trials["stock"].run(stage)[0] for stage in stages]
    for trial in trials.values():
        for index, stage in enumerate(stages):
            out, elapsed = trial.run(stage)
            max_error = _verify_pair(out, reference[index])
            _emit(event="validation", variant=trial.variant, stage=index,
                  max_error=max_error, warm_s=elapsed)
            del out
    del reference

    samples = defaultdict(list)
    variants = tuple(trials)
    for repetition in range(args.repeats):
        offset = repetition % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            trial = trials[variant]
            resident = _start_peak_measurement()
            out, seconds = trial.run(stages[repetition % len(stages)])
            sample = {
                "seconds": seconds, "resident_before_kib": resident,
                "peak_kib": _memory()["VmHWM"],
                "scratch_bytes": trial.maximum_scratch_bytes,
            }
            samples[variant].append(sample)
            _emit(event="sample", variant=variant, repetition=repetition, **sample)
            del out
    for variant, rows in samples.items():
        _emit(event="summary", variant=variant,
              median_seconds=median(row["seconds"] for row in rows),
              peak_kib=max(row["peak_kib"] for row in rows),
              max_extra_kib=max(
                  row["peak_kib"] - row["resident_before_kib"] for row in rows
              ),
              scratch_bytes=max(row["scratch_bytes"] for row in rows))
    if not args.no_profile:
        for trial in trials.values():
            out, elapsed = trial.run(stages[0], profile=True)
            _emit(event="profile", variant=trial.variant, seconds=elapsed,
                  attributed_s=dict(trial.time), counts=dict(trial.counts))
            del out


if __name__ == "__main__":
    main()
