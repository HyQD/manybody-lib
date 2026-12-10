"""Benchmark restricted CCSDT and CCDT residuals and density matrices."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from importlib import import_module
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import opt_einsum
from threadpoolctl import threadpool_info

from manybody_lib.configuration_interaction.closed_shell.cisdt.amplitudes import (
    project_physical_triples,
    symmetrize_triples_columns,
)
from manybody_lib.coupled_cluster.closed_shell import (
    _contractions,
    _lambda_density,
    _lambda_products,
    _triples,
)

_PREPARED_EVALUATIONS = ("prepared_left", "lambda_action")


def _sample(rng, shape, dtype, scale):
    array = np.empty(shape, dtype=dtype)
    values = array.view(np.float64).ravel()
    rng.standard_normal(out=values)
    values *= scale
    return array


def _integrals(rng, norb, dtype):
    f = _sample(rng, (norb, norb), dtype, 0.05)
    f = (f + f.conj().T) * 0.5
    if dtype == np.complex128:
        u = _sample(rng, (norb,) * 4, dtype, 0.05)
        # u[p,q,r,s] = u[q,p,s,r] = conj(u[r,s,p,q]).
        # Work with two-index scratch while forming the exchange symmetry.
        for p in range(norb):
            u[p, p] = 0.5 * (u[p, p] + u[p, p].T)
            for q in range(p):
                block = 0.5 * (u[p, q] + u[q, p].T)
                u[p, q] = block
                u[q, p] = block.T
        for p in range(norb):
            # The conjugate fills both halves consistently because electron
            # exchange exchanges both creation and annihilation indices.
            u[p] = 0.5 * (u[p] + u[:, :, p, :].transpose(2, 0, 1).conj())
            u[:, :, p, :] = u[p].transpose(1, 2, 0).conj()
    else:
        u = np.empty((norb,) * 4, dtype=dtype)
        # A random symmetric chemist pair matrix also enforces the separate
        # density index swaps available for real orbitals.
        p, r = np.tril_indices(norb)
        pair = np.empty((norb, norb), dtype=np.intp)
        pair[p, r] = pair[r, p] = np.arange(p.size)
        values = _sample(rng, (p.size, p.size), dtype, 0.05)
        values = (values + values.T) * 0.5
        for i in range(norb):
            u[i] = values[pair[i, None, :, None], pair[:, None, :]]
    return f, u


def _amplitudes(rng, nocc, nvir, method):
    t2 = _sample(rng, (nvir,) * 2 + (nocc,) * 2, np.complex128, 0.02)
    t3 = _sample(rng, (nvir,) * 3 + (nocc,) * 3, np.complex128, 0.02)
    t2 = (t2 + t2.transpose(1, 0, 3, 2)) * 0.5
    t3 = project_physical_triples(symmetrize_triples_columns(t3))
    if method == "ccdt":
        return t2, t3
    t1 = _sample(rng, (nvir, nocc), np.complex128, 0.02)
    return t1, t2, t3


def _rhs(method, backend):
    name = f"manybody_lib.coupled_cluster.closed_shell.{method}"
    if backend == "expanded":
        return (
            import_module(f"{name}.rhs_t_ref").compute_rhs_t,
            import_module(f"{name}.rhs_l_ref").compute_rhs_l,
        )
    module = import_module(name)
    return module.compute_rhs_t, module.compute_rhs_l


def _emit(**row):
    print(json.dumps(row), flush=True)


def _memory():
    return {
        key: int(value.split()[0])
        for line in Path("/proc/self/status").read_text().splitlines()
        for key, _, value in (line.partition(":"),)
        if key in {"VmRSS", "VmHWM"}
    }


def _start_peak_measurement():
    # Linux resets VmHWM to the current resident set with this write.
    Path("/proc/self/clear_refs").write_text("5\n")
    return _memory()["VmRSS"]


def _time(section, call, warmup, repeats, *, pair_times=None):
    for i in range(warmup):
        call(i)
    baseline_kib = _start_peak_measurement()
    cache_before = _contractions._contraction.cache_info()
    times = []
    cpu_times = []
    for i in range(repeats):
        cpu_start = process_time()
        start = perf_counter()
        call(i)
        times.append(perf_counter() - start)
        cpu_times.append(process_time() - cpu_start)
    peak_kib = _memory()["VmHWM"]
    cache_after = _contractions._contraction.cache_info()
    details = {}
    if pair_times is not None:
        for label, part in zip(
            ("right", "left"), zip(*pair_times[-repeats:]), strict=True
        ):
            details[f"{label}_within_pair_samples_s"] = part
            details[f"{label}_within_pair_median_s"] = median(part)
    _emit(
        event="timing",
        section=section,
        median_s=median(times),
        samples_s=times,
        process_cpu_samples_s=cpu_times,
        rss_baseline_kib=baseline_kib,
        rss_peak_kib=peak_kib,
        rss_peak_growth_kib=max(0, peak_kib - baseline_kib),
        path_cache_hits=cache_after.hits - cache_before.hits,
        path_cache_misses=cache_after.misses - cache_before.misses,
        **details,
    )


def _time_prepared(section, prepare, left_amplitudes, args):
    prepared = prepare(0)
    evaluate = prepared if section == "prepared_left" else prepared.apply

    def call(i):
        return evaluate(*left_amplitudes[i % len(left_amplitudes)])

    _time(section, call, args.warmup, args.repeats)
    if args.profile:
        _profile(section, call)


def _profile(section, call):
    timings = defaultdict(list)
    original = _contractions._contract
    in_ladder = False

    def timed_ladder(*args, **kwargs):
        nonlocal in_ladder
        in_ladder = True
        try:
            return _contractions_slabs(*args, **kwargs)
        finally:
            in_ladder = False

    def track(subscripts, operands):
        start = perf_counter()
        result = original(subscripts, operands)
        timings[subscripts].append(perf_counter() - start)
        return result

    phases = defaultdict(list)

    def time_phase(function, label, *, ladder_only=False):
        def wrapped(*args, **kwargs):
            if ladder_only and not in_ladder:
                return function(*args, **kwargs)
            start = perf_counter()
            result = function(*args, **kwargs)
            phases[label].append(perf_counter() - start)
            return result

        return wrapped

    _contractions_slabs = _contractions._add_slabs
    # NumPy tensordot flattens the transposed inputs before calling dot.
    # The difference includes copies, reshapes and tensordot dispatch.
    oe_contract = import_module("opt_einsum.contract")
    np_numeric = import_module("numpy._core.numeric")
    with ExitStack() as stack:
        stack.enter_context(patch.object(_contractions, "_contract", track))
        stack.enter_context(
            patch.object(
                _contractions,
                "_add_slabs",
                time_phase(timed_ladder, "four_virtual_ladder_and_dressing"),
            )
        )
        for module, name, label in (
            (oe_contract, "_tensordot", "ladder_tensordot"),
            (np_numeric, "dot", "ladder_dot"),
        ):
            wrapper = time_phase(getattr(module, name), label, ladder_only=True)
            stack.enter_context(patch.object(module, name, wrapper))
        for module, name, label in (
            (_triples, "_add_permutations", "triple_column_permutations"),
            (_lambda_density, "add_shared_density", "shared_virtual_density"),
            (
                _lambda_products,
                "evaluate_amplitude_products",
                "weighted_amplitude_products",
            ),
            (_triples.TriplesContractions, "build_intermediates", "intermediates"),
        ):
            wrapper = time_phase(getattr(module, name), label)
            stack.enter_context(patch.object(module, name, wrapper))
        call(0)
    if phases.get("ladder_dot") and phases.get("ladder_tensordot"):
        packing = sum(phases["ladder_tensordot"]) - sum(phases["ladder_dot"])
        phases["ladder_packing_and_dispatch"] = [packing]
    _emit(
        event="phases",
        section=section,
        rows=[
            {"phase": name, "seconds": sum(times), "calls": len(times)}
            for name, times in phases.items()
        ],
    )
    ranked = sorted(timings.items(), key=lambda item: -sum(item[1]))
    _emit(
        event="contractions",
        section=section,
        rows=[
            {"subscripts": subscripts, "seconds": sum(times), "calls": len(times)}
            for subscripts, times in ranked[:10]
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccsdt", "ccdt"), required=True)
    parser.add_argument("--backend", choices=("factored", "expanded"), required=True)
    parser.add_argument("--nocc", type=int, default=3)
    parser.add_argument("--nvir", type=int, default=4)
    parser.add_argument(
        "--workload", choices=("complex", "real-integrals"), default="complex"
    )
    parser.add_argument("--schedule", choices=("fixed", "changing"), default="fixed")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument(
        "--max-cache-bytes",
        type=int,
        default=16 * 1024**2,
        help="maximum bytes of the optional prepared weighted-amplitude cache",
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=(
            "right",
            "left",
            "pair",
            "one-rdm",
            "two-rdm",
            "prepare",
            *_PREPARED_EVALUATIONS,
            "shared_pair",
        ),
        default=("right", "left", "pair"),
    )
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1 or args.warmup < 0:
        parser.error(
            "orbital counts and repeats must be positive and warmup nonnegative"
        )
    if args.max_cache_bytes < 0:
        parser.error("--max-cache-bytes must be nonnegative")
    sections = set(args.sections)
    prepared_sections = sections.intersection(("prepare", *_PREPARED_EVALUATIONS))
    if (prepared_sections or "shared_pair" in sections) and args.backend != "factored":
        parser.error(
            "prepare, prepared_left, lambda_action, and shared_pair require --backend factored"
        )
    if prepared_sections and args.schedule != "fixed":
        parser.error(
            "prepare, prepared_left, and lambda_action require --schedule fixed"
        )

    affinity = sorted(os.sched_getaffinity(0))
    cpu_root = Path("/sys/devices/system/cpu")
    energy_preference = {}
    for cpu in affinity:
        path = cpu_root / f"cpu{cpu}/cpufreq/energy_performance_preference"
        if path.exists():
            energy_preference[cpu] = path.read_text().strip()
    _emit(
        event="setup",
        **vars(args),
        cpu_affinity=affinity,
        energy_preference=energy_preference,
        numpy=np.__version__,
        opt_einsum=opt_einsum.__version__,
        python=platform.python_version(),
        blas_pools=threadpool_info(),
    )
    rng = np.random.default_rng(args.seed)
    amplitude_rng = np.random.default_rng(args.seed + 1)
    norb = args.nocc + args.nvir
    dtype = np.complex128 if args.workload == "complex" else np.float64
    snapshots = 2 if args.schedule == "changing" else 1
    baseline_kib = _start_peak_measurement()
    integral_times = []
    integrals = []
    for _ in range(snapshots):
        start = perf_counter()
        integrals.append(_integrals(rng, norb, dtype))
        integral_times.append(perf_counter() - start)
    _emit(
        event="input_integrals",
        samples_s=integral_times,
        snapshots=snapshots,
        bytes=sum(f.nbytes + u.nbytes for f, u in integrals),
        rss_baseline_kib=baseline_kib,
        rss_peak_kib=_memory()["VmHWM"],
    )

    amplitudes = [
        tuple(
            _amplitudes(amplitude_rng, args.nocc, args.nvir, args.method)
            for _ in range(2)
        )
        for _ in range(snapshots)
    ]
    left_amplitudes = tuple(l for _, l in amplitudes)
    if sections.intersection(_PREPARED_EVALUATIONS):
        left_amplitudes += (
            _amplitudes(amplitude_rng, args.nocc, args.nvir, args.method),
        )
    _emit(
        event="amplitudes",
        triples_array_bytes=amplitudes[0][0][-1].nbytes,
        lambda_snapshots=len(left_amplitudes),
        all_amplitude_bytes=(
            sum(array.nbytes for t, _ in amplitudes for array in t)
            + sum(array.nbytes for l in left_amplitudes for array in l)
        ),
    )
    right, left = _rhs(args.method, args.backend)
    method = import_module(f"manybody_lib.coupled_cluster.closed_shell.{args.method}")

    def right_call(i):
        index = i % snapshots
        t, _ = amplitudes[index]
        return right(*integrals[index], *t)

    def left_call(i):
        index = i % snapshots
        t, _ = amplitudes[index]
        l = left_amplitudes[i % len(left_amplitudes)]
        return left(*integrals[index], *t, *l)

    pair_times = []

    def pair_call(i):
        start = perf_counter()
        right_result = right_call(i)
        between = perf_counter()
        left_result = left_call(i)
        pair_times.append((between - start, perf_counter() - between))
        return right_result, left_result

    def density_call(function, i):
        t, l = amplitudes[i % snapshots]
        return function(*t, *l)

    def prepare_call(_):
        t, _ = amplitudes[0]
        return method.prepare_rhs_l(
            *integrals[0], *t, max_cache_bytes=args.max_cache_bytes
        )

    def shared_pair_call(i):
        index = i % snapshots
        t, _ = amplitudes[index]
        l = left_amplitudes[i % len(left_amplitudes)]
        return method.compute_rhs_pair(*integrals[index], *t, *l)

    calls = {
        "right": right_call,
        "left": left_call,
        "pair": pair_call,
        "one-rdm": lambda i: density_call(method.compute_one_rdm, i),
        "two-rdm": lambda i: density_call(method.compute_two_rdm, i),
        "prepare": prepare_call,
        "shared_pair": shared_pair_call,
    }
    for section in args.sections:
        if section in _PREPARED_EVALUATIONS:
            _time_prepared(section, prepare_call, left_amplitudes, args)
            continue
        _time(
            section,
            calls[section],
            args.warmup,
            args.repeats,
            pair_times=pair_times if section == "pair" else None,
        )
        if args.profile and section in (
            "right",
            "left",
            "pair",
            "prepare",
            "shared_pair",
        ):
            _profile(section, calls[section])

    if args.verify:
        reference_right, reference_left = _rhs(args.method, "expanded")
        tested_right, tested_left = _rhs(args.method, "factored")
        largest_error = 0.0

        def compare(tested, reference):
            nonlocal largest_error
            for actual, expected in zip(tested, reference, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
                largest_error = max(
                    largest_error, float(np.max(np.abs(actual - expected)))
                )

        for (f, u), (t, l) in zip(integrals, amplitudes, strict=True):
            expected_right = reference_right(f, u, *t)
            expected_left = reference_left(f, u, *t, *l)
            compare(tested_right(f, u, *t), expected_right)
            compare(tested_left(f, u, *t, *l), expected_left)
            if "shared_pair" in sections:
                actual_right, actual_left = method.compute_rhs_pair(f, u, *t, *l)
                compare(actual_right, expected_right)
                compare(actual_left, expected_left)

        if prepared_sections:
            prepared = prepare_call(0)
            f, u = integrals[0]
            t, _ = amplitudes[0]
            zeros = tuple(np.zeros_like(block) for block in left_amplitudes[0])
            source = reference_left(f, u, *t, *zeros)
            for l in left_amplitudes:
                expected = reference_left(f, u, *t, *l)
                compare(prepared(*l), expected)
                if "lambda_action" in sections:
                    compare(
                        prepared.apply(*l),
                        tuple(a - b for a, b in zip(expected, source, strict=True)),
                    )
        _emit(event="verify", max_abs_error=largest_error)


if __name__ == "__main__":
    main()
