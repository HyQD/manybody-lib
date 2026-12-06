"""Benchmark dense and prepared RCCD and RCCSD residual pairs."""

from __future__ import annotations

import argparse
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import opt_einsum
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_residual_baseline import (
    SEED, _Profile, _as_blocks, _inputs, _memory, _start_peak_measurement,
)
from manybody_lib.coupled_cluster.closed_shell import ccd, ccsd


METHODS = {"rccd": ccd, "rccsd": ccsd}
LADDERS = {"gemm", "pairs", "real"}
VARIANTS = ("step2", "separate", "joint", "gemm", "pairs", "real")


def _emit(**record):
    print(json.dumps(record), flush=True)


@dataclass(frozen=True)
class Stage:
    fock: np.ndarray
    right: tuple[np.ndarray, ...]
    left: tuple[np.ndarray, ...]


def _stages(nocc, nvir, real_integrals, method):
    (f, shifted_f), u, t, l = _inputs(nocc, nvir, real_integrals)
    shifted_f = shifted_f.copy()
    shifted_f[0, 0] += 0.027
    shifted_f[0, -1] += 0.013j
    shifted_f[-1, 0] -= 0.013j
    active = slice(1, None) if method == "rccd" else slice(None)
    stages = (
        Stage(f, t[active], l[active]),
        Stage(
            shifted_f,
            tuple((0.87 + 0.11j) * block for block in t[active]),
            tuple((1.03 - 0.09j) * block for block in l[active]),
        ),
    )
    return stages, u


def _baseline_module(package, method):
    name = "_manybody_lib_stage_baseline"
    spec = spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)],
    )
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return import_module(f"{name}.coupled_cluster.closed_shell.{method[1:]}")


def _evaluate(current, variant, stage, integrals):
    common = (stage.fock, integrals, *stage.right)
    if variant in ("step2", "separate"):
        return (
            current.compute_rhs_t(*common),
            current.compute_rhs_l(*common, *stage.left),
        )
    return current.compute_rhs_pair(*common, *stage.left)


def _expanded(current, stage, u):
    args = stage.fock, u, *stage.right
    return (
        import_module(f"{current.__name__}.rhs_t_ref").compute_rhs_t(*args),
        import_module(f"{current.__name__}.rhs_l_ref").compute_rhs_l(*args, *stage.left),
    )


def _prepare(u, nocc, variant):
    if variant in LADDERS:
        from manybody_lib.coupled_cluster.closed_shell import PreparedResidualIntegrals

        return PreparedResidualIntegrals(u, nocc, ladder=variant)
    return u


def _verify_pair(result, reference):
    worst = 0.0
    for side, expected_side in zip(result, reference, strict=True):
        for actual, expected in zip(
            _as_blocks(side), _as_blocks(expected_side), strict=True,
        ):
            assert actual.dtype == expected.dtype == np.complex128
            assert actual.shape == expected.shape
            np.testing.assert_allclose(
                actual, expected, atol=2e-12, rtol=2e-12,
            )
            worst = max(worst, float(np.max(np.abs(actual - expected))))
    return worst


def _profile_evaluation(current, variant, stage, integrals, u, nvir):
    from manybody_lib.coupled_cluster.closed_shell._particle_ladder import ParticleLadder

    apply = ParticleLadder.apply
    packed_ladder = {"right": 0.0, "left": 0.0}

    def measure_apply(self, amplitudes, *, transpose=False):
        start = perf_counter()
        result = apply(self, amplitudes, transpose=transpose)
        packed_ladder["left" if transpose else "right"] += perf_counter() - start
        return result

    with patch.object(ParticleLadder, "apply", measure_apply):
        pair, profile = _Profile(u, nvir).run(
            lambda: _evaluate(current, variant, stage, integrals)
        )
    return pair, {
        **profile,
        "packed_ladder_s": packed_ladder,
        "outer_excluding_packed_ladder_s": profile["outer_s"] - sum(packed_ladder.values()),
    }


def benchmark(args):
    mask = sorted(os.sched_getaffinity(0))
    current = METHODS[args.method]
    previous = (
        _baseline_module(args.baseline_package, args.method)
        if args.baseline_package is not None else None
    )
    stages, u = _stages(args.nocc, args.nvir, args.real_integrals, args.method)
    virtual_element = (args.nocc,) * 4
    occupied_element = (0,) * 4
    original_virtual = u[virtual_element]
    original_occupied = u[occupied_element]

    def update_integrals(stage):
        # Use diagonal elements invariant under simultaneous electron exchange.
        # Update a packed block and another block, without a second dense u array.
        changed = bool(stage and args.moving)
        u[virtual_element] = original_virtual + (0.093 if changed else 0)
        u[occupied_element] = original_occupied - (0.081 if changed else 0)

    cpu_root = Path("/sys/devices/system/cpu")
    _emit(
        event="setup",
        method=args.method,
        mode="fixed_real_u" if args.real_integrals else "complex",
        moving=args.moving,
        nocc=args.nocc,
        nvir=args.nvir,
        cpus=mask,
        energy_preference=[
            (cpu_root / f"cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip()
            for cpu in mask
        ],
        blas_pools=threadpool_info(),
        python=platform.python_version(),
        numpy=np.__version__,
        opt_einsum=opt_einsum.__version__,
        seed=SEED,
    )

    references = {}
    checked_stages = {"none": (), "first": (0,), "both": (0, 1)}[args.check]
    for index in checked_stages:
        update_integrals(index)
        references[index] = (
            _expanded(current, stages[index], u) if previous is None
            else _evaluate(previous, "step2", stages[index], u)
        )
    update_integrals(0)

    for variant in args.variants:
        kernel = previous if variant == "step2" else current
        prepared = None
        if not args.moving:
            resident = _start_peak_measurement()
            start = perf_counter()
            prepared = _prepare(u, args.nocc, variant)
            _emit(
                event="prepare", variant=variant,
                wall_s=perf_counter() - start, resident_kib=resident,
                peak_kib=_memory()["VmHWM"],
                packed_bytes=prepared.nbytes if variant in LADDERS else 0,
            )
        for index in checked_stages or (0,):
            update_integrals(index)
            warm_prep = _prepare(u, args.nocc, variant) if args.moving else prepared
            warm = _evaluate(kernel, variant, stages[index], warm_prep)
            error = _verify_pair(warm, references[index]) if index in references else None
            _emit(event="validation", variant=variant, stage=index, max_error=error)
            del warm, warm_prep

        samples = []
        for repeat in range(args.repeats):
            index = repeat % len(stages)
            update_integrals(index)
            resident = _start_peak_measurement()
            cpu_start = process_time()
            start = perf_counter()
            stage_prep = _prepare(u, args.nocc, variant) if args.moving else prepared
            evaluation_start = perf_counter()
            result = _evaluate(kernel, variant, stages[index], stage_prep)
            completed = perf_counter()
            sample = {
                "event": "sample",
                "variant": variant,
                "repeat": repeat + 1,
                "stage": index,
                "prepare_s": evaluation_start - start if args.moving else 0.0,
                "evaluation_s": completed - evaluation_start,
                "total_s": completed - start,
                "cpu_s": process_time() - cpu_start,
                "resident_kib": resident,
                "peak_kib": _memory()["VmHWM"],
                "packed_bytes": stage_prep.nbytes if variant in LADDERS else 0,
            }
            samples.append(sample)
            _emit(**sample)
            del stage_prep, result
        _emit(
            event="summary", variant=variant,
            medians={
                key: median(sample[key] for sample in samples)
                for key in ("prepare_s", "evaluation_s", "total_s")
            },
            max_peak_kib=max(sample["peak_kib"] for sample in samples),
        )
        update_integrals(0)
        if args.profile and variant != "step2":
            profile_integrals = (
                _prepare(u, args.nocc, variant) if args.moving else prepared
            )
            pair, profile = _profile_evaluation(
                current, variant, stages[0], profile_integrals, u, args.nvir,
            )
            error = _verify_pair(pair, references[0]) if 0 in references else None
            _emit(event="profile", variant=variant, max_error=error, **profile)
            del pair, profile_integrals
        del prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nocc", type=int, required=True)
    parser.add_argument("--nvir", type=int, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS,
        default=("separate", "joint", "gemm", "pairs"),
    )
    parser.add_argument("--baseline-package", type=Path, help="saved Step 2 package directory")
    parser.add_argument("--check", choices=("first", "both", "none"), default="both")
    parser.add_argument("--real-integrals", action="store_true")
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.nocc, args.nvir, args.repeats) < 1:
        parser.error("orbital dimensions and repeats must be positive")
    if "step2" in args.variants and args.baseline_package is None:
        parser.error("step2 requires --baseline-package")
    if "real" in args.variants and not args.real_integrals:
        parser.error("the real split variant needs --real-integrals")
    benchmark(args)


if __name__ == "__main__":
    main()
