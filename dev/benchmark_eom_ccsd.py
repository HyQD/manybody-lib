"""Single-thread synthetic EOM-CCSD benchmark. Run from the repository root.

    python -m dev.benchmark_eom_ccsd --expanded --output dev/eom_ccsd_benchmark.json

Each operation gets one warm-up and untraced wall-clock samples. A separate
call measures incremental traced allocations, including the returned result
but excluding existing inputs and caches. Peak RSS covers the whole process,
including imports, synthetic data generation and the tracing passes.
"""

import argparse
from functools import partial
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import sys
from time import perf_counter
import tracemalloc

# Set these before importing NumPy or the kernels, overriding inherited values.
for backend in ("OPENBLAS", "OMP", "MKL", "BLIS"):
    os.environ[f"{backend}_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import opt_einsum


def _inputs(form, dtype, nocc, nvir, seed, batch_size):
    rng = np.random.default_rng(seed)

    def sample(shape):
        x = rng.standard_normal(shape)
        if dtype == "complex128":
            x = x + 1j * rng.standard_normal(shape)
        return 0.05 * x

    def pairs(shape):
        x = sample(shape)
        if form == "closed_shell":
            return (x + x.transpose(1, 0, 3, 2)) / 2
        x = x - x.swapaxes(0, 1)
        return x - x.swapaxes(2, 3)

    def amplitudes():
        return sample((nvir, nocc)), pairs((nvir, nvir, nocc, nocc))

    def vectors():
        return tuple((sample(())[()], *amplitudes()) for _ in range(batch_size))

    n = nocc + nvir
    h, u, b = sample((n, n)), pairs((n,) * 4), sample((n, n))
    return h, u, b, amplitudes(), vectors(), vectors()


def _measure(call, repeats):
    call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = call()
        samples.append(perf_counter() - start)
        del result

    tracemalloc.start()
    try:
        result = call()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "median_s": median(samples),
        "samples_s": samples,
        "traced_peak_bytes": peak,
        "traced_retained_bytes": retained,
    }, result


def _case(form, dtype, nocc, nvir, args):
    api = import_module(f"manybody_lib.coupled_cluster.{form}.eom_ccsd")
    h, u, b, t, left, right = _inputs(
        form, dtype, nocc, nvir, args.seed, args.batch_size
    )
    measurements = {}

    def record(name, call):
        measurements[name], result = _measure(call, args.repeats)
        return result

    for operator, prepare in (
        ("H", partial(api.prepare_hamiltonian, h, u, *t)),
        ("B", partial(api.prepare_one_body, b, *t)),
    ):
        prepared = record(f"{operator}_setup", prepare)
        measurements[f"{operator}_setup"]["array_bytes"] = prepared.nbytes
        for side, vectors in (("r", right), ("l", left)):
            name = f"{operator}_sigma_{side}"
            single = getattr(prepared, f"sigma_{side}")
            batch = getattr(prepared, f"sigma_{side}_batch")
            actual = record(name, partial(single, *vectors[0]))
            record(f"{name}_batch", lambda: tuple(batch(vectors)))
            if args.expanded and operator == "H":
                ref = import_module(f"{api.__name__}.sigma_{side}_ref")
                compute = getattr(ref, f"compute_sigma_{side}")
                expected = record(
                    f"{name}_expanded", partial(compute, h, u, *t, *vectors[0])
                )
                for x, y in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(x, y, rtol=2e-11, atol=2e-11)

    for name in ("one_rdm", "two_rdm"):
        compute = getattr(api, f"compute_{name}")
        record(name, partial(compute, *t, *left[0], *right[0]))
    return dict(form=form, dtype=dtype, nocc=nocc, nvir=nvir, measurements=measurements)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        action="append",
        metavar=("O", "V"),
        help="occupied and virtual dimensions, repeatable (default 4 12 and 5 24)",
    )
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="also time and check both expanded H actions",
    )
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    sizes = args.size or [(4, 12), (5, 24)]
    if min(args.batch_size, args.repeats, *map(min, sizes)) < 1 or args.seed < 0:
        parser.error(
            "dimensions, batch size and repeats must be positive, seed nonnegative"
        )

    cases = [
        _case(form, dtype, nocc, nvir, args)
        for nocc, nvir in sizes
        for form in ("closed_shell", "spin_orbital")
        for dtype in ("float64", "complex128")
    ]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cpuinfo = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if cpuinfo.is_file():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        pools = None
    else:
        pools = [
            {k: pool[k] for k in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
        ]
    report = dict(
        python=sys.version,
        platform=platform.platform(),
        cpu=cpu,
        thread_pools=pools,
        numpy=np.__version__,
        opt_einsum=opt_einsum.__version__,
        threads=1,
        seed=args.seed,
        batch_size=args.batch_size,
        repeats=args.repeats,
        warmups=1,
        expanded=args.expanded,
        process_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        cases=cases,
    )
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
