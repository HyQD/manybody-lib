"""Measure string-FCI setup, contraction and traced allocations separately."""

import argparse
import json
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    FCIIntegrals,
    compute_diagonal,
    compute_sigma,
)


def measure(action, repeats):
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        output = action()
        timings.append(perf_counter() - start)
        del output
    return median(timings)


def peak_memory(action):
    tracemalloc.start()
    try:
        output = action()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return output, peak, peak - retained


def sample(space, complex_input):
    rng = np.random.default_rng(281)
    norb = space.norb
    h = rng.standard_normal((norb, norb))
    h = (h + h.T) / 2
    factors = rng.standard_normal((4, norb, norb))
    factors = (factors + factors.swapaxes(1, 2)) / 2
    coefficients = rng.standard_normal(space.shape)
    if complex_input:
        matrix = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        rotation, _ = np.linalg.qr(matrix)
        h = rotation.conj().T @ h @ rotation
        factors = rotation.conj().T @ factors @ rotation
        coefficients = coefficients + 1j * rng.standard_normal(space.shape)
    u = np.einsum("Lpr,Lqs->pqrs", factors, factors)
    return FCIIntegrals(h, u), coefficients / np.linalg.norm(coefficients)


def benchmark(norb, nalpha, nbeta, complex_input, repeats, block_sizes):
    space = DeterminantSpace(norb, nalpha, nbeta)
    integrals, coefficients = sample(space, complex_input)
    links_seconds = measure(lambda: ExcitationLinks(space), repeats)
    links = ExcitationLinks(space)
    diagonal_seconds = measure(lambda: compute_diagonal(space, integrals), repeats)
    records = []
    reference = None
    for block_size in block_sizes:
        def action():
            return compute_sigma(links, integrals, coefficients, block_size=block_size)

        if reference is None:
            reference = action()
        else:
            np.testing.assert_allclose(action(), reference, atol=1e-11, rtol=1e-11)
        sigma_seconds = measure(action, repeats)
        output, peak_bytes, workspace_bytes = peak_memory(action)
        records.append({
            "norb": norb,
            "nalpha": nalpha,
            "nbeta": nbeta,
            "ndet": space.size,
            "dtype": output.dtype.name,
            "links_ms": 1000 * links_seconds,
            "link_bytes": links.nbytes,
            "diagonal_ms": 1000 * diagonal_seconds,
            "block_size": block_size,
            "sigma_ms": 1000 * sigma_seconds,
            "output_bytes": output.nbytes,
            "peak_bytes": peak_bytes,
            "workspace_bytes": workspace_bytes,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=(2, 8, 32))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for norb, nalpha, nbeta in ((8, 3, 2), (10, 3, 3)):
        for complex_input in (False, True):
            for record in benchmark(
                norb, nalpha, nbeta, complex_input, args.repeats, args.block_sizes,
            ):
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
