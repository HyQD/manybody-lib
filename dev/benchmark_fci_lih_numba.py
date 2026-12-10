#!/usr/bin/env python3
"""Benchmark one all-electron LiH/aug-cc-pVDZ FCI Hamiltonian action."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

import numpy as np


def peak_rss_mib():
    """Report the Linux process resident-set high-water mark."""
    return getrusage(RUSAGE_SELF).ru_maxrss / 1024


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def lih_integrals(complex_orbitals):
    from pyscf import ao2mo, gto, scf

    molecule = gto.M(
        atom="Li 0 0 0; H 0 0 3.015", basis="aug-cc-pVDZ", unit="Bohr", verbose=0,
    )
    mean_field = scf.RHF(molecule).run(conv_tol=1e-12)
    if not mean_field.converged:
        raise RuntimeError("LiH RHF did not converge")
    orbitals = mean_field.mo_coeff
    norb = orbitals.shape[1]
    h = orbitals.T @ mean_field.get_hcore() @ orbitals
    u = ao2mo.restore(1, ao2mo.kernel(molecule, orbitals), norb).transpose(0, 2, 1, 3)
    if complex_orbitals:
        rng = np.random.default_rng(881)
        sample = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        rotation, _ = np.linalg.qr(sample)
        conjugate = rotation.conj()
        h = rotation.conj().T @ h @ rotation
        u = np.einsum("abcd,ap,bq,cr,ds->pqrs", u, conjugate, conjugate,
                      rotation, rotation, optimize=True)
    return h, u, molecule.nelec, mean_field.e_tot


def load_integrals(sample, complex_orbitals):
    if sample is not None and sample.exists():
        with np.load(sample, allow_pickle=False) as stored:
            if bool(stored["complex_orbitals"]) != complex_orbitals:
                raise ValueError("Saved orbital type differs from the requested orbital type")
            return stored["h"], stored["u"], tuple(stored["nelec"]), float(stored["rhf_energy"])
    h, u, nelec, rhf_energy = lih_integrals(complex_orbitals)
    if sample is not None:
        np.savez(sample, h=h, u=u, nelec=nelec, rhf_energy=rhf_energy,
                 complex_orbitals=complex_orbitals)
    return h, u, nelec, rhf_energy


def symmetric_coefficients(shape, dtype):
    rng = np.random.default_rng(519)
    amplitudes = rng.standard_normal(shape)
    if dtype == "complex128":
        amplitudes = amplitudes + 1j * rng.standard_normal(shape)
    amplitudes = (amplitudes + amplitudes.T) / 2
    return amplitudes / np.linalg.norm(amplitudes)


def prepare_action(kernels, backend, links, integrals, coefficients, real_orbitals, block_size):
    if backend != "numpy":
        hamiltonian = kernels.NumbaFCIHamiltonian(links, integrals, real_orbitals=real_orbitals)
        return partial(
            hamiltonian.compute_sigma, coefficients, block_size=block_size,
            exchange_symmetric=True, parallel=(backend == "openmp"),
        )
    if real_orbitals:
        hamiltonian = kernels.RealOrbitalHamiltonian(links, integrals)
        return partial(
            hamiltonian.compute_sigma, coefficients, block_size=block_size,
            exchange_symmetric=True,
        )
    return partial(
        kernels.compute_sigma_symmetric, links, integrals, coefficients, block_size=block_size,
    )


def compare_action(output, reference_path, *, atol, rtol):
    reference = np.load(reference_path, allow_pickle=False)
    if reference.shape != output.shape or reference.dtype != output.dtype:
        raise ValueError("Reference action shape or dtype differs from the benchmark output")
    difference = output - reference
    max_error = float(np.max(np.abs(difference)))
    error_norm = float(np.linalg.norm(difference))
    reference_norm = float(np.linalg.norm(reference))
    passed = bool(np.allclose(output, reference, atol=atol, rtol=rtol))
    emit("comparison", reference=str(reference_path), max_absolute_error=max_error,
         difference_norm=error_norm, relative_difference_norm=error_norm / reference_norm,
         atol=atol, rtol=rtol, passed=passed)
    if not passed:
        raise RuntimeError("FCI action disagrees with the saved reference")


def benchmark(args):
    from manybody_lib import fci as kernels

    real_orbitals = args.orbital_case == "real"
    dtype = args.coefficient_dtype or ("float64" if real_orbitals else "complex128")
    emit(
        "configuration", backend=args.backend, orbital_case=args.orbital_case,
        coefficient_dtype=dtype, block_size=args.block_size, repeats=args.repeats,
        affinity=sorted(os.sched_getaffinity(0)),
        environment={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                         "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER", "NUMBA_CACHE_DIR")
        },
    )

    started = perf_counter()
    h, u, nelec, rhf_energy = load_integrals(args.sample, not real_orbitals)
    space = kernels.DeterminantSpace(h.shape[0], *nelec)
    if space.norb != 32 or space.size != 246_016:
        raise RuntimeError(f"Expected 32 orbitals and 246016 determinants, got {space.norb}, {space.size}")
    links = kernels.ExcitationLinks(space)
    integrals = kernels.FCIIntegrals(h, u)
    coefficients = symmetric_coefficients(space.shape, dtype)
    emit(
        "setup", seconds=perf_counter() - started, peak_rss_mib=peak_rss_mib(),
        norb=space.norb, nalpha=space.nalpha, nbeta=space.nbeta,
        ndet=space.size, packed_ndet=space.shape[0] * (space.shape[0] + 1) // 2,
        rhf_energy_eh=float(rhf_energy),
    )
    started = perf_counter()
    action = prepare_action(
        kernels, args.backend, links, integrals, coefficients, real_orbitals, args.block_size,
    )
    emit("prepare_operator", seconds=perf_counter() - started, peak_rss_mib=peak_rss_mib())

    started = perf_counter()
    output = action()
    emit("cold_action", seconds=perf_counter() - started, peak_rss_mib=peak_rss_mib(),
         output_dtype=output.dtype.name)
    if args.backend == "openmp":
        import numba
        emit("numba_threads", threading_layer=numba.threading_layer(), threads=numba.get_num_threads())

    times = []
    for trial in range(args.repeats):
        del output
        started = perf_counter()
        output = action()
        seconds = perf_counter() - started
        times.append(seconds)
        emit("warm_action", trial=trial + 1, seconds=seconds, peak_rss_mib=peak_rss_mib())

    emit("summary", backend=args.backend, orbital_case=args.orbital_case,
         warm_median_seconds=median(times) if times else None, peak_rss_mib=peak_rss_mib())
    if args.save_action is not None:
        np.save(args.save_action, output, allow_pickle=False)
    if args.compare_action is not None:
        compare_action(output, args.compare_action, atol=args.atol, rtol=args.rtol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba", "openmp"), required=True)
    parser.add_argument("--orbital-case", choices=("real", "complex"), default="real")
    parser.add_argument("--coefficient-dtype", choices=("float64", "complex128"))
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3, help="warm actions after the cold action")
    parser.add_argument("--sample", type=Path, help="reuse or create a shared LiH integrals file (.npz)")
    parser.add_argument("--save-action", type=Path, metavar="PATH")
    parser.add_argument("--compare-action", type=Path, metavar="REFERENCE_NPY")
    parser.add_argument("--atol", type=float, default=3e-11)
    parser.add_argument("--rtol", type=float, default=3e-11)
    args = parser.parse_args()
    if args.block_size < 1 or args.repeats < 0:
        parser.error("--block-size must be positive and --repeats must be nonnegative")
    if args.sample is not None and args.sample.suffix != ".npz":
        parser.error("--sample must have an .npz suffix")
    if args.backend == "openmp" and os.environ.get("NUMBA_THREADING_LAYER") != "omp":
        parser.error("set NUMBA_THREADING_LAYER=omp for the OpenMP backend")
    benchmark(args)


if __name__ == "__main__":
    main()
