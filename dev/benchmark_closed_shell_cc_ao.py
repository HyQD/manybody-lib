"""Compare exact AO preparation with and without a dense MO intermediate."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_residual_baseline import (
    SEED, _memory, _start_peak_measurement,
)
from manybody_lib.coupled_cluster.closed_shell import PreparedResidualIntegrals, ccd, ccsd
from manybody_lib.coupled_cluster.closed_shell._ao_transform import AOIntegralTransform


def _emit(**record):
    print(json.dumps(record), flush=True)


def _water_molecule(basis, threads):
    from pyscf import gto, lib

    from dev.benchmark_closed_shell_cc_df_ladder import WATER_BOHR

    lib.num_threads(threads)
    return gto.M(atom=WATER_BOHR, basis=basis, unit="Bohr", verbose=0)


def _ao_integrals(molecule):
    from pyscf import ao2mo

    with molecule.with_integral_screen(1e-16):
        return ao2mo.restore(1, molecule.intor("int2e", aosym="s8"), molecule.nao)


def _rotated_rhf(molecule):
    from pyscf import scf

    rhf = scf.RHF(molecule).set(conv_tol=1e-12).run()
    if not rhf.converged:
        raise RuntimeError("Conventional water RHF failed to converge")
    nocc = molecule.nelectron // 2
    nmo = rhf.mo_coeff.shape[1]
    # Occupied and virtual rotations leave the RHF reference invariant.
    generator = np.zeros((nmo, nmo), dtype=np.complex128)
    for first, second, angle in ((0, nocc - 1, 0.24j), (nocc, nmo - 1, 0.37 + 0.29j)):
        generator[first, second] = angle
        generator[second, first] = -angle.conjugate()
    rotation = expm(generator)
    coefficients = rhf.mo_coeff @ rotation
    fock = rotation.conj().T @ (rhf.mo_energy[:, None] * rotation)
    return coefficients, fock, rhf.get_hcore()


def _water(basis, threads, orbital_file):
    molecule = _water_molecule(basis, threads)
    nocc = molecule.nelectron // 2
    ao_eri = _ao_integrals(molecule)
    if orbital_file is not None and orbital_file.exists():
        with np.load(orbital_file, allow_pickle=False) as saved:
            if saved["basis"].item() != basis:
                raise ValueError("The saved orbitals are for a different basis")
            return ao_eri, saved["coefficients"], saved["fock"], nocc
    coefficients, fock, _ = _rotated_rhf(molecule)
    if orbital_file is not None:
        np.savez(orbital_file, basis=basis, coefficients=coefficients, fock=fock)
    return ao_eri, coefficients, fock, nocc


def _dense_snapshot(ao_eri, coefficients, nocc, tile_size, pack_ovvv):
    transform = AOIntegralTransform(ao_eri, coefficients)
    norb = transform.nmo
    u = np.empty((norb,) * 4, dtype=transform.dtype)
    for start in range(0, norb, tile_size):
        stop = min(start + tile_size, norb)
        u[start:stop] = transform.slab(start, stop)

    # The dense pair-sector API requires bitwise electron exchange symmetry.
    for p in range(norb):
        for q in range(p + 1):
            averaged = 0.5 * (u[p, q] + u[q, p].T)
            u[p, q], u[q, p] = averaged, averaged.T
    return PreparedResidualIntegrals(u, nocc, ladder="pairs", pack_ovvv=pack_ovvv)


def _amplitudes(nvir, nocc):
    rng = np.random.default_rng(SEED)

    def sample(shape):
        return 0.02 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    t1, l1 = (sample((nvir, nocc)) for _ in range(2))
    t2, l2 = (sample((nvir, nvir, nocc, nocc)) for _ in range(2))
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    l2 = 0.5 * (l2 + l2.transpose(1, 0, 3, 2))
    return t1, t2, l1, l2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("dense", "direct"), required=True)
    parser.add_argument("--basis", default="aug-cc-pvtz")
    parser.add_argument("--tile-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pack-ovvv", action="store_true")
    parser.add_argument("--orbitals", type=Path, help="save or reuse one set of water orbitals")
    parser.add_argument("--residuals", type=Path, help="save the final RCCD and RCCSD blocks")
    args = parser.parse_args()
    if args.tile_size < 1 or args.repeats < 1:
        parser.error("tile size and repeat count must be positive")

    cpus = sorted(os.sched_getaffinity(0))
    ao_eri, coefficients, fock, nocc = _water(args.basis, len(cpus), args.orbitals)
    nvir = coefficients.shape[1] - nocc
    amplitudes = _amplitudes(nvir, nocc)
    _emit(
        event="setup", variant=args.variant, basis=args.basis, nocc=nocc, nvir=nvir,
        cpus=cpus, energy_preference=[
            Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip() for cpu in cpus
        ], blas=threadpool_info(), ao_bytes=ao_eri.nbytes, tile_size=args.tile_size,
        pack_ovvv=args.pack_ovvv,
    )
    builder = _dense_snapshot if args.variant == "dense" else PreparedResidualIntegrals.from_ao
    t1, t2, l1, l2 = amplitudes
    samples = []
    for repeat in range(args.repeats):
        resident = _start_peak_measurement()
        start = perf_counter()
        prepared = builder(
            ao_eri, coefficients, nocc, tile_size=args.tile_size, pack_ovvv=args.pack_ovvv,
        )
        preparation = perf_counter() - start
        peak = _memory()["VmHWM"]
        start = perf_counter()
        ccd_right, ccd_left = ccd.compute_rhs_pair(fock, prepared, t2, l2)
        rccd = perf_counter() - start
        start = perf_counter()
        (ccsd_t1, ccsd_t2), (ccsd_l1, ccsd_l2) = ccsd.compute_rhs_pair(
            fock, prepared, t1, t2, l1, l2,
        )
        rccsd = perf_counter() - start
        sample = dict(
            prepare_s=preparation, rccd_s=rccd, rccsd_s=rccsd,
            resident_kib=resident, prepare_peak_kib=peak, prepared_bytes=prepared.nbytes,
        )
        _emit(event="sample", repeat=repeat + 1, **sample)
        samples.append(sample)
        del prepared
    if args.residuals is not None:
        np.savez(
            args.residuals, ccd_right=ccd_right, ccd_left=ccd_left, ccsd_t1=ccsd_t1,
            ccsd_t2=ccsd_t2, ccsd_l1=ccsd_l1, ccsd_l2=ccsd_l2,
        )
    metrics = ("prepare_s", "rccd_s", "rccsd_s", "prepare_peak_kib")
    _emit(event="summary", **{key: median(row[key] for row in samples) for key in metrics})


if __name__ == "__main__":
    main()
