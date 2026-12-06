"""Compare a dense and a tiled density-fitted spin-free virtual ladder."""

from __future__ import annotations

import argparse
import json
from math import isqrt
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pyscf import __version__ as pyscf_version
from pyscf import df, gto, lib, scf
from scipy.linalg import expm
from threadpoolctl import threadpool_info


SEED = 20261206
WATER_BOHR = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43048, 1.10715)),
    ("H", (0.0, -1.43048, 1.10715)),
)


def _emit(**row):
    print(json.dumps(row), flush=True)


def _rss_kib(field):
    with Path("/proc/self/status").open() as status:
        for line in status:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise RuntimeError(f"{field} is missing in /proc/self/status")


def _start_rss():
    Path("/proc/self/clear_refs").write_text("5\n")
    return _rss_kib("VmRSS")


def _molecular_inputs(basis, aux_basis, rng):
    mol = gto.M(atom=WATER_BOHR, basis=basis, unit="Bohr", verbose=0)
    aux = aux_basis or df.addons.make_auxbasis(mol, mp2fit=True)
    density_fit = df.DF(mol).set(auxbasis=aux)
    rhf = scf.RHF(mol).density_fit(with_df=density_fit).set(conv_tol=1e-12)
    rhf.kernel()
    if not rhf.converged:
        raise RuntimeError("Water DF-RHF failed to converge")
    # PySCF has already applied the inverse square root of the Coulomb metric.
    ao_factors = np.empty((density_fit.get_naoaux(), mol.nao, mol.nao))
    offset = 0
    for packed in density_fit.loop():
        count = len(packed)
        lib.unpack_tril(packed, out=ao_factors[offset:offset + count])
        offset += count
    assert offset == ao_factors.shape[0]

    nocc = mol.nelectron // 2
    nvir = rhf.mo_coeff.shape[1] - nocc
    mixed = rng.normal(size=(nocc, nvir)) + 1j * rng.normal(size=(nocc, nvir))
    mixed /= np.linalg.norm(mixed)
    generator = np.zeros((nocc + nvir,) * 2, dtype=np.complex128)
    generator[:nocc, nocc:] = mixed
    generator[nocc:, :nocc] = -mixed.conj().T
    coeff = tuple(
        np.ascontiguousarray(rhf.mo_coeff @ expm(angle * generator)[:, nocc:])
        for angle in (0.24, -0.41)
    )
    overlap = rhf.get_ovlp()
    for c in coeff:
        assert np.max(np.abs(c.imag)) > 1e-4
        np.testing.assert_allclose(
            c.conj().T @ overlap @ c, np.eye(nvir), atol=2e-12, rtol=2e-12,
        )
    return ao_factors, coeff, nocc, aux


def _transform(ao_factors, c, aux_block=32):
    """Form B[P,a,c] = (C^dagger B[P] C)[a,c] in auxiliary blocks."""
    naux, nao, _ = ao_factors.shape
    nvir = c.shape[1]
    result = np.empty((naux, nvir, nvir), dtype=np.complex128)
    c_bra = c.conj().T.copy()
    for start in range(0, naux, aux_block):
        slab = slice(start, start + aux_block)
        ao = ao_factors[slab]
        half = (ao.reshape(-1, nao) @ c).reshape(ao.shape[0], nao, nvir)
        np.matmul(c_bra, half, out=result[slab])
    return result


def _blocks(factors, tile):
    """Yield slabs of U[ab,cd] for contiguous groups of the free index a."""
    naux, nvir, _ = factors.shape
    pair_factors = factors.reshape(naux, nvir * nvir)
    for start in range(0, nvir, tile):
        stop = min(start + tile, nvir)
        # The density-fitted pair labels are (a,c) and (b,d). Neither
        # factor is conjugated after transformation to this convention.
        acbd = pair_factors.T[start * nvir:stop * nvir] @ pair_factors
        abcd = acbd.reshape(stop - start, nvir, nvir, nvir).transpose(0, 2, 1, 3)
        yield slice(start * nvir, stop * nvir), abcd
        del acbd, abcd


def _prepare(factors, tile, variant):
    if variant == "tiled":
        return factors
    nvir = factors.shape[1]
    matrix = np.empty((nvir * nvir,) * 2, dtype=factors.dtype)
    for rows, abcd in _blocks(factors, tile):
        matrix[rows].reshape(abcd.shape)[...] = abcd
        del abcd
    return matrix


def _apply(prepared, right, left, tile, variant):
    start = perf_counter()
    if variant == "dense":
        result_r = prepared @ right
        result_l = prepared.T @ left
        return (result_r, result_l), {
            "tile_build_s": 0.0,
            "apply_s": perf_counter() - start,
        }

    result_r = np.empty_like(right)
    result_l = np.zeros_like(left)
    build = 0.0
    apply = 0.0
    blocks = iter(_blocks(prepared, tile))
    nvir = prepared.shape[1]
    for _ in range(0, nvir, tile):
        begin = perf_counter()
        rows, abcd = next(blocks)
        packed = np.ascontiguousarray(abcd).reshape(result_r[rows].shape[0], nvir * nvir)
        build += perf_counter() - begin
        begin = perf_counter()
        np.matmul(packed, right, out=result_r[rows])
        result_l += packed.T @ left[rows]
        apply += perf_counter() - begin
        del packed, abcd
    return (result_r, result_l), {"tile_build_s": build, "apply_s": apply}


def _amplitudes(nvir, nocc, rng):
    shape = (nvir, nvir, nocc, nocc)
    result = []
    for _ in range(2):
        g = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        pair_symmetric = 0.01 * (g + g.transpose(1, 0, 3, 2))
        result.append(pair_symmetric.reshape(nvir * nvir, nocc * nocc))
    return tuple(result)


def _verify(ao, coefficients, amplitudes, tile):
    for stage, (c, (right, left)) in enumerate(zip(coefficients, amplitudes, strict=True)):
        factors = _transform(ao, c)
        nvir = c.shape[1]
        # Independent direct AO contraction for one entry. This checks the
        # complex bra/ket convention as well as the two-step factor transform.
        sample = np.einsum("p,mpq,q->m", c[:, 0].conj(), ao, c[:, -1])
        np.testing.assert_allclose(factors[:, 0, -1], sample, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(
            factors, factors.conj().transpose(0, 2, 1), atol=1e-13, rtol=1e-12,
        )
        dense = _prepare(factors, tile, "dense")
        if nvir <= 24:
            direct = np.einsum("pac,pbd->abcd", factors, factors, optimize=True)
            np.testing.assert_allclose(
                dense.reshape(direct.shape), direct, atol=1e-13, rtol=1e-12,
            )
        # These components use the definition directly with distinct
        # virtual indices, independent of tile reconstruction.
        a, b, c_idx, d = 0, 1, nvir - 2, nvir - 1
        component = np.sum(factors[:, a, c_idx] * factors[:, b, d])
        np.testing.assert_allclose(dense[a * nvir + b, c_idx * nvir + d], component,
                                   atol=1e-13, rtol=1e-12)
        expected, _ = _apply(dense, right, left, tile, "dense")
        actual, _ = _apply(factors, right, left, tile, "tiled")
        errors = []
        symmetry = []
        nocc = isqrt(right.shape[1])
        for block, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(block, reference, atol=2e-12, rtol=2e-12)
            errors.append(float(np.max(np.abs(block - reference))))
            residual = block.reshape(nvir, nvir, nocc, nocc)
            symmetry.append(float(np.max(np.abs(residual - residual.transpose(1, 0, 3, 2)))))
        # The seeded complex rotation and Lambda must distinguish the
        # transpose from an accidental adjoint.
        adjoint = (left.conj().T @ dense).conj().T
        transpose_gap = float(np.max(np.abs(expected[1] - adjoint)))
        assert transpose_gap > 1e-8
        _emit(event="validation", stage=stage, max_errors=errors,
              pair_exchange_errors=symmetry, max_adjoint_gap=transpose_gap)


def _evaluate(ao, c, amplitude, tile, variant, prepared):
    resident = _start_rss()
    start = perf_counter()
    transform = 0.0
    build = 0.0
    if prepared is None:
        factors = _transform(ao, c)
        transformed = perf_counter()
        prepared = _prepare(factors, tile, variant)
        transform = transformed - start
        build = perf_counter() - transformed
        del factors
    evaluated = perf_counter()
    value, actions = _apply(prepared, *amplitude, tile, variant)
    finish = perf_counter()
    metrics = {
        "transform_s": transform,
        "prepare_s": build,
        "evaluation_s": finish - evaluated,
        "total_s": finish - start,
        **actions,
        "resident_kib": resident,
        "peak_kib": _rss_kib("VmHWM"),
    }
    del value
    return metrics


def benchmark(args):
    cpus = sorted(os.sched_getaffinity(0))
    lib.num_threads(len(cpus))
    rng = np.random.default_rng(SEED)
    start = perf_counter()
    ao, coefficients, nocc, aux = _molecular_inputs(args.basis, args.aux_basis, rng)
    nvir = coefficients[0].shape[1]
    setup_s = perf_counter() - start
    operands = tuple(_amplitudes(nvir, nocc, rng) for _ in coefficients)
    tile = min(args.tile, nvir)
    preferences = [
        Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/energy_performance_preference")
        for cpu in cpus
    ]
    _emit(
        event="setup", molecule="H2O", geometry_bohr=WATER_BOHR, basis=args.basis,
        auxiliary_basis=aux, nocc=nocc, nvir=nvir, nao=ao.shape[1], naux=ao.shape[0],
        dtype="complex128", ao_factors_bytes=ao.nbytes, seed=SEED, tile=tile,
        variant=args.variant, moving=args.moving, molecular_setup_s=setup_s,
        numpy=np.__version__, pyscf=pyscf_version, cpus=cpus,
        preferences=[p.read_text().strip() if p.is_file() else None for p in preferences],
        blas_pools=threadpool_info(),
    )
    if args.variant == "check":
        _verify(ao, coefficients, operands, tile)
        return

    prepared = None
    if not args.moving:
        resident = _start_rss()
        start = perf_counter()
        factors = _transform(ao, coefficients[0])
        transformed = perf_counter()
        prepared = _prepare(factors, tile, args.variant)
        prepared_time = perf_counter()
        _emit(event="prepare", transform_s=transformed - start,
              prepare_s=prepared_time - transformed, stored_bytes=prepared.nbytes,
              factor_bytes=factors.nbytes, resident_kib=resident, peak_kib=_rss_kib("VmHWM"))
        del factors

    _evaluate(ao, coefficients[0], operands[0], tile, args.variant, prepared)
    samples = []
    for repeat in range(args.repeats):
        # Both paths see the same two occupied–virtual orbital rotations
        # in moving mode. Fixed mode changes amplitudes only.
        stage = repeat % len(coefficients)
        coefficient = coefficients[stage if args.moving else 0]
        sample = _evaluate(ao, coefficient, operands[stage], tile, args.variant, prepared)
        _emit(event="sample", repeat=repeat + 1, stage=stage, **sample)
        samples.append(sample)
    keys = ("total_s", "transform_s", "prepare_s", "evaluation_s", "tile_build_s", "apply_s")
    _emit(event="summary", median_s={key: median(row[key] for row in samples) for key in keys},
          min_total_s=min(row["total_s"] for row in samples),
          max_total_s=max(row["total_s"] for row in samples),
          peak_kib=max(row["peak_kib"] for row in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="cc-pvdz")
    parser.add_argument("--aux-basis", default=None)
    parser.add_argument("--variant", choices=("dense", "tiled", "check"), required=True)
    parser.add_argument("--tile", type=int, default=4, help="number of virtual a indices per slab")
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.tile, args.repeats) < 1:
        parser.error("tile and repeats must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
