"""Validate CCDT projections and densities in a complex dual orbital frame."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccdt, ccsdt
from tests.coupled_cluster.test_ccsdt import (
    _determinant_space,
    _hamiltonian_and_densities,
    _sample_amplitudes,
    trial,
)
from tests.coupled_cluster.test_ccsdt_optimized import _orbital_blocks


def test_ccdt_against_determinants(trial):
    h, v, f, (t1, t2, t3), (_, l2, l3) = trial
    nvir, nocc = t1.shape
    reference, operator = _determinant_space(nocc, nvir)
    cluster = np.zeros((reference.size, reference.size), dtype=complex)
    left = reference.astype(complex)
    projectors = []
    for rank, (t, lam) in enumerate(((t2, l2), (t3, l3)), start=2):
        for upper, lower in product(
            combinations(range(nvir), rank), combinations(range(nocc), rank)
        ):
            indices = upper + lower
            excitation = operator(tuple(nocc + a for a in upper), lower)
            cluster += t[indices] * excitation
            left += lam[indices] * (excitation @ reference)
            projectors.append((rank, indices, excitation))

    e_t, e_minus_t = expm(cluster), expm(-cluster)
    physical_left, physical_right = left @ e_minus_t, e_t @ reference
    np.testing.assert_allclose(physical_left @ physical_right, 1, atol=1e-12, rtol=0)
    matrix, expected_gamma, expected_density = _hamiltonian_and_densities(
        h, v, operator, physical_left, physical_right
    )
    e_ref = reference @ matrix @ reference
    hbar = e_minus_t @ (matrix - e_ref * np.eye(reference.size)) @ e_t
    action = hbar @ reference

    energy = ccdt.compute_correlation_energy(f, v, t2, t3)
    np.testing.assert_allclose(energy, reference @ action, atol=1e-12, rtol=0)
    np.testing.assert_equal(ccdt.compute_correlation_energy(f, v, t2), energy)
    residual_t = ccdt.compute_rhs_t(f, v, t2, t3)
    residual_l = ccdt.compute_rhs_l(f, v, t2, t3, l2, l3)
    weights = ccdt.compute_configuration_weights(t2, t3, l2, l3, per_determinant=True)
    expected_rank_weights = np.zeros(4)
    expected_rank_weights[0] = (
        (physical_left @ reference) * (reference @ physical_right)
    ).real
    for rank, indices, excitation in projectors:
        ket = excitation @ reference
        np.testing.assert_allclose(
            residual_t[rank - 2][indices], ket @ action, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            residual_l[rank - 2][indices],
            left @ (hbar @ ket - excitation @ action),
            atol=1e-12,
            rtol=0,
        )
        weight = ((physical_left @ ket) * (ket @ physical_right)).real
        np.testing.assert_allclose(weights[rank][indices], weight, atol=1e-12, rtol=0)
        expected_rank_weights[rank] += weight
    np.testing.assert_allclose(weights[0], expected_rank_weights[0], atol=1e-12, rtol=0)
    assert weights[1].shape == (nvir, nocc)
    np.testing.assert_array_equal(weights[1], 0)
    rank_weights = ccdt.compute_configuration_weights(t2, t3, l2, l3)
    np.testing.assert_allclose(rank_weights, expected_rank_weights, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(rank_weights), 1, atol=1e-12, rtol=0)

    for residuals in (residual_t, residual_l):
        for rank, residual in enumerate(residuals, start=2):
            assert residual.shape == (nvir,) * rank + (nocc,) * rank
            for first in (0, rank):
                for axis in range(first, first + rank - 1):
                    np.testing.assert_allclose(
                        residual, -residual.swapaxes(axis, axis + 1), atol=1e-12, rtol=0
                    )

    gamma = ccdt.compute_one_rdm(t2, t3, l2, l3)
    density = ccdt.compute_two_rdm(t2, t3, l2, l3)
    np.testing.assert_allclose(gamma, expected_gamma, atol=1e-12, rtol=0)
    np.testing.assert_allclose(density, expected_density, atol=1e-12, rtol=0)
    assert np.max(abs(gamma[:nocc, nocc:])) > 1e-5
    np.testing.assert_allclose(np.trace(gamma), nocc, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        np.einsum("pqrq->pr", density), (nocc - 1) * gamma, atol=1e-12, rtol=0
    )


def test_ccdt_matches_ccsdt_at_zero_singles(trial):
    _, v, f, (t1, t2, t3), (l1, l2, l3) = trial
    t, lam = (np.zeros_like(t1), t2, t3), (np.zeros_like(l1), l2, l3)
    for actual, references in (
        (
            ccdt.compute_rhs_t(f, v, t2, t3),
            (ccsdt.compute_rhs_t(f, v, *t), ccsdt.compute_rhs_t_optimized(f, v, *t)),
        ),
        (
            ccdt.compute_rhs_l(f, v, t2, t3, l2, l3),
            (
                ccsdt.compute_rhs_l(f, v, *t, *lam),
                ccsdt.compute_rhs_l_optimized(f, v, *t, *lam),
            ),
        ),
    ):
        for reference in references:
            for actual_rank, reference_rank in zip(actual, reference[1:], strict=True):
                np.testing.assert_allclose(
                    actual_rank, reference_rank, atol=1e-12, rtol=0
                )
    for property_name in ("compute_one_rdm", "compute_two_rdm"):
        for normal_ordered in (False, True):
            np.testing.assert_allclose(
                getattr(ccdt, property_name)(
                    t2, t3, l2, l3, normal_ordered=normal_ordered
                ),
                getattr(ccsdt, property_name)(*t, *lam, normal_ordered=normal_ordered),
                atol=1e-12,
                rtol=0,
            )


def test_ccdt_left_residuals_differentiate_lagrangian(trial):
    h, v, f, (_, t2, t3), (_, l2, l3) = trial

    def lagrangian(doubles, triples):
        r2, r3 = ccdt.compute_rhs_t(f, v, doubles, triples)
        return (
            ccdt.compute_correlation_energy(f, v, doubles)
            + np.sum(l2 * r2) / 4
            + np.sum(l3 * r3) / 36
        )

    rng = np.random.default_rng(151)
    nvir, _, nocc, _ = t2.shape
    e_ref = np.trace(h[:nocc, :nocc]) + 0.5 * np.einsum(
        "ijij->", v[:nocc, :nocc, :nocc, :nocc]
    )
    gamma = ccdt.compute_one_rdm(t2, t3, l2, l3)
    density = ccdt.compute_two_rdm(t2, t3, l2, l3)
    density_energy = np.einsum("pq,pq->", h, gamma) + 0.25 * np.einsum(
        "pqrs,pqrs->", v, density
    )
    np.testing.assert_allclose(
        density_energy, e_ref + lagrangian(t2, t3), atol=1e-12, rtol=0
    )

    left = ccdt.compute_rhs_l(f, v, t2, t3, l2, l3)
    step = 1e-5
    for axis, rank, multiplicity in ((0, 2, 4), (1, 3, 36)):
        direction = _sample_amplitudes(rng, nvir, nocc, rank)
        positive, negative = [t2, t3], [t2, t3]
        positive[axis] = positive[axis] + step * direction
        negative[axis] = negative[axis] - step * direction
        numerical = (lagrangian(*positive) - lagrangian(*negative)) / (2 * step)
        expected = np.sum(left[axis] * direction) / multiplicity
        np.testing.assert_allclose(numerical, expected, atol=2e-10, rtol=0)


@pytest.mark.parametrize("nocc", [2, 4])
def test_ccdt_reduces_to_ccd_without_triples(trial, nocc):
    h, v, _, (t1, _, _), _ = trial
    nvir, source_nocc = t1.shape
    orbitals = np.r_[0:nocc, source_nocc : source_nocc + nvir]
    h, v = (
        h[np.ix_(orbitals, orbitals)],
        v[np.ix_(orbitals, orbitals, orbitals, orbitals)],
    )
    f = h + np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    rng = np.random.default_rng(339)
    t2, l2 = (_sample_amplitudes(rng, nvir, nocc, 2) for _ in range(2))
    t3 = np.zeros((nvir,) * 3 + (nocc,) * 3, dtype=t2.dtype)
    r2, r3 = ccdt.compute_rhs_t(f, v, t2, t3)
    s2, s3 = ccdt.compute_rhs_l(f, v, t2, t3, l2, t3)
    np.testing.assert_allclose(r2, ccd.compute_rhs_t(f, v, t2), atol=1e-12, rtol=0)
    np.testing.assert_allclose(s2, ccd.compute_rhs_l(f, v, t2, l2), atol=1e-12, rtol=0)
    if nocc == 2:
        np.testing.assert_allclose(r3, 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(s3, 0, atol=1e-12, rtol=0)
    else:
        # Triples can have a source term at zero triples amplitudes.
        assert np.max(abs(r3)) > 1e-5
    for name in ("compute_one_rdm", "compute_two_rdm"):
        for normal_ordered in (False, True):
            np.testing.assert_allclose(
                getattr(ccdt, name)(t2, t3, l2, t3, normal_ordered=normal_ordered),
                getattr(ccd, name)(t2, l2, normal_ordered=normal_ordered),
                atol=1e-12,
                rtol=0,
            )
    np.testing.assert_allclose(
        ccdt.compute_configuration_weights(t2, t3, l2, t3),
        (*ccd.compute_configuration_weights(t2, l2), 0),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("promote", [False, True])
def test_ccdt_four_virtual_action_matches_dense(trial, promote):
    _, v, f, (t1, t2, t3), (_, l2, l3) = trial
    nvir, nocc = t1.shape
    vir = slice(nocc, None)
    bare = v[vir, vir, vir, vir].copy()
    if promote:
        f, t2, t3, l2, l3 = (a.real.copy() for a in (f, t2, t3, l2, l3))
        blocks = _orbital_blocks(v.real, nocc, include_vvvv=False)
        dense = v.real.astype(complex)
        dense[vir, vir, vir, vir] = bare
    else:
        blocks = _orbital_blocks(v, nocc, include_vvvv=False)
        dense = v

    calls = []

    def action(pairs, *, transpose):
        assert pairs.ndim == 4 and pairs.shape[:2] == (nvir, nvir)
        calls.append(transpose)
        equation = "efab,efij->abij" if transpose else "abef,efij->abij"
        return np.einsum(equation, bare, pairs, optimize=True)

    for rhs, amplitudes, transpose in (
        (ccdt.compute_rhs_t, (t2, t3), False),
        (ccdt.compute_rhs_l, (t2, t3, l2, l3), True),
    ):
        calls.clear()
        expected = rhs(f, dense, *amplitudes)
        actual = rhs(f, blocks, *amplitudes, four_virtual=action)
        assert set(calls) == {transpose}
        for ao_backed, dense_rank in zip(actual, expected, strict=True):
            assert ao_backed.dtype == dense_rank.dtype
            np.testing.assert_allclose(ao_backed, dense_rank, atol=1e-12, rtol=0)
