"""Validate numerical spin-orbital CCSDT against determinant algebra."""

from itertools import combinations, permutations, product
from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.spin_orbital import ccsd, ccsdt
from tests.symbolic.closed_shell.determinant_oracle import apply_fermion_sequence


def _sample(rng, shape):
    return 0.1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _signed_permutations(rank):
    return tuple(
        (order, (-1) ** sum(p > q for p, q in combinations(order, 2)))
        for order in permutations(range(rank))
    )


def _sample_amplitudes(rng, nvir, nocc, rank):
    amplitudes = np.zeros((nvir,) * rank + (nocc,) * rank, dtype=np.complex128)
    orders = _signed_permutations(rank)
    for upper, lower in product(
        combinations(range(nvir), rank), combinations(range(nocc), rank)
    ):
        value = _sample(rng, ())
        for (virtual_order, vs), (occupied_order, os) in product(orders, repeat=2):
            indices = tuple(upper[p] for p in virtual_order) + tuple(
                lower[q] for q in occupied_order
            )
            amplitudes[indices] = vs * os * value
    return amplitudes


@pytest.fixture(scope="module")
def trial():
    rng = np.random.default_rng(1073)
    nocc = nvir = 4
    norb = nocc + nvir
    # No pair Hermiticity is imposed, so an accidental adjoint is detectable.
    h = _sample(rng, (norb, norb))
    v = _sample(rng, (norb,) * 4)
    v = v - v.swapaxes(0, 1)
    v = v - v.swapaxes(2, 3)
    f = h + np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    t, lam = (
        tuple(_sample_amplitudes(rng, nvir, nocc, rank) for rank in (1, 2, 3))
        for _ in range(2)
    )
    return h, v, f, t, lam


def _determinant_space(nocc, nvir):
    basis = tuple(
        sum(1 << p for p in occupied)
        for occupied in combinations(range(nocc + nvir), nocc)
    )
    rows = {determinant: row for row, determinant in enumerate(basis)}
    reference = np.zeros(len(basis))
    reference[0] = 1

    def operator(upper, lower):
        sequence = tuple(("create", p) for p in upper) + tuple(
            ("annihilate", q) for q in reversed(lower)
        )
        matrix = np.zeros((len(basis),) * 2)
        for column, determinant in enumerate(basis):
            for target, phase in apply_fermion_sequence(
                {determinant: 1}, sequence
            ).items():
                matrix[rows[target], column] = phase.real
        return matrix

    return reference, operator


def _hamiltonian_and_densities(h, v, operator, left, right):
    norb = h.shape[0]
    matrix = np.zeros((left.size, right.size), dtype=complex)
    gamma = np.empty_like(h)
    density = np.zeros_like(v)
    for p, q in product(range(norb), repeat=2):
        one = operator((p,), (q,))
        matrix += h[p, q] * one
        gamma[p, q] = left @ one @ right
    for (p, q), (r, s) in product(combinations(range(norb), 2), repeat=2):
        two = operator((p, q), (r, s))
        matrix += v[p, q, r, s] * two
        value = left @ two @ right
        density[p, q, r, s] = density[q, p, s, r] = value
        density[q, p, r, s] = density[p, q, s, r] = -value
    return matrix, gamma, density


def test_ccsdt_against_determinants(trial):
    h, v, f, t, lam = trial
    nvir, nocc = t[0].shape
    reference, operator = _determinant_space(nocc, nvir)
    projectors = []
    cluster = np.zeros((reference.size,) * 2, dtype=complex)
    left = reference.astype(complex)
    for rank, (t_rank, l_rank) in enumerate(zip(t, lam, strict=True), start=1):
        for upper, lower in product(
            combinations(range(nvir), rank), combinations(range(nocc), rank)
        ):
            excitation = operator(tuple(nocc + a for a in upper), lower)
            projectors.append((rank - 1, upper + lower, excitation))
            cluster += t_rank[upper + lower] * excitation
            left += l_rank[upper + lower] * (excitation @ reference)

    e_t, e_minus_t = expm(cluster), expm(-cluster)
    physical_left, physical_right = left @ e_minus_t, e_t @ reference
    np.testing.assert_allclose(physical_left @ physical_right, 1, atol=1e-12)
    matrix, expected_gamma, expected_density = _hamiltonian_and_densities(
        h, v, operator, physical_left, physical_right
    )
    e_ref = reference @ matrix @ reference
    hbar = e_minus_t @ (matrix - e_ref * np.eye(reference.size)) @ e_t
    action = hbar @ reference

    energy = ccsdt.compute_correlation_energy(f, v, *t[:2])
    np.testing.assert_allclose(
        ccsdt.compute_correlation_energy(f, v, *t), energy, atol=1e-12
    )
    np.testing.assert_allclose(energy, reference @ action, atol=1e-12)
    residual_t = ccsdt.compute_rhs_t(f, v, *t)
    residual_l = ccsdt.compute_rhs_l(f, v, *t, *lam)
    for rank, indices, excitation in projectors:
        ket = excitation @ reference
        np.testing.assert_allclose(residual_t[rank][indices], ket @ action, atol=1e-12)
        np.testing.assert_allclose(
            residual_l[rank][indices],
            left @ (hbar @ ket - excitation @ action),
            atol=1e-12,
        )
    for residuals in (residual_t, residual_l):
        for rank, residual in enumerate(residuals, start=1):
            assert residual.shape == t[rank - 1].shape
            for start in (0, rank):
                for axis in range(start, start + rank - 1):
                    np.testing.assert_allclose(
                        residual, -residual.swapaxes(axis, axis + 1), atol=1e-12
                    )

    gamma = ccsdt.compute_one_rdm(*t, *lam)
    density = ccsdt.compute_two_rdm(*t, *lam)
    np.testing.assert_allclose(gamma, expected_gamma, atol=1e-12)
    np.testing.assert_allclose(density, expected_density, atol=1e-12)
    np.testing.assert_allclose(np.trace(gamma), nocc, atol=1e-12)
    np.testing.assert_allclose(
        np.einsum("pqrq->pr", density), (nocc - 1) * gamma, atol=1e-12
    )

    d = np.diag([1] * nocc + [0] * nvir)
    reference_pair = np.einsum("pr,qs->pqrs", d, d)
    reference_pair = reference_pair - reference_pair.swapaxes(2, 3)
    cross = np.einsum("pr,qs->pqrs", d, expected_gamma)
    cross = cross - cross.swapaxes(2, 3)
    cross = cross - cross.swapaxes(0, 1)
    normal_gamma = ccsdt.compute_one_rdm(*t, *lam, normal_ordered=True)
    normal_density = ccsdt.compute_two_rdm(*t, *lam, normal_ordered=True)
    np.testing.assert_allclose(normal_gamma, expected_gamma - d, atol=1e-12)
    np.testing.assert_allclose(
        normal_density, expected_density - cross + reference_pair, atol=1e-12
    )

    lagrangian = energy + sum(
        np.sum(l_rank * r_rank) / factorial(rank) ** 2
        for rank, (l_rank, r_rank) in enumerate(zip(lam, residual_t, strict=True), 1)
    )
    full_energy = np.einsum("pq,pq->", h, gamma) + 0.25 * np.einsum(
        "pqrs,pqrs->", v, density
    )
    normal_energy = np.einsum("pq,pq->", f, normal_gamma) + 0.25 * np.einsum(
        "pqrs,pqrs->", v, normal_density
    )
    np.testing.assert_allclose(full_energy, physical_left @ matrix @ physical_right)
    np.testing.assert_allclose(full_energy, e_ref + lagrangian, atol=1e-12)
    np.testing.assert_allclose(normal_energy, lagrangian, atol=1e-12)


def test_ccsdt_ccsd_limit(trial):
    _, v, f, (t1, t2, t3), (l1, l2, l3) = trial
    t3, l3 = np.zeros_like(t3), np.zeros_like(l3)
    for actual, expected in (
        (ccsdt.compute_rhs_t(f, v, t1, t2, t3)[:2], ccsd.compute_rhs_t(f, v, t1, t2)),
        (
            ccsdt.compute_rhs_l(f, v, t1, t2, t3, l1, l2, l3)[:2],
            ccsd.compute_rhs_l(f, v, t1, t2, l1, l2),
        ),
    ):
        for lhs, rhs in zip(actual, expected, strict=True):
            np.testing.assert_allclose(lhs, rhs, atol=1e-12)
    for normal_ordered in (False, True):
        for kernel in ("compute_one_rdm", "compute_two_rdm"):
            np.testing.assert_allclose(
                getattr(ccsdt, kernel)(
                    t1, t2, t3, l1, l2, l3, normal_ordered=normal_ordered
                ),
                getattr(ccsd, kernel)(t1, t2, l1, l2, normal_ordered=normal_ordered),
                atol=1e-12,
            )


def test_ccsdt_four_virtual_action():
    rng = np.random.default_rng(790)
    nocc, nvir, nao = 3, 4, 9
    norb = nocc + nvir
    coeff, _ = np.linalg.qr(_sample(rng, (nao, norb)))
    ao = _sample(rng, (nao,) * 4)
    ao = ao - ao.swapaxes(0, 1)
    ao = ao - ao.swapaxes(2, 3)
    # No pair-Hermiticity assumption, so transposition and adjunction differ.
    mo = np.einsum(
        "mp,nq,mnrs,ru,sv->pquv",
        coeff.conj(),
        coeff.conj(),
        ao,
        coeff,
        coeff,
        optimize=True,
    )
    f = _sample(rng, (norb, norb))
    t, lam = (
        tuple(_sample_amplitudes(rng, nvir, nocc, rank) for rank in (1, 2, 3))
        for _ in range(2)
    )
    orbital_slices = {"o": slice(nocc), "v": slice(nocc, None)}
    blocks = {
        first + second: mo[tuple(orbital_slices[key] for key in first + second)]
        for first, second in product(("oo", "ov", "vv"), repeat=2)
        if first + second != "vvvv"
    }

    calls = []

    def ao_action(pairs, *, transpose):
        calls.append(transpose)
        assert 0 < pairs.shape[0] <= 2
        assert pairs.shape[1:] == (nao, nao)
        # The transpose swaps pair roles algebraically for arbitrary complex AO data.
        equation = "pqrs,bpq->brs" if transpose else "pqrs,brs->bpq"
        return np.einsum(equation, ao, pairs, optimize=True)

    four_virtual = ccsd.ao_four_virtual(coeff[:, nocc:], ao_action, batch_size=2)
    for rhs, amplitudes, transpose in (
        (ccsdt.compute_rhs_t, t, False),
        (ccsdt.compute_rhs_l, (*t, *lam), True),
    ):
        calls.clear()
        expected = rhs(f, mo, *amplitudes)
        actual = rhs(f, blocks, *amplitudes, four_virtual=four_virtual)
        assert set(calls) == {transpose}
        for dense, ao_backed in zip(expected, actual, strict=True):
            np.testing.assert_allclose(ao_backed, dense, atol=1e-12, rtol=1e-12)
