"""Validate RCCSDT and RCCDT density blocks using determinant matrices."""

from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.closed_shell import ccd, ccsd
from manybody_lib.symbolic.closed_shell import (
    Expression,
    OrbitalDimension,
    OrbitalSpace,
    RCCSD_LAMBDA1,
    RCCSD_T1,
    Term,
    matthews_metric,
    occupied,
    permute_expression,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt_rdms import derive_rccsdt_rdms
from tests.symbolic.closed_shell.test_rccsd_determinants import _operator_matrices
from tests.symbolic.closed_shell.test_rccsdt_equations import (
    _equation_arrays,
    _evaluate,
    _without_amplitudes,
    trial,
)
from tests.symbolic.closed_shell.test_rccsdt_manifold import _metric_action


_METHODS = ("ccsdt", "ccdt")
_ATOL = 2e-12


@pytest.fixture(scope="module")
def determinant_density_operators(trial):
    reference, _, _, _, _, amplitudes, _ = trial
    nvir, nocc = amplitudes[0].shape
    density_reference, one, two = _operator_matrices(nvir + nocc, nocc)
    np.testing.assert_array_equal(density_reference, reference)
    return one, two


def _determinant_states(reference, excitations, t, lam, ranks):
    cluster = np.zeros_like(excitations[0][0, 0], dtype=complex)
    left = reference.astype(complex)
    for rank in ranks:
        matrix = excitations[rank - 1]
        amplitudes = t[rank - 1]
        dual = _metric_action(lam[rank - 1], matthews_metric(rank).pseudoinverse[0])
        cluster += np.tensordot(amplitudes, matrix, axes=2 * rank) / factorial(rank)
        left += np.tensordot(dual, matrix @ reference, axes=2 * rank) / factorial(rank)
    return left @ expm(-cluster), expm(cluster) @ reference


def _assemble_densities(densities, arrays, nocc, nvir):
    n = nocc + nvir
    slots = {OrbitalSpace.OCCUPIED: slice(nocc), OrbitalSpace.VIRTUAL: slice(nocc, n)}
    one = np.full((n,) * 2, np.nan, dtype=complex)
    two = np.full((n,) * 4, np.nan, dtype=complex)
    for block in densities.one_body:
        slices = tuple(slots[index.space] for index in block.indices)
        one[slices] = _evaluate(block.expression, block.indices, arrays, nocc, nvir)
    for block in densities.two_body:
        p, q, r, s = (slots[index.space] for index in block.indices)
        values = _evaluate(block.expression, block.indices, arrays, nocc, nvir)
        two[p, q, r, s] = values
        if (p, q, r, s) != (q, p, s, r):
            two[q, p, s, r] = values.transpose(1, 0, 3, 2)
    assert np.isfinite(one).all() and np.isfinite(two).all()
    return one, two


def _normal_ordered_reference(one, two, occupied):
    density = one - 2 * occupied
    two_reference = 4 * np.einsum("pr,qs->pqrs", occupied, occupied)
    two_reference -= 2 * np.einsum("ps,qr->pqrs", occupied, occupied)
    one_body_shift = (
        2 * np.einsum("pr,qs->pqrs", occupied, density)
        + 2 * np.einsum("qs,pr->pqrs", occupied, density)
        - np.einsum("ps,qr->pqrs", occupied, density)
        - np.einsum("qr,ps->pqrs", occupied, density)
    )
    return density, two - two_reference - one_body_shift


@pytest.mark.parametrize("method", _METHODS)
def test_rccsdt_density_blocks_against_determinant_exponentials(
    trial, determinant_density_operators, method
):
    reference, hamiltonian, excitations, f, u, t, lam = trial
    nvir, nocc = t[0].shape
    ranks = (1, 2, 3) if method == "ccsdt" else (2, 3)
    e_ref = reference @ hamiltonian @ reference
    arrays = _equation_arrays(e_ref, f, u, t, lam)
    bra, ket = _determinant_states(reference, excitations, t, lam, ranks)
    np.testing.assert_allclose(bra @ ket, 1, atol=_ATOL, rtol=0)
    lagrangian = bra @ hamiltonian @ ket
    one_op, two_op = determinant_density_operators
    expected_one = np.einsum("x,pqxy,y->pq", bra, one_op, ket)
    expected_two = np.einsum("x,pqrsxy,y->pqrs", bra, two_op, ket)
    assert not np.allclose(expected_one, expected_one.T.conj())

    densities = derive_rccsdt_rdms(method)
    assert len(densities.one_body) == 4
    assert len(densities.two_body) == 10
    one, two = _assemble_densities(densities, arrays, nocc, nvir)
    np.testing.assert_allclose(one, expected_one, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(two, expected_two, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(two, two.transpose(1, 0, 3, 2), atol=_ATOL, rtol=0)
    nelec = 2 * nocc
    np.testing.assert_allclose(np.trace(one), nelec, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(
        np.einsum("pqrq->pr", two), (nelec - 1) * one, atol=_ATOL, rtol=0
    )
    o = slice(nocc)
    h = f - 2 * np.einsum("piqi->pq", u[:, o, :, o]) + np.einsum(
        "piiq->pq", u[:, o, o, :]
    )
    np.testing.assert_allclose(
        np.sum(h * one) + 0.5 * np.sum(u * two), lagrangian, atol=_ATOL, rtol=0
    )

    projector = np.diag([1] * nocc + [0] * nvir)
    one_normal, two_normal = _assemble_densities(
        derive_rccsdt_rdms(method, normal_ordered=True), arrays, nocc, nvir
    )
    expected_one_normal, expected_two_normal = _normal_ordered_reference(
        expected_one, expected_two, projector
    )
    np.testing.assert_allclose(one_normal, expected_one_normal, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(two_normal, expected_two_normal, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(np.trace(one_normal), 0, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(
        e_ref + np.sum(f * one_normal) + 0.5 * np.sum(u * two_normal),
        lagrangian,
        atol=_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize("method,kernel", (("ccsdt", ccsd), ("ccdt", ccd)))
def test_rccsdt_densities_reduce_to_the_lower_rank_kernels(trial, method, kernel):
    reference, hamiltonian, _, f, u, t, lam = trial
    nvir, nocc = t[0].shape
    e_ref = reference @ hamiltonian @ reference
    t = (*t[:2], np.zeros_like(t[2]))
    lam = (*lam[:2], np.zeros_like(lam[2]))
    arrays = _equation_arrays(e_ref, f, u, t, lam)
    lower = (t[0], t[1], lam[0], lam[1]) if method == "ccsdt" else (t[1], lam[1])
    for normal_ordered in (False, True):
        densities = derive_rccsdt_rdms(method, normal_ordered=normal_ordered)
        one, two = _assemble_densities(densities, arrays, nocc, nvir)
        np.testing.assert_allclose(
            one,
            kernel.compute_one_rdm(*lower, normal_ordered=normal_ordered),
            atol=_ATOL,
            rtol=0,
        )
        np.testing.assert_allclose(
            two,
            kernel.compute_two_rdm(*lower, normal_ordered=normal_ordered),
            atol=_ATOL,
            rtol=0,
        )


def test_rccdt_densities_are_the_exact_zero_singles_specialization():
    singles = (RCCSD_T1, RCCSD_LAMBDA1)
    for normal_ordered in (False, True):
        ccsdt = derive_rccsdt_rdms("ccsdt", normal_ordered=normal_ordered)
        ccdt = derive_rccsdt_rdms("ccdt", normal_ordered=normal_ordered)
        for full, specialized in zip(
            (*ccsdt.one_body, *ccsdt.two_body), (*ccdt.one_body, *ccdt.two_body), strict=True
        ):
            assert full.label == specialized.label
            assert full.indices == specialized.indices
            assert _without_amplitudes(full.expression, singles) == specialized.expression


def _density_component(blocks, indices):
    spaces = tuple(index.space for index in indices)
    if len(indices) == 4 and spaces not in blocks:
        p, q, r, s = indices
        indices = (q, p, s, r)
        spaces = tuple(index.space for index in indices)
    block = blocks[spaces]
    return permute_expression(
        block.expression, dict(zip(block.indices, indices, strict=True))
    )


@pytest.mark.parametrize("method", _METHODS)
def test_rccsdt_density_contractions_are_symbolically_exact(method):
    densities = derive_rccsdt_rdms(method)
    one, two = (
        {tuple(index.space for index in block.indices): block for block in blocks}
        for blocks in (densities.one_body, densities.two_body)
    )
    occupied_count = OrbitalDimension(OrbitalSpace.OCCUPIED)
    trace_indices = occupied("w", dummy=True), virtual("w", dummy=True)
    trace = sum(
        (_density_component(one, (q, q)) for q in trace_indices),
        Expression.zero(),
    )
    assert trace == Expression.from_terms((Term(2, (occupied_count,)),))

    for block in densities.one_body:
        p, r = block.indices
        contracted = sum(
            (_density_component(two, (p, q, r, q)) for q in trace_indices),
            Expression.zero(),
        )
        # Multiply the 1-RDM by N - 1, where N = 2 times the occupied count.
        expected = Expression.from_terms(
            (
                *(
                    Term(2 * term.coefficient, (*term.factors, occupied_count))
                    for term in block.expression
                ),
                *(-block.expression),
            )
        )
        assert contracted == expected
