"""Check expanded RCCSDT and RCCDT equations against determinant algebra."""

from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.symbolic.closed_shell import (
    Delta,
    Expression,
    FOCK,
    OrbitalDimension,
    OrbitalSpace,
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    Tensor,
    derive_rccsd_left,
    derive_rccsd_right,
    matthews_metric,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt import (
    derive_rccsdt_left,
    derive_rccsdt_right,
)
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import RCCSDT_LAMBDA3, RCCSDT_T3
from tests.symbolic.closed_shell.test_rccsd_determinants import _operator_matrices
from tests.symbolic.closed_shell.test_rccsdt_manifold import _column_symmetric_trial, _metric_action


_RIGHT_SYMBOLS = (RCCSD_T1, RCCSD_T2, RCCSDT_T3)
_LEFT_SYMBOLS = (RCCSD_LAMBDA1, RCCSD_LAMBDA2, RCCSDT_LAMBDA3)
_COMPONENTS = ("singles", "doubles", "triples")
_ORBITAL_CASES = (("ccsdt", "ccsd", (1, 2, 3)), ("ccdt", "ccd", (2, 3)))


def _excitation_matrices(e, nocc, shape):
    rank = len(shape) // 2
    dimension = e.shape[-1]
    result = np.empty(shape + (dimension, dimension))
    for labels in np.ndindex(shape):
        operators = [e[nocc + a, i] for a, i in zip(labels[:rank], labels[rank:], strict=True)]
        action = operators[0]
        for operator in operators[1:]:
            action = action @ operator
        result[labels] = action
    return result


@pytest.fixture(scope="module")
def trial():
    rng = np.random.default_rng(1034)
    nocc = nvir = 2
    norb = nocc + nvir

    def sample(shape):
        return 0.18 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    # Enforce electron-exchange symmetry only. General complex tensors expose
    # an accidental adjoint in the independent left-state calculation.
    f, u = sample((norb, norb)), sample((norb,) * 4)
    u = (u + u.transpose(1, 0, 3, 2)) / 2
    occupied_block = slice(nocc)
    h = (
        f
        - 2 * np.einsum("piqi->pq", u[:, occupied_block, :, occupied_block])
        + np.einsum("piiq->pq", u[:, occupied_block, occupied_block, :])
    )
    reference, e, e2 = _operator_matrices(norb, nocc)
    hamiltonian = np.einsum("pq,pqxy->xy", h, e) + 0.5 * np.einsum(
        "pqrs,pqrsxy->xy", u, e2
    )
    shapes = [(nvir,) * rank + (nocc,) * rank for rank in range(1, 4)]
    excitations = tuple(_excitation_matrices(e, nocc, shape) for shape in shapes)
    t, lam = (
        tuple(0.18 * _column_symmetric_trial(rng, shape) for shape in shapes)
        for _ in range(2)
    )
    return reference, hamiltonian, excitations, f, u, t, lam


def _determinant_residuals(reference, hamiltonian, excitations, t, lam, ranks):
    cluster = np.zeros_like(hamiltonian)
    left = reference.astype(hamiltonian.dtype)
    for rank in ranks:
        matrix = excitations[rank - 1]
        right_amplitudes = t[rank - 1]
        dual_amplitudes = _metric_action(
            lam[rank - 1], matthews_metric(rank).pseudoinverse[0]
        )
        for labels in np.ndindex(right_amplitudes.shape):
            excitation = matrix[labels]
            cluster += right_amplitudes[labels] * excitation / factorial(rank)
            left += dual_amplitudes[labels] * (excitation @ reference) / factorial(rank)

    hbar = expm(-cluster) @ hamiltonian @ expm(cluster)
    action = hbar @ reference
    right, multiplier = {}, {}
    for rank in ranks:
        matrix = excitations[rank - 1]
        ket = matrix @ reference
        raw_right = ket @ action
        right[rank] = _metric_action(raw_right, matthews_metric(rank).pseudoinverse[0])
        commutator = ket @ hbar.T - matrix @ action
        multiplier[rank] = commutator @ left
    return reference @ action, left @ action, right, multiplier


def _equation_arrays(e_ref, f, u, t, lam):
    arrays = {REFERENCE_ENERGY: e_ref, FOCK: f, TWO_ELECTRON: u}
    for rank, (right, left) in enumerate(zip(t, lam, strict=True), 1):
        arrays[_RIGHT_SYMBOLS[rank - 1]] = right
        left_axes = tuple(range(rank, 2 * rank)) + tuple(range(rank))
        arrays[_LEFT_SYMBOLS[rank - 1]] = left.transpose(left_axes)
    return arrays


def _evaluate(expression, external, arrays, nocc, nvir):
    dimensions = {OrbitalSpace.OCCUPIED: nocc, OrbitalSpace.VIRTUAL: nvir}
    blocks = {OrbitalSpace.OCCUPIED: slice(nocc), OrbitalSpace.VIRTUAL: slice(nocc, None)}
    result = np.zeros(tuple(dimensions[index.space] for index in external), dtype=complex)
    for term in expression:
        assert not term.operators
        coefficient = complex(term.coefficient.real, term.coefficient.imag)
        labels = {index: label for label, index in enumerate(dict.fromkeys(term.indices))}
        operands = []
        for factor in term.factors:
            if isinstance(factor, OrbitalDimension):
                coefficient *= dimensions[factor.space]
                continue
            if isinstance(factor, Delta):
                assert factor.left.space is factor.right.space
                value = np.eye(dimensions[factor.left.space])
            else:
                assert isinstance(factor, Tensor)
                assert not factor.conjugated
                value = arrays[factor.symbol]
                if factor.symbol in (FOCK, TWO_ELECTRON):
                    value = value[tuple(blocks[index.space] for index in factor.indices)]
            operands.extend((value, [labels[index] for index in factor.indices]))
        result += coefficient * np.einsum(*operands, [labels[index] for index in external])
    return result


@pytest.mark.parametrize("method,ranks", [(method, ranks) for method, _, ranks in _ORBITAL_CASES])
def test_rccsdt_residuals_against_determinant_exponentials(trial, method, ranks):
    reference, hamiltonian, excitations, f, u, t, lam = trial
    nvir, nocc = t[0].shape
    e_ref = reference @ hamiltonian @ reference
    right, left = derive_rccsdt_right(method), derive_rccsdt_left(method)
    for zero_triples in (False, True):
        t_trial, lam_trial = t, lam
        if zero_triples:
            t_trial = (*t[:2], np.zeros_like(t[2]))
            lam_trial = (*lam[:2], np.zeros_like(lam[2]))
        arrays = _equation_arrays(e_ref, f, u, t_trial, lam_trial)
        expected_energy, expected_lagrangian, expected_right, expected_left = (
            _determinant_residuals(reference, hamiltonian, excitations, t_trial, lam_trial, ranks)
        )
        np.testing.assert_allclose(
            _evaluate(right.energy, (), arrays, nocc, nvir), expected_energy, atol=2e-12
        )
        np.testing.assert_allclose(
            _evaluate(left.lagrangian, (), arrays, nocc, nvir), expected_lagrangian, atol=2e-12
        )
        for rank in ranks:
            external = tuple(map(virtual, "abc"[:rank])) + tuple(map(occupied, "ijk"[:rank]))
            component = _COMPONENTS[rank - 1]
            for derived, expected in ((right, expected_right), (left, expected_left)):
                np.testing.assert_allclose(
                    _evaluate(getattr(derived, component), external, arrays, nocc, nvir),
                    expected[rank],
                    atol=2e-12,
                    rtol=2e-12,
                )
        if zero_triples:
            assert np.linalg.norm(expected_right[3]) > 1e-5
            assert np.linalg.norm(expected_left[3]) > 1e-5


def _without_amplitudes(expression, excluded):
    return Expression(
        tuple(
            term
            for term in expression
            if not any(
                isinstance(factor, Tensor) and factor.symbol in excluded
                for factor in term.factors
            )
        )
    )


@pytest.mark.parametrize("method,lower,ranks", _ORBITAL_CASES)
def test_rccsdt_lower_rank_limit_is_exact(method, lower, ranks):
    excluded = (RCCSDT_T3, RCCSDT_LAMBDA3)
    for expanded, reference, scalar in (
        (derive_rccsdt_right(method), derive_rccsd_right(lower), "energy"),
        (derive_rccsdt_left(method), derive_rccsd_left(lower), "lagrangian"),
    ):
        for component in (scalar, *(_COMPONENTS[rank - 1] for rank in ranks if rank < 3)):
            actual = _without_amplitudes(getattr(expanded, component), excluded)
            assert actual == getattr(reference, component)


def test_rccdt_is_the_exact_zero_singles_specialization():
    excluded = (RCCSD_T1, RCCSD_LAMBDA1)
    for full, doubles_triples, scalar in (
        (derive_rccsdt_right("ccsdt"), derive_rccsdt_right("ccdt"), "energy"),
        (derive_rccsdt_left("ccsdt"), derive_rccsdt_left("ccdt"), "lagrangian"),
    ):
        assert doubles_triples.singles is None
        for component in (scalar, "doubles", "triples"):
            assert _without_amplitudes(getattr(full, component), excluded) == getattr(
                doubles_triples, component
            )
