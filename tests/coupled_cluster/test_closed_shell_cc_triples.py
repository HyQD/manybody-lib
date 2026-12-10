"""Independent determinant and consistency checks of the expanded triples kernels."""

from math import factorial

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccd, ccdt, ccsd, ccsdt
from manybody_lib.symbolic.closed_shell import matthews_metric
from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial
from tests.symbolic.closed_shell.test_rccsdt_equations import (
    _determinant_residuals,
    trial,
)
from tests.symbolic.closed_shell.test_rccsdt_manifold import (
    _column_symmetric_trial,
    _metric_action,
)
from tests.symbolic.closed_shell.test_rccsdt_rdms import (
    _determinant_states,
    _normal_ordered_reference,
    determinant_density_operators,
)


_METHODS = ((ccsdt, ccsd, (1, 2, 3)), (ccdt, ccd, (2, 3)))
_ATOL = 2e-12


def _selected(amplitudes, ranks):
    return tuple(amplitudes[rank - 1] for rank in ranks)


def _assert_outputs_close(actual, expected, *, atol=_ATOL):
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, target, atol=atol, rtol=0)


def _densities(kernel, t, lam, *, normal_ordered=False):
    return (
        kernel.compute_one_rdm(*t, *lam, normal_ordered=normal_ordered),
        kernel.compute_two_rdm(*t, *lam, normal_ordered=normal_ordered),
    )


def _fock_shift(u, nocc):
    o = slice(nocc)
    return 2 * np.einsum("piqi->pq", u[:, o, :, o]) - np.einsum(
        "piiq->pq", u[:, o, o, :]
    )


def _reference_energy(h, u, nocc):
    o = slice(nocc)
    occupied = u[o, o, o, o]
    return (
        2 * np.trace(h[o, o])
        + 2 * np.einsum("ijij->", occupied)
        - np.einsum("ijji->", occupied)
    )


def _bilinear_blocks(lam, residual, ranks):
    return sum(
        np.sum(left * right) / factorial(rank)
        for left, right, rank in zip(lam, residual, ranks, strict=True)
    )


def _density_energy(h, u, one, two):
    return np.sum(h * one) + 0.5 * np.sum(u * two)


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
def test_expanded_triples_against_determinant_oracle(
    trial, determinant_density_operators, kernel, lower, ranks
):
    reference, hamiltonian, excitations, f, u, t, lam = trial
    t_active, lam_active = _selected(t, ranks), _selected(lam, ranks)
    energy, lagrangian, expected_right, expected_left = _determinant_residuals(
        reference, hamiltonian, excitations, t, lam, ranks
    )
    e_ref = reference @ hamiltonian @ reference

    right = kernel.compute_rhs_t(f, u, *t_active)
    left = kernel.compute_rhs_l(f, u, *t_active, *lam_active)
    correlation = kernel.compute_correlation_energy(f, u, *t_active)
    _assert_outputs_close(right, tuple(expected_right[rank] for rank in ranks))
    _assert_outputs_close(left, tuple(expected_left[rank] for rank in ranks))
    np.testing.assert_allclose(e_ref + correlation, energy, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(
        e_ref + correlation + _bilinear_blocks(lam_active, right, ranks),
        lagrangian,
        atol=_ATOL,
        rtol=0,
    )

    bra, ket = _determinant_states(reference, excitations, t, lam, ranks)
    one_op, two_op = determinant_density_operators
    expected_density = (
        np.einsum("x,pqxy,y->pq", bra, one_op, ket),
        np.einsum("x,pqrsxy,y->pqrs", bra, two_op, ket),
    )
    nvir, nocc = t[0].shape
    one, two = _densities(kernel, t_active, lam_active)
    _assert_outputs_close((one, two), expected_density)
    np.testing.assert_allclose(np.trace(one), 2 * nocc, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(
        np.einsum("pqrq->pr", two), (2 * nocc - 1) * one, atol=_ATOL, rtol=0
    )
    h = f - _fock_shift(u, nocc)
    np.testing.assert_allclose(_density_energy(h, u, one, two), lagrangian, atol=_ATOL)

    occupied = np.diag([1] * nocc + [0] * nvir)
    expected_normal = _normal_ordered_reference(*expected_density, occupied)
    actual_normal = _densities(kernel, t_active, lam_active, normal_ordered=True)
    _assert_outputs_close(actual_normal, expected_normal)
    np.testing.assert_allclose(
        e_ref + _density_energy(f, u, *actual_normal), lagrangian, atol=_ATOL
    )


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
def test_expanded_triples_lower_rank_limit(trial, kernel, lower, ranks):
    _, _, _, f, u, t, lam = trial
    t = _selected((*t[:2], np.zeros_like(t[2])), ranks)
    lam = _selected((*lam[:2], np.zeros_like(lam[2])), ranks)
    right = kernel.compute_rhs_t(f, u, *t)
    left = kernel.compute_rhs_l(f, u, *t, *lam)
    expected_right = lower.compute_rhs_t(f, u, *t[:-1])
    expected_left = lower.compute_rhs_l(f, u, *t[:-1], *lam[:-1])
    if len(ranks) == 2:
        expected_right = (expected_right,)
        expected_left = (expected_left,)
    _assert_outputs_close(right[:-1], expected_right)
    _assert_outputs_close(left[:-1], expected_left)
    assert np.linalg.norm(right[-1]) > 1e-5
    assert np.linalg.norm(left[-1]) > 1e-5
    np.testing.assert_allclose(
        kernel.compute_correlation_energy(f, u, *t),
        lower.compute_correlation_energy(f, u, *t[:-1]),
        atol=_ATOL,
        rtol=0,
    )
    for normal_ordered in (False, True):
        _assert_outputs_close(
            _densities(kernel, t, lam, normal_ordered=normal_ordered),
            _densities(lower, t[:-1], lam[:-1], normal_ordered=normal_ordered),
        )


def test_rccdt_is_zero_singles_rccsdt(trial):
    _, _, _, f, u, t, lam = trial
    t = (np.zeros_like(t[0]), *t[1:])
    lam = (np.zeros_like(lam[0]), *lam[1:])
    _assert_outputs_close(
        ccdt.compute_rhs_t(f, u, *t[1:]), ccsdt.compute_rhs_t(f, u, *t)[1:]
    )
    _assert_outputs_close(
        ccdt.compute_rhs_l(f, u, *t[1:], *lam[1:]),
        ccsdt.compute_rhs_l(f, u, *t, *lam)[1:],
    )
    np.testing.assert_allclose(
        ccdt.compute_correlation_energy(f, u, *t[1:]),
        ccsdt.compute_correlation_energy(f, u, *t),
        atol=_ATOL,
        rtol=0,
    )
    for normal_ordered in (False, True):
        _assert_outputs_close(
            _densities(ccdt, t[1:], lam[1:], normal_ordered=normal_ordered),
            _densities(ccsdt, t, lam, normal_ordered=normal_ordered),
        )


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
@pytest.mark.parametrize("nocc,nvir", ((0, 2), (2, 0)))
def test_expanded_triples_empty_orbital_spaces(kernel, lower, ranks, nocc, nvir):
    n = nocc + nvir
    f, u = np.zeros((n, n)), np.zeros((n,) * 4)
    amplitudes = tuple(np.zeros((nvir,) * rank + (nocc,) * rank) for rank in ranks)
    right = kernel.compute_rhs_t(f, u, *amplitudes)
    left = kernel.compute_rhs_l(f, u, *amplitudes, *amplitudes)
    for residuals in (right, left):
        for residual, amplitude in zip(residuals, amplitudes, strict=True):
            assert residual.shape == amplitude.shape
    assert kernel.compute_correlation_energy(f, u, *amplitudes) == 0
    projector = np.diag([1] * nocc + [0] * nvir)
    reference_two = (
        4 * np.einsum("pr,qs->pqrs", projector, projector)
        - 2 * np.einsum("ps,qr->pqrs", projector, projector)
    )
    _assert_outputs_close(
        _densities(kernel, amplitudes, amplitudes), (2 * projector, reference_two)
    )
    _assert_outputs_close(
        _densities(kernel, amplitudes, amplitudes, normal_ordered=True),
        (np.zeros((n, n)), np.zeros((n,) * 4)),
    )


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
def test_expanded_triples_ignore_matthews_null_shifts(trial, kernel, lower, ranks):
    _, _, _, f, u, t, lam = trial
    t, lam = _selected(t, ranks), _selected(lam, ranks)
    rng = np.random.default_rng(7211)
    null_weights = matthews_metric(3).null_projector[0]
    t_null, l_null = (
        _metric_action(_column_symmetric_trial(rng, t[-1].shape), null_weights)
        for _ in range(2)
    )
    assert np.linalg.norm(t_null) > 1e-3
    assert np.linalg.norm(l_null) > 1e-3
    shifted_t = (*t[:-1], t[-1] + t_null)
    shifted_l = (*lam[:-1], lam[-1] + l_null)
    _assert_outputs_close(
        kernel.compute_rhs_t(f, u, *shifted_t), kernel.compute_rhs_t(f, u, *t)
    )
    _assert_outputs_close(
        kernel.compute_rhs_l(f, u, *shifted_t, *shifted_l),
        kernel.compute_rhs_l(f, u, *t, *lam),
    )
    _assert_outputs_close(
        _densities(kernel, shifted_t, shifted_l), _densities(kernel, t, lam)
    )


def _rotate(array, matrices):
    for axis, matrix in enumerate(matrices):
        array = np.moveaxis(np.tensordot(matrix, array, axes=(1, axis)), 0, axis)
    return array


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
def test_expanded_triples_complex_orbital_covariance(trial, kernel, lower, ranks):
    _, _, _, f, u, t, lam = trial
    nvir, nocc = t[0].shape
    t, lam = _selected(t, ranks), _selected(lam, ranks)
    rng = np.random.default_rng(6620)

    def unitary(size):
        seed = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        return np.linalg.qr(seed)[0]

    occupied, virtual = unitary(nocc), unitary(nvir)
    orbital_rotation = np.zeros(f.shape, dtype=complex)
    orbital_rotation[:nocc, :nocc] = occupied
    orbital_rotation[nocc:, nocc:] = virtual

    right_slots = tuple(
        (virtual.conj().T,) * rank + (occupied.T,) * rank for rank in ranks
    )
    left_slots = tuple(
        (virtual.T,) * rank + (occupied.conj().T,) * rank for rank in ranks
    )
    f_slots = (orbital_rotation.conj().T, orbital_rotation.T)
    u_slots = (f_slots[0],) * 2 + (f_slots[1],) * 2
    transformed_f, transformed_u = _rotate(f, f_slots), _rotate(u, u_slots)
    transformed_t = tuple(_rotate(value, slots) for value, slots in zip(t, right_slots))
    transformed_l = tuple(_rotate(value, slots) for value, slots in zip(lam, left_slots))
    right = kernel.compute_rhs_t(f, u, *t)
    left = kernel.compute_rhs_l(f, u, *t, *lam)

    _assert_outputs_close(
        kernel.compute_rhs_t(transformed_f, transformed_u, *transformed_t),
        tuple(_rotate(value, slots) for value, slots in zip(right, right_slots)),
    )
    _assert_outputs_close(
        kernel.compute_rhs_l(
            transformed_f, transformed_u, *transformed_t, *transformed_l
        ),
        tuple(_rotate(value, slots) for value, slots in zip(left, left_slots)),
    )
    np.testing.assert_allclose(
        kernel.compute_correlation_energy(transformed_f, transformed_u, *transformed_t),
        kernel.compute_correlation_energy(f, u, *t),
        atol=_ATOL,
        rtol=0,
    )
    one, two = _densities(kernel, t, lam)
    one_slots = (f_slots[1], f_slots[0])
    two_slots = (one_slots[0],) * 2 + (one_slots[1],) * 2
    _assert_outputs_close(
        _densities(kernel, transformed_t, transformed_l),
        (_rotate(one, one_slots), _rotate(two, two_slots)),
    )


def _directional_difference(function):
    def central(step):
        return (function(step) - function(-step)) / (2 * step)

    step = 1e-4
    return (4 * central(step / 2) - central(step)) / 3


@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
def test_expanded_triples_lagrangian_directional_derivatives(
    trial, kernel, lower, ranks
):
    _, _, _, f, u, t, lam = trial
    nocc = t[0].shape[1]
    t, lam = _selected(t, ranks), _selected(lam, ranks)
    rng = np.random.default_rng(7721)

    def physical_direction(values):
        deltas = tuple(
            0.1 * _column_symmetric_trial(rng, value.shape) for value in values
        )
        physical = matthews_metric(3).physical_projector[0]
        return (*deltas[:-1], _metric_action(deltas[-1], physical))

    def perturb(values, deltas, step):
        return tuple(value + step * delta for value, delta in zip(values, deltas))

    def lagrangian(f, u, t, lam):
        energy = kernel.compute_correlation_energy(f, u, *t)
        right = kernel.compute_rhs_t(f, u, *t)
        return energy + _bilinear_blocks(lam, right, ranks)

    dt, dl = physical_direction(t), physical_direction(lam)
    right = kernel.compute_rhs_t(f, u, *t)
    left = kernel.compute_rhs_l(f, u, *t, *lam)
    checks = [
        (
            lambda step: lagrangian(f, u, perturb(t, dt, step), lam),
            _bilinear_blocks(left, dt, ranks),
        ),
        (
            lambda step: lagrangian(f, u, t, perturb(lam, dl, step)),
            _bilinear_blocks(dl, right, ranks),
        ),
    ]

    h = f - _fock_shift(u, nocc)
    dh = 0.1 * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))
    du = 0.1 * (rng.normal(size=u.shape) + 1j * rng.normal(size=u.shape))
    du = (du + du.transpose(1, 0, 3, 2)) / 2

    def bare_lagrangian(h, u):
        reference = _reference_energy(h, u, nocc)
        return reference + lagrangian(h + _fock_shift(u, nocc), u, t, lam)

    one, two = _densities(kernel, t, lam)
    checks += [
        (lambda step: bare_lagrangian(h + step * dh, u), np.sum(dh * one)),
        (lambda step: bare_lagrangian(h, u + step * du), 0.5 * np.sum(du * two)),
    ]
    for evaluate, expected in checks:
        np.testing.assert_allclose(
            _directional_difference(evaluate), expected, atol=2e-9, rtol=2e-8
        )



@pytest.mark.parametrize("kernel,lower,ranks", _METHODS, ids=("ccsdt", "ccdt"))
@pytest.mark.parametrize("nocc,nvir", ((1, 3), (3, 1)))
def test_pauli_empty_triples_space(kernel, lower, ranks, nocc, nvir):
    # A single occupied or virtual spatial orbital supplies only two spins.
    # The nonempty triples arrays in this case are entirely in the null space.
    f, u, t1, t2, l1, l2 = _trial(np.complex128, nocc=nocc, nvir=nvir)
    rng = np.random.default_rng(110)
    shape = (nvir,) * 3 + (nocc,) * 3
    t3, l3 = (0.1 * _column_symmetric_trial(rng, shape) for _ in range(2))
    assert np.linalg.norm(t3) > 0 and np.linalg.norm(l3) > 0
    t, lam = _selected((t1, t2, t3), ranks), _selected((l1, l2, l3), ranks)
    zero_t = (*t[:-1], np.zeros_like(t[-1]))
    zero_l = (*lam[:-1], np.zeros_like(lam[-1]))
    right = kernel.compute_rhs_t(f, u, *t)
    left = kernel.compute_rhs_l(f, u, *t, *lam)
    np.testing.assert_allclose(right[-1], 0, atol=_ATOL, rtol=0)
    np.testing.assert_allclose(left[-1], 0, atol=_ATOL, rtol=0)
    _assert_outputs_close(right, kernel.compute_rhs_t(f, u, *zero_t))
    _assert_outputs_close(left, kernel.compute_rhs_l(f, u, *zero_t, *zero_l))
    _assert_outputs_close(_densities(kernel, t, lam), _densities(kernel, zero_t, zero_l))
