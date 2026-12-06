"""Compare native RCCSD expressions with literal spin-free determinant matrices."""

from itertools import combinations, product
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm

from manybody_lib.symbolic.closed_shell import (
    OrbitalSpace,
    derive_rccsd_left,
    derive_rccsd_rdms,
    derive_rccsd_right,
    occupied,
    virtual,
)
from tests.symbolic.closed_shell.determinant_oracle import (
    apply_E,
    apply_e,
    closed_shell_reference,
    spin_orbital,
)
from tests.symbolic.closed_shell.test_ci_sigma_generation import _evaluate_component
from tests.symbolic.closed_shell.test_rccsd_left import _symbolic_arrays, trial


def _operator_matrices(norb, nocc):
    # The spin-free words preserve N_alpha and N_beta separately.
    occupations = tuple(combinations(range(norb), nocc))
    determinants = tuple(
        sum(1 << spin_orbital(p, 0) for p in alpha)
        + sum(1 << spin_orbital(p, 1) for p in beta)
        for alpha, beta in product(occupations, repeat=2)
    )
    rows = {det: row for row, det in enumerate(determinants)}
    size = len(determinants)
    bit_reference = next(iter(closed_shell_reference(norb, nocc)))
    reference = np.eye(size)[rows[bit_reference]]

    def operator_matrices(operator, nindices):
        matrices = np.zeros((norb,) * nindices + (size, size))
        for indices in np.ndindex((norb,) * nindices):
            for column, ket in enumerate(determinants):
                for bra, phase in operator({ket: 1}, *indices).items():
                    matrices[indices + (rows[bra], column)] = phase.real
        return matrices

    return reference, operator_matrices(apply_E, 2), operator_matrices(apply_e, 4)


class _DeterminantExpectations(NamedTuple):
    reference_energy: complex
    electronic_energy: complex
    lagrangian: complex
    right: tuple[np.ndarray, np.ndarray]
    left: tuple[np.ndarray, np.ndarray]
    one_rdm: np.ndarray
    two_rdm: np.ndarray


def _determinant_expectations(f, u, t1, t2, l1, l2):
    """Evaluate the CC operators as matrices with virtual-first t and Lambda."""
    nvir, nocc = t1.shape
    norb = nocc + nvir
    reference, E, e = _operator_matrices(norb, nocc)
    o = slice(0, nocc)
    h = (
        f
        - 2 * np.einsum("piqi->pq", u[:, o, :, o])
        + np.einsum("piiq->pq", u[:, o, o, :])
    )
    hamiltonian = np.einsum("pq,pqxy->xy", h, E) + 0.5 * np.einsum(
        "pqrs,pqrsxy->xy", u, e
    )
    reference_energy = reference @ hamiltonian @ reference

    cluster = np.zeros_like(hamiltonian)
    multiplier = np.zeros_like(hamiltonian)
    singles = []
    doubles = []
    for a, i in np.ndindex(t1.shape):
        A = nocc + a
        excitation, dual = E[A, i], E[i, A] / 2
        cluster += t1[a, i] * excitation
        multiplier += l1[a, i] * dual
        singles.append(((a, i), excitation, dual))
    for a, b, i, j in np.ndindex(t2.shape):
        A, B = nocc + a, nocc + b
        excitation = E[A, i] @ E[B, j]
        dual = (E[j, B] @ E[i, A]) / 3 + (E[i, B] @ E[j, A]) / 6
        cluster += t2[a, b, i, j] / 2 * excitation
        multiplier += l2[a, b, i, j] / 2 * dual
        doubles.append(((a, b, i, j), excitation, dual))

    right_state = expm(cluster)
    left_state = expm(-cluster)
    hbar = left_state @ hamiltonian @ right_state
    hbar_reference = hbar @ reference
    left = reference + reference @ multiplier
    right_residuals, left_residuals = [], []
    for amplitudes, projectors in ((t1, singles), (t2, doubles)):
        right_residual = np.empty(amplitudes.shape, dtype=hbar.dtype)
        left_residual = np.empty_like(right_residual)
        for indices, excitation, dual in projectors:
            right_residual[indices] = reference @ dual @ hbar_reference
            left_residual[indices] = left @ (
                hbar @ excitation @ reference - excitation @ hbar_reference
            )
        right_residuals.append(right_residual)
        left_residuals.append(left_residual)

    bra, ket = left @ left_state, right_state @ reference
    np.testing.assert_allclose(bra @ ket, 1, atol=1e-12, rtol=0)
    return _DeterminantExpectations(
        reference_energy,
        reference @ hbar_reference,
        left @ hbar_reference,
        tuple(right_residuals),
        tuple(left_residuals),
        np.einsum("x,pqxy,y->pq", bra, E, ket),
        np.einsum("x,pqrsxy,y->pqrs", bra, e, ket),
    )


def test_native_rccsd_against_determinant_exponentials(trial):
    _, f, u, t1, t2, l1, l2 = trial
    nocc = nvir = 2
    norb = nocc + nvir
    f, u = f[:norb, :norb], u[:norb, :norb, :norb, :norb]
    t1, t2 = t1[:nvir], t2[:nvir, :nvir]
    l1, l2 = l1[:, :nvir], l2[:, :, :nvir, :nvir]
    expected = _determinant_expectations(f, u, t1, t2, l1.T, l2.transpose(2, 3, 0, 1))
    arrays = _symbolic_arrays((expected.reference_energy, f, u, t1, t2, l1, l2))
    right_equations = derive_rccsd_right("ccsd")
    left_equations = derive_rccsd_left("ccsd")

    def evaluate(expression, indices):
        return _evaluate_component(expression, indices, arrays, nocc, nvir)

    np.testing.assert_allclose(
        evaluate(right_equations.energy, ()), expected.electronic_energy, atol=1e-12
    )
    np.testing.assert_allclose(
        evaluate(left_equations.lagrangian, ()), expected.lagrangian, atol=1e-12
    )
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    right = (
        evaluate(right_equations.singles, (a, i)),
        evaluate(right_equations.doubles, (a, b, i, j)),
    )
    left = (
        evaluate(left_equations.singles, (i, a)).T,
        evaluate(left_equations.doubles, (i, j, a, b)).transpose(2, 3, 0, 1),
    )
    np.testing.assert_allclose(right[0], expected.right[0], atol=1e-12)
    np.testing.assert_allclose(right[1], expected.right[1], atol=1e-12)
    np.testing.assert_allclose(left[0], expected.left[0], atol=1e-12)
    np.testing.assert_allclose(left[1], expected.left[1], atol=1e-12)

    densities = derive_rccsd_rdms()
    o, v = slice(0, nocc), slice(nocc, norb)
    slices = {OrbitalSpace.OCCUPIED: o, OrbitalSpace.VIRTUAL: v}
    for blocks, density in (
        (densities.one_body, expected.one_rdm),
        (densities.two_body, expected.two_rdm),
    ):
        for block in blocks:
            slots = tuple(slices[index.space] for index in block.indices)
            np.testing.assert_allclose(
                evaluate(block.expression, block.indices), density[slots], atol=1e-12
            )
