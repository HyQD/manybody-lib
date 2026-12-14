"""Literal operator matrices for tiny fixed-particle determinant spaces."""

from itertools import combinations, product

import numpy as np

from tests.symbolic.closed_shell.determinant_oracle import (
    apply_E,
    apply_e,
    apply_fermion_sequence,
    closed_shell_reference,
    spin_orbital,
)


class SpinOrbitalSpace:
    """Include every determinant with nocc electrons, irrespective of spin."""

    def __init__(self, nocc, nvir):
        self.occupied = range(nocc)
        self.virtual = range(nocc, nocc + nvir)
        self.norb = nocc + nvir
        self.basis = [
            sum(1 << p for p in orbitals)
            for orbitals in combinations(range(self.norb), nocc)
        ]
        self.rows = {determinant: row for row, determinant in enumerate(self.basis)}
        self.reference = np.zeros(len(self.basis))
        self.reference[0] = 1

    def operator(self, upper, lower):
        sequence = tuple(("create", p) for p in upper) + tuple(
            ("annihilate", p) for p in reversed(lower)
        )
        matrix = np.zeros((len(self.basis), len(self.basis)))
        for column, determinant in enumerate(self.basis):
            for target, phase in apply_fermion_sequence(
                {determinant: 1}, sequence
            ).items():
                matrix[self.rows[target], column] = phase.real
        return matrix


def closed_shell_determinants(norb, nocc):
    # The spin-free words preserve N_alpha and N_beta separately.
    occupations = tuple(combinations(range(norb), nocc))
    return tuple(
        sum(1 << spin_orbital(p, 0) for p in alpha)
        + sum(1 << spin_orbital(p, 1) for p in beta)
        for alpha, beta in product(occupations, repeat=2)
    )


def closed_shell_matrices(norb, nocc):
    """Return the reference, E and e in the full fixed-spin-projection sector."""
    determinants = closed_shell_determinants(norb, nocc)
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
