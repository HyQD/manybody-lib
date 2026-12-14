"""Test-only, unshifted EOM-CCSD actions in tiny full determinant spaces.

Inputs use bare integrals and virtual-first tensors. The determinant matrices
depend only on the fermion strings, independently of any CC contractions.
"""

from itertools import combinations, product

import numpy as np
from scipy.linalg import expm

from tests.symbolic.determinant_matrices import (
    SpinOrbitalSpace,
    closed_shell_determinants,
    closed_shell_matrices,
)


class EOMCCSDOracle:
    """Project full similarity transforms onto the reference, singles and doubles."""

    def __init__(self, nocc, nvir, *, closed_shell):
        self.closed_shell = closed_shell
        self.weight = 0.5 if closed_shell else 0.25
        norb = nocc + nvir
        if closed_shell:
            self.basis = closed_shell_determinants(norb, nocc)
            self.reference, self.one, self._two = closed_shell_matrices(norb, nocc)
        else:
            self._spin = SpinOrbitalSpace(nocc, nvir)
            self.basis = self._spin.basis
            self.reference = self._spin.reference
            self.one = np.empty((norb, norb, len(self.basis), len(self.basis)))
            for p, q in np.ndindex(norb, norb):
                self.one[p, q] = self._spin.operator((p,), (q,))

        self._x1 = self.one[nocc:, :nocc]
        shape = (nvir, nvir, nocc, nocc)
        self._x2 = np.empty(shape + self.one.shape[-2:])
        for a, b, i, j in np.ndindex(shape):
            if closed_shell:
                excitation = self._x1[a, i] @ self._x1[b, j]
            else:
                excitation = self._spin.operator((a + nocc, b + nocc), (i, j))
            self._x2[a, b, i, j] = excitation

        # Store X|0> and <0|Y separately. Only the operator strings are
        # transposed, and all their determinant matrix entries are real.
        self._kets = self._x1 @ self.reference, self._x2 @ self.reference
        if closed_shell:
            deexcite = self.one[:nocc, nocc:]
            y1 = (self.reference @ deexcite).swapaxes(0, 1) / 2
            y2 = np.empty(shape + (len(self.basis),))
            for a, b, i, j in np.ndindex(shape):
                direct = self.reference @ deexcite[j, b] @ deexcite[i, a]
                exchange = self.reference @ deexcite[i, b] @ deexcite[j, a]
                y2[a, b, i, j] = direct / 3 + exchange / 6
            self._bras = y1, y2
        else:
            self._bras = self._kets

    def operator(self, h, interaction=None):
        """Build a bare one-body matrix or the full electronic Hamiltonian.

        Supply ordinary spatial integrals for a singlet or spin-orbital
        integrals antisymmetrized separately in both index pairs.
        """
        matrix = np.einsum("pq,pqxy->xy", h, self.one)
        if interaction is None:
            return matrix
        if self.closed_shell:
            return matrix + 0.5 * np.einsum("pqrs,pqrsxy->xy", interaction, self._two)

        # Sorted spin pairs absorb 1/4. Build one string at a time to avoid
        # storing an n_orb**4 collection of full determinant matrices.
        matrix = matrix.astype(np.result_type(matrix, interaction), copy=False)
        pairs = tuple(combinations(range(len(h)), 2))
        for (p, q), (r, s) in product(pairs, repeat=2):
            value = interaction[p, q, r, s]
            if value != 0:
                matrix += value * self._spin.operator((p, q), (r, s))
        return matrix

    def _combine(self, singles, doubles, operators):
        return np.einsum("ai,ai...->...", singles, operators[0]) + self.weight * np.einsum(
            "abij,abij...->...", doubles, operators[1]
        )

    def cluster(self, t1, t2):
        return self._combine(t1, t2, (self._x1, self._x2))

    def transform(self, operator, t1, t2):
        """Retain every intermediate excitation rank, even for a one-body field."""
        cluster = self.cluster(t1, t2)
        return expm(-cluster) @ operator @ expm(cluster)

    def ket(self, right):
        r0, r1, r2 = right
        return r0 * self.reference + self._combine(r1, r2, self._kets)

    def bra(self, left):
        l0, l1, l2 = left
        return l0 * self.reference + self._combine(l1, l2, self._bras)

    def sigma_r(self, transformed, right):
        column = transformed @ self.ket(right)
        return self.reference @ column, self._bras[0] @ column, self._bras[1] @ column

    def sigma_l(self, transformed, left):
        row = self.bra(left) @ transformed
        return row @ self.reference, self._kets[0] @ row, self._kets[1] @ row
