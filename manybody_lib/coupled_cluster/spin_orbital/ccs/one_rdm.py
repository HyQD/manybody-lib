"""Fixed-orbital spin-orbital CCS one-particle density matrix."""

import numpy as np

from .._common import singles


def _one_body_parts(t1, l1, *, normal_ordered):
    """Return the transition density D and its linear Lambda correction."""
    nvir, nocc = t1.shape
    occupied = slice(0, nocc)
    virtual = slice(nocc, nocc + nvir)
    base = np.zeros((nocc + nvir,) * 2, dtype=t1.dtype)
    if not normal_ordered:
        diagonal = np.arange(nocc)
        base[diagonal, diagonal] = 1
    base[occupied, virtual] = t1.T

    occupied_product = t1.T @ l1
    correction = np.empty_like(base)
    correction[occupied, occupied] = -occupied_product
    correction[occupied, virtual] = -occupied_product @ t1.T
    correction[virtual, occupied] = l1
    correction[virtual, virtual] = l1 @ t1.T
    return base, correction


def compute_one_rdm(t1, l1, *, normal_ordered=False):
    """Return gamma[p, q] = <L|a_p^dagger a_q|R> for CCS.

    The singles arrays have shape (nvir, nocc). The density has
    creation axes first and occupied orbitals before virtual orbitals.
    The left amplitudes enter algebraically without conjugation.
    By default the density includes the reference occupations.
    """
    t1, l1 = singles(t1, l1)
    base, correction = _one_body_parts(t1, l1, normal_ordered=normal_ordered)
    base += correction
    return base
