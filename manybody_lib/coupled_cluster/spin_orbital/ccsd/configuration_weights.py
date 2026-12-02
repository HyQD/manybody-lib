"""Spin-orbital CCSD determinant weights."""

import numpy as np

from .._common import amplitudes, tau


def _rank_weights(t1, t2, l1, l2):
    """Evaluate the reference, singles and doubles terms through Lambda2."""
    singles = np.einsum("ai,ai->", l1, t1).real
    doubles = 0.25 * np.einsum("abij,abij->", l2, t2).real
    mixed = 0.5 * np.einsum("abij,ai,bj->", l2, t1, t1).real
    return 1 - singles - doubles + mixed, singles - 2 * mixed, doubles + mixed


def compute_configuration_weights(t1, t2, l1, l2, *, per_determinant=False):
    """Return the real reference, singles, and doubles weights.

    The default gives three scalars for the input orbital basis. With
    per_determinant=True, the excited entries use virtual-first arrays.
    Sum the doubles over independently ordered orbital pairs, or divide
    the full doubles-array sum by four. The left amplitudes enter algebraically.
    """
    t1, t2, l1, l2 = amplitudes(t1, t2, l1, l2)
    w0, w1, w2 = _rank_weights(t1, t2, l1, l2)
    if per_determinant:
        left_singles = l1 - np.einsum("abij,bj->ai", l2, t1)
        return w0, (left_singles * t1).real, (l2 * tau(t1, t2)).real
    return w0, w1, w2
