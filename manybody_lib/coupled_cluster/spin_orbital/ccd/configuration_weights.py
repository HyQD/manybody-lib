"""Spin-orbital CCD determinant weights."""

import numpy as np

from .._common import doubles


def compute_configuration_weights(t2, l2, *, per_determinant=False):
    """Return the real reference, singles (zero), and doubles weights.

    The default gives three scalars for the input orbital basis. With
    per_determinant=True, the excited entries use virtual-first arrays.
    Sum the doubles over independently ordered orbital pairs, or divide
    the full doubles-array sum by four. The left amplitudes enter algebraically.
    """
    t2, l2 = doubles(t2, l2)
    w2 = 0.25 * np.einsum("abij,abij->", l2, t2).real
    if per_determinant:
        nvir, _, nocc, _ = t2.shape
        return 1 - w2, np.zeros((nvir, nocc), dtype=w2.dtype), (l2 * t2).real
    return 1 - w2, w2.dtype.type(0), w2
