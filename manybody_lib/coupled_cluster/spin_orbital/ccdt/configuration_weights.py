"""Spin-orbital CCDT determinant weights."""

import numpy as np

from ._amplitudes import amplitudes


def compute_configuration_weights(t2, t3, l2, l3, *, per_determinant=False):
    """Return the real reference, singles (zero), doubles, and triples weights.

    The default gives totals by excitation rank in the input orbital
    basis. With per_determinant=True, the excited entries are virtual-first
    arrays. Sum over independently ordered orbital tuples or divide each
    full rank-r array sum by (r!)**2. The left amplitudes enter algebraically.
    """
    t2, t3, l2, l3 = amplitudes(t2, t3, left=(l2, l3))
    w2 = np.einsum("abij,abij->", l2, t2).real / 4
    w3 = np.einsum("abcijk,abcijk->", l3, t3).real / 36
    w0 = 1 - w2 - w3
    if per_determinant:
        nvir, _, nocc, _ = t2.shape
        singles = np.zeros((nvir, nocc), dtype=w2.dtype)
        # Retain only real weights and limit the temporary product to one slab.
        triples = np.empty(t3.shape, dtype=w3.dtype)
        for out, right, left in zip(triples, t3, l3, strict=True):
            out[...] = (left * right).real
        return w0, singles, (l2 * t2).real, triples
    return w0, w2.dtype.type(0), w2, w3
