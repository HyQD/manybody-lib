"""Spin-orbital CCSDT determinant weights."""

import numpy as np

from ..ccsd.configuration_weights import _rank_weights
from ._amplitudes import amplitudes


def _determinant_triple_weights(t1, pair, t3, l3):
    """Apply the singleton–pair antisymmetrizers one virtual slice at a time."""
    weights = np.empty(t3.shape, dtype=t3.real.dtype)
    for a, out in enumerate(weights):
        right = t3[a].copy()
        for labels, sign in (("ijk", 1), ("jik", -1), ("kji", -1)):
            i, j, k = labels
            right += sign * np.einsum(f"{i},bc{j}{k}->bcijk", t1[a], pair)
            right -= sign * np.einsum(f"b{i},c{j}{k}->bcijk", t1, pair[a])
            right += sign * np.einsum(f"c{i},b{j}{k}->bcijk", t1, pair[a])
        right *= l3[a]
        out[...] = right.real
    return weights


def compute_configuration_weights(t1, t2, t3, l1, l2, l3, *, per_determinant=False):
    """Return the real reference, singles, doubles, and triples weights.

    The default gives four scalars for the input orbital basis. With
    per_determinant=True, the excited entries use virtual-first arrays.
    Sum over independently ordered orbital tuples, or divide each full
    rank-r array sum by (r!)**2. The left amplitudes enter algebraically.
    """
    t1, t2, t3, l1, l2, l3 = amplitudes(t1, t2, t3, left=(l1, l2, l3))
    w0, w1, w2 = _rank_weights(t1, t2, l1, l2)
    contracted = np.einsum("abcijk,ck->abij", l3, t1)
    connected = np.einsum("abcijk,abcijk->", l3, t3).real / 36
    mixed = 0.25 * np.einsum("abij,abij->", contracted, t2).real
    cubic = np.einsum("abij,ai,bj->", contracted, t1, t1).real / 6
    w0 -= connected - mixed + cubic
    if per_determinant:
        left_doubles = l2 - contracted
        left_singles = l1 - np.einsum("abij,bj->ai", l2 - 0.5 * contracted, t1)
        left_singles -= 0.25 * np.einsum("abcijk,bcjk->ai", l3, t2)
        singles_product = np.einsum("ai,bj->abij", t1, t1)
        singles_minor = singles_product - singles_product.swapaxes(0, 1)
        # The antisymmetrized product of T1 and a third of this minor
        # gives the cubic singles determinant in the right triples overlap.
        return (
            w0,
            (left_singles * t1).real,
            (left_doubles * (t2 + singles_minor)).real,
            _determinant_triple_weights(t1, t2 + singles_minor / 3, t3, l3),
        )
    return (
        w0,
        w1 - mixed + 3 * cubic,
        w2 - mixed - 3 * cubic,
        connected + mixed + cubic,
    )
