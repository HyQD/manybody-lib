"""Spatial occupation weights for closed-shell singlet (HJO) EOM-CCSD."""

import numpy as np

from ..._eom_ccsd import _vector
from ...spin_orbital._common import amplitudes


def compute_configuration_weights(
    t1, t2, l0, l1, l2, r0, r1, r2, *, per_configuration=False
):
    """Return the signed reference, singles, and doubles occupation weights.

    Use EOM-CCSD's virtual-first HJO amplitudes and left duals. Each weight
    is the real part of a bilinear contraction and their sum is the real
    left-right overlap.

    By default the three results are rank totals. With per_configuration=True,
    return the reference scalar, singles W1[a, i], and a doubles matrix.
    Its rows are virtual pairs a <= b and its columns are occupied pairs
    i <= j, both in lexicographic order. Each entry sums the weights of the
    spin determinants with that spatial occupation.
    """
    t1, t2 = amplitudes(t1, t2)
    l0, l1, l2 = _vector("l", (l0, l1, l2), t1.shape)
    r0, r1, r2 = _vector("r", (r0, r1, r2), t1.shape)

    # Reuse the doubles contraction in the reference, singles and rank sums.
    l2_t1 = np.einsum("abij,bj->ai", l2, t1)
    alpha = np.einsum("ai,ai->", l1, t1)
    beta = 0.5 * np.einsum("abij,abij->", l2, t2)
    gamma = 0.5 * np.einsum("ai,ai->", l2_t1, t1)
    w0 = (r0 * (l0 - alpha - beta + gamma)).real
    left_singles = l1 - l2_t1
    right_singles = r1 + r0 * t1

    if not per_configuration:
        w1 = np.einsum("ai,ai->", left_singles, right_singles).real
        w2 = (
            0.5 * np.einsum("abij,abij->", l2, r2)
            + np.einsum("ai,ai->", l2_t1, r1)
            + r0 * (beta + gamma)
        ).real
        return w0, w1, w2

    def doubles_products(a, b, i, j):
        a, b = a[:, None], b[:, None]
        dressed = (
            r2[a, b, i, j]
            + t1[a, i] * r1[b, j]
            + t1[b, j] * r1[a, i]
            + r0 * (t2[a, b, i, j] + t1[a, i] * t1[b, j])
        )
        return (l2[a, b, i, j] * dressed).real

    nvir, nocc = t1.shape
    a, b = np.triu_indices(nvir)
    i, j = np.triu_indices(nocc)
    w2 = np.ascontiguousarray(doubles_products(a, b, i, j))
    distinct_virtuals = a < b
    distinct_occupied = i < j
    # A spatial group has two ordered pairings only when both pairs are distinct.
    w2[np.ix_(distinct_virtuals, distinct_occupied)] += doubles_products(
        a[distinct_virtuals],
        b[distinct_virtuals],
        j[distinct_occupied],
        i[distinct_occupied],
    )
    w2[np.ix_(a == b, i == j)] *= 0.5
    return w0, (left_singles * right_singles).real, w2
