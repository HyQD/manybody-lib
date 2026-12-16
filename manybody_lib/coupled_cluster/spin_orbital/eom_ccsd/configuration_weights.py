"""Spin-orbital EOM-CCSD determinant weights."""

import numpy as np

from ..._eom_ccsd import _vector
from .._common import amplitudes


def compute_configuration_weights(
    t1, t2, l0, l1, l2, r0, r1, r2, *, per_configuration=False
):
    """Return the real reference, singles, and doubles determinant weights.

    The default gives three rank totals. With per_configuration=True, the
    singles have shape (nvir, nocc). The doubles use lexicographically
    ordered virtual pairs a < b as rows and occupied pairs i < j as columns.
    Each entry is one determinant weight. The inputs use virtual-first
    amplitudes and antisymmetric doubles. The left coefficients enter
    algebraically, and the weights sum to the real EOM overlap.
    """
    t1, t2 = amplitudes(t1, t2)
    l0, l1, l2 = _vector("l", (l0, l1, l2), t1.shape)
    r0, r1, r2 = _vector("r", (r0, r1, r2), t1.shape)

    # Reuse the doubles contraction in the reference, singles and rank sums.
    l2_t1 = np.einsum("abij,bj->ai", l2, t1)
    alpha = np.einsum("ai,ai->", l1, t1)
    beta = 0.25 * np.einsum("abij,abij->", l2, t2)
    gamma = 0.5 * np.einsum("ai,ai->", l2_t1, t1)
    w0 = (r0 * (l0 - alpha - beta + gamma)).real
    left_singles = l1 - l2_t1
    right_singles = r1 + r0 * t1

    if not per_configuration:
        w1 = np.einsum("ai,ai->", left_singles, right_singles).real
        w2 = (
            0.25 * np.einsum("abij,abij->", l2, r2)
            + np.einsum("ai,ai->", l2_t1, r1)
            + r0 * (beta + gamma)
        ).real
        return w0, w1, w2

    a, b = np.triu_indices(t1.shape[0], k=1)
    i, j = np.triu_indices(t1.shape[1], k=1)
    a, b = a[:, None], b[:, None]
    t_ai, t_bj, t_aj, t_bi = t1[a, i], t1[b, j], t1[a, j], t1[b, i]
    disconnected = t_ai * t_bj - t_aj * t_bi
    mixed = t_ai * r1[b, j] + t_bj * r1[a, i] - t_aj * r1[b, i] - t_bi * r1[a, j]
    right_doubles = r2[a, b, i, j] + mixed + r0 * (t2[a, b, i, j] + disconnected)
    w2 = (l2[a, b, i, j] * right_doubles).real
    return w0, (left_singles * right_singles).real, w2
