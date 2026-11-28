"""Projected one-body right sigma vector for closed-shell HJO CID."""

from __future__ import annotations

import numpy as np

from .._one_body import compute_one_body_sigma_core


def compute_one_body_sigma(
    A: np.ndarray,
    c0: complex,
    c2: np.ndarray,
    occupied: slice,
    virtual: slice,
    *,
    a0: complex | None = None,
) -> tuple[np.number, np.ndarray]:
    r"""Apply the projected spin-free operator A[p,q] E_{pq} to CID.

    A may be non-Hermitian and complex. By default
    a0 = 2 trace(A[occupied,occupied]); this scalar can be overridden.
    c2[a,b,i,j] must equal c2[b,a,j,i]. The returned (sigma0, sigma2)
    use the HJO redundant-doubles convention.
    """
    return compute_one_body_sigma_core(
        A, c0, ((2, c2),), occupied, virtual, a0=a0
    )
