"""Projected one-body right sigma vector for closed-shell HJO CISD."""

from __future__ import annotations

import numpy as np

from .._one_body import compute_one_body_sigma_core


def compute_one_body_sigma(
    A: np.ndarray,
    c0: complex,
    c1: np.ndarray,
    c2: np.ndarray,
    occupied: slice,
    virtual: slice,
    *,
    a0: complex | None = None,
) -> tuple[np.number, np.ndarray, np.ndarray]:
    r"""Apply the projected spin-free operator A[p,q] E_{pq} to CISD.

    A may be non-Hermitian and complex. By default
    a0 = 2 trace(A[occupied,occupied]); this scalar can be overridden.
    c2[a,b,i,j] must equal c2[b,a,j,i]. The returned right components
    are (sigma0, sigma1, sigma2) in the HJO convention.
    """
    return compute_one_body_sigma_core(
        A, c0, ((1, c1), (2, c2)), occupied, virtual, a0=a0
    )
