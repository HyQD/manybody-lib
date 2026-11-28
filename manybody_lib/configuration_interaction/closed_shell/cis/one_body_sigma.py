"""Projected one-body right sigma vector for closed-shell HJO CIS."""

from __future__ import annotations

import numpy as np

from .._one_body import compute_one_body_sigma_core


def compute_one_body_sigma(
    A: np.ndarray,
    c0: complex,
    c1: np.ndarray,
    occupied: slice,
    virtual: slice,
    *,
    a0: complex | None = None,
) -> tuple[np.number, np.ndarray]:
    r"""Apply the projected spin-free operator A[p,q] E_{pq} to CIS.

    A is a general (possibly non-Hermitian, complex) one-body matrix.
    By default a0 = 2 trace(A[occupied,occupied]); pass a0 explicitly
    to override this reference scalar, e.g. for inactive core orbitals.
    The returned right components are (sigma0, sigma1), using the HJO
    spin-free excitation convention.
    """
    return compute_one_body_sigma_core(
        A, c0, ((1, c1),), occupied, virtual, a0=a0
    )
