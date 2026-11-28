"""Direct P-space tangent metric and driving forces for closed-shell CISDT."""

from __future__ import annotations

import numpy as np

from .._p_space import (
    PSpaceMetric,
    PSpaceForce,
    PSpaceResult,
    _compute,
    _compute_force,
    _compute_metric,
)


def compute_p_space_metric(c0: complex, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> PSpaceMetric:
    """Return unnormalized U, V and C, each in (a,i,b,j) axis order.

    CI amplitudes use the physical right-state conventions, with the
    virtual indices preceding the occupied indices; their adjoints are
    constructed internally. Doubles/triples are assumed to possess
    simultaneous-column symmetry.
    """
    return _compute_metric("cisdt", c0, (c1, c2, c3))


def compute_p_space_force(
    f: np.ndarray,
    u: np.ndarray,
    c0: complex, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray,
    occupied: slice,
    virtual: slice,
) -> PSpaceForce:
    """Return unnormalized Fplus and Fminus, each in (a,i) axis order.

    f is the reference Fock matrix, and u consists of ordinary,
    non-antisymmetrized physicists' two-electron integrals. The occupied
    and virtual slices of these arrays match the CI amplitude dimensions.
    No omitted CI rank amplitudes are needed.
    """
    return _compute_force("cisdt", f, u, c0, (c1, c2, c3), occupied, virtual)


def compute_p_space(
    f: np.ndarray,
    u: np.ndarray,
    c0: complex, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray,
    occupied: slice,
    virtual: slice,
) -> PSpaceResult:
    """Return metric and force jointly, reusing amplitude temporaries."""
    return _compute("cisdt", f, u, c0, (c1, c2, c3), occupied, virtual)
