"""Expanded reference for closed-shell CCD multiplier residuals."""

from .._common import doubles, numeric_array
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCD_LEFT_DOUBLES


def compute_rhs_l(f, u, t2, l2):
    """Return the HJO Lagrangian derivative in (a, b, i, j) storage order."""
    t2, l2 = doubles(t2, numeric_array(l2))
    return ResidualContractions(f, u, t2=t2, l2=l2).evaluate(CCD_LEFT_DOUBLES, t2.shape)
