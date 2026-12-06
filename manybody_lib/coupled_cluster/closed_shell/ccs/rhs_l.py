"""Closed-shell CCS multiplier residuals."""

from .._common import numeric_array, singles
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCS_LEFT_SINGLES


def compute_rhs_l(f, u, t1, l1):
    """Return the HJO Lagrangian derivative in (a, i) storage order."""
    t1, l1 = singles(t1, numeric_array(l1))
    return ResidualContractions(f, u, t1=t1, l1=l1).evaluate(CCS_LEFT_SINGLES, t1.shape)
