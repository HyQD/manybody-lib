"""Expanded reference for closed-shell CCSD multiplier residuals."""

from .._common import amplitudes, numeric_array
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCSD_LEFT_DOUBLES, CCSD_LEFT_SINGLES


def compute_rhs_l(f, u, t1, t2, l1, l2):
    """Return the HJO singles and doubles derivatives in virtual-first order."""
    t1, t2, l1, l2 = amplitudes(t1, t2, numeric_array(l1), numeric_array(l2))
    contractions = ResidualContractions(f, u, t1=t1, t2=t2, l1=l1, l2=l2)
    return (
        contractions.evaluate(CCSD_LEFT_SINGLES, t1.shape),
        contractions.evaluate(CCSD_LEFT_DOUBLES, t2.shape),
    )
