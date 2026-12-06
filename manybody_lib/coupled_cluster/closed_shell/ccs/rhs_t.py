"""Closed-shell CCS correlation energy and right residuals."""

from .._common import singles
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCS_ENERGY, CCS_RIGHT_SINGLES


def compute_correlation_energy(f, u, t1):
    """Return the CCS correlation energy in the original spatial integrals."""
    (t1,) = singles(t1)
    return ResidualContractions(f, u, t1=t1).evaluate(CCS_ENERGY, ())


def compute_rhs_t(f, u, t1):
    """Return the HJO-projected right singles residual in (a, i) order."""
    (t1,) = singles(t1)
    return ResidualContractions(f, u, t1=t1).evaluate(CCS_RIGHT_SINGLES, t1.shape)
