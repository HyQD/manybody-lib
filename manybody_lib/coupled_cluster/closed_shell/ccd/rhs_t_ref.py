"""Expanded reference for closed-shell CCD right residuals and energy."""

from .._common import doubles
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCD_ENERGY, CCD_RIGHT_DOUBLES


def compute_correlation_energy(f, u, t2):
    """Return the CCD correlation energy in the original spatial integrals."""
    (t2,) = doubles(t2)
    return ResidualContractions(f, u, t2=t2).evaluate(CCD_ENERGY, ())


def compute_rhs_t(f, u, t2):
    """Return the HJO-projected right doubles residual in (a, b, i, j) order."""
    (t2,) = doubles(t2)
    return ResidualContractions(f, u, t2=t2).evaluate(CCD_RIGHT_DOUBLES, t2.shape)
