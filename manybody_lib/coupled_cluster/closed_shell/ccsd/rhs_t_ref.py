"""Expanded reference for closed-shell CCSD right residuals and energy."""

from .._common import amplitudes
from .._residual_contractions import ResidualContractions
from .._residual_specs import CCSD_ENERGY, CCSD_RIGHT_DOUBLES, CCSD_RIGHT_SINGLES


def compute_correlation_energy(f, u, t1, t2):
    """Return the CCSD correlation energy in the original spatial integrals."""
    t1, t2 = amplitudes(t1, t2)
    return ResidualContractions(f, u, t1=t1, t2=t2).evaluate(CCSD_ENERGY, ())


def compute_rhs_t(f, u, t1, t2):
    """Return the HJO-projected right singles and doubles in virtual-first order."""
    t1, t2 = amplitudes(t1, t2)
    contractions = ResidualContractions(f, u, t1=t1, t2=t2)
    return (
        contractions.evaluate(CCSD_RIGHT_SINGLES, t1.shape),
        contractions.evaluate(CCSD_RIGHT_DOUBLES, t2.shape),
    )
