"""Expanded RCCSDT right residuals and correlation energy."""

from .._triples import ccsdt_amplitudes, expanded_contractions
from ._specs import ENERGY, RIGHT_SINGLES, RIGHT_DOUBLES, RIGHT_TRIPLES


def compute_correlation_energy(f, u, t1, t2, t3):
    """Return the RCCSDT correlation energy in the original spatial integrals."""

    t1, t2, t3 = ccsdt_amplitudes(t1, t2, t3)
    return expanded_contractions(f, u, t1=t1, t2=t2, t3=t3).evaluate(ENERGY, ())


def compute_rhs_t(f, u, t1, t2, t3):
    """Return metric-resolved singles, doubles, and triples in virtual-first order."""

    t1, t2, t3 = ccsdt_amplitudes(t1, t2, t3)
    contractions = expanded_contractions(f, u, t1=t1, t2=t2, t3=t3)
    return (
        contractions.evaluate(RIGHT_SINGLES, t1.shape),
        contractions.evaluate(RIGHT_DOUBLES, t2.shape),
        contractions.evaluate(RIGHT_TRIPLES, t3.shape),
    )
