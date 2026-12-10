"""Expanded RCCDT right residuals and correlation energy."""

from .._triples import ccdt_amplitudes, expanded_contractions
from ._specs import ENERGY, RIGHT_DOUBLES, RIGHT_TRIPLES


def compute_correlation_energy(f, u, t2, t3):
    """Return the RCCDT correlation energy in the original spatial integrals."""

    t2, t3 = ccdt_amplitudes(t2, t3)
    return expanded_contractions(f, u, t2=t2, t3=t3).evaluate(ENERGY, ())


def compute_rhs_t(f, u, t2, t3):
    """Return metric-resolved doubles and triples in virtual-first order."""

    t2, t3 = ccdt_amplitudes(t2, t3)
    contractions = expanded_contractions(f, u, t2=t2, t3=t3)
    return (
        contractions.evaluate(RIGHT_DOUBLES, t2.shape),
        contractions.evaluate(RIGHT_TRIPLES, t3.shape),
    )
