"""Expanded RCCDT multiplier residuals."""

from .._triples import ccdt_amplitudes, expanded_contractions
from ._specs import LEFT_DOUBLES, LEFT_TRIPLES


def compute_rhs_l(f, u, t2, t3, l2, l3):
    """Return bilinear Lagrangian derivatives in virtual-first order."""

    t2, t3, l2, l3 = ccdt_amplitudes(t2, t3, left=(l2, l3))
    contractions = expanded_contractions(f, u, t2=t2, t3=t3, l2=l2, l3=l3)
    return (
        contractions.evaluate(LEFT_DOUBLES, t2.shape),
        contractions.evaluate(LEFT_TRIPLES, t3.shape),
    )
