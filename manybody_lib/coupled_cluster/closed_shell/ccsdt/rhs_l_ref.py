"""Expanded RCCSDT multiplier residuals."""

from .._triples import ccsdt_amplitudes, expanded_contractions
from ._specs import LEFT_SINGLES, LEFT_DOUBLES, LEFT_TRIPLES


def compute_rhs_l(f, u, t1, t2, t3, l1, l2, l3):
    """Return bilinear Lagrangian derivatives in virtual-first order."""

    t1, t2, t3, l1, l2, l3 = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    contractions = expanded_contractions(f, u, t1=t1, t2=t2, t3=t3, l1=l1, l2=l2, l3=l3)
    return (
        contractions.evaluate(LEFT_SINGLES, t1.shape),
        contractions.evaluate(LEFT_DOUBLES, t2.shape),
        contractions.evaluate(LEFT_TRIPLES, t3.shape),
    )
