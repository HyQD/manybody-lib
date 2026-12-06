"""Closed-shell CCSD multiplier residuals with shared original-integral intermediates."""

from .._common import amplitudes, numeric_array
from .._residual_contractions import ResidualContractions
from ._intermediate_specs import (
    LEFT_DOUBLES,
    LEFT_DOUBLES_PAIR,
    LEFT_INTERMEDIATES,
    LEFT_SINGLES,
)


def compute_rhs_l(f, u, t1, t2, l1, l2):
    """Return the HJO singles and doubles derivatives in virtual-first order."""
    t1, t2, l1, l2 = amplitudes(t1, t2, numeric_array(l1), numeric_array(l2))
    contractions = ResidualContractions(f, u, t1=t1, t2=t2, l1=l1, l2=l2)
    contractions.build_intermediates(LEFT_INTERMEDIATES)
    return _evaluate(contractions, t1.shape, t2.shape)


def _evaluate(contractions, singles_shape, doubles_shape):
    return (
        contractions.evaluate(LEFT_SINGLES, singles_shape),
        contractions.evaluate(LEFT_DOUBLES, doubles_shape, pair_terms=LEFT_DOUBLES_PAIR),
    )
