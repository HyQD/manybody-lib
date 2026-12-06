"""Closed-shell CCD multiplier residuals with factored intermediates."""

from .._common import doubles, numeric_array
from .._residual_contractions import ResidualContractions
from ._intermediate_specs import LEFT_DOUBLES, LEFT_DOUBLES_PAIR, LEFT_INTERMEDIATES


def compute_rhs_l(f, u, t2, l2):
    """Return the HJO Lagrangian derivative in (a, b, i, j) storage order."""
    t2, l2 = doubles(t2, numeric_array(l2))
    contractions = ResidualContractions(f, u, t2=t2, l2=l2)
    contractions.build_intermediates(LEFT_INTERMEDIATES)
    return _evaluate(contractions, t2.shape)


def _evaluate(contractions, shape):
    return contractions.evaluate(LEFT_DOUBLES, shape, pair_terms=LEFT_DOUBLES_PAIR)
