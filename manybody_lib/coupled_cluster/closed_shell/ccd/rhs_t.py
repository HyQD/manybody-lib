"""Closed-shell CCD right residuals with factored intermediates."""

from .._common import doubles
from .._residual_contractions import ResidualContractions
from ._intermediate_specs import RIGHT_DOUBLES, RIGHT_DOUBLES_PAIR, RIGHT_INTERMEDIATES
from .rhs_t_ref import compute_correlation_energy as compute_correlation_energy


def compute_rhs_t(f, u, t2):
    """Return the HJO-projected right doubles residual in (a, b, i, j) order."""
    (t2,) = doubles(t2)
    contractions = ResidualContractions(f, u, t2=t2)
    contractions.build_intermediates(RIGHT_INTERMEDIATES)
    return _evaluate(contractions, t2.shape)


def _evaluate(contractions, shape):
    return contractions.evaluate(RIGHT_DOUBLES, shape, pair_terms=RIGHT_DOUBLES_PAIR)
