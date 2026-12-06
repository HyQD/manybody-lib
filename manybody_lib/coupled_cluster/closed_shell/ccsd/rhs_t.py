"""Closed-shell CCSD right residuals with shared original-integral intermediates."""

from .._common import amplitudes
from .._residual_contractions import ResidualContractions
from ._intermediate_specs import (
    RIGHT_DOUBLES,
    RIGHT_DOUBLES_PAIR,
    RIGHT_INTERMEDIATES,
    RIGHT_SINGLES,
)
from .rhs_t_ref import compute_correlation_energy as compute_correlation_energy


def compute_rhs_t(f, u, t1, t2):
    """Return the HJO-projected right singles and doubles in virtual-first order."""
    t1, t2 = amplitudes(t1, t2)
    contractions = ResidualContractions(f, u, t1=t1, t2=t2)
    contractions.build_intermediates(RIGHT_INTERMEDIATES)
    return _evaluate(contractions, t1.shape, t2.shape)


def _evaluate(contractions, singles_shape, doubles_shape):
    return (
        contractions.evaluate(RIGHT_SINGLES, singles_shape),
        contractions.evaluate(RIGHT_DOUBLES, doubles_shape, pair_terms=RIGHT_DOUBLES_PAIR),
    )
