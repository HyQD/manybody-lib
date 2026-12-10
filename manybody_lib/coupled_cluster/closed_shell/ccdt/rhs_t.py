"""Right residuals for closed-shell CCDT with factorized intermediates."""

from .._triples import TriplesContractions, ccdt_amplitudes
from ._intermediate_specs import (
    RIGHT_DOUBLES,
    RIGHT_DOUBLES_PAIR,
    RIGHT_INTERMEDIATES,
    RIGHT_TRIPLES,
    RIGHT_TRIPLES_GROUPS,
)
from .rhs_t_ref import compute_correlation_energy as compute_correlation_energy


def compute_rhs_t(f, u, t2, t3):
    """Return metric-resolved doubles and triples residuals in virtual-first order."""

    t2, t3 = ccdt_amplitudes(t2, t3)
    contractions = TriplesContractions(f, u, t2=t2, t3=t3)
    contractions.build_intermediates(RIGHT_INTERMEDIATES)
    return _evaluate(contractions, t2.shape, t3.shape)


def _evaluate(contractions, shape2, shape3):
    return (
        contractions.evaluate(
            RIGHT_DOUBLES,
            shape2,
            pair_terms=RIGHT_DOUBLES_PAIR,
        ),
        contractions.evaluate(
            RIGHT_TRIPLES,
            shape3,
            permutation_groups=RIGHT_TRIPLES_GROUPS,
        ),
    )


__all__ = ["compute_correlation_energy", "compute_rhs_t"]
