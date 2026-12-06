"""Closed-shell CCSD cluster and multiplier operators in the HJO manifold."""

from __future__ import annotations

from fractions import Fraction

from ..expressions import Expression, Term
from ..indices import occupied, virtual
from ..tensors import TensorSymbol, simultaneous_column_symmetries
from .hjo import _dual_projector_terms, right_excitation


RCCSD_T1 = TensorSymbol("t", rank=2, upper_count=1)
RCCSD_T2 = TensorSymbol(
    "t", rank=4, upper_count=2, symmetries=simultaneous_column_symmetries(2)
)
RCCSD_LAMBDA1 = TensorSymbol("lambda", rank=2, upper_count=1, latex_name=r"\lambda")
RCCSD_LAMBDA2 = TensorSymbol(
    "lambda",
    rank=4,
    upper_count=2,
    symmetries=simultaneous_column_symmetries(2),
    latex_name=r"\lambda",
)


def build_rccsd_cluster() -> Expression:
    """Return T1 + T2 with the redundant doubles weight of one half."""

    a, b = (virtual(name, dummy=True) for name in "ab")
    i, j = (occupied(name, dummy=True) for name in "ij")
    return Expression.from_terms(
        (
            Term(
                factors=(RCCSD_T1(a, i),),
                operators=right_excitation(1, (a, i)),
            ),
            Term(
                Fraction(1, 2),
                factors=(RCCSD_T2(a, b, i, j),),
                operators=right_excitation(2, (a, b, i, j)),
            ),
        )
    )


def build_rccsd_lambda() -> Expression:
    """Return the independent Lambda1 + Lambda2 in the HJO dual basis."""

    a, b = (virtual(name, dummy=True) for name in "ab")
    i, j = (occupied(name, dummy=True) for name in "ij")
    sectors = (
        (RCCSD_LAMBDA1(i, a), _dual_projector_terms(1, (a, i)), 1),
        (
            RCCSD_LAMBDA2(i, j, a, b),
            _dual_projector_terms(2, (a, b, i, j)),
            Fraction(1, 2),
        ),
    )
    return Expression.from_terms(
        Term(weight * term.coefficient, factors=(amplitude,), operators=term.operators)
        for amplitude, terms, weight in sectors
        for term in terms
    )
