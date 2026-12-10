"""Matthews triples operators in the closed-shell CC Lagrangian convention."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from functools import cache

from ..expressions import Expression, Term
from ..indices import Index, occupied, virtual
from ..tensors import TensorSymbol, simultaneous_column_symmetries
from .matthews import (
    apply_matthews_pseudoinverse,
    matthews_covariant_projector,
    matthews_right_excitation,
)


RCCSDT_T3 = TensorSymbol(
    "t", rank=6, upper_count=3, symmetries=simultaneous_column_symmetries(3)
)
RCCSDT_LAMBDA3 = TensorSymbol(
    "lambda",
    rank=6,
    upper_count=3,
    symmetries=simultaneous_column_symmetries(3),
    latex_name=r"\lambda",
)
_TRIPLES_WEIGHT = Fraction(1, 6)


def _triples_indices(*, dummy: bool) -> tuple[Index, ...]:
    return tuple(virtual(a, dummy=dummy) for a in "abc") + tuple(
        occupied(i, dummy=dummy) for i in "ijk"
    )


@cache
def _formal_dual() -> Expression:
    indices = _triples_indices(dummy=False)
    return apply_matthews_pseudoinverse(
        matthews_covariant_projector(3, indices), indices[3:]
    )


def _dual_terms(indices: tuple[Index, ...]) -> Iterator[Term]:
    # Apply the six permutations on distinct slots before substituting labels.
    # Coincident labels can make different permutations give the same word.
    substitutions = dict(zip(_triples_indices(dummy=False), indices, strict=True))
    for term in _formal_dual():
        yield Term(
            term.coefficient, operators=term.operators.replace_indices(substitutions)
        )


def build_rccsdt_triples_projector(indices: tuple[Index, ...]) -> Expression:
    """Return the metric-dual triples projector for slots (a, b, c, i, j, k)."""

    return Expression.from_terms(_dual_terms(indices))


def build_rccsdt_triples_cluster() -> Expression:
    """Return T3 with the redundant ordered-index weight of one sixth."""

    indices = _triples_indices(dummy=True)
    return Expression.from_terms(
        (
            Term(
                _TRIPLES_WEIGHT,
                factors=(RCCSDT_T3(*indices),),
                operators=matthews_right_excitation(3, indices),
            ),
        )
    )


def build_rccsdt_triples_lambda() -> Expression:
    """Return Lambda3 in the triple metric dual with independent multipliers."""

    indices = _triples_indices(dummy=True)
    amplitude = RCCSDT_LAMBDA3(*indices[3:], *indices[:3])
    return Expression.from_terms(
        Term(
            _TRIPLES_WEIGHT * term.coefficient,
            factors=(amplitude,),
            operators=term.operators,
        )
        for term in _dual_terms(indices)
    )
