"""Compact RCCSDT and RCCDT right equations with a single triples projection."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import permutations

from ..expressions import Expression, Term
from ..indices import Index, occupied, virtual
from ..manifolds.rccsdt import RCCSDT_T3
from ..presentation import permute_expression
from ..tensors import PermutationSymmetry, Tensor, TensorSymbol
from . import _rccsdt_contractions as tables
from .rccsd_factorization import (
    _SYMBOLS,
    TensorDefinition,
    _dressed_definition,
    _exchange,
    _exchange_definition,
    _expand,
    _index,
    _key,
    _polynomial,
)
from .rccsdt import derive_rccsdt_right
from .rccsdt_factorization import _dressed_view


# Column one carries the exchange. The other two columns stay equivalent.
EXCHANGE_TRIPLES = TensorSymbol(
    "B", 6, 3, (PermutationSymmetry((0, 2, 1, 3, 5, 4)),), r"\widehat t"
)
_COMPACT_SYMBOLS = {
    **_SYMBOLS,
    "t": {**_SYMBOLS["t"], 6: RCCSDT_T3},
    "B": {4: _SYMBOLS["B"], 6: EXCHANGE_TRIPLES},
}


@dataclass(frozen=True, slots=True)
class CompactRightEquations:
    """Right equations in T1-dressed integrals, including all permutations."""

    intermediates: tuple[TensorDefinition, ...]
    energy: Expression
    singles: Expression
    doubles: Expression
    triples: Expression


def _compact(free, terms):
    return _polynomial(free, terms, symbols=_COMPACT_SYMBOLS)


def _exchange_triples_definition():
    indices = tuple(map(virtual, "abc")) + tuple(map(occupied, "ijk"))
    a, b, c, i, j, k = indices
    return TensorDefinition(
        EXCHANGE_TRIPLES,
        indices,
        Expression.from_terms(
            (
                Term(2, (RCCSDT_T3(a, b, c, i, j, k),)),
                Term(-1, (RCCSDT_T3(a, b, c, j, i, k),)),
                Term(-1, (RCCSDT_T3(a, b, c, k, j, i),)),
            )
        ),
    )


def _physical_column_sum(
    representative: Expression, indices: tuple[Index, ...]
) -> Expression:
    """Sum column permutations, then remove the occupied-symmetric component."""

    upper, lower = indices[:3], indices[3:]

    def permuted(expression, slots, order):
        return permute_expression(
            expression, {slots[k]: slots[order[k]] for k in range(3)}
        )

    orders = tuple(permutations(range(3)))
    total = Expression.from_terms(
        term
        for order in orders
        for term in permuted(permuted(representative, upper, order), lower, order)
    )
    null = Expression.from_terms(
        term for order in orders for term in permuted(total, lower, order)
    )
    return total - null.scale(Fraction(1, 6))


def _definition_for(definitions, *, dress):
    def resolve(factor: Tensor) -> TensorDefinition | None:
        key = _key(factor)
        definition = definitions.get(key) or _exchange_definition(*key)
        if definition is None and dress:
            definition = _dressed_definition(*key)
        return definition

    return resolve


@cache
def compact_rccsdt_right() -> CompactRightEquations:
    """Build the compact right equations from their contraction tables."""

    intermediates = (
        _exchange_triples_definition(),
        *(
            TensorDefinition(
                _COMPACT_SYMBOLS[symbol],
                tuple(map(_index, slots)),
                _compact(slots, terms),
            )
            for symbol, slots, terms in (*tables.blocks, tables.ladder_block)
        ),
    )
    triples = tuple(map(_index, "abcijk"))
    return CompactRightEquations(
        intermediates,
        _compact("", tables.right_energy_correlation),
        _compact("ai", tables.right_singles),
        _exchange(
            _compact("abij", (*tables.right_doubles, *tables.right_doubles_ladder)),
            tuple(map(_index, "abij")),
        ),
        _physical_column_sum(
            _compact("abcijk", (*tables.right_triples, *tables.right_triples_ladder)),
            triples,
        ),
    )


def verify_compact_rccsdt_right(method: str = "ccsdt") -> CompactRightEquations:
    """Expand the compact equations and compare them with the BCH derivation.

    RCCSDT is compared in the original integrals with explicit singles, and
    RCCDT in its singles-free integrals.
    """

    compact = compact_rccsdt_right()
    reference = derive_rccsdt_right(method)
    definitions = {_key(d.label): d for d in compact.intermediates}
    dress = method == "ccsdt"
    resolve = _definition_for(definitions, dress=dress)
    for name in ("singles", "doubles", "triples"):
        expected = getattr(reference, name)
        if expected is None:
            continue
        actual = _expand(getattr(compact, name), resolve)
        if not dress:
            expected = _dressed_view(expected)
        if actual != expected:
            terms = (actual - expected).term_count
            raise AssertionError(f"compact {method} {name} differs in {terms} terms")
    return compact
