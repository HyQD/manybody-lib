"""Exact intermediate and orbital factorizations of the RCCSD equations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from ..commutators import _freshen_right_dummies
from ..expressions import Expression, Term
from ..hamiltonian import FOCK, REFERENCE_ENERGY, TWO_ELECTRON
from ..indices import Index, IndexRole, OrbitalSpace, occupied, virtual
from ..manifolds.rccsd import RCCSD_LAMBDA1, RCCSD_LAMBDA2, RCCSD_T1, RCCSD_T2
from ..presentation import permute_expression
from ..tensors import Delta, Tensor, TensorSymbol, simultaneous_column_symmetries
from . import _rccsd_contractions as contractions
from .coupled_cluster import (
    RCCSDLeftResiduals,
    RCCSDRightResiduals,
    _build_lagrangian,
    derive_rccsd_left,
    derive_rccsd_right,
)
from .rccsd_rdms import RCCSDRDMs, derive_rccsd_rdms
from .rdm import RDMBlock


DRESSED_FOCK = TensorSymbol("f_dressed", 2, 1, latex_name=r"\widetilde f")
DRESSED_INTEGRALS = TensorSymbol(
    "u_dressed", 4, 2, simultaneous_column_symmetries(2), r"\widetilde u"
)
DRESSED_REFERENCE = TensorSymbol("ref_dressed", 0, latex_name=r"\widetilde E_0")
EXCHANGE_INTEGRALS = TensorSymbol("L", 4, 2, simultaneous_column_symmetries(2))
EXCHANGE_DOUBLES = TensorSymbol(
    "B", 4, 2, simultaneous_column_symmetries(2), r"\widehat t"
)
DRESSED_ONE_BODY_BLOCK = TensorSymbol("F", 2, 1)
DRESSED_TWO_BODY_BLOCK = TensorSymbol("W", 4, 2)
RIGHT_MIXED_BLOCK = TensorSymbol("Wr", 4, 2, latex_name=r"\mathcal W")
DOUBLES_DENSITY = TensorSymbol("G", 2, 1)
PAIR_DENSITY = TensorSymbol("C", 4, 2, simultaneous_column_symmetries(2))
_OCCUPIED_PROJECTOR = TensorSymbol("P_o", 2, 1)
_DIFFERENCE_DENSITY = TensorSymbol("D", 2, 1)
_T2_ONE_RDM = TensorSymbol("gamma_T2", 2, 1)
_T2_TWO_RDM = TensorSymbol("Gamma_T2", 4, 2)

_SYMBOLS = {
    "E": DRESSED_REFERENCE,
    "f": DRESSED_FOCK,
    "u": DRESSED_INTEGRALS,
    "F": DRESSED_ONE_BODY_BLOCK,
    "W": DRESSED_TWO_BODY_BLOCK,
    "Wr": RIGHT_MIXED_BLOCK,
    "L": EXCHANGE_INTEGRALS,
    "B": EXCHANGE_DOUBLES,
    "G": DOUBLES_DENSITY,
    "C": PAIR_DENSITY,
    "t": {2: RCCSD_T1, 4: RCCSD_T2},
    "l": {2: RCCSD_LAMBDA1, 4: RCCSD_LAMBDA2},
}


@dataclass(frozen=True, slots=True)
class TensorDefinition:
    """One intermediate block in its declared external orbital index order."""

    symbol: TensorSymbol
    indices: tuple[Index, ...]
    expression: Expression

    @property
    def label(self) -> Tensor:
        return self.symbol(*self.indices)


@dataclass(frozen=True, slots=True)
class RCCSDFactorization:
    """Verified residuals and normal-ordered densities using a T1 transform."""

    intermediates: tuple[TensorDefinition, ...]
    right: RCCSDRightResiduals
    left: RCCSDLeftResiduals
    normal_rdms: RCCSDRDMs


def _index(name: str, *, dummy: bool = False) -> Index:
    factory = virtual if name in "abcdefgh" else occupied
    return factory(name, dummy=dummy)


def _polynomial(free: str, terms, *, symbols=_SYMBOLS) -> Expression:
    """Assemble displayed contractions such as (2, 'l:ia F:jb')."""

    result = []
    for coefficient, monomial in terms:
        factors = []
        for token in monomial.split():
            key, slots = token.split(":")
            indices = tuple(_index(name, dummy=name not in free) for name in slots)
            symbol = symbols[key]
            if isinstance(symbol, dict):
                symbol = symbol[len(indices)]
            factors.append(symbol(*indices))
        result.append(Term(coefficient, tuple(factors)))
    return Expression.from_terms(result)


def _exchange(expression: Expression, indices: tuple[Index, ...]) -> Expression:
    p, q, r, s = indices
    return expression + permute_expression(expression, {p: q, q: p, r: s, s: r})


def _key(tensor: Tensor) -> tuple[TensorSymbol, tuple[OrbitalSpace, ...]]:
    return tensor.symbol, tuple(index.space for index in tensor.indices)


def _expand(
    expression: Expression, definition_for: Callable[[Tensor], TensorDefinition | None]
) -> Expression:
    """Inline definitions, keeping each term's contracted indices in scope."""

    def expand_term(term: Term):
        for position, factor in enumerate(term.factors):
            if not isinstance(factor, Tensor):
                continue
            definition = definition_for(factor)
            if definition is None:
                continue
            bindings = dict(zip(definition.indices, factor.indices, strict=True))
            surrounding = term.factors[:position] + term.factors[position + 1 :]
            for inner in definition.expression:
                inner = _freshen_right_dummies(term, inner)
                bound_factors = tuple(
                    value.replace_indices(bindings) for value in inner.factors
                )
                yield from expand_term(
                    Term(
                        term.coefficient * inner.coefficient,
                        surrounding + bound_factors,
                    )
                )
            return
        yield term

    return Expression.from_terms(
        expanded for term in expression for expanded in expand_term(term)
    )


def _orbital_factors(
    indices: tuple[Index, ...], upper_count: int, *, operator: bool = False
):
    """Expand the nonzero triangular matrix entries on each transformed slot."""

    choices = []
    for position, index in enumerate(indices):
        creation = position < upper_count
        slots = [(index, 1, ())]
        switch_from = (
            OrbitalSpace.OCCUPIED if creation == operator else OrbitalSpace.VIRTUAL
        )
        if index.space == switch_from:
            if index.space == OrbitalSpace.OCCUPIED:
                other = virtual(f"dress{position}", dummy=True)
                factor = RCCSD_T1(other, index)
            else:
                other = occupied(f"dress{position}", dummy=True)
                factor = RCCSD_T1(index, other)
            slots.append((other, -1 if creation else 1, (factor,)))
        choices.append(slots)
    for transformed in product(*choices):
        source, signs, factors = zip(*transformed, strict=True)
        yield source, (-1) ** signs.count(-1), sum(factors, ())


def _orbital_terms(
    symbol: TensorSymbol, indices: tuple[Index, ...], *, operator: bool = False
):
    return (
        Term(sign, factors + (symbol(*source),))
        for source, sign, factors in _orbital_factors(
            indices, symbol.upper_count, operator=operator
        )
    )


@lru_cache(maxsize=None)
def _dressed_definition(
    symbol: TensorSymbol, spaces: tuple[OrbitalSpace, ...]
) -> TensorDefinition | None:
    indices = tuple(Index(f"slot{k}", space) for k, space in enumerate(spaces))
    if symbol == DRESSED_INTEGRALS:
        return TensorDefinition(
            symbol,
            indices,
            Expression.from_terms(_orbital_terms(TWO_ELECTRON, indices)),
        )
    if symbol == DRESSED_FOCK:
        p, q = indices
        i = occupied("trace", dummy=True)
        # Undo bare normal ordering before dressing h, then add the mean
        # field of the transformed two-electron tensor at the same reference.
        terms = [
            Term(sign * weight, factors + (value,))
            for (P, Q), sign, factors in _orbital_factors(indices, 1)
            for weight, value in (
                (1, FOCK(P, Q)),
                (-2, TWO_ELECTRON(P, i, Q, i)),
                (1, TWO_ELECTRON(P, i, i, Q)),
            )
        ]
        terms.extend(
            term.scale(weight)
            for slots, weight in (((p, i, q, i), 2), ((p, i, i, q), -1))
            for term in _orbital_terms(TWO_ELECTRON, slots)
        )
        return TensorDefinition(symbol, indices, Expression.from_terms(terms))
    if symbol == DRESSED_REFERENCE:
        a, b = (virtual(name, dummy=True) for name in "ab")
        i, j = (occupied(name, dummy=True) for name in "ij")
        t1 = (RCCSD_T1(a, i), RCCSD_T1(b, j))
        return TensorDefinition(
            symbol,
            (),
            Expression.from_terms(
                (
                    Term(factors=(REFERENCE_ENERGY(),)),
                    Term(2, factors=(FOCK(i, a), t1[0])),
                    Term(2, factors=(TWO_ELECTRON(i, j, a, b), *t1)),
                    Term(-1, factors=(TWO_ELECTRON(i, j, b, a), *t1)),
                )
            ),
        )
    return None


@lru_cache(maxsize=None)
def _exchange_definition(
    symbol: TensorSymbol, spaces: tuple[OrbitalSpace, ...]
) -> TensorDefinition | None:
    if symbol not in (EXCHANGE_INTEGRALS, EXCHANGE_DOUBLES):
        return None
    p, q, r, s = (Index(f"slot{k}", space) for k, space in enumerate(spaces))
    base = DRESSED_INTEGRALS if symbol == EXCHANGE_INTEGRALS else RCCSD_T2
    return TensorDefinition(
        symbol,
        (p, q, r, s),
        Expression.from_terms(
            (
                Term(2, factors=(base(p, q, r, s),)),
                Term(-1, factors=(base(p, q, s, r),)),
            )
        ),
    )


def _normal_density_blocks(full: RCCSDRDMs) -> RCCSDRDMs:
    one_body = []
    for block in full.one_body:
        slots = "".join(index.name for index in block.indices)
        one_body.append(
            RDMBlock(
                1,
                block.label.replace(r"\gamma", "D"),
                block.indices,
                _polynomial(slots, contractions.normal_one_body[slots]),
            )
        )

    two_body = []
    for block in full.two_body:
        slots = "".join(index.name for index in block.indices)
        explicit, paired = contractions.normal_two_body[slots]
        expression = _polynomial(slots, explicit)
        if paired:
            expression += _exchange(_polynomial(slots, paired), block.indices)
        label = block.label.replace(
            r"\Gamma", r"\left(\Gamma_{\mathrm N}^{[2]}\right)", 1
        )
        two_body.append(RDMBlock(2, label, block.indices, expression))
    return RCCSDRDMs(tuple(one_body), tuple(two_body))


def _t2_density_definitions(normal: RCCSDRDMs) -> tuple[TensorDefinition, ...]:
    """Restore occupied-reference terms before reversing the T1 dressing."""

    definitions = []
    projector, difference = _OCCUPIED_PROJECTOR, _DIFFERENCE_DENSITY
    for block in normal.one_body:
        p, q = block.indices
        definitions.append(TensorDefinition(difference, (q, p), block.expression))
        definitions.append(
            TensorDefinition(
                _T2_ONE_RDM, (p, q), block.expression + Term(2, (projector(q, p),))
            )
        )
    for block in normal.two_body:
        p, q, r, s = block.indices
        reference = Expression.from_terms(
            (
                Term(4, (projector(r, p), projector(s, q))),
                Term(-2, (projector(s, p), projector(r, q))),
            )
        )
        spectators = _exchange(
            Expression.from_terms(
                (
                    Term(2, (projector(r, p), difference(s, q))),
                    Term(-1, (projector(s, p), difference(r, q))),
                )
            ),
            block.indices,
        )
        definitions.append(
            TensorDefinition(
                _T2_TWO_RDM, block.indices, block.expression + reference + spectators
            )
        )
    return tuple(definitions)


def _require_exact(label: str, actual: Expression, expected: Expression) -> None:
    if actual != expected:
        difference = actual - expected
        raise AssertionError(
            f"RCCSD factorization of {label} changes {difference.term_count} terms"
        )


@lru_cache(maxsize=1)
def factor_rccsd() -> RCCSDFactorization:
    """Build and exactly verify common RCCSD intermediates and compact equations."""

    intermediates = tuple(
        TensorDefinition(
            _SYMBOLS[symbol],
            tuple(map(_index, slots)),
            _polynomial(slots, terms),
        )
        for symbol, slots, terms in contractions.blocks
    )
    pair_indices = tuple(map(_index, "abij"))
    right = RCCSDRightResiduals(
        _polynomial("", ((1, "E:"), *contractions.right_energy_correlation)),
        _polynomial("ai", contractions.right_singles),
        _polynomial("abij", contractions.right_doubles_explicit)
        + _exchange(_polynomial("abij", contractions.right_doubles_pair), pair_indices),
    )
    left = RCCSDLeftResiduals(
        _build_lagrangian(right),
        _polynomial("ia", contractions.left_singles),
        _exchange(_polynomial("ijab", contractions.left_doubles_pair), pair_indices),
    )

    full = derive_rccsd_rdms()
    normal = _normal_density_blocks(full)
    definitions = {
        _key(definition.label): definition
        for definition in (*intermediates, *_t2_density_definitions(normal))
    }

    def definition_for(factor: Tensor) -> TensorDefinition | None:
        key = _key(factor)
        definition = definitions.get(key)
        if definition is not None:
            return definition
        if factor.symbol == _T2_TWO_RDM:
            p, q, r, s = factor.indices
            other = definitions.get(_key(_T2_TWO_RDM(q, p, s, r)))
            if other is not None:
                p, q, r, s = other.indices
                return TensorDefinition(other.symbol, (q, p, s, r), other.expression)
        if factor.symbol == _OCCUPIED_PROJECTOR:
            spaces = key[1]
            p, q = (
                Index(name, space) for name, space in zip("pq", spaces, strict=True)
            )
            expression = Expression.zero()
            if all(space == OrbitalSpace.OCCUPIED for space in spaces):
                expression = Expression.from_terms((Term(factors=(Delta(p, q),)),))
            return TensorDefinition(factor.symbol, (p, q), expression)
        return _exchange_definition(*key) or _dressed_definition(*key)

    expanded_right = derive_rccsd_right("ccsd")
    expanded_left = derive_rccsd_left("ccsd")
    for label, candidate, expected in (
        ("energy", right.energy, expanded_right.energy),
        ("right singles", right.singles, expanded_right.singles),
        ("right doubles", right.doubles, expanded_right.doubles),
        ("Lagrangian", left.lagrangian, expanded_left.lagrangian),
        ("left singles", left.singles, expanded_left.singles),
        ("left doubles", left.doubles, expanded_left.doubles),
    ):
        assert candidate is not None and expected is not None
        _require_exact(label, _expand(candidate, definition_for), expected)

    for symbol, blocks in (
        (_T2_ONE_RDM, full.one_body),
        (_T2_TWO_RDM, full.two_body),
    ):
        for block in blocks:
            transformed = Expression.from_terms(
                _orbital_terms(symbol, block.indices, operator=True)
            )
            expanded = _expand(transformed, definition_for)
            _require_exact(block.label, expanded, block.expression)
    return RCCSDFactorization(intermediates, right, left, normal)
