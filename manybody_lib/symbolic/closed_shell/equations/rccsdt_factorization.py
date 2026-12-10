"""Exact intermediate factorization of closed-shell CCSDT and CCDT residuals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations

from ..expressions import Expression, Term
from ..hamiltonian import FOCK, REFERENCE_ENERGY, TWO_ELECTRON
from ..indices import Index, OrbitalSpace
from ..manifolds.rccsd import RCCSD_LAMBDA1, RCCSD_LAMBDA2, RCCSD_T1, RCCSD_T2
from ..manifolds.rccsdt import RCCSDT_LAMBDA3, RCCSDT_T3
from ..presentation import (
    ColumnPermutationPresentation,
    TriplesColumnPermutationPresentation,
    factor_column_permutation,
    factor_triples_column_permutations,
)
from ..tensors import Tensor, TensorSymbol
from .coupled_cluster import _T1_INDICES, _T2_INDICES
from .rccsd_factorization import (
    DRESSED_FOCK,
    DRESSED_INTEGRALS,
    DRESSED_REFERENCE,
    TensorDefinition,
    _dressed_definition,
    _exchange_definition,
    _expand,
    _key,
    factor_rccsd,
)
from .rccsdt import _T3_INDICES, derive_rccsdt_left, derive_rccsdt_right


_DRESS = {
    FOCK: DRESSED_FOCK,
    TWO_ELECTRON: DRESSED_INTEGRALS,
    REFERENCE_ENERGY: DRESSED_REFERENCE,
}
_AMPLITUDES = (RCCSD_T2, RCCSDT_T3)
_MULTIPLIERS = (RCCSD_LAMBDA1, RCCSD_LAMBDA2, RCCSDT_LAMBDA3)
_TRIPLES = (RCCSDT_T3, RCCSDT_LAMBDA3)
_SINGLES = (RCCSD_T1, RCCSD_LAMBDA1)
_INDICES = ((), _T1_INDICES, _T2_INDICES, _T3_INDICES)
_RIGHT_LABELS = (
    r"E_{\mathrm{CC}}", r"R^{a}_{i}", r"R^{ab}_{ij}", r"R^{abc}_{ijk}"
)
_LEFT_LABELS = (
    "", r"\widetilde R^{i}_{a}", r"\widetilde R^{ij}_{ab}", r"\widetilde R^{ijk}_{abc}"
)


@dataclass(frozen=True, slots=True)
class FactoredSector:
    """One residual sector with its index order and permutation sums."""

    rank: int
    label: str
    indices: tuple[Index, ...]
    polynomial: Expression | ColumnPermutationPresentation | TriplesColumnPermutationPresentation

    def expand_permutations(self) -> Expression:
        if isinstance(self.polynomial, Expression):
            return self.polynomial
        return self.polynomial.expand()


@dataclass(frozen=True, slots=True)
class FactoredMethod:
    """The matched right and multiplier sectors of one truncation."""

    method: str
    right: tuple[FactoredSector, ...]
    left: tuple[FactoredSector, ...]


@dataclass(frozen=True, slots=True)
class RCCSDTFactorization:
    """The verified factored equations and a common intermediate dictionary."""

    intermediates: tuple[TensorDefinition, ...]
    methods: tuple[FactoredMethod, ...]


def _includes(term: Term, symbols: tuple[TensorSymbol, ...]) -> bool:
    return any(isinstance(factor, Tensor) and factor.symbol in symbols for factor in term.factors)


def _without(expression: Expression, symbols: tuple[TensorSymbol, ...]) -> Expression:
    return Expression(tuple(term for term in expression if not _includes(term, symbols)))


def _dressed_view(expression: Expression) -> Expression:
    # The pure T ranks commute. Setting T1 to zero in the polynomial and
    # dressing H gives the same projected right and commutator equations.
    return Expression.from_terms(
        Term(
            term.coefficient,
            tuple(
                _DRESS[factor.symbol](*factor.indices)
                if isinstance(factor, Tensor) and factor.symbol in _DRESS else factor
                for factor in term.factors
            ),
        )
        for term in _without(expression, (RCCSD_T1,))
    )


def _split(term: Term, output: tuple[Index, ...], side: str):
    """Choose the factors of one Hamiltonian or partial-density intermediate."""

    if any(not isinstance(factor, Tensor) for factor in term.factors):
        return None
    factors = term.factors
    amplitudes = [i for i, factor in enumerate(factors) if factor.symbol in _AMPLITUDES]
    if not amplitudes:
        return None
    if side == "right":
        # Leave the highest excitation outside the Hamiltonian block.
        cluster = max(amplitudes, key=lambda slot: factors[slot].symbol.rank)
        candidates = (tuple(i for i in range(len(factors)) if i != cluster),)
        multiplier_rank = 0
    else:
        multipliers = [i for i, factor in enumerate(factors) if factor.symbol in _MULTIPLIERS]
        if len(multipliers) != 1:
            return None
        (multiplier,) = multipliers
        candidates = (
            tuple(sorted((multiplier, *subset)))
            for count in range(1, len(amplitudes) + 1)
            for subset in combinations(amplitudes, count)
        )
        multiplier_rank = factors[multiplier].symbol.rank

    best = None
    for positions in candidates:
        inner = tuple(factors[i] for i in positions)
        outer = tuple(factor for i, factor in enumerate(factors) if i not in positions)
        inside = {index for factor in inner for index in factor.indices}
        outside = {*output, *(index for factor in outer for index in factor.indices)}
        boundary = inside & outside
        if len(boundary) not in (2, 4, 6):
            continue
        if side == "left" and boundary == inside:
            continue
        score = (len(boundary), -len(inside - boundary), -len(inner))
        if best is None or score < best[0]:
            best = score, inner, outer, boundary, multiplier_rank
    return None if best is None else best[1:]


def _interface(inner, outer, boundary, output):
    """Order shared slots and pin their names on both sides of the split."""

    boundary_order = tuple(
        index
        for index in dict.fromkeys((*output, *(i for factor in outer for i in factor.indices)))
        if index in boundary
    )
    variance = Counter()
    for factor in inner:
        n_upper = factor.symbol.upper_count
        variance.update(factor.indices[:n_upper])
        variance.subtract(factor.indices[n_upper:])
    ordered = tuple(i for i in boundary_order if variance[i] > 0) + tuple(
        i for i in boundary_order if variance[i] <= 0
    )
    n_upper = sum(variance[index] > 0 for index in ordered)

    # Only dummies on the exterior need stable names for grouping.
    labels = dict.fromkeys(i for factor in outer for i in factor.indices if i.is_dummy)
    names = {i: i.renamed(f"link{k}") for k, i in enumerate(labels)}
    exterior = tuple(factor.replace_indices(names) for factor in outer)
    attached = tuple(names.get(i, i) for i in ordered)

    occupied_names = iter("ijklmn")
    virtual_names = iter("abcdef")
    slots = tuple(
        Index(
            next(occupied_names if i.space is OrbitalSpace.OCCUPIED else virtual_names),
            i.space,
        )
        for i in ordered
    )
    interior = tuple(
        factor.replace_indices(dict(zip(ordered, slots, strict=True))) for factor in inner
    )
    return exterior, attached, slots, n_upper, interior


class _Intermediates:
    def __init__(self):
        self.definitions = {}
        self.counts = Counter()

    def tensor(self, family, slots, n_upper, expression):
        # Factor out the leading rational so proportional blocks share a name.
        factor = expression.terms[0].coefficient
        normalized = expression.scale(1 / factor.real)
        key = (family, slots, n_upper, normalized)
        if key not in self.definitions:
            self.counts[family] += 1
            number = self.counts[family]
            bare_name = {
                "F": "F", "W": "W", "W3": r"W^{[3]}",
                "D": "D", "Gamma": r"\Gamma", "Gamma3": r"\Gamma^{[3]}",
            }[family]
            symbol = TensorSymbol(
                f"triples_{family}_{number}",
                len(slots),
                n_upper,
                latex_name=rf"{{{bare_name}_{{{number}}}}}",
            )
            self.definitions[key] = TensorDefinition(symbol, slots, normalized)
        return factor, self.definitions[key].symbol

    def factor(self, expression, indices, side):
        groups = {}
        kept = []
        for term in expression:
            split = _split(term, indices, side)
            if split is None:
                kept.append(term)
                continue
            inner, outer, boundary, multiplier_rank = split
            exterior, attached, slots, n_upper, interior = _interface(
                inner, outer, boundary, indices
            )
            key = exterior, attached, slots, n_upper, multiplier_rank
            groups.setdefault(key, []).append((term, Term(term.coefficient, interior)))
        for (outer, attached, slots, n_upper, _), terms in groups.items():
            inside = Expression.from_terms(interior for _, interior in terms)
            if not inside:
                continue
            if inside.term_count == 1 and len(inside.terms[0].factors) == 1:
                kept.extend(original for original, _ in terms)
                continue
            families = ("F", "W", "W3") if side == "right" else ("D", "Gamma", "Gamma3")
            family = families[len(slots) // 2 - 1]
            scale, symbol = self.tensor(family, slots, n_upper, inside)
            kept.append(Term(scale, (*outer, symbol(*attached))))
        return Expression.from_terms(kept)


def _compact_sector(rank, side, higher, baseline, registry):
    indices = _INDICES[rank]
    label = (_RIGHT_LABELS if side == "right" else _LEFT_LABELS)[rank]
    if rank == 3:
        a, b, c, i, j, k = indices
        presentation = factor_triples_column_permutations(
            higher, upper_indices=(a, b, c), lower_indices=(i, j, k)
        )
        factored = replace(
            presentation,
            explicit=registry.factor(presentation.explicit, indices, side),
            groups=tuple(
                replace(group, representatives=registry.factor(group.representatives, indices, side))
                for group in presentation.groups
            ),
        )
    else:
        factored = baseline + registry.factor(higher, indices, side)
        if rank == 2:
            a, b, i, j = indices
            factored = factor_column_permutation(
                factored, first_upper=a, second_upper=b, first_lower=i, second_lower=j,
                operator_latex=r"\widehat{\mathcal P}^{ab}_{ij}",
            )
    return FactoredSector(rank, label, indices, factored)


def _build_method(method, reference, base, registry):
    right, left = reference
    sectors = []
    for side, equations, lower in (("right", right, base.right), ("left", left, base.left)):
        sections = []
        if side == "right":
            sections.append(FactoredSector(0, _RIGHT_LABELS[0], (), lower.energy))
        for rank, name in enumerate(("singles", "doubles", "triples"), start=1):
            residual = getattr(equations, name)
            if residual is None:
                continue
            higher = _dressed_view(
                residual if rank == 3 else Expression(
                    tuple(term for term in residual if _includes(term, _TRIPLES))
                )
            )
            baseline = Expression.zero() if rank == 3 else getattr(lower, name)
            if method == "ccdt":
                baseline = _without(baseline, _SINGLES)
            sections.append(_compact_sector(rank, side, higher, baseline, registry))
        sectors.append(tuple(sections))
    return FactoredMethod(method, *sectors)


def _check_expansion(methods, definitions, reference):
    by_label = {_key(definition.label): definition for definition in definitions}
    expanded = {}
    for method in methods:
        references = reference[method.method]
        for side, sectors, expected in (
            ("right", method.right, references[0]),
            ("left", method.left, references[1]),
        ):
            @cache
            def resolve(factor):
                key = _key(factor)
                definition = (
                    by_label.get(key) or _exchange_definition(*key) or _dressed_definition(*key)
                )
                if definition is not None and method.method == "ccdt":
                    return replace(definition, expression=_without(definition.expression, _SINGLES))
                return definition

            for sector in sectors:
                name = ("energy", "singles", "doubles", "triples")[sector.rank]
                result = _expand(sector.expand_permutations(), resolve)
                if result != getattr(expected, name):
                    difference = result - getattr(expected, name)
                    raise AssertionError(
                        f"{method.method} {side} {name} differs in {difference.term_count} terms"
                    )
                expanded[method.method, side, sector.rank] = result
    for (method, side, rank), result in expanded.items():
        if method == "ccdt" and result != _without(expanded["ccsdt", side, rank], _SINGLES):
            raise AssertionError(f"RCCDT {side} rank {rank} differs from the singles-free limit")


@cache
def factor_rccsdt() -> RCCSDTFactorization:
    """Build, specialize, and re-expand both methods against their independent references."""

    methods = ("ccsdt", "ccdt")
    reference = {method: (derive_rccsdt_right(method), derive_rccsdt_left(method)) for method in methods}
    base = factor_rccsd()
    registry = _Intermediates()
    factored = tuple(_build_method(method, reference[method], base, registry) for method in methods)
    definitions = (*base.intermediates, *registry.definitions.values())
    _check_expansion(factored, definitions, reference)
    return RCCSDTFactorization(definitions, factored)
