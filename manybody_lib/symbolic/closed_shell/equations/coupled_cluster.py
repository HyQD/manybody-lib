"""Closed-shell coupled-cluster energies and amplitude residuals."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import permutations

from ..bch import connected_bch, excitation_grade
from ..commutators import commutator, multiply
from ..expressions import Expression, Term
from ..hamiltonian import build_normal_ordered_hamiltonian
from ..indices import Index, IndexRole, occupied, virtual
from ..manifolds.hjo import build_hjo_dual_projector, right_excitation
from ..manifolds.rccsd import (
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    build_rccsd_cluster,
    build_rccsd_lambda,
)
from ..reference import reference_expectation
from ..tensors import Delta, Tensor, TensorSymbol


_METHOD_RANKS = {"ccs": (1,), "ccd": (2,), "ccsd": (1, 2)}
_T1_INDICES = (virtual("a"), occupied("i"))
_T2_INDICES = (virtual("a"), virtual("b"), occupied("i"), occupied("j"))


@dataclass(frozen=True, slots=True)
class RCCSDRightResiduals:
    """Total electronic energy and HJO-dual residuals for the selected ranks."""

    energy: Expression
    singles: Expression | None
    doubles: Expression | None


@dataclass(frozen=True, slots=True)
class RCCSDLeftResiduals:
    """Electronic CC Lagrangian and its HJO-metric amplitude derivatives."""

    lagrangian: Expression
    singles: Expression | None
    doubles: Expression | None


def _method_ranks(method: str) -> tuple[int, ...]:
    try:
        return _METHOD_RANKS[method.lower()]
    except KeyError as error:
        raise ValueError("method must be 'ccs', 'ccd', or 'ccsd'") from error


def _cluster_for_ranks(ranks: tuple[int, ...]) -> Expression:
    return Expression(
        tuple(term for term in build_rccsd_cluster() if len(term.operators) in ranks)
    )


def _grade_sector(expression: Expression, rank: int) -> Expression:
    return Expression(
        tuple(term for term in expression if excitation_grade(term.operators) == rank)
    )


@lru_cache(maxsize=3)
def derive_rccsd_right(method: str = "ccsd") -> RCCSDRightResiduals:
    """Derive closed-shell CCS, CCD, or CCSD right equations exactly."""

    ranks = _method_ranks(method)
    transformed = connected_bch(
        build_normal_ordered_hamiltonian(),
        _cluster_for_ranks(ranks),
        max_grade=max(ranks),
    )
    components = {}
    for rank in (0, *ranks):
        sector = _grade_sector(transformed, rank)
        components[rank] = reference_expectation(
            multiply(build_hjo_dual_projector(rank), sector)
        )
    return RCCSDRightResiduals(components[0], components.get(1), components.get(2))


def _build_lagrangian(right: RCCSDRightResiduals) -> Expression:
    a, b, i, j = _T2_INDICES
    terms = list(right.energy)
    for residual, multiplier, weight in (
        (right.singles, RCCSD_LAMBDA1(i, a), 1),
        (right.doubles, RCCSD_LAMBDA2(i, j, a, b), Fraction(1, 2)),
    ):
        if residual is None:
            continue
        terms.extend(_bind_residual(residual, multiplier, weight))
    return Expression.from_terms(terms)


def _bind_residual(
    residual: Expression, multiplier: Tensor, weight: int | Fraction
) -> Iterator[Term]:
    """Contract the free projection slots with an independent multiplier."""

    # Residual dummies already have numbered names, distinct from the free
    # labels removed by this contraction.
    bindings = {
        index: Index(index.name, index.space, IndexRole.DUMMY)
        for index in multiplier.indices
    }
    return (
        Term(
            weight * term.coefficient,
            tuple(
                factor.replace_indices(bindings)
                for factor in (*term.factors, multiplier)
            ),
        )
        for term in residual
    )


def _tensor_derivative(
    expression: Expression, symbol: TensorSymbol, indices: tuple[Index, ...]
) -> Expression:
    """Differentiate a scalar expression with respect to one dense tensor entry."""

    return Expression.from_terms(
        Term(
            term.coefficient,
            term.factors[:position]
            + term.factors[position + 1 :]
            + tuple(
                Delta(bound, external)
                for bound, external in zip(factor.indices, indices, strict=True)
            ),
        )
        for term in expression
        for position, factor in enumerate(term.factors)
        if isinstance(factor, Tensor)
        and factor.symbol == symbol
        and not factor.conjugated
    )


def _coordinate_derivative(
    lagrangian: Expression, symbol: TensorSymbol, indices: tuple[Index, ...]
) -> Expression:
    """Differentiate under the ordered-index pairing with weight 1/r!."""

    dense = _tensor_derivative(lagrangian, symbol, indices)
    rank = len(indices) // 2
    if rank == 1:
        return dense

    # The r! in the derivative cancels the average over column permutations.
    terms = []
    for permutation in permutations(range(rank)):
        permuted = tuple(indices[p] for p in permutation) + tuple(
            indices[rank + p] for p in permutation
        )
        substitutions = dict(zip(indices, permuted, strict=True))
        terms.extend(
            Term(
                term.coefficient,
                tuple(factor.replace_indices(substitutions) for factor in term.factors),
            )
            for term in dense
        )
    return Expression.from_terms(terms)


@lru_cache(maxsize=3)
def derive_rccsd_left(method: str = "ccsd") -> RCCSDLeftResiduals:
    """Differentiate the closed-shell CC Lagrangian in pair-symmetric coordinates."""

    right = derive_rccsd_right(method)
    lagrangian = _build_lagrangian(right)
    singles = doubles = None
    if right.singles is not None:
        singles = _coordinate_derivative(lagrangian, RCCSD_T1, _T1_INDICES)
    if right.doubles is not None:
        doubles = _coordinate_derivative(lagrangian, RCCSD_T2, _T2_INDICES)
    return RCCSDLeftResiduals(lagrangian, singles, doubles)


def _project_rccsd_left_commutator(rank: int, method: str = "ccsd") -> Expression:
    """Independently project exp(-T) [H, X] exp(T) against 1 + Lambda."""

    ranks = _method_ranks(method)
    if rank not in ranks:
        raise ValueError(f"excitation rank {rank} is not included in {method}")
    indices = _T1_INDICES if rank == 1 else _T2_INDICES
    transformed = connected_bch(
        commutator(build_normal_ordered_hamiltonian(), right_excitation(rank, indices)),
        _cluster_for_ranks(ranks),
        max_grade=max(ranks),
    )
    return _project_against_multiplier(transformed, ranks)


def _project_against_multiplier(
    operator: Expression, ranks: tuple[int, ...]
) -> Expression:
    """Take the reference expectation with the matching 1 + Lambda sectors."""

    bra = Expression.from_terms((Term(), *build_rccsd_lambda()))
    return Expression.from_terms(
        term
        for projection_rank in (0, *ranks)
        for term in reference_expectation(
            multiply(
                _grade_sector(bra, -projection_rank),
                _grade_sector(operator, projection_rank),
            )
        )
    )
