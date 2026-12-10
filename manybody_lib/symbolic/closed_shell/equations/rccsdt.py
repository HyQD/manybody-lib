"""Exact original-integral residual equations for closed-shell CCSDT and CCDT."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from ..bch import connected_bch, excitation_grade
from ..commutators import commutator, multiply
from ..expressions import Expression, Term
from ..hamiltonian import build_normal_ordered_hamiltonian
from ..indices import Index, occupied, virtual
from ..manifolds.hjo import build_hjo_dual_projector
from ..manifolds.matthews import (
    apply_matthews_pseudoinverse,
    matthews_covariant_projector,
    matthews_right_excitation,
)
from ..manifolds.rccsd import RCCSD_T1, RCCSD_T2
from ..manifolds.rccsdt import (
    RCCSDT_LAMBDA3,
    RCCSDT_T3,
    build_rccsdt_triples_cluster,
)
from ..reference import reference_expectation
from .coupled_cluster import (
    RCCSDLeftResiduals,
    RCCSDRightResiduals,
    _bind_residual,
    _build_lagrangian,
    _cluster_for_ranks,
    _coordinate_derivative,
    _grade_sector,
    _method_ranks,
    _project_against_multiplier,
    _T1_INDICES,
    _T2_INDICES,
    derive_rccsd_right,
)


_LOWER_MODELS = {"ccsdt": "ccsd", "ccdt": "ccd"}
_T3_INDICES = tuple(map(virtual, "abc")) + tuple(map(occupied, "ijk"))
_TRIPLES_BRA = tuple(virtual(f"x{slot}") for slot in range(3)) + tuple(
    occupied(f"y{slot}") for slot in range(3)
)
_TRIPLES_WEIGHT = Fraction(1, 6)


@dataclass(frozen=True, slots=True)
class RCCSDTRightResiduals(RCCSDRightResiduals):
    """Electronic energy and metric-resolved right residuals through triples."""

    triples: Expression


@dataclass(frozen=True, slots=True)
class RCCSDTLeftResiduals(RCCSDLeftResiduals):
    """CC Lagrangian and bilinear amplitude derivatives through triples."""

    triples: Expression


def _lower_model(method: str) -> str:
    try:
        return _LOWER_MODELS[method.lower()]
    except KeyError as error:
        raise ValueError("method must be 'ccsdt' or 'ccdt'") from error


def _transform(
    seed: Expression, lower_ranks: tuple[int, ...]
) -> tuple[Expression, Expression]:
    lower = connected_bch(seed, _cluster_for_ranks(lower_ranks), max_grade=3)
    # Pure excitations commute. Since the original two-body Hamiltonian has
    # grade >= -2, only one T3 commutator can enter a projection of rank <= 3.
    through_grade_zero = Expression(
        tuple(term for term in lower if excitation_grade(term.operators) <= 0)
    )
    triples_correction = commutator(through_grade_zero, build_rccsdt_triples_cluster())
    return lower, triples_correction


def _project_triples(sector: Expression, indices: tuple[Index, ...]) -> Expression:
    # The covariant bra has a single word and only free labels. Prefix it
    # directly and collect once the reference expectation is scalar.
    (projector,) = matthews_covariant_projector(3, indices)
    raw = reference_expectation(
        Expression(
            tuple(
                Term(term.coefficient, term.factors, projector.operators * term.operators)
                for term in sector
            )
        )
    )
    return apply_matthews_pseudoinverse(raw, indices[3:])


def derive_rccsdt_right(method: str = "ccsdt") -> RCCSDTRightResiduals:
    """Derive RCCSDT or RCCDT right equations with explicit singles for RCCSDT."""

    return _derive_rccsdt_right(_lower_model(method))


@cache
def _derive_rccsdt_right(lower_model: str) -> RCCSDTRightResiduals:
    lower_ranks = _method_ranks(lower_model)
    base = derive_rccsd_right(lower_model)
    lower, correction = _transform(build_normal_ordered_hamiltonian(), lower_ranks)

    def corrected(rank: int, residual: Expression | None) -> Expression | None:
        if residual is None:
            return None
        delta = reference_expectation(
            multiply(build_hjo_dual_projector(rank), _grade_sector(correction, rank))
        )
        return residual + delta

    triples = _project_triples(
        _grade_sector(lower, 3) + _grade_sector(correction, 3), _T3_INDICES
    )
    return RCCSDTRightResiduals(
        base.energy, corrected(1, base.singles), corrected(2, base.doubles), triples
    )


def derive_rccsdt_left(method: str = "ccsdt") -> RCCSDTLeftResiduals:
    """Differentiate the RCCSDT or RCCDT Lagrangian at arbitrary amplitudes."""

    return _derive_rccsdt_left(_lower_model(method))


@cache
def _rccsdt_lagrangian(lower_model: str) -> Expression:
    right = _derive_rccsdt_right(lower_model)
    multiplier = RCCSDT_LAMBDA3(*_T3_INDICES[3:], *_T3_INDICES[:3])
    triples_terms = _bind_residual(right.triples, multiplier, _TRIPLES_WEIGHT)
    return Expression.from_terms((*_build_lagrangian(right), *triples_terms))


@cache
def _derive_rccsdt_left(lower_model: str) -> RCCSDTLeftResiduals:
    lagrangian = _rccsdt_lagrangian(lower_model)
    singles = (
        _coordinate_derivative(lagrangian, RCCSD_T1, _T1_INDICES)
        if 1 in _method_ranks(lower_model)
        else None
    )
    doubles = _coordinate_derivative(lagrangian, RCCSD_T2, _T2_INDICES)
    # The derivative is with respect to the primal T3 coordinates. The
    # multiplier already carries the dual, so no further G+ acts here.
    triples = _coordinate_derivative(lagrangian, RCCSDT_T3, _T3_INDICES)
    return RCCSDTLeftResiduals(lagrangian, singles, doubles, triples)


@cache
def _project_rccsdt_left_commutator(rank: int, method: str = "ccsdt") -> Expression:
    """Independently project the connected transform of [H, X_rank]."""

    lower_ranks = _method_ranks(_lower_model(method))
    if rank not in (*lower_ranks, 3):
        raise ValueError(f"excitation rank {rank} is not included in {method}")
    indices = (_T1_INDICES, _T2_INDICES, _T3_INDICES)[rank - 1]
    seed = commutator(
        build_normal_ordered_hamiltonian(), matthews_right_excitation(rank, indices)
    )
    lower, correction = _transform(seed, lower_ranks)
    return _project_with_triples_multiplier(lower + correction, lower_ranks)


def _project_with_triples_multiplier(
    transformed: Expression, lower_ranks: tuple[int, ...]
) -> Expression:
    """Take the reference expectation with the retained 1 + Lambda sectors."""

    through_doubles = _project_against_multiplier(transformed, lower_ranks)
    triples = _project_triples(_grade_sector(transformed, 3), _TRIPLES_BRA)
    multiplier = RCCSDT_LAMBDA3(*_TRIPLES_BRA[3:], *_TRIPLES_BRA[:3])
    return Expression.from_terms(
        (*through_doubles, *_bind_residual(triples, multiplier, _TRIPLES_WEIGHT))
    )
