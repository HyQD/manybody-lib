"""Exact spin-summed density matrices for closed-shell CCSDT and CCDT."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from ..expressions import Expression, Term
from ..hamiltonian import FOCK
from ..indices import Index
from ..manifolds.rccsd import RCCSD_LAMBDA1, RCCSD_T1
from ..operators import OneBodyOperator, OperatorWord, TwoBodyOperator
from ..tensors import Tensor
from .coupled_cluster import _method_ranks
from .rccsd_rdms import (
    RCCSDRDMs,
    _BARE_ONE_ELECTRON,
    _density_integral_derivative,
    _substitute_bare_integrals,
)
from .rccsdt import (
    _lower_model,
    _project_with_triples_multiplier,
    _rccsdt_lagrangian,
    _transform,
)
from .rdm import _ONE_BODY_SPECS, _TWO_BODY_SPECS, RDMBlock


_DENSITY_SPECS = (_ONE_BODY_SPECS, _TWO_BODY_SPECS)
_SINGLES = (RCCSD_T1, RCCSD_LAMBDA1)


@cache
def _operator_density(rank: int, indices: tuple[Index, ...]) -> Expression:
    operator = (OneBodyOperator if rank == 1 else TwoBodyOperator)(*indices)
    seed = Expression.from_terms((Term(operators=OperatorWord((operator,))),))
    lower_ranks = _method_ranks("ccsd")
    lower, correction = _transform(seed, lower_ranks)
    return _project_with_triples_multiplier(lower + correction, lower_ranks)


def _without_singles(expression: Expression) -> Expression:
    return Expression(
        tuple(
            term
            for term in expression
            if not any(
                isinstance(factor, Tensor) and factor.symbol in _SINGLES
                for factor in term.factors
            )
        )
    )


def _density_blocks(
    evaluate: Callable[[int, tuple[Index, ...]], Expression],
) -> RCCSDRDMs:
    return RCCSDRDMs(
        *(
            tuple(
                RDMBlock(rank, label, indices, evaluate(rank, indices))
                for label, indices in specs
            )
            for rank, specs in enumerate(_DENSITY_SPECS, start=1)
        )
    )


def derive_rccsdt_rdms(
    method: str = "ccsdt", *, normal_ordered: bool = False
) -> RCCSDRDMs:
    """Derive the four 1-RDM and ten independent 2-RDM orbital blocks.

    Full densities use connected BCH of the spin-free E and e operators,
    including the reference contribution. For the reference-normal-ordered
    option, differentiate the Lagrangian in f and u with E_ref held fixed.
    RCCDT retains doubles and triples only.
    """

    return _derive_rccsdt_rdms(_lower_model(method), normal_ordered)


@cache
def _derive_rccsdt_rdms(lower_model: str, normal_ordered: bool) -> RCCSDRDMs:
    if normal_ordered:
        return _density_derivatives(lower_model, normal_ordered)

    def evaluate(rank, indices):
        expression = _operator_density(rank, indices)
        return _without_singles(expression) if lower_model == "ccd" else expression

    return _density_blocks(evaluate)


@cache
def _density_derivatives(lower_model: str, normal_ordered: bool) -> RCCSDRDMs:
    lagrangian = _rccsdt_lagrangian(lower_model)
    one_electron = FOCK
    if not normal_ordered:
        lagrangian = _substitute_bare_integrals(lagrangian)
        one_electron = _BARE_ONE_ELECTRON

    return _density_blocks(
        lambda _, indices: _density_integral_derivative(lagrangian, one_electron, indices)
    )


def verify_rccsdt_rdms(method: str = "ccsdt") -> None:
    """Check every full BCH density block against the bare-integral derivative."""

    operator = derive_rccsdt_rdms(method)
    derivative = _density_derivatives(_lower_model(method), False)
    for expected, direct in zip(
        (*derivative.one_body, *derivative.two_body),
        (*operator.one_body, *operator.two_body),
        strict=True,
    ):
        if expected != direct:
            raise AssertionError(
                f"{method} density {direct.label} differs from the integral derivative"
            )
