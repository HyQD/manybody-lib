"""Full and reference-normal-ordered singlet EOM-CCSD transition densities."""

from __future__ import annotations

from functools import cache

from ..bch import connected_bch
from ..commutators import multiply
from ..expressions import Expression, Term
from ..hamiltonian import FOCK
from ..indices import Index
from ..manifolds.hjo import build_hjo_left_state, build_hjo_right_state
from ..manifolds.rccsd import RCCSD_LAMBDA1, RCCSD_LAMBDA2, build_rccsd_cluster
from ..operators import OneBodyOperator, TwoBodyOperator
from ..reference import reference_expectation
from ..tensors import Tensor
from .coupled_cluster import _grade_sector
from .eom_ccsd import (
    EOM_LEFT,
    EOM_RIGHT,
    _matrix_element,
    _trial_sectors,
    derive_eom_ccsd,
)
from .rccsd_rdms import (
    RCCSDRDMs,
    _BARE_ONE_ELECTRON,
    _density_integral_derivative,
    _substitute_bare_integrals,
    derive_rccsd_rdms,
)
from .rdm import _ONE_BODY_SPECS, _TWO_BODY_SPECS, RDMBlock


def _density_blocks(evaluate) -> RCCSDRDMs:
    return RCCSDRDMs(
        *(
            tuple(
                RDMBlock(rank, label, indices, evaluate(indices))
                for label, indices in specs
            )
            for rank, specs in enumerate((_ONE_BODY_SPECS, _TWO_BODY_SPECS), 1)
        )
    )


def _project_density(indices: tuple[Index, ...]) -> Expression:
    """Insert a bare E or e with fixed external labels between the two states."""
    seed = (OneBodyOperator if len(indices) == 2 else TwoBodyOperator)(*indices)
    transformed = connected_bch(seed, build_rccsd_cluster(), max_grade=2)
    left = _trial_sectors(build_hjo_left_state("cisd"), EOM_LEFT)
    right = _trial_sectors(build_hjo_right_state("cisd"), EOM_RIGHT)
    # Retain each grade that can connect the two ranks, including zero and
    # negative grades. The transform is complete before projecting onto L,R.
    return Expression.from_terms(
        term
        for m, bra in enumerate(left)
        for n, ket in enumerate(right)
        if (sector := _grade_sector(transformed, m - n))
        for term in reference_expectation(multiply(bra, multiply(sector, ket)))
    )


def rdms_from_actions(
    actions: dict[str, Expression], *, normal_ordered: bool = False
) -> RCCSDRDMs:
    """Extract density coefficients of <L, sigma_H(R)> at fixed T, L and R.

    With independent Eref, f and u these coefficients multiply normal-ordered
    strings. Substituting Eref and f first recovers the full densities.
    """
    element = _matrix_element(actions)
    one_body = FOCK
    if not normal_ordered:
        element = _substitute_bare_integrals(element)
        one_body = _BARE_ONE_ELECTRON
    return _density_blocks(
        lambda indices: _density_integral_derivative(element, one_body, indices)
    )


@cache
def derive_eom_ccsd_rdms(*, normal_ordered: bool = False) -> RCCSDRDMs:
    """Return four one-body and ten independent spin-summed two-body blocks.

    The two EOM vectors may have any overlap, including zero. No adjoint,
    normalization or stationarity condition is imposed.
    """
    if normal_ordered:
        return rdms_from_actions(derive_eom_ccsd("H"), normal_ordered=True)
    return _density_blocks(_project_density)


def _ground_state(expression: Expression) -> Expression:
    """Set R=1, L=1+Lambda in the HJO dual coordinates."""
    multipliers = {EOM_LEFT[1]: RCCSD_LAMBDA1, EOM_LEFT[2]: RCCSD_LAMBDA2}
    terms = []
    for term in expression:
        factors = []
        for factor in term.factors:
            if isinstance(factor, Tensor):
                if factor.symbol in EOM_RIGHT[1:]:
                    break
                if factor.symbol in (EOM_RIGHT[0], EOM_LEFT[0]):
                    continue
                if factor.symbol in multipliers:
                    factor = multipliers[factor.symbol](*factor.indices)
            factors.append(factor)
        else:
            terms.append(Term(term.coefficient, tuple(factors)))
    return Expression.from_terms(terms)


def verify_eom_ccsd_rdms() -> None:
    """Check direct projections against integral coefficients and ground RCCSD."""
    direct = derive_eom_ccsd_rdms()
    derivative = rdms_from_actions(derive_eom_ccsd("H"))
    ground = derive_rccsd_rdms()
    for block, coefficient, reference in zip(
        (*direct.one_body, *direct.two_body),
        (*derivative.one_body, *derivative.two_body),
        (*ground.one_body, *ground.two_body),
        strict=True,
    ):
        if block != coefficient:
            raise AssertionError(f"Integral derivative mismatch for {block.label}")
        if _ground_state(block.expression) != reference.expression:
            raise AssertionError(f"Ground-state mismatch for {block.label}")
