"""Unshifted EOM-CCSD actions in the closed-shell HJO singlet manifold."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from itertools import product

from ..bch import connected_bch
from ..commutators import multiply
from ..expressions import Expression, Term
from ..hamiltonian import build_normal_ordered_hamiltonian
from ..indices import occupied, virtual
from ..manifolds.hjo import (
    build_hjo_dual_projector,
    build_hjo_left_state,
    build_hjo_right_state,
    right_excitation,
)
from ..manifolds.rccsd import build_rccsd_cluster
from ..operators import OneBodyOperator, OperatorWord
from ..reference import reference_expectation
from ..tensors import TensorSymbol
from .coupled_cluster import (
    _T1_INDICES,
    _T2_INDICES,
    _bind_residual,
    _coordinate_derivative,
    _grade_sector,
    _tensor_derivative,
)

_INDICES = ((), _T1_INDICES, _T2_INDICES)


def _trial_symbols(state, name: str) -> tuple[TensorSymbol, ...]:
    """Keep the CI index symmetries but distinguish EOM coordinates from CI."""
    return tuple(
        replace(
            sector.amplitude,
            name=name if sector.rank else name + "0",
            latex_name=name if sector.rank else name + "_0",
        )
        for sector in state.sectors
    )


EOM_RIGHT = _trial_symbols(build_hjo_right_state("cisd"), "r")
EOM_LEFT = _trial_symbols(build_hjo_left_state("cisd"), "l")
EOM_FIELD = TensorSymbol("b", rank=2, upper_count=1)


def _trial_sectors(state, symbols):
    """Reuse the ordered-pair weights and the independent HJO left duals."""
    return tuple(
        Expression.from_terms(
            Term(
                term.coefficient,
                (symbol(*term.factors[0].indices),),
                term.operators,
            )
            for term in sector.expression
        )
        for sector, symbol in zip(state.sectors, symbols, strict=True)
    )


def _bare_field() -> Expression:
    # Vacuum contraction of the oo block supplies the full 2 sum_i b^i_i.
    terms = []
    for first, second in product((occupied, virtual), repeat=2):
        p, q = first("p", dummy=True), second("q", dummy=True)
        word = OperatorWord((OneBodyOperator(p, q),))
        terms.append(Term(factors=(EOM_FIELD(p, q),), operators=word))
    return Expression.from_terms(terms)


@lru_cache(maxsize=2)
def _derive_actions(operator: str) -> tuple[tuple[str, Expression], ...]:
    if operator == "H":
        bare = build_normal_ordered_hamiltonian()
    elif operator == "B":
        bare = _bare_field()
    else:
        raise ValueError("Expected 'H' (Hamiltonian) or 'B' (one-body operator)")

    # An operator connecting ket rank n to bra rank m must have grade m-n.
    # Every commutator raises the grade. Keep all negative grades and allow
    # grade +2 even for B, whose similarity transform can excite doubles.
    transformed = connected_bch(bare, build_rccsd_cluster(), max_grade=2)
    sectors = {grade: _grade_sector(transformed, grade) for grade in range(-2, 3)}
    right = _trial_sectors(build_hjo_right_state("cisd"), EOM_RIGHT)
    left = _trial_sectors(build_hjo_left_state("cisd"), EOM_LEFT)

    actions = []
    for rank, indices in enumerate(_INDICES):
        bra = build_hjo_dual_projector(rank, indices)
        ket = right_excitation(rank, indices)
        sigma_r = Expression.from_terms(
            term
            for n, trial in enumerate(right)
            for term in reference_expectation(
                multiply(bra, multiply(sectors[rank - n], trial))
            )
        )
        sigma_l = Expression.from_terms(
            term
            for m, trial in enumerate(left)
            for term in reference_expectation(
                multiply(trial, multiply(sectors[m - rank], ket))
            )
        )
        actions.extend(((f"r{rank}", sigma_r), (f"l{rank}", sigma_l)))
    return tuple(actions)


def derive_eom_ccsd(operator: str = "H") -> dict[str, Expression]:
    """Project both sides of exp(-T) O exp(T) in the singlet HJO basis.

    Select the full electronic Hamiltonian ("H") or a bare one-body field
    ("B"). The r0, r1, r2 and l0, l1, l2 blocks include all scalar terms.
    The trial vectors are independent and T need not be stationary.
    """
    return dict(_derive_actions(operator))


def _matrix_element(actions: dict[str, Expression]) -> Expression:
    """Contract L with the unshifted right action, including the scalar."""
    return Expression.from_terms(
        term
        for rank, indices in enumerate(_INDICES)
        for term in _bind_residual(
            actions[f"r{rank}"],
            EOM_LEFT[rank](*indices[rank:], *indices[:rank]),
            Fraction(1, 2) if rank == 2 else 1,
        )
    )


def verify_eom_ccsd_transpose(actions: dict[str, Expression]) -> None:
    """Recover the left blocks by differentiating the bilinear matrix element."""
    # The 1/2 on ordered input pairs is canceled by the unnormalized sum
    # over simultaneous column exchanges in the coordinate derivative.
    element = _matrix_element(actions)
    for rank, indices in enumerate(_INDICES):
        differentiate = _coordinate_derivative if rank else _tensor_derivative
        if differentiate(element, EOM_RIGHT[rank], indices) != actions[f"l{rank}"]:
            raise AssertionError(f"HJO transpose failed for left rank {rank}")
