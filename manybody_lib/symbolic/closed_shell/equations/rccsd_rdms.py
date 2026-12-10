"""Spin-summed one- and two-body densities for closed-shell CCSD."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..bch import connected_bch
from ..expressions import Expression, Term
from ..hamiltonian import FOCK, REFERENCE_ENERGY, TWO_ELECTRON
from ..indices import Index, occupied
from ..manifolds.rccsd import build_rccsd_cluster
from ..operators import OneBodyOperator, TwoBodyOperator
from ..tensors import Tensor, TensorSymbol
from .coupled_cluster import (
    _project_against_multiplier,
    _tensor_derivative,
    derive_rccsd_left,
)
from .rdm import _ONE_BODY_SPECS, _TWO_BODY_SPECS, RDMBlock


_BARE_ONE_ELECTRON = TensorSymbol("h", rank=2, upper_count=1)


@dataclass(frozen=True, slots=True)
class RCCSDRDMs:
    """Spin-summed density blocks in creation-first spatial index order."""

    one_body: tuple[RDMBlock, ...]
    two_body: tuple[RDMBlock, ...]


@lru_cache(maxsize=1)
def derive_rccsd_rdms() -> RCCSDRDMs:
    """Project the transformed E and e operators against the RCCSD left state."""

    cluster = build_rccsd_cluster()
    blocks = []
    for rank, operator_type, specs in (
        (1, OneBodyOperator, _ONE_BODY_SPECS),
        (2, TwoBodyOperator, _TWO_BODY_SPECS),
    ):
        blocks.append(
            tuple(
                RDMBlock(
                    rank,
                    label,
                    indices,
                    _project_against_multiplier(
                        connected_bch(operator_type(*indices), cluster, max_grade=2),
                        (1, 2),
                    ),
                )
                for label, indices in specs
            )
        )
    return RCCSDRDMs(*blocks)


@lru_cache(maxsize=1)
def _lagrangian_in_bare_integrals() -> Expression:
    """Substitute the closed-shell definitions of f and E_ref into L."""

    return _substitute_bare_integrals(derive_rccsd_left("ccsd").lagrangian)


def _substitute_bare_integrals(lagrangian: Expression) -> Expression:
    terms = []
    # The scalar terms have canonical i0, i1, ... dummies. The substitution
    # dummies can be attached before the whole term is canonicalized again.
    i, j = occupied("i", dummy=True), occupied("j", dummy=True)
    for term in lagrangian:
        for position, factor in enumerate(term.factors):
            if not isinstance(factor, Tensor):
                continue
            factors = term.factors[:position] + term.factors[position + 1 :]
            if factor.symbol == REFERENCE_ENERGY:
                replacements = (
                    (2, _BARE_ONE_ELECTRON(i, i)),
                    (2, TWO_ELECTRON(i, j, i, j)),
                    (-1, TWO_ELECTRON(i, j, j, i)),
                )
            elif factor.symbol == FOCK:
                p, q = factor.indices
                replacements = (
                    (1, _BARE_ONE_ELECTRON(p, q)),
                    (2, TWO_ELECTRON(p, i, q, i)),
                    (-1, TWO_ELECTRON(p, i, i, q)),
                )
            else:
                continue
            terms.extend(
                Term(term.coefficient * coefficient, (*factors, integral))
                for coefficient, integral in replacements
            )
            break
        else:
            terms.append(term)
    return Expression.from_terms(terms)


def _rdm_from_integral_derivatives(indices: tuple[Index, ...]) -> Expression:
    """Check a density component by differentiating the bare-integral Lagrangian."""

    return _density_integral_derivative(
        _lagrangian_in_bare_integrals(), _BARE_ONE_ELECTRON, indices
    )


def _density_integral_derivative(
    lagrangian: Expression, one_electron: TensorSymbol, indices: tuple[Index, ...]
) -> Expression:
    if len(indices) == 2:
        return _tensor_derivative(lagrangian, one_electron, indices)

    p, q, r, s = indices
    # The 1/2 in the spatial Hamiltonian converts the exchange average
    # into a sum. Differentiate both orders before discarding incompatible
    # orbital-space deltas in a mixed occupied/virtual block.
    return _tensor_derivative(lagrangian, TWO_ELECTRON, indices) + _tensor_derivative(
        lagrangian, TWO_ELECTRON, (q, p, s, r)
    )
