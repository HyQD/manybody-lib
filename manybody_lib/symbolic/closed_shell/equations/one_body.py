"""Projected right action of a general closed-shell one-body operator.

The spatial, spin-free operator is A = sum_{pq} A^p_q E_{pq}.
Its matrix need not be Hermitian. The reference scalar A0 =
2 sum_i A^i_i is kept separate from the normal-ordered operator.

HJO dual projectors are used through doubles; for a triples-containing
state the existing Matthews covariant projectors and exact metric
pseudoinverses yield the same metric-resolved right convention as the
Hamiltonian sigma vector (including the zero-null triples gauge).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

from ..commutators import multiply
from ..expressions import Expression, Term
from ..indices import occupied, virtual
from ..manifolds.hjo import build_hjo_dual_projector, build_hjo_right_state
from ..manifolds.matthews import (
    apply_matthews_pseudoinverse,
    build_matthews_right_state,
    matthews_covariant_projector,
)
from ..operators import OneBodyOperator, OperatorWord
from ..presentation import factor_column_permutation, factor_triples_column_permutations
from ..reference import reference_expectation
from ..tensors import TensorSymbol
from .ci import RightSigmaVector
from .matthews import (
    _align_latex,
    _expression_latex_lines,
    _presentation_latex_lines,
)


ONE_BODY = TensorSymbol("A", rank=2, upper_count=1)
ONE_BODY_REFERENCE = TensorSymbol("A0", rank=0, latex_name=r"A_{0}")

_RANKS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}


@lru_cache(maxsize=3)
def _normal_ordered_operator_grade(grade: int) -> Expression:
    """Return the grade -1, 0 or +1 component of A0 + A_N.

    A block's grade is the number of virtual creations minus virtual
    annihilations. In particular the oo and vv blocks preserve the
    excitation rank; only the oo block has a nonzero reference
    expectation to subtract.
    """
    terms = []
    for p_virtual, q_virtual in product((False, True), repeat=2):
        if int(p_virtual) - int(q_virtual) != grade:
            continue
        p = (virtual if p_virtual else occupied)("p", dummy=True)
        q = (virtual if q_virtual else occupied)("q", dummy=True)
        terms.append(
            Term(
                factors=(ONE_BODY(p, q),),
                operators=OperatorWord((OneBodyOperator(p, q),)),
            )
        )
    bare = Expression.from_terms(terms)
    if grade == 0:
        return bare - reference_expectation(bare) + Term(factors=(ONE_BODY_REFERENCE(),))
    return bare


def build_normal_ordered_one_body() -> Expression:
    """Return A0 + A_N with A0 an independent scalar reference symbol."""
    return Expression.from_terms(
        term
        for grade in (-1, 0, 1)
        for term in _normal_ordered_operator_grade(grade)
    )


@lru_cache(maxsize=None)
def _rank_pair_sigma(
    rank: int,
    ket_rank: int,
    matthews: bool,
) -> Expression:
    """Contract only the connected operator grade for this rank pair."""
    grade = rank - ket_rank
    if abs(grade) > 1:
        return Expression.zero()
    if matthews:
        ket = build_matthews_right_state().sectors[ket_rank].expression
        projector = matthews_covariant_projector(rank)
    else:
        ket = build_hjo_right_state("cisd").sectors[ket_rank].expression
        projector = build_hjo_dual_projector(rank)

    raw = reference_expectation(
        multiply(projector, multiply(_normal_ordered_operator_grade(grade), ket))
    )
    if matthews and rank:
        return apply_matthews_pseudoinverse(
            raw, tuple(map(occupied, "ijk"[:rank]))
        )
    return raw


@lru_cache(maxsize=5)
def derive_one_body_sigma(method: str) -> RightSigmaVector:
    """Derive canonical, expanded right components of the projected A action.

    The method selects CIS, CID, CISD, CIDT or CISDT (case insensitive).
    The returned tensors act on the same right CI amplitudes as the
    Hamiltonian sigma generator; the projection drops excitations outside
    the retained ranks. No conjugation or symmetry of A is imposed.
    """
    if not isinstance(method, str) or method.lower() not in _RANKS:
        raise ValueError("method must be 'cis', 'cid', 'cisd', 'cidt', or 'cisdt'")
    method = method.lower()
    ranks = _RANKS[method]
    matthews = 3 in ranks
    components = tuple(
        (
            rank,
            Expression.from_terms(
                term
                for ket_rank in ranks
                if abs(rank - ket_rank) <= 1
                for term in _rank_pair_sigma(rank, ket_rank, matthews)
            ),
        )
        for rank in ranks
    )
    return RightSigmaVector(method, components)


def one_body_sigma_to_latex(
    sigma: RightSigmaVector,
    *,
    factor_permutations: bool = True,
) -> str:
    """Render the right action of A in a readable LaTeX align environment."""
    labels = {
        0: r"\sigma_{A,0}",
        1: r"\sigma^{a}_{A,i}",
        2: r"\sigma^{ab}_{A,ij}",
        3: r"\sigma^{abc}_{A,ijk}",
    }
    equations = []
    for rank, expression in sigma.components:
        upper = tuple(map(virtual, "abc"[:rank]))
        lower = tuple(map(occupied, "ijk"[:rank]))
        reserved = upper + lower
        if factor_permutations and rank == 2:
            presentation = factor_column_permutation(
                expression,
                first_upper=upper[0],
                second_upper=upper[1],
                first_lower=lower[0],
                second_lower=lower[1],
                operator_latex=r"\widehat{\mathcal P}^{ab}_{ij}",
            )
            bodies = _presentation_latex_lines(presentation, reserved)
        elif factor_permutations and rank == 3:
            presentation = factor_triples_column_permutations(
                expression,
                upper_indices=upper,
                lower_indices=lower,
            )
            bodies = _presentation_latex_lines(presentation, reserved)
        else:
            bodies = _expression_latex_lines(expression, reserved_indices=reserved)
        equations.append((labels[rank], bodies))
    return _align_latex(equations)
