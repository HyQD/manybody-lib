"""Connected similarity transforms by pure spin-free excitations."""

from __future__ import annotations

from fractions import Fraction
from itertools import count

from .commutators import AlgebraicOperand, _as_expression, commutator
from .expressions import Expression, Term
from .indices import OrbitalSpace
from .operators import OneBodyOperator, OperatorWord


def _grade_and_body_rank(word: OperatorWord) -> tuple[int, int]:
    """Return the change in virtual occupation and count the creation slots."""

    grade = body_rank = 0
    for operator in word.operators:
        indices = operator.indices
        rank = len(indices) // 2
        body_rank += rank
        for position, index in enumerate(indices):
            if index.space is OrbitalSpace.VIRTUAL:
                grade += 1 if position < rank else -1
            elif index.space is not OrbitalSpace.OCCUPIED:
                raise ValueError(
                    "BCH operator indices must be occupied/virtual resolved"
                )
    return grade, body_rank


def excitation_grade(word: OperatorWord) -> int:
    """Return the change in virtual occupation number of an operator word."""

    return _grade_and_body_rank(word)[0]


def connected_bch(
    operator: AlgebraicOperand,
    cluster: Expression,
    *,
    max_grade: int | None = None,
) -> Expression:
    """Return exp(-T) O exp(T) for a cluster of pure one-body excitation products.

    Each linked commutator consumes one occupied creation or virtual
    annihilation slot. The other factors of the cluster word are pure
    excitations, so they add no such slots. A k-body seed therefore gives
    no nested commutators beyond order 2k.

    When max_grade is set, skip terms above this grade. A commutator with a
    pure excitation only raises the grade, so skipped terms cannot contribute
    to retained grades later.
    """

    cluster_ranks: dict[int, list[Term]] = {}
    for term in cluster:
        grade, rank = _grade_and_body_rank(term.operators)
        if not rank or grade != rank or not all(
            isinstance(excitation, OneBodyOperator)
            for excitation in term.operators.operators
        ):
            raise ValueError(
                "BCH cluster terms must be products of pure E_ai excitations"
            )
        cluster_ranks.setdefault(rank, []).append(term)
    cluster_parts = [
        (rank, Expression(tuple(terms)))
        for rank, terms in sorted(cluster_ranks.items())
    ]

    operator = _as_expression(operator)
    current = Expression(
        tuple(
            term
            for term in operator
            if max_grade is None or excitation_grade(term.operators) <= max_grade
        )
    )
    result = list(current)
    for order in count(1):
        active = []
        for term in current:
            grade, body_rank = _grade_and_body_rank(term.operators)
            if grade < body_rank:
                active.append((term, grade))
        nested = []
        for rank, cluster_part in cluster_parts:
            parents = Expression(
                tuple(
                    term
                    for term, grade in active
                    if max_grade is None or grade + rank <= max_grade
                )
            )
            if parents:
                nested.extend(commutator(parents, cluster_part))
        if not nested:
            break
        current = Expression.from_terms(nested).scale(Fraction(1, order))
        result.extend(current)
    return Expression.from_terms(result)
