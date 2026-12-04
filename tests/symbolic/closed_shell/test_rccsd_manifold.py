"""Exact tests of the redundant HJO normalization used for RCCSD."""

from fractions import Fraction

import pytest

from manybody_lib.symbolic.closed_shell import (
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    Expression,
    Term,
    build_hjo_dual_projector,
    build_rccsd_cluster,
    build_rccsd_lambda,
    hjo_metric,
    multiply,
    occupied,
    permute_expression,
    reference_expectation,
    right_excitation,
    virtual,
)


def test_cluster_and_multiplier_pairing() -> None:
    a, b = (virtual(name, dummy=True) for name in "ab")
    i, j = (occupied(name, dummy=True) for name in "ij")
    cluster = build_rccsd_cluster()
    multiplier = build_rccsd_lambda()
    assert not reference_expectation(cluster)
    assert not reference_expectation(multiplier)
    expected = Expression.from_terms(
        (
            Term(factors=(RCCSD_LAMBDA1(i, a), RCCSD_T1(a, i))),
            Term(
                Fraction(1, 2),
                factors=(RCCSD_LAMBDA2(i, j, a, b), RCCSD_T2(a, b, i, j)),
            ),
        )
    )
    assert reference_expectation(multiply(multiplier, cluster)) == expected


def test_doubles_only_identify_simultaneous_pair_exchange() -> None:
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    for amplitude in (RCCSD_T2(a, b, i, j), RCCSD_LAMBDA2(i, j, a, b)):
        expression = Expression.from_terms((Term(factors=(amplitude,)),))
        assert permute_expression(expression, {a: b, b: a, i: j, j: i}) == expression
        assert permute_expression(expression, {i: j, j: i}) != expression


@pytest.mark.parametrize(("rank", "repeated"), ((1, False), (2, False), (2, True)))
def test_rccsd_amplitudes_are_dual_coordinates(rank: int, repeated: bool) -> None:
    a, b = virtual("a"), virtual("a" if repeated else "b")
    i, j = occupied("i"), occupied("i" if repeated else "j")
    if rank == 1:
        indices = (a, i)
        t, multiplier = RCCSD_T1(a, i), RCCSD_LAMBDA1(i, a)
    else:
        indices = (a, b, i, j)
        t, multiplier = RCCSD_T2(a, b, i, j), RCCSD_LAMBDA2(i, j, a, b)

    projector = build_hjo_dual_projector(rank, indices)
    excitation = right_excitation(rank, indices)
    assert reference_expectation(multiply(projector, build_rccsd_cluster())) == (
        Expression.from_terms((Term(factors=(t,)),))
    )
    assert reference_expectation(multiply(build_rccsd_lambda(), excitation)) == (
        Expression.from_terms((Term(factors=(multiplier,)),))
    )
    if repeated:
        assert hjo_metric(rank, indices, indices) == Expression.from_terms((Term(2),))
