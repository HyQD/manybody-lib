"""Structural checks for the spin-free connected BCH expansion."""

import pytest

from manybody_lib.symbolic.closed_shell import (
    Expression,
    OneBodyOperator,
    OperatorWord,
    Term,
    TwoBodyOperator,
    commutator,
    connected_bch,
    general,
    occupied,
    virtual,
)


def test_one_body_bch_is_quadratic() -> None:
    i, a = occupied("i"), virtual("a")
    excitation = OneBodyOperator(a, i)
    cluster = Expression.from_terms((Term(operators=OperatorWord((excitation,))),))
    seed = OneBodyOperator(i, a)
    expected = Expression.from_terms(
        (
            Term(operators=OperatorWord((seed,))),
            Term(operators=OperatorWord((OneBodyOperator(i, i),))),
            Term(-1, operators=OperatorWord((OneBodyOperator(a, a),))),
            Term(-1, operators=OperatorWord((excitation,))),
        )
    )
    assert connected_bch(seed, cluster) == expected


def test_two_body_bch_keeps_fourth_order_for_coincident_spatial_pairs() -> None:
    i, a = occupied("i"), virtual("a")
    excitation = OneBodyOperator(a, i)
    cluster = Expression.from_terms((Term(operators=OperatorWord((excitation,))),))
    seed = TwoBodyOperator(i, i, a, a)
    fourth = Expression.from_terms((Term(operators=OperatorWord((seed,))),))
    for _ in range(4):
        fourth = commutator(fourth, cluster)
    quartic = Expression.from_terms(
        (Term(operators=OperatorWord((TwoBodyOperator(a, a, i, i),))),)
    )

    assert fourth == quartic.scale(24)
    assert not commutator(fourth, cluster)
    full = connected_bch(seed, cluster)
    assert full - connected_bch(seed, cluster, max_grade=1) == quartic


def test_bch_rejects_unresolved_slots_and_deexcitation_clusters() -> None:
    i, a = occupied("i"), virtual("a")
    seed = OneBodyOperator(i, a)
    cluster = Expression.from_terms((Term(operators=OperatorWord((seed,))),))
    with pytest.raises(ValueError, match="pure E_ai"):
        connected_bch(seed, cluster)
    with pytest.raises(ValueError, match="occupied/virtual resolved"):
        connected_bch(OneBodyOperator(general("p"), i), Expression.zero())
