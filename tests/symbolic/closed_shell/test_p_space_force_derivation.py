"""Checks on exact force-sector selection and the specialized overlap rule."""

from random import Random

import pytest

from manybody_lib.symbolic.closed_shell.equations.p_space_force import (
    _derive_generic,
    _overlap_permutations,
    derive_force_rank_block,
    force_rank_blocks,
)
from manybody_lib.symbolic.closed_shell.explicit_spin import (
    explicit_spin_reference_expectation,
)
from manybody_lib.symbolic.closed_shell.indices import occupied, virtual
from manybody_lib.symbolic.closed_shell.operators import OneBodyOperator, OperatorWord


def test_force_rank_sectors():
    assert force_rank_blocks("cis") == {
        "plus": ((1, 0), (1, 1)), "minus": (),
    }
    assert force_rank_blocks("cisd") == {
        "plus": ((2, 1), (2, 2)), "minus": (),
    }
    assert force_rank_blocks("cisdt") == {
        "plus": ((3, 2), (3, 3)), "minus": (),
    }
    assert force_rank_blocks("cid") == {
        "plus": ((0, 0), (0, 2), (2, 2)),
        "minus": ((2, 0), (2, 2)),
    }
    assert force_rank_blocks("cidt") == {
        "plus": ((0, 0), (0, 2), (0, 3), (3, 2), (3, 3)),
        "minus": ((2, 0), (2, 2), (2, 3)),
    }


@pytest.mark.parametrize("left_rank,right_rank", [(0, 0), (1, 1), (2, 1), (2, 2)])
def test_positive_force_matches_general_reference_reducer(left_rank, right_rank):
    grade = left_rank + 1 - right_rank
    assert derive_force_rank_block("plus", left_rank, right_rank) == _derive_generic(
        "plus", left_rank, right_rank, grade
    )


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
def test_closed_shell_spin_loop_overlap(rank):
    # Explicit spin-orbital determinant algebra checks the weight formula,
    # including repeated orbital labels and Pauli cancellations.
    rng = Random(305 + rank)
    i = tuple(occupied(f"i{p}") for p in range(rank))
    j = tuple(occupied(f"j{p}") for p in range(rank))
    a = tuple(virtual(f"a{p}") for p in range(rank))
    b = tuple(virtual(f"b{p}") for p in range(rank))
    word = OperatorWord(
        tuple(OneBodyOperator(p, q) for p, q in zip(i, a))
        + tuple(OneBodyOperator(p, q) for p, q in zip(b, j))
    )
    for _ in range(15):
        occupied_values = [rng.randrange(rank) for _ in i]
        virtual_values = [rank + rng.randrange(rank) for _ in a]
        ket_occupied = occupied_values.copy()
        ket_virtual = virtual_values.copy()
        rng.shuffle(ket_occupied)
        rng.shuffle(ket_virtual)
        assignment = dict(zip(i + j + a + b, occupied_values + ket_occupied + virtual_values + ket_virtual))
        loop_value = sum(
            weight
            for p, q, weight in _overlap_permutations(rank)
            if all(occupied_values[k] == ket_occupied[p[k]] for k in range(rank))
            and all(virtual_values[k] == ket_virtual[q[k]] for k in range(rank))
        )
        explicit = explicit_spin_reference_expectation(
            word, assignment, n_spatial=2 * rank, n_occupied=rank
        )
        assert loop_value == explicit
