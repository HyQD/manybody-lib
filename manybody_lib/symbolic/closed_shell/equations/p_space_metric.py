"""Direct closed-shell omitted-space orbital metric contractions.

The physical bra is the Hermitian adjoint of the ket: expressions are
derived using independent Matthews left amplitudes, then explicitly
substituted by conjugate right amplitudes with the index groups exchanged.
The rank prefactors are identical to HJO through doubles.
"""

from __future__ import annotations

from functools import lru_cache

from ..commutators import multiply
from ..expressions import Expression
from ..indices import occupied, virtual
from ..manifolds.matthews import (
    build_matthews_left_state,
    build_matthews_right_state,
    matthews_hermitian_bra_substitution,
)
from ..operators import OneBodyOperator, OperatorWord
from ..reference import reference_expectation


_RANKS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}

# The first uncontracted orbital pair (a,i) is the bra tangent; the
# second pair (b,j) is the ket tangent. Creation index is first in E.
a, b = virtual("a"), virtual("b")
i, j = occupied("i"), occupied("j")
_EXTERNAL_OPERATORS = {
    "U": OperatorWord((OneBodyOperator(i, a), OneBodyOperator(b, j))),
    "V": OperatorWord((OneBodyOperator(a, i), OneBodyOperator(j, b))),
    "C": OperatorWord((OneBodyOperator(i, a), OneBodyOperator(j, b))),
}


@lru_cache(maxsize=None)
def derive_metric_rank_block(kind: str, left_rank: int, right_rank: int) -> Expression:
    """Derive a universal physical scalar matrix element between two CI ranks.

    U uses E_ia E_bj, V uses E_ai E_jb, and C uses E_ia E_jb.
    An omitted-space projector is NOT applied here: the caller selects
    the rank pairs for which the unique intermediate rank is omitted.
    """
    if kind not in _EXTERNAL_OPERATORS:
        raise ValueError("metric kind must be U, V or C")
    if left_rank not in range(4) or right_rank not in range(4):
        raise ValueError("CI ranks must be 0, 1, 2 or 3")
    if (kind in ("U", "V") and left_rank != right_rank) or (
        kind == "C" and left_rank + 2 != right_rank
    ):
        return Expression.zero()
    if kind == "V" and right_rank == 0:
        return Expression.zero()
    left = build_matthews_left_state().sectors[left_rank].expression
    right = build_matthews_right_state().sectors[right_rank].expression
    operator = _EXTERNAL_OPERATORS[kind]
    return matthews_hermitian_bra_substitution(
        reference_expectation(multiply(left, multiply(operator, right)))
    )


def metric_rank_blocks(method: str) -> dict[str, tuple[tuple[int, int], ...]]:
    """Return retained rank pairs joined through the same omitted sector."""
    if not isinstance(method, str) or method.lower() not in _RANKS:
        raise ValueError("method must be CIS, CID, CISD, CIDT or CISDT")
    ranks = _RANKS[method.lower()]
    forward = {rank + 1: rank for rank in ranks if rank + 1 not in ranks}
    backward = {
        rank - 1: rank for rank in ranks if rank > 0 and rank - 1 not in ranks
    }
    return {
        "U": tuple((rank, rank) for rank in forward.values()),
        "V": tuple((rank, rank) for rank in backward.values()),
        "C": tuple(
            (forward[rank], backward[rank])
            for rank in sorted(forward.keys() & backward.keys())
        ),
    }


def derive_p_space_metric(method: str) -> dict[str, Expression]:
    """Derive exact direct U, V and C P-space metric blocks.

    Write u_ai = (1-Pi) E_ai |Psi> and
    v_ai = (1-Pi) E_ia |Psi>, where Pi projects onto the retained CI
    rank sectors. Then the returned entries have the external-index order
    U_ai,bj = <u_ai|u_bj>, V_ai,bj = <v_ai|v_bj> and
    C_ai,bj = <u_ai|v_bj>.

    Excitation grades +1 or -1 fix the intermediate rank uniquely,
    so the omitted-space projector is implemented by selecting only
    retained rank pairs that connect through a common omitted rank.
    These contractions require neither omitted-rank CI coefficients nor
    explicit six-index transition metric tensors. Quantities are
    unnormalized, i.e. no division by the CI norm is applied.
    """
    return {
        kind: Expression.from_terms(
            term
            for left, right in pairs
            for term in derive_metric_rank_block(kind, left, right)
        )
        for kind, pairs in metric_rank_blocks(method).items()
    }
