"""Exact omitted-space metric contractions checked against explicit spin."""

from __future__ import annotations

from itertools import permutations, product
from math import factorial

import numpy as np
import pytest

from manybody_lib.symbolic.closed_shell.conjugation import conjugate_scalar_expression
from manybody_lib.symbolic.closed_shell.equations.p_space_metric import (
    derive_metric_rank_block,
    derive_p_space_metric,
)
from manybody_lib.symbolic.closed_shell.explicit_spin import _apply_one_body
from manybody_lib.symbolic.closed_shell.indices import OrbitalSpace, occupied, virtual
from manybody_lib.symbolic.closed_shell.manifolds.hjo import REFERENCE_COEFFICIENT
from manybody_lib.symbolic.closed_shell.manifolds.matthews import (
    MATTHEWS_SINGLES,
    MATTHEWS_DOUBLES,
    MATTHEWS_TRIPLES,
)
from manybody_lib.symbolic.closed_shell.presentation import permute_expression
from manybody_lib.symbolic.closed_shell.tensors import Delta, OrbitalDimension, Tensor


_MODELS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}
_SYMBOLS = (
    REFERENCE_COEFFICIENT, MATTHEWS_SINGLES, MATTHEWS_DOUBLES, MATTHEWS_TRIPLES,
)
_COUNTS = {
    "cis": (4, 0, 0),
    "cid": (11, 4, 2),
    "cisd": (10, 0, 0),
    "cidt": (22, 4, 2),
    "cisdt": (21, 0, 0),
}


def _random_amplitudes(rng, nocc, nvir):
    amplitudes = [np.asarray(0.2 + 0.3j)]
    for rank in (1, 2, 3):
        shape = (nvir,) * rank + (nocc,) * rank
        tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        # Simultaneous-column symmetry is the amplitude convention.
        # A null-gauge triples component need not be removed: it must not
        # contribute to the physical overlap or to any direct metric.
        tensor = sum(
            tensor.transpose(p + tuple(rank + k for k in p))
            for p in permutations(range(rank))
        ) / factorial(rank)
        amplitudes.append(tensor)
    return amplitudes


def _explicit_ci_state(amplitudes, ranks, nocc, nvir):
    ref = (1 << (2 * nocc)) - 1
    state = {}
    for rank in ranks:
        for va in product(range(nvir), repeat=rank):
            for oi in product(range(nocc), repeat=rank):
                excited = {ref: amplitudes[rank][va + oi].item() / factorial(rank)}
                for a, i in zip(va, oi):
                    excited = _apply_one_body(excited, nocc + a, i)
                for determinant, value in excited.items():
                    state[determinant] = state.get(determinant, 0) + value
    return state


def _omitted_tangent(state, ranks, p, q, nocc):
    return {
        d: c for d, c in _apply_one_body(state, p, q).items()
        if (d >> (2 * nocc)).bit_count() not in ranks
    }


def _overlap(left, right):
    return sum(np.conj(l) * right.get(d, 0) for d, l in left.items())


def _evaluate(expression, assignment, amplitudes, nocc, nvir):
    # Literal Einstein sums are independent of a generated contraction
    # kernel and sufficient for these tiny spaces.
    result = 0j
    dimensions = {OrbitalSpace.OCCUPIED: nocc, OrbitalSpace.VIRTUAL: nvir}
    tensor_values = dict(zip(_SYMBOLS, amplitudes))
    for term in expression:
        assert not term.operators
        domains = [range(dimensions[index.space]) for index in term.dummies]
        for sums in product(*domains):
            index_values = {**assignment, **dict(zip(term.dummies, sums))}
            value = complex(term.coefficient.real, term.coefficient.imag)
            for factor in term.factors:
                if isinstance(factor, Tensor):
                    item = tensor_values[factor.symbol][tuple(index_values[k] for k in factor.indices)]
                    value *= item.conj() if factor.conjugated else item
                elif isinstance(factor, Delta):
                    value *= index_values[factor.left] == index_values[factor.right]
                elif isinstance(factor, OrbitalDimension):
                    value *= dimensions[factor.space]
                else:
                    raise AssertionError(f"Unexpected symbolic factor: {factor}")
            result += value
    return result


@pytest.mark.parametrize("method", tuple(_MODELS))
def test_metric_blocks_against_explicit_determinants(method):
    rng = np.random.default_rng(654)
    nocc = nvir = 2
    ranks = _MODELS[method]
    amplitudes = _random_amplitudes(rng, nocc, nvir)
    state = _explicit_ci_state(amplitudes, ranks, nocc, nvir)
    metric = derive_p_space_metric(method)
    assert tuple(metric) == ("U", "V", "C")
    assert tuple(value.term_count for value in metric.values()) == _COUNTS[method]
    pairs = tuple(product(range(nvir), range(nocc)))
    U = {
        (a, i): _omitted_tangent(state, ranks, nocc + a, i, nocc)
        for a, i in pairs
    }
    V = {
        (a, i): _omitted_tangent(state, ranks, i, nocc + a, nocc)
        for a, i in pairs
    }
    for a, i in pairs:
        for b, j in pairs:
            indices = {virtual("a"): a, occupied("i"): i,
                       virtual("b"): b, occupied("j"): j}
            expected = {
                "U": _overlap(U[a, i], U[b, j]),
                "V": _overlap(V[a, i], V[b, j]),
                "C": _overlap(U[a, i], V[b, j]),
            }
            for kind in expected:
                actual = _evaluate(metric[kind], indices, amplitudes, nocc, nvir)
                assert actual == pytest.approx(expected[kind], abs=2e-10)


@pytest.mark.parametrize("method", tuple(_MODELS))
def test_symbolic_metric_symmetries(method):
    result = derive_p_space_metric(method)
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    exchange = {a: b, b: a, i: j, j: i}
    # U and V are Hermitian; C happens to be symmetric for CID/CIDT,
    # where row-forward and column-reverse vectors overlap only between
    # reference and doubles through the omitted singles.
    for kind in ("U", "V"):
        assert conjugate_scalar_expression(result[kind]) == permute_expression(
            result[kind], exchange
        )
    assert result["C"] == permute_expression(result["C"], exchange)


def test_rank_selection_and_sector_reuse():
    U0 = derive_metric_rank_block("U", 0, 0)
    U2 = derive_metric_rank_block("U", 2, 2)
    U3 = derive_metric_rank_block("U", 3, 3)
    assert derive_p_space_metric("cid")["U"] == U0 + U2
    assert derive_p_space_metric("cidt")["U"] == U0 + U3
    assert derive_p_space_metric("cid")["V"] == derive_p_space_metric("cidt")["V"]
    assert derive_p_space_metric("cid")["C"] == derive_p_space_metric("cidt")["C"]
    assert not derive_metric_rank_block("U", 0, 1)
    assert not derive_metric_rank_block("V", 0, 0)
    assert not derive_metric_rank_block("C", 2, 0)
    with pytest.raises(ValueError, match="method"):
        derive_p_space_metric("fci")
