"""Independent determinant checks of the symbolic P-space contractions.

These tests evaluate the algebraic expressions on tiny arrays. The test
evaluator is deliberately not a production numerical contraction kernel.
"""

from __future__ import annotations

from itertools import permutations, product
from math import factorial
from string import ascii_letters

import numpy as np
import pytest

from manybody_lib.symbolic.closed_shell import (
    Delta, Tensor, OrbitalDimension, OrbitalSpace,
    conjugate_scalar_expression, occupied, virtual, permute_expression,
)
from manybody_lib.symbolic.closed_shell.equations.p_space import (
    CI_RANKS, derive_p_space,
)
from .determinant_oracle import (
    add_states, apply_E, apply_e, bra_ket, closed_shell_reference, scale_state,
)


def _evaluate(expression, free_indices, arrays, nocc, nvir):
    """Evaluate Einstein sums in a symbolic scalar expression for tests."""
    shape = tuple(nocc if i.space is OrbitalSpace.OCCUPIED else nvir for i in free_indices)
    result = np.zeros(shape, dtype=complex)
    spaces = {
        OrbitalSpace.OCCUPIED: slice(0, nocc),
        OrbitalSpace.VIRTUAL: slice(nocc, nocc + nvir),
    }
    dims = {OrbitalSpace.OCCUPIED: nocc, OrbitalSpace.VIRTUAL: nvir}
    for term in expression:
        assert not term.operators
        unique = tuple(dict.fromkeys((*free_indices, *term.indices)))
        labels = dict(zip(unique, ascii_letters[:len(unique)], strict=True))
        coefficient = complex(float(term.coefficient.real), float(term.coefficient.imag))
        operands, subscripts = [], []
        for factor in term.factors:
            if isinstance(factor, Tensor):
                name = factor.symbol.name
                array = arrays[name]
                if name in ("f", "u"):
                    array = array[tuple(spaces[i.space] for i in factor.indices)]
                if factor.conjugated:
                    array = np.conjugate(array)
                if not factor.indices:
                    coefficient *= array
                    continue
            elif isinstance(factor, Delta):
                assert factor.left.space == factor.right.space
                array = np.eye(dims[factor.left.space])
            elif isinstance(factor, OrbitalDimension):
                coefficient *= dims[factor.space]
                continue
            else:
                raise TypeError(type(factor).__name__)
            operands.append(array)
            subscripts.append("".join(labels[i] for i in factor.indices))
        # Every output index must appear in at least one factor. A constant
        # independent of an external index would require explicit broadcast.
        present = set("".join(subscripts))
        for i in free_indices:
            if labels[i] not in present:
                operands.append(np.ones(dims[i.space]))
                subscripts.append(labels[i])
        output = "".join(labels[i] for i in free_indices)
        if operands:
            result += coefficient * np.einsum(
                ",".join(subscripts) + "->" + output, *operands, optimize=True
            )
        else:
            result += coefficient
    return result


def _column_symmetrize(a, rank):
    return sum(
        a.transpose(p + tuple(rank + i for i in p))
        for p in permutations(range(rank))
    ) / factorial(rank)


def _make_inputs(nocc, nvir):
    n = nocc + nvir
    rng = np.random.default_rng(938)

    def random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    h = random((n, n))
    h = (h + h.conj().T) / 2
    u = random((n,) * 4)
    u = (u + u.transpose(1, 0, 3, 2)) / 2
    u = (u + u.transpose(2, 3, 0, 1).conj()) / 2
    o = slice(0, nocc)
    f = h + 2 * np.einsum("piqi->pq", u[:, o, :, o]) - np.einsum("piiq->pq", u[:, o, o, :])
    arrays = dict(f=f, u=u, C0=0.7 - 0.3j)
    for r in (1, 2, 3):
        arrays[f"C{r}"] = _column_symmetrize(0.1 * random((nvir,)*r + (nocc,)*r), r)
    return nocc, nvir, h, arrays


def _rank_state(r, nocc, nvir, arrays):
    ref = closed_shell_reference(nocc + nvir, nocc)
    if r == 0:
        return scale_state(ref, arrays["C0"])
    parts = []
    for index in np.ndindex(arrays[f"C{r}"].shape):
        ket = ref
        for a, i in zip(index[:r], index[r:], strict=True):
            ket = apply_E(ket, a + nocc, i)
        parts.append(scale_state(ket, arrays[f"C{r}"][index] / factorial(r)))
    return add_states(*parts)


def _hamiltonian(ket, h, u):
    n = h.shape[0]
    pieces = [
        scale_state(apply_E(ket, p, q), h[p, q])
        for p, q in product(range(n), repeat=2)
    ]
    pieces.extend(
        scale_state(apply_e(ket, p, q, r, s), 0.5 * u[p, q, r, s])
        for p, q, r, s in product(range(n), repeat=4)
    )
    return add_states(*pieces)


@pytest.mark.parametrize("method,nocc,nvir", [
    *((method, 2, 2) for method in CI_RANKS),
    ("cidt", 3, 3),
    ("cisdt", 3, 3),
])
def test_contracted_p_space_against_explicit_omitted_determinants(method, nocc, nvir):
    """Compare all metric and force elements with literal Fock-space projection."""
    ranks = CI_RANKS[method]
    nocc, nvir, h, arrays = _make_inputs(nocc, nvir)
    state = add_states(*(_rank_state(r, nocc, nvir, arrays) for r in ranks))

    def omitted(ket):
        return {
            d: c for d, c in ket.items()
            if (d >> (2*nocc)).bit_count() not in ranks
        }

    pairs = tuple(product(range(nvir), range(nocc)))
    forward = [omitted(apply_E(state, a + nocc, i)) for a, i in pairs]
    backward = [omitted(apply_E(state, i, a + nocc)) for a, i in pairs]
    residual = omitted(_hamiltonian(state, h, arrays["u"]))
    pshape = (nvir, nocc)
    metric_shape = pshape + pshape
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    result = derive_p_space(method)
    assert result.ranks == ranks
    metric = {}
    for name, left, right in (
        ("U", forward, forward), ("V", backward, backward), ("C", forward, backward),
    ):
        expected = np.array([[bra_ket(l, r) for r in right] for l in left]).reshape(metric_shape)
        actual = _evaluate(getattr(result, name), (a, i, b, j), arrays, nocc, nvir)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        metric[name] = actual.reshape(len(pairs), len(pairs))
    forces = {}
    for name, left in (("force_plus", forward), ("force_minus", backward)):
        expected = np.array([bra_ket(l, residual) for l in left]).reshape(pshape)
        actual = _evaluate(getattr(result, name), (a, i), arrays, nocc, nvir)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        forces[name] = actual
    M = _evaluate(result.M, (a, i, b, j), arrays, nocc, nvir).reshape(len(pairs), len(pairs))
    N = _evaluate(result.N, (a, i, b, j), arrays, nocc, nvir).reshape(len(pairs), len(pairs))
    g = _evaluate(result.g, (a, i), arrays, nocc, nvir)
    np.testing.assert_allclose(M, metric["U"] + metric["V"].T, atol=1e-10)
    np.testing.assert_allclose(N, metric["C"] + metric["C"].T, atol=1e-10)
    np.testing.assert_allclose(g, forces["force_plus"] - forces["force_minus"].conj(), atol=1e-10)

    # Full real tangent Gram matrix for independent Re/Im forward rotations.
    gram = np.block([
        [(M-N).real, -(M+N).imag],
        [(M-N).imag, (M+N).real],
    ])
    np.testing.assert_allclose(gram, gram.T, atol=1e-10)
    assert np.linalg.eigvalsh(gram).min() >= -1e-10
    if method in ("cis", "cisd", "cisdt"):
        assert not result.V and not result.C and not result.force_minus


def test_pair_exchange_hermiticity_of_metric():
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    exchange = {a: b, b: a, i: j, j: i}
    for method in CI_RANKS:
        result = derive_p_space(method)
        for expression in (result.U, result.V, result.M):
            assert expression == conjugate_scalar_expression(permute_expression(expression, exchange))
        assert result.N == permute_expression(result.N, exchange)


def test_cis_double_transfer_survives_repeated_spatial_indices():
    """Two electrons, one occupied and one virtual: omitted double is nonzero."""
    from manybody_lib.symbolic.closed_shell.equations.p_space_force import derive_force_rank_block

    arrays = dict(C0=0.75, C1=np.array([[0.2 + 0.1j]]), u=np.zeros((2,)*4, complex))
    arrays["u"][1, 1, 0, 0] = 0.4
    arrays["u"][0, 0, 1, 1] = 0.4
    expression = derive_force_rank_block("plus", 1, 0)
    actual = _evaluate(expression, (virtual("a"), occupied("i")), arrays, 1, 1)
    expected = 2 * arrays["C0"] * arrays["C1"].conj() * arrays["u"][1, 1, 0, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert abs(actual[0, 0]) > 0.1
