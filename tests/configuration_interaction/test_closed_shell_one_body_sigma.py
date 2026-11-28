"""Projected one-body right sigma vectors for all closed-shell CI methods."""

from importlib import import_module
from itertools import permutations

import numpy as np
import pytest


_METHODS = (
    ("cis", (1,)),
    ("cid", (2,)),
    ("cisd", (1, 2)),
    ("cidt", (2, 3)),
    ("cisdt", (1, 2, 3)),
)
_S3 = tuple(permutations(range(3)))


def _one_body(method):
    return import_module(
        f"manybody_lib.configuration_interaction.closed_shell.{method}.one_body_sigma"
    ).compute_one_body_sigma


def _hamiltonian_sigma(method):
    return import_module(
        f"manybody_lib.configuration_interaction.closed_shell.{method}.sigma_vectors"
    ).compute_sigma


def _random_array(rng, shape, complex_values):
    x = rng.normal(size=shape)
    if complex_values:
        x = x + 1j * rng.normal(size=shape)
    return x


def _column_symmetrize(c, rank):
    actions = tuple(permutations(range(rank)))
    return sum(
        c.transpose(p + tuple(i + rank for i in p)) for p in actions
    ) / len(actions)


def _triples_null_component(c3):
    return sum(
        c3.transpose((0, 1, 2) + tuple(i + 3 for i in p))
        for p in _S3
    ) / 6.0


def _amplitudes(rng, nocc, nvir, complex_values):
    c = {}
    for rank in (0, 1, 2, 3):
        raw = _random_array(rng, (nvir,) * rank + (nocc,) * rank, complex_values)
        c[rank] = _column_symmetrize(raw, rank) if rank >= 2 else raw
    return c


@pytest.mark.parametrize("method,ranks", _METHODS)
@pytest.mark.parametrize("complex_values", (False, True))
@pytest.mark.parametrize("frozen_slices", (False, True))
def test_one_body_equals_zero_interaction_hamiltonian(
    method, ranks, complex_values, frozen_slices
):
    nocc, nvir = 2, 3
    rng = np.random.default_rng(932)
    if frozen_slices:
        # Active orbitals need not begin at orbital zero or have unit stride.
        norb = 9
        o, v = slice(3, 0, -2), slice(8, 3, -2)
    else:
        norb = nocc + nvir
        o, v = slice(0, nocc), slice(nocc, norb)
    A = _random_array(rng, (norb, norb), complex_values)
    c = _amplitudes(rng, nocc, nvir, complex_values)
    args = tuple(c[r] for r in (0,) + ranks)
    copies = (A.copy(), *(x.copy() for x in args))

    # Check the *general* non-Hermitian A (not only Fock-like matrices).
    assert not np.allclose(A, A.conj().T)
    actual = _one_body(method)(A, *args, o, v)
    expected = _hamiltonian_sigma(method)(
        2 * np.trace(A[o, o]), A, np.zeros((norb,) * 4), *args, o, v
    )
    assert len(actual) == len(expected) == len(ranks) + 1
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=5e-12, rtol=0)
        assert np.iscomplexobj(x) == complex_values
    for x, copy in zip((A, *args), copies, strict=True):
        np.testing.assert_array_equal(x, copy)


@pytest.mark.parametrize("method,ranks", _METHODS)
def test_reference_scalar_override(method, ranks):
    rng = np.random.default_rng(259)
    nocc, nvir = 2, 2
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    # Make only the independent scalar complex; no accidental projection
    # onto its real part is permitted for a non-Hermitian operator.
    A = _random_array(rng, (norb, norb), False)
    c = _amplitudes(rng, nocc, nvir, False)
    args = tuple(c[r] for r in (0,) + ranks)
    a0 = 2.3 + 0.7j
    convert = _one_body(method)
    default = convert(A, *args, o, v)
    changed = convert(A, *args, o, v, a0=a0)
    expected = _hamiltonian_sigma(method)(
        a0, A, np.zeros((norb,) * 4), *args, o, v
    )
    shift = a0 - 2 * np.trace(A[o, o])
    for rank, x, y, z in zip((0,) + ranks, changed, expected, default, strict=True):
        physical = c[rank]
        if rank == 3:
            physical = physical - _triples_null_component(physical)
        np.testing.assert_allclose(x, y, atol=5e-12, rtol=0)
        np.testing.assert_allclose(x - z, shift * physical, atol=5e-12, rtol=0)
        assert np.iscomplexobj(x)


@pytest.mark.parametrize("method,ranks", _METHODS)
def test_number_operator_on_projected_manifold_is_2nocc(method, ranks):
    rng = np.random.default_rng(303)
    nocc, nvir = 2, 3
    norb = nocc + nvir
    c = _amplitudes(rng, nocc, nvir, True)
    args = tuple(c[r] for r in (0,) + ranks)
    actual = _one_body(method)(np.eye(norb), *args, slice(0, nocc), slice(nocc, norb))
    for rank, x in zip((0,) + ranks, actual, strict=True):
        expected = c[rank]
        if rank == 3:
            expected = expected - _triples_null_component(expected)
        np.testing.assert_allclose(x, 2 * nocc * expected, atol=5e-12, rtol=0)


@pytest.mark.parametrize("method,ranks", _METHODS[3:])
@pytest.mark.parametrize("complex_values", (False, True))
def test_triples_null_gauge_input_invariance_and_output_projection(
    method, ranks, complex_values
):
    rng = np.random.default_rng(871)
    nocc, nvir = 3, 2
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    A = _random_array(rng, (norb, norb), complex_values)
    c = _amplitudes(rng, nocc, nvir, complex_values)
    gauge = _triples_null_component(c[3])
    assert np.linalg.norm(gauge) > 1e-2
    # The unprojected input already has a null component; adding another
    # null perturbation must not alter any returned rank.
    convert = _one_body(method)
    actual = convert(A, *(c[r] for r in (0,) + ranks), o, v)
    c[3] = c[3] + 1.89 * gauge
    changed = convert(A, *(c[r] for r in (0,) + ranks), o, v)
    for x, y in zip(actual, changed, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        _triples_null_component(actual[-1]), 0, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        _column_symmetrize(actual[-1], 3), actual[-1], atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("method,ranks", _METHODS)
@pytest.mark.parametrize("nocc,nvir", ((2, 0), (0, 2), (0, 0)))
def test_empty_orbital_spaces(method, ranks, nocc, nvir):
    norb = nocc + nvir
    A = np.eye(norb)
    o, v = slice(0, nocc), slice(nocc, norb)
    c = (1.3,) + tuple(
        np.zeros((nvir,) * r + (nocc,) * r) for r in ranks
    )
    actual = _one_body(method)(A, *c, o, v)
    assert actual[0] == pytest.approx(2 * nocc * c[0])
    for rank, x in zip(ranks, actual[1:], strict=True):
        assert x.shape == (nvir,) * rank + (nocc,) * rank
        assert x.size == 0
        assert x.dtype == np.float64


def test_shape_slice_and_scalar_validation():
    convert = _one_body("cisd")
    A, c0 = np.eye(4), 1.0
    c1, c2 = np.ones((2, 2)), np.ones((2, 2, 2, 2))
    o, v = slice(0, 2), slice(2, 4)
    with pytest.raises(ValueError, match="square"):
        convert(A[:, :2], c0, c1, c2, o, v)
    with pytest.raises(TypeError, match="slices"):
        convert(A, c0, c1, c2, [0, 1], v)
    with pytest.raises(ValueError, match="disjoint"):
        convert(A, c0, c1, c2, o, slice(1, 3))
    with pytest.raises(ValueError, match="c1"):
        convert(A, c0, c1[:, :1], c2, o, v)
    with pytest.raises(ValueError, match="c2"):
        convert(A, c0, c1, c2[0], o, v)
    with pytest.raises(ValueError, match="c0"):
        convert(A, [c0], c1, c2, o, v)
    with pytest.raises(ValueError, match="a0"):
        convert(A, c0, c1, c2, o, v, a0=[1.0])


@pytest.mark.parametrize("method,ranks", _METHODS)
@pytest.mark.parametrize("block", ("ov", "vo", "offdiagonal", "zero"))
def test_sparse_orbital_connection(method, ranks, block):
    """An occupied/virtual-only orbital connection needs no oo/vv action."""
    rng = np.random.default_rng(951)
    nocc, nvir = 2, 3
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    A = np.zeros((norb, norb), dtype=complex)
    if block in ("ov", "offdiagonal"):
        A[o, v] = _random_array(rng, (nocc, nvir), True)
    if block == "vo":
        A[v, o] = _random_array(rng, (nvir, nocc), True)
    elif block == "offdiagonal":
        A[v, o] = -A[o, v].conj().T
        np.testing.assert_array_equal(A, -A.conj().T)
    c = _amplitudes(rng, nocc, nvir, True)
    args = tuple(c[r] for r in (0,) + ranks)
    actual = _one_body(method)(A, *args, o, v)
    expected = _hamiltonian_sigma(method)(
        0.0, A, np.zeros((norb,) * 4), *args, o, v
    )
    for rank, x, y in zip((0,) + ranks, actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=5e-12, rtol=0)
        if block == "zero" or (block == "ov" and rank + 1 not in ranks):
            np.testing.assert_array_equal(x, 0)
        if block == "vo" and rank - 1 not in (0,) + ranks:
            np.testing.assert_array_equal(x, 0)
