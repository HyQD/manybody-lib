"""Differential tests for the separate spin-orbital CCSDT residual kernels."""

from itertools import product

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccsd, ccsdt
from manybody_lib.coupled_cluster.spin_orbital.ccsdt import _rhs_t_intermediates
from tests.coupled_cluster.test_ccsdt import _sample, _sample_amplitudes


def _orbital_blocks(integrals, nocc, *, include_vvvv=True):
    sectors = {"o": slice(None, nocc), "v": slice(nocc, None)}
    return {
        first + second: integrals[tuple(sectors[space] for space in first + second)]
        for first, second in product(("oo", "ov", "vv"), repeat=2)
        if include_vvvv or first + second != "vvvv"
    }


def _trial(nocc, nvir, dtype):
    rng = np.random.default_rng(731)
    norb = nocc + nvir
    f = _sample(rng, (norb, norb))
    v = _sample(rng, (norb,) * 4)
    v = v - v.swapaxes(0, 1)
    v = v - v.swapaxes(2, 3)
    tensors = tuple(
        _sample_amplitudes(rng, nvir, nocc, rank)
        for _ in range(2)
        for rank in (1, 2, 3)
    )
    arrays = tuple(
        (array.real if np.issubdtype(dtype, np.floating) else array).astype(dtype)
        for array in (f, v, *tensors)
    )
    for array in arrays:
        array.setflags(write=False)
    return arrays[:2], arrays[2:5], arrays[5:]


def _compare(actual, expected):
    for optimized, reference in zip(actual, expected, strict=True):
        assert optimized.shape == reference.shape
        assert optimized.dtype == reference.dtype
        tolerance = 64 * np.finfo(reference.real.dtype).eps
        np.testing.assert_allclose(optimized, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64, np.float32])
@pytest.mark.parametrize("layout", ["dense", "blocked"])
def test_optimized_ccsdt_residuals(layout, dtype):
    nocc, nvir = 3, 5
    (f, v), t, lam = _trial(nocc, nvir, dtype)
    if layout == "blocked":
        v_input = _orbital_blocks(v, nocc)
    else:
        v_input = v
    _compare(
        ccsdt.compute_rhs_t_optimized(f, v_input, *t), ccsdt.compute_rhs_t(f, v, *t)
    )
    _compare(
        ccsdt.compute_rhs_l_optimized(f, v_input, *t, *lam),
        ccsdt.compute_rhs_l(f, v, *t, *lam),
    )


@pytest.mark.parametrize("nocc,nvir", [(0, 4), (4, 0), (2, 3)])
def test_optimized_ccsdt_reduced_orbital_spaces(nocc, nvir):
    (f, v), t, lam = _trial(nocc, nvir, np.complex128)
    _compare(ccsdt.compute_rhs_t_optimized(f, v, *t), ccsdt.compute_rhs_t(f, v, *t))
    _compare(
        ccsdt.compute_rhs_l_optimized(f, v, *t, *lam),
        ccsdt.compute_rhs_l(f, v, *t, *lam),
    )


@pytest.mark.parametrize("strided", [False, True])
def test_optimized_ccsdt_multiple_slabs(monkeypatch, strided):
    nocc, nvir = 3, 5
    (f, v), t, lam = _trial(nocc, nvir, np.complex128)
    # Two values of the sliced index fit per slab, leaving one in the tail.
    monkeypatch.setattr(_rhs_t_intermediates, "_SLAB_BYTES", 22_000)
    if strided:
        t = (*t[:2], np.asfortranarray(t[2]))
        lam = (*lam[:2], np.asfortranarray(lam[2]))
    _compare(ccsdt.compute_rhs_t_optimized(f, v, *t), ccsdt.compute_rhs_t(f, v, *t))
    _compare(
        ccsdt.compute_rhs_l_optimized(f, v, *t, *lam),
        ccsdt.compute_rhs_l(f, v, *t, *lam),
    )


def test_optimized_ccsdt_mixed_integral_precision():
    nocc, nvir = 3, 5
    (f, v), t, lam = _trial(nocc, nvir, np.float32)
    (_, complex_v), _, _ = _trial(nocc, nvir, np.complex64)
    blocks = _orbital_blocks(v, nocc)
    complex_blocks = _orbital_blocks(complex_v, nocc)
    for key in ("ooov", "vvvv"):
        mixed = {**blocks, key: complex_blocks[key]}
        _compare(
            ccsdt.compute_rhs_t_optimized(f, mixed, *t),
            ccsdt.compute_rhs_t(f, mixed, *t),
        )
        _compare(
            ccsdt.compute_rhs_l_optimized(f, mixed, *t, *lam),
            ccsdt.compute_rhs_l(f, mixed, *t, *lam),
        )


def test_optimized_ccsdt_ao_action():
    nocc, nvir, nao = 3, 4, 8
    norb = nocc + nvir
    rng = np.random.default_rng(831)
    (f, _), t, lam = _trial(nocc, nvir, np.complex128)
    coefficients, _ = np.linalg.qr(_sample(rng, (nao, norb)))
    ao = _sample(rng, (nao,) * 4)
    ao = ao - ao.swapaxes(0, 1)
    ao = ao - ao.swapaxes(2, 3)
    mo = np.einsum(
        "mp,nq,mnrs,ru,sv->pquv",
        coefficients.conj(),
        coefficients.conj(),
        ao,
        coefficients,
        coefficients,
        optimize=True,
    )
    blocks = _orbital_blocks(mo, nocc, include_vvvv=False)
    calls = []

    def ao_action(pairs, *, transpose):
        calls.append(transpose)
        assert pairs.ndim == 3
        assert pairs.shape[1:] == (nao, nao)
        assert 0 < pairs.shape[0] <= 2
        equation = "pqrs,bpq->brs" if transpose else "pqrs,brs->bpq"
        return np.einsum(equation, ao, pairs, optimize=True)

    action = ccsd.ao_four_virtual(coefficients[:, nocc:], ao_action, batch_size=2)
    _compare(
        ccsdt.compute_rhs_t_optimized(f, blocks, *t, four_virtual=action),
        ccsdt.compute_rhs_t(f, mo, *t),
    )
    assert set(calls) == {False}
    calls.clear()
    _compare(
        ccsdt.compute_rhs_l_optimized(f, blocks, *t, *lam, four_virtual=action),
        ccsdt.compute_rhs_l(f, mo, *t, *lam),
    )
    assert set(calls) == {True}
