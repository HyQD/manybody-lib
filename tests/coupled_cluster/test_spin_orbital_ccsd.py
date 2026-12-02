"""Test the dense and AO-backed spin-orbital CCSD entry points."""

from itertools import product

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccsd


def _antisymmetrize(tensor):
    tensor = tensor - tensor.swapaxes(0, 1)
    return tensor - tensor.swapaxes(2, 3)


def test_ao_action_and_blocked_residuals():
    rng = np.random.default_rng(524)
    nocc, nvir, nao = 4, 3, 8
    norb = nocc + nvir

    def complex_sample(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    coefficients, _ = np.linalg.qr(complex_sample((nao, norb)))
    ao = _antisymmetrize(complex_sample((nao,) * 4))
    mo = np.einsum(
        "mp,nq,mnrs,ru,sv->pquv",
        coefficients.conj(),
        coefficients.conj(),
        ao,
        coefficients,
        coefficients,
        optimize=True,
    )
    f = rng.normal(size=(norb, norb))
    shape = (nvir, nvir, nocc, nocc)
    t1, l1 = (0.1 * rng.normal(size=(nvir, nocc)) for _ in range(2))
    t2, l2 = (_antisymmetrize(0.1 * complex_sample(shape)) for _ in range(2))

    o = slice(0, nocc)
    v = slice(nocc, norb)
    spaces = {"o": o, "v": v}
    blocks = {
        first + second: mo[tuple(spaces[orbital] for orbital in first + second)]
        for first, second in product(("oo", "ov", "vv"), repeat=2)
        if first + second != "vvvv"
    }

    calls = []

    def ao_action(pairs, *, transpose):
        calls.append((len(pairs), transpose))
        equation = "pqrs,bpq->brs" if transpose else "pqrs,brs->bpq"
        return np.einsum(equation, ao, pairs, optimize=True)

    action = ccsd.ao_four_virtual(coefficients[:, v], ao_action, batch_size=4)
    dense_action = ccsd.ao_four_virtual(coefficients[:, v], ao, batch_size=4)
    for transposed, equation in (
        (False, "abef,efij->abij"),
        (True, "efab,efij->abij"),
    ):
        expected = np.einsum(equation, mo[v, v, v, v], l2, optimize=True)
        np.testing.assert_allclose(
            dense_action(l2, transpose=transposed), expected, atol=2e-12
        )

    rt = ccsd.compute_rhs_t(f, blocks, t1, t2, four_virtual=action)
    lt = ccsd.compute_rhs_l(f, blocks, t1, t2, l1, l2, four_virtual=action)
    assert calls == [(4, False), (2, False), (4, True), (2, True)]
    for blocked, expected in (
        (rt, ccsd.compute_rhs_t(f, mo, t1, t2)),
        (lt, ccsd.compute_rhs_l(f, mo, t1, t2, l1, l2)),
    ):
        for actual, reference in zip(blocked, expected, strict=True):
            np.testing.assert_allclose(actual, reference, atol=2e-12)

    np.testing.assert_allclose(
        ccsd.compute_correlation_energy(f, blocks, t1, t2),
        ccsd.compute_correlation_energy(f, mo, t1, t2),
    )


@pytest.mark.parametrize("nocc, nvir", [(3, 4), (0, 3), (1, 3), (3, 0)])
def test_reference_density_and_residual_shapes(nocc, nvir):
    norb = nocc + nvir
    t1 = np.zeros((nvir, nocc), dtype=np.float32)
    t2 = np.zeros((nvir, nvir, nocc, nocc), dtype=np.float32)
    gamma = ccsd.compute_one_rdm(t1, t2, t1, t2)
    density = ccsd.compute_two_rdm(t1, t2, t1, t2)
    assert gamma.dtype == density.dtype == np.float32

    reference = np.diag([1] * nocc + [0] * nvir)
    np.testing.assert_array_equal(gamma, reference)
    products = np.einsum("pr,qs->pqrs", reference, reference)
    np.testing.assert_array_equal(density, products - products.swapaxes(2, 3))
    np.testing.assert_array_equal(
        ccsd.compute_one_rdm(t1, t2, t1, t2, normal_ordered=True), np.zeros_like(gamma)
    )
    np.testing.assert_array_equal(
        ccsd.compute_two_rdm(t1, t2, t1, t2, normal_ordered=True),
        np.zeros_like(density),
    )

    f = np.zeros((norb, norb), dtype=np.float32)
    v = np.zeros((norb,) * 4, dtype=np.float32)
    for r1, r2 in (
        ccsd.compute_rhs_t(f, v, t1, t2),
        ccsd.compute_rhs_l(f, v, t1, t2, t1, t2),
    ):
        np.testing.assert_array_equal(r1, t1)
        np.testing.assert_array_equal(r2, t2)
        assert r1.dtype == r2.dtype == np.float32

    # The batched action also handles an empty pair space.
    nao = max(1, nvir)
    action = ccsd.ao_four_virtual(
        np.eye(nao, nvir, dtype=np.float32), np.zeros((nao,) * 4)
    )
    np.testing.assert_array_equal(action(t2), t2)
