"""Check the original-integral closed-shell energy and residual kernels."""

from itertools import product

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccd, ccs, ccsd
from manybody_lib.coupled_cluster.closed_shell.ccsd import rhs_l_ref, rhs_t_ref
from manybody_lib.coupled_cluster.spin_orbital import ccd as spin_ccd
from manybody_lib.coupled_cluster.spin_orbital import ccs as spin_ccs
from manybody_lib.coupled_cluster.spin_orbital import ccsd as spin_ccsd
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)


def _pair_average(array):
    return 0.5 * (array + array.transpose(1, 0, 3, 2))


def _trial(dtype, nvir=3, nocc=2):
    rng = np.random.default_rng(9213)
    norb = nocc + nvir

    def sample(shape):
        values = rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            values = values + 1j * rng.normal(size=shape)
        return (0.2 * values).astype(dtype)

    # Only simultaneous electron exchange is imposed, so the mixed blocks
    # probe both orientations independently even at complex amplitudes.
    f = sample((norb, norb))
    u = _pair_average(sample((norb,) * 4))
    t1, l1 = (sample((nvir, nocc)) for _ in range(2))
    t2, l2 = (_pair_average(sample((nvir, nvir, nocc, nocc))) for _ in range(2))
    return f, u, t1, t2, l1, l2


@pytest.mark.parametrize(
    "kernel, spin_kernel, active",
    ((ccs, spin_ccs, (0,)), (ccd, spin_ccd, (1,)), (ccsd, spin_ccsd, (0, 1))),
    ids=("ccs", "ccd", "ccsd"),
)
@pytest.mark.parametrize("dtype", (np.float64, np.complex64, np.complex128))
def test_closed_shell_residuals_match_spin_orbitals(kernel, spin_kernel, active, dtype):
    f, u, t1, t2, l1, l2 = _trial(dtype)
    right = (t1, t2)
    left = (l1, l2)
    spin_right = (_spin_singles(t1), _spin_doubles(t2))
    # Convert the HJO dual coefficients to ordinary de-excitation
    # coefficients before lifting them to spin orbitals.
    spin_left = (_spin_singles(l1 / 2), _spin_doubles(l2 / 3 + l2.swapaxes(2, 3) / 6))
    args = (f, u, *(right[index] for index in active))
    spin_args = (_spin_fock(f), _spin_interaction(u), *(spin_right[index] for index in active))
    energy = kernel.compute_correlation_energy(*args)
    expected_energy = spin_kernel.compute_correlation_energy(*spin_args)
    residuals_t = kernel.compute_rhs_t(*args)
    residuals_l = kernel.compute_rhs_l(*args, *(left[index] for index in active))
    expected_t = spin_kernel.compute_rhs_t(*spin_args)
    expected_l = spin_kernel.compute_rhs_l(*spin_args, *(spin_left[index] for index in active))
    if len(active) == 1:
        residuals_t, residuals_l = (residuals_t,), (residuals_l,)
        expected_t, expected_l = (expected_t,), (expected_l,)

    tol = 100 * np.finfo(dtype).eps
    assert energy.dtype == dtype
    np.testing.assert_allclose(energy, expected_energy, atol=tol, rtol=tol)
    for index, rt, rl, spin_t, spin_l in zip(
        active, residuals_t, residuals_l, expected_t, expected_l, strict=True
    ):
        assert rt.dtype == rl.dtype == dtype
        if index == 0:
            target_t = spin_t[::2, ::2]
            target_l = spin_l[::2, ::2] + spin_l[1::2, 1::2]
        else:
            target_t = spin_t[::2, 1::2, ::2, 1::2]
            target_l = sum(
                spin_l[s::2, t::2, s::2, t::2] for s, t in product(range(2), repeat=2)
            )
            for residual in (rt, rl):
                np.testing.assert_allclose(
                    residual, residual.transpose(1, 0, 3, 2), atol=tol, rtol=tol
                )
        assert rt.shape == rl.shape == target_t.shape
        np.testing.assert_allclose(rt, target_t, atol=tol, rtol=tol)
        np.testing.assert_allclose(rl, target_l, atol=tol, rtol=tol)


def test_ccsd_rank_reductions():
    f, u, t1, t2, l1, l2 = _trial(np.complex128)
    zt1, zt2, zl1, zl2 = (np.zeros_like(x) for x in (t1, t2, l1, l2))
    for index, kernel, t, l, args, multipliers in (
        (0, ccs, t1, l1, (t1, zt2), (l1, zl2)),
        (1, ccd, t2, l2, (zt1, t2), (zl1, l2)),
    ):
        expected_energy = ccsd.compute_correlation_energy(f, u, *args)
        expected_t = ccsd.compute_rhs_t(f, u, *args)[index]
        expected_l = ccsd.compute_rhs_l(f, u, *args, *multipliers)[index]
        np.testing.assert_allclose(
            kernel.compute_correlation_energy(f, u, t), expected_energy
        )
        np.testing.assert_allclose(kernel.compute_rhs_t(f, u, t), expected_t)
        np.testing.assert_allclose(kernel.compute_rhs_l(f, u, t, l), expected_l)


@pytest.mark.parametrize(
    "nocc, nvir, dtype",
    ((2, 3, np.complex128), (1, 1, np.complex64), (0, 2, np.float64), (2, 0, np.float64)),
)
def test_ccsd_intermediate_residuals_match_expanded_reference(nocc, nvir, dtype):
    f, u, t1, t2, l1, l2 = _trial(dtype, nvir=nvir, nocc=nocc)
    args = f, u, t1, t2
    tol = 100 * np.finfo(dtype).eps
    for actual, expected in (
        (ccsd.compute_rhs_t(*args), rhs_t_ref.compute_rhs_t(*args)),
        (ccsd.compute_rhs_l(*args, l1, l2), rhs_l_ref.compute_rhs_l(*args, l1, l2)),
    ):
        for actual_block, expected_block in zip(actual, expected, strict=True):
            assert actual_block.dtype == expected_block.dtype
            assert actual_block.shape == expected_block.shape
            np.testing.assert_allclose(actual_block, expected_block, atol=tol, rtol=tol)


def test_ccsd_intermediate_residuals_with_strided_mixed_precision_inputs():
    f, u, t1, t2, l1, l2 = _trial(np.complex128)
    f = f.real.astype(np.float32)[::-1, ::-1]
    u = u[::-1, ::-1, ::-1, ::-1]
    t1 = t1.real[::-1, ::-1]
    t2 = t2.astype(np.complex64)[::-1, ::-1, ::-1, ::-1]
    l1 = l1[::-1, ::-1]
    l2 = l2.real[::-1, ::-1, ::-1, ::-1]
    args = f, u, t1, t2
    for actual, expected in (
        (ccsd.compute_rhs_t(*args), rhs_t_ref.compute_rhs_t(*args)),
        (ccsd.compute_rhs_l(*args, l1, l2), rhs_l_ref.compute_rhs_l(*args, l1, l2)),
    ):
        for actual_block, expected_block in zip(actual, expected, strict=True):
            assert actual_block.dtype == expected_block.dtype == np.complex128
            np.testing.assert_allclose(actual_block, expected_block, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "kernel, active, coincident_pair",
    (
        (ccs, (0,), False),
        (ccd, (1,), False),
        (ccd, (1,), True),
        (ccsd, (0, 1), False),
        (ccsd, (0, 1), True),
    ),
    ids=("ccs", "ccd", "ccd-coincident", "ccsd", "ccsd-coincident"),
)
def test_left_residual_differentiates_lagrangian(kernel, active, coincident_pair):
    f, u, t1, t2, l1, l2 = _trial(np.complex128)
    if coincident_pair:
        dt1, dt2 = np.zeros_like(t1), np.zeros_like(t2)
        dt2[0, 0, 0, 0] = 1 + 0.2j
    else:
        dt1, dt2 = l1, l2
    t = tuple((t1, t2)[index] for index in active)
    l = tuple((l1, l2)[index] for index in active)
    direction = tuple((dt1, dt2)[index] for index in active)
    weights = (1.0, 0.5)

    def pairing(residual, variation):
        components = (residual,) if len(active) == 1 else residual
        return sum(
            weights[index] * np.sum(component * change)
            for index, component, change in zip(active, components, variation, strict=True)
        )

    def lagrangian(step):
        shifted = tuple(a + step * da for a, da in zip(t, direction, strict=True))
        return kernel.compute_correlation_energy(f, u, *shifted) + pairing(
            kernel.compute_rhs_t(f, u, *shifted), l
        )

    def central_difference(step):
        return (lagrangian(step) - lagrangian(-step)) / (2 * step)

    reference = (4 * central_difference(5e-4) - central_difference(1e-3)) / 3
    derivative = pairing(kernel.compute_rhs_l(f, u, *t, *l), direction)
    np.testing.assert_allclose(derivative, reference, atol=1e-11, rtol=1e-11)
