"""Validate full and normal-ordered spatial coupled-cluster densities."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccd, ccs, ccsd
from manybody_lib.coupled_cluster.spin_orbital import ccd as spin_ccd
from manybody_lib.coupled_cluster.spin_orbital import ccs as spin_ccs
from manybody_lib.coupled_cluster.spin_orbital import ccsd as spin_ccsd
from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial
from tests.symbolic.closed_shell.test_ci_sigma_generation import _spin_doubles, _spin_singles


@pytest.mark.parametrize(
    "kernel, spin_kernel, active",
    ((ccs, spin_ccs, (0,)), (ccd, spin_ccd, (1,)), (ccsd, spin_ccsd, (0, 1))),
    ids=("ccs", "ccd", "ccsd"),
)
@pytest.mark.parametrize("dtype", (np.float64, np.complex64, np.complex128))
def test_closed_shell_rdms_match_spin_orbitals(kernel, spin_kernel, active, dtype):
    # Five virtual orbitals exercise the all-virtual block's final partial slab.
    f, u, t1, t2, l1, l2 = _trial(dtype, nvir=5)
    nvir, nocc = t1.shape
    norb = nvir + nocc
    right, left = (t1, t2), (l1, l2)
    spin_t = (_spin_singles(t1), _spin_doubles(t2))
    spin_l = (_spin_singles(l1 / 2), _spin_doubles(l2 / 3 + l2.swapaxes(2, 3) / 6))
    args = tuple(array[index] for array in (right, left) for index in active)
    spin_args = tuple(array[index] for array in (spin_t, spin_l) for index in active)

    o = slice(0, nocc)
    h = f - 2 * np.einsum("piqi->pq", u[:, o, :, o]) + np.einsum("piiq->pq", u[:, o, o, :])
    e_ref = (
        2 * np.trace(h[o, o])
        + 2 * np.einsum("ijij->", u[o, o, o, o])
        - np.einsum("ijji->", u[o, o, o, o])
    )
    energy_args = f, u, *(right[index] for index in active)
    residuals = kernel.compute_rhs_t(*energy_args)
    if len(active) == 1:
        residuals = (residuals,)
    weight = (1.0, 0.5)
    lagrangian = kernel.compute_correlation_energy(*energy_args) + sum(
        weight[index] * np.sum(left[index] * residual)
        for index, residual in zip(active, residuals, strict=True)
    )
    tol = 100 * np.finfo(dtype).eps

    for normal_ordered in (False, True):
        one = kernel.compute_one_rdm(*args, normal_ordered=normal_ordered)
        two = kernel.compute_two_rdm(*args, normal_ordered=normal_ordered)
        reference_one = spin_kernel.compute_one_rdm(*spin_args, normal_ordered=normal_ordered)
        reference_two = spin_kernel.compute_two_rdm(*spin_args, normal_ordered=normal_ordered)
        expected_one = np.einsum("pxqx->pq", reference_one.reshape((norb, 2) * 2))
        expected_two = np.einsum("pxqyrxsy->pqrs", reference_two.reshape((norb, 2) * 4))
        assert one.dtype == two.dtype == dtype
        assert one.shape == (norb,) * 2 and two.shape == (norb,) * 4
        np.testing.assert_allclose(one, expected_one, atol=tol, rtol=tol)
        np.testing.assert_allclose(two, expected_two, atol=tol, rtol=tol)
        np.testing.assert_allclose(two, two.transpose(1, 0, 3, 2), atol=tol, rtol=tol)

        if normal_ordered:
            np.testing.assert_allclose(np.trace(one), 0, atol=tol)
            integral_contraction = np.sum(f * one) + 0.5 * np.sum(u * two)
            expected_energy = lagrangian
        else:
            nelec = 2 * nocc
            np.testing.assert_allclose(np.trace(one), nelec, atol=tol)
            np.testing.assert_allclose(
                np.einsum("pqrq->pr", two), (nelec - 1) * one, atol=tol, rtol=tol
            )
            integral_contraction = np.sum(h * one) + 0.5 * np.sum(u * two)
            expected_energy = e_ref + lagrangian
        np.testing.assert_allclose(integral_contraction, expected_energy, atol=tol, rtol=tol)


@pytest.mark.parametrize("nocc,nvir", ((2, 3), (2, 0), (0, 3), (0, 0)))
def test_closed_shell_rdms_at_zero_amplitudes(nocc, nvir):
    norb = nocc + nvir
    t1 = np.zeros((nvir, nocc), dtype=np.complex128)
    t2 = np.zeros((nvir, nvir, nocc, nocc), dtype=t1.dtype)
    projector = np.diag([1] * nocc + [0] * nvir)
    gamma_ref = 2 * projector
    two_ref = 4 * np.einsum("pr,qs->pqrs", projector, projector)
    two_ref -= 2 * np.einsum("ps,qr->pqrs", projector, projector)

    for kernel, arrays in ((ccs, (t1,)), (ccd, (t2,)), (ccsd, (t1, t2))):
        args = arrays + arrays
        one = kernel.compute_one_rdm(*args)
        two = kernel.compute_two_rdm(*args)
        assert one.shape == (norb,) * 2 and two.shape == (norb,) * 4
        np.testing.assert_array_equal(one, gamma_ref)
        np.testing.assert_array_equal(two, two_ref)
        np.testing.assert_array_equal(kernel.compute_one_rdm(*args, normal_ordered=True), 0)
        np.testing.assert_array_equal(kernel.compute_two_rdm(*args, normal_ordered=True), 0)


@pytest.mark.parametrize("normal_ordered", (False, True))
def test_ccsd_rdms_reduce_to_ccs_and_ccd(normal_ordered):
    _, _, t1, t2, l1, l2 = _trial(np.complex128)
    zero_t1, zero_t2, zero_l1, zero_l2 = (
        np.zeros_like(amplitude) for amplitude in (t1, t2, l1, l2)
    )
    for kernel, active, padded in (
        (ccs, (t1, l1), (t1, zero_t2, l1, zero_l2)),
        (ccd, (t2, l2), (zero_t1, t2, zero_l1, l2)),
    ):
        for name in ("compute_one_rdm", "compute_two_rdm"):
            actual = getattr(kernel, name)(*active, normal_ordered=normal_ordered)
            expected = getattr(ccsd, name)(*padded, normal_ordered=normal_ordered)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
