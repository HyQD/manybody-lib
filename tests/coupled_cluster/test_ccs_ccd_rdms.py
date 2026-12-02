"""Check the dedicated CCS and CCD one- and two-body densities."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs, ccsd
from tests.coupled_cluster.test_ccs_ccd import trial


@pytest.mark.parametrize("method", (ccs, ccd), ids=("ccs", "ccd"))
def test_rdms_match_restricted_ccsd(trial, method):
    f, v, t1, t2, l1, l2 = trial
    nocc = t1.shape[1]
    tolerance = 30 * np.finfo(f.dtype).eps
    if method is ccs:
        t, l, weight = t1, l1, 1
        t2, l2 = np.zeros_like(t2), np.zeros_like(l2)
    else:
        t, l, weight = t2, l2, 0.25
        t1, l1 = np.zeros_like(t1), np.zeros_like(l1)

    r = method.compute_rhs_t(f, v, t)
    ec = ccsd.compute_correlation_energy(f, v, t1, t2)
    lagrangian = ec + weight * np.sum(l * r)
    h = f - np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    occupied_v = v[:nocc, :nocc, :nocc, :nocc]
    reference_energy = np.trace(h[:nocc, :nocc]) + 0.5 * np.einsum("ijij->", occupied_v)

    for normal_ordered in (False, True):
        gamma = method.compute_one_rdm(t, l, normal_ordered=normal_ordered)
        density = method.compute_two_rdm(t, l, normal_ordered=normal_ordered)
        assert gamma.dtype == density.dtype == f.dtype
        expected_gamma = ccsd.compute_one_rdm(
            t1, t2, l1, l2, normal_ordered=normal_ordered
        )
        expected_density = ccsd.compute_two_rdm(
            t1, t2, l1, l2, normal_ordered=normal_ordered
        )
        np.testing.assert_allclose(
            gamma, expected_gamma, atol=tolerance, rtol=tolerance
        )
        np.testing.assert_allclose(
            density, expected_density, atol=tolerance, rtol=tolerance
        )
        for a, b in ((0, 1), (2, 3)):
            np.testing.assert_allclose(
                density, -density.swapaxes(a, b), atol=tolerance, rtol=tolerance
            )

        if normal_ordered:
            np.testing.assert_allclose(np.trace(gamma), 0, atol=tolerance)
            one_body, expected_energy = f, lagrangian
        else:
            np.testing.assert_allclose(np.trace(gamma), nocc, atol=tolerance)
            np.testing.assert_allclose(
                np.einsum("pqrq->pr", density),
                (nocc - 1) * gamma,
                atol=tolerance,
                rtol=tolerance,
            )
            one_body, expected_energy = h, reference_energy + lagrangian
        energy = np.einsum("pq,pq->", one_body, gamma) + 0.25 * np.einsum(
            "pqrs,pqrs->", v, density
        )
        np.testing.assert_allclose(
            energy, expected_energy, atol=tolerance, rtol=tolerance
        )


@pytest.mark.parametrize("method,rank", ((ccs, 1), (ccd, 2)), ids=("ccs", "ccd"))
@pytest.mark.parametrize("nocc,nvir", ((2, 3), (0, 3), (3, 0), (0, 0)))
def test_reference_rdms(method, rank, nocc, nvir):
    amplitudes = np.zeros((nvir,) * rank + (nocc,) * rank, dtype=np.complex64)
    reference = np.diag([1] * nocc + [0] * nvir)
    products = np.einsum("pr,qs->pqrs", reference, reference)
    density = products - products.swapaxes(2, 3)

    for kernel, expected in (
        (method.compute_one_rdm, reference),
        (method.compute_two_rdm, density),
    ):
        full = kernel(amplitudes, amplitudes)
        normal = kernel(amplitudes, amplitudes, normal_ordered=True)
        assert full.dtype == normal.dtype == amplitudes.dtype
        np.testing.assert_array_equal(full, expected)
        np.testing.assert_array_equal(normal, np.zeros_like(expected))
