"""Compare numerical closed-shell CC kernels with determinant exponentials."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccd, ccs, ccsd
from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial
from tests.symbolic.closed_shell.test_rccsd_determinants import _determinant_expectations


@pytest.mark.parametrize(
    "kernel, active",
    ((ccs, (0,)), (ccd, (1,)), (ccsd, (0, 1))),
    ids=("ccs", "ccd", "ccsd"),
)
def test_closed_shell_kernels_against_determinant_exponentials(kernel, active):
    # Two occupied and two virtual orbitals include coincident and distinct
    # HJO doubles pairs in the 36 determinants of the fixed-spin sector.
    f, u, t1, t2, l1, l2 = _trial(np.complex128, nvir=2)
    t, l = (t1, t2), (l1, l2)
    t_active = tuple(t[index] for index in active)
    l_active = tuple(l[index] for index in active)
    # The shared determinant oracle assembles both ranks.
    oracle_amplitudes = tuple(
        value if index in active else np.zeros_like(value)
        for pair in (t, l)
        for index, value in enumerate(pair)
    )
    expected = _determinant_expectations(f, u, *oracle_amplitudes)

    args = f, u, *t_active
    correlation = kernel.compute_correlation_energy(*args)
    rt = kernel.compute_rhs_t(*args)
    rl = kernel.compute_rhs_l(*args, *l_active)
    if len(active) == 1:
        rt, rl = (rt,), (rl,)

    tol = 1e-12
    np.testing.assert_allclose(
        correlation, expected.electronic_energy - expected.reference_energy, atol=tol, rtol=0
    )
    for index, right, left in zip(active, rt, rl, strict=True):
        np.testing.assert_allclose(right, expected.right[index], atol=tol, rtol=0)
        np.testing.assert_allclose(left, expected.left[index], atol=tol, rtol=0)
    np.testing.assert_allclose(
        kernel.compute_one_rdm(*t_active, *l_active), expected.one_rdm, atol=tol, rtol=0
    )
    np.testing.assert_allclose(
        kernel.compute_two_rdm(*t_active, *l_active), expected.two_rdm, atol=tol, rtol=0
    )
