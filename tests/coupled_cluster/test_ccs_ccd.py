"""Check the dedicated spin-orbital CCS and CCD residuals against CCSD."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs, ccsd
from tests.coupled_cluster.test_spin_orbital_ccsd import _antisymmetrize


@pytest.fixture(params=[np.complex64, np.complex128])
def trial(request):
    rng = np.random.default_rng(1093)
    nocc, nvir = 3, 4
    norb = nocc + nvir
    dtype = request.param

    def sample(shape):
        return (0.2 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))).astype(
            dtype
        )

    # Non-Hermitian trial tensors expose an incorrect use of pair adjoints.
    f = sample((norb, norb))
    v = _antisymmetrize(sample((norb,) * 4))
    t1, l1 = (sample((nvir, nocc)) for _ in range(2))
    t2, l2 = (_antisymmetrize(sample((nvir, nvir, nocc, nocc))) for _ in range(2))
    return f, v, t1, t2, l1, l2


def _blocks(v, nocc, keys):
    spaces = {"o": slice(0, nocc), "v": slice(nocc, None)}
    return {key: v[tuple(spaces[label] for label in key)] for key in keys}


def _assert_residual(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    tolerance = 20 * np.finfo(expected.dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def test_ccs_residuals_match_ccsd_singles(trial):
    f, v, t1, t2, l1, l2 = trial
    t2 = np.zeros_like(t2)
    l2 = np.zeros_like(l2)
    expected_t1, _ = ccsd.compute_rhs_t(f, v, t1, t2)
    expected_l1, _ = ccsd.compute_rhs_l(f, v, t1, t2, l1, l2)

    # The dedicated singles equations use only these four orbital blocks.
    blocks = _blocks(v, t1.shape[1], ("ooov", "oovv", "ovov", "ovvv"))
    for integrals in (v, blocks):
        _assert_residual(ccs.compute_rhs_t(f, integrals, t1), expected_t1)
        _assert_residual(ccs.compute_rhs_l(f, integrals, t1, l1), expected_l1)


def test_ccd_residuals_match_ccsd_doubles(trial):
    f, v, t1, t2, l1, l2 = trial
    nocc = t1.shape[1]
    t1 = np.zeros_like(t1)
    l1 = np.zeros_like(l1)
    _, expected_t2 = ccsd.compute_rhs_t(f, v, t1, t2)
    _, expected_l2 = ccsd.compute_rhs_l(f, v, t1, t2, l1, l2)

    _assert_residual(ccd.compute_rhs_t(f, v, t2), expected_t2)
    _assert_residual(ccd.compute_rhs_l(f, v, t2, l2), expected_l2)

    # Use the MO basis itself as the AO basis in the four-virtual callback.
    # The block mappings omit VVVV and all blocks that couple to singles.
    coefficients = np.eye(f.shape[0], dtype=f.dtype)[:, nocc:]
    action = ccsd.ao_four_virtual(coefficients, v, batch_size=2)
    transposes = []

    def four_virtual(x, *, transpose):
        transposes.append(transpose)
        return action(x, transpose=transpose)

    left_blocks = _blocks(v, nocc, ("oooo", "oovv", "ovov"))
    right_blocks = left_blocks | _blocks(v, nocc, ("vvoo",))
    actual_t2 = ccd.compute_rhs_t(f, right_blocks, t2, four_virtual=four_virtual)
    actual_l2 = ccd.compute_rhs_l(f, left_blocks, t2, l2, four_virtual=four_virtual)
    assert transposes == [False, True]
    _assert_residual(actual_t2, expected_t2)
    _assert_residual(actual_l2, expected_l2)
    for residual in (actual_t2, actual_l2):
        _assert_residual(residual, -residual.swapaxes(0, 1))
        _assert_residual(residual, -residual.swapaxes(2, 3))
