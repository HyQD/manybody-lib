"""Check stage-local reuse and prepared spatial integral snapshots."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import PreparedResidualIntegrals, ccd, ccsd
from manybody_lib.coupled_cluster.closed_shell.ccd import rhs_l_ref as ccd_left
from manybody_lib.coupled_cluster.closed_shell.ccd import rhs_t_ref as ccd_right
from manybody_lib.coupled_cluster.closed_shell.ccsd import rhs_l_ref as ccsd_left
from manybody_lib.coupled_cluster.closed_shell.ccsd import rhs_t_ref as ccsd_right

from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial


@pytest.mark.parametrize(
    "method, right_ref, left_ref, active",
    ((ccd, ccd_right, ccd_left, (1,)), (ccsd, ccsd_right, ccsd_left, (0, 1))),
)
@pytest.mark.parametrize("ladder", ("gemm", "pairs", "real"))
@pytest.mark.parametrize("pack_ovvv", (False, True))
def test_stage_residuals_with_changing_inputs(
    method, right_ref, left_ref, active, ladder, pack_ovvv,
):
    nocc = 2
    f, u, t1, t2, l1, l2 = _trial(np.complex128, nvir=3, nocc=nocc)
    if ladder == "real":
        u = u.real
    snapshot = PreparedResidualIntegrals(u, nocc, ladder=ladder, pack_ovvv=pack_ovvv)
    original_u = u.copy()

    def check(current_f, actual_u, expected_u, right, left):
        args = (current_f, actual_u, *(right[k] for k in active))
        ref_args = (current_f, expected_u, *(right[k] for k in active))
        multipliers = tuple(left[k] for k in active)
        expected = (
            right_ref.compute_rhs_t(*ref_args),
            left_ref.compute_rhs_l(*ref_args, *multipliers),
        )
        for actual in (
            method.compute_rhs_pair(*args, *multipliers),
            (method.compute_rhs_t(*args), method.compute_rhs_l(*args, *multipliers)),
        ):
            for actual_side, expected_side in zip(actual, expected, strict=True):
                if len(active) == 1:
                    actual_side, expected_side = (actual_side,), (expected_side,)
                for block, reference in zip(actual_side, expected_side, strict=True):
                    assert block.dtype == reference.dtype == np.complex128
                    np.testing.assert_allclose(block, reference, atol=2e-12, rtol=2e-12)
                    if block.ndim == 4:
                        np.testing.assert_allclose(
                            block, block.transpose(1, 0, 3, 2), atol=2e-12, rtol=2e-12,
                        )

    check(f, u, u, (t1, t2), (l1, l2))
    check(f, snapshot, u, (t1, t2), (l1, l2))
    next_f = f + 0.3j * np.eye(f.shape[0])
    next_right = (0.7j * t1, 0.8 * t2)
    next_left = (0.4 * l1, 0.5j * l2)
    u[0, 0, 0, 0] -= 0.31
    u[nocc, nocc, nocc, nocc] += 0.52
    u[0, nocc, nocc, nocc + 1] += 0.17
    u[nocc, 0, nocc + 1, nocc] += 0.17
    check(next_f, snapshot, original_u, next_right, next_left)
    updated = PreparedResidualIntegrals(u, nocc, ladder=ladder, pack_ovvv=pack_ovvv)
    check(next_f, updated, u, next_right, next_left)


@pytest.mark.parametrize("method", (ccd, ccsd))
def test_joint_preserves_standalone_promotion(method):
    f, u, t1, t2, l1, l2 = _trial(np.complex128)
    right = tuple(t.astype(np.complex64) for t in (t1, t2))
    left = (l1, l2)
    if method is ccd:
        right, left = right[1:], left[1:]
    args = (f, u, *right)
    actual = method.compute_rhs_pair(*args, *left)
    for value, expected in zip(
        actual, (method.compute_rhs_t(*args), method.compute_rhs_l(*args, *left)),
        strict=True,
    ):
        if method is ccd:
            value, expected = (value,), (expected,)
        for block, reference in zip(value, expected, strict=True):
            assert block.dtype == reference.dtype
            np.testing.assert_array_equal(block, reference)


@pytest.mark.parametrize("nocc,nvir", ((0, 3), (3, 0)))
def test_prepared_residuals_with_empty_orbital_space(nocc, nvir):
    f, u, t1, t2, l1, l2 = _trial(np.complex128, nvir=nvir, nocc=nocc)
    prepared = PreparedResidualIntegrals(u, nocc, ladder="pairs")
    for actual, expected in (
        (ccd.compute_rhs_pair(f, prepared, t2, l2), ccd.compute_rhs_pair(f, u, t2, l2)),
        (
            ccsd.compute_rhs_pair(f, prepared, t1, t2, l1, l2),
            ccsd.compute_rhs_pair(f, u, t1, t2, l1, l2),
        ),
    ):
        for value, reference in zip(actual, expected, strict=True):
            if not isinstance(value, tuple):
                value, reference = (value,), (reference,)
            for block, expected_block in zip(value, reference, strict=True):
                np.testing.assert_array_equal(block, expected_block)


def test_pair_ladder_rejects_broken_exchange_symmetry():
    f, u, _, t2, _, l2 = _trial(np.complex128)
    prepared = PreparedResidualIntegrals(u, 2, ladder="pairs")
    t2[0, 1, 0, 1] += 1
    with pytest.raises(ValueError, match="pair exchange in doubles"):
        ccd.compute_rhs_t(f, prepared, t2)
    u[2, 3, 2, 2] += 1
    with pytest.raises(ValueError, match="pair exchange in u_vvvv"):
        PreparedResidualIntegrals(u, 2, ladder="pairs")
    with pytest.raises(ValueError, match="different orbital spaces"):
        ccd.compute_rhs_l(f, PreparedResidualIntegrals(u, 3), t2, l2)


@pytest.mark.parametrize(
    "ao_complex,mo_complex", ((False, False), (False, True), (True, False), (True, True)),
)
@pytest.mark.parametrize("nocc", (0, 2, 4, 5))
def test_exact_ao_snapshot_matches_dense(ao_complex, mo_complex, nocc):
    rng = np.random.default_rng(42)
    nao, nmo = 6, 5
    matrix = rng.normal(size=(nao**2, nao**2))
    if ao_complex:
        matrix = matrix + 1j * rng.normal(size=matrix.shape)
    eri = (0.5 * (matrix + matrix.T)).reshape((nao,) * 4)
    coefficients = rng.normal(size=(nao, nmo))
    if mo_complex:
        coefficients = coefficients + 1j * rng.normal(size=coefficients.shape)
    coefficients /= np.linalg.norm(coefficients, axis=0)
    bra = coefficients.conj()
    u = np.einsum("mp,nr,kq,ls,mnkl->pqrs", bra, coefficients, bra, coefficients, eri)
    u = 0.5 * (u + u.transpose(1, 0, 3, 2))

    expected = PreparedResidualIntegrals(u, nocc, ladder="pairs", pack_ovvv=True)
    actual = PreparedResidualIntegrals.from_ao(
        eri, coefficients, nocc, tile_size=2, pack_ovvv=True,
    )
    eri.fill(0)
    coefficients.fill(0)
    assert actual.nbytes == expected.nbytes
    assert actual._blocks.keys() == expected._blocks.keys()
    for name, block in actual._blocks.items():
        assert not block.flags.writeable
        assert block.dtype == u.dtype
        np.testing.assert_allclose(block, expected._blocks[name], atol=2e-12, rtol=2e-12)

    f, _, t1, t2, l1, l2 = _trial(np.complex128, nvir=nmo - nocc, nocc=nocc)
    for method, amplitudes in ((ccd, (t2, l2)), (ccsd, (t1, t2, l1, l2))):
        for result, reference in zip(
            method.compute_rhs_pair(f, actual, *amplitudes),
            method.compute_rhs_pair(f, expected, *amplitudes),
            strict=True,
        ):
            if method is ccd:
                result, reference = (result,), (reference,)
            for block, expected_block in zip(result, reference, strict=True):
                np.testing.assert_allclose(block, expected_block, atol=2e-12, rtol=2e-12)


def test_exact_ao_snapshot_requires_electron_exchange():
    eri = np.zeros((2,) * 4)
    eri[0, 1, 1, 1] = 1
    with pytest.raises(ValueError, match="electron exchange"):
        PreparedResidualIntegrals.from_ao(eri, np.eye(2), 1)
