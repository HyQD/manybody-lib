"""Precision regression checks for the compact restricted triples ladders."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import _triples_ladder, ccdt, ccsdt
from manybody_lib.coupled_cluster.closed_shell._rdm import density_from_terms
from manybody_lib.coupled_cluster.closed_shell.ccdt import _specs as ccdt_specs
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_l_ref as ccdt_left
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_t_ref as ccdt_right
from manybody_lib.coupled_cluster.closed_shell.ccsdt import _specs as ccsdt_specs
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_l_ref as ccsdt_left
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_t_ref as ccsdt_right
from tests.coupled_cluster.test_closed_shell_cc_residuals import _pair_average
from tests.symbolic.closed_shell.test_rccsdt_manifold import _column_symmetric_trial

_METHODS = (
    pytest.param(ccsdt, ccsdt_right, ccsdt_left, ccsdt_specs, (1, 2, 3), id="rccsdt"),
    pytest.param(ccdt, ccdt_right, ccdt_left, ccdt_specs, (2, 3), id="rccdt"),
)
_PROMOTIONS = (
    pytest.param(np.float32, np.float64, id="real"),
    pytest.param(np.complex64, np.complex128, id="complex"),
)


def _assert_blocks(actual, expected, dtype, *, atol=2e-12, rtol=2e-12):
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == np.dtype(dtype)
        np.testing.assert_allclose(value, reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kernel,right_ref,left_ref,specs,ranks", _METHODS)
@pytest.mark.parametrize("amplitude_dtype,integral_dtype", _PROMOTIONS)
def test_promoted_ladder_preserves_small_residual_components(
    kernel, right_ref, left_ref, specs, ranks, amplitude_dtype, integral_dtype
):
    f = np.zeros((4, 4), dtype=integral_dtype)
    u = np.zeros((4,) * 4, dtype=integral_dtype)
    u[2, 3, 2, 3] = u[3, 2, 3, 2] = 1
    t = tuple(np.zeros((2,) * (2 * rank), dtype=amplitude_dtype) for rank in ranks)
    t2 = t[-2]
    factor = 1 + 1j if np.issubdtype(amplitude_dtype, np.complexfloating) else 1
    t2[0, 1, 0, 1] = t2[1, 0, 1, 0] = factor
    t2[0, 1, 1, 0] = t2[1, 0, 0, 1] = factor * 1e-8
    # The even/odd combinations round the smaller entry away if computed
    # in the amplitude dtype before being stored in the wider ladder.
    expected_right = right_ref.compute_rhs_t(f, u, *t)
    expected_left = left_ref.compute_rhs_l(f, u, *t, *t)
    index = (0, 1, 1, 0)
    assert expected_right[-2][index] == t2[index]
    assert expected_left[-2][index] == t2[index]

    args = f, u, *t
    _assert_blocks(kernel.compute_rhs_t(*args), expected_right, integral_dtype)
    _assert_blocks(kernel.compute_rhs_l(*args, *t), expected_left, integral_dtype)
    actual_right, actual_left = kernel.compute_rhs_pair(*args, *t)
    _assert_blocks(actual_right, expected_right, integral_dtype)
    _assert_blocks(actual_left, expected_left, integral_dtype)
    prepared = kernel.prepare_rhs_l(*args)
    _assert_blocks(prepared(*t), expected_left, integral_dtype)
    _assert_blocks(prepared.apply(*t), expected_left, integral_dtype)


@pytest.mark.parametrize("amplitude_dtype,integral_dtype", _PROMOTIONS)
def test_promoted_triples_pairs_match_wide_arithmetic(amplitude_dtype, integral_dtype):
    dtype = np.dtype(integral_dtype)
    pairs = _triples_ladder._Pairs(2, 2, dtype)
    t2 = np.zeros((2,) * 4, dtype=amplitude_dtype)
    t3 = np.zeros((2,) * 6, dtype=amplitude_dtype)
    factor = 1 + 1j if np.issubdtype(amplitude_dtype, np.complexfloating) else 1
    # A unit component and a small component within one occupied pair.
    t3[0, 0, 0, 0, 1, 0] = factor
    t3[0, 0, 0, 1, 0, 0] = factor * 1e-8
    actual = pairs.pack(t2, t3, 0, 2, dtype)
    expected = pairs.pack(t2.astype(dtype), t3.astype(dtype), 0, 2, dtype)
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == dtype
        np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("amplitude_dtype,integral_dtype", _PROMOTIONS)
def test_promoted_ladder_tau_preserves_small_singles_product(
    amplitude_dtype, integral_dtype
):
    dtype = np.dtype(integral_dtype)
    pairs = _triples_ladder._Pairs(1, 1, dtype)
    t1 = np.full((1, 1), 1e-4, dtype=amplitude_dtype)
    t2 = np.ones((1,) * 4, dtype=amplitude_dtype)
    blocks = {
        "bare_vvvv": np.full((1,) * 4, -1, dtype=dtype),
        "bare_ovvv": np.zeros((1,) * 4, dtype=dtype),
        "bare_oovv": np.ones((1,) * 4, dtype=dtype),
    }
    actual = _triples_ladder._operator_rows(blocks, t1, t2, pairs, 0, 1, dtype)
    expected = t1.astype(dtype)[0, 0] ** 2
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, atol=5e-16, rtol=0)


def test_promoted_singles_dressing_preserves_small_doubles_residual():
    f = np.zeros((3, 3), dtype=np.float64)
    u = np.zeros((3,) * 4, dtype=np.float32)
    u[1, 1, 0, 0] = 1
    u[1, 1, 2, 0] = u[1, 1, 0, 2] = 1
    u[0, 1, 0, 0] = u[1, 0, 0, 0] = 0.5
    t1 = np.array([[1], [1e-8]], dtype=np.float32)
    t2 = np.zeros((2, 2, 1, 1), dtype=np.float32)
    t3 = np.zeros((2, 2, 2, 1, 1, 1), dtype=np.float32)
    t = t1, t2, t3
    expected = ccsdt_right.compute_rhs_t(f, u, *t)
    assert abs(expected[-2][0, 0, 0, 0]) > 1e-8
    _assert_blocks(ccsdt.compute_rhs_t(f, u, *t), expected, np.float64)


@pytest.mark.parametrize("kernel,right_ref,left_ref,specs,ranks", _METHODS)
@pytest.mark.parametrize("dtype", (np.float32, np.complex64), ids=("real", "complex"))
def test_single_precision_ladder_and_public_kernels(
    kernel, right_ref, left_ref, specs, ranks, dtype, monkeypatch
):
    rng = np.random.default_rng(73)
    nocc, nvir = 2, 3
    norb = nocc + nvir

    def sample(shape):
        values = rng.standard_normal(shape)
        if np.issubdtype(dtype, np.complexfloating):
            values = values + 1j * rng.standard_normal(shape)
        return (0.1 * values).astype(dtype)

    def amplitudes():
        blocks = []
        for rank in ranks:
            values = 0.1 * _column_symmetric_trial(rng, (nvir,) * rank + (nocc,) * rank)
            if np.issubdtype(dtype, np.floating):
                values = values.real
            blocks.append(values.astype(dtype))
        return tuple(blocks)

    f, u = sample((norb, norb)), _pair_average(sample((norb,) * 4))
    t, lam = amplitudes(), amplitudes()
    calculation_dtype = np.dtype(dtype)
    for _, rows in _triples_ladder.ladder_density(
        *t[-2:], *lam[-2:], calculation_dtype
    ):
        assert rows.dtype == calculation_dtype

    expected_right = right_ref.compute_rhs_t(f, u, *t)
    expected_left = left_ref.compute_rhs_l(f, u, *t, *lam)
    _assert_blocks(
        kernel.compute_rhs_t(f, u, *t), expected_right, dtype, atol=3e-6, rtol=3e-6
    )
    _assert_blocks(
        kernel.compute_rhs_l(f, u, *t, *lam), expected_left, dtype, atol=3e-6, rtol=3e-6
    )
    actual_right, actual_left = kernel.compute_rhs_pair(f, u, *t, *lam)
    _assert_blocks(actual_right, expected_right, dtype, atol=3e-6, rtol=3e-6)
    _assert_blocks(actual_left, expected_left, dtype, atol=3e-6, rtol=3e-6)
    _assert_blocks(
        kernel.prepare_rhs_l(f, u, *t)(*lam), expected_left, dtype, atol=3e-6, rtol=3e-6
    )

    # Check the separate oovv ladder update as well as the internal slab
    # dtype. The public 2-RDM has the proper dtype even when this product
    # is accidentally evaluated in wider precision and cast back.
    original_tensordot = np.tensordot
    pair_dtypes = []

    def track_tensordot(a, b, axes=2):
        if (
            axes == (0, 0)
            and a.shape[1:] == (nocc, nocc)
            and b.shape[1:] == (nvir, nvir)
        ):
            pair_dtypes.append((a.dtype, b.dtype))
        return original_tensordot(a, b, axes=axes)

    monkeypatch.setattr(np, "tensordot", track_tensordot)
    named = {f"t{rank}": block for rank, block in zip(ranks, t, strict=True)}
    named.update({f"l{rank}": block for rank, block in zip(ranks, lam, strict=True)})
    for compute, terms, ndim in (
        (kernel.compute_one_rdm, specs.ONE_RDM, 2),
        (kernel.compute_two_rdm, specs.TWO_RDM, 4),
    ):
        actual = compute(*t, *lam)
        expected = density_from_terms(terms, ndim, normal_ordered=False, **named)
        assert actual.dtype == calculation_dtype
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
    assert pair_dtypes
    assert all(a == b == calculation_dtype for a, b in pair_dtypes)
