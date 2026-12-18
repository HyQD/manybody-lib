"""Verify fixed-cluster Lambda preparation and joint triples residuals."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccdt, ccsdt
from tests.coupled_cluster.test_closed_shell_cc_residuals import _pair_average
from tests.symbolic.closed_shell.test_rccsdt_manifold import _column_symmetric_trial

_METHODS = (
    pytest.param(ccsdt, (1, 2, 3), id="rccsdt"),
    pytest.param(ccdt, (2, 3), id="rccdt"),
)


def _trial(nocc, nvir, ranks, integral_dtype, right_dtype, left_dtype):
    rng = np.random.default_rng(9215)
    norb = nocc + nvir

    def sample(shape):
        values = rng.standard_normal(shape)
        if np.issubdtype(integral_dtype, np.complexfloating):
            values = values + 1j * rng.standard_normal(shape)
        return (0.1 * values).astype(integral_dtype)

    def amplitudes(dtype):
        blocks = []
        for rank in ranks:
            shape = (nvir,) * rank + (nocc,) * rank
            values = 0.1 * _column_symmetric_trial(rng, shape)
            if np.issubdtype(dtype, np.floating):
                values = values.real
            blocks.append(values.astype(dtype))
        return tuple(blocks)

    f = sample((norb, norb))
    u = _pair_average(sample((norb,) * 4))
    return f, u, amplitudes(right_dtype), amplitudes(left_dtype), amplitudes(left_dtype)


def _assert_blocks(actual, expected):
    for block, reference in zip(actual, expected, strict=True):
        assert block.shape == reference.shape
        assert block.dtype == reference.dtype
        tolerance = 3e-6 if reference.real.dtype == np.float32 else 2e-11
        np.testing.assert_allclose(block, reference, atol=tolerance, rtol=tolerance)


def _assert_prepared_action(prepared, lam, expected, source):
    _assert_blocks(prepared(*lam), expected)
    homogeneous = tuple(
        block - offset for block, offset in zip(expected, source, strict=True)
    )
    _assert_blocks(prepared.apply(*lam), homogeneous)


@pytest.mark.parametrize("kernel,ranks", _METHODS)
@pytest.mark.parametrize(
    "cache_kwargs",
    ({}, {"max_cache_bytes": 0}),
    ids=("default-cache", "no-extra-cache"),
)
def test_prepared_lambda_reuses_fixed_state(kernel, ranks, cache_kwargs):
    f, u, t, first, second = _trial(
        2, 3, ranks, np.complex128, np.complex128, np.complex128
    )
    args = (f, u, *t)
    prepared = kernel.prepare_rhs_l(*args, **cache_kwargs)
    zero = tuple(np.zeros_like(block) for block in first)
    source = kernel.compute_rhs_l(*args, *zero)
    _assert_blocks(prepared.source, source)
    _assert_blocks(prepared(*zero), source)
    _assert_blocks(prepared.apply(*zero), zero)

    returned_source = prepared.source
    for block in returned_source:
        block.fill(42)
    _assert_blocks(prepared.source, source)

    right = kernel.compute_rhs_t(*args)
    for lam in (first, second, first):
        expected = kernel.compute_rhs_l(*args, *lam)
        _assert_prepared_action(prepared, lam, expected, source)
        actual_right, actual_left = kernel.compute_rhs_pair(*args, *lam)
        _assert_blocks(actual_right, right)
        _assert_blocks(actual_left, expected)


@pytest.mark.parametrize("kernel,ranks", _METHODS)
@pytest.mark.parametrize(
    "integral_dtype,right_dtype,left_dtype",
    (
        pytest.param(np.float64, np.float64, np.complex128, id="real-orbitals"),
        pytest.param(np.complex128, np.float32, np.complex128, id="same-output-dtype"),
    ),
)
def test_prepared_and_joint_residuals_match_dtype_promotion(
    kernel, ranks, integral_dtype, right_dtype, left_dtype
):
    f, u, t, promoted_left, _ = _trial(
        2, 3, ranks, integral_dtype, right_dtype, left_dtype
    )
    args = (f, u, *t)
    prepared = kernel.prepare_rhs_l(*args)
    right = kernel.compute_rhs_t(*args)
    native_left = tuple(block.real.astype(right_dtype) for block in promoted_left)
    for lam in (native_left, promoted_left, native_left):
        expected = kernel.compute_rhs_l(*args, *lam)
        zero = tuple(np.zeros_like(block) for block in lam)
        source = kernel.compute_rhs_l(*args, *zero)
        _assert_prepared_action(prepared, lam, expected, source)
        actual_right, actual_left = kernel.compute_rhs_pair(*args, *lam)
        _assert_blocks(actual_right, right)
        _assert_blocks(actual_left, expected)


@pytest.mark.parametrize("kernel,ranks", _METHODS)
@pytest.mark.parametrize("nocc,nvir", ((0, 3), (3, 0)))
def test_prepared_and_joint_residuals_with_empty_space(kernel, ranks, nocc, nvir):
    f, u, t, lam, _ = _trial(nocc, nvir, ranks, np.float64, np.float64, np.complex128)
    args = (f, u, *t)
    prepared = kernel.prepare_rhs_l(*args)
    right = kernel.compute_rhs_t(*args)
    left = kernel.compute_rhs_l(*args, *lam)
    zero = tuple(np.zeros_like(block) for block in t)
    _assert_blocks(prepared.source, kernel.compute_rhs_l(*args, *zero))
    _assert_blocks(prepared(*lam), left)
    _assert_blocks(prepared.apply(*lam), left)
    actual_right, actual_left = kernel.compute_rhs_pair(*args, *lam)
    _assert_blocks(actual_right, right)
    _assert_blocks(actual_left, left)


@pytest.mark.parametrize("kernel,ranks", _METHODS)
def test_prepared_lambda_limits_retained_exchange_triples(kernel, ranks):
    f, u, t, lam, _ = _trial(2, 3, ranks, np.complex128, np.complex128, np.complex128)
    expected = kernel.compute_rhs_l(f, u, *t, *lam)
    limit = t[-1].nbytes
    for budget in (0, limit - 1, limit):
        prepared = kernel.prepare_rhs_l(f, u, *t, max_cache_bytes=budget)
        cached = prepared._exchange_triples
        assert (cached is not None) == (budget == limit)
        assert cached is None or cached.nbytes == limit
        assert all(
            block.ndim < 6 or block is cached or block is t[-1]
            for block in prepared._operands.values()
        )
        _assert_blocks(prepared(*lam), expected)
    with pytest.raises(ValueError, match="non-negative"):
        kernel.prepare_rhs_l(f, u, *t, max_cache_bytes=-1)
