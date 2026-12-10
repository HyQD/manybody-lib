"""Regression checks for the factorized restricted triples residuals."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import _lambda_density, ccdt, ccsdt
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_l_ref as ccdt_left_ref
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_t_ref as ccdt_right_ref
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_l_ref as ccsdt_left_ref
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_t_ref as ccsdt_right_ref
from tests.coupled_cluster.test_closed_shell_cc_residuals import _pair_average
from tests.symbolic.closed_shell.test_rccsdt_manifold import _column_symmetric_trial


@pytest.mark.parametrize(
    "kernel,right_reference,left_reference,ranks",
    (
        pytest.param(ccsdt, ccsdt_right_ref, ccsdt_left_ref, (1, 2, 3), id="rccsdt"),
        pytest.param(ccdt, ccdt_right_ref, ccdt_left_ref, (2, 3), id="rccdt"),
    ),
)
@pytest.mark.parametrize(
    "integral_dtype",
    (np.complex128, np.float64),
    ids=("complex-integrals", "real-integrals"),
)
def test_factorized_residuals_match_expanded_after_updates(
    kernel, right_reference, left_reference, ranks, integral_dtype, monkeypatch
):
    rng = np.random.default_rng(2318)
    nocc, nvir = 3, 5
    norb = nocc + nvir

    def sample_integrals():
        def sample(shape):
            values = rng.standard_normal(shape)
            if integral_dtype is np.complex128:
                values = values + 1j * rng.standard_normal(shape)
            return 0.1 * values

        # Impose electron exchange alone, leaving distinguishable input and
        # output pair orientations on the left ladder.
        return sample((norb, norb)), _pair_average(sample((norb,) * 4))

    def sample_amplitudes():
        return tuple(
            0.1 * _column_symmetric_trial(rng, (nvir,) * rank + (nocc,) * rank)
            for rank in ranks
        )

    def compare(f, u, t, lam):
        for actual, expected in (
            (kernel.compute_rhs_t(f, u, *t), right_reference.compute_rhs_t(f, u, *t)),
            (
                kernel.compute_rhs_l(f, u, *t, *lam),
                left_reference.compute_rhs_l(f, u, *t, *lam),
            ),
        ):
            assert len(actual) == len(ranks)
            for value, reference, amplitude in zip(actual, expected, t, strict=True):
                assert value.shape == amplitude.shape
                assert value.dtype == np.dtype(np.complex128)
                np.testing.assert_allclose(value, reference, atol=2e-12, rtol=2e-12)

    f, u = sample_integrals()
    t, lam = sample_amplitudes(), sample_amplitudes()
    compare(f, u, t, lam)

    # Reuse the array identities after changing each type of input separately.
    for amplitude, new_value in zip(
        (*t, *lam), (*sample_amplitudes(), *sample_amplitudes()), strict=True
    ):
        amplitude[...] = new_value
    compare(f, u, t, lam)

    f[...], u[...] = sample_integrals()
    # Force two-wide slabs so five virtual orbitals leave a partial tile.
    monkeypatch.setattr(
        _lambda_density,
        "_DENSITY_WORKSPACE_BYTES",
        2 * nvir**3 * np.dtype(np.complex128).itemsize,
    )
    compare(f, u, t, lam)
