"""Compare spatial RCCSDT and RCCDT kernels with independent spin-orbital kernels."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccdt, ccsdt
from manybody_lib.coupled_cluster.spin_orbital import ccdt as spin_ccdt
from manybody_lib.coupled_cluster.spin_orbital import ccsdt as spin_ccsdt
from manybody_lib.symbolic.closed_shell.manifolds.matthews import matthews_metric
from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)
from tests.symbolic.closed_shell.test_rccsdt_manifold import (
    _column_symmetric_trial,
    _metric_action,
)


def _spin_triples(spatial):
    """Lift a column-symmetric triples tensor by occupied antisymmetrization."""
    spin = np.zeros(tuple(2 * n for n in spatial.shape), dtype=spatial.dtype)
    for permutation in permutations(range(3)):
        sign = (-1) ** sum(i > j for i, j in combinations(permutation, 2))
        inverse = tuple(permutation.index(i) for i in range(3))
        permuted = spatial.transpose((0, 1, 2) + tuple(3 + i for i in inverse))
        for virtual_spins in product(range(2), repeat=3):
            occupied_spins = tuple(virtual_spins[i] for i in inverse)
            indices = tuple(slice(s, None, 2) for s in virtual_spins + occupied_spins)
            spin[indices] += sign * permuted
    return spin


def _corresponding_spin_trace(array):
    """Sum over the spin shared by the virtual and occupied slots of each pair."""
    rank = array.ndim // 2
    return sum(
        array[tuple(slice(s, None, 2) for s in spins + spins)]
        for spins in product(range(2), repeat=rank)
    )


@pytest.mark.parametrize(
    "spatial,spin,ranks",
    ((ccsdt, spin_ccsdt, (1, 2, 3)), (ccdt, spin_ccdt, (2, 3))),
    ids=("rccsdt", "rccdt"),
)
@pytest.mark.parametrize("nocc,nvir,dtype", ((2, 3, np.float64), (3, 3, np.complex128)))
def test_closed_shell_triples_match_spin_orbitals(spatial, spin, ranks, nocc, nvir, dtype):
    f, u, t1, t2, l1, l2 = _trial(dtype, nocc=nocc, nvir=nvir)
    norb = nocc + nvir
    rng = np.random.default_rng(3526)
    shape = (nvir,) * 3 + (nocc,) * 3
    triples_metric = matthews_metric(3)

    def triples():
        array = _column_symmetric_trial(rng, shape)
        if not np.issubdtype(dtype, np.complexfloating):
            array = array.real
        return 0.1 * _metric_action(array, triples_metric.physical_projector[0])

    t, lam = (t1, t2, triples()), (l1, l2, triples())
    embeddings = (_spin_singles, _spin_doubles, _spin_triples)
    active_t = tuple(t[rank - 1] for rank in ranks)
    active_lam = tuple(lam[rank - 1] for rank in ranks)
    metrics = tuple(matthews_metric(rank).pseudoinverse[0] for rank in ranks)
    lift = tuple(embeddings[rank - 1] for rank in ranks)
    spin_t = tuple(embed(x) for embed, x in zip(lift, active_t, strict=True))
    # Multipliers are independent and carry the inverse spatial metric.
    spin_lam = tuple(
        embed(_metric_action(x, inverse))
        for embed, x, inverse in zip(lift, active_lam, metrics, strict=True)
    )
    args = f, u, *active_t
    spin_args = _spin_fock(f), _spin_interaction(u), *spin_t
    tol = 2e-12

    np.testing.assert_allclose(
        spatial.compute_correlation_energy(*args),
        spin.compute_correlation_energy(*spin_args),
        atol=tol,
        rtol=tol,
    )
    for actual, expected, inverse in zip(
        spatial.compute_rhs_t(*args), spin.compute_rhs_t(*spin_args), metrics, strict=True
    ):
        target = _metric_action(_corresponding_spin_trace(expected), inverse)
        np.testing.assert_allclose(actual, target, atol=tol, rtol=tol)
    for actual, expected in zip(
        spatial.compute_rhs_l(*args, *active_lam),
        spin.compute_rhs_l(*spin_args, *spin_lam),
        strict=True,
    ):
        target = _corresponding_spin_trace(expected)
        np.testing.assert_allclose(actual, target, atol=tol, rtol=tol)

    for normal_ordered in (False, True):
        one = spatial.compute_one_rdm(*active_t, *active_lam, normal_ordered=normal_ordered)
        two = spatial.compute_two_rdm(*active_t, *active_lam, normal_ordered=normal_ordered)
        spin_one = spin.compute_one_rdm(*spin_t, *spin_lam, normal_ordered=normal_ordered)
        spin_two = spin.compute_two_rdm(*spin_t, *spin_lam, normal_ordered=normal_ordered)
        expected_one = np.einsum("pxqx->pq", spin_one.reshape((norb, 2) * 2))
        expected_two = np.einsum("pxqyrxsy->pqrs", spin_two.reshape((norb, 2) * 4))
        np.testing.assert_allclose(one, expected_one, atol=tol, rtol=tol)
        np.testing.assert_allclose(two, expected_two, atol=tol, rtol=tol)
