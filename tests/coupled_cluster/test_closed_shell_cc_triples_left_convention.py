"""Compare commutator and energy-shifted closed-shell left projections."""

from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.closed_shell import ccdt, ccsdt
from manybody_lib.symbolic.closed_shell import matthews_metric
from tests.symbolic.closed_shell.test_rccsdt_equations import trial
from tests.symbolic.closed_shell.test_rccsdt_manifold import _metric_action


def left_projection_shift(ranks, multipliers, right, rank):
    """Return S - L, with right containing every relevant rank, including omitted ones."""

    result = np.zeros_like(right[rank - 1], dtype=np.result_type(*multipliers, *right))
    for lam, total_rank in zip(multipliers, ranks, strict=True):
        missing_rank = total_rank - rank
        if missing_rank <= 0:
            continue
        if total_rank == 3:
            lam = _metric_action(lam, matthews_metric(3).physical_projector[0])
        contracted_axes = (
            *range(rank, total_rank),
            *range(total_rank + rank, 2 * total_rank),
        )
        result += np.tensordot(
            lam, right[missing_rank - 1], axes=(contracted_axes, range(2 * missing_rank))
        ) / factorial(missing_rank)
    return result


def _determinant_shifted_left(reference, hamiltonian, excitations, t, lam, ranks):
    cluster = np.zeros_like(hamiltonian)
    bra = reference.astype(hamiltonian.dtype)
    for rank, active_t, active_lam in zip(ranks, t, lam, strict=True):
        matrix = excitations[rank - 1]
        dual = _metric_action(active_lam, matthews_metric(rank).pseudoinverse[0])
        cluster += np.tensordot(active_t, matrix, axes=2 * rank) / factorial(rank)
        bra += np.tensordot(dual, matrix @ reference, axes=2 * rank) / factorial(rank)

    hbar = expm(-cluster) @ hamiltonian @ expm(cluster)
    energy = reference @ hbar @ reference
    action = bra @ (hbar - energy * np.eye(reference.size))
    return tuple((excitations[rank - 1] @ reference) @ action for rank in ranks)


@pytest.mark.parametrize(
    "kernel,ranks", ((ccsdt, (1, 2, 3)), (ccdt, (2, 3))), ids=("rccsdt", "rccdt")
)
def test_energy_shifted_left_projection_differs_off_shell(trial, kernel, ranks):
    reference, hamiltonian, excitations, f, u, t, lam = trial
    active_t = tuple(t[rank - 1] for rank in ranks)
    active_lam = tuple(lam[rank - 1] for rank in ranks)
    left = kernel.compute_rhs_l(f, u, *active_t, *active_lam)
    if kernel is ccdt:
        # The unretained rank-one right projection still enters S_2 - L_2.
        omitted_single = ccsdt.compute_rhs_t(f, u, np.zeros_like(t[0]), *active_t)[0]
        right = (omitted_single, *kernel.compute_rhs_t(f, u, *active_t))
        assert np.linalg.norm(omitted_single) > 1e-3
    else:
        right = kernel.compute_rhs_t(f, u, *active_t)
    shifted = _determinant_shifted_left(
        reference, hamiltonian, excitations, active_t, active_lam, ranks
    )
    for rank, actual, expected in zip(ranks, shifted, left, strict=True):
        correction = left_projection_shift(ranks, active_lam, right, rank)
        if rank < 3:
            assert np.linalg.norm(correction) > 1e-3
        np.testing.assert_allclose(
            actual, expected + correction, atol=2e-12, rtol=0
        )
