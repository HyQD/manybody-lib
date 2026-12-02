"""Check the real biorthogonal determinant weights of spin-orbital CC."""

from itertools import combinations, permutations, product
from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs, ccsd, ccsdt
from tests.coupled_cluster.test_ccsdt import (
    _determinant_space,
    _sample_amplitudes,
    _signed_permutations,
)


@pytest.fixture(scope="module")
def trial():
    nocc, nvir = 4, 5
    rng = np.random.default_rng(1453)
    t, lam = (
        tuple(_sample_amplitudes(rng, nvir, nocc, rank) for rank in (1, 2, 3))
        for _ in range(2)
    )
    return nocc, nvir, t, lam


def _determinant_weights(nocc, nvir, t, lam, ranks):
    reference, operator = _determinant_space(nocc, nvir)
    cluster = np.zeros((reference.size,) * 2, dtype=complex)
    left = reference.astype(complex)
    for rank in ranks:
        for a, i in product(
            combinations(range(nvir), rank), combinations(range(nocc), rank)
        ):
            excitation = operator(tuple(nocc + index for index in a), i)
            cluster += t[rank - 1][a + i] * excitation
            left += lam[rank - 1][a + i] * (excitation @ reference)

    right = expm(cluster) @ reference
    left = left @ expm(-cluster)
    real_weights = (left * right).real
    determinants = tuple(combinations(range(nocc + nvir), nocc))
    excitation_ranks = np.array(
        [sum(index >= nocc for index in determinant) for determinant in determinants]
    )
    highest_rank = max(ranks)
    assert np.max(np.abs(right[excitation_ranks > highest_rank])) > 1e-8
    np.testing.assert_allclose(left[excitation_ranks > highest_rank], 0, atol=1e-14)
    totals = tuple(
        np.sum(real_weights[excitation_ranks == rank])
        for rank in range(highest_rank + 1)
    )
    by_determinant = tuple(
        np.zeros((nvir,) * rank + (nocc,) * rank) for rank in range(1, highest_rank + 1)
    )
    occupied = set(range(nocc))
    for determinant, rank, value in zip(
        determinants, excitation_ranks, real_weights, strict=True
    ):
        if 0 < rank <= highest_rank:
            a = tuple(index - nocc for index in determinant if index >= nocc)
            i = tuple(sorted(occupied.difference(determinant)))
            for virtual, holes in product(permutations(a), permutations(i)):
                by_determinant[rank - 1][virtual + holes] = value
    return totals, (real_weights[0], *by_determinant)


@pytest.mark.parametrize(
    "method,ranks",
    [(ccs, (1,)), (ccd, (2,)), (ccsd, (1, 2)), (ccsdt, (1, 2, 3))],
    ids=("ccs", "ccd", "ccsd", "ccsdt"),
)
def test_weights_against_determinants(trial, method, ranks):
    nocc, nvir, t, lam = trial
    expected_totals, expected_weights = _determinant_weights(nocc, nvir, t, lam, ranks)
    args = tuple(amplitudes[rank - 1] for amplitudes in (t, lam) for rank in ranks)
    totals = method.compute_configuration_weights(*args)
    weights = method.compute_configuration_weights(*args, per_determinant=True)

    assert isinstance(totals, tuple)
    assert isinstance(weights, tuple)
    assert len(totals) == len(weights) == max(ranks) + 1
    assert not np.iscomplexobj(totals)
    np.testing.assert_allclose(totals, expected_totals, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum(totals), 1, atol=1e-12)
    for rank, (weight, expected) in enumerate(
        zip(weights, expected_weights, strict=True)
    ):
        assert not np.iscomplexobj(weight)
        assert np.shape(weight) == np.shape(expected)
        np.testing.assert_allclose(weight, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.sum(weight) / factorial(rank) ** 2, totals[rank], atol=1e-12
        )


def test_ccsdt_disconnected_triples_complex_single_precision():
    # Only T1 and Lambda3 are nonzero, so the sole triple overlap is
    # Re[(2+i) det(T1)] = -15.
    t1 = np.diag(np.array([1 + 2j, 2 - 1j, -1 + 1j], dtype=np.complex64))
    t2 = np.zeros((3,) * 4, dtype=t1.dtype)
    t3 = np.zeros((3,) * 6, dtype=t1.dtype)
    l3 = np.zeros_like(t3)
    for (a, sa), (i, si) in product(_signed_permutations(3), repeat=2):
        l3[a + i] = sa * si * (2 + 1j)

    args = t1, t2, t3, np.zeros_like(t1), t2, l3
    totals = ccsdt.compute_configuration_weights(*args)
    weights = ccsdt.compute_configuration_weights(*args, per_determinant=True)
    assert np.asarray(totals).dtype == np.float32
    for value in weights:
        assert np.asarray(value).dtype == np.float32
    np.testing.assert_allclose(totals, (16, -45, 45, -15), atol=1e-6)
    np.testing.assert_allclose(weights[3][0, 1, 2, 0, 1, 2], -15, atol=1e-6)


@pytest.mark.parametrize("nocc,nvir", [(0, 3), (3, 0)])
def test_ccsdt_reference_weights_for_empty_space(nocc, nvir):
    t = tuple(
        np.zeros((nvir,) * rank + (nocc,) * rank, dtype=np.complex64)
        for rank in (1, 2, 3)
    )
    np.testing.assert_array_equal(
        ccsdt.compute_configuration_weights(*t, *t), (1, 0, 0, 0)
    )
    weights = ccsdt.compute_configuration_weights(*t, *t, per_determinant=True)
    assert weights[0] == 1
    for weight, amplitude in zip(weights[1:], t, strict=True):
        assert weight.shape == amplitude.shape
        assert weight.dtype == np.float32
        assert weight.size == 0
