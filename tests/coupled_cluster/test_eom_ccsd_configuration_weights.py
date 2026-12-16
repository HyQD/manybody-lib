"""Check packed EOM-CCSD weights against determinant projectors."""

from collections import defaultdict
from itertools import combinations, combinations_with_replacement, product

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital.ccsd import (
    compute_configuration_weights as ground_weights,
)
from manybody_lib.coupled_cluster.spin_orbital import eom_ccsd as spin
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle
from tests.symbolic.test_eom_ccsd_configuration_weight_derivation import (
    _determinant_weights,
    _sample,
    _trial_amplitudes,
)
from tests.symbolic.test_eom_ccsd_determinants import _lift_left, _lift_right


def _pack(weights, nocc, nvir, closed_shell):
    pairs = combinations_with_replacement if closed_shell else combinations
    virtual_pairs = tuple(pairs(range(nvir), 2))
    hole_pairs = tuple(pairs(range(nocc), 2))
    singles = np.array(
        [weights.get(((a,), (i,)), 0) for a, i in np.ndindex(nvir, nocc)]
    ).reshape(nvir, nocc)
    doubles = np.array(
        [weights.get(config, 0) for config in product(virtual_pairs, hole_pairs)]
    ).reshape(len(virtual_pairs), len(hole_pairs))
    return weights[(), ()], singles, doubles


def _check(kernel, args, expected):
    weights = kernel(*args, per_configuration=True)
    for block, target in zip(weights, expected, strict=True):
        assert np.shape(block) == np.shape(target)
        assert np.isrealobj(block)
        np.testing.assert_allclose(block, target, atol=2e-12, rtol=0)
    totals = kernel(*args)
    assert np.isrealobj(totals)
    np.testing.assert_allclose(
        totals, tuple(np.sum(block) for block in expected), atol=2e-12, rtol=0
    )
    return totals


@pytest.mark.parametrize("eom", [spin, hjo], ids=["spin", "hjo"])
@pytest.mark.parametrize("case", ["real", "complex", "ground", "bare", "excited"])
def test_weights_against_full_determinant_projectors(eom, case):
    closed_shell = eom is hjo
    nocc, nvir = (2, 3) if closed_shell else (3, 4)
    rng = np.random.default_rng(516)
    real = case == "real"
    t, left_exc, right_exc = (
        _trial_amplitudes(rng, nocc, nvir, real, closed_shell) for _ in range(3)
    )
    left = (_sample(rng, (), real), *left_exc)
    right = (_sample(rng, (), real), *right_exc)
    if case == "ground":
        left = (1, *left_exc)
        right = (1, *(np.zeros_like(amplitude) for amplitude in right_exc))
    if case == "bare":
        t = tuple(np.zeros_like(amplitude) for amplitude in t)
    if case == "excited":
        left = (0, *left_exc)
    for amplitude in (*t, *left[1:], *right[1:]):
        amplitude.setflags(write=False)

    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    bra = oracle.bra(left)
    ket = oracle.ket(right)
    if case != "bare":
        cluster = oracle.cluster(*t)
        bra = bra @ expm(-cluster)
        ket = expm(cluster) @ ket
    weights = _determinant_weights(oracle, bra, ket, nocc, nvir)
    expected = _pack(weights, nocc, nvir, closed_shell)
    totals = _check(eom.compute_configuration_weights, (*t, *left, *right), expected)
    np.testing.assert_allclose(
        sum(totals), eom.compute_overlap(*left, *right).real, atol=2e-12, rtol=0
    )

    if case == "ground" and not closed_shell:
        np.testing.assert_allclose(
            totals, ground_weights(*t, *left[1:]), atol=2e-12, rtol=0
        )
    if case == "excited":
        reference = oracle.basis[np.argmax(oracle.reference)]
        high_rank = [
            (determinant & ~reference).bit_count() > 2 for determinant in oracle.basis
        ]
        assert np.linalg.norm(ket[high_rank]) > 1e-8
        np.testing.assert_allclose(bra[high_rank], 0, atol=2e-12, rtol=0)
        assert abs(totals[0]) > 1e-8


@pytest.mark.parametrize("eom", [spin, hjo], ids=["spin", "hjo"])
@pytest.mark.parametrize(
    "target_overlap", [0, 1.7 + 0.6j], ids=["zero", "unnormalized"]
)
def test_weight_sum_and_reciprocal_rescaling(eom, target_overlap):
    closed_shell = eom is hjo
    rng = np.random.default_rng(127)
    t, left_exc, right_exc = (
        _trial_amplitudes(rng, 2, 3, real=False, closed_shell=closed_shell)
        for _ in range(3)
    )
    left = (0.7 - 0.2j, *left_exc)
    r0 = (target_overlap - eom.compute_overlap(*left, 0, *right_exc)) / left[0]
    right = (r0, *right_exc)
    overlap = eom.compute_overlap(*left, *right)
    np.testing.assert_allclose(overlap, target_overlap, atol=2e-12, rtol=0)

    weights = eom.compute_configuration_weights
    totals = weights(*t, *left, *right)
    np.testing.assert_allclose(sum(totals), overlap.real, atol=2e-12, rtol=0)
    if target_overlap == 0:
        assert min(totals) < -1e-8
        assert max(totals) > 1e-8

    scale = -0.8 + 1.4j
    scaled_left = tuple(amplitude / scale for amplitude in left)
    scaled_right = tuple(amplitude * scale for amplitude in right)
    scaled = weights(*t, *scaled_left, *scaled_right)
    np.testing.assert_allclose(scaled, totals, atol=2e-12, rtol=0)
    original = weights(*t, *left, *right, per_configuration=True)
    scaled = weights(*t, *scaled_left, *scaled_right, per_configuration=True)
    for block, target in zip(scaled, original, strict=True):
        np.testing.assert_allclose(block, target, atol=2e-12, rtol=0)


def test_hjo_weights_group_spin_determinants_with_all_pair_multiplicities():
    nocc, nvir = 2, 3
    rng = np.random.default_rng(978)
    t, left_exc, right_exc = (
        _trial_amplitudes(rng, nocc, nvir, real=False, closed_shell=True)
        for _ in range(3)
    )
    left = _sample(rng, (), real=False), *left_exc
    right = _sample(rng, (), real=False), *right_exc

    # Use distinct embeddings for the HJO right excitations and left duals.
    spin_t = _lift_right((0, *t))[1:]
    spin_left = _lift_left(left)
    spin_right = _lift_right(right)
    reference, singles, doubles = spin.compute_configuration_weights(
        *spin_t, *spin_left, *spin_right, per_configuration=True
    )

    grouped = defaultdict(float, {((), ()): reference})
    for a, i in np.ndindex(singles.shape):
        grouped[(a // 2,), (i // 2,)] += singles[a, i]
    for av, (a, b) in enumerate(combinations(range(2 * nvir), 2)):
        for io, (i, j) in enumerate(combinations(range(2 * nocc), 2)):
            grouped[(a // 2, b // 2), (i // 2, j // 2)] += doubles[av, io]

    # The spatial doubles include both distinct pairs, repeated virtual or
    # occupied pairs, and two repeated pairs in the same packed array.
    expected = _pack(grouped, nocc, nvir, closed_shell=True)
    _check(hjo.compute_configuration_weights, (*t, *left, *right), expected)


@pytest.mark.parametrize("eom", [spin, hjo], ids=["spin", "hjo"])
def test_exact_two_electron_excited_state_weights_are_probabilities(eom):
    closed_shell = eom is hjo
    spatial = EOMCCSDOracle(1, 2, closed_shell=True)
    h = np.array(
        [
            [-1.0, 0.2 + 0.1j, -0.15j],
            [0.2 - 0.1j, -0.15, 0.27 + 0.05j],
            [0.15j, 0.27 - 0.05j, 0.6],
        ]
    )
    u = np.zeros((3,) * 4)
    p = np.arange(3)
    u[p, p, p, p] = [0.55, 0.3, 0.2]
    hamiltonian = spatial.operator(h, u)

    # Span the two-electron singlets with spin-free excitations of the reference.
    singles, doubles = spatial._kets
    a, b = np.triu_indices(2)
    singlets, _ = np.linalg.qr(
        np.column_stack((spatial.reference, singles[:, 0].T, doubles[a, b, 0, 0].T))
    )
    energies, coefficients = np.linalg.eigh(singlets.conj().T @ hamiltonian @ singlets)
    states = singlets @ coefficients[:, :2]
    np.testing.assert_allclose(
        hamiltonian @ states, states * energies[:2], atol=2e-12, rtol=0
    )

    nocc, nvir = (1, 2) if closed_shell else (2, 4)
    oracle = spatial
    if not closed_shell:
        oracle = EOMCCSDOracle(nocc, nvir, closed_shell=False)
        rows = [oracle.basis.index(determinant) for determinant in spatial.basis]
        embedded = np.zeros((len(oracle.basis), 2), dtype=states.dtype)
        embedded[rows] = states
        states = embedded
    ground, excited = states.T

    # Recover the exact ground-state T by removing the disconnected doubles.
    ground = ground / (oracle.reference @ ground)
    t1 = oracle._bras[0] @ ground
    t1_operator = oracle.cluster(t1, np.zeros(oracle._bras[1].shape[:-1]))
    t2 = oracle._bras[1] @ (ground - 0.5 * t1_operator @ t1_operator @ oracle.reference)
    cluster = oracle.cluster(t1, t2)
    np.testing.assert_allclose(
        expm(cluster) @ oracle.reference, ground, atol=2e-12, rtol=0
    )

    # Represent the physical eigenstate and its adjoint in the EOM coordinates.
    transformed_right = expm(-cluster) @ excited
    transformed_left = excited.conj() @ expm(cluster)
    right = (
        oracle.reference @ transformed_right,
        *(dual @ transformed_right for dual in oracle._bras),
    )
    left = (
        transformed_left @ oracle.reference,
        *(ket @ transformed_left for ket in oracle._kets),
    )
    np.testing.assert_allclose(left[0], 0, atol=2e-12, rtol=0)

    weights = _determinant_weights(oracle, excited.conj(), excited, nocc, nvir)
    expected = _pack(weights, nocc, nvir, closed_shell)
    totals = _check(
        eom.compute_configuration_weights, (t1, t2, *left, *right), expected
    )
    assert min(totals) > 1e-4
    np.testing.assert_allclose(sum(totals), 1, atol=2e-12, rtol=0)
