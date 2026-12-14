"""Bilinear identities and algebraic limits for unshifted EOM-CCSD."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital import eom_ccsd as spin
from tests.coupled_cluster.test_eom_ccsd_determinants import (
    _check,
    _check_blocks,
    _pairs,
    _sample,
)

from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle


@pytest.fixture(params=[spin, hjo], ids=["spin-orbital", "hjo"])
def kernel(request):
    return request.param


@pytest.fixture(scope="module", params=[spin, hjo], ids=["spin-orbital", "hjo"])
def nonstationary(request):
    kernel = request.param
    rng = np.random.default_rng(39101)
    nocc, nvir = 3, 4
    n = nocc + nvir
    closed_shell = kernel is hjo
    nelec = (2 if closed_shell else 1) * nocc

    def amplitudes():
        t1 = _sample(rng, (nvir, nocc))
        t2 = _pairs(_sample(rng, (nvir, nvir, nocc, nocc)), closed_shell)
        return t1, t2

    # Both occupied-virtual orientations are independent. This also makes
    # a Hermitian-conjugate transpose fail in the bilinear checks.
    h = _sample(rng, (n, n))
    interaction = _pairs(_sample(rng, (n,) * 4), closed_shell)
    b = _sample(rng, (n, n))
    t = amplitudes()
    left, right = ((_sample(rng, ()), *amplitudes()) for _ in range(2))
    h_action = kernel.prepare_hamiltonian(h, interaction, *t)
    b_action = kernel.prepare_one_body(b, *t)

    # In this fixture the reference projects onto both excited ranks.
    _, *residuals = h_action.sigma_r(1, *(np.zeros_like(x) for x in t))
    assert all(np.linalg.norm(block) > 1e-3 for block in residuals)
    return kernel, nelec, h, interaction, b, t, left, right, h_action, b_action


def test_field_superposition_and_scalar_shift(nonstationary):
    kernel, nelec, h, interaction, b, t, left, right, h_action, b_action = nonstationary
    coefficient = -0.31 + 0.17j
    shift = 0.37 - 0.29j
    # In the fixed-N sector, summing diagonal number operators gives N.
    constant_field = np.eye(h.shape[0]) * (shift / nelec)
    constant_action = kernel.prepare_one_body(constant_field, *t)
    shifted_h = kernel.prepare_hamiltonian(h + constant_field, interaction, *t)
    for side, vector in (("r", right), ("l", left)):
        h_sigma = getattr(h_action, f"sigma_{side}")(*vector)
        b_sigma = getattr(b_action, f"sigma_{side}")(*vector)
        field_sum = getattr(kernel, f"compute_sigma_{side}")(
            h + coefficient * b, interaction, *t, *vector
        )
        expected = tuple(
            x + coefficient * y for x, y in zip(h_sigma, b_sigma, strict=True)
        )
        _check_blocks(field_sum, expected)

        scalar_action = tuple(shift * x for x in vector)
        _check_blocks(getattr(constant_action, f"sigma_{side}")(*vector), scalar_action)
        expected = tuple(x + y for x, y in zip(h_sigma, scalar_action, strict=True))
        _check_blocks(getattr(shifted_h, f"sigma_{side}")(*vector), expected)


@pytest.mark.parametrize(
    "zero_overlap", [False, True], ids=["complex-overlap", "zero-overlap"]
)
def test_bilinear_actions_and_density_identities(nonstationary, zero_overlap):
    kernel, nelec, h, interaction, b, t, left, right, h_action, b_action = nonstationary
    weight = 0.5 if kernel is hjo else 0.25

    def pair(l, r):
        return l[0] * r[0] + np.sum(l[1] * r[1]) + weight * np.sum(l[2] * r[2])

    assert abs(pair(left, right).imag) > 1e-3
    if zero_overlap:
        right = (-pair(left, (0, *right[1:])) / left[0], *right[1:])
        _check(pair(left, right), 0j)
    overlap = pair(left, right)
    _check(kernel.compute_overlap(*left, *right), overlap)

    gamma = kernel.compute_one_rdm(*t, *left, *right)
    two_rdm = kernel.compute_two_rdm(*t, *left, *right)
    _check(np.trace(gamma), nelec * overlap)
    _check(np.einsum("pqrq->pr", two_rdm), (nelec - 1) * gamma)

    # Densities store creation axes first, matching the integral arrays.
    field_energy = np.einsum("pq,pq->", b, gamma)
    h_energy = np.einsum("pq,pq->", h, gamma) + weight * np.einsum(
        "pqrs,pqrs->", interaction, two_rdm
    )
    for action, expected in ((b_action, field_energy), (h_action, h_energy)):
        right_energy = pair(left, action.sigma_r(*right))
        left_energy = pair(action.sigma_l(*left), right)
        _check(right_energy, left_energy)
        _check(right_energy, expected)


def test_stationary_correlated_pair(kernel):
    closed_shell = kernel is hjo
    if closed_shell:
        levels = np.array([-0.73, 0.81])
        nocc, multiplicity = 1, 2
        pair = np.ones((1, 1, 1, 1))
    else:
        levels = np.array([-0.83, -0.63, 0.72, 0.90])
        nocc, multiplicity = 2, 1
        pair = np.zeros((2, 2, 2, 2))
        pair[0, 1, 0, 1] = 1
        pair = _pairs(pair, closed_shell)
    e_ref = multiplicity * levels[:nocc].sum()
    e_pair = multiplicity * levels[nocc:].sum()
    e_singles = e_ref + levels[nocc:, None] - levels[None, :nocc]

    # H couples only the reference and the paired double. On this subspace
    # T = t |D><0|, so exp(T) = I + T and Omega_D = g + (E_D-E_0)t - gt^2.
    # Choose a nonzero t and solve this equation for the real coupling g.
    t = -0.21
    g = -(e_pair - e_ref) * t / (1 - t**2)
    h = np.diag(levels)
    interaction = np.zeros((len(levels),) * 4)
    interaction[nocc:, nocc:, :nocc, :nocc] = g * pair
    interaction[:nocc, :nocc, nocc:, nocc:] = g * pair.transpose(2, 3, 0, 1)
    t1 = np.zeros(e_singles.shape)
    t2 = t * pair

    energy = e_ref + g * t
    # Subtracting energy from this diagonal gives d(Omega_D)/dt at fixed H.
    sigma_pair = e_pair - g * t
    reference = (1, t1, np.zeros_like(t2))
    _check_blocks(
        kernel.compute_sigma_r(h, interaction, t1, t2, *reference),
        (energy, *reference[1:]),
    )

    rng = np.random.default_rng(334)
    l0, r0, l_double, r_double = (_sample(rng, ()) for _ in range(4))
    l1, r1 = (_sample(rng, t1.shape) for _ in range(2))
    _check_blocks(
        kernel.compute_sigma_r(h, interaction, t1, t2, r0, r1, r_double * pair),
        (energy * r0 + g * r_double, e_singles * r1, sigma_pair * r_double * pair),
    )
    # The repeated HJO pair string produces 2|D>, and its 1/2 vector weight
    # gives the same right ket as in spin orbitals. The left projection
    # acts on the unweighted string, giving 2g l0 for the HJO double.
    _check_blocks(
        kernel.compute_sigma_l(h, interaction, t1, t2, l0, l1, l_double * pair),
        (
            energy * l0,
            e_singles * l1,
            (multiplicity * g * l0 + sigma_pair * l_double) * pair,
        ),
    )

    # Solve the triangular left ground-state equation in the same coordinates.
    lambda2 = (multiplicity * g / (energy - sigma_pair)) * pair
    left_ground = (1.0, t1, lambda2)
    _check_blocks(
        kernel.compute_sigma_l(h, interaction, t1, t2, *left_ground),
        tuple(energy * x for x in left_ground),
    )


def test_diagonal_hamiltonian_with_driving_field(kernel):
    closed_shell = kernel is hjo
    levels = np.array([-0.9, -0.6, 0.2, 0.53, 1.2])
    nocc, nvir = 2, 3
    h0 = np.diag(levels)
    interaction = np.zeros((len(levels),) * 4)
    e_ref = (2 if closed_shell else 1) * levels[:nocc].sum()
    gaps = levels[nocc:, None] - levels[None, :nocc]
    e_singles = e_ref + gaps
    e_doubles = e_ref + gaps[:, None, :, None] + gaps[None, :, None, :]

    rng = np.random.default_rng(523)
    singles_shape = (nvir, nocc)
    doubles_shape = (nvir, nvir, nocc, nocc)
    t1 = np.zeros(singles_shape, dtype=complex)
    t2 = np.zeros(doubles_shape, dtype=complex)
    b_vo = _sample(rng, singles_shape)
    field = np.zeros_like(h0, dtype=complex)
    field[nocc:, :nocc] = b_vo
    r0, r1 = _sample(rng, ()), _sample(rng, singles_shape)

    # The pure excitation field commutes with R1, so the entire doubles
    # source is the projection of R1 Omega1. HJO includes coincident pairs.
    product = np.einsum("ai,bj->abij", b_vo, r1)
    if closed_shell:
        doubles_source = product + product.transpose(1, 0, 3, 2)
    else:
        doubles_source = _pairs(product, closed_shell)
    trials = (
        ((r0, t1, t2), (0j, r0 * b_vo, t2), (e_ref * r0, r0 * b_vo, t2)),
        ((0j, r1, t2), (0j, t1, doubles_source), (0j, e_singles * r1, doubles_source)),
    )
    for right, expected_field, expected_hamiltonian in trials:
        _check_blocks(
            kernel.compute_one_body_sigma_r(field, t1, t2, *right),
            expected_field,
        )
        _check_blocks(
            kernel.compute_sigma_r(h0 + field, interaction, t1, t2, *right),
            expected_hamiltonian,
        )

    l0, l1 = _sample(rng, ()), _sample(rng, singles_shape)
    l2 = _pairs(_sample(rng, doubles_shape), closed_shell)
    left = (l0, l1, l2)
    scalar_source = np.einsum("ai,ai->", l1, b_vo)
    singles_source = np.einsum("abij,bj->ai", l2, b_vo)
    _check_blocks(
        kernel.compute_one_body_sigma_l(field, t1, t2, *left),
        (scalar_source, singles_source, t2),
    )
    _check_blocks(
        kernel.compute_sigma_l(h0 + field, interaction, t1, t2, *left),
        (e_ref * l0 + scalar_source, e_singles * l1 + singles_source, e_doubles * l2),
    )


def test_zero_cluster_matches_reference_plus_cisd_projection(kernel):
    closed_shell = kernel is hjo
    nocc, nvir = (2, 3) if closed_shell else (3, 3)
    n = nocc + nvir
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    rng = np.random.default_rng(417)
    h = _sample(rng, (n, n))
    interaction = _pairs(_sample(rng, (n,) * 4), closed_shell)
    singles_shape = (nvir, nocc)
    doubles_shape = (nvir, nvir, nocc, nocc)
    t1, t2 = np.zeros(singles_shape), np.zeros(doubles_shape)

    def trial():
        return (
            _sample(rng, ()),
            _sample(rng, singles_shape),
            _pairs(_sample(rng, doubles_shape), closed_shell),
        )

    left, right = trial(), trial()
    # Project the bare determinant Hamiltonian directly onto the CISD
    # coordinates and their duals with no similarity transform.
    operator = oracle.operator(h, interaction)
    _check_blocks(
        kernel.compute_sigma_r(h, interaction, t1, t2, *right),
        oracle.sigma_r(operator, right),
    )
    _check_blocks(
        kernel.compute_sigma_l(h, interaction, t1, t2, *left),
        oracle.sigma_l(operator, left),
    )
