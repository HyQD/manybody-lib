"""Milestone 1. Independent, unshifted EOM-CCSD conventions and determinant actions."""

import numpy as np
import pytest

from manybody_lib.configuration_interaction.closed_shell import cisd as spatial_cisd
from manybody_lib.configuration_interaction.spin_orbital import cisd as spin_cisd
from manybody_lib.coupled_cluster.closed_shell import ccsd as spatial_ccsd
from manybody_lib.coupled_cluster.spin_orbital import ccsd as spin_ccsd
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle


def _sample(rng, shape):
    return 0.13 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _symmetrize(x, closed_shell):
    if closed_shell:
        return (x + x.transpose(1, 0, 3, 2)) / 2
    x = x - x.swapaxes(0, 1)
    return x - x.swapaxes(2, 3)


def _amplitudes(rng, nocc, nvir, closed_shell):
    singles = _sample(rng, (nvir, nocc))
    doubles = _symmetrize(_sample(rng, (nvir, nvir, nocc, nocc)), closed_shell)
    return singles, doubles


def _vector(rng, nocc, nvir, closed_shell):
    return _sample(rng, ()), *_amplitudes(rng, nocc, nvir, closed_shell)


def _lift_right(right):
    scalar, singles, doubles = right
    return scalar, _spin_singles(singles), _spin_doubles(doubles)


def _lift_left(left):
    scalar, singles, doubles = left
    raw = doubles / 3 + doubles.swapaxes(2, 3) / 6
    return scalar, _spin_singles(singles / 2), _spin_doubles(raw)


def _pair(left, right, closed_shell):
    weight = 0.5 if closed_shell else 0.25
    return (
        left[0] * right[0]
        + np.sum(left[1] * right[1])
        + weight * np.sum(left[2] * right[2])
    )


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)


def _check_blocks(actual, expected):
    for block, target in zip(actual, expected, strict=True):
        assert np.shape(block) == np.shape(target)
        _close(block, target)


@pytest.fixture(scope="module")
def singlet_spaces():
    # Both spaces include triples and quadruples. The 36 spin-conserving
    # determinants have the same bit strings in the 70-determinant space.
    spatial = EOMCCSDOracle(2, 2, closed_shell=True)
    spin = EOMCCSDOracle(4, 4, closed_shell=False)
    rows = [spin.basis.index(det) for det in spatial.basis]
    assert len(rows) == 36 and len(spin.basis) == 70
    return spatial, spin, rows


@pytest.mark.parametrize("one_body", [False, True], ids=["hamiltonian", "field"])
def test_full_singlet_actions_match_spin_orbitals(singlet_spaces, one_body):
    spatial, spin, rows = singlet_spaces
    rng = np.random.default_rng(341)
    # No Hermiticity assumption. Test both orientations of every coupling.
    h = _sample(rng, (4, 4))
    u = None if one_body else _symmetrize(_sample(rng, (4,) * 4), True)
    t1, t2 = _amplitudes(rng, 2, 2, True)
    left, right = (_vector(rng, 2, 2, True) for _ in range(2))
    spin_l, spin_r = _lift_left(left), _lift_right(right)
    _close(spin.ket(spin_r)[rows], spatial.ket(right))
    _close(spin.bra(spin_l)[rows], spatial.bra(left))
    _close(_pair(spin_l, spin_r, False), _pair(left, right, True))

    op = spatial.operator(h, u)
    spin_op = spin.operator(_spin_fock(h), None if one_body else _spin_interaction(u))
    transformed = spatial.transform(op, t1, t2)
    spin_transformed = spin.transform(spin_op, _spin_singles(t1), _spin_doubles(t2))
    _close(spin_transformed[np.ix_(rows, rows)], transformed)

    # Compare every signed spin component, including those that must vanish.
    _check_blocks(
        spin.sigma_r(spin_transformed, spin_r),
        _lift_right(spatial.sigma_r(transformed, right)),
    )
    _check_blocks(
        spin.sigma_l(spin_transformed, spin_l),
        _lift_left(spatial.sigma_l(transformed, left)),
    )


@pytest.mark.parametrize("closed_shell", [False, True], ids=["spin-orbital", "hjo"])
def test_unshifted_actions_and_reference_components(closed_shell):
    # Independently sample the spin-orbital space, including spin-changing
    # matrix elements outside the image of the singlet embedding.
    nocc, nvir = (2, 2) if closed_shell else (3, 4)
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    rng = np.random.default_rng(531)
    norb = nocc + nvir
    h = _sample(rng, (norb, norb))
    u = _symmetrize(_sample(rng, (norb,) * 4), closed_shell)
    t1, t2 = _amplitudes(rng, nocc, nvir, closed_shell)
    left, right = (_vector(rng, nocc, nvir, closed_shell) for _ in range(2))
    ham = oracle.operator(h, u)
    hbar = oracle.transform(ham, t1, t2)
    _close(oracle.bra(left) @ oracle.ket(right), _pair(left, right, closed_shell))
    _check_blocks(oracle.sigma_r(np.eye(len(ham)), right), right)
    _check_blocks(oracle.sigma_l(np.eye(len(ham)), left), left)
    exact = oracle.bra(left) @ hbar @ oracle.ket(right)
    _close(_pair(left, oracle.sigma_r(hbar, right), closed_shell), exact)
    _close(_pair(oracle.sigma_l(hbar, left), right, closed_shell), exact)

    # A spatially constant one-body field is a scalar in a fixed-N sector.
    # Include its reference expectation exactly once, with the same complex
    # coefficient on both sides, even at nonstationary T.
    shift = 0.37 - 0.29j
    nelec = 2 * nocc if closed_shell else nocc
    shifted = oracle.operator(h + np.eye(norb) * (shift / nelec), u)
    shifted_bar = oracle.transform(shifted, t1, t2)
    for action, vector in ((oracle.sigma_r, right), (oracle.sigma_l, left)):
        expected = tuple(
            block + shift * x
            for block, x in zip(action(hbar, vector), vector, strict=True)
        )
        _check_blocks(action(shifted_bar, vector), expected)

    # Check both scalar-only inputs against independent ground-state CCSD
    # expressions at nonstationary T. Keep the entire reference energy.
    o, v = slice(nocc), slice(nocc, None)
    direct = np.einsum("piqi->pq", u[:, o, :, o])
    if closed_shell:
        cc, ci = spatial_ccsd, spatial_cisd
        f = h + 2 * direct - np.einsum("piiq->pq", u[:, o, o, :])
        e_ref = np.trace((h + f)[o, o])
    else:
        cc, ci = spin_ccsd, spin_cisd
        f = h + direct
        e_ref = np.trace((h + f)[o, o]) / 2
    reference = (1, np.zeros_like(t1), np.zeros_like(t2))
    energy = e_ref + cc.compute_correlation_energy(f, u, t1, t2)
    residuals = cc.compute_rhs_t(f, u, t1, t2)
    assert all(np.linalg.norm(block) > 1e-3 for block in residuals)
    _check_blocks(oracle.sigma_r(hbar, reference), (energy, *residuals))
    source = cc.compute_rhs_l(f, u, t1, t2, *reference[1:])
    _check_blocks(oracle.sigma_l(hbar, reference), (energy, *source))
    _check_blocks(oracle.sigma_r(ham, right), ci.compute_sigma(e_ref, f, u, *right, o, v))


def test_coincident_pair_couples_zero_overlap_states_in_a_one_body_field():
    oracle = EOMCCSDOracle(1, 1, closed_shell=True)
    r, l = 0.3 + 0.4j, -0.8 + 0.5j
    z1, z2 = np.zeros((1, 1)), np.zeros((1,) * 4)
    right = (0, np.full_like(z1, r, dtype=complex), z2)
    left = (0, z1, np.full_like(z2, l, dtype=complex))
    # B = E^a_i. Projecting the product B R1 gives twice the repeated
    # doubles coefficient. The ordered-pair weight cancels that factor.
    b = np.array([[0, 0], [1, 0]])
    field = oracle.operator(b)
    _close(oracle.bra(left) @ oracle.ket(right), 0)
    _check_blocks(oracle.sigma_r(field, right), (0, z1, z2 + 2 * r))
    _check_blocks(oracle.sigma_l(field, left), (0, z1 + l, z2))
    _close(oracle.bra(left) @ field @ oracle.ket(right), l * r)

    spin = EOMCCSDOracle(2, 2, closed_shell=False)
    spin_l, spin_r = _lift_left(left), _lift_right(right)
    spin_field = spin.operator(_spin_fock(b))
    _close(spin.bra(spin_l) @ spin.ket(spin_r), 0)
    _check_blocks(spin.sigma_r(spin_field, spin_r), _lift_right((0, z1, z2 + 2 * r)))
    _check_blocks(spin.sigma_l(spin_field, spin_l), _lift_left((0, z1 + l, z2)))


def test_distinct_hjo_pairs_resolve_direct_and_exchanged_occupations(singlet_spaces):
    spatial, spin, _ = singlet_spaces
    singles = np.zeros((2, 2))
    direct = np.zeros((2,) * 4)
    direct[0, 1, 0, 1] = direct[1, 0, 1, 0] = 1
    left = (0, singles, direct)
    for doubles, expected in ((direct, 1), (direct.swapaxes(2, 3), 0)):
        right = (0, singles, doubles)
        _close(spatial.bra(left) @ spatial.ket(right), expected)
        _close(spin.bra(_lift_left(left)) @ spin.ket(_lift_right(right)), expected)


def test_transform_includes_intermediate_triple_before_sd_projection(singlet_spaces):
    spatial, spin, _ = singlet_spaces
    # R excites a pair i=1 -> a=3. T excites i=0 -> a=2, and the field
    # de-excites this third electron. Projecting before exp(T) is complete
    # would discard the only path contributing to this matrix element.
    t = 0.27 - 0.11j
    t1, t2 = np.zeros((2, 2), complex), np.zeros((2,) * 4)
    t1[0, 0] = t
    b = np.zeros((4, 4))
    b[0, 2] = 1
    doubles = np.zeros_like(t2)
    doubles[1, 1, 1, 1] = 1
    pair = (0, np.zeros_like(t1), doubles)
    transformed = spatial.transform(spatial.operator(b), t1, t2)
    _close(spatial.sigma_r(transformed, pair)[2][1, 1, 1, 1], 2 * t)
    _close(spatial.sigma_l(transformed, pair)[2][1, 1, 1, 1], 2 * t)
    spin_field = spin.transform(
        spin.operator(_spin_fock(b)), _spin_singles(t1), _spin_doubles(t2)
    )
    _close(spin.bra(_lift_left(pair)) @ spin_field @ spin.ket(_lift_right(pair)), t)
