from itertools import product

import numpy as np
import pytest

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    compute_one_rdm,
    compute_sigma,
    compute_spin_square,
    compute_two_rdm,
)
from tests.fci.test_sigma_vectors import _integrals, _oracle_basis
from tests.symbolic.closed_shell import determinant_oracle as oracle


def _oracle_state(space, coefficients):
    return {
        mask: phase * complex(value)
        for (mask, phase), value in zip(_oracle_basis(space), coefficients.flat, strict=True)
        if value != 0
    }


def _oracle_density(space, state, rank):
    positions = (range(space.norb),) * (2 * rank)
    density = np.empty((space.norb,) * (2 * rank), dtype=complex)
    action = oracle.apply_E if rank == 1 else oracle.apply_e
    for indices in product(*positions):
        density[indices] = oracle.bra_ket(state, action(state, *indices))
    return density


def _oracle_spin_square(space, state):
    norm_squared = oracle.bra_ket(state, state).real
    spin_projection = (space.nalpha - space.nbeta) / 2
    ladder_norms = []
    for spin in (0, 1):
        spin_changed = oracle.add_states(
            *(
                oracle.apply_fermion_sequence(
                    state,
                    (
                        ("create", oracle.spin_orbital(p, spin)),
                        ("annihilate", oracle.spin_orbital(p, 1 - spin)),
                    ),
                )
                for p in range(space.norb)
            )
        )
        ladder_norms.append(oracle.bra_ket(spin_changed, spin_changed).real)
    return spin_projection**2 + 0.5 * sum(ladder_norms) / norm_squared


@pytest.mark.parametrize(
    ("sector", "complex_coefficients"),
    [
        ((4, 2, 1), True),
        ((4, 1, 2), True),
        ((3, 2, 2), False),
        ((3, 2, 0), True),
        ((3, 0, 1), True),
        ((2, 2, 2), True),
        ((3, 0, 0), True),
        ((0, 0, 0), False),
    ],
)
def test_norm_weighted_densities_match_explicit_spin_oracle(sector, complex_coefficients):
    rng = np.random.default_rng(1207)
    space = DeterminantSpace(*sector)
    links = ExcitationLinks(space)
    norb, nalpha, nbeta = sector
    electron_count = nalpha + nbeta
    backing = np.zeros(
        tuple(2 * count for count in space.shape),
        dtype=complex if complex_coefficients else float,
    )
    coefficients = backing[::2, ::2]
    coefficients[:] = 2.4 * rng.normal(size=space.shape)
    if complex_coefficients:
        coefficients[:] += 1.2j * rng.normal(size=space.shape)
    norm_squared = np.vdot(coefficients, coefficients).real
    assert not np.isclose(norm_squared, 1)
    original = coefficients.copy()
    state = _oracle_state(space, coefficients)
    expected_gamma = _oracle_density(space, state, 1)
    expected_Gamma = _oracle_density(space, state, 2)
    atol = 3e-13

    gamma = compute_one_rdm(links, coefficients)
    assert gamma.shape == (norb, norb)
    assert np.iscomplexobj(gamma) == complex_coefficients
    if complex_coefficients and (nalpha, nbeta) in ((2, 1), (1, 2)):
        assert np.max(np.abs(expected_gamma.imag)) > 0.1
        assert np.max(np.abs(expected_Gamma.imag)) > 0.1
    np.testing.assert_allclose(gamma, expected_gamma, atol=atol, rtol=0.0)
    np.testing.assert_allclose(gamma, gamma.conj().T, atol=atol, rtol=0.0)
    np.testing.assert_allclose(gamma.trace(), electron_count * norm_squared, atol=atol, rtol=0.0)

    # Include a final short block and a block size above the pair dimension.
    for block_size in (1, 3, 8, norb**2 + 1):
        Gamma = compute_two_rdm(links, coefficients, block_size=block_size)
        assert Gamma.shape == (norb,) * 4
        assert np.iscomplexobj(Gamma) == complex_coefficients
        np.testing.assert_allclose(Gamma, expected_Gamma, atol=atol, rtol=0.0)
        np.testing.assert_allclose(Gamma, Gamma.transpose(2, 3, 0, 1).conj(), atol=atol, rtol=0.0)
        np.testing.assert_allclose(Gamma, Gamma.transpose(1, 0, 3, 2), atol=atol, rtol=0.0)
        np.testing.assert_allclose(
            np.einsum("pqrq->pr", Gamma), (electron_count - 1) * gamma, atol=atol, rtol=0.0,
        )
        np.testing.assert_allclose(
            np.einsum("pqpq->", Gamma),
            electron_count * (electron_count - 1) * norm_squared,
            atol=atol,
            rtol=0.0,
        )
    np.testing.assert_array_equal(coefficients, original)


def test_complex_integral_contraction_reproduces_the_sigma_expectation():
    rng = np.random.default_rng(982)
    space = DeterminantSpace(4, 2, 1)
    links = ExcitationLinks(space)
    integrals = _integrals(rng, space.norb, complex_values=True)
    coefficients = 0.6 * (rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
    gamma = compute_one_rdm(links, coefficients)
    Gamma = compute_two_rdm(links, coefficients, block_size=3)
    rdm_expectation = (
        np.einsum("pq,pq->", integrals.h, gamma)
        + 0.5 * np.einsum("pqrs,pqrs->", integrals.u, Gamma)
    )
    expected = np.vdot(coefficients, compute_sigma(links, integrals, coefficients, block_size=3))
    np.testing.assert_allclose(rdm_expectation, expected, atol=3e-13, rtol=0.0)


@pytest.mark.parametrize(
    "sector", [(4, 2, 1), (4, 1, 2), (3, 2, 2), (3, 2, 0), (3, 0, 2), (0, 0, 0)],
)
def test_spin_square_matches_explicit_spin_ladder_norms(sector):
    rng = np.random.default_rng(689)
    space = DeterminantSpace(*sector)
    coefficients = rng.normal(size=space.shape) + 2j * rng.normal(size=space.shape)
    state = _oracle_state(space, coefficients)
    actual = compute_spin_square(ExcitationLinks(space), coefficients)
    assert np.isrealobj(actual)
    assert actual == pytest.approx(_oracle_spin_square(space, state), abs=2e-13)


@pytest.mark.parametrize(
    ("triplet_amplitude", "singlet_amplitude", "expected"),
    [(0.0, 1.0, 0.0), (1.0, 0.0, 2.0), (2.0j, 1.0, 1.6)],
)
def test_spin_square_distinguishes_states_in_a_single_ms_sector(
    triplet_amplitude, singlet_amplitude, expected,
):
    links = ExcitationLinks(DeterminantSpace(2, 1, 1))
    coefficients = np.array(
        [[0, singlet_amplitude + triplet_amplitude],
         [singlet_amplitude - triplet_amplitude, 0]],
        dtype=complex,
    )
    for scale in (1.0, 3.5 - 8.1j):
        assert compute_spin_square(links, scale * coefficients) == pytest.approx(
            expected, abs=2e-13,
        )


@pytest.mark.parametrize(
    "scale", [np.finfo(float).smallest_subnormal, np.finfo(float).max / 2],
    ids=["subnormal", "near-overflow"],
)
def test_normalized_spin_square_is_stable_for_extreme_complex_coefficients(scale):
    links = ExcitationLinks(DeterminantSpace(2, 1, 1))
    coefficients = np.array(
        [[0, complex(scale, 2 * scale)], [complex(scale, -2 * scale), 0]],
    )
    assert compute_spin_square(links, coefficients) == pytest.approx(1.6, abs=2e-13)


def test_zero_state_has_zero_densities_and_undefined_spin_square():
    space = DeterminantSpace(3, 1, 2)
    links = ExcitationLinks(space)
    coefficients = np.zeros(space.shape)
    np.testing.assert_array_equal(compute_one_rdm(links, coefficients), np.zeros((3, 3)))
    np.testing.assert_array_equal(compute_two_rdm(links, coefficients), np.zeros((3,) * 4))
    with pytest.raises(ValueError):
        compute_spin_square(links, coefficients)


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
def test_two_rdm_requires_positive_integer_block_size(block_size):
    space = DeterminantSpace(2, 1, 1)
    links = ExcitationLinks(space)
    with pytest.raises((TypeError, ValueError)):
        compute_two_rdm(links, np.ones(space.shape), block_size=block_size)


@pytest.mark.parametrize("compute", [compute_one_rdm, compute_two_rdm, compute_spin_square])
def test_fci_properties_require_the_spin_axes_and_finite_coefficients(compute):
    links = ExcitationLinks(DeterminantSpace(3, 1, 2))
    with pytest.raises(ValueError):
        compute(links, np.ones(links.space.size))
    with pytest.raises(ValueError):
        compute(links, np.full(links.space.shape, np.nan))
