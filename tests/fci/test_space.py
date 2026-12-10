from math import comb

import numpy as np
import pytest

from manybody_lib.fci import DeterminantSpace, FCIIntegrals, OccupationStrings


def test_string_masks_are_ordered_by_integer_value():
    strings = OccupationStrings(4, 2)
    masks = (3, 5, 6, 9, 10, 12)

    assert strings.nstrings == len(masks)
    assert tuple(strings) == masks
    assert tuple(strings.address(mask) for mask in masks) == tuple(range(len(masks)))


@pytest.mark.parametrize(
    ("norb", "nelec", "expected_mask"),
    [(0, 0, 0), (4, 0, 0), (4, 4, 15)],
)
def test_vacuum_and_fully_occupied_strings(norb, nelec, expected_mask):
    strings = OccupationStrings(norb, nelec)

    assert strings.nstrings == 1
    assert tuple(strings) == (expected_mask,)
    assert strings.address(expected_mask) == 0


def test_string_addresses_support_more_than_64_orbitals():
    strings = OccupationStrings(67, 2)
    masks = tuple(strings)

    assert len(masks) == strings.nstrings == comb(67, 2)
    assert masks[-1] == (1 << 66) | (1 << 65)
    assert tuple(strings.address(mask) for mask in masks) == tuple(range(len(masks)))


@pytest.mark.parametrize(("norb", "nelec"), [(-1, 0), (2, -1), (2, 3), (2.5, 1), (True, 1)])
def test_invalid_particle_sectors_are_rejected(norb, nelec):
    with pytest.raises((TypeError, ValueError)):
        OccupationStrings(norb, nelec)


@pytest.mark.parametrize("mask", [-1, 0b010, 0b10001, 3.0, True])
def test_address_requires_a_mask_from_its_sector(mask):
    with pytest.raises((TypeError, ValueError)):
        OccupationStrings(4, 2).address(mask)


def test_unequal_spin_sectors_determine_axes_including_an_empty_spin_string():
    space = DeterminantSpace(4, 2, 1)
    assert space.shape == (6, 4)
    assert space.size == 24
    assert tuple(space.alpha) == (3, 5, 6, 9, 10, 12)
    assert tuple(space.beta) == (1, 2, 4, 8)

    spin_polarized = DeterminantSpace(4, 2, 0)
    assert spin_polarized.shape == (6, 1)
    assert tuple(spin_polarized.beta) == (0,)
    assert DeterminantSpace(0, 0, 0).shape == (1, 1)
    with pytest.raises((TypeError, ValueError)):
        DeterminantSpace(4, 1, 5)


def test_coefficient_validation_preserves_complex_data_and_rejects_invalid_arrays():
    space = DeterminantSpace(3, 1, 0)
    coefficients = np.array([[1.0j], [2.0], [3.0 - 4.0j]], dtype=np.complex64)
    validated = space.validate_coefficients(coefficients)
    np.testing.assert_array_equal(validated, coefficients)
    assert validated.dtype == coefficients.dtype

    for invalid in (
        coefficients.ravel(),
        coefficients.T,
        np.full(space.shape, "coefficient"),
        np.full(space.shape, complex(1.0, np.inf)),
    ):
        with pytest.raises((TypeError, ValueError)):
            space.validate_coefficients(invalid)


def _complex_integrals():
    h = np.array([[0.5, 0.2 - 0.6j], [0.2 + 0.6j, 1.0]], dtype=np.complex64)
    factor = np.array([[1.1, 0.3 + 0.4j], [0.3 - 0.4j, 0.8]], dtype=np.complex64)
    u = np.einsum("pr,qs->pqrs", factor, factor)
    return h, u


def test_integrals_accept_complex_physicists_order():
    h, u = _complex_integrals()
    assert not np.allclose(u, u.transpose(2, 3, 0, 1))
    assert not np.allclose(u, u.transpose(2, 1, 0, 3))
    integrals = FCIIntegrals(h, u)

    assert integrals.norb == 2
    assert integrals.h.dtype == h.dtype
    assert integrals.u.dtype == u.dtype
    np.testing.assert_array_equal(integrals.h, h)
    np.testing.assert_array_equal(integrals.u, u)
    for view, original in ((integrals.h, h), (integrals.u, u)):
        assert np.shares_memory(view, original)
        assert not view.flags.writeable
        assert original.flags.writeable
    assert FCIIntegrals(np.zeros((0, 0)), np.zeros((0,) * 4)).norb == 0


def test_single_precision_orbital_rotation_passes_symmetry_validation():
    rng = np.random.default_rng(4)
    real_matrix = rng.normal(size=(4, 4)).astype(np.float32)
    h = real_matrix + real_matrix.T
    u = np.einsum("pr,qs->pqrs", h, h)
    trial = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rotation, _ = np.linalg.qr(trial)
    rotation = rotation.astype(np.complex64)
    rotated_h = rotation.conj().T @ h @ rotation
    rotated_u = np.einsum(
        "ap,bq,abcd,cr,ds->pqrs",
        rotation.conj(), rotation.conj(), u, rotation, rotation, optimize=True,
    )
    integrals = FCIIntegrals(rotated_h, rotated_u)

    assert integrals.h.dtype == integrals.u.dtype == np.dtype(np.complex64)
    np.testing.assert_array_equal(integrals.h, rotated_h)
    np.testing.assert_array_equal(integrals.u, rotated_u)


def test_integral_validation_checks_both_two_body_symmetries():
    h, u = _complex_integrals()
    bad_exchange = u.copy()
    bad_exchange[0, 1, 1, 1] += 1.0
    bad_exchange[1, 1, 0, 1] += 1.0
    bad_bra_ket = u.copy()
    bad_bra_ket[0, 1, 0, 1] += 1.0j
    bad_bra_ket[1, 0, 1, 0] += 1.0j

    for invalid in (bad_exchange, bad_bra_ket, np.full_like(u, np.nan)):
        with pytest.raises(ValueError):
            FCIIntegrals(h, invalid)

    h[0, 1] += 1.0
    with pytest.raises(ValueError):
        FCIIntegrals(h, u)


@pytest.mark.parametrize("validate", [True, False])
def test_integral_shapes_and_numeric_types_checked_even_without_symmetry_checks(validate):
    h, u = _complex_integrals()
    for bad_h, bad_u in (
        (h.ravel(), u),
        (h, u[..., :1]),
        (h, u.astype(object)),
        (np.full(h.shape, "integral"), u),
    ):
        with pytest.raises((TypeError, ValueError)):
            FCIIntegrals(bad_h, bad_u, validate=validate)


def test_trusted_integrals_can_skip_value_checks():
    h, u = _complex_integrals()
    h[0, 1] += 1.0
    u[0, 1, 0, 1] = np.nan
    integrals = FCIIntegrals(h, u, validate=False)

    np.testing.assert_array_equal(integrals.h, h)
    np.testing.assert_array_equal(integrals.u, u)
