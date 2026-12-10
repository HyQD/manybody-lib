"""Check FCI spectra, vectors, and densities under complex orbital rotations."""

import numpy as np
import pytest

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    FCIIntegrals,
    compute_diagonal,
    compute_one_rdm,
    compute_sigma,
    compute_spin_square,
    compute_two_rdm,
)
from tests.fci.test_rdms import _oracle_density, _oracle_state
from tests.fci.test_sigma_vectors import _integrals, _oracle_matrix


def _string_rotation(rotation, strings):
    """Expand the orbital rotation as determinants of occupied minors."""
    occupations = [
        [p for p in range(strings.norb) if occupation & (1 << p)]
        for occupation in strings
    ]
    return np.array([
        [np.linalg.det(rotation[np.ix_(row, col)]) for col in occupations]
        for row in occupations
    ])


def _rotated_integrals(integrals, rotation):
    h = rotation.conj().T @ integrals.h @ rotation
    u = np.einsum(
        "ap,bq,cr,ds,abcd->pqrs",
        rotation.conj(), rotation.conj(), rotation, rotation, integrals.u,
        optimize=True,
    )
    return FCIIntegrals(h, u)


def _sigma_matrix(links, integrals):
    unit_vectors = np.eye(links.space.size).reshape(-1, *links.space.shape)
    return np.column_stack([
        compute_sigma(links, integrals, vector, block_size=3).ravel()
        for vector in unit_vectors
    ])


@pytest.mark.parametrize(
    ("sector", "complex_integrals"),
    [((4, 2, 1), False), ((4, 2, 2), True)],
    ids=("unequal-spin", "balanced-spin"),
)
def test_complex_orbital_rotation_preserves_fci_spectra_and_physical_rdms(
    sector, complex_integrals,
):
    rng = np.random.default_rng(714)
    space = DeterminantSpace(*sector)
    links = ExcitationLinks(space)
    integrals = _integrals(rng, space.norb, complex_integrals)
    random_matrix = rng.normal(size=integrals.h.shape) + 1j * rng.normal(size=integrals.h.shape)
    rotation, _ = np.linalg.qr(random_matrix)
    transformed = _rotated_integrals(integrals, rotation)
    assert np.max(np.abs(transformed.h.imag)) > 0.1
    assert np.max(np.abs(transformed.u.imag)) > 0.1

    before = _sigma_matrix(links, integrals)
    after = _sigma_matrix(links, transformed)
    alpha = _string_rotation(rotation, space.alpha)
    beta = _string_rotation(rotation, space.beta)
    determinants = np.kron(alpha, beta)
    atol = 5e-13
    np.testing.assert_allclose(
        after, _oracle_matrix(space, transformed), atol=atol, rtol=0, err_msg="dense oracle",
    )
    np.testing.assert_allclose(
        after, determinants.conj().T @ before @ determinants,
        atol=atol, rtol=0, err_msg="Hamiltonian covariance",
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(after), np.linalg.eigvalsh(before),
        atol=atol, rtol=0, err_msg="spectrum covariance",
    )
    np.testing.assert_allclose(
        compute_diagonal(space, transformed).ravel(), np.diag(after),
        atol=atol, rtol=0, err_msg="determinant diagonal",
    )

    coefficients = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    coefficients /= np.linalg.norm(coefficients)
    moved = alpha.conj().T @ coefficients @ beta.conj()
    gamma = compute_one_rdm(links, moved)
    Gamma = compute_two_rdm(links, moved, block_size=3)
    state = _oracle_state(space, moved)
    np.testing.assert_allclose(
        gamma, _oracle_density(space, state, 1), atol=atol, rtol=0, err_msg="1-RDM oracle",
    )
    np.testing.assert_allclose(
        Gamma, _oracle_density(space, state, 2), atol=atol, rtol=0, err_msg="2-RDM oracle",
    )

    # Creation-first RDMs transform with the conjugates on the creation
    # indices when bringing the rotated result back to the original frame.
    gamma_common = rotation.conj() @ gamma @ rotation.T
    Gamma_common = np.einsum(
        "ap,bq,cr,ds,pqrs->abcd",
        rotation.conj(), rotation.conj(), rotation, rotation, Gamma,
        optimize=True,
    )
    np.testing.assert_allclose(
        gamma_common, compute_one_rdm(links, coefficients),
        atol=atol, rtol=0, err_msg="common-frame 1-RDM",
    )
    np.testing.assert_allclose(
        Gamma_common, compute_two_rdm(links, coefficients),
        atol=atol, rtol=0, err_msg="common-frame 2-RDM",
    )
    assert compute_spin_square(links, moved) == pytest.approx(
        compute_spin_square(links, coefficients), abs=atol, rel=0,
    )
