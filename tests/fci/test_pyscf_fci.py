"""Compare the string FCI kernels with PySCF on real atomic integrals."""

from functools import lru_cache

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

pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, scf

pytestmark = pytest.mark.integration


@lru_cache
def _atomic_integrals(element, norb):
    molecule = gto.M(atom=f"{element} 0 0 0", basis="cc-pvdz", unit="Bohr", verbose=0)
    rhf = scf.RHF(molecule).run(conv_tol=1e-12)
    assert rhf.converged
    # He uses the whole basis. For Be retain the two occupied orbitals
    # and the three lowest virtual orbitals from the same closed-shell RHF.
    orbitals = rhf.mo_coeff[:, :norb]
    h = orbitals.T @ rhf.get_hcore() @ orbitals
    eri = ao2mo.restore(1, ao2mo.kernel(molecule, orbitals), norb)
    return h, eri


def _pyscf_addresses(strings):
    masks = fci.cistring.make_strings(range(strings.norb), strings.nelec)
    return [strings.address(mask) for mask in masks]


def _dense_hamiltonian(links, integrals):
    shape = links.space.shape
    return np.column_stack([
        compute_sigma(links, integrals, ket.reshape(shape)).ravel()
        for ket in np.eye(links.space.size)
    ])


@pytest.mark.parametrize(
    ("element", "norb", "nelec", "ground_spin_square"),
    [("He", 5, (1, 1), 0.0), ("Be", 5, (2, 2), 0.0), ("Be", 5, (3, 1), 2.0)],
    ids=("He-singlet", "Be-Ms0", "Be-Ms1"),
)
def test_fci_matches_pyscf_atom(element, norb, nelec, ground_spin_square):
    h, eri = _atomic_integrals(element, norb)
    integrals = FCIIntegrals(h, eri.transpose(0, 2, 1, 3))
    space = DeterminantSpace(norb, *nelec)
    links = ExcitationLinks(space)
    addresses = np.ix_(_pyscf_addresses(space.alpha), _pyscf_addresses(space.beta))

    reference = fci.direct_spin1.FCI()
    reference.conv_tol = 1e-13
    energies, vectors = reference.kernel(h, eri, norb, nelec, nroots=4)
    assert np.all(reference.converged)

    matrix = _dense_hamiltonian(links, integrals)
    np.testing.assert_allclose(matrix, matrix.T, atol=2e-13, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix)[:len(energies)], energies, atol=2e-11, rtol=0)
    np.testing.assert_allclose(
        compute_diagonal(space, integrals)[addresses].ravel(),
        reference.make_hdiag(h, eri, norb, nelec),
        atol=2e-12,
        rtol=0,
    )
    assert reference.spin_square(vectors[0], norb, nelec)[0] == pytest.approx(
        ground_spin_square, abs=2e-12,
    )

    for energy, vector in zip(energies, vectors, strict=True):
        coefficients = np.empty(space.shape)
        coefficients[addresses] = vector
        # A shared eigenvector avoids an arbitrary choice within a
        # degenerate eigenspace. Check it against the native action too.
        residual = compute_sigma(links, integrals, coefficients) - energy * coefficients
        assert np.linalg.norm(residual) < 2e-10

        dm1, dm2 = reference.make_rdm12(vector, norb, nelec)
        gamma = compute_one_rdm(links, coefficients)
        Gamma = compute_two_rdm(links, coefficients)
        np.testing.assert_allclose(gamma, dm1.T, atol=2e-12, rtol=0)
        np.testing.assert_allclose(Gamma, dm2.transpose(0, 2, 1, 3), atol=2e-12, rtol=0)
        spin_square, _ = reference.spin_square(vector, norb, nelec)
        assert compute_spin_square(links, coefficients) == pytest.approx(spin_square, abs=2e-12)

        reconstructed = np.einsum("pq,pq->", h, gamma) + 0.5 * np.einsum(
            "pqrs,pqrs->", integrals.u, Gamma,
        )
        assert reconstructed == pytest.approx(energy, abs=2e-11, rel=0)
