import numba
import numpy as np
import pytest

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    FCIIntegrals,
    NumbaFCIHamiltonian,
    compute_sigma,
)


@pytest.fixture(scope="module", autouse=True)
def limit_numba_threads():
    original = numba.get_num_threads()
    numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
    try:
        yield
    finally:
        numba.set_num_threads(original)


def _integrals(rng, norb, *, real_orbitals):
    h = rng.normal(size=(norb, norb))
    h = 0.5 * (h + h.T)
    factors = rng.normal(size=(norb + 1, norb, norb))
    factors = 0.5 * (factors + factors.transpose(0, 2, 1))
    if not real_orbitals:
        phases = np.exp(0.5j * np.arange(norb))
        h = np.einsum("p,pq,q->pq", phases.conj(), h, phases)
        factors = np.einsum("p,xpr,r->xpr", phases.conj(), factors, phases)
    return FCIIntegrals(h, np.einsum("xpr,xqs->pqrs", factors, factors))


@pytest.mark.parametrize(
    ("real_orbitals", "exchange_symmetric", "complex_coefficients"),
    [
        (False, False, True),
        (False, True, True),
        (True, False, False),
        (True, True, True),
    ],
)
def test_numba_fci_hamiltonian_matches_reference_and_repeats(
    real_orbitals, exchange_symmetric, complex_coefficients,
):
    rng = np.random.default_rng(703)
    space = DeterminantSpace(5, 2, 2 if exchange_symmetric else 1)
    links = ExcitationLinks(space)
    integrals = _integrals(rng, space.norb, real_orbitals=real_orbitals)
    hamiltonian = NumbaFCIHamiltonian(links, integrals, real_orbitals=real_orbitals)
    coefficients = rng.normal(size=space.shape)
    if complex_coefficients:
        coefficients = coefficients + 1j * rng.normal(size=space.shape)
    if exchange_symmetric:
        coefficients = 0.5 * (coefficients + coefficients.T)
        assert not np.allclose(coefficients, coefficients.conj().T)
    if not real_orbitals:
        assert np.max(np.abs(integrals.h.imag)) > 0.1
        assert np.max(np.abs(integrals.u.imag)) > 0.1
        assert not np.allclose(integrals.u, integrals.u.transpose(2, 1, 0, 3))

    expected = compute_sigma(links, integrals, coefficients, block_size=3)
    for block_size in (3, 11):
        for parallel in (False, True):
            actual = hamiltonian.compute_sigma(
                coefficients, block_size=block_size, exchange_symmetric=exchange_symmetric,
                parallel=parallel,
            )
            assert actual.shape == space.shape
            assert np.iscomplexobj(actual) == complex_coefficients
            np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=5e-13)
            if exchange_symmetric:
                np.testing.assert_allclose(actual, actual.T, atol=2e-13, rtol=2e-13)

    parallel_options = {
        "block_size": 3,
        "exchange_symmetric": exchange_symmetric,
        "parallel": True,
    }
    first = hamiltonian.compute_sigma(coefficients, **parallel_options)
    saved = first.copy()
    other = hamiltonian.compute_sigma(-0.5 * coefficients, **parallel_options)
    repeated = hamiltonian.compute_sigma(coefficients, **parallel_options)
    np.testing.assert_allclose(other, -0.5 * expected, atol=3e-12, rtol=5e-13)
    np.testing.assert_array_equal(first, saved)
    np.testing.assert_allclose(repeated, saved, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize(
    ("norb", "nalpha", "nbeta", "exchange_symmetric"),
    [(0, 0, 0, True), (3, 0, 0, True), (3, 1, 0, False), (3, 0, 1, False)],
)
def test_numba_fci_hamiltonian_handles_vacuum_and_one_electron(
    norb, nalpha, nbeta, exchange_symmetric,
):
    rng = np.random.default_rng(815)
    space = DeterminantSpace(norb, nalpha, nbeta)
    links = ExcitationLinks(space)
    integrals = _integrals(rng, norb, real_orbitals=False)
    coefficients = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    hamiltonian = NumbaFCIHamiltonian(links, integrals)

    expected = compute_sigma(links, integrals, coefficients)
    actual = hamiltonian.compute_sigma(
        coefficients, block_size=2, exchange_symmetric=exchange_symmetric, parallel=True,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)


def test_numba_fci_hamiltonian_checks_symmetry_modes():
    rng = np.random.default_rng(822)
    links = ExcitationLinks(DeterminantSpace(3, 1, 1))
    complex_integrals = _integrals(rng, 3, real_orbitals=False)
    with pytest.raises((TypeError, ValueError)):
        NumbaFCIHamiltonian(links, complex_integrals, real_orbitals=True)

    integrals = _integrals(rng, 3, real_orbitals=True)
    unequal = DeterminantSpace(3, 1, 2)
    hamiltonian = NumbaFCIHamiltonian(ExcitationLinks(unequal), integrals)
    with pytest.raises(ValueError):
        hamiltonian.compute_sigma(np.ones(unequal.shape), exchange_symmetric=True, parallel=True)

    hamiltonian = NumbaFCIHamiltonian(links, integrals)
    hermitian = np.array([[0, 1j, 0], [-1j, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError):
        hamiltonian.compute_sigma(hermitian, exchange_symmetric=True, parallel=True)
