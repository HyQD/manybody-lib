import numpy as np
import pytest

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    FCIIntegrals,
    RealOrbitalHamiltonian,
    compute_diagonal,
    compute_sigma,
)


def _real_integrals(rng, norb):
    h = rng.normal(size=(norb, norb))
    h = 0.5 * (h + h.T)
    factors = rng.normal(size=(norb + 1, norb, norb))
    factors = 0.5 * (factors + factors.transpose(0, 2, 1))
    u = np.einsum("xpr,xqs->pqrs", factors, factors)
    return FCIIntegrals(h[::-1, ::-1], u[::-1, ::-1, ::-1, ::-1])


@pytest.mark.parametrize(
    ("nalpha", "nbeta", "exchange_symmetric", "complex_coefficients"),
    [
        (2, 1, False, False),
        (1, 2, False, True),
        (2, 2, False, True),
        (2, 2, True, False),
        (2, 2, True, True),
    ],
)
def test_real_orbital_sigma_matches_ordered_pair_action(
    nalpha, nbeta, exchange_symmetric, complex_coefficients,
):
    rng = np.random.default_rng(721)
    space = DeterminantSpace(4, nalpha, nbeta)
    links = ExcitationLinks(space)
    integrals = _real_integrals(rng, space.norb)
    operator = RealOrbitalHamiltonian(links, integrals)
    values = rng.normal(size=space.shape)
    if complex_coefficients:
        values = values + 1j * rng.normal(size=space.shape)
    if exchange_symmetric:
        values = 0.5 * (values + values.T)
        if complex_coefficients:
            assert not np.allclose(values, values.conj().T)
    backing = np.empty(tuple(2 * count for count in space.shape), dtype=values.dtype)
    coefficients = backing[::2, ::2]
    coefficients[:] = values
    coefficients.setflags(write=False)

    expected = compute_sigma(links, integrals, coefficients, block_size=3)
    for block_size in (1, 3, 5, 11):
        actual = operator.compute_sigma(
            coefficients, exchange_symmetric=exchange_symmetric, block_size=block_size,
        )
        assert actual.shape == space.shape
        assert np.iscomplexobj(actual) == complex_coefficients
        if exchange_symmetric:
            np.testing.assert_allclose(actual, actual.T, atol=2e-12, rtol=5e-13)
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=5e-13)

    new_action = operator.compute_sigma(-0.5 * coefficients, exchange_symmetric=exchange_symmetric)
    np.testing.assert_allclose(new_action, -0.5 * expected, atol=2e-12, rtol=5e-13)


@pytest.mark.parametrize(
    ("norb", "nalpha", "nbeta", "exchange_symmetric"),
    [(0, 0, 0, True), (3, 0, 0, True), (3, 1, 0, False), (3, 0, 1, False), (3, 3, 3, True)],
)
def test_real_orbital_sigma_in_vacuum_one_electron_and_full_spaces(
    norb, nalpha, nbeta, exchange_symmetric,
):
    rng = np.random.default_rng(921)
    space = DeterminantSpace(norb, nalpha, nbeta)
    integrals = _real_integrals(rng, norb)
    values = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)

    if nalpha + nbeta == 1:
        expected = integrals.h @ values if nalpha else values @ integrals.h.T
    else:
        expected = compute_diagonal(space, integrals) * values
    result = RealOrbitalHamiltonian(ExcitationLinks(space), integrals).compute_sigma(
        values, exchange_symmetric=exchange_symmetric, block_size=2,
    )
    np.testing.assert_allclose(result, expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("complex_integral", ["h", "u"])
def test_real_orbital_hamiltonian_rejects_complex_integrals(complex_integral):
    norb = 3
    integrals = _real_integrals(np.random.default_rng(762), norb)
    h, u = integrals.h, integrals.u
    phases = np.exp(1j * np.arange(norb) / 2)
    if complex_integral == "h":
        h = np.einsum("p,pq,q->pq", phases.conj(), h, phases)
        assert np.max(np.abs(h.imag)) > 1e-3
    else:
        u = np.einsum("p,q,pqrs,r,s->pqrs", phases.conj(), phases.conj(), u, phases, phases)
        assert np.max(np.abs(u.imag)) > 1e-3
    complex_integrals = FCIIntegrals(h, u)

    links = ExcitationLinks(DeterminantSpace(norb, 1, 1))
    with pytest.raises((TypeError, ValueError)):
        RealOrbitalHamiltonian(links, complex_integrals)


def test_real_orbital_hamiltonian_requires_within_pair_integral_symmetry():
    u = np.zeros((2,) * 4)
    u[0, 0, 1, 1] = u[1, 1, 0, 0] = 1.0
    integrals = FCIIntegrals(np.zeros((2, 2)), u)
    assert not np.array_equal(u, u.transpose(2, 1, 0, 3))

    links = ExcitationLinks(DeterminantSpace(2, 1, 1))
    with pytest.raises(ValueError):
        RealOrbitalHamiltonian(links, integrals)


@pytest.mark.parametrize(
    ("space", "coefficients"),
    [
        (DeterminantSpace(4, 1, 3), np.ones((4, 4))),
        (DeterminantSpace(2, 1, 1), np.array([[0, 1j], [-1j, 0]])),
    ],
)
def test_real_orbital_exchange_symmetry_requires_balanced_sector_and_symmetric_matrix(
    space, coefficients,
):
    integrals = _real_integrals(np.random.default_rng(64), space.norb)
    action = RealOrbitalHamiltonian(ExcitationLinks(space), integrals)
    with pytest.raises(ValueError):
        action.compute_sigma(coefficients, exchange_symmetric=True)
