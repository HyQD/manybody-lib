from itertools import product

import numpy as np
import pytest

from manybody_lib.fci import (
    DeterminantSpace,
    ExcitationLinks,
    FCIIntegrals,
    compute_diagonal,
    compute_sigma,
    compute_sigma_symmetric,
)
from tests.symbolic.closed_shell import determinant_oracle as oracle


@pytest.mark.parametrize("sector", [(4, 2, 1), (3, 0, 3), (0, 0, 0)])
def test_excitation_links_match_ordered_fermion_actions(sector):
    space = DeterminantSpace(*sector)
    links = ExcitationLinks(space)
    for spin_links, strings in ((links.alpha, space.alpha), (links.beta, space.beta)):
        address = {mask: index for index, mask in enumerate(strings)}
        for p, q in product(range(space.norb), repeat=2):
            source, target, signs = spin_links.for_pair(p, q)
            for array in (source, target, signs):
                assert array.ndim == 1
                assert not array.flags.writeable
            expected = {}
            for mask, index in address.items():
                sequence = (("create", p), ("annihilate", q))
                action = oracle.apply_fermion_sequence({mask: 1.0}, sequence)
                if action:
                    (result, phase), = action.items()
                    expected[index] = address[result], phase
            actual = {
                src: (dst, sign)
                for src, dst, sign in zip(source, target, signs, strict=True)
            }
            assert len(actual) == len(source)
            assert actual == expected


def _oracle_basis(space):
    """Use explicit creation operators to convert the alpha-first convention."""
    basis = []
    for alpha, beta in product(space.alpha, space.beta):
        creation = tuple(
            ("create", oracle.spin_orbital(p, spin))
            for spin, mask in enumerate((alpha, beta))
            for p in range(space.norb)
            if mask & (1 << p)
        )
        (mask, phase), = oracle.apply_fermion_sequence({0: 1.0}, creation).items()
        basis.append((mask, phase))
    return basis


def _oracle_matrix(space, integrals):
    """Build the tiny dense Hamiltonian with explicit spin-orbital actions."""
    basis = _oracle_basis(space)
    indices = range(space.norb)
    matrix = np.zeros((space.size, space.size), dtype=complex)
    for column, (mask, phase) in enumerate(basis):
        ket = {mask: phase}
        result = {}
        for p, q in product(indices, repeat=2):
            for target, value in oracle.apply_E(ket, p, q).items():
                result[target] = result.get(target, 0.0) + integrals.h[p, q] * value
        for p, q, r, s in product(indices, repeat=4):
            for target, value in oracle.apply_e(ket, p, q, r, s).items():
                result[target] = result.get(target, 0.0) + 0.5 * integrals.u[p, q, r, s] * value
        for row, (target, target_phase) in enumerate(basis):
            matrix[row, column] = np.conj(target_phase) * result.get(target, 0.0)
    return matrix


def _integrals(rng, norb, complex_values):
    h = rng.normal(size=(norb, norb))
    u = rng.normal(size=(norb,) * 4)
    if complex_values:
        h = h + 1j * rng.normal(size=h.shape)
        u = u + 1j * rng.normal(size=u.shape)
    h = 0.5 * (h + h.conj().T)
    u = 0.5 * (u + u.transpose(1, 0, 3, 2))
    u = 0.5 * (u + u.transpose(2, 3, 0, 1).conj())
    return FCIIntegrals(h[::-1, ::-1], u[::-1, ::-1, ::-1, ::-1])


@pytest.mark.parametrize(
    ("sector", "complex_integrals", "complex_coefficients"),
    [
        ((4, 2, 1), False, False),
        ((4, 2, 1), False, True),
        ((4, 2, 1), True, False),
        ((4, 1, 2), True, True),
        ((3, 2, 0), True, True),
        ((3, 0, 1), True, True),
        ((3, 3, 3), True, True),
        ((3, 0, 0), True, True),
        ((0, 0, 0), False, False),
    ],
)
def test_sigma_and_diagonal_match_explicit_spin_hamiltonian(
    sector, complex_integrals, complex_coefficients,
):
    rng = np.random.default_rng(472)
    space = DeterminantSpace(*sector)
    integrals = _integrals(rng, space.norb, complex_integrals)
    dtype = complex if complex_coefficients else float
    backing = np.zeros(tuple(2 * count for count in space.shape), dtype=dtype)
    coefficients = backing[::2, ::2]
    coefficients[:] = rng.normal(size=space.shape)
    if complex_coefficients:
        coefficients[:] += 1j * rng.normal(size=space.shape)
    original = coefficients.copy()
    matrix = _oracle_matrix(space, integrals)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-13, rtol=0.0)
    if complex_integrals and space.nalpha and space.nbeta and space.size > 1:
        assert np.max(np.abs(matrix.imag)) > 0.1
    expected = (matrix @ coefficients.ravel()).reshape(space.shape)

    links = ExcitationLinks(space)
    for block_size in (1, 3, space.norb**2 + 1):
        actual = compute_sigma(links, integrals, coefficients, block_size=block_size)
        assert actual.shape == space.shape
        if complex_integrals or complex_coefficients:
            assert np.iscomplexobj(actual)
        else:
            assert np.isrealobj(actual)
        np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=2e-13)
    np.testing.assert_array_equal(coefficients, original)
    diagonal = compute_diagonal(space, integrals)
    assert diagonal.shape == space.shape
    np.testing.assert_allclose(diagonal, matrix.diagonal().reshape(space.shape), atol=3e-13)


def test_read_only_links_keep_python_integer_occupation_masks():
    space = DeterminantSpace(66, 1, 0)
    links = ExcitationLinks(space)
    source, target, sign = links.alpha.for_pair(65, 64)
    np.testing.assert_array_equal(source, [space.alpha.address(1 << 64)])
    np.testing.assert_array_equal(target, [space.alpha.address(1 << 65)])
    np.testing.assert_array_equal(sign, [1])
    assert links.beta.for_pair(65, 64)[0].size == 0


def test_diagonal_matches_action_with_tolerated_particle_exchange_roundoff():
    space = DeterminantSpace(2, 1, 1)
    u = np.zeros((2,) * 4)
    u[0, 1, 0, 1] = 1.0
    u[1, 0, 1, 0] = 1.0 + 5e-11
    integrals = FCIIntegrals(np.zeros((2, 2)), u)
    diagonal = compute_diagonal(space, integrals)
    vector = np.zeros(space.shape)
    vector[0, 1] = 1.0
    action = compute_sigma(ExcitationLinks(space), integrals, vector)
    expected = 0.5 * (u[0, 1, 0, 1] + u[1, 0, 1, 0])
    np.testing.assert_allclose(diagonal[0, 1], expected, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(action[0, 1], expected, atol=1e-14, rtol=0.0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize(("nalpha", "nbeta"), [(1, 1), (2, 0)])
def test_sigma_accepts_integer_integrals_and_coefficients(dtype, nalpha, nbeta):
    space = DeterminantSpace(2, nalpha, nbeta)
    h = np.array([[1, 2], [2, 3]], dtype=dtype)
    u = np.einsum("pr,qs->pqrs", h, h)
    coefficients = np.arange(1, space.size + 1, dtype=dtype).reshape(space.shape)
    integrals = FCIIntegrals(h, u)
    matrix = _oracle_matrix(space, integrals)
    expected = (matrix @ coefficients.ravel()).reshape(space.shape)
    np.testing.assert_array_equal(compute_sigma(ExcitationLinks(space), integrals, coefficients), expected)
    np.testing.assert_array_equal(compute_diagonal(space, integrals).ravel(), matrix.diagonal())


def test_sigma_and_diagonal_validate_spaces_and_coefficient_shape():
    space = DeterminantSpace(3, 1, 1)
    links = ExcitationLinks(space)
    integrals = FCIIntegrals(np.zeros((3, 3)), np.zeros((3,) * 4))
    other_integrals = FCIIntegrals(np.zeros((2, 2)), np.zeros((2,) * 4))
    coefficients = np.ones(space.shape)
    with pytest.raises(ValueError):
        compute_sigma(links, integrals, coefficients.ravel())
    with pytest.raises(ValueError):
        compute_sigma(links, other_integrals, coefficients)
    with pytest.raises(ValueError):
        compute_diagonal(space, other_integrals)


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
def test_sigma_requires_a_positive_integer_block_size(block_size):
    space = DeterminantSpace(2, 1, 1)
    integrals = FCIIntegrals(np.zeros((2, 2)), np.zeros((2,) * 4))
    with pytest.raises((TypeError, ValueError)):
        compute_sigma(ExcitationLinks(space), integrals, np.ones(space.shape), block_size=block_size)


@pytest.mark.parametrize(
    ("nocc", "complex_integrals", "complex_coefficients"),
    [(1, False, False), (2, False, True), (2, True, False), (2, True, True)],
)
def test_symmetric_sigma_matches_full_action(nocc, complex_integrals, complex_coefficients):
    rng = np.random.default_rng(1329)
    space = DeterminantSpace(4, nocc, nocc)
    links = ExcitationLinks(space)
    integrals = _integrals(rng, space.norb, complex_integrals)
    raw = rng.normal(size=space.shape)
    if complex_coefficients:
        raw = raw + 1j * rng.normal(size=space.shape)
    backing = np.empty(tuple(2 * count for count in space.shape), dtype=raw.dtype)
    coefficients = backing[::2, ::2]
    coefficients[:] = (raw + raw.T) * 0.5
    coefficients.setflags(write=False)
    if complex_coefficients:
        assert not np.allclose(coefficients, coefficients.conj().T)
    if complex_integrals:
        assert np.max(np.abs(integrals.u.imag)) > 0.1
        assert not np.allclose(integrals.u, integrals.u.transpose(2, 1, 0, 3))

    expected = compute_sigma(links, integrals, coefficients, block_size=3)
    for block_size in (1, 3, 9, space.norb**2 + 1):
        actual = compute_sigma_symmetric(links, integrals, coefficients, block_size=block_size)
        assert actual.shape == space.shape
        assert np.iscomplexobj(actual) == (complex_integrals or complex_coefficients)
        np.testing.assert_allclose(actual, actual.T, atol=3e-13, rtol=2e-13)
        np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=2e-13)


@pytest.mark.parametrize(("nalpha", "nbeta"), [(2, 1), (1, 3)])
def test_symmetric_sigma_requires_equal_spin_populations(nalpha, nbeta):
    space = DeterminantSpace(4, nalpha, nbeta)
    integrals = FCIIntegrals(np.zeros((4, 4)), np.zeros((4,) * 4))
    with pytest.raises(ValueError):
        compute_sigma_symmetric(ExcitationLinks(space), integrals, np.ones(space.shape))


def test_symmetric_sigma_requires_transpose_symmetry_and_matrix_shape():
    space = DeterminantSpace(2, 1, 1)
    links = ExcitationLinks(space)
    integrals = FCIIntegrals(np.zeros((2, 2)), np.zeros((2,) * 4))
    hermitian = np.array([[0, 1j], [-1j, 0]])
    with pytest.raises(ValueError):
        compute_sigma_symmetric(links, integrals, hermitian)
    with pytest.raises(ValueError):
        compute_sigma_symmetric(links, integrals, np.ones(space.size))


@pytest.mark.parametrize("norb, nocc", [(0, 0), (3, 0), (3, 3)])
def test_symmetric_sigma_in_one_determinant_spaces(norb, nocc):
    space = DeterminantSpace(norb, nocc, nocc)
    integrals = _integrals(np.random.default_rng(823), norb, True)
    coefficients = np.array([[0.75 + 1j]])
    expected = compute_diagonal(space, integrals) * coefficients
    actual = compute_sigma_symmetric(ExcitationLinks(space), integrals, coefficients, block_size=4)
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=2e-13)
