"""Matrix-free Hamiltonian action and determinant diagonal for FCI."""

import numpy as np

from .determinants import DeterminantSpace, _nonnegative_integer, _occupied_indices
from .excitation_links import ExcitationLinks, _accumulate_pair, _fill_substitutions
from .integrals import FCIIntegrals


def _check_space_integrals(space, integrals):
    if not isinstance(space, DeterminantSpace):
        raise TypeError("space must be a DeterminantSpace")
    if not isinstance(integrals, FCIIntegrals):
        raise TypeError("integrals must be FCIIntegrals")
    if space.norb != integrals.norb:
        raise ValueError("space and integrals must have the same number of orbitals")


def compute_sigma(
    links: ExcitationLinks, integrals: FCIIntegrals, coefficients, *, block_size: int = 8,
) -> np.ndarray:
    """Apply the electronic Hamiltonian to a matrix of FCI coefficients.

    Reuse `links` between actions in the same space. Work with ordered
    pairs and retain at most two batches of `block_size` coefficient
    matrices for the two-body contraction.
    """
    if not isinstance(links, ExcitationLinks):
        raise TypeError("links must be ExcitationLinks")
    space = links.space
    _check_space_integrals(space, integrals)
    coefficients = space.validate_coefficients(coefficients)
    block_size = _nonnegative_integer(block_size, "block_size")
    if block_size == 0:
        raise ValueError("block_size must be positive")

    h, u = integrals.h, integrals.u
    dtype = np.result_type(h.dtype, u.dtype, coefficients.dtype, np.float32)
    coefficients = np.asarray(coefficients, dtype=dtype)
    result = np.zeros(space.shape, dtype=dtype)
    nelec = space.nalpha + space.nbeta
    if nelec == 0:
        return result

    one_body = np.asarray(h, dtype=dtype)
    if nelec > 1:
        # Moving the middle annihilator past the creator in E_pr E_qs
        # contributes +delta_rq E_ps. Subtract it from the one-body matrix.
        one_body = one_body - 0.5 * np.einsum("pqqs->ps", u, dtype=dtype)
    for pair, element in enumerate(one_body.flat):
        if element != 0:
            _accumulate_pair(links, pair, coefficients, result, element)
    if nelec == 1:
        return result

    norb = space.norb
    pair_count = norb * norb
    width = min(block_size, pair_count)
    first, second = np.divmod(np.arange(pair_count), norb)
    substituted = np.empty((width, *space.shape), dtype=dtype)
    mixed = np.empty_like(substituted)

    for start_in in range(0, pair_count, width):
        end_in = min(start_in + width, pair_count)
        q, s = first[start_in:end_in], second[start_in:end_in]
        right = substituted[:end_in - start_in]
        _fill_substitutions(links, start_in, coefficients, right)
        right_flat = right.reshape(len(right), -1)

        for start_out in range(0, pair_count, width):
            end_out = min(start_out + width, pair_count)
            p = first[start_out:end_out, None]
            r = second[start_out:end_out, None]
            left = mixed[:end_out - start_out]
            # The first block indexes E_pr on the left. The second block
            # indexes E_qs applied to C. Both use the ordered spatial pairs.
            interaction = u[p, q, r, s]
            np.matmul(interaction, right_flat, out=left.reshape(len(left), -1))
            for row, pair in zip(left, range(start_out, end_out), strict=True):
                _accumulate_pair(links, pair, row, result, 0.5)

    return result


def _occupations(strings, dtype):
    populations = np.zeros((strings.nstrings, strings.norb), dtype=dtype)
    for index, mask in enumerate(strings):
        populations[index, list(_occupied_indices(mask))] = 1
    return populations


def compute_diagonal(space: DeterminantSpace, integrals: FCIIntegrals) -> np.ndarray:
    """Return the exact electronic determinant diagonal in coefficient order."""
    _check_space_integrals(space, integrals)
    h, u = integrals.h, integrals.u
    dtype = np.result_type(h.dtype, u.dtype, np.float32)
    orbital_energies = np.asarray(h.diagonal(), dtype=dtype)
    coulomb = np.asarray(np.einsum("ijij->ij", u), dtype=dtype)
    exchange = np.asarray(np.einsum("ijji->ij", u), dtype=dtype)
    same_spin = (coulomb - exchange) / 2
    cross_spin = (coulomb + coulomb.T) / 2

    alpha = _occupations(space.alpha, dtype)
    beta = alpha if space.alpha == space.beta else _occupations(space.beta, dtype)

    def spin_diagonal(populations):
        return populations @ orbital_energies + np.einsum(
            "ij,ij->i", populations @ same_spin, populations,
        )

    diagonal = (alpha @ cross_spin) @ beta.T
    diagonal += spin_diagonal(alpha)[:, None]
    diagonal += spin_diagonal(beta)[None, :]
    return diagonal
