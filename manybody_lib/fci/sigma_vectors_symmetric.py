"""Hamiltonian action using alpha–beta string-exchange symmetry."""

import numpy as np

from .determinants import _nonnegative_integer
from .excitation_links import ExcitationLinks, _accumulate_spin
from .integrals import FCIIntegrals, _symmetry_tolerances
from .sigma_vectors import _check_space_integrals


def _pack_substitutions(spin_links, start, coefficients, packed, upper, lower, scratch):
    """Pack the upper triangle of each spin-free action E_qs C."""
    for pair, row in enumerate(packed, start):
        sources, targets, signs = spin_links._for_pair_index(pair)
        scratch[targets] = signs[:, None] * coefficients[sources]
        # For symmetric C the beta action is the transpose of the alpha action.
        np.add(scratch[upper], scratch[lower], out=row)
        scratch[targets] = 0


def compute_sigma_symmetric(
    links: ExcitationLinks, integrals: FCIIntegrals, coefficients, *, block_size: int = 8,
) -> np.ndarray:
    """Apply the spin-free Hamiltonian in the exchange-symmetric sector.

    Supply equal alpha and beta electron counts and a full coefficient matrix
    with C = C.T, using ordinary transpose for both real and complex arrays.
    Roundoff-level asymmetry is projected out. The result is a full symmetric
    matrix in the original string order. This sector includes singlets and can
    also contain higher even-spin states.

    Orbital pairs remain ordered so the action supports complex integrals.
    The two-body matrix products operate on the independent entries of each
    symmetric string intermediate. Two tiles of up to `block_size` packed
    intermediates are allocated per call. Reuse `links` across calls.
    """
    if not isinstance(links, ExcitationLinks):
        raise TypeError("links must be ExcitationLinks")
    space = links.space
    _check_space_integrals(space, integrals)
    if space.nalpha != space.nbeta:
        raise ValueError("the symmetric kernel requires equal alpha and beta electron counts")
    coefficients = space.validate_coefficients(coefficients)
    block_size = _nonnegative_integer(block_size, "block_size")
    if block_size == 0:
        raise ValueError("block_size must be positive")

    h, u = integrals.h, integrals.u
    dtype = np.result_type(h.dtype, u.dtype, coefficients.dtype, np.float32)
    symmetric = np.array_equal(coefficients, coefficients.T)
    if not symmetric:
        rtol, atol = _symmetry_tolerances(coefficients)
        if not np.allclose(coefficients, coefficients.T, rtol=rtol, atol=atol):
            raise ValueError("coefficients must be symmetric under ordinary transpose")
    coefficients = np.asarray(coefficients, dtype=dtype)
    if not symmetric:
        coefficients = 0.5 * coefficients + 0.5 * coefficients.T

    alpha_result = np.zeros(space.shape, dtype=dtype)
    if space.nalpha == 0:
        return alpha_result

    # The contraction part of E_pr E_qs corrects the bare one-body term.
    one_body = h - 0.5 * np.einsum("pqqs->ps", u, dtype=dtype)
    for pair, element in enumerate(one_body.flat):
        if element != 0:
            _accumulate_spin(links.alpha, pair, coefficients, alpha_result, element)

    nstrings = space.shape[0]
    upper = np.triu_indices(nstrings)
    lower = upper[::-1]
    packed_size = len(upper[0])
    addresses = np.empty(space.shape, dtype=np.intp)
    addresses[upper] = addresses[lower] = np.arange(packed_size)
    scratch = np.zeros_like(alpha_result)

    norb = space.norb
    pair_count = norb * norb
    width = min(block_size, pair_count)
    first, second = np.divmod(np.arange(pair_count), norb)
    substituted = np.empty((width, packed_size), dtype=dtype)
    mixed = np.empty_like(substituted)

    for start_in in range(0, pair_count, width):
        end_in = min(start_in + width, pair_count)
        q, s = first[start_in:end_in], second[start_in:end_in]
        right = substituted[:end_in - start_in]
        _pack_substitutions(links.alpha, start_in, coefficients, right, upper, lower, scratch)

        for start_out in range(0, pair_count, width):
            end_out = min(start_out + width, pair_count)
            p = first[start_out:end_out, None]
            r = second[start_out:end_out, None]
            left = mixed[:end_out - start_out]
            np.matmul(u[p, q, r, s], right, out=left)
            for pair, row in enumerate(left, start_out):
                sources, targets, signs = links.alpha._for_pair_index(pair)
                # Read just the rows needed for the alpha scatter.
                alpha_result[targets] += (0.5 * signs)[:, None] * row[addresses[sources]]

    return alpha_result + alpha_result.T
