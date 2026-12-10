"""Spin-summed two-body reduced density matrix for FCI."""

import numpy as np

from .determinants import _nonnegative_integer
from .excitation_links import ExcitationLinks, _fill_substitutions, _floating_coefficients


def compute_two_rdm(links: ExcitationLinks, coefficients, *, block_size: int = 8) -> np.ndarray:
    """Return Gamma[p,q,r,s] = <C|e_pqrs|C> with the input state's squared norm.

    The bra and ket substitution batches each hold up to `block_size`
    coefficient matrices. The returned tensor uses creation-first
    physicists' order.
    """
    coefficients = _floating_coefficients(links, coefficients)
    block_size = _nonnegative_integer(block_size, "block_size")
    if not block_size:
        raise ValueError("block_size must be positive")
    space = links.space
    norb = space.norb
    if space.nalpha + space.nbeta < 2:
        return np.zeros((norb,) * 4, dtype=coefficients.dtype)

    pair_count = norb * norb
    width = min(pair_count, block_size)
    bra = np.empty((width, *space.shape), dtype=coefficients.dtype)
    ket = np.empty_like(bra)
    gram = np.empty((pair_count, pair_count), dtype=coefficients.dtype)
    gamma = np.empty(pair_count, dtype=coefficients.dtype)
    state = coefficients.ravel()

    for start in range(0, pair_count, width):
        stop = min(start + width, pair_count)
        length = stop - start
        _fill_substitutions(links, start, coefficients, ket[:length])
        np.conjugate(ket[:length], out=bra[:length])
        bra_rows = bra[:length].reshape(length, space.size)
        ket_rows = ket[:length].reshape(length, space.size)
        gamma[start:stop] = (bra_rows @ state).conj()
        gram[start:stop, start:stop] = bra_rows @ ket_rows.T

        for other_start in range(stop, pair_count, width):
            other_stop = min(other_start + width, pair_count)
            other_length = other_stop - other_start
            _fill_substitutions(links, other_start, coefficients, ket[:other_length])
            other_rows = ket[:other_length].reshape(other_length, space.size)
            block = bra_rows @ other_rows.T
            gram[start:stop, other_start:other_stop] = block
            gram[other_start:other_stop, start:stop] = block.conj().T

    # Gram rows are (r,p) and columns are (q,s).
    Gamma = gram.reshape((norb,) * 4).transpose(1, 2, 0, 3)
    gamma = gamma.reshape(norb, norb)
    for q in range(norb):
        Gamma[:, q, q, :] -= gamma
    return Gamma
