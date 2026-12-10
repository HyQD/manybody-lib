"""Spin-summed one-body reduced density matrix for FCI."""

import numpy as np

from .excitation_links import ExcitationLinks, _floating_coefficients


def _spin_expectation(spin_links, pair, coefficients):
    sources, targets, signs = spin_links._for_pair_index(pair)
    return np.vdot(coefficients[targets], signs[:, None] * coefficients[sources])


def compute_one_rdm(links: ExcitationLinks, coefficients) -> np.ndarray:
    """Return gamma[p,q] = <C|E_pq|C> with the input state's squared norm."""
    coefficients = _floating_coefficients(links, coefficients)
    norb = links.space.norb
    gamma = np.empty((norb, norb), dtype=coefficients.dtype)
    for p in range(norb):
        for q in range(p + 1):
            pair = p * norb + q
            value = (
                _spin_expectation(links.alpha, pair, coefficients)
                + _spin_expectation(links.beta, pair, coefficients.T)
            )
            if p == q:
                value = value.real
            gamma[p, q] = value
            gamma[q, p] = value.conjugate()
    return gamma
