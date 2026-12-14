"""Unshifted left Hamiltonian action for spin-orbital EOM-CCSD."""

from .prepared import prepare_hamiltonian


def compute_sigma_l(h, v, t1, t2, l0, l1, l2):
    """Return the left scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and antisymmetrized spin-orbital
    physicists' integrals v. The reference energy is included internally.
    """
    return prepare_hamiltonian(h, v, t1, t2).sigma_l(l0, l1, l2)
