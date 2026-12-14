"""Unshifted left Hamiltonian action for closed-shell singlet (HJO) EOM-CCSD."""

from .prepared import prepare_hamiltonian


def compute_sigma_l(h, u, t1, t2, l0, l1, l2):
    """Return the left scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and ordinary spatial
    physicists' integrals u. The reference energy is included internally.
    """
    return prepare_hamiltonian(h, u, t1, t2).sigma_l(l0, l1, l2)
