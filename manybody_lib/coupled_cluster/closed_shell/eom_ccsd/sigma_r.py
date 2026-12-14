"""Unshifted right Hamiltonian action for closed-shell singlet (HJO) EOM-CCSD."""

from .prepared import prepare_hamiltonian


def compute_sigma_r(h, u, t1, t2, r0, r1, r2):
    """Return the right scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and ordinary spatial
    physicists' integrals u. The reference energy is included internally.
    """
    return prepare_hamiltonian(h, u, t1, t2).sigma_r(r0, r1, r2)
