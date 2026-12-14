"""Unshifted right Hamiltonian action for spin-orbital EOM-CCSD."""

from .prepared import prepare_hamiltonian


def compute_sigma_r(h, v, t1, t2, r0, r1, r2):
    """Return the right scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and antisymmetrized spin-orbital
    physicists' integrals v. The reference energy is included internally.
    """
    return prepare_hamiltonian(h, v, t1, t2).sigma_r(r0, r1, r2)
