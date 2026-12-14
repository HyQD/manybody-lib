"""Expanded unshifted right Hamiltonian action for closed-shell singlet (HJO) EOM-CCSD."""

from ..._eom_ccsd import hamiltonian_action
from ._terms import SIGMA_R


def compute_sigma_r(h, u, t1, t2, r0, r1, r2):
    """Return the right scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and ordinary spatial
    physicists' integrals u. The reference energy is included internally.
    """
    return hamiltonian_action(
        SIGMA_R, h, u, t1, t2, "r", (r0, r1, r2), closed_shell=True
    )
