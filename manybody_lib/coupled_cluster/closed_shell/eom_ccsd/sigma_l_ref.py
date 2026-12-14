"""Expanded unshifted left Hamiltonian action for closed-shell singlet (HJO) EOM-CCSD."""

from ..._eom_ccsd import hamiltonian_action
from ._terms import SIGMA_L


def compute_sigma_l(h, u, t1, t2, l0, l1, l2):
    """Return the left scalar, singles and doubles of the full electronic action.

    Supply the bare one-electron matrix h and ordinary spatial
    physicists' integrals u. The reference energy is included internally.
    """
    return hamiltonian_action(
        SIGMA_L, h, u, t1, t2, "l", (l0, l1, l2), closed_shell=True
    )
