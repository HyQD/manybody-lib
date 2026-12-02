"""Fixed-orbital spin-orbital CCSD one-particle density matrix."""

import numpy as np

from .._common import amplitudes
from .._rdm import doubles_one_body


def _normal_one_rdm(t1, t2, l1, l2):
    """Return the normal-ordered 1-RDM and its doubles contractions."""
    nvir, nocc = t1.shape
    occupied = slice(0, nocc)
    virtual = slice(nocc, nocc + nvir)
    gamma = np.empty((nocc + nvir,) * 2, dtype=t1.dtype)

    occupied_doubles, virtual_doubles = doubles_one_body(t2, l2)
    gamma[occupied, occupied] = occupied_doubles - t1.T @ l1
    gamma[virtual, virtual] = virtual_doubles + l1 @ t1.T
    gamma[virtual, occupied] = l1
    gamma[occupied, virtual] = (
        t1.T
        + np.einsum("aeim,em->ia", t2, l1, optimize=True)
        + gamma[occupied, occupied] @ t1.T
        - t1.T @ virtual_doubles
    )
    return gamma, occupied_doubles, virtual_doubles


def compute_one_rdm(t1, t2, l1, l2, *, normal_ordered=False):
    """Return the CCSD expectation of a_p^dagger a_q as gamma[p, q].

    Singles have shape (nvir, nocc), doubles (nvir, nvir, nocc, nocc).
    The independent left amplitudes enter without complex conjugation.
    Occupied orbitals precede virtual orbitals. By default the density
    includes the reference occupations. Set normal_ordered=True to
    return the reference-normal-ordered expectation.
    """
    t1, t2, l1, l2 = amplitudes(t1, t2, l1, l2)
    gamma, _, _ = _normal_one_rdm(t1, t2, l1, l2)
    if not normal_ordered:
        occupied_indices = np.arange(t1.shape[1])
        gamma[occupied_indices, occupied_indices] += 1
    return gamma
