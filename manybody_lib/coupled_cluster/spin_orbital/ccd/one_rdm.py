"""Fixed-orbital spin-orbital CCD one-particle density matrix."""

import numpy as np

from .._common import doubles
from .._rdm import doubles_one_body


def _normal_one_rdm(occupied_doubles, virtual_doubles):
    """Assemble the normal density from its occupied and virtual blocks."""
    nocc, nvir = occupied_doubles.shape[0], virtual_doubles.shape[0]
    gamma = np.zeros((nocc + nvir,) * 2, dtype=occupied_doubles.dtype)
    gamma[:nocc, :nocc] = occupied_doubles
    gamma[nocc:, nocc:] = virtual_doubles
    return gamma


def compute_one_rdm(t2, l2, *, normal_ordered=False):
    """Return the CCD expectation of a_p^dagger a_q in (p,q) order.

    Occupied orbitals precede virtual orbitals. The doubles have shape
    (nvir, nvir, nocc, nocc) and are antisymmetric within each index pair.
    The independent left amplitudes enter algebraically. The full density
    is returned by default, including reference occupations.
    """
    t2, l2 = doubles(t2, l2)
    gamma = _normal_one_rdm(*doubles_one_body(t2, l2))
    if not normal_ordered:
        occupied = np.arange(t2.shape[2])
        gamma[occupied, occupied] += 1
    return gamma
