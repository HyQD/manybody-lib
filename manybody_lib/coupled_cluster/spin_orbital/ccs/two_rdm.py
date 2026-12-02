"""Fixed-orbital spin-orbital CCS two-particle density matrix."""

import numpy as np

from .._common import singles
from .one_rdm import _one_body_parts


def compute_two_rdm(t1, l1, *, normal_ordered=False):
    """Return the CCS expectation of a_p^dagger a_q^dagger a_s a_r.

    The output axes are (p, q, r, s), with occupied orbitals first.
    Both amplitude arrays have shape (nvir, nocc), and the left
    amplitudes enter without conjugation. By default the density
    includes the reference terms.
    """
    t1, l1 = singles(t1, l1)
    nvir, nocc = t1.shape
    norb = nocc + nvir
    base, correction = _one_body_parts(t1, l1, normal_ordered=normal_ordered)
    gamma = base + correction
    density = np.zeros((norb,) * 4, dtype=t1.dtype)

    # The antisymmetrized product of two Slater transition densities
    # gives the 2-RDM. Expand the product to first order in Lambda1:
    # each retained term contains at least one factor of the base.
    # Only occupied creation rows of the base are nonzero. Calculate
    # the independent p < q slabs and fill the reversed creation pair.
    for p in range(min(nocc, norb - 1)):
        other_rows = slice(p + 1, None)
        slab = density[p, other_rows]
        np.multiply(base[p, None, :, None], gamma[other_rows, None, :], out=slab)
        slab += correction[p, None, :, None] * base[other_rows, None, :]
        slab -= slab.swapaxes(1, 2)
        np.negative(slab, out=density[other_rows, p])

    return density
