"""Spin-orbital CCS determinant weights."""

import numpy as np

from .._common import singles


def compute_configuration_weights(t1, l1, *, per_determinant=False):
    """Return the real reference and singles weights in the input orbital basis.

    The default gives two scalars. With per_determinant=True, the second
    entry has shape (nvir, nocc). The independent left amplitudes enter
    algebraically and the real part is taken after multiplication.
    """
    t1, l1 = singles(t1, l1)
    w1 = np.einsum("ai,ai->", l1, t1).real
    return 1 - w1, (l1 * t1).real if per_determinant else w1
