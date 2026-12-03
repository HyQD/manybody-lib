"""Shape and dtype conventions for spin-orbital CCDT amplitudes."""

import numpy as np

from .._common import doubles
from ..ccsdt._amplitudes import _triples


def amplitudes(t2, t3, *, left=None):
    """Validate virtual-first doubles and triples in a common numeric dtype."""
    if left is None:
        (t2,) = doubles(t2)
        arrays = (t2, _triples(t3, t2.shape[::2], "t3"))
    else:
        l2, l3 = left
        if l2 is None or l3 is None:
            raise ValueError("supply both left amplitude arrays")
        t2, l2 = doubles(t2, l2)
        orbital_shape = t2.shape[::2]
        arrays = (
            t2,
            _triples(t3, orbital_shape, "t3"),
            l2,
            _triples(l3, orbital_shape, "l3"),
        )
    dtype = np.result_type(*arrays)
    return tuple(array.astype(dtype, copy=False) for array in arrays)
