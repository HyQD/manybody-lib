"""Shape and dtype conventions for spin-orbital CCSDT amplitudes."""

import numpy as np

from .._common import amplitudes as ccsd_amplitudes
from .._common import numeric_array


def _triples(array, singles_shape, name):
    values = numeric_array(array)
    nvir, nocc = singles_shape
    if values.shape != (nvir,) * 3 + (nocc,) * 3:
        raise ValueError(f"{name} must have shape (nvir, nvir, nvir, nocc, nocc, nocc)")
    return values


def amplitudes(t1, t2, t3, *, left=None):
    """Validate virtual-first right and optional left amplitudes."""
    if left is None:
        t1, t2 = ccsd_amplitudes(t1, t2)
        arrays = (t1, t2, _triples(t3, t1.shape, "t3"))
    else:
        l1, l2, l3 = left
        if any(value is None for value in left):
            raise ValueError("supply all three left amplitude arrays")
        t1, t2, l1, l2 = ccsd_amplitudes(t1, t2, l1, l2)
        arrays = (
            t1,
            t2,
            _triples(t3, t1.shape, "t3"),
            l1,
            l2,
            _triples(l3, t1.shape, "l3"),
        )
    dtype = np.result_type(*arrays)
    return tuple(array.astype(dtype, copy=False) for array in arrays)
