"""Apply the bare four-virtual CCDT ladder through rank-four slices."""

import numpy as np

from ..ccsdt._four_virtual import _add_triples_slice


def add_triples_four_virtual(out, integrals, action, amplitudes, *, transpose=False):
    """Add the bare right or algebraically transposed left triples ladder."""
    nvir, _, _, nocc, _, _ = amplitudes.shape
    for a in range(nvir):
        for i in range(nocc):
            pair = amplitudes[a, :, :, i, :, :]
            slab = integrals.four_virtual(pair, action, transpose=transpose)
            if not np.can_cast(slab.dtype, out.dtype, casting="safe"):
                out = out.astype(np.result_type(out.dtype, slab.dtype))
            # The occupied antisymmetry is already present in the amplitude.
            _add_triples_slice(out, 0.5 * slab, a, i, occupied_permutations=False)
    return out
