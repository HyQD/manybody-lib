"""Assemble spin-summed density blocks in creation-first spatial order."""

import numpy as np

from ._contractions import add_terms


def density_from_terms(blocks, ndim, *, normal_ordered, **amplitudes):
    """Evaluate blocks with the supplied virtual-first amplitudes and multipliers."""
    shape = next(iter(amplitudes.values())).shape
    nvir, nocc = shape[0], shape[-1]
    norb = nocc + nvir
    dtype = np.result_type(*amplitudes.values())
    spatial_slices = {"o": slice(0, nocc), "v": slice(nocc, norb)}
    if not normal_ordered:
        amplitudes["eye_o"] = np.eye(nocc, dtype=dtype)
    operands = amplitudes.__getitem__
    density = np.zeros((norb,) * ndim, dtype=dtype)
    for spaces, normal, reference in blocks:
        indices = tuple(spatial_slices[space] for space in spaces)
        block = density[indices]
        # The all-virtual block is typically largest. Contract a few rows
        # at a time to avoid a second full four-virtual array.
        add_terms(block, normal, operands, slab_size=4 if spaces == "vvvv" else None)
        if not normal_ordered:
            add_terms(block, reference, operands)
        if ndim == 4:
            p, q, r, s = indices
            partner = (q, p, s, r)
            if partner != indices:
                density[partner] = block.transpose(1, 0, 3, 2)
    return density
