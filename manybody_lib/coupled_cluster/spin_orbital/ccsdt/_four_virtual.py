"""Apply the CCSDT four-virtual contractions through rank-four slices."""

import numpy as np


def without_four_virtual(terms):
    """Keep contractions that do not require the MO VVVV block."""
    return tuple(term for term in terms if "v_vvvv" not in term[3])


def _add_triples_slice(out, slab, a, i, *, occupied_permutations):
    """Scatter a spectator slice with P(a/bc) and optionally P(i/jk)."""
    full = slice(None)
    virtual = ((a, full, full), (full, a, full), (full, full, a))
    occupied = ((i, full, full), (full, i, full), (full, full, i))
    if not occupied_permutations:
        occupied = occupied[:1]
    for v_axis, v_indices in enumerate(virtual):
        v_slice = slab.swapaxes(0, 1) if v_axis == 2 else slab
        for o_axis, o_indices in enumerate(occupied):
            value = v_slice.swapaxes(2, 3) if o_axis == 2 else v_slice
            target = out[v_indices + o_indices]
            if (v_axis == 0) == (o_axis == 0):
                target += value
            else:
                target -= value


def add_right_four_virtual(out, integrals, action, t1, t2, t3):
    """Add the right triples ladders with one action per spectator pair."""
    nvir, nocc = t1.shape
    for a in range(nvir):
        doubles = t2[a, :, None, :, :]
        for i in range(nocc):
            mixed = doubles * t1[None, :, i, None, None]
            pair = 0.5 * (mixed - mixed.swapaxes(0, 1))
            # P(i/jk) multiplies a fully antisymmetric T3 by three.
            # Its factor of 1/2 therefore becomes 1/6 inside this action.
            pair = pair + t3[a, :, :, i, :, :] / 6
            slab = integrals.four_virtual(pair, action)
            if not np.can_cast(slab.dtype, out.dtype, casting="safe"):
                out = out.astype(np.result_type(out.dtype, slab.dtype))
            _add_triples_slice(out, slab, a, i, occupied_permutations=True)
    return out


def add_left_four_virtual(residuals, integrals, action, t1, t2, l3):
    """Apply the transposed ladder once per spectator pair for all left ranks."""
    r1, r2, r3 = residuals
    nvir, nocc = t1.shape
    for a in range(nvir):
        for i in range(nocc):
            # K[b,c,j,k] = sum_de L3[a,d,e,i,j,k] v[debc].
            k = integrals.four_virtual(l3[a, :, :, i, :, :], action, transpose=True)
            if not np.can_cast(k.dtype, r3.dtype, casting="safe"):
                dtype = np.result_type(r3.dtype, k.dtype)
                r1 = r1.astype(dtype)
                r2 = r2.astype(dtype)
                r3 = r3.astype(dtype)
            r1[:, i] -= 0.25 * np.einsum("bfkl,fkl->b", k, t2[a], optimize=True)
            doubles = 0.5 * np.einsum("bejk,ek->bj", k, t1, optimize=True)
            r2[a, :, i, :] += doubles
            r2[:, a, i, :] -= doubles
            _add_triples_slice(r3, 0.5 * k, a, i, occupied_permutations=False)
    return r1, r2, r3
