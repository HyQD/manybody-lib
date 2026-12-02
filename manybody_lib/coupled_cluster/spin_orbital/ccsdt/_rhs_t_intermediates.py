"""Shared CCSDT intermediates for the source and triples propagator."""

from math import prod

import numpy as np
from opt_einsum import contract

from ..ccsd.rhs_t import _intermediates as _ccsd_intermediates

_SLAB_BYTES = 8 * 1024**2


def virtual_slabs(nvir, shape, dtype):
    """Tile one virtual axis with a bounded target size per temporary."""
    stride_bytes = prod(shape) * dtype.itemsize
    width = max(1, _SLAB_BYTES // max(1, stride_bytes))
    return (slice(start, min(start + width, nvir)) for start in range(0, nvir, width))


def triples_oovv(t3, oovv):
    """Return the shared virtual-heavy X[a,b,e,i] and occupied-heavy Y[a,i,j,m]."""
    nvir, nocc = t3.shape[0], t3.shape[3]
    dtype = np.result_type(t3, oovv)
    x = np.empty((nvir, nvir, nvir, nocc), dtype=dtype)
    y = np.empty((nvir, nocc, nocc, nocc), dtype=dtype)
    if not t3.size:
        return x, y
    # Keep any backend packing restricted to one tile of the free a label.
    for tile in virtual_slabs(nvir, t3.shape[1:], dtype):
        x[tile] = contract("abfimn,mnef->abei", t3[tile], oovv)
        y[tile] = contract("aefijn,mnef->aijm", t3[tile], oovv)
    return x, y


def source_intermediates(dressed, t2):
    """Return the particle (b,c,d,i) and hole (l,a,j,k) source blocks."""
    ovvv = dressed.block("ovvv")
    oovo = dressed.block("oovo")

    particles = dressed.block("vvvo") + 0.5 * contract("lmdi,bclm->bcdi", oovo, t2)
    ring = contract("lbed,ceil->bcdi", ovvv, t2)
    particles += ring - ring.swapaxes(0, 1)

    holes = dressed.block("ovoo") + contract("ld,dajk->lajk", dressed.fov, t2)
    holes += 0.5 * contract("lade,dejk->lajk", ovvv, t2)
    ring = contract("mldj,adkm->lajk", oovo, t2)
    holes += ring - ring.swapaxes(2, 3)
    return particles, holes


def linear_intermediates(integrals, t1, t2):
    """Return the occupied/virtual Fock, occupied ladder and ring blocks.

    These four Gauss–Stanton triples intermediates match the CCSD
    left intermediates, including the full noncanonical F_ov dressing.
    """
    _, f_virt, f_occ, _, w_occ, w_mixed, _ = _ccsd_intermediates(
        integrals, t1, t2, left=True
    )
    return f_occ, f_virt, w_occ, w_mixed


def half_tau(t1, t2):
    """Build the effective doubles for contraction into v_oovv.

    Contracting with the occupied-pair-antisymmetric integral supplies
    the antisymmetrization of the singles product.
    """
    return 0.5 * t2 + contract("am,bn->abmn", t1, t1)


def virtual_ladder(integrals, t1, half, selection, *, include_bare, transpose=False):
    """Return W[b,c,d,e] or its algebraic pair transpose, tiled in b."""
    ovvv, oovv = integrals.block("ovvv"), integrals.block("oovv")
    dtype = np.result_type(integrals.dtype, half, t1)
    if transpose:
        ovvv = ovvv[:, :, selection, :]
        block = contract("mnbc,demn->bcde", oovv[:, :, selection, :], half).astype(
            dtype, copy=False
        )
        exchange = contract("mebc,dm->bcde", ovvv, t1)
        block -= exchange
        block += exchange.swapaxes(2, 3)
        if include_bare:
            block += integrals.block("vvvv")[:, :, selection, :].transpose(2, 3, 0, 1)
        return block

    block = contract("mnde,bcmn->bcde", oovv, half[selection]).astype(dtype, copy=False)
    block -= contract("mcde,bm->bcde", ovvv, t1[selection])
    block += contract("mbde,cm->bcde", ovvv[:, selection], t1)
    if include_bare:
        block += integrals.block("vvvv")[selection]
    return block


def scatter_triples(out, value, selection, *, virtual_axis, occupied):
    """Add a triples slab, applying designated external antisymmetrizers.

    P(a/bc) acts on virtual axes when virtual_axis gives the tile axis.
    Use virtual_axis=None to tile in a without virtual exchange.
    P(i/jk) is applied if occupied is true.
    """
    if occupied:
        term = value - value.swapaxes(3, 4)
        term -= value.swapaxes(3, 5)
    else:
        term = value
    if virtual_axis is None:
        out[selection] += term
        return
    slices = [slice(None)] * 3
    slices[virtual_axis] = selection
    out[tuple(slices)] += term
    for other in (1, 2):
        destination = slices.copy()
        destination[0], destination[other] = destination[other], destination[0]
        out[tuple(destination)] -= term.swapaxes(0, other)
