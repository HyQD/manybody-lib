"""Reverse contractions of the spin-orbital CCSDT triples-linear residual."""

import numpy as np
from opt_einsum import contract

from ._rhs_t_intermediates import (
    half_tau,
    linear_intermediates,
    scatter_triples,
    virtual_slabs,
    virtual_ladder,
)


def _add_fock_derivatives(singles, doubles, integrals, t1, t3, l3):
    """Contract both one-body seeds through the dressed Fock blocks."""
    o, v = integrals.o, integrals.v
    fov = integrals.f[o, v]
    oovv = integrals.block("oovv")
    do = -(1 / 12) * contract("abcijm,abcijn->mn", t3, l3)
    dv = (1 / 12) * contract("abeijk,abcijk->ce", t3, l3)

    occupied = contract("ij,imef->efjm", do, oovv)
    singles += contract("ij,imje->em", do, integrals.block("ooov"))
    singles += contract("ij,ie->ej", do, fov)
    singles += contract("efjm,fm->ej", occupied, t1)
    singles += contract("efjm,ej->fm", occupied, t1)
    doubles += 0.5 * occupied

    virtual = -contract("ab,mnbe->aemn", dv, oovv)
    singles += contract("ab,ambe->em", dv, integrals.block("vovv"))
    singles -= contract("ab,mb->am", dv, fov)
    singles += contract("aemn,en->am", virtual, t1)
    singles += contract("aemn,am->en", virtual, t1)
    doubles += 0.5 * virtual


def _add_occupied_ladder_derivatives(singles, doubles, integrals, t1, t3, l3):
    """Use the occupied two-body seed for both lower ranks."""
    seed = (1 / 24) * contract("abcimn,abcijk->mnjk", t3, l3)
    dressed_pair = contract("ijkl,ijef->efkl", seed, integrals.block("oovv"))
    singles += 2 * contract("ijkl,ijke->el", seed, integrals.block("ooov"))
    singles += 2 * contract("efkl,fl->ek", dressed_pair, t1)
    doubles += 0.5 * dressed_pair


def _add_mixed_derivatives(singles, doubles, integrals, t1, t3, l3):
    """Use the mixed two-body seed for both lower ranks."""
    seed = (1 / 4) * contract("abeijm,abcijk->mcek", t3, l3)
    dressed_pair = contract("iabj,imbe->eamj", seed, integrals.block("oovv"))
    singles += contract("iabj,iabe->ej", seed, integrals.block("ovvv"))
    singles -= contract("iabj,imbj->am", seed, integrals.block("oovo"))
    singles -= contract("eamj,am->ej", dressed_pair, t1)
    singles -= contract("eamj,ej->am", dressed_pair, t1)
    doubles += dressed_pair


def _add_virtual_ladder(
    singles, doubles, triples, integrals, t1, t2, t3, l3, include_vvvv
):
    """Apply the transposed particle ladder and consume its two-body seed in tiles."""
    oovv = integrals.block("oovv")
    vovv = integrals.block("vovv")
    nvir, nocc = t1.shape
    half = half_tau(t1, t2)
    flattened = (nvir * nvir, nvir * nocc**3)
    left_pairs = l3.reshape(flattened)
    right_pairs = t3.reshape(flattened)
    work_shape = (nvir, nvir, max(nvir, nocc**3))
    for tile in virtual_slabs(nvir, work_shape, triples.dtype):
        wv = virtual_ladder(
            integrals, t1, half, tile, include_bare=include_vvvv, transpose=True
        )
        # A cyclic relabeling keeps each contracted virtual pair contiguous
        # before reshaping. Matrix multiplication is algebraic for complex data.
        slab = wv.reshape(-1, nvir * nvir) @ left_pairs
        slab *= 0.5
        slab = slab.reshape(-1, nvir, nvir, nocc, nocc, nocc)
        scatter_triples(
            triples,
            slab.transpose(2, 0, 1, 3, 4, 5),
            tile,
            virtual_axis=1,
            occupied=False,
        )
        del slab, wv

        seed = l3[tile].reshape(-1, flattened[1]) @ right_pairs.T
        seed *= 1 / 24
        seed = seed.reshape(-1, nvir, nvir, nvir)
        dressed_pair = contract("abcd,mncd->abmn", seed, oovv)
        singles -= 2 * contract("abcd,amcd->bm", seed, vovv[tile])
        singles[tile] += 2 * contract("abmn,bn->am", dressed_pair, t1)
        doubles[tile] += 0.5 * dressed_pair


def _add_crossed_doubles(doubles, l3, crossed):
    """Use the shared crossed T3–integral pairs in the doubles derivative."""
    particle_lines, hole_lines = crossed
    doubles -= (1 / 8) * contract("abcijk,abei->ecjk", l3, particle_lines)
    doubles -= (1 / 8) * contract("abcijk,aijm->bcmk", l3, hole_lines)


def _add_triples(triples, integrals, t1, t2, l3):
    """Apply the transposed Fock blocks, occupied ladder, ring and crossed terms."""
    nvir, nocc = t1.shape
    fo, fv, wo, wm = linear_intermediates(integrals, t1, t2)
    oovv = integrals.block("oovv")
    particle_dual = contract("abcijk,ecjk->abei", l3, t2)
    hole_dual = contract("abcijk,bcmk->aijm", l3, t2)

    for tile in virtual_slabs(nvir, (nvir, nvir, nocc, nocc, nocc), triples.dtype):
        common = contract("bcejkm,ieam->abcijk", l3, wm[:, :, tile]).astype(
            triples.dtype, copy=False
        )
        common -= 0.5 * contract(
            "bcei,jkea->abcijk", particle_dual, oovv[:, :, :, tile]
        )
        common -= 0.5 * contract("ajkm,mibc->abcijk", hole_dual[tile], oovv)
        scatter_triples(triples, common, tile, virtual_axis=0, occupied=True)
        del common

        occupied = -contract("abcjkm,im->abcijk", l3[tile], fo).astype(
            triples.dtype, copy=False
        )
        occupied += 0.5 * contract("abcimn,jkmn->abcijk", l3[tile], wo)
        scatter_triples(triples, occupied, tile, virtual_axis=None, occupied=True)
        del occupied

        virtual = contract("bceijk,ea->abcijk", l3, fv[:, tile])
        scatter_triples(triples, virtual, tile, virtual_axis=0, occupied=False)


def add_triples_linear_left(
    residuals, integrals, *, include_vvvv, t1, t2, t3, l3, crossed
):
    """Accumulate the derivatives of Λ3 contracted with the T3-linear residual."""
    singles, doubles, triples = residuals
    raw_doubles = np.zeros_like(doubles)

    _add_triples(triples, integrals, t1, t2, l3)
    _add_fock_derivatives(singles, raw_doubles, integrals, t1, t3, l3)
    _add_occupied_ladder_derivatives(singles, raw_doubles, integrals, t1, t3, l3)
    _add_mixed_derivatives(singles, raw_doubles, integrals, t1, t3, l3)
    _add_virtual_ladder(
        singles, raw_doubles, triples, integrals, t1, t2, t3, l3, include_vvvv
    )
    _add_crossed_doubles(raw_doubles, l3, crossed)
    doubles += raw_doubles
    doubles -= raw_doubles.swapaxes(0, 1)
    doubles -= raw_doubles.swapaxes(2, 3)
    doubles += raw_doubles.transpose(1, 0, 3, 2)
