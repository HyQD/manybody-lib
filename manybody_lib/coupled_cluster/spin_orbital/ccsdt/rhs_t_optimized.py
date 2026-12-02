"""Factorized right residuals for spin-orbital CCSDT."""

import numpy as np
from opt_einsum import contract

from .._common import Integrals
from ..ccsd.rhs_t import compute_rhs_t as _compute_ccsd_rhs_t
from ._amplitudes import amplitudes
from ._four_virtual import add_right_four_virtual
from ._rhs_t_dressing import DressedIntegrals
from ._rhs_t_intermediates import (
    half_tau,
    linear_intermediates,
    source_intermediates,
    scatter_triples,
    triples_oovv,
    virtual_ladder,
    virtual_slabs,
)


def _add_lower_rank_corrections(r1, r2, t1, t3, x, y, dressed):
    integrals = dressed.integrals
    r1 += 0.25 * np.einsum("abbi->ai", x)

    fov = dressed.fov
    ovvv = integrals.block("ovvv")
    oovo = integrals.block("oovo")
    for tile in virtual_slabs(t3.shape[0], t3.shape[1:], r2.dtype):
        amplitudes = t3[tile]
        r2[tile] += contract("kc,abcijk->abij", fov, amplitudes)
        # Fold the singles-dressing terms into the two T3-v_oovv intermediates.
        particle = 0.5 * (
            contract("kbcd,acdijk->abij", ovvv, amplitudes)
            + contract("aijm,bm->abij", y[tile], t1)
        )
        r2[tile] -= particle
        r2[:, tile] += particle.swapaxes(0, 1)
        hole = 0.5 * (
            contract("klcj,abcikl->abij", oovo, amplitudes)
            - contract("abei,ej->abij", x[tile], t1)
        )
        r2[tile] += hole
        r2[tile] -= hole.swapaxes(2, 3)


def _add_triples(r3, integrals, dressed, t1, t2, t3, x, y, *, include_bare):
    nvir, nocc = t1.shape
    fo, fv, wo, wm = linear_intermediates(integrals, t1, t2)
    wp, wh = source_intermediates(dressed, t2)
    half = half_tau(t1, t2)

    for selection in virtual_slabs(nvir, (nvir, nvir, nocc, nocc, nocc), r3.dtype):
        # The source and crossed contractions share P(i/jk | a/bc).
        common = contract("adjk,bcdi->abcijk", t2[selection], wp)
        common -= contract("bcil,lajk->abcijk", t2, wh[:, selection])
        common -= 0.5 * contract("bcei,eajk->abcijk", x, t2[:, selection])
        common -= 0.5 * contract("ajkm,bcmi->abcijk", y[selection], t2)
        scatter_triples(r3, common, selection, virtual_axis=0, occupied=True)
        del common

        occ = -contract("abcjkm,mi->abcijk", t3[selection], fo).astype(
            r3.dtype, copy=False
        )
        occ += 0.5 * contract("abcimn,mnjk->abcijk", t3[selection], wo)
        scatter_triples(r3, occ, selection, virtual_axis=None, occupied=True)
        del occ

        # Tiling the first free index of T3 limits BLAS layout packing.
        ring = contract("bcejkm,maei->abcijk", t3[selection], wm)
        scatter_triples(r3, ring, selection, virtual_axis=1, occupied=True)
        del ring
        virt = contract("bceijk,ae->abcijk", t3[selection], fv)
        scatter_triples(r3, virt, selection, virtual_axis=1, occupied=False)
    _add_virtual_ladder(r3, integrals, t1, t3, half, include_bare=include_bare)


def _add_virtual_ladder(r3, integrals, t1, t3, half, *, include_bare):
    """Apply the particle ladder by flattening the contiguous virtual pair."""
    nvir, nocc = t1.shape
    pair_dim = nvir * nvir
    # Cyclically rotate a,e,f to e,f,a before a reshape. For C-contiguous
    # amplitudes, the reshape is a view and t3 never needs to be repacked.
    pairs = t3.reshape(pair_dim, -1) if t3.flags.c_contiguous else None
    work_shape = (nvir, nvir, max(nvir, nocc**3))
    for tile in virtual_slabs(nvir, work_shape, r3.dtype):
        block = virtual_ladder(integrals, t1, half, tile, include_bare=include_bare)
        matrix = block.reshape(-1, pair_dim)
        if pairs is not None:
            ladder = matrix @ pairs
            ladder *= 0.5
            ladder = ladder.reshape(-1, nvir, nvir, nocc, nocc, nocc)
            scatter_triples(
                r3,
                ladder.transpose(2, 0, 1, 3, 4, 5),
                tile,
                virtual_axis=1,
                occupied=False,
            )
        else:
            # A strided input may need packing. In that case tile the
            # uncontracted T3 spectator as well as the ladder output.
            for spectator in virtual_slabs(nvir, t3.shape[1:], r3.dtype):
                cols = t3[:, :, spectator].reshape(pair_dim, -1)
                ladder = matrix @ cols
                ladder *= 0.5
                ladder = ladder.reshape(
                    -1, nvir, spectator.stop - spectator.start, nocc, nocc, nocc
                ).transpose(2, 0, 1, 3, 4, 5)
                r3[spectator, tile] += ladder
                r3[tile, spectator] -= ladder.swapaxes(0, 1)
                r3[:, tile, spectator] -= ladder.swapaxes(0, 2)


def compute_rhs_t(f, v, t1, t2, t3, *, four_virtual=None):
    """Return factorized CCSDT right singles, doubles and triples residuals.

    Inputs use the same layouts as the direct CCSDT kernel. The Fock
    matrix and antisymmetrized integrals use occupied-first spin-orbital
    ordering and creation-first integral axes. Amplitudes/residuals
    are virtual-first and separately antisymmetric in each orbital group.
    A four_virtual callback supplies the bare integral action with
    transpose=False for both the doubles and triples.
    """
    t1, t2, t3 = amplitudes(t1, t2, t3)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    r1, r2 = _compute_ccsd_rhs_t(integrals.f, v, t1, t2, four_virtual=four_virtual)
    dtype = np.result_type(t1.dtype, integrals.dtype, r1.dtype, r2.dtype)
    r1 = r1.astype(dtype, copy=False)
    r2 = r2.astype(dtype, copy=False)
    r3 = np.zeros(t3.shape, dtype=dtype)
    if not r3.size:
        return r1, r2, r3

    include_bare = four_virtual is None
    dressed = DressedIntegrals(integrals, t1, include_vvvv=include_bare)
    x, y = triples_oovv(t3, integrals.block("oovv"))
    _add_lower_rank_corrections(r1, r2, t1, t3, x, y, dressed)
    _add_triples(r3, integrals, dressed, t1, t2, t3, x, y, include_bare=include_bare)
    if four_virtual is not None:
        r3 = add_right_four_virtual(r3, integrals, four_virtual, t1, t2, t3)
        r1 = r1.astype(r3.dtype, copy=False)
        r2 = r2.astype(r3.dtype, copy=False)
    return r1, r2, r3
