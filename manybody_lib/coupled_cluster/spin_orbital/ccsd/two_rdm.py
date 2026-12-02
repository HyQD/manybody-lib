"""Fixed-orbital spin-orbital CCSD two-particle density matrix."""

import numpy as np

from .._common import amplitudes, tau
from .._rdm import fill_pair_exchanges, fill_virtual_block, restore_reference
from .one_rdm import _normal_one_rdm


def _fill_normal_blocks(
    density,
    t1,
    t2,
    l1,
    l2,
    gamma,
    occupied_doubles,
    virtual_doubles,
    *,
    pair_exchanges=True,
):
    """Evaluate the nine blocks independent under the pair antisymmetries."""
    nvir, nocc = t1.shape
    o = slice(0, nocc)
    v = slice(nocc, nocc + nvir)
    effective_doubles = tau(t1, t2)

    density[o, o, o, o] = 0.5 * np.einsum(
        "efij,efkl->ijkl", effective_doubles, l2, optimize=True
    )
    density[o, v, o, o] = np.einsum("ei,aekl->iakl", t1, l2, optimize=True)
    density[v, v, o, o] = l2
    density[v, v, o, v] = -np.einsum("abmk,cm->abkc", l2, t1, optimize=True)

    # The shared Lambda_2 T_2 mixed contraction has axes (i, a, k, c).
    mixed = np.einsum("aekm,ceim->iakc", l2, t2, optimize=True)
    ij_kc = density[o, o, o, v]
    ij_kc[:] = np.einsum("ijkm,cm->ijkc", density[o, o, o, o], t1, optimize=True)
    ij_kc -= np.einsum("ecij,ek->ijkc", effective_doubles, l1, optimize=True)
    exchange = np.einsum("ifkc,fj->ijkc", mixed, t1, optimize=True)
    exchange += np.einsum("ik,cj->ijkc", occupied_doubles, t1)
    ij_kc += exchange
    ij_kc -= exchange.swapaxes(0, 1)

    ia_cd = density[o, v, v, v]
    ia_cd[:] = -np.einsum("cdmi,am->iacd", effective_doubles, l1, optimize=True)
    ia_cd += 0.5 * np.einsum(
        "iamn,cdmn->iacd", density[o, v, o, o], effective_doubles, optimize=True
    )
    exchange = np.einsum("iamc,dm->iacd", mixed, t1, optimize=True)
    exchange -= np.einsum("di,ac->iacd", t1, virtual_doubles)
    ia_cd += exchange
    ia_cd -= exchange.swapaxes(2, 3)

    ia_kc = density[o, v, o, v]
    ia_kc[:] = np.einsum("aekm,cm,ei->iakc", l2, t1, t1, optimize=True)
    ia_kc -= mixed
    ia_kc -= np.einsum("ak,ci->iakc", l1, t1)

    ij_cd = density[o, o, v, v]
    ij_cd[:] = effective_doubles.transpose(2, 3, 0, 1)
    ij_cd += 0.5 * np.einsum(
        "ijmn,cdmn->ijcd", density[o, o, o, o], effective_doubles, optimize=True
    )
    exchange = np.einsum("im,cdmj->ijcd", gamma[o, o], effective_doubles, optimize=True)
    ij_cd += exchange
    ij_cd -= exchange.swapaxes(0, 1)
    exchange = np.einsum("ec,edij->ijcd", gamma[v, v], effective_doubles, optimize=True)
    ij_cd -= exchange
    ij_cd += exchange.swapaxes(2, 3)

    dressed_doubles = 2 * np.einsum("ei,cm->ceim", t1, t1)
    dressed_doubles += t2.swapaxes(2, 3)
    exchange = -0.5 * np.einsum(
        "ceim,jemd->ijcd", dressed_doubles, mixed, optimize=True
    )
    singles_contraction = np.einsum("ceim,em->ic", dressed_doubles, l1, optimize=True)
    exchange -= np.einsum("ic,dj->ijcd", singles_contraction, t1)
    exchange += 3 * np.einsum("ci,jd->ijcd", t1, (t1.T @ l1) @ t1.T)
    ij_cd += exchange
    ij_cd -= exchange.swapaxes(0, 1)
    ij_cd -= exchange.swapaxes(2, 3)
    ij_cd += exchange.transpose(1, 0, 3, 2)

    fill_virtual_block(density, effective_doubles, l2)
    if pair_exchanges:
        fill_pair_exchanges(density, o, v)


def compute_two_rdm(t1, t2, l1, l2, *, normal_ordered=False):
    """Return the CCSD expectation of a_p^dagger a_q^dagger a_s a_r.

    The output axes are (p, q, r, s), with occupied orbitals before
    virtual orbitals. Singles have shape (nvir, nocc), doubles
    (nvir, nvir, nocc, nocc). No amplitude is conjugated. The full density
    is returned by default, including the reference terms.
    """
    t1, t2, l1, l2 = amplitudes(t1, t2, l1, l2)
    nvir, nocc = t1.shape
    gamma, occupied_doubles, virtual_doubles = _normal_one_rdm(t1, t2, l1, l2)
    density = np.empty((nocc + nvir,) * 4, dtype=t1.dtype)
    _fill_normal_blocks(
        density, t1, t2, l1, l2, gamma, occupied_doubles, virtual_doubles
    )
    if not normal_ordered:
        restore_reference(density, gamma, nocc)
    return density
