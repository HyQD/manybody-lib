"""Spin-orbital CCSD Lambda residuals in the Gauss–Stanton factorization."""

from opt_einsum import contract

from .._common import Integrals, amplitudes
from .rhs_t import _intermediates


def _w_mbij(integrals, t1, t2, tau, f_me, w_mnij, w_mbej_base):
    mixed = contract("mnie,bejn->mbij", integrals.block("ooov"), t2) + contract(
        "ei,mbej->mbij", t1, w_mbej_base
    )
    return (
        integrals.block("ovoo")
        - contract("me,beij->mbij", f_me, t2)
        - contract("bn,mnij->mbij", t1, w_mnij)
        + 0.5 * contract("mbef,efij->mbij", integrals.block("ovvv"), tau)
        + (mixed - mixed.swapaxes(2, 3))
    )


def compute_rhs_l(f, v, t1, t2, l1, l2, *, four_virtual=None):
    """Evaluate the CCSD Lagrangian derivatives with respect to T1 and T2.

    ``t1`` and ``l1`` have shape ``(nvir, nocc)``. The doubles have shape
    ``(nvir, nvir, nocc, nocc)`` and are antisymmetric within each index
    pair. Lambda amplitudes are independent of T and enter without complex
    conjugation. Return residuals in the corresponding amplitude layouts.

    ``f`` and ``v`` are the reference Fock matrix and antisymmetrized
    spin-orbital integrals with occupied orbitals first and creation axes
    first. An optional ``four_virtual`` action replaces the bare VVVV
    block. The left equations use its pair transpose, without conjugation.

    See Gauss and Stanton, J. Chem. Phys. 103, 3561 (1995), Tables II and III,
    doi:10.1063/1.470240.
    """
    t1, t2, l1, l2 = amplitudes(t1, t2, l1, l2)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    tau, f_ae, f_mi, f_me, w_mnij, w_mbej, w_mbej_base = _intermediates(
        integrals, t1, t2, left=True
    )
    oovv = integrals.block("oovv")
    vovv = integrals.block("vovv")
    w_amef = vovv - contract("an,nmef->amef", t1, oovv)
    w_mnie = integrals.block("ooov") + contract("fi,mnfe->mnie", t1, oovv)
    w_mbij = _w_mbij(integrals, t1, t2, tau, f_me, w_mnij, w_mbej_base)
    g_ae = -0.5 * contract("efmn,afmn->ae", t2, l2)
    g_mi = 0.5 * contract("efmn,efin->mi", t2, l2)

    # Apply W_{efab} to Lambda2 without assembling a dressed VVVV tensor.
    # Antisymmetry in e,f gives the factor of two on the T1 dressing.
    l2_t1 = contract("efij,fm->emij", l2, t1)
    l2_tau = contract("efij,efmn->mnij", l2, tau)
    ladder = (
        integrals.four_virtual(l2, four_virtual, transpose=True)
        - 2 * contract("emab,emij->abij", vovv, l2_t1)
        + 0.5 * contract("mnab,mnij->abij", oovv, l2_tau)
    )

    # Lambda2 · W_{efam}. Contract the ladder before the T1 factor and
    # absorb the e,f antisymmetrizer into the other two mixed terms.
    l2_w_abei = (
        contract("efim,efam->ai", l2, integrals.block("vvvo"))
        - 2 * contract("ni,na->ai", g_mi, f_me)
        + contract("afim,fm->ai", ladder, t1)
        + 0.5 * contract("nkim,nkam->ai", l2_tau, integrals.block("oovo"))
        - 2 * contract("efim,nfag,egnm->ai", l2, integrals.block("ovvv"), t2)
        + 2 * contract("fnim,nfam->ai", l2_t1, w_mbej_base)
    )
    singles = (
        f_me.T
        + contract("ei,ea->ai", l1, f_ae)
        - contract("am,im->ai", l1, f_mi)
        + contract("em,ieam->ai", l1, w_mbej)
        + 0.5 * l2_w_abei
        - 0.5 * contract("aemn,iemn->ai", l2, w_mbij)
        - contract("ef,eifa->ai", g_ae, w_amef)
        - contract("mn,mina->ai", g_mi, w_mnie)
    )

    virtual = (
        contract("aeij,eb->abij", l2, f_ae)
        - contract("am,ijmb->abij", l1, w_mnie)
        + contract("ijae,be->abij", oovv, g_ae)
    )
    occupied = (
        -contract("abim,jm->abij", l2, f_mi)
        + contract("ei,ejab->abij", l1, w_amef)
        - contract("imab,mj->abij", oovv, g_mi)
    )
    mixed = contract("aeim,jebm->abij", l2, w_mbej) + contract("ai,jb->abij", l1, f_me)
    mixed = mixed - mixed.swapaxes(0, 1)
    doubles = (
        oovv.transpose(2, 3, 0, 1)
        + 0.5 * ladder
        + 0.5 * contract("abmn,ijmn->abij", l2, w_mnij)
        + (virtual - virtual.swapaxes(0, 1))
        + (occupied - occupied.swapaxes(2, 3))
        + (mixed - mixed.swapaxes(2, 3))
    )
    return singles, doubles
