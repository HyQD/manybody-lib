"""Left spin-orbital coupled-cluster doubles residual."""

from opt_einsum import contract

from .._common import Integrals, doubles
from .rhs_t import _intermediates


def compute_rhs_l(f, v, t2, l2, *, four_virtual=None):
    """Return the CCD Lagrangian derivative in (a,b,i,j) order.

    The Fock matrix and antisymmetrized integrals use occupied-first
    spin-orbital ordering and creation-first integral axes. Lambda
    amplitudes are algebraically independent of T and use the same
    antisymmetric (a,b,i,j) storage convention.

    The optional four_virtual callback applies the bare integral
    block with its index pairs transposed. It uses the algebraic
    transpose for complex data.
    """
    t2, l2 = doubles(t2, l2)
    nvir, _, nocc, _ = t2.shape
    integrals = Integrals(f, v, nocc, nvir)
    oovv, f_ae, f_mi, w_mnij, w_mbej = _intermediates(integrals, t2, left=True)

    g_ae = -0.5 * contract("efmn,afmn->ae", t2, l2)
    g_mi = 0.5 * contract("efmn,efin->mi", t2, l2)
    virtual = contract("aeij,eb->abij", l2, f_ae) + contract(
        "ijae,be->abij", oovv, g_ae
    )
    occupied = contract("abim,jm->abij", l2, f_mi) + contract(
        "imab,mj->abij", oovv, g_mi
    )
    mixed = contract("aeim,jebm->abij", l2, w_mbej)
    mixed = mixed - mixed.swapaxes(0, 1)

    # Contract over e,f first to avoid assembling the dressed W_efab.
    l2_t2 = contract("efij,efmn->mnij", l2, t2)
    return (
        oovv.transpose(2, 3, 0, 1)
        + 0.5 * integrals.four_virtual(l2, four_virtual, transpose=True)
        + 0.25 * contract("mnab,mnij->abij", oovv, l2_t2)
        + 0.5 * contract("abmn,ijmn->abij", l2, w_mnij)
        + (virtual - virtual.swapaxes(0, 1))
        - (occupied - occupied.swapaxes(2, 3))
        + (mixed - mixed.swapaxes(2, 3))
    )
