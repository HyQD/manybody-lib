"""Spin-orbital CCD right doubles residual and correlation energy."""

from opt_einsum import contract

from .._common import Integrals, doubles


def compute_correlation_energy(f, v, t2):
    """Evaluate the electronic CCD correlation energy.

    The Fock matrix and antisymmetrized integrals use occupied-first
    spin-orbital ordering and creation-first integral axes. The doubles
    amplitudes have shape (nvir, nvir, nocc, nocc) and enter algebraically
    for complex inputs. The oovv block is sufficient when v is a mapping.
    """
    (t2,) = doubles(t2)
    nvir, _, nocc, _ = t2.shape
    integrals = Integrals(f, v, nocc, nvir)
    return 0.25 * contract("ijab,abij->", integrals.block("oovv"), t2)


def _intermediates(integrals, t2, *, left=False):
    """F_ae, F_mi, W_mnij and W_mbej with the CCD amplitude restriction."""
    f, o, v = integrals.f, integrals.o, integrals.v
    oovv = integrals.block("oovv")
    f_ae = f[v, v] - 0.5 * contract("afmn,mnef->ae", t2, oovv)
    f_mi = f[o, o] + 0.5 * contract("efin,mnef->mi", t2, oovv)
    w_mnij = integrals.block("oooo") + 0.5 * contract("efij,mnef->mnij", t2, oovv)
    w_mbej = integrals.block("ovvo") - (1.0 if left else 0.5) * contract(
        "fbjn,mnef->mbej", t2, oovv
    )
    return oovv, f_ae, f_mi, w_mnij, w_mbej


def compute_rhs_t(f, v, t2, *, four_virtual=None):
    """Return the CCD right residual in (a,b,i,j) order.

    The Fock matrix and antisymmetrized integrals use occupied-first
    spin-orbital ordering. The creation axes of v come first. The
    doubles amplitudes are antisymmetric within each index pair.

    The optional four_virtual callback applies the bare four-virtual
    integral block. This routine multiplies the result by 1/2.
    """
    (t2,) = doubles(t2)
    nvir, _, nocc, _ = t2.shape
    integrals = Integrals(f, v, nocc, nvir)
    _, f_ae, f_mi, w_mnij, w_mbej = _intermediates(integrals, t2)

    virtual = contract("aeij,be->abij", t2, f_ae)
    occupied = contract("abim,mj->abij", t2, f_mi)
    mixed = contract("aeim,mbej->abij", t2, w_mbej)
    mixed = mixed - mixed.swapaxes(0, 1)

    # W_mnij contains the shared t2·v_oovv·t2 term from both ladders.
    return (
        integrals.block("vvoo")
        + 0.5 * integrals.four_virtual(t2, four_virtual)
        + 0.5 * contract("abmn,mnij->abij", t2, w_mnij)
        + (virtual - virtual.swapaxes(0, 1))
        - (occupied - occupied.swapaxes(2, 3))
        + (mixed - mixed.swapaxes(2, 3))
    )
