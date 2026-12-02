"""Spin-orbital CCSD correlation energy and right residuals."""

from opt_einsum import contract

from .._common import Integrals, amplitudes, tau as effective_doubles


def _intermediates(integrals, t1, t2, *, left=False):
    """Build the shared Gauss–Stanton Table III one- and two-body blocks.

    Return tau, F_ae, F_mi, F_me, W_mnij, W_mbej, and the left-only
    base v_mbej - t2.v_oovv. W_mnij includes the repeated ladder
    contribution from W_abef when used in the right equations.
    """
    o, v = integrals.o, integrals.v
    f = integrals.f
    f_ov = f[o, v]
    v_oovv = integrals.block("oovv")

    tau = effective_doubles(t1, t2)
    tau_tilde = 0.5 * (t2 + tau)

    f_me = f_ov + contract("fn,mnef->me", t1, v_oovv)
    f_ae = (
        f[v, v]
        - 0.5 * contract("me,am->ae", f_ov, t1)
        + contract("fm,amef->ae", t1, integrals.block("vovv"))
        - 0.5 * contract("afmn,mnef->ae", tau_tilde, v_oovv)
    )
    f_mi = (
        f[o, o]
        + 0.5 * contract("me,ei->mi", f_ov, t1)
        + contract("en,mnie->mi", t1, integrals.block("ooov"))
        + 0.5 * contract("efin,mnef->mi", tau_tilde, v_oovv)
    )
    if left:
        f_ae = f_ae - 0.5 * contract("am,me->ae", t1, f_me)
        f_mi = f_mi + 0.5 * contract("ei,me->mi", t1, f_me)

    occupied_dressing = contract("ej,mnie->mnij", t1, integrals.block("ooov"))
    w_mnij = (
        integrals.block("oooo")
        + occupied_dressing
        - occupied_dressing.swapaxes(2, 3)
        + 0.5 * contract("efij,mnef->mnij", tau, v_oovv)
    )

    w_mbej_base = integrals.block("ovvo") - (1.0 if left else 0.5) * contract(
        "fbjn,mnef->mbej", t2, v_oovv
    )
    w_mbej = (
        w_mbej_base
        + contract("fj,mbef->mbej", t1, integrals.block("ovvv"))
        - contract("bn,mnej->mbej", t1, integrals.block("oovo"))
        - contract("fj,bn,mnef->mbej", t1, t1, v_oovv)
    )
    return tau, f_ae, f_mi, f_me, w_mnij, w_mbej, w_mbej_base if left else None


def compute_correlation_energy(f, v, t1, t2):
    """Evaluate the electronic CCSD correlation energy.

    The Fock matrix and antisymmetrized creation-first integrals use
    occupied-first spin-orbital ordering. Amplitude axes are (a,i)
    and (a,b,i,j). Products are algebraic for complex inputs.
    """
    t1, t2 = amplitudes(t1, t2)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    v_oovv = integrals.block("oovv")
    return (
        contract("ia,ai->", integrals.f[integrals.o, integrals.v], t1)
        + 0.25 * contract("ijab,abij->", v_oovv, t2)
        + 0.5 * contract("ijab,ai,bj->", v_oovv, t1, t1)
    )


def compute_rhs_t(f, v, t1, t2, *, four_virtual=None):
    """Return the CCSD right singles and doubles residuals.

    The outputs are the projections of the similarity-transformed
    normal-ordered Hamiltonian, in the input amplitude ordering
    (a,i) and (a,b,i,j). The doubles amplitudes are antisymmetric
    within each orbital pair. Supply the bare four-virtual action through
    four_virtual when the corresponding MO integral block is absent.
    The singles- and tau-dressed contributions use contracted
    intermediates with at least one occupied orbital index.
    """
    t1, t2 = amplitudes(t1, t2)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    tau, f_ae, f_mi, f_me, w_mnij, w_mbej, _ = _intermediates(integrals, t1, t2)

    v_ooov = integrals.block("ooov")
    v_vovv = integrals.block("vovv")
    r1 = (
        integrals.f[integrals.v, integrals.o]
        + contract("ae,ei->ai", f_ae, t1)
        - contract("am,mi->ai", t1, f_mi)
        + contract("me,aeim->ai", f_me, t2)
        + contract("em,amie->ai", t1, integrals.block("voov"))
        - 0.5 * contract("aemn,mnie->ai", t2, v_ooov)
        + 0.5 * contract("amef,efim->ai", v_vovv, t2)
    )

    # Bare particle ladder. The provider applies the pair contraction
    # with no factor of 1/2, so the doubles equation supplies its weight.
    r2 = integrals.block("vvoo") + 0.5 * integrals.four_virtual(tau, four_virtual)

    term = contract("aeij,be->abij", t2, f_ae - 0.5 * contract("bm,me->be", t1, f_me))
    r2 = r2 + term - term.swapaxes(0, 1)

    term = contract("abim,mj->abij", t2, f_mi + 0.5 * contract("ej,me->mj", t1, f_me))
    r2 = r2 - term + term.swapaxes(2, 3)

    # The shared tau-v-tau contribution from both ladders is in W_mnij.
    r2 = r2 + 0.5 * contract("abmn,mnij->abij", tau, w_mnij)

    # Apply the occupied-index dressing before forming any output pair.
    # Contracting the ef pair first avoids materializing W_abef.
    term = contract("bm,amij->abij", t1, contract("amef,efij->amij", v_vovv, tau))
    r2 = r2 - 0.5 * (term - term.swapaxes(0, 1))

    term = contract("aeim,mbej->abij", t2, w_mbej) - contract(
        "ei,am,mbej->abij", t1, t1, integrals.block("ovvo")
    )
    term = term - term.swapaxes(0, 1)
    r2 = r2 + term - term.swapaxes(2, 3)

    term = contract("abej,ei->abij", integrals.block("vvvo"), t1)
    r2 = r2 + term - term.swapaxes(2, 3)
    term = contract("am,mbij->abij", t1, integrals.block("ovoo"))
    r2 = r2 - term + term.swapaxes(0, 1)

    return r1, r2
