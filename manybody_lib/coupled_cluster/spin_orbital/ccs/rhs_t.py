"""Spin-orbital CCS right singles residual and correlation energy."""

from opt_einsum import contract

from .._common import Integrals, singles


def compute_correlation_energy(f, v, t1):
    """Evaluate the electronic CCS correlation energy.

    The Fock matrix and antisymmetrized integrals use occupied-first
    spin-orbital ordering and creation-first integral axes. The singles
    amplitudes have shape (nvir, nocc) and enter algebraically for
    complex inputs. The oovv block is sufficient when v is a mapping.
    """
    (t1,) = singles(t1)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    return (
        contract("ia,ai->", integrals.f[integrals.o, integrals.v], t1)
        + 0.5 * contract("ijab,ai,bj->", integrals.block("oovv"), t1, t1)
    )


def _one_body_intermediates(integrals, t1):
    """Form the occupied–virtual block and the two base diagonal blocks."""
    occupied, virtual = integrals.o, integrals.v
    fock = integrals.f
    f_me = fock[occupied, virtual] + contract(
        "fn,mnef->me", t1, integrals.block("oovv")
    )
    f_ae = fock[virtual, virtual] - contract("fm,maef->ae", t1, integrals.block("ovvv"))
    f_mi = fock[occupied, occupied] + contract(
        "en,mnie->mi", t1, integrals.block("ooov")
    )
    return f_me, f_ae, f_mi


def compute_rhs_t(f, v, t1):
    """Return the CCS right residual in virtual–occupied order.

    The Fock matrix and antisymmetrized physicists' integrals have
    occupied-first spin-orbital ordering and creation indices first.
    The singles amplitudes and residual have shape (nvir, nocc).
    The integral blocks ooov, oovv, ovov, and ovvv suffice.
    """
    (t1,) = singles(t1)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    f_me, f_ae, f_mi = _one_body_intermediates(integrals, t1)
    # The two tilded one-body dressings each contribute half of
    # -T1 F_me T1 to the right equation.
    return (
        integrals.f[integrals.v, integrals.o]
        + f_ae @ t1
        - t1 @ (f_mi + f_me @ t1)
        - contract("em,maie->ai", t1, integrals.block("ovov"))
    )
