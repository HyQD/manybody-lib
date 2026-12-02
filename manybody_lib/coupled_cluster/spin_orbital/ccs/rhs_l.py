"""Spin-orbital CCS Lambda singles residual."""

from opt_einsum import contract

from .._common import Integrals, singles
from .rhs_t import _one_body_intermediates


def compute_rhs_l(f, v, t1, l1):
    """Return the CCS Lagrangian derivative with respect to T1.

    All singles arrays have shape (nvir, nocc). The independent left
    amplitudes enter algebraically. The Fock matrix and antisymmetrized
    physicists' integrals use occupied-first ordering, with creation
    indices first. The blocks ooov, oovv, ovov, and ovvv suffice.
    """
    t1, l1 = singles(t1, l1)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    f_me, f_ae, f_mi = _one_body_intermediates(integrals, t1)

    occupied_product = t1.T @ l1
    virtual_product = l1 @ t1.T
    # Contract the left amplitudes into the mixed H-bar terms first.
    # The transposes below are algebraic, also for complex amplitudes.
    return (
        f_me.T
        + f_ae.T @ l1
        - f_me.T @ occupied_product
        - l1 @ (f_mi + f_me @ t1).T
        - contract("em,iema->ai", l1, integrals.block("ovov"))
        + contract("ef,ieaf->ai", virtual_product, integrals.block("ovvv"))
        + contract("nm,inma->ai", occupied_product, integrals.block("ooov"))
        - contract("nf,inaf->ai", occupied_product @ t1.T, integrals.block("oovv"))
    )
