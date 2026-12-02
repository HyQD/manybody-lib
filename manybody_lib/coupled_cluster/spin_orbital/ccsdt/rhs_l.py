"""Spin-orbital CCSDT left Lagrangian residuals."""

import numpy as np

from .._common import Integrals
from ..ccsd.rhs_l import compute_rhs_l as _ccsd_rhs_l
from ._amplitudes import amplitudes
from ._contractions import add_terms
from ._four_virtual import add_left_four_virtual, without_four_virtual
from ._terms import RESIDUAL_TERMS

_LEFT_WITHOUT_VVVV = {
    key: without_four_virtual(RESIDUAL_TERMS[key]) for key in ("l1", "l2", "l3")
}


def compute_rhs_l(f, v, t1, t2, t3, l1, l2, l3, *, four_virtual=None):
    """Return the CCSDT Lagrangian derivatives with respect to T1, T2 and T3.

    All amplitudes and residuals have virtual-first axes (a,i),
    (a,b,i,j) or (a,b,c,i,j,k), with separate antisymmetry within
    each orbital group. The Fock matrix and integrals use occupied-first
    spin-orbital ordering and creation-first integral axes. Supply v
    as a dense antisymmetrized tensor or a mapping of its MO blocks.
    Lambda amplitudes are independent of T and enter algebraically.

    Supply four_virtual to replace the bare four-virtual MO block.
    The left equations pass transpose=True to the doubles-layout
    callback. Each triples slice contributes to all three residuals.
    """
    t1, t2, t3, l1, l2, l3 = amplitudes(t1, t2, t3, left=(l1, l2, l3))
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    r1, r2 = _ccsd_rhs_l(integrals.f, v, t1, t2, l1, l2, four_virtual=four_virtual)
    dtype = np.result_type(t1.dtype, integrals.dtype, r1.dtype, r2.dtype)
    r1 = r1.astype(dtype, copy=False)
    r2 = r2.astype(dtype, copy=False)
    r3 = np.zeros(l3.shape, dtype=dtype)
    arrays = {"t1": t1, "t2": t2, "t3": t3, "l1": l1, "l2": l2, "l3": l3}
    terms = RESIDUAL_TERMS if four_virtual is None else _LEFT_WITHOUT_VVVV
    add_terms(r1, terms["l1"], arrays, integrals=integrals)
    add_terms(r2, terms["l2"], arrays, integrals=integrals)
    add_terms(r3, terms["l3"], arrays, integrals=integrals)
    if four_virtual is not None:
        return add_left_four_virtual((r1, r2, r3), integrals, four_virtual, t1, t2, l3)
    return r1, r2, r3
