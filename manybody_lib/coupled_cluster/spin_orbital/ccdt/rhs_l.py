"""Left spin-orbital CCDT Lagrangian residuals."""

import numpy as np

from .._common import Integrals
from ..ccd.rhs_l import compute_rhs_l as _ccd_rhs_l
from ..ccsdt._contractions import add_terms
from ..ccsdt._four_virtual import without_four_virtual
from ._amplitudes import amplitudes
from ._four_virtual import add_triples_four_virtual
from ._terms import RESIDUAL_TERMS

_TRIPLES_WITHOUT_VVVV = without_four_virtual(RESIDUAL_TERMS["l3"])


def compute_rhs_l(f, v, t2, t3, l2, l3, *, four_virtual=None):
    """Return derivatives of the CCDT Lagrangian with respect to T2 and T3.

    Left and right amplitudes use the same virtual-first antisymmetric
    layout. Lambda enters algebraically. Supply v as a dense tensor or a
    mapping of MO blocks. The optional four_virtual callback applies the
    algebraic transpose of the bare pair action with transpose=True.
    """
    t2, t3, l2, l3 = amplitudes(t2, t3, left=(l2, l3))
    nvir, _, nocc, _ = t2.shape
    integrals = Integrals(f, v, nocc, nvir)
    r2 = _ccd_rhs_l(integrals.f, v, t2, l2, four_virtual=four_virtual)
    dtype = np.result_type(t2.dtype, integrals.dtype, r2.dtype)
    r2 = r2.astype(dtype, copy=False)
    r3 = np.zeros(l3.shape, dtype=dtype)
    arrays = {"t2": t2, "t3": t3, "l2": l2, "l3": l3}
    add_terms(r2, RESIDUAL_TERMS["l2"], arrays, integrals=integrals)
    if four_virtual is None:
        add_terms(r3, RESIDUAL_TERMS["l3"], arrays, integrals=integrals)
    else:
        add_terms(r3, _TRIPLES_WITHOUT_VVVV, arrays, integrals=integrals)
        r3 = add_triples_four_virtual(r3, integrals, four_virtual, l3, transpose=True)
        r2 = r2.astype(r3.dtype, copy=False)
    return r2, r3
