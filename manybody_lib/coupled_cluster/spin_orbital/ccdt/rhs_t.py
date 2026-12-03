"""Spin-orbital CCDT correlation energy and right residuals."""

import numpy as np

from .._common import Integrals, doubles
from ..ccd.rhs_t import compute_correlation_energy as _ccd_correlation_energy
from ..ccd.rhs_t import compute_rhs_t as _ccd_rhs_t
from ..ccsdt._amplitudes import _triples
from ..ccsdt._contractions import add_terms
from ..ccsdt._four_virtual import without_four_virtual
from ._amplitudes import amplitudes
from ._four_virtual import add_triples_four_virtual
from ._terms import RESIDUAL_TERMS

_TRIPLES_WITHOUT_VVVV = without_four_virtual(RESIDUAL_TERMS["t3"])


def compute_correlation_energy(f, v, t2, t3=None):
    """Return the electronic correlation energy for a two-body Hamiltonian.

    The reference projection couples directly to doubles. An optional
    triples tensor is checked for shape and numeric dtype.
    """
    if t3 is not None:
        (t2,) = doubles(t2)
        _triples(t3, t2.shape[::2], "t3")
    return _ccd_correlation_energy(f, v, t2)


def compute_rhs_t(f, v, t2, t3, *, four_virtual=None):
    """Return the right doubles and triples residuals as (r2, r3).

    Amplitude axes are (a,b,i,j) and (a,b,c,i,j,k), antisymmetric within
    each virtual or occupied group. Use occupied-first Fock and
    antisymmetrized physicists' integrals. Supply v as a dense tensor or
    a mapping of MO blocks. The optional four_virtual callback receives
    doubles-layout pair tensors with transpose=False.
    """
    t2, t3 = amplitudes(t2, t3)
    nvir, _, nocc, _ = t2.shape
    integrals = Integrals(f, v, nocc, nvir)
    r2 = _ccd_rhs_t(integrals.f, v, t2, four_virtual=four_virtual)
    dtype = np.result_type(t2.dtype, integrals.dtype, r2.dtype)
    r2 = r2.astype(dtype, copy=False)
    r3 = np.zeros(t3.shape, dtype=dtype)
    arrays = {"t2": t2, "t3": t3}
    add_terms(r2, RESIDUAL_TERMS["t2"], arrays, integrals=integrals)
    if four_virtual is None:
        add_terms(r3, RESIDUAL_TERMS["t3"], arrays, integrals=integrals)
    else:
        add_terms(r3, _TRIPLES_WITHOUT_VVVV, arrays, integrals=integrals)
        r3 = add_triples_four_virtual(r3, integrals, four_virtual, t3)
        r2 = r2.astype(r3.dtype, copy=False)
    return r2, r3
