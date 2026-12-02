"""Spin-orbital CCSDT correlation energy and right residuals."""

import numpy as np

from .._common import Integrals
from .._common import amplitudes as _ccsd_amplitudes
from ..ccsd.rhs_t import compute_correlation_energy as _ccsd_correlation_energy
from ..ccsd.rhs_t import compute_rhs_t as _ccsd_rhs_t
from ._amplitudes import _triples, amplitudes
from ._contractions import add_terms
from ._four_virtual import add_right_four_virtual, without_four_virtual
from ._terms import RESIDUAL_TERMS

_RIGHT_WITHOUT_VVVV = {
    key: without_four_virtual(RESIDUAL_TERMS[key]) for key in ("t1", "t2", "t3")
}


def compute_correlation_energy(f, v, t1, t2, t3=None):
    """Return the electronic CCSDT correlation energy.

    A two-body Hamiltonian gives the same energy expression as CCSD
    because it cannot connect triples directly to the reference.
    Optional t3 is checked for shape and numeric dtype.
    """
    if t3 is not None:
        t1, t2 = _ccsd_amplitudes(t1, t2)
        _triples(t3, t1.shape, "t3")
    return _ccsd_correlation_energy(f, v, t1, t2)


def compute_rhs_t(f, v, t1, t2, t3, *, four_virtual=None):
    """Return the right singles, doubles and triples residuals.

    Amplitudes are virtual-first, with axes (a,i), (a,b,i,j) and
    (a,b,c,i,j,k). Each occupied and virtual group is antisymmetric.
    The Fock matrix and antisymmetrized integrals use occupied-first
    spin-orbital ordering and creation-first integral axes. Supply v
    as a dense tensor or as a mapping of occupied/virtual MO blocks.
    Complex amplitudes enter algebraically.

    Supply four_virtual to replace the bare four-virtual MO block.
    The callback receives a doubles-layout (a,b,i,j) pair tensor and
    transpose=False, and returns the bare integral action with the same
    shape. The triples terms use slices at fixed virtual and occupied
    spectators.
    """
    t1, t2, t3 = amplitudes(t1, t2, t3)
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    r1, r2 = _ccsd_rhs_t(integrals.f, v, t1, t2, four_virtual=four_virtual)
    dtype = np.result_type(t1.dtype, integrals.dtype, r1.dtype, r2.dtype)
    r1 = r1.astype(dtype, copy=False)
    r2 = r2.astype(dtype, copy=False)
    r3 = np.zeros(t3.shape, dtype=dtype)
    arrays = {"t1": t1, "t2": t2, "t3": t3}
    terms = RESIDUAL_TERMS if four_virtual is None else _RIGHT_WITHOUT_VVVV
    add_terms(r1, terms["t1"], arrays, integrals=integrals)
    add_terms(r2, terms["t2"], arrays, integrals=integrals)
    add_terms(r3, terms["t3"], arrays, integrals=integrals)
    if four_virtual is not None:
        r3 = add_right_four_virtual(r3, integrals, four_virtual, t1, t2, t3)
        r1 = r1.astype(r3.dtype, copy=False)
        r2 = r2.astype(r3.dtype, copy=False)
    return r1, r2, r3
