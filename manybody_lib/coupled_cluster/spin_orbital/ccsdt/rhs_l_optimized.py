"""Factorized left residuals for spin-orbital CCSDT."""

import numpy as np

from .._common import Integrals
from ..ccsd.rhs_l import compute_rhs_l as _ccsd_rhs_l
from ._amplitudes import amplitudes
from ._four_virtual import add_left_four_virtual
from ._rhs_l_linear import add_triples_linear_left
from ._rhs_l_source import add_source_left
from ._rhs_t_intermediates import triples_oovv


def compute_rhs_l(f, v, t1, t2, t3, l1, l2, l3, *, four_virtual=None):
    """Return the left singles, doubles, and triples Lagrangian residuals.

    This factorized evaluation accepts the same virtual-first amplitudes,
    occupied-first Fock matrix, and dense or blocked antisymmetrized
    integrals as the reference CCSDT kernel. Independent complex left
    amplitudes and the optional four-virtual callback enter algebraically.
    The callback receives transpose=True.
    """
    t1, t2, t3, l1, l2, l3 = amplitudes(t1, t2, t3, left=(l1, l2, l3))
    nvir, nocc = t1.shape
    integrals = Integrals(f, v, nocc, nvir)
    r1, r2 = _ccsd_rhs_l(integrals.f, v, t1, t2, l1, l2, four_virtual=four_virtual)
    dtype = np.result_type(t1.dtype, integrals.dtype, r1.dtype, r2.dtype)
    residuals = (
        r1.astype(dtype, copy=False),
        r2.astype(dtype, copy=False),
        np.zeros(t3.shape, dtype=dtype),
    )
    if not t3.size:
        return residuals

    include_vvvv = four_virtual is None
    crossed = triples_oovv(t3, integrals.block("oovv"))
    add_source_left(
        residuals,
        integrals,
        include_vvvv=include_vvvv,
        t1=t1,
        t2=t2,
        t3=t3,
        l1=l1,
        l2=l2,
        l3=l3,
        crossed=crossed,
    )
    add_triples_linear_left(
        residuals,
        integrals,
        include_vvvv=include_vvvv,
        t1=t1,
        t2=t2,
        t3=t3,
        l3=l3,
        crossed=crossed,
    )
    if not include_vvvv:
        return add_left_four_virtual(residuals, integrals, four_virtual, t1, t2, l3)
    return residuals
