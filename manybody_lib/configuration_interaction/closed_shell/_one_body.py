"""Shared direct contractions for the closed-shell projected one-body action."""

from __future__ import annotations

from itertools import permutations

import numpy as np


_S3 = tuple(permutations(range(3)))


def _numeric_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain real or complex numeric values")
    return array


def _scalar(value, name):
    array = _numeric_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    return array


def _add_columns2(out, term):
    """Accumulate a simultaneous exchange of the two (a, i) columns."""
    out += term
    out += term.transpose(1, 0, 3, 2)


def _add_columns3(out, term):
    """Accumulate an action on each of the three (a, i) columns."""
    out += term
    out += term.transpose(1, 0, 2, 4, 3, 5)
    out += term.transpose(2, 1, 0, 5, 4, 3)


def _project_triples_inplace(sigma):
    """Remove the occupied-permutation null component, preserving dtype.

    Simultaneous column symmetry is already guaranteed by the contractions
    for column-symmetric amplitudes. The independent occupied-permutation
    average is the Matthews triples null component.
    """
    null = np.array(sigma, copy=True)
    for permutation in _S3[1:]:
        null += sigma.transpose((0, 1, 2) + tuple(3 + p for p in permutation))
    null /= 6.0
    sigma -= null


def _scaled_component(a0, amplitude, dtype):
    if a0 == 0:
        return np.zeros_like(amplitude, dtype=dtype)
    return np.multiply(a0, amplitude, dtype=dtype)


def compute_one_body_sigma_core(
    A,
    c0,
    amplitudes,
    occupied,
    virtual,
    *,
    a0=None,
):
    """Evaluate the right action for one specified list of excitation ranks.

    Operator grades outside the retained ranks do not contribute. No
    two-electron tensor or amplitude arrays for absent ranks are allocated.
    """
    if not isinstance(occupied, slice) or not isinstance(virtual, slice):
        raise TypeError("occupied and virtual must be slices")
    A = _numeric_array(A, "A")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square rank-two array")
    norb = A.shape[0]
    o_indices = range(*occupied.indices(norb))
    v_indices = range(*virtual.indices(norb))
    nocc, nvir = len(o_indices), len(v_indices)
    if any(index in v_indices for index in o_indices):
        raise ValueError("occupied and virtual slices must be disjoint")
    c0 = _scalar(c0, "c0")
    c = {}
    for rank, values in amplitudes:
        values = _numeric_array(values, f"c{rank}")
        expected = (nvir,) * rank + (nocc,) * rank
        if values.shape != expected:
            raise ValueError(f"c{rank} must have shape {expected}")
        c[rank] = values

    if a0 is not None:
        a0 = _scalar(a0, "a0")
    # At least double-precision arithmetic, without requiring complex
    # storage when all inputs are real. Cast the small one-body operator
    # rather than unconditionally allocating a copy of large c3 arrays.
    inputs = (A, c0, *c.values())
    if a0 is not None:
        inputs += (a0,)
    dtype = np.result_type(np.float64, *inputs)
    A = np.asarray(A, dtype=dtype)
    c0 = np.asarray(c0, dtype=dtype)[()]
    o, v = occupied, virtual
    oo, ov, vo, vv = A[o, o], A[o, v], A[v, o], A[v, v]
    if a0 is None:
        a0 = 2 * np.trace(oo)
    a0 = np.asarray(a0, dtype=dtype)[()]
    c1, c2, c3 = c.get(1), c.get(2), c.get(3)

    # The orbital connection often has exactly zero oo/vv blocks.
    # Detect zero blocks once and omit their large rank-preserving
    # contractions instead of forming arrays of products with zero.
    has_oo, has_ov, has_vo, has_vv = (bool(np.any(block)) for block in (oo, ov, vo, vv))

    sigma0 = a0 * c0
    result = []

    if c1 is not None:
        if has_ov:
            sigma0 += 2 * np.einsum("ia,ai->", ov, c1, optimize=True)
        sigma1 = _scaled_component(a0, c1, dtype)
        if has_vo:
            sigma1 += c0 * vo
        if has_vv:
            sigma1 += vv @ c1
        if has_oo:
            sigma1 -= c1 @ oo
        if c2 is not None and has_ov:
            sigma1 += 2 * np.einsum("jb,abij->ai", ov, c2, optimize=True)
            sigma1 -= np.einsum("jb,abji->ai", ov, c2, optimize=True)
        result.append(sigma1)

    if c2 is not None:
        sigma2 = _scaled_component(a0, c2, dtype)
        # A_N conserves the excitation rank in its oo/vv blocks.
        # A_vo connects lower to higher rank; A_ov connects in reverse.
        # Exploit simultaneous-column symmetry of the target amplitudes.
        if has_vv:
            _add_columns2(sigma2, np.einsum("ac,cbij->abij", vv, c2, optimize=True))
        if has_oo:
            _add_columns2(sigma2, np.einsum("ki,abkj->abij", -oo, c2, optimize=True))
        if c1 is not None and has_vo:
            _add_columns2(sigma2, np.einsum("ai,bj->abij", vo, c1))
        if c3 is not None and has_ov:
            sigma2 += 2 * np.einsum("kc,abcijk->abij", ov, c3, optimize=True)
            _add_columns2(sigma2, np.einsum("kc,abcikj->abij", -ov, c3, optimize=True))
        result.append(sigma2)

    if c3 is not None:
        # The unprojected sum of the three column actions is a valid
        # redundant triples representative. Project once at the end
        # to recover the Moore--Penrose gauge used by compute_sigma.
        sigma3 = _scaled_component(a0, c3, dtype)
        if has_vv:
            _add_columns3(sigma3, np.einsum("ad,dbcijk->abcijk", vv, c3, optimize=True))
        if has_oo:
            _add_columns3(
                sigma3, np.einsum("li,abcljk->abcijk", -oo, c3, optimize=True)
            )
        if c2 is not None and has_vo:
            _add_columns3(sigma3, np.einsum("ai,bcjk->abcijk", vo, c2))
        if a0 != 0 or has_vv or has_oo or (c2 is not None and has_vo):
            _project_triples_inplace(sigma3)
        result.append(sigma3)

    return (np.asarray(sigma0, dtype=dtype)[()], *result)
