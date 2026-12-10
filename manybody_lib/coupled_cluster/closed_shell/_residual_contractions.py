"""Evaluate original-integral residual terms with cached contraction paths."""

from functools import cache

import numpy as np

from ._common import validate_fock, validate_integrals
from ._contractions import add_terms
from ._prepared_residual import PreparedResidualIntegrals


# These RCCSD contractions put u_ovvv into (0, 1, 3, 2) order before
# flattening it for a matrix product. Other contractions keep the usual block.
_PACKED_OVVV_CONTRACTIONS = frozenset((
    "aj,mbae->mbje",
    "ac,di,ej,cbde->abij",
    "ai,cj,mbac->mbij",
    "bcid,ce,fd,ebfa->ai",
))


@cache
def _use_packed_ovvv(terms):
    return tuple(
        (numerator, denominator, subscripts, (*names[:-1], "u_ovvv_packed"))
        if subscripts in _PACKED_OVVV_CONTRACTIONS and names[-1] == "u_ovvv"
        else (numerator, denominator, subscripts, names)
        for numerator, denominator, subscripts, names in terms
    )


@cache
def _shared_intermediates(right_definitions, left_definitions):
    """Keep identical intermediate definitions with identical dependencies."""
    right = {name: (spaces, terms) for name, spaces, terms in right_definitions}
    names = right.keys() | {name for name, _, _ in left_definitions}
    shared = {}
    for name, spaces, terms in left_definitions:
        if right.get(name) == (spaces, terms) and all(
            operand not in names or operand in shared
            for term in terms
            for operand in term[3]
        ):
            shared[name] = None
    return tuple(shared)


class ResidualContractions:
    """Contract original Fock and spatial-integral blocks with active amplitudes."""

    def __init__(self, f, u, **amplitudes):
        # The validated amplitude arrays have virtual-first, occupied-last axes.
        shape = next(iter(amplitudes.values())).shape
        nvir, nocc = shape[0], shape[-1]
        self._prepared = u if isinstance(u, PreparedResidualIntegrals) else None
        if self._prepared is None:
            f, u = validate_integrals(f, u, nvir, nocc)
            u_dtype = u.dtype
            self._ladder = None
        else:
            if (nocc, nvir) != (u._nocc, u._ladder.nvir):
                raise ValueError("prepared integrals and amplitudes have different orbital spaces")
            f = validate_fock(f, nocc + nvir)
            u_dtype = u._dtype
            self._ladder = u._ladder
        self._integrals = {"f": f, "u": u}
        self._sizes = {"o": nocc, "v": nvir}
        self._slices = {"o": slice(0, nocc), "v": slice(nocc, nocc + nvir)}
        self._operands = amplitudes
        self._amplitude_dtypes = tuple((name, data.dtype) for name, data in amplitudes.items())
        self._dtype = np.result_type(f, u_dtype, *amplitudes.values())

    def _operand(self, name):
        if name not in self._operands:
            source, block = name.split("_", 1)
            if source == "u" and self._prepared is not None:
                self._operands[name] = self._prepared._blocks[block]
            else:
                selectors = tuple(self._slices[space] for space in block)
                self._operands[name] = self._integrals[source][selectors]
        return self._operands[name]

    def reuse_right_intermediates(self, right, right_definitions, left_definitions):
        """Reuse values from the right side of the same residual evaluation."""
        if not all(self._sizes.values()) or self._dtype != right._dtype:
            return
        if any(self._operands[name].dtype != dtype for name, dtype in right._amplitude_dtypes):
            return
        for name in _shared_intermediates(right_definitions, left_definitions):
            self._operands[name] = right._operands[name]

    def build_intermediates(self, definitions):
        """Evaluate each reusable block once in dependency order."""
        if not all(self._sizes.values()):
            return
        for name, spaces, terms in definitions:
            if name not in self._operands:
                shape = tuple(self._sizes[space] for space in spaces)
                self._operands[name] = self.evaluate(terms, shape)

    def _accumulate(self, result, terms):
        add_terms(result, terms, self._operand, ladder=self._ladder)

    def evaluate(self, terms, shape, *, pair_terms=()):
        """Accumulate a polynomial and its optional simultaneous pair sum."""
        if self._prepared is not None and "ovvv_packed" in self._prepared._blocks:
            terms = _use_packed_ovvv(terms)
            pair_terms = _use_packed_ovvv(pair_terms)
        result = np.zeros(shape, dtype=self._dtype)
        self._accumulate(result, terms)
        if pair_terms and result.size:
            pair = np.zeros_like(result)
            self._accumulate(pair, pair_terms)
            result += pair
            result += pair.transpose(1, 0, 3, 2)
        return result[()] if shape == () else result
