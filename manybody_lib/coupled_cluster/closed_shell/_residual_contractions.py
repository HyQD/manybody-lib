"""Evaluate original-integral residual terms with cached contraction paths."""

import numpy as np

from ._common import validate_integrals
from ._contractions import add_terms


class ResidualContractions:
    """Contract original Fock and spatial-integral blocks with active amplitudes."""

    def __init__(self, f, u, **amplitudes):
        # The validated amplitude arrays have virtual-first, occupied-last axes.
        shape = next(iter(amplitudes.values())).shape
        nvir, nocc = shape[0], shape[-1]
        f, u = validate_integrals(f, u, nvir, nocc)
        self._integrals = {"f": f, "u": u}
        self._slices = {"o": slice(0, nocc), "v": slice(nocc, nocc + nvir)}
        self._operands = amplitudes
        self._dtype = np.result_type(f, u, *amplitudes.values())

    def _operand(self, name):
        if name not in self._operands:
            source, block = name.split("_", 1)
            selectors = tuple(self._slices[space] for space in block)
            self._operands[name] = self._integrals[source][selectors]
        return self._operands[name]

    def evaluate(self, terms, shape):
        """Accumulate a generated energy or residual polynomial."""
        result = np.zeros(shape, dtype=self._dtype)
        add_terms(result, terms, self._operand)
        return result[()] if shape == () else result
