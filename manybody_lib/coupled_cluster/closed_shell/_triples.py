"""Array conventions shared by the closed-shell triples kernels."""

from ..spin_orbital.ccdt._amplitudes import amplitudes as ccdt_amplitudes
from ..spin_orbital.ccsdt._amplitudes import amplitudes as ccsdt_amplitudes
from ._common import numeric_array
from ._residual_contractions import ResidualContractions


def expanded_contractions(f, u, **amplitudes):
    """Form the common residual evaluator with dense original spatial integrals."""

    return ResidualContractions(f, numeric_array(u), **amplitudes)


__all__ = ["ccdt_amplitudes", "ccsdt_amplitudes", "expanded_contractions"]
