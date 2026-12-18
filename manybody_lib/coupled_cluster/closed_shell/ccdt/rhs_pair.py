"""Joint right and left residual evaluation for closed-shell CCDT."""

from .._triples import ccdt_amplitudes
from .._triples_kernels import residual_pair


def compute_rhs_pair(f, u, t2, t3, l2, l3):
    """Return the right and left residual tuples for one amplitude snapshot."""
    cluster = ccdt_amplitudes(t2, t3)
    # Match the standalone dtype promotion on each side.
    values = ccdt_amplitudes(t2, t3, left=(l2, l3))
    return residual_pair(f, u, cluster, values[:2], values[2:])


__all__ = ["compute_rhs_pair"]
