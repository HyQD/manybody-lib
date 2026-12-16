"""Joint right and left residual evaluation for closed-shell CCSDT."""

from .._triples import ccsdt_amplitudes
from .._triples_kernels import residual_pair


def compute_rhs_pair(f, u, t1, t2, t3, l1, l2, l3):
    """Return the right and left residual tuples for one amplitude snapshot."""
    cluster = ccsdt_amplitudes(t1, t2, t3)
    # Match the standalone dtype promotion on each side.
    values = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    return residual_pair(f, u, cluster, values[:3], values[3:])


__all__ = ["compute_rhs_pair"]
