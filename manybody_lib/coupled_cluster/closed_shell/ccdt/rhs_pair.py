"""Joint right and left residual evaluation for closed-shell CCDT."""

from .._triples import ccdt_amplitudes
from . import rhs_l, rhs_t
from ._intermediate_specs import LEFT_INTERMEDIATES, RIGHT_INTERMEDIATES


def compute_rhs_pair(f, u, t2, t3, l2, l3):
    """Return the right and left residual tuples for one amplitude snapshot."""
    cluster = (t2, t3)
    amplitudes = ccdt_amplitudes(*cluster)
    right = rhs_l._LAMBDA.contractions(f, u, amplitudes)
    right.build_intermediates(RIGHT_INTERMEDIATES)
    rhs_right = rhs_t._evaluate(right, *(array.shape for array in amplitudes))

    # Match the standalone dtype promotion on each side.
    values = ccdt_amplitudes(*cluster, left=(l2, l3))
    left = rhs_l._LAMBDA.contractions(f, u, values[:2], values[2:])
    left.reuse_right_intermediates(right, RIGHT_INTERMEDIATES, LEFT_INTERMEDIATES)
    del right
    return rhs_right, rhs_l._LAMBDA.evaluate(left)


__all__ = ["compute_rhs_pair"]
