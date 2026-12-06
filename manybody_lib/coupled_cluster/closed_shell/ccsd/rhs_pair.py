"""Joint right and left residual evaluation for closed-shell CCSD."""

from .._common import amplitudes, numeric_array
from .._residual_contractions import ResidualContractions
from . import rhs_l, rhs_t
from ._intermediate_specs import LEFT_INTERMEDIATES, RIGHT_INTERMEDIATES


def compute_rhs_pair(f, u, t1, t2, l1, l2):
    """Return ((right singles, doubles), (left singles, doubles))."""
    # Validate the left side from the original arrays to match the standalone
    # routines' dtype promotion when right and left amplitudes differ.
    left_t1, left_t2, l1, l2 = amplitudes(t1, t2, numeric_array(l1), numeric_array(l2))
    t1, t2 = amplitudes(t1, t2)

    right = ResidualContractions(f, u, t1=t1, t2=t2)
    right.build_intermediates(RIGHT_INTERMEDIATES)
    rhs_right = rhs_t._evaluate(right, t1.shape, t2.shape)

    left = ResidualContractions(f, u, t1=left_t1, t2=left_t2, l1=l1, l2=l2)
    left.reuse_right_intermediates(right, RIGHT_INTERMEDIATES, LEFT_INTERMEDIATES)
    del right
    left.build_intermediates(LEFT_INTERMEDIATES)
    return rhs_right, rhs_l._evaluate(left, t1.shape, t2.shape)
