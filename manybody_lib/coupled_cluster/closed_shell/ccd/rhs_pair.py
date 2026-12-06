"""Joint right and left residual evaluation for closed-shell CCD."""

from .._common import doubles, numeric_array
from .._residual_contractions import ResidualContractions
from . import rhs_l, rhs_t
from ._intermediate_specs import LEFT_INTERMEDIATES, RIGHT_INTERMEDIATES


def compute_rhs_pair(f, u, t2, l2):
    """Return (right doubles, left doubles), with dense or prepared integrals."""
    (t2,) = doubles(t2)
    left_t2, l2 = doubles(t2, numeric_array(l2))

    right = ResidualContractions(f, u, t2=t2)
    right.build_intermediates(RIGHT_INTERMEDIATES)
    rhs_right = rhs_t._evaluate(right, t2.shape)

    left = ResidualContractions(f, u, t2=left_t2, l2=l2)
    left.reuse_right_intermediates(right, RIGHT_INTERMEDIATES, LEFT_INTERMEDIATES)
    del right
    left.build_intermediates(LEFT_INTERMEDIATES)
    return rhs_right, rhs_l._evaluate(left, t2.shape)
