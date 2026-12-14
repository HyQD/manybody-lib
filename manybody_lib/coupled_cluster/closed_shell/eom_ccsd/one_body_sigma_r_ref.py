"""Expanded unshifted right one-body action for closed-shell singlet (HJO) EOM-CCSD."""

from ..._eom_ccsd import one_body_action
from ._terms import ONE_BODY_SIGMA_R


def compute_one_body_sigma_r(b, t1, t2, r0, r1, r2):
    """Return the right scalar, singles and doubles for the bare operator b.

    The reference scalar is twice the occupied trace of b.
    """
    return one_body_action(ONE_BODY_SIGMA_R, b, t1, t2, "r", (r0, r1, r2))
