"""Expanded unshifted left one-body action for closed-shell singlet (HJO) EOM-CCSD."""

from ..._eom_ccsd import one_body_action
from ._terms import ONE_BODY_SIGMA_L


def compute_one_body_sigma_l(b, t1, t2, l0, l1, l2):
    """Return the left scalar, singles and doubles for the bare operator b.

    The reference scalar is twice the occupied trace of b.
    """
    return one_body_action(ONE_BODY_SIGMA_L, b, t1, t2, "l", (l0, l1, l2))
