"""Unshifted left one-body action for closed-shell singlet (HJO) EOM-CCSD."""

from .prepared import prepare_one_body


def compute_one_body_sigma_l(b, t1, t2, l0, l1, l2):
    """Return the left scalar, singles and doubles for the bare operator b.

    The reference scalar is twice the occupied trace of b.
    """
    return prepare_one_body(b, t1, t2).sigma_l(l0, l1, l2)
