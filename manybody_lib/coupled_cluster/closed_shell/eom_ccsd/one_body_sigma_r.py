"""Unshifted right one-body action for closed-shell singlet (HJO) EOM-CCSD."""

from .prepared import prepare_one_body


def compute_one_body_sigma_r(b, t1, t2, r0, r1, r2):
    """Return the right scalar, singles and doubles for the bare operator b.

    The reference scalar is twice the occupied trace of b.
    """
    return prepare_one_body(b, t1, t2).sigma_r(r0, r1, r2)
