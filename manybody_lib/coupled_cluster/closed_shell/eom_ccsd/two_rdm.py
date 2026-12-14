"""General closed-shell singlet (HJO) EOM-CCSD two-body density."""

from ..._eom_ccsd import density
from ._terms import TWO_RDM


def compute_two_rdm(t1, t2, l0, l1, l2, r0, r1, r2, *, normal_ordered=False):
    """Return the spin-summed density in creation-first (p, q, r, s) order.

    Use normal_ordered=True for the expectation of the reference-normal-ordered
    operator. The full density includes the overlap-weighted reference terms.
    """
    return density(
        TWO_RDM,
        4,
        t1,
        t2,
        (l0, l1, l2),
        (r0, r1, r2),
        normal_ordered=normal_ordered,
        closed_shell=True,
    )
