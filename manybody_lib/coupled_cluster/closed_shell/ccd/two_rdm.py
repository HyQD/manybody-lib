"""Closed-shell CCD two-particle density matrix."""

from .._common import doubles, numeric_array
from .._rdm import density_from_terms
from .._rdm_specs import CCD_TWO_RDM


def compute_two_rdm(t2, l2, *, normal_ordered=False):
    """Return the spin-summed expectation of ``e^{pq}_{rs}`` in ``(p, q, r, s)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """
    t2, l2 = doubles(t2, numeric_array(l2))
    return density_from_terms(
        CCD_TWO_RDM, 4, normal_ordered=normal_ordered, t2=t2, l2=l2
    )
