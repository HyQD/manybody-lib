"""Closed-shell CCS two-particle density matrix."""

from .._common import singles, numeric_array
from .._rdm import density_from_terms
from .._rdm_specs import CCS_TWO_RDM


def compute_two_rdm(t1, l1, *, normal_ordered=False):
    """Return the spin-summed expectation of ``e^{pq}_{rs}`` in ``(p, q, r, s)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """
    t1, l1 = singles(t1, numeric_array(l1))
    return density_from_terms(
        CCS_TWO_RDM, 4, normal_ordered=normal_ordered, t1=t1, l1=l1
    )
