"""Closed-shell CCSD two-particle density matrix."""

from .._common import amplitudes, numeric_array
from .._rdm import density_from_terms
from .._rdm_specs import CCSD_TWO_RDM


def compute_two_rdm(t1, t2, l1, l2, *, normal_ordered=False):
    """Return the spin-summed expectation of ``e^{pq}_{rs}`` in ``(p, q, r, s)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """
    t1, t2, l1, l2 = amplitudes(t1, t2, numeric_array(l1), numeric_array(l2))
    return density_from_terms(
        CCSD_TWO_RDM, 4, normal_ordered=normal_ordered, t1=t1, t2=t2, l1=l1, l2=l2
    )
