"""Closed-shell CCS one-particle density matrix."""

from .._common import singles, numeric_array
from .._rdm import density_from_terms
from .._rdm_specs import CCS_ONE_RDM


def compute_one_rdm(t1, l1, *, normal_ordered=False):
    """Return the spin-summed expectation of ``E^p_q`` in ``(p, q)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """
    t1, l1 = singles(t1, numeric_array(l1))
    return density_from_terms(
        CCS_ONE_RDM, 2, normal_ordered=normal_ordered, t1=t1, l1=l1
    )
