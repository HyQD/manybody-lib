"""Closed-shell CCSDT one-particle density matrix."""

from .._rdm import density_from_terms
from .._triples import ccsdt_amplitudes
from ._specs import ONE_RDM


def compute_one_rdm(t1, t2, t3, l1, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``E^p_q`` in ``(p, q)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    t1, t2, t3, l1, l2, l3 = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    return density_from_terms(
        ONE_RDM, 2, normal_ordered=normal_ordered,
        t1=t1, t2=t2, t3=t3, l1=l1, l2=l2, l3=l3,
    )
