"""Closed-shell CCDT one-particle density matrix."""

from .._rdm import density_from_terms
from .._triples import ccdt_amplitudes
from ._specs import ONE_RDM


def compute_one_rdm(t2, t3, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``E^p_q`` in ``(p, q)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    t2, t3, l2, l3 = ccdt_amplitudes(t2, t3, left=(l2, l3))
    return density_from_terms(
        ONE_RDM, 2, normal_ordered=normal_ordered,
        t2=t2, t3=t3, l2=l2, l3=l3,
    )
