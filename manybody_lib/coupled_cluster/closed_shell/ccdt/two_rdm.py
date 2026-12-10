"""Closed-shell CCDT two-particle density matrix."""

from .._rdm import density_from_terms
from .._triples import ccdt_amplitudes
from ._specs import TWO_RDM


def compute_two_rdm(t2, t3, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``e^{pq}_{rs}`` in ``(p, q, r, s)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    t2, t3, l2, l3 = ccdt_amplitudes(t2, t3, left=(l2, l3))
    return density_from_terms(
        TWO_RDM, 4, normal_ordered=normal_ordered,
        t2=t2, t3=t3, l2=l2, l3=l3,
    )
