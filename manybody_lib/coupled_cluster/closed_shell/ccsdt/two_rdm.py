"""Closed-shell CCSDT two-particle density matrix."""

from .._triples import ccsdt_amplitudes
from .._triples_density import two_body_density


def compute_two_rdm(t1, t2, t3, l1, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``e^{pq}_{rs}`` in ``(p, q, r, s)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    values = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    return two_body_density(values[:3], values[3:], normal_ordered=normal_ordered)
