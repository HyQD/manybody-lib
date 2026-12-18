"""Closed-shell CCSDT one-particle density matrix."""

from .._triples import ccsdt_amplitudes
from .._triples_density import one_body_density


def compute_one_rdm(t1, t2, t3, l1, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``E^p_q`` in ``(p, q)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    values = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    return one_body_density(values[:3], values[3:], normal_ordered=normal_ordered)
