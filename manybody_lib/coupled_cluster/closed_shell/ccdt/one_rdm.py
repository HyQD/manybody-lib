"""Closed-shell CCDT one-particle density matrix."""

from .._triples import ccdt_amplitudes
from .._triples_density import one_body_density


def compute_one_rdm(t2, t3, l2, l3, *, normal_ordered=False):
    """Return the spin-summed expectation of ``E^p_q`` in ``(p, q)`` order.

    Set ``normal_ordered=True`` for the reference-normal-ordered expectation.
    """

    values = ccdt_amplitudes(t2, t3, left=(l2, l3))
    return one_body_density(values[:2], values[2:], normal_ordered=normal_ordered)
