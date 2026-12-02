"""Fixed-orbital spin-orbital CCSDT one-particle density matrix."""

import numpy as np

from ..ccsd.one_rdm import _normal_one_rdm as _ccsd_normal_one_rdm
from ._amplitudes import amplitudes
from ._contractions import add_terms
from ._terms import ONE_BODY_TERMS


def _add_triples_one_body(gamma, arrays):
    nocc = arrays["t1"].shape[1]
    o, v = slice(0, nocc), slice(nocc, None)
    blocks = {
        "ij": gamma[o, o],
        "ia": gamma[o, v],
        "ai": gamma[v, o],
        "ab": gamma[v, v],
    }
    for key, terms in ONE_BODY_TERMS.items():
        add_terms(blocks[key], terms, arrays)


def compute_one_rdm(t1, t2, t3, l1, l2, l3, *, normal_ordered=False):
    """Return the CCSDT expectation of a_p^dagger a_q as gamma[p, q].

    Amplitude axes group the virtual indices before the occupied indices.
    The independent left amplitudes enter without complex conjugation.
    Occupied orbitals precede virtual orbitals in the output. The reference
    occupations are included unless normal_ordered=True.
    """
    t1, t2, t3, l1, l2, l3 = amplitudes(t1, t2, t3, left=(l1, l2, l3))
    gamma, _, _ = _ccsd_normal_one_rdm(t1, t2, l1, l2)
    arrays = {"t1": t1, "t2": t2, "t3": t3, "l1": l1, "l2": l2, "l3": l3}
    _add_triples_one_body(gamma, arrays)

    if not normal_ordered:
        occupied = np.arange(t1.shape[1])
        gamma[occupied, occupied] += 1
    return gamma
