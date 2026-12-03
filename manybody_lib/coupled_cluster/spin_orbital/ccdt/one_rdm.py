"""Fixed-orbital spin-orbital CCDT one-particle density matrix."""

import numpy as np

from .._rdm import doubles_one_body
from ..ccd.one_rdm import _normal_one_rdm as _ccd_normal_one_rdm
from ..ccsdt._contractions import add_terms
from ._amplitudes import amplitudes
from ._terms import ONE_BODY_TERMS


def _add_triples_one_body(gamma, arrays):
    nocc = arrays["t2"].shape[2]
    o, v = slice(nocc), slice(nocc, None)
    blocks = {
        "ij": gamma[o, o],
        "ia": gamma[o, v],
        "ai": gamma[v, o],
        "ab": gamma[v, v],
    }
    for label, terms in ONE_BODY_TERMS.items():
        add_terms(blocks[label], terms, arrays)


def compute_one_rdm(t2, t3, l2, l3, *, normal_ordered=False):
    """Return the CCDT expectation of a_p^dagger a_q as gamma[p, q].

    Amplitude axes group virtual indices before occupied indices. The
    independent left amplitudes enter algebraically. Occupied orbitals
    precede virtual orbitals in the output. The reference occupations are
    included unless normal_ordered=True.
    """
    t2, t3, l2, l3 = amplitudes(t2, t3, left=(l2, l3))
    gamma = _ccd_normal_one_rdm(*doubles_one_body(t2, l2))
    arrays = {"t2": t2, "t3": t3, "l2": l2, "l3": l3}
    _add_triples_one_body(gamma, arrays)
    if not normal_ordered:
        occupied = np.arange(t2.shape[2])
        gamma[occupied, occupied] += 1
    return gamma
