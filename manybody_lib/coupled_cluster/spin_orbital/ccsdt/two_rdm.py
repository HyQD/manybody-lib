"""Fixed-orbital spin-orbital CCSDT two-particle density matrix."""

import numpy as np

from .._rdm import fill_pair_exchanges, restore_reference
from ..ccsd.one_rdm import _normal_one_rdm as _ccsd_normal_one_rdm
from ..ccsd.two_rdm import _fill_normal_blocks as _fill_ccsd_normal_blocks
from ._amplitudes import amplitudes
from ._contractions import add_terms
from ._terms import TWO_BODY_TERMS
from .one_rdm import _add_triples_one_body


def compute_two_rdm(t1, t2, t3, l1, l2, l3, *, normal_ordered=False):
    """Return the CCSDT expectation of a_p^dagger a_q^dagger a_s a_r.

    Amplitude axes group the virtual indices before the occupied indices.
    The output axes are (p, q, r, s), with occupied orbitals before virtual
    orbitals. No amplitude is conjugated. The full density is returned by
    default, including the reference and lower-rank Wick contractions.
    """
    t1, t2, t3, l1, l2, l3 = amplitudes(t1, t2, t3, left=(l1, l2, l3))
    nvir, nocc = t1.shape
    o, v = slice(0, nocc), slice(nocc, None)
    gamma, occupied_doubles, virtual_doubles = _ccsd_normal_one_rdm(t1, t2, l1, l2)
    density = np.empty((nocc + nvir,) * 4, dtype=t1.dtype)
    _fill_ccsd_normal_blocks(
        density,
        t1,
        t2,
        l1,
        l2,
        gamma,
        occupied_doubles,
        virtual_doubles,
        pair_exchanges=False,
    )

    arrays = {"t1": t1, "t2": t2, "t3": t3, "l1": l1, "l2": l2, "l3": l3}
    for key, terms in TWO_BODY_TERMS.items():
        block = tuple(o if index in "ijkl" else v for index in key.replace("_", ""))
        add_terms(
            density[block], terms, arrays, slab_size=8 if key == "ab_cd" else None
        )
    fill_pair_exchanges(density, o, v)

    if not normal_ordered:
        _add_triples_one_body(gamma, arrays)
        restore_reference(density, gamma, nocc)
    return density
