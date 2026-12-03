"""Fixed-orbital spin-orbital CCDT two-particle density matrix."""

import numpy as np

from .._rdm import doubles_one_body, fill_pair_exchanges, restore_reference
from ..ccd.one_rdm import _normal_one_rdm as _ccd_normal_one_rdm
from ..ccd.two_rdm import _fill_normal_blocks as _fill_ccd_normal_blocks
from ..ccsdt._contractions import add_terms
from ._amplitudes import amplitudes
from ._terms import TWO_BODY_TERMS
from .one_rdm import _add_triples_one_body


def compute_two_rdm(t2, t3, l2, l3, *, normal_ordered=False):
    """Return the CCDT expectation of a_p^dagger a_q^dagger a_s a_r.

    The creation-first output uses occupied-before-virtual orbital order.
    The amplitude axes group virtual indices before occupied indices,
    and the independent left amplitudes enter algebraically. The default
    includes the reference and single-contraction terms.
    """
    t2, t3, l2, l3 = amplitudes(t2, t3, left=(l2, l3))
    nvir, _, nocc, _ = t2.shape
    o, v = slice(nocc), slice(nocc, None)
    doubles_blocks = doubles_one_body(t2, l2)
    density = np.empty((nocc + nvir,) * 4, dtype=t2.dtype)
    _fill_ccd_normal_blocks(density, t2, l2, *doubles_blocks, pair_exchanges=False)

    arrays = {"t2": t2, "t3": t3, "l2": l2, "l3": l3}
    for label, terms in TWO_BODY_TERMS.items():
        block = tuple(o if index in "ijkl" else v for index in label.replace("_", ""))
        add_terms(
            density[block], terms, arrays, slab_size=8 if label == "ab_cd" else None
        )
    fill_pair_exchanges(density, o, v)

    if not normal_ordered:
        gamma = _ccd_normal_one_rdm(*doubles_blocks)
        _add_triples_one_body(gamma, arrays)
        restore_reference(density, gamma, nocc)
    return density
