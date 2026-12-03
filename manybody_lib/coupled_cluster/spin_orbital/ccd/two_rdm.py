"""Fixed-orbital spin-orbital CCD two-particle density matrix."""

import numpy as np

from .._common import doubles
from .._rdm import (
    doubles_one_body,
    fill_pair_exchanges,
    fill_virtual_block,
    restore_reference,
)
from .one_rdm import _normal_one_rdm


def _fill_normal_blocks(
    density, t2, l2, occupied_doubles, virtual_doubles, *, pair_exchanges=True
):
    """Fill the five nonzero independent reference-normal-ordered blocks."""
    nvir, _, nocc, _ = t2.shape
    o, v = slice(0, nocc), slice(nocc, nocc + nvir)

    oooo = density[o, o, o, o]
    oooo[:] = 0.5 * np.einsum("efij,efkl->ijkl", t2, l2, optimize=True)
    density[v, v, o, o] = l2
    ovov = density[o, v, o, v]
    ovov[:] = -np.einsum("aekm,ceim->iakc", l2, t2, optimize=True)

    oovv = density[o, o, v, v]
    oovv[:] = t2.transpose(2, 3, 0, 1)
    oovv += 0.5 * np.einsum("ijmn,cdmn->ijcd", oooo, t2, optimize=True)
    exchange = np.einsum("im,cdmj->ijcd", occupied_doubles, t2, optimize=True)
    oovv += exchange
    oovv -= exchange.swapaxes(0, 1)
    exchange = np.einsum("ec,edij->ijcd", virtual_doubles, t2, optimize=True)
    oovv -= exchange
    oovv += exchange.swapaxes(2, 3)

    # The sign of ovov and the exchange of the two occupied slots in t2
    # implement the mixed contribution with the two external antisymmetrizers.
    exchange = 0.5 * np.einsum("cemi,jemd->ijcd", t2, ovov, optimize=True)
    oovv += exchange
    oovv -= exchange.swapaxes(0, 1)
    oovv -= exchange.swapaxes(2, 3)
    oovv += exchange.transpose(1, 0, 3, 2)

    fill_virtual_block(density, t2, l2)

    # An odd number of virtual labels changes excitation parity.
    density[o, o, o, v] = 0
    density[o, v, o, o] = 0
    density[o, v, v, v] = 0
    density[v, v, o, v] = 0
    if pair_exchanges:
        fill_pair_exchanges(density, o, v)


def compute_two_rdm(t2, l2, *, normal_ordered=False):
    """Return the CCD expectation of a_p^dagger a_q^dagger a_s a_r.

    The output axes are (p,q,r,s), with occupied orbitals first. The
    doubles amplitudes t2 and l2 have shape (nvir, nvir, nocc, nocc)
    and are antisymmetric within each index pair. The independent left
    amplitudes enter algebraically. The full density includes the
    reference and single-contraction terms unless normal_ordered=True.
    """
    t2, l2 = doubles(t2, l2)
    nvir, _, nocc, _ = t2.shape
    occupied_doubles, virtual_doubles = doubles_one_body(t2, l2)
    density = np.empty((nocc + nvir,) * 4, dtype=t2.dtype)
    _fill_normal_blocks(density, t2, l2, occupied_doubles, virtual_doubles)
    if not normal_ordered:
        gamma = _normal_one_rdm(occupied_doubles, virtual_doubles)
        restore_reference(density, gamma, nocc)
    return density
