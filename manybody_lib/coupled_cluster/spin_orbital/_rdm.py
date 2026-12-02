"""Density contractions shared by the spin-orbital doubles kernels."""

import numpy as np


def doubles_one_body(t2, l2):
    """Return the occupied and virtual doubles contributions to the 1RDM."""
    occupied = -0.5 * np.einsum("efim,efjm->ij", t2, l2, optimize=True)
    virtual = 0.5 * np.einsum("aemn,bemn->ab", l2, t2, optimize=True)
    return occupied, virtual


def restore_reference(density, gamma, nocc):
    """Restore the reference and single-contraction terms in place."""
    occupied = slice(0, nocc)
    identity = np.eye(nocc, dtype=density.dtype)
    for i in range(nocc):
        density[i, :, i, :] += gamma
        density[i, :, :, i] -= gamma
        density[:, i, i, :] -= gamma
        density[:, i, :, i] += gamma
        density[i, occupied, i, occupied] += identity
        density[i, occupied, occupied, i] -= identity


def fill_pair_exchanges(density, occupied, virtual):
    """Fill the seven sectors obtained by exchanging mixed pairs."""
    o, v = occupied, virtual
    np.negative(density[o, o, o, v].swapaxes(2, 3), out=density[o, o, v, o])
    np.negative(density[o, v, o, o].swapaxes(0, 1), out=density[v, o, o, o])
    np.negative(density[o, v, o, v].swapaxes(0, 1), out=density[v, o, o, v])
    np.negative(density[o, v, o, v].swapaxes(2, 3), out=density[o, v, v, o])
    density[v, o, v, o] = density[o, v, o, v].transpose(1, 0, 3, 2)
    np.negative(density[o, v, v, v].swapaxes(0, 1), out=density[v, o, v, v])
    np.negative(density[v, v, o, v].swapaxes(2, 3), out=density[v, v, v, o])


def fill_virtual_block(density, pair_amplitudes, l2):
    """Write the all-virtual 2RDM block in creation-orbital slabs."""
    nvir, _, nocc, _ = pair_amplitudes.shape
    v = slice(nocc, nocc + nvir)
    # The output block is strided. Contract one creation orbital at a
    # time so writing it needs only a cubic virtual-space work array.
    for a in range(nvir):
        block = np.einsum("bmn,cdmn->bcd", l2[a], pair_amplitudes, optimize=True)
        block *= 0.5
        density[nocc + a, v, v, v] = block
