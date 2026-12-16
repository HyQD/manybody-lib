"""T1-dress Fock and integral blocks and transform densities back.

Dressing replaces a virtual creation orbital a by a - sum_m t1[a, m] m and an
occupied annihilation orbital i by i + sum_e t1[e, i] e. It removes T1 from the
doubles and triples equations.
"""

import numpy as np

from ._contractions import _contract


BLOCKS = ("oooo", "ooov", "oovv", "ovoo", "ovov", "ovvo", "ovvv", "vvvo", "vvoo")
# Virtual rows of u_vvvv that are contracted at a time.
_ROWS = 4


def _slices(nocc):
    return {"o": slice(0, nocc), "v": slice(nocc, None)}


def bare_blocks(f, u, nocc):
    """Return views of the Fock matrix and of the integral blocks."""
    space = _slices(nocc)
    blocks = {f"f_{p}{q}": f[space[p], space[q]] for p in "ov" for q in "ov"}
    for spaces in (*BLOCKS, "vvvv"):
        blocks[f"u_{spaces}"] = u[tuple(space[s] for s in spaces)]
    for spaces in ("ovvv", "oovv", "vvvv"):
        blocks[f"bare_{spaces}"] = blocks[f"u_{spaces}"]
    return blocks


def dressed_fock(f, u, t1):
    """Dress the Fock matrix, including the mean field of the T1 density."""
    nvir, nocc = t1.shape
    o, v = _slices(nocc).values()
    dressed = f + 2 * np.tensordot(u[:, o, :, v], t1, axes=((1, 3), (1, 0)))
    dressed -= np.tensordot(u[:, o, v, :], t1, axes=((1, 2), (1, 0)))
    dressed[v] -= t1 @ dressed[o]
    dressed[:, o] += dressed[:, v] @ t1
    return {
        "f_oo": dressed[o, o],
        "f_ov": dressed[o, v],
        "f_vo": dressed[v, o],
        "f_vv": dressed[v, v],
    }


def dressed_blocks(f, u, t1):
    """Return every dressed block except the four-virtual one, which stays bare."""
    nvir, nocc = t1.shape
    bare = bare_blocks(f, u, nocc)
    oooo, ooov, oovv, ovoo, ovov, ovvo, ovvv, vvvo, vvoo, vvvv = (
        bare[f"u_{spaces}"] for spaces in (*BLOCKS, "vvvv")
    )

    def dot(subscripts, *operands):
        return _contract(subscripts, operands)

    d_ooov = ooov + dot("fi,mnfe->mnie", t1, oovv)
    d_oooo = oooo + dot("ei,nmje->mnij", t1, ooov) + dot("ej,mnie->mnij", t1, d_ooov)
    d_ovvv = ovvv - dot("an,mnef->maef", t1, oovv)

    # Only the annihilation slots are dressed in this block.
    half_ovov = ovov + dot("fi,mafe->maie", t1, ovvv)
    d_ovov = half_ovov - dot("an,mnie->maie", t1, d_ooov)
    d_ovvo = ovvo + dot("fi,maef->maei", t1, ovvv) - dot("an,nmie->maei", t1, d_ooov)
    d_ovoo = ovoo + dot("ei,maej->maij", t1, ovvo) + dot("ej,maie->maij", t1, half_ovov)
    d_ovoo -= dot("an,mnij->maij", t1, d_oooo)

    d_vvvo = np.empty(vvvo.shape, dtype=d_ovvo.dtype)
    for start in range(0, nvir, _ROWS):
        rows = slice(start, start + _ROWS)
        d_vvvo[rows] = vvvo[rows] + dot("fi,abef->abei", t1, vvvv[rows])
    d_vvvo -= dot("am,mbei->abei", t1, d_ovvo)
    d_vvvo -= dot("bm,maie->abei", t1, half_ovov)

    # Dress all slots but the third one, then the third one.
    d_vvoo = vvoo + dot("fj,bafi->abij", t1, vvvo)
    d_vvoo -= dot("am,mbij->abij", t1, ovoo + dot("fj,mbif->mbij", t1, ovov))
    d_vvoo -= dot("bm,maji->abij", t1, ovoo + dot("fj,mafi->maji", t1, ovvo))
    d_vvoo += dot("am,bn,mnij->abij", t1, t1, oooo + dot("fj,mnif->mnij", t1, ooov))
    d_vvoo += dot("ei,abej->abij", t1, d_vvvo)

    return {
        **dressed_fock(f, u, t1),
        "u_oooo": d_oooo,
        "u_ooov": d_ooov,
        "u_oovv": oovv,
        "u_ovoo": d_ovoo,
        "u_ovov": d_ovov,
        "u_ovvo": d_ovvo,
        "u_ovvv": d_ovvv,
        "u_vvvo": d_vvvo,
        "u_vvoo": d_vvoo,
        "bare_ovvv": ovvv,
        "bare_oovv": oovv,
        "bare_vvvv": vvvv,
        "t1": t1,
    }


def undress_one_body(density, t1):
    """Transform the one-body density conjugate to the dressed Fock matrix."""
    nocc = t1.shape[1]
    density[:nocc] -= t1.T @ density[nocc:]
    density[:, nocc:] += density[:, :nocc] @ t1.T


def undress_two_body(density, t1):
    """Transform all four slots of a two-body density in place."""
    nvir, nocc = t1.shape
    norb = nocc + nvir
    density[:nocc] -= np.tensordot(t1.T, density[nocc:], axes=1)
    for block in density:
        block[:nocc] -= np.tensordot(t1.T, block[nocc:], axes=1)
        block[:, nocc:] += np.matmul(t1, block[:, :nocc])
        block[:, :, nocc:] += (
            block[:, :, :nocc].reshape(-1, nocc) @ t1.T
        ).reshape(norb, norb, nvir)
