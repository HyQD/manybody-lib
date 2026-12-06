"""Prepared spatial integrals for closed-shell residual evaluations."""

from itertools import product
from operator import index

import numpy as np

from ._ao_transform import AOIntegralTransform
from ._common import numeric_array
from ._particle_ladder import ParticleLadder


_MIXED_BLOCKS = tuple(
    name for spaces in product("ov", repeat=4) if (name := "".join(spaces)) != "vvvv"
)


class PreparedResidualIntegrals:
    """Snapshot spatial integrals for repeated RCCD and RCCSD residual calls.

    Prepare a new snapshot when orbitals change. Fock matrices and amplitudes
    are supplied on every call. The "gemm" ladder is general, "pairs" uses
    simultaneous pair exchange, and "real" splits a real ladder acting on
    complex amplitudes into real GEMMs. Enable pack_ovvv to retain an
    extra layout of the occupied–virtual–virtual–virtual block for RCCSD.
    The from_ao constructor builds the mixed blocks and pair sectors
    from exact AO integrals using bounded MO slabs.
    """

    def __init__(self, u, nocc, *, ladder="gemm", pack_ovvv=False):
        u = numeric_array(u)
        nocc = index(nocc)
        if u.ndim != 4 or u.shape != (u.shape[0],) * 4:
            raise ValueError("u must have four orbital axes of the same length")
        norb = u.shape[0]
        if not 0 <= nocc <= norb:
            raise ValueError("nocc must be between zero and the orbital count")
        if ladder not in ("gemm", "pairs", "real"):
            raise ValueError("ladder must be 'gemm', 'pairs', or 'real'")

        self._nocc = nocc
        self._dtype = u.dtype
        slices = {"o": slice(0, nocc), "v": slice(nocc, norb)}
        virtual = slices["v"]
        self._ladder = ParticleLadder(
            u[virtual, virtual, virtual, virtual],
            pair_symmetry=ladder == "pairs",
            real_split=ladder == "real",
        )
        self._blocks = {
            name: np.array(u[tuple(slices[space] for space in name)], order="C")
            for name in _MIXED_BLOCKS
        }
        self._finish_blocks(pack_ovvv)

    @classmethod
    def from_ao(cls, eri_ao, coefficients, nocc, *, tile_size=4, pack_ovvv=False):
        """Build a pair-sector snapshot directly from exact AO integrals.

        Supply the full chemist-order tensor eri_ao[mu, nu, lambda, sigma]
        with simultaneous electron exchange symmetry. Columns of coefficients
        are occupied-first MOs. Both bra factors are conjugated for complex
        orbitals. tile_size bounds the number of first-index MOs transformed
        together. The snapshot retains only the prepared MO blocks and sectors.
        """
        nocc, tile_size = index(nocc), index(tile_size)
        if tile_size < 1:
            raise ValueError("tile_size must be positive")
        transform = AOIntegralTransform(eri_ao, coefficients)
        norb = transform.nmo
        if not 0 <= nocc <= norb:
            raise ValueError("nocc must be between zero and the orbital count")
        tile_size = min(tile_size, max(1, norb - 1))

        snapshot = cls.__new__(cls)
        snapshot._nocc = nocc
        snapshot._dtype = transform.dtype
        sizes = {"o": nocc, "v": norb - nocc}
        snapshot._blocks = {
            name: np.empty(tuple(sizes[space] for space in name), dtype=transform.dtype)
            for name in _MIXED_BLOCKS
        }
        tiles = _virtual_slabs(transform, nocc, tile_size, snapshot._blocks)
        snapshot._ladder = ParticleLadder._from_virtual_slabs(sizes["v"], transform.dtype, tiles)
        snapshot._finish_blocks(pack_ovvv)
        return snapshot

    def _finish_blocks(self, pack_ovvv):
        for block in self._blocks.values():
            block.flags.writeable = False
        if pack_ovvv:
            # Pack the exchange of the last two axes, then restore logical
            # axis order with a view so contraction indices stay the same.
            exchange = (0, 1, 3, 2)
            packed = self._blocks["ovvv"].transpose(exchange).copy(order="C")
            packed.flags.writeable = False
            self._blocks["ovvv_packed"] = packed.transpose(exchange)

    @property
    def nbytes(self):
        """Bytes of stored numerical integral data."""
        return self._ladder.nbytes + sum(block.nbytes for block in self._blocks.values())


def _virtual_slabs(transform, nocc, tile_size, blocks):
    """Fill the mixed blocks while passing each virtual slab to the ladder."""
    spaces = {"o": slice(0, nocc), "v": slice(nocc, transform.nmo)}
    for space, orbitals in spaces.items():
        mixed = [
            (block, tuple(spaces[s] for s in name[1:]))
            for name, block in blocks.items() if name[0] == space
        ]
        for start in range(orbitals.start, orbitals.stop, tile_size):
            stop = min(start + tile_size, orbitals.stop)
            slab = transform.slab(start, stop)
            local = slice(start - orbitals.start, stop - orbitals.start)
            for block, suffix in mixed:
                block[local] = slab[(slice(None), *suffix)]
            if space == "v":
                yield local.start, slab[:, orbitals, orbitals, orbitals]
            del slab
