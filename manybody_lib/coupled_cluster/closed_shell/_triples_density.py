"""Factorized one- and two-particle densities of RCCSDT and RCCDT.

The densities are derivatives of the Lagrangian with respect to the Fock matrix
and the integrals. They are evaluated for T1-dressed operators and then
transformed back, so no contraction contains T1 explicitly.
"""

import numpy as np

from . import _triples_program as program
from ._triples_dressing import BLOCKS, undress_one_body, undress_two_body
from ._triples_ladder import ladder_density
from ._triples_specs import DENSITIES, ENERGY_DENSITIES, INTERMEDIATES


_EXCHANGE = tuple(block for block in INTERMEDIATES if block[0] in ("B2", "B3"))


class _Amplitudes:
    def __init__(self, cluster, left):
        *singles, self.t2, self.t3 = cluster
        self.t1 = singles[0] if singles else None
        self.nvir, self.nocc = self.t2.shape[0], self.t2.shape[-1]
        self.norb = self.nocc + self.nvir
        self.dtype = np.result_type(*cluster, *left)
        self.empty = not (self.nocc and self.nvir)
        self.spaces = {"o": slice(0, self.nocc), "v": slice(self.nocc, self.norb)}
        if not self.empty:
            ranks = range(4 - len(cluster), 4)
            self.seeds = {f"R{rank}_bar": value for rank, value in zip(ranks, left)}
            self.seeds["R3_bar"] = program.physical_component(left[-1], self.dtype)

    def run(self, rows, targets, operands):
        return program.run(
            rows, targets, operands,
            sizes={"o": self.nocc, "v": self.nvir}, dtype=self.dtype,
            absent=() if self.t1 is not None else ("R1_bar",),
        )

    def block(self, density, spaces):
        return density[tuple(self.spaces[space] for space in spaces)]


def _one_body(density, values, blocks):
    """Assemble the correlation part that multiplies the dressed Fock matrix."""
    for p in "ov":
        for q in "ov":
            values.block(density, p + q)[...] = blocks[f"f_{p}{q}_bar"]
    if values.t1 is not None:
        undress_one_body(density, values.t1)


def one_body_density(cluster, left, *, normal_ordered):
    """Return the spin-summed one-particle density in creation-first order."""
    values = _Amplitudes(cluster, left)
    density = np.zeros((values.norb,) * 2, dtype=values.dtype)
    if not values.empty:
        targets = tuple(f"f_{p}{q}_bar" for p in "ov" for q in "ov")
        operands = {"t2": values.t2, "t3": values.t3, **values.seeds}
        _one_body(density, values, values.run(_EXCHANGE + DENSITIES, targets, operands))
        if values.t1 is not None:
            values.block(density, "ov")[...] += 2 * values.t1.T
    if not normal_ordered:
        occupied = np.arange(values.nocc)
        density[occupied, occupied] += 2
    return density


def two_body_density(cluster, left, *, normal_ordered):
    """Return the spin-summed two-particle density in creation-first order."""
    values = _Amplitudes(cluster, left)
    norb, nocc = values.norb, values.nocc
    density = np.zeros((norb,) * 4, dtype=values.dtype)
    one_body = np.zeros((norb,) * 2, dtype=values.dtype)
    if not values.empty:
        _add_correlation(density, one_body, values)
    if not normal_ordered:
        _add_reference(density, one_body, nocc)
    return density


def _add_correlation(density, one_body, values):
    """Set both normal-ordered densities from the dressed partial densities."""
    operands = {"t2": values.t2, "t3": values.t3, **values.seeds}
    targets = (
        *(f"u_{spaces}_bar" for spaces in BLOCKS),
        *(f"f_{p}{q}_bar" for p in "ov" for q in "ov"),
    )
    blocks = values.run(_EXCHANGE + DENSITIES, targets, operands)
    # The same combination of both exchange orders defines L_oovv and its density.
    energy = values.run(ENERGY_DENSITIES, ("L_oovv_bar",), operands)["L_oovv_bar"]
    oovv = blocks["u_oovv_bar"] + 2 * energy - energy.swapaxes(2, 3)
    for spaces in BLOCKS:
        block = oovv if spaces == "oovv" else blocks[f"u_{spaces}_bar"]
        values.block(density, spaces)[...] += block
        p, q, r, s = spaces
        values.block(density, q + p + s + r)[...] += block.transpose(1, 0, 3, 2)
    _one_body(one_body, values, blocks)
    del blocks, block, energy, oovv

    vvvv = values.block(density, "vvvv")
    oovv = values.block(density, "oovv")
    seeds = values.seeds
    for a, rows in ladder_density(
        values.t2, values.t3, seeds["R2_bar"], seeds["R3_bar"], values.dtype
    ):
        vvvv[a, : a + 1] = rows
        vvvv[: a + 1, a] = rows.swapaxes(1, 2)
        # The ladder operator also contains t2[ab,mn] u[mn,ef].
        weight = np.ones(a + 1, dtype=rows.real.dtype)
        weight[a] = 0.5
        term = np.tensordot(values.t2[a, : a + 1] * weight[:, None, None], rows, (0, 0))
        oovv += term
        oovv += term.transpose(1, 0, 3, 2)

    if values.t1 is None:
        return
    undress_two_body(density, values.t1)
    # The dressed Fock matrix contains the mean field of T1, and the reference
    # energy its first and second order. Halve what would count pairs twice.
    t1 = values.t1
    occupied, virtual = values.spaces["o"], values.spaces["v"]
    source = one_body.copy()
    source[occupied, virtual] += t1.T
    direct = np.multiply.outer(2 * source, t1.T).transpose(0, 2, 1, 3)
    exchange = np.multiply.outer(source, t1.T).transpose(0, 2, 3, 1)
    density[:, occupied, :, virtual] += direct
    density[occupied, :, virtual, :] += direct.transpose(1, 0, 3, 2)
    density[:, occupied, virtual, :] -= exchange
    density[occupied, :, :, virtual] -= exchange.transpose(1, 0, 3, 2)
    one_body[occupied, virtual] += 2 * t1.T


def _add_reference(density, one_body, nocc):
    """Undo the normal ordering with respect to the closed-shell reference."""
    for i in range(nocc):
        density[:, i, :, i] += 2 * one_body
        density[i, :, i, :] += 2 * one_body
        density[:, i, i, :] -= one_body
        density[i, :, :, i] -= one_body
        for j in range(nocc):
            density[i, j, i, j] += 4
            density[i, j, j, i] -= 2
