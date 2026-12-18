"""Compact right and left residuals shared by RCCSDT and RCCDT."""

from operator import index

import numpy as np

from . import _triples_program as program
from ._common import numeric_array, validate_integrals
from ._triples_dressing import bare_blocks, dressed_blocks
from ._triples_ladder import add_left_ladder, add_right_ladder
from ._triples_specs import (
    DENSITIES,
    ENERGY_SOURCE,
    INTERMEDIATES,
    LEFT,
    RIGHT,
    SINGLES,
)


DEFAULT_LAMBDA_CACHE_BYTES = 16 * 1024**2
_LEFT_PROGRAM = DENSITIES + LEFT + SINGLES


def _absent(has_singles):
    return () if has_singles else ("R1_bar",)


class _Inputs:
    """Validated inputs with T1-dressed blocks for one set of cluster amplitudes."""

    def __init__(self, f, u, cluster):
        self.cluster = cluster
        *singles, self.t2, self.t3 = cluster
        self.t1 = singles[0] if singles else None
        nvir, nocc = self.t2.shape[0], self.t2.shape[-1]
        self.f, self.u = validate_integrals(f, numeric_array(u), nvir, nocc)
        self.dtype = np.result_type(self.f, self.u, *cluster)
        if self.t1 is not None:
            # Dressing forms and sums integral corrections before contraction
            # with other operands. Use the residual precision for those sums.
            self.t1 = self.t1.astype(self.dtype, copy=False)
        self.sizes = {"o": nocc, "v": nvir}
        self.empty = not (nocc and nvir)
        self.names = tuple(f"{rank}" for rank in range(4 - len(cluster), 4))
        self.blocks = {}
        if not self.empty:
            self.blocks = (
                bare_blocks(self.f, self.u, nocc)
                if self.t1 is None
                else dressed_blocks(self.f, self.u, self.t1)
            )
            self.blocks.update(t2=self.t2, t3=self.t3)

    def zeros(self):
        return tuple(np.zeros(t.shape, dtype=self.dtype) for t in self.cluster)

    def run(self, rows, targets, operands):
        return program.run(
            rows, targets, operands, sizes=self.sizes, dtype=self.dtype,
            absent=_absent(self.t1 is not None),
        )


def _right(inputs, shared=None):
    """Evaluate the right residual, with complete intermediates if supplied."""
    if inputs.empty:
        return inputs.zeros()
    targets = tuple(f"R{rank}" for rank in inputs.names)
    result = inputs.run(INTERMEDIATES + RIGHT, targets, shared or inputs.blocks)
    add_right_ladder(
        result["R2"], result["R3"], inputs.blocks, inputs.t1, inputs.t2, inputs.t3
    )
    result["R2"] = program.sum_pairs(result["R2"])
    program.sum_physical_columns(result["R3"])
    return tuple(result[name] for name in targets)


def _left_targets(inputs):
    return tuple(f"t{rank}_bar" for rank in inputs.names)


def _left_source(inputs):
    """Return the left residual at zero Lambda, except for its zero triples."""
    if inputs.empty:
        return inputs.zeros()[:-1]
    result = inputs.run(
        INTERMEDIATES + ENERGY_SOURCE, _left_targets(inputs)[:-1], inputs.blocks
    )
    *singles, doubles = result.values()
    return *singles, program.sum_pairs(doubles)


def _left_action(inputs, left, operands):
    """Apply the linear part of the left residual to Lambda."""
    if inputs.empty:
        return inputs.zeros()
    seeds = {f"R{rank}_bar": value for rank, value in zip(inputs.names, left)}
    seeds["R3_bar"] = program.physical_component(left[-1], inputs.dtype)
    targets = _left_targets(inputs)
    result = inputs.run(INTERMEDIATES + _LEFT_PROGRAM, targets, {**operands, **seeds})
    add_left_ladder(
        result, inputs.blocks, inputs.t1, inputs.t2, inputs.t3,
        seeds["R2_bar"], seeds["R3_bar"],
    )
    result["t2_bar"] = program.sum_pairs(result["t2_bar"])
    program.sum_physical_columns(result["t3_bar"])
    return tuple(result[name] for name in targets)


def _left(inputs, left, operands):
    result = _left_action(inputs, left, operands)
    for block, source in zip(result, _left_source(inputs)):
        block += source
    return result


def right_residual(f, u, cluster):
    """Return the right residual for validated cluster amplitudes."""
    return _right(_Inputs(f, u, cluster))


def left_residual(f, u, cluster, left):
    """Return the left residual for validated, equally typed amplitudes."""
    inputs = _Inputs(f, u, cluster)
    return _left(inputs, left, inputs.blocks)


def residual_pair(f, u, cluster, promoted, left):
    """Return both residuals, sharing intermediates of equal dtype.

    ``promoted`` holds the cluster amplitudes in the common dtype of both
    sides, so that each result has the dtype of its separate evaluation.
    """
    inputs = _Inputs(f, u, cluster)
    if promoted[0].dtype != cluster[0].dtype:
        return _right(inputs), left_residual(f, u, promoted, left)
    if inputs.empty:
        return inputs.zeros(), inputs.zeros()
    shared = {**inputs.blocks, **_fixed_blocks(inputs)}
    right = _right(inputs, shared)
    return right, _left(inputs, left, shared)


def _fixed_blocks(inputs):
    """Evaluate the intermediates of the left residual that only depend on T."""
    absent = _absent(inputs.t1 is not None)
    needed = program.required_operands(
        _LEFT_PROGRAM, _left_targets(inputs), absent=absent
    )
    targets = [name for name, _, _ in INTERMEDIATES if name in needed]
    return inputs.run(INTERMEDIATES, targets, inputs.blocks)


class PreparedLeftResidual:
    """Affine left residual at fixed Fock matrix, integrals, and cluster."""

    def __init__(self, f, u, cluster, validate_amplitudes, max_cache_bytes):
        max_cache_bytes = index(max_cache_bytes)
        if max_cache_bytes < 0:
            raise ValueError("max_cache_bytes must be non-negative")
        self._validate_amplitudes = validate_amplitudes
        self._inputs = inputs = _Inputs(f, u, cluster)
        self._source = _left_source(inputs)
        self._operands = dict(inputs.blocks)
        # The exchange combination of T3 is as large as T3 itself.
        self._exchange_triples = None
        if not inputs.empty:
            fixed = _fixed_blocks(inputs)
            triples = fixed.pop("B3")
            if triples.nbytes <= max_cache_bytes:
                self._exchange_triples = fixed["B3"] = triples
            self._operands.update(fixed)

    @property
    def source(self):
        """Return a fresh tuple of residual blocks at zero Lambda."""
        result = self._inputs.zeros()
        for block, source in zip(result, self._source):
            block += source
        return result

    def apply(self, *left):
        """Apply the homogeneous linear part of the residual to Lambda."""
        return self._evaluate(left, include_source=False)

    def __call__(self, *left):
        """Evaluate the full affine residual at Lambda."""
        return self._evaluate(left, include_source=True)

    def _evaluate(self, left, *, include_source):
        cluster = self._inputs.cluster
        size = len(cluster)
        if len(left) != size:
            raise ValueError(f"expected {size} left amplitude blocks")
        values = self._validate_amplitudes(*cluster, left=left)
        prepared = self
        if values[0].dtype != cluster[0].dtype:
            # The standalone kernel promotes T and Lambda together before
            # making intermediates. Rebuild in that dtype for this call.
            prepared = PreparedLeftResidual(
                self._inputs.f, self._inputs.u, values[:size],
                self._validate_amplitudes, 0,
            )
        result = _left_action(prepared._inputs, values[size:], prepared._operands)
        if include_source:
            for block, source in zip(result, prepared._source):
                block += source
        return result
