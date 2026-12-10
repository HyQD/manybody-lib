"""Reuse fixed cluster contractions in the affine triples Lambda equations."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from operator import index

import numpy as np

from . import _lambda_density, _lambda_products
from ._lambda_triples import evaluate_lambda
from ._triples import TriplesContractions

DEFAULT_LAMBDA_CACHE_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class LambdaResidual:
    validate_amplitudes: Callable
    terms: tuple
    intermediates: tuple
    amplitude_products: tuple
    doubles_pair: tuple
    triples_groups: tuple
    shared_density: tuple

    @property
    def ranks(self):
        return range(4 - len(self.terms), 4)

    def contractions(self, f, u, cluster, left=()):
        operands = {f"t{rank}": array for rank, array in zip(self.ranks, cluster)}
        operands.update((f"l{rank}", array) for rank, array in zip(self.ranks, left))
        return TriplesContractions(f, u, **operands)

    def compute(self, f, u, cluster, left):
        values = self.validate_amplitudes(*cluster, left=left)
        size = len(cluster)
        return self.evaluate(self.contractions(f, u, values[:size], values[size:]))

    def evaluate(self, contractions, *, weighted_amplitudes=None, density_cluster=None):
        contractions.build_intermediates(
            self.intermediates,
            amplitude_products=self.amplitude_products,
            weighted_amplitudes=weighted_amplitudes,
        )
        shapes = tuple(contractions._operands[f"t{rank}"].shape for rank in self.ranks)
        return evaluate_lambda(
            contractions,
            tuple(zip(shapes, self.terms, strict=True)),
            doubles_pair=self.doubles_pair,
            triples_groups=self.triples_groups,
            shared_density=self.shared_density,
            density_cluster=density_cluster,
        )

    def prepare(self, f, u, cluster, *, max_cache_bytes):
        max_cache_bytes = index(max_cache_bytes)
        if max_cache_bytes < 0:
            raise ValueError("max_cache_bytes must be non-negative")
        cluster = self.validate_amplitudes(*cluster)
        return PreparedLambdaResidual(self, f, u, cluster, max_cache_bytes)


@cache
def _partition(spec):
    """Identify the constant and homogeneous pieces of the generated residual."""
    degree = {f"l{rank}": 1 for rank in spec.ranks}

    def product_degree(names):
        return sum(degree.get(name, 0) for name in names)

    precomputed_degrees = {}
    for names, _, products in spec.amplitude_products:
        value = product_degree(names)
        if value != 1:
            raise ValueError("expected a linear Lambda amplitude product")
        for _, _, targets in products:
            for name, *_ in targets:
                precomputed_degrees[name] = value

    fixed = []
    linear = []
    for name, spaces, rows in spec.intermediates:
        degrees = {product_degree(row[3]) for row in rows}
        if name in precomputed_degrees:
            degrees.add(precomputed_degrees[name])
        value = max(degrees, default=0)
        if len(degrees) > 1 or value > 1:
            raise ValueError(f"{name} must be constant or homogeneous linear in Lambda")
        degree[name] = value
        (linear if value else fixed).append((name, spaces, rows))

    def split(rows):
        constant_rows, linear_rows = [], []
        for row in rows:
            value = product_degree(row[3])
            if value > 1:
                raise ValueError("expected an affine Lambda residual")
            (linear_rows if value else constant_rows).append(row)
        return tuple(constant_rows), tuple(linear_rows)

    constant_terms, linear_terms = zip(
        *(split(rows) for rows in spec.terms), strict=True
    )
    constant_pair, linear_pair = split(spec.doubles_pair)
    constant_groups, linear_groups = [], []
    for axes, rows in spec.triples_groups:
        constant_rows, linear_rows = split(rows)
        if constant_rows:
            constant_groups.append((axes, constant_rows))
        if linear_rows:
            linear_groups.append((axes, linear_rows))

    name, producer, consumers = spec.shared_density
    degree[name] = 1
    if any(product_degree(row[3]) != 1 for row in producer) or any(
        product_degree(row[3]) != 1 for _, row in consumers
    ):
        raise ValueError("expected a homogeneous linear Lambda density contribution")

    linear_spec = replace(
        spec,
        terms=linear_terms,
        intermediates=tuple(linear),
        doubles_pair=linear_pair,
        triples_groups=tuple(linear_groups),
    )
    return (
        tuple(fixed),
        (constant_terms, constant_pair, tuple(constant_groups)),
        linear_spec,
    )


def _cache_weights(contractions, spec, budget):
    if not budget or not all(contractions._sizes.values()):
        return {}, None

    plan = _lambda_density._density_plan(*spec.shared_density)
    _, name, _, axes, _, _, combinations, _ = plan
    cluster = contractions._operands[name]
    size = cluster.size * contractions._dtype.itemsize
    density_cluster = None
    if size <= budget:
        density_cluster = _lambda_density.cluster_matrix(
            cluster, axes, combinations, contractions._dtype
        )
        budget -= density_cluster.nbytes

    weighted = {}
    for names, _, products in spec.amplitude_products:
        for left_weights, right_weights, _ in products:
            for name, combination in zip(
                names, (left_weights, right_weights), strict=True
            ):
                key = name, combination
                if not name.startswith("t") or key in weighted:
                    continue
                # A single unit-weight permutation already returns a cheap view.
                if len(combination) == 1 and combination[0][1] == 1:
                    continue
                operand = contractions._operands[name]
                if operand.nbytes <= budget:
                    weighted[key] = _lambda_products._weighted_view(
                        operand, combination
                    )
                    budget -= weighted[key].nbytes
    return weighted, density_cluster


class PreparedLambdaResidual:
    """Affine Lambda residual at fixed Fock matrix, integrals, and cluster amplitudes."""

    def __init__(self, spec, f, u, cluster, max_cache_bytes):
        fixed, (terms, pair, groups), self._linear = _partition(spec)
        contractions = spec.contractions(f, u, cluster)
        contractions.build_intermediates(fixed)
        self._spec = spec
        self._integrals = contractions._integrals
        self._cluster = cluster
        self._dtype = contractions._dtype
        self._fixed = {
            name: contractions._operands[name]
            for name, _, _ in fixed
            if name in contractions._operands
        }
        self._source = (
            *(
                contractions.evaluate(rows, amplitude.shape) if rows else None
                for rows, amplitude in zip(terms[:-2], cluster[:-2], strict=True)
            ),
            (
                contractions.evaluate(terms[-2], cluster[-2].shape, pair_terms=pair)
                if terms[-2] or pair
                else None
            ),
            (
                contractions.evaluate(
                    terms[-1], cluster[-1].shape, permutation_groups=groups
                )
                if terms[-1] or groups
                else None
            ),
        )
        self._weighted, self._density_cluster = _cache_weights(
            contractions, spec, max_cache_bytes
        )

    @property
    def source(self):
        """Return a fresh tuple of residual blocks at zero Lambda."""
        return tuple(
            value.copy() if value is not None else np.zeros(t.shape, dtype=self._dtype)
            for t, value in zip(self._cluster, self._source, strict=True)
        )

    def apply(self, *left):
        """Apply the homogeneous linear part of the residual to Lambda."""
        return self._evaluate(left, include_source=False)

    def __call__(self, *left):
        """Evaluate the full affine residual at Lambda."""
        return self._evaluate(left, include_source=True)

    def _evaluate(self, left, *, include_source):
        size = len(self._cluster)
        if len(left) != size:
            raise ValueError(f"expected {size} left amplitude blocks")
        values = self._spec.validate_amplitudes(*self._cluster, left=left)
        f, u = self._integrals["f"], self._integrals["u"]
        prepared = self
        if values[0].dtype != self._cluster[0].dtype:
            # The standalone kernel promotes T and Lambda together before
            # making intermediates. Rebuild in that dtype for this call.
            prepared = PreparedLambdaResidual(self._spec, f, u, values[:size], 0)
        contractions = prepared._spec.contractions(f, u, values[:size], values[size:])
        contractions._operands.update(prepared._fixed)
        result = prepared._linear.evaluate(
            contractions,
            weighted_amplitudes=prepared._weighted,
            density_cluster=prepared._density_cluster,
        )
        if include_source:
            for block, value in zip(result, prepared._source, strict=True):
                if value is not None:
                    block += value
        return result
