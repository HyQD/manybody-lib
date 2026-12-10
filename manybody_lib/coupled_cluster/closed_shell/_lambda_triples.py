"""Share contractions across the closed-shell Lambda residual blocks."""

from collections import defaultdict
from functools import cache

import numpy as np

from . import _contractions, _lambda_density, _triples
from ._triples import _contraction_key


@cache
def _output_schedule(polynomials, shared_density):
    """Collect equal contractions and the destinations of their results."""

    products = defaultdict(list)
    for slot, terms in enumerate(polynomials):
        for term in terms:
            _, _, subscripts, names = term
            if len(names) > 1:
                key, axes = _contraction_key(subscripts, names)
                products[key].append((slot, term, axes))

    shared = tuple((key, uses) for key, uses in products.items() if len(uses) > 1)
    used = {(slot, term) for _, uses in shared for slot, term, _ in uses}
    ordinary = tuple(
        tuple(term for term in terms if (slot, term) not in used)
        for slot, terms in enumerate(polynomials)
    )
    _, producer, consumers = shared_density
    stages = (
        *(names for (_, names), _ in shared),
        *(tuple(name for term in rows for name in term[3]) for rows in ordinary),
        tuple(name for term in producer for name in term[3])
        + tuple(name for _, term in consumers for name in term[3]),
    )
    # The evaluator is local to one residual call. Drop completed
    # intermediates so later contractions can reuse their memory.
    last_use = {name: stage for stage, names in enumerate(stages) for name in names}
    release = [[] for _ in stages]
    for name, stage in last_use.items():
        release[stage].append(name)
    return shared, ordinary, tuple(tuple(names) for names in release[:-1])


def evaluate_lambda(
    contractions, sectors, *, doubles_pair, triples_groups, shared_density,
    density_cluster=None,
):
    """Build each residual together with its permutation representatives."""

    shapes, terms = zip(*sectors, strict=True)
    outputs = tuple(np.zeros(shape, dtype=contractions._dtype) for shape in shapes)
    if not outputs[-1].size:
        return outputs

    representatives = (
        np.zeros_like(outputs[-2]),
        *(np.zeros_like(outputs[-1]) for _ in triples_groups),
    )
    targets = (*outputs, *representatives)
    polynomials = (*terms, doubles_pair, *(rows for _, rows in triples_groups))
    shared, ordinary, releases = _output_schedule(polynomials, shared_density)
    release = iter(releases)

    for (subscripts, names), uses in shared:
        if "u_vvvv" in names:
            slot, _, axes = uses[0]
            target_shape = targets[slot].shape
            shape = tuple(target_shape[axes.index(i)] for i in range(len(axes)))
            # Keep the existing bounded integral slabs for the shared product.
            product = contractions.evaluate(((1, 1, subscripts, names),), shape)
        else:
            product = _contractions._contract(
                subscripts, tuple(contractions._operand(name) for name in names)
            )
        for slot, (numerator, denominator, _, _), axes in uses:
            view = product.transpose(axes)
            scale = numerator / denominator
            target = targets[slot]
            target += view if scale == 1 else scale * view
        del product, view
        for name in next(release):
            contractions._operands.pop(name, None)

    for target, rows in zip(targets, ordinary, strict=True):
        contractions._accumulate(target, rows)
        for name in next(release):
            contractions._operands.pop(name, None)

    singles = outputs[0] if len(outputs) == 3 else None
    _lambda_density.add_shared_density(
        contractions, shared_density, singles, outputs[-2], cluster=density_cluster
    )
    pair = representatives[0]
    doubles = outputs[-2]
    doubles += pair
    doubles += pair.transpose(1, 0, 3, 2)
    for (axes, _), representative in zip(
        triples_groups, representatives[1:], strict=True
    ):
        _triples._add_permutations(outputs[-1], representative, axes)
    return outputs
