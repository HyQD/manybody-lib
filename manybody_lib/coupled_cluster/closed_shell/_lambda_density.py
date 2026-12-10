"""Shared four-virtual partial densities in closed-shell triples residuals."""

from collections import defaultdict
from functools import cache

import numpy as np

from . import _contractions

# The retained density at small sizes and the slabs at large sizes use up to
# this many bytes, or one virtual-index slice when even that slice is larger.
_DENSITY_WORKSPACE_BYTES = 16 * 1024**2


def _indices(subscripts):
    inputs, output = subscripts.split("->")
    return tuple(inputs.split(",")), output


@cache
def _density_plan(name, producer_terms, consumers):
    first = producer_terms[0]
    (left_labels, right_labels), output = _indices(first[2])
    left_name, right_name = first[3]
    permutations = defaultdict(list)
    for numerator, denominator, subscripts, operands in producer_terms:
        (left, right), term_output = _indices(subscripts)
        if (left, term_output, operands) != (left_labels, output, first[3]):
            raise ValueError(
                "Expected a fixed multiplier operand in the partial density"
            )
        permutation = tuple(right.index(label) for label in right_labels)
        permutations[numerator / denominator].append(permutation)

    right_free = tuple(label for label in right_labels if label in output)
    left_free = tuple(label for label in left_labels if label in output)
    summed = tuple(label for label in right_labels if label not in output)
    right_axes = tuple(right_labels.index(label) for label in (*right_free, *summed))
    left_axes = tuple(left_labels.index(label) for label in (*left_free, *summed))
    matrix_labels = right_free + left_free
    output_axes = tuple(matrix_labels.index(label) for label in output)

    # Slice a multiplier index that remains free in all the consumers when
    # possible. The weighted cluster operand then serves every slab.
    plans = []
    free_axes = {output.index(label) for label in left_free}
    for rank, (numerator, denominator, subscripts, operands) in consumers:
        labels, free = _indices(subscripts)
        density_axis_labels = labels[operands.index(name)]
        free_axes.intersection_update(
            axis for axis, label in enumerate(density_axis_labels) if label in free
        )
        plans.append(
            (rank, numerator / denominator, subscripts, operands, labels, free)
        )
    slab_axis = min(free_axes) if free_axes else output.index(left_free[0])
    left_slab_axis = left_labels.index(output[slab_axis])
    planned_consumers = tuple(
        (
            rank,
            scale,
            subscripts,
            operands,
            labels,
            free,
            labels[operands.index(name)][slab_axis],
        )
        for rank, scale, subscripts, operands, labels, free in plans
    )
    return (
        left_name,
        right_name,
        left_axes,
        right_axes,
        output_axes,
        left_slab_axis,
        tuple((scale, tuple(axes)) for scale, axes in permutations.items()),
        planned_consumers,
    )


def _weighted_cluster(cluster, combinations, dtype):
    result = None
    for weight, axes in combinations:
        subtotal = np.array(
            cluster.transpose(axes[0]), dtype=dtype, order="C", copy=True
        )
        for permutation in axes[1:]:
            subtotal += cluster.transpose(permutation)
        if weight != 1:
            subtotal *= weight
        if result is None:
            result = subtotal
        else:
            result += subtotal
    return result


def cluster_matrix(cluster, axes, combinations, dtype):
    """Put the weighted cluster triples in the matrix-product axis order."""
    weighted = _weighted_cluster(cluster, combinations, dtype)
    return weighted.transpose(axes).reshape(cluster.shape[0] ** 2, -1)


def add_shared_density(contractions, density_specs, singles, doubles, *, cluster=None):
    """Accumulate one partial density into its singles and doubles consumers."""
    if not doubles.size:
        return

    name, producer_terms, consumers = density_specs
    (
        left_name,
        right_name,
        left_axes,
        right_axes,
        output_axes,
        left_slab_axis,
        combinations,
        planned_consumers,
    ) = _density_plan(name, producer_terms, consumers)
    nvir = doubles.shape[0]
    dtype = contractions._dtype
    slab_width = max(
        1, min(nvir, _DENSITY_WORKSPACE_BYTES // (dtype.itemsize * nvir**3))
    )
    get_operand = contractions._operand
    multiplier = get_operand(left_name)
    if cluster is None:
        cluster = cluster_matrix(get_operand(right_name), right_axes, combinations, dtype)
    outputs = (singles, doubles)
    other_operands = tuple(
        tuple(None if operand == name else get_operand(operand) for operand in operands)
        for _, _, _, operands, _, _, _ in planned_consumers
    )
    whole = slice(None)
    for start in range(0, nvir, slab_width):
        slab = slice(start, min(nvir, start + slab_width))
        width = slab.stop - slab.start
        selectors = [whole] * multiplier.ndim
        selectors[left_slab_axis] = slab
        left = multiplier[tuple(selectors)].transpose(left_axes)
        # This bilinear contraction pairs the occupied and virtual summed
        # indices in the same order. Transpose without conjugation.
        density = (
            (cluster @ left.reshape(width * nvir, -1).T)
            .reshape(nvir, nvir, *left.shape[:2])
            .transpose(output_axes)
        )
        for (rank, scale, subscripts, _, labels, free, label), operands in zip(
            planned_consumers, other_operands, strict=True
        ):
            sliced = tuple(
                (
                    density
                    if operand is None
                    else operand[
                        tuple(slab if index == label else whole for index in axes)
                    ]
                )
                for axes, operand in zip(labels, operands, strict=True)
            )
            target = tuple(slab if index == label else whole for index in free)
            outputs[rank - 1][target] += scale * _contractions._contract(
                subscripts, sliced
            )
