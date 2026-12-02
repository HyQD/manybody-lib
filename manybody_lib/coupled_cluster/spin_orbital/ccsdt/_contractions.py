"""Evaluate the generated CCSDT contractions using NumPy and opt_einsum."""

from collections import defaultdict
from functools import lru_cache

from opt_einsum import contract_expression


@lru_cache(maxsize=512)
def _expression(equation, shapes):
    return contract_expression(
        equation, *shapes, optimize="greedy", memory_limit="max_input"
    )


def _contract(subscripts, arrays):
    return _expression(subscripts, tuple(array.shape for array in arrays))(*arrays)


def _operand(name, arrays, integrals):
    if name not in arrays:
        kind, block = name.split("_", 1)
        if kind == "f":
            slices = {"o": integrals.o, "v": integrals.v}
            arrays[name] = integrals.f[slices[block[0]], slices[block[1]]]
        else:
            arrays[name] = integrals.block(block)
    return arrays[name]


def _add_permutations(out, value, actions, scale):
    for sign, axes in actions:
        out += (sign * scale) * value.transpose(axes)


def _add_slabs(out, subscripts, operands, actions, scale, slab_size):
    # Each permutation maps the first output axis to an axis of the base
    # contraction. Reuse a contracted slab for permutations with that axis.
    groups = defaultdict(list)
    for sign, axes in actions:
        groups[axes[0]].append((sign, axes))
    input_labels, output_labels = subscripts.split("->")
    for axis, permutations in groups.items():
        label = output_labels[axis]
        masks = [
            tuple(index == label for index in labels)
            for labels in input_labels.split(",")
        ]
        for start in range(0, out.shape[0], slab_size):
            slab = slice(start, start + slab_size)
            inputs = [
                array[tuple(slab if sliced else slice(None) for sliced in mask)]
                for array, mask in zip(operands, masks, strict=True)
            ]
            value = _contract(subscripts, inputs)
            _add_permutations(out[slab], value, permutations, scale)


def add_terms(out, terms, arrays, *, integrals=None, slab_size=None):
    """Accumulate a tuple of generated terms in a supplied output block."""
    if not out.size:
        return out
    for numerator, denominator, subscripts, names, actions in terms:
        operands = [_operand(name, arrays, integrals) for name in names]
        if not all(array.size for array in operands):
            continue
        scale = numerator / denominator
        if slab_size is not None and out.shape[0] > slab_size:
            _add_slabs(out, subscripts, operands, actions, scale, slab_size)
        else:
            value = _contract(subscripts, operands)
            _add_permutations(out, value, actions, scale)
    return out
