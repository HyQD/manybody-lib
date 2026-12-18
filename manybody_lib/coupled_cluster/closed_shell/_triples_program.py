"""Evaluate the generated compact triples program with a bounded workspace."""

from functools import lru_cache
from itertools import permutations

import numpy as np

from ._contractions import _contract


# Contractions with larger operands run in slabs of about this size, so the
# transposed copies made for matrix products stay small.
_BLOCK_BYTES = 32 * 1024**2
# Symmetric contractions run over a triangle of this many virtual blocks.
_TRIANGLE_BLOCKS = 8
_TRIANGLE_MIN_ELEMENTS = 1 << 16


@lru_cache(maxsize=64)
def _schedule(program, targets, given, absent):
    """Select the blocks that the targets need and the last use of each block."""
    needed, blocks = set(targets), []
    for name, spaces, rows in reversed(program):
        if name not in needed or name in given:
            continue
        rows = tuple(row for row in rows if absent.isdisjoint(row[3]))
        blocks.append((name, spaces, rows))
        needed.update(operand for row in rows for operand in row[3])
    blocks.reverse()
    missing = needed - given - {name for name, _, _ in blocks}
    if missing:
        raise KeyError(f"missing operands: {sorted(missing)}")
    last_use = {}
    for position, (name, _, rows) in enumerate(blocks):
        last_use[name] = position
        for row in rows:
            last_use.update(dict.fromkeys(row[3], position))
    release = [[] for _ in blocks]
    for name, position in last_use.items():
        if name not in targets:
            release[position].append(name)
    return tuple(
        (*block, tuple(names)) for block, names in zip(blocks, release, strict=True)
    )


def required_operands(program, targets, *, absent=()):
    """Return the operands that the program reads but does not define."""
    defined = {name for name, _, _ in program}
    needed = set(targets)
    for name, _, rows in reversed(program):
        if name in needed:
            needed.update(
                operand
                for row in rows
                if set(absent).isdisjoint(row[3])
                for operand in row[3]
            )
    return needed - defined


def run(program, targets, operands, *, sizes, dtype, absent=()):
    """Return the target blocks. Other blocks are released after their last use.

    ``absent`` names operands that are identically zero, such as the singles
    multiplier in RCCDT.
    """
    values = dict(operands)
    schedule = _schedule(
        program, tuple(targets), frozenset(operands), frozenset(absent)
    )
    for name, spaces, rows, finished in schedule:
        values[name] = _evaluate(spaces, rows, values, sizes, dtype)
        for operand in finished:
            del values[operand]
    return {name: values[name] for name in targets}


def _evaluate(spaces, rows, values, sizes, dtype):
    if len(rows) == 1:
        ((numerator, denominator, subscripts, names, _),) = rows
        source, output = subscripts.split("->")
        # Blocks are never modified once complete, so a plain copy is a view.
        if (source, numerator, denominator) == (output, 1, 1):
            if values[names[0]].dtype == dtype:
                return values[names[0]]
    out = np.zeros(tuple(sizes[space] for space in spaces), dtype=dtype)
    for numerator, denominator, subscripts, names, pair in rows:
        operands = tuple(values[name] for name in names)
        _add(out, numerator / denominator, subscripts, operands, pair)
    return out


def _add(out, scale, subscripts, operands, pair):
    """Accumulate one contraction, by slabs or over a triangle when that helps."""
    terms, output = subscripts.split("->")
    terms = terms.split(",")
    arrays = (*zip(terms, operands, strict=True), (output, out))
    largest = max(array.nbytes for _, array in arrays)
    large = [labels for labels, array in arrays if array.nbytes > _BLOCK_BYTES]
    triangle = pair and max(a.size for _, a in arrays) >= _TRIANGLE_MIN_ELEMENTS

    def accumulate(slices, weight):
        block = out[tuple(slices.get(label, slice(None)) for label in output)]
        sliced = tuple(
            operand[tuple(slices.get(label, slice(None)) for label in labels)]
            for labels, operand in zip(terms, operands, strict=True)
        )
        product = _contract(subscripts, sliced)
        block += product if weight == 1 else weight * product

    if triangle:
        label, other = pair
    else:
        label = next(
            (
                label
                for label in output + "".join(terms)
                if all(label in labels for labels in large)
            ),
            None,
        )
        if not large or label is None:
            accumulate({}, scale)
            return

    size = next(
        array.shape[labels.index(label)] for labels, array in arrays if label in labels
    )
    blocks = max(
        -(-largest // _BLOCK_BYTES) if large else 1, _TRIANGLE_BLOCKS if triangle else 1
    )
    step = max(1, -(-size // blocks))
    for start in range(0, size, step):
        slab = slice(start, min(start + step, size))
        if triangle:
            # Each pair of distinct blocks stands for both of its orders.
            if start:
                accumulate({label: slab, other: slice(0, start)}, 2 * scale)
            accumulate({label: slab, other: slab}, scale)
        else:
            accumulate({label: slab}, scale)


_ORDERS = tuple(permutations(range(3)))


def _remove_null(block, axis):
    """Subtract the mean over permutations of three occupied axes."""
    lead = tuple(range(axis))
    mean = sum(
        (block.transpose(*lead, *(axis + k for k in order)) for order in _ORDERS[1:]),
        start=block,
    )
    mean /= len(_ORDERS)
    block -= mean


def physical_component(triples, dtype):
    """Return the triples tensor without its occupied-symmetric component."""
    result = np.array(triples, dtype=dtype, order="C")
    for block in result:
        for row in block:
            _remove_null(row, 1)
    return result


def sum_physical_columns(triples):
    """Sum the six column permutations in place and project the result.

    All elements that belong to one set of virtual labels are updated together,
    which needs no second triples tensor.
    """
    nvir = triples.shape[0]
    for a in range(nvir):
        for b in range(a, nvir):
            tail = slice(b, nvir)
            labels = (a, b, tail)
            blocks = []
            for order in _ORDERS:
                block = triples[tuple(labels[k] for k in order)]
                # Axis zero runs over the last label c >= b in every block.
                blocks.append((block, (0, *(1 + k for k in order))))
            total = np.zeros_like(blocks[0][0])
            for (block, axes), order in zip(blocks, _ORDERS, strict=True):
                # The occupied axis at position n belongs to column order[n].
                total += block.transpose(np.argsort(axes))
            _remove_null(total, 1)
            for block, axes in blocks:
                block[...] = total.transpose(axes)
    return triples


def sum_pairs(doubles):
    """Add the simultaneous exchange of both doubles columns."""
    return doubles + doubles.transpose(1, 0, 3, 2)
