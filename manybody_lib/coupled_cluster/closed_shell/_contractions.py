"""Evaluate generated closed-shell coupled-cluster tensor contractions."""

from functools import lru_cache

from opt_einsum import contract_expression


@lru_cache(maxsize=2048)
def _contraction(subscripts, shapes):
    return contract_expression(
        subscripts, *shapes, optimize="greedy", memory_limit="max_input"
    )


def _contract(subscripts, operands):
    shapes = tuple(operand.shape for operand in operands)
    return _contraction(subscripts, shapes)(*operands)


def _add_slabs(out, subscripts, operands, scale, slab_size):
    # Tile the first output index by slicing the same free index in the inputs.
    inputs, output = subscripts.split("->")
    first = output[0]
    masks = tuple(tuple(label == first for label in slots) for slots in inputs.split(","))
    whole = slice(None)
    for start in range(0, out.shape[0], slab_size):
        slab = slice(start, start + slab_size)
        sliced = tuple(
            operand[tuple(slab if match else whole for match in mask)]
            for operand, mask in zip(operands, masks, strict=True)
        )
        out[slab] += scale * _contract(subscripts, sliced)


_LADDER_TRANSPOSE = {"cdij,abcd->abij": False, "cdij,cdab->abij": True}


def add_terms(out, terms, get_operand, *, slab_size=None, ladder=None):
    """Accumulate generated contractions into a scalar or a tensor block."""
    if not out.size:
        return
    for numerator, denominator, subscripts, names in terms:
        scale = numerator / denominator
        if ladder is not None and len(names) == 2 and names[1] == "u_vvvv":
            product = ladder.apply(
                get_operand(names[0]), transpose=_LADDER_TRANSPOSE[subscripts],
            )
            if scale != 1:
                product *= scale
            out += product
            continue
        operands = tuple(get_operand(name) for name in names)
        if any(not operand.size for operand in operands):
            continue
        if slab_size is not None and out.shape[0] > slab_size:
            _add_slabs(out, subscripts, operands, scale, slab_size)
        else:
            out += scale * _contract(subscripts, operands)
