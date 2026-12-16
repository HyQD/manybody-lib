"""Evaluate generated closed-shell coupled-cluster tensor contractions."""

from functools import lru_cache

from opt_einsum import contract_expression


@lru_cache(maxsize=2048)
def _contraction(subscripts, shapes):
    expression = contract_expression(
        subscripts, *shapes, optimize="greedy", memory_limit="max_input"
    )
    if any(len(step[0]) > 2 for step in expression.contraction_list):
        # When every remaining pair exceeds the limit, opt_einsum contracts
        # all the operands at once. That loop scales with the product of all
        # index ranges and bypasses BLAS. Keep the contraction pairwise.
        expression = contract_expression(subscripts, *shapes, optimize="greedy")
    return expression


def _contract(subscripts, operands):
    shapes = tuple(operand.shape for operand in operands)
    return _contraction(subscripts, shapes)(*operands)


def _add_slabs(out, subscripts, operands, scale, slab_size):
    inputs, output = subscripts.split("->")
    labels = inputs.split(",")
    label = output[0]
    for start in range(0, out.shape[0], slab_size):
        slab = slice(start, start + slab_size)
        sliced = tuple(
            operand[tuple(slab if index == label else slice(None) for index in slots)]
            for operand, slots in zip(operands, labels, strict=True)
        )
        out[slab] += scale * _contract(subscripts, sliced)


_LADDER_TRANSPOSE = {
    "cdij,abcd->abij": False,
    "cdij,cdab->abij": True,
    "abij,efab->efij": False,  # EOM right
    "efij,efab->abij": True,   # EOM left
}


def add_terms(out, terms, get_operand, *, slab_size=None, ladder=None):
    """Accumulate generated contractions into a scalar or a tensor block."""
    if not out.size:
        return
    for numerator, denominator, subscripts, names in terms:
        scale = numerator / denominator
        if ladder is not None and len(names) == 2 and names[1] in ("u_vvvv", "v_vvvv"):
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
