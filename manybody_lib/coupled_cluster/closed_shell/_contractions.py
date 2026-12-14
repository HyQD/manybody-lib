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


def _add_slabs(out, subscripts, operands, scale, slab_size, *, integral=None):
    inputs, output = subscripts.split("->")
    labels = inputs.split(",")
    if integral is None:
        label = output[0]
        size = out.shape[0]
    else:
        # Slice a free index of u_vvvv whenever possible. Some contractions
        # reduce all four indices, in which case sum the partial results.
        integral_labels = labels[integral]
        label = next(
            (index for index in output if index in integral_labels), integral_labels[0]
        )
        size = operands[integral].shape[integral_labels.index(label)]
    whole = slice(None)
    for start in range(0, size, slab_size):
        slab = slice(start, start + slab_size)
        sliced = tuple(
            operand[tuple(slab if index == label else whole for index in slots)]
            for operand, slots in zip(operands, labels, strict=True)
        )
        target = tuple(slab if index == label else whole for index in output)
        out[target] += scale * _contract(subscripts, sliced)


_LADDER_TRANSPOSE = {
    "cdij,abcd->abij": False,
    "cdij,cdab->abij": True,
    "abij,efab->efij": False,  # EOM right
    "efij,efab->abij": True,   # EOM left
}


def add_terms(
    out, terms, get_operand, *, slab_size=None, ladder=None, virtual_slab_size=None
):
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
        if virtual_slab_size is not None and "u_vvvv" in names:
            _add_slabs(
                out,
                subscripts,
                operands,
                scale,
                virtual_slab_size,
                integral=names.index("u_vvvv"),
            )
        elif slab_size is not None and out.shape[0] > slab_size:
            _add_slabs(out, subscripts, operands, scale, slab_size)
        else:
            out += scale * _contract(subscripts, operands)
