"""Evaluate generated contractions of weighted amplitude permutations."""

import numpy as np

from . import _contractions


def _weighted_view(array, weights):
    (axes, scale), *tail = weights
    view = array.transpose(axes)
    if not tail:
        return view if scale == 1 else scale * view
    result = np.empty(view.shape, dtype=view.dtype)
    np.multiply(view, scale, out=result)
    for axes, scale in tail:
        view = array.transpose(axes)
        if scale == 1:
            result += view
        elif scale == -1:
            result -= view
        else:
            result += scale * view
    return result


def evaluate_amplitude_products(contractions, plans, weighted_amplitudes):
    """Evaluate reusable Lambda products and return their partial sums."""
    cached = {} if weighted_amplitudes is None else weighted_amplitudes

    def weighted_operand(name, weights):
        key = name, weights
        if key in cached:
            return cached[key]
        return _weighted_view(contractions._operands[name], weights)

    partial = {}
    for (left, right), subscripts, products in plans:
        for left_weights, right_weights, targets in products:
            product = _contractions._contract(
                subscripts,
                (
                    weighted_operand(left, left_weights),
                    weighted_operand(right, right_weights),
                ),
            )
            for name, spaces, axes, scale in targets:
                if name not in partial:
                    shape = tuple(contractions._sizes[space] for space in spaces)
                    partial[name] = np.zeros(shape, dtype=contractions._dtype)
                view = product.transpose(axes)
                if scale == 1:
                    partial[name] += view
                elif scale == -1:
                    partial[name] -= view
                else:
                    partial[name] += scale * view
            del view, product
    return partial
