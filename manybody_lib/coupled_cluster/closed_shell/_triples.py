"""Array conventions and contractions for closed-shell triples kernels."""

from collections import defaultdict
from functools import cache
from string import ascii_letters

import numpy as np

from ..spin_orbital.ccdt._amplitudes import amplitudes as ccdt_amplitudes
from ..spin_orbital.ccsdt._amplitudes import amplitudes as ccsdt_amplitudes
from . import _contractions, _lambda_products
from ._common import numeric_array
from ._residual_contractions import ResidualContractions


def expanded_contractions(f, u, **amplitudes):
    """Form the common residual evaluator with dense original spatial integrals."""

    return ResidualContractions(f, numeric_array(u), **amplitudes)


def _contraction_key(subscripts, operands):
    """Match contractions up to dummy labels and output-axis order."""
    inputs, output = subscripts.split("->")
    labels = dict.fromkeys(inputs.replace(",", ""))
    rename = str.maketrans(dict(zip(labels, ascii_letters)))
    canonical_output = output.translate(rename)
    ordered_output = "".join(sorted(canonical_output))
    key = f"{inputs.translate(rename)}->{ordered_output}", operands
    axes = tuple(ordered_output.index(label) for label in canonical_output)
    return key, axes


@cache
def _share_triples_products(definitions):
    # Several six-index intermediates use the same amplitude products
    # with different weights. Only group products of input amplitudes,
    # which can be evaluated before any intermediate dependencies.
    amplitude_names = {"t1", "t2", "t3", "l1", "l2", "l3"}
    products = defaultdict(list)
    for name, spaces, terms in definitions:
        if len(spaces) != 6:
            continue
        for term in terms:
            _, _, subscripts, operands = term
            if not amplitude_names.issuperset(operands):
                continue
            key, axes = _contraction_key(subscripts, operands)
            products[key].append((name, spaces, term, axes))
    shared = {term: targets for term, targets in products.items() if len(targets) > 1}
    if not shared:
        return (), definitions
    used = {(name, term) for targets in shared.values() for name, _, term, _ in targets}
    remaining = tuple(
        (name, spaces, tuple(term for term in terms if (name, term) not in used))
        for name, spaces, terms in definitions
    )
    return tuple(shared.items()), remaining


def _add_permutations(result, representative, permutations):
    result += representative
    for axes in permutations:
        result += representative.transpose(axes)


class TriplesContractions(ResidualContractions):
    """Evaluate factorized residuals with a bounded four-virtual ladder."""

    def __init__(self, f, u, **amplitudes):
        super().__init__(f, numeric_array(u), **amplitudes)

    def _accumulate(self, result, terms):
        _contractions.add_terms(result, terms, self._operand, virtual_slab_size=4)

    def build_intermediates(
        self, definitions, *, amplitude_products=(), weighted_amplitudes=None
    ):
        """Build factorized blocks with shared and precombined amplitude products."""
        if not all(self._sizes.values()):
            return
        shared, definitions = _share_triples_products(definitions)
        if not (shared or amplitude_products):
            return super().build_intermediates(definitions)

        partial = (
            _lambda_products.evaluate_amplitude_products(
                self, amplitude_products, weighted_amplitudes
            )
            if amplitude_products
            else {}
        )
        for (subscripts, names), targets in shared:
            product = _contractions._contract(
                subscripts,
                tuple(self._operands[name] for name in names),
            )
            for name, spaces, (numerator, denominator, _, _), axes in targets:
                if name not in partial:
                    shape = tuple(self._sizes[space] for space in spaces)
                    partial[name] = np.zeros(shape, dtype=self._dtype)
                view = product.transpose(axes)
                scale = numerator / denominator
                partial[name] += view if scale == 1 else scale * view
            del product, view
        for name, spaces, terms in definitions:
            if name in partial:
                result = partial.pop(name)
                self._accumulate(result, terms)
                self._operands[name] = result
            else:
                super().build_intermediates(((name, spaces, terms),))

    def evaluate(self, terms, shape, *, pair_terms=(), permutation_groups=()):
        result = super().evaluate(terms, shape, pair_terms=pair_terms)
        if permutation_groups and result.size:
            representative = np.empty_like(result)
            for permutations, group_terms in permutation_groups:
                representative.fill(0)
                self._accumulate(representative, group_terms)
                _add_permutations(result, representative, permutations)
        return result


__all__ = [
    "TriplesContractions",
    "ccdt_amplitudes",
    "ccsdt_amplitudes",
    "expanded_contractions",
]
