"""Derive the CCSDT left residuals from the right residual polynomials."""

from itertools import permutations, product
from math import factorial

from sympy import Add, Dummy, Rational, Symbol

from .algebra import _expression_products, canonicalize, canonicalize_products


def _index_groups(rank, constructor):
    return (
        tuple(constructor(a, above_fermi=True) for a in "abc"[:rank]),
        tuple(constructor(i, below_fermi=True) for i in "ijk"[:rank]),
    )


def _signed_permutations(indices):
    for order in permutations(range(len(indices))):
        inversions = sum(
            first > second
            for position, first in enumerate(order)
            for second in order[position + 1 :]
        )
        yield (-1) ** inversions, {
            label: indices[position] for label, position in zip(indices, order)
        }


def _rename_descriptors(descriptors, replacements):
    return [
        (
            name,
            tuple(replacements.get(index, index) for index in upper),
            tuple(replacements.get(index, index) for index in lower),
        )
        for name, upper, lower in descriptors
    ]


def _antisymmetrize(expression, upper, lower):
    return canonicalize(
        Add(
            *(
                upper_sign * lower_sign * expression.xreplace(upper_map | lower_map)
                for (upper_sign, upper_map), (lower_sign, lower_map) in product(
                    _signed_permutations(upper), _signed_permutations(lower)
                )
            )
        )
    )


def _lagrangian_gradients(sources, ranks):
    """Differentiate (source rank, residual) pairs in independent coordinates.

    The Lagrangian term of rank r is Lambda_r.R_r/(r!)**2 over all
    ordered labels. A source of rank zero represents the scalar energy.
    Differentiate each occurrence of a T tensor by fixing its index slots
    in one order and then antisymmetrizing the resulting free indices.
    There is no division by the derivative rank's factorials: the left
    residual is the derivative with respect to an independent amplitude.
    """
    external = {rank: _index_groups(rank, Symbol) for rank in ranks}
    bare = {rank: [] for rank in ranks}
    for source_rank, source in sources:
        source_virtual, source_occupied = _index_groups(source_rank, Symbol)
        dummy_virtual, dummy_occupied = _index_groups(source_rank, Dummy)
        to_dummy = dict(
            zip(source_virtual + source_occupied, dummy_virtual + dummy_occupied)
        )
        weight = Rational(1, factorial(source_rank) ** 2)
        lambda_factor = [("l", source_occupied, source_virtual)] if source_rank else []
        for coefficient, tensors in _expression_products(source):
            for position, (name, current_upper, current_lower) in enumerate(tensors):
                rank = len(current_upper)
                if name != "t" or rank not in external:
                    continue
                upper, lower = external[rank]
                replacements = to_dummy | dict(
                    zip((*current_upper, *current_lower), upper + lower)
                )
                others = lambda_factor + tensors[:position] + tensors[position + 1 :]
                bare[rank].append(
                    (weight * coefficient, _rename_descriptors(others, replacements))
                )

    gradients = {}
    for rank, (upper, lower) in external.items():
        seed = canonicalize_products(bare[rank])
        gradients[f"l{rank}"] = (
            _antisymmetrize(seed, upper, lower) if rank > 1 else seed
        )
    return gradients


def derive_left_corrections(right):
    """Return Λ1/Λ2 increments relative to CCSD and the full Λ3 residual.

    ``right`` contains the expanded T1/T2 increments (``t1``, ``t2``)
    and the full T3 equation (``t3``). Their free labels are taken from
    ``abc`` and ``ijk`` in order of rank. These terms supply the entire
    Lagrangian difference because its energy has no explicit T3 term.
    """
    ranks = (1, 2, 3)
    sources = ((rank, right[f"t{rank}"]) for rank in ranks)
    return _lagrangian_gradients(sources, ranks)
