"""Triples corrections to spin-orbital CCSD reference-normal-ordered densities."""

from .algebra import canonicalize_products
from .projection import (
    _Vertex,
    _contract_products,
    _excitation_vertex,
    _field,
    _normal_order,
)
from .rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS


def _normal_density_correction(indices, left_components):
    rank = len(indices) // 2
    creators, annihilators = indices[:rank], indices[rank:]
    electron_word = tuple(_field(index, True, "H") for index in creators) + tuple(
        _field(index, False, "H") for index in reversed(annihilators)
    )
    fields, sign = _normal_order(electron_word)
    operator = _Vertex(fields, (), sign)
    return canonicalize_products(
        product
        for left_rank, left in enumerate(left_components)
        for product in _contract_products(
            operator,
            left,
            None,
            minimum_triples=int(left_rank < 3),
            maximum_triples=1,
        )
    )


def derive_rdm_corrections():
    """Return normal-ordered triples increments for every independent block.

    The biorthogonal matrix element is linear in Lambda. For Lambda rank
    zero through two, only products containing T3 contribute to the
    increment. For Lambda3, every allowed product contributes. The total
    right excitation rank is bounded by the Lambda rank plus the operator
    rank, so these one- and two-body operators allow at most one T3.
    """
    left_components = (
        None,
        *(_excitation_vertex(rank, "L", bra=True, amplitude="l") for rank in (1, 2, 3)),
    )
    return {
        key: {
            block: _normal_density_correction(indices, left_components)
            for block, indices in blocks.items()
        }
        for key, blocks in (("one", ONE_BODY_BLOCKS), ("two", TWO_BODY_BLOCKS))
    }
