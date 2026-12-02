"""Derive spin-orbital CC determinant overlaps and rank weights by Wick pairing."""

import argparse
from itertools import product
from math import factorial, prod

from sympy import Dummy, Rational, Symbol, expand

if __package__:
    from ._ccsd.algebra import canonicalize_products
    from ._ccsd.projection import _direct_pairings, _excitation_vertex
    from .spin_orbital_ccsd_residuals import latex_equations
else:
    from _ccsd.algebra import canonicalize_products
    from _ccsd.projection import _direct_pairings, _excitation_vertex
    from spin_orbital_ccsd_residuals import latex_equations


_RANKS = {"ccs": (1,), "ccd": (2,), "ccsd": (1, 2), "ccsdt": (1, 2, 3)}


def _exponential_projection(left, right, total_rank, ranks, scale):
    """Project the rank-selected terms of exp(sum_r scale(r) T_r)."""
    if total_rank < 0:
        return 0

    def contractions():
        powers = (range(total_rank // rank + 1) for rank in ranks)
        for counts in product(*powers):
            if sum(rank * count for rank, count in zip(ranks, counts)) != total_rank:
                continue
            cluster = tuple(
                _excitation_vertex(rank, "T", amplitude="t")
                for rank, count in zip(ranks, counts)
                for _ in range(count)
            )
            vertices = (*left, *cluster, *right)
            fields = tuple(field for vertex in vertices for field in vertex.fields)
            factors = tuple(factor for vertex in vertices for factor in vertex.factors)
            coefficient = prod(vertex.weight for vertex in vertices) * prod(
                Rational(1, factorial(count)) * scale(rank) ** count
                for rank, count in zip(ranks, counts)
            )
            for sign, pairs in _direct_pairings(fields, frozenset()):
                substitutions = {}
                for first, second in pairs:
                    if isinstance(second, Dummy):
                        substitutions[second] = first
                    else:
                        substitutions[first] = second
                descriptors = [
                    (
                        name,
                        tuple(substitutions.get(p, p) for p in upper),
                        tuple(substitutions.get(q, q) for q in lower),
                    )
                    for name, upper, lower in factors
                ]
                yield sign * coefficient, descriptors

    return canonicalize_products(contractions())


def derive_overlaps_and_rank_products(method):
    """Return the bare-basis right/left overlaps and coefficients before taking Re."""
    ranks = _RANKS[method]
    lambdas = {
        rank: _excitation_vertex(rank, "L", bra=True, amplitude="l") for rank in ranks
    }
    right_overlaps = {0: 1}
    left_overlaps = {}
    for rank in range(max(ranks) + 1):
        if rank:
            bra = _excitation_vertex(rank, "bra", bra=True, free=True)
            ket = (_excitation_vertex(rank, "ket", free=True),)
            right_overlaps[rank] = _exponential_projection(
                (bra,), (), rank, ranks, lambda _: 1
            )
        else:
            ket = ()
        left_overlaps[rank] = (1 if rank == 0 else 0) + sum(
            _exponential_projection((vertex,), ket, n - rank, ranks, lambda _: -1)
            for n, vertex in lambdas.items()
        )

    z = Symbol("z")
    # Combine exp(-T) with the rank-scaled right exponential.
    generating = expand(
        1
        + sum(
            _exponential_projection((vertex,), (), rank, ranks, lambda r: z**r - 1)
            for rank, vertex in lambdas.items()
        )
    )
    weights = {rank: generating.coeff(z, rank) for rank in right_overlaps}
    return right_overlaps, left_overlaps, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=_RANKS, default="ccsdt")
    options = parser.parse_args()
    right, left, weights = derive_overlaps_and_rank_products(options.method)
    equations = {}
    for r in right:
        occ, virt = "ijk"[:r], "abc"[:r]
        right_label = rf"c_{{{occ}}}^{{{virt}}}" if r else "c_0"
        left_label = rf"\widetilde c_{{{virt}}}^{{{occ}}}" if r else r"\widetilde c_0"
        equations[right_label] = expand(right[r])
        equations[left_label] = expand(left[r])
    equations.update(
        (rf"\mathcal{{W}}_{r}", expression) for r, expression in weights.items()
    )
    print(r"% W_r = \operatorname{Re}(\mathcal{W}_r)")
    print(latex_equations(equations))


if __name__ == "__main__":
    main()
