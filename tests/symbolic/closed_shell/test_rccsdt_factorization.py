"""Compare the factored sectors and the mixed Appendix B density contribution."""

from itertools import permutations

from manybody_lib.symbolic.closed_shell import Expression, Term, occupied, permute_expression, virtual
from manybody_lib.symbolic.closed_shell.equations.rccsd_factorization import (
    TensorDefinition,
    _expand,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt import derive_rccsdt_left, derive_rccsdt_right
from manybody_lib.symbolic.closed_shell.equations.rccsdt_factorization import factor_rccsdt
from manybody_lib.symbolic.closed_shell.equations.rccsdt_rdms import _operator_density
from manybody_lib.symbolic.closed_shell.hamiltonian import TWO_ELECTRON
from manybody_lib.symbolic.closed_shell.manifolds.rccsd import RCCSD_T2
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import RCCSDT_LAMBDA3
from manybody_lib.symbolic.closed_shell.tensors import Tensor, TensorSymbol


def test_factored_rccsdt_and_rccdt_residuals():
    # The generator checks exact expansion of every sector as it builds them.
    factored = factor_rccsdt()
    assert tuple(method.method for method in factored.methods) == ("ccsdt", "ccdt")
    assert any(definition.symbol.rank == 6 for definition in factored.intermediates)
    for method, ranks in zip(
        factored.methods, ((1, 2, 3), (2, 3)), strict=True
    ):
        assert tuple(block.rank for block in method.right) == (0, *ranks)
        assert tuple(block.rank for block in method.left) == ranks
        for blocks, baseline in (
            (method.right, derive_rccsdt_right(method.method)),
            (method.left, derive_rccsdt_left(method.method)),
        ):
            triples = blocks[-1].polynomial
            assert triples.displayed_term_count < baseline.triples.term_count


def _mixed_density(symbol, indices):
    density = _operator_density(2, indices)
    terms = tuple(
        term
        for term in density
        if len(term.factors) == 2
        and {factor.symbol for factor in term.factors if isinstance(factor, Tensor)}
        == {RCCSD_T2, RCCSDT_LAMBDA3}
    )
    # The working density symbol has the annihilation slots as superscripts.
    return TensorDefinition(symbol, indices[2:] + indices[:2], Expression(terms))


def _is_mixed_density_contraction(term):
    if len(term.factors) != 3:
        return False
    factors = {factor.symbol: factor for factor in term.factors if isinstance(factor, Tensor)}
    if factors.keys() != {RCCSD_T2, RCCSDT_LAMBDA3, TWO_ELECTRON}:
        return False
    common = set(factors[RCCSD_T2].indices) & set(factors[RCCSDT_LAMBDA3].indices)
    return (
        len(common) == 3
        and all(index.is_dummy for index in common)
        and common.isdisjoint(factors[TWO_ELECTRON].indices)
    )


def test_matthews_mixed_partial_density_terms_in_left_triples():
    a, b, c = map(virtual, "abc")
    i, j, k = map(occupied, "ijk")
    e, m = virtual("e", dummy=True), occupied("m", dummy=True)
    gamma_v = TensorSymbol("gamma_v", 4, 2)
    gamma_o = TensorSymbol("gamma_o", 4, 2)
    defs = {
        gamma_v: _mixed_density(gamma_v, (a, b, c, i)),
        gamma_o: _mixed_density(gamma_o, (a, i, j, k)),
    }
    u = TWO_ELECTRON
    # Spin-resolved, metric-converted form of the two mixed-density terms
    # in (B.3) after discarding the Lambda4 contributions to those densities.
    representative = Expression.from_terms(
        (
            Term(1, (gamma_v(e, j, a, b), u(i, k, c, e))),
            Term(-2, (gamma_v(e, j, a, b), u(i, k, e, c))),
            Term(1, (gamma_v(e, k, a, b), u(i, j, e, c))),
            Term(-1, (gamma_o(i, j, a, m), u(k, m, b, c))),
            Term(2, (gamma_o(i, j, a, m), u(k, m, c, b))),
            Term(-1, (gamma_o(j, k, a, m), u(i, m, b, c))),
        )
    )
    indices = (a, b, c, i, j, k)
    paired = Expression.from_terms(
        term
        for permutation in permutations(range(3))
        for term in permute_expression(
            representative,
            {
                **{indices[r]: indices[permutation[r]] for r in range(3)},
                **{indices[3 + r]: indices[3 + permutation[r]] for r in range(3)},
            },
        )
    )
    expanded = _expand(paired, lambda factor: defs.get(factor.symbol))
    for method in ("ccsdt", "ccdt"):
        left = derive_rccsdt_left(method)
        exact = Expression(
            tuple(term for term in left.triples if _is_mixed_density_contraction(term))
        )
        assert expanded == exact
