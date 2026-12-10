"""Scalar anchors for the Matthews closed-shell CCSDT comparison."""

from fractions import Fraction

import pytest

from manybody_lib.symbolic.closed_shell.commutators import commutator, multiply
from manybody_lib.symbolic.closed_shell.equations import rccsd_factorization as rccsd
from manybody_lib.symbolic.closed_shell.equations.coupled_cluster import _grade_sector
from manybody_lib.symbolic.closed_shell.expressions import Expression, Term
from manybody_lib.symbolic.closed_shell.hamiltonian import (
    FOCK,
    TWO_ELECTRON,
    build_normal_ordered_hamiltonian,
)
from manybody_lib.symbolic.closed_shell.indices import occupied, virtual
from manybody_lib.symbolic.closed_shell.manifolds.hjo import build_hjo_dual_projector
from manybody_lib.symbolic.closed_shell.manifolds.rccsd import RCCSD_T1
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import (
    RCCSDT_T3,
    build_rccsdt_triples_cluster,
)
from manybody_lib.symbolic.closed_shell.reference import reference_expectation


# Hand translations of Matthews (3.27)-(3.31), (3.40)-(3.42). For F^m_i
# and F^a_e, restore the bare Fock diagonals extracted in the iteration
# equations. A spin-summed two-body element is L = 2u - u(exchange).
# The full F^m_e definition has been inserted into F^m_i and F^a_e.
_MATTHEWS_BLOCKS = (
    pytest.param(
        "mi",
        (
            (1, "f:mi"),
            (1, "f:me t:ei"),
            (1, "L:mnif t:fn"),
            (1, "L:mnef t:ei t:fn"),
            (1, "L:mnef t:efin"),
        ),
        id="3.27-F_oo",
    ),
    pytest.param(
        "ae",
        (
            (1, "f:ae"),
            (-1, "f:me t:am"),
            (1, "L:mafe t:fm"),
            (-1, "L:mnef t:am t:fn"),
            (-1, "L:mnef t:afmn"),
        ),
        id="3.28-F_vv",
    ),
    pytest.param("me", ((1, "f:me"), (1, "L:mnef t:fn")), id="3.29-F_ov"),
    pytest.param("mnej", ((1, "u:mnej"), (1, "u:mnef t:fj")), id="3.30-W_oovo"),
    pytest.param("amef", ((1, "u:amef"), (-1, "u:nmef t:an")), id="3.31-W_vovv"),
    pytest.param(
        "mbej",
        (
            (1, "u:mbej"),
            (-1, "u:mnej t:bn"),
            (1, "u:mbef t:fj"),
            (-1, "u:mnef t:bn t:fj"),
            (1, "L:mnef t:bfjn"),
            (-1, "u:mnef t:fbjn"),
        ),
        id="3.40-W_ovvo",
    ),
    pytest.param(
        "mbje",
        (
            (1, "u:mbje"),
            (-1, "u:mnje t:bn"),
            (1, "u:mbfe t:fj"),
            (-1, "u:mnfe t:bn t:fj"),
            (-1, "u:mnfe t:fbjn"),
        ),
        id="3.41-W_ovov",
    ),
    pytest.param(
        "mnij",
        (
            (1, "u:mnij"),
            (1, "u:mnie t:ej"),
            (1, "u:mnej t:ei"),
            (1, "u:mnef t:efij"),
            (1, "u:mnef t:ei t:fj"),
        ),
        id="3.42-W_oooo",
    ),
)


def _original_polynomial(slots, terms):
    """Interpret the printed f and u as bare integrals."""

    polynomial = rccsd._polynomial(slots, terms)
    symbols = {
        rccsd.DRESSED_FOCK: FOCK,
        rccsd.DRESSED_INTEGRALS: TWO_ELECTRON,
    }
    spin_expanded = rccsd._expand(
        polynomial, lambda factor: rccsd._exchange_definition(*rccsd._key(factor))
    )
    return Expression.from_terms(
        Term(
            term.coefficient,
            tuple(symbols.get(factor.symbol, factor.symbol)(*factor.indices)
                  for factor in term.factors),
        )
        for term in spin_expanded
    )


def _expand_dressing(slots, terms):
    def definition(factor):
        key = rccsd._key(factor)
        return rccsd._dressed_definition(*key) or rccsd._exchange_definition(*key)

    return rccsd._expand(rccsd._polynomial(slots, terms), definition)


@pytest.mark.parametrize("slots,translation", _MATTHEWS_BLOCKS)
def test_matthews_shared_intermediates(slots, translation):
    definitions = {
        indices: terms
        for name, indices, terms in rccsd.contractions.blocks
        if name in ("F", "W")
    }
    # The grade-minus-one mixed blocks require singles dressing alone.
    definition = definitions.get(slots, ((1, f"u:{slots}"),))
    assert _expand_dressing(slots, definition) == _original_polynomial(
        slots, translation
    )


def test_matthews_printed_virtual_ladder_sign():
    # Equation (3.43) prints a plus for its term linear in T1.
    # The triangular T1 transform gives minus on both virtual creation slots.
    actual = _expand_dressing("abef", ((1, "u:abef"), (1, "u:mnef t:abmn")))
    even_terms = (
        (1, "u:abef"), (1, "u:mnef t:am t:bn"), (1, "u:mnef t:abmn"),
    )
    odd_terms = ("u:amef t:bm", "u:mbef t:am")
    printed = _original_polynomial(
        "abef", (*even_terms, *((1, term) for term in odd_terms))
    )
    discrepancy = _original_polynomial("abef", ((-2, term) for term in odd_terms))
    assert actual - printed == discrepancy
    assert actual == _original_polynomial(
        "abef", (*even_terms, *((-1, term) for term in odd_terms))
    )


def test_matthews_right_singles_triples_source():
    a, i = virtual("a"), occupied("i")
    e, f = (virtual(label, dummy=True) for label in "ef")
    m, n = (occupied(label, dummy=True) for label in "mn")
    # For the term in (3.22), sum the first two columns of T3 over spin.
    # The spin trace acts on the occupied triple as
    # (2 - P_23)(2 - P_12 - P_13) according to the rules of section 3.1.
    # The left projector here is the rank-one HJO dual, so there is no
    # triples gauge choice for the output.
    first = ((2, (m, n, i)), (-1, (n, m, i)), (-1, (i, n, m)))
    spin_summed = (
        (weight * step, (p, q, r) if step == 2 else (p, r, q))
        for weight, (p, q, r) in first
        for step in (2, -1)
    )
    printed = Expression.from_terms(
        Term(
            Fraction(weight, 2),
            (TWO_ELECTRON(m, n, e, f), RCCSDT_T3(e, f, a, *slots)),
        )
        for weight, slots in spin_summed
    )
    seed = _grade_sector(build_normal_ordered_hamiltonian(), -2)
    actual = reference_expectation(
        multiply(
            build_hjo_dual_projector(1, (a, i)),
            commutator(seed, build_rccsdt_triples_cluster()),
        )
    )
    assert actual == printed


@pytest.mark.parametrize(
    "slots,translation",
    (
        pytest.param(
            "mbij",
            (
                (1, "u:mbij"),
                (1, "f:me t:ebij"),
                (1, "u:mbef t:efij"),
                (1, "L:mnie t:bejn"),
                (-1, "u:mnej t:ebin"),
                (-1, "u:mnie t:ebjn"),
            ),
            id="3.33-W_ovoo",
        ),
        pytest.param(
            "abei",
            (
                (1, "u:abei"),
                (-1, "f:me t:abmi"),
                (1, "u:mnei t:abmn"),
                (1, "L:amef t:fbmi"),
                (-1, "u:amef t:fbim"),
                (-1, "u:mbef t:faim"),
            ),
            id="3.35-W_vvvo",
        ),
    ),
)
def test_matthews_mixed_positive_grade_at_t1_t3_zero(slots, translation):
    # The mixed blocks in (3.33) and (3.35) contain T3 and T1 contributions.
    # On setting them to zero the overlap with the RCCSD base can be checked.
    # W^am_ij in (3.33) is named W^ma_ji in the implementation.
    definitions = {
        indices: terms
        for name, indices, terms in rccsd.contractions.blocks
        if name == "W"
    }

    def resolve(factor):
        symbol, spaces = rccsd._key(factor)
        if symbol == rccsd.DRESSED_ONE_BODY_BLOCK:
            symbol = rccsd.DRESSED_FOCK
        return rccsd._dressed_definition(symbol, spaces) or rccsd._exchange_definition(
            symbol, spaces
        )

    expanded = rccsd._expand(rccsd._polynomial(slots, definitions[slots]), resolve)
    no_singles = Expression(
        tuple(
            term
            for term in expanded
            if all(factor.symbol != RCCSD_T1 for factor in term.factors)
        )
    )
    assert no_singles == _original_polynomial(slots, translation)
