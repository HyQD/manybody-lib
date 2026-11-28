"""Exact tests of the projected spin-free one-body symbolic sigma vector."""

from fractions import Fraction

import pytest

from manybody_lib.configuration_interaction.closed_shell.cidt._specs import (
    SIGMA_SPECS as CIDT_SIGMA_SPECS,
)
from manybody_lib.configuration_interaction.closed_shell.cisdt._contractions import (
    SIGMA_SPECS as CISDT_SIGMA_SPECS,
)
from manybody_lib.symbolic.closed_shell import (
    ExactScalar,
    Expression,
    FOCK,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    Tensor,
    Term,
    matthews_null_projector,
    matthews_triples_gauge_component,
    occupied,
    reference_expectation,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.one_body import (
    ONE_BODY,
    ONE_BODY_REFERENCE,
    build_normal_ordered_one_body,
    derive_one_body_sigma,
    one_body_sigma_to_latex,
)
from manybody_lib.symbolic.closed_shell.manifolds.hjo import (
    DOUBLES_AMPLITUDE,
    REFERENCE_COEFFICIENT,
    SINGLES_AMPLITUDE,
)
from manybody_lib.symbolic.closed_shell.manifolds.matthews import (
    MATTHEWS_DOUBLES,
    MATTHEWS_SINGLES,
    MATTHEWS_TRIPLES,
)
from tests.symbolic.closed_shell._fixture_parser import load_right_sigma


_METHOD_RANKS = (
    ("cis", (0, 1)),
    ("cid", (0, 2)),
    ("cisd", (0, 1, 2)),
    ("cidt", (0, 2, 3)),
    ("cisdt", (0, 1, 2, 3)),
)


def test_normal_ordered_one_body_reference_is_A0():
    assert reference_expectation(build_normal_ordered_one_body()) == (
        Expression.from_terms((Term(factors=(ONE_BODY_REFERENCE(),)),))
    )


def test_cis_matches_analytical_formula():
    a, i = virtual("a"), occupied("i")
    b, j = virtual("b", dummy=True), occupied("j", dummy=True)
    s = derive_one_body_sigma("cis")
    expected0 = Expression.from_terms(
        (
            Term(factors=(ONE_BODY_REFERENCE(), REFERENCE_COEFFICIENT())),
            Term(2, (ONE_BODY(j, b), SINGLES_AMPLITUDE(b, j))),
        )
    )
    expected1 = Expression.from_terms(
        (
            Term(factors=(ONE_BODY_REFERENCE(), SINGLES_AMPLITUDE(a, i))),
            Term(factors=(ONE_BODY(a, i), REFERENCE_COEFFICIENT())),
            Term(factors=(ONE_BODY(a, b), SINGLES_AMPLITUDE(b, i))),
            Term(-1, (ONE_BODY(j, i), SINGLES_AMPLITUDE(a, j))),
        )
    )
    assert s[0] == expected0
    assert s[1] == expected1


def _specialize_hamiltonian_expression(expression):
    """Convert the exact u=0, Eref=A0, f=A Hamiltonian specialization."""
    replacement = {REFERENCE_ENERGY: ONE_BODY_REFERENCE, FOCK: ONE_BODY}
    terms = []
    for term in expression:
        if any(
            isinstance(factor, Tensor) and factor.symbol == TWO_ELECTRON
            for factor in term.factors
        ):
            continue
        factors = tuple(
            replacement[factor.symbol](*factor.indices, conjugated=factor.conjugated)
            if isinstance(factor, Tensor) and factor.symbol in replacement
            else factor
            for factor in term.factors
        )
        terms.append(Term(term.coefficient, factors, term.operators))
    return Expression.from_terms(terms)


@pytest.mark.parametrize("method", ("cis", "cid", "cisd"))
def test_one_body_matches_hjo_golden_hamiltonian_specialization(method):
    # Compare against independently derived expanded Drudge fixtures.
    expected = {
        rank: _specialize_hamiltonian_expression(expression)
        for rank, expression in load_right_sigma(method).items()
    }
    generated = derive_one_body_sigma(method)
    assert generated.ranks == tuple(sorted(expected))
    for rank in generated.ranks:
        assert generated[rank] == expected[rank]


_ARRAYS = {
    "c1": (MATTHEWS_SINGLES, "vo"),
    "c2": (MATTHEWS_DOUBLES, "vvoo"),
    "c3": (MATTHEWS_TRIPLES, "vvvooo"),
}
_SCALARS = {"c0": REFERENCE_COEFFICIENT, "e_ref": ONE_BODY_REFERENCE}


def _one_body_term_from_spec(record, external, axes):
    coefficient, scalars, operands, equation = record
    if any(source == "u" for source, _ in operands):
        return None
    # A compiled permutation group applies np.transpose(axes) to
    # its base term. The base output label at axis k is thereby
    # identified with the external index at axis axes.index(k).
    inputs, output = equation.split("->")
    indices = dict(zip(output, (external[axes.index(k)] for k in range(len(axes))), strict=True))
    factors = [_SCALARS[name]() for name in scalars]
    for (source, spaces), subscript in zip(
        operands, inputs.split(",") if inputs else (), strict=True
    ):
        if source == "f":
            symbol = ONE_BODY
        else:
            symbol, spaces = _ARRAYS[source]
        for label, space in zip(subscript, spaces, strict=True):
            if label not in indices:
                factory = occupied if space == "o" else virtual
                indices[label] = factory(label, dummy=True)
        factors.append(symbol(*(indices[label] for label in subscript)))
    real_num, real_den, imag_num, imag_den = coefficient
    return Term(
        ExactScalar(Fraction(real_num, real_den), Fraction(imag_num, imag_den)),
        tuple(factors),
    )


def _one_body_specialization_of_matthews_table(spec, rank):
    # Existing Hamiltonian contraction tables encode every exact rational
    # term in a factored presentation. Decode their one-body specialization
    # into an expanded Expression without re-generating the two-body terms.
    external = tuple(map(virtual, "abc"[:rank])) + tuple(map(occupied, "ijk"[:rank]))
    groups = (((tuple(range(2 * rank)),), spec["explicit"]),) + spec["groups"]
    terms = (
        _one_body_term_from_spec(record, external, axes)
        for permutations, records in groups
        for axes in permutations
        for record in records
    )
    return Expression.from_terms(term for term in terms if term is not None)


@pytest.mark.parametrize(
    "method,table",
    (("cidt", CIDT_SIGMA_SPECS), ("cisdt", CISDT_SIGMA_SPECS)),
)
def test_one_body_matches_matthews_hamiltonian_specialization(method, table):
    generated = derive_one_body_sigma(method)
    assert generated.ranks == tuple(sorted(table))
    for rank in generated.ranks:
        assert generated[rank] == _one_body_specialization_of_matthews_table(
            table[rank], rank
        )


@pytest.mark.parametrize("method,ranks", _METHOD_RANKS)
def test_only_rank_allowed_one_body_couplings(method, ranks):
    amplitudes = (
        {REFERENCE_COEFFICIENT: 0, MATTHEWS_SINGLES: 1,
         MATTHEWS_DOUBLES: 2, MATTHEWS_TRIPLES: 3}
        if 3 in ranks
        else {REFERENCE_COEFFICIENT: 0, SINGLES_AMPLITUDE: 1, DOUBLES_AMPLITUDE: 2}
    )
    generated = derive_one_body_sigma(method)
    assert generated.ranks == ranks
    for rank, expression in generated.components:
        for term in expression:
            assert not term.operators.operators
            assert len(term.factors) == 2
            assert all(isinstance(factor, Tensor) and not factor.conjugated for factor in term.factors)
            ket_rank, = [amplitudes[f.symbol] for f in term.factors if f.symbol in amplitudes]
            operator, = [f for f in term.factors if f.symbol in (ONE_BODY, ONE_BODY_REFERENCE)]
            assert ket_rank in ranks
            if operator.symbol == ONE_BODY_REFERENCE:
                assert ket_rank == rank
            else:
                creator, annihilator = operator.indices
                grade = int(creator.space.value == "virtual") - int(
                    annihilator.space.value == "virtual"
                )
                assert rank == ket_rank + grade


@pytest.mark.parametrize("method", ("cidt", "cisdt"))
def test_one_body_triples_component_and_input_are_null_free(method):
    sigma = derive_one_body_sigma(method)
    assert not matthews_null_projector(sigma[3], tuple(map(occupied, "ijk")))
    for _, expression in sigma.components:
        assert not matthews_triples_gauge_component(
            expression, MATTHEWS_TRIPLES, component="null"
        )


def test_latex_contains_permutations_and_readable_external_indices():
    sigma = derive_one_body_sigma("CISDT")
    assert sigma.method == "cisdt"
    rendered = one_body_sigma_to_latex(sigma)
    expanded = one_body_sigma_to_latex(sigma, factor_permutations=False)
    assert rendered.startswith(r"\begin{align}")
    assert rendered.endswith(r"\end{align}")
    for label in (
        r"\sigma_{A,0}", r"\sigma^{a}_{A,i}",
        r"\sigma^{ab}_{A,ij}", r"\sigma^{abc}_{A,ijk}",
    ):
        assert label in rendered
        assert label in expanded
    assert r"\widehat{\mathcal P}^{ab}_{ij}" in rendered
    assert r"\widehat{\mathcal S}^{abc}_{ijk}" in rendered
    assert r"\widehat{" not in expanded
    assert r"A_{0}" in rendered


def test_invalid_truncation_is_rejected():
    with pytest.raises(ValueError, match="method"):
        derive_one_body_sigma("cisdq")
