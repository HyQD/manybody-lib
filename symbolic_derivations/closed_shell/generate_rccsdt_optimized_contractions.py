"""Generate factored RCCSDT and RCCDT residuals using original integrals."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path
from pprint import pformat

from _lambda_factorization import factor_schedule

from generate_rccsd_contractions import REPO_ROOT, _SPACE, _term_spec
from generate_rccsd_optimized_contractions import _render_rows
from generate_rccsdt_contractions import _triples_operand

from manybody_lib.coupled_cluster.closed_shell._triples import _share_triples_products
from manybody_lib.symbolic.closed_shell import Expression, Tensor
from manybody_lib.symbolic.closed_shell.equations.rccsd_factorization import (
    DRESSED_REFERENCE,
    _dressed_definition,
    _exchange_definition,
    _expand,
    _key,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt_factorization import (
    _SINGLES,
    _without,
    factor_rccsdt,
)
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import (
    RCCSDT_LAMBDA3,
    RCCSDT_T3,
)
from manybody_lib.symbolic.closed_shell.presentation import (
    ColumnPermutationPresentation,
    TriplesColumnPermutationPresentation,
)

_OUTPUT_DIR = REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell"
_METHODS = ("ccsdt", "ccdt")
_RANK_NAMES = {1: "SINGLES", 2: "DOUBLES", 3: "TRIPLES"}


def _spaces(indices):
    return "".join(_SPACE[index.space] for index in indices)


def _triples_axes(action):
    # A substitution lower/upper index p -> action[p] uses the inverse
    # axis order when written as a NumPy transpose of the representative.
    inverse = tuple(action.index(position) for position in range(3))
    return inverse + tuple(position + 3 for position in inverse)


def _triples_group_axes(actions):
    identity = (0, 1, 2)
    if actions.count(identity) != 1 or any(
        tuple(sorted(action)) != identity for action in actions
    ):
        raise ValueError(f"Invalid triples column permutations {actions}")
    if len(set(actions)) != len(actions):
        raise ValueError(f"Repeated triples column permutation in {actions}")
    return tuple(_triples_axes(action) for action in actions if action != identity)


def _is_shared_virtual_density(definition):
    return (
        _spaces(definition.indices) == "vvvv"
        and bool(definition.expression)
        and all(
            len(term.factors) == 2
            and all(isinstance(factor, Tensor) for factor in term.factors)
            and {factor.symbol for factor in term.factors}
            == {RCCSDT_LAMBDA3, RCCSDT_T3}
            for term in definition.expression
        )
    )


def _split_virtual_density(schedule, outputs, groups, names):
    """Extract a four-virtual block and its cross-rank consumers."""

    if len(names) != 1:
        raise ValueError("Expected one shared four-virtual Lambda density")
    (density,) = names
    (producer,) = (terms for name, _, terms in schedule if name == density)
    schedule = tuple(entry for entry in schedule if entry[0] != density)
    if any(density in term[3] for _, _, terms in schedule for term in terms) or any(
        density in term[3] for _, terms in groups for term in terms
    ):
        raise ValueError(
            "Shared four-virtual density requires direct residual consumers"
        )

    consumers = []
    for output, terms in outputs.items():
        ordinary = []
        for term in terms:
            if density in term[3]:
                if output not in ("SINGLES", "DOUBLES"):
                    raise ValueError("Expected a singles or doubles density consumer")
                consumers.append((1 if output == "SINGLES" else 2, term))
            else:
                ordinary.append(term)
        outputs[output] = tuple(ordinary)
    if not consumers:
        raise ValueError("Shared four-virtual density has no residual consumers")
    return schedule, (density, producer, tuple(consumers))


def _contraction_schedule(intermediates, sectors, method, side):
    by_key = {_key(definition.label): definition for definition in intermediates}

    @cache
    def definition_for(key):
        definition = (
            by_key.get(key) or _exchange_definition(*key) or _dressed_definition(*key)
        )
        if definition is not None and method == "ccdt":
            return replace(
                definition, expression=_without(definition.expression, _SINGLES)
            )
        return definition

    def inline(factor):
        definition = definition_for(_key(factor))
        if definition is None:
            return None
        expression = definition.expression
        spaces = _spaces(definition.indices)
        if (
            definition.symbol == DRESSED_REFERENCE
            or (
                spaces == "vvvv"
                and not (side == "left" and _is_shared_virtual_density(definition))
            )
            or (len(spaces) == 6 and spaces.count("v") > 3)
            or not expression
            or (expression.term_count == 1 and len(expression.terms[0].factors) == 1)
        ):
            # Expose bare u_vvvv for tiling and let the path optimizer avoid
            # rank-six intermediates with more than three virtual slots.
            return definition
        return None

    definitions = {}

    def visit(expression):
        for term in expression:
            for factor in term.factors:
                if not isinstance(factor, Tensor):
                    continue
                key = _key(factor)
                definition = definition_for(key)
                if definition is not None and key not in definitions:
                    lowered = _expand(definition.expression, inline)
                    visit(lowered)
                    definitions[key] = replace(definition, expression=lowered)

    def lower(expression):
        lowered = _expand(expression, inline)
        visit(lowered)
        return lowered

    expressions = {}
    triples_groups = {}
    for sector in sectors:
        if sector.rank == 0:
            continue
        name = _RANK_NAMES[sector.rank]
        polynomial = sector.polynomial
        if isinstance(polynomial, ColumnPermutationPresentation):
            if sector.rank != 2:
                raise ValueError("A doubles column permutation must have rank two")
            a, b, i, j = sector.indices
            if dict(polynomial.substitutions) != {a: b, b: a, i: j, j: i}:
                raise ValueError(
                    "Expected a simultaneous virtual and occupied doubles exchange"
                )
            expressions["DOUBLES_PAIR"] = (
                sector.indices,
                lower(polynomial.representative),
            )
            polynomial = polynomial.explicit
        elif isinstance(polynomial, TriplesColumnPermutationPresentation):
            if sector.indices != polynomial.upper_indices + polynomial.lower_indices:
                raise ValueError("Expected virtual-first triples permutation columns")
            for group in polynomial.groups:
                axes = _triples_group_axes(group.actions)
                representative = lower(group.representatives)
                if representative:
                    if axes in triples_groups:
                        raise ValueError(f"Duplicate triples permutation group {axes}")
                    triples_groups[axes] = (sector.indices, representative)
            polynomial = polynomial.explicit
        if not isinstance(polynomial, Expression):
            raise ValueError(
                f"Unsupported residual presentation {type(polynomial).__name__}"
            )
        expressions[name] = (sector.indices, lower(polynomial))

    names = {
        key: f"{definition.symbol.name}_{_spaces(definition.indices)}"
        for key, definition in definitions.items()
    }

    def operand(factor):
        if isinstance(factor, Tensor):
            name = names.get(_key(factor))
            if name is not None:
                return name, factor.indices
        return _triples_operand(factor)

    def specs(indices, expression):
        return tuple(_term_spec(term, indices, operand) for term in expression)

    schedule = tuple(
        (
            names[key],
            _spaces(definition.indices),
            specs(definition.indices, definition.expression),
        )
        for key, definition in definitions.items()
    )
    outputs = {
        name: specs(indices, expression)
        for name, (indices, expression) in expressions.items()
    }
    groups = tuple(
        (axes, specs(indices, expression))
        for axes, (indices, expression) in triples_groups.items()
    )
    density = ()
    amplitude_products = ()
    if side == "left":
        density_names = [
            names[key]
            for key, definition in definitions.items()
            if _is_shared_virtual_density(definition)
        ]
        schedule, density = _split_virtual_density(
            schedule, outputs, groups, density_names
        )
        amplitude_products, schedule = factor_schedule(
            schedule, _share_triples_products
        )
    return schedule, outputs, groups, density, amplitude_products


def _render_schedule(side, intermediates, outputs, groups, density, amplitude_products):
    blocks = []
    for name, spaces, terms in intermediates:
        rows = _render_rows(terms, 12)
        blocks.append(
            f"    (\n        {name!r}, {spaces!r}, (\n{rows}\n        ),\n    ),"
        )
    rows = "\n".join(blocks)
    sections = [f"{side}_INTERMEDIATES = (\n{rows}\n)"]
    for name, terms in outputs.items():
        sections.append(f"{side}_{name} = (\n{_render_rows(terms, 4)}\n)")
    rendered_groups = "\n".join(
        f"    (\n        {axes!r}, (\n{_render_rows(terms, 12)}\n        ),\n    ),"
        for axes, terms in groups
    )
    if groups:
        sections.append(f"{side}_TRIPLES_GROUPS = (\n{rendered_groups}\n)")
    if side == "LEFT":
        sections.append(
            f"{side}_AMPLITUDE_PRODUCTS = {pformat(amplitude_products, width=84, compact=True)}"
        )
    if density:
        name, producer, consumers = density
        render_consumers = "\n".join(
            f"        ({rank}, {term!r})," for rank, term in consumers
        )
        sections.append(
            f"{side}_SHARED_DENSITY = (\n"
            f"    {name!r},\n    (\n{_render_rows(producer, 8)}\n    ),\n"
            f"    (\n{render_consumers}\n    ),\n)"
        )
    return "\n\n\n".join(sections)


def generate(method, output_dir):
    """Write the dependency-ordered schedule of one truncation."""

    factorization = factor_rccsdt()
    factored = next(block for block in factorization.methods if block.method == method)
    sections = [
        _render_schedule(
            side.upper(),
            *_contraction_schedule(
                factorization.intermediates, getattr(factored, side), method, side
            ),
        )
        for side in ("right", "left")
    ]
    header = (
        f'"""Generated original-integral R{method.upper()} intermediate and residual contractions.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/"
        f"generate_rccsdt_optimized_contractions.py --method {method}.\n"
        '"""\n'
    )
    destination = output_dir / method / "_intermediate_specs.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        header + "\n\n" + "\n\n\n".join(sections) + "\n", encoding="utf-8"
    )
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*_METHODS, "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=_OUTPUT_DIR)
    args = parser.parse_args()
    for method in _METHODS if args.method == "both" else (args.method,):
        generate(method, args.output_dir)


if __name__ == "__main__":
    main()
