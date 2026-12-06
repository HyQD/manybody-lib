"""Generate factored RCCD and RCCSD residuals using the original integrals."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from generate_rccsd_contractions import REPO_ROOT, _SPACE, _operand, _term_spec

from manybody_lib.symbolic.closed_shell import (  # noqa: E402
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    TWO_ELECTRON,
    Expression,
    Tensor,
    TensorSymbol,
    Term,
    derive_rccsd_left,
    derive_rccsd_right,
    factor_column_permutation,
    factor_rccsd,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.rccsd_factorization import (  # noqa: E402
    DRESSED_TWO_BODY_BLOCK,
    EXCHANGE_DOUBLES,
    EXCHANGE_INTEGRALS,
    TensorDefinition,
    _dressed_definition,
    _exchange_definition,
    _expand,
    _key,
    _require_exact,
)


_OUTPUT_DIR = REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell"


_TAU = TensorSymbol("tau", 4, 2)
_LEFT_LADDER = TensorSymbol("left_ladder", 4, 2)


def _block_spaces(indices):
    return "".join(_SPACE[index.space] for index in indices)


def _substitute_ladder(expression, definition, *factors):
    replacement = Expression.from_terms((Term(1, factors),))
    expanded = _expand(
        replacement,
        lambda factor: definition if factor.symbol == definition.symbol else None,
    )
    if not set(expanded.terms).issubset(expression.terms):
        raise ValueError(f"Missing terms for {definition.symbol.name} substitution")
    return expression - expanded + replacement


def _factor_particle_ladder(side, singles, paired, doubles_indices):
    a, b, i, j = doubles_indices
    c, d = (virtual(name, dummy=True) for name in "cd")

    if side == "right":
        definition = TensorDefinition(
            _TAU,
            doubles_indices,
            Expression.from_terms((
                Term(1, (RCCSD_T2(a, b, i, j),)),
                Term(1, (RCCSD_T1(a, i), RCCSD_T1(b, j))),
            )),
        )
        doubles = _substitute_ladder(
            paired.explicit, definition, _TAU(c, d, i, j), TWO_ELECTRON(a, b, c, d),
        )
    else:
        definition = TensorDefinition(
            _LEFT_LADDER,
            doubles_indices,
            Expression.from_terms((
                Term(1, (RCCSD_LAMBDA2(i, j, c, d), TWO_ELECTRON(c, d, a, b))),
            )),
        )
        e, k = virtual("e", dummy=True), occupied("k", dummy=True)
        singles = _substitute_ladder(
            singles, definition, _LEFT_LADDER(a, e, i, k), RCCSD_T1(e, k),
        )
        doubles = _substitute_ladder(
            paired.explicit, definition, definition.label,
        )
    return singles, replace(paired, explicit=doubles), definition


def _original_integral_schedule(
    factorization, side, singles_indices, doubles_indices, method,
):
    doubles_only = method == "ccd"
    definitions = {_key(block.label): block for block in factorization.intermediates}
    for symbol, indices in (
        (EXCHANGE_DOUBLES, doubles_indices),
        (EXCHANGE_INTEGRALS, doubles_indices[2:] + doubles_indices[:2]),
    ):
        key = _key(symbol(*indices))
        definitions[key] = _exchange_definition(*key)

    # For the right residuals, substitute the left mixed channels so the
    # repeated terms collect inside each right mixed channel. For the left
    # residuals, W_vvvo is used only once. Inline it so its Lambda contraction
    # can be performed before constructing a large virtual-heavy array.
    inline_w = ("ovvo", "ovov") if side == "right" else ("vvvo",)
    retained = {
        key: definition
        for key, definition in definitions.items()
        if definition.symbol != DRESSED_TWO_BODY_BLOCK
        or _block_spaces(definition.indices) not in inline_w
    }

    def inline(factor):
        key = _key(factor)
        if key in retained:
            return None
        return definitions.get(key) or _exchange_definition(*key) or _dressed_definition(*key)

    def lower(expression):
        expanded = _expand(expression, inline)
        if doubles_only:
            return Expression(
                tuple(
                    term for term in expanded
                    if not any(
                        isinstance(factor, Tensor)
                        and factor.symbol in (RCCSD_T1, RCCSD_LAMBDA1)
                        for factor in term.factors
                    )
                )
            )
        return expanded

    schedule = {}

    def visit(expression):
        for term in expression:
            for factor in term.factors:
                if not isinstance(factor, Tensor):
                    continue
                key = _key(factor)
                if key in retained and key not in schedule:
                    definition = retained[key]
                    lowered = lower(definition.expression)
                    visit(lowered)
                    schedule[key] = replace(definition, expression=lowered)

    working = getattr(factorization, side)
    singles = Expression.zero() if doubles_only else lower(working.singles)
    doubles = lower(working.doubles)
    a, b, i, j = doubles_indices
    paired = factor_column_permutation(
        doubles,
        first_upper=a,
        second_upper=b,
        first_lower=i,
        second_lower=j,
        operator_latex=r"\mathcal P^{ab}_{ij}",
    )
    if not doubles_only:
        singles, paired, ladder = _factor_particle_ladder(
            side, singles, paired, doubles_indices,
        )
        retained[_key(ladder.label)] = ladder

    outputs = (
        (singles_indices, singles),
        (doubles_indices, paired.explicit),
        (doubles_indices, paired.representative),
    )
    for _, expression in outputs:
        visit(expression)

    expected = derive_rccsd_right(method) if side == "right" else derive_rccsd_left(method)

    def expand_intermediate(factor):
        return schedule.get(_key(factor))

    if not doubles_only:
        _require_exact(
            f"original-integral {side} singles",
            _expand(singles, expand_intermediate),
            expected.singles,
        )
    _require_exact(
        f"original-integral {side} doubles",
        _expand(paired.expand(), expand_intermediate),
        expected.doubles,
    )

    names = {
        key: f"{block.symbol.name}_{_block_spaces(block.indices)}"
        for key, block in schedule.items()
    }

    def operand(factor):
        if isinstance(factor, Tensor) and _key(factor) in names:
            return names[_key(factor)], factor.indices
        return _operand(factor)

    intermediates = tuple(
        (
            names[key],
            _block_spaces(block.indices),
            tuple(_term_spec(term, block.indices, operand) for term in block.expression),
        )
        for key, block in schedule.items()
    )
    residuals = tuple(
        tuple(_term_spec(term, indices, operand) for term in expression)
        for indices, expression in outputs
    )
    return intermediates, *residuals


def _render_rows(rows, indent):
    return "\n".join(" " * indent + f"{row!r}," for row in rows)


def _render_schedule(side, intermediates, singles, doubles, paired):
    sections = []
    blocks = []
    for name, spaces, terms in intermediates:
        rows = _render_rows(terms, 12)
        blocks.append(f"    (\n        {name!r}, {spaces!r}, (\n{rows}\n        ),\n    ),")
    rows = "\n".join(blocks)
    sections.append(f"{side}_INTERMEDIATES = (\n{rows}\n)")
    for name, terms in (("SINGLES", singles), ("DOUBLES", doubles), ("DOUBLES_PAIR", paired)):
        if name == "SINGLES" and not terms:
            continue
        rows = _render_rows(terms, 4)
        sections.append(f"{side}_{name} = (\n{rows}\n)")
    return "\n\n\n".join(sections)


def generate(output, method="ccsd"):
    regen_args = "" if method == "ccsd" else f" --method {method}"
    header = (
        f'"""Generated original-integral {method.upper()} intermediate and residual contractions.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/"
        f"generate_rccsd_optimized_contractions.py{regen_args}.\n"
        '"""\n'
    )
    factorization = factor_rccsd()
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    sections = [
        _render_schedule(
            side.upper(),
            *_original_integral_schedule(
                factorization, side, (a, i), (a, b, i, j), method,
            ),
        )
        for side in ("right", "left")
    ]
    output.write_text(header + "\n\n" + "\n\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccd", "ccsd"), default="ccsd")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or _OUTPUT_DIR / args.method / "_intermediate_specs.py"
    generate(output, args.method)


if __name__ == "__main__":
    main()
