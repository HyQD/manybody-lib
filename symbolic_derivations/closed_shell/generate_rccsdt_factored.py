"""Generate the verified compact RCCSDT and RCCDT residual LaTeX fragments."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_right import REPO_ROOT  # Add the checkout to the import path.

from manybody_lib.symbolic.closed_shell import Expression, Term, term_to_latex
from manybody_lib.symbolic.closed_shell.equations.matthews import (
    _align_latex,
    _expression_latex_lines,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt import _T3_INDICES
from manybody_lib.symbolic.closed_shell.equations.rccsdt_factorization import factor_rccsdt
from manybody_lib.symbolic.closed_shell.presentation import (
    ColumnPermutationPresentation,
    triples_column_permutation_definitions,
)


def _lines(expression, indices):
    return _expression_latex_lines(expression, terms_per_line=2, reserved_indices=indices)


def _group_lines(operator, expression, indices):
    # Each aligned bracket stays short enough to fit on one page.
    for start in range(0, expression.term_count, 8):
        part = Expression(expression.terms[start : start + 8])
        rows = _lines(part, indices)
        if len(rows) == 1:
            yield rf"{operator}\bigl[ {rows[0]} \bigr]"
        else:
            body = r" \\ &\quad ".join(rows)
            yield rf"{operator}\left[\begin{{aligned}} & {body}\end{{aligned}}\right]"


def _render_sector(sector):
    value = sector.polynomial
    if isinstance(value, Expression):
        lines = _lines(value, sector.indices)
    else:
        lines = _lines(value.explicit, sector.indices) if value.explicit else []
        if isinstance(value, ColumnPermutationPresentation):
            groups = ((value.operator_latex, value.representative),)
        else:
            groups = tuple(
                (group.operator_latex, group.representatives) for group in value.groups
            )
        for operator, expression in groups:
            for line in _group_lines(operator, expression, sector.indices):
                lines.append(r"{}+ " + line if lines else line)
    return _align_latex([(sector.label, lines or ["0"])])


def generate(output_dir: Path) -> None:
    factored = factor_rccsdt()
    definitions = [
        "% Shared RCCSD and triples intermediate definitions",
        triples_column_permutation_definitions(_T3_INDICES[:3], _T3_INDICES[3:]),
    ]
    for definition in factored.intermediates:
        label = term_to_latex(Term(factors=(definition.label,)))
        definitions.append(
            _align_latex([(label, _lines(definition.expression, definition.indices))])
        )
    fragments = {"rccsdt_factored_intermediates.tex": definitions}
    for method in factored.methods:
        for side, sectors in (("right", method.right), ("left", method.left)):
            fragments[f"r{method.method}_factored_{side}.tex"] = [
                _render_sector(sector) for sector in sectors
            ]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, sections in fragments.items():
        destination = output_dir / name
        destination.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "symbolic_derivations" / "closed_shell" / "generated",
    )
    args = parser.parse_args()
    generate(args.output_dir)


if __name__ == "__main__":
    main()
