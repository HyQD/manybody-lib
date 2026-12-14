"""Print native closed-shell coupled-cluster right equations as LaTeX."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manybody_lib.symbolic.closed_shell import (
    Expression,
    Index,
    derive_rccsd_right,
    expression_to_latex,
    factor_column_permutation,
    occupied,
    virtual,
)


def _render_component(
    label: str,
    expression: Expression,
    indices: tuple[Index, ...] = (),
    *,
    factor: bool = False,
    permutation_latex: str = r"\mathcal{P}^{ab}_{ij}",
    group_permutation: bool = False,
    terms_per_row: int = 3,
    number_each_row: bool = True,
) -> str:
    groups = [(expression, None)]
    if factor:
        a, b, i, j = indices
        presentation = factor_column_permutation(
            expression,
            first_upper=a,
            second_upper=b,
            first_lower=i,
            second_lower=j,
            operator_latex=permutation_latex,
        )
        groups = [
            (presentation.explicit, None),
            (presentation.representative, presentation.operator_latex),
        ]

    rows = []
    for part, permutation in groups:
        bodies = [
            expression_to_latex(
                Expression(part.terms[start : start + terms_per_row]),
                rename_dummies=True,
                reserved_indices=indices,
            )
            for start in range(0, part.term_count, terms_per_row)
        ]
        if permutation and group_permutation and len(bodies) > 1:
            lines = [
                rf"& {body}" if pos == 0 or body.startswith("-") else rf"&+ {body}"
                for pos, body in enumerate(bodies)
            ]
            group = r" \\ ".join(lines)
            bodies = [
                rf"{permutation}\left[\begin{{aligned}}{group}\end{{aligned}}\right]"
            ]
        elif permutation:
            bodies = [rf"{permutation}\bigl[ {body} \bigr]" for body in bodies]
        for body in bodies:
            if rows:
                sign = "" if body.startswith("-") else "+ "
                rows.append(rf"&\quad {sign}{body}")
            else:
                rows.append(rf"{label} &= {body}")
    if not rows:
        rows.append(rf"{label} &= 0")
    if not number_each_row:
        rows[:-1] = [row + r" \notag" for row in rows[:-1]]
    return "\n".join([r"\begin{align}", " \\\\\n".join(rows), r"\end{align}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccs", "ccd", "ccsd"), default="ccsd")
    parser.add_argument("--expanded", action="store_true", help="omit permutation sums")
    args = parser.parse_args()

    equations = derive_rccsd_right(args.method)
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    sections = [_render_component(r"E_{\mathrm{CC}}", equations.energy)]
    if equations.singles is not None:
        sections.append(_render_component(r"R^a_i", equations.singles, (a, i)))
    if equations.doubles is not None:
        sections.append(
            _render_component(
                r"R^{ab}_{ij}",
                equations.doubles,
                (a, b, i, j),
                factor=not args.expanded,
            )
        )
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
