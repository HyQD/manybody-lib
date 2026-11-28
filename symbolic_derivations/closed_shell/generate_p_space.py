"""Generate algebraic closed-shell projected one-body and P-space equations.

The P-space expressions are printed as shared excitation-rank contributions,
with exact rank-pair assembly rules for each requested CI approximation.
No numerical kernels or dense omitted-rank CI tensors are generated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manybody_lib.symbolic.closed_shell.indices import occupied, virtual
from manybody_lib.symbolic.closed_shell.equations.one_body import (
    derive_one_body_sigma, one_body_sigma_to_latex,
)
from manybody_lib.symbolic.closed_shell.equations.p_space import CI_RANKS
from manybody_lib.symbolic.closed_shell.equations.p_space_metric import (
    derive_metric_rank_block, metric_rank_blocks,
)
from manybody_lib.symbolic.closed_shell.equations.p_space_force import (
    derive_force_rank_block, force_rank_blocks,
)
from manybody_lib.symbolic.closed_shell.equations.matthews import (
    _align_latex, _expression_latex_lines,
    matthews_triples_permutation_definitions,
)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*CI_RANKS, "all"), default="all")
    parser.add_argument("--section", choices=("one-body", "metric", "force", "all"), default="all")
    parser.add_argument("--expanded", action="store_true",
                        help="do not factor column permutations in one-body sigma vectors")
    parser.add_argument("--output-dir", type=Path,
                        help="write one LaTeX fragment per selected section instead of stdout")
    return parser.parse_args()


def _one_body(methods, *, expanded):
    pieces = [r"\subsection{One-body permutation operators}",
              matthews_triples_permutation_definitions()]
    for method in methods:
        pieces.append(rf"\subsection{{{method.upper()}}}")
        pieces.append(one_body_sigma_to_latex(
            derive_one_body_sigma(method), factor_permutations=not expanded,
        ))
    return "\n\n".join(pieces)


def _block_latex(kind, left, right, *, metric):
    if metric:
        return rf"{kind}^{{({left},{right})}}_{{ai,bj}}"
    sign = "+" if kind == "plus" else "-"
    return rf"F_{{{sign},ai}}^{{({left},{right})}}"


def _assembly(methods, selectors, *, metric):
    # Keep the table compact by suppressing the common external indices.
    rows = []
    kinds = ("U", "V", "C") if metric else ("plus", "minus")
    for method in methods:
        cells = [method.upper()]
        for kind in kinds:
            label = kind if metric else ("F_+" if kind == "plus" else "F_-")
            expr = " + ".join(f"{label}^{{({left},{right})}}"
                              for left, right in selectors[method][kind]) or "0"
            cells.append(f"${expr}$")
        rows.append(" & ".join(cells) + r" \\")
    header = r"Method & $U$ & $V$ & $C$ \\" if metric else r"Method & $F_+$ & $F_-$ \\"
    colspec = "l" + "c" * len(kinds)
    return "\n".join([
        rf"\begin{{center}}\begin{{tabular}}{{{colspec}}}",
        r"\hline", header, r"\hline", *rows, r"\hline",
        r"\end{tabular}\end{center}",
    ])


def _rank_block_section(methods, *, metric):
    selector = metric_rank_blocks if metric else force_rank_blocks
    derive = derive_metric_rank_block if metric else derive_force_rank_block
    selectors = {method: selector(method) for method in methods}
    kinds = ("U", "V", "C") if metric else ("plus", "minus")
    reserved = (
        (virtual("a"), occupied("i"), virtual("b"), occupied("j")) if metric
        else (virtual("a"), occupied("i"))
    )
    pieces = [r"\subsection{Assembly by truncation}", _assembly(methods, selectors, metric=metric)]
    for kind in kinds:
        pairs = sorted({
            pair for method in methods for pair in selectors[method][kind]
        })
        if not pairs:
            continue
        label = kind if metric else ("+" if kind == "plus" else "-")
        heading = rf"\subsection{{Block ${label}$}}" if metric else rf"\subsection{{Force $F_{{{label}}}$}}"
        pieces.append(heading)
        for left, right in pairs:
            expression = derive(kind, left, right)
            pieces.append(_align_latex([
                (_block_latex(kind, left, right, metric=metric),
                 _expression_latex_lines(expression, terms_per_line=2, reserved_indices=reserved))
            ]))
    return "\n\n".join(pieces)


def main():
    args = _parse_args()
    methods = tuple(CI_RANKS) if args.method == "all" else (args.method,)
    sections = ("one-body", "metric", "force") if args.section == "all" else (args.section,)
    generators = {
        "one-body": ("projected_one_body_sigma.tex",
                     lambda: _one_body(methods, expanded=args.expanded)),
        "metric": ("p_space_metric.tex", lambda: _rank_block_section(methods, metric=True)),
        "force": ("p_space_force.tex", lambda: _rank_block_section(methods, metric=False)),
    }
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for section in sections:
        filename, generator = generators[section]
        body = "% Generated by generate_p_space.py; do not edit.\n" + generator() + "\n"
        if args.output_dir is None:
            print(body)
        else:
            output = args.output_dir / filename
            output.write_text(body)
            print(output)


if __name__ == "__main__":
    main()
