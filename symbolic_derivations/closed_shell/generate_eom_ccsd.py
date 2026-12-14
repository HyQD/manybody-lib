"""Print the unshifted HJO EOM-CCSD singlet actions as LaTeX."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys

if __package__:
    from .generate_rccsd_right import _render_component
else:
    from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import (
    TWO_ELECTRON,
    Expression,
    Tensor,
    Term,
    canonicalize_term,
    derive_eom_ccsd,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.eom_ccsd import (
    verify_eom_ccsd_transpose,
)

# This abbreviation uses the original integrals, with T1 still explicit.
ELL = replace(TWO_ELECTRON, name="ell", latex_name=r"\ell")


def _expand_exchange(expression: Expression) -> Expression:
    def expand(term):
        for position, factor in enumerate(term.factors):
            if isinstance(factor, Tensor) and factor.symbol == ELL:
                p, q, r, s = factor.indices
                for weight, integral in (
                    (2, TWO_ELECTRON(p, q, r, s)),
                    (-1, TWO_ELECTRON(p, q, s, r)),
                ):
                    factors = (
                        term.factors[:position]
                        + (integral,)
                        + term.factors[position + 1 :]
                    )
                    yield Term(weight * term.coefficient, factors)
                return
        yield term

    return Expression.from_terms(part for term in expression for part in expand(term))


def factor_exchange(expression: Expression) -> Expression:
    """Collect matching 2u - u(exchange) terms in an integral-linear expression."""
    remaining = {term.body_key: term for term in expression}
    grouped = []
    for term in expression:
        if term.body_key not in remaining:
            continue
        for position, factor in enumerate(term.factors):
            if not isinstance(factor, Tensor) or factor.symbol != TWO_ELECTRON:
                continue
            p, q, r, s = factor.indices
            before, after = term.factors[:position], term.factors[position + 1 :]
            swapped = canonicalize_term(
                Term(factors=before + (TWO_ELECTRON(p, q, s, r),) + after)
            )
            partner = remaining.get(swapped.body_key)
            if partner is not None and term.coefficient == -2 * partner.coefficient:
                grouped.append(
                    Term(-partner.coefficient, before + (ELL(p, q, r, s),) + after)
                )
                del remaining[term.body_key], remaining[partner.body_key]
            break
    result = Expression.from_terms((*remaining.values(), *grouped))
    if _expand_exchange(result) != expression:
        raise AssertionError("Exchange-integral factoring failed re-expansion")
    return result


def render_action_sides(
    operator: str, actions: dict[str, Expression], *, expanded=False
) -> tuple[str, str]:
    """Keep both exchange combinations and column sums reversible."""
    if not expanded and operator == "H":
        actions = {key: factor_exchange(value) for key, value in actions.items()}
    return render_projections(operator, actions, expanded=expanded)


def render_projections(
    operator: str, actions: dict[str, Expression], *, expanded=False
) -> tuple[str, str]:
    """Print both sides after the caller has chosen the integral representation."""
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    external = ((), (a, i), (a, b, i, j))
    sections = []
    for side, indices in (
        ("r", ("_0", "_i^a", "_{ij}^{ab}")),
        ("l", ("_0", "_a^i", "_{ab}^{ij}")),
    ):
        blocks = []
        for rank, suffix in enumerate(indices):
            expression = actions[f"{side}{rank}"]
            blocks.append(
                _render_component(
                    rf"(\sigma^{{{side.upper()}}}_{{{operator}}}){suffix}",
                    expression,
                    external[rank],
                    factor=not expanded and rank == 2,
                    terms_per_row=2,
                    number_each_row=False,
                )
            )
        sections.append("\n\n".join(blocks))
    return sections[0], sections[1]


def render_actions(operator, actions, *, expanded=False):
    """Join the right and left projections into one LaTeX fragment."""
    return "\n\n".join(render_action_sides(operator, actions, expanded=expanded))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--operator",
        choices=("H", "B", "both"),
        default="both",
        help="select the electronic Hamiltonian H, one-body operator B or both",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="expand the column sums and exchange integrals",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the exact weighted transpose on all ranks",
    )
    args = parser.parse_args()
    operators = ("H", "B") if args.operator == "both" else (args.operator,)
    print(r"\begingroup\allowdisplaybreaks")
    for operator in operators:
        actions = derive_eom_ccsd(operator)
        if args.check:
            verify_eom_ccsd_transpose(actions)
            print(f"{operator} passes the exact HJO transpose check.", file=sys.stderr)
        print(render_actions(operator, actions, expanded=args.expanded))
    print(r"\endgroup")


if __name__ == "__main__":
    main()
