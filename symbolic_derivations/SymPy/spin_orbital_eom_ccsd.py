"""Derive and print the unshifted spin-orbital EOM-CCSD actions as LaTeX."""

import argparse
import sys

if __package__:
    from ._ccsd.algebra import canonicalize
    from ._ccsd.eom import actions_from_residuals, derive_actions
    from ._ccsd.projection import derive_residuals
    from ._grouped_permutations import GroupedPermutationLatexMixin, compact_residual
    from .spin_orbital_ccsd_residuals import CCSDPrinter, latex_equations
else:
    from _ccsd.algebra import canonicalize
    from _ccsd.eom import actions_from_residuals, derive_actions
    from _ccsd.projection import derive_residuals
    from _grouped_permutations import GroupedPermutationLatexMixin, compact_residual
    from spin_orbital_ccsd_residuals import CCSDPrinter, latex_equations


class _EOMPrinter(GroupedPermutationLatexMixin, CCSDPrinter):
    def _print_AntiSymmetricTensor(self, expression):
        name = str(expression.symbol)
        if name == "Eref":
            return r"E_{\mathrm{ref}}"
        if name in ("r0", "l0"):
            return name[0] + "_0"
        if name in ("r", "l"):
            upper = "".join(self._print(index) for index in expression.upper)
            lower = "".join(self._print(index) for index in expression.lower)
            return rf"{name}_{{{lower}}}^{{{upper}}}"
        return super()._print_AntiSymmetricTensor(expression)

    def _print_GroupedPermutationOperator(self, operator):
        # Only the two independent doubles swaps occur in EOM-CCSD.
        return "".join(
            f"P({labels})"
            for labels, groups in (
                ("ab", operator.virtual_groups),
                ("ij", operator.occupied_groups),
            )
            if groups
        )

    def _print_Mul(self, expression):
        coefficient, product = expression.as_coeff_Mul()
        if coefficient == 1:
            return super()._print_Mul(expression)
        sign = "- " if coefficient < 0 else ""
        magnitude = abs(coefficient)
        factor = "" if magnitude == 1 else self._print(magnitude) + r"\,"
        return sign + factor + self._print(product)


def render_action_sides(operator, actions, *, expanded=False):
    """Print all three ranks on both sides, with optional explicit pair exchanges."""
    sections = []
    for side, indices in (
        ("r", ("_0", "_i^a", "_{ij}^{ab}")),
        ("l", ("_0", "_a^i", "_{ab}^{ij}")),
    ):
        equations = {}
        for rank, suffix in enumerate(indices):
            expr = actions[f"{side}{rank}"]
            if rank == 2 and not expanded:
                expr = compact_residual(expr, rank, canonicalize=canonicalize)
            label = rf"(\sigma^{{{side.upper()}}}_{{{operator}}}){suffix}"
            equations[label] = expr
        sections.append(latex_equations(equations, printer=_EOMPrinter()))
    return sections[0], sections[1]


def render_actions(operator, actions, *, expanded=False):
    """Join the right and left projections into one LaTeX fragment."""
    return "\n\n".join(render_action_sides(operator, actions, expanded=expanded))


def main():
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
        help="expand P(ab) and P(ij) into individual signed terms",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify exact agreement with the independent CCSD residual construction",
    )
    args = parser.parse_args()
    operators = ("H", "B") if args.operator == "both" else (args.operator,)
    residuals = derive_residuals() if args.check else None
    print(r"\begingroup\allowdisplaybreaks")
    for operator in operators:
        actions = derive_actions(operator)
        if args.check:
            expected = actions_from_residuals(operator, residuals)
            mismatches = [key for key in expected if actions[key] != expected[key]]
            if mismatches:
                raise SystemExit(f"{operator} check failed for {', '.join(mismatches)}")
            print(
                f"{operator} agrees with all six CCSD residual checks.", file=sys.stderr
            )
        print(render_actions(operator, actions, expanded=args.expanded))
    print(r"\endgroup")


if __name__ == "__main__":
    main()
