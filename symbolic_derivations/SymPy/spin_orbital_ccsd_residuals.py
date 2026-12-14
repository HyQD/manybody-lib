"""Print independently derived spin-orbital CCSD equations as LaTeX."""

import argparse
import sys

from sympy import Dummy, Mul, Symbol
from sympy.physics.secondquant import (
    AntiSymmetricTensor,
    PermutationOperator,
    simplify_index_permutations,
)
from sympy.printing.latex import LatexPrinter

if __package__:
    from ._ccsd.intermediates import derive_intermediates
    from ._ccsd.projection import derive_residuals
else:
    from _ccsd.intermediates import derive_intermediates
    from _ccsd.projection import derive_residuals


class CCSDPrinter(LatexPrinter):
    """Stack amplitude indices and print dummy labels without underscores."""

    def _print(self, expression, **kwargs):
        if isinstance(expression, AntiSymmetricTensor):
            return self._print_AntiSymmetricTensor(expression)
        if isinstance(expression, PermutationOperator):
            return self._print_PermutationOperator(expression)
        return super()._print(expression, **kwargs)

    def set_index_labels(self, expression):
        indices = {
            index
            for tensor in expression.atoms(AntiSymmetricTensor)
            for index in (*tensor.upper, *tensor.lower)
        }
        free = {index.name for index in indices if not isinstance(index, Dummy)}
        self._dummy_labels = {}
        for space, names in (("above_fermi", "cdefghab"), ("below_fermi", "klmnopij")):
            dummies = sorted(
                (
                    index
                    for index in indices
                    if isinstance(index, Dummy) and index.assumptions0.get(space)
                ),
                key=lambda index: (index.name, index.dummy_index),
            )
            available = (name for name in names if name not in free)
            self._dummy_labels.update(zip(dummies, available))

    def _print_AntiSymmetricTensor(self, expression):
        upper = "".join(self._print(index) for index in expression.upper)
        lower = "".join(self._print(index) for index in expression.lower)
        name = str(expression.symbol)
        if name == "t":
            return rf"t_{{{lower}}}^{{{upper}}}"
        if name == "l":
            return rf"\lambda_{{{lower}}}^{{{upper}}}"
        return rf"{name}_{{{upper}{lower}}}"

    def _print_Dummy(self, expression):
        return getattr(self, "_dummy_labels", {}).get(expression, expression.name)

    def _print_PermutationOperator(self, expression):
        labels = "".join(self._print(index) for index in expression.args)
        return rf"P_-({labels})"

    def _print_Mul(self, expression):
        operators, factors = [], []
        for factor in expression.args:
            if isinstance(factor, PermutationOperator):
                operators.append(factor)
            else:
                factors.append(factor)
        if not operators:
            return super()._print_Mul(expression)
        operand = self._print(Mul(*factors))
        sign = ""
        if operand.startswith("-"):
            sign, operand = "-", operand[1:].lstrip()
        permutations = " ".join(self._print(operator) for operator in operators)
        return f"{sign}{permutations} {operand}"


def latex_equations(equations, *, printer=None):
    """Render equations using aligned continuation rows."""
    if printer is None:
        printer = CCSDPrinter()
    rows = []
    for name, expression in equations.items():
        printer.set_index_labels(expression)
        terms = []
        for term in expression.as_ordered_terms():
            rendered = printer.doprint(term)
            if terms and not rendered.startswith("-"):
                rendered = "+ " + rendered
            terms.append(rendered)
        # Two terms per row keeps long contractions readable in LaTeX.
        equation_rows = [f"{name} &= " + " ".join(terms[:2])]
        equation_rows.extend(
            r"&\quad " + " ".join(terms[start : start + 2])
            for start in range(2, len(terms), 2)
        )
        rows.extend(row + r" \notag" for row in equation_rows[:-1])
        rows.append(equation_rows[-1])
    return "\n".join([r"\begin{align}", " \\\\\n".join(rows), r"\end{align}"])


def _compact_residual(expression):
    a, b = (Symbol(name, above_fermi=True) for name in "ab")
    i, j = (Symbol(name, below_fermi=True) for name in "ij")
    return simplify_index_permutations(
        expression, (PermutationOperator(a, b), PermutationOperator(i, j))
    )


def _intermediate_label(key):
    name, *modifiers, indices = key.split("_")
    if name == "tau":
        upper, lower = indices[:2], indices[2:]
        symbol = r"\tau"
        label = rf"_{{{lower}}}^{{{upper}}}"
    else:
        symbol = name
        label = rf"_{{{indices}}}"
    if modifiers:
        symbol = rf"\widetilde{{{symbol}}}"
    return symbol + label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="compare the expanded derivation with Gauss and Stanton's equations",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="print doubles terms without external-index antisymmetrizers",
    )
    parser.add_argument(
        "--intermediates",
        action="store_true",
        help="also print the derived and regrouped Table III intermediates",
    )
    args = parser.parse_args()

    residuals = derive_residuals()
    intermediates = (
        derive_intermediates() if args.intermediates or args.check_reference else {}
    )
    if args.check_reference:
        if __package__:
            from ._ccsd.reference import reference_equations, reference_intermediates
        else:
            from _ccsd.reference import reference_equations, reference_intermediates

        expected = reference_equations() | reference_intermediates()
        derived = residuals | intermediates
        mismatches = [key for key in expected if expected[key] != derived[key]]
        if mismatches:
            raise SystemExit("Reference check failed for " + ", ".join(mismatches))
        print("Gauss and Stanton Tables I–III agree after expansion.", file=sys.stderr)

    equations = {
        r"E_{\mathrm c}": residuals["energy"],
        r"R_i^a": residuals["t1"],
        r"R_{ij}^{ab}": residuals["t2"],
        r"L_a^i": residuals["l1"],
        r"L_{ab}^{ij}": residuals["l2"],
    }
    if not args.expanded:
        for key in (r"R_{ij}^{ab}", r"L_{ab}^{ij}"):
            equations[key] = _compact_residual(equations[key])
    print(latex_equations(equations))
    if args.intermediates:
        print(
            latex_equations(
                {
                    _intermediate_label(key): expression
                    for key, expression in intermediates.items()
                }
            )
        )


if __name__ == "__main__":
    main()
