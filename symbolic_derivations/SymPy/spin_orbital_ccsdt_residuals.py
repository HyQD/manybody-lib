"""Derive and print the spin-orbital CCSDT additions to CCSD."""

import argparse

from sympy import Add, Mul
from sympy.physics.secondquant import AntiSymmetricTensor

if __package__:
    from ._ccsd.algebra import canonicalize
    from ._ccsd.lambda_derivation import derive_left_corrections
    from ._ccsd.projection import derive_right_corrections
    from ._grouped_permutations import GroupedPermutationLatexMixin, compact_residual
    from .spin_orbital_ccsd_residuals import CCSDPrinter
else:
    from _ccsd.algebra import canonicalize
    from _ccsd.lambda_derivation import derive_left_corrections
    from _ccsd.projection import derive_right_corrections
    from _grouped_permutations import GroupedPermutationLatexMixin, compact_residual
    from spin_orbital_ccsd_residuals import CCSDPrinter


def derive_ccsdt_residuals():
    """Return the lower-rank corrections and full triples for both sides."""
    right = derive_right_corrections()
    return right | derive_left_corrections(right)


def _contains(term, tensor_name, rank):
    return any(
        str(factor.symbol) == tensor_name and len(factor.upper) == rank
        for factor in term.atoms(AntiSymmetricTensor)
    )


def _partition(expression, tensor_name, rank):
    matching, remaining = [], []
    for term in Add.make_args(expression):
        terms = matching if _contains(term, tensor_name, rank) else remaining
        terms.append(term)
    return Add(*matching), Add(*remaining)


def equation_sections(equations):
    """Group the triples equation and the left additions by amplitude rank."""
    r3_increment, r3_source = _partition(equations["t3"], "t", 3)
    l1_from_l3, l1_from_l2 = _partition(equations["l1"], "l", 3)
    l1_from_l3_t3, l1_from_l3_sd = _partition(l1_from_l3, "t", 3)
    l2_t3, l2_sd = _partition(equations["l2"], "t", 3)
    l2_t2, l2_s = _partition(l2_sd, "t", 2)
    l3_from_l3, l3_other = _partition(equations["l3"], "l", 3)
    l3_from_l2, l3_from_l1 = _partition(l3_other, "l", 2)
    return (
        (
            "Right singles and doubles corrections",
            (
                (r"\Delta R_i^a", 1, equations["t1"]),
                (r"\Delta R_{ij}^{ab}", 2, equations["t2"]),
            ),
        ),
        (
            "Right triples residual",
            (
                (r"\left.R_{ijk}^{abc}\right|_{T_3=0}", 3, r3_source),
                (r"\Delta R_{ijk}^{abc}", 3, r3_increment),
            ),
        ),
        (
            "Left singles correction",
            (
                (r"\Delta L_a^i[\Lambda_2]", 1, l1_from_l2),
                (r"\left.\Delta L_a^i[\Lambda_3]\right|_{T_3=0}", 1, l1_from_l3_sd),
                (r"\Delta L_a^i[\Lambda_3,T_3]", 1, l1_from_l3_t3),
            ),
        ),
        (
            "Left doubles correction",
            (
                (r"\left.\Delta L_{ab}^{ij}\right|_{T_2=T_3=0}", 2, l2_s),
                (r"\Delta L_{ab}^{ij}[T_2]", 2, l2_t2),
                (r"\Delta L_{ab}^{ij}[T_3]", 2, l2_t3),
            ),
        ),
        (
            "Left triples residual",
            (
                (r"L_{abc}^{ijk}[\Lambda_1]", 3, l3_from_l1),
                (r"L_{abc}^{ijk}[\Lambda_2]", 3, l3_from_l2),
                (r"L_{abc}^{ijk}[\Lambda_3]", 3, l3_from_l3),
            ),
        ),
    )


class _CCSDTPrinter(GroupedPermutationLatexMixin, CCSDPrinter):
    """Render CCSDT amplitudes, signed operators and scalar factors."""

    def term(self, term, *, first):
        coefficient, factors = term.as_coeff_mul()
        sign = "" if first else "+ "
        if coefficient < 0:
            sign = "- "
        coefficient = abs(coefficient)
        if not factors:
            return sign + self.doprint(coefficient)
        scalar = ""
        if coefficient.q != 1:
            scalar = rf"\tfrac{{{coefficient.p}}}{{{coefficient.q}}}\,"
        elif coefficient != 1:
            scalar = self.doprint(coefficient) + r"\,"
        return sign + scalar + self.doprint(Mul(*factors))


def _latex_equation(label, expression, *, markdown):
    printer = _CCSDTPrinter()
    printer.set_index_labels(expression)
    terms = [
        printer.term(term, first=position == 0)
        for position, term in enumerate(expression.as_ordered_terms())
    ]
    rows = [label + " &= " + terms[0], *(r"&\quad " + term for term in terms[1:])]
    separator = " " + r"\\" + "\n"
    if markdown:
        return (
            "$$\n"
            + r"\begin{aligned}"
            + "\n"
            + separator.join(rows)
            + "\n"
            + r"\end{aligned}"
            + "\n$$"
        )
    numbered_rows = [*(row + r" \notag" for row in rows[:-1]), rows[-1]]
    return (
        r"\begin{align}" + "\n" + separator.join(numbered_rows) + "\n" + r"\end{align}"
    )


def render_equations(equations, *, expanded=False, markdown=False):
    """Format the independently derived equations for the document."""
    sections = []
    for title, entries in equation_sections(equations):
        lines = [("### " if markdown else "% ") + title]
        for label, rank, expression in entries:
            if not expanded:
                expression = compact_residual(
                    expression, rank, canonicalize=canonicalize
                )
            lines.append(_latex_equation(label, expression, markdown=markdown))
        sections.append("\n\n".join(lines))
    return "\n\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded", action="store_true", help="print the canonical terms individually"
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="wrap equations for the derivation document",
    )
    options = parser.parse_args()
    print(
        render_equations(
            derive_ccsdt_residuals(),
            expanded=options.expanded,
            markdown=options.markdown,
        )
    )


if __name__ == "__main__":
    main()
