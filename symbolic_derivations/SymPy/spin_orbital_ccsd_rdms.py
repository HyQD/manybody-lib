"""Print the spin-orbital CCSD reduced density matrices as LaTeX."""

import argparse
import sys

from sympy.physics.secondquant import PermutationOperator, simplify_index_permutations

if __package__:
    from ._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS, derive_rdms
    from .spin_orbital_ccsd_residuals import latex_equations
else:
    from _ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS, derive_rdms
    from spin_orbital_ccsd_residuals import latex_equations


def _compact_block(expression, indices):
    permutations = []
    for first, second in (indices[:2], indices[2:]):
        if first.assumptions0.get("above_fermi") == second.assumptions0.get(
            "above_fermi"
        ):
            permutations.append(PermutationOperator(first, second))
    return (
        simplify_index_permutations(expression, permutations)
        if permutations
        else expression
    )


def rdm_equations(rdms, *, normal_ordered=False, expanded=False):
    """Return labeled one- and two-body equations for LaTeX presentation."""
    prefix = "normal_" if normal_ordered else ""
    gamma = r"(\gamma_{\mathrm N})" if normal_ordered else r"\gamma"
    Gamma = r"(\Gamma_{\mathrm N})" if normal_ordered else r"\Gamma"
    one = {
        rf"{gamma}_{{{key[0]}}}^{{{key[1]}}}": rdms[prefix + "one"][key]
        for key in ONE_BODY_BLOCKS
    }
    two = {}
    for key, indices in TWO_BODY_BLOCKS.items():
        lower, upper = key.split("_")
        expression = rdms[prefix + "two"][key]
        if not expanded:
            expression = _compact_block(expression, indices)
        two[rf"{Gamma}_{{{lower}}}^{{{upper}}}"] = expression
    return one, two


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--normal-ordered",
        action="store_true",
        help="display just the reference-normal-ordered density blocks",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="display all terms without external-index antisymmetrizers",
    )
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="check the normal-ordered blocks against Gauss and Stanton",
    )
    args = parser.parse_args()
    rdms = derive_rdms()
    if args.check_reference:
        if __package__:
            from ._ccsd.reference import reference_rdms
        else:
            from _ccsd.reference import reference_rdms

        reference = reference_rdms()
        mismatches = [
            f"{kind}/{key}"
            for kind, blocks in reference.items()
            for key, expression in blocks.items()
            if rdms[kind][key] != expression
        ]
        if mismatches:
            raise SystemExit(
                "Density reference check failed for " + ", ".join(mismatches)
            )
        print(
            "Gauss and Stanton Eqs. (6)–(9) and Table IV agree after expansion.",
            file=sys.stderr,
        )

    for equations in rdm_equations(
        rdms, normal_ordered=args.normal_ordered, expanded=args.expanded
    ):
        print(latex_equations(equations))


if __name__ == "__main__":
    main()
