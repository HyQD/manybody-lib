"""Print spin-orbital EOM-CCSD state and transition density blocks as LaTeX."""

import argparse

if __package__:
    from ._ccsd.eom_rdm import canonicalize_density, derive_eom_rdms
    from ._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from ._grouped_permutations import compact_pairs
    from .spin_orbital_ccsd_residuals import latex_equations
    from .spin_orbital_eom_ccsd import _EOMPrinter
else:
    from _ccsd.eom_rdm import canonicalize_density, derive_eom_rdms
    from _ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from _grouped_permutations import compact_pairs
    from spin_orbital_ccsd_residuals import latex_equations
    from spin_orbital_eom_ccsd import _EOMPrinter


class _DensityPrinter(_EOMPrinter):
    def _print_GroupedPermutationOperator(self, operator):
        # The two groups refer to creation and annihilation slots here.
        # Either pair can be occupied or virtual, e.g. P(ij)P(kl).
        return "".join(
            "P(" + "".join(self._print(index) for (index,) in pair) + ")"
            for pair in (operator.occupied_groups, operator.virtual_groups)
            if pair
        )


def compact_density_block(expression, indices):
    """Group only same-space swaps and check the signed expansion exactly."""

    def same_space(pair):
        p, q = pair
        if p.assumptions0.get("above_fermi") == q.assumptions0.get("above_fermi"):
            return pair
        return ()

    return compact_pairs(
        expression,
        same_space(indices[:2]),
        same_space(indices[2:]),
        canonicalize=canonicalize_density,
    )


def render_block(key, expression, *, normal_ordered=False, expanded=False):
    """Render a creation-first block with the annihilation labels on top."""
    if key in ONE_BODY_BLOCKS:
        lower, upper = key
        symbol = r"\gamma"
    else:
        indices = TWO_BODY_BLOCKS[key]
        lower, upper = key.split("_")
        symbol = r"\Gamma"
        if not expanded:
            expression = compact_density_block(expression, indices)
    if normal_ordered:
        symbol = rf"({symbol}_{{\mathrm{{N}}}})"
    label = rf"{symbol}^{{{upper}}}_{{{lower}}}"
    return latex_equations({label: expression}, printer=_DensityPrinter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded", action="store_true", help="expand all signed pair permutations"
    )
    parser.add_argument(
        "--normal-ordered",
        action="store_true",
        help="print reference-normal-ordered density matrix elements",
    )
    args = parser.parse_args()
    densities = derive_eom_rdms()
    prefix = "normal_" if args.normal_ordered else ""
    print(r"\begingroup\allowdisplaybreaks")
    for kind, blocks in (("one", ONE_BODY_BLOCKS), ("two", TWO_BODY_BLOCKS)):
        for key in blocks:
            print(
                render_block(
                    key,
                    densities[prefix + kind][key],
                    normal_ordered=args.normal_ordered,
                    expanded=args.expanded,
                )
            )
    print(r"\endgroup")


if __name__ == "__main__":
    main()
