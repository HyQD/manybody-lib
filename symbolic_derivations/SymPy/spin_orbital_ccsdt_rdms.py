"""Derive and print the spin-orbital CCSDT corrections to the CCSD densities."""

import argparse

if __package__:
    from ._ccsd.algebra import canonicalize
    from ._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from ._ccsd.rdm_derivation import derive_rdm_corrections
    from ._grouped_permutations import compact_pairs
    from .spin_orbital_ccsdt_residuals import _latex_equation
else:
    from _ccsd.algebra import canonicalize
    from _ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from _ccsd.rdm_derivation import derive_rdm_corrections
    from _grouped_permutations import compact_pairs
    from spin_orbital_ccsdt_residuals import _latex_equation


def compact_density_block(expression, indices):
    """Use pair antisymmetrizers when both slots have the same orbital space."""

    def permutable(pair):
        first, second = pair
        same_space = first.assumptions0.get("above_fermi") == second.assumptions0.get(
            "above_fermi"
        )
        return pair if same_space else ()

    return compact_pairs(
        expression,
        permutable(indices[:2]),
        permutable(indices[2:]),
        canonicalize=canonicalize,
    )


def render_density_corrections(corrections, *, expanded=False, markdown=False):
    """Render all four one-body and nine independent two-body blocks."""
    equations = []
    for key in ONE_BODY_BLOCKS:
        p, q = key
        label = rf"(\Delta\gamma_N)^{q}_{p}"
        equations.append(
            _latex_equation(label, corrections["one"][key], markdown=markdown)
        )
    for key, indices in TWO_BODY_BLOCKS.items():
        pq, rs = key.split("_")
        label = rf"(\Delta\Gamma_N)^{{{rs}}}_{{{pq}}}"
        expression = corrections["two"][key]
        if not expanded:
            expression = compact_density_block(expression, indices)
        equations.append(_latex_equation(label, expression, markdown=markdown))
    return "\n\n".join(equations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded", action="store_true", help="print the canonical terms individually"
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="wrap equations with Markdown math delimiters",
    )
    options = parser.parse_args()
    print(
        render_density_corrections(
            derive_rdm_corrections(),
            expanded=options.expanded,
            markdown=options.markdown,
        )
    )


if __name__ == "__main__":
    main()
