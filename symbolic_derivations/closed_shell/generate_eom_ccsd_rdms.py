"""Print full or reference-normal-ordered HJO EOM-CCSD densities as LaTeX."""

import argparse

if __package__:
    from .generate_rccsd_right import _render_component
else:
    from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import RDMBlock, derive_eom_ccsd_rdms


def render_block(block: RDMBlock, *, normal_ordered=False, expanded=False) -> str:
    """Group column swaps only when both pairs stay within their orbital spaces."""
    label = block.label
    if normal_ordered:
        symbol = r"\gamma" if block.rank == 1 else r"\Gamma"
        label = label.replace(symbol, rf"({symbol}_{{\mathrm{{N}}}})")
    indices = block.indices
    permutation = ""
    if block.rank == 2 and not expanded:
        p, q, r, s = indices
        if p.space == q.space and r.space == s.space:
            indices = (r, s, p, q)
            permutation = rf"\mathcal{{P}}^{{{r.name}{s.name}}}_{{{p.name}{q.name}}}"
    return _render_component(
        label,
        block.expression,
        indices,
        factor=bool(permutation),
        permutation_latex=permutation,
        terms_per_row=2,
        number_each_row=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded", action="store_true", help="expand simultaneous column swaps"
    )
    parser.add_argument(
        "--normal-ordered",
        action="store_true",
        help="print reference-normal-ordered density matrix elements",
    )
    args = parser.parse_args()
    densities = derive_eom_ccsd_rdms(normal_ordered=args.normal_ordered)
    print(r"\begingroup\allowdisplaybreaks")
    for block in (*densities.one_body, *densities.two_body):
        print(
            render_block(
                block, normal_ordered=args.normal_ordered, expanded=args.expanded
            )
        )
    print(r"\endgroup")


if __name__ == "__main__":
    main()
