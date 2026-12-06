"""Print native closed-shell coupled-cluster Lambda residuals as LaTeX."""

from __future__ import annotations

import argparse

from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import derive_rccsd_left, occupied, virtual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccs", "ccd", "ccsd"), default="ccsd")
    parser.add_argument("--expanded", action="store_true", help="omit permutation sums")
    args = parser.parse_args()

    equations = derive_rccsd_left(args.method)
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    sections = []
    if equations.singles is not None:
        sections.append(
            _render_component(r"\widetilde R^i_a", equations.singles, (i, a))
        )
    if equations.doubles is not None:
        sections.append(
            _render_component(
                r"\widetilde R^{ij}_{ab}",
                equations.doubles,
                (a, b, i, j),
                factor=not args.expanded,
            )
        )
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
