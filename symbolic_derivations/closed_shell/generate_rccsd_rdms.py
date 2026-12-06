"""Generate the native full spin-summed RCCSD density equations."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import RDMBlock, derive_rccsd_rdms


def _render_block(block: RDMBlock, *, expanded: bool) -> str:
    if block.rank == 2 and not expanded:
        p, q, r, s = block.indices
        if p.space == q.space and r.space == s.space:
            permutation = rf"\mathcal{{P}}^{{{r.name}{s.name}}}_{{{p.name}{q.name}}}"
            return _render_component(
                block.label,
                block.expression,
                (r, s, p, q),
                factor=True,
                permutation_latex=permutation,
            )
    return _render_component(block.label, block.expression, block.indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="omit permutation sums")
    parser.add_argument("--output-dir", type=Path, help="write two LaTeX fragments")
    args = parser.parse_args()

    densities = derive_rccsd_rdms()
    fragments = [
        (
            name,
            "\n\n".join(
                _render_block(block, expanded=args.expanded) for block in blocks
            ),
        )
        for name, blocks in (
            ("rccsd_one_rdm.tex", densities.one_body),
            ("rccsd_two_rdm.tex", densities.two_body),
        )
    ]
    if args.output_dir is None:
        print("\n\n".join(contents for _, contents in fragments))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, contents in fragments:
        (args.output_dir / name).write_text(contents + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
