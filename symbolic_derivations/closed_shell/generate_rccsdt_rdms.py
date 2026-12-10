"""Generate expanded spin-summed RCCSDT and RCCDT density equations as LaTeX."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import (
    derive_rccsdt_rdms,
    verify_rccsdt_rdms,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccsdt", "ccdt"), default="ccsdt")
    parser.add_argument(
        "--section",
        choices=("one-rdm", "two-rdm", "all"),
        default="all",
        help="select the fragments to render",
    )
    parser.add_argument(
        "--normal-ordered",
        action="store_true",
        help="use densities normal ordered with respect to the reference",
    )
    parser.add_argument(
        "--verify-derivatives",
        action="store_true",
        help="compare full BCH densities with the bare-integral derivatives",
    )
    parser.add_argument("--output-dir", type=Path, help="write LaTeX fragments")
    args = parser.parse_args()

    if args.verify_derivatives:
        verify_rccsdt_rdms(args.method)
    densities = derive_rccsdt_rdms(args.method, normal_ordered=args.normal_ordered)
    convention = "reference-normal-ordered" if args.normal_ordered else "full"
    suffix = "_normal_ordered" if args.normal_ordered else ""
    sections = (("one-rdm", densities.one_body), ("two-rdm", densities.two_body))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for section, blocks in sections:
        if args.section not in ("all", section):
            continue
        header = f"% Expanded R{args.method.upper()} {convention} {section}"
        body = "\n\n".join(
            (
                header,
                *(
                    _render_component(block.label, block.expression, block.indices)
                    for block in blocks
                ),
            )
        )
        if args.output_dir is None:
            print(body + "\n")
        else:
            stem = section.replace("-", "_")
            destination = args.output_dir / f"r{args.method}_{stem}{suffix}.tex"
            destination.write_text(body + "\n", encoding="utf-8")
            print(destination)


if __name__ == "__main__":
    main()
