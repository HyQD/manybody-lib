"""Generate original-basis spin-summed closed-shell CC density contractions."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_contractions import REPO_ROOT, _METHODS, _SPACE, _term_spec

from manybody_lib.symbolic.closed_shell import (  # noqa: E402
    Delta,
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    Tensor,
    derive_rccsd_rdms,
)


_OUTPUT = REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell" / "_rdm_specs.py"
_INACTIVE = {
    "ccs": (RCCSD_T2, RCCSD_LAMBDA2),
    "ccd": (RCCSD_T1, RCCSD_LAMBDA1),
    "ccsd": (),
}


def _block_specs(blocks, inactive):
    for block in blocks:
        normal, reference = [], []
        for term in block.expression:
            if any(
                isinstance(factor, Tensor) and factor.symbol in inactive
                for factor in term.factors
            ):
                continue
            # In these bare RDMs every surviving delta is an occupied
            # spectator contraction between external operator slots.
            has_reference = any(isinstance(factor, Delta) for factor in term.factors)
            destination = reference if has_reference else normal
            destination.append(_term_spec(term, block.indices))
        if normal or reference:
            spaces = "".join(_SPACE[index.space] for index in block.indices)
            yield spaces, normal, reference


def _render_block(spaces, normal, reference):
    lines = ["    (", f"        {spaces!r},"]
    for terms in (normal, reference):
        if terms:
            lines.append("        (")
            lines.extend(f"            {term!r}," for term in terms)
            lines.append("        ),")
        else:
            lines.append("        (),")
    lines.append("    ),")
    return "\n".join(lines)


def generate(output):
    header = (
        '"""Generated original-basis spin-summed closed-shell CC density terms.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/generate_rccsd_rdm_contractions.py.\n"
        "Each block lists its normal-ordered terms and its reference contributions.\n"
        '"""\n'
    )
    densities = derive_rccsd_rdms()
    sections = []
    for method in _METHODS:
        for name, blocks in (("ONE_RDM", densities.one_body), ("TWO_RDM", densities.two_body)):
            rows = "\n".join(
                _render_block(*block) for block in _block_specs(blocks, _INACTIVE[method])
            )
            sections.append(f"{method.upper()}_{name} = (\n{rows}\n)\n")
    output.write_text(header + "\n\n" + "\n\n".join(sections), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
