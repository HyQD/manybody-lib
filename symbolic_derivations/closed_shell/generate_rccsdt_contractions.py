"""Generate original-integral contraction tables for RCCSDT and RCCDT."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_contractions import REPO_ROOT, _SPACE, _operand, _term_spec
from generate_rccsd_rdm_contractions import _render_block

from manybody_lib.symbolic.closed_shell import (
    Delta,
    REFERENCE_ENERGY,
    Tensor,
    derive_rccsdt_left,
    derive_rccsdt_rdms,
    derive_rccsdt_right,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import RCCSDT_LAMBDA3, RCCSDT_T3


_OUTPUT = REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell"
_METHODS = ("ccsdt", "ccdt")
_RANK_NAMES = ("SINGLES", "DOUBLES", "TRIPLES")


def _triples_operand(factor):
    if isinstance(factor, Tensor):
        if factor.symbol == RCCSDT_T3:
            return "t3", factor.indices
        if factor.symbol == RCCSDT_LAMBDA3:
            return "l3", factor.indices[3:] + factor.indices[:3]
    return _operand(factor)


def _specs(terms, indices):
    return (_term_spec(term, indices, operand=_triples_operand) for term in terms)


def _residual_sections(method):
    right = derive_rccsdt_right(method)
    left = derive_rccsdt_left(method)
    correlation = (
        term for term in right.energy if term.factors != (REFERENCE_ENERGY(),)
    )
    yield "ENERGY", _specs(correlation, ())
    for label, residuals in (("RIGHT", right), ("LEFT", left)):
        for rank, name in enumerate(_RANK_NAMES, start=1):
            expression = getattr(residuals, name.lower())
            if expression is not None:
                indices = tuple(map(virtual, "abc"[:rank])) + tuple(
                    map(occupied, "ijk"[:rank])
                )
                yield f"{label}_{name}", _specs(expression, indices)


def _density_sections(method):
    full = derive_rccsdt_rdms(method)
    normal = derive_rccsdt_rdms(method, normal_ordered=True)
    for name, full_blocks, normal_blocks in (
        ("ONE_RDM", full.one_body, normal.one_body),
        ("TWO_RDM", full.two_body, normal.two_body),
    ):
        rows = []
        for block, normal_block in zip(full_blocks, normal_blocks, strict=True):
            if block.indices != normal_block.indices:
                raise ValueError(f"{method} density blocks have different index order")
            normal_terms = []
            reference_terms = []
            for term in block.expression:
                destination = (
                    reference_terms
                    if any(isinstance(factor, Delta) for factor in term.factors)
                    else normal_terms
                )
                destination.append(term)
            # Spectator occupied deltas carry exactly the reference correction.
            if tuple(normal_terms) != normal_block.expression.terms:
                raise ValueError(f"{method} density {block.label} has an unexpected reference split")
            if normal_terms or reference_terms:
                spaces = "".join(_SPACE[index.space] for index in block.indices)
                rows.append(
                    _render_block(
                        spaces,
                        tuple(_specs(normal_terms, block.indices)),
                        tuple(_specs(reference_terms, block.indices)),
                    )
                )
        yield f"{name} = (\n" + "\n".join(rows) + "\n)\n"


def generate(method: str, output_dir: Path) -> None:
    """Write the reference contractions for a single truncation."""

    header = (
        f'"""Generated expanded R{method.upper()} energy, residual and density terms.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/generate_rccsdt_contractions.py.\n"
        "Each term contains numerator, denominator, einsum subscripts, and operands.\n"
        '"""\n'
    )
    sections = []
    for name, terms in _residual_sections(method):
        rows = "\n".join(f"    {term!r}," for term in terms)
        sections.append(f"{name} = (\n{rows}\n)\n")
    sections.extend(_density_sections(method))
    destination = output_dir / method / "_specs.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(header + "\n\n" + "\n\n".join(sections), encoding="utf-8")
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*_METHODS, "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    for method in _METHODS if args.method == "both" else (args.method,):
        generate(method, args.output_dir)


if __name__ == "__main__":
    main()
