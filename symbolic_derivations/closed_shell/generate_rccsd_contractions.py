"""Generate original-integral RCCSD energy and residual contractions."""

from __future__ import annotations

import argparse
from pathlib import Path
import string
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manybody_lib.symbolic.closed_shell import (  # noqa: E402
    Delta,
    FOCK,
    OrbitalSpace,
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    Tensor,
    derive_rccsd_left,
    derive_rccsd_right,
    occupied,
    virtual,
)


_OUTPUT = (
    REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell" / "_residual_specs.py"
)
_SOURCE = {
    FOCK: "f",
    TWO_ELECTRON: "u",
    RCCSD_T1: "t1",
    RCCSD_T2: "t2",
    RCCSD_LAMBDA1: "l1",
    RCCSD_LAMBDA2: "l2",
}
_MULTIPLIER_AXES = {RCCSD_LAMBDA1: (1, 0), RCCSD_LAMBDA2: (2, 3, 0, 1)}
_SPACE = {OrbitalSpace.OCCUPIED: "o", OrbitalSpace.VIRTUAL: "v"}
_METHODS = ("ccs", "ccd", "ccsd")


def _operand(factor):
    if isinstance(factor, Delta):
        return "eye_o", factor.indices
    name, indices = _SOURCE[factor.symbol], factor.indices
    if factor.symbol in (FOCK, TWO_ELECTRON):
        name += "_" + "".join(_SPACE[index.space] for index in indices)
    elif factor.symbol in _MULTIPLIER_AXES:
        # The symbolic lambda is occupied-first. The public arrays are
        # virtual-first for both right amplitudes and independent multipliers.
        indices = tuple(indices[axis] for axis in _MULTIPLIER_AXES[factor.symbol])
    return name, indices


def _term_spec(term, output_indices, operand=_operand):
    if term.operators or term.coefficient.imag:
        raise ValueError("Expected a real-coefficient RCCSD tensor contraction")
    for factor in term.factors:
        if isinstance(factor, Delta):
            if any(
                index not in output_indices or _SPACE[index.space] != "o"
                for index in factor.indices
            ):
                raise ValueError("Expected a delta between occupied external indices")
        elif not isinstance(factor, Tensor) or factor.conjugated:
            raise ValueError("Expected an unconjugated RCCSD tensor factor")
    operands = tuple(operand(factor) for factor in term.factors)
    indices = dict.fromkeys(index for _, slots in operands for index in slots)
    if not all(index in indices for index in output_indices):
        raise ValueError(f"Missing output index in {term}")
    labels = {index: index.name for index in output_indices}
    if any(len(label) != 1 or label not in string.ascii_letters for label in labels.values()):
        output_labels = string.ascii_letters[:len(output_indices)]
        labels = dict(zip(output_indices, output_labels, strict=True))
    dummies = [index for index in indices if index not in labels]
    available = [char for char in string.ascii_letters if char not in labels.values()]
    labels.update(zip(dummies, available[:len(dummies)], strict=True))
    inputs = ",".join("".join(labels[index] for index in slots) for _, slots in operands)
    output = "".join(labels[index] for index in output_indices)
    coefficient = term.coefficient.real
    return (
        coefficient.numerator,
        coefficient.denominator,
        f"{inputs}->{output}",
        tuple(name for name, _ in operands),
    )


def _sections():
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    for method in _METHODS:
        right, left = derive_rccsd_right(method), derive_rccsd_left(method)
        energy = (
            term for term in right.energy if term.factors != (REFERENCE_ENERGY(),)
        )
        for name, terms, indices in (
            ("ENERGY", energy, ()),
            ("RIGHT_SINGLES", right.singles, (a, i)),
            ("RIGHT_DOUBLES", right.doubles, (a, b, i, j)),
            ("LEFT_SINGLES", left.singles, (a, i)),
            ("LEFT_DOUBLES", left.doubles, (a, b, i, j)),
        ):
            if terms is not None:
                yield f"{method.upper()}_{name}", (
                    _term_spec(term, indices) for term in terms
                )


def generate(output):
    header = (
        '"""Generated original-integral closed-shell CC energy and residual terms.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/generate_rccsd_contractions.py.\n"
        "Entries contain numerator, denominator, einsum subscripts, and operands.\n"
        '"""\n'
    )
    sections = []
    for name, specs in _sections():
        rows = "\n".join(f"    {spec!r}," for spec in specs)
        sections.append(f"{name} = (\n{rows}\n)\n")
    output.write_text(header + "\n\n" + "\n\n".join(sections), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
