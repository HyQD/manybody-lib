"""Generate numerical P-space contraction tables from the closed-shell algebra."""

from __future__ import annotations

import argparse
from pathlib import Path
import pprint
import string
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manybody_lib.symbolic.closed_shell.equations.p_space_force import (  # noqa: E402
    derive_force_rank_block,
    force_rank_blocks,
)
from manybody_lib.symbolic.closed_shell.equations.p_space_metric import (  # noqa: E402
    derive_metric_rank_block,
    metric_rank_blocks,
)
from manybody_lib.symbolic.closed_shell.indices import occupied, virtual  # noqa: E402
from manybody_lib.symbolic.closed_shell.tensors import Delta, OrbitalDimension, Tensor  # noqa: E402


_METHODS = ("cis", "cid", "cisd", "cidt", "cisdt")
_DEFAULT_OUTPUT = (
    REPO_ROOT / "manybody_lib" / "configuration_interaction" / "closed_shell"
    / "_p_space_specs.py"
)
_SOURCE_NAMES = {"C0": "c0", "C1": "c1", "C2": "c2", "C3": "c3", "f": "f", "u": "u"}


def _space(index):
    if index.space.value == "occupied":
        return "o"
    if index.space.value == "virtual":
        return "v"
    raise ValueError(f"unresolved orbital index {index}")


def _term_spec(term, external):
    if term.operators:
        raise ValueError("P-space contraction still contains operators")
    unique = tuple(dict.fromkeys(index for f in term.factors for index in f.indices))
    if not all(index in unique for index in external):
        raise ValueError(f"missing external index in {term}")
    if len(unique) > len(string.ascii_letters):
        raise ValueError("too many summed indices for einsum")
    indices = dict(zip(unique, string.ascii_letters[:len(unique)], strict=True))
    scalar_keys = []
    operand_specs = []
    subscripts = []
    for factor in term.factors:
        if isinstance(factor, Tensor):
            source = _SOURCE_NAMES[factor.symbol.name]
            spaces = ""
            if source in ("f", "u"):
                spaces = "".join(_space(i) for i in factor.indices)
            if factor.conjugated:
                source += "_star"
            if not factor.indices:
                scalar_keys.append(source)
                continue
            operand_specs.append((source, spaces))
        elif isinstance(factor, Delta):
            operand_specs.append((f"eye_{_space(factor.left)}", ""))
        elif isinstance(factor, OrbitalDimension):
            scalar_keys.append("nocc" if factor.space.value == "occupied" else "nvir")
            continue
        else:
            raise TypeError(type(factor).__name__)
        subscripts.append("".join(indices[i] for i in factor.indices))
    output = "".join(indices[i] for i in external)
    equation = ",".join(subscripts) + "->" + output
    if term.coefficient.imag:
        raise ValueError("unexpected complex algebraic P-space coefficient")
    coefficient = (term.coefficient.real.numerator, term.coefficient.real.denominator)
    return coefficient, tuple(scalar_keys), tuple(operand_specs), equation


def _specs(derive, choose, external):
    # Share rank blocks between all truncations. Each expression is generated
    # once; method-specific rank selection is completely static at runtime.
    methods = {}
    blocks = {}
    for method in _METHODS:
        method_blocks = choose(method)
        methods[method] = {}
        for kind, pairs in method_blocks.items():
            keys = tuple((kind, left, right) for left, right in pairs)
            methods[method][kind] = keys
            for key in keys:
                if key not in blocks:
                    expression = derive(*key)
                    blocks[key] = tuple(_term_spec(term, external) for term in expression)
                    print(f"{key}: {expression.term_count} terms", flush=True)
    return methods, blocks


def generate(output):
    a, i, b, j = virtual("a"), occupied("i"), virtual("b"), occupied("j")
    metric_methods, metrics = _specs(derive_metric_rank_block, metric_rank_blocks, (a, i, b, j))
    force_methods, forces = _specs(derive_force_rank_block, force_rank_blocks, (a, i))
    tables = {
        "METRIC_METHODS": metric_methods,
        "FORCE_METHODS": force_methods,
        "METRIC_SPECS": metrics,
        "FORCE_SPECS": forces,
    }
    header = (
        '"""Generated closed-shell P-space numerical contraction tables.\n\n'
        "Regenerate with\n"
        "``symbolic_derivations/closed_shell/generate_p_space_contractions.py``.\n"
        'Do not edit by hand.\n"""\n\n'
    )
    content = header + "\n\n".join(
        f"{name} = {pprint.pformat(value, width=88, sort_dicts=False)}"
        for name, value in tables.items()
    ) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
