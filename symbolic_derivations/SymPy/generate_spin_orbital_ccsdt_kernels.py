"""Compile the derived CCSDT equations into NumPy contraction schedules."""

import argparse
from itertools import product
from pathlib import Path
from string import ascii_letters

from sympy import Add, Symbol
from sympy.physics.secondquant import AntiSymmetricTensor

if __package__:
    from ._ccsd.algebra import canonicalize
    from ._ccsd.lambda_derivation import _index_groups
    from ._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from ._ccsd.rdm_derivation import derive_rdm_corrections
    from ._grouped_permutations import GroupedPermutationOperator, compact_residual
    from .spin_orbital_ccsdt_rdms import compact_density_block
    from .spin_orbital_ccsdt_residuals import derive_ccsdt_residuals
else:
    from _ccsd.algebra import canonicalize
    from _ccsd.lambda_derivation import _index_groups
    from _ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from _ccsd.rdm_derivation import derive_rdm_corrections
    from _grouped_permutations import GroupedPermutationOperator, compact_residual
    from spin_orbital_ccsdt_rdms import compact_density_block
    from spin_orbital_ccsdt_residuals import derive_ccsdt_residuals


def _operand(factor):
    name = str(factor.symbol)
    if name in ("t", "l"):
        rank = len(factor.upper)
        indices = (
            factor.upper + factor.lower if name == "t" else factor.lower + factor.upper
        )
        return f"{name}{rank}", indices
    indices = factor.upper + factor.lower
    spaces = "".join(
        "v" if index.assumptions0.get("above_fermi") else "o" for index in indices
    )
    return f"{name}_{spaces}", indices


def _actions(operators, output):
    """Convert simultaneous external relabeling into NumPy axis orders."""
    combined = []
    for actions in product(*(operator.actions for operator in operators)):
        sign = 1
        mapping = {index: index for index in output}
        for action_sign, replacement in actions:
            sign *= action_sign
            mapping = {
                key: replacement.get(value, value) for key, value in mapping.items()
            }
        inverse = {value: key for key, value in mapping.items()}
        combined.append((sign, tuple(output.index(inverse[index]) for index in output)))
    return tuple(combined)


def compile_equation(expression, output):
    """Return weighted contractions and signed output permutations."""
    compiled = []
    for term in expression.as_ordered_terms():
        coefficient, factors = term.as_coeff_mul()
        if not coefficient:
            continue
        operators, operands = [], []
        for factor in factors:
            if isinstance(factor, GroupedPermutationOperator):
                operators.append(factor)
            else:
                base, power = factor.as_base_exp()
                if not isinstance(base, AntiSymmetricTensor):
                    raise ValueError(f"Unsupported factor: {factor}")
                operands.extend([_operand(base)] * int(power))
        labels = dict(zip(output, ascii_letters))
        inputs = []
        for _, indices in operands:
            names = []
            for index in indices:
                if index not in labels:
                    labels[index] = ascii_letters[len(labels)]
                names.append(labels[index])
            inputs.append("".join(names))
        rhs = "".join(labels[index] for index in output)
        subscripts = ",".join(inputs) + "->" + rhs
        compiled.append(
            (
                int(coefficient.p),
                int(coefficient.q),
                subscripts,
                tuple(name for name, _ in operands),
                _actions(operators, output),
            )
        )
    return tuple(compiled)


def compile_schedules():
    residuals = {}
    for label, expression in derive_ccsdt_residuals().items():
        rank = int(label[-1])
        virtual, occupied = _index_groups(rank, Symbol)
        compact = compact_residual(expression, rank, canonicalize=canonicalize)
        residuals[label] = compile_equation(compact, virtual + occupied)
    densities = derive_rdm_corrections()
    one = {
        label: compile_equation(densities["one"][label], indices)
        for label, indices in ONE_BODY_BLOCKS.items()
    }
    two = {
        label: compile_equation(
            compact_density_block(densities["two"][label], indices), indices
        )
        for label, indices in TWO_BODY_BLOCKS.items()
    }
    return {"RESIDUAL_TERMS": residuals, "ONE_BODY_TERMS": one, "TWO_BODY_TERMS": two}


def render_schedules(schedules):
    # Keep the generated data diffable by writing one contraction per line.
    lines = [
        '"""Generated CCSDT contractions. Regenerate with generate_spin_orbital_ccsdt_kernels.py."""',
        "",
    ]
    for name, blocks in schedules.items():
        lines.append(f"{name} = {{")
        for label, terms in blocks.items():
            if not terms:
                lines.append(f"    {label!r}: (),")
                continue
            lines.extend(
                [
                    f"    {label!r}: (",
                    *(f"        {term!r}," for term in terms),
                    "    ),",
                ]
            )
        lines.extend(["}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write the generated module to this path"
    )
    output = parser.parse_args().output
    source = render_schedules(compile_schedules())
    if output is None:
        print(source, end="")
    else:
        output.write_text(source)


if __name__ == "__main__":
    main()
