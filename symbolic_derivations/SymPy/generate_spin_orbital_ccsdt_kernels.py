"""Compile CCSDT schedules or specialize the checked-in schedules to CCDT."""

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


def specialize_ccdt_schedules():
    """Restrict the CCSDT corrections to doubles and triples amplitudes."""
    from manybody_lib.coupled_cluster.spin_orbital.ccsdt._terms import (
        ONE_BODY_TERMS,
        RESIDUAL_TERMS,
        TWO_BODY_TERMS,
    )

    residuals = {key: RESIDUAL_TERMS[key] for key in ("t2", "t3", "l2", "l3")}
    return {
        name: {
            block: tuple(
                term for term in terms if not {"t1", "l1"}.intersection(term[3])
            )
            for block, terms in blocks.items()
        }
        for name, blocks in (
            ("RESIDUAL_TERMS", residuals),
            ("ONE_BODY_TERMS", ONE_BODY_TERMS),
            ("TWO_BODY_TERMS", TWO_BODY_TERMS),
        )
    }


def render_schedules(schedules, *, model="CCSDT"):
    # Keep the generated data diffable by writing one contraction per line.
    command = "generate_spin_orbital_ccsdt_kernels.py"
    if model == "CCDT":
        command += " --ccdt"
    lines = [
        f'"""Generated {model} contractions. Regenerate with {command}."""',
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
    parser.add_argument(
        "--ccdt",
        action="store_true",
        help="derive CCDT corrections by restricting the checked-in CCSDT schedules",
    )
    args = parser.parse_args()
    if args.ccdt:
        source = render_schedules(specialize_ccdt_schedules(), model="CCDT")
    else:
        source = render_schedules(compile_schedules())
    if args.output is None:
        print(source, end="")
    else:
        args.output.write_text(source)


if __name__ == "__main__":
    main()
