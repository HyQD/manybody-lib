"""Compile the expanded EOM-CCSD projections into numerical contraction tables."""

import argparse
from pathlib import Path
from string import ascii_letters
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CC = ROOT / "manybody_lib" / "coupled_cluster"


def _spin_spaces(indices):
    return "".join("v" if i.assumptions0.get("above_fermi") else "o" for i in indices)


def _spin_terms(expression, external):
    from sympy import KroneckerDelta
    from sympy.physics.secondquant import AntiSymmetricTensor

    for term in expression.as_ordered_terms():
        coefficient, factors = term.as_coeff_mul()
        if not coefficient:
            continue
        names, inputs = [], []
        labels = {index: index.name for index in external}
        available = (c for c in ascii_letters if c not in labels.values())
        for factor in factors:
            base, power = factor.as_base_exp()
            if isinstance(base, KroneckerDelta):
                slots = base.args
                if _spin_spaces(slots) != "oo" or not set(slots) <= set(external):
                    raise ValueError(f"Unexpected density contraction {base}")
                name = "eye_o"
            elif isinstance(base, AntiSymmetricTensor):
                name = str(base.symbol)
                slots = (*base.upper, *base.lower)
                if name in ("r", "l", "t"):
                    if name == "l":
                        slots = (*base.lower, *base.upper)
                    name += str(len(base.upper))
                elif name in ("f", "v", "b"):
                    name += "_" + _spin_spaces(slots)
                elif name not in ("Eref", "r0", "l0"):
                    raise ValueError(f"Unknown tensor {base}")
            else:
                raise ValueError(f"Unexpected factor {factor}")
            for i in slots:
                if i not in labels:
                    labels[i] = next(available)
            inputs.extend(["".join(labels[i] for i in slots)] * int(power))
            names.extend([name] * int(power))
        equation = ",".join(inputs) + "->" + "".join(labels[i] for i in external)
        yield int(coefficient.p), int(coefficient.q), equation, tuple(names)


def _density(spaces, terms, normal_terms):
    # Delta factors are occupied spectators from normal ordering. Verify
    # this split against the independently available normal-ordered blocks.
    normal, reference = [], []
    for term in terms:
        (reference if "eye_o" in term[-1] else normal).append(term)
    if sorted(normal) != sorted(normal_terms):
        raise AssertionError(f"Incorrect normal-ordered block {spaces}")
    return spaces, normal, reference


def spin_orbital():
    from sympy import Symbol

    from symbolic_derivations.SymPy._ccsd.eom import derive_actions
    from symbolic_derivations.SymPy._ccsd.eom_rdm import derive_eom_rdms
    from symbolic_derivations.SymPy._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS

    a, b = (Symbol(name, above_fermi=True) for name in "ab")
    i, j = (Symbol(name, below_fermi=True) for name in "ij")
    yield from _actions(derive_actions, _spin_terms, (a, b, i, j))
    densities = derive_eom_rdms()
    for kind, blocks in (("one", ONE_BODY_BLOCKS), ("two", TWO_BODY_BLOCKS)):
        yield kind.upper() + "_RDM", [
            _density(
                _spin_spaces(indices),
                _spin_terms(densities[kind][key], indices),
                _spin_terms(densities["normal_" + kind][key], indices),
            )
            for key, indices in blocks.items()
        ]


def closed_shell():
    from manybody_lib.symbolic.closed_shell import (
        Delta,
        REFERENCE_ENERGY,
        derive_eom_ccsd,
        derive_eom_ccsd_rdms,
        occupied,
        virtual,
    )
    from manybody_lib.symbolic.closed_shell.equations.eom_ccsd import (
        EOM_FIELD,
        EOM_LEFT,
        EOM_RIGHT,
    )
    from symbolic_derivations.closed_shell.generate_rccsd_contractions import (
        _SPACE,
        _operand,
        _term_spec,
    )

    def spaces(indices):
        return "".join(_SPACE[index.space] for index in indices)

    def operand(factor):
        if isinstance(factor, Delta):
            return _operand(factor)
        symbol, slots = factor.symbol, factor.indices
        if symbol == REFERENCE_ENERGY:
            return "Eref", slots
        if symbol == EOM_FIELD:
            return "b_" + spaces(slots), slots
        if symbol in EOM_LEFT:
            rank = EOM_LEFT.index(symbol)
            return f"l{rank}", slots[rank:] + slots[:rank]
        if symbol in EOM_RIGHT:
            return f"r{EOM_RIGHT.index(symbol)}", slots
        return _operand(factor)

    def terms(expression, indices):
        return (_term_spec(term, indices, operand) for term in expression)

    indices = (*map(virtual, "ab"), *map(occupied, "ij"))
    yield from _actions(derive_eom_ccsd, terms, indices)
    full = derive_eom_ccsd_rdms()
    normal = derive_eom_ccsd_rdms(normal_ordered=True)
    for kind, blocks, checks in (
        ("ONE_RDM", full.one_body, normal.one_body),
        ("TWO_RDM", full.two_body, normal.two_body),
    ):
        yield kind, [
            _density(
                spaces(block.indices),
                terms(block.expression, block.indices),
                terms(check.expression, check.indices),
            )
            for block, check in zip(blocks, checks, strict=True)
        ]


def _actions(derive, terms, indices):
    a, b, i, j = indices
    outputs = ((), (a, i), (a, b, i, j))
    for operator, prefix in (("H", ""), ("B", "ONE_BODY_")):
        actions = derive(operator)
        for side in ("r", "l"):
            yield prefix + "SIGMA_" + side.upper(), [
                list(terms(actions[f"{side}{rank}"], free))
                for rank, free in enumerate(outputs)
            ]


def _render_terms(terms, indent):
    if not terms:
        return [indent + "(),"]
    return [indent + "(", *(f"{indent}    {t!r}," for t in terms), indent + "),"]


def render(generate):
    lines = [
        '"""Expanded EOM-CCSD contractions. Regenerate with dev/generate_eom_ccsd_kernels.py.',
        "",
        "Each term gives numerator, denominator, einsum subscripts and operand names.",
        "Action blocks are scalar, singles and doubles. Density blocks list orbital",
        "spaces, normal-ordered terms and the additional reference contractions.",
        '"""',
    ]
    for name, blocks in generate():
        lines.extend(("", f"{name} = ("))
        if name.endswith("_RDM"):
            for spaces, normal, reference in blocks:
                lines.extend(("    (", f"        {spaces!r},"))
                lines.extend(_render_terms(normal, "        "))
                lines.extend(_render_terms(reference, "        "))
                lines.append("    ),")
        else:
            for block in blocks:
                lines.extend(_render_terms(block, "    "))
        lines.append(")")
    return "\n".join(lines) + "\n"


def main():
    drivers = {"spin_orbital": spin_orbital, "closed_shell": closed_shell}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=drivers, help="default: both")
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    for key in ([args.representation] if args.representation else drivers):
        path = CC / key / "eom_ccsd" / "_terms.py"
        source = render(drivers[key])
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != source:
                raise SystemExit(f"Stale contraction table: {path}")
        else:
            path.write_text(source, encoding="utf-8")
        print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
