"""Generate the compact RCCSDT and RCCDT contraction program and its adjoint.

The right equations come from the verified tables of the symbolic layer. With
T1-dressed integrals, one program serves both methods. Differentiating the
Lagrangian

    L = E + lambda1 . R1 + lambda2 . R2 / 2 + lambda3 . R3 / 6

backwards through that program gives the partial densities and the left
residual. Each row ``out += c A B`` contributes ``c out_bar B`` to ``A_bar`` and
``c out_bar A`` to ``B_bar``.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

from generate_rccsd_contractions import REPO_ROOT
from generate_rccsd_optimized_contractions import _render_rows

from manybody_lib.symbolic.closed_shell.equations import _rccsdt_contractions as tables
from manybody_lib.symbolic.closed_shell.equations.rccsdt_compact import (
    verify_compact_rccsdt_right,
)


_OUTPUT = (
    REPO_ROOT / "manybody_lib" / "coupled_cluster" / "closed_shell" / "_triples_specs.py"
)
# Electron exchange maps the other mixed blocks to these nine.
_BLOCKS = ("oooo", "ooov", "oovv", "ovoo", "ovov", "ovvo", "ovvv", "vvvo", "vvoo")
_VIRTUAL = set("abcdefgh")
_AMPLITUDES = {
    ("t", 4): "t2", ("t", 6): "t3", ("B", 4): "B2", ("B", 6): "B3",
}


def _spaces(slots):
    return "".join("v" if slot in _VIRTUAL else "o" for slot in slots)


def _block(slots):
    """Use electron exchange to name one of the stored integral blocks."""
    if _spaces(slots) not in _BLOCKS:
        p, q, r, s = slots
        slots = q + p + s + r
    if _spaces(slots) not in _BLOCKS:
        raise ValueError(f"no stored integral block for {slots}")
    return slots


def _operand(token):
    key, slots = token.split(":")
    if (key, len(slots)) in _AMPLITUDES:
        return _AMPLITUDES[key, len(slots)], slots
    if key in ("u", "L"):
        slots = _block(slots)
    return f"{key}_{_spaces(slots)}", slots


def _rows(output, terms):
    rows = []
    for coefficient, monomial in terms:
        names, inputs = zip(*map(_operand, monomial.split()), strict=True)
        coefficient = Fraction(coefficient)
        rows.append(
            (
                coefficient.numerator,
                coefficient.denominator,
                f"{','.join(inputs)}->{output}",
                names,
            )
        )
    return tuple(rows)


# Simultaneous column permutations that leave an operand unchanged.
_PAIR = ((0, 1), (1, 0))
_COLUMN_SYMMETRIES = {
    "t3": tuple(permutations(range(3))),
    "R3_bar": tuple(permutations(range(3))),
    "B3": ((0, 1, 2), (0, 2, 1)),
    **dict.fromkeys(("t2", "B2", "R2_bar", "u_oovv", "L_oovv", "W_oooo"), _PAIR),
}
# These blocks are summed over permutations of the listed columns afterwards.
_SYMMETRIZED = {"R3": (0, 1, 2), "B3_bar": (1, 2), "t3_bar": (0, 1, 2)}


def _orderings(name, slots):
    half = len(slots) // 2
    upper, lower = slots[:half], slots[half:]
    for order in _COLUMN_SYMMETRIES.get(name, (tuple(range(half)),)):
        yield "".join(upper[k] for k in order) + "".join(lower[k] for k in order)


def _equivalent(names, inputs, swapped, dummies):
    """Match two products up to dummy labels and operand symmetries."""

    original = sorted(zip(names, inputs, strict=True))
    groups = [
        [label for label in dummies if (label in _VIRTUAL) == virtual]
        for virtual in (True, False)
    ]
    for orders in product(*map(permutations, groups)):
        rename = str.maketrans(
            "".join(label for group in groups for label in group),
            "".join(label for order in orders for label in order),
        )
        choices = (
            _orderings(name, slots.translate(rename))
            for name, slots in zip(names, swapped, strict=True)
        )
        if any(
            sorted(zip(names, choice, strict=True)) == original
            for choice in product(*choices)
        ):
            return True
    return False


def _symmetric_pair(target, subscripts, names):
    """Return two virtual labels whose exchange leaves the contraction unchanged.

    Half of the label pairs then suffice. The labels are either both summed, or
    both free in a block that is summed over column permutations afterwards. In
    that case their occupied partners must move with them.
    """

    inputs, output = subscripts.split("->")
    inputs = inputs.split(",")
    if len(inputs) < 2 or max(map(len, (*inputs, output))) < 6:
        return ""
    labels = "".join(dict.fromkeys(output + "".join(inputs)))
    virtual = [label for label in labels if label in _VIRTUAL]
    for pair in combinations(virtual, 2):
        free = [label in output for label in pair]
        partner = ()
        if any(free):
            columns = [output.find(label) for label in pair]
            if not set(columns) <= set(_SYMMETRIZED.get(target, ())):
                continue
            partner = tuple(output[3 + column] for column in columns)
        dummies = [label for label in labels if label not in (*output, *pair)]
        swap = str.maketrans(
            "".join((*pair, *partner)), "".join((*pair[::-1], *partner[::-1]))
        )
        swapped = [slots.translate(swap) for slots in inputs]
        if _equivalent(names, inputs, swapped, dummies):
            return "".join(pair)
    return ""


def _annotate(program):
    return tuple(
        (
            target,
            spaces,
            tuple(
                (*row, _symmetric_pair(target, row[2], row[3])) for row in rows
            ),
        )
        for target, spaces, rows in program
    )


def _exchange_blocks():
    yield "B2", "vvoo", ((2, 1, "abij->abij", ("t2",)), (-1, 1, "abji->abij", ("t2",)))
    yield "B3", "vvvooo", (
        (2, 1, "abcijk->abcijk", ("t3",)),
        (-1, 1, "abcjik->abcijk", ("t3",)),
        (-1, 1, "abckji->abcijk", ("t3",)),
    )
    for slots in ("mnie", "mnef", "maef"):
        p, q, r, s = slots
        yield f"L_{_spaces(slots)}", _spaces(slots), _rows(
            slots, ((2, f"u:{slots}"), (-1, f"u:{p}{q}{s}{r}"))
        )


def _right_program():
    intermediates = (
        *_exchange_blocks(),
        *(
            (f"{symbol}_{_spaces(slots)}", _spaces(slots), _rows(slots, terms))
            for symbol, slots, terms in tables.blocks
        ),
    )
    residuals = (
        ("R1", "vo", _rows("ai", tables.right_singles)),
        ("R2", "vvoo", _rows("abij", tables.right_doubles)),
        ("R3", "vvvooo", _rows("abcijk", tables.right_triples)),
    )
    return intermediates, residuals


def _adjoint(intermediates, residuals):
    """Differentiate backwards, visiting the consumers of a block before it.

    Return the partial densities of all operator blocks, followed by the
    derivatives with respect to the amplitudes. Densities contain no integrals.
    """

    contributions = {}
    for name, _, rows in (*intermediates, *residuals):
        for numerator, denominator, subscripts, operands in rows:
            inputs, output = subscripts.split("->")
            inputs = inputs.split(",")
            for position, (operand, slots) in enumerate(
                zip(operands, inputs, strict=True)
            ):
                others = [k for k in range(len(operands)) if k != position]
                sources = [output, *(inputs[k] for k in others)]
                contributions.setdefault((operand, _spaces(slots)), []).append(
                    (
                        numerator,
                        denominator,
                        f"{','.join(sources)}->{slots}",
                        (f"{name}_bar", *(operands[k] for k in others)),
                    )
                )
    defined = {name: position for position, (name, _, _) in enumerate(intermediates)}
    # Bare operands have no dependencies and come last.
    order = sorted(
        contributions, key=lambda key: defined.get(key[0], -1), reverse=True
    )
    derivatives = tuple(
        (f"{name}_bar", spaces, tuple(contributions[name, spaces]))
        for name, spaces in order
    )
    amplitudes = ("B3_bar", "B2_bar", "t2_bar", "t3_bar")
    return (
        tuple(block for block in derivatives if block[0] not in amplitudes),
        tuple(block for block in derivatives if block[0] in amplitudes),
    )


def _energy_derivatives():
    """Differentiate E = E_ref(T1) + L_oovv t2, which is independent of Lambda."""

    ((coefficient, monomial),) = tables.right_energy_correlation
    (integral, integral_slots), (amplitude, amplitude_slots) = map(
        _operand, monomial.split()
    )
    if coefficient != 1:
        raise ValueError("unexpected correlation-energy coefficient")
    density = (
        f"{integral}_bar",
        _spaces(integral_slots),
        ((1, 1, f"{amplitude_slots}->{integral_slots}", (amplitude,)),),
    )
    source = (
        ("t1_bar", "vo", ((2, 1, "me->em", ("f_ov",)),)),
        (
            f"{amplitude}_bar",
            _spaces(amplitude_slots),
            ((1, 1, f"{integral_slots}->{amplitude_slots}", (integral,)),),
        ),
    )
    return (density,), source


def _singles_rows():
    """Differentiate the T1-dressed operators with respect to t1[e, m].

    Dressing replaces a virtual creation slot a by a - t1[a, m] m and an
    occupied annihilation slot i by i + t1[e, i] e. Excitations commute, so
    the derivative is again expressed in dressed blocks. The four-virtual
    block is formed by rows and its terms use the bare integrals here.
    """

    rows = []
    # One-body blocks, including the mean field of t1 in the dressed Fock.
    for p, q in ("ij", "ia", "ai", "ab"):
        spaces = _spaces(p + q)
        density = f"f_{spaces}_bar"
        if p in _VIRTUAL:
            rows.append((-1, 1, f"e{q},m{q}->em", (density, f"f_{_spaces('m' + q)}")))
        if q not in _VIRTUAL:
            rows.append((1, 1, f"{p}m,{p}e->em", (density, f"f_{_spaces(p + 'e')}")))
        for weight, slots in ((2, p + "m" + q + "e"), (-1, p + "m" + "e" + q)):
            slots = _block(slots)
            rows.append(
                (weight, 1, f"{p}{q},{slots}->em", (density, f"u_{_spaces(slots)}"))
            )
    for spaces in _BLOCKS:
        occupied, virtual = iter("ijkl"), iter("abcd")
        slots = "".join(next(virtual if s == "v" else occupied) for s in spaces)
        for position, space in enumerate(spaces):
            creation = position < 2
            if creation != (space == "v"):
                continue
            free, other = ("e", "m") if creation else ("m", "e")
            density = slots[:position] + free + slots[position + 1 :]
            integral = slots[:position] + other + slots[position + 1 :]
            sign = -1 if creation else 1
            if _spaces(integral) == "vvvv":
                a, b, c, _ = integral
                rows.extend(
                    (
                        (1, 1, f"{density},{a}{b}{c}e->em", ("u_vvvo_bar", "bare_vvvv")),
                        (-1, 1, f"{density},{a}k,k{b}{c}e->em",
                         ("u_vvvo_bar", "t1", "bare_ovvv")),
                        (-1, 1, f"{density},{b}k,k{a}e{c}->em",
                         ("u_vvvo_bar", "t1", "bare_ovvv")),
                        (1, 1, f"{density},{a}k,{b}l,kl{c}e->em",
                         ("u_vvvo_bar", "t1", "t1", "bare_oovv")),
                    )
                )
                continue
            integral = _block(integral)
            rows.append(
                (
                    sign, 1, f"{density},{integral}->em",
                    (f"u_{spaces}_bar", f"u_{_spaces(integral)}"),
                )
            )
    return (("t1_bar", "vo", tuple(rows)),)


def _render(name, comment, program):
    blocks = "\n".join(
        f"    (\n        {target!r}, {spaces!r}, (\n{_render_rows(rows, 12)}\n"
        "        ),\n    ),"
        for target, spaces, rows in _annotate(program)
    )
    return f"# {comment}\n{name} = (\n{blocks}\n)"


def generate(output, *, verify=True):
    """Check the compact equations exactly, then write the numerical program."""

    if verify:
        for method in ("ccsdt", "ccdt"):
            verify_compact_rccsdt_right(method)
    intermediates, residuals = _right_program()
    densities, derivatives = _adjoint(intermediates, residuals)
    energy_density, energy_source = _energy_derivatives()
    sections = (
        _render(
            "INTERMEDIATES",
            "Blocks of the right equations in dependency order.",
            intermediates,
        ),
        _render(
            "RIGHT",
            "Representatives before the column sums and the triples projection.",
            residuals,
        ),
        _render(
            "DENSITIES",
            "Derivatives of lambda . R with respect to every operator block, linear\n"
            "# in Lambda and independent of the integrals. The seeds are R*_bar.",
            densities,
        ),
        _render(
            "LEFT",
            "Derivatives of lambda . R with respect to the amplitudes.",
            derivatives,
        ),
        _render(
            "SINGLES",
            "Derivative of the T1-dressed operators contracted with their densities.",
            _singles_rows(),
        ),
        _render(
            "ENERGY_DENSITIES",
            "Operator derivative of the energy beyond its T1-dressed reference part.",
            energy_density,
        ),
        _render(
            "ENERGY_SOURCE",
            "Amplitude derivatives of the energy, the left residual at zero Lambda.",
            energy_source,
        ),
    )
    header = (
        '"""Generated compact RCCSDT and RCCDT contractions in T1-dressed integrals.\n\n'
        "Regenerate with symbolic_derivations/closed_shell/"
        "generate_rccsdt_optimized_contractions.py.\n"
        "Rows contain numerator, denominator, einsum subscripts, operands, and a pair of\n"
        "virtual labels whose exchange leaves the contraction unchanged, if there is one.\n"
        "The four-virtual ladders are evaluated separately in _triples_ladder.py.\n"
        '"""\n'
    )
    output.write_text(header + "\n\n" + "\n\n\n".join(sections) + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="write the tables without the exact symbolic comparison",
    )
    args = parser.parse_args()
    generate(args.output, verify=not args.skip_verification)


if __name__ == "__main__":
    main()
