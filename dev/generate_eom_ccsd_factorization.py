"""Build both unshifted EOM-CCSD actions from a single linear Lambda graph.

Run with --check to re-expand the two graphs and verify the checked-in tables.
All coefficients and metric factors are rational. Only development needs the
symbolic input tables. Each production contraction has at most two operands.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from runpy import run_path
from types import SimpleNamespace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eom_ccsd_expand import check
from manybody_lib.symbolic.closed_shell.equations import _rccsd_contractions as hjo

HALF = Fraction(1, 2)
QUARTER = Fraction(1, 4)

# Gauss--Stanton, Tables II and III, in the T1-rotated frame. Here u is
# antisymmetrized for spin orbitals. l uses the printed occupied-first order.
SPIN_BLOCKS = (
    ("F", "ae", ((1, "f:ae"), (-HALF, "t:afmn u:mnef"))),
    ("F", "mi", ((1, "f:mi"), (HALF, "t:efin u:mnef"))),
    ("F", "me", ((1, "f:me"),)),
    ("W", "mnij", ((1, "u:mnij"), (HALF, "t:efij u:mnef"))),
    ("W", "mbej", ((1, "u:mbej"), (-1, "t:fbjn u:mnef"))),
    (
        "W",
        "abei",
        (
            (1, "u:abei"),
            (-1, "F:me t:abmi"),
            (HALF, "t:abmn u:mnei"),
            (-1, "t:afmi u:mbef"),
            (1, "t:bfmi u:maef"),
        ),
    ),
    (
        "W",
        "mbij",
        (
            (1, "u:mbij"),
            (-1, "F:me t:beij"),
            (HALF, "t:efij u:mbef"),
            (1, "t:bejn u:mnie"),
            (-1, "t:bein u:mnje"),
        ),
    ),
    ("G", "ae", ((-HALF, "l:ijab t:ebij"),)),
    ("G", "mi", ((HALF, "t:abmj l:ijab"),)),
)
SPIN_SINGLES = (
    (1, "F:ia"),
    (1, "l:ie F:ea"),
    (-1, "F:im l:ma"),
    (1, "W:ieam l:me"),
    (HALF, "l:imef W:efam"),
    (-HALF, "W:iemn l:mnae"),
    (-1, "u:eifa G:ef"),
    (-1, "u:mina G:mn"),
)
# The final projector is normalized. A single independent permutation
# sum thus gives a factor two, a double sum gives four.
SPIN_DOUBLES = (
    (1, "u:ijab"),
    (2, "l:ijae F:eb"),
    (-2, "l:imab F:jm"),
    (HALF, "l:mnab W:ijmn"),
    (2, "l:ie u:ejab"),
    (-2, "l:ma u:ijmb"),
    (4, "l:imae W:jebm"),
    (4, "l:ia F:jb"),
    (2, "u:ijae G:be"),
    (-2, "u:imab G:mj"),
)


def spaces(indices):
    return "".join("v" if c in "abcdef" else "o" for c in indices)


def term(scale, equation, *names):
    return scale.numerator, scale.denominator, equation, names


def definition(name, shape, terms):
    return name, shape, tuple(terms)


def _dress(interaction, fixed):
    """Lower triangular T1 transformations one axis at a time, holes first."""

    def block(pattern, start=0):
        # Apply annihilation-side rotations before creation-side rotations.
        # The recursion therefore never constructs a dressed vvvv tensor.
        slots = [i for i in range(start, 4) if pattern[i] == "vvoo"[i]]
        if not slots:
            return f"{interaction}_{pattern}"
        axis = slots[0]
        name = f"D{axis}_{pattern}"
        if name in fixed:
            return name
        assert pattern != "vvvv"
        changed = pattern[:axis] + "oovv"[axis] + pattern[axis + 1 :]
        origin = block(pattern, axis + 1)
        other = block(changed, axis + 1)
        labels = "pqrs"
        contracted = labels[:axis] + "x" + labels[axis + 1 :]
        pair = labels[axis] + "x" if axis < 2 else "x" + labels[axis]
        fixed[name] = definition(
            name,
            pattern,
            (
                term(1, "pqrs->pqrs", origin),
                term(-1 if axis < 2 else 1, f"{pair},{contracted}->pqrs", "t1", other),
            ),
        )
        return name

    return block


def _graph(closed_shell):
    interaction = "u" if closed_shell else "v"
    fixed, linear = {}, {}
    dress = _dress(interaction, fixed)

    # The change in normal ordering contributes t1 times the original
    # direct/exchange combination before rotating either Fock index.
    for key, slots, sign, correction in (
        ("ov", "me", 0, ""),
        ("vv", "ae", -1, "am,me->ae"),
        ("oo", "mi", 1, "ei,me->mi"),
    ):
        p, q = slots
        unrotated = f"{interaction}_{key[0]}o{key[1]}v"
        items = [
            term(1, f"{slots}->{slots}", f"f_{key}"),
            term(2 if closed_shell else 1, f"fn,{p}n{q}f->{slots}", "t1", unrotated),
        ]
        if closed_shell:
            items.append(
                term(-1, f"fn,{p}nf{q}->{slots}", "t1", f"u_{key[0]}ov{key[1]}")
            )
        if correction:
            items.append(term(sign, correction, "t1", "d_ov"))
        fixed["d_" + key] = definition("d_" + key, key, items)

    def operand(token):
        symbol, slots = token.split(":")
        pattern = spaces(slots)
        if symbol == "l":
            rank = len(slots) // 2
            return "l" + str(rank), slots[rank:] + slots[:rank]
        if symbol == "t":
            return "t2", slots
        if symbol == "u":
            return dress(pattern), slots
        if symbol == "f":
            return "d_" + pattern, slots
        name = symbol + "_" + pattern
        if symbol == "L" and name not in fixed:
            swapped = pattern[:2] + pattern[2:][::-1]
            fixed[name] = definition(
                name,
                pattern,
                (
                    term(2, "pqrs->pqrs", dress(pattern)),
                    term(-1, "pqsr->pqrs", dress(swapped)),
                ),
            )
        return name, slots

    def lower(formula, output, factor=1, *, source=False):
        for scale, product in formula:
            names, inputs = zip(*(operand(token) for token in product.split()))
            if source and not any(k in ("l1", "l2", "G_oo", "G_vv") for k in names):
                # Lambda-independent source eta = dE/dT.
                names += ("l0",)
                inputs += ("",)
            yield term(scale * factor, ",".join(inputs) + "->" + output, *names)

    for symbol, slots, formula in (hjo.blocks if closed_shell else SPIN_BLOCKS):
        if symbol not in ("F", "W", "G"):
            continue
        name = symbol + "_" + spaces(slots)
        target = linear if symbol == "G" else fixed
        target[name] = definition(name, spaces(slots), lower(formula, slots))

    if closed_shell:
        singles = list(lower(hjo.left_singles, "ai", source=True))
        # Replace both terms of the particle ladder by the shared schedule below.
        without_ladder = [
            (c, s)
            for c, s in hjo.left_doubles_pair
            if s not in ("l:ijef u:efab", "l:ijef t:efmn u:mnab")
        ]
        doubles = list(lower(without_ladder, "abij", 2, source=True))
    else:
        singles = list(lower(SPIN_SINGLES, "ai", source=True))
        doubles = list(lower(SPIN_DOUBLES, "abij", source=True))

    w = HALF if closed_shell else QUARTER
    k = 2 * w
    linear["X"] = definition("X", "vooo", (term(1, "efij,fm->emij", "l2", "t1"),))
    linear["Y"] = definition(
        "Y",
        "oooo",
        (
            term(1, "enij,em->mnij", "X", "t1"),
            term(k, "efij,efmn->mnij", "l2", "t2"),
        ),
    )
    doubles.extend(
        (
            term(k, "efij,efab->abij", "l2", interaction + "_vvvv"),
            term(-2 * k, "emij,emab->abij", "X", interaction + "_vovv"),
            term(k, "mnij,mnab->abij", "Y", interaction + "_oovv"),
        )
    )
    # The scalar sector and the residual product distinguish the bare
    # similarity-transformed action from the excitation Jacobian.
    linear["s0"] = definition(
        "s0",
        "",
        (
            term(1, ",->", "l0", "E"),
            term(1, "ai,ai->", "l1", "O1"),
            term(w, "abij,abij->", "l2", "O2"),
        ),
    )
    singles += [term(1, "ai,->ai", "l1", "E"), term(1, "abij,bj->ai", "l2", "O1")]
    doubles.append(term(1, "abij,->abij", "l2", "E"))
    linear["s1"] = definition("s1", "vo", singles)
    linear["s2"] = definition("s2", "vvoo", doubles)
    return tuple(fixed.values()), tuple(linear.values())


def _transpose(left, weight):
    """Transpose every binary contraction under the bilinear EOM pairing."""
    reverse = defaultdict(list)
    shapes = {name: shape for name, shape, _ in left}
    weights = {"s2": weight, "l2": weight}
    for out, _, terms in reversed(left):
        trial = "r" + out[1] if out in ("s0", "s1", "s2") else out
        for n, d, eq, names in terms:
            (idx,) = (
                i for i, x in enumerate(names) if x in shapes or x in ("l0", "l1", "l2")
            )
            source = names[idx]
            inputs, result = eq.split("->")
            axes = inputs.split(",")
            axes[idx], result = result, axes[idx]
            coefficient = Fraction(n, d) * weights.get(out, 1) / weights.get(source, 1)
            reverse[source].append(
                term(
                    coefficient,
                    ",".join(axes) + "->" + result,
                    *names[:idx],
                    trial,
                    *names[idx + 1 :],
                )
            )

    for name, shape, _ in reversed(left):
        if name in reverse:
            yield definition(name, shape, reverse[name])
    for rank, shape in enumerate(("", "vo", "vvoo")):
        yield definition(f"s{rank}", shape, reverse[f"l{rank}"])


def _project(closed_shell):
    """Take the normalized representative in the redundant doubles array."""
    w = HALF if closed_shell else QUARTER
    pairs = [term(w, "abij->abij", "s2"), term(w, "baji->abij", "s2")]
    if not closed_shell:
        pairs += [term(-w, "baij->abij", "s2"), term(-w, "abji->abij", "s2")]
    return (
        definition("out0", "", (term(1, "->", "s0"),)),
        definition("out1", "vo", (term(1, "ai->ai", "s1"),)),
        definition("out2", "vvoo", pairs),
    )


def _field_column(closed_shell):
    """One-body energy and T residuals in the same triangular orbital frame."""
    n = 2 if closed_shell else 1
    yield definition(
        "E",
        "",
        (
            term(n, "ii->", "b_oo"),
            term(n, "me,em->", "b_ov", "t1"),
        ),
    )
    singles = [
        term(1, "ai->ai", "b_vo"),
        term(1, "ae,ei->ai", "b_vv", "t1"),
        term(-1, "am,mi->ai", "t1", "F_oo"),
        term(n, "me,aeim->ai", "F_ov", "t2"),
    ]
    if closed_shell:
        singles.append(term(-1, "me,eaim->ai", "F_ov", "t2"))
    yield definition("O1", "vo", singles)
    yield definition(
        "O2",
        "vvoo",
        (
            term(1, "aeij,be->abij", "t2", "F_vv"),
            term(1, "beji,ae->abij", "t2", "F_vv"),
            term(-1, "abim,mj->abij", "t2", "F_oo"),
            term(-1, "bajm,mi->abij", "t2", "F_oo"),
        ),
    )


def _reference_column(closed_shell):
    """Expand the existing CCSD energy and both T residuals independently."""
    if closed_shell:
        from manybody_lib.coupled_cluster.closed_shell import _residual_specs as cc

        energy = cc.CCSD_ENERGY
        singles, doubles = cc.CCSD_RIGHT_SINGLES, cc.CCSD_RIGHT_DOUBLES
    else:
        from dev.generate_eom_ccsd_kernels import _spin_terms
        from symbolic_derivations.SymPy._ccsd.reference import (
            _indices,
            reference_equations,
        )

        equations = reference_equations()
        a, b, i, j = _indices("abij", free=True)
        energy = tuple(_spin_terms(equations["energy"], ()))
        singles = _spin_terms(equations["t1"], (a, i))
        doubles = _spin_terms(equations["t2"], (a, b, i, j))

    yield definition("E", "", (term(1, "->", "Eref"), *energy))
    yield definition("O1", "vo", singles)
    yield definition("O2", "vvoo", doubles)


def _one_body(definitions):
    """Specialize f -> b and u, v -> 0, then remove dead contractions."""
    zeros = set()
    live = []
    for name, shape, terms in definitions:
        items = []
        for n, d, eq, operands in terms:
            if any(x in zeros or x.startswith(("u_", "v_")) for x in operands):
                continue
            items.append((n, d, eq, tuple(x.replace("f_", "b_") for x in operands)))
        # The two surviving W terms contain F_ov times t2. Contract t2
        # with the trial first, avoiding both vvvo and ovoo field blocks.
        if name == "s1":
            items = [t for t in items if not any(x.startswith("W_") for x in t[3])]
            items += [
                term(-1, "na,ni->ai", "F_ov", "G_oo"),
                term(1, "af,if->ai", "G_vv", "F_ov"),
            ]
        if items:
            live.append(definition(name, shape, items))
        else:
            zeros.add(name)
    needed = {"s0", "s1", "s2"}
    result = []
    for entry in reversed(live):
        if entry[0] in needed:
            result.append(entry)
            needed.update(x for t in entry[2] for x in t[3])
    return tuple(reversed(result))


def schedules(closed_shell, expanded):
    fixed, left = _graph(closed_shell)
    for key in ("H", "B"):
        if key == "B":
            surviving = _one_body(fixed + left)
            names = {entry[0] for entry in fixed}
            fixed = tuple(e for e in surviving if e[0] in names)
            left = tuple(e for e in surviving if e[0] not in names)
        prefix = "" if key == "H" else "ONE_BODY_"
        column = (
            tuple(_field_column(closed_shell))
            if key == "B"
            else tuple(_reference_column(closed_shell))
        )
        setup = fixed + (column if key == "B" else ())
        yield key + "_FIXED", setup
        for side, graph in (
            ("L", left),
            ("R", tuple(_transpose(left, HALF if closed_shell else QUARTER))),
        ):
            for _, shape, terms in setup + graph:
                for _, _, eq, operands in terms:
                    if (
                        len(operands) > 2
                        or len(set(eq.replace(",", "").split("->")[0])) > 6
                        or len(shape) > 4
                        or shape == "vvvv"
                    ):
                        raise AssertionError(
                            f"Unexpected contraction {eq} of {operands}"
                        )
            expected = getattr(expanded, prefix + "SIGMA_" + side)
            check(
                column + fixed + graph + _project(closed_shell),
                expected,
                closed_shell=closed_shell,
            )
            yield key + "_" + side, graph


def render(closed_shell, expanded):
    lines = [
        '"""Prepared EOM-CCSD schedules. See dev/generate_eom_ccsd_factorization.py.',
        "",
        "Each block lists its name, orbital spaces and exact einsum terms.",
        "Both sides end in a normalized doubles projection in the evaluator.",
        '"""',
    ]
    for name, definitions in schedules(closed_shell, expanded):
        lines.extend(("", name + " = ("))
        for label, shape, terms in definitions:
            lines.append(f"    ({label!r}, {shape!r}, (")
            lines.extend(f"        {item!r}," for item in terms)
            lines.append("    )),")
        lines.append(")")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    for form in ("spin_orbital", "closed_shell"):
        directory = ROOT / "manybody_lib" / "coupled_cluster" / form / "eom_ccsd"
        # Bootstrap even when no generated schedule can yet be imported.
        expanded = SimpleNamespace(**run_path(str(directory / "_terms.py")))
        source = render(form == "closed_shell", expanded)
        path = directory / "_factorized.py"
        if args.check:
            if not path.is_file() or path.read_text() != source:
                raise SystemExit(f"Stale factorization: {path}")
        else:
            path.write_text(source)
        print(f"Verified both sides of H and B for {form}")


if __name__ == "__main__":
    main()
