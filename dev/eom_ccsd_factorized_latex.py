"""Typeset the fixed blocks and both actions from the verified EOM schedules."""

from importlib import import_module

from dev.generate_eom_ccsd_factorization import SPIN_BLOCKS, hjo, spaces


def _symbol(name, slots, side):
    if name in ("l0", "r0"):
        return name[0] + "_0"
    if name in ("l1", "l2", "r1", "r2", "t1", "t2", "O1", "O2"):
        k = int(name[1])
        upper, lower = slots[:k], slots[k:]
        if name[0] == "l":
            upper, lower = lower, upper
        base = r"\Omega" if name[0] == "O" else name[0]
        return rf"{base}^{{{upper}}}_{{{lower}}}"
    if name == "E":
        return r"\mathcal E"
    if name == "s0":
        return rf"\sigma^{{{side}}}_0"
    base = name.split("_")[0]
    if base in ("X", "Y", "G", "s1", "s2"):
        base = {"s1": r"\sigma", "s2": "Z"}.get(base, base) + "^" + side
    elif base.startswith("D"):
        base = r"\tilde v"
    elif base == "L":
        base = r"\tilde L"
    return rf"{base}_{{{slots}}}"


def _equation(lhs, terms, *, width=3):
    rows = []
    for i, (n, d, factors) in enumerate(terms):
        sign = "-" if n < 0 else ("+" if i else "")
        scale = str(abs(n)) if abs(n) != 1 else ""
        if d != 1:
            scale = rf"\tfrac{{{abs(n)}}}{{{d}}}"
        prefix = r"\notag\\ &\quad " if i and i % width == 0 else ""
        rows.append(prefix + sign + scale + r"\,".join(factors))
    return lhs + " &= " + " ".join(rows)


def _blocks(closed_shell):
    integral = "u" if closed_shell else "v"
    symbols = {"f": r"\tilde f", "u": r"\tilde " + integral, "L": r"\tilde L"}

    def factor(token):
        key, slots = token.split(":")
        if key == "t":
            return _symbol("t2", slots, "")
        return rf"{symbols.get(key, key)}_{{{slots}}}"

    for key, slots, formula in hjo.blocks if closed_shell else SPIN_BLOCKS:
        if key in ("F", "W"):
            yield _equation(
                rf"{key}_{{{slots}}}",
                (
                    (c.numerator, c.denominator, map(factor, s.split()))
                    for c, s in formula
                ),
            )


def _action(graph, side):
    free = {
        "s0": "",
        "s1": "ai",
        "s2": "abij",
        "G_oo": "mi",
        "G_vv": "ae",
        "X": "emij",
        "Y": "mnij",
    }
    for name, _, terms in graph:
        output = free[name]
        rendered = []
        for n, d, eq, operands in terms:
            axes, result = eq.split("->")
            rename = dict(zip(result, output, strict=True))
            pool = {
                k: iter(c for c in letters if c not in output)
                for k, letters in (("v", "efabcd"), ("o", "mnklij"))
            }
            for c in axes.replace(",", ""):
                if c not in rename:
                    rename[c] = next(pool[spaces(c)])
            factors = [
                _symbol(op, "".join(rename[c] for c in slots), side)
                for op, slots in zip(operands, axes.split(","), strict=True)
            ]
            rendered.append((n, d, factors))
        yield _equation(_symbol(name, output, side), rendered, width=4)


def _align(equations):
    return "\\begin{align}\n" + " \\\\\n".join(equations) + "\n\\end{align}"


def sections():
    for form, tag in (("spin_orbital", "spin"), ("closed_shell", "hjo")):
        tables = import_module(
            f"manybody_lib.coupled_cluster.{form}.eom_ccsd._factorized"
        )
        yield tag + "-blocks", _align(_blocks(form == "closed_shell"))
        yield tag + "-right", _align(_action(tables.H_R, "R"))
        yield tag + "-left", _align(_action(tables.H_L, "L"))
