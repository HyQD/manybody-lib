"""Verify factored EOM-CCSD actions against the expanded contraction tables."""

from collections import defaultdict
from fractions import Fraction
from itertools import chain, product
from math import prod

_AMPLITUDES = {
    "Eref": "",
    "r0": "",
    "l0": "",
    "t1": "vo",
    "r1": "vo",
    "l1": "vo",
    "t2": "vvoo",
    "r2": "vvoo",
    "l2": "vvoo",
}


def _expand(terms, free, definitions):
    """Distribute products of sums, giving each substitution fresh dummy indices."""
    for numerator, denominator, equation, names in terms:
        inputs, output = equation.split("->")
        labels = dict(zip(output, free, strict=True))
        factors = []
        for name, axes in zip(names, inputs.split(","), strict=True):
            symbol, _, spaces = name.partition("_")
            if name in definitions:
                spaces = definitions[name][0]
            elif symbol not in {"b", "f", "u", "v"}:
                spaces = _AMPLITUDES[name]
            indices = tuple(
                labels.setdefault(axis, (space, object()))
                for axis, space in zip(axes, spaces, strict=True)
            )
            if "".join(space for space, _ in indices) != spaces:
                raise ValueError(
                    f"Inconsistent orbital spaces for {name} in {equation}"
                )
            if name in definitions:
                factors.append(_expand(definitions[name][1], indices, definitions))
            else:
                tensors = ((symbol, indices),)
                factors.append(((1, tensors),))
        for combination in product(*factors):
            weights, tensors = zip(*combination, strict=True)
            coefficient = Fraction(numerator, denominator) * prod(weights)
            yield coefficient, tuple(chain.from_iterable(tensors))


def _orbit(indices, closed_shell):
    """Only doubles and two-electron integrals have four slots after expansion."""
    yield 1, indices
    if len(indices) == 4:
        a, b, i, j = indices
        yield 1, (b, a, j, i)
        if not closed_shell:
            yield -1, (b, a, i, j)
            yield -1, (a, b, j, i)


def _canonical(factors, labels, closed_shell):
    """Find the least signed tensor product up to dummy names and factor order."""
    if not factors:
        return (), 1

    # A fixed factor order lets us number fresh dummies at first occurrence.
    # Resolve ties recursively: two t1 factors may look identical locally but
    # be distinguished by their connections to the rest of the contraction.
    first = min(name for name, _ in factors)
    choices = defaultdict(list)
    for k, (name, indices) in enumerate(factors):
        if name != first:
            continue
        for phase, slots in _orbit(indices, closed_shell):
            renamed = labels.copy()
            key = tuple((s, renamed.setdefault(i, len(renamed))) for s, i in slots)
            choices[key].append((k, phase, renamed))

    head = min(choices)
    tails = defaultdict(set)
    for k, phase, renamed in choices[head]:
        rest = factors[:k] + factors[k + 1 :]
        tail, sign = _canonical(rest, renamed, closed_shell)
        tails[tail].add(phase * sign)
    tail = min(tails)
    # An odd symmetry fixing the same product makes the contraction vanish.
    signs = tails[tail]
    return ((first, head),) + tail, signs.pop() if len(signs) == 1 else 0


def _coefficients(terms, spaces, definitions, closed_shell):
    free = tuple(zip(spaces, range(len(spaces))))
    labels = {i: i for _, i in free}
    coefficients = defaultdict(Fraction)
    for coefficient, factors in _expand(terms, free, definitions):
        key, phase = _canonical(factors, labels, closed_shell)
        coefficients[key] += phase * coefficient
    return {key: value for key, value in coefficients.items() if value}


def check(definitions, expected, *, closed_shell):
    """Require exact equality of the final three definitions and reference blocks."""
    lookup = {name: (spaces, terms) for name, spaces, terms in definitions}
    if len(lookup) != len(definitions):
        raise ValueError("Duplicate EOM-CCSD definition")
    for (name, spaces, terms), reference, shape in zip(
        definitions[-3:], expected, ("", "vo", "vvoo"), strict=True
    ):
        if spaces != shape:
            raise ValueError(f"Expected {shape!r} for {name}, got {spaces!r}")
        actual = _coefficients(terms, spaces, lookup, closed_shell)
        target = _coefficients(reference, spaces, {}, closed_shell)
        if actual != target:
            keys = actual.keys() | target.keys()
            key = min(k for k in keys if actual.get(k) != target.get(k))
            raise AssertionError(
                f"{name}: got {actual.get(key, 0)}, expected {target.get(key, 0)} "
                f"for {key}"
            )
