"""Factor weighted amplitude permutations before binary Lambda contractions."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from string import ascii_letters


def _canonical_product(term):
    _, _, subscripts, names = term
    if len(names) != 2 or names[0] != "l3" or names[1] not in {"t2", "t3"}:
        return None
    inputs, output = subscripts.split("->")
    left, right = inputs.split(",")
    summed = set(left) & set(right)
    if (
        len(set(left)) != len(left)
        or len(set(right)) != len(right)
        or summed != (set(left) | set(right)) - set(output)
    ):
        return None

    spaces = dict(zip(left, "vvvooo", strict=True))
    spaces.update(zip(right, "vvoo" if names[1] == "t2" else "vvvooo", strict=True))

    def free_labels(operand):
        return sorted(
            set(output) & set(operand), key=lambda c: (spaces[c], output.index(c))
        )

    left_free = free_labels(left)
    right_free = free_labels(right)
    # Dummy labels may be renamed together. Keep their ordering anchored to
    # the right input so differing placements in Lambda become axis views.
    dummy = sorted(summed, key=lambda c: (spaces[c], right.index(c)))
    ordered = left_free + right_free
    rename = dict(zip(ordered + dummy, ascii_letters))

    def labels(indices):
        return "".join(rename[index] for index in indices)

    key = (
        names,
        f"{labels(left_free + dummy)},{labels(dummy + right_free)}->{labels(ordered)}",
        "".join(spaces[index] for index in ordered + dummy),
    )
    product = tuple(left.index(c) for c in left_free + dummy), tuple(
        right.index(c) for c in dummy + right_free
    )
    return key, product, tuple(ordered.index(c) for c in output)


def _normalized(values):
    first = next(iter(values.values()))
    return first, tuple(
        sorted((axes, weight / first) for axes, weight in values.items())
    )


def _factor_axis(matrix, transpose):
    # Group rows (or columns) proportional to the same vector.
    rows = defaultdict(dict)
    for (i, j), weight in matrix.items():
        first, second = (j, i) if transpose else (i, j)
        rows[first][second] = weight
    groups = defaultdict(dict)
    for axes, values in sorted(rows.items()):
        scale, factor = _normalized(values)
        groups[factor][axes] = scale
    products = []
    for factor, values in groups.items():
        scale, companion = _normalized(values)
        product = (factor, companion) if transpose else (companion, factor)
        products.append((product, scale))
    return tuple(products)


def _add_outer_product(matrix, product, scale):
    left, right = product
    for a, weight_a in left:
        for b, weight_b in right:
            key = a, b
            updated = matrix.get(key, 0) + scale * weight_a * weight_b
            if updated:
                matrix[key] = updated
            else:
                matrix.pop(key, None)


def _decompositions(matrix, uniform):
    yield _factor_axis(matrix, False)
    yield _factor_axis(matrix, True)
    # An exchange correction often modifies just a few entries of a
    # uniform sum. Pull this common sum out before grouping by either axis.
    counts = Counter(matrix.values())
    for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
        :2
    ]:
        if count < 2:
            break
        correction = matrix.copy()
        _add_outer_product(correction, uniform, -value)
        for transpose in (False, True):
            yield ((uniform, value), *_factor_axis(correction, transpose))


def _group_products(matrices):
    all_products = {pair for matrix in matrices.values() for pair in matrix}
    if not all_products:
        return {}
    left, right = zip(*sorted(all_products), strict=True)
    uniform = tuple((p, 1) for p in sorted(set(left))), tuple(
        (p, 1) for p in sorted(set(right))
    )
    options = {}
    for destination, matrix in matrices.items():
        direct = tuple(_decompositions(matrix, uniform))
        relatives = {}
        for other, basis in matrices.items():
            if destination == other:
                continue
            ratios = Counter(
                matrix[c] / basis[c] for c in sorted(matrix.keys() & basis.keys())
            )
            scales = {
                Fraction(1),
                *(
                    ratio
                    for ratio, _ in sorted(
                        ratios.items(), key=lambda item: (-item[1], item[0])
                    )[:2]
                ),
            }
            deltas = []
            for scale in sorted(scales):
                delta = {
                    c: value
                    for c in sorted(matrix.keys() | basis.keys())
                    if (value := matrix.get(c, 0) - scale * basis.get(c, 0))
                }
                deltas.extend((scale, d) for d in _decompositions(delta, uniform))
            relatives[other] = deltas
        options[destination] = direct, relatives

    # Greedily reuse already factored output polynomials as well as products.
    # The relation is folded into product destinations before evaluation.
    factored = {}
    used = set()
    while len(factored) < len(options):
        best = None
        for destination, (direct, relatives) in options.items():
            if destination in factored:
                continue
            choices = [(None, 0, d) for d in direct]
            for other in factored:
                choices.extend((other, s, d) for s, d in relatives[other])
            for other, scale, decomposition in choices:
                score = len({p for p, _ in decomposition} - used), len(decomposition)
                if best is None or score < best[0]:
                    best = score, destination, other, scale, decomposition
        _, destination, other, scale, decomposition = best
        planned = defaultdict(Fraction)
        if other is not None:
            for product, weight in factored[other].items():
                planned[product] += scale * weight
        for product, weight in decomposition:
            planned[product] += weight
        factored[destination] = {p: weight for p, weight in planned.items() if weight}
        used.update(factored[destination])

    products = defaultdict(list)
    for destination, decomposition in factored.items():
        expanded = {}
        for product, weight in decomposition.items():
            _add_outer_product(expanded, product, weight)
            products[product].append((*destination, weight))
        if expanded != matrices[destination]:
            raise AssertionError("factored amplitude products changed the schedule")
    return products


@cache
def factor_schedule(definitions, share_products):
    """Lower selected amplitude-only contractions to shared products of sums."""
    matrices = defaultdict(lambda: defaultdict(lambda: defaultdict(Fraction)))
    originals = defaultdict(set)
    term_groups = {}
    for name, spaces, terms in definitions:
        for term in terms:
            canonical = _canonical_product(term)
            if canonical is None:
                continue
            key, product, transpose = canonical
            numerator, denominator, _, _ = term
            matrices[key][name, spaces, transpose][product] += Fraction(
                numerator, denominator
            )
            originals[key].add((name, term))
            term_groups[(name, term)] = key

    # Compare to the existing schedule of exact shared products. Keep the
    # latter for families where extra permutation work saves too few GEMMs.
    baseline = {key: len(terms) for key, terms in originals.items()}
    blocked = set()
    shared, _ = share_products(definitions)
    for _, targets in shared:
        groups = {term_groups.get((name, term)) for name, _, term, _ in targets}
        if len(groups) == 1 and None not in groups:
            baseline[groups.pop()] -= len(targets) - 1
        else:
            blocked.update(groups)

    plans = []
    used = set()
    for key, group in matrices.items():
        if key in blocked or baseline[key] < 3:
            continue
        terms = {dst: {p: w for p, w in m.items() if w} for dst, m in group.items()}
        products = _group_products(terms)
        if len(products) >= baseline[key]:
            continue
        numerical = tuple(
            (
                tuple((axes, float(weight)) for axes, weight in left),
                tuple((axes, float(weight)) for axes, weight in right),
                tuple((*target, float(weight)) for *target, weight in targets),
            )
            for (left, right), targets in products.items()
        )
        plans.append((key[0], key[1], numerical))
        used.update(originals[key])
    remaining = tuple(
        (name, spaces, tuple(term for term in terms if (name, term) not in used))
        for name, spaces, terms in definitions
    )
    return tuple(plans), remaining
