"""Tensor algebra for the spin-orbital CCSD derivation."""

from collections import defaultdict
from itertools import permutations, product

from sympy import Add, Dummy, Mul, Symbol, expand
from sympy.physics.secondquant import AntiSymmetricTensor


def tensor(name, upper, lower):
    """Create a tensor antisymmetric within each index group."""
    return AntiSymmetricTensor(name, tuple(upper), tuple(lower))


# Free labels a, b, i, j are held fixed. Summation labels come from
# disjoint pools and are reused across terms to expose cancellations.
_SPACES = ("below_fermi", "above_fermi")
_OCCUPIED = "klmnop"
_VIRTUAL = "cdefgh"
_DUMMIES = tuple(
    tuple(Dummy(name, **{space: True}) for name in names)
    for space, names in zip(_SPACES, (_OCCUPIED, _VIRTUAL))
)


def _space(index):
    return int(bool(index.assumptions0.get("above_fermi")))


def _ordered(indices):
    sign = (-1) ** sum(
        first > second
        for position, first in enumerate(indices)
        for second in indices[position + 1 :]
    )
    return tuple(sorted(indices)), sign


def _canonical_product(tensor_indices):
    """Return a contraction key and the sign of its antisymmetric groups."""
    indices = {
        index for _, upper, lower in tensor_indices for index in (*upper, *lower)
    }
    free = {
        index: (0, _space(index), index.name)
        for index in indices
        if not isinstance(index, Dummy)
    }
    summed = tuple(
        tuple(
            index
            for index in indices
            if isinstance(index, Dummy) and index.assumptions0.get(space)
        )
        for space in _SPACES
    )
    if len(free) + sum(map(len, summed)) != len(indices):
        raise ValueError("Cannot canonicalize sums over unrestricted indices")
    best = None
    best_sign = 0
    for orbitals in product(*(permutations(group) for group in summed)):
        labels = free | {
            index: (1, space, serial)
            for space, group in enumerate(orbitals)
            for serial, index in enumerate(group)
        }
        sign = 1
        key = []
        for name, upper, lower in tensor_indices:
            upper_key, upper_sign = _ordered(tuple(labels[index] for index in upper))
            lower_key, lower_sign = _ordered(tuple(labels[index] for index in lower))
            sign *= upper_sign * lower_sign
            key.append((name, upper_key, lower_key))
        key = tuple(sorted(key))
        if best is None or key < best:
            best, best_sign = key, sign
        elif key == best and sign != best_sign:
            # A sign-reversing relabeling of the same sum makes it zero.
            best_sign = 0
    return best, best_sign


def _index(label):
    summed, space, name = label
    if summed:
        return _DUMMIES[space][name]
    return Symbol(name, **{_SPACES[space]: True})


def canonicalize_products(products):
    """Canonicalize (coefficient, tensor descriptors) before building SymPy terms.

    A descriptor is a tensor name and its two ordered index groups. This
    permits Wick diagrams to combine by dummy renaming and antisymmetry
    with no intermediate symbolic expansion.
    """
    coefficients = defaultdict(int)
    for coefficient, descriptors in products:
        key, sign = _canonical_product(descriptors)
        coefficients[key] += sign * coefficient

    return Add(
        *(
            coefficient
            * Mul(
                *(
                    tensor(name, map(_index, upper), map(_index, lower))
                    for name, upper, lower in key
                )
            )
            for key, coefficient in coefficients.items()
            if coefficient
        )
    )


def _expression_products(expression):
    for term in Add.make_args(expand(expression)):
        coefficient, factors = term.as_coeff_mul()
        descriptors = []
        for factor in factors:
            base, power = factor.as_base_exp()
            if not isinstance(base, AntiSymmetricTensor) or not power.is_Integer:
                raise ValueError(f"Expected a tensor product, got {term}")
            descriptors.extend(
                [(str(base.symbol), base.upper, base.lower)] * int(power)
            )
        yield coefficient, descriptors


def canonicalize(expression):
    """Collect equivalent terms under dummy renaming and pair antisymmetry."""
    return canonicalize_products(_expression_products(expression))
