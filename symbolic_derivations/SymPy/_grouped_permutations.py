"""Shared signed external-index operators for spin-orbital CI and CC."""

from collections import defaultdict
from functools import cached_property
from itertools import combinations, permutations, product

from sympy import Add, Expr, Mul, Symbol, Tuple, expand


def permutation_parity(permuted, original):
    """Return the parity of ``permuted`` relative to ``original``."""

    order = [original.index(index) for index in permuted]
    inversions = sum(
        order[left] > order[right]
        for left in range(len(order))
        for right in range(left + 1, len(order))
    )
    return -1 if inversions % 2 else 1


class GroupedPermutationOperator(Expr):
    """Signed external-index permutations with slash-separated groups.

    Each side supports the triple-index patterns needed here:

    * one group: identity;
    * one singleton and one pair: three coset representatives;
    * three singleton groups: the complete six-term antisymmetrizer.

    Occupied and virtual actions are combined by a Cartesian product.
    """

    is_commutative = True

    def __new__(cls, occupied_groups=(), virtual_groups=()):
        occupied = Tuple(*(Tuple(*tuple(group)) for group in occupied_groups))
        virtual = Tuple(*(Tuple(*tuple(group)) for group in virtual_groups))
        return Expr.__new__(cls, occupied, virtual)

    @property
    def occupied_groups(self):
        return tuple(tuple(group) for group in self.args[0])

    @property
    def virtual_groups(self):
        return tuple(tuple(group) for group in self.args[1])

    @staticmethod
    def _side_actions(groups):
        if not groups:
            return ((1, {}),)

        labels = tuple(index for group in groups for index in group)
        if len(groups) == 1:
            return ((1, {}),)

        if all(len(group) == 1 for group in groups):
            actions = []
            for permuted in permutations(labels):
                mapping = dict(zip(labels, permuted))
                sign = permutation_parity(permuted, labels)
                actions.append((sign, mapping))
            return tuple(actions)

        singletons = [group for group in groups if len(group) == 1]
        pairs = [group for group in groups if len(group) == 2]
        if len(labels) == 3 and len(singletons) == 1 and len(pairs) == 1:
            singled = singletons[0][0]
            actions = [(1, {})]
            for equivalent in pairs[0]:
                actions.append((-1, {singled: equivalent, equivalent: singled}))
            return tuple(actions)

        raise NotImplementedError(
            "Only identity, singleton/pair, and full triple groups " "are implemented"
        )

    @cached_property
    def actions(self):
        occupied_actions = self._side_actions(self.occupied_groups)
        virtual_actions = self._side_actions(self.virtual_groups)

        combined = []
        for occupied_sign, occupied_map in occupied_actions:
            for virtual_sign, virtual_map in virtual_actions:
                mapping = dict(occupied_map)
                mapping.update(virtual_map)
                combined.append((occupied_sign * virtual_sign, mapping))
        return tuple(combined)

    def apply(self, expr):
        """Return the explicit signed permutation expansion of ``expr``."""

        return expand(
            Add(*(sign * expr.xreplace(mapping) for sign, mapping in self.actions))
        )


def _groupings(labels):
    if len(labels) == 2:
        return (), tuple((label,) for label in labels)

    swaps = tuple(tuple((label,) for label in pair) for pair in combinations(labels, 2))
    # Prefer k/ij and c/ab when equivalent representatives are available.
    splits = tuple(
        ((singled,), tuple(label for label in labels if label != singled))
        for singled in reversed(labels)
    )
    return (), *swaps, *splits, tuple((label,) for label in labels)


def _operators(rank):
    occupied = tuple(Symbol(label, below_fermi=True) for label in "ijk"[:rank])
    virtual = tuple(Symbol(label, above_fermi=True) for label in "abc"[:rank])
    return sorted(
        (
            GroupedPermutationOperator(o, v)
            for o, v in product(_groupings(occupied), _groupings(virtual))
            if o or v
        ),
        key=lambda operator: len(operator.actions),
    )


def _coefficients(expression):
    terms = (term.as_coeff_Mul() for term in Add.make_args(expression))
    return {monomial: coeff for coeff, monomial in terms if coeff}


def _mapping_key(mapping):
    return frozenset(
        (label, image) for label, image in mapping.items() if label != image
    )


def _orbit(actions, images):
    coefficients = defaultdict(int)
    for sign, mapping in actions:
        coeff, monomial = images[_mapping_key(mapping)]
        coefficients[monomial] += sign * coeff
    return {monomial: coeff for monomial, coeff in coefficients.items() if coeff}


def _scale(target, orbit):
    if orbit.keys() != target.keys():
        return None

    anchor = next(iter(target))
    scale = target[anchor] / orbit[anchor]
    if all(target[monomial] == scale * coeff for monomial, coeff in orbit.items()):
        return scale
    return None


def expand_permutations(expression, *, canonicalize):
    """Expand the grouped operators and canonicalize Einstein summations."""
    terms = []
    for term in Add.make_args(expand(expression)):
        operators, factors = [], []
        for factor in Mul.make_args(term):
            if isinstance(factor, GroupedPermutationOperator):
                operators.append(factor)
            else:
                factors.append(factor)
        operand = Mul(*factors)
        for operator in operators:
            operand = operator.apply(operand)
        terms.append(operand)
    return canonicalize(Add(*terms))


def compact_residual(expression, rank, *, canonicalize):
    """Represent complete signed external-index orbits by compact operators.

    The residual must use a,b,c and i,j,k as the free labels. The provided
    canonicalizer identifies products equivalent by dummy-index renaming and
    tensor antisymmetry. Monomials in incomplete orbits are kept explicit.
    """
    if rank not in (0, 1, 2, 3):
        raise ValueError("Compaction supports ranks zero through three")
    if rank < 2:
        return canonicalize(expression)
    return _compact(expression, _operators(rank), canonicalize=canonicalize)


def compact_pairs(expression, first_pair, second_pair, *, canonicalize):
    """Group independent pair swaps of an RDM block."""
    choices = (((), tuple((index,) for index in pair)) if pair else ((),)
               for pair in (first_pair, second_pair))
    operators = [
        GroupedPermutationOperator(first, second)
        for first, second in product(*choices)
        if first or second
    ]
    if not operators:
        return canonicalize(expression)
    operators.sort(key=lambda operator: len(operator.actions))
    return _compact(expression, operators, canonicalize=canonicalize)


def _compact(expression, operators, *, canonicalize):
    expanded = canonicalize(expression)
    full = operators[-1]
    coefficients = _coefficients(expanded)
    remaining = coefficients.copy()
    canonical_monomials = {term: (1, term) for term in coefficients}
    compact = []
    for base in expanded.as_ordered_terms():
        _, monomial = base.as_coeff_Mul()
        if monomial not in remaining:
            continue

        # Every shorter operator is drawn from these same signed permutations.
        images = {}
        for _, mapping in full.actions:
            permuted = monomial.xreplace(mapping)
            sign, product_term = permuted.as_coeff_Mul()
            if product_term not in canonical_monomials:
                canonical = canonicalize(product_term)
                canonical_monomials[product_term] = canonical.as_coeff_Mul()
            tensor_sign, canonical_term = canonical_monomials[product_term]
            images[_mapping_key(mapping)] = (sign * tensor_sign, canonical_term)

        orbit = _orbit(full.actions, images)
        target = {key: coefficients[key] for key in orbit if key in coefficients}
        if monomial not in target or len(target) < 2 or _scale(target, orbit) is None:
            compact.append(base)
            del remaining[monomial]
            continue

        # Each exact option spans the orbit. Prefer the fewest explicit
        # permutations so that intrinsic tensor antisymmetry is left implicit.
        for operator in operators:
            if len(operator.actions) < len(target):
                continue
            scale = _scale(target, _orbit(operator.actions, images))
            if scale is not None:
                compact.append(scale * operator * monomial)
                for key in target:
                    del remaining[key]
                break

    result = Add(*compact)
    if expand_permutations(result, canonicalize=canonicalize) != expanded:
        raise AssertionError("External permutation round trip failed")
    return result


class GroupedPermutationLatexMixin:
    """Print leading grouped operators using the existing CI notation."""

    def _print_GroupedPermutationOperator(self, operator):
        def side(groups):
            separator = "/" if any(len(group) > 1 for group in groups) else ""
            return separator.join(
                "".join(self._print(index) for index in group) for group in groups
            )

        occupied = side(operator.occupied_groups)
        virtual = side(operator.virtual_groups)
        label = r"\mid ".join(part for part in (occupied, virtual) if part)
        return rf"\widehat{{P}}\left({label}\right)"

    def _print_Mul(self, expression):
        operators, factors = [], []
        for factor in expression.args:
            if isinstance(factor, GroupedPermutationOperator):
                operators.append(factor)
            else:
                factors.append(factor)
        if not operators:
            return super()._print_Mul(expression)

        operand = self._print(Mul(*factors))
        sign = ""
        if operand.startswith("-"):
            sign, operand = "-", operand[1:].lstrip()
        notation = " ".join(self._print(operator) for operator in operators)
        return f"{sign}{notation} {operand}"
