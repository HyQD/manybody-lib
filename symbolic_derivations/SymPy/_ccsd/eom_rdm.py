"""Spin-orbital EOM-CCSD densities by Wick projection and integral extraction."""

from collections import defaultdict

from sympy import Add, Integer, KroneckerDelta, Mul, Rational, expand
from sympy.physics.secondquant import AntiSymmetricTensor

from .algebra import _expression_products, canonicalize, canonicalize_products, tensor
from .eom import _left_pairing
from .lambda_derivation import _rename_descriptors
from .projection import _Vertex, _contract_products, _excitation_vertex, _orbital
from .rdm import (
    ONE_BODY_BLOCKS,
    TWO_BODY_BLOCKS,
    _full_two_body,
    _normal_density,
    _occupied_delta,
    derive_rdms,
)


def canonicalize_density(expression):
    """Keep external reference deltas outside the dummy-index canonicalizer."""
    groups = defaultdict(list)
    for term in Add.make_args(expand(expression)):
        deltas, other = [], []
        for factor in Mul.make_args(term):
            (deltas if isinstance(factor, KroneckerDelta) else other).append(factor)
        groups[Mul(*deltas)].append(Mul(*other))
    return expand(
        Add(*(delta * canonicalize(Add(*terms)) for delta, terms in groups.items()))
    )


def _components(name, *, bra=False):
    return tuple(
        _excitation_vertex(rank, name, bra=bra, amplitude=name if rank else name + "0")
        for rank in range(3)
    )


def derive_eom_rdms():
    """Project full and reference-normal-ordered densities between independent L,R.

    The constant term of a bare density operator contributes its expectation
    in the reference times <0|LR|0>. This is well defined at zero overlap.
    """
    left, right = _components("l", bra=True), _components("r")
    identity = _Vertex((), (), Integer(1))
    overlap = canonicalize_products(
        term
        for bra, ket in zip(left, right, strict=True)
        for term in _contract_products(identity, bra, ket)
    )
    normal_one = {
        key: _normal_density(indices, left, right)
        for key, indices in ONE_BODY_BLOCKS.items()
    }
    normal_two = {
        key: _normal_density(indices, left, right)
        for key, indices in TWO_BODY_BLOCKS.items()
    }
    one = {
        key: expand(normal_one[key] + overlap * _occupied_delta(*indices))
        for key, indices in ONE_BODY_BLOCKS.items()
    }
    two = {
        key: _full_two_body(normal_two[key], normal_one, indices, overlap=overlap)
        for key, indices in TWO_BODY_BLOCKS.items()
    }
    return {"one": one, "two": two, "normal_one": normal_one, "normal_two": normal_two}


def _bare_integrals(name, upper, lower):
    """Yield (weight, bare slots) after substituting Eref and f in terms of h,v."""
    if name == "Eref":
        k, l = _orbital("k", False), _orbital("l", False)
        yield 1, (k, k)
        yield Rational(1, 2), (k, l, k, l)
    elif name == "f":
        k = _orbital("k", False)
        p, q = upper[0], lower[0]
        yield 1, (p, q)
        yield 1, (p, k, q, k)
    elif name == "v":
        yield 1, (*upper, *lower)
    else:
        raise ValueError(f"Unexpected Hamiltonian factor {name}")


def _orientations(slots):
    """Differentiate an integral with respect to an independent h or v entry."""
    if len(slots) == 2:
        yield 1, slots
        return
    p, q, r, s = slots
    # Four signed terms cancel 1/4 in the energy contraction with Gamma.
    yield 1, (p, q, r, s)
    yield -1, (q, p, r, s)
    yield -1, (p, q, s, r)
    yield 1, (q, p, s, r)


def _slot_spaces(indices):
    return tuple(bool(index.assumptions0.get("above_fermi")) for index in indices)


def rdms_from_actions(actions):
    """Extract bare h and antisymmetrized v coefficients of <L,sigma_H^R>."""
    blocks = {"one": ONE_BODY_BLOCKS, "two": TWO_BODY_BLOCKS}
    patterns = {
        _slot_spaces(indices): (kind, key, indices)
        for kind, family in blocks.items()
        for key, indices in family.items()
    }
    grouped = defaultdict(lambda: defaultdict(list))
    element = tensor("l0", (), ()) * actions["r0"] + sum(
        _left_pairing(actions[f"r{rank}"], rank) for rank in (1, 2)
    )
    for coefficient, factors in _expression_products(element):
        # Each monomial is linear in exactly one Hamiltonian coefficient.
        (integral,) = (factor for factor in factors if factor[0] in ("Eref", "f", "v"))
        other = [factor for factor in factors if factor != integral]
        for weight, slots in _bare_integrals(*integral):
            for sign, ordered in _orientations(slots):
                block = patterns.get(_slot_spaces(ordered))
                if block is None:
                    continue
                kind, key, external = block
                bindings = {}
                delta = Integer(1)
                for index, target in zip(ordered, external, strict=True):
                    # Repeated integral slots from occupied traces bind a single
                    # summed index to two external labels, leaving a free delta.
                    if index in bindings:
                        delta *= KroneckerDelta(bindings[index], target)
                    else:
                        bindings[index] = target
                grouped[kind, key][delta].append(
                    (coefficient * weight * sign, _rename_descriptors(other, bindings))
                )
    result = {"one": {}, "two": {}}
    for kind, key, _ in patterns.values():
        polynomial = sum(
            delta * canonicalize_products(terms)
            for delta, terms in grouped[kind, key].items()
        )
        result[kind][key] = expand(polynomial)
    return result


def verify_ground_state(rdms):
    """Check L=1+Lambda, R=1 against every ground-state CCSD density block."""
    for kind, family in derive_rdms().items():
        for key, expected in family.items():
            expr = rdms[kind][key]
            values = {
                factor: Integer(0) if str(factor.symbol) == "r" else Integer(1)
                for factor in expr.atoms(AntiSymmetricTensor)
                if str(factor.symbol) in ("r", "r0", "l0")
            }
            if expr.xreplace(values) != expected:
                raise AssertionError(
                    f"CCSD ground-state limit failed for {kind}[{key}]"
                )
