"""Projected connected Wick derivation for spin-orbital coupled cluster.

The reference determinant is the particle-hole vacuum. For the
reference-normal-ordered Hamiltonian H_N, the normal-ordered expansion of
e^{-T} H_N e^T retains the terms in H_N exp(T) where every T vertex
contracts with H_N. All T fields are particle-hole creators, so there
are no T-T contractions. The uncontracted T vertices commute to the
left as even pure creators and cancel against exp(-T).

The projections of this connected expansion use full Wick pairings of
L H_N T_1^m T_2^n T_3^p R, with the cluster ranks selected by the model.
Here L denotes the bra projection or a Lambda component and R the ket
projection.
The Wick sign is the parity of moving the first paired fields together
at every recursion. Using particle-hole sectors rules out incompatible
pairings before introducing any SymPy tensors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import factorial

from sympy import Add, Dummy, Integer, Mul, Rational, Symbol

from .algebra import canonicalize, canonicalize_products, tensor


@dataclass(frozen=True)
class _Field:
    index: Symbol
    creates: bool
    vertex: str

    @cached_property
    def virtual(self):
        return bool(self.index.assumptions0.get("above_fermi"))


@dataclass(frozen=True)
class _Vertex:
    fields: tuple[_Field, ...]
    factors: tuple[tuple[str, tuple[Symbol, ...], tuple[Symbol, ...]], ...]
    weight: Rational


def _orbital(label, virtual, *, free=False):
    options = {"above_fermi": True} if virtual else {"below_fermi": True}
    return (Symbol if free else Dummy)(label, **options)


def _field(index, creates_electron, vertex):
    virtual = bool(index.assumptions0.get("above_fermi"))
    return _Field(index, creates_electron == virtual, vertex)


def _normal_order(fields):
    inversions = sum(
        not first.creates and second.creates
        for position, first in enumerate(fields)
        for second in fields[position + 1 :]
    )
    ordered = sorted(fields, key=lambda field: not field.creates)
    return tuple(ordered), (-1) ** inversions


def _hamiltonian_blocks(*, one_body="f", two_body="v"):
    """Normal-ordered vertices, optionally restricted to a one-body operator."""
    blocks = []
    for rank, name in enumerate((one_body, two_body), start=1):
        if name is None:
            continue
        for sectors in product((False, True), repeat=2 * rank):
            indices = tuple(
                _orbital(label, virtual) for label, virtual in zip("pqrs", sectors)
            )
            upper, lower = indices[:rank], indices[rank:]
            original = tuple(_field(p, True, "H") for p in upper) + tuple(
                _field(q, False, "H") for q in reversed(lower)
            )
            fields, sign = _normal_order(original)
            blocks.append(
                _Vertex(
                    fields,
                    ((name, upper, lower),),
                    Rational(sign, factorial(rank) ** 2),
                )
            )
    return blocks


def _excitation_vertex(rank, label, *, bra=False, amplitude=None, free=False):
    virtual = tuple(_orbital("abc"[j], True, free=free) for j in range(rank))
    occupied = tuple(_orbital("ijk"[j], False, free=free) for j in range(rank))
    upper, lower = (occupied, virtual) if bra else (virtual, occupied)
    fields = tuple(_field(p, True, label) for p in upper) + tuple(
        _field(q, False, label) for q in reversed(lower)
    )
    if amplitude is None:
        return _Vertex(fields, (), Integer(1))
    return _Vertex(
        fields, ((amplitude, upper, lower),), Rational(1, factorial(rank) ** 2)
    )


def _direct_pairings(fields, unlinked):
    """Yield allowed fully contracted pairings as (sign, index pairs)."""
    if not fields:
        if not unlinked:
            yield 1, ()
        return
    if fields[0].creates:
        return
    if unlinked and sum(
        not field.creates and field.vertex == "H" for field in fields
    ) < len(unlinked):
        return
    first = fields[0]
    for position, partner in enumerate(fields[1:], 1):
        if not partner.creates or first.virtual != partner.virtual:
            continue
        if first.vertex == "P_L" and partner.vertex == "P_R":
            # External projection fields must each touch the Hbar word.
            # This isolates exactly its desired normal-ordered block.
            continue
        remaining = fields[1:position] + fields[position + 1 :]
        pending = unlinked - {partner.vertex} if first.vertex == "H" else unlinked
        sign = -1 if position % 2 == 0 else 1
        for tail_sign, pairs in _direct_pairings(remaining, pending):
            yield sign * tail_sign, ((first.index, partner.index),) + pairs


def _contract_products(block, left, right, *, minimum_triples=0, maximum_triples=0):
    """Yield the weighted tensor product descriptors of linked pairings."""
    left_fields = left.fields if left else ()
    right_fields = right.fields if right else ()
    skeleton = left_fields + block.fields + right_fields
    imbalance = Counter()
    for field in skeleton:
        imbalance[field.virtual] += -1 if field.creates else 1
    # Each T excitation contributes an equal number of particle and hole
    # creation operators. The counts therefore fix the total T rank.
    rank_t = imbalance[True]
    if rank_t != imbalance[False] or rank_t < 0:
        return
    h_annihilators = sum(not field.creates for field in block.fields)
    for n3 in range(minimum_triples, min(maximum_triples, rank_t // 3) + 1):
        remaining_rank = rank_t - 3 * n3
        for n2 in range(remaining_rank // 2 + 1):
            n1 = remaining_rank - 2 * n2
            if n1 + n2 + n3 > h_annihilators:
                continue
            names = tuple(f"T{j}" for j in range(n1 + n2 + n3))
            t_vertices = tuple(
                _excitation_vertex(rank, label, amplitude="t")
                for rank, label in zip((1,) * n1 + (2,) * n2 + (3,) * n3, names)
            )
            vertices = (
                ((left,) if left else ())
                + (block,)
                + t_vertices
                + ((right,) if right else ())
            )
            fields = tuple(field for vertex in vertices for field in vertex.fields)
            factors = tuple(factor for vertex in vertices for factor in vertex.factors)
            weight = Rational(1, factorial(n1) * factorial(n2) * factorial(n3))
            for vertex in vertices:
                weight *= vertex.weight
            for sign, pairs in _direct_pairings(fields, frozenset(names)):
                substitutions = {}
                for first, second in pairs:
                    if not isinstance(second, Dummy):
                        substitutions[first] = second
                    else:
                        substitutions[second] = first
                descriptors = [
                    (
                        name,
                        tuple(substitutions.get(index, index) for index in upper),
                        tuple(substitutions.get(index, index) for index in lower),
                    )
                    for name, upper, lower in factors
                ]
                yield sign * weight, descriptors


def _project(blocks, left=None, right=None):
    terms = [
        coefficient * Mul(*(tensor(*descriptor) for descriptor in descriptors))
        for block in blocks
        for coefficient, descriptors in _contract_products(block, left, right)
    ]
    return Add(*terms)


def derive_residuals():
    """Return energy plus direct projected right and left CCSD residuals.

    Index convention: H_N uses f^p_q and v^{pq}_{rs} in
    {a_p^dag a_q} and {a_p^dag a_q^dag a_s a_r}; v is antisymmetrized.
    Right amplitudes t have virtual upper and occupied lower indices.
    Left amplitudes l have occupied upper and virtual lower indices.

    Left residuals are the stationary Lagrangian derivatives
    <0|(1 + Lambda) [bar H_N, tau_mu] |0>. Both operator orders
    are Wick-projected. The second term removes the reference energy
    times the left amplitude and, for singles, a contraction of Lambda_2
    with the right singles residual.
    """
    blocks = _hamiltonian_blocks()
    energy = canonicalize(_project(blocks))
    equations = {"energy": energy}
    left_components = tuple(
        _excitation_vertex(rank, "L", bra=True, amplitude="l") for rank in (1, 2)
    )
    for rank in (1, 2):
        bra = _excitation_vertex(rank, "P", bra=True, free=True)
        equations[f"t{rank}"] = canonicalize(_project(blocks, left=bra))
        ket = _excitation_vertex(rank, "P", free=True)
        forward = sum(
            _project(blocks, left=left, right=ket) for left in (None, *left_components)
        )
        reverse = sum(
            _project(
                blocks,
                left=_Vertex(left.fields + ket.fields, left.factors, left.weight),
            )
            for left in left_components
        )
        equations[f"l{rank}"] = canonicalize(forward - reverse)
    return equations


def derive_right_corrections():
    """Return the incremental singles/doubles and full triples CCSDT residuals.

    For a reference-normal-ordered k-body Hamiltonian block with d
    quasiparticle annihilators, a right rank-r projection can only have
    total cluster excitation rank r + d - k. Here k is at most two,
    so this total is at most r + 2. Every cluster also needs at least
    one direct Hamiltonian contraction. For r <= 3 these constraints
    allow at most one T3 vertex and at most four cluster vertices.
    """
    blocks = _hamiltonian_blocks()
    equations = {}
    for rank in (1, 2, 3):
        bra = _excitation_vertex(rank, "P", bra=True, free=True)
        # Lower ranks use only terms involving T3, since the remaining
        # contractions are already present in the CCSD residuals.
        equations[f"t{rank}"] = canonicalize_products(
            term
            for block in blocks
            for term in _contract_products(
                block,
                bra,
                None,
                minimum_triples=int(rank < 3),
                maximum_triples=1,
            )
        )
    return equations


_HBAR_BLOCKS = (
    "F_ae",
    "F_mi",
    "F_me",
    "W_mnij",
    "W_abef",
    "W_mbej",
    "W_mnie",
    "W_amef",
    "W_mbij",
    "W_abei",
)


def _hbar_projection(upper, lower):
    target = tuple(_field(index, True, "target") for index in upper) + tuple(
        _field(index, False, "target") for index in reversed(lower)
    )
    normal, sign = _normal_order(target)
    creators = tuple(field for field in normal if field.creates)
    annihilators = tuple(field for field in normal if not field.creates)
    left = _Vertex(
        tuple(_Field(field.index, False, "P_L") for field in reversed(creators)),
        (),
        Integer(1),
    )
    right = _Vertex(
        tuple(_Field(field.index, True, "P_R") for field in reversed(annihilators)),
        (),
        Integer(1),
    )
    return left, right, sign


def derive_hbar_blocks():
    """Return the untilded one- and two-body blocks of Table III(b).

    Project a desired normal-ordered electron word with the adjoints
    of its quasiparticle creation and annihilation groups. External
    bra-ket contractions are forbidden so the projection is a tensor
    coefficient, with lower-rank disconnected terms excluded. Reversing
    each group in its adjoint gives unit vacuum overlap for the target
    word, and the reference-normal-ordering sign recovers the original
    electron convention.
    """
    blocks = _hamiltonian_blocks()
    expressions = {}
    for key in _HBAR_BLOCKS:
        names = key.split("_")[1]
        indices = tuple(_orbital(name, name in "abef", free=True) for name in names)
        rank = len(indices) // 2
        left, right, sign = _hbar_projection(indices[:rank], indices[rank:])
        expressions[key] = canonicalize(sign * _project(blocks, left=left, right=right))
    return expressions
