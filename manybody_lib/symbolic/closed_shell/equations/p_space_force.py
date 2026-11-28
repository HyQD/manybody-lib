"""Closed-shell projected P-space imaginary-time orbital driving forces.

For the occupied--virtual pair (a,i), let Omega project onto omitted
excitation sectors. The two directional forces are

    Fplus  = <Psi| E_ia Omega H |Psi>,
    Fminus = <Psi| E_ai Omega H |Psi>.

The left state is the actual adjoint of the right state, with the
simultaneous-column-symmetric Matthews rank conventions C0, C1, C2, C3
(the same physical right amplitudes as HJO through doubles). No norm
relation is imposed. The equations are expanded directly in f, u and
retained CI coefficients, without an omitted-rank amplitude tensor or
six-index transition-density intermediates.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product
from math import factorial

from ..canonicalize import _process_deltas
from ..commutators import _multiply_terms, multiply
from ..conjugation import conjugate_scalar_expression
from ..expressions import Expression, Term
from ..hamiltonian import build_normal_ordered_hamiltonian
from ..indices import OrbitalSpace, occupied, virtual
from ..manifolds.matthews import build_matthews_right_state
from ..operators import OneBodyOperator, OperatorWord, TwoBodyOperator
from ..reference import reference_expectation
from ..tensors import Delta, Tensor


_RANKS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}


def _operator_grade(operator):
    half = len(operator.indices) // 2
    creators = operator.indices[:half]
    annihilators = operator.indices[half:]
    return sum(i.space is OrbitalSpace.VIRTUAL for i in creators) - sum(
        i.space is OrbitalSpace.VIRTUAL for i in annihilators
    )


@lru_cache(maxsize=None)
def _hamiltonian_grade(grade):
    return Expression.from_terms(
        term for term in build_normal_ordered_hamiltonian()
        if sum(_operator_grade(op) for op in term.operators.operators) == grade
    )


@lru_cache(maxsize=4)
def _right(rank):
    return build_matthews_right_state().sectors[rank].expression


@lru_cache(maxsize=4)
def _left(rank):
    return Expression.from_terms(
        Term(
            term.coefficient.conjugate(),
            tuple(factor.conjugate() for factor in term.factors),
            OperatorWord(
                tuple(
                    OneBodyOperator(op.q, op.p)
                    for op in reversed(term.operators.operators)
                )
            ),
        )
        for term in _right(rank)
    )


def _pure_excitation_action(term: Term):
    """Resolve grade-positive H acting on an already excited ket.

    Two-body operators are expanded by e_pqrs = E_pr E_qs - δ_qr E_ps.
    A same-space E is then moved right through the pure excitations by
    the E,E commutator and applied to the reference (zero for vv,
    2δ_pq for oo). This avoids a long mixed operator word in a top-rank
    overlap calculation.
    """

    operators = term.operators.operators
    h = operators[0]
    if isinstance(h, TwoBodyOperator):
        p, q, r, s = h.indices
        expanded = (
            Term(
                term.coefficient, term.factors,
                OperatorWord((OneBodyOperator(p, r), OneBodyOperator(q, s)) + operators[1:]),
            ),
            Term(
                -term.coefficient, term.factors + (Delta(q, r),),
                OperatorWord((OneBodyOperator(p, s),) + operators[1:]),
            ),
        )
    else:
        expanded = (term,)

    terms = []
    for expanded_term in expanded:
        word = expanded_term.operators.operators
        spectators = [
            j for j, op in enumerate(word) if op.p.space is op.q.space
        ]
        if not spectators:
            terms.append(expanded_term)
            continue
        if len(spectators) != 1:
            raise ValueError("grade-positive Hamiltonian has more than one same-space operator")
        j = spectators[0]
        spectator = word[j]
        prefix, tail = word[:j], word[j + 1:]
        if spectator.p.space is OrbitalSpace.OCCUPIED:
            terms.append(Term(
                2 * expanded_term.coefficient,
                expanded_term.factors + (Delta(spectator.p, spectator.q),),
                OperatorWord(prefix + tail),
            ))
        for k, excitation in enumerate(tail):
            if spectator.p.space is OrbitalSpace.VIRTUAL:
                delta = Delta(spectator.q, excitation.p)
                commuted = OneBodyOperator(spectator.p, excitation.q)
                coeff = expanded_term.coefficient
            else:
                delta = Delta(spectator.p, excitation.q)
                commuted = OneBodyOperator(excitation.p, spectator.q)
                coeff = -expanded_term.coefficient
            terms.append(Term(
                coeff, expanded_term.factors + (delta,),
                OperatorWord(prefix + tail[:k] + (commuted,) + tail[k + 1:]),
            ))
    return terms


def _cycles(p):
    unseen = set(range(len(p)))
    count = 0
    while unseen:
        i = next(iter(unseen))
        while i in unseen:
            unseen.remove(i)
            i = p[i]
        count += 1
    return count


@lru_cache(maxsize=4)
def _overlap_permutations(rank):
    """Spin-free closed-shell overlap: sign(PQ) * 2**cycles(P^-1 Q)."""

    result = []
    for p in permutations(range(rank)):
        inverse = tuple(p.index(i) for i in range(rank))
        for q in permutations(range(rank)):
            cycles = _cycles(tuple(inverse[i] for i in q))
            weight = (-1) ** (rank - cycles) * 2 ** cycles
            result.append((p, q, weight))
    return tuple(result)


@lru_cache(maxsize=None)
def _positive_slot_group(symbol):
    """Unsigned slot group used only as an exact precollection accelerator."""
    if any(symmetry.phase != 1 for symmetry in symbol.symmetries):
        return None
    identity = tuple(range(symbol.rank))
    group = {identity}
    queue = [identity]
    while queue:
        current = queue.pop()
        for symmetry in symbol.symmetries:
            candidate = tuple(current[j] for j in symmetry.permutation)
            if candidate not in group:
                group.add(candidate)
                queue.append(candidate)
    return tuple(group)


def _scalar_tensor_key(term):
    """Cheap equality key modulo alpha-renaming and positive tensor symmetries.

    This is a *precollection* key, not a replacement for the engine's
    canonicalizer. It only handles the distinct tensor factors of these
    contracted forces. Terms with other factors or any unhandled symmetry
    are passed unchanged to the exact general engine.
    """
    if term.operators or not all(isinstance(f, Tensor) for f in term.factors):
        return None
    factors = sorted(
        term.factors, key=lambda f: (f.symbol.name, f.symbol.rank, f.conjugated)
    )
    metadata = tuple((f.symbol, f.conjugated) for f in factors)
    if len(set(metadata)) != len(metadata):
        return None
    orbits = []
    for f in factors:
        group = _positive_slot_group(f.symbol)
        if group is None:
            return None
        # Index objects are hashable but repeated hashing of long index
        # tuples is relatively costly inside this orbit; use small integers
        # for the bound identities, keeping exact space/free information.
        orbits.append(tuple(tuple(f.indices[j] for j in perm) for perm in group))
    best = None
    for candidate in product(*orbits):
        labels = {}
        codes = []
        for indices in candidate:
            for index in indices:
                if index.is_free:
                    codes.append((index.space.value, 0, index.name))
                else:
                    ordinal = labels.setdefault(index, len(labels))
                    codes.append((index.space.value, 1, ordinal))
        key = tuple(codes)
        if best is None or key < best:
            best = key
    return metadata, best


def _precollect_scalar_terms(terms):
    """Remove repeated tensor bodies before expensive canonicalization."""
    grouped = {}
    fallback = []
    for term in terms:
        term = _process_deltas(term)
        if term is None:
            continue
        key = _scalar_tensor_key(term)
        if key is None:
            fallback.append(term)
        elif key in grouped:
            first, coefficient = grouped[key]
            grouped[key] = first, coefficient + term.coefficient
        else:
            grouped[key] = term, term.coefficient
    return Expression.from_terms(
        fallback + [
            term.with_coefficient(coefficient)
            for term, coefficient in grouped.values()
        ]
    )


def _pure_excitation_overlap(bra: Expression, ket: Expression) -> Expression:
    """Contract pure deexcitation/excitation words by closed-shell spin loops."""

    terms = []
    for left in bra:
        for right in ket:
            term = _multiply_terms(left, right)
            rank = len(left.operators.operators)
            deexc, exc = (
                term.operators.operators[:rank], term.operators.operators[rank:]
            )
            if len(deexc) != len(exc):
                raise ValueError("pure excitation overlap has unbalanced ranks")
            # The bra amplitude is simultaneously symmetric in its
            # excitation columns. Remove equivalent permutations of its
            # summed rows (the externally indexed E_ia is fixed), with
            # their factorial multiplicity. This saves a factor 3! for
            # the rank-four overlap of a triples bra and a raised ket.
            dummy_rows = tuple(
                j for j, op in enumerate(deexc)
                if op.p.is_dummy and op.q.is_dummy
            )
            multiplicity = factorial(len(dummy_rows))
            for p, q, weight in _overlap_permutations(rank):
                if any(p[a] > p[b] for a, b in zip(dummy_rows, dummy_rows[1:])):
                    continue
                deltas = tuple(
                    Delta(deexc[i].p, exc[p[i]].q)
                    for i in range(rank)
                ) + tuple(
                    Delta(deexc[i].q, exc[q[i]].p)
                    for i in range(rank)
                )
                terms.append(Term(
                    term.coefficient * weight * multiplicity,
                    term.factors + deltas,
                ))
    return _precollect_scalar_terms(terms)


def _derive_generic(kind, left_rank, right_rank, grade):
    a, i = virtual("a"), occupied("i")
    test = OneBodyOperator(i, a) if kind == "plus" else OneBodyOperator(a, i)
    left = multiply(_left(left_rank), test)
    h_right = multiply(_hamiltonian_grade(grade), _right(right_rank))
    return reference_expectation(multiply(left, h_right))


def _derive_grade_positive_plus(left_rank, right_rank, grade):
    bra = multiply(_left(left_rank), OneBodyOperator(occupied("i"), virtual("a")))
    terms = []
    for h in _hamiltonian_grade(grade):
        for ket in _right(right_rank):
            terms.extend(_pure_excitation_action(_multiply_terms(h, ket)))
    h_right = Expression.from_terms(terms)
    return _pure_excitation_overlap(bra, h_right)


@lru_cache(maxsize=None)
def derive_force_rank_block(kind: str, left_rank: int, right_rank: int) -> Expression:
    """Return one contracted rank contribution to Fplus or Fminus.

    For the positive (negative) direction the test operator is E_ia
    (E_ai). A left sector of rank l reaches rank l+1 (l-1)
    before the Hamiltonian acts; its matrix element with ket rank r
    therefore selects Hamiltonian grade l+1-r (l-1-r). Only nonzero
    grades within ±2 are returned. The caller is responsible for
    ensuring the target rank is omitted in its chosen truncation;
    the method-level entry point below performs that projection.
    """
    if kind not in ("plus", "minus"):
        raise ValueError("kind must be 'plus' or 'minus'")
    if not 0 <= left_rank <= 3 or not 0 <= right_rank <= 3:
        raise ValueError("left_rank and right_rank must be 0, 1, 2 or 3")
    target = left_rank + (1 if kind == "plus" else -1)
    grade = target - right_rank
    if target < 0 or abs(grade) > 2 or grade == 0:
        return Expression.zero()
    if kind == "plus" and grade > 0:
        return _derive_grade_positive_plus(left_rank, right_rank, grade)
    return _derive_generic(kind, left_rank, right_rank, grade)


def force_rank_blocks(method: str) -> dict[str, tuple[tuple[int, int], ...]]:
    """Selected left/right rank pairs for the projected driving forces."""
    try:
        ranks = _RANKS[method.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError(f"method must be one of {', '.join(_RANKS)}") from error
    return {
        kind: tuple(
            (left, right) for left in ranks for right in ranks
            if left + shift >= 0 and left + shift not in ranks
            and abs(left + shift - right) <= 2
        )
        for kind, shift in (("plus", 1), ("minus", -1))
    }


def derive_p_space_force(method: str) -> dict[str, Expression]:
    """Return expanded Fplus and Fminus (free indices a, i).

    Only contributions through omitted sectors of the specified CI
    method survive. A contiguous truncation has no negative-direction
    force, whereas CID and CIDT generally have both directions.
    """
    result = {
        kind: Expression.from_terms(
            term
            for left, right in blocks
            for term in derive_force_rank_block(kind, left, right)
        )
        for kind, blocks in force_rank_blocks(method).items()
    }
    return result



def derive_p_space_driving_force(method: str) -> Expression:
    """Return the P-space force g = Fplus - Fminus*."""
    force = derive_p_space_force(method)
    return force["plus"] - conjugate_scalar_expression(force["minus"])
