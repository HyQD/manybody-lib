"""Determinant checks of the RCCSDT triple metric and spin embeddings."""

from itertools import combinations, permutations, product
from math import factorial

import numpy as np
import pytest

from manybody_lib.symbolic.closed_shell.indices import OrbitalSpace, occupied, virtual
from manybody_lib.symbolic.closed_shell.manifolds.matthews import matthews_metric
from manybody_lib.symbolic.closed_shell.manifolds.rccsd import (
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    build_rccsd_cluster,
    build_rccsd_lambda,
)
from manybody_lib.symbolic.closed_shell.manifolds.rccsdt import (
    RCCSDT_LAMBDA3,
    RCCSDT_T3,
    build_rccsdt_triples_cluster,
    build_rccsdt_triples_lambda,
    build_rccsdt_triples_projector,
)
from tests.symbolic.closed_shell.determinant_oracle import (
    add_states,
    apply_fermion_sequence,
    apply_operator_word,
    bra_ket,
    closed_shell_reference,
    scale_state,
    spin_orbital,
)


def _column_symmetric_trial(rng, shape):
    rank = len(shape) // 2
    array = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return sum(
        array.transpose(p + tuple(rank + axis for axis in p))
        for p in permutations(range(rank))
    ) / factorial(rank)


def _metric_action(array, weights):
    rank = array.ndim // 2
    virtual_axes = tuple(range(rank))
    return sum(
        float(weight) * array.transpose(virtual_axes + tuple(rank + axis for axis in p))
        for p, weight in zip(permutations(range(rank)), weights, strict=True)
    )


def _add_scaled(target, source, factor):
    for determinant, coefficient in source.items():
        target[determinant] = target.get(determinant, 0) + factor * coefficient


def _assert_states_close(actual, expected):
    determinants = sorted(actual.keys() | expected.keys())
    np.testing.assert_allclose(
        [actual.get(det, 0) for det in determinants],
        [expected.get(det, 0) for det in determinants],
        atol=1e-12,
        rtol=0,
    )


def _bilinear(left, right):
    return sum(coefficient * right.get(det, 0) for det, coefficient in left.items())


def _word_on_reference(word, values, reference, nocc, *, transpose=False):
    slots = [operator.indices for operator in word.operators]
    if transpose:
        slots = [(q, p) for p, q in reversed(slots)]
    return apply_operator_word(
        reference,
        [
            (
                "E",
                tuple(
                    values[index] + (nocc if index.space is OrbitalSpace.VIRTUAL else 0)
                    for index in pair
                ),
            )
            for pair in slots
        ],
    )


def _amplitude_state(expression, symbol, array, reference, nocc, nvir, *, left=False):
    result = {}
    for term in expression:
        (factor,) = term.factors
        if factor.symbol != symbol:
            continue
        shape = tuple(
            nvir if index.space is OrbitalSpace.VIRTUAL else nocc
            for index in term.dummies
        )
        for labels in np.ndindex(shape):
            values = dict(zip(term.dummies, labels, strict=True))
            coefficient = float(term.coefficient.real) * array[
                tuple(values[index] for index in factor.indices)
            ]
            state = _word_on_reference(
                term.operators, values, reference, nocc, transpose=left
            )
            _add_scaled(result, state, coefficient)
    return result


def _spatial_projections(reference, ket, shape, nocc):
    rank = len(shape) // 2
    projection = np.empty(shape, dtype=complex)
    for labels in np.ndindex(shape):
        word = [
            ("E", (a + nocc, i))
            for a, i in zip(labels[:rank], labels[rank:], strict=True)
        ]
        projection[labels] = bra_ket(apply_operator_word(reference, word), ket)
    return projection


@pytest.mark.parametrize("nocc,nvir", [(2, 3), (3, 3)])
def test_triples_metric_and_independent_left_pairing(nocc, nvir):
    rng = np.random.default_rng(4726)
    shape = (nvir,) * 3 + (nocc,) * 3
    t = _column_symmetric_trial(rng, shape)
    l = _column_symmetric_trial(rng, shape)
    metric = matthews_metric(3)
    reference = closed_shell_reference(nocc + nvir, nocc)
    cluster = build_rccsdt_triples_cluster()
    multiplier = build_rccsdt_triples_lambda()

    def right_state(amplitude):
        return _amplitude_state(cluster, RCCSDT_T3, amplitude, reference, nocc, nvir)

    def left_state(amplitude):
        return _amplitude_state(
            multiplier,
            RCCSDT_LAMBDA3,
            amplitude.transpose(3, 4, 5, 0, 1, 2),
            reference,
            nocc,
            nvir,
            left=True,
        )

    right, left = right_state(t), left_state(l)
    raw = _spatial_projections(reference, right, shape, nocc)
    physical = _metric_action(t, metric.physical_projector[0])
    assert np.linalg.norm(raw) > 1
    np.testing.assert_allclose(raw, _metric_action(t, metric.metric[0]), atol=1e-12)
    np.testing.assert_allclose(
        _metric_action(raw, metric.pseudoinverse[0]), physical, atol=1e-12
    )
    np.testing.assert_allclose(_bilinear(left, right), np.sum(l * physical) / 6)
    _assert_states_close(right_state(_metric_action(t, metric.null_projector[0])), {})
    _assert_states_close(left_state(_metric_action(l, metric.null_projector[0])), {})


def test_dual_projector_at_distinct_and_coincident_labels():
    nocc = nvir = 3
    reference = closed_shell_reference(nocc + nvir, nocc)
    rng = np.random.default_rng(307)
    shape = (nvir,) * 3 + (nocc,) * 3
    trial = _column_symmetric_trial(rng, shape)
    states = _amplitude_state(
        build_rccsdt_triples_cluster(), RCCSDT_T3, trial, reference, nocc, nvir
    )
    probe = {det: rng.normal() + 1j * rng.normal() for det in states}
    raw = _spatial_projections(reference, probe, shape, nocc)
    expected = _metric_action(raw, matthews_metric(3).pseudoinverse[0])
    for labels in ((0, 1, 2, 0, 1, 2), (0, 0, 1, 0, 0, 1), (0, 0, 0, 0, 1, 2)):
        indices = tuple(
            make_index(f"{name}{label}")
            for make_index, name, group in (
                (virtual, "a", labels[:3]),
                (occupied, "i", labels[3:]),
            )
            for label in group
        )
        values = dict(zip(indices, labels, strict=True))
        dual = build_rccsdt_triples_projector(indices)
        row = add_states(
            *(
                scale_state(
                    _word_on_reference(
                        term.operators, values, reference, nocc, transpose=True
                    ),
                    float(term.coefficient.real),
                )
                for term in dual
            )
        )
        np.testing.assert_allclose(_bilinear(row, probe), expected[labels], atol=1e-12)
    assert abs(expected[0, 0, 1, 0, 0, 1]) > 1e-3
    np.testing.assert_allclose(expected[0, 0, 0, 0, 1, 2], 0, atol=1e-12)


def _spin_word(reference, virtuals, occupieds):
    word = tuple(("create", a) for a in virtuals) + tuple(
        ("annihilate", i) for i in reversed(occupieds)
    )
    return apply_fermion_sequence(reference, word)


def _spin_embedding(reference, spatial, nocc, nvir):
    rank = spatial.ndim // 2
    actions = [
        (p, (-1) ** sum(i > j for i, j in combinations(p, 2)))
        for p in permutations(range(rank))
    ]
    result = {}
    # Restrict to sorted spin-orbital groups to account for the (r!)^-2 weight.
    for virtuals, occupieds in product(
        combinations(range(2 * nvir), rank), combinations(range(2 * nocc), rank)
    ):
        spatial_virtuals, virtual_spins = zip(
            *(divmod(a, 2) for a in virtuals), strict=True
        )
        spatial_occupieds, occupied_spins = zip(
            *(divmod(i, 2) for i in occupieds), strict=True
        )
        amplitude = sum(
            sign * spatial[spatial_virtuals + tuple(spatial_occupieds[s] for s in p)]
            for p, sign in actions
            if virtual_spins == tuple(occupied_spins[s] for s in p)
        )
        state = _spin_word(reference, tuple(2 * nocc + a for a in virtuals), occupieds)
        _add_scaled(result, state, amplitude)
    return result


def _spin_trace(reference, ket, shape, nocc):
    rank = len(shape) // 2
    trace = np.zeros(shape, dtype=complex)
    for labels in np.ndindex(shape):
        for spins in product(range(2), repeat=rank):
            virtuals = tuple(
                spin_orbital(a + nocc, spin)
                for a, spin in zip(labels[:rank], spins, strict=True)
            )
            occupieds = tuple(
                spin_orbital(i, spin)
                for i, spin in zip(labels[rank:], spins, strict=True)
            )
            trace[labels] += bra_ket(_spin_word(reference, virtuals, occupieds), ket)
    return trace


@pytest.mark.parametrize(
    "rank,t_symbol,l_symbol",
    [
        (1, RCCSD_T1, RCCSD_LAMBDA1),
        (2, RCCSD_T2, RCCSD_LAMBDA2),
        (3, RCCSDT_T3, RCCSDT_LAMBDA3),
    ],
)
def test_spin_orbital_embedding_and_pullback(rank, t_symbol, l_symbol):
    nocc = nvir = 3
    reference = closed_shell_reference(nocc + nvir, nocc)
    rng = np.random.default_rng(892)
    shape = (nvir,) * rank + (nocc,) * rank
    t = _column_symmetric_trial(rng, shape)
    l = _column_symmetric_trial(rng, shape)
    metric = matthews_metric(rank)
    cluster = build_rccsdt_triples_cluster() if rank == 3 else build_rccsd_cluster()
    multiplier = build_rccsdt_triples_lambda() if rank == 3 else build_rccsd_lambda()
    transpose = tuple(range(rank, 2 * rank)) + tuple(range(rank))

    right = _amplitude_state(cluster, t_symbol, t, reference, nocc, nvir)
    left = _amplitude_state(
        multiplier, l_symbol, l.transpose(transpose), reference, nocc, nvir, left=True
    )
    _assert_states_close(right, _spin_embedding(reference, t, nocc, nvir))
    left_covariant = _metric_action(l, metric.pseudoinverse[0])
    _assert_states_close(left, _spin_embedding(reference, left_covariant, nocc, nvir))

    probe = {det: rng.normal() + 1j * rng.normal() for det in right}
    trace = _spin_trace(reference, probe, shape, nocc)
    resolved = _metric_action(trace, metric.pseudoinverse[0])
    np.testing.assert_allclose(
        _bilinear(left, probe), np.sum(l * resolved) / factorial(rank), atol=1e-12
    )
    np.testing.assert_allclose(
        _bilinear(right, probe), np.sum(t * trace) / factorial(rank), atol=1e-12
    )
