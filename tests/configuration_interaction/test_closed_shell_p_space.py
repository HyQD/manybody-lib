"""Independent numerical validation of closed-shell P-space metric and force."""

from __future__ import annotations

from importlib import import_module
from itertools import permutations, product
from math import factorial

import numpy as np
import pytest

from tests.symbolic.closed_shell.determinant_oracle import (
    add_states,
    apply_E,
    apply_e,
    bra_ket,
    closed_shell_reference,
    scale_state,
)


_RANKS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}
_MODELS = tuple(_RANKS)


def _modules(method):
    module = import_module(f"manybody_lib.configuration_interaction.closed_shell.{method}")
    p_space = import_module(f"{module.__name__}.p_space")
    return module, p_space


def _random(rng, shape, complex_values):
    result = rng.normal(size=shape)
    if complex_values:
        result = result + 1j * rng.normal(size=shape)
    return result


def _amplitudes(rng, nocc, nvir, ranks, complex_values):
    result = [_random(rng, (), complex_values).item()]
    for rank in ranks[1:]:
        tensor = _random(rng, (nvir,) * rank + (nocc,) * rank, complex_values)
        # Preserve the full column-symmetric triples including its null
        # component. The direct physical result must be gauge-independent.
        tensor = sum(
            tensor.transpose(p + tuple(rank + k for k in p))
            for p in permutations(range(rank))
        ) / factorial(rank)
        result.append(tensor)
    return tuple(result)


def _integrals(rng, nocc, nvir, complex_values):
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    h = _random(rng, (norb,) * 2, complex_values)
    h = (h + h.conj().T) / 2
    u = _random(rng, (norb,) * 4, complex_values)
    u = (u + u.transpose(1, 0, 3, 2)) / 2
    u = (u + u.transpose(2, 3, 0, 1).conj()) / 2
    f = h + 2 * np.einsum("piqi->pq", u[:, o, :, o])
    f -= np.einsum("piiq->pq", u[:, o, o, :])
    E_ref = (
        2 * np.trace(h[o, o])
        + 2 * np.einsum("ijij->", u[o, o, o, o])
        - np.einsum("ijji->", u[o, o, o, o])
    )
    return h, u, f, E_ref, o, v


def _inner(module, left, right):
    """Physical overlap using the independent left-amplitude norm API."""
    return module.compute_norm(*right, *module.compute_hermitian_left(*left))


def _projected_actions(module, amplitudes, nocc, nvir):
    """P E_ai Psi and P E_ia Psi, independently from existing sigma kernels."""
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    zero_u = np.zeros((norb,) * 4)
    plus, minus = {}, {}
    for a, i in product(range(nvir), range(nocc)):
        f = np.zeros((norb,) * 2)
        f[nocc + a, i] = 1
        plus[a, i] = module.compute_sigma(0.0, f, zero_u, *amplitudes, o, v)
        f = f.T.copy()
        minus[a, i] = module.compute_sigma(0.0, f, zero_u, *amplitudes, o, v)
    return plus, minus


def _metric_from_rdms_and_sigma(module, amplitudes, nocc, nvir, plus, minus):
    """Subtract retained projected overlaps from full E E expectations.

    Gamma is creation-first: <E_pq E_rs> = Gamma_prqs + delta_qr gamma_ps.
    Explicit transposes give the common pair order (a,i,b,j).
    """
    o, v = slice(0, nocc), slice(nocc, nocc + nvir)
    gamma = module.compute_one_rdm(*amplitudes)
    Gamma = module.compute_two_rdm(*amplitudes)
    U = (
        np.einsum("ab,ij->aibj", np.eye(nvir), gamma[o, o])
        + Gamma[o, v, v, o].transpose(2, 0, 1, 3)
    )
    V = (
        np.einsum("ij,ab->aibj", np.eye(nocc), gamma[v, v])
        + Gamma[v, o, o, v].transpose(0, 2, 3, 1)
    )
    C = Gamma[o, o, v, v].transpose(2, 0, 3, 1).copy()
    pairs = tuple(product(range(nvir), range(nocc)))
    for a, i in pairs:
        for b, j in pairs:
            U[a, i, b, j] -= _inner(module, plus[a, i], plus[b, j])
            V[a, i, b, j] -= _inner(module, minus[a, i], minus[b, j])
            C[a, i, b, j] -= _inner(module, plus[a, i], minus[b, j])
    return U, V, C, gamma, Gamma


def _gradient_from_rdms_and_sigma(
    module, amplitudes, h, u, f, E_ref, o, v, gamma, Gamma, plus, minus
):
    """Independent force difference from the orbital commutator.

    Full-space force plus minus conjugate difference is
    <[E_ia,H]> = -G[i,a], where G[p,q]=<[H,E_pq]>. Subtract the
    corresponding retained-space overlaps computed with sigma.
    """
    generalized_fock = (
        np.einsum("rp,rq->pq", h, gamma)
        + np.einsum("rspt,rsqt->pq", u, Gamma)
    )
    G = generalized_fock - generalized_fock.conj().T
    result = -G[o, v].T.copy()
    sigma_H = module.compute_sigma(E_ref, f, u, *amplitudes, o, v)
    for a, i in plus:
        result[a, i] -= (
            _inner(module, plus[a, i], sigma_H)
            - _inner(module, minus[a, i], sigma_H).conjugate()
        )
    return result


def _explicit_state(amplitudes, ranks, nocc, nvir):
    """Independent expansion in spin-orbital determinant bit strings."""
    reference = closed_shell_reference(nocc + nvir, nocc)
    state = {}
    for rank, coefficient in zip(ranks, amplitudes, strict=True):
        if rank == 0:
            state = add_states(state, scale_state(reference, coefficient))
            continue
        for va in product(range(nvir), repeat=rank):
            for oi in product(range(nocc), repeat=rank):
                tangent = reference
                for a, i in zip(va, oi, strict=True):
                    tangent = apply_E(tangent, nocc + a, i)
                value = coefficient[va + oi] / factorial(rank)
                state = add_states(state, scale_state(tangent, value))
    return state


def _omitted(state, ranks, nocc):
    return {
        d: c for d, c in state.items() if (d >> (2 * nocc)).bit_count() not in ranks
    }


def _explicit_hamiltonian(state, h, u):
    result = {}
    for p, q in np.ndindex(h.shape):
        if h[p, q]:
            result = add_states(result, scale_state(apply_E(state, p, q), h[p, q]))
    for p, q, r, s in np.ndindex(u.shape):
        if u[p, q, r, s]:
            result = add_states(
                result, scale_state(apply_e(state, p, q, r, s), 0.5 * u[p, q, r, s])
            )
    return result


def _explicit_metric_and_force(amplitudes, ranks, h, u, nocc, nvir):
    state = _explicit_state(amplitudes, ranks, nocc, nvir)
    H_omitted = _omitted(_explicit_hamiltonian(state, h, u), ranks, nocc)
    pairs = tuple(product(range(nvir), range(nocc)))
    plus = {
        (a, i): _omitted(apply_E(state, nocc + a, i), ranks, nocc)
        for a, i in pairs
    }
    minus = {
        (a, i): _omitted(apply_E(state, i, nocc + a), ranks, nocc)
        for a, i in pairs
    }
    U, V, C = [
        np.zeros((nvir, nocc, nvir, nocc), dtype=complex) for _ in range(3)
    ]
    Fplus, Fminus = [np.zeros((nvir, nocc), dtype=complex) for _ in range(2)]
    for a, i in pairs:
        Fplus[a, i] = bra_ket(plus[a, i], H_omitted)
        Fminus[a, i] = bra_ket(minus[a, i], H_omitted)
        for b, j in pairs:
            U[a, i, b, j] = bra_ket(plus[a, i], plus[b, j])
            V[a, i, b, j] = bra_ket(minus[a, i], minus[b, j])
            C[a, i, b, j] = bra_ket(plus[a, i], minus[b, j])
    return U, V, C, Fplus, Fminus


@pytest.mark.parametrize("method", _MODELS)
@pytest.mark.parametrize("complex_values", (False, True))
def test_p_space_independent_numerical_oracles(method, complex_values):
    module, p_space = _modules(method)
    rng = np.random.default_rng(1653)
    nocc, nvir = 2, 3 if complex_values else 2
    ranks = _RANKS[method]
    amplitudes = _amplitudes(rng, nocc, nvir, ranks, complex_values)
    h, u, f, e_ref, o, v = _integrals(rng, nocc, nvir, complex_values)

    metric = p_space.compute_p_space_metric(*amplitudes)
    force = p_space.compute_p_space_force(f, u, *amplitudes, o, v)
    combined = p_space.compute_p_space(f, u, *amplitudes, o, v)
    assert metric.U.shape == metric.V.shape == metric.C.shape == (nvir, nocc, nvir, nocc)
    assert force.plus.shape == force.minus.shape == (nvir, nocc)

    plus, minus = _projected_actions(module, amplitudes, nocc, nvir)
    U, V, C, gamma, Gamma = _metric_from_rdms_and_sigma(
        module, amplitudes, nocc, nvir, plus, minus
    )
    g = _gradient_from_rdms_and_sigma(
        module, amplitudes, h, u, f, e_ref, o, v, gamma, Gamma, plus, minus
    )
    explicit = _explicit_metric_and_force(amplitudes, ranks, h, u, nocc, nvir)

    for actual, expected_1, expected_2, combined_block in zip(
        (metric.U, metric.V, metric.C),
        (U, V, C),
        explicit[:3],
        (combined.metric.U, combined.metric.V, combined.metric.C),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected_1, rtol=3e-10, atol=3e-9)
        np.testing.assert_allclose(actual, expected_2, rtol=3e-10, atol=3e-9)
        np.testing.assert_allclose(actual, combined_block, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(force.plus, explicit[3], rtol=3e-10, atol=3e-9)
    np.testing.assert_allclose(force.minus, explicit[4], rtol=3e-10, atol=3e-9)
    np.testing.assert_allclose(force.plus, combined.force.plus, atol=1e-13)
    np.testing.assert_allclose(force.minus, combined.force.minus, atol=1e-13)
    np.testing.assert_allclose(combined.g, g, rtol=3e-10, atol=3e-9)

    pair_transpose = (2, 3, 0, 1)
    np.testing.assert_allclose(combined.M, metric.U + metric.V.transpose(pair_transpose))
    np.testing.assert_allclose(combined.N, metric.C + metric.C.transpose(pair_transpose))
    np.testing.assert_allclose(combined.g, force.plus - force.minus.conj())
    np.testing.assert_allclose(combined.M, combined.M.transpose(pair_transpose).conj(), atol=1e-10)
    np.testing.assert_allclose(combined.N, combined.N.transpose(pair_transpose), atol=1e-10)
    n = nocc * nvir
    U2, V2, C2 = (X.reshape(n, n) for X in (metric.U, metric.V, metric.C))
    gram = np.block([[U2, C2], [C2.conj().T, V2]])
    np.testing.assert_allclose(gram, gram.conj().T, atol=1e-10)
    assert np.linalg.eigvalsh(gram)[0] >= -1e-8

    if method in ("cis", "cisd", "cisdt"):
        np.testing.assert_array_equal(metric.V, np.zeros_like(metric.V))
        np.testing.assert_array_equal(metric.C, np.zeros_like(metric.C))
        np.testing.assert_array_equal(force.minus, np.zeros_like(force.minus))


@pytest.mark.parametrize("method", ("cidt", "cisdt"))
def test_p_space_triples_null_gauge_invariance(method):
    module, p_space = _modules(method)
    rng = np.random.default_rng(721)
    nocc, nvir = 2, 2
    ranks = _RANKS[method]
    amplitudes = _amplitudes(rng, nocc, nvir, ranks, True)
    _h, u, f, _e_ref, o, v = _integrals(rng, nocc, nvir, True)
    other = _amplitudes(rng, nocc, nvir, ranks, True)[-1]
    gauge = module.triples_null_component(other)
    shifted = (*amplitudes[:-1], amplitudes[-1] + gauge)
    reference = p_space.compute_p_space(f, u, *amplitudes, o, v)
    actual = p_space.compute_p_space(f, u, *shifted, o, v)
    for x, y in zip(
        (reference.metric.U, reference.metric.V, reference.metric.C,
         reference.force.plus, reference.force.minus),
        (actual.metric.U, actual.metric.V, actual.metric.C,
         actual.force.plus, actual.force.minus),
        strict=True,
    ):
        np.testing.assert_allclose(x, y, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("method", _MODELS)
def test_p_space_pure_reference_singular_and_noncontiguous(method):
    _, p_space = _modules(method)
    rng = np.random.default_rng(93)
    nocc, nvir = 2, 3
    c0 = 0.7 + 0.2j
    amplitudes = (c0, *(
        np.zeros((nvir,) * rank + (nocc,) * rank)
        for rank in _RANKS[method][1:]
    ))
    _h, u, f, _e_ref, o, v = _integrals(rng, nocc, nvir, True)
    result = p_space.compute_p_space(f, u, *amplitudes, o, v)
    if method in ("cis", "cisd", "cisdt"):
        np.testing.assert_array_equal(result.metric.U, np.zeros_like(result.metric.U))
        np.testing.assert_array_equal(result.force.plus, np.zeros_like(result.force.plus))
    else:
        expected = 2 * abs(c0)**2 * np.einsum("ab,ij->aibj", np.eye(nvir), np.eye(nocc))
        np.testing.assert_allclose(result.metric.U, expected, atol=1e-12)
        np.testing.assert_allclose(result.force.plus, 2 * abs(c0)**2 * f[v, o], atol=1e-12)
    for x in (result.metric.V, result.metric.C, result.force.minus):
        np.testing.assert_array_equal(x, np.zeros_like(x))


@pytest.mark.parametrize("method", ("cisd", "cisdt"))
def test_p_space_formal_full_ci_omitted_space_empty(method):
    _, p_space = _modules(method)
    rng = np.random.default_rng(73)
    amplitudes = _amplitudes(rng, 1, 1, _RANKS[method], True)
    _h, u, f, _e_ref, o, v = _integrals(rng, 1, 1, True)
    # Two electrons and two spatial orbitals: CISD is already FCI,
    # even with an arbitrary triples coefficient in CISDT's null gauge.
    result = p_space.compute_p_space(f, u, *amplitudes, o, v)
    for x in (result.metric.U, result.metric.V, result.metric.C, result.force.plus, result.force.minus):
        np.testing.assert_allclose(x, 0, atol=2e-10, rtol=0)


@pytest.mark.parametrize("method", _MODELS)
def test_p_space_no_virtual_orbitals(method):
    _, p_space = _modules(method)
    rng = np.random.default_rng(92)
    amplitudes = _amplitudes(rng, 2, 0, _RANKS[method], True)
    _h, u, f, _e_ref, o, v = _integrals(rng, 2, 0, True)
    result = p_space.compute_p_space(f, u, *amplitudes, o, v)
    for x in (result.metric.U, result.metric.V, result.metric.C, result.M, result.N):
        assert x.shape == (0, 2, 0, 2)
    for x in (result.force.plus, result.force.minus, result.g):
        assert x.shape == (0, 2)


@pytest.mark.parametrize("method", _MODELS)
def test_p_space_force_respects_supplied_padded_slices_and_norm(method):
    _, p_space = _modules(method)
    rng = np.random.default_rng(67)
    nocc, nvir = 2, 3
    amplitudes = _amplitudes(rng, nocc, nvir, _RANKS[method], True)
    _h, u, f, _e_ref, o, v = _integrals(rng, nocc, nvir, True)
    reference = p_space.compute_p_space(f, u, *amplitudes, o, v)
    # Noncontiguous, reversed occupied and forward virtual slices in an
    # unrelated padded basis. The active block's orbital order is retained.
    padded_o, padded_v = slice(7, 3, -2), slice(0, 6, 2)
    norb = 9
    selected = np.concatenate((np.arange(norb)[padded_o], np.arange(norb)[padded_v]))
    padded_f = np.zeros((norb, norb), dtype=complex)
    padded_u = np.zeros((norb,) * 4, dtype=complex)
    padded_f[np.ix_(selected, selected)] = f
    padded_u[np.ix_(selected, selected, selected, selected)] = u
    actual = p_space.compute_p_space(padded_f, padded_u, *amplitudes, padded_o, padded_v)
    np.testing.assert_allclose(actual.force.plus, reference.force.plus, atol=1e-10)
    np.testing.assert_allclose(actual.force.minus, reference.force.minus, atol=1e-10)
    # All blocks and forces must scale as |lambda|^2, not be normalized.
    scale = 0.6 - 0.7j
    actual = p_space.compute_p_space(f, u, *(scale * c for c in amplitudes), o, v)
    for x, y in zip(
        (actual.metric.U, actual.metric.V, actual.metric.C, actual.force.plus, actual.force.minus),
        (reference.metric.U, reference.metric.V, reference.metric.C,
         reference.force.plus, reference.force.minus),
        strict=True,
    ):
        np.testing.assert_allclose(x, abs(scale)**2 * y, atol=2e-10, rtol=2e-10)
