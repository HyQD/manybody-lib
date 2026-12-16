"""Validate the EOM-CCSD weight derivation with full determinant exponentials."""

from itertools import combinations, combinations_with_replacement, permutations, product

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.closed_shell.eom_ccsd import (
    compute_overlap as hjo_overlap,
)
from manybody_lib.coupled_cluster.spin_orbital.ccsd import compute_configuration_weights
from manybody_lib.coupled_cluster.spin_orbital.eom_ccsd import (
    compute_overlap as spin_overlap,
)
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle


def _sample(rng, shape, real):
    amplitude = 0.2 * rng.normal(size=shape)
    if real:
        return amplitude
    return amplitude + 0.2j * rng.normal(size=shape)


def _trial_amplitudes(rng, nocc, nvir, real, closed_shell):
    singles = _sample(rng, (nvir, nocc), real)
    doubles = _sample(rng, (nvir, nvir, nocc, nocc), real)
    if closed_shell:
        doubles = (doubles + doubles.transpose(1, 0, 3, 2)) / 2
    else:
        doubles = doubles - doubles.swapaxes(0, 1)
        doubles = (doubles - doubles.swapaxes(2, 3)) / 4
    return singles, doubles


def _singles_product(t1, r1, closed_shell):
    direct = np.einsum("ai,bj->abij", t1, r1)
    if closed_shell:
        return direct + direct.transpose(1, 0, 3, 2)
    antisymmetric = direct - direct.swapaxes(0, 1)
    return antisymmetric - antisymmetric.swapaxes(2, 3)


def _dressed_blocks(t, left, right, closed_shell):
    """Evaluate the documented algebra with test-only contractions."""
    t1, t2 = t
    l0, l1, l2 = left
    r0, r1, r2 = right
    weight = 0.5 if closed_shell else 0.25
    disconnected = _singles_product(t1, t1, closed_shell) / 2
    c = (
        r0,
        r1 + r0 * t1,
        r2 + _singles_product(t1, r1, closed_shell) + r0 * (t2 + disconnected),
    )
    d = (
        l0
        - np.einsum("ai,ai->", l1, t1)
        + weight * np.einsum("abij,abij->", l2, disconnected - t2),
        l1 - np.einsum("abij,bj->ai", l2, t1),
        l2,
    )
    return d, c


def _configuration_weights(d, c, closed_shell):
    """Group the ordered block products in their orbital occupation basis."""
    nvir, nocc = c[1].shape
    result = {((), ()): np.real(d[0] * c[0])}
    for a, i in np.ndindex(nvir, nocc):
        result[(a,), (i,)] = np.real(d[1][a, i] * c[1][a, i])

    pairs = combinations_with_replacement if closed_shell else combinations
    for virtual, holes in product(pairs(range(nvir), 2), pairs(range(nocc), 2)):
        if closed_shell:
            orbit = {
                particles + occupied
                for particles, occupied in product(
                    permutations(virtual), permutations(holes)
                )
            }
            product_sum = (
                sum(d[2][indices] * c[2][indices] for indices in sorted(orbit)) / 2
            )
        else:
            indices = virtual + holes
            product_sum = d[2][indices] * c[2][indices]
        result[virtual, holes] = np.real(product_sum)
    return result


def _determinant_weights(oracle, bra, ket, nocc, nvir):
    """Sum literal diagonal projectors in the requested occupation basis."""
    divisor = 2 if oracle.closed_shell else 1
    nspin = divisor * (nocc + nvir)
    reference = oracle.basis[np.argmax(oracle.reference)]
    result = {}
    for determinant, weight in zip(oracle.basis, (bra * ket).real, strict=True):
        added = determinant & ~reference
        removed = reference & ~determinant
        virtual = tuple(p // divisor - nocc for p in range(nspin) if added & (1 << p))
        holes = tuple(p // divisor for p in range(nspin) if removed & (1 << p))
        key = virtual, holes
        result[key] = result.get(key, 0.0) + weight
    return result


@pytest.mark.parametrize("closed_shell", [False, True], ids=["spin-orbital", "hjo"])
@pytest.mark.parametrize("case", ["real", "complex", "excited", "ground"])
def test_dressed_coefficients_and_weights_against_determinants(closed_shell, case):
    nocc, nvir = (2, 2) if closed_shell else (3, 4)
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    rng = np.random.default_rng(24913)
    real = case == "real"
    t, left_exc, right_exc = (
        _trial_amplitudes(rng, nocc, nvir, real, closed_shell) for _ in range(3)
    )
    left = (_sample(rng, (), real), *left_exc)
    right = (_sample(rng, (), real), *right_exc)
    if case == "excited":
        left = (0, *left_exc)
    if case == "ground":
        left = (1, *left_exc)
        right = (1, *(np.zeros_like(amplitude) for amplitude in right_exc))

    d, c = _dressed_blocks(t, left, right, closed_shell)
    cluster = oracle.cluster(*t)
    exponential = expm(cluster)
    inverse = expm(-cluster)
    bra = oracle.bra(left) @ inverse
    ket = exponential @ oracle.ket(right)
    reference = oracle.basis[np.argmax(oracle.reference)]
    high_rank = np.array(
        [(determinant & ~reference).bit_count() > 2 for determinant in oracle.basis]
    )
    assert np.linalg.norm(ket[high_rank]) > 1e-8

    for expected, actual in zip(oracle.sigma_l(inverse, left), d, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    for expected, actual in zip(oracle.sigma_r(exponential, right), c, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    if case == "excited":
        assert abs(d[0]) > 1e-8
        assert abs(np.real(d[0] * c[0])) > 1e-8
    np.testing.assert_allclose(bra[high_rank], 0, atol=2e-12, rtol=0)

    actual = _configuration_weights(d, c, closed_shell)
    expected = _determinant_weights(oracle, bra, ket, nocc, nvir)
    for config, weight in expected.items():
        np.testing.assert_allclose(actual.get(config, 0), weight, atol=2e-12, rtol=0)
    for config, weight in actual.items():
        np.testing.assert_allclose(weight, expected.get(config, 0), atol=2e-12, rtol=0)
    overlap = hjo_overlap if closed_shell else spin_overlap
    np.testing.assert_allclose(
        sum(actual.values()), overlap(*left, *right).real, atol=2e-12, rtol=0
    )

    totals = tuple(
        sum(value for (virtual, _), value in actual.items() if len(virtual) == rank)
        for rank in range(3)
    )
    t1, t2 = t
    l0, l1, l2 = left
    r0, r1, r2 = right
    factor = 0.5 if closed_shell else 0.25
    alpha = np.einsum("ai,ai->", l1, t1)
    beta = factor * np.einsum("abij,abij->", l2, t2)
    gamma = 0.5 * np.einsum("abij,ai,bj->", l2, t1, t1)
    delta = np.einsum("abij,ai,bj->", l2, r1, t1)
    simplified_totals = (
        r0 * (l0 - alpha - beta + gamma),
        np.einsum("ai,ai->", l1, r1) + r0 * alpha - delta - 2 * r0 * gamma,
        factor * np.einsum("abij,abij->", l2, r2) + delta + r0 * (beta + gamma),
    )
    np.testing.assert_allclose(totals, np.real(simplified_totals), atol=2e-12, rtol=0)

    if case == "ground" and not closed_shell:
        expected_totals = compute_configuration_weights(*t, *left[1:])
        np.testing.assert_allclose(totals, expected_totals, atol=2e-12, rtol=0)
