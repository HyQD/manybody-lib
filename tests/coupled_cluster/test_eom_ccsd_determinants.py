"""Numerical EOM-CCSD kernels against full determinant-space exponentials."""

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital import eom_ccsd as spin
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle


def _sample(rng, shape, real=False):
    x = 0.13 * rng.normal(size=shape)
    return x if real else x + 0.13j * rng.normal(size=shape)


def _pairs(x, closed_shell):
    if closed_shell:
        return (x + x.transpose(1, 0, 3, 2)) / 2
    x = x - x.swapaxes(0, 1)
    return x - x.swapaxes(2, 3)


def _check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0, strict=True)


def _check_blocks(result, target):
    for actual, expected in zip(result, target, strict=True):
        _check(actual, expected)


def _check_densities(kernel, oracle, t, left, right):
    cluster = oracle.cluster(*t)
    bra = oracle.bra(left) @ expm(-cluster)
    ket = expm(cluster) @ oracle.ket(right)
    overlap = bra @ ket
    _check(kernel.compute_overlap(*left, *right), overlap)

    # Insert the complete fixed-particle sector between E_pr and E_qs.
    nvir, nocc = t[0].shape
    one = (bra @ oracle.one) @ ket
    two = np.einsum("prx,qsx->pqrs", bra @ oracle.one, oracle.one @ ket)
    two -= np.einsum("rq,ps->pqrs", np.eye(nocc + nvir), one)
    args = *t, *left, *right
    _check(kernel.compute_one_rdm(*args), one)
    _check(kernel.compute_two_rdm(*args), two)

    # Remove the contractions with the occupied projector. Using the full
    # one-body density on just one side counts the double contraction once.
    d = 2 if oracle.closed_shell else 1
    occ = np.diag([1] * nocc + [0] * nvir)
    normal_one = one - d * overlap * occ

    def contractions(density):
        direct = np.einsum("pr,qs->pqrs", occ, density)
        return d * direct - direct.swapaxes(2, 3)

    normal_two = (
        two - contractions(one) - contractions(normal_one).transpose(1, 0, 3, 2)
    )
    _check(kernel.compute_one_rdm(*args, normal_ordered=True), normal_one)
    _check(kernel.compute_two_rdm(*args, normal_ordered=True), normal_two)


@pytest.mark.parametrize("kernel", [spin, hjo], ids=["spin-orbital", "hjo"])
@pytest.mark.parametrize(
    "case", ["mixed", "complex", "ground-to-excited", "excited-to-ground"]
)
def test_eom_ccsd_against_determinants(kernel, case):
    closed_shell = kernel is hjo
    # Include intermediate quadruples and a rectangular singles array.
    nocc, nvir = (2, 2) if closed_shell else (4, 4)
    if case == "mixed":
        nocc, nvir = (2, 3) if closed_shell else (2, 5)
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    rng = np.random.default_rng(6581)
    n = nocc + nvir
    real = case == "mixed"
    h, b = (_sample(rng, (n, n), real) for _ in range(2))
    interaction = _pairs(_sample(rng, (n,) * 4, real), closed_shell)

    def amplitudes(real=False):
        singles = _sample(rng, (nvir, nocc), real)
        doubles = _sample(rng, (nvir, nvir, nocc, nocc), real)
        return singles, _pairs(doubles, closed_shell)

    t = amplitudes(real)
    left, right = ((_sample(rng, ()), *amplitudes()) for _ in range(2))
    if case == "ground-to-excited":
        left = (1, *left[1:])
        r0 = -(oracle.bra(left) @ oracle.ket((0, *right[1:])))
        right = (r0, *right[1:])
    elif case == "excited-to-ground":
        left = (0, *left[1:])
        right = (1, np.zeros_like(t[0]), np.zeros_like(t[1]))
    overlap = oracle.bra(left) @ oracle.ket(right)
    if case in ("mixed", "complex"):
        assert abs(overlap.imag) > 1e-4
    else:
        assert abs(overlap) < 1e-14

    for x in (h, interaction, b, *t, *left[1:], *right[1:]):
        x.setflags(write=False)

    hbar = oracle.transform(oracle.operator(h, interaction), *t)
    bbar = oracle.transform(oracle.operator(b), *t)
    _check_blocks(
        kernel.compute_sigma_l(h, interaction, *t, *left), oracle.sigma_l(hbar, left)
    )
    _check_blocks(
        kernel.compute_sigma_r(h, interaction, *t, *right), oracle.sigma_r(hbar, right)
    )
    _check_blocks(
        kernel.compute_one_body_sigma_l(b, *t, *left), oracle.sigma_l(bbar, left)
    )
    _check_blocks(
        kernel.compute_one_body_sigma_r(b, *t, *right), oracle.sigma_r(bbar, right)
    )
    _check_densities(kernel, oracle, t, left, right)
