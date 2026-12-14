"""Full and reference-normal-ordered EOM-CCSD state and transition densities."""

import numpy as np
import pytest
from scipy.linalg import expm

from manybody_lib.symbolic.closed_shell import RCCSD_T1, RCCSD_T2
from manybody_lib.symbolic.closed_shell.equations.eom_ccsd import EOM_LEFT, EOM_RIGHT
from tests.symbolic.closed_shell.evaluate import assemble_densities
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle
from tests.symbolic.test_eom_ccsd_determinants import (
    _amplitudes,
    _check_blocks,
    _close,
    _lift_left,
    _lift_right,
    _pair,
    _vector,
)


@pytest.fixture(scope="module")
def spin_densities():
    pytest.importorskip("sympy")
    from symbolic_derivations.SymPy._ccsd.eom_rdm import derive_eom_rdms

    return derive_eom_rdms()


@pytest.fixture(scope="module")
def hjo_densities():
    from manybody_lib.symbolic.closed_shell import derive_eom_ccsd_rdms

    return derive_eom_ccsd_rdms(), derive_eom_ccsd_rdms(normal_ordered=True)


def _trial(closed_shell, direction):
    rng = np.random.default_rng(8965)
    n = 2 if closed_shell else 4
    t = _amplitudes(rng, n, n, closed_shell)
    left, right = (_vector(rng, n, n, closed_shell) for _ in range(2))
    if direction == "ground-to-excited":
        # Set r0 to cancel the excitation overlap with 1 + Lambda.
        left = (1, *_amplitudes(rng, n, n, closed_shell))
        r0 = -_pair(left, (0, *right[1:]), closed_shell)
        right = (r0, *right[1:])
    elif direction == "excited-to-ground":
        left = (0, *left[1:])
        right = (1, np.zeros_like(t[0]), np.zeros_like(t[1]))
    overlap = _pair(left, right, closed_shell)
    if direction == "general":
        assert abs(overlap.imag) > 1e-4
    else:
        _close(overlap, 0)
    return t, left, right


def _determinant_densities(t, left, right, closed_shell):
    nvir, nocc = t[0].shape
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=closed_shell)
    cluster = oracle.cluster(*t)
    bra = oracle.bra(left) @ expm(-cluster)
    ket = expm(cluster) @ oracle.ket(right)
    overlap = bra @ ket
    _close(overlap, _pair(left, right, closed_shell))

    # In either representation e_pqrs = E_pr E_qs - delta_rq E_ps.
    # Keep the entire fixed-particle sector between the two E operators.
    one = (bra @ oracle.one) @ ket
    two = np.einsum("prx,qsx->pqrs", bra @ oracle.one, oracle.one @ ket)
    two -= np.einsum("rq,ps->pqrs", np.eye(nocc + nvir), one)
    assert np.linalg.norm(one) > 1e-3 and np.linalg.norm(two) > 1e-3

    # Subtract the Wick contractions with the initial determinant. Only the
    # fully contracted terms carry the scalar overlap, which may vanish.
    d = 2 if closed_shell else 1
    occ = np.diag([1] * nocc + [0] * nvir)
    normal_one = one - d * overlap * occ
    reference = d**2 * np.einsum("pr,qs->pqrs", occ, occ)
    reference -= d * np.einsum("ps,qr->pqrs", occ, occ)
    contractions = (
        d * np.einsum("pr,qs->pqrs", occ, normal_one)
        + d * np.einsum("qs,pr->pqrs", occ, normal_one)
        - np.einsum("ps,qr->pqrs", occ, normal_one)
        - np.einsum("qr,ps->pqrs", occ, normal_one)
    )
    return (one, two), (normal_one, two - overlap * reference - contractions)


def _check_hjo(equations, t, left, right):
    nvir, nocc = t[0].shape
    arrays = {
        RCCSD_T1: t[0],
        RCCSD_T2: t[1],
        EOM_LEFT[0]: left[0],
        EOM_LEFT[1]: left[1].T,
        EOM_LEFT[2]: left[2].transpose(2, 3, 0, 1),
        **dict(zip(EOM_RIGHT, right, strict=True)),
    }
    expected = _determinant_densities(t, left, right, True)
    observed = []
    for blocks, target in zip(equations, expected, strict=True):
        pair = assemble_densities(blocks, arrays, nocc, nvir)
        _check_blocks(pair, target)
        observed.append(pair)
    return observed


def _check_spin(equations, t, left, right):
    from symbolic_derivations.SymPy._ccsd.rdm import ONE_BODY_BLOCKS, TWO_BODY_BLOCKS
    from tests.symbolic.test_spin_orbital_ccsd import _compare_blocks

    nvir, nocc = t[0].shape
    arrays = {("r0", 0): np.asarray(right[0]), ("l0", 0): np.asarray(left[0])}
    o, v = slice(nocc), slice(nocc, None)
    for name, blocks in (("t", t), ("r", right[1:]), ("l", left[1:])):
        for rank, block in enumerate(blocks, 1):
            full = np.zeros((nocc + nvir,) * (2 * rank), dtype=block.dtype)
            full[(v,) * rank + (o,) * rank] = block
            if name == "l":
                full = full.T if rank == 1 else full.transpose(2, 3, 0, 1)
            arrays[name, rank] = full

    expected = _determinant_densities(t, left, right, False)
    observed = []
    for prefix, target in zip(("", "normal_"), expected, strict=True):
        pair = tuple(
            _compare_blocks(equations[prefix + name], specs, value, arrays, nocc, nvir)
            for name, specs, value in (
                ("one", ONE_BODY_BLOCKS, target[0]),
                ("two", TWO_BODY_BLOCKS, target[1]),
            )
        )
        _check_blocks(pair, target)
        observed.append(pair)
    return observed


@pytest.mark.parametrize(
    "direction", ["general", "ground-to-excited", "excited-to-ground"]
)
@pytest.mark.parametrize("closed_shell", [False, True], ids=["spin-orbital", "hjo"])
def test_eom_densities_against_determinants(request, closed_shell, direction):
    t, left, right = _trial(closed_shell, direction)
    if closed_shell:
        results = _check_hjo(request.getfixturevalue("hjo_densities"), t, left, right)
    else:
        results = _check_spin(request.getfixturevalue("spin_densities"), t, left, right)
    (one, two), (normal_one, _) = results
    electrons = t[0].shape[1] * (2 if closed_shell else 1)
    _close(np.trace(one), electrons * _pair(left, right, closed_shell))
    _close(np.einsum("pqrq->pr", two), (electrons - 1) * one)
    _close(np.trace(normal_one), 0)


def test_eom_singlet_spin_trace(spin_densities, hjo_densities):
    t, left, right = _trial(True, "general")
    spatial = _check_hjo(hjo_densities, t, left, right)
    spin = _check_spin(
        spin_densities, _lift_right((0, *t))[1:], _lift_left(left), _lift_right(right)
    )
    for (one, two), target in zip(spin, spatial, strict=True):
        n = target[0].shape[0]
        spin_sum = (
            np.einsum("pxqx->pq", one.reshape((n, 2) * 2)),
            np.einsum("pxqyrxsy->pqrs", two.reshape((n, 2) * 4)),
        )
        _check_blocks(spin_sum, target)


def test_spin_orbital_integral_coefficients_and_ground_state(spin_densities):
    from symbolic_derivations.SymPy._ccsd.eom import derive_actions
    from symbolic_derivations.SymPy._ccsd.eom_rdm import (
        rdms_from_actions,
        verify_ground_state,
    )

    coefficients = rdms_from_actions(derive_actions("H"))
    for kind in ("one", "two"):
        assert coefficients[kind] == spin_densities[kind]
    verify_ground_state(spin_densities)


def test_hjo_integral_coefficients_and_ground_state():
    from manybody_lib.symbolic.closed_shell import verify_eom_ccsd_rdms

    verify_eom_ccsd_rdms()


def test_spin_orbital_density_permutations(spin_densities):
    from symbolic_derivations.SymPy.spin_orbital_eom_ccsd_rdms import render_block

    # The printer checks exact signed re-expansion, including reference deltas.
    for key, expression in spin_densities["two"].items():
        text = render_block(key, expression)
        if key == "ij_kl":
            assert "P(kl)" in text and r"\delta" in text
        if key == "ia_kc":
            assert "P(" not in text
        assert "P(" not in render_block(key, expression, expanded=True)


def test_hjo_density_permutations(hjo_densities):
    from symbolic_derivations.closed_shell.generate_eom_ccsd_rdms import render_block

    full, normal = hjo_densities
    for block in full.two_body:
        p, q, r, s = block.indices
        grouped = render_block(block)
        if p.space != q.space or r.space != s.space:
            assert r"\mathcal{P}" not in grouped
        assert r"\mathcal{P}" not in render_block(block, expanded=True)
    assert r"\mathcal{P}^{kl}_{ij}" in render_block(full.two_body[0])
    assert r"(\gamma_{\mathrm{N}})" in render_block(
        normal.one_body[0], normal_ordered=True
    )
