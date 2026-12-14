"""Check unshifted spin-orbital EOM-CCSD actions against two independent routes."""

import numpy as np
import pytest

pytest.importorskip("sympy")

from sympy import Float, Symbol

from symbolic_derivations.SymPy._ccsd.eom import actions_from_residuals, derive_actions
from symbolic_derivations.SymPy._ccsd.projection import derive_residuals
from symbolic_derivations.SymPy.spin_orbital_eom_ccsd import render_actions
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle
from tests.symbolic.test_eom_ccsd_determinants import (
    _amplitudes,
    _check_blocks,
    _sample,
    _symmetrize,
    _vector,
)
from tests.symbolic.test_spin_orbital_ccsd import _evaluate


@pytest.fixture(scope="module")
def actions():
    return {operator: derive_actions(operator) for operator in ("H", "B")}


@pytest.fixture(scope="module")
def residuals():
    return derive_residuals()


@pytest.mark.parametrize("operator", ["H", "B"])
def test_direct_projections_equal_residual_derivatives(actions, residuals, operator):
    projected = actions[operator]
    assert projected.keys() == {"r0", "r1", "r2", "l0", "l1", "l2"}
    assert not any(expression.has(Float) for expression in projected.values())
    assert projected == actions_from_residuals(operator, residuals)


def _evaluate_actions(equations, h, interaction, t, left, right):
    """Translate virtual-first input blocks to the Wick evaluator's full tensors."""
    nvir, nocc = t[0].shape
    norb = nocc + nvir
    o, v = slice(nocc), slice(nocc, None)
    tensors = {("r0", 0): np.asarray(right[0]), ("l0", 0): np.asarray(left[0])}
    if interaction is None:
        tensors["b", 1] = h
    else:
        f = h + np.einsum("piqi->pq", interaction[:, o, :, o])
        tensors["Eref", 0] = np.trace((h + f)[o, o]) / 2
        tensors["f", 1], tensors["v", 2] = f, interaction

    for name, blocks in (("t", t), ("r", right[1:]), ("l", left[1:])):
        for rank, block in enumerate(blocks, 1):
            full = np.zeros((norb,) * (2 * rank), dtype=block.dtype)
            full[(v,) * rank + (o,) * rank] = block
            if name == "l":
                full = full.T if rank == 1 else full.transpose(2, 3, 0, 1)
            tensors[name, rank] = full

    a, b = (Symbol(label, above_fermi=True) for label in "ab")
    i, j = (Symbol(label, below_fermi=True) for label in "ij")
    free = ((), (a, i), (a, b, i, j))
    return tuple(
        tuple(
            _evaluate(equations[f"{side}{rank}"], tensors, indices, nocc, nvir)
            for rank, indices in enumerate(free)
        )
        for side in ("r", "l")
    )


@pytest.mark.parametrize("operator", ["H", "B"])
def test_all_projections_against_full_determinants(actions, operator):
    # Four particles and four holes allow intermediate quadruple excitations.
    # Only pair antisymmetry is imposed, so a hidden adjoint changes the answer.
    nocc = nvir = 4
    norb = nocc + nvir
    oracle = EOMCCSDOracle(nocc, nvir, closed_shell=False)
    rng = np.random.default_rng(6971)
    h = _sample(rng, (norb, norb))
    interaction = None
    if operator == "H":
        interaction = _symmetrize(_sample(rng, (norb,) * 4), closed_shell=False)
    t = _amplitudes(rng, nocc, nvir, closed_shell=False)
    left, right = (_vector(rng, nocc, nvir, closed_shell=False) for _ in range(2))

    transformed = oracle.transform(oracle.operator(h, interaction), *t)
    reference = (1, np.zeros_like(t[0]), np.zeros_like(t[1]))
    _, omega1, omega2 = oracle.sigma_r(transformed, reference)
    assert np.linalg.norm(omega1) > 1e-3 and np.linalg.norm(omega2) > 1e-3
    sigma_r, sigma_l = _evaluate_actions(
        actions[operator], h, interaction, t, left, right
    )
    _check_blocks(sigma_r, oracle.sigma_r(transformed, right))
    _check_blocks(sigma_l, oracle.sigma_l(transformed, left))


def test_driven_singles_product_and_transpose_at_zero_overlap(actions):
    # At T=0 use B = c*N/2 + d*X_1^3 in the two-electron sector. The field
    # commutes with R1, so the entire doubles signal comes from R1 Omega1.
    c, d = 0.31 - 0.23j, -0.14 + 0.45j
    r0, r, l = 0.18j, -0.7 + 0.4j, 0.6 + 0.8j
    field = c * np.eye(4) / 2
    field[3, 1] = d
    single = np.zeros((2, 2))
    single[0, 0] = 1
    pair = np.zeros((2,) * 4)
    pair[0, 1, 0, 1] = 1
    pair = _symmetrize(pair, closed_shell=False)
    t = np.zeros_like(single), np.zeros_like(pair)
    right = (r0, r * single, t[1])
    left = (0, t[0], l * pair)
    sigma_r, sigma_l = _evaluate_actions(actions["B"], field, None, t, left, right)
    _check_blocks(sigma_r, (c * r0, c * r * single + r0 * field[2:, :2], d * r * pair))
    _check_blocks(sigma_l, (0, d * l * single, c * l * pair))


@pytest.mark.parametrize("operator", ["H", "B"])
def test_latex_covers_both_sides_and_all_ranks(actions, operator):
    # Compaction expands and canonicalizes each signed orbit as a safety check.
    compact = render_actions(operator, actions[operator])
    expanded = render_actions(operator, actions[operator], expanded=True)
    assert "P(ab)P(ij)" in compact
    assert "P(ab)" not in expanded and "P(ij)" not in expanded
    for output in (compact, expanded):
        assert output.count(r"\begin{align}") == output.count(r"\end{align}") == 2
        for side in ("R", "L"):
            assert output.count(rf"(\sigma^{{{side}}}_{{{operator}}})") == 3
        assert "r_0" in output and "l_0" in output
        assert (r"E_{\mathrm{ref}}" in output) == (operator == "H")
        if operator == "B":
            assert "b_{kk}" in output
