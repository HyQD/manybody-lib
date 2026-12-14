"""Check the native HJO EOM actions in determinant and spin-orbital coordinates."""

import numpy as np
import pytest

from manybody_lib.symbolic.closed_shell import (
    FOCK,
    RCCSD_T1,
    RCCSD_T2,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    derive_eom_ccsd,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.eom_ccsd import (
    EOM_FIELD,
    EOM_LEFT,
    EOM_RIGHT,
    verify_eom_ccsd_transpose,
)
from symbolic_derivations.closed_shell.generate_eom_ccsd import render_actions
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _evaluate_component,
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)
from tests.symbolic.eom_ccsd_oracle import EOMCCSDOracle
from tests.symbolic.test_eom_ccsd_determinants import (
    _amplitudes,
    _check_blocks,
    _close,
    _lift_left,
    _lift_right,
    _pair,
    _sample,
    _symmetrize,
    _vector,
)


def _evaluate_hjo(actions, h, u, t, left, right):
    nvir, nocc = t[0].shape
    norb = nocc + nvir
    o, v = slice(nocc), slice(nocc, None)
    arrays = {EOM_RIGHT[0]: right[0], EOM_LEFT[0]: left[0]}
    if u is None:
        arrays[EOM_FIELD] = h
    else:
        direct = np.einsum("piqi->pq", u[:, o, :, o])
        exchange = np.einsum("piiq->pq", u[:, o, o, :])
        f = h + 2 * direct - exchange
        arrays[FOCK], arrays[TWO_ELECTRON] = f, u
        arrays[REFERENCE_ENERGY] = np.trace((h + f)[o, o])

    # The symbolic evaluator indexes full orbitals. Left symbols put the
    # occupied indices first, while the external arrays are virtual-first.
    for symbols, blocks in (
        ((RCCSD_T1, RCCSD_T2), t),
        (EOM_RIGHT[1:], right[1:]),
        (EOM_LEFT[1:], left[1:]),
    ):
        for rank, (symbol, block) in enumerate(zip(symbols, blocks, strict=True), 1):
            full = np.zeros((norb,) * (2 * rank), dtype=block.dtype)
            full[(v,) * rank + (o,) * rank] = block
            if symbol in EOM_LEFT:
                full = full.T if rank == 1 else full.transpose(2, 3, 0, 1)
            arrays[symbol] = full

    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    free = ((), (a, i), (a, b, i, j))
    return tuple(
        tuple(
            _evaluate_component(actions[f"{side}{rank}"], indices, arrays, nocc, nvir)
            for rank, indices in enumerate(free)
        )
        for side in ("r", "l")
    )


@pytest.fixture(scope="module", params=("H", "B"))
def trial(request):
    # Both coincident and distinct pairs occur. Impose only electron
    # exchange symmetry to expose accidental conjugations on either side.
    rng = np.random.default_rng(3085)
    h = _sample(rng, (4, 4))
    u = None
    if request.param == "H":
        u = _symmetrize(_sample(rng, (4,) * 4), closed_shell=True)
    t = _amplitudes(rng, 2, 2, closed_shell=True)
    left, right = (_vector(rng, 2, 2, closed_shell=True) for _ in range(2))
    inputs = h, u, t, left, right
    return request.param, inputs, _evaluate_hjo(derive_eom_ccsd(request.param), *inputs)


def test_hjo_actions_against_full_determinants(trial):
    _, (h, u, t, left, right), (sigma_r, sigma_l) = trial
    oracle = EOMCCSDOracle(2, 2, closed_shell=True)
    transformed = oracle.transform(oracle.operator(h, u), *t)
    reference = (1, np.zeros_like(t[0]), np.zeros_like(t[1]))
    _, omega1, omega2 = oracle.sigma_r(transformed, reference)
    assert np.linalg.norm(omega1) > 1e-3 and np.linalg.norm(omega2) > 1e-3
    _check_blocks(sigma_r, oracle.sigma_r(transformed, right))
    _check_blocks(sigma_l, oracle.sigma_l(transformed, left))
    exact = oracle.bra(left) @ transformed @ oracle.ket(right)
    _close(_pair(left, sigma_r, True), exact)
    _close(_pair(sigma_l, right, True), exact)


def test_hjo_actions_against_spin_orbital_derivation(trial):
    pytest.importorskip("sympy")
    from symbolic_derivations.SymPy._ccsd.eom import derive_actions
    from tests.symbolic.test_spin_orbital_eom_ccsd import _evaluate_actions

    operator, (h, u, t, left, right), (sigma_r, sigma_l) = trial
    spin_r, spin_l = _evaluate_actions(
        derive_actions(operator),
        _spin_fock(h),
        None if u is None else _spin_interaction(u),
        (_spin_singles(t[0]), _spin_doubles(t[1])),
        _lift_left(left),
        _lift_right(right),
    )
    # Check every signed component, including the unchanged reference slots.
    _check_blocks(spin_r, _lift_right(sigma_r))
    _check_blocks(spin_l, _lift_left(sigma_l))


def test_zero_overlap_repeated_pair_in_a_field():
    # In the two-electron sector B = c*N/2 + d*E^a_i. The scalar c survives
    # on both sides. The repeated pair has ordered-index weight one half.
    c, d = 0.23 - 0.41j, -0.7 + 0.2j
    r, l = 0.5 + 0.3j, -0.8 + 0.6j
    b = np.array([[c / 2, 0], [d, c / 2]])
    z1, z2 = np.zeros((1, 1)), np.zeros((1,) * 4)
    right, left = (0, z1 + r, z2), (0, z1, z2 + l)
    sigma_r, sigma_l = _evaluate_hjo(
        derive_eom_ccsd("B"), b, None, (z1, z2), left, right
    )
    _close(_pair(left, right, True), 0)
    _check_blocks(sigma_r, (0, z1 + c * r, z2 + 2 * d * r))
    _check_blocks(sigma_l, (0, z1 + d * l, z2 + c * l))
    _close(_pair(left, sigma_r, True), d * l * r)
    _close(_pair(sigma_l, right, True), d * l * r)


@pytest.mark.parametrize("operator", ["H", "B"])
def test_exact_hjo_transpose(operator):
    verify_eom_ccsd_transpose(derive_eom_ccsd(operator))


@pytest.mark.parametrize("operator", ["H", "B"])
def test_latex_preserves_bare_integrals_and_uses_column_sums(operator):
    actions = derive_eom_ccsd(operator)
    # Both presentation steps check their own exact re-expansion.
    grouped = render_actions(operator, actions)
    expanded = render_actions(operator, actions, expanded=True)
    assert r"\mathcal{P}^{ab}_{ij}" in grouped
    assert r"\mathcal{P}" not in expanded
    assert (r"\ell" in grouped) == (operator == "H")
    assert r"\ell" not in expanded
    for text in (grouped, expanded):
        assert text.count(r"\begin{align}") == text.count(r"\end{align}") == 6
        assert "r_0" in text and "l_0" in text
        for side in ("R", "L"):
            assert text.count(rf"(\sigma^{{{side}}}_{{{operator}}})") == 3
        assert r"\widetilde" not in text
