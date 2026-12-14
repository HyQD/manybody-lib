"""Compare every numerical EOM-CCSD block with the symbolic projections."""

import numpy as np
import pytest

pytest.importorskip("sympy")

from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital import eom_ccsd as spin
from manybody_lib.symbolic.closed_shell import derive_eom_ccsd, derive_eom_ccsd_rdms
from symbolic_derivations.SymPy._ccsd.eom import derive_actions
from symbolic_derivations.SymPy._ccsd.eom_rdm import derive_eom_rdms
from tests.symbolic.closed_shell.test_eom_ccsd import _evaluate_hjo
from tests.symbolic.test_eom_ccsd_determinants import (
    _amplitudes,
    _check_blocks,
    _close,
    _pair,
    _sample,
    _symmetrize,
    _vector,
)
from tests.symbolic.test_eom_ccsd_rdms import _check_hjo, _check_spin
from tests.symbolic.test_spin_orbital_eom_ccsd import _evaluate_actions


@pytest.fixture(params=(spin, hjo), ids=("spin-orbital", "hjo"))
def trial(request):
    # Unequal spaces expose accidental exchanges of occupied and virtual axes.
    closed_shell = request.param is hjo
    nocc, nvir = (2, 3) if closed_shell else (3, 2)
    rng = np.random.default_rng(8431)
    t = _amplitudes(rng, nocc, nvir, closed_shell)
    left, right = (_vector(rng, nocc, nvir, closed_shell) for _ in range(2))
    return request.param, t, left, right


@pytest.mark.parametrize("operator", ["H", "B"])
def test_actions_against_symbolic_projections(trial, operator):
    eom, t, left, right = trial
    rng = np.random.default_rng(7219)
    norb = sum(t[0].shape)
    h = _sample(rng, (norb, norb))
    interaction = None
    if operator == "H":
        interaction = _symmetrize(_sample(rng, (norb,) * 4), eom is hjo)
        sigma_r = eom.compute_sigma_r(h, interaction, *t, *right)
        sigma_l = eom.compute_sigma_l(h, interaction, *t, *left)
    else:
        sigma_r = eom.compute_one_body_sigma_r(h, *t, *right)
        sigma_l = eom.compute_one_body_sigma_l(h, *t, *left)

    inputs = h, interaction, t, left, right
    if eom is hjo:
        expected = _evaluate_hjo(derive_eom_ccsd(operator), *inputs)
    else:
        expected = _evaluate_actions(derive_actions(operator), *inputs)
    _check_blocks(sigma_r, expected[0])
    _check_blocks(sigma_l, expected[1])


def test_densities_against_symbolic_projections(trial):
    eom, t, left, right = trial
    _close(eom.compute_overlap(*left, *right), _pair(left, right, eom is hjo))
    if eom is hjo:
        equations = derive_eom_ccsd_rdms(), derive_eom_ccsd_rdms(normal_ordered=True)
        expected = _check_hjo(equations, t, left, right)
    else:
        expected = _check_spin(derive_eom_rdms(), t, left, right)

    for normal, target in zip((False, True), expected, strict=True):
        one = eom.compute_one_rdm(*t, *left, *right, normal_ordered=normal)
        two = eom.compute_two_rdm(*t, *left, *right, normal_ordered=normal)
        _check_blocks((one, two), target)
