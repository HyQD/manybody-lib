"""Check the closed-shell left equations and their doubles metric numerically."""

from itertools import product
from math import factorial

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs, ccsd
from manybody_lib.symbolic.closed_shell import (
    FOCK,
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    RCCSD_T1,
    RCCSD_T2,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    derive_rccsd_left,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.coupled_cluster import (
    _project_rccsd_left_commutator,
)
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _evaluate_component,
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)


def _sample(rng, shape):
    return 0.2 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _pair_symmetrize(array):
    return (array + array.transpose(1, 0, 3, 2)) / 2


@pytest.fixture(scope="module")
def trial():
    rng = np.random.default_rng(1862)
    nocc, nvir = 2, 3
    norb = nocc + nvir
    # The axes of f and the creation/annihilation pairs of u need not be
    # Hermitian. This detects conjugation and transpose errors separately.
    f = _sample(rng, (norb, norb))
    u = _pair_symmetrize(_sample(rng, (norb,) * 4))
    t1 = _sample(rng, (nvir, nocc))
    t2 = _pair_symmetrize(_sample(rng, (nvir, nvir, nocc, nocc)))
    l1 = _sample(rng, (nocc, nvir))
    l2 = _pair_symmetrize(_sample(rng, (nocc, nocc, nvir, nvir)))
    return 0.4 - 0.3j, f, u, t1, t2, l1, l2


def _symbolic_arrays(trial):
    e_ref, f, u, t1, t2, l1, l2 = trial
    nvir, nocc = t1.shape
    norb = nocc + nvir
    o, v = slice(0, nocc), slice(nocc, norb)
    arrays = {REFERENCE_ENERGY: e_ref, FOCK: f, TWO_ELECTRON: u}
    # The shared evaluator uses global indexing for the RCCSD symbols.
    for symbol, block, slots in (
        (RCCSD_T1, t1, (v, o)),
        (RCCSD_T2, t2, (v, v, o, o)),
        (RCCSD_LAMBDA1, l1, (o, v)),
        (RCCSD_LAMBDA2, l2, (o, o, v, v)),
    ):
        tensor = np.zeros((norb,) * block.ndim, dtype=block.dtype)
        tensor[slots] = block
        arrays[symbol] = tensor
    return arrays


def _evaluate_left(equations, arrays, nocc, nvir):
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    return tuple(
        (
            None
            if expression is None
            else _evaluate_component(expression, external, arrays, nocc, nvir)
        )
        for expression, external in (
            (equations.singles, (i, a)),
            (equations.doubles, (i, j, a, b)),
        )
    )


def _spatial_left_singles(spin):
    return (spin[::2, ::2] + spin[1::2, 1::2]).T


def _spatial_left_doubles(spin):
    # Spin trace of the SO gradient with the spatial doubles metric 1/2.
    spin_sum = sum(
        spin[sigma::2, tau::2, sigma::2, tau::2]
        for sigma, tau in product(range(2), repeat=2)
    )
    return spin_sum.transpose(2, 3, 0, 1)


@pytest.mark.parametrize(("method", "ranks"), (("ccsd", (1, 2)), ("ccs", (1,)), ("ccd", (2,))))
def test_left_derivatives_match_projected_commutators(method, ranks):
    equations = derive_rccsd_left(method)
    for rank in ranks:
        expected = equations.singles if rank == 1 else equations.doubles
        assert _project_rccsd_left_commutator(rank, method) == expected


@pytest.mark.parametrize(
    "method,spin_kernel,ranks",
    [("ccsd", ccsd, (1, 2)), ("ccs", ccs, (1,)), ("ccd", ccd, (2,))],
    ids=("ccsd", "ccs", "ccd"),
)
def test_left_equations_against_spin_orbital_kernels(trial, method, spin_kernel, ranks):
    e_ref, f, u, t1, t2, l1, l2 = trial
    nvir, nocc = t1.shape
    f_spin, u_spin = _spin_fock(f), _spin_interaction(u)
    t_spin = (_spin_singles(t1), _spin_doubles(t2))
    # Convert coefficients in the dual HJO basis to ordinary spin-free
    # operator coefficients before embedding and antisymmetrizing.
    l2_operator = l2 / 3 + l2.swapaxes(0, 1) / 6
    l_spin = (_spin_singles(l1.T / 2), _spin_doubles(l2_operator.transpose(2, 3, 0, 1)))
    t_active = tuple(t_spin[rank - 1] for rank in ranks)
    l_active = tuple(l_spin[rank - 1] for rank in ranks)
    right = spin_kernel.compute_rhs_t(f_spin, u_spin, *t_active)
    left = spin_kernel.compute_rhs_l(f_spin, u_spin, *t_active, *l_active)
    if len(ranks) == 1:
        right, left = (right,), (left,)

    expected_lagrangian = e_ref + spin_kernel.compute_correlation_energy(
        f_spin, u_spin, *t_active
    )
    expected_lagrangian += sum(
        np.sum(multiplier * residual) / factorial(rank) ** 2
        for rank, multiplier, residual in zip(ranks, l_active, right, strict=True)
    )
    equations = derive_rccsd_left(method)
    arrays = _symbolic_arrays(trial)
    numeric_lagrangian = _evaluate_component(
        equations.lagrangian, (), arrays, nocc, nvir
    )
    np.testing.assert_allclose(
        numeric_lagrangian, expected_lagrangian, atol=1e-12, rtol=1e-12
    )

    expected = dict(zip(ranks, left, strict=True))
    for rank, (observed, project) in enumerate(
        zip(
            _evaluate_left(equations, arrays, nocc, nvir),
            (_spatial_left_singles, _spatial_left_doubles),
            strict=True,
        ),
        start=1,
    ):
        if rank in ranks:
            np.testing.assert_allclose(
                observed, project(expected[rank]), atol=1e-12, rtol=1e-12
            )
        else:
            assert observed is None


def test_rccsd_left_differentiates_lagrangian(trial):
    e_ref, f, u, t1, t2, l1, l2 = trial
    nvir, nocc = t1.shape
    equations = derive_rccsd_left("ccsd")
    observed1, observed2 = _evaluate_left(
        equations, _symbolic_arrays(trial), nocc, nvir
    )
    f_spin, u_spin = _spin_fock(f), _spin_interaction(u)

    def lagrangian(singles, doubles):
        args = (f_spin, u_spin, _spin_singles(singles), _spin_doubles(doubles))
        r1, r2 = ccsd.compute_rhs_t(*args)
        energy = e_ref + ccsd.compute_correlation_energy(*args)
        energy += np.einsum("ia,ai->", l1, r1[::2, ::2])
        energy += 0.5 * np.einsum("ijab,abij->", l2, r2[::2, 1::2, ::2, 1::2])
        return energy

    rng = np.random.default_rng(8612)
    t1_step = _sample(rng, t1.shape)
    t2_step = _pair_symmetrize(_sample(rng, t2.shape))
    repeated_pair_step = np.zeros_like(t2)
    repeated_pair_step[0, 0, 0, 0] = 0.3 - 0.2j
    for dt1, dt2 in ((t1_step, t2_step), (np.zeros_like(t1), repeated_pair_step)):
        exact = np.einsum("ia,ai->", observed1, dt1) + 0.5 * np.einsum(
            "ijab,abij->", observed2, dt2
        )

        def central(step):
            plus = lagrangian(t1 + step * dt1, t2 + step * dt2)
            minus = lagrangian(t1 - step * dt1, t2 - step * dt2)
            return (plus - minus) / (2 * step)

        # A directional RCCSD Lagrangian is at most quartic. Richardson
        # extrapolation removes the cubic contribution to the central slope.
        approximation = (4 * central(5e-4) - central(1e-3)) / 3
        np.testing.assert_allclose(approximation, exact, atol=2e-10, rtol=2e-10)
