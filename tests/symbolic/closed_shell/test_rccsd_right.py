"""Check closed-shell coupled-cluster right equations against spin-orbital kernels."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs, ccsd
from manybody_lib.symbolic.closed_shell import (
    FOCK,
    RCCSD_T1,
    RCCSD_T2,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    Expression,
    Term,
    derive_rccsd_right,
    occupied,
    virtual,
)
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _evaluate_component,
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)


def test_rccsd_total_energy_expression():
    a, b = (virtual(label, dummy=True) for label in "ab")
    i, j = (occupied(label, dummy=True) for label in "ij")
    t1, t2 = RCCSD_T1(a, i), RCCSD_T2(a, b, i, j)
    other_t1 = RCCSD_T1(b, j)
    direct = TWO_ELECTRON(i, j, a, b)
    exchange = TWO_ELECTRON(i, j, b, a)
    expected = Expression.from_terms(
        (
            Term(factors=(REFERENCE_ENERGY(),)),
            Term(2, factors=(FOCK(i, a), t1)),
            Term(2, factors=(direct, t2)),
            Term(-1, factors=(exchange, t2)),
            Term(2, factors=(direct, t1, other_t1)),
            Term(-1, factors=(exchange, t1, other_t1)),
        )
    )
    assert derive_rccsd_right().energy == expected


@pytest.mark.parametrize(
    "method,spin_kernel,ranks",
    [("ccsd", ccsd, (1, 2)), ("ccs", ccs, (1,)), ("ccd", ccd, (2,))],
    ids=("ccsd", "ccs", "ccd"),
)
def test_right_equations_against_spin_orbital_kernels(method, spin_kernel, ranks):
    rng = np.random.default_rng(4202)
    nocc, nvir = 2, 3
    norb = nocc + nvir

    def complex_sample(shape):
        return 0.2 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    # With only simultaneous pair symmetry, the trial probes arbitrary
    # complex noncanonical f/u, including both orientations of mixed blocks.
    f = complex_sample((norb, norb))
    u = complex_sample((norb,) * 4)
    u = (u + u.transpose(1, 0, 3, 2)) / 2
    t1 = complex_sample((nvir, nocc))
    t2 = complex_sample((nvir, nvir, nocc, nocc))
    t2 = (t2 + t2.transpose(1, 0, 3, 2)) / 2
    e_ref = 0.4 - 0.3j

    # The CI test evaluator expects full orbital indexing for new symbols.
    o, v = slice(0, nocc), slice(nocc, norb)
    singles = np.zeros((norb,) * 2, dtype=complex)
    doubles = np.zeros((norb,) * 4, dtype=complex)
    singles[v, o], doubles[v, v, o, o] = t1, t2
    arrays = {
        REFERENCE_ENERGY: e_ref,
        FOCK: f,
        TWO_ELECTRON: u,
        RCCSD_T1: singles,
        RCCSD_T2: doubles,
    }
    equations = derive_rccsd_right(method)
    f_spin, v_spin = _spin_fock(f), _spin_interaction(u)
    spin_amplitudes = (_spin_singles(t1), _spin_doubles(t2))
    args = (f_spin, v_spin, *(spin_amplitudes[rank - 1] for rank in ranks))
    expected_energy = e_ref + spin_kernel.compute_correlation_energy(*args)
    energy = _evaluate_component(equations.energy, (), arrays, nocc, nvir)
    np.testing.assert_allclose(energy, expected_energy, atol=1e-12, rtol=1e-12)

    spin_residuals = spin_kernel.compute_rhs_t(*args)
    if len(ranks) == 1:
        spin_residuals = (spin_residuals,)
    by_rank = dict(zip(ranks, spin_residuals, strict=True))
    a, b = map(virtual, "ab")
    i, j = map(occupied, "ij")
    alpha, beta = slice(None, None, 2), slice(1, None, 2)
    for rank, expression, external, spin_block in (
        (1, equations.singles, (a, i), (alpha, alpha)),
        (2, equations.doubles, (a, b, i, j), (alpha, beta, alpha, beta)),
    ):
        if rank not in ranks:
            assert expression is None
            continue
        actual = _evaluate_component(expression, external, arrays, nocc, nvir)
        # The opposite-spin doubles component equals the HJO-projected
        # spatial residual, including for repeated spatial labels.
        expected = by_rank[rank][spin_block]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
