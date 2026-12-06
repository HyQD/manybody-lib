"""Check fixed-orbital RCCSD densities by independent spin summation."""

import numpy as np

from manybody_lib.coupled_cluster.spin_orbital import ccsd
from manybody_lib.symbolic.closed_shell import (
    Delta,
    Expression,
    OrbitalSpace,
    RCCSD_LAMBDA1,
    RCCSD_LAMBDA2,
    Tensor,
    Term,
    derive_rccsd_rdms,
)
from manybody_lib.symbolic.closed_shell.equations.rccsd_rdms import (
    _rdm_from_integral_derivatives,
)
from tests.symbolic.closed_shell.test_ci_sigma_generation import (
    _evaluate_component,
    _spin_doubles,
    _spin_fock,
    _spin_interaction,
    _spin_singles,
)
from tests.symbolic.closed_shell.test_rccsd_left import _symbolic_arrays, trial


def test_rccsd_rdms_against_spin_orbital_kernels(trial):
    _, f, u, t1, t2, l1, l2 = trial
    nvir, nocc = t1.shape
    norb = nocc + nvir
    arrays = _symbolic_arrays(trial)
    l2_operator = l2 / 3 + l2.swapaxes(0, 1) / 6
    t_spin = (_spin_singles(t1), _spin_doubles(t2))
    l_spin = (_spin_singles(l1.T / 2), _spin_doubles(l2_operator.transpose(2, 3, 0, 1)))
    spin_one = ccsd.compute_one_rdm(*t_spin, *l_spin).reshape((norb, 2) * 2)
    spin_two = ccsd.compute_two_rdm(*t_spin, *l_spin).reshape((norb, 2) * 4)
    expected_one = np.einsum("pxqx->pq", spin_one)
    expected_two = np.einsum("pxqyrxsy->pqrs", spin_two)
    # The trial exercises distinct creator/annihilator orientations.
    assert not np.allclose(expected_one, expected_one.conj().T)
    assert not np.allclose(expected_two, expected_two.conj().transpose(2, 3, 0, 1))

    one = np.full_like(expected_one, np.nan)
    two = np.full_like(expected_two, np.nan)
    o, v = slice(0, nocc), slice(nocc, norb)
    slices = {OrbitalSpace.OCCUPIED: o, OrbitalSpace.VIRTUAL: v}
    equations = derive_rccsd_rdms()
    for block in equations.one_body:
        slots = tuple(slices[index.space] for index in block.indices)
        one[slots] = _evaluate_component(
            block.expression, block.indices, arrays, nocc, nvir
        )
    for block in equations.two_body:
        p, q, r, s = (slices[index.space] for index in block.indices)
        values = _evaluate_component(
            block.expression, block.indices, arrays, nocc, nvir
        )
        two[p, q, r, s] = values
        if (p, q, r, s) != (q, p, s, r):
            two[q, p, s, r] = values.transpose(1, 0, 3, 2)

    np.testing.assert_allclose(one, expected_one, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(two, expected_two, atol=1e-12, rtol=1e-12)
    nelectrons = 2 * nocc
    np.testing.assert_allclose(np.trace(one), nelectrons, atol=1e-12)
    np.testing.assert_allclose(
        np.einsum("pqpq->", two), nelectrons * (nelectrons - 1), atol=1e-12
    )
    np.testing.assert_allclose(
        np.einsum("pqrq->pr", two), (nelectrons - 1) * one, atol=1e-12
    )

    h = (
        f
        - 2 * np.einsum("piqi->pq", u[:, o, :, o])
        + np.einsum("piiq->pq", u[:, o, o, :])
    )
    occupied_u = u[o, o, o, o]
    e_ref = 2 * np.trace(h[o, o]) + 2 * np.einsum("ijij->", occupied_u)
    e_ref -= np.einsum("ijji->", occupied_u)
    args = (_spin_fock(f), _spin_interaction(u), *t_spin)
    right1, right2 = ccsd.compute_rhs_t(*args)
    lagrangian = e_ref + ccsd.compute_correlation_energy(*args)
    lagrangian += np.sum(l_spin[0] * right1) + 0.25 * np.sum(l_spin[1] * right2)
    density_energy = np.einsum("pq,pq->", h, one) + 0.5 * np.einsum(
        "pqrs,pqrs->", u, two
    )
    np.testing.assert_allclose(density_energy, lagrangian, atol=1e-12, rtol=1e-12)


def test_rccsd_density_blocks_match_bare_integral_derivatives():
    densities = derive_rccsd_rdms()
    assert len(densities.one_body) == 4
    assert len(densities.two_body) == 10
    for block in (*densities.one_body, *densities.two_body):
        assert block.expression
        from_integrals = _rdm_from_integral_derivatives(block.indices)
        assert block.expression == from_integrals, block.label


def test_rccsd_density_reference_and_multiplier_blocks():
    densities = derive_rccsd_rdms()
    for block in (*densities.one_body, *densities.two_body):
        reference = Expression.from_terms(
            term
            for term in block.expression
            if all(not isinstance(factor, Tensor) for factor in term.factors)
        )
        if block.label == r"\gamma^{j}_{i}":
            i, j = block.indices
            expected = Expression.from_terms((Term(2, factors=(Delta(i, j),)),))
        elif block.label == r"\Gamma^{kl}_{ij}":
            i, j, k, l = block.indices
            expected = Expression.from_terms(
                (
                    Term(4, factors=(Delta(i, k), Delta(j, l))),
                    Term(-2, factors=(Delta(i, l), Delta(j, k))),
                )
            )
        else:
            expected = Expression.zero()
        assert reference == expected, block.label

    one = next(block for block in densities.one_body if block.label == r"\gamma^{i}_{a}")
    a, i = one.indices
    assert one.expression == Expression.from_terms(
        (Term(factors=(RCCSD_LAMBDA1(i, a),)),)
    )
    two = next(block for block in densities.two_body if block.label == r"\Gamma^{ij}_{ab}")
    a, b, i, j = two.indices
    assert two.expression == Expression.from_terms(
        (Term(factors=(RCCSD_LAMBDA2(i, j, a, b),)),)
    )
