"""Verify the incremental CCSDT derivation with explicit determinant matrices."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

pytest.importorskip("sympy")

from scipy.linalg import expm
from sympy import Add, Symbol
from sympy.physics.secondquant import AntiSymmetricTensor

from manybody_lib.coupled_cluster.spin_orbital import ccsd
from symbolic_derivations.SymPy._ccsd.algebra import canonicalize
from symbolic_derivations.SymPy._ccsd.lambda_derivation import _index_groups
from symbolic_derivations.SymPy._ccsd.rdm import TWO_BODY_BLOCKS
from symbolic_derivations.SymPy._grouped_permutations import (
    compact_residual,
    expand_permutations,
)
from symbolic_derivations.SymPy.spin_orbital_ccsdt_rdms import (
    compact_density_block,
    derive_rdm_corrections,
)
from symbolic_derivations.SymPy.spin_orbital_ccsdt_residuals import (
    derive_ccsdt_residuals,
    equation_sections,
)
from tests.symbolic.determinant_matrices import SpinOrbitalSpace
from tests.symbolic.test_spin_orbital_ccsd import (
    _evaluate,
    _hamiltonian,
    _kernel_amplitudes,
    _random_complex,
)


@pytest.fixture(scope="module")
def equations():
    return derive_ccsdt_residuals()


def _index_permutations(indices):
    for order in permutations(indices):
        parity = sum(a > b for a, b in combinations(order, 2))
        yield order, (-1) ** parity


def _trial_ccsdt(space, rng):
    tensors = {}
    cluster = np.zeros((len(space.basis),) * 2, dtype=complex)
    reference = space.reference
    left = reference.astype(complex)
    projectors = {}
    for rank in (1, 2, 3):
        shape = (space.norb,) * (2 * rank)
        t, l = np.zeros(shape, dtype=complex), np.zeros(shape, dtype=complex)
        for upper, lower in product(
            combinations(space.virtual, rank), combinations(space.occupied, rank)
        ):
            t_value, l_value = _random_complex(rng, (2,))
            excitation = space.operator(upper, lower)
            projectors[upper, lower] = excitation
            cluster += t_value * excitation
            left += l_value * (excitation @ reference)
            for (vp, vs), (op, os) in product(
                _index_permutations(upper), _index_permutations(lower)
            ):
                t[vp + op] = vs * os * t_value
                l[op + vp] = vs * os * l_value
        tensors["t", rank], tensors["l", rank] = t, l
    return tensors, cluster, left, projectors


def test_ccsdt_rank_selection(equations):
    def rank_three_tensors(term):
        return {
            str(factor.symbol)
            for factor in term.atoms(AntiSymmetricTensor)
            if len(factor.upper) == 3
        }

    for label in ("t1", "t2", "l1", "l2"):
        assert all(rank_three_tensors(term) for term in Add.make_args(equations[label]))
    assert all(
        "t" not in rank_three_tensors(term) for term in Add.make_args(equations["l3"])
    )
    assert any(not rank_three_tensors(term) for term in Add.make_args(equations["t3"]))


def test_ccsdt_document_permutations_expand_exactly(equations):
    sections = equation_sections(equations)
    assert tuple(expression for _, _, expression in sections[0][1]) == (
        equations["t1"],
        equations["t2"],
    )
    for label, (_, entries) in zip(("t3", "l1", "l2", "l3"), sections[1:], strict=True):
        assert Add(*(expression for _, _, expression in entries)) == equations[label]
    for _, entries in sections:
        for _, rank, expression in entries:
            compact = compact_residual(expression, rank, canonicalize=canonicalize)
            assert expand_permutations(compact, canonicalize=canonicalize) == expression
            if rank == 3 and len(Add.make_args(expression)) > 1:
                assert len(Add.make_args(compact)) < len(Add.make_args(expression))


def test_ccsdt_density_permutations_expand_exactly():
    density = derive_rdm_corrections()
    assert density["one"]["ai"] == 0
    assert density["two"]["ab_kl"] == 0
    for block, indices in TWO_BODY_BLOCKS.items():
        expression = density["two"][block]
        compact = compact_density_block(expression, indices)
        assert expand_permutations(compact, canonicalize=canonicalize) == expression
    mixed_pairs = density["two"]["ij_cd"]
    assert len(
        Add.make_args(compact_density_block(mixed_pairs, TWO_BODY_BLOCKS["ij_cd"]))
    ) < len(Add.make_args(mixed_pairs))


def test_ccsdt_residuals_against_determinants(equations):
    rng = np.random.default_rng(823)
    nocc = nvir = 4
    space = SpinOrbitalSpace(nocc, nvir)
    hamiltonian, h, v = _hamiltonian(space, rng)
    tensors, cluster, left, projectors = _trial_ccsdt(space, rng)
    f = h + np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    tensors["f", 1], tensors["v", 2] = f, v
    t1, t2, l1, l2 = _kernel_amplitudes(tensors, nocc)
    right1, right2 = ccsd.compute_rhs_t(f, v, t1, t2)
    left1, left2 = ccsd.compute_rhs_l(f, v, t1, t2, l1, l2)

    e_ref = space.reference @ hamiltonian @ space.reference
    hbar = (
        expm(-cluster)
        @ (hamiltonian - e_ref * np.eye(len(space.basis)))
        @ expm(cluster)
    )
    right = hbar @ space.reference
    np.testing.assert_allclose(
        ccsd.compute_correlation_energy(f, v, t1, t2), right[0], atol=1e-12
    )
    residuals = {}
    for label, expression in equations.items():
        virtual, occupied = _index_groups(int(label[-1]), Symbol)
        residuals[label] = _evaluate(
            expression, tensors, virtual + occupied, nocc, nvir
        )
    for label, base in (("t1", right1), ("t2", right2), ("l1", left1), ("l2", left2)):
        residuals[label] += base

    for (upper, lower), excitation in projectors.items():
        rank = len(upper)
        indices = tuple(p - nocc for p in upper) + lower
        ket = excitation @ space.reference
        np.testing.assert_allclose(
            residuals[f"t{rank}"][indices], ket @ right, atol=1e-12
        )
        np.testing.assert_allclose(
            residuals[f"l{rank}"][indices],
            left @ (hbar @ ket - excitation @ right),
            atol=1e-12,
        )
