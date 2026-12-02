"""Check the CCSD Wick derivation against the reference and determinant algebra."""

from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("sympy")

from scipy.linalg import expm
from sympy import Add, KroneckerDelta, Symbol
from sympy.physics.secondquant import AntiSymmetricTensor

from manybody_lib.coupled_cluster.spin_orbital import ccsd
from symbolic_derivations.SymPy._ccsd.intermediates import derive_intermediates
from symbolic_derivations.SymPy._ccsd.projection import derive_residuals
from symbolic_derivations.SymPy._ccsd.rdm import (
    ONE_BODY_BLOCKS,
    TWO_BODY_BLOCKS,
    derive_rdms,
)
from symbolic_derivations.SymPy._ccsd.reference import (
    reference_equations,
    reference_intermediates,
    reference_rdms,
)
from tests.symbolic.closed_shell.determinant_oracle import apply_fermion_sequence


@pytest.fixture(scope="module")
def equations():
    return derive_residuals()


def test_residuals_against_gauss_stanton(equations):
    assert equations == reference_equations()
    assert derive_intermediates() == reference_intermediates()


def _orbital_slice(index, nocc):
    return slice(nocc, None) if index.assumptions0.get("above_fermi") else slice(nocc)


def _evaluate(expression, tensors, free, nocc, nvir):
    indices = set(free) | expression.atoms(Symbol)
    labels = {index: label for label, index in enumerate(indices)}
    output = [labels[index] for index in free]
    shape = tuple(
        nvir if index.assumptions0.get("above_fermi") else nocc for index in free
    )
    result = np.zeros(shape, dtype=complex)
    delta = np.eye(nocc + nvir)
    for term in Add.make_args(expression):
        coefficient, factors = term.as_coeff_mul()
        operands = []
        for factor in factors:
            tensor, power = factor.as_base_exp()
            if isinstance(tensor, KroneckerDelta):
                indices = tensor.args
                values = delta
            else:
                assert isinstance(tensor, AntiSymmetricTensor)
                indices = (*tensor.upper, *tensor.lower)
                values = tensors[str(tensor.symbol), len(tensor.upper)]
            slices = tuple(_orbital_slice(index, nocc) for index in indices)
            operands.extend(
                [values[slices], [labels[index] for index in indices]] * int(power)
            )
        contracted = np.einsum(*operands, output, optimize=True) if operands else 1
        result += float(coefficient) * contracted
    return result


class _DeterminantSpace:
    def __init__(self, nocc, nvir):
        self.occupied = range(nocc)
        self.virtual = range(nocc, nocc + nvir)
        self.norb = nocc + nvir
        self.basis = [
            sum(1 << p for p in orbitals)
            for orbitals in combinations(range(self.norb), nocc)
        ]
        self.rows = {determinant: row for row, determinant in enumerate(self.basis)}
        self.reference = np.zeros(len(self.basis))
        self.reference[0] = 1

    def operator(self, upper, lower):
        sequence = tuple(("create", p) for p in upper) + tuple(
            ("annihilate", p) for p in reversed(lower)
        )
        matrix = np.zeros((len(self.basis), len(self.basis)))
        for column, determinant in enumerate(self.basis):
            for target, phase in apply_fermion_sequence(
                {determinant: 1}, sequence
            ).items():
                matrix[self.rows[target], column] = phase.real
        return matrix


def _random_complex(rng, shape):
    return 0.1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _antisymmetrize(values):
    values = values - values.swapaxes(0, 1)
    return values - values.swapaxes(2, 3)


def _trial_ccsd(space, rng):
    tensors = {}
    reference = space.reference
    left = reference.astype(complex)
    cluster = np.zeros((len(reference), len(reference)), dtype=complex)
    projectors = {}
    for rank in (1, 2):
        shape = (space.norb,) * (2 * rank)
        t, l = (_random_complex(rng, shape) for _ in range(2))
        if rank == 2:
            t, l = _antisymmetrize(t), _antisymmetrize(l)
        tensors["t", rank] = t
        tensors["l", rank] = l
        for upper in combinations(space.virtual, rank):
            for lower in combinations(space.occupied, rank):
                excitation = space.operator(upper, lower)
                projectors[upper, lower] = excitation
                cluster += t[upper + lower] * excitation
                left += l[lower + upper] * (excitation @ reference)
    return tensors, cluster, left, projectors


def _hamiltonian(space, rng):
    n = space.norb
    h = _random_complex(rng, (n, n))
    h += h.T.conj()
    v = _antisymmetrize(_random_complex(rng, (n, n, n, n)))
    v += v.transpose(2, 3, 0, 1).conj()
    matrix = np.zeros((len(space.basis), len(space.basis)), dtype=complex)
    for p in range(n):
        for q in range(n):
            matrix += h[p, q] * space.operator((p,), (q,))
    pairs = list(combinations(range(n), 2))
    for upper in pairs:
        for lower in pairs:
            matrix += v[upper + lower] * space.operator(upper, lower)
    return matrix, h, v


def _kernel_amplitudes(tensors, nocc):
    occupied, virtual = slice(0, nocc), slice(nocc, None)
    return (
        tensors["t", 1][virtual, occupied],
        tensors["t", 2][virtual, virtual, occupied, occupied],
        tensors["l", 1][occupied, virtual].T,
        tensors["l", 2][occupied, occupied, virtual, virtual].transpose(2, 3, 0, 1),
    )


def test_residuals_against_determinants(equations):
    # Arbitrary trial amplitudes exercise the off-shell left singles correction.
    rng = np.random.default_rng(708)
    nocc, nvir = 3, 4
    space = _DeterminantSpace(nocc, nvir)
    hamiltonian, h, v = _hamiltonian(space, rng)
    tensors, cluster, left, projectors = _trial_ccsd(space, rng)
    tensors["f", 1] = h + np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    tensors["v", 2] = v
    e_ref = space.reference @ hamiltonian @ space.reference
    h_normal = hamiltonian - e_ref * np.eye(len(space.basis))

    h_bar = expm(-cluster) @ h_normal @ expm(cluster)
    right = h_bar @ space.reference
    np.testing.assert_allclose(
        _evaluate(equations["energy"], tensors, (), nocc, nvir), right[0]
    )
    a, b = (Symbol(name, above_fermi=True) for name in "ab")
    i, j = (Symbol(name, below_fermi=True) for name in "ij")
    results = {
        key: _evaluate(equations[key], tensors, free, nocc, nvir)
        for key, free in (
            ("t1", (a, i)),
            ("t2", (a, b, i, j)),
            ("l1", (a, i)),
            ("l2", (a, b, i, j)),
        )
    }
    t1, t2, l1, l2 = _kernel_amplitudes(tensors, nocc)
    f = tensors["f", 1]
    np.testing.assert_allclose(
        ccsd.compute_correlation_energy(f, v, t1, t2), right[0], atol=1e-12
    )
    r1, r2 = ccsd.compute_rhs_t(f, v, t1, t2)
    s1, s2 = ccsd.compute_rhs_l(f, v, t1, t2, l1, l2)
    for key, residual in zip(("t1", "t2", "l1", "l2"), (r1, r2, s1, s2), strict=True):
        np.testing.assert_allclose(residual, results[key], atol=1e-12, err_msg=key)

    for (upper, lower), excitation in projectors.items():
        rank = len(upper)
        location = tuple(p - nocc for p in upper) + lower
        ket = excitation @ space.reference
        np.testing.assert_allclose(
            results[f"t{rank}"][location], ket @ right, atol=1e-12
        )
        gradient = left @ (h_bar @ ket - excitation @ right)
        np.testing.assert_allclose(results[f"l{rank}"][location], gradient, atol=1e-12)


def _determinant_rdms(space, left, right):
    n = space.norb
    one = np.empty((n, n), dtype=complex)
    for p in range(n):
        for q in range(n):
            one[p, q] = left @ space.operator((p,), (q,)) @ right

    two = np.zeros((n, n, n, n), dtype=complex)
    pairs = list(combinations(range(n), 2))
    for p, q in pairs:
        for r, s in pairs:
            value = left @ space.operator((p, q), (r, s)) @ right
            two[p, q, r, s] = two[q, p, s, r] = value
            two[p, q, s, r] = two[q, p, r, s] = -value
    return one, two


def _compare_blocks(expressions, blocks, expected, tensors, nocc, nvir):
    assert expressions.keys() == blocks.keys()
    reconstructed = np.full_like(expected, np.nan)
    for key, free in blocks.items():
        slices = tuple(_orbital_slice(index, nocc) for index in free)
        values = _evaluate(expressions[key], tensors, free, nocc, nvir)
        np.testing.assert_allclose(values, expected[slices], atol=1e-12, err_msg=key)
        reconstructed[slices] = values
        if len(free) == 4:
            p, q, r, s = slices
            if p != q:
                reconstructed[q, p, r, s] = -values.swapaxes(0, 1)
            if r != s:
                reconstructed[p, q, s, r] = -values.swapaxes(2, 3)
            if p != q and r != s:
                reconstructed[q, p, s, r] = values.swapaxes(0, 1).swapaxes(2, 3)
    assert np.all(np.isfinite(reconstructed))
    return reconstructed


@pytest.fixture(scope="module")
def rdm_blocks():
    return derive_rdms()


def test_rdms_against_gauss_stanton(rdm_blocks):
    for kind, reference in reference_rdms().items():
        assert rdm_blocks[kind] == reference


def test_rdms_against_determinants(rdm_blocks):
    # Four occupied and virtual orbitals make quadruple excitations possible.
    # Lambda is independent of T, even though every amplitude is complex.
    rng = np.random.default_rng(896)
    nocc, nvir = 4, 4
    space = _DeterminantSpace(nocc, nvir)
    tensors, cluster, left, _ = _trial_ccsd(space, rng)
    left = left @ expm(-cluster)
    right = expm(cluster) @ space.reference
    np.testing.assert_allclose(left @ right, 1, atol=1e-12)
    raw_one, raw_two = _determinant_rdms(space, left, right)

    reference_one = np.diag([1] * nocc + [0] * nvir)
    reference_two = np.einsum("pr,qs->pqrs", reference_one, reference_one)
    reference_two -= reference_two.swapaxes(2, 3).copy()
    disconnected = np.einsum("pr,qs->pqrs", reference_one, raw_one)
    disconnected -= disconnected.swapaxes(2, 3).copy()
    disconnected -= disconnected.swapaxes(0, 1).copy()

    rdms = rdm_blocks
    normal_one = _compare_blocks(
        rdms["normal_one"],
        ONE_BODY_BLOCKS,
        raw_one - reference_one,
        tensors,
        nocc,
        nvir,
    )
    normal_two = _compare_blocks(
        rdms["normal_two"],
        TWO_BODY_BLOCKS,
        raw_two - disconnected + reference_two,
        tensors,
        nocc,
        nvir,
    )
    one = _compare_blocks(rdms["one"], ONE_BODY_BLOCKS, raw_one, tensors, nocc, nvir)
    two = _compare_blocks(rdms["two"], TWO_BODY_BLOCKS, raw_two, tensors, nocc, nvir)

    amp = _kernel_amplitudes(tensors, nocc)
    np.testing.assert_allclose(ccsd.compute_one_rdm(*amp), raw_one, atol=1e-12)
    np.testing.assert_allclose(ccsd.compute_two_rdm(*amp), raw_two, atol=1e-12)
    np.testing.assert_allclose(
        ccsd.compute_one_rdm(*amp, normal_ordered=True), normal_one, atol=1e-12
    )
    np.testing.assert_allclose(
        ccsd.compute_two_rdm(*amp, normal_ordered=True), normal_two, atol=1e-12
    )

    np.testing.assert_allclose(np.trace(one), nocc, atol=1e-12)
    np.testing.assert_allclose(np.einsum("pqrq->pr", two), (nocc - 1) * one, atol=1e-12)
    hamiltonian, h, v = _hamiltonian(space, rng)
    density_energy = np.einsum("pq,pq->", h, one) + 0.25 * np.einsum(
        "pqrs,pqrs->", v, two
    )
    np.testing.assert_allclose(density_energy, left @ hamiltonian @ right, atol=1e-12)
    f = h + np.einsum("piqi->pq", v[:, :nocc, :, :nocc])
    e_ref = space.reference @ hamiltonian @ space.reference
    normal_energy = (
        e_ref
        + np.einsum("pq,pq->", f, normal_one)
        + 0.25 * np.einsum("pqrs,pqrs->", v, normal_two)
    )
    np.testing.assert_allclose(normal_energy, density_energy, atol=1e-12)
