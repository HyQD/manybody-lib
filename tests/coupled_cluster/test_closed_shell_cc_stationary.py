"""Verify density contractions at stationary closed-shell CC amplitudes."""

import numpy as np
import pytest
from scipy.optimize import root

from manybody_lib.coupled_cluster.closed_shell import ccd, ccs, ccsd
from tests.coupled_cluster.test_closed_shell_cc_residuals import _trial


def _pair_coordinates(active, singles_shape):
    nvir, nocc = singles_shape
    npairs = nvir * nocc
    upper = np.triu_indices(npairs)
    sizes = (npairs, upper[0].size)
    offsets = np.cumsum([sizes[index] for index in active])

    def pack(arrays):
        blocks = []
        for index, array in zip(active, arrays, strict=True):
            if index == 0:
                blocks.append(array.ravel())
            else:
                pairs = array.transpose(0, 2, 1, 3).reshape(npairs, npairs)
                blocks.append(pairs[upper])
        return np.concatenate(blocks)

    def unpack(vector):
        arrays = []
        for index, block in zip(active, np.split(vector, offsets[:-1]), strict=True):
            if index == 0:
                arrays.append(block.reshape(singles_shape))
            else:
                pairs = np.empty((npairs, npairs), dtype=vector.dtype)
                pairs[upper] = block
                pairs[upper[::-1]] = block
                arrays.append(pairs.reshape(nvir, nocc, nvir, nocc).transpose(0, 2, 1, 3))
        return tuple(arrays)

    return pack, unpack, offsets[-1]


@pytest.mark.parametrize(
    "kernel, active",
    ((ccs, (0,)), (ccd, (1,)), (ccsd, (0, 1))),
    ids=("ccs", "ccd", "ccsd"),
)
def test_density_contraction_at_stationary_amplitudes(kernel, active):
    # A gapped, weakly interacting Hermitian model admits a nontrivial
    # solution near the reference while exercising complex tensors.
    f, u, t1, *_ = _trial(np.complex128, nvir=2)
    f = np.diag((-1.2, -0.7, 0.4, 0.9)) + 0.1 * (f + f.conj().T)
    u = 0.1 * (u + u.conj().transpose(2, 3, 0, 1))
    pack, unpack, size = _pair_coordinates(active, t1.shape)

    def components(residuals):
        return (residuals,) if len(active) == 1 else residuals

    def right_equations(x):
        vector = x[:size] + 1j * x[size:]
        residual = pack(components(kernel.compute_rhs_t(f, u, *unpack(vector))))
        return np.concatenate((residual.real, residual.imag))

    solution = root(right_equations, np.zeros(2 * size), tol=1e-11)
    assert solution.success, solution.message
    t = unpack(solution.x[:size] + 1j * solution.x[size:])

    # At fixed T the multiplier residual is affine in Lambda. Probe its
    # linear part in the independent pair coordinates for this tiny model.
    def left_equations(vector):
        return pack(components(kernel.compute_rhs_l(f, u, *t, *unpack(vector))))

    source = left_equations(np.zeros(size, dtype=complex))
    matrix = np.column_stack([left_equations(axis) - source for axis in np.eye(size)])
    multipliers = unpack(np.linalg.solve(matrix, -source))
    tol = 1e-12
    for residual in components(kernel.compute_rhs_t(f, u, *t)):
        np.testing.assert_allclose(residual, 0, atol=tol, rtol=0)
    for residual in components(kernel.compute_rhs_l(f, u, *t, *multipliers)):
        np.testing.assert_allclose(residual, 0, atol=tol, rtol=0)

    o = slice(0, t1.shape[1])
    h = f - 2 * np.einsum("piqi->pq", u[:, o, :, o]) + np.einsum("piiq->pq", u[:, o, o, :])
    e_ref = (
        2 * np.trace(h[o, o])
        + 2 * np.einsum("ijij->", u[o, o, o, o])
        - np.einsum("ijji->", u[o, o, o, o])
    )
    e_corr = kernel.compute_correlation_energy(f, u, *t)
    for normal_ordered, one_body, energy in (
        (False, h, e_ref + e_corr),
        (True, f, e_corr),
    ):
        one = kernel.compute_one_rdm(*t, *multipliers, normal_ordered=normal_ordered)
        two = kernel.compute_two_rdm(*t, *multipliers, normal_ordered=normal_ordered)
        density_energy = np.sum(one_body * one) + 0.5 * np.sum(u * two)
        np.testing.assert_allclose(density_energy, energy, atol=tol, rtol=0)
