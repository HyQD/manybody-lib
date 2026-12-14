"""Reference-state limits and array contracts for both EOM-CCSD formulations."""

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import ccsd as rccsd, eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital import ccsd, eom_ccsd as spin


@pytest.fixture(params=[spin, hjo], ids=["spin-orbital", "hjo"])
def kernel(request):
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_ground_state_limit(kernel, dtype):
    # The last virtual slab contains one row, exercising partial 2-RDM slabs.
    nocc, nvir = 2, 5
    n = nocc + nvir
    rng = np.random.default_rng(50)
    ground = rccsd if kernel is hjo else ccsd

    def sample(shape):
        x = 0.05 * rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            x = x + 0.05j * rng.normal(size=shape)
        return x.astype(dtype)

    def pairs(shape):
        x = sample(shape)
        if kernel is hjo:
            return (x + x.transpose(1, 0, 3, 2)) / 2
        x = x - x.swapaxes(0, 1)
        return x - x.swapaxes(2, 3)

    o = slice(nocc)
    h, u = sample((n, n)).T, pairs((n,) * 4)
    t1, l1 = (sample((nocc, nvir)).T for _ in range(2))
    t2, l2 = (pairs((nvir, nvir, nocc, nocc)) for _ in range(2))
    right = dtype(1), np.zeros_like(t1), np.zeros_like(t2)
    left = dtype(1), l1, l2
    direct = np.einsum("piqi->pq", u[:, o, :, o])
    if kernel is hjo:
        f = h + 2 * direct - np.einsum("piiq->pq", u[:, o, o, :])
        e_ref = np.trace(h[o, o] + f[o, o])
    else:
        f = h + direct
        e_ref = np.trace(h[o, o] + f[o, o]) / 2

    def check(value, reference):
        assert value.dtype == dtype
        tol = 100 * np.finfo(dtype).eps
        np.testing.assert_allclose(value, reference, atol=tol, rtol=tol)

    check(kernel.compute_overlap(*left, *right), 1)
    energy, singles, doubles = kernel.compute_sigma_r(h, u, t1, t2, *right)
    check(energy, e_ref + ground.compute_correlation_energy(f, u, t1, t2))
    omega1, omega2 = ground.compute_rhs_t(f, u, t1, t2)
    check(singles, omega1)
    check(doubles, omega2)
    for normal in (False, True):
        for name in ("compute_one_rdm", "compute_two_rdm"):
            check(
                getattr(kernel, name)(t1, t2, *left, *right, normal_ordered=normal),
                getattr(ground, name)(t1, t2, l1, l2, normal_ordered=normal),
            )


@pytest.mark.parametrize("nocc,nvir", [(0, 0), (0, 2), (2, 0)])
def test_empty_orbital_spaces(kernel, nocc, nvir):
    zeros = np.zeros((nvir, nocc)), np.zeros((nvir, nvir, nocc, nocc))
    n = nocc + nvir
    nelec = (2 if kernel is hjo else 1) * nocc
    field = np.eye(n)
    vector = (0.5j, *zeros)
    scalar, singles, doubles = kernel.compute_one_body_sigma_l(field, *zeros, *vector)
    assert scalar == 0.5j * nelec
    assert singles.shape == zeros[0].shape
    assert doubles.shape == zeros[1].shape
    args = (*zeros, *vector, *vector)
    assert np.trace(kernel.compute_one_rdm(*args)) == -0.25 * nelec
    two = kernel.compute_two_rdm(*args)
    assert np.einsum("pqpq->", two) == -0.25 * nelec * (nelec - 1)


def test_reject_incompatible_inputs(kernel):
    t1, t2 = np.zeros((3, 2)), np.zeros((3, 3, 2, 2))
    trial = (1, t1, t2)
    h, u = np.eye(5), np.zeros((5,) * 4)
    with pytest.raises(ValueError, match="h must"):
        kernel.compute_sigma_r(h[:-1], u, t1, t2, *trial)
    with pytest.raises(ValueError, match="[uv] must"):
        kernel.compute_sigma_l(h, u[..., 0], t1, t2, *trial)
    with pytest.raises(ValueError, match="b must"):
        kernel.compute_one_body_sigma_l(h[:, :-1], t1, t2, *trial)
    with pytest.raises(ValueError, match="r0"):
        kernel.compute_one_body_sigma_r(h, t1, t2, [1], t1, t2)
    with pytest.raises(ValueError, match="l1"):
        kernel.compute_one_rdm(t1, t2, 1, t1.T, t2, *trial)
    with pytest.raises(ValueError, match="r2"):
        kernel.compute_two_rdm(t1, t2, *trial, 1, t1, t2.T)
    with pytest.raises(ValueError, match="r1"):
        kernel.compute_overlap(*trial, 1, t1.T, t2.T)
    with pytest.raises(TypeError):
        kernel.compute_overlap(*trial, None, t1, t2)
