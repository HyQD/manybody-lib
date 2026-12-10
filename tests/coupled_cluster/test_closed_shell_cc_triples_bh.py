"""Stationary density-energy checks on BH/STO-3G."""

from math import prod

import numpy as np
import pytest
from scipy.optimize import root

from manybody_lib.configuration_interaction.closed_shell.cisdt.amplitudes import (
    project_physical_triples,
    symmetrize_triples_columns,
)
from manybody_lib.coupled_cluster.closed_shell import ccdt, ccsdt
from tests.coupled_cluster.test_closed_shell_cc_triples_left_convention import (
    left_projection_shift,
)


@pytest.fixture(scope="module")
def bh_integrals():
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, gto, scf

    molecule = gto.M(
        atom="B 0 0 0; H 0 0 2.3244",
        basis="sto-3g",
        unit="Bohr",
        spin=0,
        charge=0,
        verbose=0,
    )
    mean_field = scf.RHF(molecule).run(conv_tol=1e-13)
    assert mean_field.converged

    c = mean_field.mo_coeff
    h = c.T @ mean_field.get_hcore() @ c
    f = c.T @ mean_field.get_fock() @ c
    u = ao2mo.restore(1, ao2mo.kernel(molecule, c), c.shape[1]).transpose(0, 2, 1, 3)
    return h, f, u, molecule.nelectron // 2, mean_field.e_tot - molecule.energy_nuc()


def _project(amplitudes, ranks):
    result = []
    for rank, tensor in zip(ranks, amplitudes, strict=True):
        if rank == 2:
            tensor = (tensor + tensor.transpose(1, 0, 3, 2)) / 2
        if rank == 3:
            tensor = project_physical_triples(symmetrize_triples_columns(tensor))
        result.append(tensor)
    return tuple(result)


def _stationary_right(kernel, f, u, nocc, ranks):
    orbital_energies = np.diag(f)
    gaps = orbital_energies[nocc:, None] - orbital_energies[None, :nocc]
    nvir = len(f) - nocc
    shapes = [(nvir,) * rank + (nocc,) * rank for rank in ranks]
    offsets = np.cumsum([prod(shape) for shape in shapes])
    denominators = [
        sum(
            gaps.reshape(
                (1,) * pair + (nvir,) + (1,) * (rank - 1)
                + (nocc,) + (1,) * (rank - pair - 1)
            )
            for pair in range(rank)
        )
        for rank in ranks
    ]

    def unpack(vector):
        return tuple(
            block.reshape(shape)
            for block, shape in zip(np.split(vector, offsets[:-1]), shapes, strict=True)
        )

    def equations(vector):
        trial = unpack(vector)
        physical = _project(trial, ranks)
        residuals = kernel.compute_rhs_t(f, u, *physical)
        # The complementary equation fixes the redundant directions to zero.
        return np.concatenate(
            [
                (residual / gap + raw - projected).ravel()
                for residual, gap, raw, projected in zip(
                    residuals, denominators, trial, physical, strict=True
                )
            ]
        )

    result = root(
        equations, np.zeros(offsets[-1]), method="krylov",
        options={"fatol": 1e-12, "maxiter": 60},
    )
    assert result.success, result.message
    return _project(unpack(result.x), ranks)


@pytest.mark.integration
@pytest.mark.parametrize(
    "kernel,ranks", ((ccsdt, (1, 2, 3)), (ccdt, (2, 3))), ids=("rccsdt", "rccdt")
)
def test_bh_triples_stationary_density_energy(bh_integrals, kernel, ranks):
    h, f, u, nocc, e_ref = bh_integrals
    assert f.shape[0] - nocc == nocc == 3
    t = _stationary_right(kernel, f, u, nocc, ranks)
    assert np.linalg.norm(t[-1]) > 1e-5
    right = kernel.compute_rhs_t(f, u, *t)
    for residual in right:
        np.testing.assert_allclose(residual, 0, atol=1e-11, rtol=0)

    # Right stationarity makes the Lagrangian equal to the energy even for
    # independent complex multipliers. No left equation solve is needed here.
    rng = np.random.default_rng(976)
    l = _project(
        tuple(
            0.05 * (rng.standard_normal(a.shape) + 1j * rng.standard_normal(a.shape))
            for a in t
        ),
        ranks,
    )
    if kernel is ccdt:
        omitted_single = ccsdt.compute_rhs_t(f, u, np.zeros_like(f[nocc:, :nocc]), *t)[0]
        assert np.linalg.norm(omitted_single) > 1e-3
        all_right = (omitted_single, *right)
        assert np.linalg.norm(left_projection_shift(ranks, l, all_right, 2)) > 1e-4
        np.testing.assert_allclose(
            left_projection_shift(ranks, l, all_right, 3), 0, atol=1e-12, rtol=0
        )
    else:
        for rank in ranks:
            np.testing.assert_allclose(
                left_projection_shift(ranks, l, right, rank), 0, atol=1e-12, rtol=0
            )

    e_corr = kernel.compute_correlation_energy(f, u, *t)
    for normal_ordered, one_integrals, energy in (
        (False, h, e_ref + e_corr),
        (True, f, e_corr),
    ):
        one = kernel.compute_one_rdm(*t, *l, normal_ordered=normal_ordered)
        two = kernel.compute_two_rdm(*t, *l, normal_ordered=normal_ordered)
        density_energy = np.sum(one_integrals * one) + 0.5 * np.sum(u * two)
        np.testing.assert_allclose(density_energy, energy, atol=1e-11, rtol=0)
