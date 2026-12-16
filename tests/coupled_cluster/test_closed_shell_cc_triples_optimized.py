"""Regression checks for the compact restricted triples residuals and densities."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import (
    _contractions,
    _triples_program,
    _triples_specs,
    ccdt,
    ccsdt,
)
from manybody_lib.coupled_cluster.closed_shell._rdm import density_from_terms
from manybody_lib.coupled_cluster.closed_shell._triples_dressing import (
    BLOCKS,
    dressed_blocks,
)
from manybody_lib.coupled_cluster.closed_shell.ccdt import _specs as ccdt_expanded
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_l_ref as ccdt_left_ref
from manybody_lib.coupled_cluster.closed_shell.ccdt import rhs_t_ref as ccdt_right_ref
from manybody_lib.coupled_cluster.closed_shell.ccsdt import _specs as ccsdt_expanded
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_l_ref as ccsdt_left_ref
from manybody_lib.coupled_cluster.closed_shell.ccsdt import rhs_t_ref as ccsdt_right_ref
from tests.coupled_cluster.test_closed_shell_cc_residuals import _pair_average
from tests.symbolic.closed_shell.test_rccsdt_manifold import _column_symmetric_trial


_GENERATORS = Path(__file__).parents[2] / "symbolic_derivations" / "closed_shell"


def _force_small_blocks(monkeypatch):
    """Use slabs, triangles, and partial blocks in spaces of a few orbitals."""
    monkeypatch.setattr(_triples_program, "_BLOCK_BYTES", 2_000)
    monkeypatch.setattr(_triples_program, "_TRIANGLE_MIN_ELEMENTS", 1)
    monkeypatch.setattr(_triples_program, "_TRIANGLE_BLOCKS", 2)


@pytest.mark.parametrize(
    "kernel,right_reference,left_reference,ranks",
    (
        pytest.param(ccsdt, ccsdt_right_ref, ccsdt_left_ref, (1, 2, 3), id="rccsdt"),
        pytest.param(ccdt, ccdt_right_ref, ccdt_left_ref, (2, 3), id="rccdt"),
    ),
)
@pytest.mark.parametrize(
    "integral_dtype",
    (np.complex128, np.float64),
    ids=("complex-integrals", "real-integrals"),
)
def test_factorized_residuals_match_expanded_after_updates(
    kernel, right_reference, left_reference, ranks, integral_dtype, monkeypatch
):
    rng = np.random.default_rng(2318)
    nocc, nvir = 3, 5
    norb = nocc + nvir

    def sample_integrals():
        def sample(shape):
            values = rng.standard_normal(shape)
            if integral_dtype is np.complex128:
                values = values + 1j * rng.standard_normal(shape)
            return 0.1 * values

        # Impose electron exchange alone, leaving distinguishable input and
        # output pair orientations on the left ladder.
        return sample((norb, norb)), _pair_average(sample((norb,) * 4))

    def sample_amplitudes():
        return tuple(
            0.1 * _column_symmetric_trial(rng, (nvir,) * rank + (nocc,) * rank)
            for rank in ranks
        )

    def compare(f, u, t, lam):
        for actual, expected in (
            (kernel.compute_rhs_t(f, u, *t), right_reference.compute_rhs_t(f, u, *t)),
            (
                kernel.compute_rhs_l(f, u, *t, *lam),
                left_reference.compute_rhs_l(f, u, *t, *lam),
            ),
        ):
            assert len(actual) == len(ranks)
            for value, reference, amplitude in zip(actual, expected, t, strict=True):
                assert value.shape == amplitude.shape
                assert value.dtype == np.dtype(np.complex128)
                np.testing.assert_allclose(value, reference, atol=2e-12, rtol=2e-12)

    f, u = sample_integrals()
    t, lam = sample_amplitudes(), sample_amplitudes()
    compare(f, u, t, lam)

    # Reuse the array identities after changing each type of input separately.
    for amplitude, new_value in zip(
        (*t, *lam), (*sample_amplitudes(), *sample_amplitudes()), strict=True
    ):
        amplitude[...] = new_value
    compare(f, u, t, lam)

    f[...], u[...] = sample_integrals()
    _force_small_blocks(monkeypatch)
    compare(f, u, t, lam)


@pytest.mark.parametrize(
    "kernel,specs,ranks",
    (
        pytest.param(ccsdt, ccsdt_expanded, (1, 2, 3), id="rccsdt"),
        pytest.param(ccdt, ccdt_expanded, (2, 3), id="rccdt"),
    ),
)
@pytest.mark.parametrize("nocc,nvir", ((2, 5), (3, 2), (1, 3), (0, 3), (3, 0)))
@pytest.mark.parametrize("small_blocks", (False, True))
def test_factorized_densities_match_expanded(
    kernel, specs, ranks, nocc, nvir, small_blocks, monkeypatch
):
    if small_blocks:
        _force_small_blocks(monkeypatch)
    rng = np.random.default_rng(7041)
    t, lam = (
        tuple(
            0.3 * _column_symmetric_trial(rng, (nvir,) * rank + (nocc,) * rank)
            for rank in ranks
        )
        for _ in range(2)
    )
    named = {f"t{rank}": block for rank, block in zip(ranks, t, strict=True)}
    named |= {f"l{rank}": block for rank, block in zip(ranks, lam, strict=True)}
    for normal_ordered in (True, False):
        for compute, rows, ndim in (
            (kernel.compute_one_rdm, specs.ONE_RDM, 2),
            (kernel.compute_two_rdm, specs.TWO_RDM, 4),
        ):
            actual = compute(*t, *lam, normal_ordered=normal_ordered)
            expected = density_from_terms(
                rows, ndim, normal_ordered=normal_ordered, **named
            )
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)


def test_dressed_blocks_match_the_orbital_transformation():
    rng = np.random.default_rng(618)
    nocc, nvir = 3, 5
    norb = nocc + nvir

    def sample(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    f, u, t1 = sample((norb, norb)), _pair_average(sample((norb,) * 4)), sample((nvir, nocc))
    creation, annihilation = np.eye(norb, dtype=complex), np.eye(norb, dtype=complex)
    creation[:nocc, nocc:] = -t1.T
    annihilation[nocc:, :nocc] = t1
    mean_field = 2 * np.einsum("pkqc,ck->pq", u[:, :nocc, :, nocc:], t1)
    mean_field -= np.einsum("pkcq,ck->pq", u[:, :nocc, nocc:, :], t1)
    fock = creation.T @ (f + mean_field) @ annihilation
    integrals = np.einsum(
        "PQRS,Pp,Qq,Rr,Ss->pqrs", u, creation, creation, annihilation, annihilation,
        optimize=True,
    )
    space = {"o": slice(0, nocc), "v": slice(nocc, None)}
    actual = dressed_blocks(f, u, t1)
    for spaces in ("oo", "ov", "vo", "vv"):
        expected = fock[tuple(space[s] for s in spaces)]
        np.testing.assert_allclose(actual[f"f_{spaces}"], expected, rtol=1e-11, atol=1e-11)
    for spaces in BLOCKS:
        expected = integrals[tuple(space[s] for s in spaces)]
        np.testing.assert_allclose(actual[f"u_{spaces}"], expected, rtol=1e-11, atol=1e-11)


# These contractions once became a single loop over all operands, the first two
# for nvir > nocc**3 and the last one already at 5 x 19.
_FORMER_FALLBACKS = (
    ("ad,cefkij,dbef->abcijk", ("vo", "vvvooo", "ovvv")),
    ("ad,be,cfgkij,defg->abcijk", ("vo", "vo", "vvvooo", "oovv")),
    ("adefgh,bf,cdeigh->aibc", ("vvvooo", "vo", "vvvooo")),
)


def _largest_step(subscripts, spaces, nocc, nvir):
    sizes = {"o": nocc, "v": nvir}
    shapes = tuple(tuple(sizes[space] for space in block) for block in spaces)
    steps = _contractions._contraction(subscripts, shapes).contraction_list
    return max(len(step[0]) for step in steps)


@pytest.mark.parametrize("nocc,nvir", ((2, 9), (2, 16), (3, 28), (5, 19), (5, 40)))
def test_contractions_stay_pairwise_for_many_virtuals(nocc, nvir):
    for subscripts, spaces in _FORMER_FALLBACKS:
        assert _largest_step(subscripts, spaces, nocc, nvir) == 2, subscripts

    program = (
        *_triples_specs.INTERMEDIATES,
        *_triples_specs.RIGHT,
        *_triples_specs.DENSITIES,
        *_triples_specs.LEFT,
        *_triples_specs.SINGLES,
    )
    for _, _, rows in program:
        for _, _, subscripts, _, _ in rows:
            spaces = tuple(
                "".join("v" if label in "abcdefgh" else "o" for label in labels)
                for labels in subscripts.split("->")[0].split(",")
            )
            assert _largest_step(subscripts, spaces, nocc, nvir) <= 2, subscripts


def test_pairwise_contraction_keeps_the_value():
    rng = np.random.default_rng(5)
    nocc, nvir = 2, 9
    subscripts, spaces = _FORMER_FALLBACKS[0]
    operands = tuple(
        rng.standard_normal(tuple({"o": nocc, "v": nvir}[space] for space in block))
        for block in spaces
    )
    np.testing.assert_allclose(
        _contractions._contract(subscripts, operands),
        np.einsum(subscripts, *operands),
        rtol=1e-12,
        atol=1e-12,
    )


def test_specs_match_the_symbolic_tables(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(_GENERATORS)
    generator = import_module("generate_rccsdt_optimized_contractions")
    output = tmp_path / "specs.py"
    generator.generate(output, verify=False)
    assert output.read_text() == Path(_triples_specs.__file__).read_text()
