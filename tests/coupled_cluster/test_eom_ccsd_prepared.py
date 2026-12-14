"""Reuse unshifted EOM-CCSD actions across vectors, fields and cluster updates."""

from importlib import import_module

import numpy as np
import pytest

from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as hjo
from manybody_lib.coupled_cluster.spin_orbital import eom_ccsd as spin
from tests.coupled_cluster.test_eom_ccsd_determinants import (
    _check,
    _check_blocks,
    _pairs,
    _sample,
)


@pytest.fixture(params=[spin, hjo], ids=["spin-orbital", "hjo"])
def kernel(request):
    return request.param


def _amplitudes(rng, kernel, *, real=False):
    # Rectangular spaces with several independent antisymmetric pairs.
    singles = _sample(rng, (3, 4), real).T
    doubles = _pairs(_sample(rng, (4, 4, 3, 3), real), kernel is hjo)
    return singles, doubles


def _expanded(kernel, name):
    module = import_module(f".{name}_ref", kernel.__name__)
    return getattr(module, f"compute_{name}")


@pytest.mark.parametrize("one_body", [False, True], ids=["H", "B"])
@pytest.mark.parametrize("real", [True, False], ids=["real-fixed", "complex-fixed"])
def test_reuse_across_vectors_and_sides(kernel, one_body, real):
    rng = np.random.default_rng(3129)
    t = _amplitudes(rng, kernel, real=real)
    n = sum(t[0].shape)
    h = _sample(rng, (n, n), real).T
    if one_body:
        prepare, fixed = kernel.prepare_one_body, (h, *t)
    else:
        interaction = _pairs(_sample(rng, (n,) * 4, real), kernel is hjo)
        prepare, fixed = kernel.prepare_hamiltonian, (h, interaction, *t)
    for x in fixed:
        x.setflags(write=False)
    prepared = prepare(*fixed)

    for side in ("r", "l"):
        name = f"one_body_sigma_{side}" if one_body else f"sigma_{side}"
        expanded = _expanded(kernel, name)
        direct = getattr(kernel, f"compute_{name}")
        single = getattr(prepared, f"sigma_{side}")
        batch = getattr(prepared, f"sigma_{side}_batch")
        vectors = (
            (_sample(rng, (), True), *_amplitudes(rng, kernel, real=True)),
            (_sample(rng, ()), *_amplitudes(rng, kernel)),
            (0.25j, *_amplitudes(rng, kernel, real=True)),
        )
        for _, singles, doubles in vectors:
            singles.setflags(write=False)
            doubles.setflags(write=False)
        expected = [expanded(*fixed, *x) for x in vectors]
        first = single(*vectors[0])
        assert batch(()) == ()
        scalar, singles, doubles = vectors[1]
        with pytest.raises(ValueError, match=f"{side}1"):
            batch([vectors[0], (scalar, singles.T, doubles)])
        results = batch(iter(vectors))
        assert isinstance(results, tuple)
        for x, result, target in zip(vectors, results, expected, strict=True):
            _check_blocks(result, target)
            _check_blocks(single(*x), target)
            _check_blocks(direct(*fixed, *x), target)
            doubles = result[2]
            if kernel is hjo:
                _check(doubles, doubles.transpose(1, 0, 3, 2))
            else:
                _check(doubles, -doubles.swapaxes(0, 1))
                _check(doubles, -doubles.swapaxes(2, 3))
        # A subsequent application must not overwrite a previous result.
        _check_blocks(first, expected[0])


def test_independent_preparations_for_fields_and_clusters(kernel):
    rng = np.random.default_rng(6124)
    clusters = [_amplitudes(rng, kernel) for _ in range(2)]
    n = sum(clusters[0][0].shape)
    h, b, c = (_sample(rng, (n, n)) for _ in range(3))
    interaction = _pairs(_sample(rng, (n,) * 4), kernel is hjo)
    actions = [
        (
            kernel.prepare_hamiltonian(h, interaction, *t),
            kernel.prepare_one_body(b, *t),
            kernel.prepare_one_body(c, *t),
        )
        for t in clusters
    ]
    for side in ("r", "l"):
        vector = _sample(rng, ()), *_amplitudes(rng, kernel)
        expanded = _expanded(kernel, f"sigma_{side}")
        for k, alpha, beta in ((0, 0.2j, -0.3), (1, -0.7, 0.1j), (0, 0.4, 0.6j)):
            # Revisit the first cluster after applying the second one.
            parts = [getattr(op, f"sigma_{side}")(*vector) for op in actions[k]]
            combined = tuple(
                x + alpha * y + beta * z for x, y, z in zip(*parts, strict=True)
            )
            field = h + alpha * b + beta * c
            args = field, interaction, *clusters[k], *vector
            target = expanded(*args)
            _check_blocks(combined, target)
            _check_blocks(getattr(kernel, f"compute_sigma_{side}")(*args), target)


@pytest.mark.parametrize("nocc,nvir", [(0, 3), (3, 0)])
def test_hamiltonian_batch_with_no_excitations(kernel, nocc, nvir):
    n = nocc + nvir
    t = np.zeros((nvir, nocc)), np.zeros((nvir, nvir, nocc, nocc))
    h = np.eye(n)
    interaction = np.zeros((n,) * 4)
    prepared = kernel.prepare_hamiltonian(h, interaction, *t)
    vectors = [(1.0, *t), (0.5j, *t)]
    nelec = nocc * (2 if kernel is hjo else 1)
    for batch in (prepared.sigma_r_batch, prepared.sigma_l_batch):
        for result, (scalar, *_) in zip(batch(vectors), vectors, strict=True):
            _check_blocks(result, (nelec * scalar, *(scalar * x for x in t)))


def test_reexpand_prepared_actions(kernel):
    """Verify all three output polynomials on both sides of H and B."""
    from pathlib import Path

    pytest.importorskip("sympy")
    from dev.generate_eom_ccsd_factorization import render

    expanded = import_module("._terms", kernel.__name__)
    schedules = import_module("._factorized", kernel.__name__)
    assert render(kernel is hjo, expanded) == Path(schedules.__file__).read_text()


def test_preparation_owns_its_data(kernel):
    rng = np.random.default_rng(183)
    t = _amplitudes(rng, kernel)
    n = sum(t[0].shape)
    h, b = (_sample(rng, (n, n)) for _ in range(2))
    u = _pairs(_sample(rng, (n,) * 4), kernel is hjo)
    trial = (1j, *_amplitudes(rng, kernel))
    prepared = kernel.prepare_hamiltonian(h, u, *t), kernel.prepare_one_body(b, *t)
    for op in prepared:
        assert op.nbytes > 0
    expected = [(op.sigma_r(*trial), op.sigma_l(*trial)) for op in prepared]
    for array in (h, b, u, *t):
        array.fill(np.nan)
    for op, (right, left) in zip(prepared, expected, strict=True):
        _check_blocks(op.sigma_r(*trial), right)
        _check_blocks(op.sigma_l(*trial), left)
