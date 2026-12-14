"""Evaluation shared by the expanded spin-orbital and HJO EOM-CCSD kernels."""

import numpy as np

from .closed_shell._contractions import add_terms
from .closed_shell._rdm import density_from_terms
from .spin_orbital._common import amplitudes, numeric_array
from .spin_orbital._rdm import fill_pair_exchanges


def _vector(side, vector, shape=None):
    scalar, singles, doubles = map(numeric_array, vector)
    if scalar.ndim:
        raise ValueError(f"{side}0 must be a scalar")
    if singles.ndim != 2 or (shape is not None and singles.shape != shape):
        raise ValueError(f"{side}1 must have shape (nvir, nocc)")
    nvir, nocc = singles.shape
    if doubles.shape != (nvir, nvir, nocc, nocc):
        raise ValueError(f"{side}2 must have shape (nvir, nvir, nocc, nocc)")
    return scalar, singles, doubles


def overlap(left, right, weight):
    l0, l1, l2 = _vector("l", left)
    r0, r1, r2 = _vector("r", right, l1.shape)
    return (
        l0 * r0
        + np.einsum("ai,ai->", l1, r1)
        + weight * np.einsum("abij,abij->", l2, r2)
    )


def _matrix(name, value, norb):
    array = numeric_array(value)
    if array.shape != (norb, norb):
        raise ValueError(f"{name} must have shape (norb, norb)")
    return array


def _action(terms, t1, t2, side, vector, operators):
    trial = _vector(side, vector, t1.shape)
    arrays = {"t1": t1, "t2": t2}
    arrays.update({f"{side}{rank}": x for rank, x in enumerate(trial)})
    dtype = np.result_type(*arrays.values(), *operators.values())
    nocc = t1.shape[1]
    slices = {"o": slice(nocc), "v": slice(nocc, None)}

    def operand(name):
        if name not in arrays:
            if name == "Eref":
                return operators[name]
            source, spaces = name.split("_")
            arrays[name] = operators[source][tuple(slices[k] for k in spaces)]
        return arrays[name]

    outputs = tuple(np.zeros(x.shape, dtype=dtype) for x in trial)
    for block, contractions in zip(outputs, terms, strict=True):
        add_terms(block, contractions, operand)
    scalar, singles, doubles = outputs
    return scalar[()], singles, doubles


def _normal_order(h, interaction, shape, *, closed_shell):
    nvir, nocc = shape
    norb = nocc + nvir
    h = _matrix("h", h, norb)
    interaction = numeric_array(interaction)
    name = "u" if closed_shell else "v"
    if interaction.shape != (norb,) * 4:
        raise ValueError(f"{name} must have shape (norb, norb, norb, norb)")
    o = slice(nocc)
    direct = np.einsum("piqi->pq", interaction[:, o, :, o])
    if closed_shell:
        f = h + 2 * direct - np.einsum("piiq->pq", interaction[:, o, o, :])
        reference = np.trace(h[o, o] + f[o, o])
    else:
        f = h + direct
        reference = np.trace(h[o, o] + f[o, o]) / 2
    return {"f": f, name: interaction, "Eref": np.asarray(reference)}


def hamiltonian_action(terms, h, interaction, t1, t2, side, vector, *, closed_shell):
    """Normal order the bare electronic operator once, retaining its scalar."""
    t1, t2 = amplitudes(t1, t2)
    operators = _normal_order(h, interaction, t1.shape, closed_shell=closed_shell)
    return _action(terms, t1, t2, side, vector, operators)


def one_body_action(terms, b, t1, t2, side, vector):
    """The generated field contractions include the occupied trace explicitly."""
    t1, t2 = amplitudes(t1, t2)
    b = _matrix("b", b, sum(t1.shape))
    return _action(terms, t1, t2, side, vector, {"b": b})


def density(blocks, ndim, t1, t2, left, right, *, normal_ordered, closed_shell):
    t1, t2 = amplitudes(t1, t2)
    l0, l1, l2 = _vector("l", left, t1.shape)
    r0, r1, r2 = _vector("r", right, t1.shape)
    # Simultaneous column exchange is valid in both representations.
    result = density_from_terms(
        blocks,
        ndim,
        normal_ordered=normal_ordered,
        t1=t1,
        t2=t2,
        l0=l0,
        l1=l1,
        l2=l2,
        r0=r0,
        r1=r1,
        r2=r2,
    )
    if ndim == 4 and not closed_shell:
        # Spin orbitals also allow independent signed pair exchanges.
        nocc = t1.shape[1]
        fill_pair_exchanges(result, slice(nocc), slice(nocc, None))
    return result
