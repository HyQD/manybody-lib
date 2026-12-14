"""Evaluate symbolic contractions and reconstruct spin-summed density blocks."""

import numpy as np

from manybody_lib.symbolic.closed_shell import (
    Delta,
    FOCK,
    OrbitalDimension,
    OrbitalSpace,
    TWO_ELECTRON,
    Tensor,
)


def evaluate(expression, external, arrays, nocc, nvir):
    dimensions = {OrbitalSpace.OCCUPIED: nocc, OrbitalSpace.VIRTUAL: nvir}
    blocks = {
        OrbitalSpace.OCCUPIED: slice(nocc),
        OrbitalSpace.VIRTUAL: slice(nocc, None),
    }
    result = np.zeros(
        tuple(dimensions[index.space] for index in external), dtype=complex
    )
    for term in expression:
        assert not term.operators
        coefficient = complex(term.coefficient.real, term.coefficient.imag)
        labels = {
            index: label for label, index in enumerate(dict.fromkeys(term.indices))
        }
        operands = []
        for factor in term.factors:
            if isinstance(factor, OrbitalDimension):
                coefficient *= dimensions[factor.space]
                continue
            if isinstance(factor, Delta):
                assert factor.left.space is factor.right.space
                value = np.eye(dimensions[factor.left.space])
            else:
                assert isinstance(factor, Tensor)
                assert not factor.conjugated
                value = arrays[factor.symbol]
                if factor.symbol in (FOCK, TWO_ELECTRON):
                    value = value[
                        tuple(blocks[index.space] for index in factor.indices)
                    ]
            operands.extend((value, [labels[index] for index in factor.indices]))
        result += coefficient * np.einsum(
            *operands, [labels[index] for index in external]
        )
    return result


def assemble_densities(densities, arrays, nocc, nvir):
    n = nocc + nvir
    slots = {OrbitalSpace.OCCUPIED: slice(nocc), OrbitalSpace.VIRTUAL: slice(nocc, n)}
    one = np.full((n,) * 2, np.nan, dtype=complex)
    two = np.full((n,) * 4, np.nan, dtype=complex)
    for block in densities.one_body:
        slices = tuple(slots[index.space] for index in block.indices)
        one[slices] = evaluate(block.expression, block.indices, arrays, nocc, nvir)
    for block in densities.two_body:
        p, q, r, s = (slots[index.space] for index in block.indices)
        values = evaluate(block.expression, block.indices, arrays, nocc, nvir)
        two[p, q, r, s] = values
        if (p, q, r, s) != (q, p, s, r):
            two[q, p, s, r] = values.transpose(1, 0, 3, 2)
    assert np.isfinite(one).all() and np.isfinite(two).all()
    return one, two
