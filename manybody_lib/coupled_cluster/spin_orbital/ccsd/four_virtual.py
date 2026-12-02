"""Four-virtual CCSD actions through the atomic-orbital basis."""

import operator

import numpy as np

from .._common import numeric_array


def ao_four_virtual(virtual_coefficients, ao_integrals, *, batch_size=8):
    """Create a bare four-virtual action from Eqs. (31)–(34) of Gauss–Stanton.

    The virtual coefficients have shape (nao, nvir), in a spin-orbital basis.
    Supply antisymmetrized AO integrals with creation indices first, or a
    callable ``ao_integrals(pairs, *, transpose)``. The callable receives a
    batch of AO matrices with shape (batch, nao, nao) and returns the action
    of the AO integral kernel in the same layout. Implement that callable
    with integral tiles to bound the working memory of the AO integral step.

    The returned action consumes arrays x[a,b,i,j] with antisymmetric
    occupied and virtual pairs. It applies the integral kernel (or its
    algebraic pair transpose) and returns an array with the same layout,
    with no residual prefactor. It batches only the unique occupied pairs.
    """
    coefficients = numeric_array(virtual_coefficients)
    if coefficients.ndim != 2:
        raise ValueError("virtual_coefficients must have shape (nao, nvir)")
    nao, nvir = coefficients.shape
    batch_size = operator.index(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if callable(ao_integrals):
        apply_ao = ao_integrals
        dtype = coefficients.dtype
    else:
        ao = numeric_array(ao_integrals)
        if ao.shape != (nao,) * 4:
            raise ValueError("AO integrals must have shape (nao,) repeated four times")
        dtype = np.result_type(coefficients, ao)

        def apply_ao(pairs, *, transpose):
            equation = "pqrs,bpq->brs" if transpose else "pqrs,brs->bpq"
            return np.einsum(equation, ao, pairs, optimize=True)

    def apply(x, *, transpose=False):
        x = numeric_array(x)
        if x.ndim != 4 or x.shape[:2] != (nvir, nvir) or x.shape[2] != x.shape[3]:
            raise ValueError(
                "The four-virtual input must have shape (nvir, nvir, nocc, nocc)"
            )
        rows, cols = np.triu_indices(x.shape[2], 1)
        transform = coefficients.conj() if transpose else coefficients
        project = transform.conj()
        result = None
        for start in range(0, len(rows), batch_size):
            batch = slice(start, start + batch_size)
            i, j = rows[batch], cols[batch]
            pairs = x[:, :, i, j].transpose(2, 0, 1)
            ao_pairs = transform @ pairs @ transform.T
            applied = numeric_array(apply_ao(ao_pairs, transpose=transpose))
            if applied.shape != ao_pairs.shape:
                raise ValueError(
                    "The AO action must return the batch shape of its input"
                )
            mo_pairs = (project.T @ applied @ project).transpose(1, 2, 0)
            if result is None:
                result = np.zeros(x.shape, dtype=mo_pairs.dtype)
            elif not np.can_cast(mo_pairs.dtype, result.dtype, casting="safe"):
                result = result.astype(np.result_type(result, mo_pairs))
            result[:, :, i, j] = mo_pairs
            result[:, :, j, i] = -mo_pairs
        if result is None:
            return np.zeros(x.shape, dtype=np.result_type(x, dtype))
        return result

    return apply
