"""Exact four-index AO-to-MO transformation in slabs of the first MO index."""

import numpy as np

from ._common import numeric_array


class AOIntegralTransform:
    """Transform chemist-order AO integrals to physicist-order MO slabs."""

    def __init__(self, eri_ao, coefficients):
        eri_ao = numeric_array(eri_ao)
        coefficients = numeric_array(coefficients)
        if coefficients.ndim != 2:
            raise ValueError("coefficients must be a two-dimensional AO-by-MO matrix")
        self.nao, self.nmo = coefficients.shape
        if not self.nao or eri_ao.shape != (self.nao,) * 4:
            raise ValueError("eri_ao must have four axes matching the AO dimension")

        self.dtype = np.result_type(eri_ao, coefficients)
        self._split_first = eri_ao.dtype.kind != "c" and self.dtype.kind == "c"
        ao_dtype = np.empty((), dtype=self.dtype).real.dtype if self._split_first else self.dtype
        eri_ao = np.ascontiguousarray(eri_ao, dtype=ao_dtype)
        self._ao = eri_ao.reshape(self.nao, self.nao**3)
        self._coefficients = np.ascontiguousarray(coefficients, dtype=self.dtype)
        self._bra = np.ascontiguousarray(self._coefficients.conj())

        # Inspect pair exchange in bounded row panels. The ladder sector
        # construction uses this symmetry to retain only canonical bra pairs.
        ao_pairs = eri_ao.reshape(self.nao**2, self.nao**2)
        for start in range(0, len(ao_pairs), 256):
            rows = slice(start, start + 256)
            if not np.array_equal(ao_pairs[rows], ao_pairs.T[rows]):
                raise ValueError("eri_ao must have simultaneous electron exchange symmetry")

    def slab(self, start, stop):
        """Return u[start:stop, :, :, :] with the two bra factors conjugated."""
        size = stop - start
        first_bra = self._bra[:, start:stop].T
        if self._split_first:
            # Avoid promoting the full real AO array to complex for each slab.
            panel = np.empty((size, self.nao**3), dtype=self.dtype)
            panel.real = first_bra.real @ self._ao
            panel.imag = first_bra.imag @ self._ao
        else:
            panel = first_bra @ self._ao
        # AO order after the first transform is p, nu, lambda, sigma.
        panel = (panel.reshape(-1, self.nao) @ self._coefficients).reshape(
            size, self.nao, self.nao, self.nmo,
        )
        panel = np.tensordot(panel, self._bra, axes=(2, 0))
        panel = np.tensordot(panel, self._coefficients, axes=(1, 0))
        return panel.transpose(0, 2, 3, 1)
