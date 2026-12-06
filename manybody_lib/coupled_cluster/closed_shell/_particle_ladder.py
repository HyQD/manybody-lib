"""Prepared four-virtual actions for restricted coupled-cluster doubles."""

from functools import lru_cache

import numpy as np

from ._common import numeric_array


@lru_cache(maxsize=16)
def _ordered_pair_positions(size):
    first, second = np.tril_indices(size)
    return first * size + second, second * size + first, first != second


def _pair_operator(u, antisymmetric):
    first, second = np.tril_indices(u.shape[0], k=-1 if antisymmetric else 0)
    off_diagonal = first != second
    matrix = np.empty((first.size, first.size), dtype=u.dtype)
    # Bound the temporary gather for the reflected columns.
    for start in range(0, first.size, 256):
        slab = slice(start, start + 256)
        row_first, row_second = first[slab, None], second[slab, None]
        block = matrix[slab]
        block[:] = u[row_first, row_second, first, second]
        reflected = u[row_first, row_second, second[off_diagonal], first[off_diagonal]]
        if antisymmetric:
            block -= reflected
        else:
            block[:, off_diagonal] += reflected
    return matrix


class ParticleLadder:
    """Snapshot a bare spatial integral block and reuse its matrix representation.

    Pair-sector compression requires exact simultaneous exchange symmetry
    in the input integrals and doubles. Real splitting requires real
    integral storage and operates on the real and imaginary amplitude panels.
    """

    def __init__(self, u_vvvv, *, pair_symmetry=False, real_split=False):
        u = numeric_array(u_vvvv)
        if u.ndim != 4 or u.shape != (u.shape[0],) * 4:
            raise ValueError("u_vvvv must have shape (nvir, nvir, nvir, nvir)")
        if real_split and u.dtype.kind == "c":
            raise ValueError("real_split requires real u_vvvv")
        self.nvir = u.shape[0]
        self.dtype = u.dtype
        self._real_split = real_split
        self._pair_symmetry = pair_symmetry
        if pair_symmetry:
            if not np.array_equal(u, u.transpose(1, 0, 3, 2)):
                raise ValueError("pair_symmetry requires simultaneous pair exchange in u_vvvv")
            self._symmetric = _pair_operator(u, antisymmetric=False)
            self._antisymmetric = _pair_operator(u, antisymmetric=True)
        else:
            size = self.nvir**2
            self._matrix = np.array(u, order="C", copy=True).reshape(size, size)

    @classmethod
    def _from_virtual_slabs(cls, nvir, dtype, slabs):
        """Build both pair sectors directly from consecutive first-index slabs."""
        ladder = cls.__new__(cls)
        ladder.nvir = nvir
        ladder.dtype = dtype
        ladder._real_split = False
        ladder._pair_symmetry = True
        first, second = np.tril_indices(nvir)
        off_diagonal = first != second
        anti_first, anti_second = first[off_diagonal], second[off_diagonal]
        ladder._symmetric = np.empty((first.size, first.size), dtype=dtype)
        ladder._antisymmetric = np.empty((anti_first.size, anti_first.size), dtype=dtype)

        for start, slab in slabs:
            for a, row in enumerate(slab, start):
                plus_start = a * (a + 1) // 2
                minus_start = a * (a - 1) // 2
                plus = ladder._symmetric[plus_start:plus_start + a + 1]
                minus = ladder._antisymmetric[minus_start:minus_start + a]
                plus[:] = row[:a + 1, first, second]
                reflected = row[:a + 1, anti_second, anti_first]
                minus[:] = plus[:a, off_diagonal] - reflected[:a]
                plus[:, off_diagonal] += reflected
            del slab, row
        return ladder

    @property
    def nbytes(self):
        """Number of bytes occupied by the prepared operator matrices."""
        if self._pair_symmetry:
            return self._symmetric.nbytes + self._antisymmetric.nbytes
        return self._matrix.nbytes

    def _multiply(self, matrix, amplitudes, transpose):
        operator = matrix.T if transpose else matrix
        if not self._real_split or amplitudes.dtype.kind != "c":
            return operator @ amplitudes
        panels = np.concatenate((amplitudes.real, amplitudes.imag), axis=1)
        products = operator @ panels
        result = np.empty(amplitudes.shape, dtype=np.result_type(matrix, amplitudes))
        width = amplitudes.shape[1]
        result.real, result.imag = products[:, :width], products[:, width:]
        return result

    def _apply_pairs(self, amplitudes, transpose):
        if not np.array_equal(amplitudes, amplitudes.transpose(1, 0, 3, 2)):
            raise ValueError("pair_symmetry requires simultaneous pair exchange in doubles")
        nocc = amplitudes.shape[2]
        virtual, reflected_v, off_v = _ordered_pair_positions(self.nvir)
        occupied, reflected_o, off_o = _ordered_pair_positions(nocc)
        matrix = amplitudes.reshape(self.nvir**2, nocc**2)

        plus = matrix[np.ix_(virtual, occupied)]
        virtual_anti, reflected_va = virtual[off_v], reflected_v[off_v]
        occupied_anti, reflected_oa = occupied[off_o], reflected_o[off_o]
        plus[off_v] = (
            plus[off_v] + matrix[np.ix_(reflected_va, occupied)]
        ) * 0.5
        minus = (
            matrix[np.ix_(virtual_anti, occupied_anti)]
            - matrix[np.ix_(reflected_va, occupied_anti)]
        ) * 0.5

        # In the plus sector an unnormalized pair has multiplicity 1 or 2.
        # Transposing the original operator induces D^(-1) C.T D in this basis.
        if transpose:
            plus[off_v] *= 2
        plus = self._multiply(self._symmetric, plus, transpose)
        if transpose:
            plus[off_v] *= 0.5
        minus = self._multiply(self._antisymmetric, minus, transpose)

        result = np.empty(matrix.shape, dtype=plus.dtype)
        result[np.ix_(virtual, occupied)] = plus
        result[np.ix_(reflected_v, occupied)] = plus
        result[np.ix_(virtual, reflected_o)] = plus
        result[np.ix_(reflected_v, reflected_o)] = plus
        result[np.ix_(virtual_anti, occupied_anti)] += minus
        result[np.ix_(reflected_va, occupied_anti)] -= minus
        result[np.ix_(virtual_anti, reflected_oa)] -= minus
        result[np.ix_(reflected_va, reflected_oa)] += minus
        return result.reshape(amplitudes.shape)

    def apply(self, amplitudes, *, transpose=False):
        """Apply U or its algebraic transpose to virtual-first doubles."""
        amplitudes = numeric_array(amplitudes)
        if (
            amplitudes.ndim != 4
            or amplitudes.shape[:2] != (self.nvir,) * 2
            or amplitudes.shape[2] != amplitudes.shape[3]
        ):
            raise ValueError("Expected doubles with shape (nvir, nvir, nocc, nocc)")
        if self._pair_symmetry:
            return self._apply_pairs(amplitudes, transpose)
        matrix = amplitudes.reshape(self.nvir**2, amplitudes.shape[2] ** 2)
        return self._multiply(self._matrix, matrix, transpose).reshape(amplitudes.shape)
