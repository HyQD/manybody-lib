"""Array conventions shared by the spin-orbital coupled-cluster kernels."""

from collections.abc import Mapping

import numpy as np


def numeric_array(value):
    """Keep real and complex precision and promote integer inputs for fractions."""
    array = np.asarray(value)
    if array.dtype.kind in "biu":
        array = array.astype(np.result_type(array.dtype, np.float32))
    if array.dtype.kind not in "fc":
        raise TypeError("Coupled-cluster inputs must be real or complex numeric arrays")
    return array


def _amplitude_pair(right, left, name):
    if left is None:
        return (right,)
    left = numeric_array(left)
    if left.shape != right.shape:
        raise ValueError(f"l{name} must have the same shape as t{name}")
    dtype = np.result_type(right, left)
    return right.astype(dtype, copy=False), left.astype(dtype, copy=False)


def singles(t1, l1=None):
    """Validate virtual-first singles for a rank-one kernel."""
    t1 = numeric_array(t1)
    if t1.ndim != 2:
        raise ValueError("t1 must have shape (nvir, nocc)")
    return _amplitude_pair(t1, l1, "1")


def doubles(t2, l2=None):
    """Validate virtual-first doubles for a rank-two kernel."""
    t2 = numeric_array(t2)
    if t2.ndim != 4 or t2.shape[0] != t2.shape[1] or t2.shape[2] != t2.shape[3]:
        raise ValueError("t2 must have shape (nvir, nvir, nocc, nocc)")
    return _amplitude_pair(t2, l2, "2")


def amplitudes(t1, t2, l1=None, l2=None):
    """Validate occupied-last amplitude arrays and leave their precision intact."""
    (t1,) = singles(t1)
    t2 = numeric_array(t2)
    nvir, nocc = t1.shape
    if t2.shape != (nvir, nvir, nocc, nocc):
        raise ValueError("t2 must have shape (nvir, nvir, nocc, nocc)")
    arrays = (t1, t2)
    if l1 is not None or l2 is not None:
        l1, l2 = numeric_array(l1), numeric_array(l2)
        if l1.shape != t1.shape or l2.shape != t2.shape:
            raise ValueError("l1 and l2 must have the same shapes as t1 and t2")
        arrays += (l1, l2)
    dtype = np.result_type(*arrays)
    return tuple(array.astype(dtype, copy=False) for array in arrays)


def tau(t1, t2):
    """Effective doubles t2 + t_i^a t_j^b - t_i^b t_j^a."""
    singles = np.einsum("ai,bj->abij", t1, t1)
    return t2 + singles - singles.swapaxes(0, 1)


class Integrals:
    """View a dense antisymmetrized MO tensor or its supplied orbital blocks."""

    def __init__(self, f, v, nocc, nvir):
        self.f = numeric_array(f)
        norb = nocc + nvir
        if self.f.shape != (norb, norb):
            raise ValueError("f must have shape (nocc + nvir, nocc + nvir)")
        self.o, self.v = slice(0, nocc), slice(nocc, norb)
        self._slices = {"o": self.o, "v": self.v}
        self._sizes = {"o": nocc, "v": nvir}
        if isinstance(v, Mapping):
            self._dense = None
            self._blocks = {}
            for key, value in v.items():
                if not isinstance(key, str) or len(key) != 4 or set(key) - {"o", "v"}:
                    raise ValueError(f"Invalid MO integral block key {key!r}")
                array = numeric_array(value)
                if array.shape != tuple(self._sizes[space] for space in key):
                    raise ValueError(f"Incorrect shape for MO integral block {key!r}")
                self._blocks[key] = array
        else:
            self._dense = numeric_array(v)
            if self._dense.shape != (norb,) * 4:
                raise ValueError("v must have shape (nocc + nvir,) repeated four times")

    @property
    def dtype(self):
        """Common dtype for the Fock matrix and supplied integral blocks."""
        blocks = self._blocks.values() if self._dense is None else (self._dense,)
        return np.result_type(self.f, *blocks)

    def block(self, key):
        if self._dense is not None:
            return self._dense[tuple(self._slices[space] for space in key)]
        if key in self._blocks:
            return self._blocks[key]

        # Use within-pair antisymmetry. The two pairs retain their orientation
        # even when the integrals happen to be Hermitian under pair exchange.
        first, second = key[:2], key[2:]
        swap_first, swap_second = first == "vo", second == "vo"
        canonical = "".join(
            (
                first[::-1] if swap_first else first,
                second[::-1] if swap_second else second,
            )
        )
        if canonical not in self._blocks:
            raise ValueError(
                f"Missing MO integral block {key!r} (canonical {canonical!r})"
            )
        values = self._blocks[canonical]
        if swap_first:
            values = values.swapaxes(0, 1)
        if swap_second:
            values = values.swapaxes(2, 3)
        return -values if swap_first != swap_second else values

    def four_virtual(self, x, action, *, transpose=False):
        """Apply the bare four-virtual block without a residual prefactor."""
        if action is None:
            indices = "efab,efij->abij" if transpose else "abef,efij->abij"
            return np.einsum(indices, self.block("vvvv"), x, optimize=True)
        result = numeric_array(action(x, transpose=transpose))
        if result.shape != x.shape:
            raise ValueError("four_virtual must return an array with the input shape")
        return result
