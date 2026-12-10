"""Bare spatial integrals for the spin-free FCI Hamiltonian."""

from dataclasses import dataclass

import numpy as np


def _symmetry_tolerances(array):
    roundoff = 8 * np.finfo(array.dtype).eps if array.dtype.kind in "fc" else 0.0
    return max(1e-10, roundoff), max(1e-12, roundoff)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FCIIntegrals:
    """Hold bare h[p,q] and non-antisymmetrized u[p,q,r,s] (physicists' order).

    The basis is orthonormal. Complex arrays obey Hermiticity of h and
    u[p,q,r,s] = u[q,p,s,r] = conj(u[r,s,p,q]). The tensor stores ordered
    orbital pairs. Read-only views avoid copying or casting array inputs.
    Keep the original arrays unchanged while using this object. Pass
    `validate=False` to skip finiteness and symmetry checks for integrals
    that already satisfy the contract.
    """

    h: np.ndarray
    u: np.ndarray

    def __init__(self, h, u, *, validate: bool = True):
        h = np.asarray(h)
        u = np.asarray(u)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError("h must be a square matrix")
        if u.shape != (h.shape[0],) * 4:
            raise ValueError(f"u must have shape {(h.shape[0],) * 4}")
        if h.dtype.kind not in "iufc" or u.dtype.kind not in "iufc":
            raise TypeError("h and u must be real or complex numeric values")
        if not isinstance(validate, (bool, np.bool_)):
            raise TypeError("validate must be a boolean")
        if validate:
            self._check_values(h, u)
        h, u = h.view(), u.view()
        h.setflags(write=False)
        u.setflags(write=False)
        object.__setattr__(self, "h", h)
        object.__setattr__(self, "u", u)

    @property
    def norb(self) -> int:
        return self.h.shape[0]

    @staticmethod
    def _check_values(h, u):
        if not np.isfinite(h).all() or not all(np.isfinite(block).all() for block in u):
            raise ValueError("h and u must be finite")
        rtol, atol = _symmetry_tolerances(h)
        if not np.allclose(h, h.conj().T, rtol=rtol, atol=atol):
            raise ValueError("h must be Hermitian")

        # Use views and compare one leading-index slab at a time to
        # avoid allocating another full tensor for complex inputs.
        exchanged = u.transpose(1, 0, 3, 2)
        bra_ket = u.transpose(2, 3, 0, 1)
        rtol, atol = _symmetry_tolerances(u)
        for index, block in enumerate(u):
            if not np.allclose(block, exchanged[index], rtol=rtol, atol=atol):
                raise ValueError("u must satisfy simultaneous particle exchange")
            if not np.allclose(block, bra_ket[index].conj(), rtol=rtol, atol=atol):
                raise ValueError("u must satisfy Hermitian bra-ket exchange")
