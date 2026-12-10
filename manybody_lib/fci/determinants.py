"""Alpha and beta occupation strings for full configuration interaction."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from math import comb
from numbers import Integral

import numpy as np


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return int(value)


def _occupied_indices(mask):
    while mask:
        lowest_bit = mask & -mask
        yield lowest_bit.bit_length() - 1
        mask ^= lowest_bit


@dataclass(frozen=True, slots=True)
class OccupationStrings:
    """One spin sector, ordered by increasing integer occupation mask.

    Bit `p` marks orbital `p` as occupied. Masks use Python integers and
    can represent orbital indices above 63. The vacuum sector contains
    exactly one mask, zero.
    """

    norb: int
    nelec: int

    def __post_init__(self):
        norb = _nonnegative_integer(self.norb, "norb")
        nelec = _nonnegative_integer(self.nelec, "nelec")
        if nelec > norb:
            raise ValueError("nelec must not exceed norb")
        object.__setattr__(self, "norb", norb)
        object.__setattr__(self, "nelec", nelec)

    @property
    def nstrings(self) -> int:
        return comb(self.norb, self.nelec)

    def __iter__(self) -> Iterator[int]:
        if self.nelec == 0:
            yield 0
            return
        mask = (1 << self.nelec) - 1
        limit = 1 << self.norb
        while mask < limit:
            yield mask
            # Carry the lowest set bit and repack the rest of the displaced
            # bits at the bottom to get the next mask with this population.
            lowest_bit = mask & -mask
            advanced = mask + lowest_bit
            displaced = ((mask ^ advanced) // lowest_bit) >> 2
            mask = advanced | displaced

    def address(self, mask: int) -> int:
        """Return the zero-based index of a mask in this spin sector."""
        mask = _nonnegative_integer(mask, "mask")
        if mask.bit_length() > self.norb or mask.bit_count() != self.nelec:
            raise ValueError("mask must belong to this occupation sector")
        address = 0
        for position, orbital in enumerate(_occupied_indices(mask), 1):
            # Count strings with a lower orbital in this position and
            # the same higher occupied orbitals.
            address += comb(orbital, position)
        return address


@dataclass(frozen=True, slots=True)
class DeterminantSpace:
    """Product of fixed-alpha and fixed-beta string sectors.

    Coefficients are indexed by alpha address along the rows and beta
    address along the columns. A basis ket places all alpha creation
    operators before all beta creation operators, with increasing
    spatial orbital index within each spin in the written product.
    """

    norb: int
    nalpha: int
    nbeta: int
    alpha: OccupationStrings = field(init=False, repr=False)
    beta: OccupationStrings = field(init=False, repr=False)

    def __post_init__(self):
        alpha = OccupationStrings(self.norb, self.nalpha)
        beta = OccupationStrings(alpha.norb, self.nbeta)
        object.__setattr__(self, "norb", alpha.norb)
        object.__setattr__(self, "nalpha", alpha.nelec)
        object.__setattr__(self, "nbeta", beta.nelec)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)

    @property
    def shape(self) -> tuple[int, int]:
        return self.alpha.nstrings, self.beta.nstrings

    @property
    def size(self) -> int:
        return self.alpha.nstrings * self.beta.nstrings

    def validate_coefficients(self, coefficients) -> np.ndarray:
        """Return the finite coefficient matrix as an array of its original dtype."""
        coefficients = np.asarray(coefficients)
        if coefficients.shape != self.shape:
            raise ValueError(f"coefficients must have shape {self.shape}")
        if coefficients.dtype.kind not in "iufc":
            raise TypeError("coefficients must be real or complex numeric values")
        if not np.isfinite(coefficients).all():
            raise ValueError("coefficients must be finite")
        return coefficients
