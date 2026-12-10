"""Reusable signed substitutions between FCI occupation strings."""

from dataclasses import dataclass, field
from math import comb

import numpy as np

from .determinants import DeterminantSpace, _nonnegative_integer, _occupied_indices


@dataclass(frozen=True, eq=False, slots=True, init=False)
class _SpinLinks:
    """Pack one spin's links into contiguous slices for ordered pairs."""

    norb: int
    _offsets: np.ndarray = field(repr=False)
    _sources: np.ndarray = field(repr=False)
    _targets: np.ndarray = field(repr=False)
    _signs: np.ndarray = field(repr=False)

    def __init__(self, strings):
        norb, nelec = strings.norb, strings.nelec
        count = strings.nstrings * nelec * (norb - nelec + 1)
        if count > np.iinfo(np.intp).max:
            raise OverflowError("excitation links exceed the NumPy index range")

        diagonal = comb(norb - 1, nelec - 1) if nelec else 0
        off_diagonal = comb(norb - 2, nelec - 1) if 0 < nelec < norb else 0
        offsets = np.full(norb * norb + 1, off_diagonal, dtype=np.intp)
        offsets[0] = 0
        np.fill_diagonal(offsets[1:].reshape(norb, norb), diagonal)
        np.cumsum(offsets, out=offsets)

        sources = np.empty(count, dtype=np.intp)
        targets = np.empty(count, dtype=np.intp)
        signs = np.empty(count, dtype=np.int8)
        if count:
            cursor = offsets[:-1].copy()
            addresses = {mask: index for index, mask in enumerate(strings)}
            orbitals = (1 << norb) - 1
            for mask, source in addresses.items():
                virtuals = tuple(_occupied_indices(orbitals ^ mask))
                for q in _occupied_indices(mask):
                    pair = q * norb + q
                    index = cursor[pair]
                    sources[index] = targets[index] = source
                    signs[index] = 1
                    cursor[pair] += 1

                    without_q = mask ^ (1 << q)
                    for p in virtuals:
                        pair = p * norb + q
                        index = cursor[pair]
                        sources[index] = source
                        targets[index] = addresses[without_q | (1 << p)]
                        # The annihilation and creation parities cancel
                        # except for occupied orbitals strictly between p and q.
                        lower, upper = min(p, q), max(p, q)
                        between = (1 << upper) - (1 << (lower + 1))
                        signs[index] = 1 - 2 * ((mask & between).bit_count() % 2)
                        cursor[pair] += 1

        object.__setattr__(self, "norb", norb)
        for name, array in (
            ("_offsets", offsets), ("_sources", sources),
            ("_targets", targets), ("_signs", signs),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def nbytes(self) -> int:
        return (
            self._offsets.nbytes + self._sources.nbytes
            + self._targets.nbytes + self._signs.nbytes
        )

    def for_pair(self, p: int, q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return read-only source indices, target indices, and signs."""
        p = _nonnegative_integer(p, "p")
        q = _nonnegative_integer(q, "q")
        if p >= self.norb or q >= self.norb:
            raise ValueError("p and q must be orbital indices in this sector")
        return self._for_pair_index(p * self.norb + q)

    def _for_pair_index(self, pair):
        start, end = self._offsets[pair:pair + 2]
        links = slice(start, end)
        return self._sources[links], self._targets[links], self._signs[links]


@dataclass(frozen=True, eq=False, slots=True, init=False)
class ExcitationLinks:
    """Signed alpha and beta links for a fixed determinant space.

    Each spin's `.for_pair(p, q)` gives links for creating at p after
    annihilating at q. The arrays include occupied diagonal links with
    sign +1. A link table can be reused with any integrals in the space.
    """

    space: DeterminantSpace
    alpha: _SpinLinks
    beta: _SpinLinks

    def __init__(self, space: DeterminantSpace):
        if not isinstance(space, DeterminantSpace):
            raise TypeError("space must be a DeterminantSpace")
        alpha = _SpinLinks(space.alpha)
        beta = alpha if space.alpha == space.beta else _SpinLinks(space.beta)
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)

    @property
    def nbytes(self) -> int:
        """Bytes in the retained index and sign arrays."""
        return self.alpha.nbytes + (0 if self.alpha is self.beta else self.beta.nbytes)


def _floating_coefficients(links, coefficients):
    if not isinstance(links, ExcitationLinks):
        raise TypeError("links must be ExcitationLinks")
    coefficients = links.space.validate_coefficients(coefficients)
    return np.asarray(coefficients, dtype=np.result_type(coefficients.dtype, np.float32))


def _accumulate_spin(links, pair, coefficients, result, scale):
    sources, targets, signs = links._for_pair_index(pair)
    if sources.size:
        # Targets are unique for a fixed ordered pair within one spin.
        result[targets] += (scale * signs)[:, None] * coefficients[sources]


def _accumulate_pair(links, pair, coefficients, result, scale=1):
    _accumulate_spin(links.alpha, pair, coefficients, result, scale)
    _accumulate_spin(links.beta, pair, coefficients.T, result.T, scale)


def _fill_substitutions(links, start, coefficients, batch):
    """Fill a batch of consecutive spin-free ordered-pair actions."""
    batch.fill(0)
    for pair, result in enumerate(batch, start):
        _accumulate_pair(links, pair, coefficients, result)
