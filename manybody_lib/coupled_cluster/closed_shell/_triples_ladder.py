"""Four-virtual ladders of the compact triples equations in pair sectors.

The dressed ladder operator is

    W[ab,ef] = u~[ab,ef] + sum_mn t2[ab,mn] u[mn,ef] ,

where u~ is T1 dressed. Simultaneous exchange of two columns leaves W, T2 and
T3 unchanged. The combinations that are even or odd under exchange of one pair
of labels therefore decouple, and only ordered virtual and occupied pairs are
needed. That takes a quarter of the multiplications. Rows of W are formed a few
at a time, so no second four-virtual array is stored.
"""

import numpy as np

from . import _triples_program


class _Pairs:
    """Pack T2 and T3 into matrices over ordered virtual and occupied pairs."""

    def __init__(self, nvir, nocc, dtype):
        self.nvir, self.nocc = nvir, nocc
        i, j = np.tril_indices(nocc)
        self._lower, self._upper = i * nocc + j, j * nocc + i
        distinct = np.flatnonzero(i != j)
        self._strict = self._lower[distinct], self._upper[distinct]
        self.columns = tuple(
            (nvir * nocc + 1) * size for size in (len(i), len(distinct))
        )
        # A diagonal occupied pair occurs once in the sum over both orders.
        # Keep the real weights in the precision of the packed amplitudes.
        half = np.ones(i.size, dtype=np.empty((), dtype=dtype).real.dtype)
        half[i == j] = 0.5
        triples = np.broadcast_to(half[:, None], (nvir, len(i), nocc))
        self.occupied_weight = np.concatenate((triples.ravel(), half))

    def rows(self, start, stop=None):
        """Return the rows of the pairs a >= b for a in a range, or for one a."""
        stop = start + 1 if stop is None else stop
        return slice(start * (start + 1) // 2, stop * (stop + 1) // 2)

    def pack(self, t2, t3, start, stop, dtype):
        """Return the even and odd combinations for a range of first labels."""
        offset = self.rows(0, start).stop
        count = self.rows(0, stop).stop - offset
        sectors = tuple(np.empty((count, size), dtype=dtype) for size in self.columns)
        nvir, nocc = self.nvir, self.nocc
        for a in range(start, stop):
            rows = self.rows(a)
            rows = slice(rows.start - offset, rows.stop - offset)
            triples = t3[a, : a + 1].reshape(a + 1, nvir, nocc**2, nocc)
            doubles = t2[a, : a + 1].reshape(a + 1, nocc**2)
            for sector, (lower, upper), combine in zip(
                sectors,
                ((self._lower, self._upper), self._strict),
                (np.add, np.subtract),
                strict=True,
            ):
                split = nvir * len(lower) * nocc
                # Promote before the pair arithmetic so a narrow input
                # cannot round away a component of the wider residual.
                sector[rows, :split] = combine(
                    triples[:, :, lower], triples[:, :, upper], dtype=dtype
                ).reshape(a + 1, -1)
                sector[rows, split:] = combine(
                    doubles[:, lower], doubles[:, upper], dtype=dtype
                )
        return sectors

    def unpack(self, even, odd, a, t2, t3):
        """Add half of the ladder for the pairs a >= b.

        The residuals are summed over column permutations later, so each
        distinct pair also carries the contribution of its exchange.
        """
        nvir, nocc = self.nvir, self.nocc
        weight = np.full(a + 1, 0.5, dtype=even.real.dtype)
        weight[a] = 0.25
        split_even = nvir * len(self._lower) * nocc
        split_odd = nvir * len(self._strict[0]) * nocc
        lower, upper = self._strict

        full = np.empty((a + 1, nvir, nocc**2, nocc), dtype=even.dtype)
        block = even[:, :split_even].reshape(a + 1, nvir, -1, nocc)
        full[:, :, self._lower] = block
        full[:, :, self._upper] = block
        if len(lower):
            block = odd[:, :split_odd].reshape(a + 1, nvir, -1, nocc)
            full[:, :, lower] += block
            full[:, :, upper] -= block
        full *= weight[:, None, None, None]
        t3[a, : a + 1] += full.reshape(t3[a, : a + 1].shape)

        pair = np.empty((a + 1, nocc**2), dtype=even.dtype)
        pair[:, self._lower] = even[:, split_even:]
        pair[:, self._upper] = even[:, split_even:]
        pair[:, lower] += odd[:, split_odd:]
        pair[:, upper] -= odd[:, split_odd:]
        pair *= weight[:, None]
        t2[a, : a + 1] += pair.reshape(a + 1, nocc, nocc)


def _ranges(nvir, itemsize):
    """Split the first label so that a few rows of W fit in one block."""
    limit = max(1, _triples_program._BLOCK_BYTES // (2 * nvir**2 * itemsize))
    start = 0
    while start < nvir:
        stop, rows = start + 1, start + 1
        while stop < nvir and rows + stop + 1 <= limit:
            stop += 1
            rows += stop
        yield start, stop
        start = stop


def _operator_rows(blocks, t1, t2, pairs, start, stop, dtype):
    """Form W[ab,ef] for the pairs a >= b with a in a range."""
    nvir, nocc = pairs.nvir, pairs.nocc
    vvvv, ovvv, oovv = (blocks[f"bare_{s}"] for s in ("vvvv", "ovvv", "oovv"))
    offset = pairs.rows(start).start
    count = pairs.rows(start, stop).stop - offset
    result = np.empty((count, nvir, nvir), dtype=dtype)
    tau = np.empty((count, nocc, nocc), dtype=dtype)
    for a in range(start, stop):
        rows = pairs.rows(a)
        rows = slice(rows.start - offset, rows.stop - offset)
        block = result[rows]
        block[...] = vvvv[a, : a + 1]
        tau[rows] = t2[a, : a + 1]
        if t1 is not None:
            block -= np.tensordot(t1[a], ovvv[:, : a + 1], axes=1)
            block -= np.tensordot(t1[: a + 1], ovvv[:, a], axes=1).swapaxes(1, 2)
            tau[rows] += np.multiply(
                t1[a][:, None], t1[: a + 1, None, :], dtype=dtype
            )
    result += np.tensordot(tau, oovv, axes=2)
    return result


def _split_virtual(operator, lower, upper):
    flat = operator.reshape(len(operator), -1)
    direct, exchanged = flat[:, lower], flat[:, upper]
    return direct + exchanged, direct - exchanged


def _virtual_pairs(nvir):
    e, f = np.tril_indices(nvir)
    return e * nvir + f, f * nvir + e, np.flatnonzero(e == f)


def add_right_ladder(doubles, triples, blocks, t1, t2, t3):
    """Add the ladder terms to both representatives of the right residual."""
    nvir, nocc = t2.shape[0], t2.shape[-1]
    dtype = triples.dtype
    pairs = _Pairs(nvir, nocc, dtype)
    lower, upper, diagonal = _virtual_pairs(nvir)
    amplitudes = pairs.pack(t2, t3, 0, nvir, dtype)
    for start, stop in _ranges(nvir, dtype.itemsize):
        operator = _split_virtual(
            _operator_rows(blocks, t1, t2, pairs, start, stop, dtype), lower, upper
        )
        operator[0][:, diagonal] *= 0.5
        even, odd = (w @ t for w, t in zip(operator, amplitudes, strict=True))
        offset = pairs.rows(start).start
        for a in range(start, stop):
            rows = pairs.rows(a)
            rows = slice(rows.start - offset, rows.stop - offset)
            pairs.unpack(even[rows], odd[rows], a, doubles, triples)


def _density_rows(left, amplitudes, pairs, lower, upper):
    """Contract left rows with T over all spectators of the ladder."""
    even = (left[0] * pairs.occupied_weight) @ amplitudes[0].T
    odd = left[1] @ amplitudes[1].T
    nvir = pairs.nvir
    density = np.empty((len(even), nvir**2), dtype=even.dtype)
    density[:, lower] = 0.5 * (even + odd)
    density[:, upper] = 0.5 * (even - odd)
    return density.reshape(-1, nvir, nvir)


def _halve_diagonal(left, pairs, start, stop):
    offset = pairs.rows(start).start
    diagonal = [pairs.rows(a).stop - 1 - offset for a in range(start, stop)]
    for sector in left:
        sector[diagonal] *= 0.5


def add_left_ladder(derivatives, blocks, t1, t2, t3, l2, l3):
    """Add the transposed ladders and the derivatives of their operator.

    ``derivatives`` maps t1_bar, t2_bar, and t3_bar to arrays. The singles
    entry is absent in RCCDT. ``l2`` and ``l3`` are the seeds R2_bar, R3_bar.
    """
    nvir, nocc = t2.shape[0], t2.shape[-1]
    dtype = derivatives["t3_bar"].dtype
    pairs = _Pairs(nvir, nocc, dtype)
    lower, upper, _ = _virtual_pairs(nvir)
    amplitudes = pairs.pack(t2, t3, 0, nvir, dtype)
    results = tuple(np.zeros_like(sector) for sector in amplitudes)
    singles = derivatives.get("t1_bar")
    doubles = derivatives["t2_bar"]
    for start, stop in _ranges(nvir, dtype.itemsize):
        left = pairs.pack(l2, l3, start, stop, dtype)
        _halve_diagonal(left, pairs, start, stop)
        operator = _split_virtual(
            _operator_rows(blocks, t1, t2, pairs, start, stop, dtype), lower, upper
        )
        for result, w, x in zip(results, operator, left, strict=True):
            result += w.T @ x
        del operator
        density = _density_rows(left, amplitudes, pairs, lower, upper)
        tau = np.tensordot(density, blocks["bare_oovv"], axes=((1, 2), (2, 3)))
        offset = pairs.rows(start).start
        for a in range(start, stop):
            rows = pairs.rows(a)
            rows = slice(rows.start - offset, rows.stop - offset)
            doubles[a, : a + 1] += tau[rows]
            if singles is not None:
                dressed = blocks["u_ovvv"]
                block = density[rows]
                singles[a] -= np.tensordot(dressed[:, : a + 1], block, axes=3)
                singles[: a + 1] -= np.tensordot(
                    block.swapaxes(1, 2), dressed[:, a], axes=((1, 2), (1, 2))
                )
    for a in range(nvir):
        rows = pairs.rows(a)
        pairs.unpack(
            results[0][rows], results[1][rows], a, doubles, derivatives["t3_bar"]
        )


def ladder_density(t2, t3, l2, l3, dtype):
    """Yield (a, rows) of the dressed four-virtual density for b <= a.

    Each yielded block is Gamma[a, :a+1] for the spin-summed density that
    enters the energy with a factor of one half.
    """
    nvir, nocc = t2.shape[0], t2.shape[-1]
    pairs = _Pairs(nvir, nocc, dtype)
    lower, upper, _ = _virtual_pairs(nvir)
    amplitudes = pairs.pack(t2, t3, 0, nvir, dtype)
    for start, stop in _ranges(nvir, dtype.itemsize):
        left = pairs.pack(l2, l3, start, stop, dtype)
        density = _density_rows(left, amplitudes, pairs, lower, upper)
        offset = pairs.rows(start).start
        for a in range(start, stop):
            rows = pairs.rows(a)
            yield a, density[rows.start - offset : rows.stop - offset]
