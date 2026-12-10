"""Hamiltonian action with packed orbital pairs for real spatial integrals."""

import numpy as np

from .determinants import _nonnegative_integer
from .excitation_links import ExcitationLinks, _accumulate_spin
from .integrals import FCIIntegrals, _symmetry_tolerances
from .sigma_vectors import _check_space_integrals
from .sigma_vectors_symmetric import _pack_substitutions


class _PackedSpinLinks:
    """Link lists for E_pr + E_rp off diagonal and E_pp on the diagonal."""

    def __init__(self, spin_links, orbital_pairs):
        pairs = []
        for p, r in zip(*orbital_pairs, strict=True):
            forward = spin_links._for_pair_index(p * spin_links.norb + r)
            if p == r:
                pairs.append(forward)
                continue
            backward = spin_links._for_pair_index(r * spin_links.norb + p)
            # Forward targets contain p and exclude r, and vice versa.
            combined = tuple(
                np.concatenate((first, second))
                for first, second in zip(forward, backward, strict=True)
            )
            for array in combined:
                array.setflags(write=False)
            pairs.append(combined)
        self._pairs = tuple(pairs)

    def _for_pair_index(self, pair):
        return self._pairs[pair]


def _check_real_orbital_integrals(h, u):
    if np.iscomplexobj(h) or np.iscomplexobj(u):
        raise TypeError("the real-orbital kernel requires real h and u arrays")
    rtol, atol = _symmetry_tolerances(h)
    if not np.isfinite(h).all() or not np.allclose(h, h.T, rtol=rtol, atol=atol):
        raise ValueError("real h must be finite and symmetric")

    exchanged_first = u.transpose(2, 1, 0, 3)
    rtol, atol = _symmetry_tolerances(u)
    for p, block in enumerate(u):
        if not np.isfinite(block).all():
            raise ValueError("real u must be finite")
        if not (
            np.allclose(block, exchanged_first[p], rtol=rtol, atol=atol)
            and np.allclose(block, block.swapaxes(0, 2), rtol=rtol, atol=atol)
        ):
            raise ValueError("real u must be symmetric within each orbital pair")


class RealOrbitalHamiltonian:
    """Prepare a reusable FCI action using real orbital-pair symmetry.

    The bare spatial integrals are in physicists' order. In addition to the
    FCIIntegrals contract, require equality under reversing either of the
    orbital pairs (p,r) and (q,s) in u[p,q,r,s]. Packed integrals and combined
    substitution links are prepared once. Coefficient matrices may be complex.
    """

    def __init__(self, links: ExcitationLinks, integrals: FCIIntegrals):
        if not isinstance(links, ExcitationLinks):
            raise TypeError("links must be ExcitationLinks")
        self._space = links.space
        _check_space_integrals(self._space, integrals)
        h, u = integrals.h, integrals.u
        _check_real_orbital_integrals(h, u)

        orbital_pairs = np.triu_indices(self._space.norb)
        first, second = orbital_pairs
        self._alpha = _PackedSpinLinks(links.alpha, orbital_pairs)
        self._beta = (
            self._alpha if links.alpha is links.beta
            else _PackedSpinLinks(links.beta, orbital_pairs)
        )
        self._dtype = np.result_type(h.dtype, u.dtype, np.float32)
        self._nelec = self._space.nalpha + self._space.nbeta
        self._one_body = h[first, second]
        self._interaction = None
        if self._nelec > 1:
            # Cache the contraction part in at least double precision so
            # it can also be used with higher-precision coefficient arrays.
            trace_dtype = np.result_type(self._dtype, np.float64)
            trace = np.einsum("pqqs->ps", u, dtype=trace_dtype)
            self._one_body = self._one_body - 0.5 * trace[first, second]
            self._interaction = u[first[:, None], first, second[:, None], second]
            self._interaction.setflags(write=False)
        self._one_body.setflags(write=False)

    def compute_sigma(
        self, coefficients, *, block_size: int = 8, exchange_symmetric: bool = False,
    ) -> np.ndarray:
        """Apply the electronic Hamiltonian to the full coefficient matrix.

        With exchange_symmetric=True, require equal alpha and beta occupations
        and C = C.T. The string intermediates then use triangular packing.
        Roundoff-level departures from ordinary transpose symmetry are projected
        out. Both paths return a full matrix in the input string order.
        """
        if not isinstance(exchange_symmetric, (bool, np.bool_)):
            raise TypeError("exchange_symmetric must be a boolean")
        if exchange_symmetric and self._space.nalpha != self._space.nbeta:
            raise ValueError("exchange symmetry requires equal alpha and beta electron counts")

        coefficients = self._space.validate_coefficients(coefficients)
        width = _nonnegative_integer(block_size, "block_size")
        if width == 0:
            raise ValueError("block_size must be positive")

        dtype = np.result_type(self._dtype, coefficients.dtype)
        if exchange_symmetric and not np.array_equal(coefficients, coefficients.T):
            rtol, atol = _symmetry_tolerances(coefficients)
            if not np.allclose(coefficients, coefficients.T, rtol=rtol, atol=atol):
                raise ValueError("coefficients must be symmetric under ordinary transpose")
            coefficients = coefficients.astype(dtype, copy=False)
            coefficients = 0.5 * coefficients + 0.5 * coefficients.T
        else:
            coefficients = coefficients.astype(dtype, copy=False)

        result = np.zeros(self._space.shape, dtype=dtype)
        if self._nelec == 0:
            return result

        for pair, element in enumerate(self._one_body.astype(dtype, copy=False)):
            if element != 0:
                _accumulate_spin(self._alpha, pair, coefficients, result, element)
                if not exchange_symmetric:
                    _accumulate_spin(self._beta, pair, coefficients.T, result.T, element)

        if self._interaction is not None:
            self._add_two_body(coefficients, result, width, exchange_symmetric)
        return result + result.T if exchange_symmetric else result

    def _add_two_body(self, coefficients, result, width, exchange_symmetric):
        interaction = self._interaction
        pair_count = len(interaction)
        width = min(width, pair_count)

        ncolumns = self._space.size
        if exchange_symmetric:
            upper = np.triu_indices(self._space.shape[0])
            lower = upper[::-1]
            ncolumns = len(upper[0])
            addresses = np.empty(self._space.shape, dtype=np.intp)
            addresses[upper] = addresses[lower] = np.arange(ncolumns)
            scratch = np.zeros_like(result)

        substituted = np.empty((width, ncolumns), dtype=result.dtype)
        mixed = np.empty_like(substituted)
        for start_in in range(0, pair_count, width):
            stop_in = min(start_in + width, pair_count)
            right = substituted[:stop_in - start_in]
            if exchange_symmetric:
                _pack_substitutions(
                    self._alpha, start_in, coefficients, right, upper, lower, scratch,
                )
            else:
                right.fill(0)
                matrices = right.reshape(-1, *self._space.shape)
                for pair, matrix in enumerate(matrices, start_in):
                    _accumulate_spin(self._alpha, pair, coefficients, matrix, 1)
                    _accumulate_spin(self._beta, pair, coefficients.T, matrix.T, 1)

            for start_out in range(0, pair_count, width):
                stop_out = min(start_out + width, pair_count)
                left = mixed[:stop_out - start_out]
                np.matmul(interaction[start_out:stop_out, start_in:stop_in], right, out=left)
                if exchange_symmetric:
                    for pair, row in enumerate(left, start_out):
                        sources, targets, signs = self._alpha._for_pair_index(pair)
                        result[targets] += (0.5 * signs)[:, None] * row[addresses[sources]]
                else:
                    matrices = left.reshape(-1, *self._space.shape)
                    for pair, matrix in enumerate(matrices, start_out):
                        _accumulate_spin(self._alpha, pair, matrix, result, 0.5)
                        _accumulate_spin(self._beta, pair, matrix.T, result.T, 0.5)
