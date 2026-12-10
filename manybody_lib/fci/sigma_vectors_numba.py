"""FCI Hamiltonian action with compiled determinant gathers and scatters."""

from functools import cached_property

import numpy as np

from .determinants import _nonnegative_integer
from .excitation_links import ExcitationLinks, _accumulate_spin
from .integrals import FCIIntegrals, _symmetry_tolerances
from .sigma_vectors import _check_space_integrals, compute_sigma
from .sigma_vectors_real import RealOrbitalHamiltonian
from .sigma_vectors_symmetric import compute_sigma_symmetric


_COMPILED_DTYPES = {np.dtype(kind) for kind in ("float32", "float64", "complex64", "complex128")}


def _source_tables(spin_links, pair_count, nstrings):
    sources = np.full((pair_count, nstrings), -1, dtype=np.intp)
    signs = np.zeros((pair_count, nstrings), dtype=np.int8)
    for pair in range(pair_count):
        source, target, sign = spin_links._for_pair_index(pair)
        sources[pair, target] = source
        signs[pair, target] = sign
    sources.setflags(write=False)
    signs.setflags(write=False)
    return sources, signs


def _sparse_links(spin_links, pair_count):
    groups = [spin_links._for_pair_index(pair) for pair in range(pair_count)]
    offsets = np.empty(pair_count + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum([group[0].size for group in groups], out=offsets[1:])
    arrays = (offsets, *(np.concatenate(field) for field in zip(*groups, strict=True)))
    for array in arrays:
        array.setflags(write=False)
    return arrays


class NumbaFCIHamiltonian:
    """Reuse a compiled FCI action with ordered or real-packed orbital pairs.

    Numba handles determinant gathers and scatters, and NumPy performs the
    orbital-pair matrix products. Set `parallel=True` on the action to use
    Numba's parallel CPU backend. Select its OpenMP threading layer before
    the first parallel Numba use if OpenMP is desired.

    Ordered pairs support real or complex integrals. Set `real_orbitals=True`
    to validate and pack the extra pair symmetry of real integrals. Either
    mode accepts real or complex coefficient matrices.
    """

    def __init__(
        self, links: ExcitationLinks, integrals: FCIIntegrals, *, real_orbitals: bool = False,
    ):
        if not isinstance(links, ExcitationLinks):
            raise TypeError("links must be ExcitationLinks")
        if not isinstance(real_orbitals, (bool, np.bool_)):
            raise TypeError("real_orbitals must be a boolean")
        self._space = links.space
        _check_space_integrals(self._space, integrals)
        self._links = links
        self._integrals = integrals
        self._nelec = self._space.nalpha + self._space.nbeta

        self._real = RealOrbitalHamiltonian(links, integrals) if real_orbitals else None
        if self._real is None:
            self._alpha, self._beta = links.alpha, links.beta
            self._pair_count = self._space.norb**2
            self._first, self._second = np.divmod(np.arange(self._pair_count), self._space.norb or 1)
        else:
            self._alpha, self._beta = self._real._alpha, self._real._beta
            self._pair_count = self._real._one_body.size

    @cached_property
    def _alpha_tables(self):
        return _source_tables(self._alpha, self._pair_count, self._space.shape[0])

    @cached_property
    def _beta_tables(self):
        if self._alpha is self._beta:
            return self._alpha_tables
        return _source_tables(self._beta, self._pair_count, self._space.shape[1])

    @cached_property
    def _beta_links(self):
        return _sparse_links(self._beta, self._pair_count)

    @cached_property
    def _symmetric_addresses(self):
        upper = np.triu_indices(self._space.shape[0])
        addresses = np.empty(self._space.shape, dtype=np.intp)
        addresses[upper] = addresses[upper[::-1]] = np.arange(len(upper[0]))
        addresses.setflags(write=False)
        return addresses

    def compute_sigma(
        self, coefficients, *, block_size: int = 8, exchange_symmetric: bool = False,
        parallel: bool = False,
    ) -> np.ndarray:
        """Apply H, packing the string intermediates when C is transpose-symmetric.

        Exchange symmetry requires equal alpha and beta electron counts.
        The input and result are both full alpha-by-beta coefficient matrices.
        Unsupported Numba dtypes use the corresponding NumPy action.
        """
        if not all(isinstance(flag, (bool, np.bool_)) for flag in (exchange_symmetric, parallel)):
            raise TypeError("exchange_symmetric and parallel must be booleans")
        if exchange_symmetric and self._space.nalpha != self._space.nbeta:
            raise ValueError("exchange symmetry requires equal alpha and beta electron counts")
        coefficients = self._space.validate_coefficients(coefficients)
        width = _nonnegative_integer(block_size, "block_size")
        if width == 0:
            raise ValueError("block_size must be positive")

        h, u = self._integrals.h, self._integrals.u
        dtype = np.result_type(h.dtype, u.dtype, coefficients.dtype, np.float32)
        if dtype not in _COMPILED_DTYPES:
            if self._real is not None:
                return self._real.compute_sigma(
                    coefficients, block_size=width, exchange_symmetric=exchange_symmetric,
                )
            action = compute_sigma_symmetric if exchange_symmetric else compute_sigma
            return action(self._links, self._integrals, coefficients, block_size=width)

        project = exchange_symmetric and not np.array_equal(coefficients, coefficients.T)
        if project:
            rtol, atol = _symmetry_tolerances(coefficients)
            if not np.allclose(coefficients, coefficients.T, rtol=rtol, atol=atol):
                raise ValueError("coefficients must be symmetric under ordinary transpose")
        coefficients = np.asarray(coefficients, dtype=dtype)
        if project:
            coefficients = 0.5 * coefficients + 0.5 * coefficients.T

        result = np.zeros(self._space.shape, dtype=dtype)
        if self._nelec == 0:
            return result

        if self._real is not None:
            one_body = self._real._one_body.astype(dtype, copy=False)
        else:
            one_body = h
            if self._nelec > 1:
                one_body = one_body - 0.5 * np.einsum("pqqs->ps", u, dtype=dtype)
        for pair, element in enumerate(one_body.flat):
            if element != 0:
                _accumulate_spin(self._alpha, pair, coefficients, result, element)
                if not exchange_symmetric:
                    _accumulate_spin(self._beta, pair, coefficients.T, result.T, element)

        if self._nelec > 1:
            self._add_two_body(coefficients, result, width, exchange_symmetric, parallel)
        return result + result.T if exchange_symmetric else result

    def _add_two_body(self, coefficients, result, width, exchange_symmetric, parallel):
        from ._numba_sigma_actions import parallel_actions, serial_actions

        gather_full, gather_symmetric, scatter_full, scatter_symmetric = (
            parallel_actions if parallel else serial_actions
        )
        nstrings = self._space.shape[0]
        if exchange_symmetric:
            ncolumns = nstrings * (nstrings + 1) // 2
            gather, scatter = gather_symmetric, scatter_symmetric
            gather_tables = self._alpha_tables
            scatter_tables = (*self._alpha_tables, self._symmetric_addresses)
        else:
            ncolumns = self._space.size
            gather, scatter = gather_full, scatter_full
            gather_tables = (*self._alpha_tables, *self._beta_tables)
            scatter_tables = (*self._alpha_tables, *self._beta_links)

        width = min(width, self._pair_count)
        substituted = np.empty((width, ncolumns), dtype=result.dtype)
        mixed = np.empty_like(substituted)
        for start_in in range(0, self._pair_count, width):
            stop_in = min(start_in + width, self._pair_count)
            input_pairs = slice(start_in, stop_in)
            right = substituted[:stop_in - start_in]
            gather(coefficients, *gather_tables, start_in, right)

            for start_out in range(0, self._pair_count, width):
                stop_out = min(start_out + width, self._pair_count)
                output_pairs = slice(start_out, stop_out)
                left = mixed[:stop_out - start_out]
                if self._real is not None:
                    interaction = self._real._interaction[output_pairs, input_pairs]
                else:
                    p = self._first[output_pairs, None]
                    r = self._second[output_pairs, None]
                    q = self._first[input_pairs]
                    s = self._second[input_pairs]
                    interaction = self._integrals.u[p, q, r, s]
                np.matmul(interaction, right, out=left)
                scatter(left, *scatter_tables, start_out, result)
