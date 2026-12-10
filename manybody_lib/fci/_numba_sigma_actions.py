"""Compiled FCI gather and scatter loops for dense coefficient matrices."""

import numpy as np
from numba import njit, prange


def _compile_actions(worker_range, *, parallel):
    # Closing over the loop kind keeps serial and parallel dispatchers in
    # distinct Numba disk cache entries.
    @njit(cache=True, nogil=True, parallel=parallel)
    def gather_full(
        coefficients, alpha_sources, alpha_signs, beta_sources, beta_signs,
        start, target,
    ):
        nalpha, nbeta = coefficients.shape
        for tile_index in worker_range(target.shape[0]):
            pair = start + np.intp(tile_index)
            for alpha in range(nalpha):
                alpha_source = alpha_sources[pair, alpha]
                alpha_sign = alpha_signs[pair, alpha]
                offset = alpha * nbeta
                for beta in range(nbeta):
                    beta_source = beta_sources[pair, beta]
                    value = 0
                    if alpha_source >= 0:
                        value = alpha_sign * coefficients[alpha_source, beta]
                    if beta_source >= 0:
                        value += beta_signs[pair, beta] * coefficients[alpha, beta_source]
                    target[tile_index, offset + beta] = value

    @njit(cache=True, nogil=True, parallel=parallel)
    def gather_symmetric(coefficients, alpha_sources, alpha_signs, start, target):
        nstrings = coefficients.shape[0]
        for tile_index in worker_range(target.shape[0]):
            pair = start + np.intp(tile_index)
            packed_index = 0
            for alpha in range(nstrings):
                alpha_source = alpha_sources[pair, alpha]
                alpha_sign = alpha_signs[pair, alpha]
                for beta in range(alpha, nstrings):
                    beta_source = alpha_sources[pair, beta]
                    value = 0
                    if alpha_source >= 0:
                        value = alpha_sign * coefficients[alpha_source, beta]
                    if beta_source >= 0:
                        value += alpha_signs[pair, beta] * coefficients[beta_source, alpha]
                    target[tile_index, packed_index] = value
                    packed_index += 1

    @njit(cache=True, nogil=True, parallel=parallel)
    def scatter_full(
        mixed, alpha_sources, alpha_signs, beta_offsets, beta_sources,
        beta_targets, beta_signs, start, result,
    ):
        nalpha, nbeta = result.shape
        # Each worker owns a full destination row, including its beta updates.
        for alpha_index in worker_range(nalpha):
            alpha = np.intp(alpha_index)
            output_offset = alpha * nbeta
            for tile_index in range(mixed.shape[0]):
                pair = start + tile_index
                alpha_source = alpha_sources[pair, alpha]
                if alpha_source >= 0:
                    input_offset = alpha_source * nbeta
                    scale = 0.5 * alpha_signs[pair, alpha]
                    for beta in range(nbeta):
                        result[alpha, beta] += scale * mixed[tile_index, input_offset + beta]

                for link in range(beta_offsets[pair], beta_offsets[pair + 1]):
                    source = beta_sources[link]
                    target = beta_targets[link]
                    scale = 0.5 * beta_signs[link]
                    result[alpha, target] += scale * mixed[tile_index, output_offset + source]

    @njit(cache=True, nogil=True, parallel=parallel)
    def scatter_symmetric(mixed, alpha_sources, alpha_signs, addresses, start, result):
        nstrings = result.shape[0]
        for alpha_index in worker_range(nstrings):
            alpha = np.intp(alpha_index)
            for tile_index in range(mixed.shape[0]):
                pair = start + tile_index
                source = alpha_sources[pair, alpha]
                if source >= 0:
                    scale = 0.5 * alpha_signs[pair, alpha]
                    for beta in range(nstrings):
                        packed_index = addresses[source, beta]
                        result[alpha, beta] += scale * mixed[tile_index, packed_index]

    return gather_full, gather_symmetric, scatter_full, scatter_symmetric


serial_actions = _compile_actions(range, parallel=False)
parallel_actions = _compile_actions(prange, parallel=True)
