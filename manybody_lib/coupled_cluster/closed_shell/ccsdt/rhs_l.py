"""Multiplier residuals for closed-shell CCSDT with factorized intermediates."""

from .._prepared_lambda import DEFAULT_LAMBDA_CACHE_BYTES, LambdaResidual
from .._triples import ccsdt_amplitudes
from ._intermediate_specs import (
    LEFT_AMPLITUDE_PRODUCTS,
    LEFT_DOUBLES,
    LEFT_DOUBLES_PAIR,
    LEFT_INTERMEDIATES,
    LEFT_SHARED_DENSITY,
    LEFT_SINGLES,
    LEFT_TRIPLES,
    LEFT_TRIPLES_GROUPS,
)


_LAMBDA = LambdaResidual(
    ccsdt_amplitudes,
    (LEFT_SINGLES, LEFT_DOUBLES, LEFT_TRIPLES),
    LEFT_INTERMEDIATES,
    LEFT_AMPLITUDE_PRODUCTS,
    LEFT_DOUBLES_PAIR,
    LEFT_TRIPLES_GROUPS,
    LEFT_SHARED_DENSITY,
)


def compute_rhs_l(f, u, t1, t2, t3, l1, l2, l3):
    """Return bilinear Lagrangian singles, doubles, and triples residuals in virtual-first order."""
    return _LAMBDA.compute(f, u, (t1, t2, t3), (l1, l2, l3))


def prepare_rhs_l(f, u, t1, t2, t3, *, max_cache_bytes=DEFAULT_LAMBDA_CACHE_BYTES):
    """Prepare the affine Lambda residual while the inputs stay fixed.

    The evaluator borrows the Fock matrix, integrals, and cluster amplitude
    arrays. Keep them unchanged for its lifetime. Call it with the left
    amplitudes for the full residual, use ``.apply(*left)`` for the linear
    action, and use ``.source`` for the residual at zero Lambda.
    ``max_cache_bytes`` limits the additional weighted-amplitude cache.
    """
    return _LAMBDA.prepare(f, u, (t1, t2, t3), max_cache_bytes=max_cache_bytes)


__all__ = ["compute_rhs_l", "prepare_rhs_l"]
