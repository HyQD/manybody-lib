"""Multiplier residuals for closed-shell CCSDT with compact intermediates."""

from .._triples import ccsdt_amplitudes
from .._triples_kernels import (
    DEFAULT_LAMBDA_CACHE_BYTES,
    PreparedLeftResidual,
    left_residual,
)


def compute_rhs_l(f, u, t1, t2, t3, l1, l2, l3):
    """Return bilinear Lagrangian singles, doubles, and triples residuals in virtual-first order."""
    values = ccsdt_amplitudes(t1, t2, t3, left=(l1, l2, l3))
    return left_residual(f, u, values[:3], values[3:])


def prepare_rhs_l(f, u, t1, t2, t3, *, max_cache_bytes=DEFAULT_LAMBDA_CACHE_BYTES):
    """Prepare the affine Lambda residual while the inputs stay fixed.

    The evaluator borrows the Fock matrix, integrals, and cluster amplitude
    arrays. Keep them unchanged for its lifetime. Call it with the left
    amplitudes for the full residual, use ``.apply(*left)`` for the linear
    action, and use ``.source`` for the residual at zero Lambda.
    ``max_cache_bytes`` limits the additional cache, which holds one array of
    the size of ``t3`` if that fits.
    """
    return PreparedLeftResidual(
        f, u, ccsdt_amplitudes(t1, t2, t3), ccsdt_amplitudes, max_cache_bytes
    )


__all__ = ["compute_rhs_l", "prepare_rhs_l"]
