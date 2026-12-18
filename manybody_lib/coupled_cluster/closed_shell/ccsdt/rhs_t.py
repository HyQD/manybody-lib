"""Right residuals for closed-shell CCSDT with compact intermediates."""

from .._triples import ccsdt_amplitudes
from .._triples_kernels import right_residual
from .rhs_t_ref import compute_correlation_energy as compute_correlation_energy


def compute_rhs_t(f, u, t1, t2, t3):
    """Return metric-resolved singles, doubles, and triples residuals in virtual-first order."""

    return right_residual(f, u, ccsdt_amplitudes(t1, t2, t3))


__all__ = ["compute_correlation_energy", "compute_rhs_t"]
