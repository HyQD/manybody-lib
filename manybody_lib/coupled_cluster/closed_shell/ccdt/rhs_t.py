"""Right residuals for closed-shell CCDT with compact intermediates."""

from .._triples import ccdt_amplitudes
from .._triples_kernels import right_residual
from .rhs_t_ref import compute_correlation_energy as compute_correlation_energy


def compute_rhs_t(f, u, t2, t3):
    """Return metric-resolved doubles and triples residuals in virtual-first order."""

    return right_residual(f, u, ccdt_amplitudes(t2, t3))


__all__ = ["compute_correlation_energy", "compute_rhs_t"]
