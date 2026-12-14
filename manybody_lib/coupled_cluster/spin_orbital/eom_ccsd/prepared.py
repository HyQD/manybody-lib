"""Prepare a bare Hamiltonian or independent field for repeated EOM actions."""

from ... import _eom_ccsd_prepared as _prepared
from ._factorized import B_FIXED, B_L, B_R, H_FIXED, H_L, H_R


def prepare_hamiltonian(h, v, t1, t2):
    """Share H and fixed T across right and left vectors.

    Supply the same bare arrays as compute_sigma_r. The result owns a
    snapshot. Rebuild after changing H or T.
    """
    return _prepared.prepare_hamiltonian(
        h, v, t1, t2, (H_FIXED, H_R, H_L), closed_shell=False
    )


def prepare_one_body(b, t1, t2):
    """Prepare a bare one-body field at fixed T, including its occupied trace.

    Use a separate snapshot for each field component. Rebuild after
    changing that component or T.
    """
    return _prepared.prepare_one_body(
        b, t1, t2, (B_FIXED, B_R, B_L), closed_shell=False
    )
