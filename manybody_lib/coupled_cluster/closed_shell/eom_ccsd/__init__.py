"""closed-shell singlet (HJO) EOM-CCSD kernels.

Use bare electronic integrals h[p,q] and u[p,q,r,s] in physicists' order.
Occupied orbitals precede virtual orbitals. Singles have shape (nvir, nocc)
and doubles (nvir, nvir, nocc, nocc) on both sides of the bilinear pairing.
Doubles have simultaneous column symmetry, including identical columns.
The HJO duals give the redundant doubles pairing a weight of 1/2.

T need not be stationary. L and R are independent and may have zero overlap.
All actions retain the reference scalar. No input is conjugated or normalized.
"""

from .configuration_weights import compute_configuration_weights
from .one_body_sigma_l import compute_one_body_sigma_l
from .one_body_sigma_r import compute_one_body_sigma_r
from .one_rdm import compute_one_rdm
from .overlap import compute_overlap
from .prepared import prepare_hamiltonian, prepare_one_body
from .sigma_l import compute_sigma_l
from .sigma_r import compute_sigma_r
from .two_rdm import compute_two_rdm

__all__ = [
    "prepare_hamiltonian",
    "prepare_one_body",
    "compute_sigma_r",
    "compute_sigma_l",
    "compute_one_body_sigma_r",
    "compute_one_body_sigma_l",
    "compute_overlap",
    "compute_configuration_weights",
    "compute_one_rdm",
    "compute_two_rdm",
]
