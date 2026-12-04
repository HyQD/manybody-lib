"""Array validation for numerical closed-shell coupled-cluster kernels."""

from ..spin_orbital._common import (
    amplitudes as amplitudes,
    doubles as doubles,
    numeric_array as numeric_array,
    singles as singles,
)


def validate_integrals(f, u, nvir, nocc):
    """Validate and return the dense reference Fock matrix and spatial integrals."""
    norb = nocc + nvir
    f, u = numeric_array(f), numeric_array(u)
    if f.shape != (norb, norb):
        raise ValueError("f must have shape (nocc + nvir, nocc + nvir)")
    if u.shape != (norb,) * 4:
        raise ValueError("u must have shape (nocc + nvir) repeated four times")
    return f, u
