"""Total spin diagnostics for FCI in a fixed alpha and beta sector."""

import numpy as np

from .excitation_links import ExcitationLinks, _floating_coefficients


def compute_spin_square(links: ExcitationLinks, coefficients) -> float:
    """Return the normalized expectation of S² in units of ℏ².

    The zero vector has no normalized spin expectation.
    """
    coefficients = _floating_coefficients(links, coefficients)
    scale = np.max(np.abs(coefficients.real))
    if np.iscomplexobj(coefficients):
        scale = max(scale, np.max(np.abs(coefficients.imag)))
    if not scale:
        raise ValueError("spin expectation requires a nonzero coefficient vector")

    space = links.space
    projection = (space.nalpha - space.nbeta) / 2
    spin = projection**2 + (space.nalpha + space.nbeta) / 2
    if not (space.nalpha and space.nbeta):
        return spin

    # Scale real components separately so the norm remains usable even
    # for complex coefficients near the underflow or overflow limits.
    scaled = np.empty_like(coefficients)
    np.divide(coefficients.real, scale, out=scaled.real)
    if np.iscomplexobj(coefficients):
        np.divide(coefficients.imag, scale, out=scaled.imag)
    norm = np.vdot(scaled, scaled).real

    # Subtract the expectation of sum_pq E^alpha_pq E^beta_qp.
    exchange = 0.0
    for p in range(space.norb):
        for q in range(p + 1):
            a_source, a_target, a_sign = links.alpha._for_pair_index(p * space.norb + q)
            b_source, b_target, b_sign = links.beta._for_pair_index(q * space.norb + p)
            bra = scaled[np.ix_(a_target, b_target)]
            ket = scaled[np.ix_(a_source, b_source)]
            ket *= a_sign[:, None]
            ket *= b_sign[None, :]
            # The term with reversed indices is the adjoint.
            exchange += (1 if p == q else 2) * np.vdot(bra, ket).real
    return float(spin - exchange / norm)
