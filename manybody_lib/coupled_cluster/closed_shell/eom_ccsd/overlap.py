"""Bilinear overlap for closed-shell singlet (HJO) EOM-CCSD."""

from ..._eom_ccsd import overlap


def compute_overlap(l0, l1, l2, r0, r1, r2):
    """Return l0 r0 + l1.r1 + 0.5 l2.r2 without conjugation."""
    return overlap((l0, l1, l2), (r0, r1, r2), weight=0.5)
