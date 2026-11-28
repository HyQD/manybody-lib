"""Direct, rank-resolved imaginary-time P-space orbital equations.

All quantities are unnormalized physical expectation values in the
reference-inclusive, spin-singlet all-electron CI manifold.  Orbital
indices for the two external pairs are (a,i) and (b,j).  This is a symbolic
equation generator, not a numerical orbital solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..conjugation import conjugate_scalar_expression
from ..expressions import Expression
from ..indices import occupied, virtual
from ..presentation import permute_expression


CI_RANKS = {
    "cis": (0, 1),
    "cid": (0, 2),
    "cisd": (0, 1, 2),
    "cidt": (0, 2, 3),
    "cisdt": (0, 1, 2, 3),
}


@dataclass(frozen=True, slots=True)
class PSpaceEquations:
    """Direct contracted orbital metric and force, without omitted CI tensors.

    u_ai = (1-Pi) E_ai Psi, v_ai = (1-Pi) E_ia Psi.
    U_ai,bj = <u_ai|u_bj>, V_ai,bj = <v_ai|v_bj>,
    C_ai,bj = <u_ai|v_bj>.  Fplus_ai = <u_ai|H|Psi>,
    Fminus_ai = <v_ai|H|Psi>.  The physical bra is the adjoint of the ket.

    With y_ai = <phi_a|phi_i'>, the metric equation is
        (U + V.T)y - (C + C.T)y* = -(Fplus - Fminus*).
    The transpose exchanges complete external orbital pairs.  No norm
    denominator is applied (a common normalization cancels from the system).
    """

    method: str
    U: Expression
    V: Expression
    C: Expression
    force_plus: Expression
    force_minus: Expression

    @property
    def ranks(self) -> tuple[int, ...]:
        return CI_RANKS[self.method]

    @staticmethod
    def _transpose(expression: Expression) -> Expression:
        a, b = map(virtual, "ab")
        i, j = map(occupied, "ij")
        return permute_expression(expression, {a: b, b: a, i: j, j: i})

    @property
    def M(self) -> Expression:
        """Coefficient of the independent forward connection y."""
        return self.U + self._transpose(self.V)

    @property
    def N(self) -> Expression:
        """Coefficient of the conjugate connection, appearing as -N y*."""
        return self.C + self._transpose(self.C)

    @property
    def g(self) -> Expression:
        """Driving vector, appearing as -g on the right-hand side."""
        return self.force_plus - conjugate_scalar_expression(self.force_minus)


@lru_cache(maxsize=5)
def derive_p_space(method: str) -> PSpaceEquations:
    """Derive the general imaginary-time P-space system for one truncation.

    For CIS/CISD/CISDT, V=C=Fminus=0 so the equations reduce to Uy=-Fplus.
    For CID/CIDT, omitted singles induce both forward and reverse tangents.
    All direct terms are derived by exact spin-free reference contractions
    with retained/omitted excitation-rank selection, not by subtracting RDM
    and projected one-body contractions.
    """
    from .p_space_force import derive_p_space_force
    from .p_space_metric import derive_p_space_metric

    if not isinstance(method, str):
        raise ValueError("method must be a CI truncation string")
    method = method.lower()
    if method not in CI_RANKS:
        raise ValueError(f"unknown CI truncation {method!r}")
    metric = derive_p_space_metric(method)
    force = derive_p_space_force(method)
    return PSpaceEquations(
        method, metric["U"], metric["V"], metric["C"],
        force["plus"], force["minus"],
    )
