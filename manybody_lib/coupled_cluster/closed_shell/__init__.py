"""Fixed-orbital coupled-cluster kernels for a closed-shell reference.

Residual inputs are the original reference Fock matrix ``f[p, q]`` and
non-antisymmetrized physicists' integrals ``u[p, q, r, s]``, with occupied
orbitals before virtual orbitals. The integrals have simultaneous electron
exchange symmetry ``u[p, q, r, s] == u[q, p, s, r]``.

Right amplitudes and independent HJO left multipliers both use virtual-first
storage. ``l1[a, i]`` represents the multiplier with indices ``(i, a)`` and
``l2[a, b, i, j]`` represents the multiplier with indices ``(i, j, a, b)``.
Doubles amplitudes and residuals are symmetric under simultaneous exchange
of ``(a, i)`` with ``(b, j)``, including coincident pairs. Left residuals
are derivatives in the HJO convention with a doubles pairing weight of 1/2.
All contractions are algebraic for complex inputs.

The density APIs use creation-first axes and include the spin-summed
reference contributions by default.
"""

from ._prepared_residual import PreparedResidualIntegrals as PreparedResidualIntegrals
