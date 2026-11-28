# Numerical projected one-body actions and P-space orbital contractions

The numerical kernels described here implement the exact symbolic results in
[`closed_shell_p_space_expressions.tex`](../symbolic_derivations/closed_shell/closed_shell_p_space_expressions.tex).
They are available for CIS, CID, CISD, CIDT and CISDT in
`manybody_lib.configuration_interaction.closed_shell.<method>`. Only
reference-inclusive right amplitudes are needed. These are computational
kernels, not orbital solvers or time integrators.

## Conventions

The orbital blocks and amplitude shapes are the same as for the existing
Hamiltonian sigma kernels:

- `c0`: scalar reference amplitude.
- `c1[a,i]`, `c2[a,b,i,j]`, `c3[a,b,c,i,j,k]`: included excitation
  amplitude tensors only. The corresponding methods omit ranks not in
  their truncation. The doubles and triples use simultaneous-column
  symmetry, and the triples use the Matthews zero-null representative.
- `occupied`, `virtual`: slices in the working one- and two-electron
  arrays. Amplitude dimensions match the lengths of these slices.
- `f[p,q]`: reference Fock matrix; `u[p,q,r,s]`: non-antisymmetrized
  physicists' spatial integrals. The force kernels use the same
  normal-ordering convention as the Hamiltonian sigma vector.

All kernels handle real and complex quantities. The P-space contractions
use the physical Hermitian bra, not independent HJO dual amplitudes; no
normalization denominator is applied.

## One-body sigma

The projected right action is
$$
\sigma_A=\Pi\hat A|\Psi\rangle,\qquad
\hat A=\sum_{pq}A^p_q E_{pq}.
$$

For example, with the CIDT truncation:

```python
from manybody_lib.configuration_interaction.closed_shell.cidt import (
    compute_one_body_sigma,
)

s0, s2, s3 = compute_one_body_sigma(
    A, c0, c2, c3, occupied, virtual,
)
```

`A` is an arbitrary one-body matrix, not necessarily Hermitian. By
default the scalar part is the closed-shell reference trace
$A_0=2\sum_i A^i_i$; the keyword `a0` overrides that scalar when an
independently shifted reference-normal-ordered operator is desired.
The outputs use the same right-amplitude metric and gauge as the
Hamiltonian sigma vector. No two-electron zero tensor or full
Hamiltonian sigma evaluation is needed.

## P-space metric and driving force

Let `Pi` project onto the retained CI excitation ranks, and let
`Omega = 1-Pi` be the many-electron omitted-space projector. Define

$$
u_{ai}=\Omega E_{ai}\Psi,\qquad v_{ai}=\Omega E_{ia}\Psi.
$$

The direct contractions evaluate
$$
\begin{aligned}
U_{ai,bj}&=\langle u_{ai}|u_{bj}\rangle,&
V_{ai,bj}&=\langle v_{ai}|v_{bj}\rangle,&
C_{ai,bj}&=\langle u_{ai}|v_{bj}\rangle,\\
F_{+,ai}&=\langle u_{ai}|H|\Psi\rangle,&
F_{-,ai}&=\langle v_{ai}|H|\Psi\rangle.
\end{aligned}
$$

The external axes are **(virtual, occupied, virtual, occupied)**,
i.e. `(a,i,b,j)`, not the amplitude order `(a,b,i,j)`.
The force vectors have shape `(nvir,nocc)`. A pair transpose
interchanges the complete orbital pairs using axes `(2,3,0,1)`.

```python
from manybody_lib.configuration_interaction.closed_shell.cisdt import (
    compute_p_space_metric, compute_p_space_force, compute_p_space,
)

metric = compute_p_space_metric(c0, c1, c2, c3)
force = compute_p_space_force(f, u, c0, c1, c2, c3, occupied, virtual)
system = compute_p_space(f, u, c0, c1, c2, c3, occupied, virtual)
```

The metric exposes `U,V,C` and `M,N`; the driving force exposes
`plus,minus` and `g`. The combined result contains the metric
and force, and also exposes these blocks as convenience properties. These are related by
$$
 M=U+V^T,\qquad N=C+C^T,\qquad g=F_+-F_-^*.
$$
The imaginary-time connection is determined by $My-Ny^*=-g$.
For contiguous excitation manifolds CIS, CISD and CISDT,
$V=C=F_-=0$ and $Uy=-F_+$. Noncontiguous CID and CIDT
retain the reverse and cross terms, even if the corresponding
state happens to have zero amplitudes in some included sector.
A singular metric is legitimate; the caller must choose a
rank-aware solver. The kernels do not invert or regularize it.

Production evaluation does not require SymPy or generate symbolic
expressions at runtime. It uses frozen contraction
specifications generated from the exact algebraic rank blocks, and
caches shape-dependent optimal opt-einsum contraction paths.
Real inputs retain real output storage. The combined evaluation
reuses the projected physical triples tensor, conjugated amplitudes
and orbital integral blocks.
No six-index zeta array, omitted-rank CI coefficient tensor, or
dense many-electron Hamiltonian is constructed. Regenerate the
static tables from the repository root with

```bash
python symbolic_derivations/closed_shell/generate_p_space_contractions.py
```

The generator is separate from the symbolic LaTeX generator and
does not alter the existing symbolic expressions.

## Validation

See the associated tests under `tests/configuration_interaction/`
for independent comparison with the existing Hamiltonian sigma
and RDM kernels and explicit spin-orbital determinant projection.
The test cases include real and complex matrices, the
Matthews triples null gauge, singular/empty orbital spaces, and
the full-CI limit. The test suite uses deliberately unnormalized
states to verify the quadratic amplitude scaling of the metric and
force. The runtime explicitly removes the triples null component
before evaluating the P-space contractions.

The full configuration-interaction suite passed **383 tests**
(including 70 new one-body and 29 new P-space cases) using the
`scipy-1.18.0` development environment:

```bash
python -m pytest -q tests/configuration_interaction
```

A separate check using converged all-electron BH/STO-3G CI states
from FRENKEL gives agreement between the direct P-space driving
vector and the RDM orbital commutator, once the CI projection
contribution has vanished by CI stationarity. The maximum
elementwise discrepancy across all five truncations was
$2.3\times 10^{-9}$ hartree. The CIS metric is effectively zero
for the canonical RHF reference; the smallest real CISDT
metric eigenvalue was about $2.4\times10^{-7}$, illustrating
why the subsequent relaxation solver must treat small
metric eigenvalues carefully.

## Initial contraction-cost smoke test

A synthetic CISDT tensor-size test used random column-symmetric
amplitudes and physically symmetric integral tensors, on one Intel
Core i5-13420H P-core with one BLAS thread. Times are medians of
three to five warm evaluations, not stationary CI or propagation
benchmarks. The $5\times19$ occupied/virtual problem has the same
orbital dimensions as all-electron H2O/cc-pVDZ.

| (Occupied, virtual) | Data | Metric | Force | Combined | One-body connection |
|---|---|---:|---:|---:|---:|
| (3, 8) | Complex | 3.23 ms | 21.31 ms | 24.31 ms | 0.637 ms |
| (5, 19) | Real | 112 ms | 616 ms | 732 ms | 14.5 ms |
| (5, 19) | Complex | 258 ms | 1346 ms | 1586 ms | 31.7 ms |

For the complex (3, 8) case, evaluating the full Hamiltonian sigma
with zero two-electron integrals took 8.92 ms (reference) or
5.34 ms (optimized), compared with 0.637 ms for the dedicated
occupied--virtual connection action. The latter skips exactly zero
one-body blocks. These initial P-space contractions do not yet reuse
partial tensor contractions across different terms; further
optimization of the larger triples force may be worthwhile before
large-scale RK4 propagation.

## References

- H. Miyagi and L. B. Madsen, *Phys. Rev. A* **89**, 063416 (2014),
  [DOI: 10.1103/PhysRevA.89.063416](https://doi.org/10.1103/PhysRevA.89.063416).
  The direct contractions include the double-transfer term missing
  from the printed Eq. (25), as discussed in the symbolic document.
