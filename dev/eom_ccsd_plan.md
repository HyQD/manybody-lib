# EOM-CCSD development plan

## Scope and ownership

Derive and implement **neutral excitation-energy EOM-CCSD** in spin orbitals
and in the closed-shell singlet Helgaker–Jørgensen–Olsen (HJO) formulation.
The primary kernels apply the **full, unshifted** similarity-transformed
Hamiltonian to arbitrary right and left vectors in the reference, singles
and doubles space. The same kernels must support stationary calculations
and real-time TD-EOM-CCSD with a time-dependent one-body interaction.

| manybody-lib | FRENKEL |
|---|---|
| Symbolic derivations, generated equations and numerical kernels | Reference construction and ground-state CCSD solves |
| Unshifted Hamiltonian and one-body actions, overlaps and densities | Energy shifts, phase conventions, eigensolvers, root matching and normalization |
| Prepared intermediates and synthetic kernel tests and timings | External fields, propagation, observables and all atomic and molecular calculations and benchmarks |

The first version uses fixed orbitals and a fixed cluster operator
$T=T_1+T_2$ during propagation. The caller can supply any $T$ to a kernel.
Assume neither a canonical Hartree–Fock reference nor converged CCSD
amplitudes. Support real and complex noncanonical orthonormal orbitals,
integrals and independent complex left and right amplitudes. Retain all
four Fock blocks, including both occupied–virtual orientations.

Defer ionization, electron attachment, spin flip, spin-adapted triplets,
higher excitation ranks, moving orbital frames and response-relaxed densities.

## Operator and vector conventions

Write $H(t)=H_0+V(t)$, where $H_0$ is the full field-free electronic
Hamiltonian and $V(t)$ is a one-body operator. For any supplied operator
$O$, define $\bar O=e^{-T}Oe^T$. Reference normal ordering is useful
internally. Always retain the scalar, including the reference expectation
of $V(t)$. If an interface accepts normal-ordered $f$ and two-electron
integrals, supply or reconstruct the reference energy consistently.
A bare-integral interface uses $h$ and physicists' two-electron integrals.

For each representation use the same creation-first integral ordering
and virtual-first amplitude arrays as the existing CCSD kernels.
Occupied labels are $i,j,k,\ldots$, virtual labels $a,b,c,\ldots$ and
general labels $p,q,r,s$. Repeated orbital indices are summed.

$$
\begin{aligned}
R &= r_0+r_i^a X_i^a+w\,r_{ij}^{ab}X_{ij}^{ab},\\
L &= l_0+l_a^i Y_a^i+w\,l_{ab}^{ij}Y_{ab}^{ij},\\
|\Psi_R\rangle &= e^T R|\Phi_0\rangle,\\
\langle\Psi_L| &= \langle\Phi_0|L e^{-T}.
\end{aligned}
$$

- **Spin orbitals.** Use $X_i^a=a_a^\dagger a_i$ and
  $X_{ij}^{ab}=a_a^\dagger a_b^\dagger a_j a_i$, with the corresponding
  adjoint operator strings for $Y$. The doubles are separately antisymmetric
  in $a,b$ and $i,j$, with $w=1/4$.
- **Closed-shell singlets.** Use the existing [HJO duals](../symbolic_derivations/closed_shell/closed_shell_ccsd_expressions.tex)
  and $E^p_q=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$. Use $w=1/2$
  for the redundant pair-symmetric doubles, including coincident pairs.

$$
\begin{aligned}
X_i^a &= E^a_i, &
Y_a^i &= \tfrac12 E^i_a,\\
X_{ij}^{ab} &= E^a_i E^b_j, &
Y_{ab}^{ij} &= \tfrac13 E^j_b E^i_a+\tfrac16 E^i_b E^j_a.
\end{aligned}
$$

The bilinear pairing in either representation is

$$
S_{LR}=\langle\Phi_0|LR|\Phi_0\rangle
=l_0r_0+l_a^i r_i^a+w\,l_{ab}^{ij}r_{ij}^{ab}.
$$

Keep $l_0$ and $r_0$ independent. Never conjugate the supplied left
coefficients, normalize the inputs, divide by $S_{LR}$ or assume it is
unity. Orthogonal state pairs with $S_{LR}=0$ must be valid inputs.

## Target Hamiltonian actions

Let $X_0=Y_0=1$ and let $\mu$ run over the reference, singles and doubles.
Return all three blocks for each action.

$$
\begin{aligned}
\sigma^R_\mu(O;R)&=\langle\Phi_0|Y_\mu\bar O R|\Phi_0\rangle,\\
\sigma^L_\mu(O;L)&=\langle\Phi_0|L\bar O X_\mu|\Phi_0\rangle.
\end{aligned}
$$

These definitions apply to the full Hamiltonian and to an arbitrary
one-body operator $B$. They are the starting point for the derivation.
The stationary CC Jacobian supplies an independent check on part of the
action [1, 2].

### Terms that survive in an external field

Write $R=r_0+R_{\mathrm{exc}}$ and let $r$ collect its excitation
coordinates. Define $\mathcal E=\langle\Phi_0|\bar H|\Phi_0\rangle$
and the projected CCSD residual
$\Omega_\mu=\langle\Phi_0|Y_\mu\bar H|\Phi_0\rangle$
for $\mu$ in singles and doubles. In independent dual coordinates the
right action has the structure

$$
\begin{aligned}
\sigma_0^R &= \mathcal E r_0+D_T\mathcal E[r],\\
\sigma_{\mathrm{exc}}^R &=
r_0\Omega+\mathcal E r+D_T\Omega[r]+C_\Omega r,\\
(C_\Omega r)_\mu &=
\langle\Phi_0|Y_\mu R_{\mathrm{exc}}
(\bar H-\mathcal E)|\Phi_0\rangle .
\end{aligned}
$$

Here $D_T$ denotes a directional derivative at fixed integrals. At
singles and doubles truncation $C_\Omega r$ contributes only to doubles
through the product of $R_1$ and the singles residual. The left action
is the transpose of the **entire** projected action under the bilinear
pairing. In particular, $\sigma_0^L=l_0\mathcal E+\langle l,\Omega\rangle$
with the excitation part of the pairing above.

Even if $\Omega(H_0,T)=0$, generally $\Omega(H_0+V(t),T)\ne0$. Test
the residual terms explicitly before specializing to the stationary
limit. Only in that limit does the excitation block reduce to
$\mathcal E I+D_T\Omega$. Any subsequent shift belongs in FRENKEL.

### One-body action and time dependence

Provide dedicated left and right actions for $B=B^p_q a_p^\dagger a_q$
or its spin-free analogue $B^p_q E^p_q$. Allow arbitrary matrix elements,
including non-Hermitian test operators. For $V(t)=\sum_k b_k(t)B_k$,
FRENKEL can combine separately prepared actions [3].

$$
\sigma^{R/L}_{H(t)}=\sigma^{R/L}_{H_0}+
\sum_k b_k(t)\sigma^{R/L}_{B_k}.
$$

In a fixed orbital frame with fixed $T$, the intended propagation
equations are $i\dot R=\sigma^R_{H(t)}$ and
$-i\dot L=\sigma^L_{H(t)}$. Bilinear consistency conserves $S_{LR}$
in continuous time. No integrator or field model is needed in this library.

## State and transition densities

Derive the full unrelaxed biorthogonal EOM matrix elements [1] in the
original orbital basis. With $\overline{O}=e^{-T}Oe^T$, use

$$
\begin{aligned}
\gamma^q_p(L,R)&=\langle\Phi_0|L\,
\overline{a_p^\dagger a_q}\,R|\Phi_0\rangle,\\
\Gamma^{rs}_{pq}(L,R)&=\langle\Phi_0|L\,
\overline{a_p^\dagger a_q^\dagger a_s a_r}\,R|\Phi_0\rangle .
\end{aligned}
$$

For the spin-summed densities replace the operator strings by $E^p_q$
and $e^{pq}_{rs}=E^p_r E^q_s-\delta_{rq}E^p_s$. Store the arrays in
`(p, q)` and `(p, q, r, s)` order. Retain explicit $T_1$, disconnected
terms and the full reference contributions. In particular the scalar
reference contractions carry $S_{LR}$. Offer reference-normal-ordered
densities separately, following the existing CCSD interface.

| Matrix element | Left operator | Right operator |
|---|---|---|
| Ground-state CCSD | $1+\Lambda$ | $1$ |
| Excited state | $L_K$ | $R_K$ |
| Ground-to-excited transition | $1+\Lambda$ | $R_K$ |
| Excited-to-ground transition | $L_K$ | $1$ |
| Excited-to-excited transition | $L_M$ | $R_N$ |
| Time-dependent state | $L(t)$ | $R(t)$ |

Evaluate both transition directions independently. Hermitian
symmetrization would discard information. Keep the distinction between
EOM matrix elements and coupled-cluster response properties explicit [4].

## Milestones

### 1. Establish conventions and determinant references

- Document the operators, array layouts, weights, scalar components and
  spin-orbital embeddings for right excitations and left duals separately.
- Extend the [determinant reference tests](../tests/symbolic/closed_shell/test_rccsd_determinants.py)
  to form literal operator matrices and $e^{-T}Oe^T$ in tiny synthetic
  spaces. Transform in the full determinant space before projecting.
- Include repeated and distinct HJO pairs, antisymmetric spin-orbital
  doubles, nonstationary complex $T$ and independently chosen $L,R$.

**Exit check.** Both embeddings reproduce the determinant overlaps and
operator actions, including scalar-only vectors and zero-overlap pairs.

**Completed.** The [conventions](eom_ccsd_conventions.md) give the
separate excitation and dual embeddings. The [determinant reference](../tests/symbolic/eom_ccsd_oracle.py)
and [regressions](../tests/symbolic/test_eom_ccsd_determinants.py)
check both actions before any symbolic simplification.

### 2. Derive the spin-orbital actions

- Extend the [SymPy CCSD derivation](../symbolic_derivations/SymPy/spin_orbital_ccsd_residuals.py).
  Project the full operator products for both $H$ and $B$ onto all six
  left and right blocks. Use exact rational coefficients.
- Cross-check the Jacobian part by differentiating the CCSD right
  residual. Extract its weighted transpose from the homogeneous Lambda
  residual, $\widetilde\Omega(T,L_{\mathrm{exc}})-\widetilde\Omega(T,0)$.
  Restore all scalar, source and residual-product terms in this check.
- Print expanded LaTeX with $P(ab)=1-P_{ab}$ and $P(ij)=1-P_{ij}$.

**Exit check.** The two derivation routes agree after canonicalization.
Every block matches determinant projections with nonzero $\Omega_1$
and $\Omega_2$.

**Completed.** The [spin-orbital derivation](../symbolic_derivations/SymPy/spin_orbital_eom_ccsd.md)
and [LaTeX generator](../symbolic_derivations/SymPy/spin_orbital_eom_ccsd.py)
cover all twelve blocks for $H$ and $B$. The [focused tests](../tests/symbolic/test_spin_orbital_eom_ccsd.py)
verify exact agreement with the CCSD derivative construction and compare
the projections with full determinant matrices at nonstationary $T$.

### 3. Derive the closed-shell singlet actions

- Use the [closed-shell symbolic engine](../manybody_lib/symbolic/closed_shell/equations/coupled_cluster.py)
  for an independent spin-free derivation with HJO duals.
- Preserve redundant-pair normalization. Present simultaneous exchanges
  with $\mathcal P^{ab}_{ij}A^{ab}_{ij}=A^{ab}_{ij}+A^{ba}_{ji}$ and
  use $\ell^{pq}_{rs}=2u^{pq}_{rs}-u^{pq}_{sr}$ where helpful.
- Check both the Hamiltonian and one-body actions against the mapped
  spin-orbital singlet sector, including both reference projections.

**Exit check.** Native HJO actions agree with determinant and spin-orbital
results for complex inputs, including coincident compound indices.

**Completed.** The [spin-free HJO derivation](../symbolic_derivations/closed_shell/closed_shell_eom_ccsd.md)
and [LaTeX generator](../symbolic_derivations/closed_shell/generate_eom_ccsd.py)
cover both actions of $H$ and $B$. The [focused tests](../tests/symbolic/closed_shell/test_eom_ccsd.py)
check the exact weighted transpose and both presentations, then compare
all twelve blocks with the determinant and spin-orbital results.

### 4. Derive and document the general densities

- Derive all four one-body blocks and all independent two-body blocks by
  direct projection in both representations. Use only valid exchange
  symmetries to reconstruct the remaining blocks.
- Independently recover the densities as coefficients of the bare
  integrals in $\langle L,\sigma_H^R(R)\rangle$ at fixed $T,L,R$.
  Substitute the Fock matrix and reference energy before extracting
  coefficients. Account for the two-electron integral symmetries.
- Generate reproducible LaTeX sources and compiled PDFs covering the
  conventions, actions and densities under `symbolic_derivations/SymPy/`
  and `symbolic_derivations/closed_shell/`.

**Exit check.** Direct projections and integral coefficients agree.
The ground-state specialization recovers both existing CCSD RDMs.
Independent determinant checks cover both transition directions.

**Completed.** The [spin-orbital equations](../symbolic_derivations/SymPy/spin_orbital_eom_ccsd_expressions.pdf)
and [closed-shell HJO equations](../symbolic_derivations/closed_shell/closed_shell_eom_ccsd_expressions.pdf)
include the unshifted actions of $H$ and $B$, all four one-body blocks
and respectively nine and ten independent two-body blocks. Both density
generators also accept `--normal-ordered` and `--expanded`.

The [density tests](../tests/symbolic/test_eom_ccsd_rdms.py) check exact
agreement with bare-integral extraction and the CCSD ground-state limit.
Full determinant exponentials test general complex vectors and both
zero-overlap transition directions. The spin trace, particle number and
two-to-one contraction are checked without normalizing either vector.

Run the [document generator](generate_eom_ccsd_documents.py) from the
repository root. It updates only the marked equation sections in the
standalone LaTeX sources. Use `--check` for a read-only comparison or
`--pdf` to refresh the sources and compile with `latexmk`.

The [closed-shell companion with $T_1$-transformed integrals](../symbolic_derivations/closed_shell/closed_shell_eom_ccsd_t1transformed_expressions.pdf)
retains both EOM singles. Its generator verifies every projection and
density block by exact symbolic expansion in the original basis.
Select `--document closed-shell-t1` to regenerate only this companion.

```bash
python -m pytest -q tests/symbolic/test_eom_ccsd_rdms.py
python dev/generate_eom_ccsd_documents.py --check
python dev/generate_eom_ccsd_documents.py --pdf
```

### 5. Implement numerical reference kernels

Provide matching `eom_ccsd/` packages under
[spin_orbital](../manybody_lib/coupled_cluster/spin_orbital/) and
[closed_shell](../manybody_lib/coupled_cluster/closed_shell/).

| Proposed modules | Responsibility |
|---|---|
| `sigma_r.py`, `sigma_l.py` | Unshifted Hamiltonian actions returning scalar, singles and doubles |
| `one_body_sigma_r.py`, `one_body_sigma_l.py` | Dedicated one-body actions in the same layout |
| `one_rdm.py`, `two_rdm.py` | Full and reference-normal-ordered state and transition densities |
| `overlap.py` | Bilinear overlap, including the reference components |

Start with the expanded expressions. Support real integrals with complex
vectors as well as fully complex data. Keep the expanded kernels as
explicit reference implementations when optimizing the public paths.

**Exit check.** Numerical kernels reproduce every symbolic block and
the independent determinant results without input mutation or loss of
imaginary components.

**Completed.** The [numerical API](eom_ccsd_conventions.md#numerical-reference-kernels)
accepts bare electronic integrals and includes the reference scalar.
The [contraction generator](generate_eom_ccsd_kernels.py) emits expanded
tables for both formulations. The [symbolic comparisons](../tests/coupled_cluster/test_eom_ccsd_symbolic.py)
and [determinant checks](../tests/coupled_cluster/test_eom_ccsd_determinants.py)
cover all actions and both density conventions. The [array and ground-state
tests](../tests/coupled_cluster/test_eom_ccsd.py) exercise the CCSD limit,
precision, empty spaces and input validation.

### 6. Factorize and prepare repeated actions

- Separate fixed integrals and $T$ from vector-dependent work. Reuse
  available CCSD intermediates [5] and differentiate their factored
  expressions where advantageous. Check each factorization by expansion.
- Prepare $H_0$ and each fixed $B_k$ independently. Reuse prepared
  quantities across right and left vectors. Specify cache lifetime,
  memory use and invalidation when the operator or $T$ changes.
- Target conventional $O(N^6)$ Hamiltonian actions. Reuse particle
  ladders and avoid assembling dressed four-virtual tensors where possible.
  The one-body path should require no two-electron integral tensor.
- Benchmark synthetic occupied and virtual dimensions. Report setup
  time, warm single-vector and batch timings, peak memory and RDM costs
  separately for real and complex cases.

**Exit check.** Prepared and direct actions agree with the expanded
references across changes in trial vectors, fields and cluster amplitudes.
Archive reproducible timing and memory measurements under `dev/`.

**Completed.** The [preparation API](eom_ccsd_conventions.md#repeated-actions-at-fixed-t)
shares the fixed operator blocks across right and left actions. The
[factorization](generate_eom_ccsd_factorization.py) generates both
representations and checks the exact expansion for the Hamiltonian
and the independent one-body path. The [companion derivation](../symbolic_derivations/closed_shell/eom_ccsd_factorized_expressions.pdf)
shows the $F,W$ blocks, particle ladder and the two unshifted projections.
The [prepared-action tests](../tests/coupled_cluster/test_eom_ccsd_prepared.py)
cover repeated vectors, changes to fields and clusters, and snapshot
ownership. [Synthetic benchmarks](eom_ccsd_benchmark.md) and
[raw samples](eom_ccsd_benchmark.json) include setup, warm and batch
actions, both RDMs and memory.

### 7. Validate the kernel identities

Test the following with deterministic synthetic inputs in both
representations. Use independent complex vectors, arbitrary overlaps
and noncanonical integrals. Include nonstationary clusters and a
separate stationary limit constructed algebraically.

| Check | Required identity |
|---|---|
| Bilinear transpose | $\langle L,\sigma_O^R(R)\rangle=\langle\sigma_O^L(L),R\rangle$ |
| Field superposition, both sides | $\sigma_{H+B}=\sigma_H+\sigma_B$ |
| Scalar shift, both sides | $\sigma_{H+cI}(x)=\sigma_H(x)+cx$ |
| Particle number | $\sum_p\gamma^p_p=N_e S_{LR}$ |
| Density contraction | $\sum_q\Gamma^{rq}_{pq}=(N_e-1)\gamma^r_p$ |
| One-body matrix element | $\langle L,\sigma_B^R(R)\rangle=B^p_q\gamma^q_p$ |

For the full electronic Hamiltonian also require

$$
\begin{aligned}
\langle L,\sigma_H^R(R)\rangle
&=h^p_q\gamma^q_p+\tfrac14 v^{pq}_{rs}\Gamma^{rs}_{pq}
&&\text{(spin orbitals)},\\
&=h^p_q\gamma^q_p+\tfrac12 u^{pq}_{rs}\Gamma^{rs}_{pq}
&&\text{(closed shell)}.
\end{aligned}
$$

Here $v$ is antisymmetrized and $u$ is the ordinary spatial interaction.
For a right reference input $(1,0,0)$, require the scalar $\mathcal E$
and both CCSD residuals. Check $T=0$ against direct reference-plus-CISD
projection. For a diagonal synthetic $H_0$ at $T=0$, turn on a one-body
occupied–virtual coupling and verify both the driven singles and the
additional doubles contribution for a singles trial vector.

**Exit check.** All identities hold to documented numerical tolerances
in both representations. The suite requires no molecular calculations,
eigensolvers, propagation or FRENKEL dependency.

**Completed.** The [public-kernel tests](../tests/coupled_cluster/test_eom_ccsd_identities.py)
check both sides at complex, nonstationary inputs, including zero overlap.
They also check the stationary right and left eigenvectors of an algebraic
two-electron model with nonzero doubles, the reference-plus-CISD projection
at $T=0$ and the doubles generated by a one-body field acting on singles.
The [validation notes](eom_ccsd_conventions.md#kernel-identity-tests) give
the numerical tolerances and the command to reproduce the checks.

## References

1. J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993). Biorthogonal states and generalized expectation values.
2. T. Helgaker, P. Jørgensen and J. Olsen, [Molecular Electronic-Structure Theory, Chapter 13](https://doi.org/10.1002/9781119019572.ch13), Wiley (2000). Coupled-cluster theory and spin adaptation.
3. A. S. Skeidsvoll et al., [Simulating weak-field attosecond processes with a Lanczos reduced basis approach to time-dependent equation-of-motion coupled-cluster theory](https://doi.org/10.1103/PhysRevA.105.023103), *Phys. Rev. A* **105**, 023103 (2022). Field-driven TD-EOM-CC.
4. H. Koch, R. Kobayashi, A. Sánchez de Merás and P. Jørgensen, [Calculation of size-intensive transition moments from the coupled cluster singles and doubles linear response function](https://doi.org/10.1063/1.466321), *J. Chem. Phys.* **100**, 4393–4400 (1994). Response and EOM transition properties.
5. J. Gauss and J. F. Stanton, [Coupled-cluster calculations of nuclear magnetic resonance chemical shifts](https://doi.org/10.1063/1.470240), *J. Chem. Phys.* **103**, 3561 (1995). Ground-state CCSD equations and intermediates.
