# EOM-CCSD conventions and determinant checks

[Milestone 1](eom_ccsd_plan.md#1-establish-conventions-and-determinant-references)
fixes the coordinates for neutral EOM-CCSD in spin orbitals and closed-shell
singlets. The [determinant reference](../tests/symbolic/eom_ccsd_oracle.py)
evaluates the **unshifted** action at arbitrary $T_1,T_2$. It uses small
synthetic spaces so the full operator products can be evaluated directly.

## Coordinates and states

The reference $|\Phi_0\rangle$ occupies the first `nocc` orthonormal
orbitals. Indices $i,j$ are occupied, $a,b$ virtual and $p,q,r,s$ general.
Each range counts spin orbitals in the spin-orbital formulation and spatial
orbitals in the singlet formulation. Repeated indices are summed over their
full ranges, including both orders of each doubles pair.

| Quantity | Entries in array order | Shape |
|---|---|---|
| Reference components | `r0`, `l0`, either `sigma0` | scalar |
| Singles | `t1[a,i]`, `r1[a,i]`, `l1[a,i]`, either `sigma1[a,i]` | `(nvir, nocc)` |
| Doubles | `t2[a,b,i,j]`, `r2[a,b,i,j]`, `l2[a,b,i,j]`, either `sigma2[a,b,i,j]` | `(nvir, nvir, nocc, nocc)` |
| One-body coefficients | `h[p,q]`, `b[p,q]` | `(norb, norb)` |
| Physicists' two-electron integrals | `v[p,q,r,s]` or `u[p,q,r,s]` | `(norb, norb, norb, norb)` |

Here `norb = nocc + nvir`. The virtual index `a` in a block corresponds
to `nocc + a` in a full integral array. Both sides use virtual-first
storage, so `l2[a,b,i,j]` represents $l_{ab}^{ij}$.

With $X_0=Y_0=1$, the right and left states use the biorthogonal
parametrization [1, 2]

$$
\begin{aligned}
T &= t_i^a X_i^a+w\,t_{ij}^{ab}X_{ij}^{ab},\\
R &= r_0+r_i^a X_i^a+w\,r_{ij}^{ab}X_{ij}^{ab},\\
L &= l_0+l_a^i Y_a^i+w\,l_{ab}^{ij}Y_{ab}^{ij},\\
|\Psi_R\rangle &= e^T R|\Phi_0\rangle, &
\langle\Psi_L| &= \langle\Phi_0|L e^{-T}.
\end{aligned}
$$

$T$ has no scalar. $L$ and $R$ are independent complex inputs, including
$l_0$ and $r_0$. Their pairing is bilinear, with no conjugation of the
left coefficients and no division by the overlap.

$$
S_{LR}=\langle\Psi_L|\Psi_R\rangle
=l_0r_0+l_a^i r_i^a+w\,l_{ab}^{ij}r_{ij}^{ab}.
$$

### Spin orbitals

Use $w=1/4$, $X_i^a=a_a^\dagger a_i$ and
$X_{ij}^{ab}=a_a^\dagger a_b^\dagger a_j a_i$. The $Y$ strings are the
adjoints of the corresponding $X$ strings. Doubles change sign under
either $a\leftrightarrow b$ or $i\leftrightarrow j$ separately. The weight
accounts for four copies of each independent amplitude.

### Closed-shell singlets

Use the Helgaker–Jørgensen–Olsen (HJO) duals [2] with
$E^p_q=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$ and $w=1/2$.

$$
\begin{aligned}
X_i^a &= E^a_i, &
Y_a^i &= \tfrac12 E^i_a,\\
X_{ij}^{ab} &= E^a_i E^b_j, &
Y_{ab}^{ij} &= \tfrac13 E^j_b E^i_a+\tfrac16 E^i_b E^j_a.
\end{aligned}
$$

Doubles satisfy $x_{abij}=x_{baji}$. The same weight applies when
$(a,i)=(b,j)$. In particular, $X_{ii}^{aa}$ excites both spins and
creates twice the corresponding paired determinant with its excitation
phase. Removing the weight on this diagonal would double its contribution.

## Embedding singlets into spin orbitals

Use interleaved zero-based spin labels `2*p + s`, with `s = 0` for
$\alpha$ and `s = 1` for $\beta$. Define

$$
\begin{aligned}
\mathcal S_1(x)_{a\sigma,i\rho}
 &= \delta_{\sigma\rho}x_{ai},\\
\mathcal S_2(x)_{a\sigma,b\tau,i\rho,j\kappa}
 &= \delta_{\sigma\rho}\delta_{\tau\kappa}x_{abij}
  - \delta_{\sigma\kappa}\delta_{\tau\rho}x_{abji}.
\end{aligned}
$$

**Right excitations.** The spin-orbital coordinates are
$(r_0,\mathcal S_1(r_1),\mathcal S_2(r_2))$. Apply the same excitation
maps to $t_1,t_2$. Within this singlet image one can read back the spatial
singles from the $\alpha\alpha$ block and the doubles from the
$\alpha\beta\alpha\beta$ block.

**Left duals.** Let $(P_{ij}x)_{abij}=x_{abji}$ exchange only the two
occupied slots. The spin-orbital coordinates are

$$
\left(l_0,\ \mathcal S_1(l_1/2),\
\mathcal S_2\!\left(\tfrac13 l_2+\tfrac16 P_{ij}l_2\right)\right).
$$

To see why the maps differ, contract two right embeddings with the spin
weights. The singles contraction gives $2\sum_{ai} x_{ai}y_{ai}$. Summing
the four direct and exchange products of the doubles gives

$$
\tfrac14\sum_{\text{spin orbitals}}\mathcal S_2(x)\mathcal S_2(y)
=\tfrac12\sum_{abij}x_{abij}\big[(4I-2P_{ij})y\big]_{abij}.
$$

Since $P_{ij}^2=I$, the inverse doubles metric is
$(4I-2P_{ij})^{-1}=I/3+P_{ij}/6$. Applying both inverse metrics to the
left vector recovers $S_{LR}$, including coincident pairs. Equivalently,
recover the spatial left singles by summing over equal spins on $a,i$,
and the doubles by summing over $\sigma,\tau$ on
$(a\sigma,b\tau,i\sigma,j\tau)$. A spin-independent action preserves
these respective right and left embeddings.

## Bare operators and reference energy

The coefficient arrays follow the creation-first ordering of the
[spin-orbital](../manybody_lib/coupled_cluster/spin_orbital/ccsd/) and
[closed-shell](../manybody_lib/coupled_cluster/closed_shell/ccsd/) kernels.

$$
\begin{aligned}
H_{\mathrm{spin}} &= h^p_q a_p^\dagger a_q
  +\tfrac14 v^{pq}_{rs}a_p^\dagger a_q^\dagger a_s a_r,\\
H_{\mathrm{singlet}} &= h^p_q E^p_q+\tfrac12 u^{pq}_{rs}e^{pq}_{rs},\\
e^{pq}_{rs} &= E^p_r E^q_s-\delta_{rq}E^p_s .
\end{aligned}
$$

Here $u^{pq}_{rs}=u^{qp}_{sr}$ is the ordinary spatial integral. For
spin-independent $H$, use the same $\mathcal S_1$ on $h$ and
$v=\mathcal S_2(u)$ on general indices. The spin-orbital formulation
also accepts general antisymmetrized $v$ outside this singlet embedding.
A one-body operator $B$ uses $b$ in place of $h$ and omits the interaction.

When comparing with normal-ordered kernels, use the electronic reference
energy and all four blocks of the Fock matrix.

| Representation | $f^p_q$ | $E_{\mathrm{ref}}$ |
|---|---|---|
| Spin orbitals | $h^p_q+\sum_i v^{pi}_{qi}$ | $\tfrac12\sum_i(h^i_i+f^i_i)$ |
| Closed shell | $h^p_q+\sum_i(2u^{pi}_{qi}-u^{pi}_{iq})$ | $\sum_i(h^i_i+f^i_i)$ |

No canonical or stationarity condition is imposed. For a fixed $T$ and
$H(t)=H_0+V(t)$ one can add the two actions. Include the reference
expectation of $V(t)$ exactly once. The caller controls any energy shift.

## Projections and checks

Form $\bar O=e^{-T}Oe^T$ in the full determinant sector before projecting
onto the reference, singles and doubles. For each output label $\mu$ use

$$
\begin{aligned}
\sigma^R_\mu &= \langle\Phi_0|Y_\mu\bar O R|\Phi_0\rangle,\\
\sigma^L_\mu &= \langle\Phi_0|L\bar O X_\mu|\Phi_0\rangle,\\
\langle L,\sigma^R\rangle
 &= \langle\Phi_0|L\bar O R|\Phi_0\rangle
 = \langle\sigma^L,R\rangle .
\end{aligned}
$$

The weights enter the input expansions and pairings. Each projection
returns its block directly. Thus the identity returns the original vector
on either side. For $R=(1,0,0)$, the right action of $H$ returns the full
CCSD electronic energy and both $T$ residuals. For $L=(1,0,0)$, the left
action gives the same energy and the two Lambda source terms at zero
Lambda. The ground-state choice $L=(1,\Lambda_1,\Lambda_2)$ is a special
case of the independent left vector.

The [regressions](../tests/symbolic/test_eom_ccsd_determinants.py)
compare the 36 determinants with $N_\alpha=N_\beta=2$ in four spatial
orbitals against the corresponding sector of all 70 four-electron
determinants in eight spin orbitals. They also exercise general
spin-orbital inputs and the $T=0$ CISD limit. Two small matrix elements
expose errors that an energy-only check could miss.

- **Zero overlap.** For $T=0$, take $B=E^a_i$, $R=rE^a_i$ and
  $L=lY_{aa}^{ii}/2$. Then $S_{LR}=0$, but the right doubles entry is
  $2r$, the left singles entry is $l$ and the matrix element is $lr$.
- **Intermediate triple.** Choose distinct $i,j$ and distinct $a,b$.
  Set $T=tE^a_i$, $B=E^i_a$ and only $r_{jj}^{bb}=l_{bb}^{jj}=1$.
  Acting on the doubly excited ket, $T$ creates a triple that $B$ returns
  to the same double in two spin channels. Both projected doubles entries
  are $2t$ and the weighted matrix element is $t$. Truncating the matrix
  products to singles and doubles prematurely would give zero.

Run the checks from the repository root. The absolute tolerance is
$2\times10^{-12}$ with zero relative tolerance.

```bash
python -m pytest -q tests/symbolic/test_eom_ccsd_determinants.py
```

## Numerical reference kernels

The [spin-orbital](../manybody_lib/coupled_cluster/spin_orbital/eom_ccsd/)
and [closed-shell HJO](../manybody_lib/coupled_cluster/closed_shell/eom_ccsd/)
packages expose the same direct calls and preparation functions. Both use **bare electronic
integrals**. The matrix `h` contains the one-electron terms only. Supply
the ordinary spatial tensor `u` for HJO or the antisymmetrized spin-orbital
tensor `v` for spin orbitals. The kernels reconstruct the corresponding
Fock matrix and electronic reference energy using the formulas above.

For example, given spatial integrals, cluster amplitudes and two trial vectors,
the HJO calls are

```python
from manybody_lib.coupled_cluster.closed_shell import eom_ccsd as eom

t = (t1, t2)
left = (l0, l1, l2)
right = (r0, r1, r2)

sigma_r = eom.compute_sigma_r(h, u, *t, *right)
sigma_l = eom.compute_sigma_l(h, u, *t, *left)
field_r = eom.compute_one_body_sigma_r(b, *t, *right)
field_l = eom.compute_one_body_sigma_l(b, *t, *left)

overlap = eom.compute_overlap(*left, *right)
gamma = eom.compute_one_rdm(*t, *left, *right)
Gamma = eom.compute_two_rdm(*t, *left, *right)
```

To use the spin-orbital formulation, import `eom_ccsd` from
`manybody_lib.coupled_cluster.spin_orbital` and pass `v` in place of `u`.
All arrays, including `b` and the trial amplitudes, must use the chosen
representation. Supply the doubles with the symmetries specified above.
The kernels check dimensions and accept independent complex inputs.

Each action returns a tuple of the scalar, singles and doubles. To form
the action of $H+B$ add the corresponding blocks. The dedicated field
actions include the occupied trace and require only `b` and the amplitudes.
The density calls return full arrays with creation-first axes. Pass
`normal_ordered=True` to either density function to evaluate the
reference-normal-ordered operator. Neither mode divides by the overlap.

The [generator](generate_eom_ccsd_kernels.py) converts the expanded
symbolic projections to contraction tables using exact rational weights.
It checks the split between reference and normal-ordered terms against
the separately derived normal-ordered densities. The numerical calls use
NumPy and opt_einsum without importing the symbolic engines. The
public action functions prepare the operator and apply it once. The
`sigma_r_ref`, `sigma_l_ref`, `one_body_sigma_r_ref` and
`one_body_sigma_l_ref` modules retain the expanded implementations with
the same function names and arguments.

Run the following commands from the repository root with the development
dependencies installed. Omit `--check` to regenerate the tables. Use
`--representation closed_shell` or `--representation spin_orbital` to
select a single representation.

```bash
python dev/generate_eom_ccsd_kernels.py --check
python -m pytest -q tests/coupled_cluster/test_eom_ccsd*.py
```

## Configuration weights

Both EOM-CCSD namespaces provide `compute_configuration_weights`.
Use the cluster amplitudes `t = (t1, t2)` and vectors
`left = (l0, l1, l2)` and `right = (r0, r1, r2)` defined above.
Singles use axes `(a, i)`, doubles use `(a, b, i, j)`, and
`l0` and `r0` are scalars. The amplitudes and left duals follow the
spin-orbital or HJO conventions of the selected namespace.

```python
w0, w1, w2 = eom.compute_configuration_weights(*t, *left, *right)
reference, singles, doubles = eom.compute_configuration_weights(
    *t, *left, *right, per_configuration=True
)
```

In the working orthonormal orbital basis the signed weight of a
determinant $|\Phi_\mu\rangle$ is

$$
W_\mu = \mathrm{Re}\bigl(
\langle\Phi_0|L e^{-T}|\Phi_\mu\rangle
\langle\Phi_\mu|e^T R|\Phi_0\rangle
\bigr).
$$

The left and right amplitudes enter bilinearly. Their weights sum to
`eom.compute_overlap(*left, *right).real`. The sum is one for a
biorthonormal state and zero for a zero-overlap pair, whose individual
weights can still be nonzero. The default returns the three rank totals
for the reference, singles, and doubles. The dressed bra has support
through doubles, so every higher-rank determinant has zero weight.

With `per_configuration=True`, the reference is a scalar, singles
have shape `(nvir, nocc)`, and the doubles matrix uses lexicographically
ordered virtual pairs as rows and occupied pairs as columns.

| Representation | Virtual pairs | Occupied pairs | Each entry represents |
| --- | --- | --- | --- |
| Spin orbitals | $a<b$ | $i<j$ | One determinant |
| Closed-shell HJO | $a\le b$ | $i\le j$ | One spatial occupation summed over spin assignments |

Summing either array gives its rank total.
[Algebraic derivation](eom_ccsd_configuration_weights.md)

## Repeated actions at fixed T

Use one preparation per independent operator. The same object works for
both sides. The example uses the HJO arrays defined above. For spin
orbitals use the corresponding import and replace `u` with `v`.

```python
ham = eom.prepare_hamiltonian(h, u, t1, t2)
field = eom.prepare_one_body(b, t1, t2)
right_h = ham.sigma_r(*right)
left_h = ham.sigma_l(*left)
right_b = field.sigma_r(*right)
left_b = field.sigma_l(*left)

# A complex coefficient multiplies both sides without conjugation.
def combine(h_blocks, b_blocks, coefficient):
    return tuple(x + coefficient * y for x, y in zip(h_blocks, b_blocks, strict=True))

right_total = combine(right_h, right_b, coefficient)
left_total = combine(left_h, left_b, coefficient)
```

For a series of vectors use `ham.sigma_r_batch(right_vectors)` or
`ham.sigma_l_batch(left_vectors)`. Both methods accept an iterable of
scalar, singles and doubles triples. They return a tuple of independent
results in the original order. The batch reuses setup and evaluates the
vectors sequentially. The field object has the same interface. For
memory-limited work, iterate with the single-vector calls so the caller
can release each output immediately.

### What changes between applications

- **Trial vectors or scalar field strengths.** Reuse the preparations.
  Every application uses fresh work arrays. Left and right trials,
  reference components and real or complex dtypes may vary independently.
- **One operator changes.** Prepare that operator again. The original
  object owns its data, so changing the caller's inputs leaves its results
  unchanged. A coefficient multiplying a fixed field component can be
  applied to its output as shown above.
- **Cluster or orbital basis changes.** Rebuild all affected preparations
  with the updated amplitudes and consistently transformed operator
  inputs. No global cache of energies, amplitudes or operator values is
  used. Releasing the object releases its fixed arrays. Shape-dependent
  contraction paths can outlive it.

### Factorization and storage

The [factored equations](../symbolic_derivations/closed_shell/eom_ccsd_factorized_expressions.pdf)
give both projections with the same CCSD blocks. For the Hamiltonian,
preparation calls the existing CCSD correlation energy and right residual
kernels once. It builds the fixed $F$ and $W$ blocks using the triangular
$T_1$ rotation internally. Supply **bare** integrals. The homogeneous
Lambda equations give the weighted transpose Jacobian. Reversing their
linear contractions generates the right Jacobian. The energy, reference
column, source and product of the trial singles with the singles residual
restore the unshifted action for nonstationary $T$.

For $o$ occupied and $v$ virtual orbitals, the Hamiltonian snapshot owns
one dense $v^2$ by $v^2$ matrix of bare integrals, plus blocks of sizes
$O(ov^3+o^2v^2+o^3v+o^4)$ and lower ranks. The same packed matrix
serves both directions. A real ladder acts on the real and imaginary
parts of complex trials in separate panels. The $T$ dressing of the
particle ladder uses smaller contractions. No dressed $v^4$ tensor
or explicit three-body block is required. Each Hamiltonian application
costs at most $O(N^6)$ when both orbital dimensions grow with $N$.
The dedicated one-body path retains matrices and amplitude-sized arrays
only, uses no two-electron tensor and costs at most $O(N^5)$ per vector.
The `nbytes` property reports the numerical storage of one snapshot,
excluding Python overhead, transient work and any caller-owned inputs.
The full density functions remain independent of these preparations.

The [generator](generate_eom_ccsd_factorization.py) verifies each
factorization by [exact expansion](eom_ccsd_expand.py) against the
milestone 5 tables, with separate CCSD polynomials for the Hamiltonian
reference column. The [benchmark](eom_ccsd_benchmark.md) reports setup,
warm applications, batch times, densities and memory separately.

```bash
python dev/generate_eom_ccsd_factorization.py --check
python dev/generate_eom_ccsd_documents.py --document factorized --check
python -m pytest -q tests/coupled_cluster/test_eom_ccsd_prepared.py
```

## Kernel identity tests

The numerical tests exercise the public spin-orbital and HJO kernels
with deterministic noncanonical input matrices, complex cluster amplitudes
and independent complex left and right vectors. The double-precision
identities use absolute tolerance $2\times10^{-12}$ and zero relative
tolerance.

| Case | Checks |
|---|---|
| Nonstationary cluster | A complex field coefficient scales the field contribution equally on both sides. Adding $c/N_e$ to each diagonal entry of $h$ adds $c$ times the trial vector to each action. |
| Complex and zero overlaps | Left and right actions agree under the bilinear pairing for both $H$ and $B$. The 1-RDM trace gives $N_e S_{LR}$, the 2-RDM contraction gives $(N_e-1)\gamma$, and contractions of the RDMs with the integrals reproduce both matrix elements. |
| Stationary cluster with nonzero doubles | A real pair-hopping Hamiltonian couples the reference and one double. For a prescribed pair amplitude $t$, choose the coupling $g$ to satisfy $g+(E_D-E_0)t-gt^2=0$, where $E_D-E_0$ is the uncoupled energy gap. The computed right and left ground-state actions give the analytic unshifted eigenvalue. |
| Zero cluster | Both actions agree with a direct determinant projection onto the reference, singles and doubles. For a diagonal $H_0$ with a pure excitation field, the right reference drives singles and a right singles trial drives doubles. The left tests check the transposed couplings. |

The [reference-column tests](../tests/coupled_cluster/test_eom_ccsd.py)
also compare a nonstationary right reference input with the independent
CCSD energy and both residuals across four real and complex dtypes. Their
tolerance is 100 times the epsilon of the tested dtype for both absolute
and relative error.

Run from the repository root.

```bash
python -m pytest -q tests/coupled_cluster/test_eom_ccsd*.py
```

The determinant checks construct their small synthetic spaces directly
from fermion operators. The stationary tests determine the amplitudes
algebraically.

## References

1. J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993).
2. T. Helgaker, P. Jørgensen and J. Olsen, [Molecular Electronic-Structure Theory, Chapter 13](https://doi.org/10.1002/9781119019572.ch13), Wiley (2000).
