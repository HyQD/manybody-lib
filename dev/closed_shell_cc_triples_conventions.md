# Closed-shell CCSDT and CCDT conventions

RCCSDT uses $T=T_1+T_2+T_3$ and
$\Lambda=\Lambda_1+\Lambda_2+\Lambda_3$.
RCCDT uses $T=T_2+T_3$ and $\Lambda=\Lambda_2+\Lambda_3$, with doubles and
triples projection equations. The right state is $e^T|\Phi_0\rangle$ and the
left state is $\langle\Phi_0|(1+\Lambda)e^{-T}$. The left multipliers are
independent complex coordinates. All amplitude pairings below are bilinear.

## Excitation operators and array layouts

The reference $\Phi_0$ is a closed-shell determinant of orthonormal spatial
orbitals, which may be complex and noncanonical. Indices $i,j,k$ are
occupied and $a,b,c$ are virtual. Write
$E^p_q=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$.

For rank $r$, let $A=(a_1,\ldots,a_r)$ and $I=(i_1,\ldots,i_r)$. Define
$X_I^A=\prod_{s=1}^r E^{a_s}_{i_s}$ and the raw de-excitation
$Z_A^I=\prod_{s=1}^r E^{i_s}_{a_s}$. The product order within each word is
immaterial because the occupied and virtual spaces are disjoint. Let $Y_A^I$
be the metric dual of $Z_A^I$, defined below. The operators are

$$
T_r=\frac1{r!}\sum_{A,I} t_I^A X_I^A,\qquad
\Lambda_r=\frac1{r!}\sum_{A,I}\lambda_A^I Y_A^I .
$$

Both sums are over ordered orbital indices, including repetitions. Both
amplitude tensors are invariant under simultaneous permutations of the pairs
$(a_s,i_s)$. In formulas, $\lambda_A^I$ has occupied upper indices. Numerical
arrays follow RCCSD and store both amplitudes and both residuals in
virtual-first order. The triples shape is $(n_v,n_v,n_v,n_o,n_o,n_o)$.
Converting the symbolic left slot order $(I,A)$ to the numerical layout
$(A,I)$ exchanges the two index groups without complex conjugation.

## Metric resolution

Let $P_\pi$ permute the occupied slots in a virtual-first array by
$\pi\in S_r$, holding virtual labels fixed. On arrays symmetric under
simultaneous column permutations, the determinant overlap with a cluster
component satisfies

$$
\langle\Phi_0|Z_A^I T_r|\Phi_0\rangle=(G_r t)_I^A.
$$

Here $G_r$ is the Matthews permutation action, already including the effect
of the $1/r!$ in $T_r$. For rank one and two it is $G_1=2\mathbb 1$ and
$G_2=4\mathbb 1-2P_{(12)}$. Thus $Y_1=Z_1/2$, and
$Y_2=Z_2/3+P_{(12)} Z_2/6$, the HJO projectors used by RCCSD.

For rank three the action and its Moore–Penrose inverse are

$$
\begin{aligned}
G_3 &= 8\mathbb 1 -4\sum_{\pi\ {\rm transposition}}P_\pi
                         +2\sum_{\pi\ {\rm 3\text{-}cycle}}P_\pi,\\
G_3^+ &= \frac{17}{144}\mathbb 1
      - \frac{1}{144}\sum_{\pi\ {\rm transposition}}P_\pi
      - \frac{7}{144}\sum_{\pi\ {\rm 3\text{-}cycle}}P_\pi,\\
P_{\rm phys} &= G_3^+G_3=G_3G_3^+
             =\mathbb 1-\frac16\sum_{\pi\in S_3}P_\pi .
\end{aligned}
$$

Apply all six slot permutations with their multiplicities, even when
different permutations give the same index tuple. Use $P_{\rm phys}t$ and
$P_{\rm phys}\lambda$ as the zero-null representatives. At ranks one and two
take $G_r^+=G_r^{-1}$ and $P_{\rm phys}=\mathbb 1$.

The right projector is $Y_3=G_3^+ Z_3$. The left multiplier is a separate
operator $\Lambda_3=\lambda\cdot Y_3/6$. Equivalently its coefficient in
the raw $Z_3$ basis is $G_3^+\lambda$, using the symmetry of $G_3^+$ under the
ordered-index bilinear contraction. Its pairing with the cluster is

$$
\langle\Phi_0|\Lambda_3 T_3|\Phi_0\rangle
   =\frac16 \sum_{A,I} \lambda_A^I (P_{\rm phys}t)_I^A .
$$

A null shift in either amplitude leaves the corresponding operator action
invariant. With $T_r$ and $\Lambda_r$ in the gauge above, the amplitude
pairing for all retained ranks is the ordered contraction with weight
$1/r!$.

## Residual coordinates

With $\bar H=e^{-T}He^T$, define
$E_{\rm CC}=\langle\Phi_0|\bar H|\Phi_0\rangle$ and
$\mathcal L=\langle\Phi_0|(1+\Lambda)\bar H|\Phi_0\rangle$. A right overlap
$q_{r,I}^A=\langle\Phi_0|Z_A^I\bar H|\Phi_0\rangle$ maps to the
amplitude-coordinate residual $R_r=G_r^+q_r$. The left residual $L_r$ is
the derivative in the physical right amplitude directions. It is the
commutator projection with the raw excitation $X_I^A$,

$$
L_{r,A}^I=\langle\Phi_0|(1+\Lambda)[\bar H,X_I^A]|\Phi_0\rangle .
$$

With fixed integrals, these definitions give

$$
\delta\mathcal L
  =\sum_{r\ {\rm retained}}\frac1{r!}
    \sum_{A,I}\bigl(\delta\lambda_A^I R_{r,I}^A
                         + L_{r,A}^I\delta t_I^A\bigr).
$$

The commutator vanishes in null directions, so the exact $L_3$ is already
physical. The left residual therefore needs no second $G_3^+$ resolution.
For comparisons with Matthews’s energy-shifted left projection in
Eq. (3.76), match the residual definitions when the right amplitudes are
away from stationarity.

### Evaluating Lambda at fixed cluster amplitudes

With $f$, $u$, and $T$ fixed, the left residual has the affine form
$L(\Lambda)=b+A\Lambda$, where $b=L(0)$. Prepare it once for the duration
of a fixed-$T$ solve.

```python
from manybody_lib.coupled_cluster.closed_shell import ccsdt

prepared = ccsdt.prepare_rhs_l(f, u, t1, t2, t3)
b1, b2, b3 = prepared.source
action1, action2, action3 = prepared.apply(l1, l2, l3)
residual1, residual2, residual3 = prepared(l1, l2, l3)
```

The homogeneous action can be used in a Krylov solve of $A\Lambda=-b$ in
the independent amplitude coordinates.
The full residual can be used in Jacobi or DIIS updates. Each call builds
the intermediates that depend on the trial $\Lambda$. The evaluator
borrows the validated inputs and expects them to stay fixed. If a trial
$\Lambda$ promotes the cluster amplitude dtype, that call rebuilds the
fixed intermediates in the promoted dtype. The optional
`max_cache_bytes` limits one additional array of the size of $T_3$, the
exchange combination $\widehat t$ of the
[compact equations](closed_shell_cc_triples_benchmark.md#compact-equations). It
defaults to 16 MiB. Without that array each call forms the combination again.

RCCDT provides the same interface with ranks two and three. For coupled
time propagation, `compute_rhs_pair` evaluates both residuals at the same
stage and shares compatible intermediates. A new stage with changed
$T$ or integrals requires fresh intermediates.

## Mapping to spin orbitals and back

Let bold labels denote spin orbitals
$\mathbf A=(a_1\sigma_1,\ldots,a_r\sigma_r)$ and
$\mathbf I=(i_1\tau_1,\ldots,i_r\tau_r)$. For a column-symmetric spatial
tensor $x$, define its separately antisymmetric embedding by

$$
(\mathcal A_r x)_{\mathbf I}^{\mathbf A}
 =\sum_{\pi\in S_r}\operatorname{sgn}(\pi)\,
    x_{i_{\pi(1)}\ldots i_{\pi(r)}}^{a_1\ldots a_r}
    \prod_{s=1}^r\delta_{\sigma_s,\tau_{\pi(s)}} .
$$

The spin-orbital normalization is $1/(r!)^2$, since both groups have
independent permutations. With that weight, the right amplitudes are
$t_{\rm SO}=\mathcal A_r t$ and the left amplitudes are
$\lambda_{\rm SO}=\mathcal A_r(G_r^+\lambda)$ in virtual-first layout.
The left operator uses the spin-orbital de-excitation word with the same
coefficients and no complex conjugation.

Define the corresponding-spin trace $S_r q$ by summing
$q_{i_1\sigma_1\ldots i_r\sigma_r}^{a_1\sigma_1\ldots a_r\sigma_r}$
over all $r$ spin labels. For a separately antisymmetric spin-orbital
array $q$, the bilinear pairing gives
$(\mathcal A_r x)\cdot q/(r!)^2=x\cdot S_rq/r!$.
Consequently the right and left spin-orbital residuals map back as

$$
R_r=G_r^+ S_r R_{r,{\rm SO}},\qquad
L_r=S_r L_{r,{\rm SO}} ,
$$

where the left arrays on both sides use the same virtual-first layout.
The trace is the weighted algebraic transpose of the embedding.

## Hamiltonian and density order

Use the RCCSD convention $u^{pq}_{rs}=\langle pq|w|rs\rangle$ in
physicists’ order, with simultaneous exchange
$u^{pq}_{rs}=u^{qp}_{sr}$. Then
$f^p_q=h^p_q+\sum_i(2u^{pi}_{qi}-u^{pi}_{iq})$. Retain both occupied–virtual
Fock blocks. The antisymmetrized spin-orbital interaction is

$$
v^{p\sigma\,q\tau}_{r\mu\,s\nu}
  =u^{pq}_{rs}\delta_{\sigma\mu}\delta_{\tau\nu}
   -u^{pq}_{sr}\delta_{\sigma\nu}\delta_{\tau\mu}.
$$

The density slots are
$\gamma^q_p=\langle\widetilde\Psi|E^p_q|\Psi\rangle$ and
$\Gamma^{rs}_{pq}=\langle\widetilde\Psi|e^{pq}_{rs}|\Psi\rangle$, with
$e^{pq}_{rs}=E^p_rE^q_s-\delta_{rq}E^p_s$. For a spin-orbital comparison,
sum $\gamma^{q\sigma}_{p\sigma}$ over $\sigma$ and
$\Gamma^{r\sigma\,s\tau}_{p\sigma\,q\tau}$ over $\sigma,\tau$.
The full densities include the reference contributions and give
$\mathcal L=h^p_q\gamma^q_p+\tfrac12 u^{pq}_{rs}\Gamma^{rs}_{pq}$.

## References

- D. A. Matthews, *Non-orthogonal Spin-adaptation and Application to Coupled
  Cluster up to Quadruple Excitations*, PhD thesis, University of Texas at
  Austin (2014). [§3.1, spin summation](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=76) · [§3.4, left projection](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=96)
- [RCCSD conventions and equations](../symbolic_derivations/closed_shell/closed_shell_ccsd_expressions.pdf) · [Matthews CI manifold](../symbolic_derivations/closed_shell/closed_shell_ci_expressions.pdf)
