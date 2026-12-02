# Spin-orbital CCSD residuals

This derivation gives the unperturbed $T_1$, $T_2$, $\Lambda_1$, and
$\Lambda_2$ equations for a single Slater determinant reference. The
operator derivation starts from the reference-normal-ordered Hamiltonian.
Gauss and Stanton's Tables I–III provide the reference equations for
checking the projected residuals and their intermediates.
[Gauss and Stanton (1995), pp. 3563–3566](#reference)

## Spin orbitals and normal ordering

Occupied spin orbitals are denoted by $i,j,k,l,m,n$, virtual spin orbitals
by $a,b,c,d,e,f$, and general spin orbitals by $p,q,r,s$. Repeated
internal indices are summed over their orbital spaces. The spin orbitals
are orthonormal and can be noncanonical and complex.

The antisymmetrized spin-orbital integrals use physicists' ordering, with
creation labels first:

$$
\langle pq|rs\rangle
=\iint \chi_p^*(x_1)\chi_q^*(x_2) w(x_1,x_2)
       \chi_r(x_1)\chi_s(x_2)\,\mathrm dx_1\,\mathrm dx_2,
\qquad
v_{pqrs}=\langle pq\Vert rs\rangle
=\langle pq|rs\rangle-\langle pq|sr\rangle.
$$

Here $w$ is the symmetric two-particle interaction and each $x$ includes
space and spin. The index symmetries used in the derivation are
$v_{pqrs}=-v_{qprs}=-v_{pqsr}=v_{qpsr}$. A Hermitian interaction also gives
$v_{pqrs}=v_{rspq}^*$, but the derivation uses only the separate
bra- and ket-pair antisymmetries. Both $f_{ia}$ and $f_{ai}$ are retained.

Let $h_{pq}=\langle p|\hat h|q\rangle$ be the bare one-electron matrix and
$|\Phi_0\rangle$ the reference. The electronic Hamiltonian and its
reference-normal-ordered part are

$$
\begin{aligned}
H &= \sum_{pq}h_{pq}a_p^\dagger a_q
   +\tfrac14\sum_{pqrs}v_{pqrs}a_p^\dagger a_q^\dagger a_s a_r
   = E_{\mathrm{ref}}+H_N,\\
H_N &= \sum_{pq} f_{pq}\{a_p^\dagger a_q\}
    +\tfrac14\sum_{pqrs}v_{pqrs}\{a_p^\dagger a_q^\dagger a_s a_r\},\\
f_{pq} &= h_{pq}+\sum_i v_{piqi},
\qquad
E_{\mathrm{ref}} = \sum_i h_{ii}+\tfrac12\sum_{ij}v_{ijij}.
\end{aligned}
$$

Braces denote normal ordering relative to $|\Phi_0\rangle$. Write $n_p=1$
for an occupied orbital and $n_p=0$ for a virtual orbital. The possible
reference contractions are

$$
\langle\Phi_0|a_p^\dagger a_q|\Phi_0\rangle=\delta_{pq} n_p,
\qquad
\langle\Phi_0|a_p a_q^\dagger|\Phi_0\rangle=\delta_{pq}(1-n_p).
$$

## CCSD states and residuals

The excitation monomials are

$$
X_i^a=a_a^\dagger a_i,\qquad
X_{ij}^{ab}=a_a^\dagger a_b^\dagger a_j a_i,\qquad
|\Phi_\mu\rangle=X_\mu|\Phi_0\rangle.
$$

The index $\mu$ labels a single or an independently ordered double. The
right and left states are

$$
|\Psi\rangle=e^T|\Phi_0\rangle,\qquad
\langle\widetilde\Psi|=\langle\Phi_0|(1+\Lambda)e^{-T},
$$

where

$$
\begin{aligned}
T&=\sum_{ia}t_i^a X_i^a
  +\tfrac14\sum_{ijab}t_{ij}^{ab}X_{ij}^{ab},\\
\Lambda&=\sum_{ia}\lambda_a^i (X_i^a)^\dagger
  +\tfrac14\sum_{ijab}\lambda_{ab}^{ij}(X_{ij}^{ab})^\dagger.
\end{aligned}
$$

The doubles amplitudes have independent occupied- and virtual-pair
antisymmetries. The $1/4$ accounts for both orders of each pair in the sums.
The left amplitudes $\lambda$ are independent of $t$. The overlap
$\langle\widetilde\Psi|\Psi\rangle$ is unity. Gauss and Stanton discuss the
exponential ansatz and the biorthogonal interpretation of the left
amplitudes. [Gauss and Stanton (1995), Sec. II, p. 3562](#reference)

Let $\bar H_N=e^{-T}H_Ne^T$. Its reference scalar is the electronic
correlation energy:

$$
E_c=\langle\Phi_0|\bar H_N|\Phi_0\rangle
=\sum_{ia}f_{ia}t_i^a
+\tfrac14\sum_{ijab}v_{ijab}t_{ij}^{ab}
+\tfrac12\sum_{ijab}v_{ijab}t_i^a t_j^b.
$$

The total electronic CC energy is $E_{\mathrm{ref}}+E_c$. The right
residual and the CC Lagrangian are

$$
R_\mu=\langle\Phi_\mu|\bar H_N|\Phi_0\rangle,\qquad
\mathscr L=E_{\mathrm{ref}}+\langle\Phi_0|(1+\Lambda)\bar H_N|\Phi_0\rangle.
$$

The symbolic comparison shows that the derivative of $\mathscr L$ with
respect to the independent right amplitude $t_\mu$ reproduces the Table II
left residual at arbitrary trial amplitudes.
[Gauss and Stanton (1995), Table II](#reference)

The excitation monomials commute, so this derivative is a projected
commutator.

$$
\begin{aligned}
L_\mu
&=\frac{\partial\mathscr L}{\partial t_\mu}
 =\langle\Phi_0|(1+\Lambda)[\bar H_N,X_\mu]|\Phi_0\rangle\\
&=D_\mu-\langle\Phi_0|(1+\Lambda)X_\mu(\bar H_N-E_c)|\Phi_0\rangle,\\
D_\mu&=\langle\Phi_0|(1+\Lambda)(\bar H_N-E_c)|\Phi_\mu\rangle .
\end{aligned}
$$

Here $D_\mu$ is the energy-shifted left eigenvector projection. When the
full Hamiltonian is used, the shift is $E_{\mathrm{ref}}+E_c$ instead
of $E_c$. In CCSD the correction to $D_\mu$ can contribute only when
$X_\mu$ is a single and acts on the right singles residual. With the
operator ordering above,
$X_i^aX_j^b|\Phi_0\rangle=|\Phi_{ij}^{ab}\rangle$ for distinct pairs, and
$\langle\Phi_0|\Lambda_2|\Phi_{ij}^{ab}\rangle=\lambda_{ab}^{ij}$. This gives

$$
L_a^i=D_a^i-\sum_{jb}\lambda_{ab}^{ij}R_j^b,\qquad
L_{ab}^{ij}=D_{ab}^{ij}.
$$

The two singles definitions coincide when $R_1=0$. At a stationary CCSD
solution the right and Lagrangian left residuals all vanish.

## Connected Wick derivation

In the particle–hole representation every field in $T$ creates a
quasiparticle. Wick contractions between cluster operators therefore
vanish. The generator expands $H_N e^T$ with weights $1/(m!\,n!)$ for
products $H_NT_1^mT_2^n$ and retains only Wick patterns in which each
cluster vertex contracts directly with the Hamiltonian. A contraction
to a bra or ket projector does not meet this condition. Unlinked
cluster vertices commute through the other creation fields and cancel
against the expansion of $e^{-T}$.

The result is equivalent to the BCH expansion

$$
\bar H_N = \sum_{k=0}^{4}\frac{1}{k!}\operatorname{ad}_T^{(k)}(H_N),
\qquad
\operatorname{ad}_T^{(0)}(H_N)=H_N,\qquad
\operatorname{ad}_T^{(k+1)}(H_N)=[\operatorname{ad}_T^{(k)}(H_N),T].
$$

The four-line two-body Hamiltonian allows at most four linked cluster
vertices. Full contractions with the external reference, singles,
doubles, or $\Lambda$ words evaluate the projections. Canonicalization
combines equivalent terms using dummy renaming and the tensor
antisymmetries, with the free labels held fixed.

## Gauss–Stanton intermediates

The antisymmetrizer $P_-(pq)$ acts by $1-(p\leftrightarrow q)$ on the
complete expression to its right. Table III(d) defines the effective
doubles amplitudes. [Gauss and Stanton (1995), Table III(d)](#reference)

$$
\tau_{ij}^{ab}=t_{ij}^{ab}+\tfrac12 P_-(ij)P_-(ab)t_i^a t_j^b,\qquad
\widetilde\tau_{ij}^{ab}=t_{ij}^{ab}+\tfrac14 P_-(ij)P_-(ab)t_i^a t_j^b.
$$

The right residuals in Table I use the following $\widetilde F,\widetilde W$
blocks. [Gauss and Stanton (1995), Tables I and III(a)](#reference)

$$
\begin{aligned}
\widetilde F_{ae}&=f_{ae}-\tfrac12 f_{me}t_m^a+t_m^f v_{amef}
                         -\tfrac12\widetilde\tau_{mn}^{af}v_{mnef},\\
\widetilde F_{mi}&=f_{mi}+\tfrac12 f_{me}t_i^e+t_n^e v_{mnie}
                         +\tfrac12\widetilde\tau_{in}^{ef}v_{mnef},\\
\widetilde F_{me}&=f_{me}+t_n^f v_{mnef},\\
\widetilde W_{mnij}&=v_{mnij}+P_-(ij)(t_j^e v_{mnie})
                            +\tfrac14\tau_{ij}^{ef}v_{mnef},\\
\widetilde W_{abef}&=v_{abef}-P_-(ab)(t_m^b v_{amef})
                            +\tfrac14\tau_{mn}^{ab}v_{mnef},\\
\widetilde W_{mbej}&=v_{mbej}+t_j^f v_{mbef}-t_n^b v_{mnej}
                            -(\tfrac12 t_{jn}^{fb}+t_j^f t_n^b)v_{mnef}.
\end{aligned}
$$

The left residuals in Table II use the one- and two-body coefficients
$F,W$ of the reference-normal-ordered similarity-transformed Hamiltonian.
[Gauss and Stanton (1995), Tables II and III(b), note 43](#reference)

$$
\bar H_N = E_c+\sum_{pq}F_{pq}\{a_p^\dagger a_q\}
+\tfrac14\sum_{pqrs}W_{pqrs}\{a_p^\dagger a_q^\dagger a_s a_r\}
+\bar H_N^{(\geq3)}.
$$

The generator extracts these untilded coefficients by leaving two or four
external field lines of the connected Hamiltonian open and applying the
normal-ordering sign for the corresponding electron word. In the equivalent projected Wick
calculation, external bra and ket fields must connect to the transformed
Hamiltonian. This excludes lower-rank terms that could otherwise enter
through direct contractions between the external projectors.

The tilde blocks regroup the same contractions for the right projections.
For example, $F_{ae}=\widetilde F_{ae}-\tfrac12 t_m^a\widetilde F_{me}$
and $W_{mbej}=\widetilde W_{mbej}-\tfrac12 t_{jn}^{fb}v_{mnef}$.
The two ladder terms $\tfrac12\tau_{mn}^{ab}\widetilde W_{mnij}$ and
$\tfrac12\widetilde W_{abef}\tau_{ij}^{ef}$ share the product
$\tau_{mn}^{ab}v_{mnef}\tau_{ij}^{ef}$. The $1/4$ inside each tilded
$W$ contributes $1/8$ to that product from each ladder. This gives
the required $1/4$ in the expanded residual.
[Gauss and Stanton (1995), Tables I(b), III(a), and III(b)](#reference)

The following two-index contractions collect the three-body contributions
to the left equations.
[Gauss and Stanton (1995), Table III(c) and note 49](#reference)

$$
G_{ae}=-\tfrac12 t_{mn}^{ef}\lambda_{af}^{mn},\qquad
G_{mi}=\tfrac12 t_{mn}^{ef}\lambda_{ef}^{in}.
$$

The generator obtains both blocks from
$G_{pq}=-\langle\Phi_0|\Lambda_2[a_p^\dagger a_q,T_2]|\Phi_0\rangle$
with $p,q$ in the same orbital space. The commutator acts on the two
particle labels in the virtual block and the two hole labels in the
occupied block, giving opposite signs. This factorization avoids
constructing a six-index intermediate. Expanding
the intermediate definitions and the external antisymmetrizers yields
the canonical polynomials used in the comparison.

## Four-virtual contractions in the AO basis

The four-virtual integral block can be applied to a doubles tensor through
the AO integrals. This avoids building $v_{abef}$ in the molecular-orbital
basis. Equations (31)–(34) define the integral action. The $1/2$ prefactors
enter when inserting this action into the residual equations.
[Gauss and Stanton (1995), Sec. III, Eqs. (31)–(34), p. 3570](#reference)

Let $C_v$ be the AO coefficient matrix for the virtual spin orbitals, with
$C_{\mu a}$ the coefficient of AO $\mu$ in MO $a$. The AO integrals use the
same creation-first convention as the MO integrals. For a fixed occupied
pair $ij$, write $x^{ef}_{ij}$ as a virtual-pair matrix $x_{ij}$. Then

$$
\begin{aligned}
X_{ij} &= C_v x_{ij} C_v^{\mathsf T},\\
(Y_{ij})_{\mu\nu}
  &= \sum_{\kappa\ell} v^{\mathrm{AO}}_{\mu\nu\kappa\ell}
                         (X_{ij})_{\kappa\ell},\\
Z_{ij}[x] &= C_v^\dagger Y_{ij} C_v^*,\\
Z_{ij}^{ab}[x] &= \sum_{ef}v_{abef}x_{ij}^{ef}.
\end{aligned}
$$

Here $C_v^*$ is the elementwise conjugate. For complex orbitals, the input
transformation uses two unconjugated coefficients and the output
transformation uses two conjugated coefficients. With real coefficients
these are the transformations in Eqs. (32) and (34).
[Gauss and Stanton (1995), Sec. III, p. 3570](#reference)

### Placement in the CCSD residuals

The bare four-virtual contribution of the right doubles ladder is
$\tfrac12 Z_{ij}^{ab}[\tau]$, from the $v_{abef}$ term of
$\tfrac12\sum_{ef}\widetilde W_{abef}\tau_{ij}^{ef}$. The two other terms of
$\widetilde W_{abef}$ can be applied by contracting with $\tau$ over $ef$
first. For the full ladder this gives

$$
\begin{aligned}
\tfrac12\sum_{ef}\widetilde W_{abef}\tau_{ij}^{ef}
 &= \tfrac12 Z_{ij}^{ab}[\tau]
 -\tfrac12 P_-(ab)\sum_m t_m^b
     \left(\sum_{ef}v_{amef}\tau_{ij}^{ef}\right)\\
 &\quad+\tfrac18\sum_{mn}\tau_{mn}^{ab}
     \left(\sum_{ef}v_{mnef}\tau_{ij}^{ef}\right).
\end{aligned}
$$

For the left equations define the pair-transposed action

$$
K_{ab}^{ij}=\sum_{ef}\lambda_{ef}^{ij}v_{efab}.
$$

For a physical Hermitian interaction $v_{efab}=v_{abef}^*$, so
$K_{ab}^{ij}=Z_{ij}^{ab}[\lambda^*]^*$ and the same AO contraction can
serve both residuals. Direct evaluation instead transforms the input with
two conjugated coefficients, applies the pair transpose of the AO kernel,
and projects with two unconjugated coefficients. The left doubles
residual receives $\tfrac12 K_{ab}^{ij}$. The left singles residual receives
$\tfrac12\sum_{mg}t_m^g K_{ag}^{im}$ through the
$\tfrac12\sum_{mef}\lambda_{ef}^{im}W_{efam}$ term. This reuse also accounts
for the four-virtual contribution to $W_{abei}$ when applying it in the
left singles equation. When that intermediate itself is needed, its bare
four-virtual term $\sum_f v_{abef}t_i^f$ can be transformed using the
coefficient vector $\sum_f C_{\mu f}t_i^f$ on its contracted leg.
[Gauss and Stanton (1995), Tables I(b), II(a–b), III(b), and Sec. III, p. 3570](#reference)

The $1/2$ factors above use sums over both orders of each virtual pair.
For an ordered-pair implementation, restrict $ef$ to $e<f$ and absorb
the $1/2$ into that restriction. In the full AO sum, an alternative is to
contract with the unantisymmetrized AO integrals. Since $X_{ij}$ is
antisymmetric, exchanging $\kappa,\ell$ makes the exchange contribution
equal to the direct contribution, so $v^{\mathrm{AO}}X_{ij}
=2g^{\mathrm{AO}}X_{ij}$ with $g^{\mathrm{AO}}_{\mu\nu\kappa\ell}
=\langle\mu\nu|\kappa\ell\rangle$.

### Storage and the four-virtual density

With $B$ occupied pairs per batch, the AO input and output matrices use
$O(BN_{\mathrm{AO}}^2)$ workspace. Stream AO integral tiles to accumulate
the output matrices when $O(N_{\mathrm{AO}}^4)$ integral storage also
needs to be avoided. A dense AO application still takes
$O(BN_{\mathrm{AO}}^4)$ work per batch. This trades MO integral storage
for AO integral work.
The remaining terms of the dressed all-virtual intermediates can be
applied using the mixed and occupied integral blocks.

Section III also contracts the all-virtual density in factored form.
In our convention the full all-virtual block is
$\Gamma_{ab}^{cd}=\tfrac12\sum_{ij}\lambda_{ab}^{ij}\tau_{ij}^{cd}$.
For example, its contribution to the two-body energy is

$$
\tfrac14\sum_{abcd} v_{abcd}\Gamma_{ab}^{cd}
=\tfrac18\sum_{ijab}\lambda_{ab}^{ij}Z_{ij}^{ab}[\tau].
$$

This order uses the ladder action directly. Returning the full all-virtual
density as a dense array requires $O(N_v^4)$ output storage.
[Gauss and Stanton (1995), Table IV and Sec. III, Eqs. (25)–(34), pp. 3567 and 3570](#reference)

## Fixed-orbital reduced density matrices

Use the same normalized biorthogonal bra and ket as for the residuals.
The full one- and two-particle reduced density matrices are

$$
\gamma^q_p
=\langle\widetilde\Psi|a_p^\dagger a_q|\Psi\rangle,\qquad
\Gamma^{rs}_{pq}
=\langle\widetilde\Psi|a_p^\dagger a_q^\dagger a_s a_r|\Psi\rangle.
$$

The lower labels identify the creation operators, and the upper labels
identify the annihilation operators in reverse operator order.
$\Gamma^{rs}_{pq}$ is antisymmetric separately under $p\leftrightarrow q$
and $r\leftrightarrow s$. Thus the 2-RDM has nine independent
occupied–virtual block patterns, using $oo$, $ov$, or $vv$ for each
pair. The derivation evaluates all four blocks of the 1-RDM. With independent
$T$ and $\Lambda$, Hermitian conjugation can change the biorthogonal
expectation. The generator derives both directions of each off-diagonal
orbital-space block.

The reference-normal-ordered expectations are

$$
(\gamma_N)^q_p
=\langle\widetilde\Psi|\{a_p^\dagger a_q\}|\Psi\rangle,\qquad
(\Gamma_N)^{rs}_{pq}
=\langle\widetilde\Psi|\{a_p^\dagger a_q^\dagger a_s a_r\}|\Psi\rangle.
$$

For either normal-ordered operator $O_N$, the generator computes
$\langle\Phi_0|(1+\Lambda)e^{-T}O_N e^T|\Phi_0\rangle$ by Wick
contracting $(1+\Lambda)O_N e^T$. Every cluster vertex must connect to
the density operator itself, by the same cancellation of unlinked
cluster vertices as in the Hamiltonian derivation. The remaining lines
are contracted with the left components $1,\Lambda_1,\Lambda_2$, and
the open orbital labels of $O_N$ specify the requested density block.

Let $d^q_p=n_p\delta_{pq}$ be the reference 1-RDM. The scalar
contractions of the operator give the reference densities and the single
contractions of the two-body operator give terms proportional to
$\gamma_N$. Applying Wick's theorem and using
$\langle\widetilde\Psi|\Psi\rangle=1$ gives

$$
\begin{aligned}
\gamma^q_p &= (\gamma_N)^q_p+d^q_p,\\
\Gamma^{rs}_{pq}
&= (\Gamma_N)^{rs}_{pq}
 +d^r_p(\gamma_N)^s_q-d^s_p(\gamma_N)^r_q
 -d^r_q(\gamma_N)^s_p+d^s_q(\gamma_N)^r_p\\
&\quad+d^r_p d^s_q-d^s_p d^r_q.
\end{aligned}
$$

In particular, at $T=\Lambda=0$ these formulas give the Slater
determinant 1-RDM and 2-RDM. Since both states have the same electron
number $N$, the full densities satisfy

$$
\sum_p\gamma^p_p=N,\qquad
\sum_q\Gamma^{rq}_{pq}=(N-1)\gamma^r_p,\qquad
\sum_{pq}\Gamma^{pq}_{pq}=N(N-1).
$$

The electronic Hamiltonian expectation computed from the full and
normal-ordered densities agrees with the CC Lagrangian at arbitrary
trial amplitudes:

$$
\begin{aligned}
\mathscr L
&=\sum_{pq}h_{pq}\gamma^q_p
  +\tfrac14\sum_{pqrs}v_{pqrs}\Gamma^{rs}_{pq}\\
&=E_{\mathrm{ref}}+\sum_{pq}f_{pq}(\gamma_N)^q_p
  +\tfrac14\sum_{pqrs}v_{pqrs}(\Gamma_N)^{rs}_{pq}\\
&=E_{\mathrm{ref}}+E_c+
  \sum_{ia}\lambda_a^i R_i^a+
  \tfrac14\sum_{ijab}\lambda_{ab}^{ij}R_{ij}^{ab}.
\end{aligned}
$$

Once the right equations hold, this expectation reduces to the
stationary electronic CC energy $E_{\mathrm{ref}}+E_c$.

For comparison with Gauss and Stanton, their amplitude-response
one-electron density $D^{(\mathrm{amp.})}_{pq}$ corresponds to
$(\gamma_N)^q_p$. Their unperturbed two-electron entries
$\Gamma(pq,rs)$ include the Hamiltonian factor $1/4$ and correspond to
$(\Gamma_N)^{rs}_{pq}/4$. Equation (5) of that paper also includes
a separate orbital-response contribution in its property derivative.
The fixed-orbital densities above contain the amplitude expectations
and the reference restoration terms. The generated normal-ordered blocks
agree with the paper after these index and prefactor conversions.
[Gauss and Stanton (1995), Sec. II, Eqs. (5)–(9), and Table IV](#reference)

### Derived 1RDM blocks

Repeated internal indices are summed. Add $\delta_{ij}$ to the occupied–occupied
block to obtain the full 1RDM.

$$
\begin{aligned}
(\gamma_{\mathrm N})_{i}^{j} &= - \lambda_{c}^{j} t_{i}^{c} - \frac{\lambda_{cd}^{jk} t_{ik}^{cd}}{2} \\
(\gamma_{\mathrm N})_{i}^{a} &= - \lambda_{c}^{k} t_{i}^{c} t_{k}^{a} + \lambda_{c}^{k} t_{ik}^{ac} \\
&\quad + \frac{\lambda_{cd}^{kl} t_{i}^{d} t_{kl}^{ac}}{2} - \frac{\lambda_{cd}^{kl} t_{k}^{a} t_{il}^{cd}}{2} \\
&\quad + t_{i}^{a} \\
(\gamma_{\mathrm N})_{a}^{i} &= \lambda_{a}^{i} \\
(\gamma_{\mathrm N})_{a}^{b} &= \lambda_{a}^{k} t_{k}^{b} + \frac{\lambda_{ac}^{kl} t_{kl}^{bc}}{2}
\end{aligned}
$$

### Derived 2RDM blocks

The expressions use the same unnormalized pair antisymmetrizer $P_-$ as
the residuals. Apply the reference restoration formula above to obtain
the full 2RDM.

**Occupied pair on the creation side**

$$
\begin{aligned}
(\Gamma_{\mathrm N})_{ij}^{kl} &= \lambda_{cd}^{kl} t_{i}^{c} t_{j}^{d} + \frac{\lambda_{cd}^{kl} t_{ij}^{cd}}{2} \\
(\Gamma_{\mathrm N})_{ij}^{kc} &= P_-(ij) \lambda_{d}^{k} t_{j}^{d} t_{i}^{c} + \lambda_{d}^{k} t_{ij}^{cd} \\
&\quad + \lambda_{de}^{kl} t_{i}^{d} t_{j}^{e} t_{l}^{c} + P_-(ij) \lambda_{de}^{kl} t_{i}^{e} t_{jl}^{cd} \\
&\quad + \frac{\lambda_{de}^{kl} t_{l}^{c} t_{ij}^{de}}{2} + P_-(ij) \frac{\lambda_{de}^{kl} t_{i}^{c} t_{jl}^{de}}{2} \\
(\Gamma_{\mathrm N})_{ij}^{cd} &= P_-(ij) \lambda_{e}^{k} t_{i}^{e} t_{jk}^{cd} -P_-(cd) P_-(ij) \lambda_{e}^{k} t_{j}^{e} t_{i}^{c} t_{k}^{d} \\
&\quad + P_-(cd) \lambda_{e}^{k} t_{k}^{c} t_{ij}^{de} + P_-(cd) P_-(ij) \lambda_{e}^{k} t_{i}^{c} t_{jk}^{de} \\
&\quad + \lambda_{ef}^{kl} t_{i}^{e} t_{j}^{f} t_{k}^{c} t_{l}^{d} + \frac{\lambda_{ef}^{kl} t_{i}^{e} t_{j}^{f} t_{kl}^{cd}}{2} \\
&\quad + P_-(ij) \lambda_{ef}^{kl} t_{i}^{f} t_{k}^{c} t_{jl}^{de} + P_-(ij) \lambda_{ef}^{kl} t_{i}^{f} t_{l}^{d} t_{jk}^{ce} \\
&\quad + P_-(cd) P_-(ij) \frac{\lambda_{ef}^{kl} t_{j}^{f} t_{i}^{c} t_{kl}^{de}}{2} + \frac{\lambda_{ef}^{kl} t_{k}^{c} t_{l}^{d} t_{ij}^{ef}}{2} \\
&\quad + P_-(cd) P_-(ij) \frac{\lambda_{ef}^{kl} t_{k}^{c} t_{i}^{d} t_{jl}^{ef}}{2} + \frac{\lambda_{ef}^{kl} t_{ij}^{ef} t_{kl}^{cd}}{4} \\
&\quad -P_-(ij) \frac{\lambda_{ef}^{kl} t_{jl}^{ef} t_{ik}^{cd}}{2} + P_-(ij) \lambda_{ef}^{kl} t_{ik}^{ce} t_{jl}^{df} \\
&\quad -P_-(cd) \frac{\lambda_{ef}^{kl} t_{ij}^{ce} t_{kl}^{df}}{2} + P_-(ij) t_{i}^{c} t_{j}^{d} \\
&\quad + t_{ij}^{cd}
\end{aligned}
$$

**Occupied–virtual pair on the creation side**

$$
\begin{aligned}
(\Gamma_{\mathrm N})_{ia}^{kl} &= \lambda_{ac}^{kl} t_{i}^{c} \\
(\Gamma_{\mathrm N})_{ia}^{kc} &= - \lambda_{a}^{k} t_{i}^{c} + \lambda_{ad}^{kl} t_{i}^{d} t_{l}^{c} \\
&\quad - \lambda_{ad}^{kl} t_{il}^{cd} \\
(\Gamma_{\mathrm N})_{ia}^{cd} &= -P_-(cd) \lambda_{a}^{k} t_{k}^{c} t_{i}^{d} + \lambda_{a}^{k} t_{ik}^{cd} \\
&\quad + \lambda_{ae}^{kl} t_{i}^{e} t_{k}^{c} t_{l}^{d} + \frac{\lambda_{ae}^{kl} t_{i}^{e} t_{kl}^{cd}}{2} \\
&\quad -P_-(cd) \lambda_{ae}^{kl} t_{k}^{c} t_{il}^{de} + P_-(cd) \frac{\lambda_{ae}^{kl} t_{i}^{c} t_{kl}^{de}}{2}
\end{aligned}
$$

**Virtual pair on the creation side**

$$
\begin{aligned}
(\Gamma_{\mathrm N})_{ab}^{kl} &= \lambda_{ab}^{kl} \\
(\Gamma_{\mathrm N})_{ab}^{kc} &= \lambda_{ab}^{kl} t_{l}^{c} \\
(\Gamma_{\mathrm N})_{ab}^{cd} &= \lambda_{ab}^{kl} t_{k}^{c} t_{l}^{d} + \frac{\lambda_{ab}^{kl} t_{kl}^{cd}}{2}
\end{aligned}
$$

The [RDM generator](spin_orbital_ccsd_rdms.py) prints the complete 1RDM and
2RDM blocks as LaTeX. From the repository root, run

```bash
python symbolic_derivations/SymPy/spin_orbital_ccsd_rdms.py --check-reference
python symbolic_derivations/SymPy/spin_orbital_ccsd_rdms.py --normal-ordered
```

`--expanded` displays every term without using external-index antisymmetrizers.

## Numerical kernels

The spin-orbital CCSD kernels are under
`manybody_lib.coupled_cluster.spin_orbital.ccsd`. With `nocc` occupied
and `nvir` virtual orbitals, the NumPy array layouts are

| Array | Axis order |
| --- | --- |
| `f` | `[p, q]`, occupied orbitals first |
| `v` | `[p, q, r, s]`, antisymmetrized physicists' integrals with creation indices first |
| `t1`, `l1` | `[a, i]` |
| `t2`, `l2` | `[a, b, i, j]`, antisymmetric within both pairs |
| `gamma`, `Gamma` | `[p, q]` and `[p, q, r, s]`, creation indices first |

```python
from manybody_lib.coupled_cluster.spin_orbital import ccsd

energy = ccsd.compute_correlation_energy(f, v, t1, t2)
r1, r2 = ccsd.compute_rhs_t(f, v, t1, t2)
s1, s2 = ccsd.compute_rhs_l(f, v, t1, t2, l1, l2)
gamma = ccsd.compute_one_rdm(t1, t2, l1, l2)
Gamma = ccsd.compute_two_rdm(t1, t2, l1, l2)
```

`f` is the reference Fock matrix. The correlation energy is $E_c$, and the
left residuals are the Lagrangian derivatives defined above. The density
functions return the full fixed-orbital tensors by default. Pass
`normal_ordered=True` to obtain the reference-normal-ordered expectations.
The kernels use independent left amplitudes and support complex arrays.

To apply the AO schedule, supply the eight MO blocks with at least one
occupied index. The block keys are `oooo`, `ooov`, `oovv`, `ovoo`,
`ovov`, `ovvv`, `vvoo`, and `vvov`. Swaps within mixed pairs use the
fermionic sign. The orientation of each pair in the two-electron operator
determines the block key.

```python
four_virtual = ccsd.ao_four_virtual(C_virtual, ao_integrals, batch_size=8)
r1, r2 = ccsd.compute_rhs_t(f, mo_blocks, t1, t2, four_virtual=four_virtual)
s1, s2 = ccsd.compute_rhs_l(
    f, mo_blocks, t1, t2, l1, l2, four_virtual=four_virtual
)
```

`C_virtual` has shape `(nao, nvir)` in a spin-orbital AO basis. The
`ao_integrals` argument can be a dense antisymmetrized AO tensor or a
callable accepting `(pairs, *, transpose)`. Each batch has shape
`(batch, nao, nao)`. A callable can stream AO integral tiles and return
the product in that same shape. The right equation uses the ordinary
pair action, and the left equation uses the algebraic pair transpose.
The AO adapter batches only $i<j$ and restores the occupied-pair sign.

### CCS and CCD kernels

CCS retains singles and sets $T_2=\Lambda_2=0$. CCD retains doubles and
sets $T_1=\Lambda_1=0$. Each kernel evaluates the residual in its retained
space and takes only the amplitudes for that space. Array layouts and
integral conventions are the same as for CCSD.

```python
from manybody_lib.coupled_cluster.spin_orbital import ccd, ccs

energy_ccs = ccs.compute_correlation_energy(f, v, t1)
energy_ccd = ccd.compute_correlation_energy(f, v, t2)
r1 = ccs.compute_rhs_t(f, v, t1)
s1 = ccs.compute_rhs_l(f, v, t1, l1)
r2 = ccd.compute_rhs_t(f, v, t2)
s2 = ccd.compute_rhs_l(f, v, t2, l2)
```

The CCS correlation energy retains the linear and quadratic singles terms
of $E_c$. The CCD correlation energy retains its linear doubles term.
Both energy functions accept dense `v` or a mapping containing `oovv`.

Both CCS equations can use just the `ooov`, `oovv`, `ovov`, and `ovvv`
integral blocks. The CCD equations use `oooo`, `oovv`, and `ovov`, with
`vvoo` additionally required by the right residual. Supply `vvvv` for a
dense CCD ladder, or pass the same `four_virtual` callable as for CCSD.
The CCD right action takes $T_2$ directly because $\tau=T_2$.

The density kernels use the same retained amplitudes.

```python
gamma_ccs = ccs.compute_one_rdm(t1, l1)
Gamma_ccs = ccs.compute_two_rdm(t1, l1)
gamma_ccd = ccd.compute_one_rdm(t2, l2)
Gamma_ccd = ccd.compute_two_rdm(t2, l2)
```

The default is the full fixed-orbital density, including the reference
terms. Pass `normal_ordered=True` to obtain the corresponding
reference-normal-ordered expectation. The CCS 2RDM uses the
antisymmetrized products of the $\Lambda_1=0$ transition 1RDM and its
linear $\Lambda_1$ correction. In CCD, excitation parity leaves five
independent normal-ordered 2RDM blocks.

## Configuration weights

For each normalized determinant $|\Phi_\mu\rangle$ in the fixed spin-orbital
basis, set $P_\mu=|\Phi_\mu\rangle\langle\Phi_\mu|$ and define
$c_\mu=\langle\Phi_\mu|\Psi\rangle$ and
$\widetilde c_\mu=\langle\widetilde\Psi|\Phi_\mu\rangle$.
The bivariational expectation of a Hermitian projector is

$$
w_\mu=\operatorname{Re}\langle\widetilde\Psi|P_\mu|\Psi\rangle
     =\operatorname{Re}(\widetilde c_\mu c_\mu),\qquad
W_r=\sum_{\mu:\operatorname{rank}(\mu)=r}w_\mu .
$$

The real-amplitude expression in the paper is recovered when the product
is real. For complex amplitudes, use the bra coefficient as supplied and
take the real part after multiplying. The weights depend on the orbital
basis, and individual weights can be negative or exceed one.
[Kristiansen et al. (2025), Sec. 2 and Appendix A](#reference)

### Weights summed by excitation rank

Let $N_v=\sum_a a_a^\dagger a_a$ count electrons in the virtual space.
A rank-$r$ determinant has eigenvalue $r$ under $N_v$. Since
$[N_v,T_r]=rT_r$, $N_v|\Phi_0\rangle=0$, and the excitation operators
commute, the generating polynomial is

$$
\begin{aligned}
G(z)&=\langle\widetilde\Psi|z^{N_v}|\Psi\rangle\\
    &=\left\langle\Phi_0\left|(1+\Lambda)
      \exp\left(\sum_{r=1}^{3}(z^r-1)T_r\right)\right|\Phi_0\right\rangle,
\qquad W_r=\operatorname{Re}([z^r]G(z)).
\end{aligned}
$$

Write $\langle X\rangle_0=\langle\Phi_0|X|\Phi_0\rangle$ and define

$$
\begin{aligned}
A &= \langle\Lambda_1T_1\rangle_0,
& B &= \langle\Lambda_2T_2\rangle_0,
& C &= \tfrac12\langle\Lambda_2T_1^2\rangle_0,\\
D &= \langle\Lambda_3T_3\rangle_0,
& E &= \langle\Lambda_3T_1T_2\rangle_0,
& F &= \tfrac16\langle\Lambda_3T_1^3\rangle_0 .
\end{aligned}
$$

At CCSDT, $G(z)$ is
$1+A(z-1)+B(z^2-1)+C(z-1)^2+D(z^3-1)+E(z-1)(z^2-1)+F(z-1)^3$.
Its coefficients yield

$$
\begin{aligned}
W_0&=\operatorname{Re}(1-A-B+C-D+E-F),\\
W_1&=\operatorname{Re}(A-2C-E+3F),\\
W_2&=\operatorname{Re}(B+C-E-3F),\\
W_3&=\operatorname{Re}(D+E+F).
\end{aligned}
$$

In spin-orbital indices the contractions are

$$
\begin{aligned}
A &= \lambda_a^i t_i^a,&
B &= \tfrac14\lambda_{ab}^{ij}t_{ij}^{ab},&
C &= \tfrac12\lambda_{ab}^{ij}t_i^a t_j^b,\\
D &= \tfrac1{36}\lambda_{abc}^{ijk}t_{ijk}^{abc},&
E &= \tfrac14 K_{ij}^{ab}t_{ij}^{ab},&
F &= \tfrac16 K_{ij}^{ab}t_i^a t_j^b,\\
K_{ij}^{ab}&=\lambda_{abc}^{ijk}t_k^c .
\end{aligned}
$$

All repeated indices are summed. The rank-four contraction $K$ is shared
by $E$ and $F$. Lower truncations set the omitted amplitudes to zero.
The sum of the weights is
$G(1)=\langle\widetilde\Psi|\Psi\rangle=1$, and weights beyond the highest
rank of $\Lambda$ vanish.

### Individual determinant weights

Use the ordered-excitation convention above. Write
$\mathcal D_r=\det[t_{i_q}^{a_p}]_{p,q=1}^r$ for the associated singles
minor, and let $P_v=1-\pi_{ab}-\pi_{ac}$ and $P_o=1-\pi_{ij}-\pi_{ik}$,
where $\pi$ exchanges the indicated labels throughout the term.
For a rank-$r$ ket overlap, retain total excitation rank $r$ in $e^T$.
For a bra overlap paired with $\Lambda_n$, retain rank $n-r$ in $e^{-T}$.
The $T_1^r/r!$ terms in the ket give the corresponding singles minors
by the antisymmetry of the excitation labels.
The ket and bra coefficients through triples are

$$
\begin{aligned}
c_0 &= 1, & \widetilde c_0 &= 1-A-B+C-D+E-F,\\
c_i^a &= t_i^a,
 & \widetilde c_a^i &= \lambda_a^i-\lambda_{ab}^{ij}t_j^b
     -\tfrac14\lambda_{abc}^{ijk}t_{jk}^{bc}
     +\tfrac12\lambda_{abc}^{ijk}t_j^b t_k^c,\\
c_{ij}^{ab} &= t_{ij}^{ab}+\mathcal D_2,
 & \widetilde c_{ab}^{ij} &= \lambda_{ab}^{ij}-\lambda_{abc}^{ijk}t_k^c,\\
c_{ijk}^{abc} &= t_{ijk}^{abc}+P_vP_o(t_i^a t_{jk}^{bc})+\mathcal D_3,
 & \widetilde c_{abc}^{ijk} &= \lambda_{abc}^{ijk}.
\end{aligned}
$$

Each distinct determinant occurs once when both occupied and virtual
index tuples are strictly increasing. The dense per-determinant arrays
repeat each weight $(r!)^2$ times for rank $r$, so divide an unrestricted
array sum by $(r!)^2$ to recover $W_r$.

### Numerical interface

```python
from manybody_lib.coupled_cluster.spin_orbital import ccs, ccd, ccsd, ccsdt

W0, W1 = ccs.compute_configuration_weights(t1, l1)
W0, W1, W2 = ccd.compute_configuration_weights(t2, l2)
W0, W1, W2 = ccsd.compute_configuration_weights(t1, t2, l1, l2)
W0, W1, W2, W3 = ccsdt.compute_configuration_weights(t1, t2, t3, l1, l2, l3)
w0, w1, w2, w3 = ccsdt.compute_configuration_weights(
    t1, t2, t3, l1, l2, l3, per_determinant=True
)
```

The default returns excitation-rank totals, with $W_1=0$ for CCD.
Set `per_determinant=True` to obtain the same tuple with a scalar reference
weight and virtual-first weight arrays for the positive ranks.
The symbolic script obtains the overlaps by Wick pairing and extracts
the coefficients of $G(z)$. Run it from the repository root with SymPy
available. The `--method` option also accepts `ccs`, `ccd`, or `ccsd`.

```bash
python symbolic_derivations/SymPy/spin_orbital_cc_configuration_weights.py --method ccsdt
```

The output uses `align`. Enable `\allowdisplaybreaks` when typesetting
the full CCSDT output.

## Reproducing the symbolic comparison

Run from the repository root in an environment with SymPy available.

```bash
python symbolic_derivations/SymPy/spin_orbital_ccsd_residuals.py
python symbolic_derivations/SymPy/spin_orbital_ccsd_residuals.py --check-reference
python symbolic_derivations/SymPy/spin_orbital_ccsd_residuals.py --intermediates
```

The default output is the correlation energy and four residuals in
LaTeX. `--expanded` displays both doubles residuals without external
antisymmetrizers. `--check-reference` compares the exact canonical terms
with the separately transcribed unperturbed residuals and all Table III
definitions. The `--intermediates` option also emits the Table III
intermediates. The untilded $F,W$ blocks follow from the open-line
derivation, and the tilded blocks follow from regrouping. The generator projects $\tau$ directly
from $T_2+\tfrac12 T_1^2$ and forms $\widetilde\tau$ by averaging
$\tau$ with the bare doubles amplitudes.

Copy the output into a LaTeX document with `amsmath`. Enable
`\allowdisplaybreaks` for page breaks in the full set of equations.

## Reference

J. Gauss and J. F. Stanton, *Coupled-cluster calculations of nuclear magnetic
resonance chemical shifts*, J. Chem. Phys. **103**, 3561–3577 (1995),
Sec. II and Tables I–IV, pp. 3562–3567, and Sec. III, p. 3570. [DOI](https://doi.org/10.1063/1.470240)

H. E. Kristiansen, H. Kvernmoen, S. Kvaal, and T. B. Pedersen,
*Configuration Weights in Coupled-Cluster Theory*, J. Phys. Chem. A
**129**, 2638–2654 (2025), Sec. 2 and Appendix A.
[DOI](https://doi.org/10.1021/acs.jpca.4c07443)
