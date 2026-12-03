# Spin-orbital CCSDT residuals

The equations below give the triples corrections to the spin-orbital
CCSD singles and doubles residuals and the full CCSDT triples residuals.
The [spin-orbital CCSD document](spin_orbital_ccsd.md) gives the lower-rank
terms, the orbital conventions, and the definition of the normal-ordered
Hamiltonian. The Fock matrix $f_{pq}$ and antisymmetrized physicists'
integrals $v_{pqrs}=\langle pq\Vert rs\rangle$ can be complex. The
equations allow a nondiagonal Fock matrix.
Occupied indices are $i,j,k,l,\ldots$ and virtual indices are
$a,b,c,d,\ldots$. Repeated internal indices are summed over their orbital
spaces.

The full and reference-normal-ordered [CCSDT density matrices](spin_orbital_ccsdt_rdms.md)
use the same parametrization.
The [configuration weights derivation](spin_orbital_ccsd.md#configuration-weights)
gives the determinant overlaps and excitation-rank weights through CCSDT.
The [CCDT specialization](spin_orbital_ccdt.md) uses these equations for
the doubles and triples model with the singles amplitudes set to zero.

## States and projections

For excitation rank $n=1,2,3$, let
$X^{a_1\ldots a_n}_{i_1\ldots i_n} =
a^\dagger_{a_1}\cdots a^\dagger_{a_n}a_{i_n}\cdots a_{i_1}$.
Define the right and left states and cluster operators by

$$
\begin{aligned}
|\Psi_R\rangle &= e^T|\Phi_0\rangle,\qquad
\langle\Psi_L|=\langle\Phi_0|(1+\Lambda)e^{-T},\\
T &= T_1+T_2+T_3,\qquad \Lambda=\Lambda_1+\Lambda_2+\Lambda_3,\\
T_n &= \frac{1}{(n!)^2}\sum_{\mathbf a,\mathbf i}
t_{\mathbf i}^{\mathbf a} X_{\mathbf i}^{\mathbf a},\qquad
\Lambda_n = \frac{1}{(n!)^2}\sum_{\mathbf a,\mathbf i}
\lambda_{\mathbf a}^{\mathbf i}(X_{\mathbf i}^{\mathbf a})^\dagger .
\end{aligned}
$$

The sums run over ordered index tuples. The amplitudes are separately
antisymmetric in their occupied and virtual indices, and $\lambda$ is
independent of $t$. In particular, the operator prefactor is $1/36$ for
both $T_3$ and $\Lambda_3$. The equations use the undressed Hamiltonian
and retain $T_1$ explicitly.

With $H_N=H-E_{\mathrm{ref}}$, $\bar H_N=e^{-T}H_Ne^T$, and
$|\Phi_\mu\rangle=X_\mu|\Phi_0\rangle$, the residuals are

$$
R_\mu=\langle\Phi_\mu|\bar H_N|\Phi_0\rangle,\qquad
L_\mu=\langle\Phi_0|(1+\Lambda)[\bar H_N,X_\mu]|\Phi_0\rangle .
$$

The left residual is the derivative of the CC Lagrangian with respect
to an independent antisymmetric right amplitude. This definition also
applies at trial amplitudes before the right equations are satisfied.

## Incremental derivation

For $n=1,2$, assemble the full equations as

$$
R_n^{\mathrm{CCSDT}}=R_n^{\mathrm{CCSD}}+\Delta R_n,\qquad
L_n^{\mathrm{CCSDT}}=L_n^{\mathrm{CCSD}}+\Delta L_n.
$$

The correlation energy keeps its CCSD expression. The right derivation
evaluates the connected Wick projections of
$H_N T_1^{m_1} T_2^{m_2} T_3^{m_3}$ with weight
$1/(m_1!\,m_2!\,m_3!)$. Each cluster vertex has a direct contraction
with $H_N$. For a $k$-body block of $H_N$ with $d$ quasiparticle
annihilators, projection at rank $r$ requires

$$
m_1+2m_2+3m_3=r+d-k,\qquad m_1+m_2+m_3\le d.
$$

Since $k\le2$ and $r\le3$, each term has at most one $T_3$. The
singles and doubles corrections retain only terms with $m_3=1$.
The $T_3=0$ part of $R_3$ survives in general, so both parts of the
triples equation are included.

Let $\lambda_n\cdot R_n$ denote contraction over all ordered labels.
Subtracting the CCSD Lagrangian gives

$$
\Delta\mathscr L
  =\lambda_1\cdot\Delta R_1
    +\tfrac14\lambda_2\cdot\Delta R_2
    +\tfrac1{36}\lambda_3\cdot R_3 .
$$

The generator differentiates each term of this polynomial in independent
antisymmetric coordinates. It differentiates each occurrence of a
cluster tensor and applies the signed permutations of the external labels.
The derivatives give $\Delta L_1$, $\Delta L_2$, and the full $L_3$.
Because the right equations are linear in $T_3$, $L_3$ is independent of
$T_3$. Because $\Delta R_1$ and $\Delta R_2$ are independent of $T_2$,
$\Delta L_2$ comes entirely from the $\Lambda_3$ term.

## Permutation operators

Write $\pi_{pq}$ for an exchange of free labels. The two-label operator
is $\widehat P(pq)=1-\pi_{pq}$. For a singleton and pair,
$\widehat P(a/bc)=1-\pi_{ab}-\pi_{ac}$. For three labels with no slash,
$\widehat P(abc)$ sums all six permutations with their signs. The same
definitions apply to occupied labels. A vertical bar combines the
independent actions, so
$\widehat P(ijk\mid a/bc)=\widehat P(ijk)\widehat P(a/bc)$.
The operators are unnormalized and act on the entire following tensor
product. The singleton–pair form accounts for the other placements of
the singleton when the displayed term already includes antisymmetry in
the pair.

The generator introduces an operator only when its expanded terms
recover the original contraction with the same signs and coefficients.
It verifies this by canonicalizing both forms under dummy-index
renaming and intrinsic tensor antisymmetry. The notation and operator
implementation are shared with the
[spin-orbital CISDT derivation](spin_orbital_cisdt_sigma_rdm.py).

## Derived equations

For triples,
$R_{ijk}^{abc}=\left.R_{ijk}^{abc}\right|_{T_3=0}+\Delta R_{ijk}^{abc}$.
A bracket $[\Lambda_n]$ selects the part linear in $\Lambda_n$, and
$[T_n]$ selects terms containing $T_n$. A vertical evaluation bar gives
the terms that remain when the indicated amplitudes are zero. Sum the
displayed parts to obtain $\Delta L_1$, $\Delta L_2$, and $L_3$. The
$\Lambda_1$ contribution to $\Delta L_1$ vanishes because
$\Delta R_1$ is independent of $T_1$.

### Right singles and doubles corrections

$$
\begin{aligned}
\Delta R_i^a &= \tfrac{1}{4}\,t_{ikl}^{acd} v_{klcd}
\end{aligned}
$$

$$
\begin{aligned}
\Delta R_{ij}^{ab} &= f_{kc} t_{ijk}^{abc} \\
&\quad + t_{l}^{d} t_{ijk}^{abc} v_{klcd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\right) t_{i}^{d} t_{jkl}^{abc} v_{klcd} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) t_{k}^{a} t_{ijl}^{bcd} v_{klcd} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) t_{ijk}^{acd} v_{bkcd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\right) t_{ikl}^{abc} v_{kljc}
\end{aligned}
$$

### Right triples residual

$$
\begin{aligned}
\left.R_{ijk}^{abc}\right|_{T_3=0} &= \widehat{P}\left(k/ij\mid a/bc\right) f_{ld} t_{ij}^{ad} t_{kl}^{bc} \\
&\quad - \widehat{P}\left(k/ij\mid a/bc\right) t_{i}^{d} t_{j}^{e} t_{l}^{a} t_{km}^{bc} v_{lmde} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) t_{i}^{d} t_{j}^{e} t_{kl}^{ab} v_{clde} \\
&\quad - \widehat{P}\left(ijk\mid a/bc\right) t_{i}^{d} t_{l}^{a} t_{jm}^{bc} v_{lmkd} \\
&\quad + \widehat{P}\left(ijk\mid c/ab\right) t_{i}^{d} t_{jl}^{ab} v_{clkd} \\
&\quad + \widehat{P}\left(k/ij\mid a/bc\right) t_{m}^{e} t_{ij}^{ad} t_{kl}^{bc} v_{lmde} \\
&\quad + \widehat{P}\left(i/jk\mid c/ab\right) t_{i}^{e} t_{l}^{a} t_{m}^{b} t_{jk}^{cd} v_{lmde} \\
&\quad - \widehat{P}\left(i/jk\mid abc\right) t_{i}^{e} t_{l}^{a} t_{jk}^{bd} v_{clde} \\
&\quad - \widehat{P}\left(ijk\mid a/bc\right) t_{i}^{e} t_{jl}^{ad} t_{km}^{bc} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(i/jk\mid a/bc\right) t_{i}^{e} t_{jk}^{ad} t_{lm}^{bc} v_{lmde} \\
&\quad + \widehat{P}\left(i/jk\mid a/bc\right) t_{i}^{e} t_{jk}^{ad} v_{bcde} \\
&\quad - \widehat{P}\left(k/ij\mid c/ab\right) t_{l}^{a} t_{m}^{b} t_{ij}^{cd} v_{lmkd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(k/ij\mid a/bc\right) t_{l}^{a} t_{ij}^{de} t_{km}^{bc} v_{lmde} \\
&\quad + \widehat{P}\left(i/jk\mid abc\right) t_{l}^{a} t_{im}^{bd} t_{jk}^{ce} v_{lmde} \\
&\quad + \widehat{P}\left(k/ij\mid abc\right) t_{l}^{a} t_{ij}^{bd} v_{clkd} \\
&\quad - \widehat{P}\left(i/jk\mid a/bc\right) t_{l}^{a} t_{im}^{bc} v_{lmjk} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(k/ij\mid c/ab\right) t_{ij}^{de} t_{kl}^{ab} v_{clde} \\
&\quad - \widehat{P}\left(i/jk\mid abc\right) t_{il}^{ad} t_{jk}^{be} v_{clde} \\
&\quad + \widehat{P}\left(ijk\mid a/bc\right) t_{il}^{ad} t_{jm}^{bc} v_{lmkd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(k/ij\mid a/bc\right) t_{ij}^{ad} t_{lm}^{bc} v_{lmkd} \\
&\quad - \widehat{P}\left(k/ij\mid a/bc\right) t_{ij}^{ad} v_{bckd} \\
&\quad + \widehat{P}\left(i/jk\mid c/ab\right) t_{il}^{ab} v_{cljk}
\end{aligned}
$$

$$
\begin{aligned}
\Delta R_{ijk}^{abc} &= - \widehat{P}\left(i/jk\right) f_{ld} t_{i}^{d} t_{jkl}^{abc} \\
&\quad - \widehat{P}\left(a/bc\right) f_{ld} t_{l}^{a} t_{ijk}^{bcd} \\
&\quad - \widehat{P}\left(i/jk\right) f_{li} t_{jkl}^{abc} \\
&\quad + \widehat{P}\left(a/bc\right) f_{ad} t_{ijk}^{bcd} \\
&\quad - \widehat{P}\left(k/ij\right) t_{m}^{d} t_{ijl}^{abc} v_{lmkd} \\
&\quad - \widehat{P}\left(i/jk\right) t_{i}^{d} t_{m}^{e} t_{jkl}^{abc} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(k/ij\right) t_{i}^{d} t_{j}^{e} t_{klm}^{abc} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ijk\right) t_{i}^{d} t_{jlm}^{abc} v_{lmkd} \\
&\quad + \widehat{P}\left(c/ab\right) t_{l}^{e} t_{ijk}^{abd} v_{clde} \\
&\quad - \widehat{P}\left(a/bc\right) t_{m}^{e} t_{l}^{a} t_{ijk}^{bcd} v_{lmde} \\
&\quad + \widehat{P}\left(i/jk\mid a/bc\right) t_{i}^{e} t_{l}^{a} t_{jkm}^{bcd} v_{lmde} \\
&\quad - \widehat{P}\left(i/jk\mid c/ab\right) t_{i}^{e} t_{jkl}^{abd} v_{clde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(c/ab\right) t_{l}^{a} t_{m}^{b} t_{ijk}^{cde} v_{lmde} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(abc\right) t_{l}^{a} t_{ijk}^{bde} v_{clde} \\
&\quad - \widehat{P}\left(k/ij\mid a/bc\right) t_{l}^{a} t_{ijm}^{bcd} v_{lmkd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(i/jk\right) t_{im}^{de} t_{jkl}^{abc} v_{lmde} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(k/ij\right) t_{ij}^{de} t_{klm}^{abc} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(a/bc\right) t_{lm}^{ad} t_{ijk}^{bce} v_{lmde} \\
&\quad + \widehat{P}\left(i/jk\mid a/bc\right) t_{il}^{ad} t_{jkm}^{bce} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(k/ij\mid a/bc\right) t_{ij}^{ad} t_{klm}^{bce} v_{lmde} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(c/ab\right) t_{lm}^{ab} t_{ijk}^{cde} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(i/jk\mid c/ab\right) t_{il}^{ab} t_{jkm}^{cde} v_{lmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(a/bc\right) t_{ijk}^{ade} v_{bcde} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) t_{ijl}^{abd} v_{clkd} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(i/jk\right) t_{ilm}^{abc} v_{lmjk}
\end{aligned}
$$

### Left singles correction

$$
\begin{aligned}
\Delta L_a^i[\Lambda_2] &= \tfrac{1}{4}\,\lambda_{cd}^{kl} t_{klm}^{cde} v_{imae} \\
&\quad + \tfrac{1}{4}\,\lambda_{ac}^{kl} t_{klm}^{cde} v_{imde} \\
&\quad + \tfrac{1}{4}\,\lambda_{cd}^{ik} t_{klm}^{cde} v_{lmae}
\end{aligned}
$$

$$
\begin{aligned}
\left.\Delta L_a^i[\Lambda_3]\right|_{T_3=0} &= \tfrac{1}{4}\,\lambda_{cde}^{klm} t_{kn}^{cd} t_{lm}^{ef} v_{inaf} \\
&\quad + \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{n}^{c} t_{m}^{f} t_{kl}^{de} v_{inef} \\
&\quad + \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{n}^{c} t_{kl}^{de} v_{inem} \\
&\quad - \tfrac{1}{4}\,\lambda_{acd}^{klm} t_{l}^{e} t_{m}^{f} t_{kn}^{cd} v_{inef} \\
&\quad - \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{l}^{e} t_{kn}^{cd} v_{inem} \\
&\quad + \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{m}^{f} t_{kl}^{ce} v_{idef} \\
&\quad - \tfrac{1}{8}\,\lambda_{acd}^{klm} t_{kn}^{cd} t_{lm}^{ef} v_{inef} \\
&\quad - \tfrac{1}{4}\,\lambda_{acd}^{klm} t_{kn}^{cd} v_{inlm} \\
&\quad + \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{kl}^{ce} t_{mn}^{df} v_{inef} \\
&\quad + \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{kl}^{ce} v_{idem} \\
&\quad - \tfrac{1}{4}\,\lambda_{cde}^{ikl} t_{m}^{c} t_{n}^{d} t_{kl}^{ef} v_{mnaf} \\
&\quad + \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{m}^{c} t_{l}^{f} t_{kn}^{de} v_{mnaf} \\
&\quad + \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{m}^{c} t_{kn}^{de} v_{mnal} \\
&\quad + \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{m}^{c} t_{kl}^{df} v_{emaf} \\
&\quad - \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{l}^{f} t_{km}^{cd} v_{emaf} \\
&\quad + \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{km}^{cd} t_{ln}^{ef} v_{mnaf} \\
&\quad - \tfrac{1}{2}\,\lambda_{cde}^{ikl} t_{km}^{cd} v_{emal} \\
&\quad - \tfrac{1}{8}\,\lambda_{cde}^{ikl} t_{mn}^{cd} t_{kl}^{ef} v_{mnaf} \\
&\quad - \tfrac{1}{4}\,\lambda_{cde}^{ikl} t_{kl}^{cf} v_{deaf}
\end{aligned}
$$

$$
\begin{aligned}
\Delta L_a^i[\Lambda_3,T_3] &= - \tfrac{1}{12}\,f_{ka} \lambda_{cde}^{ilm} t_{klm}^{cde} \\
&\quad - \tfrac{1}{12}\,f_{ic} \lambda_{ade}^{klm} t_{klm}^{cde} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{n}^{c} t_{klm}^{def} v_{inaf} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{m}^{f} t_{kln}^{cde} v_{inaf} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{kln}^{cde} v_{inam} \\
&\quad + \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{klm}^{cdf} v_{ieaf} \\
&\quad + \tfrac{1}{12}\,\lambda_{acd}^{klm} t_{n}^{c} t_{klm}^{def} v_{inef} \\
&\quad + \tfrac{1}{4}\,\lambda_{acd}^{klm} t_{m}^{f} t_{kln}^{cde} v_{inef} \\
&\quad - \tfrac{1}{12}\,\lambda_{acd}^{klm} t_{n}^{f} t_{klm}^{cde} v_{inef} \\
&\quad + \tfrac{1}{4}\,\lambda_{acd}^{klm} t_{kln}^{cde} v_{inem} \\
&\quad + \tfrac{1}{12}\,\lambda_{acd}^{klm} t_{klm}^{cef} v_{idef} \\
&\quad - \tfrac{1}{4}\,\lambda_{cde}^{ikl} t_{m}^{c} t_{kln}^{def} v_{mnaf} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{ikl} t_{l}^{f} t_{kmn}^{cde} v_{mnaf} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{ikl} t_{n}^{f} t_{klm}^{cde} v_{mnaf} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{ikl} t_{kmn}^{cde} v_{mnal} \\
&\quad + \tfrac{1}{4}\,\lambda_{cde}^{ikl} t_{klm}^{cdf} v_{emaf}
\end{aligned}
$$

### Left doubles correction

$$
\begin{aligned}
\left.\Delta L_{ab}^{ij}\right|_{T_2=T_3=0} &= \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{m}^{c} t_{k}^{d} t_{l}^{e} v_{jmde} \\
&\quad + \widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{m}^{c} t_{k}^{d} v_{jmdl} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{m}^{c} v_{jmkl} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{k}^{d} t_{l}^{e} v_{jcde} \\
&\quad - \widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{k}^{d} v_{jcdl} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} v_{jckl} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{l}^{c} t_{m}^{d} t_{k}^{e} v_{lmbe} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{l}^{c} t_{m}^{d} v_{lmbk} \\
&\quad + \widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{l}^{c} t_{k}^{e} v_{dlbe} \\
&\quad + \widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{l}^{c} v_{dlbk} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{k}^{e} v_{cdbe} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} v_{cdbk}
\end{aligned}
$$

$$
\begin{aligned}
\Delta L_{ab}^{ij}[T_2] &= \tfrac{1}{2}\,\widehat{P}\left(ab\right) f_{ka} \lambda_{bcd}^{ijl} t_{kl}^{cd} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) f_{ic} \lambda_{abd}^{jkl} t_{kl}^{cd} \\
&\quad + \tfrac{1}{2}\,\lambda_{abc}^{klm} t_{m}^{e} t_{kl}^{cd} v_{ijde} \\
&\quad + \tfrac{1}{2}\,\lambda_{abc}^{klm} t_{kl}^{cd} v_{ijdm} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\mid ab\right) \lambda_{acd}^{ikl} t_{m}^{c} t_{kl}^{de} v_{jmbe} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\mid ab\right) \lambda_{acd}^{ikl} t_{l}^{e} t_{km}^{cd} v_{jmbe} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\mid ab\right) \lambda_{acd}^{ikl} t_{km}^{cd} v_{jmbl} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\mid ab\right) \lambda_{acd}^{ikl} t_{kl}^{ce} v_{jdbe} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{m}^{c} t_{kl}^{de} v_{jmde} \\
&\quad - \widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{l}^{e} t_{km}^{cd} v_{jmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{m}^{e} t_{kl}^{cd} v_{jmde} \\
&\quad - \widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{km}^{cd} v_{jmdl} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{kl}^{de} v_{jcde} \\
&\quad - \tfrac{1}{2}\,\lambda_{cde}^{ijk} t_{l}^{c} t_{km}^{de} v_{lmab} \\
&\quad + \tfrac{1}{2}\,\lambda_{cde}^{ijk} t_{kl}^{cd} v_{elab} \\
&\quad - \widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{l}^{c} t_{km}^{de} v_{lmbe} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{k}^{e} t_{lm}^{cd} v_{lmbe} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{m}^{e} t_{kl}^{cd} v_{lmbe} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{lm}^{cd} v_{lmbk} \\
&\quad - \widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{kl}^{ce} v_{dlbe}
\end{aligned}
$$

$$
\begin{aligned}
\Delta L_{ab}^{ij}[T_3] &= \tfrac{1}{12}\,\widehat{P}\left(ab\right) \lambda_{acd}^{klm} t_{klm}^{cde} v_{ijbe} \\
&\quad + \tfrac{1}{12}\,\lambda_{abc}^{klm} t_{klm}^{cde} v_{ijde} \\
&\quad + \tfrac{1}{12}\,\widehat{P}\left(ij\right) \lambda_{cde}^{ikl} t_{klm}^{cde} v_{jmab} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\mid ab\right) \lambda_{acd}^{ikl} t_{klm}^{cde} v_{jmbe} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{abc}^{ikl} t_{klm}^{cde} v_{jmde} \\
&\quad + \tfrac{1}{12}\,\lambda_{cde}^{ijk} t_{klm}^{cde} v_{lmab} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ab\right) \lambda_{acd}^{ijk} t_{klm}^{cde} v_{lmbe}
\end{aligned}
$$

### Left triples residual

$$
\begin{aligned}
L_{abc}^{ijk}[\Lambda_1] &= \widehat{P}\left(i/jk\mid a/bc\right) \lambda_{a}^{i} v_{jkbc}
\end{aligned}
$$

$$
\begin{aligned}
L_{abc}^{ijk}[\Lambda_2] &= \widehat{P}\left(i/jk\mid a/bc\right) f_{ia} \lambda_{bc}^{jk} \\
&\quad + \widehat{P}\left(i/jk\mid c/ab\right) \lambda_{ab}^{il} t_{l}^{d} v_{jkcd} \\
&\quad + \widehat{P}\left(i/jk\mid c/ab\right) \lambda_{ab}^{il} v_{jkcl} \\
&\quad + \widehat{P}\left(k/ij\mid a/bc\right) \lambda_{ad}^{ij} t_{l}^{d} v_{klbc} \\
&\quad - \widehat{P}\left(k/ij\mid a/bc\right) \lambda_{ad}^{ij} v_{kdbc} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{ab}^{ij} t_{l}^{d} v_{klcd}
\end{aligned}
$$

$$
\begin{aligned}
L_{abc}^{ijk}[\Lambda_3] &= \widehat{P}\left(a/bc\right) f_{da} \lambda_{bcd}^{ijk} \\
&\quad - \widehat{P}\left(a/bc\right) f_{la} \lambda_{bcd}^{ijk} t_{l}^{d} \\
&\quad - \widehat{P}\left(i/jk\right) f_{id} \lambda_{abc}^{jkl} t_{l}^{d} \\
&\quad - \widehat{P}\left(i/jk\right) f_{il} \lambda_{abc}^{jkl} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(i/jk\mid c/ab\right) \lambda_{abd}^{ilm} t_{lm}^{de} v_{jkce} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(i/jk\right) \lambda_{abc}^{ilm} t_{l}^{d} t_{m}^{e} v_{jkde} \\
&\quad + \widehat{P}\left(i/jk\right) \lambda_{abc}^{ilm} t_{l}^{d} v_{jkdm} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(i/jk\right) \lambda_{abc}^{ilm} t_{lm}^{de} v_{jkde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(i/jk\right) \lambda_{abc}^{ilm} v_{jklm} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(k/ij\mid a/bc\right) \lambda_{ade}^{ijl} t_{lm}^{de} v_{kmbc} \\
&\quad - \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{abd}^{ijl} t_{m}^{d} t_{l}^{e} v_{kmce} \\
&\quad - \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{abd}^{ijl} t_{m}^{d} v_{kmcl} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{abd}^{ijl} t_{l}^{e} v_{kdce} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{abd}^{ijl} t_{lm}^{de} v_{kmce} \\
&\quad + \widehat{P}\left(k/ij\mid c/ab\right) \lambda_{abd}^{ijl} v_{kdcl} \\
&\quad - \widehat{P}\left(k/ij\right) \lambda_{abc}^{ijl} t_{l}^{d} t_{m}^{e} v_{kmde} \\
&\quad + \widehat{P}\left(k/ij\right) \lambda_{abc}^{ijl} t_{m}^{d} v_{kmdl} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(k/ij\right) \lambda_{abc}^{ijl} t_{lm}^{de} v_{kmde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(a/bc\right) \lambda_{ade}^{ijk} t_{l}^{d} t_{m}^{e} v_{lmbc} \\
&\quad + \widehat{P}\left(a/bc\right) \lambda_{ade}^{ijk} t_{l}^{d} v_{elbc} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(a/bc\right) \lambda_{ade}^{ijk} t_{lm}^{de} v_{lmbc} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(a/bc\right) \lambda_{ade}^{ijk} v_{debc} \\
&\quad - \widehat{P}\left(c/ab\right) \lambda_{abd}^{ijk} t_{l}^{d} t_{m}^{e} v_{lmce} \\
&\quad + \widehat{P}\left(c/ab\right) \lambda_{abd}^{ijk} t_{l}^{e} v_{dlce} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(c/ab\right) \lambda_{abd}^{ijk} t_{lm}^{de} v_{lmce}
\end{aligned}
$$

## Reproducing and checking the equations

Run from the repository root in an environment with SymPy installed.

```bash
python symbolic_derivations/SymPy/spin_orbital_ccsdt_residuals.py
python symbolic_derivations/SymPy/spin_orbital_ccsdt_residuals.py --expanded
python symbolic_derivations/SymPy/spin_orbital_ccsdt_residuals.py --markdown
```

The default prints LaTeX `align` environments. The last command prints
the equation section above with Markdown delimiters.

The determinant-matrix test checks both projections on independent
complex trial amplitudes. A separate comparison with the vice_cc
spin-orbital equations uses its undressed
`spin_orbital_ccsdt_full_residuals` and
`spin_orbital_ccsdt_lambda_residuals` functions. The vice_cc left inputs
are occupied-first, so the comparison exchanges the two axis groups by
ordinary transposition. Both sets of residuals are compared in
virtual-first array order.

## Numerical kernels

~~~python
from manybody_lib.coupled_cluster.spin_orbital import ccsdt

energy = ccsdt.compute_correlation_energy(f, v, t1, t2)
r1, r2, r3 = ccsdt.compute_rhs_t(f, v, t1, t2, t3)
s1, s2, s3 = ccsdt.compute_rhs_l(f, v, t1, t2, t3, l1, l2, l3)
~~~

The amplitudes and residuals have virtual-first axes $(a,i)$,
$(a,b,i,j)$, and $(a,b,c,i,j,k)$. Each occupied or virtual group is
antisymmetric. The Fock matrix and antisymmetrized integrals have
occupied-first orbital ordering. The integrals can be a dense array or
a mapping of occupied/virtual blocks using the CCSD convention.

Both residual functions accept the CCSD keyword argument
`four_virtual` to supply the bare four-virtual integral action in
doubles layout. The triples terms apply this action at fixed virtual and
occupied spectator indices. The left equations use the algebraic
transpose. Each transposed slice contributes to all three left residuals.
With the callback, the four-virtual MO block can be omitted.

The reference kernels evaluate the CCSD contributions and add the triples
terms using generated contraction schedules. To regenerate those schedules
from the residual and density derivations, run

~~~bash
python symbolic_derivations/SymPy/generate_spin_orbital_ccsdt_kernels.py \
  --output manybody_lib/coupled_cluster/spin_orbital/ccsdt/_terms.py
~~~

## Factorized residual kernels

~~~python
from manybody_lib.coupled_cluster.spin_orbital import ccsdt

r1, r2, r3 = ccsdt.compute_rhs_t_optimized(f, v, t1, t2, t3)
s1, s2, s3 = ccsdt.compute_rhs_l_optimized(f, v, t1, t2, t3, l1, l2, l3)
~~~

The factorized kernels accept the reference layouts and the same
`four_virtual` callback. The source in the triples right residual uses
two rank-four intermediates. With tildes denoting blocks of the
$T_1$-transformed and reference-normal-ordered Hamiltonian, the source is

$$
\begin{aligned}
A_{bcdi} &= \widetilde v_{bcdi}
+\tfrac12\widetilde v_{lmdi}t_{lm}^{bc}
+\widehat P(bc)\widetilde v_{lbed}t_{il}^{ce},\\
B_{lajk} &= \widetilde v_{lajk}+\widetilde f_{ld}t_{jk}^{da}
+\tfrac12\widetilde v_{lade}t_{jk}^{de}
+\widehat P(jk)\widetilde v_{mldj}t_{km}^{ad},\\
\left.R_{ijk}^{abc}\right|_{T_3=0}
&= \widehat P(i/jk\mid a/bc)
\left(t_{jk}^{ad}A_{bcdi}-t_{il}^{bc}B_{lajk}\right).
\end{aligned}
$$

The part linear in $T_3$ follows the Gauss–Stanton (2002) factorization.
The occupied and virtual Fock intermediates include the $f_{ov}T_1$
dressing for a general Fock matrix. The crossed $vT_2T_3$ contributions
contract $v$ with $T_3$ first. The resulting rank-four blocks also enter
the triples corrections to the lower right residuals.

The optimized left equations are the algebraic transpose derivatives
of these factored contractions in the CC Lagrangian. A term with both
singleton–pair antisymmetrizers yields nine equal contractions with
$\Lambda_3$. For the triples source this gives a weight of $1/4$ in
the Lagrangian, and the transpose derivatives start from two rank-four
contractions with $\Lambda_3$. The $T_3$-linear part reuses the
$T_3\Lambda_3$ density contributions across the singles and doubles
derivatives. The virtual ladder and its two-body derivative use virtual
slabs. The AO path uses the callback for the bare four-virtual action.

## References

- J. Noga and R. J. Bartlett, *The full CCSDT model for molecular
  electronic structure*, J. Chem. Phys. **86**, 7041–7050 (1987).
  [DOI](https://doi.org/10.1063/1.452353)
- I. Shavitt and R. J. Bartlett, *Many-Body Methods in Chemistry and
  Physics*, Cambridge University Press (2009), Ch. 10, §10.5, including
  the grouped permutations near Eq. (10.34).
  [DOI](https://doi.org/10.1017/CBO9780511596834.011)
- J. Gauss and J. F. Stanton, *Coupled-cluster calculations of nuclear
  magnetic resonance chemical shifts*, J. Chem. Phys. **103**,
  3561–3577 (1995), Tables I–III for the CCSD terms.
  [DOI](https://doi.org/10.1063/1.470240)
- J. Gauss and J. F. Stanton, *Analytic gradients for the coupled-cluster
  singles, doubles, and triples (CCSDT) model*, J. Chem. Phys. **116**,
  1773–1782 (2002), Figs. 1–3 and Eqs. (16)–(33) for the factorized
  triples and left equations. [DOI](https://doi.org/10.1063/1.1429244)
