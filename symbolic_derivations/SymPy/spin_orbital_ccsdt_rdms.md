# Spin-orbital CCSDT reduced density matrices

For the CCSDT states
$|\Psi_R\rangle=e^T|\Phi_0\rangle$ and
$\langle\Psi_L|=\langle\Phi_0|(1+\Lambda)e^{-T}$, the overlap is one.
The fixed-orbital densities use the creation indices below and the
annihilation indices above.

$$
\begin{aligned}
\gamma^q_p &=
 \langle\Psi_L|a_p^\dagger a_q|\Psi_R\rangle,\\
\Gamma^{rs}_{pq} &=
 \langle\Psi_L|a_p^\dagger a_q^\dagger a_s a_r|\Psi_R\rangle .
\end{aligned}
$$

The left amplitudes are independent variables and enter every contraction
without complex conjugation. Both mixed blocks of the 1RDM are evaluated
independently. The 2RDM is antisymmetric within each index pair. See the
[CCSDT residuals](spin_orbital_ccsdt.md) for the state parametrization
and the [CCSD derivation](spin_orbital_ccsd.md) for the CCSD density blocks.

## Triples corrections and reference restoration

Braces denote normal ordering relative to $|\Phi_0\rangle$. Inserting
the corresponding normal-ordered operator $O_N$ defines
$\gamma_N$ or $\Gamma_N$. The correction $\Delta$ is the
difference between the CCSDT and CCSD polynomials at the same singles
and doubles amplitudes.

The connected Wick expansion evaluates
$\langle\Phi_0|(1+\Lambda)(O_Ne^T)_{\mathrm C}|\Phi_0\rangle$,
with each cluster vertex directly contracted with $O_N$.
For a $k$-body $O_N$ with $d$ quasiparticle annihilators and a
left component of rank $r$, excitation counting gives

$$
m_1+2m_2+3m_3=r+d-k\le r+k,\qquad m_1+m_2+m_3\le d .
$$

Here $m_n$ is the number of $T_n$ factors. Each product carries
$1/(m_1!\,m_2!\,m_3!)$ together with the prefactors from $T_n$
and $\Lambda_r$. Since $r\le3$ and $k\le2$, at most one $T_3$
can occur. With $r<3$, the correction retains just the products with
one $T_3$. With $r=3$, it retains every allowed product.

Let $d_p^q=n_p\delta_{pq}$, with $n_p=1$ for occupied and $n_p=0$
for virtual spin orbitals. Define

$$
\begin{aligned}
\mathcal W[d,x]^{rs}_{pq}
 &= d_p^r x_q^s-d_p^s x_q^r-d_q^r x_p^s+d_q^s x_p^r,\\
D^{rs}_{pq} &= d_p^r d_q^s-d_p^s d_q^r .
\end{aligned}
$$

Wick's theorem gives the full CCSDT densities and their incremental form.

$$
\begin{aligned}
\gamma^{\mathrm{CCSDT}} &= \gamma_N^{\mathrm{CCSDT}}+d
                       = \gamma^{\mathrm{CCSD}}+\Delta\gamma_N,\\
\Gamma^{\mathrm{CCSDT}} &= \Gamma_N^{\mathrm{CCSDT}}
  +\mathcal W[d,\gamma_N^{\mathrm{CCSDT}}]+D\\
 &= \Gamma^{\mathrm{CCSD}}+\Delta\Gamma_N
  +\mathcal W[d,\Delta\gamma_N].
\end{aligned}
$$

## Normal-ordered 1RDM corrections

Repeated internal labels are summed over their orbital spaces.

$$
\begin{aligned}
(\Delta\gamma_N)^j_i &= - \tfrac{1}{12}\,\lambda_{cde}^{jkl} t_{ikl}^{cde}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\gamma_N)^a_i &= \tfrac{1}{4}\,\lambda_{cd}^{kl} t_{ikl}^{acd} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{i}^{e} t_{klm}^{acd} \\
&\quad - \tfrac{1}{12}\,\lambda_{cde}^{klm} t_{k}^{a} t_{ilm}^{cde} \\
&\quad + \tfrac{1}{4}\,\lambda_{cde}^{klm} t_{im}^{de} t_{kl}^{ac}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\gamma_N)^i_a &= 0
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\gamma_N)^b_a &= \tfrac{1}{12}\,\lambda_{acd}^{klm} t_{klm}^{bcd}
\end{aligned}
$$

## Normal-ordered 2RDM corrections

The nine blocks are independent under exchange within the creation or
annihilation pair. Other blocks follow from
$\Gamma_{pq}^{rs}=-\Gamma_{qp}^{rs}=-\Gamma_{pq}^{sr}$.
As in the residual equations, $\widehat P(ij)=1-\pi_{ij}$ acts on the
entire product that follows. For example,
$\widehat P(ij\mid cd)=\widehat P(ij)\widehat P(cd)$ combines separate
exchanges of the creation and annihilation labels.

$$
\begin{aligned}
(\Delta\Gamma_N)^{kl}_{ij} &= \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{cde}^{klm} t_{i}^{c} t_{jm}^{de} \\
&\quad + \tfrac{1}{6}\,\lambda_{cde}^{klm} t_{ijm}^{cde}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{kc}_{ij} &= \tfrac{1}{2}\,\lambda_{de}^{kl} t_{ijl}^{cde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{def}^{klm} t_{i}^{d} t_{l}^{c} t_{jm}^{ef} \\
&\quad + \tfrac{1}{2}\,\lambda_{def}^{klm} t_{i}^{e} t_{j}^{f} t_{lm}^{cd} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{def}^{klm} t_{i}^{f} t_{jlm}^{cde} \\
&\quad + \tfrac{1}{6}\,\lambda_{def}^{klm} t_{l}^{c} t_{ijm}^{def} \\
&\quad + \tfrac{1}{12}\,\widehat{P}\left(ij\right) \lambda_{def}^{klm} t_{i}^{c} t_{jlm}^{def} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{def}^{klm} t_{im}^{ef} t_{jl}^{cd} \\
&\quad + \tfrac{1}{4}\,\lambda_{def}^{klm} t_{ij}^{ef} t_{lm}^{cd}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{cd}_{ij} &= \lambda_{e}^{k} t_{ijk}^{cde} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{ef}^{kl} t_{i}^{f} t_{jkl}^{cde} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(cd\right) \lambda_{ef}^{kl} t_{k}^{c} t_{ijl}^{def} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\mid cd\right) \lambda_{ef}^{kl} t_{i}^{c} t_{jkl}^{def} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\right) \lambda_{efg}^{klm} t_{i}^{e} t_{k}^{c} t_{l}^{d} t_{jm}^{fg} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{efg}^{klm} t_{i}^{e} t_{jm}^{fg} t_{kl}^{cd} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(cd\right) \lambda_{efg}^{klm} t_{i}^{f} t_{j}^{g} t_{k}^{c} t_{lm}^{de} \\
&\quad + \tfrac{1}{6}\,\lambda_{efg}^{klm} t_{i}^{f} t_{j}^{g} t_{klm}^{cde} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{i}^{g} t_{k}^{c} t_{jlm}^{def} \\
&\quad + \tfrac{1}{12}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{i}^{g} t_{j}^{c} t_{klm}^{def} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{i}^{g} t_{kl}^{ce} t_{jm}^{df} \\
&\quad + \tfrac{1}{6}\,\lambda_{efg}^{klm} t_{k}^{c} t_{l}^{d} t_{ijm}^{efg} \\
&\quad + \tfrac{1}{12}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{k}^{c} t_{i}^{d} t_{jlm}^{efg} \\
&\quad + \tfrac{1}{2}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{k}^{c} t_{im}^{fg} t_{jl}^{de} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(cd\right) \lambda_{efg}^{klm} t_{k}^{c} t_{ij}^{fg} t_{lm}^{de} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{i}^{c} t_{jm}^{fg} t_{kl}^{de} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(ij\right) \lambda_{efg}^{klm} t_{im}^{fg} t_{jkl}^{cde} \\
&\quad + \tfrac{1}{12}\,\lambda_{efg}^{klm} t_{ij}^{fg} t_{klm}^{cde} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(cd\right) \lambda_{efg}^{klm} t_{kl}^{ce} t_{ijm}^{dfg} \\
&\quad + \tfrac{1}{4}\,\widehat{P}\left(ij\mid cd\right) \lambda_{efg}^{klm} t_{ik}^{ce} t_{jlm}^{dfg} \\
&\quad - \tfrac{1}{12}\,\widehat{P}\left(cd\right) \lambda_{efg}^{klm} t_{ij}^{ce} t_{klm}^{dfg} \\
&\quad + \tfrac{1}{12}\,\lambda_{efg}^{klm} t_{kl}^{cd} t_{ijm}^{efg} \\
&\quad - \tfrac{1}{12}\,\widehat{P}\left(ij\right) \lambda_{efg}^{klm} t_{ik}^{cd} t_{jlm}^{efg}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{kl}_{ia} &= \tfrac{1}{2}\,\lambda_{acd}^{klm} t_{im}^{cd}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{kc}_{ia} &= - \tfrac{1}{2}\,\lambda_{ade}^{klm} t_{i}^{e} t_{lm}^{cd} \\
&\quad + \tfrac{1}{2}\,\lambda_{ade}^{klm} t_{l}^{c} t_{im}^{de} \\
&\quad - \tfrac{1}{4}\,\lambda_{ade}^{klm} t_{ilm}^{cde}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{cd}_{ia} &= \tfrac{1}{2}\,\lambda_{ae}^{kl} t_{ikl}^{cde} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(cd\right) \lambda_{aef}^{klm} t_{i}^{f} t_{k}^{c} t_{lm}^{de} \\
&\quad - \tfrac{1}{6}\,\lambda_{aef}^{klm} t_{i}^{f} t_{klm}^{cde} \\
&\quad + \tfrac{1}{2}\,\lambda_{aef}^{klm} t_{k}^{c} t_{l}^{d} t_{im}^{ef} \\
&\quad - \tfrac{1}{4}\,\widehat{P}\left(cd\right) \lambda_{aef}^{klm} t_{k}^{c} t_{ilm}^{def} \\
&\quad + \tfrac{1}{12}\,\widehat{P}\left(cd\right) \lambda_{aef}^{klm} t_{i}^{c} t_{klm}^{def} \\
&\quad + \tfrac{1}{4}\,\lambda_{aef}^{klm} t_{im}^{ef} t_{kl}^{cd} \\
&\quad - \tfrac{1}{2}\,\widehat{P}\left(cd\right) \lambda_{aef}^{klm} t_{kl}^{ce} t_{im}^{df}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{kl}_{ab} &= 0
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{kc}_{ab} &= \tfrac{1}{2}\,\lambda_{abd}^{klm} t_{lm}^{cd}
\end{aligned}
$$

$$
\begin{aligned}
(\Delta\Gamma_N)^{cd}_{ab} &= \tfrac{1}{2}\,\widehat{P}\left(cd\right) \lambda_{abe}^{klm} t_{k}^{c} t_{lm}^{de} \\
&\quad + \tfrac{1}{6}\,\lambda_{abe}^{klm} t_{klm}^{cde}
\end{aligned}
$$

## Reproduce the equations

From the repository root in an environment with SymPy installed, run

```bash
python symbolic_derivations/SymPy/spin_orbital_ccsdt_rdms.py
python symbolic_derivations/SymPy/spin_orbital_ccsdt_rdms.py --expanded
python symbolic_derivations/SymPy/spin_orbital_ccsdt_rdms.py --markdown
```

The default prints LaTeX `align` environments. The last command prints the
same equations with Markdown math delimiters.

## Numerical use and checks

```python
from manybody_lib.coupled_cluster.spin_orbital import ccsdt

gamma = ccsdt.compute_one_rdm(t1, t2, t3, l1, l2, l3)
Gamma = ccsdt.compute_two_rdm(t1, t2, t3, l1, l2, l3)
```

Both functions return full densities by default. Pass
`normal_ordered=True` for the reference-normal-ordered densities.
The arrays use occupied-first orbital order and creation-first axes,
so the elements are `gamma[p, q]` and `Gamma[p, q, r, s]`. Both amplitude
sets use virtual-first axes. The 2RDM is returned as a dense array.

The tests compare both densities with independent determinant-space
expectation values at complex trial amplitudes. They check the reference
restoration, the CCSD limit and the particle-number and energy identities

$$
\begin{aligned}
\operatorname{Tr}\gamma &= N,\\
\sum_q\Gamma_{pq}^{rq} &= (N-1)\gamma_p^r,\\
\sum_{pq}h_{pq}\gamma_p^q+\tfrac14\sum_{pqrs}v_{pqrs}\Gamma_{pq}^{rs}
  &= E_{\mathrm{ref}}+E_{\mathrm c}+\lambda_1\cdot R_1
     +\tfrac14\lambda_2\cdot R_2+\tfrac1{36}\lambda_3\cdot R_3 .
\end{aligned}
$$

Here $h_{pq}$ is the bare one-electron matrix and $v_{pqrs}$ is
antisymmetrized. $E_{\mathrm{ref}}$ is electronic and omits nuclear
repulsion.

## References

- J. Gauss and J. F. Stanton, *Analytic gradients for the coupled-cluster
  singles, doubles, and triples (CCSDT) model*, J. Chem. Phys. **116**,
  1773–1782 (2002). [DOI](https://doi.org/10.1063/1.1429244)
