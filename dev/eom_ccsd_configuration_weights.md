# EOM-CCSD configuration weight derivation

## Determinant projectors and excitation rank

Take the EOM states in the working orthonormal orbital basis with
$T=T_1+T_2$, $R=r_0+R_1+R_2$, and $L=l_0+L_1+L_2$. For each determinant
$|\Phi_\mu\rangle$, define the dressed ket and bra coefficients by

$$
c_\mu=\langle\Phi_\mu|e^T R|\Phi_0\rangle,\qquad
\widetilde c_\mu=\langle\Phi_0|L e^{-T}|\Phi_\mu\rangle .
$$

The weight of $|\Phi_\mu\rangle$ is the bivariational expectation of
its projector, $W_\mu=\mathrm{Re}(\widetilde c_\mu c_\mu)$. For complex
amplitudes the real part follows from Eq. (7) for a Hermitian projector.
The contraction uses the bra coefficients algebraically.
[Kristiansen2025](#kristiansen2025) · [StantonBartlett1993](#stantonbartlett1993)

An excitation operator $T_m$ adds $m$ holes and particles whenever its
action on a determinant is nonzero. Thus $e^T$ and $e^{-T}$ preserve or
raise excitation rank. Since $\langle\Phi_0|L$ has support through
doubles, $\langle\Phi_0|Le^{-T}$ has zero coefficients above doubles.
The dressed ket may contain higher excitations, whose projector weights
vanish because the corresponding bra coefficients are zero. For all
remaining weights the exponential terms through excitation rank two
suffice.

$$
e^{\pm T}\ \longrightarrow\ 1\pm T_1\pm T_2+\tfrac12 T_1^2.
$$

## Dressing in spin-orbital and HJO coordinates

Use $\kappa=1/4$ for the spin-orbital doubles and $\kappa=1/2$ for the
HJO doubles. Let $P_{ab}$ and $P_{ij}$ exchange the indicated indices.
For two singles arrays $x,y$ the doubles coefficient of their product
is obtained by applying the appropriate pair operation to the ordered
product $x_{ai}y_{bj}$.

$$
\begin{aligned}
M_{\rm SO}(x,y)_{abij}
 &= (1-P_{ab})(1-P_{ij})x_{ai}y_{bj},\\
M_{\rm HJO}(x,y)_{abij}
 &= (1+P_{ab}P_{ij})x_{ai}y_{bj}.
\end{aligned}
$$

Multiplying either symmetrized coefficient by $\kappa$ in the doubles
operator expansion recovers the ordered product. The four spin-orbital
terms contribute equally after the antisymmetric excitation phases.
The two HJO terms contribute equally because the occupied-to-virtual
spin-summed singles commute. The HJO expression includes coincident
excitation pairs with the same factor $1/2$. In each representation
define $Q=\tfrac12 M(t_1,t_1)$, the doubles coefficient of
$\tfrac12 T_1^2$. [EOM-CCSD vector conventions](eom_ccsd_conventions.md)

Collecting equal ranks on the ket gives

$$
\begin{aligned}
c_0 &= r_0,\\
c_{1,ai} &= r_{1,ai}+r_0t_{1,ai},\\
c_{2,abij} &= r_{2,abij}+M(t_1,r_1)_{abij}
                         +r_0(t_{2,abij}+Q_{abij}).
\end{aligned}
$$

On the bra, a reference input acquires singles from $-T_1$ and doubles
from $-T_2+\tfrac12 T_1^2$. A single input acquires doubles from $-T_1$.
Contracting those increases with $L$ gives the dressed coefficients in
the corresponding dual coordinates.

$$
\begin{aligned}
\widetilde c_0 &=
 l_0-\sum_{ai} l_{1,ai}t_{1,ai}
 +\kappa\sum_{abij} l_{2,abij}(Q_{abij}-t_{2,abij}),\\
\widetilde c_{1,ai} &=
 l_{1,ai}-\sum_{bj}l_{2,abij}t_{1,bj},\\
\widetilde c_{2,abij} &= l_{2,abij}.
\end{aligned}
$$

For the singles line, contract the product
$M(t_1,s_1)$ for an arbitrary singles input $s_1$ with the doubles bra.
The symmetry of $l_2$ makes every term in the pair operation contribute
the same sum after relabeling. Consequently,

$$
\kappa\sum_{abij} l_{2,abij}M(t_1,s_1)_{abij}
=\sum_{abij}l_{2,abij}t_{1,bj}s_{1,ai}.
$$

In particular, an excited state with $l_0=0$ can have a nonzero
reference weight through the $L_1T_1$ and
$L_2(\tfrac12 T_1^2-T_2)$ contributions to $\widetilde c_0$.

## Determinant and spatial occupation weights

In spin orbitals each independent single has weight
$\mathrm{Re}(\widetilde c_{1,ai}c_{1,ai})$. Each independent double
with $a<b$ and $i<j$ has weight
$\mathrm{Re}(\widetilde c_{2,abij}c_{2,abij})$. Using both coefficients
in the same determinant phase makes their product independent of
that phase.

For a closed-shell spatial occupation $\mathcal C$, use the projector

$$
\Pi_{\mathcal C}
=\sum_{\mu:\,\mathrm{occ}(\Phi_\mu)=\mathcal C}
 |\Phi_\mu\rangle\langle\Phi_\mu|.
$$

Each HJO right excitation produces spin determinants with the same
spatial occupation. The projector therefore retains precisely the
right amplitudes with that occupation, and the standard HJO dual
pairing gives its weight. A spatial single has weight
$\mathrm{Re}(\widetilde c_{1,ai}c_{1,ai})$. For a spatial double
indexed by $a\le b$ and $i\le j$, let
$A=\widetilde c_{2,abij}c_{2,abij}$ and
$B=\widetilde c_{2,abji}c_{2,abji}$. Adding the distinct ordered
entries with factor $1/2$ gives

| Orbital pairs | Spatial occupation weight |
| --- | --- |
| $a<b$ and $i<j$ | $\mathrm{Re}(A+B)$ |
| Exactly one pair repeats | $\mathrm{Re}(A)$ |
| $a=b$ and $i=j$ | $\tfrac12\,\mathrm{Re}(A)$ |

When both pairs are distinct, the ordered products are $A,B,B,A$
by simultaneous exchange symmetry. With one repeated pair there are
two copies of $A$, and with two repeated pairs there is one.
[HJO left and right spin-orbital maps](eom_ccsd_conventions.md#embedding-singlets-into-spin-orbitals)

## Rank sums and ground-state specialization

For both representations, the reference weight is
$W_0=\mathrm{Re}(\widetilde c_0 c_0)$. Summing over the ordered
arrays gives
$W_1=\mathrm{Re}\sum_{ai}\widetilde c_{1,ai}c_{1,ai}$ and
$W_2=\kappa\,\mathrm{Re}\sum_{abij}\widetilde c_{2,abij}c_{2,abij}$.
To display the cancellations, define four bilinear scalars

$$
\alpha=\sum_{ai}l_{1,ai}t_{1,ai},
\quad \beta=\kappa\sum_{abij}l_{2,abij}t_{2,abij},
\quad \gamma=\kappa\sum_{abij}l_{2,abij}Q_{abij},
\quad \delta=\kappa\sum_{abij}l_{2,abij}M(t_1,r_1)_{abij}.
$$

The blocks above then give

$$
\begin{aligned}
W_0 &= \mathrm{Re}\bigl[r_0(l_0-\alpha-\beta+\gamma)\bigr],\\
W_1 &= \mathrm{Re}\left[\sum_{ai}l_{1,ai}r_{1,ai}
                    +r_0\alpha-\delta-2r_0\gamma\right],\\
W_2 &= \mathrm{Re}\left[\kappa\sum_{abij}l_{2,abij}r_{2,abij}
                    +\delta+r_0(\beta+\gamma)\right].
\end{aligned}
$$

Adding them yields $\mathrm{Re}\langle\Phi_0|LR|\Phi_0\rangle$.
This is also the completeness identity for the determinant projectors,
since $e^{-T}e^T=1$. The sum is one for a biorthonormal state and is
the real overlap for arbitrary pairs.

For $R=1$ and $L=1+\Lambda$, the dressed ket reduces to
$(1,t_1,t_2+Q)$. The three rank totals reduce to

$$
\bigl(
 1+\mathrm{Re}(-\alpha-\beta+\gamma),\
 \mathrm{Re}(\alpha-2\gamma),\
 \mathrm{Re}(\beta+\gamma)
\bigr),
$$

with $l_1=\lambda_1$ and $l_2=\lambda_2$. The spin-orbital case yields
the formulas in the ground-state CCSD kernel.
[Ground-state CCSD weights](../manybody_lib/coupled_cluster/spin_orbital/ccsd/configuration_weights.py)

## Verification

The derivation test compares all six coefficient blocks to projections
of full determinant-space exponentials. It compares individual weights
to the products of determinant bra and ket coefficients, grouped by
spatial occupation for HJO. It also checks the simplified rank formulas,
the overlap, the ground-state reduction, and a case with $l_0=0$ and
nonzero reference weight. Both test spaces include higher-rank ket coefficients
and zero dressed bra coefficients at those ranks. The checks use an
absolute tolerance of $2\times10^{-12}$ for the real and complex
double-precision inputs.
[Derivation tests](../tests/symbolic/test_eom_ccsd_configuration_weight_derivation.py)

~~~bash
python -m pytest -q tests/symbolic/test_eom_ccsd_configuration_weight_derivation.py
~~~

## References

### Kristiansen2025

H. E. Kristiansen, H. Kvernmoen, S. Kvaal, and T. B. Pedersen,
*Configuration Weights in Coupled-Cluster Theory*, J. Phys. Chem. A
**129**, 2638–2654 (2025), Section 2.1.
[DOI](https://doi.org/10.1021/acs.jpca.4c07443)

### StantonBartlett1993

J. F. Stanton and R. J. Bartlett, *The equation of motion coupled-cluster
method*, J. Chem. Phys. **98**, 7029–7039 (1993).
[DOI](https://doi.org/10.1063/1.464746)
