# Closed-shell singlet EOM-CCSD actions

The [spin-free derivation](../../manybody_lib/symbolic/closed_shell/equations/eom_ccsd.py)
projects the full similarity-transformed Hamiltonian and an arbitrary
one-body operator onto the Helgaker–Jørgensen–Olsen (HJO) singlet basis.
The [conventions](../../dev/eom_ccsd_conventions.md) give the array layouts
and the separate spin-orbital embeddings of right and left amplitudes.
The spin-orbital derivation enters only in the verification.

The [factorized actions](eom_ccsd_factorized_expressions.pdf)
give the shared CCSD blocks and the full left and right projections.
The [preparation API](../../dev/eom_ccsd_conventions.md#repeated-actions-at-fixed-t)
describes reuse at fixed cluster amplitudes.

## Generate the equations

Run the [generator](generate_eom_ccsd.py) from the repository root.

```bash
python symbolic_derivations/closed_shell/generate_eom_ccsd.py --check > actions.tex
```

The output is an `amsmath` fragment with six `align` environments per
operator. Select `--operator H` or `--operator B` to print one operator.
Use `--expanded` for all terms in the original integrals. The default
presentation groups exact exchange pairs and simultaneous column swaps.
The `--check` option verifies the weighted transpose symbolically and
writes diagnostics to standard error.

In Python, `derive_eom_ccsd("H")` and `derive_eom_ccsd("B")` from
`manybody_lib.symbolic.closed_shell` return expanded symbolic expressions.
The keys `r0`, `r1`, `r2` and `l0`, `l1`, `l2` denote the corresponding
**output** projections. The input vectors are independent complex
coordinates. Neither their overlap nor either scalar is fixed.

## Spin-free projection

Write $E^p_q=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$. With
$X_0=Y_0=1$, use the single and double excitations and HJO duals [1]

$$
\begin{aligned}
X_i^a&=E^a_i, &
Y_a^i&=\tfrac12 E^i_a,\\
X_{ij}^{ab}&=E^a_i E^b_j, &
Y_{ab}^{ij}&=\tfrac13 E^j_b E^i_a+\tfrac16 E^i_b E^j_a .
\end{aligned}
$$

All repeated internal orbital indices are summed. The factor $1/2$
applies over the full ordered pairs, including $(a,i)=(b,j)$.

$$
\begin{aligned}
T&=t_i^a X_i^a+\tfrac12 t_{ij}^{ab}X_{ij}^{ab},\\
R&=r_0+r_i^a X_i^a+\tfrac12 r_{ij}^{ab}X_{ij}^{ab},\\
L&=l_0+l_a^i Y_a^i+\tfrac12 l_{ab}^{ij}Y_{ab}^{ij}.
\end{aligned}
$$

For $O=H$ or $B$, the engine forms the nested commutators for
$\bar O=e^{-T}Oe^T$ and evaluates the two operator orders independently [2].

$$
\begin{aligned}
\sigma^R_\mu(O)&=\langle\Phi_0|Y_\mu\bar O R|\Phi_0\rangle,\\
\sigma^L_\mu(O)&=\langle\Phi_0|L\bar O X_\mu|\Phi_0\rangle.
\end{aligned}
$$

An operator of grade $g$ changes the number of electrons in virtual
orbitals by $g$. Between a bra of rank $m$ and a ket of rank $n$ only
$g=m-n$ contributes. Each commutator with $T$ raises the grade, so
terms above grade two can be discarded throughout the expansion.
All negative grades are retained. This bound concerns the **net**
excitation change of an operator. Intermediate determinants can still
be triply or quadruply excited.

### Hamiltonian and one-body scalars

The Hamiltonian uses the original spatial integrals $u^{pq}_{rs}$,
the full noncanonical Fock matrix $f^p_q$ and the electronic reference
energy $E_{\mathrm{ref}}$. The field $B=b^p_q E^p_q$ uses all four blocks
of $b$. Its reference contraction is $2\sum_i b^i_i$. For example, with
$\ell^{pq}_{rs}=2u^{pq}_{rs}-u^{pq}_{sr}$ the right scalar projections are

$$
\begin{aligned}
\mathcal E_H &= E_{\mathrm{ref}}+2 f^i_a t_i^a
 +\ell^{ij}_{ab}(t_{ij}^{ab}+t_i^a t_j^b),\\
\sigma^R_0(H)&=r_0\mathcal E_H+2 f^i_a r_i^a
 +\ell^{ij}_{ab}(r_{ij}^{ab}+2 r_i^a t_j^b),\\
\sigma^R_0(B)&=2r_0(b^i_i+b^i_a t_i^a)+2 b^i_a r_i^a .
\end{aligned}
$$

The field can also drive doubles. For example, choose $T=0$, one
occupied orbital $i$, one virtual orbital $a$, $B=dE^a_i$,
$R=rE^a_i$ and $L=lY_{aa}^{ii}/2$. The overlap vanishes, yet
$(\sigma^R)_{ii}^{aa}=2dr$ and $(\sigma^L)_a^i=dl$ give the same
matrix element $dlr$. At nonzero $T$, even the reference input can
generate a doubles projection of $\bar B$.

### Presentation and exact checks

The generator collects $\ell$ only for matching terms with coefficients
in the ratio $2:-1$. For doubles it then groups simultaneous exchanges

$$
\mathcal P^{ab}_{ij} A^{ab}_{ij}=A^{ab}_{ij}+A^{ba}_{ji}.
$$

Invariant terms are printed once. Both steps are checked by expanding
back to the preceding polynomial. The table counts additive terms.

| Projection | $H$ expanded | $H$ with $\ell$ | $H$ grouped | $B$ expanded | $B$ grouped |
|---|---:|---:|---:|---:|---:|
| Right scalar | 11 | 7 | 7 | 3 | 3 |
| Right singles | 74 | 44 | 44 | 14 | 14 |
| Right doubles | 353 | 258 | 140 | 34 | 18 |
| Left scalar | 87 | 63 | 63 | 12 | 12 |
| Left singles | 113 | 78 | 78 | 15 | 15 |
| Left doubles | 134 | 89 | 50 | 14 | 8 |

To check the left action, form the scalar polynomial

$$
M=l_0\sigma^R_0+l_a^i(\sigma^R)_i^a
   +\tfrac12 l_{ab}^{ij}(\sigma^R)_{ij}^{ab}.
$$

Differentiating $M$ with respect to $r_0$ and $r_i^a$ gives the left
scalar and singles. For doubles the derivative in ordered coordinates is

$$
(\sigma^L)_{ab}^{ij}=\mathcal P^{ab}_{ij}
   \frac{\partial M}{\partial r_{ij}^{ab}} .
$$

The derivative first treats the entries as independent. The column sum
then restores the redundant-pair metric, including the factor of two
on coincident columns. All three derivatives must equal the independently
projected left blocks, with no complex conjugation.

The [regressions](../../tests/symbolic/closed_shell/test_eom_ccsd.py)
use independent complex $L,R$ and nonstationary $T$ with nonzero
singles and doubles residuals. They compare all twelve projections
with full determinant exponentials and with the
[spin-orbital expressions](../SymPy/spin_orbital_eom_ccsd.md) in the
singlet sector. The comparison covers the reference and every signed
spin component at absolute tolerance $2\times10^{-12}$ and zero relative
tolerance.

## State and transition densities

The [spin-free projection](../../manybody_lib/symbolic/closed_shell/equations/eom_ccsd_rdms.py)
inserts each bare $E^p_q$ or $e^{pq}_{rs}$ between the independent HJO states.
Only simultaneous exchange of the two columns leaves the two-body density
invariant. Ten independent blocks are required.

For an independent check, substitute the bare integrals in
$\langle L,\sigma^R_H(R)\rangle$ and collect the coefficients $C^{rs}_{pq}$
of the ordered slots $u^{pq}_{rs}$. The two orientations give
$\Gamma^{rs}_{pq}=C^{rs}_{pq}+C^{sr}_{qp}$, including coincident columns.
Holding $E_{\mathrm{ref}},f,u$ independent instead gives the
reference-normal-ordered densities as the coefficients of $f$ and $u$
with the same column sum.

The [complete equations](closed_shell_eom_ccsd_expressions.pdf)
and [LaTeX source](closed_shell_eom_ccsd_expressions.tex)
include the conventions, both actions and all full density blocks.
To print just the densities, run the [generator](generate_eom_ccsd_rdms.py)
from the repository root.

```bash
python symbolic_derivations/closed_shell/generate_eom_ccsd_rdms.py > densities.tex
```

Use `--normal-ordered` for the reference-normal-ordered blocks and
`--expanded` to expand permutation operators. The
[regeneration instructions](../../dev/eom_ccsd_plan.md#4-derive-and-document-the-general-densities)
cover the complete documents.

## Configuration weights

For a spatial occupation $\mathcal C$ in the fixed orthonormal working basis,
sum the signed bilinear determinant weights over its spin assignments [3].

$$
W_{\mathcal C}=\mathrm{Re}\!\sum_{\mu\in\mathcal C}
\langle\Phi_0|L e^{-T}|\Phi_\mu\rangle
\langle\Phi_\mu|e^T R|\Phi_0\rangle .
$$

The amplitude arguments use the virtual-first HJO coordinates above. The
same call returns real rank totals $(W_0,W_1,W_2)$ if the keyword is
omitted. Their sum is $\mathrm{Re}\,\langle\Phi_0|LR|\Phi_0\rangle$.

```python
from manybody_lib.coupled_cluster.closed_shell.eom_ccsd import (
    compute_configuration_weights,
)

w0, w1, w2 = compute_configuration_weights(
    t1, t2, l0, l1, l2, r0, r1, r2, per_configuration=True
)
```

The single entries are `w1[a, i]`. The doubles matrix has rows for spatial
virtual pairs $a\le b$ and columns for spatial occupied pairs $i\le j$,
both in lexicographic order. Repeated indices represent two electrons
entering or leaving the same spatial orbital.
[API conventions](../../dev/eom_ccsd_conventions.md#configuration-weights) ·
[Algebraic derivation](../../dev/eom_ccsd_configuration_weights.md)

## Action and density formulas with transformed integrals

The [companion PDF](closed_shell_eom_ccsd_t1transformed_expressions.pdf)
and [standalone LaTeX source](closed_shell_eom_ccsd_t1transformed_expressions.tex)
use $\widetilde O=e^{-T_1} O e^{T_1}$ for both $H$ and $B$. Only $T_2$
remains in the exponential. Both $R_1$ and $L_1$ remain independent.
Contract the $[2]$ densities directly with the transformed integrals,
or transform the full densities back before contracting with the
original integrals. The [generator](eom_ccsd_t1transformed.py) checks
both identities by exact symbolic re-expansion.

```bash
python dev/generate_eom_ccsd_documents.py --document closed-shell-t1 --pdf
```

## References

1. T. Helgaker, P. Jørgensen and J. Olsen, [Molecular Electronic-Structure Theory, Chapter 13](https://doi.org/10.1002/9781119019572.ch13), Wiley (2000).
2. J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993).
3. H. E. Kristiansen, H. Kvernmoen, S. Kvaal and T. B. Pedersen, [Configuration Weights in Coupled-Cluster Theory](https://doi.org/10.1021/acs.jpca.4c07443), *J. Phys. Chem. A* **129**, 2638–2654 (2025).
