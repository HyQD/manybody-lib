# Unshifted spin-orbital EOM-CCSD actions

The [SymPy script](spin_orbital_eom_ccsd.py) prints the scalar, singles
and doubles projections on **both** sides for the electronic Hamiltonian
$H$ and an arbitrary one-body operator $B$. The left and right coordinates
are independent. The orbitals may be noncanonical and all coefficients
may be complex. The [conventions](../../dev/eom_ccsd_conventions.md)
specify the operators, index order and bilinear pairing.

The [factorized actions](../closed_shell/eom_ccsd_factorized_expressions.pdf)
give the shared CCSD blocks and the full left and right projections.
The [preparation API](../../dev/eom_ccsd_conventions.md#repeated-actions-at-fixed-t)
describes reuse at fixed cluster amplitudes.

Run from the repository root to generate and check the LaTeX.

```bash
python symbolic_derivations/SymPy/spin_orbital_eom_ccsd.py --check > actions.tex
```

Use `--operator H` or `--operator B` to select one operator. By default
the generator collects signed exchanges with $P(ab)=1-P_{ab}$ and
$P(ij)=1-P_{ij}$. Each operator acts on the entire product to its right
up to the next term. Use `--expanded` to print every exchange explicitly.
The output is an `amsmath` fragment with `align` environments. The check
writes diagnostics to standard error.

## Direct Wick projection

For $O=H$ or $B$, define $\bar O=e^{-T}Oe^T$ with $T=T_1+T_2$. Write
$R=r_0+R_1+R_2$ and $L=l_0+L_1+L_2$ in the biorthogonal EOM
parametrization [1]. Denote an excitation string by $X_\mu$, including
$X_0=1$. The [projection code](_ccsd/eom.py) forms

$$
\begin{aligned}
\sigma^R_\mu(O)&=\langle\Phi_0|X_\mu^\dagger\bar O R|\Phi_0\rangle,\\
\sigma^L_\mu(O)&=\langle\Phi_0|L\bar O X_\mu|\Phi_0\rangle.
\end{aligned}
$$

For $H$, the input is $E_{\mathrm{ref}}$, $f_{pq}$ and $v_{pqrs}$ in the
[CCSD normal-ordering convention](spin_orbital_ccsd.md#spin-orbitals-and-normal-ordering).
For $B=\sum_{pq}b_{pq}a_p^\dagger a_q$, the input is just $b_{pq}$.
The occupied trace $\sum_k b_{kk}$ supplies its reference scalar.

The [Wick expansion](_ccsd/projection.py) requires every cluster vertex
to contract at least once with the central operator. Terms with an
unattached cluster vertex cancel against the expansion of $e^{-T}$.
A trial excitation can contract directly with an external projection.
These contractions retain the reference scalar and the products of
residuals with trial amplitudes. Canonicalization combines dummy
renamings and antisymmetric index pairs using rational coefficients.
Neither pair interchange with complex conjugation nor a zero
occupied–virtual Fock block is assumed.

## Independent reconstruction from CCSD

Let $\mathcal E=\langle\Phi_0|\bar O|\Phi_0\rangle$ and
$\Omega_\mu=\langle\Phi_0|X_\mu^\dagger\bar O|\Phi_0\rangle$ for
singles and doubles. The second route starts from the
[ground-state CCSD polynomials](spin_orbital_ccsd_residuals.py).
For $B$ it specializes these polynomials by setting $v=0$, $f=b$ and
$E_{\mathrm{ref}}=\sum_k b_{kk}$. For example,

$$
\mathcal E_B=\sum_k b_{kk}+\sum_{kc} b_{kc}t_k^c,\qquad
\sigma^R_0(B)=r_0\mathcal E_B+\sum_{kc} b_{kc}r_k^c .
$$

Set $R_{\mathrm{exc}}=R_1+R_2$ and write $r=(r_1,r_2)$. Since the
excitation strings commute, differentiating at fixed integrals gives

$$
D_T\bar O[r]=[\bar O,R_{\mathrm{exc}}],\qquad
\bar O R=r_0\bar O+D_T\bar O[r]+R_{\mathrm{exc}}\bar O.
$$

Thus the right actions are

$$
\begin{aligned}
\sigma^R_0 &= r_0\mathcal E+D_T\mathcal E[r],\\
(\sigma^R)_i^a &= r_0\Omega_i^a+\mathcal E r_i^a+D_T\Omega_i^a[r],\\
(\sigma^R)_{ij}^{ab} &= r_0\Omega_{ij}^{ab}+\mathcal E r_{ij}^{ab}
  +D_T\Omega_{ij}^{ab}[r]+P(ab)P(ij)r_i^a\Omega_j^b .
\end{aligned}
$$

The derivative is the coefficient of $\epsilon$ after substituting
$T\mapsto T+\epsilon R_{\mathrm{exc}}$. The last term follows because
only $R_1$ acting on a residual single can produce an additional double.

For the left side, let $\widetilde\Omega(T,l)$ be the CCSD Lambda residual
and define $\eta=\widetilde\Omega(T,0)$. With $J=D_T\Omega$, its weighted
transpose satisfies

$$
J^{\mathsf T}_W l=\widetilde\Omega(T,l)-\eta,\qquad
\langle l,r\rangle_W=l_a^i r_i^a+\tfrac14 l_{ab}^{ij}r_{ij}^{ab}.
$$

Here and below repeated orbital labels in contractions are summed.
Transposing the *full* action with this bilinear pairing yields

$$
\begin{aligned}
\sigma^L_0 &= l_0\mathcal E+\langle l,\Omega\rangle_W,\\
(\sigma^L)_a^i &= l_0\eta_a^i+\mathcal E l_a^i
 +(J^{\mathsf T}_W l)_a^i+l_{ab}^{ij}\Omega_j^b,\\
(\sigma^L)_{ab}^{ij} &= l_0\eta_{ab}^{ij}+\mathcal E l_{ab}^{ij}
 +(J^{\mathsf T}_W l)_{ab}^{ij}.
\end{aligned}
$$

The last term in the left singles has coefficient one because the four
signed permutations cancel the doubles weight after summation. Neither
this term nor its right counterpart can be dropped for a general
time-dependent field, even if $T$ solves the field-free CCSD equations.

## Verification

The table counts additive terms after canonicalization. Each grouped
doubles expression is expanded again and checked for exact equality.

| Projection | $H$ expanded | $H$ grouped | $B$ expanded | $B$ grouped |
|---|---:|---:|---:|---:|
| Right scalar | 7 | 7 | 3 | 3 |
| Right singles | 39 | 39 | 12 | 12 |
| Right doubles | 249 | 102 | 42 | 17 |
| Left scalar | 49 | 49 | 11 | 11 |
| Left singles | 63 | 63 | 14 | 14 |
| Left doubles | 73 | 36 | 14 | 7 |

The [tests](../../tests/symbolic/test_spin_orbital_eom_ccsd.py) verify
both polynomial routes exactly. They compare all twelve blocks against
literal matrix exponentials in the full 70-determinant space of four
electrons in eight spin orbitals. Both $\Omega_1$ and $\Omega_2$ are
nonzero. A separate zero-overlap test isolates the residual product and
its transpose with a pure excitation field plus a complex scalar shift.

```bash
python -m pytest -q tests/symbolic/test_spin_orbital_eom_ccsd.py
```

## State and transition densities

The [Wick projection](_ccsd/eom_rdm.py) inserts each normal-ordered
one- or two-body string between all nine pairs of left and right ranks.
Restoring the reference contractions gives the full density. Each
fully contracted term carries the bilinear overlap. Independent exchange
of either creation or annihilation pair changes the sign, leaving nine
independent two-body blocks.

As a separate check, substitute $f$ and $E_{\mathrm{ref}}$ in the
right-action matrix element and collect the ordered coefficients $C_{pqrs}$
of $v_{pqrs}$. Then
$\Gamma^{rs}_{pq}=C_{pqrs}-C_{qprs}-C_{pqsr}+C_{qpsr}$.
The four signed contributions account for the $1/4$ in the Hamiltonian.

The [complete equations](spin_orbital_eom_ccsd_expressions.pdf)
and [LaTeX source](spin_orbital_eom_ccsd_expressions.tex)
include the conventions, both actions and all full density blocks.
To print just the densities, run the [generator](spin_orbital_eom_ccsd_rdms.py)
from the repository root.

```bash
python symbolic_derivations/SymPy/spin_orbital_eom_ccsd_rdms.py > densities.tex
```

Use `--normal-ordered` for the reference-normal-ordered blocks and
`--expanded` to expand permutation operators. The
[regeneration instructions](../../dev/eom_ccsd_plan.md#4-derive-and-document-the-general-densities)
cover the two complete documents.

## Configuration weights

In the fixed orthonormal working basis, the weight of a Slater determinant
is the real part of the product of its dressed bra and ket coefficients [2].
The weight can be negative.

$$
W_\mu=\mathrm{Re}\!\left[
\langle\Phi_0|L e^{-T}|\Phi_\mu\rangle
\langle\Phi_\mu|e^T R|\Phi_0\rangle
\right].
$$

The amplitude arguments use the virtual-first order above. The same call
returns real rank totals $(W_0,W_1,W_2)$ if the keyword is omitted. Their
sum is $\mathrm{Re}\,\langle\Phi_0|LR|\Phi_0\rangle$.

```python
from manybody_lib.coupled_cluster.spin_orbital.eom_ccsd import (
    compute_configuration_weights,
)

w0, w1, w2 = compute_configuration_weights(
    t1, t2, l0, l1, l2, r0, r1, r2, per_configuration=True
)
```

The single entries are `w1[a, i]`. The doubles matrix has rows for virtual
pairs $a<b$ and columns for occupied pairs $i<j$, both in lexicographic
order. Each entry is one determinant weight.
[API conventions](../../dev/eom_ccsd_conventions.md#configuration-weights) ·
[Algebraic derivation](../../dev/eom_ccsd_configuration_weights.md)

## References

1. J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993).
2. H. E. Kristiansen, H. Kvernmoen, S. Kvaal and T. B. Pedersen, [Configuration Weights in Coupled-Cluster Theory](https://doi.org/10.1021/acs.jpca.4c07443), *J. Phys. Chem. A* **129**, 2638–2654 (2025).
