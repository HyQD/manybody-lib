# Spin-orbital CCDT residuals and densities

The spin-orbital CCDT parametrization has $T=T_2+T_3$ and
$\Lambda=\Lambda_2+\Lambda_3$. The right state is
$|\Psi_R\rangle=e^T|\Phi_0\rangle$ and the left state is
$\langle\Psi_L|=\langle\widetilde\Phi_0|(1+\Lambda)e^{-T}$.
The reference bra is the dual determinant in a biorthogonal basis.
The amplitudes are separately antisymmetric in their occupied and
virtual indices. The [CCSDT conventions](spin_orbital_ccsdt.md#states-and-projections)
fix the amplitudes, operators, and index order. Their orbital and
amplitude conventions apply to both OCCDT and NOCCDT.

## Restriction of the CCSDT equations

Set $T_1=\Lambda_1=0$ in the CCSDT Lagrangian. In the full tensor
convention, its electronic part is

$$
\begin{aligned}
\mathcal L_{\rm CCDT}
 &= E_{\rm ref} + E_{\rm corr}
    + \tfrac14\sum_{abij}\lambda_{ab}^{ij}R_{ij}^{ab}
    + \tfrac1{36}\sum_{abcijk}\lambda_{abc}^{ijk}R_{ijk}^{abc},\\
E_{\rm corr}
 &= \tfrac14\sum_{abij} v_{ijab}\,t_{ij}^{ab}.
\end{aligned}
$$

The right residuals are the doubles and triples projections of
$e^{-T}(H-E_{\rm ref})e^T|\Phi_0\rangle$. The left residuals are
the derivatives of $\mathcal L_{\rm CCDT}$ with respect to the
independently ordered $T_2$ and $T_3$ amplitudes. The products in
the Lagrangian are algebraic, including for complex amplitudes
and non-Hermitian matrix elements in a dual basis.

The doubles kernels start from CCD and add the surviving CCSDT
corrections. The triples kernels retain the rank-three CCSDT
contractions without a singles amplitude factor. The restriction
allows general noncanonical Fock blocks, including $f_{ov}$ and
$f_{vo}$. With zero $T_3$ and $\Lambda_3$, the doubles residuals
reduce to CCD. The triples equations can still have source terms
when triple excitations exist.

## Densities and configuration weights

The creation-first densities are
$\gamma^q_p=\langle\Psi_L|a^\dagger_p a_q|\Psi_R\rangle$ and
$\Gamma^{rs}_{pq}=\langle\Psi_L|a^\dagger_p a^\dagger_q a_s a_r|\Psi_R\rangle$.
The normal-ordered CCD blocks receive the surviving
[CCSDT density corrections](spin_orbital_ccsdt_rdms.md). In particular,
the occupied–virtual block $\gamma^a_i$ contains
$\tfrac14\sum_{bcjk}\lambda^{jk}_{bc}\,t^{abc}_{ijk}$ and a
$\Lambda_3 T_2^2$ contribution. Restore the 2-RDM reference and
single-contraction terms using the full normal-ordered CCDT 1-RDM
after adding its triples corrections.

The real configuration weights by excitation rank in the supplied
orbital basis are

$$
\begin{aligned}
W_1&=0,\\
W_2&=\tfrac14\operatorname{Re}\sum_{abij}\lambda_{ab}^{ij}t_{ij}^{ab},\\
W_3&=\tfrac1{36}\operatorname{Re}\sum_{abcijk}\lambda_{abc}^{ijk}t_{ijk}^{abc},\\
W_0&=1-W_2-W_3 .
\end{aligned}
$$

Per-determinant weights use the same virtual-first tensor layout as
the amplitudes. Sum over independently ordered orbital tuples to
recover $W_2$ and $W_3$. See the
[configuration weight derivation](spin_orbital_ccsd.md#configuration-weights).

## Numerical kernels

~~~python
from manybody_lib.coupled_cluster.spin_orbital import ccdt

energy = ccdt.compute_correlation_energy(f, v, t2)
r2, r3 = ccdt.compute_rhs_t(f, v, t2, t3)
s2, s3 = ccdt.compute_rhs_l(f, v, t2, t3, l2, l3)
gamma = ccdt.compute_one_rdm(t2, t3, l2, l3)
Gamma = ccdt.compute_two_rdm(t2, t3, l2, l3)
w0, w1, w2, w3 = ccdt.compute_configuration_weights(t2, t3, l2, l3)
~~~

The amplitude arrays use axes $(a,b,i,j)$ and $(a,b,c,i,j,k)$,
with the same order on both sides. The Fock and antisymmetrized
physicists' integrals use occupied-first order. The residual
functions accept a dense integral tensor or a mapping of MO
blocks, and support the `four_virtual` pair-action callback.
The right callback applies $v_{abcd}$ to the virtual pair, and the
left callback applies its algebraic transpose $v_{cdab}$. The RDM
functions return full densities by default and accept
`normal_ordered=True` for reference-normal-ordered densities.

Generate the CCDT corrections from the checked-in CCSDT schedules by
running the following command from the repository root. The filter
retains doubles and triples residual labels and removes terms
with `t1` or `l1` operands. It retains surviving terms in every
density block, with their existing coefficients and permutations.

~~~bash
PYTHONPATH=. python symbolic_derivations/SymPy/generate_spin_orbital_ccsdt_kernels.py \
  --ccdt --output manybody_lib/coupled_cluster/spin_orbital/ccdt/_terms.py
~~~

## References

- [Spin-orbital CCSDT residual derivation](spin_orbital_ccsdt.md).
- [Spin-orbital CCSDT density derivation](spin_orbital_ccsdt_rdms.md).
- H. E. Kristiansen, H. Kvernmoen, S. Kvaal, and T. B. Pedersen,
  *J. Phys. Chem. A* **129**, 2638–2654 (2025).
  [DOI](https://doi.org/10.1021/acs.jpca.4c07443)
