# EOM-CCSD configuration weights implementation plan

## Scope and definition

Derive determinant-projector weights for neutral EOM-CCSD in the
spin-orbital and closed-shell HJO representations. Use the fixed
orthonormal orbital basis and virtual-first amplitude layout of the
existing EOM-CCSD kernels. The inputs are the cluster amplitudes
$T_1,T_2$ and independent EOM amplitudes
$(l_0,l_1,l_2)$ and $(r_0,r_1,r_2)$, which can be real or complex.
The kernels use amplitudes directly, independent of how they were
obtained. [EOM-CCSD conventions](eom_ccsd_conventions.md)

For a determinant $|\Phi_\mu\rangle$, define the dressed coefficients
and the weight by

$$
c_\mu = \langle\Phi_\mu|e^T R|\Phi_0\rangle,
\qquad
\widetilde c_\mu = \langle\Phi_0|L e^{-T}|\Phi_\mu\rangle,
\qquad
W_\mu = \mathrm{Re}\bigl(\widetilde c_\mu c_\mu\bigr).
$$

This is the expectation value of the determinant projector in Eq. (8),
with the real part prescribed by Eq. (7) for a Hermitian projector.
The left coefficient enters algebraically. The weights can be signed
and depend on the orbital basis. [Kristiansen2025](#kristiansen2025)

The rank totals $W_0,W_1,W_2$ sum to the real part of the existing
bilinear EOM overlap $S_{LR}$. A biorthonormal state therefore gives
unit total weight. General input pairs retain the scale set by their
overlap, including pairs of zero overlap.

## Milestone 1 — Derive the dressed coefficients

- Project the truncated exponentials
  $1\pm T_1\pm T_2+\tfrac12 T_1^2$ onto the reference, singles, and
  doubles sectors. Show why they suffice for the weights. The operator
  $T$ raises excitation rank, so the dressed bra has support through
  doubles. The dressed ket can also have higher-rank coefficients,
  whose weights vanish.
- Give the dressed reference coefficient on each side explicitly.
  Include all contributions from $L_1$ and $L_2$ to the dressed bra
  when the bare excited-state scalar $l_0$ vanishes.
- Derive the rank sums in the existing spin-orbital and HJO conventions.
  Record the group projector used for a spatial occupancy in HJO.
- Derive the overlap sum rule and the ground-state specialization
  $R=1$, $L=1+\Lambda$. [StantonBartlett1993](#stantonbartlett1993)

**Exit check.** The low-rank coefficients match explicit determinant-space
exponentials for small real and complex inputs in both representations.

**Completed.** The [derivation](eom_ccsd_configuration_weights.md) covers
both sets of dressed coefficients, HJO occupation projectors, and the
rank and ground-state identities. The
[determinant-space checks](../tests/symbolic/test_eom_ccsd_configuration_weight_derivation.py)
verify all coefficient blocks and individual configuration weights.

## Milestone 2 — Implement the spin-orbital kernel

Add `manybody_lib/coupled_cluster/spin_orbital/eom_ccsd/configuration_weights.py`
with this public interface.

~~~python
compute_configuration_weights(
    t1, t2, l0, l1, l2, r0, r1, r2, *, per_configuration=False
)
~~~

Return the real rank totals as a tuple `(W0, W1, W2)` by default.
With `per_configuration=True`, return the reference scalar and
individual singles and doubles arrays. Use virtual-first axes for
the singles. For doubles, order virtual pairs $a<b$ and occupied pairs
$i<j$ lexicographically and use them as the row and column indices.
Each array entry is one determinant weight, so summing either array
gives its rank total directly.

Reuse the ground-state CCSD doubles dressing where applicable and
apply the existing spin-orbital antisymmetry conventions.
[Ground-state weights](../manybody_lib/coupled_cluster/spin_orbital/ccsd/configuration_weights.py)

**Exit check.** Individual determinant weights and rank totals match the
determinant-space reference. The ground-state specialization matches the
existing CCSD weights.

**Completed.** The spin-orbital kernel evaluates rank totals and packed
determinant weights. Both modes agree with full determinant-space
exponentials, and the ground-state limit agrees with the existing CCSD kernel.
[Spin-orbital kernel](../manybody_lib/coupled_cluster/spin_orbital/eom_ccsd/configuration_weights.py)
· [Regression tests](../tests/coupled_cluster/test_eom_ccsd_configuration_weights.py)

## Milestone 3 — Implement the closed-shell HJO kernel

Add the same interface under
`manybody_lib/coupled_cluster/closed_shell/eom_ccsd/configuration_weights.py`.
Dress the right amplitudes and the left duals in spatial coordinates.
For each spatial occupation pattern, evaluate the sum of the determinant
projectors over its spin assignments. Use the HJO overlap weights in
the spatial contraction.

Use the same virtual-first output layout, with lexicographically
ordered pairs $a\le b$ and $i\le j$ for the doubles. Derive the
multiplicities for distinct and repeated orbital indices. Use the
separate HJO right and left spin-orbital embeddings as a cross-check
for the direct spatial kernel.
[HJO spin-orbital embeddings](eom_ccsd_conventions.md#embedding-singlets-into-spin-orbitals)

**Exit check.** Each HJO occupation weight agrees with the corresponding
sum of spin-orbital determinant weights, including when either or both
orbital pairs repeat.

**Completed.** The closed-shell kernel evaluates rank totals and packed
spatial occupation weights. The occupation weights agree with sums of
spin-orbital weights for distinct and repeated orbital pairs.
[Closed-shell kernel](../manybody_lib/coupled_cluster/closed_shell/eom_ccsd/configuration_weights.py)
· [Regression tests](../tests/coupled_cluster/test_eom_ccsd_configuration_weights.py)

## Milestone 4 — Validate and document the public kernels

- Export `compute_configuration_weights` from both EOM-CCSD namespaces.
  Document the input layout, output indices, and signed bilinear weights
  alongside the EOM-CCSD equations.
- Verify the rank sums against the existing overlap kernel, including
  unnormalized and zero-overlap input pairs. Test invariance under
  reciprocal rescaling of $L$ and $R$.
- Check the $T=0$ limit against direct left–right products. In the
  Hermitian limit, check agreement with the squared coefficients of an
  exact two-electron excited state in the same determinant basis.
- Use a synthetic case where the right state has terms above doubles
  and the corresponding projector weights are zero. Include nonzero
  scalar amplitudes and a case with $l_0=0$ and a nonzero dressed
  reference contribution.
  [Determinant-space EOM test infrastructure](../tests/coupled_cluster/test_eom_ccsd_determinants.py)

**Exit check.** Both public kernels satisfy the sum rule and the individual
configuration checks. The tests follow the existing manybody-lib practice
of using synthetic determinant problems to verify the kernels.

**Completed.** Both EOM-CCSD namespaces expose the configuration-weight
function. The tests verify the overlap sum for unnormalized and
zero-overlap pairs, reciprocal complex rescaling, and the bare
left–right products at $T=0$. They also recover the squared determinant
coefficients of an exact two-electron singlet excited state and check
that higher-rank dressed ket terms carry zero weight.
[API conventions](eom_ccsd_conventions.md#configuration-weights) ·
[Regression tests](../tests/coupled_cluster/test_eom_ccsd_configuration_weights.py)

## References

### Kristiansen2025

H. E. Kristiansen, H. Kvernmoen, S. Kvaal, and T. B. Pedersen,
*Configuration Weights in Coupled-Cluster Theory*,
J. Phys. Chem. A **129**, 2638–2654 (2025), Section 2.1.
[DOI](https://doi.org/10.1021/acs.jpca.4c07443)

### StantonBartlett1993

J. F. Stanton and R. J. Bartlett, *The equation of motion coupled-cluster
method*, J. Chem. Phys. **98**, 7029–7039 (1993).
[DOI](https://doi.org/10.1063/1.464746)
