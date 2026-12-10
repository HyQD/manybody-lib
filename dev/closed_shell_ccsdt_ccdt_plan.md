# Closed-shell CCSDT and CCDT development plan

## Scope

Add fixed-reference, spin-adapted RCCSDT and RCCDT kernels to `manybody-lib`.
Both methods need a correlation-energy evaluation, right amplitude residuals,
left multiplier residuals, and spin-summed 1- and 2-RDMs. RCCSDT retains
singles, doubles, and triples in both cluster operators. RCCDT retains doubles
and triples only. Support noncanonical Fock matrices, complex orbitals and
amplitudes, and independent complex left multipliers. Use exact spatial
integrals for the initial implementation. Stationary-state solvers, orbital
optimization, and time propagators belong in FRENKEL.

Derive the equations independently with the closed-shell symbolic engine.
Keep a reproducible expanded reference for each method and compare the
factorized equations with Matthews. The RCCSD derivation provides the
connected BCH transform, left residual and density constructions, and an
exact expansion check for intermediates. The closed-shell CISDT work provides
the Matthews triples manifold. The spin-orbital CCSDT and CCDT kernels provide
numerical references once the amplitude and residual conventions are matched.

## Milestone 1 — Define the triples and residual conventions

- Preserve the HJO singles and doubles conventions from RCCSD. Specify the
  Matthews triples excitation and de-excitation operators, ordered-index
  weights, array layouts, and simultaneous permutation symmetry of the
  occupied–virtual columns. Define the right projector and the left multiplier
  embedding separately. Fix both normalizations using the bilinear
  coupled-cluster Lagrangian with independent $T$ and $\Lambda$.
- Reuse the rank-three Gram matrix and its pseudoinverse from the symbolic
  Matthews manifold. Specify the representative with zero null-space
  component, the conversion from covariant overlaps to amplitude-coordinate
  residuals, and the dual map on the left. Use the RCCSD coordinate convention
  for the public residuals. Check the metric action on repeated compound
  indices as well as on distinct triples.
- Document the spin-orbital embedding through rank three and the mapping
  back to the restricted projections. Match the original-basis integral
  order and RDM index order used in RCCSD.

**Exit check.** Small determinant-space fixtures reproduce the Gram action,
right and left embeddings, and bilinear pairing. A triples null-space shift
preserves the corresponding operator action. Singles and doubles reproduce
the existing RCCSD normalization.

**Completed.** [Triples conventions](closed_shell_cc_triples_conventions.md) · [Symbolic triples manifold](../manybody_lib/symbolic/closed_shell/manifolds/rccsdt.py) · [Determinant checks](../tests/symbolic/closed_shell/test_rccsdt_manifold.py)

## Milestone 2 — Derive the expanded energy and residuals

- Extend the rank selection and projection in the symbolic CC layer to
  triples. Reuse the connected BCH implementation and its excitation-grade
  pruning. Process projected sectors separately and record generation time,
  peak memory, and canonical term counts. Use exact rational coefficients.
  Profile canonicalization and intermediate expression growth before changing
  the algebra backend.
- Derive the RCCSDT energy and right equations with explicit singles and
  original-basis $f$ and $u$. Reuse the validated RCCSD right equations and
  generate the triples corrections to the singles and doubles blocks, plus
  the full triples block.
- Form the truncated CC Lagrangian and differentiate it with respect to the
  physical right amplitudes. Independently check the result by projecting the
  commutator of the similarity-transformed Hamiltonian with each excitation
  operator. Preserve the complex bilinear pairing in the derivative.
- Specialize the equations to RCCDT by removing $T_1$ and $\Lambda_1$
  throughout and projecting only onto doubles and triples. Generate dedicated
  RCCDT equations from that specialization.

**Exit check.** Setting $T_3=\Lambda_3=0$ recovers the energy and the retained
lower-rank residuals of RCCSD or RCCD. Check the triples residuals separately
at zero triples amplitudes because lower-rank amplitudes can drive them.
The Lagrangian derivative and the commutator give the same left residuals
after matching the projections.

**Completed.** The expanded equations recover the RCCSD and RCCD limits
and give nonzero triples sources at zero triples amplitudes. Both methods
agree exactly with the independent symbolic commutator projections and
agree with determinant-space projections at complex trial amplitudes.
RCCDT is also the exact zero-singles specialization of RCCSDT.
[Generator and LaTeX fragments](../symbolic_derivations/closed_shell/generated/README.md) · [Derivation profile](closed_shell_cc_triples_residual_profile.json) · [Equation regression tests](../tests/symbolic/closed_shell/test_rccsdt_equations.py)

## Milestone 3 — Derive the 1- and 2-RDMs

- Similarity transform the spin-free one- and two-body density operators
  using the connected BCH expansion. Evaluate the resulting operators with
  the reference ket and the coupled-cluster left state
  $\langle\Phi_0|(1+\Lambda)$. Generate the full spin-summed densities in the
  original orbital basis with reference contributions and explicit singles.
  Preserve the RCCSD option for reference-normal-ordered densities.
- Generate the independent orbital blocks using electron exchange and
  reconstruct the full tensors. The CC left and right states give generally
  non-Hermitian densities. Derive the RCCDT blocks with $T_1=\Lambda_1=0$.
- Cross-check the operator route against derivatives of the same CC
  Lagrangian with respect to the bare integrals, holding $T$ and $\Lambda$
  fixed. Substitute $f(h,u)$ and the reference energy before differentiating.
  Keep the RCCSD index convention
  $\mathcal L=h^p_q\gamma^q_p+\tfrac12 u^{pq}_{rs}\Gamma^{rs}_{pq}$.

**Exit check.** The two routes agree after applying the integral and density
symmetries. The expressions recover the RCCSD/RCCD limits and reproduce the
electron count, the contraction of the 2-RDM to $(N-1)$ times the 1-RDM,
and the Lagrangian energy at arbitrary trial amplitudes.

**Completed.** All four 1-RDM and ten independent 2-RDM blocks agree
exactly with the bare-integral derivatives for each method. The full
densities satisfy the electron count and 2-to-1 contraction as symbolic
identities. Tests with independent complex amplitudes also verify both
density conventions against determinant exponentials, both energy
contractions, the RCCSD/RCCD limits, and the zero-singles specialization.
[Generator and LaTeX fragments](../symbolic_derivations/closed_shell/generated/README.md#expanded-closed-shell-ccsdt-and-ccdt-density-matrices) · [Density tests](../tests/symbolic/closed_shell/test_rccsdt_rdms.py)

## Milestone 4 — Implement and validate the expanded kernels

- Export the independently derived equations as reproducible contraction
  specifications. Add `ccsdt` and `ccdt` packages under
  `manybody_lib/coupled_cluster/closed_shell`. Follow the RCCSD entry points
  for `rhs_t.py`, `rhs_l.py`, `one_rdm.py`, and `two_rdm.py`. Keep the
  expanded residuals available as `rhs_t_ref.py` and `rhs_l_ref.py` when the
  factored paths become the default. Evaluate RCCDT using doubles and triples
  inputs and outputs throughout.
- On small seeded real and complex cases, compare correlation energies,
  matched projections of both residuals, and spin-summed RDMs with the
  spin-orbital CCSDT/CCDT kernels. Use the same integrals and independently
  mapped $T$ and $\Lambda$. Validate against explicit determinant-space
  exponentials on small cases as an additional reference.
- Use three occupied and three virtual spatial orbitals to exercise
  all-distinct triples, and add repeated-index and empty-triples cases.
  Use BH/STO-3G as a small molecular check with nonzero triples contributions.
  Test the reductions to RCCSD/RCCD and compare dedicated RCCDT with
  zero-singles RCCSDT. Test covariance under separate complex occupied and
  virtual rotations and invariance under triples null-space shifts.
- Include directional finite differences of the scalar Lagrangian in
  $T,\Lambda,h,u$, with variations that preserve the respective symmetries.
  Check the full density energy against the Lagrangian at arbitrary
  amplitudes and against the electronic CC energy when the right equations
  are stationary.

**Exit check.** Both methods pass the residual, density, and energy checks
at scale-appropriate numerical tolerances for complex inputs. The
spin-orbital expansions and determinant-space exponentials run in tests.

**Completed.** The numerical kernels agree with independent determinant
exponentials and spin-orbital kernels for the correlation energy, both
residuals, and both density conventions. The tests also cover complex
orbital covariance, amplitude and integral directional derivatives,
triples null shifts, Pauli-empty triples spaces, and the lower-rank
limits. [Contraction exporter](../symbolic_derivations/closed_shell/generate_rccsdt_contractions.py) · [Determinant and consistency tests](../tests/coupled_cluster/test_closed_shell_cc_triples.py) · [Spin-orbital comparisons](../tests/coupled_cluster/test_closed_shell_cc_triples_spin.py)

BH/STO-3G at 2.3244 bohr uses an RHF reference with three occupied and
three virtual spatial orbitals. At stationary right amplitudes, the
full RDM contraction reproduces the electronic energy within
$4\times10^{-15}\,E_h$ with independent complex multipliers.
[Molecular test](../tests/coupled_cluster/test_closed_shell_cc_triples_bh.py)

| Method | Electronic energy ($E_h$) | Total energy ($E_h$) | $\lVert T_3\rVert$ | Max right residual |
| --- | ---: | ---: | ---: | ---: |
| RCCSDT | -26.960918655912 | -24.809825900793 | $6.909\times10^{-3}$ | $3.89\times10^{-16}$ |
| RCCDT | -26.960277340853 | -24.809184585733 | $6.144\times10^{-3}$ | $1.94\times10^{-16}$ |

## Milestone 5 — Compare with Matthews and document the factorization

- Compare the independently derived results with Matthews’s thesis. In
  §3.2, use the first three right equations of CCSDTQ and their $F$ and
  $W$ intermediates. In Appendix B, use the first three $\Lambda$
  equations and the partial density intermediates. Set $T_4=\Lambda_4=0$
  in the definitions as well as in the residuals. Retain higher-body
  $\bar H$ blocks generated by singles, doubles, and triples wherever the
  contractions require them.
- Match spin sums, index order, permutation operators, and the treatment of
  diagonal Fock terms. The RCCSD left residual is the Lagrangian derivative
  at arbitrary amplitudes. Matthews introduces the energy-shifted left
  projection in Eq. (3.76). Account for the distinction when comparing
  trial-amplitude expressions, and check the projected equations at right
  stationarity.
- Reuse RCCSD intermediates where their definitions agree. Factor the right
  equations through $\bar H$-like intermediates and the left equations
  through shared Hamiltonian and partial $T,\Lambda$ density contractions.
  Expand every factored block back to the canonical reference in the same
  metric convention. Record which intermediates match Matthews and explain
  any differences in conventions or contraction grouping. Check the RCCDT
  specialization after factoring.
- Compile a LaTeX document under `symbolic_derivations/closed_shell` with
  parametrizations, projections, energies, both residuals, both RDMs, and
  intermediate definitions. Define the permutation and spin-summation
  operators where they first occur and use them to present the triples
  blocks. Include original-basis equations with explicit singles. If a
  factorization uses $T_1$-transformed integrals, give the transformation
  and its explicit original-basis expansion.

**Exit check.** The factored equations expand to the independent references
block by block. The compiled document and reproducible generators cover
both methods. The comparison with Matthews identifies the matching
working equations and intermediate conventions.

**Completed.** The shared RCCSD blocks, triples Hamiltonian blocks, and
partial density contractions expand exactly to all 12 independent
energy and residual sectors. After factoring and column permutations,
RCCSDT right and left triples display 55 and 88 terms, respectively,
before expanding the common intermediate definitions. RCCDT retains
only doubles and triples residuals on both sides. The Matthews
comparison checks shared blocks and mixed partial-density terms, and
accounts for the shifted left convention at the RCCDT stationary point.
[Generator](../symbolic_derivations/closed_shell/generate_rccsdt_factored.py) · [LaTeX source](../symbolic_derivations/closed_shell/closed_shell_ccsdt_expressions.tex) · [Compiled comparison](../symbolic_derivations/closed_shell/closed_shell_ccsdt_expressions.pdf) · [Matthews checks](../tests/symbolic/closed_shell/test_rccsdt_matthews.py)

## Milestone 6 — Implement and benchmark the factorized residuals

- Use the factorized contractions in `rhs_t.py` and `rhs_l.py`. Profile the
  particle–particle ladder and the other leading triples contractions.
  Apply the four-virtual ladder to reshaped or tiled triples amplitudes and
  bound extra workspace beyond the supplied integrals and amplitudes.
  Keep the algebraic transpose for left actions with complex integrals.
- Start with dense Matthews triples arrays. Measure their
  $O(n_o^3 n_v^3)$ storage, the cost of large intermediate arrays, and
  packing and permutation overhead. Use those measurements to decide
  whether to share intermediates between right and left calls or to add
  blocked or packed storage. Preserve standalone left and right evaluations.
- Benchmark individual residual calls and the right–left pair for both
  methods. Record warm-run medians, peak memory, and preparation cost for
  fixed versus changing integrals. Use `complex128` as the primary case
  and include real integrals with complex amplitudes for fixed-orbital TDCC.
  Begin with a small test and a $5\times19$ occupied-by-virtual case. Increase
  the virtual space after checking memory. Measure thread scaling on 1, 2,
  and 4 physical P-cores when the workload warrants it. Report the RDM
  costs separately.

**Exit check.** The factored kernels agree with the expanded references
across changes to amplitudes and integrals, including complex inputs.
Archive reproducible timings and memory measurements for both methods and
identify the dominant contractions and any remaining bottlenecks.

The public RCCSDT and RCCDT residuals now evaluate the original-integral
factorization. The ladder slices the bare four-virtual block, and the
left kernel reuses amplitude products within each evaluation. The
expanded residuals provide the regression reference for complex and
mixed inputs, including changes to both amplitudes and integrals.
[Benchmarks and reproduction commands](closed_shell_cc_triples_benchmark.md)

## References

- D. A. Matthews, *Non-orthogonal Spin-adaptation and Application to Coupled
  Cluster up to Quadruple Excitations*, PhD thesis, University of Texas at
  Austin (2014). [§3.1, spin summation](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=76) · [§3.2, right equations and intermediates](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=79) · [§3.4, left projection](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=96) · [Appendix B, left equations and densities](https://www.cs.utexas.edu/~flame/pubs/DevinDissertation.pdf#page=148)
- D. A. Matthews and J. F. Stanton, “Non-orthogonal spin-adaptation of coupled
  cluster methods: A new implementation of methods including quadruple
  excitations,” *J. Chem. Phys.* **142**, 064108 (2015). [DOI](https://doi.org/10.1063/1.4907278)
- [Closed-shell symbolic algebra plan](closed_shell_symbolic_algebra_plan.md) · [Connected BCH implementation](../manybody_lib/symbolic/closed_shell/bch.py) · [Matthews manifold and metric](../manybody_lib/symbolic/closed_shell/manifolds/matthews.py)
- [Closed-shell CCSD derivation](../symbolic_derivations/closed_shell/closed_shell_ccsd_expressions.pdf) · [Closed-shell CI derivation](../symbolic_derivations/closed_shell/closed_shell_ci_expressions.pdf) · [Spin-orbital CCSDT residuals](../symbolic_derivations/SymPy/spin_orbital_ccsdt.md) · [Spin-orbital CCSDT densities](../symbolic_derivations/SymPy/spin_orbital_ccsdt_rdms.md)
- [Closed-shell CC residual benchmark protocol](closed_shell_cc_residual_optimization_plan.md) · [Closed-shell CC determinant reference tests](../tests/coupled_cluster/test_closed_shell_cc_determinants.py) · [Spin-orbital CCSDT tests](../tests/coupled_cluster/test_ccsdt.py)
