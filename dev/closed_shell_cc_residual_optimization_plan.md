# Local RCCD and RCCSD residual optimization plan

Improve the right amplitude and left multiplier residuals in
`manybody-lib` using the laptop's four physical P-cores and the
`scipy-1.18.0` environment. The benchmark unit is one evaluation of both
residuals at the same state, as required by an RK stage. Use synthetic
integrals and amplitudes to measure the kernels independently of a
ground-state solve.

Target time-dependent orbital-optimized coupled cluster with evolving
complex orbitals. Use `complex128` amplitudes and spatial integrals as the
primary correctness and performance workload. Fixed-orbital TDCC is a
second target. When the fixed orbitals yield real two-electron integrals,
their static blocks can be stored as real arrays while the amplitudes
and time-dependent one-body terms may be complex.

The previous laptop sweep measured 8.15 s per optimized RCCSD residual
pair at 16 occupied and 87 virtual orbitals on four P-cores, compared
with 17.26 s on one. Run a dedicated RCCD baseline because its current
kernels use expanded contraction lists. The first implementation
milestone covers steps 1 and 2.

## 1. Establish the baseline

[Completed baseline, profiling results, and reproduction commands](closed_shell_cc_residual_baseline.md)

| Occupied × virtual | Purpose |
| --- | --- |
| 5 × 19 | Quick correctness checks and small-case overhead |
| 5 × 53 | Routine performance checks |
| 5 × 87 | Representative virtual-heavy workload |
| 16 × 87 | Thread scaling with more occupied orbitals |
| 5 × 115 | Memory and packing stress test for shortlisted changes |

- Benchmark RCCD and RCCSD on 1, 2 and 4 pinned physical P-cores in
  performance mode. Use one hardware thread per core and set the BLAS
  thread count to match. Run cases sequentially and record CPU affinity,
  array layout, library versions and the active BLAS thread pool.
- Use seeded complex amplitudes and genuinely complex integrals. Keep
  the simultaneous pair symmetry of restricted amplitudes and spatial
  integrals. Use independent right and left amplitudes. Add a
  fixed-orbital benchmark with a real, time-independent two-electron
  tensor and complex amplitudes and Fock matrices.
- Warm up each path and retain the raw samples. For separate calls, add
  the right and left times within each repeat, then take the median.
  For a joint call, time the whole evaluation. Record per-side timings
  where available, setup time and peak process memory. Use seven timed
  repeats for the smaller workloads and at least three for the larger
  ones. Repeat close comparisons to check run-to-run variation.
- Profile the 5 × 87 and 16 × 87 cases to estimate time spent in the
  four-virtual ladder, other contractions, and packing or allocation.
  Use the medium cases during development and repeat the larger cases
  for changes that improve the full residual pair.

## 2. Remove duplicate RCCSD ladder work

[Completed RCCSD ladder changes and benchmark results](closed_shell_ccsd_ladder_benchmark.md)

1. Combine the right doubles contribution and the singles product into
   $\tau_{ij}^{cd}=t_{ij}^{cd}+t_i^c t_j^d$ before applying the bare
   four-virtual operator.
2. Form the bare left doubles ladder once and contract that result with
   $T_1$ for the corresponding left singles contribution. Preserve the
   algebraic transpose of the four-virtual operator for complex
   integrals.
3. Measure each change and compare all singles and doubles residual
   components against the expanded RCCSD reference.

## 3. Factor the dedicated RCCD residuals

[Completed RCCD factorization and timings](closed_shell_cc_stages_benchmark.md#fixed-complex-integrals-on-four-p-cores)

Carry over the applicable RCCSD intermediates to the RCCD equations
with singles-dependent terms removed. RCCD already has one bare
four-virtual ladder per side. Focus on repeated mixed occupied–virtual
contractions, especially on the left. Compare both doubles residuals
against the existing expanded RCCD expressions and report the RCCD
speedup independently.

## 4. Share stage work and prepare integral layouts

[Completed joint evaluation and preparation measurements](closed_shell_cc_stages_benchmark.md#rebuilding-snapshots-for-changing-integrals)

- Add a joint residual-pair path to share intermediates that depend on
  the same $f$, $u$ and $T$. Keep the standalone right and left entry
  points available for callers that need one side.
- Test complex GEMMs and reusable work buffers where profiling shows
  repeated packing or allocation. Reuse packed blocks across evaluations
  that share the same integrals. When orbital updates change $u$, rebuild
  affected packs and include that cost in the moving-orbital timing.
- Test successive evaluations with updated $T$, $\Lambda$, $f$ and $u$.
  Include a fixed-integral case to check reuse and an updated-integral
  case to check that each evaluation sees the current Hamiltonian.
  Compare every pair against fresh reference evaluations.

## 5. Test pair symmetry, fixed-orbital specialization and threading

[Completed symmetry, real-split and threading measurements](closed_shell_cc_stages_benchmark.md#complex-thread-sweep)

- For inputs with the required pair symmetries, test separate symmetric
  and antisymmetric virtual-pair sectors with their matching
  occupied-pair sectors. Measure the full cost including packing and
  unpacking. Include complex integrals and repeated indices in the
  correctness checks. Use the simultaneous pair exchange symmetry of the
  complex spatial integrals.
- For fixed-orbital TDCC with real four-virtual integrals, benchmark
  applying the stored real operator to the real and imaginary amplitude
  panels with real GEMMs. Check both ladder actions against complex GEMM
  and compare their effect on the full residual pair, including packing
  and output assembly. Use the general complex path for complex
  integral blocks.
- Repeat the 1, 2 and 4 P-core sweep for the improved kernels. Where the
  contractions admit independent tiles, compare one multithreaded GEMM
  with concurrent tiles using smaller BLAS teams.

## 6. Choose follow-up work from the measurements

[Completed packing, accumulation and density-fitting experiments](closed_shell_cc_followup_benchmark.md)

If packing, permutation or accumulation is still a bottleneck, test a
small compiled kernel for that operation. If dense integral or workspace
storage limits the laptop cases, test a tiled Cholesky or density-fitted
ladder on a small molecule. First compare with dense integrals
reconstructed from the same factors to isolate errors in the contraction.
Measure the change in peak memory and pair time, including any
per-evaluation tile construction. For changing orbitals at fixed
geometry and in a fixed AO basis, test transforming the three-index
factors to the current complex orbitals. Include the factor
transformation in the moving-orbital timing.

## Completion criteria

- Validate both methods against their expanded references with
  `complex128` integrals and amplitudes, including preservation of
  restricted pair symmetry. Validate the real-integral specialization
  with complex amplitudes and a complex Fock matrix, and report its
  timings separately from the all-complex case.
- Record before-and-after pair timings for both methods on 1, 2 and 4
  P-cores, together with setup costs, peak memory and the repeatability of
  the observed gains. Report integral packing with fixed and changing
  integrals as part of the corresponding evaluation costs.
- Identify which contractions dominate the improved kernels and which
  problem sizes benefit from four P-cores.

## References

- [Closed-shell residual baselines and benchmark commands](closed_shell_cc_baseline.md)
- [RCCSD comparison driver](benchmark_closed_shell_ccsd_residuals.py)
- [RCCSD intermediate and residual specifications](../manybody_lib/coupled_cluster/closed_shell/ccsd/_intermediate_specs.py)
- [Expanded RCCD contraction specifications](../manybody_lib/coupled_cluster/closed_shell/_residual_specs.py)
- [Complex residual regression tests](../tests/coupled_cluster/test_closed_shell_cc_residuals.py)
- [Nottoli, Gauss and Lipparini on Cholesky CCSD ladder algorithms](https://arxiv.org/abs/2312.03375)
