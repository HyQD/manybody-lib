# Factorized RCCSDT and RCCDT residuals

The public kernels evaluate the compact equations below. The `rhs_t_ref`
and `rhs_l_ref` modules evaluate the expanded equations for comparisons.
RCCDT returns doubles and triples on both sides. No integral is
approximated. [Conventions](closed_shell_cc_triples_conventions.md)

## Compact equations

The exact $T_1$ dressing of $f$ and $u$ removes $T_1$ from the doubles and
triples equations. With $S$ the sum over the six simultaneous column
permutations, the triples residual is

$$
R_3=P_{\rm phys}\,S\bigl[Z\bigr],\qquad
\widehat t^{abc}_{ijk}=2t^{abc}_{ijk}-t^{abc}_{jik}-t^{abc}_{kji}.
$$

The representative $Z$ has nine contractions, two with $T_2$ and seven with
$T_3$ or $\widehat t$. The earlier equations instead distributed $P_{\rm phys}$
over every term. Products that contract an integral with three indices of
$T_3$ enter through the two-body blocks $W_{vvvo}$ and $W_{ovoo}$, so no
six-index intermediate other than $\widehat t$ is needed.

- The left residual is the exact algebraic transpose of this program. The
  generator differentiates each contraction, and the same partial densities
  give the one- and two-particle density matrices.
- The four-virtual ladders act on the even and odd combinations of ordered
  orbital pairs, with a quarter of the multiplications. $T_2$ and $T_3$ share
  one operator, whose rows are dressed a few at a time.
- Two of the three ring contractions are unchanged when their spectator
  columns are exchanged. They run over a triangle of virtual blocks. The
  occupied ladder and the corresponding left contractions do the same.
- Larger contractions run in slabs of about 32 MiB. The column sum and the
  projection update the triples array in place.

### Path selection

The contraction planner limits intermediates to the largest operand. When no
pair of operands satisfied the limit, opt_einsum contracted all remaining
operands in one loop without BLAS. The RCCSDT right triples did so for
$n_v>n_o^3$, and some two-particle density terms already at 5 × 19. These
contractions are now planned without the limit. The helper is shared with the
CCD, CCSD, and EOM-CCSD kernels, whose paths are otherwise unchanged.

### Measurements

The timings are the best of one or more warm complex128 calls on one P-core
of a throttled Core i7-1260P laptop with MKL. Other programs were running
and repeated calls varied by up to a factor of two, so only the ratios are
meaningful. Peak memory is the traced allocation of one call, including the
result, in units of one complex128 triples array.

| Method | Size | Kernel | Earlier (s) | Compact (s) | Speedup | Earlier peak | Compact peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| RCCSDT | 3 × 5 | Right | 0.074 | 0.016 | 5× | 12.4 | 6.1 |
| RCCSDT | 3 × 5 | Left | 0.138 | 0.030 | 5× | 28.5 | 7.6 |
| RCCSDT | 5 × 19 | Right | 11.4 | 0.71 | 16× | 7.2 | 4.2 |
| RCCSDT | 5 × 19 | Left | 17.3 | 1.49 | 12× | 21.2 | 5.3 |
| RCCSDT | 5 × 19 | Pair | 28.1 | 2.12 | 13× | 22.2 | 7.4 |
| RCCSDT | 5 × 19 | 2-RDM | 71.6* | 1.00 | 72× | – | 4.5 |
| RCCSDT | 3 × 28 | Right | 302 | 1.34 | 225× | – | 4.4 |
| RCCSDT | 5 × 30 | Right | 122 | 6.04 | 20× | – | 3.2 |
| RCCSDT | 5 × 30 | Left | 123 | 7.64 | 16× | – | 4.2 |
| RCCDT | 5 × 19 | Right | 8.2 | 0.69 | 12× | 7.0 | 4.1 |
| RCCDT | 5 × 19 | Left | 16.2 | 1.09 | 15× | 20.8 | 5.0 |
| RCCDT | 5 × 19 | Pair | 23.0 | 1.94 | 12× | 21.8 | 7.2 |

\* The earlier 2-RDM is timed with the path selection already corrected. With
the original selection it did not finish within 500 s at 5 × 12. The 3 × 28
row also includes the effect of the path selection. The 3 × 28, 5 × 30, and
2-RDM rows compare runs from different sessions.

For H₂O in the cc-pVDZ basis (5 × 19) the converged densities reproduce the
RCCSDT energy of −76.241352 Hartree to $2\times10^{-11}$ Hartree.

[Regression tests](../tests/coupled_cluster/test_closed_shell_cc_triples_optimized.py) · [Symbolic comparison](../tests/symbolic/closed_shell/test_rccsdt_compact.py)

# Earlier factorized schedules

The sections below record the schedules that the compact equations replaced.
Their timings use other machine settings and cannot be compared directly with
the table above.

## Contraction and storage choices

The bare four-virtual ladder slices a virtual index shared with the
output, in batches of at most four. The bare integral block is a view.
A copy of an individual integral tile uses at most
`min(4, nvir) * nvir**3` elements, or 0.42 MiB in complex128
at 5 occupied and 19 virtual orbitals. The milestone 6 schedule
expanded all-virtual rank-four blocks and rank-six blocks with four or
more virtual axes. The later Lambda factorization below retains one
four-virtual partial density for reuse when its workspace fits. The greedy contraction planner can still form a
temporary four-virtual product from lower-rank operands, with its path
memory limit set to the largest operand for that term. Matrix multiplication
can also require temporary packing of a dense triples operand.

The factorized expressions retain simultaneous column permutations.
The groups are evaluated into triples-sized arrays and accumulated
using transpose views. Within the left call, equivalent
amplitude products are computed once per set of contracted indices.
A transpose adapts each product to its destinations. The product is
consumed immediately, so reuse does not require retaining one
additional array for each contraction.

A single complex128 triples array uses 13.08 MiB at 5 × 19 and
26.37 MiB at 5 × 24. At 5 × 19 the milestone 6 schedules retained about
38 MiB of right and 210 MiB of left intermediates for RCCSDT, and
36 and 205 MiB for RCCDT. Right and left share 2.44 MiB of compatible
intermediates for RCCSDT and 0.43 MiB for RCCDT. They have no three-body
density intermediate in common. The paired timing therefore calls
the two standalone kernels in succession. The measurements use dense
Matthews amplitudes.

## Benchmark protocol

The milestone 6 runs used the Core i5-13420H laptop in the `scipy-1.18.0`
environment with NumPy 2.5.2, opt_einsum 3.4.0, and OpenBLAS 0.3.34.
CPU affinity used one logical CPU per physical P-core. The affinity sets
for 1, 2 and 4 cores were `2`, `2,4` and `1,2,4,6`.
A background process occupied CPU 0, the sibling of CPU 1. The four-core
results therefore describe this shared-core condition. The reported CPU
energy-performance preference was `balance_performance`.

Each median uses one warm-up per timed section. Each timed pair includes both
residual calls and retains the right result until the left call ends.
Process peak RSS includes the Python process, supplied arrays, retained
memory from earlier sections, and contraction workspace. Linux resets
the high-water mark just before timing, and the raw samples include the
post-warm-up RSS so the increase can be inspected separately.
`--sections` can isolate one call in a fresh process. The profiler
runs outside the median timing samples.

The changing-input benchmark alternates two prebuilt snapshots of the
integrals and amplitudes. The synthetic integral generation is timed
separately. The residual timings include all dressing and
intermediate construction, and exclude AO-to-MO transformation. Cached
einsum plans depend on subscripts and shapes and apply to both
snapshots. The mixed workload uses real Fock and two-electron integrals
with complex128 amplitudes on both sides.

## Measurements

### Residuals with fixed complex inputs

The 3 × 4 measurements use five timed samples per section.

| Method | Kernel | Right (s) | Left (s) | Pair wall (s) | Pair CPU (s) | Pair peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| RCCSDT | Expanded | 0.424 | 0.464 | 0.898 | 0.897 | 101 |
| RCCSDT | Factored | 0.008 | 0.016 | 0.024 | 0.024 | 125 |
| RCCDT | Expanded | 0.047 | 0.049 | 0.377 | 0.377 | 86 |
| RCCDT | Factored | 0.007 | 0.012 | 0.019 | 0.019 | 84 |

The expanded RCCDT pair exceeds the contraction-path cache capacity,
even though each standalone call fits. Its paired time includes path
rebuilding. The expanded RCCSDT sides already exceed the cache on their own.

The 5 × 19 factorized measurements use three timed samples. Right and left
were measured in standalone calls for the one-core factorized case.
The other rows show the individual components of the timed pair.
An expanded 5 × 19 row is a single timing without a separate warm-up.

| Method | Kernel | P-cores | Right (s) | Left (s) | Pair wall (s) | Pair CPU (s) | Pair peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RCCSDT | Expanded | 1 | 53.813 | 45.750 | 99.563 | 99.560 | 183 |
| RCCSDT | Factored | 1 | 2.508 | 6.441 | 8.528 | 8.527 | 380 |
| RCCSDT | Factored | 2 | 3.388 | 10.306 | 13.874 | 19.130 | 414 |
| RCCSDT | Factored | 4 | 5.071 | 14.459 | 19.533 | 46.324 | 413 |
| RCCDT | Expanded | 1 | 24.327 | 24.323 | 48.650 | 48.648 | 171 |
| RCCDT | Factored | 1 | 2.300 | 9.343 | 17.963 | 6.958 | 368 |
| RCCDT | Factored | 2 | 4.842 | 12.670 | 17.517 | 16.553 | 394 |
| RCCDT | Factored | 4 | 5.937 | 12.306 | 18.961 | 40.282 | 395 |

The 1-core CPU time gives the work spent on the scheduled processor.
The 2- and 4-core wall times varied as background load changed. For
example, the two-core RCCSDT samples ranged from 6.47 to 16.42 s.
The sweep is inconclusive for unloaded thread scaling.

### Changing inputs, real integrals and larger virtual spaces

Three timed pairs per row. Right and left columns give their individual
component times.

| Method | Size | Workload | P-cores | Right (s) | Left (s) | Pair wall (s) | Pair CPU (s) | Pair peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RCCSDT | 5 × 19 | Complex, alternating snapshots | 1 | 5.396 | 9.257 | 14.657 | 10.521 | 414 |
| RCCSDT | 5 × 19 | Real integrals, complex amplitudes | 1 | 3.147 | 7.078 | 9.679 | 9.678 | 388 |
| RCCSDT | 5 × 24 | Complex, fixed inputs | 4 | 5.719 | 13.082 | 18.798 | 70.016 | 759 |
| RCCDT | 5 × 19 | Complex, alternating snapshots | 1 | 5.179 | 11.242 | 16.423 | 9.310 | 400 |
| RCCDT | 5 × 19 | Real integrals, complex amplitudes | 1 | 4.998 | 9.812 | 14.812 | 8.365 | 363 |
| RCCDT | 5 × 24 | Complex, fixed inputs | 4 | 4.347 | 10.460 | 14.744 | 54.622 | 713 |

| Method | Snapshots | Synthetic input setup (ms per snapshot) | Intermediate builds per pair (s) |
| --- | --- | --- | --- |
| RCCSDT | Fixed | 13.0 | 3.472 |
| RCCSDT | Alternating | 43.3, 40.6 | 3.768 |
| RCCDT | Fixed | 15.9 | 6.773 |
| RCCDT | Alternating | 22.6, 22.9 | 6.183 |

### Profiles at 5 × 19

One instrumented one-core call per row. Intermediate build time includes
dressing terms that use the four-virtual integral, so the timing columns
can overlap. The packing and dispatch number comes from the difference
between time within NumPy's ladder tensordot and its dot calls. BLAS
internal packing remains part of dot.

| Method | Residual | Intermediate build (s) | Four-virtual action (s) | Packing and dispatch within action (s) | Triples permutations (s) |
| --- | --- | --- | --- | --- | --- |
| RCCSDT | Right | 0.090 | 0.241 | 0.031 | 0.018 |
| RCCSDT | Left | 3.462 | 0.294 | 0.023 | 0.020 |
| RCCDT | Right | 0.123 | 0.309 | 0.036 | 0.020 |
| RCCDT | Left | 5.038 | 0.820 | 0.060 | 0.038 |

- RCCSDT right peak contraction signatures were `bcdekf,aefijd->abcijk` (66 ms), `bcdief,aefjkd->abcijk` (66 ms).
- RCCSDT left peak contraction signatures were `abcdef,gachif->bdeghi` (83 ms), `abcdef,gbcfhi->adeghi` (82 ms).
- RCCDT right peak contraction signatures were `bcdief,aefjkd->abcijk` (85 ms), `bcdekf,aefijd->abcijk` (85 ms).
- RCCDT left peak contraction signatures were `bdeijk,deac->abcijk` (250 ms), `abcdef,gabfhi->cdeghi` (212 ms).

Right triples couple a six-index Hamiltonian block to $T_3$.
Left intermediate builds still dominate the left call. For both methods,
the largest repeated $\Lambda_3T_3$ and $\Lambda_3T_2$ groups
went from 175 contractions to 18. The opt_einsum operation count for
these groups fell from 50.65 to 8.44 billion, excluding the elementwise
accumulations. The retained left intermediates drive the higher peak
memory of the factorized evaluation.

### Density matrices

The densities were evaluated separately using their expanded expressions.
The two-body timings use the small case.

| Method | Size | P-cores | Density | Time (s) | Peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- |
| RCCSDT | 3 × 4 | 1 | 1-RDM | 0.001 | 125 |
| RCCSDT | 3 × 4 | 1 | 2-RDM | 0.032 | 125 |
| RCCSDT | 5 × 19 | 1 | 1-RDM | 0.118 | 139 |
| RCCDT | 3 × 4 | 1 | 1-RDM | 0.001 | 84 |
| RCCDT | 3 × 4 | 1 | 2-RDM | 0.016 | 84 |
| RCCDT | 5 × 19 | 1 | 1-RDM | 0.192 | 132 |

[Raw timing samples, RSS and contraction profiles](closed_shell_cc_triples_benchmark.json)

## Lambda contraction reuse

The generator combines weighted permutations of the cluster and multiplier
amplitudes before the expensive binary contractions. It verifies each
factorization by expanding the products with exact rational coefficients.
For the four six-index density blocks with two virtual and four occupied
axes, this reduces nine distinct triples-amplitude products to five.
Contractions that differ only in output-axis order also share one product
across Lambda permutation groups. The evaluation releases intermediates
after their last residual consumer.

The four-virtual partial density combines six weighted permutations of
`T3` and uses a single contraction with `Lambda3` per tile. In RCCSDT,
each tile feeds both the singles and doubles residual. In RCCDT it feeds
the doubles residual. A complex128 block occupies 1.99 MiB at 19 virtual
orbitals. Above a 16 MiB buffer limit the kernel streams tiles, with a
minimum width of one virtual index. This limit applies to the density
buffer. The other operands retain their own workspaces.

The following timings compare the original milestone 6 Lambda kernel with
the new kernel at five occupied and 19 virtual orbitals. Each row reports
the median of three warm complex128 evaluations on logical CPU 7, with
one BLAS thread and the energy-performance preference set to
`performance`. Peak RSS covers the whole process.

| Method | Before (s) | After (s) | Speedup | Before peak RSS (MiB) | After peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RCCSDT | 4.577 | 2.475 | 1.85× | 383 | 386 |
| RCCDT | 3.478 | 2.043 | 1.70× | 376 | 379 |

At 3 × 33 the RCCSDT density crosses the workspace limit. The total
residual agreed with the full-density evaluation to
$2.8\times10^{-17}$ in maximum absolute error. Regression tests also
force an uneven two-wide tile for both methods and compare with the
expanded equations after the input arrays change.
[Raw timing samples](closed_shell_cc_triples_benchmark.json)

## Reusing a fixed cluster state

The prepared evaluator keeps 23 fixed intermediates for RCCSDT and six for
RCCDT. These occupy 3.55 MiB and 0.43 MiB, respectively, at 5 × 19 in
complex128. The fixed inputs are borrowed. The optional weighted-amplitude
cache adds up to 16 MiB with the default setting. The cache skips a
weighted triples array when it would exceed the budget. At 5 × 33, a
weighted triples array would occupy 68.54 MiB and the fixed intermediates
occupy 16.22 MiB for RCCSDT and 1.27 MiB for RCCDT. The density slab and
per-call contraction workspaces are separate from this cache budget.

The measurements use the same 5 × 19 complex128 case and P-core as the
previous Lambda experiment. Each timing is a median of three warm runs.
The fixed-cluster sections alternate two trial multipliers. The prepared
evaluation times exclude setup.

| Method | Direct residual (s) | Preparation (s) | Prepared residual (s) | Linear action (s) | Direct / prepared peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RCCSDT | 2.472 | 0.021 | 2.458 | 2.470 | 453 / 466 |
| RCCDT | 2.119 | 0.014 | 2.111 | 2.116 | 392 / 406 |

Most of the cost is in the contractions that depend on the trial
multiplier. The direct linear action avoids subtracting the source
in every Krylov product, with similar per-call timings in this case.

The joint evaluation shares 19 RCCSDT or six RCCDT intermediates between
the right and left equations in compatible dtypes. The benchmark includes
the full evaluation of both sides for each stage.

| Method | Separate calls (s) | Joint call (s) |
| --- | ---: | ---: |
| RCCSDT | 4.566 | 4.758 |
| RCCDT | 3.699 | 3.695 |

An additional four-sample RCCSDT repeat alternated the order of the
separate and joint evaluations. Its medians were 4.590 s and 4.550 s,
respectively. The measurements show no consistent stage-level speedup.

To reproduce the fixed-cluster measurements, run the command below with
one BLAS thread and the CPU in performance mode. [API usage](closed_shell_cc_triples_conventions.md#evaluating-lambda-at-fixed-cluster-amplitudes) · [Raw timing samples](closed_shell_cc_triples_benchmark.json)

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 7 \
  python dev/benchmark_closed_shell_cc_triples.py \
  --method ccsdt --backend factored --nocc 5 --nvir 19 --repeats 3 \
  --sections left prepare prepared_left lambda_action pair shared_pair
```

## Matched VICE-CC threading comparison

The comparison used 5 occupied and 19 virtual orbitals, complex128
arrays, and the `scipy-1.18.0` environment. Both libraries evaluated the
same Fock matrix, two-electron integrals, and physical amplitudes. The
benchmark generated the integrals, cluster amplitudes, and multipliers
in that order with the driver's sampling functions and a single random
generator seeded with `20261210`. The affinity sets `7`, `4,7`, and
`0,2,4,7` used one hardware thread per physical P-core on the same
laptop in performance mode.

Each row reports median elapsed seconds over five repetitions after
warm-up. Execution order alternated between the libraries. VICE-CC's
right timing includes one $T_1$ dressing and the right residual metric
conversion. Its left kernel reuses the dressed integrals and returns the
Lagrangian together with the residual. The comparison converts the
input multipliers to the VICE-CC convention before timing. The
manybody-lib pair uses the separate right and left calls.

| Library | P-cores | Right (s) | Left (s) | Both (s) | Combined speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| manybody-lib | 1 | 1.899 | 2.404 | 4.294 | 1.00× |
| manybody-lib | 2 | 1.421 | 2.190 | 3.614 | 1.19× |
| manybody-lib | 4 | 1.207 | 2.154 | 3.352 | 1.28× |
| VICE-CC | 1 | 1.283 | 1.475 | 2.768 | 1.00× |
| VICE-CC | 2 | 1.287 | 1.413 | 2.705 | 1.02× |
| VICE-CC | 4 | 1.357 | 1.409 | 2.767 | 1.00× |

At four P-cores, the manybody-lib right and left residuals gained
1.57× and 1.12×, respectively, relative to one core. VICE-CC evaluated
the pair 1.21× as fast as manybody-lib at four cores. Corresponding
residual blocks agreed within $4.0\times10^{-16}$ across the three
thread counts.
[Raw timing samples](closed_shell_cc_triples_benchmark.json)

## Reproduce

Run from the repository root in the `scipy-1.18.0` environment.
The benchmark uses `threadpoolctl` to record the active BLAS settings.

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 \
  python dev/benchmark_closed_shell_cc_triples.py \
  --method ccsdt --backend factored --nocc 5 --nvir 19 --repeats 3 \
  --sections right left pair one-rdm --profile
```

Use `--method ccdt` for RCCDT, `--backend expanded` for the baseline,
`--schedule changing` for alternating snapshots, and
`--workload real-integrals` for the mixed-input case. Set the affinity
and BLAS thread count together to reproduce the core sweep.
`--verify` compares both sides with the expanded reference for each
snapshot and prints the maximum absolute difference. The checked-in
regression tests also update the same input arrays in place and cover
complex integrals with electron exchange symmetry and independent
creation and annihilation pair orientations. All 164 coupled-cluster
tests passed. [Benchmark driver](benchmark_closed_shell_cc_triples.py) · [Regression test](../tests/coupled_cluster/test_closed_shell_cc_triples_optimized.py)
