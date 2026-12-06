# Factored and prepared closed-shell residual benchmarks

The optimized RCCD schedules use the RCCSD intermediates specialized at
zero singles. The generator expands both schedules and checks exact
equality with the separate symbolic RCCD equations. The expanded
`ccd.rhs_t_ref` and `ccd.rhs_l_ref` remain available for comparisons.

`ccd.compute_rhs_pair(f, u, t2, l2)` returns the right and left doubles
residuals. `ccsd.compute_rhs_pair(f, u, t1, t2, l1, l2)` returns a
`(singles, doubles)` pair per side. The joint calls share identical
intermediates and their dependencies at the current stage. RCCD shares
`F_oo`, `F_vv`, `L_oovv`, and `W_oooo`. RCCSD also shares `F_ov`.
Each call validates both sides with the same dtype promotion as the
standalone entry points.

Both methods accept dense `u` or a `PreparedResidualIntegrals(u, nocc)`
snapshot. The snapshot owns a packed four-virtual ladder and copies of the
other integral blocks. Supply a new snapshot when the orbitals change.
The Fock matrix and amplitudes are supplied at every evaluation.

- `ladder="gemm"` prepares the full ladder for explicit matrix
  multiplication and supports general complex integrals.
- `ladder="pairs"` splits the virtual and occupied pair spaces into
  symmetric and antisymmetric sectors, including coincident pairs in the
  symmetric sector. It requires exact simultaneous pair exchange in the
  integrals and doubles. The left action uses an algebraic transpose
  with the multiplicity of each sector accounted for.
- `ladder="real"` applies a real integral matrix to separate real and
  imaginary amplitude panels. The Fock matrix can still be complex.

## Fixed complex integrals on four P-cores

The Intel Core i5-13420H ran in performance mode. The processes used
one hardware thread per physical P-core and OpenBLAS thread counts
matching the CPU masks `0`, `0,2`, and `0,2,4,6`. The driver used the
seeded `complex128` inputs from the baseline in `scipy-1.18.0`. It
alternated two stages with different Fock matrices and independent
complex amplitudes. All numbers are medians of a complete right and
left residual evaluation. Fixed-integral evaluation times exclude
one-time preparation.

| Size | Method | Step 2 (s) | Separate (s) | Joint (s) | GEMM (s) | Pair sectors (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 5 × 87 | RCCD | 1.112 | 0.840 | 0.796 | 0.300 | 0.146 |
| 5 × 87 | RCCSD | 1.259 | 1.248 | 1.236 | 0.687 | 0.476 |
| 16 × 87 | RCCD | 12.257 | 4.134 | 4.018 | — | 2.745 |
| 16 × 87 | RCCSD | — | 7.892 | 7.685 | — | 6.438 |

“Separate” uses both standalone current kernels. “Joint” shares
intermediates for dense inputs. The Step 2 column uses the saved
pre-factorization package. Preparation and timing samples for the
remaining variants are in the raw records.

### Four-virtual ladder and other contractions

| Size | Method | Joint ladder (s) | Pair-sector ladder (s) | Joint other (s) | Pair-sector other (s) |
| --- | --- | --- | --- | --- | --- |
| 5 × 87 | RCCD | 0.659 | 0.056 | 0.126 | 0.066 |
| 5 × 87 | RCCSD | 0.656 | 0.058 | 0.494 | 0.389 |
| 16 × 87 | RCCD | 1.645 | 0.452 | 2.044 | 2.271 |
| 16 × 87 | RCCSD | 1.698 | 0.430 | 5.300 | 4.910 |

These are separate instrumented calls on four P-cores. The ladder
column includes both prepared applications where applicable. The
other-contraction column excludes allocation, accumulation, and Python
overhead outside the timed contractions.

## Complex thread sweep

| Size | Method | Joint 1 / 2 / 4 P (s) | Pair sectors 1 / 2 / 4 P (s) | Pair 4P / 1P speedup | 4P pair peak (GiB) |
| --- | --- | --- | --- | --- | --- |
| 5 × 19 | RCCD | 0.0048 / 0.0049 / 0.0043 | 0.0050 / 0.0035 / 0.0031 | 1.62× | 0.07 |
| 5 × 19 | RCCSD | 0.0139 / 0.0130 / 0.0127 | 0.0118 / 0.0099 / 0.0110 | 1.07× | 0.07 |
| 5 × 53 | RCCD | 0.1617 / 0.1202 / 0.0997 | 0.0668 / 0.0421 / 0.0302 | 2.21× | 0.36 |
| 5 × 53 | RCCSD | 0.2607 / 0.2034 / 0.1855 | 0.1522 / 0.1176 / 0.0995 | 1.53× | 0.37 |
| 5 × 87 | RCCD | 1.1576 / 0.8959 / 0.7963 | 0.3233 / 0.2083 / 0.1461 | 2.21× | 1.84 |
| 5 × 87 | RCCSD | 1.6852 / 1.3395 / 1.2356 | 0.7156 / 0.5450 / 0.4764 | 1.50× | 1.92 |
| 16 × 87 | RCCD | 9.5577 / 5.4890 / 4.0176 | 6.2848 / 3.7747 / 2.7447 | 2.29× | 3.50 |
| 16 × 87 | RCCSD | 15.3464 / 9.9794 / 7.6852 | 12.0218 / 7.7077 / 6.4376 | 1.87× | 3.71 |
| 5 × 115 | RCCD | 3.8820 / 3.2747 / 2.8712 | 0.8819 / 0.5667 / 0.4026 | 2.19× | 5.04 |
| 5 × 115 | RCCSD | 4.9105 / 4.6864 / 3.8900 | 1.7430 / 1.3380 / 1.1915 | 1.46× | 5.23 |

The two smaller sizes used seven timed pairs per setting. The other
sizes used three. The four-core speedup is relative to one core.
The peak is warm process RSS, including the dense input and any
prepared snapshot kept by the driver.
At 5 × 19, the two- and four-core RCCSD pair-sector ranking reversed
on repeat (0.0105 and 0.0101 s), so the small difference varied
between runs.

| Size | Pair-sector setup (s) | Snapshot (GiB) |
| --- | --- | --- |
| 5 × 53 | 0.100 | 0.110 |
| 5 × 87 | 0.670 | 0.641 |
| 16 × 87 | 0.761 | 1.250 |
| 5 × 115 | 2.046 | 1.787 |

The snapshot size counts stored integral arrays. A live dense input
remains part of process RSS if the caller retains it.

## Fixed real integrals

At 5 × 87, each case keeps the real two-electron integrals fixed and
uses complex amplitudes and Fock matrices.

| Method | Joint 4P (s) | GEMM 4P (s) | Pair sectors 4P (s) | Real split 1 / 2 / 4 P (s) | Real split 4P setup (s) |
| --- | --- | --- | --- | --- | --- |
| RCCD | 0.741 | 0.564 | 0.301 | 0.470 / 0.312 / 0.185 | 0.081 |
| RCCSD | 1.160 | 0.972 | 0.753 | 0.880 / 0.756 / 0.613 | 0.097 |

## Rebuilding snapshots for changing integrals

At 5 × 53, the moving-orbital proxy changes a virtual and an occupied
integral in addition to the Fock matrix and amplitudes. Each timed
prepared evaluation includes building a new snapshot from the supplied
dense input. The timing starts after the new dense integral values have
been supplied. Preparation and total columns are medians over separate
groups of samples.

| Method | Joint total (s) | GEMM total (s) | Pair sectors total (s) | GEMM prep (s) | Pair prep (s) |
| --- | --- | --- | --- | --- | --- |
| RCCD | 0.114 | 0.085 | 0.145 | 0.033 | 0.111 |
| RCCSD | 0.199 | 0.160 | 0.225 | 0.031 | 0.114 |

The reference checks cover both stages, including the updated
Hamiltonian. The largest absolute difference recorded across checked
benchmark residuals was 1.47e-15.
All 50 selected tests passed. Both regenerated schedules matched their
working-tree specifications byte for byte.

## Four-core ladder work buffers and tiling

| Size | Four-thread GEMM, allocates (s) | Four-thread GEMM, reused output (s) | Four single-thread tiles, reused output (s) |
| --- | --- | --- | --- |
| 5 × 87 | 0.194 | 0.179 | 0.233 |
| 16 × 87 | 1.611 | 1.493 | 1.581 |

The single-thread tiles run in four pinned workers and write disjoint
output rows. The two reused-output modes allocate the result arrays
before timing. Each entry times the bare right and left matrix actions
only.

## Reproduce

Run from the repository root in `scipy-1.18.0`.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 taskset -c 0,2,4,6 \
    python -m dev.benchmark_closed_shell_cc_stages --method rccsd \
    --nocc 5 --nvir 87 --repeats 3 --variants separate joint gemm pairs --profile

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 taskset -c 0,2,4,6 \
    python -m dev.benchmark_closed_shell_cc_ladder_tiles --nocc 16 --nvir 87
```

Use `--moving` to include preparation on each evaluation and
`--real-integrals --variants joint gemm pairs real` for the fixed-real
case. To include the pre-factorization kernel, supply
`--variants step2 separate joint` and `--baseline-package` pointing
to a saved Step 2 `manybody_lib` directory.

- [Optimization plan](closed_shell_cc_residual_optimization_plan.md)
- [Stage benchmark driver](benchmark_closed_shell_cc_stages.py)
- [Ladder buffer and tiling driver](benchmark_closed_shell_cc_ladder_tiles.py)
- [Raw timings and validation checks](closed_shell_cc_stage_timings.jsonl)
