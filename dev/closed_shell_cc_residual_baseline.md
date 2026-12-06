# Local RCCD and RCCSD residual baseline

Step 1 of the local optimization plan measures the current expanded RCCD and
factored RCCSD kernels. Each sample sums one right and one left residual
evaluation on the same inputs. The tables give the median of these sums.
The driver records separate right and left times, preparation time, and
peak resident memory in the raw results.

The Intel Core i5-13420H ran in performance mode with one hardware thread
per physical P-core. The affinity masks were `0`, `0,2`, and `0,2,4,6`.
OpenBLAS and OpenMP thread limits matched the affinity count. All runs used
`scipy-1.18.0`, Python 3.14.7, NumPy 2.5.2,
opt_einsum 3.4.0, and OpenBLAS 0.3.34. Each method had
one untimed warm-up pair followed by seven repeats at 19 and 53 virtuals
and three repeats at the larger sizes.

## All-complex residuals

| Occupied × virtual | RCCD 1 / 2 / 4 P-cores (s) | RCCSD 1 / 2 / 4 P-cores (s) |
| --- | ---: | ---: |
| 5 × 19 | 0.0142 / 0.0120 / 0.0105 | 0.0141 / 0.0152 / 0.0151 |
| 5 × 53 | 0.2960 / 0.1998 / 0.1769 | 0.3470 / 0.2915 / 0.2986 |
| 5 × 87 | 1.8569 / 1.3822 / 1.2340 | 2.3057 / 1.9636 / 1.8495 |
| 16 × 87 | 28.1418 / 17.3137 / 13.0186 | 16.1955 / 11.1909 / 8.7606 |
| 5 × 115 | 5.4622 / 4.1051 / 3.5966 | 7.2866 / 6.2708 / 5.9605 |

At 16 × 87, four P-cores gave a speedup of 2.16× for RCCD and 1.85× for RCCSD
over one core. RCCD spent 5.11 s on the right and 7.91 s on the left, taking medians separately. RCCSD spent 3.30 s on the right and 5.46 s on the left, taking medians separately. At 5 × 53, the two RCCSD
confirmation runs gave 0.301–0.307 s on 2 P-cores and 0.290–0.293 s on 4 P-cores.
The initial run favored two cores and both confirmations favored four,
so the ordering at this size varied across runs.

## Real two-electron integrals with complex amplitudes and Fock matrices

| Occupied × virtual | RCCD 1 / 2 / 4 P-cores (s) | RCCSD 1 / 2 / 4 P-cores (s) |
| --- | ---: | ---: |
| 5 × 19 | 0.0148 / 0.0123 / 0.0110 | 0.0160 / 0.0159 / 0.0159 |
| 5 × 53 | 0.3199 / 0.2152 / 0.1858 | 0.3859 / 0.3288 / 0.3224 |
| 5 × 87 | 1.7612 / 1.2438 / 1.0213 | 2.3203 / 2.0174 / 1.8768 |
| 16 × 87 | 28.7437 / 17.4071 / 12.4618 | 16.6588 / 11.1252 / 8.7438 |
| 5 × 115 | 5.1869 / 3.9343 / 3.3947 | 6.9437 / 6.0416 / 5.7337 |

These inputs keep the real spatial integral tensor fixed and alternate
between two complex Fock matrices. Both modes use independent complex
right and left amplitudes and impose simultaneous pair exchange on the
spatial integrals. The fixed-orbital numbers measure the current generic
kernels for this input type.

## Four-P-core profiles

| Occupied × virtual | Method | Pair (s) | Ladder (s) | Other contractions (s) | Outer work (s) | Operand preparation estimate (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 × 87 | RCCD | 1.171 | 0.643 | 0.447 | 0.080 | 0.621 |
| 5 × 87 | RCCSD | 1.838 | 1.262 | 0.503 | 0.072 | 1.195 |
| 16 × 87 | RCCD | 13.412 | 1.904 | 10.749 | 0.759 | 1.803 |
| 16 × 87 | RCCSD | 8.404 | 2.602 | 5.101 | 0.701 | 2.317 |

Each row sums one instrumented right and left evaluation. The ladder
column includes every contraction with the bare four-virtual integral
block. Outer work includes validation, residual allocation, accumulation
and Python overhead outside the contractions. The operand preparation
estimate is the time in NumPy-backed `tensordot` outside its `dot` call.
It is already included in the contraction columns. It covers transposes
and reshapes, including copies, with dispatch overhead. Packing inside
BLAS and allocations inside other contractions are included in their
respective contraction times.

At 5 × 87, the bare ladder accounts for 55% of the RCCD
profile and 69% of RCCSD. With 16 occupied orbitals, other
contractions account for 80% and 61%
respectively. Instrumented and uninstrumented residuals agree to the
benchmark tolerance.

## Process memory

| Integral input | Occupied × virtual | RCCD peak (GiB) | RCCSD peak (GiB) |
| --- | --- | ---: | ---: |
| Complex | 5 × 87 | 2.27 | 2.32 |
| Complex | 16 × 87 | 3.00 | 3.25 |
| Complex | 5 × 115 | 6.14 | 6.26 |
| Fixed real | 5 × 87 | 2.20 | 2.25 |
| Fixed real | 16 × 87 | 2.59 | 2.84 |
| Fixed real | 5 × 115 | 5.89 | 6.02 |

The table takes the largest warm residual-pair peak over 1, 2, and 4
P-cores. The peak includes the resident process and input tensors. Raw
samples also record resident memory immediately before each pair.

## Reproduction and checks

Run from the repository root in the existing Conda environment.

```bash
conda activate scipy-1.18.0
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 taskset -c 0,2,4,6 \
    python -m dev.benchmark_closed_shell_cc_residual_baseline \
    --nocc 16 --nvir 87 --repeats 3 --profile
```

Use the corresponding affinity and thread limits for the one- and two-core
runs. Add `--real-integrals` for the fixed-orbital input. Use `--profile`
for the separate diagnostic evaluations.

The 20 existing closed-shell residual tests passed. The benchmark
warm-ups also checked residual shape, finiteness, and doubles pair
symmetry at every size and thread count. The largest absolute pair
symmetry error was 1.09e-15. At 3 × 3,
the mixed-input results agreed with explicitly complex copies of the real
integrals and, for RCCSD, the expanded reference to within
1.11e-16.

- [Optimization plan](closed_shell_cc_residual_optimization_plan.md)
- [Benchmark driver](benchmark_closed_shell_cc_residual_baseline.py)
- [Raw samples, profile data and source fingerprints](closed_shell_cc_residual_baseline.jsonl)
- [Residual regression tests](../tests/coupled_cluster/test_closed_shell_cc_residuals.py)
