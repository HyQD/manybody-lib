# RCCSD particle–particle ladder optimization

Step 2 combines the right ladder terms through
$\tau_{ij}^{cd}=t_{ij}^{cd}+t_i^c t_j^d$. The right doubles residual applies
the bare four-virtual operator once to $\tau$.

For the left residuals, define
$B_{ij}^{ab}=\sum_{cd} u_{cdab}\lambda_{ij}^{cd}$. The left doubles use $B$
directly, and the corresponding left singles contribution is
$\sum_{ed}B_{id}^{ae}t_d^e$. The left ladder uses the algebraic transpose
of the right operator for complex integrals.

The generator expands the new intermediates and checks exact agreement
with the existing symbolic right and left equations before writing the
contraction schedule.

## Same-process laptop benchmark

Each case uses the seeded inputs and NumPy/OpenBLAS environment from the
step 1 baseline. One process evaluates the saved pre-change and updated
schedules on the same arrays. The expanded residual checks warm both
paths before timing. Five repeats alternate their execution order on
four physical P-cores pinned to CPUs `0,2,4,6` in performance mode. The
fixed-real-integral cases use complex amplitudes and alternate complex
Fock matrices. Pair time is the median of the per-repeat right-plus-left
times.

| Two-electron integrals | Occupied × virtual | Right before → after (s) | Left before → after (s) | Pair before → after (s) | Pair time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| Complex | 5 × 87 | 0.605 → 0.412 | 1.130 → 0.819 | 1.733 → 1.287 | 25.7% |
| Complex | 16 × 87 | 3.146 → 2.999 | 5.184 → 5.715 | 8.323 → 8.791 | -5.6% |
| Complex | 5 × 115 | 1.860 → 1.148 | 4.264 → 2.839 | 6.078 → 4.012 | 34.0% |
| Fixed real | 5 × 87 | 0.739 → 0.452 | 1.165 → 0.750 | 1.892 → 1.202 | 36.4% |
| Fixed real | 16 × 87 | 3.426 → 3.069 | 5.366 → 5.020 | 8.805 → 8.077 | 8.3% |

All right and left singles and doubles blocks were compared with the
expanded reference in each case at the first Fock matrix. The largest
absolute difference for the updated kernels was 5.82e-15.
The 24 residual, stationary-state, and symbolic factorization tests passed.

## Follow-up at 16 × 87 with complex integrals

The first pair benchmark took 5.6% longer after the changes at this
shape. The left residual varied from 4.73 to 5.98 s across its five
updated samples. Six additional interleaved left-only profiles gave
the following medians.

| Left residual schedule | Total (s) | Bare four-virtual contractions (s) |
| --- | ---: | ---: |
| Step 1 | 5.649 | 1.456 |
| Step 2 | 5.180 | 0.999 |
| Step 2 with swapped ladder operands | 4.988 | 0.855 |

The left-only profiles show a reduction in the bare four-virtual
contraction time with reuse. The swapped-operand probe generated the
same residuals and offers a reference for the later layout tests. The
Step 2 schedule in the main table uses the generator's usual operand
order. These profiles isolate the left residual, so the initial
whole-pair timing remains a separate measurement.

- [Baseline setup and input generator](closed_shell_cc_residual_baseline.md)
- [Raw before/after timings and validation errors](closed_shell_ccsd_ladder_timings.jsonl)
- [Generated RCCSD schedule](../manybody_lib/coupled_cluster/closed_shell/ccsd/_intermediate_specs.py)
- [Optimization plan](closed_shell_cc_residual_optimization_plan.md)
