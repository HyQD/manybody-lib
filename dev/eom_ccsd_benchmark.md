# Repeated EOM-CCSD actions

The [benchmark](benchmark_eom_ccsd.py) uses synthetic noncanonical arrays
and nonstationary clusters. Each case uses the same numerical occupied and
virtual dimensions in the two representations. The spin-orbital and HJO
rows therefore describe different physical spaces. Compare a prepared
action with its own expanded reference in the same row.

Run from the repository root with the development environment active.

```bash
python -m dev.benchmark_eom_ccsd --expanded --repeats 7 --output dev/eom_ccsd_benchmark.json
```

The [raw measurements](eom_ccsd_benchmark.json) include every timing
sample, allocation counts in bytes and software versions. The run used an
Intel Core i5-13420H, one OpenBLAS thread, Python 3.14.7, NumPy 2.5.2 and
opt_einsum 3.4.0. Real and complex refer to all inputs, including integrals,
amplitudes and trial vectors, in float64 and complex128 respectively.

## Timing protocol

Times are medians of seven untraced calls in **milliseconds** after one
warm-up per operation. Setup includes normal ordering where applicable,
reference projections, construction of the reusable blocks and any packing.
Each warm single action applies an existing snapshot to one vector.
A batch processes four distinct vectors in sequence and returns all four
results. The reported batch time covers the whole batch. Setup is excluded
from both warm measurements. The expanded columns time one complete
milestone 5 call, including its normal ordering. Path selection and imports
are warm throughout.

### Electronic Hamiltonian

R and L denote the right and left actions. Speedups divide expanded
single-vector time by prepared single-vector time. For one fresh call,
include setup once. For example, at 5 occupied and 24 virtual orbitals
the complex HJO right action took 30.14 ms to prepare and 6.29 ms to
apply, compared with 126.70 ms for the expanded call. The same setup
can then be used on the left.

| Form | o × v | Data | Setup | R | L | 4 R | 4 L | Expanded R | Expanded L | R speedup | L speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HJO | 4 × 12 | Real | 4.34 | 0.79 | 0.87 | 3.27 | 3.29 | 18.44 | 16.06 | 23.4× | 18.5× |
| HJO | 4 × 12 | Complex | 5.97 | 1.21 | 1.09 | 4.90 | 4.38 | 26.23 | 17.20 | 21.6× | 15.8× |
| Spin | 4 × 12 | Real | 4.15 | 0.76 | 0.69 | 2.75 | 2.65 | 12.21 | 7.01 | 16.0× | 10.1× |
| Spin | 4 × 12 | Complex | 4.12 | 0.82 | 0.87 | 3.25 | 3.52 | 14.26 | 9.12 | 17.4× | 10.4× |
| HJO | 5 × 24 | Real | 13.68 | 2.56 | 2.61 | 10.12 | 10.51 | 50.77 | 37.58 | 19.8× | 14.4× |
| HJO | 5 × 24 | Complex | 30.14 | 6.29 | 6.70 | 25.04 | 30.08 | 126.70 | 88.75 | 20.1× | 13.2× |
| Spin | 5 × 24 | Real | 11.17 | 2.20 | 2.19 | 9.12 | 8.90 | 33.82 | 26.80 | 15.4× | 12.3× |
| Spin | 5 × 24 | Complex | 22.16 | 4.80 | 4.89 | 18.97 | 21.58 | 70.61 | 43.45 | 14.7× | 8.9× |

### One-body component and densities

The component uses only the bare matrix and cluster amplitudes. Each
density measurement builds one full, unnormalized transition density from
independent left and right vectors. Densities use the existing expanded
RDM kernels and require no operator preparation.

| Form | o × v | Data | Setup B | B R | B L | 4 B R | 4 B L | 1-RDM | 2-RDM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| HJO | 4 × 12 | Real | 0.38 | 0.35 | 0.35 | 1.32 | 1.55 | 1.01 | 21.08 |
| HJO | 4 × 12 | Complex | 0.43 | 0.40 | 0.40 | 1.56 | 1.50 | 1.07 | 27.91 |
| Spin | 4 × 12 | Real | 0.32 | 0.30 | 0.30 | 1.09 | 1.09 | 0.84 | 12.77 |
| Spin | 4 × 12 | Complex | 0.36 | 0.34 | 0.37 | 1.35 | 1.29 | 0.89 | 17.48 |
| HJO | 5 × 24 | Real | 0.49 | 0.53 | 0.53 | 2.11 | 2.10 | 1.43 | 59.09 |
| HJO | 5 × 24 | Complex | 0.85 | 0.97 | 1.01 | 3.75 | 3.68 | 2.14 | 129.25 |
| Spin | 5 × 24 | Real | 0.61 | 0.57 | 0.55 | 2.27 | 2.18 | 1.40 | 42.22 |
| Spin | 5 × 24 | Complex | 0.75 | 0.88 | 0.86 | 3.65 | 3.45 | 1.91 | 91.55 |

## Memory

All values below are in **MiB**. Stored data are the sum of retained
numerical array sizes reported by `prepared.nbytes`. Peaks are incremental
allocations traced by Python's `tracemalloc` during a separate call,
including its outputs. Inputs, already prepared arrays and pre-existing
caches are outside the measurement. Some native library allocations can
escape tracing. Setup peaks already include the new snapshot. The maximum
RSS of the entire benchmark process was 105.58 MiB. It includes imports,
test-data construction, all cases and the allocation passes.

### Electronic Hamiltonian

| Form | o × v | Data | Stored H | Setup peak | R peak | L peak | 4 R peak | 4 L peak |
|---|---|---|---:|---:|---:|---:|---:|---:|
| HJO | 4 × 12 | Real | 0.44 | 0.51 | 0.12 | 0.08 | 0.17 | 0.14 |
| HJO | 4 × 12 | Complex | 0.88 | 1.00 | 0.23 | 0.16 | 0.34 | 0.27 |
| Spin | 4 × 12 | Real | 0.40 | 0.43 | 0.12 | 0.08 | 0.17 | 0.14 |
| Spin | 4 × 12 | Complex | 0.81 | 0.83 | 0.23 | 0.16 | 0.34 | 0.27 |
| HJO | 5 × 24 | Real | 4.83 | 4.85 | 0.89 | 0.68 | 1.23 | 1.01 |
| HJO | 5 × 24 | Complex | 9.66 | 9.69 | 1.78 | 1.35 | 2.45 | 2.01 |
| Spin | 5 × 24 | Real | 4.61 | 4.64 | 0.89 | 0.68 | 1.23 | 1.01 |
| Spin | 5 × 24 | Complex | 9.22 | 9.26 | 1.78 | 1.35 | 2.45 | 2.01 |

### One-body component and densities

| Form | o × v | Data | Stored B | Setup peak | R peak | L peak | 4 R peak | 4 L peak | 1-RDM peak | 2-RDM peak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HJO | 4 × 12 | Real | 0.04 | 0.06 | 0.08 | 0.06 | 0.13 | 0.11 | 0.04 | 0.72 |
| HJO | 4 × 12 | Complex | 0.07 | 0.12 | 0.15 | 0.11 | 0.26 | 0.22 | 0.08 | 1.43 |
| Spin | 4 × 12 | Real | 0.04 | 0.06 | 0.08 | 0.08 | 0.13 | 0.13 | 0.04 | 0.72 |
| Spin | 4 × 12 | Complex | 0.07 | 0.12 | 0.15 | 0.15 | 0.26 | 0.26 | 0.08 | 1.43 |
| HJO | 5 × 24 | Real | 0.23 | 0.34 | 0.35 | 0.34 | 0.68 | 0.67 | 0.23 | 6.56 |
| HJO | 5 × 24 | Complex | 0.45 | 0.68 | 0.69 | 0.67 | 1.36 | 1.34 | 0.46 | 13.13 |
| Spin | 5 × 24 | Real | 0.23 | 0.34 | 0.45 | 0.45 | 0.78 | 0.78 | 0.23 | 6.56 |
| Spin | 5 × 24 | Complex | 0.45 | 0.68 | 0.89 | 0.89 | 1.56 | 1.56 | 0.46 | 13.13 |

The Hamiltonian snapshot includes one dense bare particle ladder. This
trades retained storage for reuse of the same matrix on both sides. For
the larger complex HJO case the ladder alone occupies 5.06 MiB. The
one-body snapshot has no ladder. A returned full 2-RDM always has
$(o+v)^4$ entries. Performance at larger dimensions will depend on memory
traffic and the BLAS implementation. These small synthetic runs establish
a local baseline for repeated actions.
