# Closed-shell CCS, CCD, and CCSD baseline

The kernels use the original spatial Fock matrix and two-electron integrals.
The baseline uses the expanded CCSD residuals with explicit singles
contractions. The timings cover both residual calls and the full spin-summed
densities.

## Correctness checks

On a weakly interacting complex Hermitian model with two occupied and two
virtual orbitals, all three methods converged both the right and multiplier
equations. The largest absolute residual entry was 1.1e-16.
Contracting the full densities with the bare integrals recovered the total
electronic energy. Contracting the normal-ordered densities with the
reference Fock matrix and the two-electron integrals recovered
the correlation energy. The largest absolute energy difference was
1.7e-17 hartree.
[Stationary regression](../tests/coupled_cluster/test_closed_shell_cc_stationary.py)

The arbitrary-amplitude regressions check the Lagrangian from the density
contraction, the 1-RDM trace and 2-RDM partial trace, and the left residual
by directional differentiation. The doubles derivative uses a weight of
1/2 and includes a direction with a coincident occupied–virtual pair.
[Residual tests](../tests/coupled_cluster/test_closed_shell_cc_residuals.py)
[Density tests](../tests/coupled_cluster/test_closed_shell_cc_rdms.py)

## Warm kernel timings

The table gives median milliseconds per call over seven repeats after two
warm-ups. Inputs are seeded synthetic complex128 tensors at the spatial
orbital dimensions of all-electron H₂O in cc-pVDZ and cc-pVTZ.
The runs used CPU 0, one P-core hardware thread on the Intel Core i5-13420H,
with one OpenBLAS thread. The `scipy-1.18.0` environment used Python 3.14.7,
NumPy 2.5.2, and opt_einsum 3.4.0. Timings include output allocation and
exclude input construction and warm-up.

| Occupied | Virtual | Method | Right residual | Multiplier residual | 1-RDM | 2-RDM |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 5 | 19 | CCS | 0.685 | 1.286 | 0.148 | 2.727 |
| 5 | 19 | CCD | 7.240 | 11.190 | 0.267 | 7.586 |
| 5 | 19 | CCSD | 18.323 | 28.471 | 0.511 | 21.160 |
| 5 | 53 | CCS | 4.851 | 9.068 | 0.189 | 32.668 |
| 5 | 53 | CCD | 144.842 | 216.746 | 1.165 | 182.253 |
| 5 | 53 | CCSD | 331.045 | 499.036 | 2.365 | 524.233 |

Run from the repository root. The script prints the per-call samples and
medians as JSON lines.

```bash
conda activate scipy-1.18.0
for nvir in 19 53; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0 \
        python -m dev.benchmark_closed_shell_cc --nocc 5 --nvir "$nvir" \
            --ccsd-residuals reference
done
```

For CCSD with 5 occupied and 53 virtual orbitals, the shape-only operation
estimates from `opt_einsum` assign 28% of the right-side work to repeated
contractions of `u[o,o,v,v]` with two right doubles amplitudes. They assign
42% of the left-side work to contractions of the same block with a right
doubles amplitude and a doubles multiplier. The bare four-virtual ladder
is the largest individual contraction on both sides.

## Optimized CCSD residual comparison

The expanded and intermediate-based paths were timed together on identical
seeded complex128 inputs. Each call returns both singles and doubles for one
side. The correctness check and two warm-up calls preceded eight timed calls
per path in rotating order. The CPU, affinity, and thread count were the
same as in the baseline above. These are synthetic inputs at the same
orbital dimensions as the water cases.

| Occupied | Virtual | Residual | Expanded (ms) | Optimized (ms) | Speedup |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 5 | 19 | Right | 17.567 | 6.432 | 2.73× |
| 5 | 19 | Left | 27.088 | 10.551 | 2.57× |
| 5 | 53 | Right | 315.157 | 151.319 | 2.08× |
| 5 | 53 | Left | 475.870 | 254.683 | 1.87× |

The generator re-expanded all four residuals exactly to the original-integral
expressions. The maximum absolute component differences on the benchmark
inputs were 3.6e-15 at 19 virtual orbitals and 8.5e-15 at 53. The regression
suite also covered independent complex multipliers, coincident doubles
pairs, empty orbital spaces, and noncontiguous mixed-precision inputs.

Memory was measured separately for each side and implementation, using a
fresh process for each measurement. After constructing and warming the
inputs, the script reset the Linux resident-memory high-water mark, then
measured one call while retaining its result. Peak RSS includes the resident
inputs and any allocator state retained after warm-up. The increase is
relative to RSS immediately before the measured call.

| Occupied | Virtual | Residual | Expanded peak (MiB) | Optimized peak (MiB) | Expanded increase (MiB) | Optimized increase (MiB) |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 5 | 19 | Right | 56.40 | 56.76 | 0.00 | 0.00 |
| 5 | 19 | Left | 57.31 | 57.25 | 0.00 | 0.00 |
| 5 | 53 | Right | 356.28 | 361.74 | 120.40 | 120.41 |
| 5 | 53 | Left | 357.82 | 361.13 | 120.36 | 120.34 |

At 53 virtual orbitals, peak RSS rose by 5.46 MiB on the right and 3.31 MiB
on the left. The increase during a warm call stayed near 120 MiB for both
paths. That size is consistent with packing a complex128 four-virtual block
with 53 orbitals along each axis.

Run the comparison from the repository root with `scipy-1.18.0` active.
Each command emits timings or memory counters as JSON.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for nvir in 19 53; do
    taskset -c 0 python -m dev.benchmark_closed_shell_ccsd_residuals \
        --nocc 5 --nvir "$nvir"
    for call in rhs_t_reference rhs_t_optimized rhs_l_reference rhs_l_optimized; do
        taskset -c 0 python -m dev.benchmark_closed_shell_ccsd_residuals \
            --nocc 5 --nvir "$nvir" --memory "$call"
    done
done
```

## Legacy RCCSD comparison

The three implementations were timed in the same process on identical seeded
complex128 tensors. Each timed call evaluates singles and doubles for one
side. The legacy adapter passes the same right amplitudes directly and uses
transpose views for the occupied-first multiplier inputs and outputs. The
legacy timings include both public rank calls and their intermediate builds.

The legacy checkout was `df7178b3` in the neighboring `coupled-cluster`
repository. Its tracked residual change adds a comment to `rhs_t.py`.
All four residual components were checked against the expanded reference
before timing. The maximum absolute difference across the two sizes was
8.5e-15 for the optimized path and 9.5e-15 for the legacy path.

The measurements used one hardware thread on CPU 0 and one OpenBLAS thread
in the same `scipy-1.18.0` environment. The CPU governor was `powersave`
with energy preference `balance_power`. The table reports median
milliseconds per call over twelve repeats after two warm-up calls, rotating
through the six timed operations. The tensors use the two water-sized
orbital spaces from the earlier comparison.

| Occupied | Virtual | Residual | Expanded (ms) | Optimized (ms) | Legacy (ms) |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 5 | 19 | Right | 31.475 | 11.202 | 15.292 |
| 5 | 19 | Left | 48.441 | 18.609 | 35.875 |
| 5 | 53 | Right | 517.769 | 235.836 | 219.351 |
| 5 | 53 | Left | 778.390 | 404.833 | 978.928 |

At 19 virtual orbitals, the optimized path is 1.37× faster on the right
and 1.93× faster on the left than legacy. At 53 virtual orbitals, legacy takes
7.0% less time on the right and the optimized path is 2.42× faster on the
left. The legacy right doubles routine combines `T2` and the product of
two `T1` amplitudes before applying the bare four-virtual block. The
optimized path applies that block to each contribution separately. On the
left, the legacy routine builds the full `Hvvvo` intermediate, while the
optimized path contracts its terms directly into the singles residual.

Run the three-way comparison from the repository root with `scipy-1.18.0`
active. The command reports the source files it imported, the numerical
differences, and each timed sample.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
legacy_repo=../coupled-cluster
git -C "$legacy_repo" rev-parse HEAD
for nvir in 19 53; do
    taskset -c 0 python -m dev.benchmark_closed_shell_ccsd_residuals \
        --nocc 5 --nvir "$nvir" --repeats 12 --legacy-root "$legacy_repo"
done
```
