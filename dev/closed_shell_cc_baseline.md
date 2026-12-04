# Closed-shell CCS, CCD, and CCSD baseline

The kernels use the original spatial Fock matrix and two-electron integrals.
The CCSD residuals use explicit singles contractions. The timings cover both
residual calls and the full spin-summed densities.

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
        python -m dev.benchmark_closed_shell_cc --nocc 5 --nvir "$nvir"
done
```

For CCSD with 5 occupied and 53 virtual orbitals, the shape-only operation
estimates from `opt_einsum` assign 28% of the right-side work to repeated
contractions of `u[o,o,v,v]` with two right doubles amplitudes. They assign
42% of the left-side work to contractions of the same block with a right
doubles amplitude and a doubles multiplier. The bare four-virtual ladder
is the largest individual contraction on both sides.
