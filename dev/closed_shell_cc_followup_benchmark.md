# Closed-shell residual optimization follow-up

Step 6 tested compiled pair-sector preparation, fused accumulation, and
a tiled density-fitted particle–particle ladder. Timings use the
`scipy-1.18.0` environment on the laptop in performance mode.
Four-core runs pin CPUs `0,2,4,6`. The one-core runs pin CPU `0`.

## Compiled pair-sector preparation

The Numba prototype fills the same symmetric and antisymmetric matrices
as the NumPy gather-based implementation. It parallelizes over output
rows and retains the normal exchange-symmetry check and snapshot
construction. The preparation columns include the whole snapshot.
Cold compilation and a small exact comparison are timed separately.

| Size | P-cores | NumPy prep (s) | Compiled prep (s) | Cold JIT and small check (s) |
| --- | --- | --- | --- | --- |
| 5 × 53 | 4 | 0.101 | 0.047 | 0.388 |
| 5 × 87 | 4 | 0.658 | 0.256 | 0.391 |
| 5 × 115 | 1 | 2.085 | 0.931 | 0.438 |
| 5 × 115 | 4 | 1.979 | 0.715 | 0.393 |

The moving-stage proxy changes the Fock matrix, amplitudes, and one
virtual integral. Each residual-pair timing includes building the
snapshot from the supplied dense integrals. Medians use five interleaved
evaluations.

| Size | Method | Dense GEMM (s) | NumPy pair sectors (s) | Compiled pair sectors (s) |
| --- | --- | --- | --- | --- |
| 5 × 53 | RCCD | 0.066 | 0.133 | 0.079 |
| 5 × 53 | RCCSD | 0.142 | 0.208 | 0.156 |
| 5 × 87 | RCCD | 0.426 | 0.810 | 0.411 |
| 5 × 87 | RCCSD | 0.751 | 1.147 | 0.743 |

At 5 × 87, the faster rebuild brought the pair-sector path within a
few percent of prepared dense GEMM. At 5 × 53, prepared dense GEMM gave
the shortest complete stage. The largest absolute residual difference
from the dense reference was 3.43e-16. Both preparation modes
peaked at about 6.36 GiB at 5 × 115, with the original dense tensor
retained in the benchmark process.

## Full-pair accumulation

These RCCSD runs reuse a prepared pair-sector snapshot with complex
integrals. NumPy uses direct addition or subtraction for unit
coefficients and stage-local scratch for other coefficients. The
Numba variant fuses scaled updates and the simultaneous pair-exchange
merge for large rank-four arrays. Each reported pair time is the
median of four interleaved evaluations after warming both input
stages. The update times come from separate instrumented calls.

| Size | Accumulation | Pair (s) | Profiled updates (s) | Peak (GiB) |
| --- | --- | --- | --- | --- |
| 5 × 87 | Production | 0.493 | 0.042 | 2.049 |
| 5 × 87 | NumPy in-place | 0.488 | 0.028 | 2.049 |
| 5 × 87 | Numba fused | 0.478 | 0.030 | 2.049 |
| 16 × 87 | Production | 5.948 | 0.739 | 3.818 |
| 16 × 87 | NumPy in-place | 5.725 | 0.449 | 3.934 |
| 16 × 87 | Numba fused | 5.736 | 0.428 | 3.818 |

All accumulation variants produced identical residuals at both
stages. The full-pair improvement from accumulation alone remained
about 4% at 16 × 87. The resident
memory figures include the input arrays, prepared snapshot, and
benchmark process.

### Remaining packing

The runtime trace checks the actual inputs and axis permutations of
NumPy-backed `tensordot` calls. A reshape that fails with `copy=False`
would require a copy. It accounts for 5.06 GiB
of cumulative forced copies per 16 × 87 residual pair, including
1.88 GiB for the prepared `u_ovvv` block.
This is traffic across repeated calls. BLAS-internal packing is
outside that count, and the arrays need not be live simultaneously.

| Integral block | Axes before reshape | Copies per residual pair |
| --- | --- | --- |
| u_ovvv | (0, 1, 3, 2) | 5 |
| u_ovvv | (3, 0, 1, 2) | 2 |
| u_ovvv | (2, 0, 1, 3) | 2 |
| u_ovvv | (0, 2, 3, 1) | 2 |
| u_ovvv | (1, 0, 2, 3) | 1 |

## Exact-integral layout reuse

The optional `PreparedResidualIntegrals(..., pack_ovvv=True)` snapshot
stores the `(0,1,3,2)` layout alongside the standard block. A view
restores the original logical axes for the RCCSD terms that use this
layout. The cache adds 50.2 MiB at 5 × 87 and 160.8 MiB at 16 × 87.
The factored RCCD schedule has no `u_ovvv` terms.

Both variants use the exact pair-sector ladder and complex128 arrays.
The molecular case uses conventional all-electron H₂O/aug-cc-pVTZ and
complex orbital phases. A separate synthetic case increases the occupied
dimension to 16 at the same virtual dimension. The fixed case reuses
the prepared snapshot with changing amplitudes. The rebuilt case
changes the input integrals between stages and times snapshot
construction plus the entire joint residual pair. AO-to-MO
transformation is outside this timing. Variants are interleaved on four
P-cores, with eight samples per variant for water and four for the
synthetic case.

| Case | Method | Fixed stock → cached (s) | Rebuilt stock → cached (s) | Preparation alone stock → cached (s) |
| --- | --- | ---: | ---: | ---: |
| H₂O, 5 × 87 | RCCD | 0.137 → 0.132 | 0.768 → 0.768 | 0.630 → 0.633 |
| H₂O, 5 × 87 | RCCSD | 0.452 → 0.419 | 1.112 → 1.077 | 0.641 → 0.653 |
| Synthetic, 16 × 87 | RCCD | 2.727 → 2.724 | 3.481 → 4.020 | 0.728 → 0.726 |
| Synthetic, 16 × 87 | RCCSD | 6.124 → 6.001 | 7.689 → 6.753 | 0.736 → 0.761 |
| Synthetic, 16 × 87, repeat | RCCSD | 6.205 → 6.346 | 6.849 → 6.781 | 0.736 → 0.759 |

At 16 × 87, the cache eliminated all five targeted reshape copies, or
about 804 MiB of cumulative traffic per RCCSD pair. Total forced reshape
copies fell from 5.06 GiB to 4.28 GiB. The persistent snapshot grew by
one block, and rebuilding incurs one copy of that block per stage.
The H₂O RCCSD median fell by 7.5% with a fixed snapshot and by 3.1%
with rebuilding included. At 16 × 87 the timing ranges overlapped and
the fixed-snapshot speedup reversed on repetition. The cache remains
opt-in. All cached and stock benchmark residuals were bit-for-bit equal.

## Exact AO-to-MO preparation

`PreparedResidualIntegrals.from_ao(eri_ao, coefficients, nocc)`
takes a dense, chemist-order AO tensor and occupied-first MO coefficients.
It forms the physicist-order integrals

$$
u_{pqrs} = \sum_{\mu\nu\lambda\sigma}
 C^*_{\mu p} C_{\nu r} C^*_{\lambda q} C_{\sigma s}
 (\mu\nu|\lambda\sigma).
$$

Each slab over the first MO index fills the mixed occupied–virtual
blocks and the corresponding rows of the symmetric and antisymmetric
particle–particle matrices. The default slab contains up to four
first-index orbitals. With real AO integrals and complex coefficients,
the first transform uses separate real products for the two coefficient
components. The resident AO input stays real. The constructor works
with NumPy arrays independently of the source of the AO integrals.

The benchmark uses exact all-electron water integrals and shares the
same complex-rotated RHF coefficients and Fock matrix between processes.
Both paths use the same slab transformation and final pair-sector
representation. The dense baseline retains the complete complex MO
tensor until the prepared snapshot has been built. Times and peak RSS
are medians of three preparations on four P-cores, starting with the
real AO tensor resident. AO integral generation and RHF are outside
these measurements.

| Water basis | Occupied × virtual | Preparation dense → direct (s) | Peak RSS dense → direct (GiB) |
| --- | ---: | ---: | ---: |
| cc-pVDZ | 5 × 19 | 0.0100 → 0.0092 | 0.127 → 0.120 |
| aug-cc-pVTZ | 5 × 87 | 3.86 → 3.39 | 2.47 → 1.48 |

For aug-cc-pVTZ, the direct path reduced peak RSS by about 40%. The
resident real AO tensor occupied 547 MiB and either prepared snapshot
occupied 656 MiB. A same-process comparison supplied both paths with
the identical AO array, coefficients, Fock matrix, and amplitudes.
The largest RCCD/RCCSD residual difference was
$6.84 \times 10^{-12}$, with relative two-norm errors below
$8 \times 10^{-13}$. The corresponding maximum difference at
cc-pVDZ was $1.75 \times 10^{-15}$.

## Exact-integral molecular scaling

All-electron H₂O uses the same geometry and four pinned P-cores as
above. The direct path retains a dense real AO tensor, builds complex
MO pair sectors in four-orbital slabs, and keeps one prepared snapshot
live. The optional extra `u_ovvv` layout is disabled for this sweep.
The warm timings reuse a snapshot. Each moving stage starts with a new
complex occupied–virtual rotation, evaluates the reference Fock
matrix in that basis, prepares a fresh snapshot, and evaluates a right
and left residual pair. AO generation is a separate, one-time cost
at fixed geometry. The timings cover integral and amplitude residual
work within a stage.

The AO Fock matrix was checked against the Coulomb and exchange
contractions of the transformed mixed blocks at each stage. Complex
amplitudes use the benchmark's seeded pair-symmetric inputs. Setup
statistics and each timed phase record process peak RSS and swap.
Moving-stage medians use three samples for the two smaller basis sets
and two for the mixed basis sets. Warm-pair medians use five and four
samples, respectively.

| Water basis | Occupied × virtual | Peak RSS (GiB) | AO generation (s) | Snapshot (s) | Warm RCCD / RCCSD (s) | Moving RCCD / RCCSD (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aug-cc-pVTZ | 5 × 87 | 1.48 | 0.184 | 3.292 | 0.151 / 0.468 | 3.523 / 3.863 |
| cc-pVQZ | 5 × 110 | 3.28 | 0.459 | 9.367 | 0.379 / 1.013 | 9.988 / 10.673 |
| O aug-cc-pVQZ, H cc-pVQZ | 5 × 135 | 6.81 | 0.873 | 23.596 | 0.740 / 1.912 | 24.844 / 26.091 |
| O cc-pVQZ, H aug-cc-pVQZ | 5 × 142 | 8.18 | 1.025 | 32.437 | 0.891 / 3.587 | 33.964 / 36.536 |

The benchmark process reported zero swap at every recorded phase. A
system-wide counter sampled during the 147-orbital run recorded about
690 MiB of host page-outs. The 140-orbital run started with 11.89 GiB
available and recorded zero system-wide page-outs, compared with
10.88 GiB available at the start of the 147-orbital run. These counters
include other processes. At 147 orbitals the snapshot rebuild took
about 89% of the moving RCCSD stage. The largest absolute difference
between the AO-build and MO-block Fock matrices was
$2.04 \times 10^{-11}$ across the sweep.

For $N$ spatial orbitals and $v$ virtual orbitals, resident storage
before work arrays is $8N^4$ bytes for the real AO tensor,
$16(N^4-v^4)$ bytes for the complex mixed blocks, and
$8(v^4+v^2)$ bytes for both complex pair sectors. Fully augmented
cc-pVQZ has 172 spatial orbitals and a storage floor of 13.77 GiB.
cc-pV5Z has 201 orbitals and a floor of 25.49 GiB. The first exceeds
the available memory in the benchmark session, and the second exceeds
the laptop's installed RAM. These two sizes were evaluated by shape
only. The timing driver checks the storage floor, an estimate for slab
work arrays, and a 1 GiB reserve before starting an in-memory run. This
model puts the upper bound near 155 orbitals at the memory availability
of the 147-orbital run.

## Tiled density-fitted ladder

The pilot uses all-electron water and real AO density-fitting factors
from PySCF's MP2 fitting basis. The water geometry is O at the origin
and H at `(0, ±1.43048, 1.10715)` bohr. Both paths use the same
factors and independent complex right and left amplitudes. Prescribed
complex unitary occupied–virtual rotations give

$$
B^P_{ac} = (C^\dagger B^P_{\mathrm{AO}} C)_{ac},
\qquad
u_{abcd} = \sum_P B^P_{ac} B^P_{bd}.
$$

Each tile covers four values of the free virtual index. Its contribution
is used for both right and left ladder actions. The left result uses
the algebraic transpose. Across cc-pVDZ, cc-pVTZ, and aug-cc-pVTZ, both
tiled actions agreed with dense reconstruction from the same factors
within 7.08e-17.

| Basis | Size | Auxiliary functions | Orbitals | Dense (s) | Tiled (s) | Dense peak (GiB) | Tiled peak (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cc-pvtz | 5 × 53 | 141 | Fixed | 0.020 | 0.104 | 0.265 | 0.156 |
| cc-pvtz | 5 × 53 | 141 | Moving | 0.086 | 0.109 | 0.264 | 0.155 |
| aug-cc-pvtz | 5 × 87 | 198 | Fixed | 0.160 | 0.847 | 1.029 | 0.274 |
| aug-cc-pvtz | 5 × 87 | 198 | Moving | 0.879 | 0.885 | 1.076 | 0.271 |

Each timing is the median of five **bare ladder pairs**, measured in
separate processes for the dense and tiled variants. In the fixed
runs, the dense path reuses its reconstructed operator and the tiled
path rebuilds each tile on every evaluation. Peak RSS is measured
during evaluation, with the real AO factors still in memory. In the
moving runs both paths transform the factors at each stage, and the
times include dense reconstruction or tile building.

At aug-cc-pVTZ, the two moving timing ranges overlap, with about
four times lower peak RSS for tiling. The fixed-orbital result favors
keeping the reconstructed operator resident when memory is available.
One-time fixed setup for aug-cc-pVTZ was about 0.69 s for the dense
operator and 0.02 s for the tiled path.

## Reproduce

Run from the repository root in `scipy-1.18.0`.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_pair_setup \
    --nocc 5 --nvir 87 --repeats 5

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_accumulation \
    --nocc 16 --nvir 87 --repeats 4

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_df_ladder \
    --basis aug-cc-pvtz --variant tiled --tile 4 --moving --repeats 5

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ovvv \
    --basis aug-cc-pvtz --repeats 8

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ovvv \
    --nocc 16 --nvir 87 --repeats 4

for variant in dense direct; do
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
        taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ao \
        --variant "$variant" --basis aug-cc-pvtz \
        --orbitals /tmp/water-aug-cc-pvtz-orbitals.npz \
        --residuals "/tmp/water-aug-cc-pvtz-$variant.npz"
done

for basis in aug-cc-pvtz cc-pvqz; do
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
        taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ao_scaling \
        --basis "$basis"
done

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ao_scaling \
    --basis aug-cc-pvqz --oxygen-basis cc-pvqz --repeats 2 --warm-repeats 4

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    taskset -c 0,2,4,6 python -m dev.benchmark_closed_shell_cc_ao_scaling \
    --basis cc-pvqz --oxygen-basis aug-cc-pvqz --repeats 2 --warm-repeats 4
```

Add `--prepare-only` to isolate the packing stage or
`--packing-only` to trace reshape copies in a single RCCSD pair.
The DF driver also accepts `--variant dense` and `--variant check`.
For the integral layout driver, use `--method rccsd --trace-packing`
to count reshape copies with and without the cache. The 16 × 87 repeat
uses `--method rccsd` with the same timing arguments.
For the molecular scaling driver, `--estimate-only` reports the memory
model for an unmeasured basis set.

- [Optimization plan](closed_shell_cc_residual_optimization_plan.md)
- [Pair setup experiment](benchmark_closed_shell_cc_pair_setup.py)
- [Accumulation and packing trace experiment](benchmark_closed_shell_cc_accumulation.py)
- [Exact-integral layout benchmark](benchmark_closed_shell_cc_ovvv.py)
- [Exact AO-to-MO preparation benchmark](benchmark_closed_shell_cc_ao.py)
- [Exact-integral molecular scaling driver](benchmark_closed_shell_cc_ao_scaling.py)
- [Density-fitted ladder pilot](benchmark_closed_shell_cc_df_ladder.py)
- [Raw timings and accuracy checks](closed_shell_cc_followup_timings.jsonl)
