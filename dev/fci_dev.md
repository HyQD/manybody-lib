# Full configuration interaction development plan

## Scope and ownership

Add a reusable determinant-based FCI backend to `manybody-lib` for
spin-free Hermitian Hamiltonians in orthonormal spatial orbitals. Support
real and complex CI coefficients and integrals from the first version.
The same kernels should accept projected working-orbital integrals from a
Gaussian basis or a pseudospectral grid.

`manybody-lib` owns the determinant space, signed excitation links,
Hamiltonian action and diagonal, RDMs, and spin diagnostics. FRENKEL owns
the stationary eigensolver interface, root selection, CASSCF orbital
optimization, and real-time propagation. PySCF serves as an optional
validation reference for the kernels.

FRENKEL's grid Milestone 3 can proceed independently. Its He
CASSCF(2,5) benchmark needs four CI configurations in the $2s+1p$,
${}^1S$ space. Adapt the independent two-electron radial solver
already exercised for $4s+2p$. It should construct its own CI matrix
and optimize the radial subspaces independently of the production CID
kernels. Compare energies, physical RDMs in a common frame, weighted
orbital orthogonality, angular symmetry, and the raw CI and orbital
residuals. Retain the $4s+2p$ case as an additional test of weak
occupations and orbital stability.

## 1. Define the determinant space and integral interface

Use separate occupation strings for fixed $N_\alpha$ and
$N_\beta$ in $M$ spatial orbitals. Store coefficients as a
two-dimensional array $C_{I_\alpha I_\beta}$ of shape
$\binom{M}{N_\alpha}\times\binom{M}{N_\beta}$. Specify a deterministic
string order and a fermionic phase convention. Cover unequal spin
populations and sectors with an empty spin string.

Use bare one-electron integrals $h_{pq}$ and non-antisymmetrized
physicists' integrals $u_{pqrs}=\langle pq|r_{12}^{-1}|rs\rangle$.
With complex spatial orbitals, preserve
$u_{pqrs}=u_{qpsr}=\overline{u_{rspq}}$. Use ordered orbital pairs
in the general kernel. Keep determinant-space metadata independent of
the integral arrays so the same links can serve successive orbital
frames or time-dependent Hamiltonians.

Place the kernels in the dedicated `manybody_lib/fci/` package alongside
`configuration_interaction/`. Keep the determinant and contraction code
self-contained, with separate `sigma_vectors.py`, `one_rdm.py`, and
`two_rdm.py` modules and shared occupation-string and excitation-link code.

The determinant and integral interfaces are available in
`manybody_lib.fci`. `DeterminantSpace(norb, nalpha, nbeta)` gives the
coefficient shape, and `space.alpha` and `space.beta` enumerate their
respective string sectors. Bit $p$ represents the occupation of spatial
orbital $p$, with masks ordered by increasing integer value. Each
sector's `address(mask)` gives the zero-based index in that ordering
without generating the full string table. The vacuum string is mask
zero and has address zero.

In the written creation-operator product, the $\alpha$ operators
precede the $\beta$ operators and the spatial indices increase within
each spin. To map this ket to the interleaved determinant oracle,
multiply by $(-1)^\nu$, where
$\nu=\#\{(p,q):p\in I_\alpha,\ q\in I_\beta,\ q<p\}$.
`space.validate_coefficients(C)` checks the spin axes and preserves
the numeric dtype. `FCIIntegrals(h, u)` holds ordered-pair bare
integrals as read-only views and checks finiteness and both complex
symmetries of $u$, along with Hermiticity of $h$.
[Determinant interface](../manybody_lib/fci/determinants.py) ·
[Integral interface](../manybody_lib/fci/integrals.py) ·
[Interface regressions](../tests/fci/test_space.py)

## 2. Implement the matrix-free Hamiltonian action and diagonal

Cache the target string address and sign for each allowed substitution
$a^\dagger_{p\sigma}a_{q\sigma}$, including the occupied diagonal
terms. The alpha substitutions act along the rows of $C$ and the
beta substitutions along its columns. Use the spin-free operators

$$
E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma},
\qquad
e_{pqrs}=E_{pr}E_{qs}-\delta_{rq}E_{ps}
$$

to apply

$$
H=\sum_{pq} h_{pq}E_{pq}+\frac12\sum_{pqrs}u_{pqrs}e_{pqrs}.
$$

Start with a transparent contraction path and block the orbital-pair
indices to bound scratch memory. Measure determinant-space setup,
Hamiltonian application, and workspace separately before optimizing the
contractions. Compute the exact determinant diagonal for the stationary
driver's initial guesses and Davidson preconditioner.

Check the action and diagonal against the existing explicit-spin
determinant oracle on tiny spaces. Account for the phase mapping between
the production string ordering and the oracle's spin-orbital ordering.

### Implemented interface

Build `links = ExcitationLinks(space)` once for a determinant space and
reuse it in `compute_sigma(links, integrals, C, block_size=8)`.
The link arrays group signed source and target addresses by ordered pair
and share storage between identical spin sectors. The action evaluates
$E_{qs}C$, contracts with $u_{pqrs}/2$, and applies $E_{pr}$.
The one-body part includes the correction $-\tfrac12\sum_q u_{pqqs}$.
$C$ and $HC$ use the same alpha-by-beta layout.

`compute_diagonal(space, integrals)` returns the electronic determinant
diagonal in that layout. It sums the one-electron terms, same-spin
Coulomb minus exchange, and opposite-spin Coulomb terms directly from
the occupations. The regressions apply explicit interleaved spin-orbital
creation and annihilation operators to check the link signs, action, and
diagonal in real and complex cases.
[Excitation links](../manybody_lib/fci/excitation_links.py) ·
[Action and diagonal](../manybody_lib/fci/sigma_vectors.py) ·
[Determinant-oracle tests](../tests/fci/test_sigma_vectors.py)

### Initial performance measurements

The timings are medians of five calls in the `scipy-1.18.0` environment
with one BLAS thread pinned to a P-core of an i5-13420H. Input generation
is outside the timed calls. The complex benchmark uses complex
coefficients and integrals from a complex unitary orbital rotation.
The workspace column reports peak traced memory above retained
allocations for one action. It covers Python and NumPy allocations
and can omit native BLAS workspace.

| Spatial orbitals | $N_\alpha,N_\beta$ | Determinants | Retained link bytes | Link setup (ms) | Diagonal (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3, 2 | 1,568 | 24,840 | 0.81 | 0.16 |
| 10 | 3, 3 | 14,400 | 49,768 | 1.67–1.69 | 0.24–0.29 |

| Orbitals | Pair block size | Real action (ms) | Complex action (ms) | Real workspace (MiB) | Complex workspace (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 9.5 | 11.2 | 0.216 | 0.426 |
| 10 | 2 | 177.4 | 295.8 | 0.578 | 1.150 |
| 10 | 8 | 56.7 | 99.1 | 1.897 | 3.788 |
| 10 | 32 | 29.7 | 58.0 | 7.178 | 14.350 |

The two coefficient buffers each hold up to one pair block of
determinant vectors. Larger blocks reduce the number of contraction
tiles and use more memory. The default block width is eight.
[Benchmark script](benchmark_fci_action.py)

~~~bash
conda activate scipy-1.18.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
    taskset -c 6 python dev/benchmark_fci_action.py
~~~

## 3. Implement the 1-RDM, 2-RDM, and spin diagnostics

Use the same substitution links and the creation-first, spin-summed
conventions

$$
\gamma^q_p=\langle C|E_{pq}|C\rangle,
\qquad
\Gamma^{rs}_{pq}=\langle C|e_{pqrs}|C\rangle .
$$

Conjugate the bra and return the RDMs with the input state's norm.
Reuse the substitution actions to obtain 2-RDM elements through
$\langle E_{rp}C|E_{qs}C\rangle-\delta_{rq}\gamma^s_p$, blocking
the intermediates as needed. Provide $\langle S^2\rangle$ for
diagnostics and root selection. The chosen
$M_S=(N_\alpha-N_\beta)/2$ sector can contain several total spins.

### Implemented interface

`compute_one_rdm(links, C)` returns `gamma[p, q]`.
`compute_two_rdm(links, C, block_size=8)` returns `Gamma[p, q, r, s]`.
The traces are $N\langle C|C\rangle$ and $N(N-1)\langle C|C\rangle$,
and $\sum_q\Gamma^{rq}_{pq}=(N-1)\gamma^r_p$. The 2-RDM evaluates the
substitution-vector overlaps in pair blocks and obtains the other
off-diagonal tiles by Hermitian conjugation. The two coefficient
buffers each hold up to one block of determinant vectors.

`compute_spin_square(links, C)` returns the normalized spin expectation
in units of $\hbar^2$. The spin-ladder identity reduces it to

$$
\frac{\langle C|S^2|C\rangle}{\langle C|C\rangle}
= M_S^2+\frac{N}{2}
-\frac{\sum_{pq}\langle C|E^\alpha_{pq}E^\beta_{qp}|C\rangle}
       {\langle C|C\rangle},
\qquad E^\sigma_{pq}=a^\dagger_{p\sigma}a_{q\sigma}.
$$

The exchange term contracts the existing alpha and beta links. The
normalized spin expectation requires a nonzero state. Regression tests
compare density elements with explicit-spin operator applications and
check the spin expectation through explicit spin-ladder norms. They
also check RDM traces, contraction, and energy reconstruction with
complex integrals and unnormalized complex coefficients.
[1-RDM](../manybody_lib/fci/one_rdm.py) ·
[2-RDM](../manybody_lib/fci/two_rdm.py) ·
[Spin diagnostic](../manybody_lib/fci/spin.py) ·
[Density and spin regressions](../tests/fci/test_rdms.py)

## 4. Validate the kernels on real and complex problems

- Compare individual Hamiltonian actions, diagonals, and RDM elements
  with the determinant oracle. Cover complex trial vectors with real
  integrals as well as genuinely complex one- and two-electron integrals.
- Compare real-integral eigenvalues and RDMs with PySCF after converting
  its integral and RDM index orders. Use the independent dense oracle
  for complex RDM comparisons.
- Check Hermiticity, the traces $N\langle C|C\rangle$ and
  $N(N-1)\langle C|C\rangle$, the 2-RDM contraction to the 1-RDM,
  and energy reconstruction from the RDMs. Verify spectral invariance
  and transform the RDMs back to a common frame after a complex unitary
  rotation of the orbitals.
- Use He for the two-electron singlet limit, a reduced Be active space
  for same-spin excitations and multiple spin sectors, and a small
  unequal-spin sector to exercise distinct alpha and beta string spaces.

### Validation results

The real-integral tests use PySCF 2.14.0 with cc-pVDZ RHF orbitals.
He uses the complete five-orbital basis. Be retains the two occupied
orbitals and three lowest virtual orbitals, with all four electrons
active. The table gives the lowest electronic energy in each sector.

| Case | $(N_\alpha,N_\beta)$ | Determinants | Energy ($E_h$) | $\langle S^2\rangle/\hbar^2$ |
| --- | ---: | ---: | ---: | ---: |
| He, full cc-pVDZ | (1, 1) | 25 | −2.88759483109094 | 0 |
| Be, five-orbital span | (2, 2) | 100 | −14.5951673343632 | 0 |
| Be, same span | (3, 1) | 50 | −14.4836866965901 | 2 |

Across the four lowest roots of each sector, the largest eigenvalue
discrepancy was $2.9\times10^{-14}\,E_h$ and the largest determinant
diagonal discrepancy was $3.6\times10^{-15}\,E_h$. For the property
comparison, both codes evaluate the same PySCF eigenvectors after
mapping the occupation addresses and converting the integral and RDM
index orders. This keeps the comparison well-defined within degenerate
eigenspaces. The maximum elementwise error was $6.7\times10^{-16}$
for each RDM, and the maximum spin-square error was $1.8\times10^{-15}$.
[PySCF integration tests](../tests/fci/test_pyscf_fci.py)

The complex tests use four spatial orbitals with $(2,1)$ and $(2,2)$
spin populations. An independent determinant transformation built
from occupied minors of a complex unitary rotation verifies the
Hamiltonian action, spectrum, and physical RDMs in a common frame.
The rotated Hamiltonians and RDMs are also compared with the
explicit-spin oracle. The largest spectral shift was
$4.3\times10^{-14}\,E_h$, and the maximum elementwise common-frame
errors were $6.7\times10^{-16}$ for the 1-RDM and $1.2\times10^{-15}$
for the 2-RDM. Existing oracle regressions also check RDM traces,
Hermiticity, contraction, and energy reconstruction for complex
coefficients with their original normalization.
[Complex orbital covariance tests](../tests/fci/test_orbital_covariance.py) ·
[RDM identities](../tests/fci/test_rdms.py)

Run the validation from the repository root with the development
environment active. The PySCF comparison is skipped when PySCF is
unavailable.

~~~bash
conda activate scipy-1.18.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
    python -m pytest -q tests/fci
~~~

## 5. Integrate the stationary driver in FRENKEL

Use dense Hermitian diagonalization for tiny spaces and the existing
matrix-free Davidson adapter for larger spaces. Use the determinant
diagonal for preconditioning and verify the converged eigenpairs with
the physical residual $\|HC-EC\|$ and spin diagnostics. Keep the
electronic eigenvalue and nuclear repulsion separate.

Validate fixed-orbital calculations with both GTO and projected-grid
integrals before using FCI as the inner solve in a general CASSCF
optimizer. Compare the general optimizer with the independent He
reference and retain that reference for regression tests.

## Compiled FCI gathers and scatters

`NumbaFCIHamiltonian` reuses excitation links and compiles the determinant
gathers and scatters while keeping NumPy matrix multiplication. The serial
backend is used by default on this class. Pass `parallel=True` to use Numba's
CPU threading layer. Each scatter worker owns complete determinant rows,
which permits alpha and beta updates without a shared output reduction.

Use `real_orbitals=True` to pack real orbital pairs independently of
`exchange_symmetric=True`, which packs transpose-symmetric string
intermediates. Ordered orbital pairs support complex integrals.
The existing NumPy actions provide reference results.

The laptop benchmark used LiH/aug-cc-pVDZ at 3.015 bohr with 32 spatial
orbitals, 246,016 determinants and 123,256 packed string entries.
All real runs used the same orbital integrals and a normalized symmetric
trial matrix. With orbital-pair block size 64, the medians of three warm
applications in performance mode were:

| P-cores | NumPy | Serial Numba loops | OpenMP Numba loops |
| ---: | ---: | ---: | ---: |
| 1 | 2.38 s | 1.91 s | 1.77 s |
| 2 | 2.30 s | 1.53 s | 1.51 s |
| 4 | 2.01 s | 1.27 s | 1.26 s |

The BLAS thread budget matched the core count in every column. Numba
and BLAS use that budget in separate phases. Four-core process peak RSS
was 191 MiB for NumPy, 290 MiB for serial Numba and 291 MiB for OpenMP.
These figures include the JIT runtime and loaded code in the Numba
processes. The compiled paths retain the same two orbital-pair buffers
and cache their destination link tables.

A complex unitary rotation of the same spatial basis, combined with
complex coefficients, gave four-core warm medians of 11.13 s for
NumPy, 9.88 s for serial Numba and 9.76 s for OpenMP. Corresponding
peak RSS values were 325, 424 and 424 MiB. All actions matched the
NumPy reference within `2.8e-17` elementwise across the two cases.
Use `--orbital-case complex` and separate sample and reference files
to reproduce the complex comparison.

From the repository root, run the benchmark in the development
environment. Generate the shared sample on one core before changing
thread counts to keep the RHF basis identical. The example CPU numbers
select one hardware thread per P-core on the benchmark laptop.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 2 \
    python dev/benchmark_fci_lih_numba.py --backend numpy --sample /tmp/lih-fci-real.npz \
    --save-action /tmp/lih-fci-reference.npy

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 NUMBA_THREADING_LAYER=omp \
    PYTHONPATH=. taskset -c 0,2,4,6 python dev/benchmark_fci_lih_numba.py \
    --backend openmp --sample /tmp/lih-fci-real.npz --compare-action /tmp/lih-fci-reference.npy
```

[Compiled action](../manybody_lib/fci/sigma_vectors_numba.py) ·
[Benchmark](benchmark_fci_lih_numba.py) ·
[Regression tests](../tests/fci/test_numba_fci_hamiltonian.py)

## References

- [FRENKEL project plan and library boundaries](https://github.com/HyQD/FRENKEL/blob/main/dev/project_plan.md)
- [Explicit-spin determinant oracle](../tests/symbolic/closed_shell/determinant_oracle.py)
- [Knowles and Handy, A new determinant-based full configuration interaction method (1984)](https://doi.org/10.1016/0009-2614(84)85513-X)
- [Olsen, Roos, Jørgensen, and Jensen, Determinant based configuration interaction algorithms for complete and restricted configuration interaction spaces (1988)](https://doi.org/10.1063/1.455063)
- [PySCF occupation strings and excitation links](https://pyscf.org/_modules/pyscf/fci/cistring.html)
