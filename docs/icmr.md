# Internally Contracted Multireference (ICMR) Correlation Methods

AutoQC provides native C++23, build-time-generated internally contracted multireference (ICMR) correlation methods supporting both **real scalar spin-free** and **complex relativistic spinor** Hamiltonians from a shared accepted `MCSCFResult` (or explicit MO integrals + CI reference):

- **NEVPT2** (`src/nevpt2/nevpt2.hpp`):
  - `SC-NEVPT2` (strongly contracted)
  - `FIC/PC-NEVPT2` (fully/partially internally contracted)
  - `QD-SC-NEVPT2` (quasi-degenerate strongly contracted: Hermitian Van Vleck default and distinct non-Hermitian Bloch effective Hamiltonian)
  - `MS-FIC-NEVPT2` (multistate FIC-NEVPT2: `SS-SR` and `MS-MR` contractions)
- **CASPT2** (`src/caspt2/caspt2.hpp`):
  - `SS-CASPT2`, `MS-CASPT2`, `XMS-CASPT2`
  - Contraction modes: `SS-SR` and `MS-MR`
  - Default **full generalized Fock** coupling (`full_fock = true`), plus optional class-diagonal `CASPT2-D` (`full_fock = false`)
  - Regularizers: unshifted default (`kNone`), real level shift (`kReal`), and Forsberg–Malmqvist imaginary shift (`kImaginary`), all with exact Hylleraas shift-corrected energies/effective Hamiltonians
  - Explicit IPEA (`ipea_shift = 0` default): `kSpinorDiagonal` (capacity-1 native spinor prescription matching `socutils`) and `kScalarOpenMolcas` (capacity-2 scalar spin-free prescription); nonzero IPEA emits an explicit warning and is never enabled silently
- **FIC-MRCISD (+Q)** (`src/mrci/mrci.hpp`):
  - Matrix-free single-root and multi-root variational `FIC-MRCISD` solved via AutoQC's native `DavidsonInto` (never materializes a global $N_{\text{IC}} \times N_{\text{IC}}$ Hamiltonian)
  - Reports raw variational energies (`variational_energies`), physical reference projector weights $c_0^2 = \|c_{\text{ref}}\|^2$ (`ref_weights`), relaxed reference energies (`relaxed_ref_energies`), standard Davidson `+Q` (`davidson_q_energies`), and renormalized Davidson `+Q_R` (`renormalized_q_energies`) in separate fields

---

## 1. Quick Start (C++23 SDK)

All three correlation methods compose directly from one accepted `HF` + `MCSCFResult` without manually constructing allocators, high-order RDMs, or MPI collectives:

```cpp
#include "caspt2/caspt2.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"

// Reuse one converged MCSCFResult across NEVPT2, CASPT2, and FIC-MRCISD:
const auto ne = NEVPT2(hf, casscf).Run(context, NEVPT2Options{
    .variant = NEVPT2Variant::kMSFIC_MSMR,
    .extra_frozen = 2,
});

const auto pt = CASPT2(hf, casscf).Run(context, CASPT2Options{
    .variant = CASPT2Variant::kXMS,
    .contraction = CASPT2Contraction::kMSMR,
    .full_fock = true,
    .extra_frozen = 2,
});

const auto ci = MRCI(hf, casscf).Run(context, MRCIOptions{
    .nroots = 2,
    .davidson_correction = true,
    .extra_frozen = 2,
});
```

### Grouped Subspace Models with Unchanged SA Fock

To run a restricted model space (e.g., Fluorine $^2P_{3/2}$ quartet `{0,1,2,3}` and $^2P_{1/2}$ doublet `{4,5}`) while keeping the **unchanged 6-state SA generalized Fock operator**, pass `model_subset` to `Run(...)`:

```cpp
constexpr std::array<std::size_t, 4> kQuartet{0, 1, 2, 3};
constexpr std::array<std::size_t, 2> kDoublet{4, 5};
const auto r4 = NEVPT2(hf, casscf).Run(context, opts, kQuartet);
const auto r2 = NEVPT2(hf, casscf).Run(context, opts, kDoublet);
```

See runnable single-file examples:
- `examples/icmr_o2_ss.cpp` — O2 / cc-pVDZ triplet CAS(8,6) single-state methods
- `examples/icmr_lif_ms.cpp` — LiF / aug-cc-pVDZ SA2 CAS(2,2) multistate methods
- `examples/icmr_f_spinor.cpp` — F atom (`cc-pVTZ-DK` X2C1e and `dyall-v3z` X2CAMF) spinor SA6 CAS(7e,16s) joint 6-root and 4+2 grouped models

---

## 2. Mathematical & Storage Conventions

### Orbital Partition and Integrals

Orbitals are partitioned as `[frozen | inactive (I) | active (A) | external (E)]` while strictly preserving the accepted MCSCF orbital frame, signs, and Kramers partner pairing.

- **Spinor representation** (`T = std::complex<double>`):
  - Antisymmetrized physicists' 2-electron integrals $v_{pqrs} = \langle pq \| rs \rangle = (pr|qs) - (ps|qr)$
  - Core-folded 1-body operator $f^{\text{core}}_{pq} = h_{pq} + \sum_{i \in I} v_{piqi}$
  - Generalized Fock $F_{pq} = f^{\text{core}}_{pq} + \sum_{u,v \in A} v_{puqv} \Gamma^{(1)}_{uv}$
- **Scalar spin-free representation** (`T = double`):
  - Real 8-fold symmetric chemists' 2-electron integrals $g_{pqrs} = (pq|rs)$
  - Core-folded 1-body operator $f^{\text{core}}_{pq} = h_{pq} + \sum_{i \in I} (2(pq|ii) - (pi|iq))$
  - Generalized Fock $F_{pq} = f^{\text{core}}_{pq} + \sum_{u,v \in A} \left((pq|uv) - \tfrac12 (pv|uq)\right) \Gamma^{(1)}_{uv}$

Demand-driven AO2MO (`ICIntegralDemand`) only materializes required ERI blocks:
- `kNEVPT2` / `kCASPT2`: at most 2 external indices (`n_ext <= 2`, no `AEEE`/`IEEE`/`EEEE`)
- `kMRCISDNoEEEE`: at most 3 external indices
- `kMRCISDFull`: includes `EEEE` subject to an explicit `eeee_memory_budget` preflight check

### Active-Space 0–4 RDMs and Exact Packed Spinor Layout

All active-space transition RDMs follow the unified convention:

$$\Gamma^{(k), IJ}_{p_1\cdots p_k; q_1\cdots q_k} = \langle \Psi_I | a^\dagger_{p_1} \cdots a^\dagger_{p_k} a_{q_k} \cdots a_{q_1} | \Psi_J \rangle \quad (\text{spinor})$$
$$\Gamma^{(k), IJ}_{p_1\cdots p_k; q_1\cdots q_k} = \langle \Psi_I | e_{p_1 q_1, \dots, p_k q_k} | \Psi_J \rangle \quad (\text{scalar spin-free})$$

with exact reverse-pair adjoint identity $\Gamma^{(k), JI} = (\Gamma^{(k), IJ})^\dagger$ (only upper-triangle pairs $I \le J$ are computed from CI vectors; reverse pairs $J > I$ use `MakeAdjoint`).

**Hard Spinor Packing Guarantee:** For complex spinor calculations, ranks $k = 2, 3, 4$ are computed directly by `CIPackedRDMFromDeterminantsInto<k>` in strict particle colexicographic order $\binom{n_A}{k} \times \binom{n_A}{k}$ and consumed directly by `WickContractionInput::Packed` without ever expanding a dense $n_A^{2k}$ tensor.

| System | Rank-4 Dense ($n_A^8$) | Rank-4 Packed ($\binom{n_A}{4}^2$) | Compression |
|---|---:|---:|---:|
| F CAS(7e, 16 spinors), 1 pair (`complex128`) | 64.00 GiB | 50.54 MiB | 1296.6× |
| F SA6, 21 unique upper-triangle pairs | 1.31 TiB (2.25 TiB full 36) | 1.04 GiB (streamed 1 pair at a time: 50.54 MiB peak) | 1296.6× |

`ICPrepareBundle` streams one `(I, J)` pair at a time into the active metric, Dyall, active Fock, and packed RHS buffers so peak spinor 4-RDM memory is $O(1)$ pairs.

### Build-Time Wick Code Generation

All ICMR contraction programs are generated ahead of time by `tools/wick_codegen.cpp` (`--icmr nevpt2|caspt2|mrcisd`) from the multireference Wick engine in `src/wick/multireference.hpp` and symbolic definitions in `src/ic/equations.hpp`, emitting:
- `generated/ic/nevpt2_kernels.hpp` (active metric, Dyall commutator, active Fock, and RHS for all 17 spinor / 27 scalar active blocks and 11 spinor / 12 scalar channels)
- `generated/ic/caspt2_kernels.hpp` (full-Fock off-diagonal action, max RDM rank 3)
- `generated/ic/mrcisd_kernels.hpp` (matrix-free `CoreNoEEEE` + `EEEE` ladder, max RDM rank 4)
- `generated/ic/icmr_manifest.txt` (reproducible build-time manifest recording outputs, binary steps, and CSE reuse)

Every generated equation enforces `MRMaxRDMRank(eq) <= 4` (and `<= 3` for RHS and CASPT2 off-diagonal Fock), and scalar `(+)` families algebraically verify equal-index vs distinct-index pair invariance at codegen time.

### Metric Orthogonalization and Effective Hamiltonians

- **Metric (`src/ic/metric.hpp`)**: `ICMetricSpace<T>::Build` performs Hermitian audit, hard negative-eigenvalue gate (`negative_tolerance`), explicit cutoff (`threshold`, default `1e-12`), optional extended-precision Gram refinement (`refine_gram = true`), and null-space RHS diagnostics (`CheckNullSpaceRhs`).
- **Effective Hamiltonians (`src/ic/effective.hpp`)**: `SolveEffectiveHamiltonianInto<T>` supports both Hermitian (`EighInto`) and genuine non-Hermitian Bloch (`GeevInto` with left/right biorthogonality normalization and imaginary-eigenvalue gate).
- **CASPT2 Shifts & Hylleraas Energy**: For real shift $\eta$, $H_{\text{eff}} = H_{\text{ref}} + \frac12(B^\dagger T + T^\dagger B) - \eta T^\dagger S T$. For imaginary shift $\sigma$, full-Fock CASPT2 solves the strictly Hermitian positive definite system $(A_K^2 + \sigma^2 I) y_K = -A_K b_K$ via right-preconditioned GMRES and evaluates the exact Hermitian Hylleraas energy $y_K^\dagger A_K y_K + 2\operatorname{Re}(b_K^\dagger y_K)$.

---

## 3. Memory Budgets, Allocators, and MPI+OpenMP

- Every dynamic allocation in `src/ic/`, `src/nevpt2/`, `src/caspt2/`, and `src/mrci/` flows through AutoQC's explicit `Allocator` / `PmrResource` / `AllocateSolverBuffer<T>` contract; no bare `new`/`delete` or global allocator state is used.
- **MPI+OpenMP**:
  - CI RDM/TRDM evaluation slices determinants across MPI ranks (`CIPackedRDMFromDeterminantsInto`, `CISpinFreeCanonicalRDMsFromDeterminantsInto`) and broadcasts compact results.
  - NEVPT2 distributes external tuples across MPI ranks (`t = my_rank; t < n_tuples; t += n_ranks`) and reduces `H_eff` / class energies via `context->Sum`.
  - Full-Fock CASPT2 and matrix-free FIC-MRCISD distribute `(bra_state, ket_state)` contraction pairs across MPI ranks and execute BLAS/Wick panel contractions with OpenMP threads inside each rank.

---

## 4. Future DMRG Provider Contract (Not Implemented in This Release)

> [!IMPORTANT]
> DMRG / Block2 (`src/ci/dmrg.hpp`) is **explicitly excluded** from this release and has **not** been modified or validated for ICMR. All production runs in this release use AutoQC's exact `FCI`/`STP` reference states.

All ICMR drivers (`ICPrepareBundle`, `RunNEVPT2`, `RunCASPT2`, `RunMRCI`) depend only on the compact `ICReference<T>` / `ICReferenceRDM<T>` data interface:
- `n_active`, `n_states`, `h_ref`, `cas_energies`, `sa_rdm1`
- `ComputeRDM(bra, ket, max_rank, allocator, context) -> ICReferenceRDM<T>` returning:
  - `rdm0` ($\langle \Psi_{\text{bra}} | \Psi_{\text{ket}} \rangle$)
  - `rdm1` ($[n_A, n_A]$)
  - `rdm2..rdm4` in particle-colex packed $[\binom{n_A}{k}, \binom{n_A}{k}]$ format for spinor, or canonical normal-ordered $[n_A^{2k}]$ format for scalar spin-free

Adding a future DMRG provider requires only implementing an adapter populating `ICReferenceRDM<T>` from MPS transition densities (using the exact same sign, adjoint, and packed-colex conventions), with zero changes to the Wick kernels, metric orthogonalizer, or NEVPT2/CASPT2/MRCI solvers.
