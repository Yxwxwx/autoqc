# Internally Contracted Multireference (ICMR) Correlation Methods

AutoQC provides native C++23, build-time-generated internally contracted multireference (ICMR) correlation methods supporting both **real scalar spin-free** and **complex relativistic spinor** Hamiltonians from a shared accepted `MCSCFResult` (or explicit MO integrals + CI reference):

- **NEVPT2** (`src/nevpt2/nevpt2.hpp`; see detailed guide in [`docs/nevpt2.md`](nevpt2.md)):
  - Orthogonal public API (`NEVPT2Method`, `NEVPT2Contraction`, `MSContraction`, `QDType`, `SCContractionBasis`, `NEVPT2Storage`, `RDMLayoutPolicy`, `NEVPT2::Prepare()`), with backwards-compatible `NEVPT2Variant` aliases and explicit conflict rejection
  - `SC-NEVPT2` (strongly contracted; scalar spin-free and spinor native or spatial-grouped)
  - `FIC/PC-NEVPT2` (fully/partially internally contracted)
  - `QD-SC-NEVPT2` (quasi-degenerate strongly contracted: Hermitian Van Vleck default and distinct non-Hermitian Bloch effective Hamiltonian)
  - `MS-FIC-NEVPT2` (multistate FIC-NEVPT2: `SS-SR` and `MS-MR` contractions)
  - Exact normal-ordered 0–4 RDM layouts (`kDense`, `kPartialPacked`, `kFullPacked`, calibrated `kAuto`) with zero-copy reverse adjoint views, Abelian point-group (`C1`–`D2h`) and double-group diagonal Abelian subgroup (`C1*`–`D2h*`) symmetry blocking, `NEVPT2EstimatePlan` preflight admission, automatic HDF5 out-of-core streaming (`ScratchSession` + `IOPlan`), and owner-local MPI `(bra, ket)` / symmetry-block distribution
- **CASPT2** (`src/caspt2/caspt2.hpp`):
  - `SS-CASPT2`, `MS-CASPT2`, `XMS-CASPT2`
  - Contraction modes: `SS-SR` and `MS-MR`
  - Default **full generalized Fock** coupling (`full_fock = true`), plus optional class-diagonal `CASPT2-D` (`full_fock = false`)
  - Unshifted, real-shift and imaginary-shift amplitude equations. The result records the Hylleraas correction used in the effective Hamiltonian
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
    .variant = NEVPT2Variant::kMSFICMSMR,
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

Molecular results retain the molecule's allocation resource and can be
move-constructed. The integral-level routines take an explicit allocator whose
resource must outlive their results.

### Grouped Subspace Models with Unchanged SA Fock

To run a restricted model space (e.g., Fluorine $^2P_{3/2}$ quartet `{0,1,2,3}` and $^2P_{1/2}$ doublet `{4,5}`) while keeping the **unchanged 6-state SA generalized Fock operator**, pass `model_subset` to `Run(...)`:

```cpp
constexpr std::array<std::size_t, 4> kQuartet{0, 1, 2, 3};
constexpr std::array<std::size_t, 2> kDoublet{4, 5};
const auto r4 = NEVPT2(hf, casscf).Run(context, opts, kQuartet);
const auto r2 = NEVPT2(hf, casscf).Run(context, opts, kDoublet);
```

See runnable single-file examples:
- `examples/12_mr_single_state.cpp` — O2 / cc-pVDZ triplet CAS(8,6) single-state methods
- `examples/13_mr_multistate.cpp` — LiF / aug-cc-pVDZ SA2 CAS(2,2) multistate methods
- `examples/14_mr_relativistic_nevpt2.cpp` — F atom (`cc-pVDZ-DK` X2CAMF(Breit)) spinor `D2h*` Kramers SA6 CAS(5e,6s) joint 6-root and 4+2 grouped models via `NEVPT2::Prepare()`

---

## 2. Mathematical & Storage Conventions

### Orbital Partition and Integrals

`ICPlanIntegrals<T>(dims, demand)` sizes only the integral blocks needed by
the requested method. This permits a compile-time check of block offsets and
bytes without forming the fourth power of the entire orbital dimension.
The runtime admission check also accounts for the live reference, the
molecule and process limits, and the common capacity of participating ranks.

Orbitals are partitioned as `[frozen | inactive (I) | active (A) | external (E)]` while strictly preserving the accepted MCSCF orbital frame, signs, and Kramers partner pairing.

For fitted four-component Dirac–Coulomb references with SSSS, the partition
contains only the electronic columns selected by the SCF energy projector.
Their original column numbers survive the projection. Frozen and inactive
spinors enter the closed density and energy. Without frozen orbitals, a
Coulomb request with at least two external legs already provides the blocks
needed to build the core Fock matrix. Each inactive orbital contributes
`2(pq|ii) − (pi|iq)` for spatial orbitals or `<pi||qi>` for spinors to
`F[p,q]`, starting from `h[p,q]`. This uses the scaled integrals once.
The closed energy adds the inactive trace of `h + F` to the classical energy
for spatial orbitals, and half that trace for spinors. Frozen and active-only
requests use the AO response. Only the correlated core Fock block and the
closed energy need broadcasting for this step.

For unfitted spatial integrals, ranks split the first MO index of each
transformation of spherical s4. If a rank cannot fit the packed source or
its transform, rank zero streams shell quartets through a half-transformed
bra and publishes the canonical MO blocks. Unfitted two-component integrals
use bounded batches of spinor transformations. Neither path requires a
second complete copy of the MO tensor. A four-component reference with Gaunt, Breit,
omitted SSSS or no joint RKB fit is rejected at the IC boundary.

The generated spinor RI/CD contraction evaluates one block per ordered
domain pair on each side of `<pq||rs>`. Ranks reduce these blocks before
expanding the other domain orders by signed transposes. Exchanging either
pair changes the sign without conjugation. The returned dense block layouts
and the set of requested orbital domains are unchanged.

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
- `kMRCISDFull` includes dense `EEEE`. The molecular MRCISD driver can select `kMRCISDNoEEEE` and publish exact external pair rows directly from AO integrals.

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

CASPT2 keeps transition densities through rank three for repeated full-Fock applications. FIC-MRCISD keeps them through rank four. Each MPI owner prepares its assigned pairs once. A read of one stored transition supplies both directed actions with the appropriate adjoint. The preparation budget accounts for concurrent pair workers and the selected storage layout.

### Build-Time Wick Code Generation

All ICMR contraction programs are generated ahead of time by `tools/wick_codegen.cpp` (`--icmr nevpt2|caspt2|mrcisd`) from the multireference Wick engine in `src/wick/multireference.hpp` and symbolic definitions in `src/ic/equations.hpp`, emitting:
- `generated/ic/nevpt2_kernels.hpp` (active metric, Dyall commutator, active Fock, and RHS for all 17 spinor / 27 scalar active blocks and 11 spinor / 12 scalar channels)
- `generated/ic/caspt2_kernels.hpp` (full-Fock off-diagonal action, max RDM rank 3)
- `generated/ic/mrcisd_kernels.hpp` (matrix-free `CoreNoEEEE` + `EEEE` ladder, max RDM rank 4)
- `generated/ic/icmr_manifest.txt` (reproducible build-time manifest recording outputs, binary steps, and CSE reuse)

Every generated equation enforces `MRMaxRDMRank(eq) <= 4` (and `<= 3` for RHS and CASPT2 off-diagonal Fock), and scalar `(+)` families algebraically verify equal-index vs distinct-index pair invariance at codegen time.

### Generic Wick Execution Reuse, Symmetry Lowering, and Audited Time-Reversal Covariance

All three ICMR solvers (`NEVPT2`, `CASPT2`, and `FIC-MRCISD`) execute their generated Wick programs through the shared `ICMRProgramRunner` adapter (`src/ic/driver.hpp`), reusing compiled plans across state pairs and Krylov/Davidson iterations via `RebindLeaves(...)` without re-planning. `ICPrepareFlags` exposes explicit controls for:
- `use_canonical_outputs` (default `true`): canonical representative outputs and single-writer packed intermediates (`WickCanonicalOutputSpec`), reducing spinor Dyall working memory (`2.32 GiB -> 0.66 GiB` per runner on `CAS(7e, 16s)`).
- `use_symmetry_blocking` (default `true`): propagates Abelian point-group (`C1`–`D2h`) and relativistic double-group diagonal subgroup (`C1*`–`D2h*`) irreps through `CIPackedSymmetryRDMFromDeterminantsInto`, `ICMOIntegrals::BindIntegralLeaf`, `ICReferenceRDM::BindRDMLeaf`, symmetry-bucketed `WickContractionPanels`, and direct symmetry-filtered active-matrix assembly (`ICAssembleActiveMatrixBlock`).
- `time_reversal` (`ICTimeReversalPolicy::{kOff, kAuto, kRdmOnly, kForce}`, default `kAuto`): before reusing any relativistic time-reversal partner orbit, `ICAuditTimeReversal<T>` numerically verifies orbital Kramers pairing ($\Theta^2 = -1$), active 1e/2e Hamiltonian and generalized-Fock $\Theta$-invariance, exact determinant-space monomial state sewing and model-space closure, and SA-weight/density covariance. Only when every invariant passes within tight tolerance does `ICPrepareBundle` evaluate one representative per Kramers pair orbit (`ICEnumerateKramersPairOrbits`) and synthesize exact partner RDMs (`ICTransformRDMTimeReversal<T>`) and active Metric/Dyall/Fock blocks via the method-neutral `WickSemilinearTransform` primitive. Any failed audit automatically falls back to exact full evaluation (`kOff`) under `kAuto`, or throws explicitly under `kForce`.
- `operand_cache_bytes` and `max_pair_workers`: explicit budgets for bounded cross-step operand expansion caching and outer pair-worker concurrency.

For resident multistate transitions, the CASPT2 full-Fock and MRCISD core
actions group bras by ket. The generated Wick graph reuses intermediate
values independent of the transition RDM within one ket and one solver
vector. The batch resets on every new ket, including the first ket of a new
action. It uses spare iteration memory after the solver workspace is reserved.
Single-state, streamed, shared-reverse and low-memory runs retain pair order.

### Metric Orthogonalization and Effective Hamiltonians

- **Metric (`src/ic/metric.hpp`)**: `ICMetricSpace<T>::Build` performs Hermitian audit, hard negative-eigenvalue gate (`negative_tolerance`), explicit cutoff (`threshold`, default `1e-8` for NEVPT2/CASPT2/MRCI), Gram refinement (`refine_gram = true`; 80-bit `long double` congruence for small blocks `n <= 256` and threaded double-precision BLAS GEMM for large blocks `n > 256` with explicit level-2 warnings if the double-GEMM floor exceeds `gram_refinement_tolerance`), and OpenMP-parallelized null-space RHS diagnostics (`CheckNullSpaceRhs`).
- **Effective Hamiltonians (`src/ic/effective.hpp`)**: `SolveEffectiveHamiltonianInto<T>` supports both Hermitian (`EighInto`) and genuine non-Hermitian Bloch (`GeevInto` with left/right biorthogonality normalization and imaginary-eigenvalue gate).
- **CASPT2 shifts.** With real shift $\eta$ and a common orbital frame, the effective Hamiltonian includes $-\eta T^\dagger S T$. With imaginary shift $\sigma>0$, full-Fock amplitudes satisfy $(A_K^2+\sigma^2 I)y_K=-A_K b_K$. The diagonal Hylleraas energy uses the unshifted $A_K$. In a common MS-MR space both shifted methods retain the off-diagonal correction. SS-SR uses the diagonal correction for state-specific frames and for imaginary shifts. Compare multistate results at matching correction conventions.

| CASPT2 model | Generalized Fock in the molecular driver | Contracted generators | Reference rotation |
|---|---|---|---|
| SS | Selected state | Selected state | Identity |
| MS, SS-SR | Each selected state, with its own semicanonical I/E frame | One state per equation | Identity |
| MS, MS-MR | Original SA ensemble | Joint model space | Identity, using the original model Fock diagonal for each equation |
| XMS, SS-SR or MS-MR | Original SA ensemble | One rotated state or the joint space | Diagonalize the model Fock within the selected states |

The result exposes `model_root_ids`, `ensemble_size`, `fock_policy`, `shift_correction` and `rotated_model_fock`. Columns of `reference_rotation` give the new states in the selected input basis when rotation is applied. The physical ensemble density survives a model-space basis change, including nonuniform weights. The integral-level API also accepts an explicit common density. [BAGEL CASPT2](https://nubakery.org/smith/caspt2.html) and [OpenMolcas CASPT2](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html).

Scalar OpenMolcas IPEA uses the independent spin-free excitation generators in the quasi-canonical active Fock frame. The shift is evaluated in normalized primitive coordinates and projected into AutoQC’s retained metric space. A multistate common MS-MR generator basis with nonzero scalar IPEA is rejected. Spinor diagonal IPEA retains its separate capacity-one convention. The default shift is zero in both cases.

---

## 3. Memory Budgets, Runtime Environment, and MPI+OpenMP

Both solvers accept the same optional execution settings. A molecular run takes its default byte limit and allocator from its molecule and execution context. Integral-level routines accept a caller-owned allocator. The result keeps its child resource alive.

```cpp
autoqc::CASPT2Options pt;
pt.execution.storage = autoqc::ICStorage::kOutOfCore;
pt.execution.scratch_dir = scratch_directory;
const auto correction = autoqc::CASPT2(hf, casscf).Run(context, pt);

autoqc::MRCIOptions ci;
ci.nroots = 2;
ci.execution = pt.execution;
const auto roots = autoqc::MRCI(hf, casscf).Run(context, ci);
```

| Resource | Resident and HDF5 execution |
|---|---|
| MO frame | A molecular CASPT2 or MRCISD calculation charges its private frame once under input storage and rotates it in place. An MS-SSSR calculation needing separate state frames, or a tiled ladder reading an unrotated four-external block, keeps a separate working copy. Low-level calls always preserve borrowed integrals and charge the copy to the iteration. |
| Static class matrices | When state and active-generator irreps define independent sectors, each metric and active Fock/Dyall block is diagonalized separately. HDF5 reads the required rows of the directed state-pair tiles. One common absolute cutoff applies to all sectors. The retained transform, sources and primitive channels remain resident. Unavailable or incompatible sectors use the complete-class path. |
| External integrals | Scalar pair rows follow real chemists’ symmetry. Spinor rows use two strict antisymmetric pairs and Hermitian pair exchange. The molecular producer rotates the external MO columns before transformation. For fitted spinors with at least 48 external pairs, MPI ranks transform the auxiliary factors and the ladder owner forms antisymmetrized rows one leading spinor at a time. Insufficient workspace selects the bounded pair-row transformation. Resident spinor storage may pad the diagonal blocks for direct and adjoint GEMMs against packed spectator columns. Disk storage and tight budgets retain compact triangular rows. |
| CASPT2 | For a fixed diagonal D, GMRES solves in z = −Dy with right-scaled operator A D⁻¹. RAM and HDF5 each store only V. Unshifted and imaginary-shift solves reuse the physical image from final verification. A real shift calls the unshifted operator once more to avoid cancellation. MS-MR retains root columns for the unshifted Hylleraas effective Hamiltonian. Convergence uses the verified residual of the selected equation, including the squared operator for the imaginary shift. |
| FIC-MRCISD | Davidson retains trial and sigma vectors in memory or typed HDF5 rows, including thick restarts. A physical reference weight at or below `1e-12` gives an undefined relaxed reference and derived corrections (NaN). `HasReferenceProjection(root)` exposes this convention. Variational energies and Ritz residuals are available independently. |
| MPI ownership | Solver histories use disjoint contiguous coordinates. Dot products, norms, and projected Hamiltonians are global. The schedule counts both directions of off-diagonal transitions. An idle rank with sufficient resident capacity can borrow a packed transition once and apply its reverse direction. Each direction consumes its own physical amplitudes. Each participating rank stages the trial, physical Wick channels, transformed integrals and a partial image. Solver actions reduce each image tile to its owner. Intermediate products for the imaginary shift and the final CASPT2 energy still use complete images. |

`kAuto` uses the prepared capacities, `kInCore` requires resident storage, and `kOutOfCore` selects HDF5. For spinor CASPT2/MRCISD, automatic placement reserves room for the active Wick pair worker when choosing whether to stream the static class matrices. The hard admission check uses the actual storage choice and the child allocator enforces the byte ceiling. Rank-local scratch is disposable. Keep the scratch directory accessible to every participating process. HDF5 caches, LAPACK internals and process RSS are outside the allocator counters.

For one state, full-Fock CASPT2 and MRCISD with a tiled external ladder can share the single resident transition. Each rank must have room for its copy. The planner assigns each generated Wick output to one rank, estimates work from operand and result sizes, and includes the external ladder cost on rank zero. Each worker prepares just the dependencies of its assigned outputs. Shared intermediates may be computed on several workers. The existing channel reduction combines the disjoint contributions. The external ladder stays on its original owner. A disk-backed transition or a failed copy keeps the original transition assignment.

When a class has one active generator and its metric retains that generator,
CASPT2 and MRCISD apply the conjugated scalar to the existing source buffer.
Single-state CASPT2 also keeps its verified image and solution alive for
the Hylleraas product. Only explicit out-of-core storage writes these
columns to HDF5. Multistate solves still retain the columns needed for
cross-state contractions.

Cross-node publication of large fitted MO blocks can omit one triangle
when both pair domains coincide or an individual pair has repeated domains.
For spinor `<pq||rs>`, pair exchange conjugates the value and an intra-pair
swap negates it. For real `(pq|rs)` both operations preserve the value.
A resident real external ladder may also keep both pair-parity matrices
for repeated applications. `eri_packed_bytes` counts these matrices along
with the original pair rows. The work columns remain solver scratch.
For at least 40 real external orbitals the molecular driver can also
reuse its private, semicanonical eightfold-symmetric EEEE block. It
packs the lower triangles in place, then uses the remaining elements
for the two parity matrices and their largest trial block. These bytes
are already charged to input storage. A borrowed, unverified or too
small block keeps the ordinary dense program. Only ranks owning an
external transition prepare the pair values.

Spinor MRCISD can also reduce the two spectator indices when the
generated Wick expression proves that interchanging them changes the
sign. The ladder works on at most 64 columns of the strict triangle at
a time, then scatters both signs. Equal extents alone keep the full
domain. Compact triangular storage and the disk path need no extra
columns.

For a raw metric of order 512 or larger, the Hermitian solve prefers
divide and conquer. Its temporary arrays fit within the full-rank
metric plan. A tighter scratch allocator or an LP64 work length
overflow selects QR before the solve. Both drivers retain the same
negative-eigenvalue gate, rank threshold and Gram checks.

When the backend supports a thread limit local to the caller, a dense
metric block larger than 256 rows can use the rank's thread budget for
its eigensolve and basis transformations. The scope restores the local
limit before returning. OpenMP workers do not start a second team.

With two ranks, a resident single-state or MS-MR FIC-NEVPT2 calculation
can assign AAAV and CAAA to different ranks. This requires the full
class set, no symmetry splitting, nonempty external tuples and at least
512 rows in both active metrics. Each rank solves its class once, then
the two ranks combine the effective Hamiltonian and norm contributions
and exchange the per-class diagnostics. Other layouts retain the
block or tuple distribution. Disk-backed solves keep their I/O order.

`result.profile` reports rank-local RDM, active-class, external-integral, root-column and solver-bank traffic in bytes, operator applications, binding and execution time, and the measured child allocator peak. The molecular input construction has separate live and peak counters. `planned_bytes` is the preparation admission estimate, `retained_basis_bytes` accounts for the retained transforms, source columns and spectra, and `solver_live_bytes` is sampled immediately before solver workspace admission. Each class reports raw and retained metric extrema, rank, largest symmetry block, maximum Gram defect and discarded-space source norm. The full-Fock and MRCISD applications still couple distinct excitation classes.

For a two-state FIC-MRCISD action on F/cc-pVTZ-DK with SA6 CAS(7e,16 spinors), the retained active-space metric has a condition number of about `1.6e9`. On arbitrary complex trials, the measured normalized linearity defect was `8.5e-10` and the Hermitian bilinear defect was `2.6e-13`. The largest contribution came from CAAA, where projecting a primitive sigma discrepancy of `6.4e-12` into the retained basis gave a norm of `9.5e-9`. The original resident implementation also exceeded `1e-10` on this linearity check. Interpret large-case residuals together with the reported metric conditioning.

> [!IMPORTANT]
> AutoQC's `AcquireDefaultResources()` defaults to **`AUTOQC_MEMORY=256MiB`** and **`AUTOQC_THREADS=1`**. For large molecular or spinor ICMR runs (e.g., Fluorine `SA6 CAS(7e, 16 spinors)`), explicitly set:
> ```bash
> export AUTOQC_MEMORY=56GiB
> export AUTOQC_THREADS=16
> export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
> ```
> alongside matching `Mole::Create()...MaxMemory(MB)` and `RuntimeOptions::topology`.

- Every dynamic allocation in `src/ic/`, `src/nevpt2/`, `src/caspt2/`, and `src/mrci/` flows through AutoQC's explicit `Allocator` / `PmrResource` / `AllocateSolverBuffer<T>` contract; no bare `new`/`delete` or global allocator state is used.
- **Shared SA Preparation Reuse:** For multistate workflows evaluating multiple variants, shifts, or grouped subspaces on the same SA reference (e.g., joint 6-root + 4+2 grouped Fluorine with unchanged SA6 Fock), `ICPrepareBundle` + `ICSubsetPreparedBundle` + `SolveFICOrMSFICFromPrepared` computes the 1–4 RDM contractions once and reuses them across all solves.
- **MPI+OpenMP**:
  - CI RDM/TRDM evaluation slices determinants across MPI ranks (`CIPackedRDMFromDeterminantsInto`, `CISpinFreeCanonicalRDMsFromDeterminantsInto`) and broadcasts compact results.
  - NEVPT2 distributes external tuples across MPI ranks (`t = my_rank; t < n_tuples; t += n_ranks`) and reduces `H_eff` / class energies via `context->Sum`. Conventional MS/SS-SR uses a state-specific Fock, so rotating its references can change its result. XMS/MS-MR recovers the common model-Fock basis for a fixed physical ensemble and contracted space. Degenerate reference states require a consistent basis when comparing amplitudes or mixing matrices.
  - Full-Fock CASPT2 and matrix-free FIC-MRCISD distribute `(bra_state, ket_state)` contraction pairs across MPI ranks and execute BLAS and OpenMP-parallelized `WickContractionPanels` inside each rank.

---

## 4. Verified Benchmark Summary

### 4.1 Scalar Cross-Code Validation (All-Electron unless noted)

| System | Method | AutoQC (`Eh`) | Reference (`Eh`) | `|ΔE|` | Wall Time |
|---|---|---:|---:|---:|---:|
| `H2 / cc-pVDZ` `CAS(2,2)` 0.9 Å | `SC-NEVPT2` / `FIC-MRCISD` | `-1.1490825556` / `-1.1539780363` | PySCF/Block2 | `2.9 nEh` / `3.6 nEh` | `0.003 s` / `0.39 s` |
| `H2O / cc-pVDZ` `CAS(6,5)` | `SS-CASPT2` (unshifted / real 0.2 / imag 0.2) | `-76.2226112555` / `-76.2223065680` / `-76.2226101919` | OpenMolcas v24.10 | `43 nEh` / `41 nEh` / `0.20 µEh` | `0.055 s` |
| `H2O / cc-pVDZ` `CAS(6,5)` | `SS-CASPT2` scalar IPEA 0.25 | `-76.2219460934` | OpenMolcas v24.10 `-76.2219463484` | `0.255 µEh` | — |
| `H2O / cc-pVDZ` `CAS(6,5)` | `FIC-MRCISD` (C1 vs C2v `14 pEh`) | `-76.2295056045` | Block2 FIC-MRCISD on an exact CAS reference | `47 nEh` | `0.99 s` |
| `O2 / cc-pVDZ` triplet `CAS(8,6)` | `FIC-NEVPT2` / `SS-CASPT2` / `FIC-MRCISD` | `-149.9601376531` / `-149.9806346783` / `-149.9730113284` | Block2 / OpenMolcas v24.10 | `21 nEh` / `14 nEh` / `15 nEh` | `0.17 s` / `0.18 s` / `1.57 s` |
| `N2 / cc-pVDZ` `CAS(6,6)` 1.1 Å | `SS-CASPT2` / `FIC-MRCISD` | `-109.2588652374` / `-109.2713003064` | OpenMolcas v24.10 (`SS-CASPT2`) | `1.6 nEh` | `0.24 s` / `1.85 s` |
| `LiF / aug-cc-pVDZ` SA2 `CAS(2,2)` | Physical 2×2 rotation invariance (R=5.0 Å) | `MS-FIC(MSMR)` / `XMS-CASPT2(MSMR)` | Unrotated reference | `7.1e-14 Eh` / `0.0 Eh` | — |
| `C2 / cc-pVTZ` `CAS(8,8)` 1.242 Å | `SC` / `FIC` / `SS-CASPT2` (OMP 1→8t; MPI 1→4r) | `-75.73067288` / `-75.73419955` / `-75.74728800` | 395 MB RSS; 2.5–2.9× OMP; 1.9–2.1× MPI | `<= 0.2 nEh` across MPI ranks | `0.91 s` / `1.10 s` / `1.24 s` (8t) |

### 4.2 Relativistic Spinor Fluorine (`SA6 CAS(7e, 16 spinors)`)

| Protocol / Method | Model Space | `2P1/2 - 2P3/2` Gap (`cm⁻¹`) | `q_spr` / `d_spr` (`cm⁻¹`) | `E0 (Eh)` | Reference Comparison |
|---|---|---:|---:|---:|---|
| **F-full** (`dyall-v3z` `X2CAMF(Breit)`) `SA6-CASSCF` | 6 | `403.5856` | `9.67e-8` / `0.00` | `-99.5734680992` | `socutils` DMRG M=1000: `403.5869 cm⁻¹` |
| **F-full** `MS-FIC(MS-MR)` `η=0` | 6 | **`401.9900`** | **`9.67e-8` / `9.36e-9`** | `-99.7364476694` | `socutils`: `401.9901 cm⁻¹` (`Δ=0.0001 cm⁻¹`) |
| **F-full** `MS-FIC(MS-MR)` `η=0` | 4+2 | **`402.5291`** | **`1.03e-7` / `1.87e-8`** | `-99.7364468802` | `socutils`: `402.5112 cm⁻¹` (`+0.54 cm⁻¹` shift) |
| **F-full** `MS-FIC(MS-MR)` `η=0.2` | 6 / 4+2 | `402.0045` / `402.5418` | `<= 9.4e-8` / `<= 1.3e-8` | `-99.7363721574` | `socutils`: `402.0046` / `402.5241 cm⁻¹` |
| **F-full** `MS-FIC(SS-SR)` `η=0` | 6 / 4+2 | `402.1642` / `402.1516` | `0.455` / `1.6e-8` | `-99.7364427789` | `socutils`: `402.1687` / `402.1555 cm⁻¹` |
| **F-full** `QD-SC-NEVPT2` VV / Bloch | 6 | `382.8812` / `382.7532` | `48.61` / `44.53` (SC non-invariance) | `-99.7356373483` | Distinct VV vs non-Hermitian Bloch |
| **F-small** (`cc-pVTZ-DK` `X2C1e`) `SA6-CASSCF` | 6 | `581.1576` | `1.09e-7` / `0.00` | `-99.5838954325` | `socutils` exact FCI: `581.1576 cm⁻¹` (`1e-10 Eh`) |
| **F-small** `MS-FIC(MS-MR)` `η=0` | 6 / 4+2 | `577.1315` / `577.6347` | `1.59e-7` / `2.18e-8` | `-99.7020690941` | `+0.503 cm⁻¹` grouped shift |
| **F-small** `XMS-CASPT2(MS-MR)` | 6 | `573.5317` | `1.81e-7` / `1.25e-8` | `-99.7131996743` | Exact 4+2 degeneracy preserved |
| **F `cc-pVDZ-DK` `X2C1e` `CAS(5e,6s)`** `FIC-MRCISD(6)` | 6 | `547.6691` (`+Q 547.4685`) | `1.56e-8` / `6.24e-9` | `-99.6128470975` | `c0^2 = 0.972019 (×4), 0.972016 (×2)` |

On F/cc-pVTZ-DK with all 42 external spinors, the six-state full-Fock XMS-CASPT2 calculation gave `-99.713199674298 Eh` for the lowest root and a maximum residual of `7.65e-10`. The correlation calculation took 278 s on eight CPU cores, with a measured child-allocator peak of 5.71 GB. The largest symmetry block had 3,204 raw directions. With the same six-state ensemble Fock, separately selected quartet and doublet XMS model spaces gave lowest energies of `-99.713192542678` and `-99.710557877249 Eh`.

In 40-minute single-node allocations the six-root cc-pVTZ-DK FIC-MRCISD run and the dyall-v3z X2CAMF(Breit) joint calculation expired before reporting the corresponding total energies. An independent PySCF comparison on saved dyall-v3z orbitals verified the Coulomb EEEE action on all 92 external spinors to a normalized error of `1.94e-13` for both resident and HDF5 storage.

### 4.3 Historical Large-Reference Timings
- Full-Fock `XMS-CASPT2(MS-MR)` and 6-root matrix-free `FIC-MRCISD` on large spinor active spaces (`CAS(7e, 16 spinors)`, 6 states → 36 state pairs) evaluate generated Wick kernels per `(bra, ket)` pair in each iterative Krylov/Davidson matvec; on `F-small` (`n_E=42`), 6-root `XMS-CASPT2` completes in ~40 min on 16 cores while 6-root `FIC-MRCISD` (`~1.1M` external dim) exceeds a 75-minute single-node budget (multi-node MPI state-pair distribution is implemented in `src/mrci/mrci.hpp`).
- Paired `build/` (no-MPI) vs `build-mpi/` (1-rank local) exhibits `0.0–0.3%` local timing delta (`O2 / cc-pVDZ`).

---

## 5. Native DMRG references

See the [native DMRG correlation guide](dmrg_icmr.md) for the support matrix,
SDK setup and memory contracts.

Build AutoQC with `AUTOQC_ENABLE_BLOCK2=ON` and point `block2_DIR` to an
installed native C++ Block2 shared library built for the same toolchain, scalar
types, and MPI configuration. The DMRG-SCF result and solver remain borrowed
for the duration of the correlation calculation. Keep its execution context
and scratch paths live as well.

```cpp
#include "ic/dmrg_reference.hpp"
#include "nevpt2/nevpt2.hpp"

// solver and cas are the existing DMRGSolver and its accepted MCSCFResult.
const auto ref = autoqc::DMRGReference(solver, cas);
const auto result = autoqc::NEVPT2(hf, ref).Run(context);
```

Pass the same kind of reference to `CASPT2` or `MRCI`. The accepted MPS
version and the ordered orbital frame are checked before use. The projected
reference Hamiltonian comes from the overlap and transition 1- and 2-RDMs.
State rotations and model subsets retain the parent ensemble density.

Complex SGF stores fully packed rank-`k` RDMs with shape
$[\binom{n_A}{k}, \binom{n_A}{k}]$. Scalar SU2 retains its dense rank 1–3
conventions and supports both existing rank-4 packed layouts. SZ rank 3/4
is outside this interface. Canonical sorting writes packed output directly
from the native fragments. The native Block2 stack, temporary MPSs,
fragments and environments are separate memory costs.

All ranks on the solver communicator enter each NPDM in a common order.
One designated rank retains and contracts each canonical pair. The HDF5 FIC
NEVPT2 path exchanges derived class data in bounded tiles. A molecular scalar
and a no-symmetry spinor example are available as
`examples/16_mr_dmrg.cpp` and `examples/17_mr_spinor_dmrg.cpp`. Set
`AUTOQC_DMRG_SCRATCH` to a new directory visible to the participating ranks.
For a multi-rank run, set `AUTOQC_DMRG_MPI=1` and use a matching MPI-enabled
installation and rank/thread allocation.

The molecular workflows have been exercised for scalar SU2 and no-symmetry
complex SGF. For an adjacent monomial Kramers action, partner rows can be
constructed by conjugating and refactoring the accepted MPS with every
singular value retained. The complex sewing matrix determines whether the
model space is eligible for Kramers pair reuse. Use the general packed path
when the model is not closed under time reversal or its sewing is not
monomial. Double-group Wick blocking uses the supported Abelian diagonal
subgroup.
