# AutoQC NEVPT2: Scientific Contracts, Public API, and HPC Architecture

AutoQC implements exact **strongly contracted (`SC`)**, **fully/partially internally contracted (`FIC/PC`)**, **quasi-degenerate strongly contracted (`QD-SC`)**, and **multistate fully internally contracted (`MS-FIC`)** second-order *n*-electron valence state perturbation theory (**NEVPT2**) in both **real scalar spin-free** (`double`) and **complex relativistic spinor** (`std::complex<double>`) representations (`src/nevpt2/nevpt2.hpp`).

The default eight-class internally contracted methods use **exact normal-ordered 0–4 RDMs/TRDMs** and build-time-generated Wick programs. The optional hybrid MPS method uses a separate six-class Wick program with exact 0–3 RDMs/TRDMs. Native MPS response replaces the other two classes.

For the broader ICMR suite (`CASPT2` and `FIC-MRCISD`), see [`docs/icmr.md`](icmr.md).

For a converged single-state reference, `NEVPT2(mc).Run(FIC{})` and
`NEVPT2(mc).Run(context, FIC{})` carry the contraction choice into the driver.
Runtime options remain available. The [memory preflight](memory_plan.md)
checks the MO blocks and one required RDM pair before transforming integrals.
The symmetry blocks and the final storage plan depend on the reference.

The native MPS tests honor `AUTOQC_DMRG_TEST_SCRATCH`, like CASCI. A
job-private local directory is suitable on one node. Across nodes every
rank needs the same shared directory. This setting only affects tests.

---

## 1. Public C++23 SDK (Orthogonal Options & Shared Preparation)

For a single C1 ground state, see the [complete HBr input](../examples/25_hbr_4c_nevpt2.cpp).

```cpp
auto mf = DHF(mol).DensityFit("cc-pvtz-jkfit");
mf.Run();
const auto active = AVAS(mf, {"H 1s", "Br 4p"});
auto mc = CASSCF(mf, active);
mc.Run(WMK{});
const auto result = NEVPT2(mc).Run(FIC{});
```

`DHF` accepts a constexpr molecule specification or its prepared plan.
Call `DensityFit` on a newly constructed DHF driver to build shared Dirac
LL and SS factors before setting other SCF options. The short form uses
local execution, including in MPI builds. Keep `mf`, `active` and `mc` alive
through the perturbation calculation. CASSCF borrows the entire rotated
AVAS frame and retains the accepted result. The example uses WMK with
[BinSim](fcisolver.md#exact-solver-selection) for the spinor CI.
For explicit STP use `STPCASSCF(mf, active)` with the same downstream calls.
`NEVPT2(mc)` borrows this result and defaults to single-state FIC.
For distributed work pass the same execution context to
`DensityFit(context, "cc-pvtz-jkfit")` and each `Run(context)` call.

Users construct NEVPT2 directly from an accepted `HF` + `MCSCFResult`, from a `DMRGReference(solver, cas)`, or from explicit `ICMOIntegrals<T>` + `ICReference<T>`. Call a distributed calculation in the same order on every rank of its execution context.

```cpp
#include "nevpt2/nevpt2.hpp"

using namespace autoqc;

// 1. Single-state FIC-NEVPT2 (scalar or spinor)
const auto res_ss = NEVPT2(hf, casscf).Run(context, NEVPT2Options{
    .method = NEVPT2Method::kSS,
    .contraction = NEVPT2Contraction::kFIC,
    .extra_frozen = 0,
});

// 2. Quasi-degenerate SC-NEVPT2 (Van Vleck default vs non-Hermitian Bloch)
const auto res_qd_vv = NEVPT2(hf, casscf).Run(context, NEVPT2Options{
    .method = NEVPT2Method::kQD,
    .qd_type = QDType::kVanVleck,
});
const auto res_qd_bl = NEVPT2(hf, casscf).Run(context, NEVPT2Options{
    .method = NEVPT2Method::kQD,
    .qd_type = QDType::kBloch,
});

// 3. Shared SA preparation reused across MS-MR / SS-SR, shifts, and 4+2 subsets
//    (computes active 0–4 TRDMs & Wick contractions once; 0 recomputed RDMs on solve)
const auto prep = NEVPT2(hf, casscf).Prepare(context, NEVPT2Options{
    .method = NEVPT2Method::kMS,
    .ms_contraction = MSContraction::kMSMR,
});
const auto res_ms6 = prep.Run(context, NEVPT2Options{
    .method = NEVPT2Method::kMS,
    .ms_contraction = MSContraction::kMSMR,
});
constexpr std::array<std::size_t, 4> kQuartet{0, 1, 2, 3};
constexpr std::array<std::size_t, 2> kDoublet{4, 5};
const auto res_q = prep.Run(context, NEVPT2Options{
    .method = NEVPT2Method::kMS,
    .ms_contraction = MSContraction::kMSMR,
}, kQuartet);
const auto res_d = prep.Run(context, NEVPT2Options{
    .method = NEVPT2Method::kMS,
    .ms_contraction = MSContraction::kMSMR,
}, kDoublet);
```

### Orthogonal Option Enums (`NEVPT2Options`)

| Field | Enum / Type | Values & Meaning |
|---|---|---|
| `method` | `NEVPT2Method` | `kSS` (single-state), `kQD` (quasi-degenerate SC), `kMS` (multistate FIC) |
| `contraction` | `NEVPT2Contraction` | `kSC` (strongly contracted), `kFIC` (fully/partially internally contracted) |
| `ms_contraction` | `MSContraction` | `kMSMR` (multistate multi-reference, unitary-invariant), `kSSSR` (state-specific single-reference) |
| `qd_type` | `QDType` | `kVanVleck` (Hermitian symmetrized $H_{\text{eff}}$, default), `kBloch` (distinct non-Hermitian $H_{\text{eff}}$ solved via `GeevInto`) |
| `sc_basis` | `SCContractionBasis` | `kNative` (default: 8 spinor / 8 scalar Dyall sectors), `kSpatialGrouped` (spinor SC grouped into spin-free spatial partner blocks for exact scalar–spinor limit verification) |
| `rdm_layout` | `RDMLayoutPolicy` | `kAuto` (default calibrated policy), `kDense`, `kPartialPacked`, `kPacked` (`ICRDMStorageLayout::kFullPacked`) |
| `storage` | `NEVPT2Storage` | `kAuto` (default budgeted selection), `kInCore` (strict in-core, preflight-checked), `kOutOfCore` (HDF5 tile-streamed via `ScratchSession` + `IOPlan`) |
| `use_symmetry` | `bool` | `true` (default: propagates Abelian point-group / double-group diagonal Abelian irreps through RDM, Wick panels, active assembly, and `Eigh` blocks); `false` forces full unblocked solve |
| `time_reversal` | `ICTimeReversalPolicy` | `kAuto` (default: audits Kramers covariance via `ICAuditTimeReversal` and reuses partner orbits when exact, falling back to `kOff` otherwise), `kOff`, `kRdmOnly`, `kForce` |
| `semicanonicalize` | `bool` | `true` (default: per-irrep diagonalization of inactive/external generalized Fock); `false` retains raw MO basis with explicit off-diagonal audit |
| `shift` | `double` | Real denominator shift $\eta$ (default `0.0`, full-matrix norm correction when $\eta \ne 0$) |
| `semi_internal_solver` | `NEVPT2SemiInternalSolver` | Default `kInternalContraction`. Select `kMPS` for ordinary-site response or `kBigSiteMPS` for fused-endpoint response on an accepted native SU2 or complex SGF reference. |
| `metric.threshold` | `double` | Metric linear-dependency cutoff (default `1e-8`, matching `socutils`/Block2) |
| `memory_budget_bytes` | `std::size_t` | Optional explicit byte ceiling (in addition to `MoleSpec::MaxMemory(MB)` and `AUTOQC_MEMORY`) |
| `scratch_dir` | `std::string_view` | Optional directory override for HDF5 out-of-core `ScratchSession` |
| `variant` | `std::optional<NEVPT2Variant>` | Backwards-compatible legacy selector (`kSC`, `kFIC`, `kQDSCVanVleck`, `kQDSCBloch`, `kMSFICSSSR`, `kMSFICMSMR`); conflicting orthogonal + legacy fields are rejected explicitly |

Every run returns `NEVPT2Result<T>` containing `e_ref`, `e_corr`, `e_total`, `total_energies`, `h_eff`, `class_reports`, `wall_seconds`, and `profile` (`NEVPT2ProfileReport` with per-phase wall timings, `rdm_generation_count`, `rdm_peak_bytes`, `rdm_layout_used`, `storage_used`, `spill_bytes_written`, `spill_bytes_read`, `io_seconds`, and `peak_rss_bytes`).

### Hybrid response on an accepted MPS

```cpp
#include "ic/dmrg_reference.hpp"
#include "nevpt2/nevpt2.hpp"

const auto reference = autoqc::DMRGReference(solver, cas);
autoqc::NEVPT2Options options;
options.method = autoqc::NEVPT2Method::kMS;
options.semi_internal_solver = autoqc::NEVPT2SemiInternalSolver::kMPS;
const auto result = autoqc::NEVPT2(hf, reference).Run(context, options);
```

AAAV spans the complete symmetry-allowed space with one external particle and one fewer active electron. CAAA spans the space with one inactive hole and one additional active electron. Each source uses the coherent sum of the one-body and three-active-index terms. The other six classes use the selected SC or FIC contraction. The two uncontracted contributions can differ from their eight-class internally contracted counterparts.

The BigSite strategy requires a matching Block2 library built with `USE_BIG_SITE=ON`. The endpoint basis retains the reference configuration and all single-particle or single-hole configurations. Response bonds enforce exactly one particle or hole. AutoQC fuses complete operator tensors before projecting the endpoint and packs the resulting blocks as CSR, preserving complex factors. Ordinary and fused strategies use the same source, Dyall, and effective-Hamiltonian contracts.

With the installed CMake SDK, request the `sdk`, `dmrg`, and `gto` components and link `autoqc::sdk autoqc::dmrg autoqc::gto` in that order. MPI consumers use the same MPI ABI and MKL CMake package as the installed SDK and Block2 library.

MS uses the full projected reference Hamiltonian. MS-MR and SS-SR share the same two uncontracted response spaces and retain their separate six-class contractions. With a real shift $\eta$, the two uncontracted contributions use $\operatorname{Herm}(W)-\eta N$, where $W=B^\dagger T$ and $N=T^\dagger T$. A model subset inherits its parent ensemble Fock. QD solves each reference eigenstate in its own semicanonical inactive and external frame. Bloch retains the directed correction, and Van Vleck uses its Hermitian part. SC and QD reject a nonzero real shift.

`result.semi_internal` exposes the raw class coupling, response overlap, and the difference between the Hylleraas functional and the projected correction. QD reports the directed coupling and diagonal response overlaps in its row-dependent frames. Per-column diagnostics include the source norm, reference residual, response vector residual, and the AutoQC workspace peak and native stack reservation. `result.native_rank4_requests` must be zero on every hybrid call.

The response solver normalizes each source before the native solve and restores its physical amplitude in the reported quantities. A response column must satisfy `residual_absolute_tolerance + residual_relative_tolerance * source_norm`. A bond cap or sweep limit can leave the residual above this threshold, including for invertible indefinite systems. That outcome fails the calculation.

The per-column Block2 partition I/O and MPI counters are local to each rank and cover the last native sweep. The MPI counter includes time inside collectives and waits. The partition counter covers Block2 environment reads and writes. Total sweep wall time and application-owned HDF5 traffic are separate measurements.

### All-eight-sector uncontracted response

```cpp
#include "ic/dmrg_reference.hpp"
#include "nevpt2/uncontracted.hpp"

const auto reference = autoqc::DMRGReference(solver, cas);
autoqc::NEVPT2UncontractedOptions options;
auto prepared = autoqc::BigSiteNEVPT2(hf, reference).Prepare(context, options);
const auto result = prepared.Run(context);
```

`BigSiteNEVPT2` uses exact occupation sectors on both endpoints. The inactive and external endpoints retain up to two holes and two particles, respectively. All eight sectors outside the CAS use native response. The default is single-state with zero shift. Common-H0 MS uses the full projected reference Hamiltonian and the parent ensemble Fock. Row QD uses state-specific frames and allows Van Vleck or Bloch assembly at zero shift. Selecting a model subset preserves the parent ensemble density. The result records the requested modes, effective correction, sector couplings and overlaps, solve diagnostics, and native RDM profile. `Prepare` limits requests to ranks 0–2. Response iterations make no RDM requests.

Both historical MS selectors, SS-SR and MS-MR, resolve to the same common-H0 uncontracted solve. `requested_ms_contraction` records the selector and `MethodLabel()` reports `MS-UC-BigSite-NEVPT2` for either choice.

The prepared handle borrows the accepted DMRG-SCF state and its solver. Keep the solver, reference, and bound execution context alive. A changed accepted generation invalidates the handle. A matching Block2 build with `USE_BIG_SITE=ON` is required. See the [scalar](../examples/20_bigsite_nevpt2.cpp) and [spinor](../examples/21_bigsite_spinor_nevpt2.cpp) examples.

In double-group calculations, compatible sectors use the native diagonal-subgroup charges. The uncontracted driver explicitly evaluates the Kramers partners in the model. The time-reversal reuse options below describe the internally contracted and hybrid routes.

The default response uses two-site sweeps. For a chain with at least three native sites, set `options.response.two_site_sweeps` to a positive count below the total sweep limit to switch to one-site sweeps. Column diagnostics report the actual one-site sweep count.

`ao2mo_seconds` and `reference_seconds` report the preparation costs carried by the prepared handle. Each column reports the elapsed time for its source norm and CAS reference audits in `source_reference_seconds`, together with the reference residual in Eh and that residual divided by `max(1 Eh, |E_active|)`. Semicanonicalization of each QD row occurs during `Run`.

---

## 2. Exact 0–4 RDM Layouts & Calibrated `RDMLayoutPolicy::kAuto`

AutoQC exposes and preserves all three exact RDM storage layouts (`ICRDMStorageLayout` in `src/ic/reference.hpp`) backed by method-neutral packed descriptors (`WickPackingKind` in `src/wick/packed.hpp`):

1. **`kDense`**: Unpacked canonical normal-ordered tensors $[n_A^{2k}]$.
2. **`kPartialPacked`**:
   - **Spinor**: Bra-antisymmetric packed $[\binom{n_A}{k}, n_A^k]$.
   - **Scalar spin-free**: Split bra/ket symmetric pair packing (`WickPackingKind::kSplitPairs`, $[\binom{n_A^2+1}{2}, \binom{n_A^2+1}{2}]$ for rank 4).
3. **`kFullPacked` (`RDMLayoutPolicy::kPacked`)**:
   - **Spinor**: Full particle colexicographic packing (`WickPackingKind::kAntisymmetricGroups`, $[\binom{n_A}{k}, \binom{n_A}{k}]$), computed directly by `CIPackedRDMFromDeterminantsInto<k>` without ever allocating $n_A^{2k}$. At `n_A = 16` (`complex128`), rank-4 RDM shrinks from **64.00 GiB → 50.54 MiB** (**1,296.6×**).
   - **Scalar spin-free**: Full multiset joint-pair packing (`WickPackingKind::kJointPairs`, size $\binom{n_A^2+3}{4}$), computed directly by `CISpinFreeCanonicalRDM4JointPackedFromDeterminantsInto` without allocating $n_A^8$. At `n_A = 8`, total 0–4 RDM memory shrinks from **130.03 MiB → 7.88 MiB** (**16.5×**).
4. **Zero-copy reverse adjoint**: For off-diagonal state pairs $(b < k)$, the reverse pair $(k, b)$ reuses the packed $(b, k)$ buffer via an index-swapped conjugate `WickContractionInput` view (`BindRDMLeaf(..., /*adjoint=*/true)`) with zero extra RDM allocation or determinant replay.

### Calibrated `kAuto` Selection

After N2 generic panel optimization (`WickFastBinomial`, pre-decoded tile coordinates, `kMaxPanelTile = 256`, workspace leaf rebinding):
- **Spinor (`std::complex<double>`)**: Always selects `kFullPacked` (fastest and smallest at every $n_A$).
- **Scalar (`double`)**: Selects `kFullPacked` for $n_A \ge 6$ and `kDense` for $n_A < 6$. At `C2 / cc-pVTZ CAS(8,8)` (`n_A = 8`), `FullPacked` is both **16.5× smaller** and **2.52× faster end-to-end** than `Dense` (`0.342 s` vs `0.863 s`, `0.000e+00 Eh` difference).

---

## 3. Exact Symmetry Blocking (Point Groups & Relativistic Double Groups)

`ICSymmetryInfo` (`src/ic/spaces.hpp`, `src/ic/integrals.hpp`) automatically extracts orbital irreps from `SCFPointGroupStateView`:

- **Scalar Abelian point groups** (`C1`, `Ci`, `C2`, `Cs`, `C2h`, `C2v`, `D2`, `D2h` — up to **8 exact blocks**).
- **Relativistic double point groups** (`C1*`–`D2h*`): Maps non-Abelian quaternion groups (`D2*`, `C2v*`, `D2h*`) onto their exact maximal Abelian diagonal subgroup `CIDoubleGroupDiagonal<Group>` (for `D2h*` Fluorine, `C2h*` gives **4 exact bosonic/fermionic blocks**, partitioning the `11,616 × 11,616` `AAAV`/`CAAA` matrices into `{3204, 2604, 2604, 3204}` blocks — an **~11–14×** speedup in `EighInto` and **~16×** smaller single-block eigenproblem!).
- **Safeguards**:
  - `ICMOIntegrals::Semicanonicalize` diagonalizes inactive/external generalized Fock per irrep so orbital symmetry labels remain exact.
  - `ICReference::InferStateSymmetry` determines and self-verifies model-state irreps from the determinant CI space.
  - Symmetry irreps propagate end-to-end into `CIPackedSymmetryRDMFromDeterminantsInto`, `WickAbelianGroup` / `WickTensorSymmetry` block-lowered Wick panels, direct symmetry-filtered `ICAssembleActiveMatrixBlock`, and `EighInto`.
  - `SolveFICOrMSFICFromPrepared` audits off-block leakage (`off_block_leak`) and disables blocking automatically if any symmetry violation is detected, or when `options.use_symmetry = false`.

### Audited Kramers Time-Reversal Covariance (`ICTimeReversalPolicy`)

For relativistic multistate calculations with Kramers-paired orbitals and states (`options.time_reversal = ICTimeReversalPolicy::kAuto`, default), `ICAuditTimeReversal<T>` numerically verifies orbital $\Theta^2=-1$, active 1e/2e Hamiltonian and Fock $\Theta$-invariance, exact determinant-space monomial state sewing and model-space closure, and SA-weight/density covariance before enabling pair-orbit reuse. On `F` `SA6` (`6` states, `21` unique upper-triangle pairs), audited pair-orbit reuse evaluates **`12`** representative pairs instead of **`21`** (`36 → 18` Dyall calls) and synthesizes partner RDMs and active Metric/Dyall/Fock blocks via the method-neutral `WickSemilinearTransform` primitive (`max_h_diff = 2.99e-16`), both in-core and in HDF5 out-of-core mode. Any failed audit falls back automatically to full evaluation (`kOff`) under `kAuto` or throws under `kForce`.

---

## 4. Preflight Memory Planning, HDF5 Out-of-Core Streaming, and MPI+OpenMP

### Memory Budgets & Preflight Admission (`NEVPT2EstimatePlan`)

> [!IMPORTANT]
> AutoQC's `AcquireDefaultResources()` defaults to **`AUTOQC_MEMORY=256MiB`** and **`AUTOQC_THREADS=1`**. For large molecular or spinor NEVPT2 calculations, set:
> ```bash
> export AUTOQC_MEMORY=56GiB
> export AUTOQC_THREADS=8
> export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
> ```
> alongside `Mole::Create()...MaxMemory(MB)` and (optionally) `NEVPT2Options::memory_budget_bytes`.

Include `nevpt2/plan.hpp` to call `NEVPT2EstimatePlan<T>` without instantiating the solver.
With fixed spaces, class selection, model size and options, the query works in
a constant expression. Pass actual symmetry block sizes when known. Execution
checks the retained model, live allocations and the common rank budget again.

- `incore_resident_bytes` includes the active bundle, tuple table and the
  larger of the streamed RDM pair and the class solver workspace.
- `outcore_resident_bytes` includes the sources, tuples, a bounded I/O buffer
  (64 KiB to 4 MiB) and the larger of the solve and restore workspaces.
- The FIC block accounts for metric whitening, diagonalization and four
  bounded multi-RHS panels. SC charges its row workspace separately.

With `NEVPT2Storage::kAuto`, the in-core plan has priority. Each candidate must
fit together with its response workspace requirement as encoded by
`fits_in_core` or `fits_out_of_core`. The planner uses 85% of a finite budget.
When streaming is needed, it keeps the smallest complete classes together up
to the remaining capacity. An explicit in-core request above budget or an
irreducible block that cannot fit in either mode fails with
`ArrayErrorCode::kWorkspace`.

### HDF5 Out-of-Core Execution (`ScratchSession` + `IOPlan`)

Hybrid SC and QD stream the six retained metric matrices and diagonal Dyall commutators to HDF5 and read tiles as each state-specific row is solved. Hybrid FIC and MS-FIC use the same six-class plan with their existing FIC tile solver. Native response files remain in the response session's scratch directory.

A prepared hybrid FIC calculation can request HDF5 at execution. Its resident preparation still counts against the run's memory budget.

When out-of-core is active (`AUTOQC_USE_HDF5=1`), `RunFICOrMSFICNEVPT2OutOfCore` opens a rank-local `ScratchSession` (`StorageScope::kRankLocal`, `ScratchRetention::kDelete`, rank-stamped `run_key`) and writes/reads only the large active matrices (`AAAV`/`CAAA` and any class exceeding `spill_threshold_bytes`) tile-by-tile through `HdfFile`, `HdfDataset<T, 2>`, and `IOPlan<T, 2>`:
1. Tile-streamed `(b, k)` Wick evaluation writes `[d_act, d_act]` tiles directly to HDF5.
2. Tile-by-tile Dyall restoration applies the $(b, k)$ shift without materializing the full `[n_m * d_act, n_m * d_act]` matrix.
3. Per-symmetry-block row-slab assembly reads each irrep block into its compact `[n_b, n_b]` matrix for `ICMetricSpace::Build`, `EighInto`, and external-tuple solve.
4. `scratch.Finish(true)` deletes all temporary HDF5 scratch files on exit and reports exact `spill_bytes_written`, `spill_bytes_read`, and `io_seconds`.

### MPI + OpenMP Strategy

- **Active pair preparation (`ICPrepareBundle`)**: Determinant references generate their assigned upper-triangle pairs on the owner rank. Native Block2 references evaluate densities collectively in a fixed order, publish each pair to its selected rank, and run Wick contractions on that owner.
- **Hybrid response**: With two MPI ranks on one node and multiple columns in the same native symmetry block, ranks alternate column ownership. Each owner solves and verifies its complete columns with a local MPO and its existing native frame and thread budget. Both ranks publish their private response copies before rank zero contracts the full coupling, overlap, and functional defect. Single-column blocks, larger MPI groups, and ranks on different nodes follow the collective native sweep schedule.
- **Symmetry-block-distributed solve**: In both in-core and HDF5 out-of-core `FIC`/`MS-FIC`, symmetry blocks are distributed across MPI ranks (`b % n_ranks == my_rank`) and reduced via `context->Sum`.
- **Single-state (`n_states = 1`) recommendation**: Prefer **1 MPI rank per socket** with OpenMP + threaded MKL inside the socket; multi-rank MPI is most beneficial for multistate references (`n_states >= 4`, e.g., Fluorine SA6 with 21 state pairs and 4 `C2h*` blocks) or multi-node memory aggregation.
- **OpenMPI under Slurm**: Request enough Slurm tasks for all ranks and enough CPUs per task for their OpenMP threads. Bind each rank to its disjoint core set, for example with `mpiexec -n <P> --map-by slot:PE=<T> --bind-to core --report-bindings`, and match the AutoQC, OpenMP, and BLAS thread limits to the allocation.

---

## 5. Build-Time Wick Codegen Manifest Summary

Generated by `tools/wick_codegen.cpp --icmr nevpt2` (`generated/ic/icmr_manifest.txt`):

| Generated Program | Outputs | Max RDM Rank | Original Steps | CSE Binary Steps | Shared Hits |
|---|---:|---:|---:|---:|---:|
| `ICSpinorActiveMetric` | 17 / 17 | 3 | 24 | 7 | 13 |
| `ICSpinorActiveDyall` | 14 / 17 | 4 | 239 | 49 | 137 |
| `ICSpinorActiveFock` | 17 / 17 | 4 | 159 | 34 | 93 |
| `ICSpinorRHS` | 11 / 11 | 3 | 30 | 27 | 3 |
| `ICScalarActiveMetric` | 27 / 27 | 3 | 42 | 10 | 25 |
| `ICScalarActiveDyall` | 22 / 27 | 4 | 524 | 139 | 225 |
| `ICScalarActiveFock` | 27 / 27 | 4 | 264 | 46 | 161 |
| `ICScalarRHS` | 12 / 12 | 3 | 56 | 39 | 7 |

---

## 6. Verified Benchmarks & Cross-Code Validation

All measurements below were recorded on Slurm compute nodes (`dual Intel Xeon Gold 6544Y`, 2×16 cores, AVX-512, Clang 21.1.8, Intel MKL 2025.0.0, OpenMPI 5.0.6, HDF5 1.14.5).

### 6.1 Scalar Cross-Code & Exact Symmetry Validation (All-Electron)

| Benchmark | Method | AutoQC (`Eh`) | External Reference (`Eh`) | `\|ΔE\|` | Symmetry / Notes |
|---|---|---:|---:|---:|---|
| **S1** Nonzero-4-RDM Oracles & Scalar–Spinor (`H2O CAS(6,5)`, `LiH`) | Real/complex full-matrix oracle; scalar vs spinor FIC & `kSpatialGrouped` SC | Exact match | Independent determinant oracle | `<= 1.3e-9 Eh` (FIC), `1.4e-14 Eh` (`kSpatialGrouped` SC) | Native spinor SC differs from scalar SC by `-1.41e-5 Eh` as expected physically |
| **S2** `O2 / cc-pVDZ` triplet `CAS(8,6)` (1.2075 Å) | `SC-NEVPT2` | `-149.9578545274` | Molpro 2022: `-149.9578545269`<br>PySCF/Block2: `-149.9578545102 / .5112` | **`0.45 nEh`** (Molpro)<br>`16–17 nEh` (PySCF/B2) | `D2h` vs `C1`: `1.24e-7 Eh` (SC orbital non-invariance) |
| **S2** `O2 / cc-pVDZ` triplet `CAS(8,6)` (1.2075 Å) | `FIC-NEVPT2` | `-149.9601502645` | Molpro 2022: `-149.9601502641`<br>Block2: `-149.9601502456` | **`0.37 nEh`** (Molpro)<br>`18.9 nEh` (Block2) | `D2h` (8 blocks, `0.0277 s`) vs `NoSym`: **`0.000e+00 Eh`**; vs `C1` (`0.134 s`): `0.14 nEh` (`4.85×` faster) |
| **S3** `LiF / aug-cc-pVDZ` SA2 `CAS(2,2)` (`R = 3.0–7.0 Å`) | `QD-SC` (VV / Bloch) & `MS-FIC` (MS-MR / SS-SR) | Avoided crossing at `R = 6.5 Å`: `QD-VV = [-106.989201, -106.987421]` (`Δ = 1.78 mEh`) | Distinct `QD-VV` vs `QD-Bloch` (`2.5–11 µEh` across scan); `C2v` `1¹Σ⁺/2¹Σ⁺` | Internal oracle & unitary invariance verified to `7e-14 Eh` | Note: bundled `def2-tzvp.1.nw` has an upstream catalog parse issue; `aug-cc-pvdz` matches `examples/13_mr_multistate.cpp` |
| **S4** `N2 / cc-pVDZ` `CAS(6,6)` (1.1 Å) | `SC` / `FIC` | `-109.2464550587` / `-109.2476245928` | PySCF/Block2: `-109.2464550581` / `-109.2476245912` | **`0.6 nEh`** / **`1.6 nEh`** | `D2h` (8 blocks) vs `NoSym`: **`0.000e+00 Eh`** (`r_kept = 202/222`, `cond = 4.04e8`) |
| **S4** `N2 / cc-pVDZ` `CAS(6,6)` (2.5 Å) | `SC` / `FIC` | `-108.9308574043` / `-108.9309812203` | PySCF/Block2: `-108.9308574064` / `-108.9309812226` | **`2.1 nEh`** / **`2.3 nEh`** | `D2h` (8 blocks) vs `NoSym`: **`0.000e+00 Eh`** (`r_kept = 202/222`, `cond = 5.66e7`) |
| **S5** `C2 / cc-pVTZ` `CAS(8,8)` (1.242 Å) | `SC` / `FIC` | `-75.7794036462` / `-75.7812883752` | Block2: `-75.7794039921` / `-75.7812887735` | `0.35 µEh` / `0.40 µEh` (CASSCF orb tol) | All 3 RDM layouts, `D2h` vs `NoSym`, and HDF5 OOC match to **`0.000e+00 Eh`** |

### 6.2 Relativistic Spinor Fluorine (`SA6 CAS(7e, 16 spinors)`) Validation & Speedup

| System & Mode | Model | `²P₁/₂ − ²P₃/₂` Gap (`cm⁻¹`) | `q_spr` / `d_spr` (`cm⁻¹`) | `E₀` (`Eh`) | Reference Comparison | Wall Time (8 cores) | Speedup vs Baseline |
|---|---|---:|---:|---:|---|---:|---:|
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(MS-MR)` | 6 (full end-to-end) | `577.1315` | `2.75e-7` / `3.12e-9` | `-99.7020690909` | Exact match vs W0 (`max_h_diff = 2.99e-16`) | **`46.93 s`** (`OMP=8`) / **`42.57 s`** (`MPI 2×4`), `9.63 GiB` RSS | **`16.96×–18.7×`** vs N1 `795.76 s` (`2.75×–3.03×` vs N4 `129.06 s`) |
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(MS-MR)` | 6 / 4+2 (from `Prepare`) | `577.1315` / `577.6347` | `<= 2.8e-7` / `6.2e-9` | `-99.7020690909` | `+0.5032 cm⁻¹` grouped shift; `0` RDM calls | `36.00 s` / `23.18 s` | Shared prep reused across 4 modes |
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(SS-SR)` | 6 / 4+2 (from `Prepare`) | `577.3005` / `577.2912` | `0.489` / `6.2e-9` | `-99.7020646151` | `0` RDM calls | `24.52 s` / `13.54 s` | Shared prep reused |
| **R1** `F cc-pVTZ-DK X2C1e` `QD-SC` VV / Bloch | 6 | `559.7806` / `559.6869` | `39.74` / `34.87` (SC non-inv.) | `-99.7013461848` | Distinct VV vs Bloch; `12` RDM calls | **`9.66 s` / `9.62 s`** (`wick = 1.11 s`) | **`12.5×`** vs N1 `120.66 s` (`3.87×–4.36×` vs N4) |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(MS-MR)` | 6 (full end-to-end, 64 GiB) | **`401.990037`** | **`1.22e-7` / `6.24e-9`** | `-99.7364476607` | `socutils`: `401.990072 cm⁻¹` (**`Δ = 0.000035 cm⁻¹`**) | **`54.50 s`** (`wick = 5.63 s`, `10.51 GiB` RSS) | **`12.6×` wall / `25.2×` core-hrs** vs 16c `688 s` (`2.42×` vs N4 `131.97 s`) |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(MS-MR)` | 4+2 (from `Prepare`, N4) | **`402.529093`** | **`9.98e-8` / `0.0`** | `-99.7364468802` | `socutils`: `402.511240 cm⁻¹` (`+0.54 cm⁻¹` shift) | `25.63 s` solve | **`5.06×` wall / `10.1×` core-hrs** vs 16c `129.6 s` |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(SS-SR)` | 6 / 4+2 (from `Prepare`, N4) | `402.1582` / `402.1462` | `0.813` / `3.1e-9` | `-99.7364435708` | `socutils`: `402.1687` / `402.1555 cm⁻¹` | `25.78 s` / `15.32 s` | **`8.14×` / `5.80×` wall** vs 16c |
| **R2** `F dyall-v3z X2CAMF(Breit)` `QD-SC` VV / Bloch | 6 | `389.1485` / `388.2350` | `24.70` / `18.23` | `-99.7356157385` | Distinct VV vs non-Hermitian Bloch | **`13.19 s` / `13.04 s`** (`wick = 1.16 s`) | **`12.8×` wall / `25.6×` core-hrs** vs 16c `167.7 s` (`3.30×–3.38×` vs N4) |

### 6.3 N1 → W5 Optimization Progression (`F cc-pVTZ-DK X2C1e SA6 MS-MR`, OMP=8)

| Milestone | Wall (s) | Speedup | Plan (s) | Wick Exec (s) | Asm (s) | Restore (s) | Metric Eigh (s) | Dyall Eigh (s) | Solve (s) | `rdm_calls` | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N1 Baseline** (no sym, pre-N2 panels) | `795.76` | `1.00×` | `35.71` | `312.11` | `12.03` | `16.19` | `262.23` | `85.27` | `30.22` | `21` | `18,983` |
| **N2** (fast Wick panels + `C2h*` 4-block sym) | `137.80` | `5.77×` | `1.95` | `78.62` | `11.79` | `1.95` | `24.15` | `6.02` | `2.62` | `21` | `14,533` |
| **N3+N4** (W0 baseline: hoisted OpenMP asm, BLAS semi/null) | `129.06` | `6.17×` | `1.15` | `79.35` | `5.28` | `1.96` | `23.97` | `6.01` | `0.73` | `21` | `12,189` |
| **W1** (panel microkernels + `TrustedDense` K-reduction) | `83.32` | `9.55×` | `1.14` | `34.80` | `5.13` | `2.01` | `24.12` | `6.02` | `0.73` | `21` | `12,359` |
| **W3** (canonical outputs + single-writer packed intermediates) | `61.37` | `12.97×` | `0.85` | `15.01` | `5.13` | `2.01` | `24.10` | `6.02` | `0.73` | `21` | `10,093` |
| **W4a** (`WickAbelianGroup` `C2h*` lowering + sym RDM/asm) | `56.76` | `14.02×` | `0.41` | `10.72` | `0.47` | `2.01` | `24.17` | `6.04` | `0.72` | `21` | `10,053` |
| **W4b / W5** (+ audited Kramers pair-orbit reuse, `cu11` 8c) | **`46.93`** | **`16.96×`** | **`0.46`** | **`4.30`** (`72.6×`) | **`0.40`** | **`2.04`** | **`22.84`** | **`5.54`** | **`0.72`** | **`12`** | **`9,863`** |

### 6.4 Exact RDM Layout Sweep (`C2 / cc-pVTZ CAS(8,8)`, `D2h` 8 blocks, OMP=8, W5)

| Layout / Mode | `E_tot` (`Eh`) | Wall (s) | RDM Gen (s) | Wick Exec (s) | Eigh (s) | RDM MiB | Spill Wr / Rd (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FIC Dense` (`D2h`) | `-75.7812883752` | `0.8807` | `0.7621` | `0.0335` | `0.0254` | `130.03` | `0 / 0` |
| `FIC PartialPacked` (`D2h`) | `-75.7812883752` | `0.4219` | `0.3057` | `0.0426` | `0.0253` | `35.04` | `0 / 0` |
| **`FIC FullPacked` (`D2h`, `kAuto`)** | **`-75.7812883752`** | **`0.2959`** | **`0.1844`** | **`0.0376`** | `0.0253` | **`7.88`** | `0 / 0` |
| `FIC FullPacked` (`NoSym`, 1 block) | `-75.7812883752` | `0.4238` | `0.1844` | `0.0787` | `0.1138` | `7.88` | `0 / 0` |
| `FIC FullPacked` (`D2h`, HDF5 OOC) | `-75.7812883752` | `0.3294` | `0.1837` | `0.0376` | `0.0264` | `7.88` | `12.86 / 81.17` |
| `SC FullPacked` (`D2h`) | `-75.7794036462` | `0.2488` | `0.1850` | `0.0365` | `0.0000` | `7.88` | `0 / 0` |

### 6.5 Memory Budget Sweep (`R2 F-full dyall-v3z X2CAMF(Breit) SA6 MS-MR`, OMP=8, W5)

| Budget | Mode Selected (`kAuto`) | Planned InCore / OOC | Wall (s) | Wick Exec (s) | I/O (s) | Spill Wr / Rd (MiB) | Peak Process RSS (MiB) | `E₀` (`Eh`) & Gap (`cm⁻¹`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `1 GiB` (`kInCore`) | **Preflight Rejected** | `8.62 / 0.98 GiB` | — | — | — | — | — | Clean `kWorkspace` error before allocation |
| **`4 GiB`** | **HDF5 Out-of-Core** | `8.62 / 0.98 GiB` | **`109.11`** | `5.76` | `42.56` | `12,353 / 65,885` | **`2,769.3`** (`2.70 GiB`) | `-99.7364476607`, `401.990037 cm⁻¹` (`Δ = 0.0`) |
| **`8 GiB`** | **HDF5 Out-of-Core** | `8.62 / 0.98 GiB` | **`109.12`** | `5.59` | `42.51` | `12,353 / 65,885` | **`2,814.1`** (`2.75 GiB`) | `-99.7364476607`, `401.990037 cm⁻¹` (`Δ = 0.0`) |
| **`16 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | **`54.91`** | `5.63` | `0.00` | `0.0 / 0.0` | `10,763.7` | `-99.7364476607`, `401.990037 cm⁻¹` (`Δ = 0.0`) |
| **`32 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | **`55.16`** | `5.64` | `0.00` | `0.0 / 0.0` | `10,763.7` | `-99.7364476607`, `401.990037 cm⁻¹` (`Δ = 0.0`) |
| **`64 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | **`54.50`** | `5.63` | `0.00` | `0.0 / 0.0` | `10,763.7` | `-99.7364476607`, `401.990037 cm⁻¹` (`Δ = 0.0`) |

*Note:* Peak process RSS at `4 GiB` (`2,769.3 MiB`, down from `4,978.5 MiB` pre-W3) includes the resident upstream `X2CAMF` + `SA6-CASSCF` + `AO2MO` data and MKL/HDF5 runtime pages outside NEVPT2's `0.98 GiB` controlled OOC working set, achieving a **3.89×** process RSS reduction vs In-Core with exact 10-digit energy agreement.

### 6.6 OpenMP & Fixed-Core MPI Scaling

#### `C2 / cc-pVTZ CAS(8,8)` (`D2h`, `FullPacked`, single state)

| Config | Build | Wall (s) | Wick Exec (s) | Eigh (s) | Solve (s) | `E_tot` (`Eh`) |
|---|---|---:|---:|---:|---:|---:|
| `OMP=1` | `build/` | `0.9238` | `0.5405` | `0.0222` | `0.0114` | `-75.7812883752` |
| `OMP=4` | `build/` | `0.4400` (`2.10×`) | `0.1545` (`3.50×`) | `0.0227` | `0.0114` | `-75.7812883752` |
| `OMP=8` | `build/` | `0.3491` (`2.65×`) | `0.0903` (`5.99×`) | `0.0230` | `0.0115` | `-75.7812883752` |
| `MPI 1×8` | `build-mpi/` | `0.3506` (`+0.4%`) | `0.0904` | `0.0234` | `0.0116` | `-75.7812883752` |
| `MPI 2×4` | `build-mpi/` | `0.4235` | `0.1566` | `0.0157` (`1.49×`) | `0.0079` (`1.47×`) | `-75.7812883752` |
| `MPI 4×2` | `build-mpi/` | `0.6118` | `0.3090` | `0.0099` (`2.36×`) | `0.0036` (`3.22×`) | `-75.7812883752` |

#### `F / cc-pVTZ-DK X2C1e SA6` (`C2h*` 4 blocks, `FullPacked`, 6 states / 12 TR orbits, W5)

| Config | Build | Wall (s) | Wick Exec (s) | Metric+Dyall Eigh (s) | Solve (s) | `E₀` (`Eh`) & Gap (`cm⁻¹`) |
|---|---|---:|---:|---:|---:|---|
| `OMP=1` | `build/` | `223.75` | `31.98` | `149.75` | `3.46` | `-99.7020690924`, `577.1315` |
| `OMP=4` | `build/` | `71.72` (`3.12×`) | `9.12` (`3.51×`) | `43.74` (`3.42×`) | `1.08` (`3.19×`) | `-99.7020690942`, `577.1315` |
| `OMP=8` | `build/` | `46.93` (`4.77×`) | `4.30` (`7.44×`) | `28.37` (`5.28×`) | `0.72` (`4.77×`) | `-99.7020690909`, `577.1315` |
| `MPI 1×8` | `build-mpi/` | `47.01` (`+0.18%`) | `4.30` | `28.45` | `0.72` | `-99.7020690909`, `577.1315` |
| **`MPI 2×4`** | `build-mpi/` | **`42.57`** (**`5.26×`** vs 1c, **`18.7×`** vs N1) | `4.29` (`7.45×`) | **`21.86`** (`6.85×`) | `0.55` (`6.32×`) | `-99.7020690942`, `577.1315` |
| `MPI 4×2` | `build-mpi/` | `51.02` (`4.39×` vs 1c) | **`3.65`** (`8.76×`) | `24.16` | **`0.43`** (`8.06×`) | `-99.7020690924`, `577.1315` |

---

## 7. Known Scientific Conventions & Limitations

- **Degenerate-orbital SC / QD-SC non-invariance**: `SC-NEVPT2` and `QD-SC-NEVPT2` are intrinsically sensitive to rotations among degenerate orbitals or degenerate model states (`O2` $\pi_x/\pi_y$, Fluorine $^2P_{3/2}$), whereas `FIC-NEVPT2` and `MS-FIC-NEVPT2(MS-MR)` are strictly unitary-invariant.
- **Large-block Gram refinement**: For metric blocks with $n > 256$, Gram refinement uses double-precision BLAS GEMM rather than 80-bit `long double` congruence; `ICMetricSpace` checks against the condition-number floor (`~1e-15 * cond(S)`) and emits an explicit level-2 warning whenever the defect exceeds the strict `1e-10` threshold while remaining within the physical condition floor.
- **DMRG / MPS provider**: See [Native DMRG references](dmrg_icmr.md) for the installed Block2 dependency, accepted-state lifetime, and execution examples.
