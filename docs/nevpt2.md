# AutoQC NEVPT2: Scientific Contracts, Public API, and HPC Architecture

AutoQC implements exact **strongly contracted (`SC`)**, **fully/partially internally contracted (`FIC/PC`)**, **quasi-degenerate strongly contracted (`QD-SC`)**, and **multistate fully internally contracted (`MS-FIC`)** second-order *n*-electron valence state perturbation theory (**NEVPT2**) in both **real scalar spin-free** (`double`) and **complex relativistic spinor** (`std::complex<double>`) representations (`src/nevpt2/nevpt2.hpp`).

All implementations use **exact normal-ordered 0–4 RDMs/TRDMs** (no cumulant approximation, rank truncation, density fitting/Cholesky decomposition, or implicit contracted-RDM approximation) driven by build-time-generated Wick programs (`tools/wick_codegen.cpp` → `generated/ic/nevpt2_kernels.hpp`) and method-neutral panel/tile execution (`src/wick/packed.hpp`, `src/wick/program.hpp`).

For the broader ICMR suite (`CASPT2` and `FIC-MRCISD`), see [`docs/icmr.md`](icmr.md).

---

## 1. Public C++23 SDK (Orthogonal Options & Shared Preparation)

Users construct NEVPT2 directly from an accepted `HF` + `MCSCFResult` (or from explicit `ICMOIntegrals<T>` + `ICReference<T>`). Users never manually build 0–4 RDMs, allocate solver workspaces, or invoke MPI collectives.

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
| `use_symmetry` | `bool` | `true` (default: uses point-group / double-group diagonal Abelian blocks when present); `false` forces full unblocked solve |
| `semicanonicalize` | `bool` | `true` (default: per-irrep diagonalization of inactive/external generalized Fock); `false` retains raw MO basis with explicit off-diagonal audit |
| `level_shift` | `double` | Real denominator shift $\eta$ (default `0.0`, full-matrix norm correction when $\eta \ne 0$) |
| `metric_threshold` | `double` | Metric linear-dependency cutoff (default `1e-8`, matching `socutils`/Block2) |
| `memory_budget_bytes` | `std::size_t` | Optional explicit byte ceiling (in addition to `MoleSpec::MaxMemory(MB)` and `AUTOQC_MEMORY`) |
| `scratch_dir` | `std::string_view` | Optional directory override for HDF5 out-of-core `ScratchSession` |
| `variant` | `std::optional<NEVPT2Variant>` | Backwards-compatible legacy selector (`kSC`, `kFIC`, `kQDSC`, `kQDSCBloch`, `kMSFICSSSR`, `kMSFICMSMR`); conflicting orthogonal + legacy fields are rejected explicitly |

Every run returns `NEVPT2Result<T>` containing `e_ref`, `e_corr`, `e_total`, `total_energies`, `h_eff`, `class_reports`, `wall_seconds`, and `profile` (`NEVPT2ProfileReport` with per-phase wall timings, `rdm_generation_count`, `rdm_peak_bytes`, `rdm_layout_used`, `storage_used`, `spill_bytes_written`, `spill_bytes_read`, `io_seconds`, and `peak_rss_bytes`).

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
  - `SolveFICOrMSFICFromPrepared` audits off-block leakage (`off_block_leak`) and disables blocking automatically if any symmetry violation is detected, or when `options.use_symmetry = false`.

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

Before allocating large active metric/Dyall matrices, `NEVPT2EstimatePlan<T>` computes exact estimates from build-time manifest metadata (`ICScalarActiveDyallMeta` / `ICSpinorActiveDyallMeta`):
- `rdm_pair_bytes` (1 streamed `(b, k)` pair in the selected layout)
- `resident_bundle_bytes` (in-core metric + Dyall + source bundle)
- `irreducible_eigh_bytes` (largest symmetry-block `Eigh` working set)
- `outcore_resident_bytes` (HDF5 out-of-core working set)

Under `storage = NEVPT2Storage::kAuto`, AutoQC executes **in-core with zero disk spill** when `resident_bundle_bytes + irreducible_eigh_bytes <= 0.85 * effective_budget_bytes`, and automatically switches to **HDF5 out-of-core** (`RunFICOrMSFICNEVPT2OutOfCore`) when the in-core footprint exceeds the budget while `outcore_resident_bytes` fits. If `kInCore` is requested above budget (or the irreducible single-block `Eigh` exceeds budget even out-of-core), preflight rejects immediately with `ArrayErrorCode::kWorkspace` before allocation.

### HDF5 Out-of-Core Execution (`ScratchSession` + `IOPlan`)

When out-of-core is active (`AUTOQC_USE_HDF5=1`), `RunFICOrMSFICNEVPT2OutOfCore` opens a rank-local `ScratchSession` (`StorageScope::kRankLocal`, `ScratchRetention::kDelete`, rank-stamped `run_key`) and writes/reads only the large active matrices (`AAAV`/`CAAA` and any class exceeding `spill_threshold_bytes`) tile-by-tile through `HdfFile`, `HdfDataset<T, 2>`, and `IOPlan<T, 2>`:
1. Tile-streamed `(b, k)` Wick evaluation writes `[d_act, d_act]` tiles directly to HDF5.
2. Tile-by-tile Dyall restoration applies the $(b, k)$ shift without materializing the full `[n_m * d_act, n_m * d_act]` matrix.
3. Per-symmetry-block row-slab assembly reads each irrep block into its compact `[n_b, n_b]` matrix for `ICMetricSpace::Build`, `EighInto`, and external-tuple solve.
4. `scratch.Finish(true)` deletes all temporary HDF5 scratch files on exit and reports exact `spill_bytes_written`, `spill_bytes_read`, and `io_seconds`.

### MPI + OpenMP Strategy

- **Pair-level owner-local preparation (`ICPrepareBundle`)**: Unique upper-triangle state pairs $(b \le k)$ are load-balanced (off-diagonal pairs first) and distributed owner-locally across MPI ranks (`p_idx = my_rank; p_idx += n_ranks`), so each rank computes its own 0–4 RDMs and Wick contractions without collective traffic inside `ComputeRDM`, followed by a single reduction of the compact active matrices after Wick scratch buffers are released.
- **Symmetry-block-distributed solve**: In both in-core and HDF5 out-of-core `FIC`/`MS-FIC`, symmetry blocks are distributed across MPI ranks (`b % n_ranks == my_rank`) and reduced via `context->Sum`.
- **Single-state (`n_states = 1`) recommendation**: Prefer **1 MPI rank per socket** with OpenMP + threaded MKL inside the socket; multi-rank MPI is most beneficial for multistate references (`n_states >= 4`, e.g., Fluorine SA6 with 21 state pairs and 4 `C2h*` blocks) or multi-node memory aggregation.
- **OpenMPI 5 under Slurm**: Always launch with `mpirun --bind-to none -np <P>` and matching `OMP_NUM_THREADS=<T> MKL_NUM_THREADS=<T> AUTOQC_THREADS=<T>`.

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
| **S3** `LiF / aug-cc-pVDZ` SA2 `CAS(2,2)` (`R = 3.0–7.0 Å`) | `QD-SC` (VV / Bloch) & `MS-FIC` (MS-MR / SS-SR) | Avoided crossing at `R = 6.5 Å`: `QD-VV = [-106.989201, -106.987421]` (`Δ = 1.78 mEh`) | Distinct `QD-VV` vs `QD-Bloch` (`2.5–11 µEh` across scan); `C2v` `1¹Σ⁺/2¹Σ⁺` | Internal oracle & unitary invariance verified to `7e-14 Eh` | Note: bundled `def2-tzvp.1.nw` has an upstream catalog parse issue; `aug-cc-pvdz` matches `examples/icmr_lif_ms.cpp` |
| **S4** `N2 / cc-pVDZ` `CAS(6,6)` (1.1 Å) | `SC` / `FIC` | `-109.2464550587` / `-109.2476245928` | PySCF/Block2: `-109.2464550581` / `-109.2476245912` | **`0.6 nEh`** / **`1.6 nEh`** | `D2h` (8 blocks) vs `NoSym`: **`0.000e+00 Eh`** (`r_kept = 202/222`, `cond = 4.04e8`) |
| **S4** `N2 / cc-pVDZ` `CAS(6,6)` (2.5 Å) | `SC` / `FIC` | `-108.9308574043` / `-108.9309812203` | PySCF/Block2: `-108.9308574064` / `-108.9309812226` | **`2.1 nEh`** / **`2.3 nEh`** | `D2h` (8 blocks) vs `NoSym`: **`0.000e+00 Eh`** (`r_kept = 202/222`, `cond = 5.66e7`) |
| **S5** `C2 / cc-pVTZ` `CAS(8,8)` (1.242 Å) | `SC` / `FIC` | `-75.7794036462` / `-75.7812883752` | Block2: `-75.7794039921` / `-75.7812887735` | `0.35 µEh` / `0.40 µEh` (CASSCF orb tol) | All 3 RDM layouts, `D2h` vs `NoSym`, and HDF5 OOC match to **`0.000e+00 Eh`** |

### 6.2 Relativistic Spinor Fluorine (`SA6 CAS(7e, 16 spinors)`) Validation & Speedup

| System & Mode | Model | `²P₁/₂ − ²P₃/₂` Gap (`cm⁻¹`) | `q_spr` / `d_spr` (`cm⁻¹`) | `E₀` (`Eh`) | Reference Comparison | Wall Time (8 cores) | Speedup vs Baseline |
|---|---|---:|---:|---:|---|---:|---:|
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(MS-MR)` | 6 (full end-to-end) | `577.1315` | `6.24e-8` / `6.24e-9` | `-99.7020690942` | Exact match vs N1 baseline (`0.0 Eh`) | **`129.06 s`** (`12.2 GiB` RSS) | **`6.17×`** vs N1 `795.76 s` (`19.0 GiB` RSS) |
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(MS-MR)` | 6 / 4+2 (from `Prepare`) | `577.1315` / `577.6347` | `<= 7.8e-8` / `6.2e-9` | `-99.7020690942` | `+0.5032 cm⁻¹` grouped shift; `0` RDM calls | `40.53 s` / `27.29 s` | Shared prep reused across 4 modes |
| **R1** `F cc-pVTZ-DK X2C1e` `MS-FIC(SS-SR)` | 6 / 4+2 (from `Prepare`) | `577.3023` / `577.2927` | `0.373` / `6.2e-9` | `-99.7020643632` | `0` RDM calls | `24.95 s` / `14.94 s` | Shared prep reused |
| **R1** `F cc-pVTZ-DK X2C1e` `QD-SC` VV / Bloch | 6 | `558.1169` / `557.9568` | `36.85` / `36.80` (SC non-inv.) | `-99.7013327264` | Distinct VV vs Bloch | **`37.34–41.95 s`** | **`3.23×`** vs N1 `120.66 s` |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(MS-MR)` | 6 (full end-to-end) | **`401.990035`** | **`8.42e-8` / `9.36e-9`** | `-99.7364476694` | `socutils`: `401.990072 cm⁻¹` (**`Δ = 0.000037 cm⁻¹`**) | **`131.97 s`** (`37.96 s` solve) | **`5.21×` wall / `10.4×` core-hrs** vs 16-core `688 s` (`7.54×` wall solve) |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(MS-MR)` | 4+2 (from `Prepare`) | **`402.529093`** | **`9.98e-8` / `0.0`** | `-99.7364468802` | `socutils`: `402.511240 cm⁻¹` (`+0.54 cm⁻¹` shift, `+0.018 cm⁻¹` vs DMRG M=1000) | **`25.63 s`** solve | **`5.06×` wall / `10.1×` core-hrs** vs 16-core `129.6 s` |
| **R2** `F dyall-v3z X2CAMF(Breit)` `MS-FIC(SS-SR)` | 6 / 4+2 (from `Prepare`) | `402.1582` / `402.1462` | `0.813` / `3.1e-9` | `-99.7364435708` | `socutils`: `402.1687` / `402.1555 cm⁻¹` | `25.78 s` / `15.32 s` | **`8.14×` / `5.80×` wall** vs 16-core |
| **R2** `F dyall-v3z X2CAMF(Breit)` `QD-SC` VV / Bloch | 6 | `389.1661` / `388.3720` | `25.09` / `19.09` | `-99.7356163515` | Distinct VV vs non-Hermitian Bloch | **`43.54 s` / `44.07 s`** | **`3.85×` wall / `7.7×` core-hrs** vs 16-core `167.7 s` |

### 6.3 N1 → N4 Optimization Progression (`F cc-pVTZ-DK X2C1e SA6 MS-MR`, OMP=8)

| Milestone | Wall (s) | Speedup | Plan (s) | Wick Exec (s) | Asm (s) | Restore (s) | Metric Eigh (s) | Dyall Eigh (s) | Solve (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N1 Baseline** (no sym, pre-N2 panels) | `795.76` | `1.00×` | `35.71` | `312.11` | `12.03` | `16.19` | `262.23` | `85.27` | `30.22` | `18,983` |
| **N2** (fast Wick panels + `C2h*` 4-block sym) | `137.80` | `5.77×` | `1.95` | `78.62` | `11.79` | `1.95` | `24.15` | `6.02` | `2.62` | `14,533` |
| **N3+N4** (+ hoisted OpenMP asm, BLAS semi/null, shared runner) | **`129.06`** | **`6.17×`** | **`1.15`** | `79.35` | **`5.28`** | **`1.96`** | **`23.97`** | **`6.01`** | **`0.73`** | **`12,189`** |

### 6.4 Exact RDM Layout Sweep (`C2 / cc-pVTZ CAS(8,8)`, `D2h` 8 blocks, OMP=8)

| Layout / Mode | `E_tot` (`Eh`) | Wall (s) | RDM Gen (s) | Wick Exec (s) | Eigh (s) | RDM MiB | Spill Wr / Rd (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FIC Dense` (`D2h`) | `-75.7812883752` | `0.8630` | `0.6968` | `0.0382` | `0.0224` | `130.03` | `0 / 0` |
| `FIC PartialPacked` (`D2h`) | `-75.7812883752` | `0.4161` | `0.2903` | `0.0618` | `0.0230` | `35.04` | `0 / 0` |
| **`FIC FullPacked` (`D2h`, `kAuto`)** | **`-75.7812883752`** | **`0.3419`** | **`0.1853`** | `0.0900` | `0.0230` | **`7.88`** | `0 / 0` |
| `FIC FullPacked` (`NoSym`, 1 block) | `-75.7812883752` | `0.4272` | `0.1821` | `0.0892` | `0.1073` | `7.88` | `0 / 0` |
| `FIC FullPacked` (`D2h`, HDF5 OOC) | `-75.7812883752` | `0.3697` | `0.1819` | `0.0913` | `0.0239` | `7.88` | `12.86 / 81.17` |
| `SC FullPacked` (`D2h`) | `-75.7794036462` | `0.2929` | `0.1814` | `0.0888` | `0.0000` | `7.88` | `0 / 0` |

### 6.5 Memory Budget Sweep (`R2 F-full dyall-v3z X2CAMF(Breit) SA6 MS-MR`, OMP=8)

| Budget | Mode Selected (`kAuto`) | Planned InCore / OOC | Wall (s) | I/O (s) | Spill Wr / Rd (MiB) | Peak Process RSS (MiB) | `E₀` (`Eh`) & Gap (`cm⁻¹`) |
|---|---|---|---:|---:|---:|---:|---|
| `1 GiB` (`kInCore`) | **Preflight Rejected** | `8.62 / 0.98 GiB` | — | — | — | — | Clean `kWorkspace` error before allocation |
| **`4 GiB`** | **HDF5 Out-of-Core** | `8.62 / 0.98 GiB` | `177.55` | `40.05` | `12,353 / 65,885` | **`4,978.5`** | `-99.7364476694`, `401.990035 cm⁻¹` (`Δ = 0.0`) |
| **`8 GiB`** | **HDF5 Out-of-Core** | `8.62 / 0.98 GiB` | `176.70` | `39.42` | `12,353 / 65,885` | **`5,022.1`** | `-99.7364476694`, `401.990035 cm⁻¹` (`Δ = 0.0`) |
| **`16 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | `132.07` | `0.00` | `0.0 / 0.0` | `13,087.2` | `-99.7364476694`, `401.990035 cm⁻¹` (`Δ = 0.0`) |
| **`32 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | `131.91` | `0.00` | `0.0 / 0.0` | `13,087.2` | `-99.7364476694`, `401.990035 cm⁻¹` (`Δ = 0.0`) |
| **`64 GiB`** | **In-Core** | `8.62 / 0.98 GiB` | `131.97` | `0.00` | `0.0 / 0.0` | `13,087.2` | `-99.7364476694`, `401.990035 cm⁻¹` (`Δ = 0.0`) |

*Note:* Peak process RSS at `4 GiB` (`4,978.5 MiB`) includes the resident upstream `X2CAMF` + `SA6-CASSCF` + `AO2MO` data and MKL/HDF5 runtime pages outside NEVPT2's `0.98 GiB` controlled OOC working set, achieving a **2.63×** process RSS reduction at only **1.34×** wall time with exact 10-digit energy agreement.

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

#### `F / cc-pVTZ-DK X2C1e SA6` (`C2h*` 4 blocks, `FullPacked`, 6 states / 21 pairs)

| Config | Build | Wall (s) | Wick Exec (s) | Metric+Dyall Eigh (s) | Solve (s) | `E₀` (`Eh`) & Gap (`cm⁻¹`) |
|---|---|---:|---:|---:|---:|---|
| `OMP=1` | `build/` | `634.65` | `430.07` | `149.88` | `3.55` | `-99.7020690941`, `577.1315` |
| `OMP=4` | `build/` | `226.50` (`2.80×`) | `149.21` (`2.88×`) | `47.45` (`3.16×`) | `1.23` (`2.89×`) | `-99.7020690942`, `577.1315` |
| `OMP=8` | `build/` | `129.06` (`4.92×`) | `79.35` (`5.42×`) | `29.98` (`5.00×`) | `0.73` (`4.86×`) | `-99.7020690942`, `577.1315` |
| `MPI 1×8` | `build-mpi/` | `129.07` (`+0.01%`) | `79.25` | `29.73` | `0.73` | `-99.7020690942`, `577.1315` |
| `MPI 2×4` | `build-mpi/` | `126.28` (`5.03×` vs 1c) | `77.71` | `25.53` | `0.61` | `-99.7020690942`, `577.1315` |
| **`MPI 4×2`** | `build-mpi/` | **`113.01`** (**`5.62×`** vs 1c, **`7.04×`** vs N1) | **`62.12`** (`6.92×`) | **`23.49`** (`6.38×`) | **`0.40`** (`8.79×`) | `-99.7020690924`, `577.1315` |

---

## 7. Known Scientific Conventions & Limitations

- **Degenerate-orbital SC / QD-SC non-invariance**: `SC-NEVPT2` and `QD-SC-NEVPT2` are intrinsically sensitive to rotations among degenerate orbitals or degenerate model states (`O2` $\pi_x/\pi_y$, Fluorine $^2P_{3/2}$), whereas `FIC-NEVPT2` and `MS-FIC-NEVPT2(MS-MR)` are strictly unitary-invariant.
- **Large-block Gram refinement**: For metric blocks with $n > 256$, Gram refinement uses double-precision BLAS GEMM rather than 80-bit `long double` congruence; `ICMetricSpace` checks against the condition-number floor (`~1e-15 * cond(S)`) and emits an explicit level-2 warning whenever the defect exceeds the strict `1e-10` threshold while remaining within the physical condition floor.
- **DMRG / MPS provider**: Excluded from this release (`src/ci/dmrg.hpp` untouched). Future MPS adapters plug into the existing `ICReference<T>::ComputeRDM` / `ICReferenceRDM<T>` contract without modifying NEVPT2 or `src/wick/`.
