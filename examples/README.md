# AutoQC Examples

[Documentation](../docs/README.md) · [Installation](../docs/installation.md) · [中文文档](../docs/zh/README.md)

Each example is a self-contained C++23 program (~30–100 lines) demonstrating one AutoQC capability cleanly without CLI boilerplate.

## Running examples

With an installed AutoQC SDK CLI:

```sh
autoqc run examples/01_mole_constexpr.cpp
autoqc run examples/06_mp2_ccsd.cpp --threads 4 --memory 2GiB
autoqc run examples/25_hbr_4c_nevpt2.cpp --memory 8GiB --threads 4
```

From a local CMake build tree (`build/` for OpenMP-only, `build-mpi/` for MPI+OpenMP):

```sh
cmake --build build --target example_01_mole_constexpr
./build/unit_test/example_01_mole_constexpr

# Hybrid MPI + OpenMP run
cmake --build build-mpi --target example_15_mpi_hybrid
mpirun -np 2 ./build-mpi/unit_test/example_15_mpi_hybrid
```

> [!NOTE]
> Examples 01–03, 05–08, 10–11, and 22–25 run with the default built-in `mdgint` backend. Examples 04 and 12–21 also exercise `libcint` (`-DAUTOQC_ENABLE_LIBCINT=ON`), and examples 09 and 16–21 require the optional native `block2` DMRG component (`-DAUTOQC_ENABLE_BLOCK2=ON`).

## Index

### 1. Compile-Time Molecule & Basis Construction

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [01_mole_constexpr.cpp](01_mole_constexpr.cpp) | Compile-time molecule & basis | `constexpr Mole::Create()`, `static_assert` on AO/shell sizes (spherical/Cartesian/spinor), per-atom mixed basis, `MaxMemory` |

### 2. Hartree–Fock (SCF) & Modular Relativistic Composition

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [02_scf_rhf_uhf_rohf_ghf.cpp](02_scf_rhf_uhf_rohf_ghf.cpp) | Non-relativistic SCF flavors | `RHF` + `Stability()`, open-shell triplet `ROHF`, `UHF`, and complex `GHF` |
| [03_scf_symmetry.cpp](03_scf_symmetry.cpp) | Point-group symmetry SCF | `Method<H, RhfWaveFunction, SymmetrySpec<PointGroupTable<kC2v>>>`, symmetry-labeled MOs |
| [04_scf_relativistic.cpp](04_scf_relativistic.cpp) | Relativistic SCF hierarchy | Type-safe `Hamiltonian` switching: `NR-RHF` → `SFX2C1e` → `X2C1e` → `X2CAMF` → 4c `DCB-DHF` (`RunWithSMH`) |
| [05_scf_custom_term.cpp](05_scf_custom_term.cpp) | Custom Hamiltonian operator | Plugging a user-defined one-body `TermEvaluator` directly into `Hamiltonian{...}` |

### 3. Single-Reference Correlation (Build-Time Wick MP2 & CCSD)

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [06_mp2_ccsd.cpp](06_mp2_ccsd.cpp) | Build-time Wick MP2 & CCSD | `CorrelatedReference`, `MP2` / `CCSD` with `WithFrozenCore` across `RHF`, `ROHF`, and `UHF` |

### 4. Exact CI / CASCI & DMRG under Symmetries

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [07_casci_symmetry.cpp](07_casci_symmetry.cpp) | Spatial CASCI symmetries | N₂ CAS(6,6) with `D2h` FixedSz BinSim, local specialization (1 and 3 roots), fixed-spin CSFs, and a `C1` reference |
| [08_casci_relativistic.cpp](08_casci_relativistic.cpp) | Relativistic spinor CASCI | 2c `X2C1e` in double group `D2h*` + Kramers (`RequireTimeReversal`) and 4c `Dirac-Coulomb` positive-energy spinors |
| [09_casci_dmrg.cpp](09_casci_dmrg.cpp) | Native `block2` DMRG | `DMRGSolver<>` (`SU2`) with `D2h` symmetry labels and explicit sweep/noise/Davidson schedule |

### 5. MCSCF / CASSCF & SA-CASSCF

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [10_mcscf_symmetry.cpp](10_mcscf_symmetry.cpp) | Point-group SA-CASSCF | `D2h` state-averaged `CASSCF` (`States(ag, b1u).Weights(...)`) with `WMK` and CSF Graph |
| [11_mcscf_relativistic.cpp](11_mcscf_relativistic.cpp) | Relativistic Kramers SA-CASSCF | `X2C1e` in `D2h*` + `RequireTimeReversal` averaging `E1g` / `E1u` Kramers doublets |

### 6. Multi-Reference Dynamic Correlation (NEVPT2, CASPT2, MRCI)

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [12_mr_single_state.cpp](12_mr_single_state.cpp) | Single-state ICMR | Reusing one `O2` triplet `CASSCF(8,6)` across `SC-NEVPT2`, `FIC-NEVPT2`, `SS-CASPT2` (unshifted & imaginary shift), and `FIC-MRCISD(+Q)` |
| [13_mr_multistate.cpp](13_mr_multistate.cpp) | Multistate ICMR | `LiF` `SA2-CASSCF(2,2)` → `QD-SC-NEVPT2` (Van Vleck & Bloch), `MS-FIC-NEVPT2` (SS-SR & MS-MR), `XMS-CASPT2`, and 2-root `FIC-MRCISD(+Q)` |
| [14_mr_relativistic_nevpt2.cpp](14_mr_relativistic_nevpt2.cpp) | Relativistic spinor NEVPT2 | `F` atom `X2CAMF(Breit)` `D2h*` Kramers `SA6-CASSCF` → `QD-SC` & shared `NEVPT2::Prepare()` (`6-root` & `4+2` subsets) for `2P_3/2–2P_1/2` SOC splitting |

### 7. Hybrid MPI + OpenMP

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [15_mpi_hybrid.cpp](15_mpi_hybrid.cpp) | MPI + OpenMP workflow | `Runtime` + `MpiTopology` + `ExecutionContext` driving `RHF → SA-CASSCF → MS-FIC-NEVPT2` across ranks |

### 8. Native DMRG Correlation

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [16_mr_dmrg.cpp](16_mr_dmrg.cpp) · [17_mr_spinor_dmrg.cpp](17_mr_spinor_dmrg.cpp) | DMRG-SCF & internally contracted methods | Accepted `DMRGSCF` `SU2` and `X2C1e` `SGF` references reused by `NEVPT2`, `CASPT2`, and `MRCI` |
| [18_mps_nevpt2.cpp](18_mps_nevpt2.cpp) · [19_mps_spinor_nevpt2.cpp](19_mps_spinor_nevpt2.cpp) | Hybrid MPS-NEVPT2 (no 4-RDM) | Water with scalar or spinor MPS response in `AAAV` and `CAAA` plus six contracted classes using at most rank-3 RDMs |
| [20_bigsite_nevpt2.cpp](20_bigsite_nevpt2.cpp) · [21_bigsite_spinor_nevpt2.cpp](21_bigsite_spinor_nevpt2.cpp) | Uncontracted BigSite-NEVPT2 & BigSite-MRCISD | All eight NEVPT2 sectors and two coupled CI roots with relaxed-reference `+Q` and `+Qr` on a scalar or spinor DMRG-SCF reference |

> [!TIP]
> Check `wCAS` for each MRCISD root: the renormalized Davidson correction (`+Qr`) divides `+Q` by `wCAS`, so a near-zero `wCAS` (as in the second root of example 21) makes `+Qr` unreliable even at a small CI residual.

### 9. Orbital Preparation & 4c Relativistic Workflow

| File | Topic | AutoQC Highlights |
| --- | --- | --- |
| [22_orbital_preparation.cpp](22_orbital_preparation.cpp) | Spatial & spinor AVAS | Atomic targets, occupation splitting, and Pipek–Mezey localization |
| [23_orbital_preparation_rkb.cpp](23_orbital_preparation_rkb.cpp) | Explicit 4c DHF target | Full RKB metric and fixed electronic-space localization |
| [24_prepared_mcscf.cpp](24_prepared_mcscf.cpp) | CASSCF, STP-CASSCF, & DMRG-SCF | One AVAS/PM orbital frame shared across all three drivers |
| [25_hbr_4c_nevpt2.cpp](25_hbr_4c_nevpt2.cpp) | 4-component relativistic HBr | Density-fitted Dirac–Coulomb DHF, atomic AVAS, WMK CASSCF, and spinor FIC-NEVPT2 |
