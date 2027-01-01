# Documentation

[简体中文](zh/README.md) · [Installation](installation.md) · [Examples](../examples/README.md)

AutoQC is organized around four composable C++23 layers with explicit resource ownership and zero hidden global state:

1. **Compile-time molecular model & integrals (`src/mol/`, `src/mdgint/`)** — `constexpr` molecule and basis construction (`Mole::Create()`), offline BSE catalog, `mdgint` (and optional `libcint`) Cartesian/spherical/spinor AO integrals, RI/CD density fitting, and `AO→MO` transforms.
2. **Modular relativistic & non-relativistic mean field (`src/scf/`, `src/orbitals/`)** — `Method<Hamiltonian, WaveFunction, Symmetry>` composing `NR`, `SFX2C-1e`, `X2C-1e`, `X2CAMF`, and 4c `DCB-DHF` with point-group / double-group Kramers symmetries and `AVAS` / `UNO` / Pipek–Mezey orbital preparation.
3. **Multi-reference & single-reference correlation (`src/ci/`, `src/mcscf/`, `src/ic/`, `src/nevpt2/`, `src/caspt2/`, `src/mrci/`, `src/wick/`, `src/mp/`, `src/cc/`)** — exact spatial/spinor CI & native `block2` DMRG, `WMK` / Super-CI `CASSCF`, build-time Wick-generated `MP2`–`MP6`, `CCSD`–`CCSDTQ`, `SC/FIC/QD-SC/MS-FIC NEVPT2`, `SS/XMS-CASPT2`, `FIC-MRCISD(+Q)`, hybrid MPS-NEVPT2, and BigSite-NEVPT2 / BigSite-MRCISD.
4. **Explicit HPC runtime (`src/utils/`)** — `std::pmr` allocators, `NDArray` / `einsum` / `GlobalArray`, Runtime SIMD (`xsimd`), matrix-free solvers, compile-time `Msg<verbose>`, MPI+OpenMP `ExecutionContext`, and bounded HDF5 scratch & checkpoints.

## Runnable examples

All 25 standalone C++23 programs in [`examples/`](../examples/README.md) can be run directly via `autoqc run examples/<file>.cpp` once the SDK is installed.

| Scientific task | Standalone programs | Optional feature |
| --- | --- | --- |
| Compile-time molecule, basis, & memory budget checks | [01_mole_constexpr.cpp](../examples/01_mole_constexpr.cpp) | — |
| RHF, UHF, ROHF, GHF, stability, & point-group SCF | [02_scf_rhf_uhf_rohf_ghf.cpp](../examples/02_scf_rhf_uhf_rohf_ghf.cpp) · [03_scf_symmetry.cpp](../examples/03_scf_symmetry.cpp) | — |
| Relativistic SCF hierarchy (`NR` → `SFX2C` → `X2C` → `X2CAMF` → `4c DCB`) & custom terms | [04_scf_relativistic.cpp](../examples/04_scf_relativistic.cpp) · [05_scf_custom_term.cpp](../examples/05_scf_custom_term.cpp) | `libcint` (`04`) |
| Build-time Wick `MP2` & `CCSD` (RHF / ROHF / UHF, frozen core) | [06_mp2_ccsd.cpp](../examples/06_mp2_ccsd.cpp) | — |
| Spatial, relativistic double-group, & DMRG `CASCI` | [07_casci_symmetry.cpp](../examples/07_casci_symmetry.cpp) · [08_casci_relativistic.cpp](../examples/08_casci_relativistic.cpp) · [09_casci_dmrg.cpp](../examples/09_casci_dmrg.cpp) | `block2` (`09`) |
| Point-group & Kramers relativistic `SA-CASSCF` (`WMK`) | [10_mcscf_symmetry.cpp](../examples/10_mcscf_symmetry.cpp) · [11_mcscf_relativistic.cpp](../examples/11_mcscf_relativistic.cpp) | — |
| Single-state, multistate, & relativistic `NEVPT2` / `CASPT2` / `FIC-MRCISD(+Q)` | [12_mr_single_state.cpp](../examples/12_mr_single_state.cpp) · [13_mr_multistate.cpp](../examples/13_mr_multistate.cpp) · [14_mr_relativistic_nevpt2.cpp](../examples/14_mr_relativistic_nevpt2.cpp) | `libcint` |
| Hybrid MPI + OpenMP `RHF → SA-CASSCF → MS-FIC-NEVPT2` | [15_mpi_hybrid.cpp](../examples/15_mpi_hybrid.cpp) | `MPI` + `libcint` |
| DMRG-SCF, hybrid MPS-NEVPT2 (no 4-RDM), & BigSite-NEVPT2/MRCISD (scalar & spinor) | [16_mr_dmrg.cpp](../examples/16_mr_dmrg.cpp) · [17_mr_spinor_dmrg.cpp](../examples/17_mr_spinor_dmrg.cpp) · [18_mps_nevpt2.cpp](../examples/18_mps_nevpt2.cpp) · [19_mps_spinor_nevpt2.cpp](../examples/19_mps_spinor_nevpt2.cpp) · [20_bigsite_nevpt2.cpp](../examples/20_bigsite_nevpt2.cpp) · [21_bigsite_spinor_nevpt2.cpp](../examples/21_bigsite_spinor_nevpt2.cpp) | `block2` + `libcint` |
| Spatial, spinor, & 4c RKB `AVAS` / `PM` orbital preparation + 4c HBr `DF-DHF → WMK → FIC-NEVPT2` | [22_orbital_preparation.cpp](../examples/22_orbital_preparation.cpp) · [23_orbital_preparation_rkb.cpp](../examples/23_orbital_preparation_rkb.cpp) · [24_prepared_mcscf.cpp](../examples/24_prepared_mcscf.cpp) · [25_hbr_4c_nevpt2.cpp](../examples/25_hbr_4c_nevpt2.cpp) | — |

## Topic guides

### 1. Getting started & molecular integrals

| Topic | Guide |
| --- | --- |
| Building, installing, optional backends, CLI, & downstream CMake integration | [Installation Guide](installation.md) |
| Compile-time `Mole`, offline basis catalog, AO layouts, & SDK CLI | [Mole, Basis, & SDK](mol.md) |
| GTO backends (`mdgint`, `libcint`, `libint2`, `libintx`) & integral planning | [GTO Integrals](gto-integrals.md) |
| Standalone `mdgint` AO integral engine & Runtime SIMD dispatch | [mdgint](mdgint.md) |
| Resolution of the identity (RI) & Cholesky decomposition (real & spinor) | [Density Fitting & Cholesky](df.md) |
| In-core & HDF5 out-of-core `AO→MO` integral transformations | [AO→MO Transforms](ao2mo.md) |

### 2. Relativistic & non-relativistic SCF, symmetry, & orbitals

| Topic | Guide |
| --- | --- |
| `RHF`, `UHF`, `ROHF`, `GHF`, `DHF`, `X2C`, `X2CAMF`, guesses, & convergence | [SCF Infrastructure](scf.md) |
| Type-safe `Method<Hamiltonian, WaveFunction, Symmetry>` composition | [SCF Modularity](scf_modularity.md) |
| Finite point-group & double-group algebra, irreps, & Kramers pairing | [Point & Double Groups](point_group.md) |
| Spatial, spinor, & RKB `AVAS`, `UNO`, and Pipek–Mezey localization | [Orbital Preparation](orbitals.md) |

### 3. Multi-reference & single-reference correlation

| Topic | Guide |
| --- | --- |
| Spatial & relativistic spinor FCI (BinSim, CSF Graph, STP, double groups) | [Exact FCI Solver](fcisolver.md) |
| `CASCI` & native `block2` DMRG integration (`SU2`, `SZ`, `SGF`) | [CASCI & DMRG](casci.md) |
| State-specific & state-averaged `CASSCF` (`WMK`, Super-CI, checkpoints) | [MCSCF / CASSCF](mcscf.md) |
| `SC/FIC/QD-SC/MS-FIC NEVPT2` (scalar & relativistic spinor) | [NEVPT2](nevpt2.md) |
| Internally contracted `NEVPT2`, `CASPT2`, & `FIC-MRCISD(+Q)` | [ICMR Methods](icmr.md) |
| DMRG-SCF references, hybrid MPS-NEVPT2, & BigSite-NEVPT2/MRCISD | [DMRG-ICMR](dmrg_icmr.md) |
| Build-time Wick algebra & code generation (`autoqc_wick_codegen`) | [Wick Codegen](wick.md) |
| Single-reference `MP2`–`MP6` & `CCSD` / `CCSDT` / `CCSDTQ` / `PSA-ROCCSD` | [MP](mp.md) · [CC](cc.md) |

### 4. Core numerics, parallelism, storage, & tooling

| Topic | Guide |
| --- | --- |
| Explicit `std::pmr` allocators & sequential phase workspace planning | [Allocator](allocator.md) · [Memory Plan](memory_plan.md) |
| Local `NDArray` / `einsum`, BLAS/LAPACK, Runtime SIMD, & matrix-free solvers | [NDArray](ndarray.md) · [BLAS](blas.md) · [SIMD](simd.md) · [Solvers](solvers.md) |
| Optional Enzyme automatic differentiation for affine/GEMM kernels | [Autodiff](autodiff.md) |
| Hybrid MPI+OpenMP `Runtime`, `ExecutionContext`, & `GlobalArray` | [Parallel Execution](parallel.md) |
| Typed HDF5 storage, bounded `ScratchSession`, & atomic checkpoints | [Storage](storage.md) · [Scratch](scratch.md) · [Checkpoint](checkpoint.md) |
| Compile-time verbosity (`Msg<verbose>`), timers, tests, & C++ tooling | [Msg](msg.md) · [Timer](timer.md) · [Tests](../unit_test/README.md) · [Tooling](../TOOLING.md) |
