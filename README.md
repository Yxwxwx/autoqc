# AutoQC

[简体中文](docs/zh/README.zh-CN.md) · [Documentation](docs/README.md) · [Installation](docs/installation.md) · [Examples](examples/README.md) · [License](LICENSE)

**AutoQC** is a high-performance **C++23** quantum chemistry library and SDK focused on **relativistic electronic structure**, **multi-reference electron correlation**, and **compile-time C++23 design** for CPU and hybrid MPI+OpenMP clusters.

## Why AutoQC

- **Relativistic quantum chemistry from 1c to 4c.** Switch smoothly across non-relativistic Hartree–Fock, spin-free `SFX2C-1e`, two-component spinor `X2C-1e` / `X2CAMF` (Coulomb, Gaunt, Breit), and four-component Dirac–Coulomb–Breit (`DCB-DHF` with RKB)—complete with double-group symmetry (`D2h*`, `C2v*`, …), Kramers time-reversal symmetry (`zquatev`), spinor RI/Cholesky density fitting, spinor CASCI / SA-CASSCF / DMRG-SCF, and 2c/4c relativistic NEVPT2 / CASPT2 / FIC-MRCISD(+Q).
- **Full-stack multi-reference electronic structure.** Combine exact spatial and spinor CI (BinSim, CSF Graph, STP, double-group spinor FCI), optional native `block2` DMRG (`SU2`, `SZ`, spinor `SGF`), orbital preparation (spatial/spinor/RKB AVAS, UNO, Pipek–Mezey), and point-group or Kramers state-averaged CASSCF (`WMK` second-order / Super-CI) with `SC` / `FIC` / `QD-SC` / `MS-FIC` NEVPT2, `SS` / `XMS` CASPT2, `FIC-MRCISD(+Q)`, hybrid MPS-NEVPT2 (without 4-RDM), and uncontracted BigSite-NEVPT2 / BigSite-MRCISD.
- **Compile-time & zero-overhead C++23 architecture.** Define molecules and basis sets as `constexpr` expressions with `static_assert` validation of AO dimensions and memory budgets before runtime; compose `Method<Hamiltonian, WaveFunction, Symmetry>` statically; generate exact MP2–MP6, CCSD/CCSDT/CCSDTQ, PSA-ROCCSD, and ICMR tensor contractions at build time via `autoqc_wick_codegen`; enforce explicit `std::pmr` memory budgets with bounded HDF5 spilling; and compile out disabled log levels via `Msg<verbose>`.
- **Plain C++23 user workflow—no Python or DSL required.** Write ordinary C++23 programs and run them directly with `autoqc run input.cpp` (reusing precompiled SCF and Clang PCH automatically) or link against exported CMake targets (`find_package(autoqc CONFIG REQUIRED)`).
- **Portable CPU performance.** Built-in `mdgint` AO integral engine (with optional `libcint` backend) and AutoQC core kernels default to isolated Runtime SIMD dispatch (Baseline / AVX2 / AVX-512) on x86-64 Linux Clang, with portable fallbacks everywhere else.

## Quick start

### 1. Compile-time molecule validation & Hartree–Fock / CCSD

Validate basis dimensions and memory limits at compile time, then run RHF, MP2, and CCSD in plain C++23:

```cpp
#include <cc/cc.hpp>
#include <mol/mole_builder.hpp>
#include <mp/mp.hpp>
#include <scf/rhf.hpp>
#include <utils/msg.hpp>

int main() {
  using namespace autoqc;

  constexpr auto water = Mole::Create()
                             .Atom("O", 0.0, 0.0, 0.0)
                             .Atom("H", 0.0, 0.757, 0.587)
                             .Atom("H", 0.0, -0.757, 0.587)
                             .Angstrom()
                             .Basis("cc-pvdz")
                             .MaxMemory(512);
  static_assert(water.NumAOs(AoRepresentation::kSpherical) == 24);
  static_assert(water.NumAOs(AoRepresentation::kSpinor) == 48);

  const auto mol = water.Build();
  const auto rhf = RHF(mol).Run();
  const auto ref = CorrelatedReference(mol, rhf);
  const auto mp2 = MP2(ref).WithFrozenCore().Run();
  const auto ccsd = CCSD(ref).WithFrozenCore().Run();

  msg::println("RHF  = {:.12f} Eh", rhf.Report().energy);
  msg::println("MP2  = {:.12f} Eh", mp2.TotalEnergy());
  msg::println("CCSD = {:.12f} Eh", ccsd.TotalEnergy());
}
```

### 2. Four-component relativistic multi-reference pipeline (DHF → AVAS → CASSCF → FIC-NEVPT2)

Run a complete 4-component Dirac–Coulomb density-fitted DHF, atomic AVAS active-space selection, second-order WMK CASSCF, and relativistic spinor FIC-NEVPT2 on HBr (see [`examples/25_hbr_4c_nevpt2.cpp`](examples/25_hbr_4c_nevpt2.cpp)):

```cpp
#include <mcscf/mcscf.hpp>
#include <mol/mole.hpp>
#include <nevpt2/nevpt2.hpp>
#include <orbitals/prepared.hpp>
#include <scf/dhf.hpp>
#include <utils/msg.hpp>

int main() {
  using namespace autoqc;

  constexpr auto mol = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("Br", 0, 0, 2.673)
                           .Bohr()
                           .Basis("cc-pvtz")
                           .MaxMemory(8400);

  auto mf = DHF(mol).DensityFit("cc-pvtz-jkfit");
  const auto ref = mf.Run();
  const auto active = AVAS(mf, {"H 1s", "Br 4p"});
  auto mc = CASSCF(mf, active);
  const auto& cas = mc.Run(WMK{});
  const auto pt = NEVPT2(mc).Run(FIC{});

  msg::println("DHF        = {:.12f} Eh", ref.Report().energy);
  msg::println("WMK CASSCF = {:.12f} Eh", cas.energy);
  msg::println("FIC-NEVPT2 = {:.12f} Eh", pt.total_energies.Span().front());
}
```

Run any single-file input with the installed CLI:

```sh
autoqc run h2o.cpp
autoqc run examples/25_hbr_4c_nevpt2.cpp --memory 8GiB --threads 4
```

See all 25 complete runnable programs in [`examples/`](examples/README.md).

## Requirements

- **Compiler:** C++23 compiler (Clang 19+ / 21 recommended with LLVM `libomp`; GCC 14+ supported)
- **Build tools:** CMake 3.28+ and Ninja (recommended)
- **Core dependency:** `xsimd` 14.3.0
- **Optional dependencies (enabled per feature):**
  - BLAS/LAPACK LP64: Intel oneMKL (default) or OpenBLAS
  - MPI (OpenMPI / MPICH) for hybrid MPI+OpenMP distributed execution
  - HDF5 for out-of-core scratch and checkpointing
  - `zquatev` (enabled by default with MKL/OpenBLAS, fetched at configure time) for Kramers time-reversal diagonalization
  - `libcint` (optional, fetched at configure time) as an alternative GTO integral backend alongside built-in `mdgint`
  - `block2` (optional) for native DMRG, MPS-NEVPT2, and BigSite-NEVPT2/MRCISD
  - GoogleTest (only when `BUILD_TESTING=ON`)

## Installation

### One-command install (`tools/install.sh`)

```sh
git clone https://github.com/Yxwxwx/autoqc.git
cd autoqc
./tools/install.sh --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
autoqc run examples/01_mole_constexpr.cpp
```

Common flags for `tools/install.sh`:

| Flag | Purpose |
| --- | --- |
| `--blas MKL\|OpenBLAS\|None` | Select LP64 numerical backend (default: `MKL`) |
| `--mpi` | Enable hybrid MPI+OpenMP support |
| `--hdf5` | Enable HDF5 scratch and checkpoint storage |
| `--libcint` | Also fetch and build the optional `libcint` integral backend |
| `--block2-dir PATH` | Enable the optional native `block2` DMRG component |
| `--no-kramers` | Disable `zquatev` Kramers diagonalization |

### Standard CMake build & install

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local" \
  -DAUTOQC_THREAD_BACKEND=OpenMP \
  -DAUTOQC_ENABLE_NUMERICS=ON \
  -DAUTOQC_NUMERICS_BACKEND=MKL \
  -DAUTOQC_GTO_BACKEND=Md \
  -DAUTOQC_ENABLE_MD=ON
cmake --build build --parallel
cmake --install build
```

For full dependency setup, OpenBLAS/MPI/HDF5/Block2 options, and downstream `find_package(autoqc)` usage, see the [Installation Guide](docs/installation.md).

## Capabilities

### Relativistic & mean-field electronic structure

- **Modular `H × W × Sym` SCF framework.** Combine arbitrary one- and two-body operators (`NR`, `SFX2C-1e`, `X2C-1e`, `X2CAMF`, `4c DC/DCB`, user-defined `TermEvaluator`) with `RHF`, `UHF`, `ROHF`, `GHF`, and `DHF` wavefunctions, stability analysis, SOSCF / SMH / DIIS convergence, and finite point-group or double-group symmetry with Kramers pairing. ([SCF guide](docs/scf.md) · [Modularity](docs/scf_modularity.md) · [Relativistic SCF example](examples/04_scf_relativistic.cpp))
- **Density fitting & Cholesky decomposition.** BSE auxiliary basis sets and on-the-fly `AutoAux` supporting both real spatial and complex relativistic spinor Coulomb factors. ([DF/CD guide](docs/df.md))

### Multi-reference CI, MCSCF, DMRG, & dynamic correlation

- **Exact CI & native DMRG.** Spatial and relativistic spinor `CASCI` / `FCI` with BinSim, CSF Graph, STP, and double-group spinor solvers, plus optional native `block2` DMRG (`SU2`, `SZ`, `SGF`). ([FCI guide](docs/fcisolver.md) · [CASCI & DMRG guide](docs/casci.md))
- **Orbital preparation & SA-CASSCF.** Spatial, spinor, and full-RKB `AVAS`, `UNO`, and Pipek–Mezey localization feeding state-specific or state-averaged `CASSCF` (`WMK` second-order and Super-CI) under point-group or Kramers double-group symmetry. ([Orbitals guide](docs/orbitals.md) · [MCSCF guide](docs/mcscf.md))
- **Internally contracted & DMRG multi-reference correlation.** Shared `MCSCFResult` / `DMRGReference` driving `SC-NEVPT2`, `FIC-NEVPT2`, `QD-SC-NEVPT2` (Van Vleck / Bloch), `MS-FIC-NEVPT2` (SS-SR / MS-MR), `SS-` / `XMS-CASPT2`, `FIC-MRCISD(+Q)`, hybrid MPS-NEVPT2 (no 4-RDM), and uncontracted BigSite-NEVPT2 / BigSite-MRCISD in both scalar and spinor modes. ([ICMR guide](docs/icmr.md) · [NEVPT2 guide](docs/nevpt2.md) · [DMRG-ICMR guide](docs/dmrg_icmr.md))

### Single-reference correlation & build-time Wick codegen

- **Build-time algebraic generation.** `autoqc_wick_codegen` derives and emits exact tensor contractions for `MP2`–`MP6`, `CCSD` / `CCSDT` / `CCSDTQ`, `PSA-ROCCSD`, and ICMR at build time. ([Wick guide](docs/wick.md) · [MP guide](docs/mp.md) · [CC guide](docs/cc.md))

### Core numerics, integrals, & HPC runtime

- **Integrals & AO→MO transforms.** Independently compiled `mdgint` (Cartesian, spherical, and spinor integrals with Runtime SIMD) plus optional `libcint`, paired with in-core and HDF5 out-of-core `AO→MO` transforms. ([GTO integrals](docs/gto-integrals.md) · [mdgint](docs/mdgint.md) · [AO→MO](docs/ao2mo.md))
- **Explicit memory, parallelism, & storage.** Explicit `std::pmr` allocators, `NDArray` / `einsum` / `GlobalArray`, matrix-free linear & eigensolvers, hybrid MPI+OpenMP `ExecutionContext`, and transactional HDF5 scratch & checkpoints. ([Allocator](docs/allocator.md) · [NDArray](docs/ndarray.md) · [Parallel](docs/parallel.md) · [Storage](docs/storage.md))

## Documentation

Explore the architecture overview, all 25 runnable examples, and detailed topic guides in [docs/README.md](docs/README.md) (English) and [docs/zh/README.md](docs/zh/README.md) (简体中文).

## License

AutoQC is released under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE). Third-party components retain their respective licenses (installed under `share/autoqc/licenses/`).
