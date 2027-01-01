# Installation Guide

[简体中文](zh/installation.md) · [Documentation](README.md) · [Examples](../examples/README.md)

AutoQC builds with standard CMake (3.28+) and installs a self-contained C++23 SDK, exported CMake targets (`autoqc::sdk`, `autoqc::native`, `autoqc::gto`, `autoqc::dmrg`), an offline basis catalog, and the `autoqc` single-file CLI.

## Prerequisites

| Dependency | Requirement | Notes |
| --- | --- | --- |
| C++23 compiler | Clang 19+ / 21 (recommended) or GCC 14+ | Runtime SIMD dispatch and SDK PCH are enabled by default on x86-64 Linux Clang |
| CMake & Ninja | CMake `>= 3.28`, Ninja (recommended) | Standard out-of-source CMake build |
| `xsimd` | `14.3.0` (exact) | Header-only; installed into the SDK for relocatable downstream builds |
| BLAS / LAPACK (LP64) | Intel oneMKL (default) or OpenBLAS | Required for SCF, CI, MCSCF, MP, CC, and ICMR; omit only for `--blas None` core-only builds |
| OpenMP | LLVM `libomp` (with Clang) or `libgomp` (with GCC) | Used for node-local threading (`AUTOQC_THREAD_BACKEND=OpenMP`) |
| MPI *(optional)* | OpenMPI or MPICH | Enables `AUTOQC_ENABLE_MPI=ON` hybrid MPI+OpenMP execution |
| HDF5 *(optional)* | HDF5 C library | Enables `AUTOQC_ENABLE_STORAGE=ON` out-of-core scratch & checkpoints |
| `zquatev` *(auto-fetched)* | Enabled by default with numerics | Fetched and built automatically at configure time for Kramers time-reversal diagonalization |
| `libcint` *(optional, auto-fetched)* | `AUTOQC_ENABLE_LIBCINT=ON` | Alternative GTO integral backend alongside built-in `mdgint` |
| `block2` *(optional)* | `AUTOQC_ENABLE_BLOCK2=ON` | Native C++ `block2` (`SU2`, `SZ`, `SGF`, `COMPLEX`) for DMRG, MPS-NEVPT2, and BigSite methods |
| GoogleTest *(tests only)* | Required only when `BUILD_TESTING=ON` | Used by `unit_test/` |

## Quick installation (`tools/install.sh`)

```sh
git clone https://github.com/Yxwxwx/autoqc.git
cd autoqc

# Default: OpenMP + MKL + built-in mdgint + Kramers (zquatev)
./tools/install.sh --prefix "$HOME/.local"

# With OpenBLAS instead of MKL
./tools/install.sh --prefix "$HOME/.local" --blas OpenBLAS

# Full HPC configuration: MPI + HDF5 + libcint + optional Block2
./tools/install.sh --prefix "$HOME/.local" \
  --mpi --hdf5 --libcint --block2-dir /path/to/block2/share/cmake/block2
```

Add the installed `bin/` directory to your `PATH` and verify:

```sh
export PATH="$HOME/.local/bin:$PATH"
autoqc run examples/01_mole_constexpr.cpp
```

## Standard CMake build

If your dependencies live in custom prefixes (such as `xsimd`, `MKL`, `OpenBLAS`, `MPI`, or `HDF5`), point CMake at them with `CMAKE_PREFIX_PATH` or standard `*_ROOT` variables:

```sh
export CC=clang
export CXX=clang++
export CMAKE_PREFIX_PATH="/path/to/deps:/path/to/mkl"

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local" \
  -DBUILD_TESTING=OFF \
  -DAUTOQC_THREAD_BACKEND=OpenMP \
  -DAUTOQC_ENABLE_NUMERICS=ON \
  -DAUTOQC_NUMERICS_BACKEND=MKL \
  -DAUTOQC_GTO_BACKEND=Md \
  -DAUTOQC_ENABLE_MD=ON \
  -DAUTOQC_ENABLE_ZQUATEV=ON

cmake --build build --parallel
cmake --install build
```

### Key CMake options

| Option | Default | Description |
| --- | --- | --- |
| `AUTOQC_THREAD_BACKEND` | `Serial` | `OpenMP` or `Serial` |
| `AUTOQC_ENABLE_MPI` | `OFF` | Enable MPI+OpenMP distributed execution |
| `AUTOQC_ENABLE_STORAGE` | `OFF` | Enable HDF5 scratch and checkpoint storage |
| `AUTOQC_ENABLE_NUMERICS` | `${AUTOQC_ENABLE_ZQUATEV}` | Enable LP64 BLAS/LAPACK numerical methods |
| `AUTOQC_NUMERICS_BACKEND` | `MKL` | `MKL` or `OpenBLAS` |
| `AUTOQC_ENABLE_ZQUATEV` | `ON` | Fetch and build `zquatev` for Kramers symmetry |
| `AUTOQC_GTO_BACKEND` | `Md` | Default AO integral provider: `Md`, `Libcint`, `Libint2`, `Libintx`, or `None` |
| `AUTOQC_ENABLE_MD` | `OFF` (forced `ON` if `Md` selected) | Build built-in `mdgint` integral engine |
| `AUTOQC_ENABLE_LIBCINT` | `OFF` | Fetch and build optional `libcint` |
| `AUTOQC_ENABLE_BLOCK2` | `OFF` | Enable optional native `block2` DMRG component (pass `-Dblock2_DIR=...` if non-standard) |
| `AUTOQC_RUNTIME_SIMD` | `ON` on x86-64 Linux Clang | Runtime Baseline/AVX2/AVX-512 dispatch |
| `AUTOQC_BUILD_PRECOMPILED_SCF` | `ON` with SDK + numerics | Precompile common RHF/UHF runtime instantiations |
| `AUTOQC_BUILD_PCH` | `ON` with native Clang Release | Build Clang precompiled headers during `cmake --install` |

## Using the `autoqc` CLI

Once installed, `autoqc` compiles, caches, and executes ordinary C++23 files:

```sh
# Compile and run
autoqc run examples/01_mole_constexpr.cpp
autoqc run examples/06_mp2_ccsd.cpp --threads 4 --memory 2GiB

# Build a standalone executable
autoqc build examples/25_hbr_4c_nevpt2.cpp -o hbr_nevpt2 --jobs 4
./hbr_nevpt2
```

### Block2 / DMRG behavior in the SDK

When AutoQC is built with `AUTOQC_ENABLE_BLOCK2=ON`:

- **Non-DMRG programs** (such as plain `h2o.cpp`, SCF, MP2, CCSD, CASSCF, or FCI-based NEVPT2) do **not** require `block2_DIR` or `CMAKE_PREFIX_PATH` to be configured, do not link `libblock2`, and retain full Clang PCH acceleration.
- **DMRG programs** (files using `ci/dmrg.hpp`, `DMRGSCF`, `MpsNevpt2`, `BigSite`, etc., or explicitly passed `--dmrg`) automatically locate the `block2` installation recorded at build time (overridable via `block2_DIR` or `CMAKE_PREFIX_PATH`).

## Using AutoQC from CMake

Link against the exported targets in any CMake project:

```cmake
cmake_minimum_required(VERSION 3.28)
project(my_qc_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(autoqc CONFIG REQUIRED COMPONENTS sdk native gto)
# Add `dmrg` to COMPONENTS only when using native block2 DMRG.

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE autoqc::sdk autoqc::native autoqc::gto)
autoqc_precompile_target(my_app)
```

Configure with `-DCMAKE_PREFIX_PATH="$HOME/.local"` (or `-Dautoqc_DIR="$HOME/.local/lib/cmake/autoqc"`).

## CMake presets and running tests

AutoQC ships presets in [`CMakePresets.json`](../CMakePresets.json) for paired non-MPI (`build/`) and MPI (`build-mpi/`) validation:

- `core-only` / `core-only-mpi`: header core + SDK without BLAS/LAPACK or GTO backends.
- `native-release-local` / `native-release`: Release build with OpenMP, MKL, HDF5, `mdgint`, and `zquatev`.
- `native-debug-local` / `native-debug`: Debug counterpart.

```sh
cmake --preset native-release-local
cmake --build --preset native-release-local --parallel
ctest --preset native-release-local
```

See [unit_test/README.md](../unit_test/README.md) for test organization and MPI execution details.
