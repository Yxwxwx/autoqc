# 安装指南

[English](../installation.md) · [技术文档](README.md) · [示例](../../examples/README.md)

AutoQC 采用标准 CMake（3.28+）构建，安装后提供自包含的 C++23 SDK、导出的 CMake 目标（`autoqc::sdk`、`autoqc::native`、`autoqc::gto`、`autoqc::dmrg`）、离线基组目录以及单文件命令行工具 `autoqc`。

## 依赖要求

| 依赖 | 要求 | 说明 |
| --- | --- | --- |
| C++23 编译器 | Clang 19+ / 21（推荐）或 GCC 14+ | x86-64 Linux Clang 默认开启 Runtime SIMD 分派与 SDK PCH |
| CMake 与 Ninja | CMake `>= 3.28`、Ninja（推荐） | 标准源码外 CMake 构建 |
| `xsimd` | `14.3.0`（精确版本） | 仅头文件；安装时随 SDK 打包以保证下游可重定位 |
| BLAS / LAPACK（LP64） | Intel oneMKL（默认）或 OpenBLAS | SCF、CI、MCSCF、MP、CC 与 ICMR 所需；仅 `--blas None` 核心模式可省略 |
| OpenMP | LLVM `libomp`（Clang）或 `libgomp`（GCC） | 节点内多线程（`AUTOQC_THREAD_BACKEND=OpenMP`） |
| MPI（可选） | OpenMPI 或 MPICH | 启用 `AUTOQC_ENABLE_MPI=ON` 混合并行 |
| HDF5（可选） | HDF5 C 库 | 启用 `AUTOQC_ENABLE_STORAGE=ON` 外存暂存与 checkpoint |
| `zquatev`（自动拉取） | 启用数值后端时默认开启 | 配置阶段自动拉取并编译，用于 Kramers 时间反演对角化 |
| `libcint`（可选，自动拉取） | `AUTOQC_ENABLE_LIBCINT=ON` | 与内置 `mdgint` 并列的可选 GTO 积分后端 |
| `block2`（可选） | `AUTOQC_ENABLE_BLOCK2=ON` | 原生 C++ `block2`（`SU2`、`SZ`、`SGF`、`COMPLEX`），用于 DMRG、MPS-NEVPT2 与 BigSite 方法 |
| GoogleTest（仅测试） | 仅 `BUILD_TESTING=ON` 时需要 | 供 `unit_test/` 使用 |

## 快速安装（`tools/install.sh`）

```sh
git clone https://github.com/Yxwxwx/autoqc.git
cd autoqc

# 默认配置：OpenMP + MKL + 内置 mdgint + Kramers (zquatev)
./tools/install.sh --prefix "$HOME/.local"

# 使用 OpenBLAS 替代 MKL
./tools/install.sh --prefix "$HOME/.local" --blas OpenBLAS

# 完整 HPC 配置：MPI + HDF5 + libcint + 可选 Block2
./tools/install.sh --prefix "$HOME/.local" \
  --mpi --hdf5 --libcint --block2-dir /path/to/block2/share/cmake/block2
```

将安装目录加入 `PATH` 并验证：

```sh
export PATH="$HOME/.local/bin:$PATH"
autoqc run examples/01_mole_constexpr.cpp
```

## 标准 CMake 构建

若依赖安装在自定义路径（如 `xsimd`、`MKL`、`OpenBLAS`、`MPI`、`HDF5`），可通过 `CMAKE_PREFIX_PATH` 或标准 `*_ROOT` 变量告知 CMake：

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

### 主要 CMake 选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `AUTOQC_THREAD_BACKEND` | `Serial` | `OpenMP` 或 `Serial` |
| `AUTOQC_ENABLE_MPI` | `OFF` | 启用 MPI+OpenMP 混合并行 |
| `AUTOQC_ENABLE_STORAGE` | `OFF` | 启用 HDF5 暂存与 checkpoint 存储 |
| `AUTOQC_ENABLE_NUMERICS` | `${AUTOQC_ENABLE_ZQUATEV}` | 启用 LP64 BLAS/LAPACK 数值方法 |
| `AUTOQC_NUMERICS_BACKEND` | `MKL` | `MKL` 或 `OpenBLAS` |
| `AUTOQC_ENABLE_ZQUATEV` | `ON` | 拉取并构建 `zquatev` Kramers 对角化支持 |
| `AUTOQC_GTO_BACKEND` | `Md` | 默认 AO 积分后端：`Md`、`Libcint`、`Libint2`、`Libintx` 或 `None` |
| `AUTOQC_ENABLE_MD` | `OFF`（选 `Md` 时自动开启） | 编译内置 `mdgint` 积分引擎 |
| `AUTOQC_ENABLE_LIBCINT` | `OFF` | 拉取并编译可选 `libcint` |
| `AUTOQC_ENABLE_BLOCK2` | `OFF` | 启用可选原生 `block2` DMRG 组件（非标准路径可传 `-Dblock2_DIR=...`） |
| `AUTOQC_RUNTIME_SIMD` | x86-64 Linux Clang 默认 `ON` | 运行时 Baseline/AVX2/AVX-512 分派 |
| `AUTOQC_BUILD_PRECOMPILED_SCF` | 启用 SDK + 数值后端时默认 `ON` | 预编译常用 RHF/UHF 运行时实例 |
| `AUTOQC_BUILD_PCH` | 原生 Clang Release 默认 `ON` | 在 `cmake --install` 时生成 Clang 预编译头 |

## 使用 `autoqc` 命令行工具

安装后，`autoqc` 会自动编译、缓存并运行普通 C++23 源文件：

```sh
# 直接编译运行
autoqc run examples/01_mole_constexpr.cpp
autoqc run examples/06_mp2_ccsd.cpp --threads 4 --memory 2GiB

# 编译为独立可执行文件
autoqc build examples/25_hbr_4c_nevpt2.cpp -o hbr_nevpt2 --jobs 4
./hbr_nevpt2
```

### 启用 Block2 时的 SDK 行为

当 SDK 以 `AUTOQC_ENABLE_BLOCK2=ON` 构建时：

- **非 DMRG 程序**（如普通水分子 `h2o.cpp`、SCF、MP2、CCSD、CASSCF 或基于 FCI 的 NEVPT2）**无需**配置 `block2_DIR` 或 `CMAKE_PREFIX_PATH`，不链接 `libblock2`，并完整保留 Clang PCH 编译加速。
- **DMRG 程序**（引用 `ci/dmrg.hpp`、`DMRGSCF`、`MpsNevpt2`、`BigSite` 等，或显式传入 `--dmrg`）会自动复用安装时记录的 `block2` 路径（也支持通过 `block2_DIR` 或 `CMAKE_PREFIX_PATH` 覆盖）。

## 在下游 CMake 工程中使用 AutoQC

```cmake
cmake_minimum_required(VERSION 3.28)
project(my_qc_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(autoqc CONFIG REQUIRED COMPONENTS sdk native gto)
# 仅在使用原生 block2 DMRG 时将 dmrg 加入 COMPONENTS。

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE autoqc::sdk autoqc::native autoqc::gto)
autoqc_precompile_target(my_app)
```

配置时传入 `-DCMAKE_PREFIX_PATH="$HOME/.local"`（或 `-Dautoqc_DIR="$HOME/.local/lib/cmake/autoqc"`）。

## CMake Presets 与测试

仓库在 [`CMakePresets.json`](../../CMakePresets.json) 中提供了成对的无 MPI（`build/`）与 MPI（`build-mpi/`）预设：

- `core-only` / `core-only-mpi`：不含 BLAS/LAPACK 与 GTO 后端的核心 + SDK。
- `native-release-local` / `native-release`：Release 完整数值配置（OpenMP、MKL、HDF5、`mdgint`、`zquatev`）。
- `native-debug-local` / `native-debug`：对应的 Debug 配置。

```sh
cmake --preset native-release-local
cmake --build --preset native-release-local --parallel
ctest --preset native-release-local
```

测试组织与 MPI 运行方式详见 [unit_test/README.md](../../unit_test/README.md)。
