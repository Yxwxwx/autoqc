# AutoQC

[English](../../README.md) · [技术文档](README.md) · [安装指南](installation.md) · [示例](../../examples/README.md) · [许可证](../../LICENSE)

**AutoQC** 是一个高性能 **C++23** 量子化学计算库与 SDK，面向 CPU 与 MPI+OpenMP 混合并行集群，聚焦**相对论电子结构**、**多参考电子相关**与**编译期 C++23 架构设计**。

## 核心特色

- **从单分量到四分量的完整相对论量子化学。** 统一支持非相对论 Hartree–Fock、无自旋 `SFX2C-1e`、二分量旋量 `X2C-1e` / `X2CAMF`（Coulomb、Gaunt、Breit）以及四分量 Dirac–Coulomb–Breit（`DCB-DHF` + RKB）——完整集成双群对称（`D2h*`、`C2v*` 等）、Kramers 时间反演对称（`zquatev`）、旋量 RI/Cholesky 密度拟合、旋量 CASCI / SA-CASSCF / DMRG-SCF，以及 2c/4c 相对论 NEVPT2 / CASPT2 / FIC-MRCISD(+Q)。
- **全栈多参考电子结构方法。** 融合精确空间与旋量 CI（BinSim、CSF Graph、STP、双群旋量 FCI）、可选原生 `block2` DMRG（`SU2`、`SZ`、旋量 `SGF`）、轨道准备（空间/旋量/RKB AVAS、UNO、Pipek–Mezey）与点群/Kramers 态平均 CASSCF（二阶 `WMK` / Super-CI），无缝衔接 `SC` / `FIC` / `QD-SC` / `MS-FIC` NEVPT2、`SS` / `XMS` CASPT2、`FIC-MRCISD(+Q)`、无需 4-RDM 的混合 MPS-NEVPT2，以及非收缩 BigSite-NEVPT2 / BigSite-MRCISD。
- **编译期验证与零开销 C++23 设计。** 分子与基组支持 `constexpr` 构造，在运行前即可用 `static_assert` 校验 AO 维度与内存预算；通过 `Method<Hamiltonian, WaveFunction, Symmetry>` 实现类型安全的静态组合；构建期由 `autoqc_wick_codegen` 自动生成精确的 MP2–MP6、CCSD/CCSDT/CCSDTQ、PSA-ROCCSD 与 ICMR 张量收缩核；通过显式 `std::pmr` 内存预算与有界 HDF5 溢写控制内存峰值，并用编译期 `Msg<verbose>` 零开销裁剪日志。
- **原生 C++23 用户体验，无需 Python 或专有 DSL。** 直接编写标准 C++23 源码，使用 `autoqc run input.cpp` 一键编译运行（自动复用预编译 SCF 与 Clang PCH），或通过标准 `find_package(autoqc CONFIG REQUIRED)` 接入现有 CMake 工程。
- **可移植的 CPU 性能。** 内置独立编译的 `mdgint` AO 积分引擎（并可选 `libcint` 后端），在 x86-64 Linux Clang 环境下 AutoQC 核心与 `mdgint` 默认开启相互独立的 Runtime SIMD 分派（Baseline / AVX2 / AVX-512），其余平台自动回退至可移植实现。

## 快速上手

### 1. 编译期分子校验与 Hartree–Fock / CCSD

在编译期校验基组维度与内存预算，随后在纯 C++23 中运行 RHF、MP2 与 CCSD：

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

### 2. 四分量相对论多参考流程（DHF → AVAS → CASSCF → FIC-NEVPT2）

在 HBr 上一行串联四分量 Dirac–Coulomb 密度拟合 DHF、原子 AVAS 活性空间选取、二阶 WMK CASSCF 与相对论旋量 FIC-NEVPT2（完整代码见 [`examples/25_hbr_4c_nevpt2.cpp`](../../examples/25_hbr_4c_nevpt2.cpp)）：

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

安装 SDK 后可直接运行任意单文件 C++ 输入：

```sh
autoqc run h2o.cpp
autoqc run examples/25_hbr_4c_nevpt2.cpp --memory 8GiB --threads 4
```

全部 25 个独立可运行示例见 [`examples/`](../../examples/README.md)。

## 环境要求

- **编译器：** 支持 C++23 的编译器（推荐 Clang 19+ / 21 搭配 LLVM `libomp`；支持 GCC 14+）
- **构建工具：** CMake 3.28+ 与 Ninja（推荐）
- **核心依赖：** `xsimd` 14.3.0
- **按功能启用的可选依赖：**
  - BLAS/LAPACK LP64：Intel oneMKL（默认）或 OpenBLAS
  - MPI（OpenMPI / MPICH），用于 MPI+OpenMP 混合分布式计算
  - HDF5，用于大张量有界溢写与 checkpoint
  - `zquatev`（启用数值后端时默认开启，配置阶段自动拉取并构建），用于 Kramers 时间反演对角化
  - `libcint`（可选，配置阶段自动拉取并构建），作为内置 `mdgint` 之外的可选 GTO 积分后端
  - `block2`（可选），用于原生 DMRG、MPS-NEVPT2 与 BigSite-NEVPT2/MRCISD
  - GoogleTest（仅在开启 `BUILD_TESTING=ON` 时需要）

## 安装

### 一键安装脚本（`tools/install.sh`）

```sh
git clone https://github.com/Yxwxwx/autoqc.git
cd autoqc
./tools/install.sh --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
autoqc run examples/01_mole_constexpr.cpp
```

`tools/install.sh` 常用选项：

| 选项 | 说明 |
| --- | --- |
| `--blas MKL\|OpenBLAS\|None` | 选择 LP64 数值后端（默认：`MKL`） |
| `--mpi` | 启用 MPI+OpenMP 混合并行 |
| `--hdf5` | 启用 HDF5 暂存与 checkpoint 存储 |
| `--libcint` | 同时拉取并编译可选 `libcint` 积分后端 |
| `--block2-dir PATH` | 启用可选原生 `block2` DMRG 组件 |
| `--no-kramers` | 关闭 `zquatev` Kramers 对角化支持 |

### 标准 CMake 构建与安装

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

完整的依赖准备、OpenBLAS/MPI/HDF5/Block2 配置及下游 `find_package(autoqc)` 接入方式请参阅 [安装指南](installation.md)。

## 核心能力

### 相对论与平均场电子结构

- **模块化 `H × W × Sym` SCF 框架。** 自由组合单/双体算符（`NR`、`SFX2C-1e`、`X2C-1e`、`X2CAMF`、`4c DC/DCB` 以及用户自定义 `TermEvaluator`）与 `RHF`、`UHF`、`ROHF`、`GHF`、`DHF` 波函数，支持稳定性分析、SOSCF / SMH / DIIS 收敛及点群/双群 Kramers 对称。（[SCF 文档](../scf.md) · [模块化架构](../scf_modularity.md) · [相对论 SCF 示例](../../examples/04_scf_relativistic.cpp)）
- **密度拟合与 Cholesky 分解。** 支持 BSE 辅助基与即时 `AutoAux`，覆盖实数空间轨道与复数相对论旋量 Coulomb 因子。（[DF/CD 文档](../df.md)）

### 多参考 CI、MCSCF、DMRG 与动态相关

- **精确 CI 与原生 DMRG。** 空间轨道与相对论旋量 `CASCI` / `FCI`（BinSim、CSF Graph、STP、双群旋量求解器）以及可选原生 `block2` DMRG（`SU2`、`SZ`、`SGF`）。（[FCI 文档](../fcisolver.md) · [CASCI 与 DMRG 文档](../casci.md)）
- **轨道准备与 SA-CASSCF。** 空间、旋量与完整 RKB `AVAS`、`UNO` 及 Pipek–Mezey 局域化，配合点群与 Kramers 双群态平均 `CASSCF`（二阶 `WMK` 与 Super-CI）。（[轨道准备文档](../orbitals.md) · [MCSCF 文档](../mcscf.md)）
- **内收缩与 DMRG 多参考相关。** 共享 `MCSCFResult` / `DMRGReference` 驱动 `SC-NEVPT2`、`FIC-NEVPT2`、`QD-SC-NEVPT2`（Van Vleck / Bloch）、`MS-FIC-NEVPT2`（SS-SR / MS-MR）、`SS-` / `XMS-CASPT2`、`FIC-MRCISD(+Q)`、无需 4-RDM 的混合 MPS-NEVPT2，以及非收缩 BigSite-NEVPT2 / BigSite-MRCISD，全面支持标量与旋量模式。（[ICMR 文档](../icmr.md) · [NEVPT2 文档](../nevpt2.md) · [DMRG-ICMR 文档](../dmrg_icmr.md)）

### 单参考相关与构建期 Wick 代码生成

- **构建期代数推导与代码生成。** `autoqc_wick_codegen` 在构建期自动推导并生成 `MP2`–`MP6`、`CCSD` / `CCSDT` / `CCSDTQ`、`PSA-ROCCSD` 与 ICMR 的精确张量收缩实现。（[Wick 文档](../wick.md) · [MP 文档](../mp.md) · [CC 文档](../cc.md)）

### 核心数值、积分引擎与 HPC 运行时

- **AO 积分与 AO→MO 变换。** 独立编译的 `mdgint`（支持 Cartesian、球谐与旋量积分及 Runtime SIMD）与可选 `libcint`，配合内存与 HDF5 分块外存 `AO→MO` 变换。（[AO 积分](../gto-integrals.md) · [mdgint](../mdgint.md) · [AO→MO](../ao2mo.md)）
- **显式内存、并行与存储。** 显式 `std::pmr` 分配器、`NDArray` / `einsum` / `GlobalArray`、矩阵无关线性与本征求解器、MPI+OpenMP 混合 `ExecutionContext` 及事务级 HDF5 暂存与 checkpoint。（[内存分配](../allocator.md) · [NDArray](../ndarray.md) · [并行运行时](../parallel.md) · [HDF5 存储](../storage.md)）

## 文档导航

架构概览、全部 25 个可运行示例与专题技术文档请参阅 [docs/zh/README.md](README.md)（简体中文）与 [docs/README.md](../README.md)（English）。

## 许可证

AutoQC 基于 [GNU 宽通用公共许可证 v3.0（LGPL-3.0）](../../LICENSE) 开源。第三方依赖保留其各自许可证（安装于 `share/autoqc/licenses/`）。
