# 技术文档

[English](../README.md) · [安装指南](installation.md) · [示例](../../examples/README.md)

AutoQC 围绕四个可组合的 C++23 层次构建，坚持显式资源所有权与零隐式全局状态：

1. **编译期分子模型与积分引擎（`src/mol/`、`src/mdgint/`）** — `constexpr` 分子与基组定义（`Mole::Create()`）、离线 BSE 基组目录、`mdgint`（及可选 `libcint`）Cartesian/球谐/旋量 AO 积分、RI/CD 密度拟合与 `AO→MO` 变换。
2. **模块化相对论与非相对论平均场（`src/scf/`、`src/orbitals/`）** — 以 `Method<Hamiltonian, WaveFunction, Symmetry>` 静态组合 `NR`、`SFX2C-1e`、`X2C-1e`、`X2CAMF` 与 4c `DCB-DHF`，支持点群/双群 Kramers 对称以及 `AVAS` / `UNO` / Pipek–Mezey 轨道准备。
3. **多参考与单参考电子相关（`src/ci/`、`src/mcscf/`、`src/ic/`、`src/nevpt2/`、`src/caspt2/`、`src/mrci/`、`src/wick/`、`src/mp/`、`src/cc/`）** — 精确空间/旋量 CI 与原生 `block2` DMRG、`WMK` / Super-CI `CASSCF`，以及构建期 Wick 自动生成的 `MP2`–`MP6`、`CCSD`–`CCSDTQ`、`SC/FIC/QD-SC/MS-FIC NEVPT2`、`SS/XMS-CASPT2`、`FIC-MRCISD(+Q)`、混合 MPS-NEVPT2 与 BigSite-NEVPT2/MRCISD。
4. **显式 HPC 运行时（`src/utils/`）** — 显式 `std::pmr` 分配器、`NDArray` / `einsum` / `GlobalArray`、Runtime SIMD（`xsimd`）、矩阵无关求解器、编译期 `Msg<verbose>`、MPI+OpenMP 混合 `ExecutionContext` 以及有界 HDF5 暂存与 checkpoint。

## 可运行示例

安装 SDK 后，`examples/` 下的全部 25 个独立 C++23 程序均可通过 `autoqc run examples/<file>.cpp` 直接编译运行（详见 [examples/README.md](../../examples/README.md)）。

| 计算任务 | 独立程序 | 可选特性 |
| --- | --- | --- |
| 编译期分子、基组与内存预算校验 | [01_mole_constexpr.cpp](../../examples/01_mole_constexpr.cpp) | — |
| RHF、UHF、ROHF、GHF、稳定性分析与点群 SCF | [02_scf_rhf_uhf_rohf_ghf.cpp](../../examples/02_scf_rhf_uhf_rohf_ghf.cpp) · [03_scf_symmetry.cpp](../../examples/03_scf_symmetry.cpp) | — |
| 相对论 SCF 层级（`NR` → `SFX2C` → `X2C` → `X2CAMF` → `4c DCB`）与自定义算符项 | [04_scf_relativistic.cpp](../../examples/04_scf_relativistic.cpp) · [05_scf_custom_term.cpp](../../examples/05_scf_custom_term.cpp) | `libcint`（`04`） |
| 构建期 Wick `MP2` 与 `CCSD`（RHF / ROHF / UHF、冻结核） | [06_mp2_ccsd.cpp](../../examples/06_mp2_ccsd.cpp) | — |
| 空间对称、相对论双群与 DMRG `CASCI` | [07_casci_symmetry.cpp](../../examples/07_casci_symmetry.cpp) · [08_casci_relativistic.cpp](../../examples/08_casci_relativistic.cpp) · [09_casci_dmrg.cpp](../../examples/09_casci_dmrg.cpp) | `block2`（`09`） |
| 点群与 Kramers 相对论 `SA-CASSCF`（`WMK`） | [10_mcscf_symmetry.cpp](../../examples/10_mcscf_symmetry.cpp) · [11_mcscf_relativistic.cpp](../../examples/11_mcscf_relativistic.cpp) | — |
| 单态、多态与相对论 `NEVPT2` / `CASPT2` / `FIC-MRCISD(+Q)` | [12_mr_single_state.cpp](../../examples/12_mr_single_state.cpp) · [13_mr_multistate.cpp](../../examples/13_mr_multistate.cpp) · [14_mr_relativistic_nevpt2.cpp](../../examples/14_mr_relativistic_nevpt2.cpp) | `libcint` |
| MPI + OpenMP 混合并行 `RHF → SA-CASSCF → MS-FIC-NEVPT2` | [15_mpi_hybrid.cpp](../../examples/15_mpi_hybrid.cpp) | `MPI` + `libcint` |
| DMRG-SCF、混合 MPS-NEVPT2（无 4-RDM）与 BigSite-NEVPT2/MRCISD（标量/旋量） | [16_mr_dmrg.cpp](../../examples/16_mr_dmrg.cpp) · [17_mr_spinor_dmrg.cpp](../../examples/17_mr_spinor_dmrg.cpp) · [18_mps_nevpt2.cpp](../../examples/18_mps_nevpt2.cpp) · [19_mps_spinor_nevpt2.cpp](../../examples/19_mps_spinor_nevpt2.cpp) · [20_bigsite_nevpt2.cpp](../../examples/20_bigsite_nevpt2.cpp) · [21_bigsite_spinor_nevpt2.cpp](../../examples/21_bigsite_spinor_nevpt2.cpp) | `block2` + `libcint` |
| 空间、旋量与 4c RKB `AVAS` / `PM` 轨道准备 + 4c HBr `DF-DHF → WMK → FIC-NEVPT2` | [22_orbital_preparation.cpp](../../examples/22_orbital_preparation.cpp) · [23_orbital_preparation_rkb.cpp](../../examples/23_orbital_preparation_rkb.cpp) · [24_prepared_mcscf.cpp](../../examples/24_prepared_mcscf.cpp) · [25_hbr_4c_nevpt2.cpp](../../examples/25_hbr_4c_nevpt2.cpp) | — |

## 专题指南

### 1. 安装、分子模型与积分

| 主题 | 文档 |
| --- | --- |
| 构建、安装、可选后端、CLI 与下游 CMake 接入 | [安装指南](installation.md) |
| 编译期 `Mole`、离线基组目录、AO 布局与 SDK CLI | [Mole、基组与 SDK](../mol.md) |
| GTO 后端（`mdgint`、`libcint`、`libint2`、`libintx`）与积分规划 | [AO 积分](../gto-integrals.md) |
| 独立 `mdgint` AO 积分引擎与 Runtime SIMD 分派 | [mdgint](../mdgint.md) |
| RI 密度拟合与 Cholesky 分解（实数与旋量） | [RI 与 Cholesky 分解](../df.md) |
| 内存与 HDF5 外存分块 `AO→MO` 积分变换 | [AO→MO 变换](../ao2mo.md) |

### 2. 相对论与非相对论 SCF、对称性与轨道准备

| 主题 | 文档 |
| --- | --- |
| `RHF`、`UHF`、`ROHF`、`GHF`、`DHF`、`X2C`、`X2CAMF`、初猜与收敛 | [SCF 基础设施](../scf.md) |
| 类型安全的 `Method<Hamiltonian, WaveFunction, Symmetry>` 组合 | [SCF 模块化架构](../scf_modularity.md) |
| 有限点群与双群代数、不可约表示与 Kramers 配对 | [点群与双群代数](../point_group.md) |
| 空间、旋量与 RKB `AVAS`、`UNO` 及 Pipek–Mezey 局域化 | [轨道准备](../orbitals.md) |

### 3. 多参考与单参考电子相关

| 主题 | 文档 |
| --- | --- |
| 空间与相对论旋量 FCI（BinSim、CSF Graph、STP、双群） | [精确 FCI 求解器](../fcisolver.md) |
| `CASCI` 与原生 `block2` DMRG 集成（`SU2`、`SZ`、`SGF`） | [CASCI 与 DMRG](../casci.md) |
| 单态与态平均 `CASSCF`（`WMK`、Super-CI、checkpoint） | [MCSCF / CASSCF](../mcscf.md) |
| `SC/FIC/QD-SC/MS-FIC NEVPT2`（标量与相对论旋量） | [NEVPT2](../nevpt2.md) |
| 内收缩 `NEVPT2`、`CASPT2` 与 `FIC-MRCISD(+Q)` | [ICMR 方法](../icmr.md) |
| DMRG-SCF 参考态、混合 MPS-NEVPT2 与 BigSite-NEVPT2/MRCISD | [DMRG-ICMR](../dmrg_icmr.md) |
| 构建期 Wick 代数与代码生成（`autoqc_wick_codegen`） | [Wick 构建期代数](../wick.md) |
| 单参考 `MP2`–`MP6` 与 `CCSD` / `CCSDT` / `CCSDTQ` / `PSA-ROCCSD` | [MP](../mp.md) · [CC](../cc.md) |

### 4. 核心数值、并行、存储与开发工具

| 主题 | 文档 |
| --- | --- |
| 显式 `std::pmr` 分配器与顺序 phase 工作区规划 | [内存分配](../allocator.md) · [内存规划](../memory_plan.md) |
| 本地 `NDArray` / `einsum`、BLAS/LAPACK、Runtime SIMD 与矩阵无关求解器 | [NDArray](../ndarray.md) · [BLAS](../blas.md) · [SIMD](../simd.md) · [求解器](../solvers.md) |
| 可选 Enzyme 自动微分（affine/GEMM 核） | [自动微分](../autodiff.md) |
| MPI+OpenMP 混合 `Runtime`、`ExecutionContext` 与 `GlobalArray` | [并行运行时](../parallel.md) |
| 类型化 HDF5 存储、有界 `ScratchSession` 与原子 checkpoint | [HDF5 存储](../storage.md) · [Scratch](../scratch.md) · [Checkpoint](../checkpoint.md) |
| 编译期日志（`Msg<verbose>`）、计时器、核心测试与代码规范 | [Msg](../msg.md) · [Timer](../timer.md) · [测试指南](../../unit_test/README.md) · [代码规范](../../TOOLING.md) |
