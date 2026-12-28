# autoqc

C++23 量子化学计算库，面向 CPU 和相对论 Hartree–Fock 计算。
主库采用头文件实现；默认数值 SDK 预编译常用 RHF/UHF 并准备 Clang PCH。
mdgint、运行时 SIMD 和可选 AD 保留隔离编译。
主工具链下 AutoQC 与 mdgint 均默认开启 Runtime SIMD，各自独立分派。

## 功能

- `src/utils/`：显式内存分配、[消息输出](docs/msg.md)、[计时器](docs/timer.md)、
  NDArray/einsum、BLAS/LAPACK、[点群/双群代数](docs/point_group.md)、[矩阵无关 solver](docs/solvers.md)、xsimd、
  OpenMP、可选 MPI 和 HDF5 scratch/checkpoint。
- `src/mol/`：分子、基组、编译期 AO 尺寸查询及 AO 积分接口。
- [RI/CD](docs/df.md) 支持 BSE 辅助基、AutoAux、实数和相对论 spinor Coulomb 因子。
- `src/scf/`：默认 mdgint；主打 RHF/UHF/GHF、对应 SFX2C、DHF、X2CAMF-HF，
  提供 [H/W/S 组合](docs/scf_modularity.md)，
  包括普通有限群 NR SCF 及其对称标签 checkpoint；支持范围见技术文档。
- `src/wick/`、`src/mp/`、`src/cc/`：构建期精确方程；无点群 R/U/G 的
  [MP2](docs/mp.md)（含 ROHF singles）与 RHF/ComplexRHF、ROHF PSA、UHF、标量 GHF
  [CCSD](docs/cc.md) 内存计算。
- `src/ao2mo/`：[AO→MO 变换](docs/ao2mo.md)，支持内存计算和 HDF5 分块写盘。
- `src/ci/`：[FCI](docs/fcisolver.md) 支持空间轨道、spinor 与双群计算。[CASCI](docs/casci.md) 可使用可选的 block2 DMRG 后端。
- `src/mdgint/`：独立积分模块，支持 Cartesian、球谐和 spinor 积分；
  项目还提供可选 libcint 后端。

## 依赖

- C++23 编译器（主工具链 Clang/LLVM 21.1.8）、CMake 3.28+、Ninja。
- xsimd 14.3.0；测试使用 GoogleTest。
- 按功能启用 LLVM libomp、MPI、HDF5、MKL LP64 或 OpenBLAS；mdgint 默认 MKL，可选 OpenBLAS／Native。
- 普通 C++ SDK 和 CLI 不依赖 Python。默认开启 KR（zquatev，需 MKL LP64），
  默认关闭 libcint；开启相应选项后，CMake 从 Git 获取固定版本并用项目工具链编译。

## 构建与使用

本集群使用固定工具链；构建和数值测试在计算节点执行：

```sh
for preset in core-only core-only-mpi; do
  tools/dev-env.sh cmake --preset "$preset" &&
  tools/dev-env.sh cmake --build --preset "$preset" &&
  tools/dev-env.sh ctest --preset "$preset" || exit 1
done
tools/dev-env.sh cmake --install build
```

每次成对构建、测试 `build/`（无 MPI）与 `build-mpi/`（有 MPI）。
`core-only`/`core-only-mpi` 关闭 KR 和 BLAS/LAPACK；数值配置成对使用
`native-release-local`/`native-release`（开启 KR），Debug 对应
`native-debug-local`/`native-debug`。需要 libcint 时两边均加 `-DAUTOQC_ENABLE_LIBCINT=ON`；
关闭 KR 用 `-DAUTOQC_ENABLE_ZQUATEV=OFF`。源码缓存在构建目录 `_deps/`，
库和许可证随 SDK 安装，不依赖 `external/`。

用户输入是普通 C++，例如 `h2o.cpp`：

```cpp
#include <mol/mole_builder.hpp>
#include <utils/msg.hpp>

int main() {
  constexpr auto water = autoqc::Mole::Create()
      .Atom("O", 0, 0, 0)
      .Atom("H", 0, .757, .587)
      .Atom("H", 0, -.757, .587)
      .Basis("cc-pvdz");
  static_assert(water.NumAOs(autoqc::AoRepresentation::kSpherical) == 24);
  const auto mol = water.Build();
  autoqc::msg::println("natm={} nao={}", mol.NumAtoms(),
                       mol.NumAOs(autoqc::AoRepresentation::kSpherical));
}
```

```sh
tmp/sdk-core-only/bin/autoqc run h2o.cpp
```

详见 [Mole/SDK](docs/mol.md)、[NDArray/einsum](docs/ndarray.md)、
[AO 积分](docs/gto-integrals.md)、[测试](unit_test/README.md)和[代码规范](TOOLING.md)。
