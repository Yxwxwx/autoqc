# mdgint：AO 积分内核与批处理

仓库内相对独立的积分模块，使用项目 `utils/blas.hpp`，通过共享 xsimd 层统一 SIMD。
公开 mdgint 命名保持既有约定，是项目命名规则的明确例外。autoqc 适配层要求
`GtoMemoryMode::kAllowExternal`：内部返回容器、线程局部工作区和缓存不属于 autoqc 受控预算。

通过 CMake 子目录集成：

```cmake
add_subdirectory(path/to/mdgint)
target_link_libraries(your_program PRIVATE mdgint::mdgint)
```

```cpp
#include <mdgint.hpp>

int main() {
  const mdgint::Shell a{{0.0, 0.0, 0.0}, 0, {0.7}, {1.0}};
  const mdgint::Shell b{{0.2, 0.1, 0.0}, 0, {1.1}, {1.0}};
  const auto overlap = mdgint::Compute(mdgint::Operator::Overlap, a, b);
  const auto eri = mdgint::Compute(mdgint::Operator::Coulomb, a, b, a, b);
  const auto cart = mdgint::ComputeCart(mdgint::Operator::Coulomb, a, b, a, b);
  const auto spinor = mdgint::ComputeSpinor(
      mdgint::Operator::Coulomb, a, b, a, b);
  const auto precise = mdgint::ComputeSph(
      mdgint::Operator::Coulomb, a, b, a, b,
      {mdgint::Arithmetic::Extended, 1e-18});
  return overlap.empty() || eri.empty() || cart.empty() || spinor.empty() || precise.empty();
}
```

`ComputeCart`、`ComputeSph` 和 `ComputeSpinor` 分别返回 Cartesian、实球谐和
spinor 积分；`Compute` 是 `ComputeSph` 的内联默认入口。各组通过重载接收两个壳层、
四个壳层或 `ShellBatch`，算符统一使用 `Operator`：

| 壳层数 | 空间轨道和 spinor 均支持 | 仅 spinor 支持 |
| --- | --- | --- |
| 2 | `Overlap`、`Kinetic`、`Nuclear` | `OverlapSS`、`NuclearSS` |
| 4 | `Coulomb` | `CoulombSSLL`、`CoulombSSSS`、`GauntLSLS`、`GauntLSSL`、`BreitLSLS`、`BreitLSSL` |
| 批量 | `Coulomb` | — |

`Nuclear` 和 `NuclearSS` 的核列表作为第四个参数传入；其他两壳层算符也可传空列表，
再指定 `Accuracy`。`L`/`S` 按 a、b、c、d 的次序表示大/小分量；`S` 为未乘入
`1/(2c)` 的 `sigma.p` 作用。`OverlapSS` 对应两小分量重叠，即大分量动能的两倍。
不支持的算符与重载组合抛出 `std::invalid_argument`。

`ShellBatch` 包含四个只读 `span`：a/b 为逐项配对的 bra 列表，c/d 为逐项配对的 ket
列表。每个列表内的角动量和收缩数必须一致，原函数数可不同。批量输出顺序为
`[ket pair][bra pair][a][b][c][d]`；任一侧为空时返回空结果。

积分内核保持单线程；完整分子的 shell pair/quartet 循环由调用层用 OpenMP 并行。
`ShellBatch` 的 SIMD 批处理也在当前线程内执行，不创建工作线程。
公共函数支持并发调用：输入在整个调用期间保持只读，返回结果各自拥有存储。
临时内存池和 spinor 工作区使用 `thread_local`，共享系数缓存通过静态初始化或
`std::call_once` 发布。链接单线程 BLAS，或在启动工作线程前将所用 BLAS 的线程数
设为 1；mdgint 不修改进程级线程配置。例如外层使用 8 个 OpenMP 线程、MKL 作为
BLAS 时设置 `OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE`。
OpenBLAS、BLIS 也应使用单线程构建或对应的线程控制机制，避免内外两层并行。

可用 `cmake --install build/release --prefix /your/prefix` 安装。安装包含公共头文件、
库和 `lib/cmake/mdgint/mdgintTargets.cmake`（具体目录取决于 `GNUInstallDirs`）；
使用该 targets 文件前需找到 Threads，以及构建库时所用的 BLAS 依赖。

## 保留的优化

- Boys 插值表初始化只对最高阶求级数，低阶用扩展精度向下递推复用；求值热路径保持不变。
- 跨独立 shell quartet 的 SIMD 批量计算；按工作集和批量大小使用四/八通道。
- 编译期生成 R 递推依赖和投影表；低阶受控展开，高阶保留表驱动循环。
- 最高阶 Hermite 项提前收缩，减少中间矩阵和 Hermite-to-AO 变换。
- 小矩阵使用固定尺寸内核，选定形状将 R gather 与 GEMM 融合；其他形状使用通用 BLAS。
- 分离原函数对准备与积分内核，复用线程局部 PMR 存储；较大缓存受 32 MiB 上限约束。
- 高阶补偿递推、核吸引批量收缩、s/p 伙伴的调和变换，以及 spinor 的 Kramers 对称性。

生产代码按数值职责组织，并直接调用项目 BLAS：
`boys` 管理 Boys 函数，`core` 管理公共数值工具，`gto`/`basis` 管理 GTO 积分与原函数对，
`one` 管理单电子积分，`spinor` 管理相对论投影，`mdgint.hpp`/`.cpp` 提供公共接口及分派。
生产库不依赖 Eigen、LibintX 或 MKL JIT。

## 精度和部署

FP64 使用固定 Boys 插值表和渐近切换，Extended 使用扩展精度递推/级数；
`boys_tolerance` 约束扩展精度级数的相对余项，不是整个积分的总误差保证。
高角动量、近中心及异号收缩会放大消减误差，应按实际问题验证 Extended。

项目构建选择 `AUTOQC_MD_ISA=Portable|AVX2|AVX512|Runtime`。Runtime 需要启用
`AUTOQC_RUNTIME_SIMD`，用独立对象隔离各 ISA，入口选择函数表，内部递推不重复分派。
多版本增加编译和库体积，固定 ISA 适合已知硬件。无需 `-march=native` 或全局 fast-math。

归一化、AO 顺序和未缩放 RKB/Gaunt/Breit 约定见 [积分接口](gto-integrals.md)。
正式测试合并在 `unit_test/mol/mole_test.cpp`，性能及外部参考驱动位于 `tmp/`。
许可与原来源文件保留在 `src/mdgint/`，共享 BLAS 的 Apache-2.0 声明见 `wick_qc.LICENSE`。
