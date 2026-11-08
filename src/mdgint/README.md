# mdgint

独立 C++23 GTO 积分库，内核单线程，可由调用方并发调用。

- Cartesian、球谐和 spinor；单／双电子、SS、Gaunt/Breit 积分。
- 点核与有限高斯核、FP64／Extended、壳层批处理与 SIMD。
- 默认 **MKL LP64**，可选 OpenBLAS LP64 或 Native；主工具链默认开启 Runtime SIMD。
- 必需 xsimd 14.3.0 与标准 C++ 线程设施；Native 不需要 BLAS。
  不依赖 AutoQC、MPI、OpenMP、HDF5 或 Python。可选测试使用 GoogleTest。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMDGINT_BLAS_BACKEND=MKL -DMDGINT_SIMD=RUNTIME
cmake --build build --parallel 4
cmake --install build --prefix /your/prefix
```

`MDGINT_BLAS_BACKEND=MKL|OpenBLAS|Native`；`MDGINT_SIMD=NONE|AVX2|AVX512|RUNTIME`。
Runtime 当前面向 Clang/x86-64 Linux，自动检测 CPU/OS 支持并选择 ISA；固定 ISA 构建
须在匹配硬件上运行。`runtime.hpp` 的 `SimdWidth()` 可查询实际 0/4/8 通道，
不分配内存、不通信。BLAS 默认用单线程配置，不修改调用方线程设置。
并发调用 OpenBLAS 需使用支持并发的单线程构建（`USE_LOCKING=ON`）。
切换 MKL/OpenBLAS 只重编小型后端绑定，可复用昂贵的递推对象。
`CMAKE_PREFIX_PATH` 指向 xsimd／BLAS 安装目录；不在配置时下载依赖。

```cmake
find_package(mdgint CONFIG REQUIRED)
target_link_libraries(your_program PRIVATE mdgint::mdgint)
```

```cpp
#include <mdgint.hpp>

int main() {
  const mdgint::Shell a{{0, 0, 0}, 0, {.7}, {1.}};
  const mdgint::Shell b{{.2, .1, 0}, 0, {1.1}, {1.}};
  const auto overlap = mdgint::Compute(mdgint::Operator::Overlap, a, b);
  const auto eri = mdgint::ComputeCart(mdgint::Operator::Coulomb, a, b, a, b);
  return overlap.empty() || eri.empty();
}
```

系数乘原始 Cartesian 单项式，调用方提供归一化；末轴连续。
球谐 p 顺序为 x/y/z，更高角动量为 m=-l…l；spinor 小分量不含 1/(2c)。
`Nucleus{center,charge,zeta}` 使用 Bohr，zeta=0 为点核，正值为高斯核指数（Bohr⁻²）。
返回值拥有内存，输入在调用期间保持只读；内部 STL/PMR/TLS 缓存由本库自行管理。

```sh
cmake -S . -B build -DMDGINT_BUILD_TESTS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

交叉编译需通过 `MDGINT_BOYS_CODEGEN` 提供主机上的构表程序。
既有 LibintX 来源和 LGPL 署名保留在数值源码中；对应许可见 `licenses/`。
Native 矩阵核的 Apache-2.0 来源说明见 `licenses/Apache-2.0.txt`。
