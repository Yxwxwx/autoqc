# mdgint

AO 积分内核：Cartesian / spherical / spinor，S/T/V/ERI、小分量、Gaunt/Breit LSLS/LSSL，
点核/有限高斯核、ShellBatch SIMD 批处理及 FP64/Extended 精度。
内核单线程，可由调用方 OpenMP 并发执行。

依赖：C++23、xsimd 14.3.0、项目 `utils/blas.hpp` 及所选 BLAS（主配置为 MKL）。
内部容器与线程局部缓存属于显式允许的外部分配，不纳入 autoqc allocator 的硬预算。

```cpp
#include "mdgint/mdgint.hpp"

const mdgint::Shell a{{0, 0, 0}, 0, {.7}, {1.}};
const mdgint::Shell b{{.2, .1, 0}, 0, {1.1}, {1.}};
const auto overlap = mdgint::Compute(mdgint::Operator::Overlap, a, b);
const auto eri = mdgint::ComputeCart(mdgint::Operator::Coulomb, a, b, a, b);
const std::vector<mdgint::Nucleus> nuclei{{{0, 0, 0}, 1, 2e8}};
const auto potential = mdgint::Compute(mdgint::Operator::Nuclear, a, b, nuclei);
```

接口、布局、优化和数值限制见 [技术文章](../../docs/mdgint.md)。

