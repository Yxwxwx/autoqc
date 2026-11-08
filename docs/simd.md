# SIMD：共享数学层与运行时 ISA 隔离

`utils/simd.hpp` 统一使用 xsimd 14.3.0，不包装第二套向量 API。共享层提供架构选择、
安全尾部 staging、融合 FMA 和标量退路；既有有收益的 ISA 专用 gather/shuffle 保留在局部内核。
普通代码不依赖 `std::experimental::simd` 或 C++26 `std::simd`。

## 数值热路径

NDArray 连续复制、实数 Norm 和 native GEMM 复用此层。尾部不越界加载；复数的 NaN/Inf、
signed zero 等情况按批选择安全退路；Norm 先缩放再求和，避免朴素平方和的溢出。
native GEMM 的宽实数 N 路径采用多行寄存器块，转置、短 K、复数和尾块保留适用路径。
大规模 einsum 仍通过成熟 BLAS；SIMD 迁移不等于整个收缩算法获得同等加速。

mdgint 在独立 quartet 间向量化，低角动量短批通常使用四通道，高阶可使用八通道。
递推、提前收缩和布局算法决定收益，不能只按寄存器宽度选择最优策略。

## 固定与运行时分派

主工具链 Clang/x86-64 Linux 默认开启 `AUTOQC_RUNTIME_SIMD=ON`；显式 OFF
保留固定 ISA 路径，其他平台默认使用已支持的便携配置。在 Runtime 配置中，
分别编译 baseline、AVX2/FMA、AVX-512 F/CD/DQ/VL 内核。`cmake/IsolateSimd.cmake`
隔离内部符号，检查入口、启动初始化和指令边界；检测器与公共入口以基线指令编译。
不支持的 CPU 不进入宽指令对象。静态 SDK 导出本机对象，普通消费者无需 LLVM LTO 插件。
检测器由 `simd.hpp` 直接编译，GEMM 对象由 `blas.hpp` 按各 ISA 编译；不需要对应的 `.cpp`。

数学分派放在完整矩阵节点入口，小节点及已有最高 ISA 内联路径避免重复选择。
mdgint 独立项目在同一工具链下默认 `MDGINT_SIMD=RUNTIME`，AutoQC 侧默认
`AUTOQC_MD_ISA=Runtime`。它拥有自己的 CPU/OS 检测、隔离对象和函数表，
不依赖 AutoQC SIMD。宿主通过 `mdgint::SimdWidth()` 查询实际选择的 0/4/8 通道，
积分内部递推不反复检测。
两种多版本都增加二进制体积，不保证每个尺寸都更快，也不取代显式线程预算。

## 验证范围

`unit_test/utils/simd_test.cpp` 检查尾部、FMA 等边界；ndarray 和 mol 综合测试检查
完整数值路径。旧 CPU、ARM、Windows、WASM 的真实硬件验证与强制选择/反汇编不同，
不能相互替代。性能结论须给出同硬件、同精度、同线程数的完整操作基线。
Enzyme 可选能力见 [自动微分](autodiff.md)，不默认对整个 GTO 内核求导。
