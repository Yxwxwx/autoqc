# Affine 自动微分：显式工作区与有限数值域

`utils/autodiff.hpp` 提供 `AffineJvpInto<T>` 和 `AffineVjpInto<T>`，支持
float、double 及对应复数，求导数学映射
`alpha * (conjugate_x ? conj(x) : x) + beta * y`。
这是有限输入、有限中间值域内的导数接口；不改变 `CopyInto` 对 NaN/Inf、
零系数跳过读取和允许原地操作的 primal 契约，也不宣称对这些特殊值求导。

```text
-DAUTOQC_ENABLE_AUTODIFF=ON
-DAUTOQC_ENZYME_PLUGIN=/absolute/path/to/ClangEnzyme-21.so
```

组件为 `autoqc::autodiff`。Enzyme 仅用于编译该组件，默认构建仍关闭 AD；
普通消费者链接预编译导数，无需自行加载插件。可选组件随 CMake 导出，
插件 SHA256 和启用状态进入 SDK 构建身份。当前工具链验证限 Clang 21.1.8。
实现保存在同一个头文件中；CMake 仅在构建导数组件时编译该头文件并加载插件。

- x、y、alpha、beta 均活动，长度和共轭标志为常量。
- JVP 覆盖输出 tangent；VJP 累加输入及两项系数 adjoint，保留 seed。
- 复数使用实内积定义，覆盖共轭和零 alpha/beta。
- 输出、adjoint、workspace 彼此及与所有只读输入不得重叠；
  所有 shape/overflow/workspace/alias 检查先于写入。
- JVP 工作区为 N 个 T，VJP 为 2N 个 T，分别通过
  `AffineJvpWorkspaceElements<T>` / `AffineVjpWorkspaceElements<T>` 查询。
  工作区不拥有数据，调用者可放入现有 `ModuleMemoryPlan` 的 worker/phase slot。
  VJP 重算 primal，无跨调用 tape；调用返回即可复用工作区。
  这些数值仅计调用者缓冲，不包括编译器栈帧和 C++ 异常运行时。

## 实现边界

JVP/VJP 作用于实内积定义的数学映射，复数共轭不按全纯导数处理。有限域内采用显式
实虚部分量计算，避免编译器复数 runtime 及临时构造引入隐藏 tape；此约束不改变普通
NDArray 的特殊值语义。VJP 重算 primal，返回后不保留跨调用 tape。

测试位于 `unit_test/utils/autodiff_test.cpp`，覆盖解析导数、实内积对偶、共轭、系数导数、
资源/alias 错误与独立工作区。组件默认关闭，普通 ndarray/mdgint 不依赖 Enzyme。
GTO 生产 AD 不在当前范围，梯度积分应由积分库明确实现并验证。
