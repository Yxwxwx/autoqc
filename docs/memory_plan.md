# 顺序 phase 的模块工作区

## 跨方法预检

`MemoryFootprint{resident, peak}` 用字节表示阶段结束后保留的结果和阶段内的峰值。
`a.Then(b)` 假定 a 的临时区已经释放，结果仍在使用。合并峰值取
`max(a.peak, a.resident + b.peak)`，加法检查溢出。编译期可以检查已知部分。

```cpp
constexpr auto plan = spec.Prepare();
constexpr auto fit = autoqc::DFPlan<spec.NumShells()>(
    spec, "cc-pvtz-jkfit", autoqc::DFSpace::kDirac);
constexpr auto minimum = autoqc::MemoryFootprint{plan.ResidentBytes(), plan.PeakBytes()}
                             .Then(fit.Memory(1));
static_assert(minimum.peak <= spec.MaxMemoryBytes());
```

这里假设保留一个辅助方向，只能提前排除肯定超限的输入。已知活性空间时可继续接上
`SCFResult::MinimumMemory`、`MCSCFMacroPlan::Memory` 和 `NEVPT2MemoryPlan::MinimumMemory`。
[四分量算例](../unit_test/icmr/nevpt2_test.cpp) 中的 `PreparedDiracGroundState` 展示了完整组合。
准备期按实际秩、AVAS 结果、对称性分块和并行布局重新检查。用 `Require(available)` 时，
已从余额扣除的结果不再重复计费。第三方库内部工作区和进程 RSS 单独统计。

## 工作区复用

`memory_plan.hpp` 增量复用 `TensorMemoryPlan<std::byte, slots>` 的对齐、容量和绑定
检查。`ModuleMemoryPlan<slots>::Prepare` 接收固定数量的 slot 描述；各 slot 的数量、
对齐和 phase 可以是 constexpr 或运行期尺寸。计划值拥有全部元数据，准备后不可赋值，
资源描述符不移动、不复制。不需要 PMR 默认资源，也不在执行时增长。

编译期计划确定元素数、偏移和可复用的生存期。用 `Bytes()` 申请整块存储后，
不要再累加绑定到该块的子视图。调用方保留的输入输出、独立分配的索引和外部
库保留额仍需单独计算。准备时用实际保留秩、每个节点上的进程数和当前可用
预算复查。通过容量检查不能保证操作系统或第三方库后续分配成功。

每个 slot 声明 `double`、`complex<double>`、`int` 或 `byte` 类型、元素数、对齐、
用途和半开存活区间 `[first_phase, last_phase)`。slot id 是请求数组下标。worker
用途还带调用方定义的 worker 编号，每个 worker 的请求须显式列出。通信和 I/O 用途
目前只预留字节，不执行通信或写盘。

同一 kernel 的输入与输出必须同时包含该 kernel 所属的 phase。区间不重叠的 slot
可按 first-fit 复用字节区域；不做异步 DAG 调度或全局最优布局。`Prepare(requests,
false)` 关闭复用，便于排查生命周期错误。容量不足在 Prepare 返回计划之前抛
`ArrayError(kWorkspace)`；不合法类型、尺寸或对齐为 kLayout，算术溢出为 kOverflow。

    constexpr auto plan = autoqc::ModuleMemoryPlan<2>::Prepare(std::array{
        autoqc::ModuleMemorySlot::For<double>(8, 0, 1,
            autoqc::MemoryPurpose::kPhase, 64),
        autoqc::ModuleMemorySlot::For<int>(16, 1, 2,
            autoqc::MemoryPurpose::kPhase, 64)});
    static_assert(plan.Bytes() == 64);
    auto storage = plan.Allocate(allocator);
    if (!storage) return 1;
    {
      autoqc::ModuleResources resources(plan, storage.Value().Span());
      resources.BeginPhase(0);  // double 的生命周期开始，值初始化
      auto values = resources.Get<double>(0);
      // values 及消费者在进入 phase 1 前必须结束。
      resources.BeginPhaseForOverwrite(1);  // 结束 double，开始 int
      auto indices = resources.Get<int>(1);
      std::fill(indices.begin(), indices.end(), 3);  // 覆盖写先写后读
    }  // 结束仍活跃的对象生命周期

所有权关系为 `allocator backend → Buffer<byte> → ModuleResources → typed spans / NDArray`，
其中 plan 和 backing 均由 ModuleResources 借用，必须比它活得久。临时 plan 绑定被
编译期拒绝。`BeginPhase` 只能严格向前；同一 phase 的多次 kernel 调用直接复用
Get 得到的 spans。若整轮算法需要重复，从同一 backing 重新构造资源描述符。

进入 phase 时先结束退休对象，再通过 C++20 未初始化构造算法建立新类型的对象
生命周期；Get 使用 `std::launder` 获取当前对象。跨类型复用不依赖 C++23
`start_lifetime_as`。普通 BeginPhase 值初始化，ForOverwrite 只让 trivial 默认
构造类型免清零，complex 保留安全构造。仍活跃的 persistent slot 不会重新构造。
raw span 不会自动失效检测；必须先结束旧借用和全部在途消费者，才能复用其区域。

同一个 ModuleResources 只支持一次严格前进的 phase 序列，不能回到 phase 0。
同一 phase 内可以反复执行 kernel 并复用 Get 得到的存储；重新构造资源描述符不
代表已定义跨周期长期数据保留语义。当前未新增 cycle/reset API，也不放松单调检查。

构造 ModuleResources 会检查完整容量、每个非空 slot 的最终地址对齐及 backing 与
plan/资源描述符的别名。Get 拒绝不活跃或类型不匹配的 slot。空 slot 不要求强化对齐，
不构造元素。每个并发消费者须有独立的 backing 和资源描述符。

`BudgetReport()` 区分实际布局的 `backing_bytes`、固定的 `plan_metadata_bytes`、
所有 slot 同期逻辑峰值和各用途的逻辑峰值；`WorkerPeakBytes(id)` 单独报告 worker。
每个用途可能在不同 phase 达峰，不能把各用途峰值相加作为总体 backing；逻辑归因也
不能再次加到 backing 上。Prepare 的 `backing_limit` 只限制 backing；调用方另计
`sizeof(ModuleResources<slots>)` 与报告中的 plan 元数据。系统 heap rounding、
第三方缓存和 RSS 不在这个报告中。

`Layout()` 提供只读 offset/count/alignment 明细，`Allocate(allocator)` 一次分配
最大所需对齐的 byte owner，也可使用调用方已拥有的对齐字节区域。动态 rank NDArray
仍须借用稳定的 shape/stride 元数据，ModuleResources 不隐式创建或拥有这些元数据。

测试见 `unit_test/utils/memory_plan_test.cpp`。
