# allocator.hpp

`ExecutionContext::AllocateBuffer<T>` 默认值初始化。只有首个生产者覆盖全部可读元素时，
才使用 `AllocateBuffer<T, BufferInitialization::kOverwrite>`。此模式启动对象生命周期，
不保证初值。空任务、增量和回退路径必须先写入有效值，再读取或参与归约。

`BudgetAllocator::ReserveBytes(bytes)` 返回不分配 backing 的可移动作用域预留；
额度与普通分配、resize/remap 共用上限，析构或 `Reset()` 归还。失败不改变额度，
通过 `MemoryResult` 报错。`AvailableBytes()` 已扣除受控分配和预留，
`ReservedBytes()` 单独报告预留；`Stats()` 仍只统计实际受控分配。
预留仅作用于当前 budget，不自动传播到 child；budget 必须活过预留对象。
MoleOwner 的 `ReserveExternalBytes()` 同时预留分子和进程额度，任一失败回滚；
它表示已声明的外部容量，不是实测 RSS，也不替第三方库分配内存。

公开接口采用 Zig 风格：Allocator 是可复制的借用值（上下文指针＋函数表），具体后端持有状态。分配失败通过 MemoryResult 返回，不用异常传递。实现为独立 C++20 代码，借鉴 [Zig Allocator](https://github.com/ziglang/zig/blob/0.15.2/lib/std/mem/Allocator.zig) 的接口分层，没有复制 Zig 或 block2 源码。

## 基本使用

    #include "utils/allocator.hpp"

    int main() {
      autoqc::BudgetAllocator budget(autoqc::SystemAllocator(), 1 << 20);
      auto allocator = budget.GetAllocator();  // 按值传给普通函数
      auto result = allocator.Alloc<double>(128);
      if (!result) {
        const auto error = result.Error();  // code / bytes / alignment / location
        return error.code == autoqc::MemoryErrorCode::kOutOfMemory ? 1 : 2;
      }
      auto values = result.Value();           // std::span<double>
      values[0] = 3.0;
      allocator.Free(values);
      return 0;
    }

Alloc<T> 对数值/POD 元素进行 value initialization；AllocBytes 返回未初始化的原始字节。
`AllocForOverwrite<T>` / `Buffer<T>::CreateForOverwrite` 显式开始对象生命周期，
trivial 默认构造类型不清零；调用方必须先写后读。`std::complex` 等非 trivial 默认构造
类型保留安全值初始化，不承诺免清零。普通 `Alloc` / `Create` 的语义不变。
`Buffer<T>::CreateParallel(allocator, count, workers)` 仍由调用线程申请一块
内存。大数组的值初始化可使用至多 `workers` 个 OpenMP 线程；已在并行区、
单线程或无 OpenMP 时串行初始化。各线程只构造自己的连续区间，不并发访问分配器。
零长度请求成功返回空 span，不调用后端、不消耗预算；释放空 span 无操作。
允许普通 trivial 类型及 std::complex<float/double/long double>，编译期排除 owning 容器、const 元素及会隐式分配的自定义构造类型。

MemoryResult 必须先检查成功状态再调用 Value；失败时用 Error。诊断不拥有字符串或堆内存。
值和错误构造函数均为 `explicit`；手写返回值使用 `MemoryResult<T>{value}` 或
`MemoryResult<T>{error}`，不依赖隐式转换。
错误码为 kOutOfMemory、kInvalidAlignment、kSizeOverflow；预算不足和后端耗尽都属于 kOutOfMemory。
CheckedBytes 的溢出诊断保存 count / element_size，而不是已经溢出的乘积。
尺寸受 size_t 和 ptrdiff_t 范围限制，对齐必须是非零的 2 的幂。

## 所有权与组合

| 接口 | 状态和用途 |
| --- | --- |
| Allocator | 两个指针的非 owning 值；复制后共用同一后端。没有默认全局分配器。 |
| SystemAllocator() | 无状态、线程安全的系统后端；至少 64 字节对齐，支持更高对齐。 |
| BudgetAllocator<> | 显式 child，统计逻辑字节并限制预算；默认不加锁。 |
| BudgetAllocator<true> | 用锁串行化 child 调用和统计查询，支持跨线程释放；child 不得回调重入该包装器。 |
| FixedBufferAllocator | 借用调用者的 byte span；单线程、固定容量、没有上游增长。尾部分配可原地 resize/free。 |
| ArenaAllocator | 显式 child；按需申请块，块元数据也存于 child 分配中；单线程。 |
| Buffer<T> | 可选的 move-only RAII owner，Create / Clone 返回 MemoryResult，析构自动 Free。 |
| PmrResource | 仅为 PMR 容器提供适配；按 PMR 契约把错误转为 std::bad_alloc。 |

后端对象和 VTable 必须比所有 Allocator 副本及分配活得更久。Allocator 不拥有后端，也不延长它的生命周期。
Buffer 持有 Allocator 副本，拥有数据；span 仅借用数据。Buffer 的移动不会分配，跨后端移动赋值先释放目标旧数据。
不提供隐式深复制；Clone(destination) 明确选择新数据的来源，失败保留原数据。
Clone 对可无异常复制构造的元素直接在原始存储上复制构造，省去目的区的重复清零；
其余现有可分配类型仍使用安全初始化后赋值，不缩窄原有类型支持。

    auto created = autoqc::Buffer<double>::Create(allocator, 128);
    if (!created) return 1;
    auto values = std::move(created).Value();
    auto copied = values.Clone(other_allocator);
    if (!copied) return 2;

构造状态后调用 GetAllocator() 暴露同一接口。自定义后端只需提供 VTable，无须继承：
alloc(context, bytes, alignment)、resize/remap(context, pointer, old_bytes, alignment, new_bytes)、
free(context, pointer, bytes, alignment)。回调均 noexcept；收到的大小非零且 alignment 已校验。
alloc 返回 nullptr 表示失败；resize 不移动；remap 成功可移动并保留公共前缀，失败必须保留原分配。
后端须遵守 C++ 对象生命周期规则；本实现只对上述数值/POD 类型提供 typed 操作。

## Resize、Remap 与 Realloc

ResizeBytes / RemapBytes 接受 span 引用，成功才更新它；失败返回 false，不改旧分配。
ResizeBytes 只尝试原地调整，初始为空时允许分配。RemapBytes 允许后端移动，但不自行复制。
目标大小为零会释放并清空 span。System 后端不支持非平凡 resize/remap。

Linux 下，`SystemAllocator()` 对至少 64 MiB 的分配，在完全属于该块的
2 MiB 对齐区间内提示内核优先使用透明大页。该提示不增加申请容量，
不改变系统设置。内核可以忽略提示，分配、释放与预算语义保持一致。

ReallocBytes / Realloc<T> 返回新 span；先尝试后端 remap，再按需 allocate/copy/free。
失败返回错误，旧 span 和内容保持有效；成功后只能继续使用返回的新 span。
typed Realloc 保留公共前缀并初始化新元素。回退路径在释放旧块前申请新块，需要同时容纳两块的预算。
原地 resize/remap 更新逻辑字节数，不计为一次新 alloc；回退路径的新分配计入统计。

Free/resize/remap/realloc 必须使用原始 allocator、最近一次成功后的完整大小，以及原始请求的 alignment。
Typed 接口至少提升到 alignof(T)；显式更高对齐需在释放时一致传入，Buffer 自动保存该信息。
错用后端、错误大小/对齐、重复释放、失败后读取 Value 都是契约违反；没有隐藏指针注册表。

## Scratch 与 Arena 生命周期

热内核使用预分配 backing 加 FixedBufferAllocator。每个并发任务/线程使用独立的 fixed allocator：

    auto backing = autoqc::Buffer<std::byte>::Create(allocator, 8192);
    if (!backing) return 1;
    autoqc::FixedBufferAllocator scratch(backing.Value().Span());
    {
      auto work = autoqc::Buffer<double>::Create(scratch.GetAllocator(), 256);
      if (!work) return 2;
      // 使用 work.Value().Span()
    }
    scratch.Reset();

Reset 是显式的批量失效边界：所有对象、裸 view、任务、MPI 请求和 I/O 都必须先结束。
它不运行元素析构，也不自动追踪裸借用；不能让仍存活的 Buffer 或 PMR 容器跨越 Reset。
已经没有使用者的 raw 分配可以直接批量 reset，不要求逐个 Free。

ArenaAllocator::Reset() 默认保留全部 backing；Reset(ArenaReset::kFreeAll) 释放全部块，析构也释放全部块。
Arena 可增长，不能把它当成保证无上游申请的固定 workspace。FixedBufferAllocator 耗尽只返回失败。
Fixed 的尾部 free/resize 可以回收 payload；非尾部释放、缩小和对齐间隙可能保留占用，完整回收以 Reset 为界。

`Mark()` 返回 `MemoryResult<FixedBufferAllocator::Checkpoint>`；`Rewind(mark)`
恢复精确偏移，包括 mark 之后的对齐空隙。只有最新的有效 mark 可回滚，成功后该 token
失效；跨 allocator、非 LIFO、重复使用和 Reset 之前的 token 返回 false，不修改偏移。
单调 token 不会绕回；耗尽返回 kSizeOverflow。mark 活跃时不得释放或调整 mark 之前的
分配。回滚前须销毁后建对象、结束所有借用和消费者；这些生命周期要求不能自动检查。
不要让仍存活的 Buffer 或 PMR 容器跨越 Rewind。

    auto mark = scratch.Mark();
    if (!mark) return 1;
    {
      auto work = autoqc::Buffer<double>::CreateForOverwrite(
          scratch.GetAllocator(), 128);
      if (!work) return 2;
      // 必须先写 work，再读；此作用域结束时销毁 owner。
    }
    if (!scratch.Rewind(mark.Value())) return 3;

MemoryStats 记录当前/峰值逻辑字节、成功 alloc 次数和存活分配数；失败不改变统计。
Arena 的 Capacity 包含块元数据及 padding，Used 是子分配的高水位占用之和，包含内部对齐空隙。
`PeakCapacity()` 是 Arena 实际向 child 成功申请并同时保留的块字节高水位，
保留和释放 Reset 均不抹去历史峰值。它不含系统 allocator 内部 rounding 或缓存。
Fixed 的 Capacity 是借用区域大小，Used 包含尚未回收的空间。它们都不能与同一块 backing 的上游账目再次相加。
通常将 BudgetAllocator 放在 Arena 的 child 位置计量 backing；若在 Arena 外再包逻辑计量器，bulk reset 前须先结束其分配计数生命周期。

PMR adapter 本身也必须比容器活得更久；嵌套 PMR 元素的复制必须显式指定目的资源。
PMR 的零字节请求转换为一个物理字节并配对释放。此适配路径按标准要求抛异常；Allocator 本身的失败路径不抛异常。

顺序 phase 的异构工作区见 [memory_plan.md](memory_plan.md)。新增 checkpoint 状态及
TensorMemoryPlan 的每-slot 对齐字段会改变对象布局；所有混用头文件的调用方须统一
重新编译，不能将旧头文件构建的对象与新对象跨 ABI 传递。

## SDK 默认资源

`Allocator::AvailableBytes()` 查询当前可用的受控容量。没有提供该查询的后端返回
`kMaxAllocation`。嵌套的 `BudgetAllocator` 取本层余量与下游余量的较小值。
`mol.AvailableBytes(process_limit)` 还考虑本进程已经存活的其他对象。
查询不预留容量，多个并发任务必须分别取得预算。分配器返回值仍需检查。

`utils/resources.hpp` 为普通 Mole 用户管理进程内显式资源来源。`AcquireDefaultResources()`
返回 intrusive lease；注册表不持有 owner，最后一个 lease 释放 backing。高级调用者仍可
传入自己的 Allocator，不需要使用默认资源。

默认预算为每进程/rank 256 MiB、一个线程，不预分配全部预算。`AUTOQC_MEMORY` / `AUTOQC_THREADS`
及 CLI 参数在第一次成功获取资源时冻结；失败初始化允许修正后重试。多个活对象共享同一
线程安全预算，不能通过再次 Build 绕过限制。预算包含受控 metadata、文本和结果，不等于 RSS。

测试见 `unit_test/utils/allocator_test.cpp` 与 `unit_test/mol/mole_test.cpp`。

`SharedMemoryReservations` 为 allocator 外的不可变存储（如编译产物中的大型配方表）
做预算 admission，不分配或释放这些数据。每个 registry 显式绑定一个线程安全 BudgetAllocator；
索引节点也由这个预算分配。同一非空 identity、同一容量共享一次计费，容量变化须使用
新的 identity。identity 必须稳定并保护相应数据的寿命，registry/budget 必须比 guard 长寿。
零容量不建节点；失败的首次登记及未提交 guard 的最后一次释放撤销容量和 metadata。
`Commit()` 在成功准备后保留登记到资源所有者销毁，后续命中不再分配节点。

`MoleOwner::ReserveProgramBytes(identity, bytes)` 同时登记进程和分子两层预算，返回的
两个 guard 都须在准备成功后 Commit。不同 Mole 可共享进程计费，各自仍执行独立分子限额。
`ReserveProgramBytes<Provider>(owner)` 复用该协议；有静态配方的 provider 须提供
`StaticBytes()` / `StaticIdentity()`，无静态表时返回空 guard，不访问 owner。
`ProgramBytes()` 单列相应 registry 的容量；节点已计入受控 live bytes，不能重复相加。
进程与分子是两层约束，也不能将二者的同一静态容量相加当作进程占用。
已提交表计费不会因临时方法对象销毁而消失；它不表示 OS 解除映射、RSS 回落或实际释放页面。
