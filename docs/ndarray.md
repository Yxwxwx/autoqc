# NDArray 与 einsum：布局、工作区和调度

`utils/ndarray.hpp` 实现纯本地的 `NDArray<T, Rank>` 与数值核。分布式数据使用 `GlobalArray`，本地 tile 仍是 NDArray。
收缩规划、对称压缩及分布式执行分别包含 `utils/einsum.hpp`、`utils/symmetry.hpp`、
`utils/ga.hpp`；内存容量规划位于 `utils/memory_plan.hpp`。这些头文件按职责直接包含，
没有新增 owning Tensor，也不在普通 dense 元素访问中引入对称性分派。
BLAS/LAPACK 通过两个薄封装接入，执行上下文由 `parallel.hpp` 提供；普通本地操作不通信、
不读写文件。没有独立 Tensor 类。

## 本地视图与所有权

`NDArray<T, Rank>` 借用元素存储；固定 rank 的 shape/stride 按值保存，动态 rank 的元数据也借用调用方存储。stride 以元素为单位，可以为负，构造时校验可访问范围。复制视图不复制元素，不延长元素或动态元数据的寿命。

可写到只读视图的转换使用 `AsConst()` 或显式构造
`NDArray<const T, Rank>(view)`；不再允许隐式转换。普通同类型视图复制不受影响。

`Rebind(storage, origin=0)` 返回绑定到另一段调用方存储的新本地视图，原视图不变；重新检查字节容量、
origin 和可访问范围，复用已有 shape/stride 边界。它不搬运元素、不分配内存，保留只读和
共轭语义；动态元数据仍需保持有效且不可修改。

`TransposeView` 置换指标，`Conjugate` 返回带共轭读取语义的只读视图，`Adjoint` 同时转置和共轭。`data()` 始终指向原始存储，不能将其当作已经共轭的数组。输出必须具有可验证的非重叠布局；广播的重复存储不作为普通可写输出。

`CopyInto`、`MatmulInto`、`EinsumPlan::Execute` 使用调用方输出；后两者的工作区分别由 `MatmulWorkspace`、`WorkspaceElements` 查询。Matmul 和 einsum 实现 `output = alpha * result + beta * output`，`beta=0` 不读取旧输出。输入与输出的非受支持重叠会提前拒绝，不能默认任意原地计算都安全。

排列复制沿可合并的 affine 尾段执行，只在起点解码一次外层坐标，之后按进位更新源与目标偏移；不增加 rank 映射表或工作区，保留负 stride、共轭、缩放和并行分段的语义。

`EinsumPlan::ValidateExecution` 提供不写数值输出的同一执行预检，供多项生成方程
在任何写出前验证全部项；返回的后端能力快照供普通 Execute 复用。运行中的后端失败
仍可能留下部分结果，此预检不是事务回滚。

`EinsumPlan<T>` 用显式 `Allocator` 保存规划元数据；执行期间借用输入、输出、工作区，不向上游申请数值临时内存。后端已确认并发安全时，同一个只读 plan 可用于独立输出和工作区的并发调用。`TensorMemoryPlan<T, Slots>` 在编译期或运行期计算对齐偏移，随后用调用方 allocator 一次分配 backing。

`EinsumPlan::ExecuteRepeated` 在首次回调前预检固定的输入、输出和工作区。
`next()` 每次填好同一输入缓冲后返回 true 以执行一轮，返回 false 结束。
每轮使用传入的 alpha/beta。描述符、缓冲区寿命、线程团队和 BLAS 设置
须在调用期间保持有效且一致。
`ExecuteRepeatedInStorageOrder` 将重复结果直接累加到调用方提供的缓冲，
使用计划根节点的存储顺序并返回以元素为单位的 stride。该 span 借用计划，
只支持有实际计算节点的根，仍须提供 `WorkspaceElements()` 指定的空间。
传入非零 beta 时，旧输出按返回的 stride 排布。常规 `ExecuteRepeated`
继续检查构造时绑定的输出布局。

`TensorMemoryPlan::Add` 默认要求 `max(64, alignof(T))`，也可显式指定每个 slot
的 alignment，至少提升至 alignof(T)；Allocate 使用所有 slot 的最大要求。
`Bind` 检查非空 slot 的实际地址满足其声明的对齐，
offset 对齐不能替代基址对齐；容量/slot 不合法为 kBounds，强化对齐不满足为 kWorkspace。
空 slot 不访问元素、无强化对齐要求；普通 NDArray 仍只要求 C++ 元素合法对齐。
singleton 和空轴不参与非重叠判定，极端 stride 不取有符号绝对值；
长度 ≤1 的切片轴使用零 stride，避免无意义的步长乘法溢出。

## 输出绑定与工作区

`EinsumPlan` 构造函数增加最后一个可选 `output_strides` 参数，默认不绑定，保留通用
计划的保守工作区。绑定参数仅描述输出布局；shape 从表达式/输入尺寸推导，Prepare
会复制 stride 元数据，计划不借用传入 span、不拥有输出。数据地址与 origin 可在执行
时重新绑定。所有执行仍检查输入布局、输出形状及 alias。
判断是否需要转存时，长度为 1 的轴只有一个地址，即使切片步长为零也可直写。
调用方仍须提供绑定时的步长，包括这些轴。

    auto strides = output.strides();
    autoqc::EinsumPlan<double> plan(allocator, "ik,kj->ij", inputs,
        0, autoqc::EinsumOptimize::kAuto, {}, strides);
    // 输入和输出均可直接映射 BLAS、无 packing 时：
    // plan.WorkspaceElements() == 0
    plan.Execute(inputs, output, {});

绑定布局参与路径的预算恢复搜索和中间量存活布局：只有能够直接写最终输出的完整
root 节点才不分配临时结果；它所依赖的中间量和每个 worker 的 packing 仍同时计入。
这不是从通用工作区简单减掉最终结果大小。`PackingBytes()` 报告当前调度所需的最大
packing 区（包含 worker 副本），已经包含在 WorkspaceBytes 中，不能再次相加。
若左右输入都需要打包，计划会比较自由指标与缩并指标的长度和步长。
执行时仅在同一批的起始地址也相同时复用一次打包，通过转置或共轭转置区分操作。
工作区仍覆盖重新绑定成两个独立输入的情况。
WorkspaceElements 的单位为 T 元素，WorkspaceBytes/PackingBytes 的单位为字节。

`MakeEinsumPlan` 的最后一个参数也接受输出 stride，用于冻结的编译期路径：

    constexpr auto path = autoqc::MakeEinsumPath<double>("ik,kj->ij",
        std::array<std::size_t, 2>{2, 3}, std::array<std::size_t, 2>{3, 2});
    constexpr auto plan = autoqc::MakeEinsumPlan(path, {}, 0, {}, {},
        std::array<std::ptrdiff_t, 2>{2, 1});
    static_assert(plan.WorkspaceBytes() == 0);

运行期冻结路径的构造函数同样支持绑定；冻结路径不因预算不足重新排序。普通运行期
计划可以在已有有界搜索内选择另一个合法的收缩/操作数顺序。准确指给定路径与执行
策略的实际工作区，不承诺任意 tensor network 的全局最小空间。

执行输出 stride 与声明不一致时抛 kLayout，必须重新 Prepare；不静默申请额外空间。
rank-0 输出使用显式的空 `std::span<const std::ptrdiff_t>{}` 表示已绑定；默认的
`std::nullopt` 表示未绑定。空输出的绑定计划不执行数值节点、需要零临时工作区。
alpha/beta、共轭、单输入、零 K、转置和负 stride 保留既有语义；非直接布局需要真实
中间结果，packing 必须满足预算。beta=0 不读旧输出。输出与输入/使用的 scratch 必须
分离。后端确认允许并发调用时，同一个只读计划可并发用于独立的输出和工作区。
后端能力和线程预算契约见 [blas.md](blas.md)。

## 搬运与线程调度

显式并行矩阵乘使用 `MatmulInto(policy, a, b, c, workspace, alpha, beta)`，其中
`policy` 为 `EinsumExecutionPolicy`；不传策略的原入口保留调用者的 BLAS 线程设置。
`utils/threading.hpp` 中的共同预算契约供矩阵乘、einsum 和执行上下文使用。
Auto 优先使用支持线程局部恢复的 BLAS，否则按工作量选择串行或 OpenMP 行分块；
Batch 选择外层分块，Gemm 仅允许后端内部并行，无法获益时可串行执行。
只有支持安全并发的后端才能外层并行。每块独占输出行，beta 只施加一次；输入打包
和输出解包仍复用原 `MatmulWorkspace` 空间，不增加每 worker 的数值临时区。
负 stride、共轭和列主序输出沿用原显式打包契约。已有 OpenMP team 内不创建嵌套 team。
小矩阵阈值为启发式，性能判断必须包含相邻阶段与总耗时，而不只看裸 GEMM。

`PackRangeInto(source, first, packed)` 与 `UnpackRangeInto(packed, first, output)`
处理逻辑 row-major 区间 `[first, first + packed.size())`，独立于物理布局，不申请
工作区。调用方可用远小于 tensor 的缓冲区多轮搬运，支持 column-major、非连续、
负 stride、广播只读输入和只读共轭。类型必须与 view 的 ValueType 一致。

    for (std::size_t first = 0; first < source.Size(); first += buffer.size()) {
      auto block = std::span(buffer).first(
          std::min(buffer.size(), source.Size() - first));
      autoqc::PackRangeInto(source, first, block);
      autoqc::UnpackRangeInto(block, first, output);
    }

普通 pack 是取值/赋值，不走 CopyInto 的复数乘加。无共轭时保持分量值，包括 Inf、
NaN 和有符号零；共轭按逻辑 view 翻转虚部分量。不同平台的任意 NaN payload 不作
保证。非自逆 permutation 按同一逻辑次序解包，不能把原 permutation 再应用一次
当作逆置换。

MatmulInto 的输入打包、非零 beta 的旧输出打包和结果解包复用这些入口，避免
复数“乘一复制”改变分量。按 affine 连续区段解码索引，也支持区段中间开始或结束的
小 buffer；不为每个元素重复解码。特殊值测试与同一 BLAS 后端直接调用对照，
不承诺不同后端的非有限值算术结果一致。

pack 缓冲区不得与源物理范围重叠；unpack 缓冲区不得与目标物理范围重叠，目标必须
可写且通过非重叠充分条件。这里不提供原地搬运；需要原地逐元素缩放的现有 CopyInto
仍按它自己的 alias 规则工作。空区间可位于 Size()，越界/重叠在任何写入前拒绝。
这些 helper 不调用 MPI/HDF5，也不做 dtype 自动转换。

`EinsumExecutionPolicy` 指定最大线程数和 Auto / Serial / Batch / Gemm 策略。Gemm 调度下，至少 256 KiB 的单个打包操作也使用该步的线程预算，打包结束后才进入 GEMM。Batch worker 内的打包保持串行。已有 OpenMP 团队内调用时沿用当前团队。调度成本和打包阈值是启发式。

末级收缩的输出轴仍按 batch/M/N 分组时，输出绑定计划可按输出次序打包，直接写入匹配的布局。直接进入 BLAS 的操作数保留自由轴组内的次序。有两个求和轴时，计划也会比较两种求和顺序，采用需要打包的元素更少的布局。要求其他轴序的输出通过通用复制写入，工作区按绑定的布局计费。

Einsum 的打包将能按固定步长读取的行轴和求和轴各合并为一段。每个行段只解码
一次外层行坐标，段内沿固定 stride 读取。多行共用且求和段数不超过 32 时，
每个打包 worker 在栈上预解码一次这些段的偏移，更大的面板按段解码。调用方
工作区容量和打包后的矩阵布局保持一致。

显式绑定行主序输出时，实数末级收缩可以按完整的 N/M 轴组交换两个
操作数，直接写出矩阵乘的转置结果。每组轴的顺序、批次顺序及 K 求和
顺序保持不变。输出工作区无需保留这一临时矩阵。

最终布局复制达到 256 KiB 时也可按连续行块并行，使用执行策略的最大线程预算；Serial 策略或已有 OpenMP 团队内调用仍串行。`Schedule()` 描述收缩步骤，最终复制是其后的独立阶段。该复制复用普通 `CopyInto` 的元素循环，支持共轭读取、负 stride 和 alpha/beta，无额外数值临时区。

## 编译期计划

仅知道 AO 尺寸也能准备计划，不需要 AO 数值。`MakeEinsumPath<T>` 在常量求值中解析
表达式并选择收缩次序；`MakeEinsumPlan` 进一步冻结布局、packing、工作区复用和线程策略。
数值计算仍在运行期执行。普通 `EinsumPlan` 使用显式 allocator，可规划一次后重复执行。

```cpp
constexpr auto path = autoqc::MakeEinsumPath<double>(
    "ik,kj->ij", std::array<std::size_t, 2>{2, 3},
    std::array<std::size_t, 2>{3, 2});
constexpr auto plan = autoqc::MakeEinsumPlan(
    path, {}, 0, {}, {}, std::array<std::ptrdiff_t, 2>{2, 1});
static_assert(plan.WorkspaceBytes() == 0);
```

最多 12 个输入，路径搜索成本随输入数指数增长。静态计划冻结次序，预算不足时拒绝；
运行期计划可在有界搜索中恢复可行路径。普通 ellipsis、对角、广播、单目归约和空标签标量
可用；不支持标量省略号 `...->...`。stride、共轭、alias 和后端整型范围仍须检查。

生成器可通过 `EinsumPlan(allocator, labels, output_labels, order, inputs,
limit, execution, output_strides)` 导入紧凑的冻结路径，避免为每一项生成不同的 C++
路径类型。`order` 中的二元组使用输入集合的位掩码；n 个输入必须提供 n−1 步，
单输入为零步，位掩码宽度不得超过 `size_t`。准备期复制标签并建立既有节点，
调用方的 recipe 随后可释放；数值数据仍是借用视图。缺步、非法合并或预算不足直接
拒绝，不重新搜索路径。执行、导数、输出绑定和线程策略继续使用同一 einsum 内核。

## SIMD 与数值语义

连续搬运使用共享 xsimd 层，尾部通过安全 staging 处理。复数复制逐批检测特殊值，必要时
该批回退标量，再继续 SIMD。连续实数及 `std::complex<float/double>` 的 Norm 复用
两遍缩放归约，避免直接平方和溢出；复数按标准保证的 real/imag 交错存储读取，共轭
不改变范数。复数结果非有限时回到原标量算法，保留 `hypot(inf,nan)` 等语义；
非连续及小规模输入沿用原路径。有限值的归约分组可能不同，不承诺逐位一致；没有
新增数值工作区或分配。见 [SIMD](simd.md) 与 [BLAS/LAPACK](blas.md)。

## 显式分布式数组

`utils/ga.hpp` 保留原有 tile、分块 GEMM、同步 phase 和 RMA 执行器，分布式状态不再进入 NDArray。
`RuntimeOptions::topology` 显式允许多 rank/node，并均分指定的节点线程和内存上限；默认仍为每节点一个 rank。
绑定由启动器设置，详见 [parallel.md](parallel.md)。

| 对象 | 所有权与调用范围 |
| --- | --- |
| `GlobalArraySpec<R>` | 本地形状、边界、placement、Complete/PartialSum；准备期复制边界 |
| `GlobalArray<T,R>` | collective 构造，move-only；稳定描述符与 PMR 元数据通过显式 allocator 分配，payload 可拥有或借用 |
| `GlobalArrayView<T,R>` | 可复制的借用句柄；查询、复制与 Conjugate 不分配、不通信 |
| `TileLease<T,R>` | 本地借用计数，`View()` 返回 NDArray；不自动 pin ModuleResources slot |
| `GlobalArrayGemmPlan / GlobalArrayPhasePlan` | collective 准备/执行；保留描述符 borrow，工作区一次准备 |
| `MapTiles / Fill / Copy / Axpy / Sum / Norm / FinalizeSumInto` | collective，同一 context 内按相同顺序调用 |

移动 GlobalArray 不移动其描述符，因此已有 view、lease 和 plan 保持绑定。context 和 allocator 后端必须覆盖 owner 寿命。
析构不通信；尚有 lease/plan 或开放的 RMA 窗口时析构 fail-fast。普通 raw view 的存活由调用者保证。
外部 ModuleResources payload 必须在同一有效 phase 内使用；它不是自动延长寿命的 slot lease。

`GlobalArray<T,R>::Query(spec, ranks, process)` 可在编译期计算指定 rank 的本地容量。
准备期的 `Query(context, spec)` 使用同一算法，两者都不分配或通信。
`bytes` 是本 rank payload，`metadata_bytes` 包含稳定描述符和边界/offset 容量，
`TotalBytes()` 是两者之和。构造的 byte limit 包含两者并受 context 的 rank 内存上限限制；借用 payload 仍计入活跃容量，
但不会再次分配。实际 PMR 分配受 BudgetAllocator 限制。方法的总预算还须合并所有同时存活对象、worker scratch 和通信 panels；
不能把单个 GA 的检查理解为整个方法已自动完成总量 admission。MPI/BLAS 内部内存另计。

Complete Replicated 的 `LocalTile()` 默认只读，`WriteLocalTile()` 拒绝；block/cyclic 及 PartialSum 可显式写本地 tile。
`MapTiles` 对可写 Complete Replicated 只调用 rank0 的回调，然后同步广播到其他 rank；只读 Map 在各 rank 访问本地副本。
Fill/Copy/Axpy 校验相同操作和标量后共同更新，Sum/Norm 对完整副本仅计一次。

PartialSum 首期只允许 replicated 形状，每 rank 保存自己的贡献。它不能直接用于 Sum/Norm、GEMM、RMA 或整数组 I/O/checkpoint。
`FinalizeSumInto(context, partial, complete, scratch)` 显式归约到另一个 Complete 输出，支持 block/cyclic/replicated 输出、
共轭输入与有界 scratch，要求 shape 和 tile 边界相同；不隐藏全量临时数组，输入保持不变，Execute 不申请内存。
Copy/Axpy 不隐式改变贡献状态。可预检错误保留输出；执行期错误可能留下部分结果，输出须视为无效。

## 显式远程访问

GlobalArrayView 的 shape/Size/Bytes 是全局逻辑尺寸；没有全局 data/strides/Storage/At，也没有隐式 gather。

远程整 tile 访问在准备期识别等尺寸分块。Block 与 Cyclic 布局使用 owner 内的编号
直接计算位移。带不等尺寸边界的分块仍按目标 rank 的前序 tile 尺寸求和。
`LocalTile()` 返回只读租约；`WriteLocalTile()` 显式返回可写的本地 NDArray。

    auto array = storage.Handle();
    array.OpenRemoteAccess();                 // Collective: 创建并锁定 MPI window
    if (context.Rank() == 0) {
      array.GetInto(origin, local_view, workspace); // 只有调用 rank 参与
      array.PutFrom(origin, local_view, workspace); // 返回前远端写入完成
    }
    array.Sync();                             // Collective: 切换远程/本地访问阶段
    array.CloseRemoteAccess();                // Collective: 释放 MPI window

远程传输使用已有 allocator payload 创建 MPI window；MPI 自身的窗口/网络资源属于
第三方内存，不能计作受控 allocator 分配。没有 GA 依赖或源码迁移；访问与分布策略
参考 [Global Arrays 官方编程模型](https://hpc.pnl.gov/globalarrays/papers/GA-UserManual-Main.pdf)。

GetInto/PutFrom 按 tile 交集和连续末轴片段流式传输，workspace 由调用方显式提供，
传输上限同时受 workspace、transfer_bytes 和 MPI int count 限制；不物化全局数组。
支持负 stride 本地缓冲区和共轭读取，空块可用空 workspace。Get 从 replicated 的
canonical rank0 读取，Put 显式更新所有副本。输入/输出和 workspace 不得与目标数组
本 rank payload 重叠；可预检错误在开始传输前拒绝。

`StageTileFrom` 写入完整 tile，返回时调用方可复用源缓冲。该写入阶段
每个 tile 由唯一 rank 写入。所有参与 rank 调用 `Sync` 后才可读取结果。

二维 GA 的 `GetRowElementsInto` 在同一远程访问阶段读取一行中严格递增的列地址，
按请求次序写入等长输出 span。批读只传输所选元素，连续片段直接读取，
离散片段通过有界的 MPI 索引类型读取，受 `transfer_bytes` 限制。
支持从共轭 GA 视图读取。输出不能与索引或 GA 存储重叠，调用返回时本 rank 的读取已完成。

Open/Close/Sync 仅允许 MPI 初始化线程、OpenMP 区域外；普通 Get/Put 同样遵守
FUNNELED。不自动开启远程窗口，不在析构中偷偷通信；所有窗口必须在 storage 析构前
CloseRemoteAccess。远程写与本地访问必须由 Sync 分隔，重叠的多 rank 写由调用方
避免；没有自动冲突恢复。当前远程 patch 遍历紧凑 tile 布局确定各 owner 偏移，
不维护全局逐 tile 元数据表，不承诺任意极细切块的最优查找复杂度。

## 布局与生成

    GlobalArray<double, 2> a(context, allocator, {{7, 5}, {3, 2}});
    auto tensor = a.Handle();
    MapTiles(context, tensor,
        [](const auto& origin, const auto& tile, WorkerContext& worker) {
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
              tile.At({i, j}) = (origin[0] + i) * 0.1 + origin[1] + j;
            }
          }
        });

callback 只处理本地已就绪 tile 和独立 worker scratch，不写 rank 分支、MPI/OMP
指令，也不能调用 collective。普通 tile 为 row-major；全局索引次序与物理 tile
所有权分开。Conjugate 返回只读句柄，不通过改变虚部数值来伪造转置。

默认 cyclic owner 为 `linear_tile % ranks`；block 使用连续且平衡的区间，非均匀
tile 边界由 `GlobalArraySpec::boundaries` 显式给出。准备期复制边界，因此不借用临时
spec 的元数据。每轴边界从 0 开始、严格递增并到达 shape；零长度轴只有边界 0。
普通张量只分配本地 tiles，空 rank 没有数值 payload；只保存本地 offset 表和
各轴边界，没有展开每 rank 的全局任务表。

Replicated 必须显式指定，每 rank 的完整 backing 都计费；Sum/Norm 按 canonical
rank 0 只计一次。共享 dataset 与 snapshot 的持久布局属于后续存储层，不依赖这些
临时 tensor identity。Shape、边界、Owner 和 tile 坐标查询始终 Local。

Copy/Axpy 要求 shape、边界、distribution 和 contribution state 相同；第一版没有隐式 redistribution。
Copy 为纯赋值，保留 Inf/NaN/有符号零分量，不通过复数乘一复制。Axpy 明确进行
算术。允许逐元素同映射自操作；不承诺任意其他 alias。Norm 先协调 NaN/Inf，再
用全局最大幅值缩放，避免不必要的平方溢出；不承诺跨 rank 数逐位一致。

## 有界 GEMM 与四维复数缩并

    GlobalArrayGemmPlan<double, 2> gemm(context, allocator,
        a.Handle(), b.Handle(), c.Handle(), {64, 64, 64}, workspace_limit);
    // 这里只使用 shape/边界/预算；输入数值尚可未知。
    gemm.Execute(1.0, 0.0);

rank 2 表达 `ik,kj->ij`；rank 4 共用实现，表达 `abij,ijcd->abcd`。
合并的是每个本地 tile 的索引，要求自由轴和归约轴的对应边界精确一致，不以总尺寸
相同代替科学索引对应。输入支持只读共轭，输出不能与输入是同一 tensor。
GEMM 输出支持 block/cyclic；replicated 输出在准备阶段明确拒绝。

准备期按最大实际 tile 范围限制 m/n/k micro-panel。单对 panels 的工作区为
`sizeof(T) * (m_block*k_block + k_block*n_block)`，不包括已有输入/输出；
零 K 的工作区为 0。预算、layout、BLAS 整数限制和跨 rank 参数不一致都在输出
修改前预检。执行时不增容，不回退到 SystemAllocator。

构造函数末尾可选 `GlobalArrayGemmSchedule`：kStreaming 保留逐个输出 owner 的参考路径，
需要一对 panels；kConcurrentOwners 把每个 rank 的第 r 个输出 tile 组成共同批次。
所有 rank 按同一 owner/fragment 顺序完成传输后，在一次 Execute 中分别计算自己的
输出。每 rank 留存自身的一对 panels，其他 owner 的传输复用一对 staging；多 rank
工作区为两对，不随进程数增长。kAuto 在多 rank 且所有参与者的局部预算都容纳两对
时选并发，否则共同选择 Streaming；不会让各 rank 独立决定不同通信次序。

广播 count 的 byte 上限独立于 panel 上限；不能把 count 分块说成全 tensor packing
已有界。`kStreaming` 和 `kConcurrentOwners` 按输出组广播输入 panels。

`kOwnerRows` 用于 rank 2。A 和输出分布相同，且每个 tile 持有完整的行；B 按 K 行
独立分块。每个 B 面板广播一次，由本地各输出行复用。单 rank 已连续的 B 可直接传给 GEMM。
该布局支持 `OwnerRowsVjpInto` 按实内积累加到 A、B 的伴随张量。A 的伴随在其 owner
直接更新，B 的伴随面板归约到其 owner。调用者另提供一个 `k_block * n_block` 的工作区。
复数 A 的显式共轭视图不适用于该布局，VJP 的 B 必须有唯一 owner。
`OwnerRowsInto` 接收两个独立的紧凑本地向量，分别沿用准备期 A 和输出的本地 tile
顺序。此入口复用 B 面板与 GEMM 调度，可在方形右乘的情况下加入实对角项。
`OwnerRowsInto<true>` 交换本地输入和输出布局，并右乘 `Bᴴ`。

`GlobalArrayLeftMultiplyPlan` 将行分布的方阵左乘到紧凑本地向量。方阵和向量的
行边界、owner 必须一致，tile 保存完整列。前向逐面板广播向量，`Execute<true>`
将同一面板的伴随按行归约至唯一 owner。`CoefficientVjpInto` 在系数的 owner
累加复数实内积下的伴随。多 rank 每个计划只需一个有界面板，单 rank 直接使用 GEMM。

输出直接写入 owner tile，Outer 模式按 worker 划分不重叠连续行块，Inner 模式外层
独占并使用同一 BLAS 线程预算。beta=0 不读取旧输出，alpha=0/零 K 不读取输入。

Stats 的 compute_rounds 是 GEMM 派发轮次，local_panels/local_gemm_calls 记录本 rank
有效工作，max_active_owners 是同轮有非空任务的 owner 峰值；不等同于硬件瞬时利用率。
公开 Execute 返回时通信和计算已完成；没有后台请求借用用户数据。
可预检失败保留输出；worker/执行失败可能产生部分结果，调用方必须视该 phase
输出无效。任意网络故障不提供通用恢复保证。

分布式 payload 由显式 allocator 或调用方外部 backing 提供；handle 只借用。
动态 rank 分布式描述符和任意多输入分布式 einsum 尚未实现。NDArray 不再含分布式指针或入口判断。

`ReadTileInto` 把一个完整 tile 读到调用方的连续缓冲。远程读要求已发布的访问 epoch。
MPI 构建可用 `TryReadRemoteTile` 和 `GlobalArrayReadBatch` 批量读取能一次传输的远程
原始 tile。返回 `false` 时目标缓冲保持原样。调用方在 `Wait()` 完成前保持读取 epoch
和互不重叠的目标缓冲有效，并只在 MPI 初始化线程操作批次。批次离开作用域时等待
尚未完成的请求。
`GlobalArrayReadPattern<T>` 在准备期把同一 tile 内有序、互不重叠的子段
编成 MPI indexed datatype。`TryReadRemoteTilePattern` 把这些子段按序读入连续缓冲，
受执行上下文的单次传输大小限制。模式、源窗口和接收缓冲至少保留到批次结束；
MPI datatype 的内部容量属于第三方内存。
下一阶段仅供远端读取时，可以用 `PublishLocalWrites` 集合发布本地写入。
调用方须在修改缓冲前完成上一轮远程读取。涉及远程写入的阶段使用 `Sync`。

`GlobalArrayRemoteGroup` 可为多个借用同一显式 arena 的 GA 发布一个 MPI 窗口。
每个数组保留独立的 tile 序列和 owner。各 rank 使用相同的数组起始偏移，
调用方为不同 rank 的局部长度预留间距，并保持 arena 与数组描述符有效。
组统一执行 `Open`、`Sync` 和 `Close`，使用者在 `Close` 前完成所有远程访问。

`AddTileFrom` 向单一 owner 的 tile 累加连续面板。在多 rank 时使用同一窗口的 MPI 归约
操作，包括目标 tile 位于当前 rank 的情况。开始前发布初始值，正常直接写入与累加 epoch
分开，读取结果前执行 `Sync`。`ReadTileInto` 和 `AddTileFrom` 都是本地发起、同步完成的
调用，传输层不会收集完整数组。
本地测试位于 `unit_test/utils/ndarray_test.cpp`，GA 测试位于 `unit_test/utils/ga_test.cpp`；
同节点 1/2/3/4 rank 正确性测试不能替代跨节点性能验收。

## 显式对称性与有界二元收缩

`SymmetryView<T>` 是已有 NDArray payload 上的值类型描述符，不拥有数值或
资源，不改变普通 NDArray / dense EinsumPlan 的元素访问。它自己保存至多四轴
元数据；复制描述符不复制数据。`Payload()` 借用描述符自身的 shape/stride，
因此不能从临时描述符取得。原始 buffer、GTO 结果 owner 或本地 TileLease 必须
覆盖全部使用期；描述符不能检测任意悬空 raw pointer。

`IndexSpace{identity, version, extent, first, step}` 明确标识科学空间和有序切片。
调用方负责让 identity 区分 AO/MO、occupied/virtual、alpha/beta、基组及
系数组、轨道排列；version 标识这些定义的版本。相同长度不授权交换，地址也
不是空间身份。这里没有按数值指针建立缓存；更新 t2 数值不需要重新准备相同
布局的计划，更改空间版本或 strides 则必须重新准备。

| 声明 / 布局 | 逻辑关系和物理容量 |
| --- | --- |
| `kSymmetricPair` / `kPairs` | `i>=j`，`i*(i+1)/2+j`；含对角，`n*(n+1)/2` |
| `kAntisymmetricPair` / `kPairs` | `i>j`，`i*(i-1)/2+j`；重复指标为零，交换变号 |
| `kSymmetricPairs` / `kPairs` | 两个独立正对称 pair 的矩阵；格式不证明 pair exchange |
| `kAntisymmetricPairs` / `kPairs` | UCC aa/bb 两个独立反对称 pair，原始振幅矩阵 |
| `kCoulomb` / `kPairTriangle` | 实 `g[pqrs]=(pq\|rs)` 的 s8；完整同一轨道空间，pair 矩阵下三角 |
| `kJointExchange` / `kCompositeTriangle` | RCC `t[ijab]=t[jiba]`，对 `(i*nv+a,j*nv+b)` 压缩，不能当作 aa/bb |
| `kNone` / `kDense` | 任意 affine dense，包括 ab、不等域和复数共轭视图 |

实 Coulomb 的 s1 使用 `kDense`，s4 使用 `kPairs`；二者可以显式声明
`kCoulomb`，但单凭 s4 格式不能推导此声明。payload 始终存原始代表值，没有
隐含 2 或 sqrt(2) 权重。pair 反解是整数二分，没有浮点 sqrt 或 128 轨道上限。
构造检查域、shape、stride、容量、三角数和字节溢出。

`Trusted(payload, domains, symmetry, layout)` 是调用方的数学承诺，适用于已知
构造来源（例如同一个 Mole 的实球谐 GtoPlan 输出）。`Validate(abs,rel)` 是
独立、一次性的全逻辑域数值验证，不计入稳态 Execute。`Read(indices)` 只读
逻辑值；`Canonical(indices)` 只接受唯一规范位置。对于存储中仍有等价副本的
对称 dense 或 Coulomb s4，它拒绝单位置写入，避免破坏声明。

`ConvertSymmetryInto(source,destination)` 显式展开/转换，目的对称关系必须已由
源声明证明。`kProject` 显式执行归一化群投影；`kPermutationSum` 执行未归一化
置换和。例如两个反对称 pair 分别是
`(Xijab-Xjiab-Xijba+Xjiba)/4` 与不除 4 的表达式。转换覆盖目的全部物理元素，
空间由调用方准备，输入输出不得 alias；它不是 Execute 的隐藏全量 fallback。

### 显式转换的线性导数

`ConvertSymmetryJvpInto(input, output, direction, tangent, mode)` 与
`ConvertSymmetryVjpInto(input, output, seed, adjoint, mode)` 使用与原转换相同的
布局、空间和模式。它们支持浮点及 `complex<float/double>`，无需 Enzyme 链接。
`direction` / `adjoint` 对应 input 的整个原始 `Storage()`，包括 padding、
负 stride 和广播的重复地址；`tangent` / `seed` 对应 output 的逻辑 row-major
**物理 payload**，不是完整展开张量，也不是输出的原始 backing。JVP 覆盖，
VJP 在实内积 `Re sum(conj(x)*y)` 下累加并保留 seed；输入共轭视图的反向
正确返回到原始未共轭 storage。调用不分配 scratch、metadata 或数值内存。

规范取样、归一化投影和展开的伴随不同。两个反对称 pair 的展开将一个原始
坐标写入四个带符号的逻辑位置，其 VJP 求这四项的带符号和；规范取样的
VJP 只注入一个规范位置；`kProject` 的 VJP 分别注入带符号的 1/4。
RCC 联合交换的非对角展开有两个位置，对角只有一个。方程中的 1/4 等系数
仍由方程定义，不能把展开的 multiplicity 再当成能量系数。

受信任 dense 声明只是构造者对 primal 数值的承诺；导数跟随所选转换的实际
取样/投影映射，不会默默将任意 raw direction 投影到对称子空间。准备完整残差
之后才可声明其对称性并规范取样，或者对任意输入显式选择归一化投影。
写出前检查域、容量、模式、可写布局和 alias；两个导数输出均须与原输入、
原输出、描述符和各自的只读导数输入分离。可复用只读描述符，并发调用必须
提供独立的输出/adjoint；这里不提供通用含共轭的半线性对称群。

### 计划、数学系数与调用

`SymmetryEinsumPlan<T,A=T,B=T>` 支持两个输入、每个至多四轴的显式字母表达式。
准备期检查所有同名指标域，并尝试输入已声明置换与合法 dummy 指标重命名，
证明整个 summand 的输出关系。不能证明就拒绝压缩输出；对称矩阵的乘积、单个
未完成的 CC 项都不能直接丢弃非规范输出。可先计算完整 dense 项，再显式
置换求和/投影。该有限证明器不实现通用置换群或完整 CC 求解器。

`ReductionPanels()` 和 `ExecutePartial(a,b,c,{begin,end,step},workspace,alpha,beta)`
允许调用方对准备好的 K 面板域作互不重叠的分工。每次调用覆盖全部输出 payload，
只累加选中的面板；beta 对每个结果施加一次，空范围只缩放输出。范围与绑定错误
在写出前拒绝，workspace 仍使用原计划容量，执行不申请新内存、不通信。
这种结果是规范 payload 的部分贡献；只有完整、无交的覆盖求和后才代表完整
逻辑张量，调用方不能把尚未归约的压缩结果当作已证明对称的完整张量消费。
普通 `Execute` 保留完整 GEMM 路径。

- 对称 A 与任意 B 的 `ij,ij->` 折叠为 `Aij*(Bij+Bji)`，对角只取一次。
- J 的 `pqrs,rsh->pqh` 用 `Drrh` 和 `Drsh+Dsrh`；K 的
  `prqs,rsh->pqh` 拆开积分 pair，保留全求和，不复用 J 的重数规则。
- aa/bb ladder 中两个操作数都对 c/d 反对称时，全域和等于严格三角和的两倍。
  调用方显式传方程前因子 `alpha=.5`，计划只消去一次重数，最终 pair GEMM
  系数为 1。hole ladder 同理；RCC 联合交换不授权这种 1/2 消去。
- 实 s8 与复数 MO 系数可以通过 `SymmetryEinsumPlan<complex<double>,double,
  complex<double>>` 生成 dense 中间量，再继续四组系数的有界变换。四个输出域
  分别标识系数组/切片；不能从源 s8 推出目标 s8。复数 Coulomb 八重对称声明
  明确拒绝；复数振幅的纯置换/符号 pair 与联合交换可以压缩，它们不隐含
  Hermitian 共轭。普通 complex dense transpose/conjugate/adjoint 语义保留。

```cpp
// t: [choose(no,2), choose(nv,2)], w: [choose(nv,2), choose(nv,2)]
// y: caller-owned output with the same physical shape as t.
const IndexSpace occ{occupied_id, orbital_version, no};
const IndexSpace virt{virtual_id, orbital_version, nv};
const auto tv = SymmetryView<const double>::Trusted(
    t.AsConst(), std::array{occ, occ, virt, virt},
    ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
const auto wv = SymmetryView<const double>::Trusted(
    w.AsConst(), std::array{virt, virt, virt, virt},
    ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
const auto result = SymmetryView<double>::Trusted(
    y, std::array{occ, occ, virt, virt},
    ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
const SymmetryEinsumPlan<double> plan(
    "ijcd,abcd->ijab", tv, wv, result, {threads, EinsumThreading::kAuto}, budget);
auto scratch = Buffer<double>::Create(allocator, plan.WorkspaceElements()).Value();
plan.Execute(tv, wv, result, scratch.Span(), .5, 0.);
```

兼容的连续 pair 矩阵直接调用现有 BLAS，可能只需零 AutoQC workspace。
其他情况准备有限 M/N/K 面板，K 分段累加；有规则的 s8 面板按三角区段读值，
拆开的 s8 和反对称 pair 在面板入口选择固定地址/符号路径；s8 直接计算两级
三角地址，保留 packed payload 的 stride。面板尺寸依预算缩小，
绝不隐式 restore 整张 s8。普通小 dense 问题仍可选择原有 EinsumPlan；显式
转换的成本、持久容量和重用次数应由调用方单独比较。

### 资源、线程和失败行为

计划是固定容量值元数据，没有动态 map 或 O(n^4) 索引表，也支持可满足常量
求值条件的 constexpr 准备。`PayloadBytes()` 计入三个 payload 的逻辑容量；
若两个输入共用 buffer，它是按操作数统计的上界。`MetadataBytes()` 是计划
值大小。`WorkspaceBytes()` 包含所有 worker 的 A/B/C 面板和 64 字节对齐；
`PackingBytes()` 已包含在其中。`PackingTraffic()/MergeTraffic()/MappingOperations()`
是包括重复面板的策略成本估计，不是计时器；实际吞吐仍须测量。调用方还须
计入原始 buffer capacity、同时存活的中间量、owner/lease 和外部资源。

Execute 不增长元数据、不申请 AutoQC 数值内存、不借用 SystemAllocator。
`TensorMemoryPlan` 计算面板与绑定对齐，调用方可把总 workspace 槽纳入现有
ModuleMemoryPlan。没有另建资源池；需要自动资源的方法入口沿用
DefaultResources/DefaultResourceLease。BLAS/OpenMP 运行库内部内存、固定栈控制
变量及异常/诊断分配另计，workspace=0 不等于整个进程零 malloc。

每个 canonical 输出 tile 只有一个 owner；可写连续输出直接累加，其他输出先
在私有 tile 累加再写回，不用逐元素 atomic scatter。beta 只应用一次，beta=0
不读旧输出，alpha=0/零 K 不读输入值。操作是同步的；同一只读计划可并发执行，
但各调用必须使用独立输出和 workspace。

线程来自 EinsumExecutionPolicy 和已在宿主串行取得的 BlasCapabilities 快照。
只有后端允许 concurrent_calls 才可外层并发 BLAS。MKL 局部线程设置通过
BlasThreadScope 恢复，不在 worker 改进程级设置；已有 OpenMP team 内不再开新
team。预算、BLAS integer 范围、域/版本/stride、数据和描述符 alias 等可预检
错误在写出前拒绝。运行中的后端故障可能使输出部分更新，应把输出视为无效，
不承诺事务回滚。

不支持重复字母、ellipsis、未共享的单操作数 reduction、超出四轴/有限声明的
置换，以及分布式 compressed 描述符；显式本地 tile 输入可以使用。未改变
MPI FUNNELED、存储或已有 AD 路径；新收缩器不宣称可由 Enzyme 自动微分。

算法独立实现，借鉴
[hast-ucc ctr.cpp](https://github.com/Yxwxwx/hast-ucc/blob/dca686af2c8e9056911cf331a46029b1db68e961/src/ctr.cpp)
的组合代表、准备期规范化、局部面板和输出归并思想。hast-ucc 是 unrestricted
CC，不能把其反对称组合等同于 Coulomb s8；其 GPL 源码仅在临时目录单独构建
为对照，没有复制进 AutoQC。原始布局与振幅关系同时核对
[PySCF restore](https://github.com/pyscf/pyscf/blob/58c2c330147065bab71af52aaae905312587fd57/pyscf/ao2mo/addons.py)、
[ccsd.py](https://github.com/pyscf/pyscf/blob/58c2c330147065bab71af52aaae905312587fd57/pyscf/cc/ccsd.py) 和
[uccsd.py](https://github.com/pyscf/pyscf/blob/58c2c330147065bab71af52aaae905312587fd57/pyscf/cc/uccsd.py)。
本轮审计、冻结矩阵、构建身份、原始数据和复现命令在
`tmp/symmetry-ndarray/`；mu01 单线程结果不代表 4/16 核或历史 6542Y 数字。

2026-10-22 的 mu01 / 6526Y 单线程七组中位数：包含重新规划的同自旋
ladder 比固定版本 hast-ucc 快 7.07–25.61 倍，拆 pair 交叉项快 2.53–3.20 倍。
对照双方使用相同宿主 ISA，均不启用 fast-math，因此不是对上游默认
fast-math 构建的结论。48 AO、32 RHS 的 J 稳态耗时为 s8 1.949 ms、
s4 1.046 ms，现有 dense 为 4.021 ms；s8→s4 首次显式转换另需约 2.439 ms，
保留的 s4 为 11,063,808 字节。原有 dense 回归中位数变化为 −0.13%～+1.33%。

通用 fallback 仍有明显性能限制：拆 pair 的交叉项约比已展开 dense 慢两倍；
本轮负 stride 配合非连续输出、K 和单轴 AO→MO 的有界路径慢约 18–47 倍。
这些路径保证正确性和预算，不保证加速。详细误差、容量、分项和全部不利结果
见 `tmp/symmetry-ndarray/report.md`，不以理论压缩比替代实测收益。

### 从 SCF 复用的准备期与面板操作

`MatmulInto` 支持同精度的实矩阵乘复数矩阵（float/complex<float>、
double/complex<double>）。实左矩阵可转置；复数右矩阵与输出必须是无共轭的
行主布局，允许行间 padding；alpha/beta 必须为实数。通过一次实 GEMM 同时计算
实虚列，工作区为零；不支持的布局/系数在写出前拒绝，不隐式转换整张矩阵。
现有同类型矩阵乘及其打包语义不变，显式线程策略使用实 GEMM 后端能力。

`einsum.hpp` 的 `ContractPairPanelInto<step>` 与 `PermutePairPanelInto` 是
准备完成后的四指标面板执行核：调用方保证合法轴分组、不重叠的足量 storage，
并提供 packing/result 工作区；load/store 回调负责相位、重数与输出累加。
`step` 是 packed/result 的元素间距；重排 family=0 对应 (0,3,1,2)，
family=1 对应 (0,2,1,3)。这些核不推断积分、spinor 或 CC 的对称性。

`CopyInto` 分别识别源与目标的连续性：其中一端是排列视图时，连续的一端仍直接使用
线性偏移，避免重复逐行解码。负 stride、广播源、共轭、alpha/beta 和同视图原地
缩放保持原契约；零 beta 不读旧输出，非安全重叠仍拒绝。该局部核不申请工作区。
