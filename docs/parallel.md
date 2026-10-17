# MPI/OpenMP 执行层（项目 B）

本页记录 Runtime 与 executor；统一 NDArray/PhasePlan 已实现，见 [tensor.md](tensor.md)。
类型化 HDF5/共享存储已实现，见 [storage.md](storage.md)；单文件 checkpoint 已实现，见
[checkpoint.md](checkpoint.md)。完整目标与验收项为
`plan/base_tools/03_parallel_hdf5_project.md` 和执行附件。
最终 B-01..B-18 核对、环境矩阵、严格检查和原始记录见
[交付报告](parallel_hdf5_report.md)；真实 MPIO 保持未验证。

`parallel.hpp` 依赖 allocator/BLAS；`ndarray.hpp` 包含 parallel.hpp，并在启用 MPI
时提供分布式数组和 MPI 辅助调用。名称 MpiArrayContext、
MpiBroadcastInto、MpiAllreduceSumInto 保留。MpiArrayContext 是 ExecutionContext
的别名，只有一套线程检查与错误协调逻辑。旧 helper 仍显式需要完整 caller scratch；
新的分布式操作使用有界 panel，不把旧 helper 的 count 分块说成有界 tensor pack。

| 层 | 职责 | 当前状态 |
| --- | --- | --- |
| Runtime | MPI 初始化责任、线程/后端能力、显式 shutdown | 已落地 |
| ExecutionContext / WorkerContext | 统一协议、同步 executor、借用 worker scratch | 已落地，持续验证 |
| ModuleResources / NDArray | 显式 backing、局部非拥有 view 和数值 kernel | 复用项目 A |
| NDArray / PhasePlan | owner-only tiles、全局操作、顺序读写依赖 | 已实现并验证 |
| HDF5 store / IOPlan | 类型化 schema、逻辑块、有界转换与传输 | 已实现；真实 MPIO 因环境缺失未验证 |
| ScratchSession | 安全命名、登记、文件借用、保留/清理、文件替换原语 | 已实现，见 [scratch.md](scratch.md) |
| snapshot | 多数组 manifest、完整性状态、单文件 staging 与提交 | 已实现并验证；真实 MPIO 缺环境 |

## 当前公共契约

| 入口 | 范围 | 行为和寿命 |
| --- | --- | --- |
| Runtime(false) | Local | 使用当前线程；不初始化 MPI；查询已链接能力 |
| Runtime(true) | 启动协议 | 未初始化时请求 FUNNELED，已初始化时借用并检查初始化线程和等级 |
| Runtime::Capabilities / OwnsMpi | Local | 固定值/引用，不通信；不是运行期重探测 |
| Runtime::Shutdown | owning MPI 时 Collective，否则 Local | 所有 context 先关闭；只 finalize 自己初始化的 MPI |
| ExecutionContext(runtime, policy, scratch, bytes_per_worker) | MPI 时 Collective，否则 Local | 协调预检后 dup 私有 communicator；借用 runtime 和 scratch |
| ExecutionContext(MPI_Comm) | Collective，专家边界 | 借用并检查已有 intracommunicator；不 dup/free、不修改宿主 error handler |
| Rank / Size / Policy / Stats | Local | 不通信；Stats 仅在同步执行之外读取 |
| Require / Validate / MatchWords / Match | Collective | 固定协议头、精确结构比较、错误协调；无短 hash 代替结构验证 |
| ForEach | Local | 有界同步任务循环；callback 仅使用局部输入和 WorkerContext |
| Execute | Collective | 允许不同本地任务数/空 rank；先协调预检，再执行并协调 worker 失败 |
| Broadcast / Sum / Max | Collective | 广播支持实/复数、固定宽度整数/byte；Sum 为实/复数，Max 为实数；payload 前匹配类型 |
| MaxCount | Collective | 宽整数精确计算共同轮次，拒绝溢出；不转换为 double |
| Duplicate / Split / NewIdentity | Collective | 显式子组生命周期；不接受排除 rank 的负 color |
| RetainResource / ReleaseResource | Local | 资源登记阻止尚有借用者的 context 关闭 |
| Close | owned communicator 时 Collective，否则 Local | 显式释放；对象析构不进入 MPI collective |

没有当前必须由 Root-only 调用的方法；测试/日志汇总可在调用层选定 root。
Runtime、context 不可复制或移动。runtime、allocator backend、ModuleResources plan
及 backing 必须比借用者活得久。普通 context 析构只做本地登记释放；尚未显式 Close
的 owning MPI context 或未 Shutdown 的 owning Runtime 析构直接 terminate，避免
异常展开进入未知顺序的 collective。忘记关闭不是可恢复的生命周期用法。

借用宿主 MPI 时，宿主必须保持 MPI 有效，直到所有 context、MPI-dependent
文件和计划显式关闭；Runtime 不接管宿主 finalize，也不替外部代码协调生命周期。

## 生命周期与错误状态

```mermaid
stateDiagram-v2
    [*] --> Active: Runtime 初始化或借用
    Active --> ContextOpen: 创建或 dup/split context
    ContextOpen --> ContextOpen: 同步执行与资源借用
    ContextOpen --> ContextOpen: 仍有资源时拒绝 Close
    ContextOpen --> Active: 资源释放并显式 Close
    Active --> Closed: Shutdown 成功（仅 owner finalize）
    Closed --> [*]
    Active --> Fatal: owning Shutdown 的 MPI collective 失败
    ContextOpen --> Fatal: 不安全的 MPI/MPIO 失败
    Active --> Fatal: finalize 失败或遗漏 owning Shutdown
    ContextOpen --> Fatal: 遗漏 owning Close 或资源仍被借用
    Fatal --> [*]: abort 或 terminate
```

```mermaid
stateDiagram-v2
    [*] --> Preflight: 所有 rank 进入同一 operation/epoch
    Preflight --> Rejected: 参数、结构或准备失败经协调
    Preflight --> Payload: 精确匹配并准备成功
    Payload --> Join: 通信完成后本地计算
    Join --> Completed: worker 成功并协调
    Join --> InvalidOutput: worker 失败并协调
    Payload --> InvalidOutput: 可预期 I/O 失败经协调
    Preflight --> Fatal: MPI collective 无法安全继续
    Payload --> Fatal: MPI/MPIO 无法安全继续
    Rejected --> [*]: 抛出有界错误，payload 未开始
    InvalidOutput --> [*]: 抛出错误，输出可能部分更新
    Completed --> [*]: 无在途操作借用 buffer
    Fatal --> [*]: abort 或 terminate
```

owning Shutdown 的资源预检仍可协调拒绝并在释放 context 后重试；MPI 通信失败
则 abort。finalize 返回失败后直接 terminate，不再调用 MPI，包括 MPI_Abort。

所有通信和 executor 入口只允许 owner/MPI 初始化线程在 OpenMP region 外调用，
serialized num_threads(1) region 也拒绝。callback 不得保存 scratch、创建/使用其他
通信上下文、执行 collective 或自行发起 MPI/HDF5；当前 context/runtime 的递归调用
会被拒绝。这不是任意用户 C++ 的通信 sandbox。

## Worker 资源与线程策略

ExecutionPolicy 描述 Serial、OuterParallel 或 exclusive InnerBlas、最大线程数、
static/dynamic 本地调度和传输块字节上限。能力复用项目 A 的 BlasCapabilities；
无能力的策略明确拒绝，OpenBLAS worker 不调用进程级 setter。

scratch 来自显式 ModuleResources byte slot 或等价 caller storage。用
`WorkerScratchBytes(policy, bytes_per_worker)` 查询含 padding 的容量；非空 backing
按 64B 对齐，每个 worker 的起点独立对齐。callback 只看到其字节 span 和 BLAS
线程预算，不看到 omp thread id。Scratch 生命周期覆盖整个同步 Execute。

准备/绑定之后 executor 不申请 AutoQC 上游存储，不维护 std::function 任务队列。
第三方 MPI、HDF5、BLAS、OpenMP 和异常运行时的内部申请另计，不声称进程零 malloc。
Stats 记录本地 task 次数、实际外层 team、scratch backing、payload 消息/字节、
计算/通信时间；预检协议调用与耗时单列。字节计数只表示 Broadcast 的逻辑发送/接收，
不包括 reduction 或底层 NIC 流量；payload messages 包括广播分块与 reduction 调用。

Serial 与 Outer 均限制每次 BLAS 为 1；Outer 使用唯一 OpenMP team，Inner 没有并行
外层任务。MKL scope 恢复线程局部设置；固定线程库必须匹配声明。调度预算不意味着
vendor 一定启动相同数量线程。已有 OpenMP region 明确拒绝，不建立嵌套 team。

## 错误协议与保证

集体入口先比较固定长度的 operation/epoch，再精确比较数据类型、结构长度和内容。
不同 operation 和不同结构长度在 typed payload 前共同拒绝，避免误进不同 count
或 datatype 的 collective。Validate 捕获 ArrayError、bad_alloc 和其他预期本地异常，
转为固定错误码再协调。worker 的有界原子错误码在 join 后处理，异常不跨 OMP block。

Execute 的预检失败在 callback/输出写入前发生；worker 失败可能留下部分结果，调用者
应视该 phase 的输出无效。所有已启动任务同步 join，没有遗留 request 引用 scratch。
MPI 调用失败采取明确 Abort，不把 ERRORS_RETURN 当作一般容错；不能挽救未进入协议
的 rank、任意用户死循环、rank 丢失或不匹配 communicator。

MPI 线程/生命周期依据
[Open MPI 5.0 文档](https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man3/MPI_Init_thread.3.html)，
group 释放依据 [MPI_Comm_free](https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man3/MPI_Comm_free.3.html)
（2026-10-16 查阅；未复制上游源码）。

## 当前环境和未完成项

站点 GCC/Intel 两套 HDF5 1.14.5 均声明 Parallel OFF、Threadsafe OFF；目前没有实际
Parallel HDF5 通过证据。CMake 的 AUTOQC_REQUIRE_PARALLEL_HDF5 要求 MPI/Storage
启用，并在实际选中串行库时拒绝。native SDK 导出并核对 HDF5 parallel 能力，
避免消费端静默换成另一种构建。Runtime 查询实际版本/线程安全，不以它推断并发 I/O。

基线 `tmp/infrastructure-b/baseline-257419/`：core 121/121、native 131/131，包括
原有 2/4-rank MPI；所有初始源码/config 的不可变快照与哈希在 before/。
本阶段新增四模式回归和失败测试的入口是 `tmp/infrastructure-b/phase-B1.slurm`。

预检 callback 协议保护增补前的验证来自 `257423`：core 129/129、OpenMP 137/137、MPI 133/133、
hybrid 141/141，另有 GCC 8/8 和 OpenMP ASan/UBSan/LSan 8/8。该作业的数值/线程
回归通过，最后因新 MPI test main 的启动异常逃逸诊断失败；不是整个作业通过。
修复 main 的异常边界后，`257427` 重新构建 MPI/hybrid 入口并各通过 5/5 MPI CTest，
补齐剩余严格检查。合计 6 组 clang-tidy、8 组 clangd 均无项目诊断；修改的 C++
均已格式化。`tmp/infrastructure-b/B1-audit.json` 检查配置不变、未新增抑制、旧测试
保留、源码哈希与四种安装 SDK 的头文件一致。仅测试 MPI 入口在跟进作业中改变，
其余通过记录的生产源哈希保持一致；没有用旧测试二进制验证新代码。

更早 `257421` 因两处规范诊断失败；`257422` 因线程诊断文字的测试断言未同步失败，
都保留日志，不作为最终通过作业。失败未通过降级检查或跳过测试处理。

随后补测发现 Validate 的本地 callback 仍可进入 collective；已用串行反例复现，
增加 Context/Runtime 的预检保护，并加入单 rank 误用测试，防止在 payload 前失配。
当前源码由 `257429` 重新回归：四种配置分别 130/138/134/142，sanitizer 和 GCC
各 9 项，全部通过（COMPLETED 0:0，8 核，5 分 25 秒）。6 组 clang-tidy、6 组
clangd 无项目诊断；`B1-audit.json` 已重新核对本轮最终源码、原有测试、配置及四种
安装 SDK。上述旧记录不替代这一轮源码的验证。

B2 已完成 subgroup、Tensor/PhasePlan、远程 GEMM 和四维复数缩并。作业 `257622`
四模式通过 131/139/137/145 项，GCC 与 ASan/UBSan/LSan 各 10 项；严格 tidy/clangd
检查通过。实际 2/3/4-rank 启动记录确认使用作业内独立 CPU。具体性能记录见 tensor.md。

类型化 HDF5/IOPlan、RankLocal、SharedRootStreaming 与 guarded MPIO 已实现。
SharedRootStreaming 已通过跨进程数/tiling 和两节点验证；真正 MPIO 仍缺运行环境。

ScratchSession 已通过四模式和两节点验证，见 [scratch.md](scratch.md)。最终
B-01..B-18 验收和交付核对见 [交付报告](parallel_hdf5_report.md)。
多数组 snapshot、安装 SDK 示例和分段计时见
[checkpoint.md](checkpoint.md)。不得以本地 executor 测试替代
真正分布式和 MPIO 的要求。

共享存储的整数传输补齐：Broadcast 接受动态或固定 extent 的可写 span，新增
固定宽度整数和 byte 的 MPI datatype；Sum/Max 的数值域保持原约束。MaxCount
使用 uint64_t MPI_MAX，并协调各端 size_t 上限，不经过 double。负面测试涵盖
跨 rank signed/unsigned dtype 不一致，正面测试涵盖全部整数/byte 和超过 2⁵³ 的
计数。这是共享存储实现前的传输阶段记录；共享后端现已实现，但这些传输测试
本身不是 MPIO 已通过的证据。

整数传输补齐由 Slurm `257742`（8 核，COMPLETED 0:0）验证：四模式
133/141/146/154 项，GCC 与 sanitizer 各 19 项；3 组严格 clang-tidy、
5 组 clangd 无项目诊断。源码/配置哈希与四种安装 SDK 的 8 个头文件核对通过，
记录在 `tmp/infrastructure-b/B4-transport-audit.json`。B3 的完整存储验证仍为
`257683`；后续传输修改由本轮覆盖，旧阶段日志不代替当前源码验证。

## 跨节点 MPI 边界

MPI 只用于跨节点，每个执行上下文在一个节点上最多一个 rank；节点内并行统一使用
OpenMP，串行配置仍可用。创建上下文时用 MPI_COMM_TYPE_SHARED 检查拓扑；任意
节点有多个 rank 时，整个通信组共同抛出 ArrayErrorCode::kTopology，临时节点通信组
在报错前释放。Duplicate/Split 不会增加节点内 rank 数，普通查询不重复检查或通信。

启动示例为 `mpiexec --map-by ppr:1:node -n N ...`；Slurm 使用 N 个节点、
`--ntasks-per-node=1`，通过 `--cpus-per-task` 分配节点内 OpenMP 线程预算。
MPI 保持 FUNNELED，OpenMP worker 不进入 MPI。单节点多 rank 只用于拒绝拓扑的
负向测试，历史同节点 MPI 测量不能作为跨节点性能证据。
