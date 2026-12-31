# MPI/OpenMP 执行上下文

`utils/parallel.hpp` 管理 Runtime、ExecutionContext 和节点内同步执行。
本地与 MPI 路径共用线程预算和失败协议，数组与文件层复用此上下文。

`utils/threading.hpp` 独立管理线程级策略，不依赖 MPI/HDF5。现有
`ExecutionPolicy`、`EinsumExecutionPolicy` 和 `EinsumSchedule` 定义集中于此，
原包含路径仍可使用。`ThreadingPlan{outer_threads, blas_threads}` 检查两层线程数
之积不超过阶段预算，以及后端单次调用和并发能力；Matmul、einsum、ExecutionContext
复用该契约。已有 OpenMP team 内的局部数值调用退为单线程，后端不支持这种调用时
提前拒绝。ExecutionContext 本身仍只允许 owner 在 OpenMP region 外进入。
各阶段继续用 `BlasThreadScope` 恢复 MKL 线程局部设置；不修改进程全局 BLAS/OMP
线程数，也没有全局线程管理单例。OpenBLAS 能力快照在宿主串行初始化取得，调用期间
不可由其他代码修改后端的全局配置。BLAS/OpenMP 的内部内存另计。

该分层参考 [block2 threading.hpp](https://github.com/block-hczhai/block2-preview/blob/master/src/core/threading.hpp)
的外层工作与 BLAS 分配思路，独立实现，未复制其 GPL 源码。MPI 调度与拓扑不在此接口内。

## 接口与调用范围

| 入口 | 范围 | 行为和寿命 |
| --- | --- | --- |
| Runtime(false) | Local | 使用当前线程；不初始化 MPI；查询已链接能力 |
| Runtime(true) / Runtime(RuntimeOptions) | 启动协议 | 请求或借用 FUNNELED；默认严格单 rank/node，共享节点配置显式给出预算 |
| Runtime::Capabilities / OwnsMpi | Local | 固定值/引用，不通信；不是运行期重探测 |
| Runtime::Shutdown | owning MPI 时 Collective，否则 Local | 所有 context 先关闭；只 finalize 自己初始化的 MPI |
| ExecutionContext(runtime, policy, scratch, bytes_per_worker) | MPI 时 Collective，否则 Local | 协调预检后 dup 私有 communicator；借用 runtime 和 scratch |
| ExecutionContext(MPI_Comm, topology) | Collective，专家边界 | 借用并检查 intracommunicator、FUNNELED 与拓扑；不 dup/free、不修改宿主 error handler |
| context.Local(policy, scratch, bytes_per_worker) | Local | 借用同一 Runtime，空 communicator，rank=0/size=1；继承预算，不执行全局 collective |
| Rank / Size / NodeRank / NodeSize / MaxNodeSize / ThreadLimit / MemoryLimit / Policy / Stats | Local | 不通信；Stats 仅在同步执行之外读取 |
| Require / Validate / MatchWords / Match | Collective | 固定协议头、精确结构比较、错误协调；无短 hash 代替结构验证 |
| AllocateBuffer<T>(allocator, count) | Local | 调用线程从指定分配器申请一份缓冲区。大块数据用本地线程组并行初始化，分配失败抛出 `std::bad_alloc`。需要跨 rank 协调失败时由调用方使用 `Validate` 或 `AgreePrepared`。 |
| ForEach | Local | 有界同步任务循环；callback 仅使用局部输入和 WorkerContext |
| Execute | Collective | 允许不同本地任务数/空 rank；先协调预检，再执行并协调 worker 失败 |
| Broadcast / Sum / Max | Collective | 广播支持实/复数、固定宽度整数/byte；Sum 支持实/复数标量与原位连续 span，Max 为实数；payload 前匹配类型 |
| ReduceSum(input, root_output, root) | Collective | 实/复数连续 span 归约到 owner；其他 rank 输出为空，输入不变；root 可精确原位，部分重叠拒绝 |
| MaxCount | Collective | 宽整数精确计算共同轮次，拒绝溢出；不转换为 double |
| Duplicate / Split / NewIdentity | Collective | 显式子组生命周期；不接受排除 rank 的负 color |
| RetainResource / ReleaseResource | Local | 资源登记阻止尚有借用者的 context 关闭 |
| Close | owned communicator 时 Collective，否则 Local | 显式释放；对象析构不进入 MPI collective |

`Require` 在固定协议头内协调错误。`MatchWords` 在同一协议头内检查长度，
各 rank 同意操作、序号和长度后，再逐段精确比较内容。

Local 可仅由 root 调用，即使其他 ranks 已在 calculation context 等待。它没有全局
communicator；校验、执行和关闭均不调用全局 collective，也不重复初始化/终结 MPI。
其父 context 可以先关闭，但借用的 Runtime 必须持续存活。独立 Local 操作不能放入
另一个 context 的 Validate callback；后者禁止重入 Runtime。root 局域准备应在
`CollectivePhase(context, callback)` 中完成；它捕获本地异常后通过共同
`Require` 汇合，允许 callback 创建 Local context，但不允许各 rank 执行不匹配的
collective。传入空 context 指针时直接调用 callback，保留原异常。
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

`MpiTopology::PerRank(local_ranks)` 在给定节点内进程数时计算每个 rank 的线程与
内存上限，可用于 `static_assert`。执行时按实际节点拓扑复核，局部和子通信域
继承上层更紧的限制。连续任务段用 `PartitionOffset(count, ranks, boundary)`
计算左右端点，余数分给首批 rank。以上查询均不调用 MPI。

### 启动时绑定 CPU socket

Linux 程序可显式包含 `utils/affinity.hpp`，在创建 Runtime、Mole、资源池及调用
OpenMP/BLAS 前配置一次：
OpenMP 用户链接 `autoqc::native`；只链接 `autoqc::core` 的串行构建仍可设置 CPU/NUMA。

```cpp
#include "utils/affinity.hpp"
#include "utils/msg.hpp"

int main() {
  const auto binding = autoqc::BindCpuSocket(1, autoqc::SystemAllocator());
  autoqc::msg::println("socket={} threads={}", binding.socket, binding.threads);
  // 此后创建 Mole/Runtime；默认使用该 socket 内获准的物理核心数。
}
```

第三个参数限制 OpenMP 线程数，0 表示使用当前 CPU 亲和集合中该 socket 的全部
物理核心；不会把 SMT 线程重复计作核心。第四个参数 `bind_memory=false` 可显式
关闭 NUMA 内存绑定。默认将后续分配绑定到选定 CPU 对应的 NUMA 节点；不会迁移
已有内存，因此应在大型分配之前调用。一个 socket 可能对应多个 NUMA 节点。

接口不会扩大启动时允许的 CPU 集合，不探测 Slurm 中其他任务的配额；独占资源由
调用方或调度器保证。需要在尚未创建其他线程的主线程调用；无可用 socket、超出
核心数、权限不足、不兼容的已初始化 OpenMP places 等情况明确拒绝。非 Linux
请求返回不支持错误，普通未绑定路径不受影响。OpenMP places 为 `cores`，绑定
策略为 `close`，禁止动态缩减线程；显式 execution policy 仍须遵守线程预算。
未启用 OpenMP 的构建仅接受单线程，仍可设置 CPU/NUMA 绑定。

临时拓扑/mask/环境备份来自显式 allocator，成功或失败后释放；内核复制最终掩码。
环境变量和 OpenMP/系统内部存储属于外部内存。失败时恢复 CPU、NUMA 策略及环境；
OpenMP 已读取的启动配置不能撤销，绑定失败后应终止启动，不应继续数值计算。
绑定不在 GetJK/Einsum 等执行热路径中重复设置，也不更改进程级 BLAS 线程 setter。
CPU 亲和性和算法线程预算分别配置：SCF 等显式策略接口仍需用
`ExecutionPolicy{.max_threads=binding.threads, .mode=ExecutionMode::kOuterParallel}`
传给 `WithExecution`，以启用外层并行；绑定本身不会把原先的串行算法改成并行。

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
不包括 reduction 或底层 NIC 流量；payload messages 记录逻辑广播及归约分块。

`SumNodeGroupedPreparedPanels` 提供分层归约。跨多个节点且存在
同节点多 rank 时，面板预检和载荷先在共享内存节点内归约，再由各节点首 rank
交换并在本节点广播。每次调用结束或返回协调后的准备错误前释放 MPI 通信组。
这些临时 MPI 组的内部内存由 MPI 管理，算符复用调用者提供的面板。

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

每个物理 CPU socket 一个 rank 可以通过启动器绑定和显式共享节点策略部署。
默认 `MpiTopology{}` 仍严格要求每节点一个 rank。允许多 rank/node 时，必须提供
`max_ranks_per_node`、`node_threads` 和 `node_memory_bytes`；创建 context 时共同
验证配置，并按实际 shared-node rank 数向下取整分配线程/内存上限。Duplicate、Split
和 Local 继承原 ceiling，子组变小不会重新占用全节点预算。线程策略和 worker scratch
必须符合本 rank ceiling；科学/GA 计划还须用 MemoryLimit 对所有同时存活 backing
统一准入。它是规划上限，不是新的 allocator 或对外部库内存的自动测量。不同独立
calculation group 共享同一节点时，调用方/调度器先划分各组预算，不能重复授权。

```cpp
autoqc::Runtime runtime(autoqc::RuntimeOptions{
    .use_mpi = true,
    .topology = {.max_ranks_per_node = 2, .node_threads = 16,
                 .node_memory_bytes = std::size_t{8} * 1024 * 1024 * 1024}});
autoqc::ExecutionContext calculation(runtime);  // all ranks
if (calculation.Rank() == 0) {
  auto local = calculation.Local();
  // root-only molecular preparation; no calculation collectives here
  local.Close();
}
calculation.Require(true);  // all ranks; coordinate real preparation errors
calculation.Close();
runtime.Shutdown();
```

此策略不设置 CPU affinity，也不探测调度器配额；绑定由启动器或 BindCpuSocket 完成。
MPI_THREAD_FUNNELED 下仅初始化线程可调用
MPI，包括经 HDF5 间接到达的调用。现有代码不提供通用异步 DAG 或后台通信线程。
测试见 `unit_test/utils/parallel_test.cpp`；MPI 分支独立构建。`mpi-runtime` test preset
显式运行 runtime 的 1/2/3/4-rank lane；默认 native test preset 仍排除 MPI。测试使用
明确的小型共享节点预算；本机 MPI 通过不等于跨节点通过。

分块通信/owner 归约采用 block2 `parallel_mpi.hpp` 与 `parallel_rule.hpp` 的设计思路，
独立实现，保留 AutoQC 显式资源和共同错误协议。每个 typed chunk 的 count 按实际
标量类型限制在 int 范围内，不把 complex 数量先乘二。`transfer_bytes` 同时限制
广播与 span reduction 分块；零长度仍参加预检，失败在 payload 前保持输出。归约
统计记录调用数和时间，sent/received_bytes 仍仅统计广播逻辑流量。

`TryGatherOwnedPreparedPanels` 检查 rank 分段是否连续、无重叠并完整覆盖。
所有进程在一个节点或每节点一个进程时，可以直接交换各自拥有的数据。
MPI 位移能用 `int` 表示且分块足够大时，每轮同时传输每个进程的一段。
跨多个节点且每节点有多个进程时，先在节点内归集，再由节点代表交换并在节点内广播。
准备失败要在所有 rank 上一致处理，不能由单个 rank 改变集体调用次序。

直接交换、跨节点广播和普通跨节点归约可以同时提交至多 8 个互不重叠的分块。
`transfer_bytes` 仍限制每次传输的有效载荷。每个未完成的交换都有独立的计数和
位移表，共用原来的输入和输出存储，不额外复制有效载荷。发起线程在函数返回前
等待全部请求完成。MPI 库内部的临时存储由后端管理。
