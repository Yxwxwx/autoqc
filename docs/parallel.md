# MPI/OpenMP 执行上下文

`utils/parallel.hpp` 管理 Runtime、ExecutionContext 和节点内同步执行。
本地与 MPI 路径共用线程预算和失败协议，数组与文件层复用此上下文。

## 接口与调用范围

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

MPI 仅跨节点，每节点一个 rank；节点内由 OpenMP 执行 ready 工作。Context 验证拓扑，
拒绝把同一节点的多个 rank 当作跨节点配置。MPI_THREAD_FUNNELED 下仅初始化线程可调用
MPI，包括经 HDF5 间接到达的调用。现有代码不提供通用异步 DAG 或后台通信线程。
测试见 `unit_test/utils/parallel_test.cpp`；MPI 分支独立构建并要求调用方提供节点分配。
