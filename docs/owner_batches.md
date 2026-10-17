# 同轮多 owner 与资源组合优化

本任务保留项目 A/B 的主干：Allocator/Buffer、ModuleResources、ExecutionContext、
NDArrayStorage/TileLease、HdfFile/Dataset/IOPlan 和单文件 checkpoint。执行仍同步，
MPI/HDF5 仍由 owner/FUNNELED 初始化线程发起；不引入第二套 runtime 或动态 DAG。

## 本轮工作包与状态

1. GEMM 同轮多 owner 计算、数组 I/O 同轮多 rank 提交：已实现，并保留低内存
   Streaming 参考路径；各 rank 的有效工作、传输量、协议与等待开销分别记录。
2. 减少重复协议检查：已实现。公开 operation/epoch 和精确参数匹配保留；内部阶段
   复用入口头部，仍分别协调执行前错误和 worker join 后错误。准备好的 GEMM 在
   执行时用一个固定头部匹配 plan、操作数、共轭和 alpha/beta 的精确位模式。
3. 资源需求查询、调用者存储绑定：已实现。数值 payload/panels/转换区可进入模块
   计划，原有 allocator-owning 便利入口保留。PMR 控制元数据另由明确的 allocator
   分配和计费；不能将逻辑 suballocation 与 backing 容量重复相加。
4. 用户修正后的数组接口：同一个 NDArray<T,Rank> 表示本地或 MPI 分布式数组；
   已移除独立 Tensor 类和 tensor.hpp。GetInto/PutFrom 显式单边访问与同步语义见
   [tensor.md](tensor.md)。最终验证结果另列，不把初步通过等同于验收完成。

## 第一工作包

新 GEMM 使用 compact owner 规则获得各 rank 的第 r 个输出 tile。共同的 m/n/k
fragment 循环和 owner 顺序保证广播次数、root、dtype、count 一致；传输完成后，各
rank 在同一次 Execute 中更新自身非空输出。自由轴分块支持 block/cyclic、非均匀
边界和空 rank，rank 2/4 共用实现。每 rank 最多两对 panels，独立于进程数；预算
不足时 Auto 在所有 rank 上共同选择原有 Streaming，不分配完整输入缓存。

Tensor I/O 使用最大本地 tile 数安排共同批次。每 rank 可提交不同 offset/shape，
tile 内仍复用 IOPlan 分片、合法 POD 复数转换和空选择；replicated 的 canonical
write/replicated read 保持原语义。RootStreaming 原生 I/O 仍串行，不将多 rank
提交称为 MPIO 吞吐量提升。真实 Parallel HDF5 本站仍不可用，运行测试明确 skip。

计数分别报告调度候选和实际本地工作：GEMM 的 compute_rounds/local_panels/
local_gemm_calls/max_active_owners，IO 的 tensor_rounds/local_tensor_tiles/
max_submitting_ranks，以及既有 native calls/empty_calls、payload bytes/messages、
protocol_calls/seconds。protocol_and_wait_s 包含协议本身、网络开销和不均衡等待，
不能解释成纯等待时间；候选 owner 峰值也不是瞬时 CPU 利用率。

## 类型与生命周期能力

| 接口层 | 显式支持的类型 |
| --- | --- |
| storage/IOPlan/checkpoint payload | float32/64、complex64/128、8 种固定宽度整数和 byte，共 13 种 |
| 分布式数值 NDArray/GEMM/reduction | float、double、complex<float>、complex<double> |
| ModuleMemoryPlan 类型化 slots | double、complex<double>、int、byte |
| LAPACK 数值接口 | double、complex<double> |

这些范围分别由 concept 限制，不为形式统一扩大接口。ModuleResources 的 phase
必须严格前进；相同 phase 可反复执行 kernel，跨周期回到 phase 0 及持久数据保留
尚无 cycle/reset 契约。所有借用者必须在 backing 复用/释放前结束。

Checkpoint 完整性是完整写入状态和 schema/manifest 一致性，不含 payload checksum，
不承诺检测任意数据损坏。跨 rank/tiling 读取限定 Shared snapshot，RankLocal 明确
拒绝；文件名替换也不等同于断电持久性。

## 验证入口

不可变源码基线在 `tmp/owner_batches/before/`，32 个文件的 SHA-256 清单为
`before-sha256.json`。脚本、构建、数据和日志全部在 tmp，成熟 GTests 在 unit_test。

以下是对应冻结快照的历史入口；其同节点多 rank 配置不用于当前验收。

```sh
sbatch tmp/owner_batches/baseline.slurm
sbatch tmp/owner_batches/phase-owners.slurm
sbatch tmp/owner_batches/paired.slurm
```

baseline 是冻结源码的 28 组预测量。配对测量重新使用相同 benchmark 程序，仅替换
before/after 头文件，在同一 CPU allocation 交替运行三轮；单次 GEMM 内部取五次
执行中位数，I/O 内部三次写读。真实数据由同一数学参考检查；受控执行期申请必须为
零，记录每 rank 有效任务/提交、通信量、协议耗时和工作区。OS page cache 未控制，
立即读取可能是热缓存；不据此宣称磁盘带宽或普遍多节点加速。

所有接口变更都要求 SDK 消费者统一重新编译。最终证据将记录实际源码 hash、
各构建模式和严格检查的退出状态，以及未验证的真实 Parallel HDF5 路径。

## 准备期与执行期协议

ExecutionContext 每个公开操作依然首先核对 epoch/operation；内部 ValidatePhase
不再嵌套公开 Validate 的头部。多 rank Execute 协议 Allreduce 从8降到4，Broadcast
从7降到5，MaxCount 从8降到4（另有一次实际整数 reduction）。公开 Validate 本身
仍保留入口和错误协调。错误路径保留准备失败不写输出、worker 异常共同失败与 join，
递归/非 owning 线程/类型/参数/操作次序不一致仍拒绝。

NDArrayGemmPlan 构造时冻结布局、边界、BLAS 整数限制、预算和 workspace 别名，
并保留 payload owners 的借用；执行检查共同的 plan/operands/conjugations/scalars。
不重新验证不能合法变动的布局，不省略任何实际传输 count/root/type 协议。

## 查询与外部绑定

- NDArrayStorage<T,R>::Query(context,spec)：Local、无分配、无 MPI，返回本 rank
  elements/bytes、64字节 alignment、边界/offset 元数据请求数。绑定构造函数额外
  接收 span<T>；payload 是已活跃的 T 对象，未使用尾部不进入 window 或逻辑字节数。
- NDArrayGemmPlan<T,R>::Query(context,a,b,c,block,schedule)：Local 查询 left/right
  元素数、归一化 block、pairs、alignment 和 Bytes()。Auto 多 rank 查询给两对
  panel 的上界；实际构造会共同决定是否预算/容量不足而回退到一对 Streaming。
  NDArrayGemmWorkspace<T> 的四个 span 分别绑定 panels；各 span、输入和输出必须
  不重叠。不同数组描述符绑定同一 payload 的不支持别名也会被拒绝。
- IOPlan<T,R>::Query(byte_limit)：返回 packed T 元素/字节、conversion 字节和
  alignment。外部构造接收 span<T> 与 span<byte> conversion；复数 Wire POD 在
  conversion 存储内由 plan 显式构造/析构，不假定 std::complex ABI。实数 conversion
  可为空。集体构造会协调任一 rank 的绑定失败，开始 I/O 前核对完整本地 payload
  与 scratch，避免工作区落在稍后才处理的 tile 中而污染数据。

所有绑定 span 的实际使用区域须64字节对齐，并长于查询需求；数值对象由调用方
Buffer 或 ModuleResources 建立寿命，计划只借用。Wire POD 的寿命由 IOPlan 管理，
IOPlan 必须先于 conversion byte slot 退出。借用 owner/lease/plan/window 必须先于
模块 backing 复用或释放结束；没有自动追踪任意 span 的悬空。

ModuleResources 仍严格单向前进。同一 phase 可重复执行已经准备的算子；跨 phase
复用时先销毁旧计划，再 BeginPhase 启动新对象。横跨多个 phase 的 payload slot
可以继续活跃；没有新增 cycle/reset，也没有隐含的永久结果保留语义。模块计划的
padding/backing、数值逻辑 bytes、PMR 元数据和 MPI/HDF5 第三方内存分别计费。

## 统一数组 API 的迁移

原 Tensor<T,R> 被移除，NDArrayStorage::Handle() 直接返回 NDArray<T,R>，不保留
旧 Tensor alias 或另一套数组类。TensorSpec/Distribution/GemmPlan/Phase 对应改为
NDArraySpec/NDArrayDistribution/NDArrayGemmPlan/NDArrayPhase；存储与 checkpoint
入口统一为 WriteArray/ReadArrayInto。所有现有调用方、测试和安装清单已同步更新。
本地 numerical API 继续接收 NDArray 的本地模式；固定 rank 的分布式模式通过
同一类访问 owner/tile、显式 Get/Put 和当前 rank2/rank4 GEMM。任意多输入分布式
EinsumPlan 仍未实现，不将本地 EinsumPlan 描述为自动 MPI 化。

连续 panel 会一次复制整个连续区间，不完整 panel 按行复制；实数不为共轭标志
引入额外运算，复数按逻辑共轭读取。不重新构造 reshape/slice 描述符，不削弱准备期
预算/别名/边界和执行期 MPI 参数检查。没有 fast-math、近似复数运算或隐藏分配。

## 跨节点 MPI 与节点内 OpenMP 验收

当前每节点一个 MPI rank；每个节点内由 OpenMP 执行 ready tasks 或数值 kernel。
ExecutionContext 创建时检查 MPI_COMM_TYPE_SHARED 分组，并共同拒绝同节点多个
rank；借用 MPI_Comm 的构造也因此是 Collective。普通 shape/Rank/Size 查询仍然
只读本地描述符。临时分组在抛错前释放，错误不增加 Runtime 的有效 context 计数。

本轮可用 CPU 节点只有 cu03、cu10、cu11 能各分配两个核；实际验收采用 2/3 节点，
每节点一个 rank、两个物理核。四节点混合运行因资源不足未验证。所有自身作业
同时分配不超过16核，未改变其他作业。cu03 为 Xeon Gold6544Y，cu10/cu11 为
Gold6542Y；这是相同节点分配上的修改前后比较，不是同构集群的强扩展曲线。

管理网曾出现 cu10 到 cu11 的 TCP SYN-SENT，MPI 数据路径改用各节点已确认的
10.10.10.0/24 计算网。设置仅在 tmp 验收脚本中，生产库不含网络地址；MPI 启动器
清除 HTTP/HTTPS/ALL_PROXY。选择计算网使用 Open MPI 的
[btl_tcp_if_include](https://docs.open-mpi.org/en/v5.0.6/tuning-apps/networking/tcp.html)
参数，没有修改系统路由、代理配置或 MPI 全局配置。

验证入口按顺序为 topology-build.slurm、topology-three.slurm、
topology-three-bench.slurm、topology-checkpoint.slurm，均在 tmp/owner_batches/。
mpi-nodes.py 使用 srun 捕获的每节点 CPU mask；正向启动固定 ppr:1:node。
负向测试故意在一个节点放两个 rank，只增加 MPI 进程槽位许可，仍使用该节点
已分配的两个核且不运行 OpenMP 数值任务；同时检查两种 context 构造及正常 Shutdown。

| 验收项 | 当前证据 |
| --- | --- |
| 本地/可选后端回归、安装 SDK | 259783，COMPLETED 0:0；core145、OMP153、MPI配置本地140、hybrid配置本地148、GCC145、ASan/UBSan/LSan145、无HDF5配置136；四个新SDK各9个头文件，无tensor.hpp |
| 本轮拓扑修改的规范检查 | 259784，COMPLETED 0:0；5项clang-tidy、5项clangd及clang-format检查；WarningsAsErrors仍为* |
| 真实跨节点正向与负向测试 | 259859，COMPLETED 0:0；MPI/hybrid各11个CTest组，另有各自3-rank通信/数值套件，Shared数据2节点写、3及2节点换块读取，以及单节点2rank及两节点2+1rank的非法布局共同拒绝 |
| 之前完整规范基线 | 258921的29项tidy/44项clangd，之后存储、数组和拓扑变更分别做了增量严格检查；未放宽诊断 |

上述构建、严格检查、跨节点作业均核对执行前后的源码SHA-256；冻结before与
after-owners的32/27文件清单也已复核。Parallel HDF5 在本环境不可用，相关测试
明确skip；当前Shared存储证据是RootStreaming，不能据此声称MPIO吞吐性能。

## 最终配对性能与安装版互操作

性能作业259840、安装SDK作业259843均为COMPLETED 0:0，执行前后源码哈希一致。
性能比较使用同一节点分配、编译器/精度和线程数，交替三轮before/after；两条基线
各16组96个样本，共32组192个样本。GEMM为128/256阶double/complex<double>、
64阶tiles；存储为127×257及509×1021的实/复数组，每rank仅4096字节IO缓冲。
下表为旧耗时÷新耗时，低于1代表回退；范围覆盖每个profile的四个算例。

| 对照基线 | 操作 | 节点数 | 加速比范围 | 几何平均 |
| --- | --- | --- | --- | --- |
| 原始逐owner版本 | GEMM | 2 | 0.934–1.582 | 1.264 |
| 原始逐owner版本 | GEMM | 3 | 1.333–1.823 | 1.567 |
| 原始逐owner版本 | Shared RootStreaming | 2 | 0.991–1.076 | 1.022 |
| 原始逐owner版本 | Shared RootStreaming | 3 | 1.438–1.562 | 1.498 |
| 完成同轮并发后的版本 | GEMM | 2 | 0.951–1.411 | 1.211 |
| 完成同轮并发后的版本 | GEMM | 3 | 1.077–1.826 | 1.350 |
| 完成同轮并发后的版本 | Shared RootStreaming | 2 | 0.902–0.960 | 0.941 |
| 完成同轮并发后的版本 | Shared RootStreaming | 3 | 1.247–1.360 | 1.302 |

相对原始版本，2节点128阶复数GEMM的中位耗时增加约7.1%；相对第一工作包，
2节点Shared I/O耗时增加约4–11%。这些回退如实保留，不声称普遍加速。三节点收益明显，
但本次数据不足以把波动归因于某个单独原因，也不外推到任意尺寸或磁盘带宽。

所有样本执行期受控分配为0；GEMM逻辑payload字节数和payload调用数与基线一致。
本地计算owner峰值从1变为节点数；当前panel占用每rank为实数128KiB、复数256KiB，
在2与3节点间保持不变，最多两对panel。Auto预算不足时共同退回一对panel的
Streaming路径由单元测试覆盖。三节点256阶GEMM的协议调用rank总和为
原始4941→同轮并发3981→当前2814，准备和执行仍保留错误协调。

本地einsum的独立51组、510样本记录259012未涉及跨节点MPI；1/4/16线程几何平均
分别为1.0002/1.0017/1.0006倍，工作区和数值结果一致。NDArray描述符增加的8字节
按真实sizeof计入元数据；不把元数据增长隐藏为“内存不变”。
这不能作为“MPI 支持不影响本地性能”的完整验收：三个线程配置中最低的单项
中位数加速比分别为0.9803/0.9748/0.9426，尚需区分测量波动与可重复回退；
描述符构造/复制、索引等路径也未由这组 einsum 测量单独覆盖。
后续按 [本地性能验收要求](ndarray.md#并行边界与性能验收要求) 逐项判定。

安装版SDK检查259843完成：当前9头文件SDK的四维复数缩并结果由3节点写入Shared
checkpoint，2和3节点按不同tile布局读取；NumPy/h5py独立核对全部payload与schema。
h5py独立生成的snapshot也由2节点C++读取成功。每rank使用80字节IO转换缓冲，
两个OpenMP worker；验证的是完整写入/schema一致性，不是payload checksum。

原始证据（均位于tmp/owner_batches/）：

- topology-build-259783/：7种构建配置的测试、4种安装SDK及源码清单。
- topology-strict-259784/：本轮5项tidy、5项clangd结果与格式检查。
- topology-three-259859/：实际节点/CPU绑定、22个CTest组、额外3rank套件、换rank数读写和非法拓扑映射。
- topology-three-bench-259840/{original,protocol}/：逐rank原始工作/通信/内存计数、三轮测量和summary.json。
- topology-checkpoint-259843/results/：安装版跨节点checkpoint及独立NumPy/h5py对照。

任意多输入分布式einsum、动态DAG、进程故障恢复、模块phase回退/reset和checksum
不在本轮范围；真实Parallel HDF5、四节点混合运行与超INT_MAX实消息未验证。
