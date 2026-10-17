# MPI、OpenMP 与 HDF5 交付核对

本页保留项目 B 的历史验收。当前统一 NDArray、跨节点 MPI／节点内 OpenMP 契约与最新验证见 [owner_batches.md](owner_batches.md)；旧单节点多 rank 数据不作为当前跨节点性能证据。

核对范围是 `plan/base_tools/03_parallel_hdf5_project.md`、
`05_sources_and_baseline.md` 和执行 Prompt B。这里只验收合成基础设施，不运行
真实量子化学工作流。真实 Parallel HDF5 因本站缺库未验证；执行附件明确允许完成
其他工作并单列此项，RootStreaming、条件编译和 mock 均不能替代 MPIO 运行证据。

## 交付边界

| 交付物 | 入口与契约 |
| --- | --- |
| 初始化、线程能力、错误协调、executor | [parallel.md](parallel.md)，`src/utils/parallel.hpp` |
| owner-only Tensor、tile lease、同步 PhasePlan、远程 GEMM/四维缩并 | [tensor.md](tensor.md)，`src/utils/ndarray.hpp` |
| 类型化 File/Dataset、有界 IOPlan、三种 scope | [storage.md](storage.md)，`src/utils/storage.hpp` |
| 安全路径、登记、借用、保留和清理 | [scratch.md](scratch.md)，`src/utils/scratch.hpp` |
| 多数组单文件 snapshot、完整 schema、staging 提交和读取 | [checkpoint.md](checkpoint.md)，`src/utils/checkpoint.hpp` |
| 错误/生命周期状态图 | parallel.md 的 Runtime/Context、phase 图及 checkpoint.md 的提交图 |
| 同一普通 C++20 SDK 合成示例 | `tmp/infrastructure-b/checkpoint-example/{main.cpp,CMakeLists.txt}` |
| 成熟测试 | `unit_test/utils/{parallel,parallel_mpi,tensor,storage,storage_mpi,scratch,checkpoint}_test.cpp` |
| 脚本、日志、数据、安装 SDK、基准 | 全部在 `tmp/infrastructure-b/`，未新增生产依赖 |

公开 API 以这些头文件、方法作用域表和 schema 1 文档为本期基线。未另造 allocator
或 ndarray；NDArray 保持本地非拥有 view。旧 MPI helper 移到 parallel.hpp，
MpiArrayContext 是 ExecutionContext 的别名，迁移调用方须增加相应 include。
生产代码只有 `autoqc` 命名空间。项目自有数据、元数据和工作区均显式绑定资源。

## 环境与实际后端

| 配置 | 编译/线程 | MPI | BLAS | 存储运行证据 |
| --- | --- | --- | --- | --- |
| core | Clang 21.1.8，Serial | 关闭 | Native，单线程 | Serial、单 rank SharedRootStreaming |
| omp | Clang 21.1.8，LLVM libomp | 关闭 | MKL 2025 LP64，线程局部预算 | Serial、单 rank SharedRootStreaming |
| mpi | Clang 21.1.8，Serial | Open MPI 5.0.6 | Native，单线程 | RankLocal、SharedRootStreaming |
| hybrid | Clang 21.1.8，LLVM libomp | Open MPI 5.0.6 | MKL 2025 LP64，线程局部预算 | RankLocal、SharedRootStreaming |
| gcc / sanitized | GCC 13.3 / Clang ASan+UBSan+LSan，本地 | 关闭 | Native | 本地存储/生命周期回归 |
| no-storage | Clang，Serial | 关闭 | Native | HDF5 不可用时明确拒绝 |

主配置使用 GCC 13.3 标准库与 HDF5 1.14.5 C API；实际库 Parallel OFF、Threadsafe
OFF。Runtime 查询版本/线程能力；MPI 初始化请求 FUNNELED 并检查 provided。
四套安装示例的 JSON 记录实际 provided、HDF5 能力、BLAS 配置、策略预算及观测 team。
OuterParallel 使用一个 team 和串行 BLAS；exclusive InnerBlas 的 MKL 设置及恢复由
真实库测试验证。执行过程中不修改进程级 OpenBLAS 线程数。

MPI/OMP/HDF5 缺失、明确请求不可用 Parallel、以及未经允许的 Auto fallback 均拒绝。
SharedRootStreaming 必须显式允许并报告；不推断路径字符串等同于共享文件系统。
两节点功能测试直接验证文件可见性。所有本任务作业并发核数不超过 16，未触碰
同一用户的其他作业；MPI/OMP/性能运行均在计算节点。

## B-01 至 B-18

| 编号 | 实现与检查 | 状态/证据入口 |
| --- | --- | --- |
| B-01 | 同一 SDK 程序完成真正分布式缩并、snapshot 写读；算法无 MPI/OMP/HDF5/rank 分支 | 四模式安装示例与独立 oracle |
| B-02 | owner-only 本地 backing、非均匀 block/cyclic、复制 handle 不复制 payload | Tensor.OwnerOnlyNonuniformTilesAndPureHandleCopies |
| B-03 | 输入 owner 流式广播，唯一输出 owner；不全量 Allgather 或默认 root gather | Tensor.SameHighLevelRemoteGemmRealAndComplexAcrossAllModes；断言实际远程接收 |
| B-04 | 四维复数缩并与共轭，准备不依赖数值 | Tensor.FourDimensionalComplexContractionAndConjugation；SDK NumPy oracle |
| B-05 | 素数尺寸、残块、空 rank、零 extent | Tensor/StorageMpi/Checkpoint 的非均匀与空 rank 测试 |
| B-06 | 小传输上限，多轮 typed MPI 和 panel；固定字节数计费 | ParallelMpi.BoundedTypedBroadcastAndEmptyRanks；Tensor 的 panel/分配断言 |
| B-07 | 初始化线程、外部线程和 OMP region 检查，独立 worker scratch，真实 BLAS 预算 | Parallel.ForeignThreadAndExistingOpenMpRegionRejectBeforeWork、InnerBlasUsesExclusiveCallerAndRestoresOverride；HostSingle |
| B-08 | operation/epoch 与结构精确匹配；单 rank OOM、worker failure join 后协调 | ParallelMpi.SingleRankPrepareAndWorkerFailureAreCoordinated、OperationAndExactStructureMismatchRejectBeforePayload；带 timeout |
| B-09 | 13 种磁盘类型、row/column-major、负 stride、非连续、非自逆置换、特殊值 | storage_test、storage_integration_test 的布局和类型用例 |
| B-10 | pack/POD 转换/staging 共用有界 IOPlan；小 buffer 大 dataset | Storage.AllFixedWidthTypesRoundTripWithoutExecutionAllocation；Shared 有界 round-trip |
| B-11 | 真正 MPIO FAPL/DXPL、共同轮次、empty selection、actual mode/cause 已实现 | **真实运行未验证**：ParallelHdf5UnequalBlocksAndEmptySelections、ActualParallelSnapshotWithEmptyRanks 明确 skip；条件编译只证明语法 |
| B-12 | C++ 写 Python 读、独立 Python compound snapshot 写 C++ 读 | Storage.H5pyInterop；安装示例 run.py/repeat.py，独立 Python 进程 |
| B-13 | 原子 run 创建、路径/权限/symlink/inode 检查、容量与保留、只删登记文件 | scratch_test；同名碰撞、外来文件不删、清理失败重试 |
| B-14 | 一个 staging 含全部数组；写/close/replace 前注入失败保护旧 generation | Checkpoint.WriteCloseAndPrerenameFailuresPreserveEntireOldGeneration；拒绝 staging/不完整 schema |
| B-15 | 2 ranks 写、3/4 ranks 读，换 tiling；跨编译后端及不同物理 chunks | SDK oracle；Reader 只约束逻辑 schema；RankLocal 不冒充 canonical snapshot |
| B-16 | 显式 Dataset/File/Session/Context/Runtime 生命周期；借用阻止早关 | 资源寿命 GTests；shutdown-probe 的 PMPI 返回错误注入，正常/abort/finalize 三路径 |
| B-17 | executor、tensor、IO 稳态执行不追加上游分配；snapshot 多代/登记槽复用回到基线 | ModuleWorkerScratchAndSteadyStateExecution、MultiarrayCommitRetilingAndRepeatedBoundedGenerations；scratch Open 的短寿命 PMR 路径另计 |
| B-18 | 能力查询，缺 MPI/OMP/HDF5/MPIO 的拒绝和显式 fallback | core/no-storage、后端策略测试及 Parallel HDF5 要求的 CMake 拒绝记录 |

所有可运行项的最终作业和哈希审计见 `tmp/infrastructure-b/final-audit.json`。
这份表区分实现、运行验证和环境例外；不把 B-11 标成通过。

## 严格诊断与最后修正

`.clang-tidy` 与任务起始快照逐字一致，保留 `WarningsAsErrors: '*'`。
`.clang-format` 未改变，编译保留 `-Wall -Wextra -Wpedantic -Werror`。
clangd 使用全部已启用检查（FastCheckFilter: None），没有通过降低严重程度、
关闭检查、增加 NOLINT 或忽略退出码处理新诊断。现有必要的 STL/MPI 命名互操作
及负面枚举测试例外保持原样；不把第三方/system header 的提示算成项目零诊断。

最终扫描覆盖 core/hybrid 的全部测试翻译单元和全部生产头文件，另覆盖无 HDF5
分支。反例故意包含省略 braces、未定宽小 enum、隐式单参数构造，必须返回失败并
以 error 诊断。反例仅在 tmp，不进入生产或成熟测试。
另外通过真实 LSP 协议核对 clangd 返回给编辑器的三项诊断，severity 均为 1
（Error）；不是只检查命令行返回值。根目录 compile_commands.json 已重新生成，
包含 checkpoint 的当前编译入口和主工具链 resource-dir。

最终审计还修正 owning Runtime::Shutdown：资源仍被借用时保持可协调拒绝；
通信预检本身失败立即 MPI_Abort，MPI_Finalize 失败则 terminate 并不再调用 MPI。
`257801` 复现旧代码将两种错误作为可恢复 ArrayError 返回；`257802` 验证正常关闭、
通信错误 abort、finalize 错误 terminate。它是 test-only PMPI 状态注入，
不是实际网络断连或 ULFM 恢复测试。

## 重现命令与原始记录

```sh
sbatch tmp/infrastructure-b/phase-final.slurm
sbatch tmp/infrastructure-b/shutdown-after.slurm
sbatch tmp/infrastructure-b/strict-final-guard.slurm
# 四套 SDK 安装更新后：
sbatch tmp/infrastructure-b/checkpoint-final.slurm
sbatch tmp/infrastructure-b/multinode-final.slurm
```

配置、构建、CTest、每个 tidy/clangd 调用及退出码、CPU affinity、库链接、环境和
SHA-256 均单独记录。安装 SDK 的 10 个头文件须与受测源码逐字相同；保留原有
测试，不用旧二进制或旧阶段日志冒充当前源码通过。CMake/CTest 仍是实际工作流，
Python/h5py 只是独立测试 oracle，不是生产依赖。

| 最终记录 | 实际结果 |
| --- | --- |
| 257803，四模式 CTest | core 145、omp 153、mpi 158、hybrid 166，全部通过 |
| 257803，补充 CTest | GCC 24、ASan/UBSan/LSan 24、HDF5-off 15，全部通过 |
| 257803，源码扫描 | 29 次 clang-tidy、46 次 clangd 全部通过；每次退出码与日志单独保留 |
| 257808，严格性反例与编辑器检查 | COMPLETED 0:0；修正后三项违规拒绝、LSP 为 Error、根编译数据库的 3 个头文件均无诊断 |
| 257805，两节点 cu02/cu03，4 核 | 每 rank 通信 5、旧 MPI helper 7、Tensor 8、存储 8、scratch 8、snapshot 6 项通过 |
| 257807，安装 SDK，8 核 | 三轮 42 次运行，12 个 C++ snapshot 经 NumPy/h5py 校验，3 个独立 Python snapshot 经 C++ 读回 |
| 257804，条件 MPIO，2 核 | 1 次 tidy 和 4 个 TU syntax-only 通过；没有真实 MPIO 链接或运行 |
| 257801/257802，关闭错误注入，各 2 核 | 先复现旧错误返回，再验证正常关闭、abort、finalize 后不再调用 MPI |

257803 的 aggregate driver 最终因反例构造错误失败：原单行 if 符合既有规则的
短语句例外，不能要求产生 braces 诊断。生产源码与已通过扫描未改变；修正为确实
违规的多行语句，仅重跑失败的反例并补查 LSP/编辑器入口，结果由 257808 单独记录。
原失败日志保留，不把 257803 整个作业写成 COMPLETED，也没有为迁就反例修改规则。

## 微基准与保证边界

最终安装示例使用 856B 合成复数/实数 payload、80B IO buffer 和单个 snapshot。
三次完整独立运行，每次包含 14 个写读/跨 rank/跨后端/oracle 场景，记录 prepare、
compute、pack、payload/protocol、I/O、分配、受控峰值、RSS、消息/文件数。
每段为 rank 最大值，不能相加重建总时间；min/median/max 保留在 repeat-summary.json。
这些小尺寸集成测量不构成性能扩展或磁盘带宽结论。OS page cache 未控制，立即读
可能是热缓存，未清机器缓存。

三次运行的 snapshot 写入执行时间（毫秒，含合成算法和提交；细分值另存）：

| 配置 | ranks × 观测外层 threads | 最小 / 中位 / 最大 ms | 受控 heap 峰值中位 B |
| --- | --- | --- | --- |
| core | 1 × 1 | 2.511 / 2.827 / 3.148 | 12571 |
| omp | 1 × 2 | 4.426 / 4.949 / 5.376 | 12570 |
| mpi | 2 × 1 | 5.147 / 5.197 / 5.263 | 11794 |
| hybrid | 2 × 2 | 9.138 / 9.177 / 9.635 | 11797 |

856B 数据上线程/通信/文件协议开销占主要部分，表中多线程更慢；不能据此评价
大张量扩展性。MPI 两模式实际 provided=1（FUNNELED），每 rank 的受控峰值
单列，不是跨 rank 总和。原始记录：
`tmp/infrastructure-b/checkpoint-final-verify-257807/results/repeat-summary.json`。

已有合成性能基线也保留：`tensor-bench-257638/paired/summary.json` 的 20 组
同节点配对含直接 local GEMM 对照；`shared-storage-paired-257778/results/summary.json`
有 16 组、3 轮交替对照，均记录零执行期受控分配。它们属于对应优化阶段的源码，
最终 snapshot 集成计时另列；不能将历史倍数外推为当前任意任务的加速。
小复数读取的回退记录见 storage.md；没有只选有利算例或宣称领先 NumPy/MPIO。

MPI/HDF5/BLAS/OpenMP 与异常运行时内部内存不由本 allocator 完全控制。HDF5 cache
有独立限制/预算；受控峰值不等于 RSS 硬上限。ASan/UBSan 不会为未插桩 vendor
库提供相同覆盖。当前 scratch/文件名替换采用受限 POSIX 后端，未运行原生
Windows/macOS/WASM；不承诺任意网络文件系统替换或断电持久性。

全部执行是同步完成语义，没有后台进度、writer 线程、动态 DAG/future、自动任务
迁移或一般故障恢复。外部宿主必须遵守 MPI 和非线程安全 HDF5 生命周期/线程
契约；这不是任意用户 C++ 的并发 sandbox。正式 snapshot 保护完整 generation，
普通读取中途失败的输出可部分更新并标记无效，不隐式复制整个 tensor 回滚。
