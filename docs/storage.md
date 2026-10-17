# 类型化 HDF5 与共享存储（项目 B）

`storage.hpp` 提供同一套类型化 File/Dataset/IOPlan，覆盖 Serial、RankLocal 与
Shared。Shared 可选真正的 Parallel HDF5 或显式允许的 RootStreaming；算法只声明
全局数组操作，不持有 hid_t，不手写 MPI/rank 分支。[ScratchSession](scratch.md)
提供登记、文件借用与保留/清理；[checkpoint.hpp](checkpoint.md) 提供完整多数组
snapshot 提交。普通数据文件不提供 snapshot 原子性。

当前串行 HDF5 构建不支持线程安全。同一进程内的所有 HDF5 调用（包括宿主或
其他库直接发起的调用）须由调用方统一安排在一个 owner thread 上串行执行。
本层检查自身入口的 owner/OMP 约束，不提供跨 Runtime 或外部调用的全局互斥；
HDF5 threadsafe 能力也不放宽 MPI FUNNELED 的初始化线程要求。

| 入口 | 范围与所有权 |
| --- | --- |
| HdfStorageAvailable / HdfParallelAvailable / SelectHdfBackend | Local，查询选中的构建能力和显式策略 |
| IOPlan<T,R>(allocator, byte_limit) | Local，显式 allocator 一次准备 pack/POD 转换 backing |
| IOPlan<T,R>(context, allocator, byte_limit) | Collective，先匹配配置并协调各 rank 分配失败，共用同一 backing 实现 |
| HdfFile(context, allocator, path, mode, generation, caches, faults, policy) | MPI context 上 Collective 构造，串行 context 上 Local；拥有文件与 PMR 路径 |
| File::Create<T,R> / Open<T,R> / Flush / Close | Shared 时 Collective；Serial/RankLocal 时 Local |
| Dataset::Describe；File::Path / Scope / Backend / Generation / CacheLimits | Local，无数据传输 |
| Dataset::WriteBlock / ReadBlockInto | Shared 时 Collective，允许各 rank 的 offset/shape 不同及空块 |
| Dataset::WriteArray / ReadArrayInto | Collective，接受同一 context 的全局 NDArray，允许读取时重新切块 |
| Dataset::Close | Shared 时显式 Collective；Serial/RankLocal 时 Local |

没有需要算法单独调用的 Root-only API。Shared 的所有成员按相同顺序进入操作；
即使某 rank 没有本地数据，也必须参与。公开操作返回时通信、HDF5 调用和 unpack
均已完成，没有后台 request/writer 引用用户数据。输入数值可以在全部计划准备后
才生成；shape/dtype/buffer 容量在准备期确定。

File、Dataset、IOPlan 不复制/移动；allocator/backend/context 必须活得更久，File
必须保护其 live datasets。File Close 拒绝尚未关闭的 dataset；context Close 拒绝
登记的文件。Serial/RankLocal 的析构在 owner thread 上本地关闭；Shared 必须显式
关闭，未关闭对象析构 fail-fast，不在异常展开中尝试 collective H5Fclose 或提交。
所有 HDF5 调用都在 owner/MPI 初始化线程、OMP region 外；worker 调用在 HDF5/MPI
payload 前拒绝。threadsafe 标签不代表当前实现允许多 worker 并发 I/O。

## 后端选择

    HdfStoragePolicy policy{StorageScope::kShared, HdfBackend::kAuto,
                            true, true};  // 允许 RootStreaming；声明共享路径
    HdfFile file(context, allocator, path, HdfFileMode::kCreateExclusive,
                 generation, {}, nullptr, policy);
    auto data = file.Create<std::complex<double>, 2>("result", {{7, 11}});
    IOPlan<std::complex<double>, 2> io(allocator, 4096);
    data.WriteArray(result.Conjugate(), io);
    data.ReadArrayInto(retiled_result, io);
    data.Close();
    file.Flush();
    file.Close();

| scope / requested backend | 选择与限制 |
| --- | --- |
| Serial / Auto 或 Serial | 单 rank context；本地独占文件 |
| RankLocal / Auto 或 Serial | 每 rank 独立文件，路径可不同；保留 writer_rank/writer_ranks |
| Shared / Parallel | 必须选中 Parallel HDF5 且 context 有 MPI communicator，否则拒绝 |
| Shared / RootStreaming | 显式单 writer 流式后端；root 可配置 |
| Shared / Auto | 优先 Parallel；只有 allow_root_streaming=true 才允许兼容后端 |

Shared 必须声明 shared_path=true；相同路径字符串或 root 的 stat 不证明跨节点
共享性。实际 Backend/Scope 可查询，构造时精确匹配 scope、request、root、预算和
共享路径；不会静默改成 RankLocal。两节点验证记录见下文。RankLocal 不自动支持
跨进程数/节点恢复，读入检查原 writer rank/count；canonical Serial/Shared reader
拒绝将 RankLocal 文件直接当作全局数据。全局 NDArray I/O 要求 Serial/Shared；
RankLocal 使用明确的本地 NDArray 块接口和本地数组尺寸。

## 数据、布局与内存

支持 float32/64、complex64/128、固定宽度有符号/无符号 8/16/32/64 位整数和 byte，
固定 rank 1..32。磁盘类型为固定宽度 little-endian，逻辑顺序 C；不接受隐式 dtype
或 rank 转换。C++ 无法区分 size_t 与它别名的 uint64_t；格式含义来自固定磁盘 dtype，
不能保存 C++ 对象内存、enum 或指针作为格式。

实数/整数/byte 的 buffer 为 capacity*sizeof(T)；复数另有标准布局 POD `{r,i}`，
总量 capacity*(sizeof(T)+sizeof(POD)) 不超过 byte_limit。逐分量构造/赋值，无
std::complex 重解释，也不通过乘一复制。执行不增容，不全量 materialize dataset。
传输在容量允许时合并相邻完整行，始终限制在倒数第二轴内；高阶 prefix 不跨界，
每次仍是一个矩形 hyperslab。窄缓冲或行尾使用部分行，MPIO 空轮次使用 none selection。
按逻辑顺序 pack/unpack，支持 row/column-major、padding、负 stride、共轭和非自逆
permutation；目标必须非重叠可写，scratch 与 view 不 alias。

Shared WriteBlock 在写入前以有界矩形元数据检查各 rank 的写块不重叠；检查量随
rank 数增长，工作内存为固定 2*rank 个整数，不展开全局任务表。ReadBlock 可重叠，
例如调用方显式准备的 replicated 目的。Tensor I/O 每轮取各 rank 的第 r 个本地 tile，
共同轮数为 local tile count 的全局最大值；无数据 rank 提交空块，tile 内仍使用
原有有界分片。普通分布式 tensor 只有 owner 提交；replicated 写入只取 canonical
rank 0，读取则填充每个 replica。文件不绑定 writer tiling/ranks。

IOStats 的 tensor_rounds/local_tensor_tiles/max_submitting_ranks 分别记录高层批次数、
本 rank 成功提交的非空 tiles 和同轮非空提交者峰值。它们与 native calls/empty_calls
分开，尤其 RootStreaming 始终只有一个 native HDF5 writer；多个 rank 同轮提交不
等于多个 native writer 并发。真正 MPIO 的批次/空选择测试已提供，本站仍缺运行库。

文件默认 contiguous；chunked 和 chunk 维度显式配置，独立于计算 tile。拒绝
filters、外部 raw data 和不支持的 layout；不要求 SWMR、异步 VOL、VDS 或新原生
complex。零长度 dataset/block 合法。文件 CreateExclusive 不覆盖已存在路径。
逻辑数组名最多 128 个 ASCII 字母/数字/下划线/短横线/点，拒绝空、`.`、`..` 和路径。
完整 path 仍由调用方配置；安全 run 命名/登记/清理属于 ScratchSession。

缓存默认每 dataset 64 KiB raw chunk cache、每 file 1 MiB 固定 metadata cache、
64 KiB sieve；多个打开的 file/dataset 分别计费。HDF5 transfer staging 请求限制为
一个 wire element；其 background、selection、索引、句柄、MPI 和运行时内存仍属于
外部开销。AutoQC backing、第三方 headroom 与实际 RSS 分列，不宣称进程零 malloc
或 RSS 硬上限。

## 共享调用协议

每次高层操作先精确匹配 operation/epoch、file/dataset identity、dtype、rank 和
共同参数，再协调本地 bounds/alias/budget 错误；路径/名称逐字匹配，不以 hash
代替结构验证。可预检失败不修改用户输出。Collective 构造可协调单 rank PMR 失败。

RootStreaming 逐 owner 广播有界 typed pack；只有指定 writer 执行串行 HDF5。
读取由 writer 读入/转换后 typed broadcast，再由目的 owner unpack。固定宽度整数
和复数使用对应 MPI datatype，不将数值元数据转成 double；没有全 tensor gather。
串行 native 调用可放在 Validate 的 root-local callback 中协调错误。

Parallel 使用 H5Pset_fapl_mpio，基于 context 的 communicator，启用一致的 collective
metadata 顺序和 H5FD_MPIO_COLLECTIVE。各 rank 的局部轮次数通过精确 uint64 MaxCount
得到共同上限；没有数据的轮次在 file/memory dataspace 都 select_none。所有 MPIO
调用在 Validate callback 外发起，避免内部 MPI 与错误协调交叉。

MPIO native 失败或 unclosed collective handle 直接 Abort，不在析构中关闭 HDF5
collective。没有一般网络故障恢复/ULFM，也不能挽救未进入 collective 的 rank。
RootStreaming 的预期 I/O 失败通过 Context 变为固定 ArrayError；Local native 错误
使用 StorageError。worker 与类型/参数错误仍由既有线程/集体协议处理。

IOStats 分别报告 requested_collective、最后 actual_mode、各实际模式调用次数及
last no_collective_cause；设置 collective 不等于底层采用 collective MPI-IO。
RootStreaming 的 actual_mode 始终 Serial，绝不作为 MPIO 成功证据。

## Schema 1 与失败语义

```text
/                          attrs: schema_version=uint64(1), generation=uint64,
                                  state=uint64(0), storage_scope=uint64
                                  RankLocal: writer_rank, writer_ranks
/arrays/<logical_name>/data attrs: logical_dtype (fixed ASCII), logical_order="C",
                                  complex_encoding="compound_r_i" or "none",
                                  generation=uint64 (matches root)
```

整数属性为 little-endian uint64，字符串定长；shape 来自 dataspace。复数 compound
字段为 r/i，磁盘分量为 IEEE little-endian。普通早期 schema-1 文件缺 storage_scope
时视为 canonical Serial 数据；RankLocal 要求完整 scope/writer 信息。
state=0 是普通数据文件状态，不是 checkpoint 完整性或原子提交标记。
Open 校验 schema/state、属性类型/标量 shape、dtype/rank/generation、编码和布局。

读取中途失败可能更新部分输出；整个 ReadArrayInto 失败后
`io.Stats().output_valid=false`，调用方不得使用其结果。成功读取为 true；预检失败
保留原输出/有效性。不分配完整副本实现回滚。可选 StorageFaults 是调用方拥有的
one-shot read/write/close seam，用小文件验证故障，不填满共享盘。

IOStats 记录成功 read/write bytes、native calls/empty calls、pack bytes/time、
native I/O time 和 buffer 容量。Context 另记 typed payload、protocol 调用/时间和
实际 worker team；计数是逻辑通信，不是 NIC 流量。Flush 不等于 fsync/断电持久性。

## 验证与测量

B3 历史验证 `257683`：四模式 132/140/145/153，GCC/sanitizer 各 18；C++ HDF5
1.14.5 serial 与独立 h5py 3.11.0/HDF5 1.12.1 双向读写，包括复数与 >2^53 整数。
B4 首轮 `257751`（8 核，COMPLETED 0:0）通过四模式 143/151/152/160，GCC 和
ASan/UBSan/LSan 各 22；HDF5-off 能力检查 2 项。相同计算→写盘→重新切块读取源码
在四模式实际运行，覆盖四种数值 scalar、13 种存储 dtype、空 rank、错误和资源稳定。
3 组严格 tidy/7 组 clangd 通过；额外 `257753` 检查 MPIO 条件代码和 MPI-off
integration TU，3 组 tidy/1 组 clangd 通过。编译检查不冒充真实 MPIO 运行。

两节点作业 `257759`（COMPLETED 0:0）：cu09/cu10 各 1 rank×2 threads，共 4 核；
CPU mask 来自各节点 srun prolog，MPI 启动前绑定，均与实际分配一致。远程 GEMM+
共享 round-trip、错误协调与特殊布局 3 个测试在每 rank 通过；rank 0 创建目录，
另一节点 writer 读写该路径，验证共享文件可见性。它使用 RootStreaming。

微基准 `257758`（COMPLETED 0:0）记录 16 组 Serial/Shared1/2/4 的合成 double/complex
数据，127×257 与 509×1021，4096 字节 IOPlan，重复三轮 write+Flush/read，校验
不同 tiling 的结果。所有 AutoQC 执行期申请为 0，owner-only backing 随 rank 分摊。
page cache 未控制；不能将结果解释成物理磁盘带宽。原始数据、通信/协议调用、
pack/I/O 时间、metadata、controlled peak 与 RSS 在 shared-storage-bench-257758/。
各段 rank-sum 时间包含等待与重叠，不能相加当作整体 wall time。
相邻行分组最终配对为 `257778`（8 核，COMPLETED 0:0；3 轮交替，每轮 3 次中位数，
16 组，容量保持 4096 字节）。509×1021 double 在 4 ranks 下写/读提升约
3.29/4.42 倍，native calls 从 48864 降至 6498，rank-sum protocol calls 从
2729544 降至 526512；complex<double> 同尺寸写/读约 1.69/1.06 倍。
全部写入+读取总耗时改善 1.06–5.07 倍；127×257 小复数在 2/4 ranks 下读取单项
耗时分别增加约 9%/27%，保留原始结果，不声称所有单项都提升。
这比较的是此处行分组修改，不是 MPIO、物理磁盘或其他框架的加速承诺。
全部配对仍无 AutoQC 执行期上游申请，数据、tile metadata 与 buffer 容量一致；
原始记录在 shared-storage-paired-257778/results/summary.json。

分组后最终常规验证为 `257777`（8 核，COMPLETED 0:0）：四模式仍为
143/151/152/160，GCC/sanitizer 各 22，HDF5-off 2 项；3 tidy/7 clangd 通过。
新增 3D 非自逆/负 stride 测试覆盖 prefix 边界、余行、完整数值和调用减少。
h5py 双向 oracle 的 buffer 扩大到 8 个 complex 元素，实际覆盖多行 3D hyperslab；
两个方向均通过，不能只靠同一套 pack/unpack 的 round-trip 证明 canonical 顺序。
条件 MPIO 工具跟进 `257775`：3 tidy/1 clangd；两节点分组跟进 `257776`：
cu09/cu10 各 1 rank×2 threads，每 rank 4 个测试通过。benchmark 额外规范检查
`257779` 也通过。`B4-audit.json` 核对最终源码、未更改的 clang 配置、保留的旧测试、
未增加的 NOLINT、四种 SDK 的 8 头文件、配对及两节点 CPU/数据证据；历史阶段日志
不替代当前源码验证。

实际环境是 HDF5 1.14.5 serial / thread-safe OFF、Open MPI 5.0.6、FUNNELED provided=1、
LLVM libomp 与 MKL LP64。真正 Parallel HDF5 的测试已实现，会在库缺失时明确 skip；
当前没有真实 MPIO 通过证据。ScratchSession 已由后续 B5 实现并验证，见
[scratch.md](scratch.md)；完整 checkpoint 已由 B6 实现并验证，见
[checkpoint.md](checkpoint.md)。最终 B-01..B-18 完整审计仍需完成，项目 B 保持 active。

依据安装的 HDF5 1.14.5 C 头文件及官方
[file access](https://support.hdfgroup.org/documentation/hdf5/latest/group___f_a_p_l.html)、
[dataset transfer](https://support.hdfgroup.org/documentation/hdf5/latest/group___d_x_p_l.html)、
[collective calls](https://support.hdfgroup.org/documentation/hdf5/latest/collective_calls.html)、
[h5py complex 配置](https://docs.h5py.org/en/latest/config.html)；2026-10-17 查阅，
未复制上游源码。

当前 IOPlan 支持 Query(byte_limit) 与外部 packed/conversion span 绑定；完整契约和
模块阶段复用示例见 [owner_batches.md](owner_batches.md)。ReadArrayInto/WriteArray
在任何 tile I/O 前检查整个本地 payload 与 scratch 的重叠，不能仅按当前 tile 检查。
