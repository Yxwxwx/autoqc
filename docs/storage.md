# 类型化 HDF5 与共享存储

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
| Dataset::WriteArray / ReadArrayInto | Collective，接受同一 context 的Complete GlobalArrayView，允许读取时重新切块 |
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
共享路径；不会静默改成 RankLocal。RankLocal 不自动支持
跨进程数/节点恢复，读入检查原 writer rank/count；canonical Serial/Shared reader
拒绝将 RankLocal 文件直接当作全局数据。Complete GlobalArrayView I/O 要求 Serial/Shared；
RankLocal 使用明确的本地 NDArray 块接口和本地数组尺寸。PartialSum 必须先显式归约，不能直接读写为完整数组。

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

连续、未共轭的本地块直接借用调用方数据进行同步 HDF5 传输，保留相同的
fragment 上限、别名预检和完成语义；不保存该指针。复数只有在标准数组表示
与现有 wire POD 的大小及实/虚部偏移匹配、且可平凡复制时采用该路径。
非连续视图、共轭输入及 RootStreaming 继续通过显式 pack/POD backing 转换；
共轭可写输出仍按既有约定拒绝。
IOPlan 仍保守预留原容量；`packed_bytes` 仅计实际拷贝，直接传输时为零，
read/written bytes 仍计全部逻辑数据。HDF5 内部内存仍单独计费。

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

测试见 `unit_test/utils/storage_test.cpp`。真实 Parallel HDF5 需要 MPI-enabled HDF5；
RootStreaming 与串行回归不能替代 MPIO 验证。
