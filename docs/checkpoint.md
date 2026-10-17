# 单文件 snapshot

`checkpoint.hpp` 在现有 ScratchSession、HdfFile/Dataset 和 IOPlan 上提供多数组一致性
检查点。一个 generation 的全部必需数组写入同一个 staging HDF5 文件，提交只替换
一个正式文件名。NDArray 和数值 kernel 不增加 I/O 或分配逻辑。
项目 B 的最终逐项验收与完整运行记录见 [交付报告](parallel_hdf5_report.md)。

这里的“完整性”指完整写入状态及 schema/manifest 一致性：必需数组集合、完成
标志、dtype、shape、generation 和布局经过校验。当前不计算或比对 payload checksum，
不保证检测任意数据损坏。不同 rank 数/tiling 恢复只适用于支持的 Shared snapshot；
CheckpointPlan/Reader 明确拒绝 RankLocal，并不自动导入 rank-local shards。

```cpp
const std::array arrays{
    autoqc::CheckpointArray<double, 2>("density", {31, 47}),
    autoqc::CheckpointArray<std::complex<double>, 4>("intermediate",
                                                     {2, 3, 5, 7})};
autoqc::CheckpointPlan plan(session, allocator, "snapshot", arrays,
                             autoqc::HdfBackend::kRootStreaming);
auto writer = plan.Begin(1);
try {
  writer.WriteArray("density", density, real_io);
  writer.WriteArray("intermediate", intermediate.Conjugate(), complex_io);
  writer.Commit();
} catch (...) {
  writer.Abort();
  plan.DiscardStaging();
  throw;
}
```

Prepare 只需要名称、dtype、rank、shape 和写入布局，不读取数值。数组表和名称经过显式
allocator/PMR 深拷贝；spec 的 string_view 只需活到构造结束，shape/chunks 是固定值。
rank 为 1..32，dtype 包括 float32/64、complex64/128、所有固定宽度整数及 byte。
plan 复用两个登记槽；每次 Begin 独占同一 private run 的 staging 名，用 exclusive
create 创建新的文件，前一未丢弃 staging 会阻止重用。

| 入口 | 范围与寿命 |
| --- | --- |
| CheckpointWriteAvailable / CheckpointArray | Local；查询写能力或构造 metadata 值 |
| CheckpointManifest / CheckpointPlan 构造 | Collective；复制、校验、匹配必需数组表，登记正式/staging 名 |
| Begin / WriteArray / WriteBlock / Commit / Abort / DiscardStaging | Collective，同一顺序，owner/MPI 初始化线程，OpenMP 区域外 |
| CheckpointReader 构造、ReadArrayInto / ReadBlockInto / Close | Collective；打开时校验完整必需集合，执行时使用有界 IOPlan |
| Path / MetadataBytes / Active / Committed / Generation / Backend | Local，不进行 collective |
| 析构 | 不提交、不进入 collective；Shared 文件必须先 Commit/Abort/Close |

plan 借用 session，transaction 借用 plan。关闭 transaction 后才能销毁 plan；plan
持有 context 的资源登记，阻止 context 过早关闭。已关闭的 transaction 不会在析构时
再次释放随后新 transaction 的活动状态。Prepare 后的自有内存有界，文件 Open 有
有限且显式的 PMR 路径申请，HDF5/MPI 内部申请另计，不宣称整个进程无 malloc。

Serial 和 Shared 可写全局 snapshot。RankLocal 在 Prepare 拒绝，不把多个独立 shard
冒充单文件全局事务。Shared 的 backend 选择沿用 storage policy；RootStreaming 必须
明确选择/允许，Parallel 缺失时显式要求会拒绝，实际 MPIO 能力与 RootStreaming 分开。
Windows/WASM 暂无受控原子文件替换后端，写能力为 false；可用 HDF5 的读取不依赖
ScratchSession 文件系统后端。

## 完整性与提交

1. Begin 精确匹配 generation，要求正数；存在旧正式文件时必须大于其 generation。
2. 创建 root state=staging 和完整必需数组 manifest，各 complete=0。
3. 每个数组恰好写一次。WriteArray 覆盖全部 owner tiles；WriteBlock 要求各 rank 的
   一个矩形块不重叠且体积之和精确等于全局体积，先拒绝缺口/重叠再写 payload。
4. 数据写完并检查 dataset Close 后，才把对应 manifest complete 改为 1。
5. Commit 拒绝缺少的数组，核对实际 dataset/schema，写 root complete，检查 Flush
   与 file Close，再调用 session 的同目录 renameat/replace，不先删除旧版本。
6. 替换结果经过 context 错误协议协调，所有 rank 同步得到提交状态。

缺少数组或错误形状的预检拒绝不修改正式文件，允许补齐后重试。写入/flush/close/
rename 失败使 transaction 不可继续写或提交；调用者显式 Abort。Abort 关闭资源但保留
staging，随后由 Session 的失败保留政策处理，或显式 DiscardStaging 后重新 Begin。
不能依赖 Shared 对象的异常展开析构来关闭文件；未知/不安全 MPIO 失败仍 fail-fast。

```mermaid
stateDiagram-v2
    [*] --> Prepared: Prepare 全部数组的 manifest 与资源
    Prepared --> Writing: Begin 新 generation，建立 staging
    Writing --> Writing: 写入一个必需数组并检查 dataset close
    Writing --> Ready: 全部数组完整，校验 schema、Flush、检查 file close
    Writing --> Failed: 写入、校验、Flush 或 close 失败
    Ready --> Committed: 同目录 replace 成功并协调提交状态
    Ready --> Failed: replace 前失败，旧正式文件保留
    Failed --> Aborted: 显式 Abort 关闭资源，保留 staging
    Writing --> Aborted: 显式 Abort
    Aborted --> Prepared: DiscardStaging 后可重新 Begin
    Committed --> Prepared: 可 Begin 更大 generation
    Committed --> [*]: 正式文件可由 Reader 打开
```

Ready 是 Commit 内部完成点，不是公开可读取状态；Reader 同时验证 complete、
generation、完整 manifest 和正式 publication name。stage 即使已写 complete
也不能作为已提交文件读取。任何阶段不安全的 MPIO 失败都直接 abort。

root complete 写在 checked close 前；若 close 或 rename 失败，可能存在完整但未发布
的 staging。Reader 不扫描/自动选择 staging：它要求 root 的 publication_name 与所
配置正式路径去除 `.h5` 的 basename 一致，因此即使 staging 的 root state=complete，也不能作为
正式版本读取。文件可移到别的目录而保留 basename；直接改正式 basename 会拒绝，
不静默修改发布身份。

这里保证单个文件名指向完整 generation，不承诺多文件事务、进程失联恢复、断电持久
性或任意网络文件系统上的额外保证。H5Fflush 不等于 fsync/介质落盘。普通读取中途失败
仍可能部分更新输出；使用 IOPlan.Stats().output_valid 判定，不隐式复制完整 tensor 回滚。

## Schema

整数 metadata 均为 scalar uint64 little-endian，字符串为有界固定 ASCII；不保存
size_t、enum 或 C++ 对象的内存布局。普通 HdfFile 保留 schema_version=1、state=0。
snapshot 扩展如下：

| 位置 | 属性/内容 |
| --- | --- |
| / | schema_version=1、checkpoint_schema=1、generation>0、state=1(staging)/2(complete)、required_arrays、publication_name、storage_scope |
| /manifest/NAME | logical_dtype、rank、extent_0..extent_(rank-1)、complete=0/1 |
| /arrays/NAME/data | 原 storage 固定 LE dtype；logical_dtype、logical_order=C、complex_encoding、generation |

manifest 与 arrays 的名称集合必须完整且相等；reader 校验每项 complete、dtype、rank、
shape、实际磁盘 datatype、C order、复数 r/i 编码和 generation。拒绝压缩/filter、
external raw storage 及不支持的布局。读端校验受支持的物理布局，但不要求 chunk
尺寸等于 writer 配置；Tensor 的读取 tiling 和 rank 数也可改变。IOPlan 同时预算
pack/POD 转换，metadata 校验打开的 dataset 同样使用配置的 chunk cache 上限。

`HdfFileState` 是逻辑 schema 状态，新增 ctor 参数默认 ordinary，不改变普通数据文件
的用途。default HdfFile Open 不把 snapshot 或 staging 当作普通 state=0 文件。

## SDK 示例与验证

可编译的安装 SDK 示例在 `tmp/infrastructure-b/checkpoint-example/`，用 CMake
`find_package(autoqc CONFIG REQUIRED COMPONENTS native)`，不直接包含源码树路径。
同一算法准备真正分布式四维复数 contraction 和实数组，生成数值，计算、提交并以
不同 tiling 读回；不在数值算法内编写 MPI、OMP、HDF5 调用或拼接路径。

```sh
tools/dev-env.sh cmake -S tmp/infrastructure-b/checkpoint-example \
  -B tmp/infrastructure-b/checkpoint-example-hybrid -G Ninja \
  -Dautoqc_DIR="$PWD/tmp/infrastructure-b/sdk-hybrid/lib/cmake/autoqc"
tools/dev-env.sh cmake --build tmp/infrastructure-b/checkpoint-example-hybrid
sbatch tmp/infrastructure-b/checkpoint-example.slurm
```

运行入口为 `checkpoint_example write ROOT PUBLICATION_TXT` 或
`checkpoint_example read FORMAL_FILE`。driver 在四套 SDK 上构建，C++ 写出结果由
独立 NumPy/h5py 验证；另生成不同 chunk 的 Python snapshot 交给 C++ 读取。
当前记录为四种 SDK 全部通过，2 ranks 写、3/4 ranks 换 tiling 读取，另有 MPI 写/
Serial 或 OpenMP 读，以及 Python 写/Serial 和 hybrid 读。结果见后文原始目录；
不能只引用代码或旧阶段日志。

输出记录准备/执行、compute/pack/payload/protocol/I/O 分段、计数、80B IO buffer、
受控 heap peak 和 Linux process ru_maxrss。时间为 rank 最大值，分段可能重叠，不能
相加当作 wall time；RSS 包含库、launcher/运行时历史，不等于受控 buffer 内存。
这些是单次小型基础设施计时，OS page cache 未控制、立即读取可能为 warm cache；不据此
声称物理磁盘带宽、可扩展性或相对其他框架的加速。

## 当前通过记录（2026-10-17）

Slurm `257795`（8 核，COMPLETED 0:0）四模式 145/153/158/166 CTest，GCC 与
ASan/UBSan/LSan 各 13 项，HDF5-off 4 项；6 组 tidy、8 组 clangd 无项目诊断。
首个 `257793` 的运行通过但因测试冗余转换诊断失败，修代码后重跑；`257794`
覆盖相同功能，随后补齐 metadata dataset 的受控 chunk cache，最终记录采用 257795。

`257797`（8 核，COMPLETED 0:0）从四套安装 SDK 构建同一示例，14 次写/读运行全部
通过。四份 C++ snapshot 由独立 NumPy/h5py 核对，Python 创建的不同 chunk snapshot
由 core 及 4 ranks×2 threads 的 hybrid 读取；示例格式/tidy/clangd 通过。前一个
`257796` 的数值和 oracle 通过但 clangd 将仅在 generic callback 使用的静态函数报为
未使用；改为算法所需的具体 callback 类型后重新构建、运行和检查，未抑制诊断。

`257798`（两节点 cu02/cu03，总计 4 核）每 rank 6 项运行测试通过，包括失败保留
旧完整 generation、13 dtype、四维/零尺寸/空 rank、跨 tiling 读取、缺少/损坏 manifest。
每 rank 的 actual Parallel 测试明确 skip。`257799`（2 核）guarded MPIO 一组 tidy、
4 个 TU syntax-only 通过；这些不是实际 MPIO 链接或运行。当前 HDF5 仍为 serial
1.14.5 / thread-safe OFF，不能把 RootStreaming 的成功替代该未验证项。

原始路径：`tmp/infrastructure-b/verify-B6-257795/`、
`checkpoint-example-verify-257797/results/summary.json`、`two-nodes-B6-257798/`、
`guard-B6-257799/`。四模式的十个安装头文件应与对应最终源码哈希一起核对。
