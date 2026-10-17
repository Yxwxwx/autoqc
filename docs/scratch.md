# ScratchSession

`scratch.hpp` 提供有界文件登记、安全的 run/module 命名空间、文件借用和显式清理。
数据传输仍使用 `storage.hpp` 的 HdfFile、HdfDataset 和 IOPlan，没有第二套存储或
allocator。文件系统能力与 HDF5 能力分别查询。

```cpp
auto allocator = autoqc::SystemAllocator();
autoqc::ScratchPolicy policy;
policy.max_files = 2;
autoqc::ScratchSession session(context, allocator, scratch_root, "run", "module",
                                policy);
auto id = session.Register("intermediate");
autoqc::IOPlan<double, 2> io(context, allocator, 4096);
auto file = session.Open(id, autoqc::HdfFileMode::kCreateExclusive);
auto dataset = file.Create<double, 2>("data", {{31, 47}});
dataset.WriteBlock({0, 0}, local_view, io);
dataset.Close();
file.Flush();
file.Close();
session.Finish(true);
```

root 必须已存在且由配置者明确选择，测试 root 在 `tmp/` 下。所有 rank 运行同一接口
调用序列。Shared 使用 `policy.scope=kShared` 并声明 `shared_path=true`；HDF5 为
serial 时，Open 需显式指定 `kRootStreaming` 或允许 fallback。显式要求 Parallel
而能力不足仍拒绝。

| 方法 | 范围与要求 |
| --- | --- |
| 构造、Register、Open、Remove、ReplaceCheckpoint、Finish | Collective，包括 RankLocal；由 context owner 在 OpenMP 区域外调用 |
| Path、Directory、RunId、Stats、Scope | Local；Path 验证 session 身份、活动状态和 owner 线程 |
| ScratchFile 的 Create/Open/Flush/Close | 继承 HDF5 scope 语义；Shared 为 Collective |
| ScratchFile/session 析构 | Local；不提交、不做 collective 清理，未 Finish 的文件保留 |

ScratchFile 的 lease 先于 HdfFile 构造，在文件构造失败时自动释放。存活 dataset
阻止 file close，存活 file lease 阻止 session Finish/Remove/Replace。显式 Close
失败时 lease 保持有效，调用者处理错误并重试。Shared 文件仍要求显式关闭，不能依赖
异常展开中的析构关闭。session 必须活得比未释放的文件 lease 长。RankLocal 的本地
dataset/文件 I/O 失败需在转入下一 collective 前通过 `context.Validate` 协调；其
callback 只能执行串行 HDF5，本身包含 collective 的 Shared I/O 不可放入 callback。

Serial 要求单 rank。RankLocal 使用独立的 rank run 名及 `rank-N/module` 子空间，
逻辑 run/module key 在各 rank 精确匹配；它不是共享 checkpoint，不承诺其他节点可
访问本地 root。Shared 使用单个 writer 原子创建 run，广播实际名称，各 rank 验证
共享目录可访问。

run key 最长 96 字节，module/file key 最长 128 字节，采用 storage 的 ASCII 逻辑
名称规则。直接原子 mkdir 创建 run；碰撞追加数字后缀，最多尝试 4096 个候选，不
打开或收养已存在的目录。路径含终止零最多 4096 字节，超限明确拒绝。

POSIX 后端逐段用 O_NOFOLLOW/O_DIRECTORY 打开 root，拒绝 `..` 和 symlink。
目录祖先仅信任 root 或当前用户拥有且不可被组/其他用户写入的目录；sticky 目录
例外，因此 `/tmp` 可用。run/module 为 0700。调用者不得在 session 期间更改 cwd、
重命名祖先目录，或通过其他代码修改其私有命名空间；不防御恶意同 UID/root 进程。
HDF5 使用经这些限制保护的绝对路径，清理和替换使用保留的目录句柄。

登记表由显式 PMR resource 一次分配到 max_files，固定路径值不另分配字符串。
`Stats().metadata_bytes` 报告登记表 heap 字节；session 自身固定描述符由调用者存放。
重复 Register 返回同一个 ID，Remove/Replace 后复用原槽，不随迭代追加登记项。
HdfFile 路径 metadata 在 Open 时显式分配，在文件对象析构时释放；HDF5 内部分配和
缓存仍是第三方开销，不能计作本层受控内存或宣称整个进程无 malloc。Stats 中
created/deleted/replacements 为累计计数，registered/open 为当前登记和借用数量。

| Use / retention | Finish 的行为 |
| --- | --- |
| kTemporary + kDelete | 成功或失败均删除 |
| kTemporary + kKeep | 始终保留 |
| kTemporary + kKeepOnFailure（默认） | 成功删除，失败保留 |
| kRetained / kCheckpoint | Finish 始终保留；显式 Remove 可删除 |

只处理已登记且由本 session 成功打开的文件，校验 regular file、UID、device/inode。
目录也校验身份；非空目录保留。不遍历目录、不跟随 symlink、不删除未登记文件。
Prepare/构造中途失败可能留下已创建的空私有目录供诊断，析构不猜测运行成败。
磁盘字节从 fstatvfs 查询，检查发生在创建 run 前；这是 advisory，不预留容量。
Windows/WASM 尚无该受控文件系统后端，`ScratchFilesystemAvailable()` 为 false，
构造明确拒绝；allocator/ndarray/HDF5 的原有可移植路径不受影响。

`ReplaceCheckpoint(staging, formal)` 是文件系统提交原语：要求文件均已关闭，formal
为 kCheckpoint；在同一 module 目录中用 renameat 替换，不先删除旧版本。成功后正式
ID 指向新 inode，staging 槽可复用。`ScratchFaults` 提供创建、清理和 rename 前的
一次性失败 seam。它不证明 HDF5 内容完整，不能单独称为完整 checkpoint 协议；
[checkpoint.hpp](checkpoint.md) 在其上实现多数组 manifest、generation 完成状态和
reader 校验。
rename/H5Fflush 不承诺断电持久性或一般分布式事务。

`IOPlan(context, allocator, bytes)` 为 Collective prepare 入口，协调单 rank workspace
OOM，在任何 staging 文件打开前匹配 dtype/rank/预算。原 Local 构造保持可用，两者
共用数据执行和缓冲实现。

当前代码验证：Slurm `257790`（8 核）四模式 CTest 为 144/152/155/163，HDF5-off
3 项；4 组 clang-tidy、6 组 clangd 无项目诊断。初次 `257785` 的运行检查通过，但
因无效目录句柄的 analyzer 诊断失败；补充显式句柄校验后重新验证，没有关闭检查。
GCC/ASan/UBSan/LSan 的最终 12/12 验证采用 `257792`（4 核），所有相关 integration
二进制均已按当前头文件重建，避免使用未重建目标的旧结果。

两节点 `257791`（总计 4 核，cu02/cu03 各 1 rank）每 rank 的 8 个 Scratch 测试
通过，覆盖 rank-local 隔离、共享 writer 为最后一个 rank、保留/清理、写/close/
rename 前失败、旧文件可读及替换后的新数据。记录包含实际 CPU mask 和 allocation。
Prepare 后登记和 block I/O 不申请上游 metadata，重复 Open/Close/Remove 的 heap
live bytes 回到基线；Open 的有限路径申请和 HDF5 内部申请不冒充零分配。

另外仅在 host 上强制 unsupported 分支编译运行了已安装 core SDK 的能力拒绝探针，
不把它算作真实 WASM/Windows 验证。`257792` 的 guarded MPIO 三个 TU syntax-only
和一组 tidy 也只是条件分支检查；真正 Parallel HDF5 仍因未安装而未验证。
原始日志位于 `tmp/infrastructure-b/verify-B5-257790/`、`finish-B5-257792/` 和
`two-nodes-B5-257791/`，复现入口为 `phase-B5.slurm`/`multinode-B5.slurm`。
