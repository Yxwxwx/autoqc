# NDArray 的可选 MPI 能力

`ndarray.hpp` 在 Runtime/ExecutionContext 之上提供 owner-computes tiled 运算。
本地视图与分布式数组使用同一个 NDArray<T, Rank> 类型。EinsumPlan 和
NDArrayGemmPlan 也在这一个数组头文件中实现；没有独立的 Tensor 类或 tensor.hpp。parallel.hpp 保留运行时和执行上下文，且不反向
包含 ndarray.hpp。本地调用不会隐式通信；autoqc::core 仍不要求 MPI 或 HDF5。
这是合成数据的基础设施，不包含任何量子化学方法。数值数据与元数据都使用调用方
的 Allocator；复制 NDArray 描述符不复制数据，不通信。

节点内 OpenMP 性能优先，跨节点的分布与调度由具体科学方法决定。下面的
owner-computes 计划是一种可选策略，不要求所有方法经过同一套分布式计划。
MPI 支持不得使本地 NDArray 运算回退；验收范围与尚未证明的部分见
[ndarray.md](ndarray.md#并行边界与性能验收要求)。

| 对象 | 所有权与调用范围 |
| --- | --- |
| NDArraySpec<R> | Local、准备期借用输入边界；可使用运行期 shape/切块尺寸 |
| NDArrayStorage<T,R> | Collective 构造；拥有 PMR 元数据；本 rank payload 可拥有或显式借用；析构 Local |
| NDArray<T,R> | Local、轻量可复制借用句柄；没有隐式远程索引或全局 data() |
| TileLease<T,R> | Local、只允许已驻留 tile；保护 storage 寿命，view 不得逃逸租约 |
| NDArrayGemmPlan / PhasePlan | Collective 准备/执行；借用 tensor，显式资源一次准备 |
| MapTiles / Fill / Copy / Axpy / Sum / Norm | Collective，同一上下文中按相同顺序调用 |

`NDArrayStorage`、准备好的 GEMM 与 phase plan 不复制/移动。上下文必须比所有这些
对象活得久；Close 在资源仍登记时共同拒绝。持有租约或准备好的计划时，销毁相关
storage 会 fail-fast，避免释放仍在使用的数据。普通借用句柄仍由调用方保证寿命，
这不是任意 raw view 的自动悬空检测。

MPI 数组按每节点一个 rank 分布，节点内 tile/kernel 并行由 OpenMP 执行。
上下文创建时共同检查并拒绝同节点多个 rank；详见 [parallel.md](parallel.md)。

## 显式远程访问

本地和分布式数组共用 shape()/Size()/Bytes()/AsConst()/Conjugate()；查询与复制描述符
不通信。分布式 shape/Size 是全局逻辑尺寸；strides()/data()/Storage()/At() 及普通
本地 reshape/slice/transpose 在分布式描述符上拒绝，不能把它们当成本地连续数据。
LocalTile() 返回租约，其 View() 仍是 NDArray，可交给现有本地核。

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

Open/Close/Sync 仅允许 MPI 初始化线程、OpenMP 区域外；普通 Get/Put 同样遵守
FUNNELED。不自动开启远程窗口，不在析构中偷偷通信；所有窗口必须在 storage 析构前
CloseRemoteAccess。远程写与本地访问必须由 Sync 分隔，重叠的多 rank 写由调用方
避免；没有自动冲突恢复。当前远程 patch 遍历紧凑 tile 布局确定各 owner 偏移，
不维护全局逐 tile 元数据表，不承诺任意极细切块的最优查找复杂度。

## 布局与生成

    NDArrayStorage<double, 2> a(context, allocator, {{7, 5}, {3, 2}});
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
tile 边界由 `NDArraySpec::boundaries` 显式给出。准备期复制边界，因此不借用临时
spec 的元数据。每轴边界从 0 开始、严格递增并到达 shape；零长度轴只有边界 0。
普通张量只分配本地 tiles，空 rank 没有数值 payload；只保存本地 offset 表和
各轴边界，没有展开每 rank 的全局任务表。

Replicated 必须显式指定，每 rank 的完整 backing 都计费；Sum/Norm 按 canonical
rank 0 只计一次。共享 dataset 与 snapshot 的持久布局属于后续存储层，不依赖这些
临时 tensor identity。Shape、边界、Owner 和 tile 坐标查询始终 Local。

Copy/Axpy 要求 shape、边界和 distribution 相同；第一版没有隐式 redistribution。
Copy 为纯赋值，保留 Inf/NaN/有符号零分量，不通过复数乘一复制。Axpy 明确进行
算术。允许逐元素同映射自操作；不承诺任意其他 alias。Norm 先协调 NaN/Inf，再
用全局最大幅值缩放，避免不必要的平方溢出；不承诺跨 rank 数逐位一致。

## 有界 GEMM 与四维复数缩并

    NDArrayGemmPlan<double, 2> gemm(context, allocator,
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

构造函数末尾可选 `NDArrayGemmSchedule`：kStreaming 保留逐个输出 owner 的参考路径，
需要一对 panels；kConcurrentOwners 把每个 rank 的第 r 个输出 tile 组成共同批次。
所有 rank 按同一 owner/fragment 顺序完成传输后，在一次 Execute 中分别计算自己的
输出。每 rank 留存自身的一对 panels，其他 owner 的传输复用一对 staging；多 rank
工作区为两对，不随进程数增长。kAuto 在多 rank 且所有参与者的局部预算都容纳两对
时选并发，否则共同选择 Streaming；不会让各 rank 独立决定不同通信次序。

广播 count 的 byte 上限独立于 panel 上限；不能把 count 分块说成全 tensor packing
已有界。没有 Allgather、默认 root gather 或完整输入缓存。新路径组织计算并发，
仍会重复广播 panels，不声称已减少输入通信量或达到 SUMMA 的通信效率。
输出直接写入 owner tile，Outer 模式按 worker 划分不重叠连续行块，Inner 模式外层
独占并使用同一 BLAS 线程预算。beta=0 不读取旧输出，alpha=0/零 K 不读取输入。

Stats 的 compute_rounds 是 GEMM 派发轮次，local_panels/local_gemm_calls 记录本 rank
有效工作，max_active_owners 是同轮有非空任务的 owner 峰值；不等同于硬件瞬时利用率。
公开 Execute 返回时通信和计算已完成；没有后台请求借用用户数据。
可预检失败保留输出；worker/执行失败可能产生部分结果，调用方必须视该 phase
输出无效。任意网络故障不提供通用恢复保证。
本次并发优化与后续工作包的状态见 [owner_batches.md](owner_batches.md)。

## 顺序 PhasePlan

    using Step = NDArrayPhase<double, 2>;
    PhasePlan<double, 2, 3> phases(context, std::array{
        Step::Fill(c.Handle(), 0.0), Step::Gemm(gemm),
        Step::Copy(c.Handle(), d.Handle())});
    phases.Execute();

固定表记录 Fill、Copy、Axpy、Gemm 的输入/输出与参数，并在执行前精确匹配全部
步骤和 identity。各步骤同步完成后进入下一步，读取者与写入者的 owner 都必须
存活；不提前覆盖同一 kernel 的输入。第一版用于同 dtype、rank 2/4 的明确顺序
操作，未实现动态 DAG、future、closure 迁移、Wick/CSE 或多输入分布式 einsum。

## 统计、运行和当前限制

LocalBytes 是本 rank 数值 backing，MetadataBytes 包含描述符与 PMR capacity。
GEMM Stats 分别记录 panel capacity、rounds、实际本地 pack bytes/time；上下文
记录 compute、payload 通信、协议调用/time 和观测到的最大外层 team。
协议 Allreduce 与 typed payload 调用分开；字节数是逻辑发送/接收，不是 NIC 流量。
MPI/HDF5/BLAS/OpenMP 内部开销和 RSS 单列，不宣称整个进程零 malloc。

当前成熟测试为 `unit_test/utils/ndarray_distributed_test.cpp`：同一源码在四种模式运行，涵盖四种
实/复 dtype、2/3/4 ranks、prime 尺寸/边界残块、空 rank、非均匀/block/cyclic/
replicated 所有权、真实远程 GEMM、四维共轭缩并、稳定 Norm、phase 依赖、准备失败
和执行期上游分配不增加。验证入口 `tmp/infrastructure-b/phase-B2.slurm`。

当前验证入口为 `tmp/owner_batches/topology-build.slurm`（本地构建/测试）和
`topology-three.slurm`（实际 2/3 节点、每节点一个 rank、每 rank 两个 OpenMP worker）。
四节点混合测试脚本保留为 `topology-nodes.slurm`；因可用节点不足，本轮未运行。
`mpi-nodes.py` 先检查分配的节点数，再使用各节点由 srun 捕获的 CPU mask 启动。
旧 `tmp/infrastructure-b/mpi-run.py` / `mpi-rank.py` 是历史同节点多 rank 工具，
不再用于当前正向测试；下文旧同节点结果仅保留为历史调试证据。

基准为 `tmp/infrastructure-b/tensor-bench/`：记录准备/执行/pack/compute/payload/
协议、显式分配、metadata、逻辑数据/工作区、进程 RSS；对照直接本地 GEMM，并
保存行块化前后的同节点配对。这些 B2 性能记录限于单节点；后续存储与 snapshot
已通过两节点功能测试。未测多节点性能扩展；一般 MPI 故障恢复不在范围内，
Parallel HDF5 仍缺真实运行环境。
类型化 HDF5、共享存储与 [ScratchSession](scratch.md) 已实现，见
[storage.md](storage.md)；完整多数组 checkpoint 及安装 SDK 四维缩并示例见
[checkpoint.md](checkpoint.md)。

本轮最终数值/规范验证为 Slurm `257622`（8 核，COMPLETED 0:0）：四模式 CTest
分别 131/139/137/145 项，GCC 和 ASan/UBSan/LSan 各 10 项；2 组 clang-tidy、
6 组 clangd 无项目诊断。44 条启动 affinity 记录显示 rank 0..3 各使用不同的
2 个物理核心，且都在父 srun 允许集合内。测试与源码哈希在 verify-B2-257622/。

配对基准 `257638`（8 核，COMPLETED 0:0）使用 128/256 阶 double/complex<double>、
64 阶 tiles，准备后生成合成数值；每组交替执行三轮 before/after，每轮取 5 次执行
中位数，共 20 组。相同输入/输出/通信次数下，按连续行块而非逐行调用 GEMM，
OpenMP 2 线程提升 1.57–1.88 倍；2/4 ranks × 2 threads 提升 1.21–1.46 倍。
串行和 exclusive InnerBlas 对照为 0.95–1.00 倍；这是该局部修改的测量，
不是对 NumPy 或一般分布式 GEMM 的加速承诺。全部执行期 AutoQC 上游申请为 0。
原始时间/通信/协议/内存记录在 tensor-bench-257638/paired/summary.json；
进程 RSS 包含 vendor/验证开销，rank-sum 分段时间不能当作整体 wall time。

Tensor 与 canonical dataset 的连接为 Dataset::WriteArray / ReadArrayInto：
唯一 owner 流式写入，读取可换成合法的不同 tiling；Shared scope 共同参与。
对应同一合成 GEMM→写盘→重新切块读取源码在 Serial/OpenMP/MPI/hybrid 运行，
不把 rank 分支暴露给算法。RankLocal 使用显式本地块 API，不自动导入全局 NDArray。

NDArrayStorage 与 NDArrayGemmPlan 已补充 Query 和外部 span 绑定，原有 allocator-owning
构造入口继续可用。对齐、预算、别名、ModuleResources 阶段与窗口寿命的边界见
[owner_batches.md](owner_batches.md)。
