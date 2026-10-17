# allocator/ndarray 项目 A 验收（2026-10-16）

依据 `plan/base_tools/01_allocator_ndarray_project.md`、来源索引及执行附件，在现有
实现上完成增量修改。只使用合成矩阵/张量、故障注入和性质测试；没有运行真实量化
工作流，没有实现新的 MPI runtime、分布式 Tensor 或 HDF5。已有显式 MPI helper
作为旧 API 回归保留。没有新增第三方依赖，没有执行 Git 操作。

## 实现及所有权契约

| API | 所有权/寿命 | 工作区、alias 与失败 | 并发 |
| --- | --- | --- | --- |
| Allocator | 两指针借用值；backend/VTable 活得更久 | 结果返回值；零长度不申请；失败保留旧分配 | 由 backend 定义 |
| Buffer | 移动 owner；Clone 显式目标 allocator | 普通 Create 值初始化；覆盖写入口显式；Clone 不先重复清零 | 数据与后端寿命由 owner 管理 |
| FixedBufferAllocator | 借用 byte backing | Mark/Rewind 精确恢复 padding；身份、LIFO、Reset/replay 检查 | 单线程；旧借用/消费者须结束 |
| Arena/Budget | child 来源显式 | 逻辑计数与 Capacity/PeakCapacity 分开；Realloc fallback 同时计旧新两块 | Budget<true> 串行化 child 调用 |
| ModuleMemoryPlan/Resources | 固定值元数据；资源借用冻结 plan/backing | 混合四类型、对齐、顺序半开 phase 复用；显式建立/结束生命周期；无执行增容 | 每个并发请求独立 backing |
| NDArray | 本地非拥有 view；动态元数据也借用 | 安全 stride magnitude/checked arithmetic；普通视图不强制 64B | 元数据保持稳定，源数据按契约只读 |
| Copy/Matmul/LAPACK Into | caller-owned 输出/scratch | Copy 允许同映射自操作；Matmul 和 LAPACK 拒绝输出/输入/scratch 非法重叠；可预检失败先于输出写入 | 后两者继承宿主 BLAS 配置 |
| EinsumPlan | runtime PMR 来源显式；constexpr 元数据按值保存；不可移动 | 通用保守布局或输出绑定准确布局；匹配的 GEMM 零 scratch；不足/布局不符拒绝 | 能力约束的 Serial/Outer/Inner；已有 team 不嵌套 |
| Pack/UnpackRangeInto | 借用 view 和小 buffer | 逻辑 row-major、有界纯赋值；共轭/负 stride；目标非重叠，buffer 不 alias view | 调用方区间/缓冲区互不竞争 |

Matmul 的全部 packing 也复用纯赋值 helper。当前版本先复现了直接 GEMM
得到 `(Inf, Inf)`、旧乘一打包却得到 `(Inf, NaN)` 的差异，再加入回归并修复；
特殊值参考采用同一个 BLAS 后端，覆盖共轭、负 stride 和非零 beta。索引按 affine
区段解码，支持跨区段和 singleton 的有界窗口，未改变 CopyInto 的乘加语义。

初始化、checkpoint 与统计细节见 [allocator.md](allocator.md)，phase 生命周期与预算
见 [memory_plan.md](memory_plan.md)，布局/数值语义见 [ndarray.md](ndarray.md)，后端
能力、宿主声明和线程限制见 [blas.md](blas.md)。这些契约不等于自动追踪 raw span 或
任意宿主线程的生命周期，也不承诺数值后端运行失败的通用事务回滚。

兼容性：既有 Alloc/Create 默认初始化、Buffer 移动所有权、显式 Clone、NDArray
非拥有、LAPACK `_work`、通用 einsum 和冻结路径均保留。新增入口为 additive；更
严格的对齐/线程检查会拒绝以前被接受的不安全配置。Fixed/Arena/TensorMemoryPlan/
EinsumPlan/执行策略对象布局有变化，调用方须统一重新编译，不能跨旧新 ABI 混用。

## 逐项验收

| 编号 | 当前证据 |
| --- | --- |
| A-01 旧 API | 全部既有 unit tests 保留；七种配置通过；旧 core/native SDK 消费者各 2/2 |
| A-02 stride 边界 | 新基线 UBSan 复现 singleton PTRDIFF_MIN；修复后 sanitizer 通过；覆盖 rank0/empty/singleton/negative/zero stride 与算术边界 |
| A-03 零 scratch | 实/复 GEMM，runtime、冻结路径、完整 constexpr、整数标签均预算 0 准备并空 span 执行；重复执行不增加上游计数 |
| A-04 非直接预算 | 负 stride/共轭 packing、每 worker 副本、非连续输出及严格少一字节拒绝；预算搜索包括完整 root 输出绑定决策 |
| A-05 alignment | Bind 检查实际基址+offset；空 slot 不访问；普通 C++ 元素对齐的 NDArray 仍合法 |
| A-06 checkpoint | 100 轮混合 64/256B 对齐、嵌套回滚恢复精确偏移；跨实例、过期、Reset、非 LIFO/replay 拒绝 |
| A-07 失败/Realloc | 第 N 次分配失败；64+96 字节 fallback 在 128 限制失败、160 限制成功；旧数据、ownership 和统计正确 |
| A-08 mixed phases | double/complex/int/byte，跨类型 phase 复用与生命周期；同一 kernel 输入输出同时存活；关闭复用；随机 interval/alignment 性质测试 |
| A-09 bounded pack | 5 元素 buffer 搬运 24 元素；非自逆置换、column-major、负 stride、广播、共轭、Inf/NaN/signed zero、failure preservation |
| A-10 稳态资源 | runtime/compiled einsum 和 100 轮模块 phase 上游申请不增加；没有 SystemAllocator fallback |
| A-11 真实线程 | MKL/locked OpenBLAS 的真实 BLAS 入口 + LLVM OMPT；Serial、Outer、MKL Inner、已有 2 线程 team 和 serialized region；unknown CBLAS 明确声明前拒绝 |
| A-12 constexpr/runtime | 同一构建/执行实现；25 个编译探针验证预期成功/拒绝；module/runtime 与静态 plan 对照 |
| A-13 数值 | 必需的 naive C++ 与数学恒等式对照涵盖实/复数、切片、广播、归约、转置/共轭；配对基准结果 allclose |
| A-14 sanitizer/性能 | ASan/UBSan/LSan、core TSan；准备/执行、workspace/packing、分配次数、元数据/RSS 和环境分开记录 |

最终回归为 Slurm `257402`（cu09，最多 16 核）；TSan 为 `257403`（4 核，顺序
依赖，不与 16 核作业重叠）。生产源、成熟测试和 CMake 模块的 SHA256 与通过记录匹配。
OpenMP ≥3.0 的 build/install/consumer 跟进验证 `257395` 也通过；最终 SDK
头文件与当前源码逐字节一致。

| 配置 | 实际通过 |
| --- | --- |
| Clang 21.1.8 core Release | 121/121 |
| Clang MKL 2025 LP64 + libomp Release | 131/131，包含 MPI 2/4 ranks |
| 相同 native Debug | 131/131 |
| ASan + UBSan + LSan，native 数值/OpenMP、MPI off | 129/129 |
| GCC 13.3.0 core Release | 121/121 |
| OpenBLAS 0.3.34 serial | 128/128 |
| OpenBLAS locked serial + 外层 LLVM OpenMP | 128/128 |
| TSan core allocator/einsum | 68/68；不把未插桩 vendor/OpenMP 算作 TSan 覆盖 |

严格工具：13 组 clang-tidy、23 组 clangd，使用仓库原配置与实际 src 路径；无项目
诊断。`.clang-tidy` 启用检查集合未变，WarningsAsErrors='*'；未新增抑制。仅格式化
改过的 C++ 文件并通过 dry-run。历史阶段曾发现配置下 tmp 快照会被 header 排除，
最终检查全部对实际源码运行，不能用快照 TU 的成功代替 header 覆盖。
另以临时反例验证括号、枚举底层类型、隐式构造三个检查确实报告 error 并返回非零，
日志 `diagnostic-gate.log`；该故意违反规范的生成文件只在 tmp，不属于生产源码。

真实线程观测（请求上限 4，记录真实团队而非只看 Schedule）：

| 后端/模式 | BLAS 上限 | 调用者 team | 观测的活动团队乘积 |
| --- | --- | --- | --- |
| MKL Serial | 1 | 1 | 未启动并行 team |
| MKL Outer | 1 | 4 | 4 |
| MKL Inner | 4 | 1 | 4 |
| OpenBLAS Serial/Inner 偏好降级 | 1 | 1 | 未启动并行 team |
| OpenBLAS Outer | 1 | 4 | 4 |
| 两后端已有 team | 1 | 2 | 2 |
| 两后端 serialized region | 1 | 1 | 1 |

## 测量、复现与边界

初始源码/config/测试快照及 SHA256、API 契约表、新基线/UBSan 复现均保存在
`tmp/infrastructure-a/`。当前源码 diff 由 Python difflib 生成，不依赖 Git。
Slurm 脚本保留各阶段完整命令、环境、退出状态和原始结果。

8 MiB 覆盖写 Create+fill 的五轮中位数从 1.480 ms 降至 0.941 ms（1.57×）。
默认 Create+fill 基本持平；Clone 从 0.756 ms 到 0.768 ms，未确认执行收益，可能
已有编译器清零消除。模块示例的 phase 复用把 backing 144 KiB 降至 128 KiB，
运行时间基本持平；plan 312B、资源描述符 48B，100 轮只申请一次 backing。

额外的 Matmul packing 修复基准为 `pure-pack-257401/`（cu01，Clang 21.1.8、
MKL LP64、单核，8/32/64/256 阶实数及复数矩阵，负 stride 输入和带间隔输出，
修改前/后五轮交替、每轮五个内部样本）。中位数速度比分别为实数
1.224/1.015/0.956/0.958、复数 1.456/1.212/1.129/0.985；数个百分点的下降保留，
不声称所有尺寸提速。最初直接换逐元素解码曾明显退化，最终按 affine 区段处理。

输出绑定把实数 1024 GEMM、64 批 64×64 GEMM、复数 512 GEMM 的临时工作区分别
从 8/2/4 MiB 降到 0，输入/输出不计临时区；packing 路径保留实际需求。零 scratch
仅指 AutoQC 执行工作区，不表示 MKL、OpenBLAS、libomp、系统 malloc 或 RSS 为零。

本轮初期三轮配对中存在数个百分点的运行时间波动，未以空间下降宣称普遍提速。
最终基准额外固定首次触页前的 root 绑定、记录 CPU 和真实预热 team，并交替测量
旧实现/新通用/新绑定各五轮，每轮内部五个样本。当前源码完成两次完整配对：

| 作业 | 新计划 | 1 核 | 4 核 | 16 核 |
| --- | --- | --- | --- | --- |
| 257402 | 通用 | 1.012 | 0.998 | 0.992 |
| 257402 | 输出绑定 | 0.980 | 0.994 | 0.988 |
| 257404 | 通用 | 1.003 | 1.053 | 1.014 |
| 257404 | 输出绑定 | 1.008 | 1.042 | 1.028 |

表中为八个算例的几何平均速度比（旧耗时/新耗时，大于 1 表示快）；全部 root CPU
为 16。输出绑定的单项速度比范围约 0.89–1.29，两次完整配对的平均收益也不稳定，
因此本轮确认的是工作区减少，没有普遍执行加速结论。当前 runtime EinsumPlan 对象
320B，初始为 272B，另计 PMR 元数据。没有固定频率或独占整节点，结果不承诺跨
形状/机器的速度倍数。NumPy/pytblis 本轮未重新横评，旧数据保留为历史。

命令入口（在计算节点执行，最多 16 核）：

```sh
sbatch tmp/infrastructure-a/phase-A6.slurm
sbatch tmp/infrastructure-a/tsan.slurm
sbatch tmp/infrastructure-a/final-artifacts.slurm
```

本次实际顺序提交并监测，未把三个作业同时各自申请核心。手动复现也应保持总预算。

- 基线：`baseline-257217/`，故障复现源 `reproduce.cpp`。
- 最终回归/工具/线程观测：`verify-A6-257402/`。
- TSan：`tsan-257403/`。
- 当前 SDK 合成示例与最终配对：`artifacts-257404/`。
- 最终哈希/配置/保留测试/工具/线程/SDK 审计：`final-audit.json`，可运行
  `python3 tmp/infrastructure-a/final-audit.py 257402 257403 257404`；
  `changes-final.diff` 和 `current-files.json` 提供实际变更与文件清单。
- OpenMP 最低版本的安装消费验证：`package-257395/`。
- 合成源：`module_example.cpp`、`bound_pack_example.cpp`、`sdk-consumer/`、
  `thread-observer/`、`einsum_benchmark.cpp`。
- allocator/phase 原始测量：`verify-A1-A2-257266/allocator-summary.json`、
  `verify-A3-257291/module-summary.json`。

已实现且已验证的是项目 A 必需范围。限制：固定数量 slot 的顺序 phase 规划，非异步
DAG 全局最优布局；非重叠判定为充分条件；受限预算路径搜索最多 8192 候选，不保证
全局可行性证明；动态 view 元数据和 raw 借用寿命仍由调用方保证。未实现的 MPI/HDF5
项目 B、科学方法、GPU/AD 均不属于本次交付。OpenBLAS pthread/OpenMP 库内并行、
未知 vendor 的真实多线程和 macOS/Windows/WASM 运行未验证。
