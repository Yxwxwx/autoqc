# mdgint：AO 积分内核与批处理

独立的 GTO 积分项目，数值实现、矩阵核、SIMD/ISA 分派、构表工具和 CMake 均位于
`src/mdgint/` 内，不依赖 AutoQC 头文件、符号或构建脚本。默认使用 MKL LP64，
可选 OpenBLAS LP64 或仅依赖 xsimd 的 Native 后端。主工具链默认开启独立 Runtime SIMD。
公开 mdgint 命名保持既有约定，是项目命名规则的明确例外。autoqc 适配层要求
`GtoMemoryMode::kAllowExternal`：内部返回容器、线程局部工作区和缓存不属于 autoqc 受控预算。

通过 CMake 子目录集成：

```cmake
add_subdirectory(path/to/mdgint)
target_link_libraries(your_program PRIVATE mdgint::mdgint)
```

```cpp
#include <mdgint.hpp>

int main() {
  const mdgint::Shell a{{0.0, 0.0, 0.0}, 0, {0.7}, {1.0}};
  const mdgint::Shell b{{0.2, 0.1, 0.0}, 0, {1.1}, {1.0}};
  const auto overlap = mdgint::Compute(mdgint::Operator::Overlap, a, b);
  const auto eri = mdgint::Compute(mdgint::Operator::Coulomb, a, b, a, b);
  const auto cart = mdgint::ComputeCart(mdgint::Operator::Coulomb, a, b, a, b);
  const auto spinor = mdgint::ComputeSpinor(
      mdgint::Operator::Coulomb, a, b, a, b);
  const auto precise = mdgint::ComputeSph(
      mdgint::Operator::Coulomb, a, b, a, b,
      {mdgint::Arithmetic::Extended, 1e-18});
  return overlap.empty() || eri.empty() || cart.empty() || spinor.empty() || precise.empty();
}
```

`ComputeCart`、`ComputeSph` 和 `ComputeSpinor` 分别返回 Cartesian、实球谐和
spinor 积分；`Compute` 是 `ComputeSph` 的内联默认入口。各组通过重载接收两个壳层、
四个壳层或 `ShellBatch`，算符统一使用 `Operator`：

| 壳层数 | 空间轨道和 spinor 均支持 | 仅 spinor 支持 |
| --- | --- | --- |
| 2 | `Overlap`、`Kinetic`、`Nuclear`、`ScalarNuclearSS` | `OverlapSS`、`NuclearSS` |
| 4 | `Coulomb` | `CoulombSSLL`、`CoulombSSSS`、`ScalarCoulombSSLL`、`ScalarCoulombSSSS`、`GauntLSLS/LSSL/SLLS/SLSL`、`BreitLSLS/LSSL/SLLS/SLSL` |
| 批量 | `Coulomb` | — |

`Nuclear` 和 `NuclearSS` 的核列表作为第四个参数传入；其他两壳层算符也可传空列表，
再指定 `Accuracy`。`L`/`S` 按 a、b、c、d 的次序表示大/小分量；`S` 为未乘入
`1/(2c)` 的 `sigma.p` 作用。`OverlapSS` 对应两小分量重叠，即大分量动能的两倍。
不支持的算符与重载组合抛出 `std::invalid_argument`。

`ScalarNuclearSS` 为未缩放的 `p.V.p`，核列表与 `NuclearSS` 相同；
`ScalarCoulombSSLL/SSSS` 为小分量 Coulomb 的 spin-free spinor 出口。
前者在 Cartesian 导数上求迹，后两者在 CG 自旋耦合前选择 Pauli 的 I/I 系数，
再复用原有投影；不能对已耦合的 spinor 数组直接取迹代替。
FP64／Extended 均支持一般收缩；Extended 保持内部精度至最终输出转换。
这些出口不包含 RKB 的 `1/(2c)` 因子，也不隐含选择其他后端。

四种磁排列均支持单 quartet 的 FP64／Extended。SLLS／SLSL 借用既有
LSSL／LSLS 数值核，以两对指标同时反转并取共轭恢复原轴顺序；不追加符号或物理缩放。
这两个便利入口同时持有原始和恢复后的两份 complex 输出，适配层计入已知外部 payload；
内部临时量仍按外部内存报告。complex spinor 的 `ShellBatch` 入口仍只接受 Coulomb。

`PreparePauli(op, a, b, c, d, accuracy)` 接受 SSLL、SSSS 及四种 Gaunt/Breit 磁排列，
提供实球谐 4／16 通道的单 quartet 借用计划；`ComputePauli(...)` 是调用同一核心的 vector 便利入口。
输出顺序为 `[component][a][b][c][d]`，最后一轴连续，AO 为 contraction-major。
分量基是 `(iσx,iσy,iσz,I)`，SSSS 分量下标为 `P+4*Q`；不含 `1/(2c)` 的 RKB 因子。

单 primitive、单 contraction 的 Pauli 块复用 GEMM 结果作为累加缓冲，省去一块
输出大小（含对齐）的 scratch；工作区查询已计入该复用，零权重仍写零。
计划的 `Shape()`、`OutputSize()`、`WorkspaceBytes()` 和 `Alignment()` 用于预分配；
`ComputeInto(output, workspace, WriteMode::Assign/Add)` 覆写或累加，空数值结果分别写零或
保持输出。`PauliWorkspaceBytes(op, array<ShellShape,4>, accuracy)` 只按尺寸查询，
不分配数值数组；查询依赖配置的矩阵后端，并非编译期资源保证。
计划固定大小 metadata 另由 `MetadataBytes()` 报告，工作区包含 pair、导数、投影、
累加和补偿缓冲；共享高阶 Boys 表由 `SharedTableBytes()` 单列，不按计划重复计费。
32 MiB 只限制右侧 pair 缓存，不是全部工作区上限。

所有输入及其数组在计划使用期间必须存活且保持不变。容量、对齐、别名和可检查的绑定变化
在写出前拒绝；无法自动识别任意悬空或同址数值修改。并发执行共享只读计划时须分别提供
输出和工作区。准备后该核心不创建自有数值容器；BLAS 内部内存仍属于第三方分配。
新增 ISA 函数表与归档须同步重建。AutoQC worker／RKB Pauli 消费者及下述 batch 接口
已通过 MKL 配置的非 MPI／MPI 配对构建、局部数值／资源检查、真实 Fock/AO2MO 和
mu01 的 1／2 rank 同预算验证；不据此推断其他后端或跨节点扩展性。

`QueryPauliBatch(span<const PreparedPauli>)` 返回 `output_size`、`workspace_bytes`、
`active_tasks`、`issued_lanes` 与 `simd_width`。
`PauliBatchWorkspaceBytes(op, shapes, tasks, accuracy)` 在借用实际 shell 前按尺寸给出保守容量，
包括可能使用的 packet 工作区；不初始化数值缓存。`ComputePauliBatchInto(plans, out, work, mode)`
将各计划的完整输出按调用者次序连接；它不分配新的数值容器。整批容量、绑定和跨任务别名
在首次写出前检查。运行中后端异常可能留下部分结果，此时整批输出无效。
输入可混合 shape、算符或精度，不能打包的组合逐计划调用既有核心；
`simd_width=0` 表示该回退。每个并发调用独立持有输出和工作区。

自动打包目前限于同一算符、单 primitive/单 contraction 的 ssss FP64 批次，至少
12 个非零任务。Runtime 构建使用实测较好的 4 lane；固定 AVX512 构建使用 8 lane。
零系数任务先压实，有限合法 dummy 只填最后一个包。极端指数、系数或坐标保留标量路径。
工作区包含 pair staging、Boys、径向种子、保留层、GEMM、Pauli 合并、lane 索引和 scatter；
描述符借用调用者已有数组，不建立全量映射缓存。固定控制对象和编译器栈帧、只读公式表、
第三方 BLAS 内存不等于这项 scratch 查询；不得据此声称进程零 malloc。
AutoQC 的有序 GTO 任务可组成最多 64 个任务的 packet，描述符、scratch 和 raw 输出均计入
worker 容量，预算不足保留原布局。RKB direct DC 的 SSLL／SSSS 使用有界 worker 队列，
SSSS 缓存命中保留原路径；磁积分的 RKB 消费仍使用既有 complex 路径。
MKL／Native／OpenBLAS 已通过独立数值与模块测试，MKL／Native 也通过独立安装验证。
AutoQC 消费者及实际 MPI 性能验收使用 MKL；尚未验证跨节点扩展。

`Nucleus{center, charge, zeta}` 使用 Bohr 坐标和 Bohr⁻² 的核指数：默认 `zeta=0`
为点核；正有限值表示归一化电荷密度
`rho(r)=charge*(zeta/pi)^(3/2)*exp(-zeta*|r-center|²)`。
该约定与 PySCF `set_nuc_mod` / libcint 相同；核宽度由调用方明确指定，
不隐含选择同位素或经验半径。普通核吸引及 `NuclearSS` 均支持混合点核、高斯核和零电荷源。
负值、NaN、无穷核指数被拒绝。

对于原函数对指数 `p`，有限核使用有效 Hermite 径向指数 `p*zeta/(p+zeta)`
及权重 `sqrt(zeta/(p+zeta))`，原有 `2*pi/p` 前因子不变。
有限核空间积分使用通用 Hermite 收缩，点核保留原有专用路径；小分量复用同一径向表，
不以点核近似替代有限核。宽度换算本身不分配内存；通用收缩仍使用既有返回容器和临时数组，
与模块缓存一起属于外部内存，不承诺零分配执行。
`Nucleus` 新增成员改变了二进制布局，更新头文件时必须重新编译 mdgint，不能链接旧归档。

`ShellBatch` 包含四个只读 `span`：a/b 为逐项配对的 bra 列表，c/d 为逐项配对的 ket
列表。每个列表内的角动量和收缩数必须一致，原函数数可不同。批量输出顺序为
`[ket pair][bra pair][a][b][c][d]`；任一侧为空时返回空结果。

`ComputeCartBatch`、`ComputeSphBatch`、`ComputeSpinorBatch` 接收 `ShellBatchView`。
每轴的 `ShellRange{shells, indices}` 借用原有 shell；`indices` 可乱序、重复，空索引表示
使用整个 `shells`。输入数据与索引在调用期间必须有效且保持只读。索引、角动量、收缩数和
输出容量在进入数值计算前检查。原 `ShellBatch` 入口仍可使用，结果布局一致；描述转换不复制
指数/系数，不增加拥有数据的临时壳层。general contraction 展开和返回值仍可能分配外部内存。
展开时先删除精确零系数；SIMD bra 按有效 primitive pair 长度降序排列，减少长短混排及尾组的
填充计算，再用逆映射恢复原收缩顺序。scalar ket 不排序，长度一致的批次也不创建排序索引。
展开只复制当前收缩列，避免复制随后不使用的其他系数列；数值计算顺序保持不变。
索引和展开缓冲仍属于上述外部临时内存。

积分内核保持单线程；完整分子的 shell pair/quartet 循环由调用层用 OpenMP 并行。
`ShellBatch` 的 SIMD 批处理也在当前线程内执行，不创建工作线程。
公共函数支持并发调用：输入在整个调用期间保持只读，返回结果各自拥有存储。
临时内存池和 spinor 工作区使用 `thread_local`，共享系数缓存通过静态初始化或
`std::call_once` 发布。链接单线程 BLAS，或在启动工作线程前将所用 BLAS 的线程数
设为 1；mdgint 不修改进程级线程配置。例如外层使用 8 个 OpenMP 线程、MKL 作为
BLAS 时设置 `OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE`。
OpenBLAS、BLIS 也应使用单线程构建或对应的线程控制机制，避免内外两层并行。

可用 `cmake --install build/release --prefix /your/prefix` 安装。安装包含公共头文件、
库和 `lib/cmake/mdgint/mdgintTargets.cmake`（具体目录取决于 `GNUInstallDirs`）；
推荐直接 `find_package(mdgint CONFIG REQUIRED)`，配置文件自动查找 Threads、xsimd
以及所选 BLAS 后端。独立构建、测试和安装命令见模块 README。

## 保留的优化

- small-component／磁积分的 Hermite 路径在右侧 pair 缓存中保留指数和、Gaussian
  振幅与相对位移，命中时直接复用，不再重建 E 表。超出容量时按右侧 pair 分片，
  每片准备一次并供全部左侧 pair 使用；只有完整缓存才能借用同壳的左侧系数。
  单个左侧 primitive pair、单行过大和需要完整 ket 补偿求和的分支保留原回退顺序。
  缓存仅在本次调用内存活；32 MiB 启发式阈值包含缓存对象元数据，不包含输出、
  其他中间量、TLS 或 BLAS 容量，也不承诺整个执行零分配或受控内存。
- FP64／BLAS 的 Cartesian-Pauli 路由按提前球谐投影后的实际维数估算缓冲，
  避免把可用的一般收缩快路径误判为超预算。64 MiB 仍仅是路由启发式，
  不包含全部返回值、pair 缓存和外部库容量；Native／Extended 的选择保持原规则。
- 导数轴表按 primitive pair 准备一次，Hermite tile 只读借用这些表；组装核通过
  模板固定 pair mode。FP64／Extended、求和顺序和原有 Kramers 恢复保持不变。
- native 的 0…25 阶 Boys 插值系数在构建期生成，各 ISA 共用只读表；其他阶数沿用运行期
  构表。构表仍只对最高阶求级数，低阶用扩展精度向下递推复用，插值和递推公式不变。
- 四／八通道径向种子在总阶 3…8（八通道另含 2 阶）只插值最高阶，再用既有的正向相加
  向下递推取得其余阶。标量和其他阶数保留原策略；固定表、渐近切换及精度要求不变。
- 跨独立 shell quartet 的 SIMD 批量计算；按工作集和批量大小使用标量或四/八通道。
- 编译期生成 R 递推依赖和投影表；低阶受控展开，高阶保留表驱动循环。
  小 ket 的第一步 Hermite-to-AO 变换复用编译期 gather 索引，避免热循环反复求 Hermite 下标；
  与原有融合分支共用表生成函数，累加顺序不变。索引表是固定角动量的只读常量，不增加动态工作区。
- 最高阶 Hermite 项提前收缩，减少中间矩阵和 Hermite-to-AO 变换。
- FP64 批量内核的标量 pair 准备对同一 Shell 对象、单收缩列的原函数对只计算三角，
  对角权重为 1、非对角为 2；该单收缩分支的 SIMD bra 准备保持原路径。不同对象或不同收缩列不套用乘二。
  容量检查整数溢出；系数保护及非有限结果时重算原路径，保留原本有限的大系数结果。
  重算至多两次尝试，先释放失败的返回值；native PMR 缓存仍可能保留容量，并非受控内存。
- 单侧或双侧含多列收缩的 ssss、单 p、双 p 及单 d quartet 共用原函数计算与 native GEMM 收缩，
  每次最多保留 32 行；删除全零行并缩放列权重，保持 contraction-major AO 顺序。
  单 p 投影只计算常数项与对应轴的一阶 Hermite 项；编译期检查球谐 p 的轴映射。
  低阶核在每个最多 32 行的 ket 面板内共用打包后的 bra 几何与 Hermite 值，
  保持逐元素表达式与 GEMM 累加顺序；额外值使用固定局部存储。
  同一 Shell 对象组成的 s/s 或 p/p pair 只准备 primitive 下三角；非对角权重为
  `ca(l)*cb(r)+ca(r)*cb(l)`，对角只取一次，不把不同 contraction 列误作乘二。
  这只减少内部准备和收缩工作，保持完整 AO 输出；不按地址缓存数值。
  非 s 分支限每侧 64 个逻辑 pair、每壳 4 列收缩及每 pair 128 个原函数对，超出沿用原内核。
  二阶分支还要求至少一个壳层包含多个原函数；全单原函数的小批次沿用原路径。
  `(ps|ps)` 及其排列保留两侧 Hermite 投影和 ket 导数符号，将九个角分量合并为两次
  GEMM；单 d 的五个分量也合并为两次 GEMM，仍按 32 行 K 面板累加。两侧 pair 均不超过两列收缩且 bra 有多个 pair 时，
  保留原有 quartet SIMD；少量列不保证能从共享原函数收缩中获益。
- 各壳 `l≤2`、总阶数 3…8 的多列收缩按原函数复用量和 SIMD 填充开销选择共享路径。
  ket 列先合并到 Hermite 面板，bra 列用 native GEMM 收缩，避免完整原函数 AO 矩阵。
  新临时数组绑定既有 native PMR；进入前检查尺寸、数值范围及临时空间，超限沿用原内核。
  完整 AO 调度只在直接 s8 写出时启用，s1/s4 和普通部分积分保留原调度。
  同一 Shell 的非对角原函数权重合并两列乘积；不缓存输入数值，不增加对称重数。
- 小矩阵使用固定尺寸内核，选定形状将 R gather 与 GEMM 融合；其他形状使用通用 BLAS。
- `MDGINT_MKL_JIT=ON` 可在 MKL 后端为 NativeMD4 的小型 Transform1 GEMM
  准备并复用 JIT 代码。当前为待完成端到端验收的 opt-in；默认关闭。
  只考虑不超过 128 Ki 次 scalar multiply-add 的既有 GEMM 分支，保留 fused/native
  快路径与较大 CBLAS 核。固定形状在 primitive 循环前准备，句柄由进程寿命的 RAII
  对象持有，全部 ISA 合计最多 128 个；容量满、生成失败或 `MKL_NO_JIT` 沿用 CBLAS。
  MKL 代码和内部申请属于外部内存，句柄数量上界不是精确字节预算；首次创建计入准备成本。
  OpenBLAS/Native 与普通 `BlasGemm`、Pauli `ComputeInto` 不自动创建 JIT 代码。
- 实球谐 SIMD 的第一步投影在 bra 总角动量不超过 8、ket 为 2/3 时，按 Cartesian
  单项式支持集在编译期删除恒零项，保持剩余项的累加顺序。标量、Cartesian 和其他阶数
  保留原分支；不增加数值阈值、原函数缓存或 quartet 对称重数。
- 最终 Hermite→AO 常量投影在 Clang 下显式完全展开，编译期删除零系数；
  使用实际循环边界，兼容较大的 Cartesian pair，不增加映射表或运行期分支。
- Runtime 在 AVX512、FP64、单 quartet/单原函数/单收缩且总角动量至少 10 时，
  MKL/OpenBLAS 复用既有标量 GEMM 路线；保留 i⁴ 球谐专用核与 Native 原调度。
  必要时交换 bra/ket 后恢复原输出顺序，不改变积分定义或阈值。
  `CoulombOutputBufferCount(shapes, accuracy)` 给出此时同时存活的返回向量数（1 或 2）；
  pair/R、投影、BLAS、保留池容量另计，不能把该查询当作完整工作区上界。
  它只计费；实际构造与计算仍负责拒绝非法 shell 输入。
- 分离原函数对准备与积分内核，复用线程局部 PMR 存储；每次按输入重算 pair 数值。
  32 MiB 是部分局部缓存策略的阈值，不是全部 FP64 工作区、池容量或进程 RSS 上界。
- 高阶补偿递推、核吸引批量收缩、s/p 伙伴的调和变换，以及 spinor 的 Kramers 对称性。

生产代码按数值职责组织，`kernels.hpp` 提供独立的矩阵/SIMD 辅助，
`blas.cpp` 绑定 MKL/OpenBLAS，切换这两个后端不重编积分递推对象：
`boys` 管理 Boys 函数，`core` 管理公共数值工具，`gto`/`basis` 管理 GTO 积分与原函数对，
`one` 管理单电子积分，`spinor` 管理相对论投影，`mdgint.hpp`/`.cpp` 提供公共接口及分派。
MKL JIT 由 `MDGINT_MKL_JIT` 显式启用，默认关闭。

## 精度和部署

FP64 使用固定 Boys 插值表和渐近切换，Extended 使用扩展精度递推/级数；
`boys_tolerance` 约束扩展精度级数的相对余项，不是整个积分的总误差保证。
高角动量、近中心及异号收缩会放大消减误差，应按实际问题验证 Extended。

项目构建选择 `AUTOQC_MD_ISA=Portable|AVX2|AVX512|Runtime`。Runtime 由 mdgint 自行检测 CPU/OS 支持，
用独立对象隔离各 ISA，入口选择函数表，内部递推不重复分派；不需要 AutoQC SIMD 组件。
多版本增加编译和库体积，固定 ISA 适合已知硬件。无需 `-march=native` 或全局 fast-math。

原生构建用项目编译器构建 `mdgint_boys_codegen`，生成数据只保存在构建目录中；数值执行
不读取表文件。交叉编译须用 `MDGINT_BOYS_CODEGEN` 指定已用固定工具链编译的主机程序。
只读表负载为 1,364,480 字节，各 worker 不复制它；它不属于 allocator 的动态工作区。

归一化、AO 顺序和未缩放 RKB/Gaunt/Breit 约定见 [积分接口](gto-integrals.md)。
AutoQC 的可选 `schwarz_cutoff` 在 `GtoPlan` 层筛选，默认关闭；它不是 mdgint 原生
primitive 截断，也不用于 spinor/Breit。构表费用及数值裕量见同一接口文档。
独立模块测试位于 `src/mdgint/unit_test/mdgint_test.cpp`，AutoQC 侧集成测试保留在
`unit_test/mol/mole_test.cpp`。本次解耦的构建／数值／性能证据保存在
`tmp/mdgint-standalone-20261108/`。

以下为解耦前的历史性能记录，不代表本次独立项目已复现全部历史测试。
性能及外部参考驱动位于 `tmp/`。
冻结的 shell-block 对照覆盖 `l=0…6`、1/9 个 bra pair、1/2 个原函数及异号收缩，
另有紧／弥散指数、近重合和远中心，共 36 组；FP64、Extended 与 PySCF 均通过固定
精度检查。该测试是单核部分积分批量，不能代替完整 AO 三种布局的性能结论。
当前库已重新完成全部 36 组、各 7 轮交替对照，无超过 5% 的回退；逐例结果见
[`shell-block 报告`](../tmp/md-coulomb-20261021/boys-final-shell-report.md)。
当前 Runtime 构建通过 32 项 GTO 测试；gather 索引此前用独立枚举检查 54 张表、
62,370 个条目，通过 ASan/UBSan。此前公开批量接口的 57 个算例各做 7 轮交替对照，
通过 Extended 精度检查，未发现超过 5% 的回退；局部加速不能替代完整 AO 测量。
AutoQC 的实球谐 FP64 s8 可直接从 native 返回值写入最终三角，跳过 worker 中间拷贝，
保留整批有限值检查与 canonical 所有权，不改变 mdgint 数值内核。该路径不再分配
无用的 worker 数值缓冲或构造 NDArray 视图；真实目标在 worker 分配前检查，生成的
每块 shape 与绑定的 AO 范围核对。引擎和 worker 控制存储仍由显式 allocator 计费。
最高阶 Boys 种子复用后，mu01 单核、7 轮交替对照的完整 H2O/aug-cc-pVDZ s8 从
13.185 降至 13.089 ms，PySCF 2.9 为 14.609 ms；双方均计入新输出分配和执行，
AutoQC 另含计划构造，不含分子／上下文构建。首次调用为 15.433 → 15.127 ms，
PySCF 为 15.812 ms；无预分配、预热或系统缓存清空。
N2/CO2 s8 分别从 6.511/24.256 降至 6.446/23.962 ms。本轮核心五例三格式的
完整调用耗时几何平均各降低约 0.8%，Boys 微基准的局部收益另列。
当前 32 项 GTO 测试、三种 Runtime ISA 下的 7560 个低阶、7128 个高阶及 3888 个
单收缩配置，以及 147 组预热和 147 组首次调用完整输出均通过；完整输出对 PySCF
最大绝对误差为 7.11e-14，新旧输出最大差为 4.44e-16。
核心五例默认 API 相对 PySCF 的速度比几何平均为 s1 5.26、s4 1.95、s8 1.57；
两端默认筛选不同，不能推断等工作量内核速度。两类完整接口均无超过 5% 的回退标记。
H2O s8 尚未达到 1.5 倍目标，仍需降低约 25.6% 耗时；远距离 He2 为 1.310 vs 0.252 ms。
六组分配诊断的 C++ 请求和受控 worker 峰值均与改前相同；完整／去收缩 H2O 的 s8
worker 受控峰值为 42,880／5,824 字节；native 池、返回值和第三方内存仍另计。
本轮全部 ISA 的代码段合计减少 122,668 字节，只读数据增加 24 字节，可写数据和 TLS
不变；完整归档增加 312,016 字节。此前 bra 复用的固定局部数组最多 2880 字节，
不含编译器 spill，本轮不新增动态数值缓冲。
逐例耗时、离散程度、资源和命令见
[`boys-downward-native-report.md`](../tmp/md-coulomb-20261021/boys-downward-native-report.md)。
阶段验收、准备／内存表和剩余限制见
[`汇总报告`](../tmp/md-coulomb-20261021/coulomb-final-report.md)。
此前 bra 面板复用的结果见 `tmp/md-coulomb-20261021/low-packet-native-report.md`；
该旧表的 PySCF 预热列复用输出，本轮完整接口列已统一使用双方新输出计时。
此前高阶原函数共享与恒零项优化分别见 `tmp/md-coulomb-20261021/higher-production-report.md`
和 `structural-prefix-report.md`；其中合成 f/i 壳层结果不代表新测的高角动量 PySCF 加速。
此前单侧收缩试验的 NH3 s1 首轮约慢 16%，专项复测未复现，原因未定；记录见
`tmp/md-coulomb-20261021/one-sided-trial-report.md`。低阶 PMR 数组试验因完整接口无净收益
已撤回，含不利结果的记录保留在 `tmp/md-coulomb-20261021/general-scratch-report.md`。
构建期 Boys 表已通过完整 Runtime 重建和 23 项 GTO 测试；170,560 个系数与原构表
逐位一致，294 组预热完整输出对照及 294 组冷调用对照均通过数值检查。
