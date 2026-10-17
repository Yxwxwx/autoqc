# ndarray：本地视图、工作区与显式通信

`src/utils/ndarray.hpp` 单文件实现本地视图和 MPI 分布式数组；两者都是同一个
`NDArray<T, Rank>`，没有独立 Tensor 类或 tensor.hpp。数值后端通过 blas.hpp /
lapack.hpp 封装；parallel.hpp 提供 Runtime/ExecutionContext，不反向包含数组头文件。
链接 autoqc::core 不要求 MPI、OpenMP、BLAS/LAPACK 或 HDF5，普通本地操作不会通信。
本地 payload 由调用方 Buffer、arena 等资源持有；分布式 payload/元数据由显式
allocator 构造的 NDArrayStorage 持有，Handle() 返回同一个 NDArray 类型的借用描述符。

固定 rank 的分布式数组支持 float/double 及两种对应复数、block/cyclic/replicated
分布和非均匀 tile。本地任意 dtype/stride 的视图能力保留；动态 rank 的分布式
描述符与任意多输入分布式 einsum 尚未实现。分布式 GEMM 的准备/执行接口及存储
桥接见 [tensor.md](tensor.md)。下面较早的验收记录按其当时范围保留。

## 并行边界与性能验收要求

`ndarray.hpp` 优先服务本地数组和节点内 OpenMP 运算。MPI 是显式可选能力，
用于跨节点；具体科学方法决定数据分布、通信顺序与计算调度。现有
`NDArrayGemmPlan` 是可选的通用策略，不是普通 `MatmulInto` / `EinsumPlan`
或方法实现的必经路径。方法可复用本地视图、数值核和显式通信设施。

支持 MPI 不得造成本地 NDArray 性能回退，包括启用 MPI 编译但只执行本地运算的
情形。本地热循环不得引入 MPI 调用、通信同步或分布式资源分配；分布式状态检查
应在运算入口完成，不能依赖未经验证的编译器优化来宣称没有额外开销。

验收须与引入分布式支持前的本地基线逐项比较，固定硬件、编译器、数值后端和
1/4/16 线程配置，覆盖描述符构造/复制、索引、切片、实复数 pack/copy、GEMM
与 einsum 的规划和执行。分别记录耗时、描述符大小及内存占用；对波动项重复
配对测量，不能用总体平均值掩盖可重复的单项回退，也不能以跨节点加速抵偿。

这是验收要求，并非当前实现已全部满足的结论。现有描述符增加了分布式状态指针，
本地访问入口增加了状态检查；既有本地 einsum 平均性能持平的记录不足以证明
上述全部路径无回退，详见 [owner_batches.md](owner_batches.md)。

## 视图与执行

`NDArray<T, Rank>` 借用元素存储；固定 rank 的 shape/stride 按值保存，动态 rank 的元数据也借用调用方存储。stride 以元素为单位，可以为负，构造时校验可访问范围。复制视图不复制元素，不延长元素或动态元数据的寿命。

可写到只读视图的转换使用 `AsConst()` 或显式构造
`NDArray<const T, Rank>(view)`；不再允许隐式转换。普通同类型视图复制不受影响。

`TransposeView` 置换指标，`Conjugate` 返回带共轭读取语义的只读视图，`Adjoint` 同时转置和共轭。`data()` 始终指向原始存储，不能将其当作已经共轭的数组。输出必须具有可验证的非重叠布局；广播的重复存储不作为普通可写输出。

`CopyInto`、`MatmulInto`、`EinsumPlan::Execute` 使用调用方输出；后两者的工作区分别由 `MatmulWorkspace`、`WorkspaceElements` 查询。Matmul 和 einsum 实现 `output = alpha * result + beta * output`，`beta=0` 不读取旧输出。输入与输出的非受支持重叠会提前拒绝，不能默认任意原地计算都安全。

`EinsumPlan<T>` 用显式 `Allocator` 保存规划元数据；执行期间借用输入、输出、工作区，不向上游申请数值临时内存。后端已确认并发安全时，同一个只读 plan 可用于独立输出和工作区的并发调用。`TensorMemoryPlan<T, Slots>` 在编译期或运行期计算对齐偏移，随后用调用方 allocator 一次分配 backing；运行期 basis 信息尚不属于该设施。

`TensorMemoryPlan::Add` 默认要求 `max(64, alignof(T))`，也可显式指定每个 slot
的 alignment，至少提升至 alignof(T)；Allocate 使用所有 slot 的最大要求。
`Bind` 检查非空 slot 的实际地址满足其声明的对齐，
offset 对齐不能替代基址对齐；容量/slot 不合法为 kBounds，强化对齐不满足为 kWorkspace。
空 slot 不访问元素、无强化对齐要求；普通 NDArray 仍只要求 C++ 元素合法对齐。
singleton 和空轴不参与非重叠判定，极端 stride 不取有符号绝对值；
长度 ≤1 的切片轴使用零 stride，避免无意义的步长乘法溢出。

## 输出绑定与准确工作区

`EinsumPlan` 构造函数增加最后一个可选 `output_strides` 参数，默认不绑定，保留通用
计划的保守工作区。绑定参数仅描述输出布局；shape 从表达式/输入尺寸推导，Prepare
会复制 stride 元数据，计划不借用传入 span、不拥有输出。数据地址与 origin 可在执行
时重新绑定。所有执行仍检查输入布局、输出形状及 alias。

    auto strides = output.strides();
    autoqc::EinsumPlan<double> plan(allocator, "ik,kj->ij", inputs,
        0, autoqc::EinsumOptimize::kAuto, {}, strides);
    // 输入和输出均可直接映射 BLAS、无 packing 时：
    // plan.WorkspaceElements() == 0
    plan.Execute(inputs, output, {});

绑定布局参与路径的预算恢复搜索和中间量存活布局：只有能够直接写最终输出的完整
root 节点才不分配临时结果；它所依赖的中间量和每个 worker 的 packing 仍同时计入。
这不是从通用工作区简单减掉最终结果大小。`PackingBytes()` 报告当前调度所需的最大
packing 区（包含 worker 副本），已经包含在 WorkspaceBytes 中，不能再次相加。
WorkspaceElements 的单位为 T 元素，WorkspaceBytes/PackingBytes 的单位为字节。

`MakeEinsumPlan` 的最后一个参数也接受输出 stride，用于冻结的编译期路径：

    constexpr auto path = autoqc::MakeEinsumPath<double>("ik,kj->ij",
        std::array<std::size_t, 2>{2, 3}, std::array<std::size_t, 2>{3, 2});
    constexpr auto plan = autoqc::MakeEinsumPlan(path, {}, 0, {}, {},
        std::array<std::ptrdiff_t, 2>{2, 1});
    static_assert(plan.WorkspaceBytes() == 0);

运行期冻结路径的构造函数同样支持绑定；冻结路径不因预算不足重新排序。普通运行期
计划可以在已有有界搜索内选择另一个合法的收缩/操作数顺序。准确指给定路径与执行
策略的实际工作区，不承诺任意 tensor network 的全局最小空间。

执行输出 stride 与声明不一致时抛 kLayout，必须重新 Prepare；不静默申请额外空间。
rank-0 输出使用显式的空 `std::span<const std::ptrdiff_t>{}` 表示已绑定；默认的
`std::nullopt` 表示未绑定。空输出的绑定计划不执行数值节点、需要零临时工作区。
alpha/beta、共轭、单输入、零 K、转置和负 stride 保留既有语义；非直接布局需要真实
中间结果，packing 必须满足预算。beta=0 不读旧输出。输出与输入/使用的 scratch 必须
分离。后端确认允许并发调用时，同一个只读计划可并发用于独立的输出和工作区。
后端能力和线程预算契约见 [blas.md](blas.md)。

## 有界 pack/unpack

`PackRangeInto(source, first, packed)` 与 `UnpackRangeInto(packed, first, output)`
处理逻辑 row-major 区间 `[first, first + packed.size())`，独立于物理布局，不申请
工作区。调用方可用远小于 tensor 的缓冲区多轮搬运，支持 column-major、非连续、
负 stride、广播只读输入和只读共轭。类型必须与 view 的 ValueType 一致。

    for (std::size_t first = 0; first < source.Size(); first += buffer.size()) {
      auto block = std::span(buffer).first(
          std::min(buffer.size(), source.Size() - first));
      autoqc::PackRangeInto(source, first, block);
      autoqc::UnpackRangeInto(block, first, output);
    }

普通 pack 是取值/赋值，不走 CopyInto 的复数乘加。无共轭时保持分量值，包括 Inf、
NaN 和有符号零；共轭按逻辑 view 翻转虚部分量。不同平台的任意 NaN payload 不作
保证。非自逆 permutation 按同一逻辑次序解包，不能把原 permutation 再应用一次
当作逆置换。

MatmulInto 的输入打包、非零 beta 的旧输出打包和结果解包复用这些入口，避免
复数“乘一复制”改变分量。按 affine 连续区段解码索引，也支持区段中间开始或结束的
小 buffer；不为每个元素重复解码。特殊值测试与同一 BLAS 后端直接调用对照，
不承诺不同后端的非有限值算术结果一致。

pack 缓冲区不得与源物理范围重叠；unpack 缓冲区不得与目标物理范围重叠，目标必须
可写且通过非重叠充分条件。这里不提供原地搬运；需要原地逐元素缩放的现有 CopyInto
仍按它自己的 alias 规则工作。空区间可位于 Size()，越界/重叠在任何写入前拒绝。
这些 helper 不调用 MPI/HDF5，也不做 dtype 自动转换。

合成示例位于 `tmp/infrastructure-a/bound_pack_example.cpp`。新增输出 stride 元数据
会改变 EinsumPlan 对象布局；混用头文件的调用方须统一重新编译。

`EinsumExecutionPolicy` 指定最大线程数和 Auto / Serial / Batch / Gemm 策略。Gemm 调度下，至少 256 KiB 的单个打包操作也使用该步的线程预算，打包结束后才进入 GEMM；Batch worker 内的打包保持串行。已有 OpenMP 团队内调用时不另建团队。调度成本和打包阈值是启发式，并非所有 CPU 上的最优配置。末级收缩的两个操作数原本都需打包且输出轴仍按 batch/M/N 分组时，可在各组内调整打包顺序，直接写入匹配的输出布局，省去最后的重排；非匹配输出仍走通用复制；通用计划保留工作区上界，输出绑定计划按声明的布局准备准确工作区。

最终布局复制达到 256 KiB 时也可按连续行块并行，使用执行策略的最大线程预算；Serial 策略或已有 OpenMP 团队内调用仍串行。`Schedule()` 描述收缩步骤，最终复制是其后的独立阶段。该复制复用普通 `CopyInto` 的元素循环，支持共轭读取、负 stride 和 alpha/beta，无额外数值临时区。

## 编译期路径规划

表达式和各输入 shape 均为常量时，`MakeEinsumPath<T>` 在 C++20 常量求值中解析标签并执行 DP 优化，返回由固定数组组成的值，不申请运行期内存：

```cpp
constexpr std::array<std::size_t, 2> a{4, 2}, b{2, 2}, c{2, 10}, d{10, 4};
constexpr auto path = autoqc::MakeEinsumPath<double>("ab,bc,cd,de->ae", a, b, c, d);
static_assert(path.operations == 256);
// inputs 是实际数据的 const views，shape 必须分别与 a/b/c/d 完全一致。
autoqc::EinsumPlan<double> plan(allocator, path, inputs, workspace_limit,
                               {16, autoqc::EinsumThreading::kAuto});
```

支持不同输入 rank、显式/隐式输出、重复标签对角、单目归约、广播、ellipsis 和空标签标量（如 `->`）；不支持标量省略号写法。无效标签、尺寸冲突等静态错误在编译时拒绝；运行期变量不能传给这个 `consteval` 入口。静态路径与运行期路径共用解析、尺寸校验、对角/广播规范化、预归约及 DP 实现，目标仍为 FLOP 最小、峰值中间量作为同成本时的比较项，复杂度随输入数指数增长，上限为 12 个输入。较大表达式还受编译器 constexpr 步数/内存限制，应按需要调整编译设置或选择运行期规划。

`StaticEinsumPath` 自己保存 shape、整数标签、输出次序、收缩次序和 FLOP 估计。`EinsumPlan` 从它复制元数据，检查实际 shape，省去运行期字符串解析和路径搜索；源路径无需活到执行结束。实际 stride、共轭属性、打包、工作区放置和线程预算仍在构造 plan 时检查和处理。同一静态路径可适配不同合法 stride/共轭视图。

静态路径是冻结次序：物理布局所需工作区超过预算时直接报错，不重新进行运行期备用搜索。形状来自运行期基组等信息时，使用原来的字符串/整数标签构造入口，规划一次并复用 plan。编译期路径不会自动减少已经预规划执行的 GEMM 次数或 FLOP，规划收益与数值执行收益分别测量。

路径值本身的空间为 `sizeof(path)`，可以位于调用方栈或只读常量区，不计入 plan 的 PMR 分配统计。实际 plan 仍有显式资源绑定的元数据和数值工作区，编译期规划不等于这些运行期对象不占内存。

### 完整计划在编译期构建

`MakeEinsumPlan(path, execution, workspace_limit, strides, conjugated, output_strides)` 进一步在常量求值中生成整个计划：对角/广播和预归约、各步 GEMM 的尺寸与转置属性、打包轴、工作区偏移与复用、输出次序及线程调度。它只接收尺寸与执行元数据，不接收 AO 积分、系数或数据指针。执行与运行期 plan 共用代码，数值仍在运行期通过 BLAS 计算。

```cpp
#include "utils/ndarray.hpp"

constexpr std::size_t nao = 8;
inline constexpr auto ao_path = autoqc::MakeEinsumPath<double>(
    "mi,na,mnkl,kj,lb->iajb", std::array<std::size_t, 2>{nao, nao},
    std::array<std::size_t, 2>{nao, nao},
    std::array<std::size_t, 4>{nao, nao, nao, nao},
    std::array<std::size_t, 2>{nao, nao},
    std::array<std::size_t, 2>{nao, nao});
inline constexpr auto ao_plan = autoqc::MakeEinsumPlan(
    ao_path, {16, autoqc::EinsumThreading::kAuto});
static_assert(ao_plan.Steps() == 4);
static_assert(ao_plan.WorkspaceBytes() == 98304);

// 此函数运行时才获得真正的 AO 积分、系数、输出和显式分配的工作区。
void ContractAo(std::span<const autoqc::NDArray<const double>> inputs,
                autoqc::NDArray<double, 4> output,
                std::span<double> workspace) {
  ao_plan.Execute(inputs, output, workspace);
}
```

所有参与收缩的维度都须已知：固定 `nao` 适用于这里的完整方阵 AO→MO；若 `nmo`、占据数、批次数或切片尺寸仍是运行期变量，不能仅凭 `nao` 编译整个计划。运行期读取基组文件得到的 `const` 尺寸也不自动成为常量表达式；真实应用需将固定的分子/基组尺寸作为编译输入，或继续使用运行期规划。本入口不实现基组解析或计算 AO 数值。

默认输入布局为行主序连续、无共轭。可通过长度为全部输入 rank 之和的扁平 `strides` 数组，以及逐输入的 `conjugated` 数组，在编译期指定其他布局；原点/地址和值仍由运行期视图提供。执行检查实际 shape、stride、共轭标志、存储范围、别名和工作区，预检失败不写输出。相同布局的数据可反复重绑定；布局变化时应选择另一编译计划或使用运行期入口。输出沿用现有直接写入或布局复制的执行契约。

返回值类型为 `EinsumPlan<T, N, Axes>`，建议通过 `auto` 使用。固定计划只能由常量求值构造，所有元数据保存在定长数组中，没有运行期 plan 上游分配；原来的 `EinsumPlan<T>` 继续使用显式 allocator。推荐 namespace `inline constexpr` 或函数内 `static constexpr` 复用常量计划，避免每次调用物化自动存储期的大型元数据对象。数值数据和工作区仍须由调用方显式持有并处理分配失败；供应商内部分配不在此承诺内。

工作区预算与线程策略也在编译期冻结，预算不够、非法线程数或 BLAS 整数越界会导致编译失败。运行期线程预算可通过选择多个已编译变体适配；已有 OpenMP 团队内仍使用原有串行保护。常量计划的字节数应按 `sizeof(ao_plan)` 单独计入静态元数据，不能把 PMR 分配为零解释为总内存为零。构造复杂度取决于输入数与 rank，不需要对 `nao^4` 个 AO 数值进行常量求值；DP 的 12 输入上限和编译器 constexpr 预算仍适用。

## 连续复制与 experimental SIMD

`CopyInto` 合并源和目标都可按同一仿射步长访问的连续内层维度，减少逻辑坐标解码。并行最终复制的分段边界若不对齐于合并后的范围，使用原来的末轴行宽，避免越过线程负责的区间；正负 stride 均保持原有语义。

C++20 下可选使用 `<experimental/simd>` 中的 `std::experimental::fixed_size_simd`。当前快路径针对 complex float/double、`alpha=1`、`beta=0`、源/目标末轴步长均为 1 的复制，可融合共轭读取。每组处理 8 个实数 lane，即 4 个复数，使用元素对齐加载，不要求额外 64 字节对齐。

只有所有分量均为正常、非零浮点数的组才直接向量复制。遇到零（含负零）、次正规数、Inf 或 NaN 时，剩余部分保留原来的复数乘法语义；这包括乘以复数 1 时的特殊值处理。尾部也执行原来的标量循环，没有使用 fast-math、近似运算或改变归约顺序。固定 SIMD 值使用寄存器/小型栈对象，不增加上游动态分配或数值工作区。

标准库没有该实验头时使用标量回退；也可以定义 `AUTOQC_DISABLE_EXPERIMENTAL_SIMD` 禁用手动 SIMD 以做对照。CPU 指令由编译器目标决定，默认构建不额外要求 AVX/AVX-512 或 `-march=native`。GEMM 仍通过 BLAS 后端执行。打包中的共轭/普通复制已做编译期分支特化；手动 SIMD 打包和通用复数缩放的原型因没有端到端收益而未保留。

## Einsum 的工作区预算

`EinsumPlan` 的 `workspace_limit` 以字节为单位，只约束执行工作区；输入/输出、规划元数据及数值后端内部内存分别计量。默认按 FLOP 选择路径，工作区查询包含中间结果、布局转换和每个并行 worker 的打包区。未绑定输出的通用计划保留适用于不同输出布局的上界，即使某次执行能直接写输出，也不临时放宽预算；绑定计划使用上文的准确布局，两者均不在执行期申请更多内存。

Auto / DynamicProgramming 的通常路径超过预算时，尝试其他收缩次序及左右操作数方向，复用实际的布局分析与工作区放置计算。以不超过预算为约束，在已搜索的可行路径中选择 FLOP 较少者；找到路径后再按剩余空间选择线程调度。Greedy 保持单一路径行为。

备用搜索只针对不超过 12 个输入，最多尝试 8192 个候选扩展，避免规划时间失控。它不是全局最优可行性证明；预算错误也可能表示有限搜索未找到路径。单独指标的预归约仍在二元收缩前执行。没有隐式切片重算、溢出到磁盘或修改用户输出布局。

例如 `(2×3)(3×32)(32×8)`：默认路径需要 80 个 double 工作区元素、1408 FLOP；40 元素预算下选择另一条路径，使用 1632 FLOP。复数输入、负 stride 和共轭引起的打包也计入预算。调用者可以先建立计划，检查其 `WorkspaceBytes()` / `Operations()`，再决定是否执行。

## LAPACK

支持 `double`、`std::complex<double>`。查询返回的 `LapackWorkspaceSize` 分别统计 `T`、`double`、`int` 的**元素数**；调用者分配三段互不重叠且不与输入/输出重叠的存储，再传 `LapackWorkspace<T>{scalar, real, integer}`。

| 查询 / 执行 | 数学约定 |
| --- | --- |
| `EighWorkspace<T>(n)` / `EighInto(a, values, vectors, work)` | 对称/Hermitian 矩阵；只读下三角，忽略复数对角元虚部；本征值升序，列为本征向量。 |
| `SvdWorkspace<T>(m,n)` / `SvdInto(a, values, u, vh, work)` | 经济型 SVD：`A = U diag(S) Vh`，`r=min(m,n)`；U 为 m×r，Vh 为 r×n，S 降序。复数 Vh 为共轭转置。 |
| `SolveWorkspace<T>(n,nrhs)` / `SolveInto(a,b,x,work)` | 方阵线性系统 AX=B，多 RHS，X 为 n×nrhs。 |
| `LeastSquaresWorkspace<T>(m,n,nrhs)` / `LeastSquaresInto(a,b,x,values,work,cutoff)` | 最小范数最小二乘；返回 `{info, rank}`，同时输出奇异值。支持欠定与秩亏。 |

本征分解、SVD、最小二乘查询默认使用后端推荐工作区；末尾传 `false` 可查询算法所需的最小工作区。执行不再次查询后端，不经 LAPACKE 高层分配或行主序转换入口；显式打包处理调用方布局。供应商内部缓冲属于外部内存，不能算作已由 autoqc allocator 控制。

最小二乘默认相对阈值为 `epsilon * max(m,n)`；`cutoff=0` 或 `cutoff>=1` 延续 wick_qc 约定，使用 `epsilon/2`。`s <= cutoff * s_max` 的奇异值丢弃；负值和非有限阈值拒绝。

这些操作保持输入不变；工作区和输出预检失败抛 `ArrayError`，不提交输出。数值后端返回非零 `info` 时也不提交结果；`SolveInto` 的正 `info` 表示奇异主元。空尺寸支持正常返回。core 没有自制 LAPACK 替代实现：非空最优工作区查询缺失后端时报错，低层调用返回 `kLapackUnavailable`。

## 可选 MPI

配置 `AUTOQC_ENABLE_MPI=ON`，链接 `autoqc::native` 后启用 `AUTOQC_USE_MPI`。MPI 支持是明确调用的同步通信入口，不改变普通视图、局部核或查询的行为；没有分布式 owning Tensor 或隐式 gather。

```cpp
autoqc::MpiArrayContext context(comm);  // 借用调用者的 intracommunicator。
// 所有 rank 在初始化 MPI 的线程上，按相同顺序调用：
context.Require(preparation_succeeded);  // 例如各 rank 的显式分配结果。
autoqc::MpiBroadcastInto(context, values, communication_workspace, root);
autoqc::MpiAllreduceSumInto(context, local, global, communication_workspace);
```

- 在 `MPI_Init_thread` 之后、所有参与 rank 的初始化线程上共同构造 context；每节点仅一个 rank，节点内并行使用 OpenMP，违规拓扑共同拒绝。通信器和 MPI 必须存活到所有调用结束。context 不初始化/终止 MPI，不复制/释放通信器，不改通信器错误处理器。Rank/Size 查询只读本地缓存。
- 目前支持 float/double 及对应复数。广播覆盖每个 rank 的逻辑数组；归约将各 rank 的相同逻辑位置求和并覆盖每个 rank 的输出，允许输入/输出原地重叠。跨 rank 可使用不同 stride，但形状和类型必须相同。
- 通信工作区为输出元素数个 T，与输入、输出、借用的 shape/stride 均不重叠。先按逻辑行主序打包，再通信和提交；计数按 MPI `int` 上限分块。没有未完成 request 或借用越过返回点。
- 数据通信前共同检查工作区、形状、类型、操作与 root；单个 rank 的预检错误让所有参与 rank 抛出异常并保留输出。构造视图和分配发生在入口之前，调用方需捕获自己的准备失败，然后共同调用 `Require`；本接口不能协调未进入集体调用的 rank。
- context 拒绝从其他线程进入通信。使用 `MPI_THREAD_FUNNELED`，先完成 OpenMP 本地工作，再由初始化线程执行通信，遵循 [MPI 的线程约定](https://www.mpi-forum.org/docs/mpi-3.1/mpi31-report/node300.htm)。不承诺跨进程数的浮点逐位一致性。
- MPI 内部通信缓冲属于外部内存。进程故障和底层 MPI 错误遵循调用者的通信器错误处理器，普通 MPI 不提供本接口所需的故障恢复保证。

当前多节点验证入口见 [owner_batches.md](owner_batches.md)，使用实际 2/3 节点、每节点一个 rank、每 rank 两个 OpenMP worker。旧 `tmp/utils-cleanup/verify-ndarray-mpi-legacy.slurm` 同节点结果属于历史记录。测试包括非连续实数/复数广播与归约、子通信器、空数组、单 rank 失败、协议不一致，以及不均匀 K 分区和空任务 rank 的 einsum。实际完成记录见 [toolchain.md](toolchain.md)。

## 上一阶段 ndarray 需求与验收证据

以下保留上一阶段冻结项目书 §2.6 / §2.7 的历史记录；项目 A 当前结果见
[infrastructure.md](infrastructure.md)。

| 要求 | 当前实现与可复核证据 |
| --- | --- |
| 迁移 wick_qc 数组功能并接入 SDK | `src/utils/ndarray.hpp` 保留来源说明，原始快照在 `tmp/ndarray-migration/wick-original/`，Apache 许可证随 SDK 安装。原来的隐式 owning 构造迁为显式 `Buffer`、借用视图和 `*_Into`；数据克隆用 `Buffer::Clone(allocator)`。 |
| 单文件、本地非 owning、C++20 | 生产数组、收缩、预分配及可选通信实现都在 `ndarray.hpp`；项目头依赖只有 allocator / blas / lapack。Clang C++20 Release、Debug、无后端 core 均构建通过。 |
| 元数据和存储生命周期 | 固定 rank 描述符按值复制，动态 rank 借用；运行期 plan 通过显式 PMR 资源保存元数据，编译计划用定长数组持有元数据。视图/plan 重绑定、常量计划输入值变化、Buffer 的 move/clone/资源释放测试通过。 |
| 布局、切片、对角、广播、空数组和标量 | `unit_test/utils/ndarray_test.cpp` 检查行/列主序、padding、负 stride、Index/NewAxis、置换及非法元数据；动态 80 rank 没有固定 inline 上限。 |
| 复数与输出契约 | transpose / conjugate / adjoint 独立；Matmul、einsum 和 LAPACK 测试使用复数、负 stride、非连续输出、alpha/beta、NaN 旧输出及别名拒绝。 |
| 完整工作区查询与溢出预检 | Matmul / einsum / LAPACK 查询包含显式打包和中间结果；shape、stride、字节数、后端整数边界有失败测试，错误预检保留输出。 |
| 所有自有分配有来源，执行无上游分配 | plan 的 PMR 容器绑定构造参数，默认 PMR 设为 null 的测试仍通过；执行前后 allocator 分配计数相同，失败和析构后 live bytes 归零。第三方库、异常运行时和线程栈开销另行说明。 |
| 编译期及运行期预分配基础设施 | `TensorMemoryPlan` 计算对齐偏移并一次分配 backing；单元测试验证 constexpr 偏移、预算失败与不重叠绑定。`256739` 的 SDK consumer 用静态断言确认 256 MiB 计划，运行期相同尺寸计算一致，4 KiB 预算在任何上游分配前拒绝申请。基组定义不属于本阶段。 |
| 基础 BLAS / LAPACK，多后端 | double / complex double 的 GEMM、Eigh、经济 SVD、Solve、最小范数 LeastSquares 有独立数值参考和失败测试；MKL 主配置、OpenBLAS 数学测试 70/70、无供应商 core 均通过。 |
| 多输入 einsum 与路径优化 | 字符串/整数标签、对角、单目归约、ellipsis、广播、多路共享轴经独立全指标枚举验证；DP 优于 greedy 的反例、实际内存预算备用路径及中间区复用测试通过。算法边界见上文。规划/执行分离参考 [RESTGroup/opt-einsum-path](https://github.com/RESTGroup/opt-einsum-path)；未引入 Rust 运行依赖。 |
| 编译期路径与 SIMD | 静态路径和运行期路径共用 DP；constexpr 数值断言、无效表达式编译失败、不同实际 stride、元数据寿命及预算拒绝均验证。复制测试覆盖复数 float/double、未额外对齐、向量尾部、IEEE 特殊值及合并维度的线程分段边界；禁用 SIMD 的回退也通过。 |
| 完整计划编译期构建 | `MakeEinsumPlan` 仅接收尺寸/布局/策略，在 C++20 常量求值中完成物理计划。AO→MO 的实数/复数独立枚举、对角/ellipsis/广播/单目/标量/空维、绑定错误及并发测试通过；独立 SDK 的未优化可执行文件没有运行期规划函数符号。 |
| 线程预算与并发 | Auto / Serial / Batch / Gemm 四种策略、独立工作区并发、已有 OpenMP 团队内调用及线程局部 BLAS 设置恢复均测试通过；打包、GEMM 和最终复制分阶段使用显式预算。 |
| MPI 支持及实际多进程测试 | 可选显式 communicator 的同步广播/求和；2/4 ranks 覆盖四种标量类型、子通信器、协议错误、单 rank 失败、FUNNELED 线程限制、不均匀分区和空任务 rank。通信不进入普通本地查询。 |
| NumPy 与 pip pytblis 性能对照 | 14 个确定性算例已有 1/4/16 核对照；`257171` 重验 16 核全部 14 项，并把三个 AO→MO 编译计划在 1/4/16 核预算、四种策略的 54 份输出直接与 NumPy/pip pytblis 参考比较。规划、执行、显式内存和 RSS 单独记录；矩阵乘另有 `np.matmul(out=...)` 基线。 |
| 构建、安装和调用 | `257171`：Release/Debug 各 92/92、core 82/82、ndarray/einsum ASan/UBSan/LSan 53/53、GCC 13 core 数组/收缩 52/52、OpenBLAS 数学 70/70。安装后 core/native 编译计划消费者各 2/2；三个 SDK 的 ndarray 与源码逐字节一致。较早 MPI/LAPACK consumer 的证据保留在工具链记录中。 |

上一阶段的 NumPy 横评针对上述工作负载和 16 核主配置：高阶/多输入/批量打包收缩相对 NumPy 预规划约快 2–76 倍，单次 GEMM 与 NumPy matmul 基本持平。这不是任意形状、CPU 或线程数上的速度保证；1 核部分算例只略快。完整数据、运行库差异及复现方式见 [toolchain.md](toolchain.md)。

上一轮静态路径把五输入 AO→MO 的运行期 plan 构造缩短约 1.7 倍；65,537 元素的连续复数共轭 `CopyInto` 相对相同实现关闭 SIMD 快 1.59 倍。本轮完整编译计划消除了运行期规划与 plan 元数据上游分配，但数值执行并不普遍加速：24 阶实数 AO→MO 在 16 核预算下仍测到约 5–7% 下降。静态元数据容量、构建成本及完整数据见 [toolchain.md](toolchain.md#完整-einsum-计划的编译期构建验证)。

本节历史 MPI 验收是本地数组的显式通信和多 rank 数值测试；当前分布式 NDArray/TileLease 与调度接口见上文链接。异步 I/O 和量子化学方法仍不在本次范围。没有实现隐式 gather、磁盘溢出或可恢复进程故障。多节点 MPI 的后续证据见 [owner_batches.md](owner_batches.md)；真实超 INT_MAX 消息、TSan、源码构建 TBLIS 和第三方二进制插桩尚未验证；MPI-only 探针已复现的第三方退出泄漏仍单独记录。

本次项目 A 的最新实现、验收矩阵、测试计数和限制见 [infrastructure.md](infrastructure.md)；上述历史横评不替代本次证据。
