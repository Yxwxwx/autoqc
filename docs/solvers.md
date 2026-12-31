# 通用矩阵无关求解器

实现为 C++23 头文件，不依赖分子、积分、MPI、HDF5 或 Enzyme。
`solver.hpp` 放共同契约，默认 `NDArraySpace` 与对角预条件器在 `ndarray.hpp`；
`orthogonalization.hpp`、`eigensolver.hpp`、`linear_solver.hpp`、`mixing.hpp`、`newton.hpp` 按算法族包含。
需要 QR、白化、Ritz 或历史拟合的入口使用已有 LAPACK；PCG、MINRES、GMRES、FGMRES
和向量 Gram–Schmidt 可在 `AUTOQC_ENABLE_NUMERICS=OFF` 下使用。

## 调用方式

算法采用函数接口，配置与计划只读。算子、预条件器、monitor 是模板 callable；
可写结果、工作区和历史状态显式传递，不保存在共享 solver 对象或全局注册表中。
数值内核会修改约定的输出/scratch，并不宣称这些内核是无副作用的纯函数。

```cpp
#include <array>
#include "utils/cast.hpp"
#include "utils/linear_solver.hpp"
#include "utils/msg.hpp"

std::array<double, 3> rhs{1, 2, 3}, initial{};
auto action = [](auto x, auto y) {
  for (std::size_t i = 0; i < 3; ++i) {
    y.At({i}) = (2.0 + autoqc::as<double>(i)) * x.At({i});
  }
};
auto result = autoqc::Pcg(action,
    autoqc::NDArray<const double, 1>(rhs, {3}),
    autoqc::NDArray<const double, 1>(initial, {3}));
autoqc::msg::println("true residual = {}", result.report.true_residual);
auto solution = result.Solution();  // 借用 result，后者持有 backing 与资源 lease。
autoqc::msg::println("x[0] = {}", solution.At({0}));
```

`Minres/Gmres/Fgmres` 使用相同参数顺序；options 后可传预条件器和 monitor。
`Davidson(op, initial_block, options, preconditioner, monitor)` 返回拥有 `Values()`、
`Vectors()`、`Roots()` 的结果；`Lanczos(op, initial_vector, options, monitor)` 为单起点。
自动门面复用 `AcquireDefaultResources` 的共享预算，不另建内存池。

专家可先查询精确 backing 并重复使用：

```cpp
autoqc::NDArraySpace<double> space(3);
autoqc::LinearSolverOptions options;
const auto plan = autoqc::PcgWorkspace(space, options);
auto memory = plan.Allocate(allocator);  // caller-owned 显式 allocator
if (!memory) { /* 处理分配失败 */ }
autoqc::SolverWorkspace workspace(plan, space, memory.Value().Span());
auto report = autoqc::PcgInto(space, action, autoqc::IdentityPreconditioner{},
    b.AsConst(), x, options, workspace);
```

plan、Space、backing 必须比 workspace 活得久。一次 workspace 绑定进入一个完整 phase；
重复求解直接复用，不每轮 BeginPhase，不增长容量。并发调用使用独立输出与 workspace。
自动结果支持移动构造；禁止成员逐个移动赋值，避免旧资源 lease 先于旧 buffer 释放。

## Operator 与 Space

`op(x,y)` 同步计算 `y=A*x`，输入只读、输出已存在且完整覆盖，两者不 alias。
支持返回 void 或 bool；false/异常报告为 operator failure。A 在一次 solve 内固定线性。
显式提供 `ApplyBlock(readonly_block, output_block)` 才启用块作用；否则无分配逐列调用。
块作用 b 列计 b 次数学作用、1 次 callback，最终原算子验证也计费。

预条件器为 `p(r,z,SolverStep)`，或 `p(space,r,z,SolverStep)`；z 是实际近似逆作用。
`SolverStep` 带 iteration、Davidson shift 及显式的小分母修正计数目标。
`DiagonalPreconditioner(diagonal, absolute_cutoff, relative_cutoff)` 借用实对角，
对 `d_i-shift` 保号截断；Davidson 自己施加扩展方向的负号。

Space 提供 `StorageScalar/Scalar`、Dimension、StorageElements、Bind、ReadOnly、Column、
Columns、Slice、ValidateVector/ValidateBlock、Overlaps、CheckStorage，以及 Copy、Fill、Scale、Axpy、Dotc、
稳定 Norm、GramInto、CombineInto。算法不访问长向量 `.data()`、stride 或元素坐标。
小投影矩阵独立使用 NDArray/LAPACK，不限制长向量表示。
测试中的 opaque segmented Space 使用两个带间隙的段，未 flatten 到 NDArray。

Dotc 第一参数共轭；Gram 与 Norm 必须属于同一逻辑几何。
Combine 实现 `Y=alpha*Q*C+beta*Y`，beta=0 不读旧输出。
默认 adapter 的向量/basis 使用固定 rank 1/2 描述符；动态 rank 输入可先显式重绑为对应固定 rank 视图。
默认 adapter 借用 column-major basis，Gram/Combine 对合法布局复用零 packing GEMM；
负 stride、共轭或其他布局采用无分配原语回退。

`NDArraySpace<complex<double>, double>` 从内积起按实化空间处理，只允许实线性组合。
此时 n 个 complex storage 元素有 2n 个实维度。实系数 DIIS 不等价于先做复 QR 再取系数实部。普通 `NDArraySpace<T>` 是 Euclidean
坐标空间；raw packed 对称矩阵若表示完整 Frobenius 几何，必须自定义 Space：
对角权重 1、非对角权重 2，不能改变 symmetry 原始 payload 或直接用普通 dot。
自定义 Space 的 Validate 还应检查它所需的科学身份/映射，不能以长度替代身份。

### MPI owner-local FGMRES

`utils/ga_solver.hpp` 提供 `GlobalArraySolverSpace<T, C>::Prepare(context, layout)`
和 `GlobalArrayFgmresInto`。准备阶段集体验证 GA 布局具有唯一 owner 和完整的数值状态。
求解器以逻辑全局维数控制收敛，每个 rank 只为其紧凑的本地 tile 顺序分配长向量。
调用方提供 RHS、输出和由 `GmresWorkspace` 规划的本地工作区，并保持 context 存活。
每个 rank 参与求解和归约，包括没有本地 tile 的 rank。

内积对每个元素计数一次。CGS2 将一遍投影的系数合并归约。
准备阶段会共同检查求解设置、视图和工作区。任一 rank 的局部算子或预条件失败会成为
共同的求解状态。算子如需通信，应在自己的 collective 前协调局部错误。
底层范数和内积是 collective，调用时各 rank 的视图须已验证。
复数数据可选择复数系数或实化空间，后者使用内积实部。
紧凑 tile 向量与 [FCI Davidson 的 GA 向量银行](fcisolver.md#distributed-davidson-workspace)
共用 NDArray 的内积、Gram 乘法和正交化。向量银行额外支持在求解过程中显式读取远程系数。

## 正交化与白化

MGS2/CGS2 累加两遍投影。块函数先 Gram/Combine 投影旧基底，再正交化新块并压紧。
返回接受 rank、原列映射和丢弃数量；`Q_old*H+W_new*R` 重建原输入至显式 rank cutoff
允许的丢弃残差。相关输入列在 R 中的已接受投影仍保留，不把整个相关列系数清零。
基础函数不自动随机补方向。

`QrWorkspace/QrInto` 是 column-major LAPACK GEQRF/ORGQR(UNGQR) 的薄封装，
输出 economy Q、R；秩亏时也保留全部 economy 列和 `A=QR`，不据 R 对角冒称可靠数值秩。
小矩阵数值秩和拟合继续使用既有 SVD。`OrthogonalizeVectorWorkspace` 返回 scratch 系数数，
`OrthogonalizeBlockWorkspace(m,b)` 返回 m*b+3*b；投影 H、三角 R 与 b 项映射由调用方提供。
不传 scratch/LAPACK workspace 的同名 Into overload 用已有默认资源做一次准备，输出仍归调用方。

`WhiteningWorkspace/WhitenInto` 先检查完整 Hermitian defect，再计算：

- canonical：保留 `s>max(abs_cutoff,rel_cutoff*s_max)`，`X=U_r/sqrt(s_r)`。
  输出容量可为 n×n，首 rank 列才是逻辑 n×rank 变换，剩余列清零。
- symmetric/Löwdin：只接受满秩 SPD，`X=U*diag(s^-1/2)*U†`。
  不把截断后的 projector 称为单位阵。
- Cholesky：`S=L*L†` 后用三角求解形成 `L^-†`。不加隐藏 shift；此路径不计算谱，
  report.spectrum_available=false，spectrum 输出保持原值。

负谱容忍与 rank cutoff 分开。非有限、显著不定或非 Hermitian 返回失败；数值失败不写 transform。
`SolverGivens` 使用缩放保护，复旋转为 `[[c,s],[-conj(s),c]]`，c 是实数。

## 本征与线性算法

Davidson 缓存 V/AV，仅新增方向做 A；Ritz 后对所有 wanted 根软锁定复核。
厚重启对 V 和 AV 使用同一组 Ritz 系数。NDArray 和 GA 的同标量空间
复用已完成投影的矩阵工作区，逐块旋转并写回各自的本地系数行。
Lanczos 使用完整再正交的 Hermitian Arnoldi/Krylov–Schur 表达：重启前保留最后 Arnoldi
列的 outside residual，旋转后的缓存 AV 保留 residual coupling，不随意重置三项递推。
相关扩展、全零初猜或空间耗尽受控退出，不自动随机生成方向。

逐根判断 `rho<=max(atol,rtol*max(||Ax||,|theta|*||x||))`，relative=0 即绝对模式。
正式成功由原始 A 的 fresh residual 确认。根按 Ritz 值升序；小 residual 并不认证全谱根序。
单起点 Lanczos 显式标记 multiplicity limitation：`diag(1,1,2,3)` 可返回 1、2 两个零残差根，
没有恢复 1 的完整重数。重根用覆盖足够方向的 block Davidson，并按子空间比较。

PCG 要求 A/P 固定、Hermitian SPD，检查理论实数和正曲率，违约不取绝对值继续。
MINRES 允许 Hermitian 不定 A，P 仍需固定 SPD；采用预条件 Lanczos/MINRES 递推，
不是对一般 PA 做 Euclidean Lanczos，也不是 MINRES-QLP。
GMRES/FGMRES 均右预条件，保存实际 `Z_j=P_j(V_j)` 并以 Z 更新解。
显式传入 `IdentityPreconditioner` 时，Z 与 V 在内存及 HDF5 中共用同一列。
仅 FGMRES 放宽 P 的固定线性假设。小问题采用增量 Givens，不形成 H†H；
小 R 秩亏时返回 breakdown 并保留最后完整 iterate，不三角除零或宣称最小范数解。

线性真实 residual 为 `||b-Ax||`，阈值 `max(atol,rtol*||b||)`。
检查点/疑似收敛/重启重新验证，residual replacement 重启整个相关递推。
GMRES 的周期性真实残差检查保留当前 Arnoldi 基底，不缩短 `restart` 指定的周期；
达到容量或疑似收敛但验证失败时才重启。
`max_iterations` 是内步数，restart 数另列；`max_matvecs` 严格包含初始和最终验证。
无验证预算时不标记成功。`final_verified=false` 时 true_residual 为 NaN，
last_verified_residual 单独保留，不把旧 residual 贴到新解上。
Eigen 仅 available_roots 前缀有数值输出，逐根 verified/status 决定可用收敛子集。

## DIIS 与 Anderson

通用 CDIIS/EDIIS/ADIIS/KDIIS 均归 `utils/mixing.hpp`，公开名称中的 `DIIS`
保持全大写。当前已实现通用残差 DIIS（SCF 的 CDIIS 使用它）及 Anderson；
EDIIS/ADIIS 使用下述显式能量模型；KDIIS 使用预条件轨道步及累计旋转角。误差/梯度和方法特有的
轨道响应由调用方给出，混合器不依赖 SCF 或 MCSCF。可复用二阶收敛算法归
`utils/newton.hpp`（BFGS 与 AH 方向）；SCF 专用 SOSCF 留在 `scf/`。

`MixingHistory` 是调用方的显式 ring cursor。`PushMixingHistoryInto` 复制 supplied state/error
到预计划 snapshots 并返回新 cursor；复制 cursor 不备份数值，也不能与旧 cursor 并行修改同一存储。
state/error 可以是不同维度/存储；state 必须接受 error 拟合的系数域（实系数可组合复状态）。history capacity 固定，满时覆盖最旧一项。

DIIS 取最新误差 e_m，构造 `D=[e_i-e_m]`，由稳定向量 QR 加小 R 的 SVD 解
`min ||e_m+D*gamma||`；`c_i=gamma_i,c_m=1-sum(gamma)`。
输出 `(1-damping)*x_m+damping*sum(c_i*x_i)`。fitted_residual 是阻尼前的拟合量，
不是外层收敛判据。启用时机、rank cutoff、系数范数上限均显式；失败返回最新 supplied state。

大型驻留历史以行面板对增广矩阵 `[D,e_m]` 做 QR。旋量实系数拟合将实部、
虚部视作两行。若 BLAS 允许并发单线程调用，工作线程在原拟合区内独立更新三角块，
再按分块顺序合并。分布式路径只交换各 rank 的小三角块。

`KDIISInto` 复用 `DIISWorkspace(space, space, options)` 和同一个 Space 实例。
通过 `PushMixingHistoryInto` 提交累计角 `theta_i` 和方法给出的预条件步 `Q_i`。
实系数拟合最小化 `||sum(c_i Q_i)||`，输出
`(1-beta)*theta_latest + beta*sum(c_i*(theta_i+Q_i))`；拟合失败输出
`theta_latest+beta*Q_latest`。这里 beta 是 `MixingOptions::damping`。
调用方按 `theta_next-theta_current` 旋转，不能把累计角当作本轮增量；
拟合残差不代表真实物理梯度收敛。未隐含计算 Hessian、重建 Fock 或分配轨道数据。
公式依据 Kollmar, IJQC **62**, 617–637 (1997), 式 (89)、(95)、(98)、(99)；
SCF 的分母与旋转实现见 `scf/kdiis.hpp` 和 `docs/scf.md`。

Anderson 使用调用方给出的 `f_k=G(x_k)-x_k`，h 是差分容量，计费 h+1 snapshots：
`gamma=argmin ||f_k-DeltaF*gamma||`，
`x_next=x_k+beta*f_k-(DeltaX+beta*DeltaF)*gamma`。
本版 state/error 绑定同一个 Space 实例；失败回退 `x_k+beta*f_k`。
新点的真实 `G(x)-x` 由调用方重新评估。默认复状态采用实化 Space；
复系数还必须显式使用 `DIISWorkspace<std::complex<double>>` /
`AndersonWorkspace<std::complex<double>>`（或同名 scoped 门面的模板参数）；默认工厂要求实化 ErrorSpace/Space。

`WithDIISWorkspace/WithAndersonWorkspace` 用现有自动资源执行作用域 continuation；
history 与 output 仍显式。所有借用 workspace/snapshot 都必须在 continuation 内结束。
低层 `DIISWorkspace/AndersonWorkspace` 及 `MixingWorkspace` 可供显式 allocator 重复使用。

## 资源、线程与边界

对于 `constexpr NDArraySpace`，PCG、MINRES、GMRES 和 BFGS 的工作区可直接在
编译期规划。`EigenWorkspace`、`TrustRegionWorkspace` 和 `CoiterativeAHWorkspace`
需显式传入 `optimal=false` 才能用 LAPACK 的最小容量公式进行常量求值。
运行期可查询后端推荐容量，仍会复核 BLAS 能力和当前 OpenMP 层级。

Workspace plan 使用现有 ModuleMemoryPlan，完整计费 basis/AV/Z、restart 暂存、
残差/候选/fresh-check、历史、索引、实/复/整数 LAPACK work 和对齐。
支持原地厚重启的空间用 `2*m + 3*nroots + 1` 个长向量槽。其他 Space
的本征工作区另计两个 `restart_keep` 列块。
Bytes 是 backing，不能再加其子 slot 峰值。固定 plan/workspace 元数据与 caller-owned 输入/输出
分开；自动结果 report.result_bytes 单列。不隐藏转换、basis spill、SystemAllocator 回退或扩容。
绑定 workspace 会建立 typed 对象生命周期；其 backing 不得覆盖活跃输入/输出或 Space/plan。
callback 自身工作区、vendor BLAS/LAPACK/OpenMP/异常/格式化内部内存和 RSS 另计。

shape/容量/alias/溢出/后端/配置错误在用户输出写入前拒绝。数值不收敛是普通返回状态。
callback 失败同步返回；用户 callback/Space 必须遵守覆盖、生命周期和线程安全契约。
自定义原语自身抛出异常不构成事务回滚保证。

`options.execution` 携带 BLAS 能力快照与线程上限。内核不建 OpenMP team、不调用进程级 setter；
MKL scope 恢复局部线程设置。已有 team 内限 BLAS 一线程，多 worker 需 backend 允许 concurrent_calls。
ExecutionContext/通信仍要求 owner 在线程 region 外；local solver 不调用这些入口。
多个并发调用的总线程预算由宿主安排。

`options.profile=true` 单独采样 action、P、正交化、投影/组合、小矩阵、restart 和 fresh-check；
默认关闭，不读时钟。分项采样会扰动微秒核，应与默认端到端时间分开报告。
`work.reductions` 计逻辑 Dotc、Gram 和范数归约请求。多 rank Davidson 的一组范数算一次请求，`work.norms` 计该组测量的向量数。底层 MPI collective 次数由运行时另行统计。

大本征值可显式对负算子求较小根，再对本征值取负；不提供内部谱或 shift-invert。

首版不支持 generalized/non-Hermitian eigen、任意矩形 LSQR、QLP、block GMRES、磁盘 basis
或生产 MPI solver。后续 adapter 应在 Dotc/Norm/Gram 处做全局几何：canonical owned 数据只计一次，
replicated 不重复贡献，块 Gram 合并归约，rank-drop/restart/小矩阵决策全 rank 一致，遵守 FUNNELED。
已有 MpiAllreduceSumInto 可复用，本轮未扩展分布式运行时。

## 构建与资料

安装客户端使用 `find_package(autoqc CONFIG REQUIRED COMPONENTS native)` 并链接
`autoqc::native`；C++23 与配置的数值/线程后端由 target 传播。
稳定测试按四个算法族放在 `unit_test/utils/`；审计、复现命令、测量和实际验收状态放在
`tmp/solvers/audit.md` 与最终 report.md，不能将未运行项视作通过。

算法独立实现，参考 [PySCF callable Davidson](https://github.com/pyscf/pyscf/blob/master/pyscf/lib/linalg_helper.py)、
[SUNDIALS N_Vector](https://sundials.readthedocs.io/en/latest/nvectors/NVector_API_link.html)、
[SLEPc Hermitian Krylov–Schur](https://slepc.upv.es/release/manualpages/EPS/EPSKRYLOVSCHUR.html)、
[PETSc Krylov contracts](https://petsc.org/release/manualpages/KSP/KSPFGMRES/)、
[LAPACK rotations](https://netlib.org/lapack/explore-html/da/dd3/group__lartg_ga1e266e78a9a8585a1fc67f2d23badc64.html)
和 [KINSOL Anderson mathematics](https://sundials.readthedocs.io/en/latest/kinsol/Mathematics_link.html)。
未复制这些项目的具体实现；PySCF DIIS 的误差 Gram 求解没有作为本版拟合路径。

## 能量 DIIS 与原生 simplex

`utils/mixing.hpp` 的 `PushEnergyDIISHistoryInto` / `EnergyDIISInto` 复用
`DIISWorkspace`：state 是要混合的迭代算子，error 槽存密度，fit 槽存其物理
导数，singular-values 槽存真实能量。未使用的 least-squares scalar 缓冲缓存物理交叉
迹，每次 push 只更新新行/列，执行次数为 `2*history_size-1` 个 pairing；
重新拟合权重无需再次扫描大矩阵。`ErrorSpace::Dotc(D_i,F_j)` 必须给出
所需的实 dual pairing；复 Hermitian 矩阵可用 `NDArraySpace<complex<double>,double>`。
它不是 CDIIS 残差历史；切换语义前必须重置 `MixingHistory`。
同一个 workspace 的调用串行执行，不能与其他 DIIS/Anderson 操作并发。
push 中的运行期 space/backend 故障可能留下部分更新，必须重置并重建历史；
预检失败则不写入历史。

令 `Cij=Re Tr(D_i F_j)`（所有物理 spin channel 求和）、
`Deltaij=Cii+Cjj-Cij-Cji`。`EnergyDIISModelInto` 构造
`b·c + 1/2 cᵀQc`：

- EDIIS：`b_i=E_i`，`Qij=-Deltaij/2`。对同一 Hamiltonian 的 affine、自伴
  HF Fock，这恰好等于凸组合密度的真实能量。
- ADIIS：以最新历史 L 为中心，`b_i=2(CiL-CLL)`，
  `Qij=Cij+Cji-CiL-CLj-CjL-CLi+2CLL`。这是增广能量 proxy，不能报告成总能量。
  对上述精确 HF 条件，它为 `2(E(D(c))-E(D_L))`，与物理 EDIIS 有相同极小点；
  非线性泛函不具有这个等价性。

[PySCF 2.14 的 `ediis_minimize`](https://pyscf.org/_modules/pyscf/scf/diis.html)
用原始密度时，交叉项系数是这里的四倍；
因此对照物理 EDIIS 模型要显式将传给该参考函数的密度除以四，能量不缩放。
ADIIS proxy 直接对应 PySCF 的表达式。这里固定物理密度/能量定义，不承诺
复现 PySCF 默认 EDIIS 轨迹。公式独立实现，未复制第三方源码。

`NativeSimplexInto(b,Q,c,scratch,options)` 在 `c>=0, sum(c)=1` 中做有界 pair
transfer 和精确的一维二次搜索，从顶点及重心出发；比较与梯度计算先消除共同的线性能量常数，避免能量零点
影响权重优化。只需调用方的 `3*n`
double scratch。返回 objective、KKT gap、迭代数和状态；达到迭代上限仍可
返回可行且不劣于最优初始顶点的候选，状态为 partial，不能冒称已收敛。
仅在减去共同的 rank-one 常数后，Hessian 通过带舍入余量的严格对角占优检查，
才允许一个已归一化、满足 KKT 且不劣于所有顶点的候选提前结束多起点搜索。
未能证明凸性时仍遍历原有起点；非凸问题不保证全局极小值。Q 必须对称、输入有限，别名/容量先检查；非法
输入不修改输出系数。模型构造的 callback 必须稳定、可重复，不能借用输出
或 scratch；运行中 callback/数值故障使模型缓冲无效。

`EnergyDIISInto` 用同一 small-buffer 存放模型、系数与 scratch，数值执行
不增加 AutoQC 分配；模型 callback 不调用积分或 Fock。返回可行候选的
KKT partial 状态必须由调用方记录。高层真实能量/梯度验收仍由方法负责。
Lite/++ 可选系数优化 adapter 见下文；轨道 SOSCF 使用独立的原生 BFGS。

## 原生逆 Hessian 更新

`utils/newton.hpp` 提供 `BFGSWorkspace(space,capacity,limit)`、
`PushBFGSHistoryInto` 和 `BFGSDirectionInto`，复用 `SolverWorkspacePlan` /
`SolverWorkspace`。Space 的系数域必须是 double；复数用
`NDArraySpace<std::complex<double>,double>` 的实内积，不能把复轨道能量优化
当成复线性问题。UHF 的两个自旋通道应组成一个向量，共享曲率历史。

调用方传入已接受的位移 `s` 和梯度差 `y`。只在有限且
`y·s > curvature_tolerance*||s||*||y||`（同时 `y·s>0`、两范数非零）
时存入快照；零/负曲率、太小的夹角及不可表示的倒数会拒绝，返回原历史。
该判据在实现中依次除以范数，避免范数乘积溢出。
保留最多 h 对数据，淘汰最旧一对后，从调用方的初始逆模型重新应用剩余更新：
`H+ = (I-rho*s*yᵀ) H (I-rho*y*sᵀ) + rho*s*sᵀ`。
`initial(q,r)` callback 计算初始逆模型的作用，可返回 void 或 bool；它必须
在相同实坐标中线性、自伴、正定，不能修改输入或捕获/破坏该工作区。
可提供既有 `Validate(space,output,backing)` 钩子预检自己的绑定。

两个递推循环得到 `p=-H*g`，只在有限且 `g·p<0` 时发布输出；零梯度输出零，
不调用初始逆模型。合法方向返回 `output_valid=true`，状态仍是 `kPartial`，
表示这不是优化收敛判断。callback 失败/异常、非有限结果和非下降方向返回
对应状态并保留旧输出；shape/alias/预算错误抛出 `ArrayError`。
调用方 Space 在复制历史中发生故障时历史可能部分覆盖，须清空重建。

数值容量是 `(2h+2)` 个 Space 向量和 `2h` 个 double，另由原有内存计划计入
对齐。没有平方尺寸 Hessian 或 LAPACK 工作区，Push/Direction 不新增动态分配。
callback 自己的分配不属于这个保证。plan、space、backing 必须长于 workspace；
`BFGSHistory` 只保存游标，复制不是数据快照。一个 workspace 仅顺序使用，
并发需要独立 backing。初始模型和 callback 的科学正确性由方法负责。

历史必须在同一坐标系中；轨道重设基点后应一致地搬运全部历史，或清空。
BFGS 接口仅提供逆模型工具；SCF 的旋转、真实能量接受、最大步长、能隙模型
及 fallback 在 `scf/soscf.hpp` 与共享 driver 中实现，详见 [SCF](scf.md)。
不能仅凭一个下降方向宣布 SCF 收敛。
独立参考 Chaban–Schmidt–Gordon (TCA 97, 1997)、Neese (CPL 325, 2000)
及 [ORCA 6.1 SOSCF 手册](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html#approximate-second-order-scf-soscf)，
未复制第三方源码。该原生轨道模型不调用 Lite/++ 混合系数优化器。


## 原生 augmented-Hessian 方向

`AugmentedHessianSpace(space)` 借用实几何 Space，增加一个实标量坐标，
表示 `A(α)=[[0,αgᵀ],[αg,H]]`，`options.gradient_scale=α` 默认 1。
`Dimension()` 增一，`StorageElements(k)` 为
`k+space.StorageElements(k)`；`Bind` 先放 k 个 head，再放原 Space 的 k 列。
复数 storage 中 head 的虚部必须为零，它不增加额外实维数。底层 Space 可为
不连续、不可直接寻址的表示；适配器不展开长向量或建立稠密 Hessian。

`AugmentedHessianDirectionInto(augmented,H,P,g,initial,trial,hstep,step,
options,workspace)` 复用 Davidson 求一个最小 Ritz 根。H 接受原 Space 的
向量并覆盖写入真实 Hv；P 接受 augmented Space 的向量，默认可传
`IdentityPreconditioner{}`。H 必须在一次调用内固定、实线性、自伴；
复数轨道使用 `NDArraySpace<complex<double>,double>`，允许实虚部耦合。

用 `EigenWorkspace(augmented,options.eigen)` 准备工作区；initial 是调用方
选择的有界 seed block，trial 是单列 AH scratch，hstep 是物理 Hv scratch。
这些缓冲、g、step、Davidson backing 必须互不重叠；各自容量单独计费。
执行不申请 AutoQC 数值或 metadata 内存；BLAS/LAPACK 和 callback 内存另计。
Space、plan、backing 和所借用数据须存活；并发调用使用独立缓冲。
已有 execution 能力快照与 BLAS 局部线程 scope 覆盖 Davidson 和最终 Hv。

对已验证 eigenpair `(lambda,[a,v])`，只在 `abs(a)>=minimum_reference`
时形成 `p=v/(αa)`，按 `max_step` 范数上限缩放，再用一次真实 Hp 检查
`g·p<0` 与 `predicted_reduction=-g·p-.5*p·Hp>0`。
max_matvecs 预留这次验证，`hessian_calls` 是实际 H callback 次数。
实线性 H 对严格零物理向量直接写零，不调用 callback（包括纯 scalar seed）；
使用 Space 的稳定 Norm 判断，不设小向量阈值，因此实际 H 调用可少于 AH 算子预算。
报告根、reference、范数、是否截断、斜率、曲率、
模型下降和 Davidson 报告；其 eigen residual 对应步长截断前 A(α) 的根。
trial 是可覆盖 scratch，成功后其 tail 已变为候选步，不再是原 eigenvector。

α 必须有限且为正；不可表示的梯度耦合/分母返回非有限数值状态，保留输出。
小 α 的内部 eigen 绝对/相对容差均乘 `min(1,α)`，以免微小的 AH 残差
掩盖物理误差。`equation_residual=||(H-λI)p+f*g||` 使用真实 Hp，未截断
时 f=1；截断时 f 为实际步与未截断步的比例。非单位 α 还要求此残差满足
原 options.eigen.tolerance，以 `max(f*||g||,||Hp||,|λ|*||p||)` 定标；
不满足则不发布 step，返回 `kIterationLimit`，即使 AH eigenpair 已收敛。
默认 α=1 保留已有接受条件，并报告该残差。hstep 是 scratch，返回时已被
覆盖为此方程残差。零梯度/零步不计算无穷倒数，也不调用物理 H。

缩放关系参考 [Helmich-Paris, TRAH-SCF, Eq. 9–11](https://arxiv.org/html/2012.08306v1)
及 [ORCA 6.1 §2.6.7](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html)。
`SCFAHOptions::direction.gradient_scale` 可通过现有普通 SCFAH 入口传入；
这只是固定 α 的方向，尚未包含投影空间的 α 搜索或信赖域外层。

合法方向（包括零步）为 `output_valid=true,status=kPartial`，不是优化收敛。
太小的 a 返回 breakdown，负根另标记 pure_curvature；不除以接近零的 a。
算子失败、非有限值和非下降候选保留原 step；预检失败抛出 ArrayError。
initial 若遗漏独立不变子空间，小 residual 不能证明全局最低根或稳定性，
例如零梯度的纯 scalar seed 会看不到物理空间的负曲率。

这是方向构件：调用方仍须检查真实能量、接受/拒绝、重设基点并重新计算
梯度/响应。简单截断 AH 步不是精确 trust-region 子问题，也不是完整 TRAH。
SCF 组合见 [物理响应](scf.md)；未改变现有默认 SOSCF/BFGS 路径。

## 投影空间的信赖域子问题

`TrustRegionSpectralStepInto(d,g,radius,output,scratch,options)` 在正交实特征基
中求解 `min gᵀz + zᵀdiag(d)z/2, ||z||<=radius`。d 须有限且升序，g 与
output 长度相同；radius 须为正且有限。这里只处理小投影矩阵，不构造完整
轨道 Hessian。用既有 `EighInto` 对投影 Hessian 对角化并旋转梯度后，同一基点
和子空间内的多次半径重试可复用 d、g；基点、H 或投影基改变时由调用者更新。
复数轨道的投影仍须采用实几何，不能直接把复 Hermitian 问题代入。

函数以 `lambda>=max(0,-d[0])` 解移位方程和球面约束，搜索相对下界的增量，
避免近难例的移位相减损失精度。正定/半正定内点采用最小范数 Newton 解；
负曲率且梯度正交于最低特征子空间时，将该子空间分量补到球面。
近难例保留小梯度的线性项，沿其反方向补分量，并验证原始数据的 KKT 残差。
半正定零空间里的非零梯度仍求边界解，不按小梯度阈值直接归零。

返回报告包括 shift、norm、predicted_reduction、stationarity_residual、
`shift*abs(radius-norm)` 的 complementarity_residual、迭代数及 hard_case。
`options.tolerance` 控制 KKT 残差，尺度取 `max(||g||,||diag(d)z||,shift*||z||)`；
radius_relative 控制相对半径误差。半径搜索同时满足互补条件，不因半径容差
较松而提前发布未收敛结果。舍入越界时仅在半径容差内缩回并重新验证。
`kConverged/output_valid` 表示这个投影子问题满足条件，不是 SCF 已收敛，也
不证明未搜索的物理空间稳定。空问题返回有效零步。

scratch 至少为 d.size() 个 double，全部由调用者提供；与输入和输出禁止
重叠，执行无新增受控分配、H 回调或对角化。谱和基的持久容量须另计。
非法尺寸、别名、非有限输入和未排序谱先拒绝；数值范围、迭代预算或 KKT
验证失败保留原 output，scratch 可覆盖。缓存和异步寿命仍由调用者管理。

例如 d={-2,3}、g={0,-1}、radius=1，得到 shift=2、z={sqrt(.96),.2}，
预测下降为 1.1；这包括梯度没有直接指向的负曲率贡献。
一般边界解满足 `mu=-shift`、`alpha²=-shift/(gᵀz)`，因此也满足缩放 AH
方程；这是由移位方程推得的关系，零梯度难例不应除以 `gᵀz=0`。
数学依据是 [信赖域最优性条件及谱方程](https://people.maths.ox.ac.uk/nakatsukasa/publishedpdf/TRSrev2rev.pdf)
与前述 TRAH-SCF 公式，独立实现，未复制源码。
矩阵无关子空间扩张/重启、真实能量接受/拒绝和半径更新仍须由 TRAH 外层完成。

## 矩阵无关信赖域方向

`TrustRegionWorkspace(space,options[,limit,optimal])` 与
`TrustRegionDirectionInto(space,H,P,g,initial,output,options,workspace)`
组合上述谱子问题、既有正交化与 `EighInto`，只要求实几何
`Space::Scalar=double`；storage 可以是复数，H 可以包含共轭耦合。
H 必须在一次调用内固定、实线性、自伴，P 采用已有 SolverStep 回调，
其 shift 为 `-lambda`，即近似求逆 `H+lambda*I`。

initial 为只读 seed block，可为空；还会加入梯度中独立的部分。
默认子空间容量32、最多128轮和512次 H 调用，radius 默认1；均可显式设置。
容量小于全维数时至少为3，以容纳重启保留的当前步、最低 Ritz 向量及新残差。
MGS2/CGS2 复用现有选项。有限容量重启同时变换 H-images，不重新计算保留
方向的 H；每次扩张只计算新方向。小问题求解后重构完整的
`Hp+g+lambda*p`；达到容差还需一次新 H(p) 验证真实残差与模型下降。
精确零步跳过 H(0)。不要求非零负曲率步的 `g·p<0`，因为 g 可为零。

`solve.output_valid=true,status=kPartial` 表示已验证的模型方向，不是 SCF
收敛。solve 记录完整移位残差、实际 H/P 次数、重启及 backing；reduced 是
最近的小问题报告，norm/predicted_reduction 使用完整 Space 与真实 Hp。
`full_space` 表示当前基覆盖整个输入 Space，不能扩展为其他物理通道的证明。
若梯度和 seeds 都未触及某个独立负曲率子空间，残差可收敛而漏掉该方向；
调用者应提供必要的曲率种子，并用独立 stability 检查所需物理通道。
非空 Space 的零梯度且无有效 seed 返回 breakdown，不假定 H 为正定。

令 m=min(Dimension,max_subspace)，计划包含 `2m+6` 个 Space 向量、
`2m²+5m` 个 double、小矩阵特征值 m 个 double，以及 Eigh 工作区与对齐；
输入梯度、seed、输出和物理响应工作区另计。复数 storage 以
`space.StorageElements(2m+6)` 计费，不把实维数等同于复存储元素数。
workspace 不得与任何输入/输出重叠，output 不得与输入重叠；并发调用须有
各自的 workspace/output。工作区与借用的 Space/plan 均须存活。
预检不写输出；算子/预条件器失败、非有限值、非自伴投影、预算或迭代耗尽
不发布候选步。H/P 回调必须覆盖全部输出，框架以非有限哨兵检查遗漏。
数值执行不增长 metadata 或申请受控内存；第三方 LAPACK/BLAS 另计。

这是无持久状态的单方向求解：再次调用会重新建基，暂不跨半径重试缓存。
同一子空间内的半径搜索复用谱；跨调用缓存、真实能量接受/拒绝、半径更新及
普通 SCF TRAH 入口仍须由后续外层实现，不把当前接口命名为完整 TRAH。
算法参考 [TRAH-SCF §II.2](https://arxiv.org/html/2012.08306v1) 的残差扩张思路和
[ORCA 6.1 TRAH](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html#trust-region-augmented-hessian-trah-scf)
的物理模型；小空间采用谱约束求解，独立实现，并非复制 ORCA 的 α 搜索。

### CIAH 的变梯度 AH 子空间构件

`CoiterativeAHWorkspace(space, capacity)` 计费 `2*capacity+3` 个向量、
两个最大 `(capacity+1)²` 小矩阵、正交化 scratch 与 Eigh 工作区。
`CoiterativeAHSubspace(space, workspace, capacity)` 借用这些已准备的资源；
调用者保持 space/plan/workspace/backing 存活，同一 workspace 不得并发使用。
`Expand(candidate, H)` 用既有双遍正交化保存 q 和 Hq；重复向量不调用 H，
失败或异常不提交新列。`Step(g, p, Hp, residual)` 根据当前 g 重建
`[[0,Qᵀg],[Qᵀg,QᵀHQ]]` 并复用所有 Hq；更新 g 不调用 H、不分配内存。
复数空间使用实线性内积，虚方向也占独立子空间维度，不能以复维数截断。

返回 `p=Qv/v0`、Hp 和 `g+Hp−λp`，报告的完整方程残差还包括 `gᵀp−λ`。
`output_valid` 仅表示投影方向可用，状态仍为 partial，不证明完整残差已收敛，
更不证明 SCF 已收敛。接近纯负曲率根、无子空间、非有限值或非自伴 H 拒绝发布
结果；微步限幅、预条件扩展、真实 keyframe 检查与能量接受由上层负责。
H/轨道坐标改变后必须 `Reset()`；裸 callback 的数值版本由调用者保证，
不会根据函数地址猜测缓存仍有效。不可复制子空间对象以共享可变迭代状态。

该构件已供分子 `SCFCIAH` 使用；它本身不是 SCF 求解器，也不证明 PySCF `newton()` 对标通过。
算法参考 [CIAH 原文](https://arxiv.org/abs/1610.08423) 与固定 PySCF 2.14 源码，
独立实现，未复制外部代码。

`EnergyDIISInto(workspace, history, output, kind, options, optimize)` 可显式提供
历史权重优化回调；省略时仍使用 Native simplex。回调签名为
`bool(linear, quadratic, coefficients, SimplexOptions)`，只借用冻结二次模型
和可写权重，不持有 density/JK/Fock 接口。返回 false 触发 Native 回退。
返回 true 后仍独立检查有限非负权重、单位和（容差 1e-12）、模型能量不高于
最佳顶点及 KKT gap；任何不合格候选均回退，报告 `used_fallback=true`。
不会静默投影或归一化外部候选。回调抛异常时不发布输出，异常继续传出。

回调内部资源及第三方申请由其实现负责；这里的预算只覆盖原有 mixing
工作区。报告中的 value/KKT 由 AutoQC 重算；外部迭代/评价计数应由回调单独
保留，`iterations` 仅统计 Native 求解部分。KKT 不证明非凸模型全局最优。
此入口是 Native 和可选 Lite/++ 的共同系数拟合边界；SCF 接入见下文。

可选 `utils/mixing_lbfgs.hpp` 提供 `WeightLBFGS`，显式依赖 Eigen、LBFGS-Lite
和 LBFGS++ 头文件；普通 `mixing.hpp` 不包含它。
```cpp
autoqc::WeightLBFGS optimize(autoqc::WeightLBFGSBackend::kLite,
                             history_capacity, allocator);
auto report = autoqc::EnergyDIISInto(workspace, history, output,
    autoqc::DIISKind::kEDIIS, autoqc::SimplexOptions{}, optimize);
```
`kPlusPlus` 选择另一后端。适配器使用 `c_i=x_i²/Σx²`、公共能量偏移消除和
解析导数，仅拟合历史权重。`Evaluations()` 记录最近一次有效调用的目标评价数；
`BackendStatus()` 保留 Lite 返回码或 ++ 迭代数（运行异常为 -1），不作为候选
正确性的证据。线搜索失败的有限候选仍需通过 `EnergyDIISInto` 的独立检查。

`ControlledBytes()` 只计显式 allocator 分配的两个 n 向量；Eigen 参数向量及
第三方 solver 内部历史/临时内存属于外部申请，尚无进程峰值预算保证。
容量限制约束历史维数，不等于第三方总字节上限。适配器可顺序复用，并发调用
须分别构造。没有外部源码下载或默认构建依赖；目前使用方需显式提供三套头文件
搜索路径；SCF 同步借用接口与 CMake 导出组件见下文。

SCF methods accept a synchronous borrowed coefficient optimizer through
`mf.RunWithMixingOptimizer(weights)` (NR methods also accept a one-body
Hamiltonian as the second argument). For example, after explicitly including
`utils/mixing_lbfgs.hpp`:

```cpp
autoqc::SCFOptions options;
options.diis = autoqc::DIISKind::kADIIS;
autoqc::WeightLBFGS weights(autoqc::WeightLBFGSBackend::kLite,
                            options.mixing.history, mol.GetAllocator());
auto result = mf.WithOptions(options).RunWithMixingOptimizer(weights);
```

The callback receives only the frozen history objective. It is not retained by
`mf`; its capacity must cover the configured history. CDIIS never calls it.
The shared driver validates candidates and reports Native fallback count in
`SCFReport::simplex_fallback_steps`. DHF staging uses the same optimizer, while
its final report's mixing counters describe the final stage. Expert callers
can pass the weight optimizer as the last argument of `RunWithOptimizer` to
combine it with an orbital strategy and a custom JK preparation callback.
The default remains Native, with no Eigen or LBFGS header dependency. A thrown
callback aborts the run without replacing the method's previous result.

The optional weight adapters refine a near-boundary candidate by checking the
quadratic on the segment to its largest-weight vertex. An exact 0/1 vertex is
published only when it minimizes that segment; there is no small-weight cutoff.
The ordinary feasibility, best-vertex energy and full KKT checks still decide
acceptance. This handles vertex solutions, not arbitrary lower-dimensional
faces, and does not certify a global minimum for an indefinite model.

For CMake consumers, request and link the optional component:

```cmake
find_package(autoqc REQUIRED COMPONENTS sdk gto native mixing_lbfgs)
target_link_libraries(my_scf PRIVATE autoqc::sdk autoqc::gto autoqc::native
                                    autoqc::mixing_lbfgs)
```

Set `AUTOQC_EIGEN_ROOT`, `AUTOQC_LBFGS_LITE_ROOT`, and `AUTOQC_LBFGSPP_ROOT`
to explicit source or installation roots at configure time. No download or
system-wide fallback search occurs. These header-only dependencies compile
with the consuming target's compiler, standard library and flags; the SDK
does not vendor or install their sources. Tested sources are Eigen 3.4.0,
Lite `a96c50e3fdf8b5278577522a2c5e75766c8670bb`, and LBFGS++
`1695839b5c4c3448ca13680ff954d7606c7e3d0f`; other revisions are unverified.
In a source build, `AUTOQC_ENABLE_MIXING_LBFGS=ON` enables the target and its
maintained mixing tests using the same three roots. It defaults to OFF.
An installed consumer can request the component independently of that build
option. A missing dependency fails a required component; an optional component
is reported unavailable, while ordinary `core` consumers remain usable.

## Optional Kramers Hermitian eigensolver

`utils/kramers.hpp` provides `KramersEighWorkspace(2*n, byte_limit)` and
`KramersEighInto(H, eigenvalues, vectors, workspace, byte_limit)`. This is a
standard Hermitian problem in the **explicit paired basis** `[u, Theta u]`:
`H = [A, -conj(B); B, conj(A)]`, with `A=A†` and `B=-Bᵀ`.
The complex B block is skew-symmetric, not anti-Hermitian. Both halves of H
are checked, not silently projected. It returns n ascending independent
eigenvalues and 2n eigenvector columns `[U, Theta U]`; column j uses
`eigenvalues[j % n]`. This ordering is not globally ascending over 2n columns.
Arbitrary local strides and conjugated input are packed into compact column
storage; distributed views and output aliasing are rejected. Input is preserved.
Preflight failures and nonzero backend status leave caller outputs unchanged.
The Hermitian and time-reversal checks use a relative complex magnitude
tolerance. If both component magnitudes are at most half the limit, the
triangle inequality proves acceptance. All other entries use the full complex
magnitude. The same bound skips redundant magnitude evaluations when finding
the maximum input scale.

KR is enabled by default with `AUTOQC_ENABLE_ZQUATEV=ON` and requires
`AUTOQC_ENABLE_NUMERICS=ON`, MKL LP64. CMake fetches upstream
`qsimulate-open/zquatev` revision `1c9249f554fc749e27ed510bf54e168db6d0277b`
into the build's `_deps/` directory. Configuration checks all seven numerical
source/header hashes and the complex dot ABI. Repeated builds reuse the sources.
The four upstream translation units compile unchanged with the project toolchain;
a generated private bridge keeps upstream namespaces/headers out of the public API.
The BSD-2 notice is installed under `share/autoqc/licenses/zquatev.LICENSE`.
`autoqc::native` links KR transitively; standalone consumers can request the
`kramers` component and link `autoqc::kramers`. The `core-only` preset disables KR.
Core-only consumers need no zquatev. Without that component,
nonempty `KramersEighInto` returns `std::to_underlying(LapackError::kUnavailable)` (-10000).

The query's `controlled` field describes caller-provided `LapackWorkspace<complex<double>>`:
`(2n)^2` complex values and n real values. `external_bytes` reserves upstream's
per-call `(6100+223*n)` complex temporary; `Bytes()` includes both. Caller inputs,
outputs and BLAS/runtime allocations are additional. No AutoQC allocation occurs
in execution, but the unchanged upstream solver allocates every call and can throw.
BLAS is locally limited to one thread; concurrent calls have not been validated.
The initial backend is MKL only; OpenBLAS and cross-compilation are rejected.

`KramersGeneralizedEighWorkspace(2*n, byte_limit)` and
`KramersGeneralizedEighInto(H, S, eigenvalues, vectors, workspace,
metric_cutoff, byte_limit)` solve `HC=SCε` by canonical metric whitening.
Both H and S must use the same explicit paired basis. S is diagonalized in pairs;
directions with `s/s_max <= metric_cutoff` are removed together. The default
cutoff is `1e-12`; zero metrics and negative eigenvalues below
`-relative_tolerance*s_max` are rejected. Tiny roundoff-negative directions are
discarded. This is rank truncation, not an indefinite-metric solver.

`KramersEigenReport.rank` is the retained complex dimension `2*r`; `info` is the
backend status. Caller capacities remain n values and a `2*n × 2*n` vector
matrix. On success, the first r values and first 2r columns `[U,Theta U]` are valid;
unused entries are zero. On failure outputs remain unchanged. With rank loss,
only `X†(HC-SCε)=0` is required; the omitted-space AO residual can be nonzero.
For full rank, the original equation holds. In both cases `C†SC=I` on valid columns.

The generalized query reserves four `(2*n)^2` complex blocks and `2*n` doubles,
plus one live upstream temporary. It makes two sequential zquatev calls, each
with an external allocation, and reuses the blocks for whitening, GEMM and staged
publication. Inputs and outputs are additional. This convenience solve repeats
metric diagonalization each call; it is not yet an SCF plan with cached whitening.

`KramersMetricWorkspace(d, byte_limit)` and
`KramersMetricInto(S, X, workspace, metric_cutoff, byte_limit)` expose the same
whitening step for reuse with a fixed S. X is a caller-owned d-by-d matrix;
its first `report.rank` columns satisfy `X† S X=I` in paired order, and remaining
columns are zero. The query accounts for two d-by-d complex blocks, d doubles
and one upstream temporary; X itself is additional persistent storage. Failures
leave X unchanged. Retain X and its source AO/metric identity together, and
rebuild after either changes. No global cache or hidden ownership is introduced.
A caller can form `X† H X`, use `KramersEighInto`, then backtransform with X;
this avoids repeating the metric solve. The convenience generalized interface
uses this preparation internally but still prepares each call.

Native 2C and RKB AO pairing are available through `SpinorKramersOrderInto`
(see `gto-integrals.md`). `scf/krhf.hpp` supplies the native 2C orbital policy and
`KRHF` facade, including cached whitening, explicit interleaved partners and
even closed-shell filling. The Hamiltonian selects native 2C or 4C RKB
physical policies and JK; RKB shares positive-energy selection with DHF. Low-level `KramersEighInto` columns remain grouped
as `[U,Theta U]`; they cannot feed contiguous ascending-energy filling without
that reordering. RKB AO mapping alone does not supply these physical constraints; use the
Hamiltonian-aware facade for 4C SCF. Paired RKB rank truncation currently
requires full rank. KR-constrained second-order/stability remains incomplete.
X2CAMF is available through a compile-time Hamiltonian policy; heavy-element
and finite-nucleus validation remains incomplete.
