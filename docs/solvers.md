# 通用矩阵无关求解器

实现为 C++23 头文件，不依赖分子、积分、MPI、HDF5 或 Enzyme。
`solver.hpp` 放共同契约，默认 `NDArraySpace` 与对角预条件器在 `ndarray.hpp`；
`orthogonalization.hpp`、`eigensolver.hpp`、`linear_solver.hpp`、`mixing.hpp` 按算法族包含。
需要 QR、白化、Ritz 或历史拟合的入口使用已有 LAPACK；PCG、MINRES、GMRES、FGMRES
和向量 Gram–Schmidt 可在 `AUTOQC_ENABLE_NUMERICS=OFF` 下使用。

## 调用方式

算法采用函数接口，配置与计划只读。算子、预条件器、monitor 是模板 callable；
可写结果、工作区和历史状态显式传递，不保存在共享 solver 对象或全局注册表中。
数值内核会修改约定的输出/scratch，并不宣称这些内核是无副作用的纯函数。

```cpp
#include <array>
#include "utils/linear_solver.hpp"
#include "utils/msg.hpp"

std::array<double, 3> rhs{1, 2, 3}, initial{};
auto action = [](auto x, auto y) {
  for (std::size_t i = 0; i < 3; ++i) {
    y.At({i}) = (2.0 + static_cast<double>(i)) * x.At({i});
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
厚重启同时旋转 V、AV；容量、保留方向和暂存均计费。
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
仅 FGMRES 放宽 P 的固定线性假设。小问题采用增量 Givens，不形成 H†H；
小 R 秩亏时返回 breakdown 并保留最后完整 iterate，不三角除零或宣称最小范数解。

线性真实 residual 为 `||b-Ax||`，阈值 `max(atol,rtol*||b||)`。
检查点/疑似收敛/重启重新验证，residual replacement 重启整个相关递推。
`max_iterations` 是内步数，restart 数另列；`max_matvecs` 严格包含初始和最终验证。
无验证预算时不标记成功。`final_verified=false` 时 true_residual 为 NaN，
last_verified_residual 单独保留，不把旧 residual 贴到新解上。
Eigen 仅 available_roots 前缀有数值输出，逐根 verified/status 决定可用收敛子集。

## DIIS 与 Anderson

`MixingHistory` 是调用方的显式 ring cursor。`PushMixingHistoryInto` 复制 supplied state/error
到预计划 snapshots 并返回新 cursor；复制 cursor 不备份数值，也不能与旧 cursor 并行修改同一存储。
state/error 可以是不同维度/存储；state 必须接受 error 拟合的系数域（实系数可组合复状态）。history capacity 固定，满时覆盖最旧一项。

DIIS 取最新误差 e_m，构造 `D=[e_i-e_m]`，由稳定向量 QR 加小 R 的 SVD 解
`min ||e_m+D*gamma||`；`c_i=gamma_i,c_m=1-sum(gamma)`。
输出 `(1-damping)*x_m+damping*sum(c_i*x_i)`。fitted_residual 是阻尼前的拟合量，
不是外层收敛判据。启用时机、rank cutoff、系数范数上限均显式；失败返回最新 supplied state。

Anderson 使用调用方给出的 `f_k=G(x_k)-x_k`，h 是差分容量，计费 h+1 snapshots：
`gamma=argmin ||f_k-DeltaF*gamma||`，
`x_next=x_k+beta*f_k-(DeltaX+beta*DeltaF)*gamma`。
本版 state/error 绑定同一个 Space 实例；失败回退 `x_k+beta*f_k`。
新点的真实 `G(x)-x` 由调用方重新评估。默认复状态采用实化 Space；
复系数还必须显式使用 `DiisWorkspace<std::complex<double>>` /
`AndersonWorkspace<std::complex<double>>`（或同名 scoped 门面的模板参数）；默认工厂要求实化 ErrorSpace/Space。

`WithDiisWorkspace/WithAndersonWorkspace` 用现有自动资源执行作用域 continuation；
history 与 output 仍显式。所有借用 workspace/snapshot 都必须在 continuation 内结束。
低层 `DiisWorkspace/AndersonWorkspace` 及 `MixingWorkspace` 可供显式 allocator 重复使用。

## 资源、线程与边界

Workspace plan 使用现有 ModuleMemoryPlan，完整计费 basis/AV/Z、restart 双份暂存、
残差/候选/fresh-check、历史、索引、实/复/整数 LAPACK work 和对齐。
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
work.reductions 计逻辑 Dotc/Gram/Norm 请求，norms 单列；不是底层 MPI collective 次数。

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
