# Coulomb 积分的 RI 与 Cholesky 分解

## 手动使用

`df.hpp` 中的 `autoqc::DF` 沿用 [PySCF 手动准备密度拟合对象](https://pyscf.org/user/df.html)的用法。
显式构建一次，把 `Molecule()` 交给现有方法。原始分子的积分保持不变。

```cpp
#include "df.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

int main() {
  constexpr auto plan = autoqc::Mole::Create()
      .Atom("H", 0, 0, 0).Atom("H", 0, 0, .74)
      .Basis("sto-3g").MaxMemory(128).Prepare();
  const auto mol = plan.Build();

  autoqc::DF ri(mol), cd(mol);
  ri.Build("cc-pvdz-rifit");
  cd.BuildCD(1e-9);
  for (const auto* fit : {&ri, &cd}) {
    const auto hf = autoqc::RHF(fit->Molecule()).Run();
    autoqc::msg::println("rank={} E={:.12f} Eh", fit->GetNAux(),
                         hf.Report().energy);
  }
}
```

需要继续做 MP、CC 或 CAS 时，保留用拟合分子构造的 HF 对象，将它和同一次
`Run()` 的结果交给原有入口。方法及其结果的分子快照共享只读因子。
`Factors()`、`View()` 和返回的 NDArray 是借用视图。普通几何变更后重新构建
DF。一个已成功构建的 DF 不可重绑定。构建失败不会发布部分因子。

| 构建参数 | 可用的 AO 因子 |
| --- | --- |
| `DFSpace::kSpherical`（默认） | 实球谐，包括基于空间 AO 的 GHF |
| `DFSpace::kCartesian` | 实 Cartesian |
| `DFSpace::kSpinor` | 实球谐和复数 LL，适合 native 2C |
| `DFSpace::kRkb` | 实球谐、LL、SS 和 spin-free SS，适合同时做标量约化和 4C |
| `DFSpace::kDirac` | 实球谐、LL 和 SS，适合直接做 4C，拒绝需要 spin-free SS 的调用 |

例如 `ri.Build("autoaux", DFSpace::kRkb)` 或
`cd.BuildCD(1e-10, DFSpace::kRkb)`。只有 Coulomb 项使用拟合；
Gaunt、Breit、导数算符和分开构建的原子参考计算保留各自的积分路径。
不适用的 AO 表示会报错。改变基组、几何或分解阈值后，原因子的身份不能复用。

## 辅助基和 RI

像 [HBr 示例](../examples/25_hbr_4c_nevpt2.cpp) 中的
`DHF(mol).DensityFit("cc-pvtz-jkfit")` 和 `ri.Build("cc-pvdz-rifit")`，
辅助基组字面量在编译时绑定 SDK 内的只读数值。运行期的名字可传 `std::string_view`。
省略名字时按实际轨道基组和元素选择。度量、截断秩和三指标积分在运行时计算。

对已有的 `constexpr` 分子规格 `spec`，可以提前检查辅助基和三指标因子的尺寸。

```cpp
constexpr auto fit = autoqc::DFPlan<spec.NumShells()>(spec, "autoaux");
static_assert(fit.AuxiliaryCount() > 0);
static_assert(fit.Factors().Bytes() <= spec.MaxMemoryBytes());
const auto mol = spec.Prepare().Build();
autoqc::DF ri(mol);
ri.Build(fit);
```

目录生成时保存 AutoAux 每个角动量通道的首指数与长度，可用
`AutoAuxPlan::ForEach` 在常量求值中逐壳展开。`constexpr` 轨道基携带默认拟合基的候选绑定。
自动选基时，`constexpr DFPlan` 为每套选中的命名辅助基保存独立绑定，混合基也无需读文件。
运行期文件和自定义视图仍走动态路径。
`fit.Auxiliary()` 记录建辅助分子的驻留与峰值字节，两者均已包含
`compiled_bytes` 的静态数据预留。`Factors()` 按未截断秩计费，`MetricBytes(root)` 区分主进程
和其他进程的度量工作区。实际保留秩由数值分解确定。给定秩和剩余额度后，
`Panel<T>` 用同一份壳行前缀分配各 rank 的工作，计入每个并发 worker 的缓存。
上例的容量检查只覆盖因子。`fit.Memory(retained, owner, ranks)` 还计算辅助分子、
度量与最小面板的分阶段峰值，可接入[跨阶段预检](memory_plan.md)。
`fit.CommunicationBytes(retained, ranks)` 给出各接收方的有效载荷总量，包含保留秩、
变换矩阵和配对行，排除协议与网络开销。按拥有者逐行广播时可与各 rank 的
`Stats().received_bytes` 增量之和核对。分组交换的配对行不计入该广播计数器。

`Build()` 按中心从安装的 [Basis Set Exchange](https://www.basissetexchange.org/)
快照查找。以原轨道基组的完整身份匹配目录，再检查元素覆盖。先尝试同名
`-jkfit`、`-rifit`，def2、STO、3-21G 和 6-31G/6-311G 系列还尝试
`def2-universal-jkfit`。无匹配项的中心用 AutoAux。ghost 保留基组元素，
无基函数的裸核不生成辅助函数。无需联网或安装 Python。相关能用的
`-rifit` 对 SCF 的误差可能更大，精度敏感时请单独指定辅助基。

`Build("def2-universal-jkfit")` 强制使用指定名称，缺少基组或元素时报
`BasisError`。也可先构造 `AuxiliaryBasis aux(mol)`，用 `aux.Name(i)`
检查每个有基函数的中心，或将自定义辅助分子通过 `Build(aux.View())`
传入。辅助视图只在构建时借用。

`Build("autoaux")` 强制生成全部辅助基。按
[Stoychev、Auer 和 Neese](https://doi.org/10.1021/acs.jctc.6b01041) 与
[ORCA AutoAux](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html#automatic-generation-of-auxiliary-basis-sets-autoaux)
的默认尺寸和 tight B 设置，由归一化收缩函数的平均半径求有效指数，
由允许的角动量耦合确定各通道偶比级数的范围。使用全电子原子序数，
没有 ECP 专用缩减。弥散基可能导致辅助度量近线性相关。

启用 libcint 时用其两中心和三中心 kernel。仅有 mdgint 时把辅助 primitive
精确分成同中心、各半指数的角函数和 s 函数，沿用原收缩归一化。
mdgint 要求主基和辅助基的角动量都不超过 6，超限会拒绝。
实 Coulomb 度量采用 canonical 正交化，第三个参数是绝对特征值截断
（默认 `1e-10`）。`GetNAux()` 返回截断后的秩。按 AO 对面板做
`B = Xᵀ I`，其中 `Xᵀ V X = 1`。相对论处理参考 BAGEL 的
`src/df/reldf.cc`、`reldffull.cc` 和
[PySCF 的 spinor RI](https://pyscf.org/_modules/pyscf/df/r_incore.html)，
LL 和 SS 共享同一个实辅助变换。

对实球谐辅助基，libcint 和 mdgint 都能直接给出 SS 的四个实 Pauli
分量。若标量分量为 `s`，其余三个分别乘 `iσx, iσy, iσz`，则自旋矩阵的
第一行为 `(a,b)=(s+iz,y+ix)`，第二行为 `(-conj(b),conj(a))`。
RI 只对白化和通信所需的第一行做存储，交换两个空间 AO 时取
`(conj(a),-b)`。先借用 LL 的输出区暂存这两项，完成 SS 的自旋耦合后
再填 LL。spin-free SS 直接取 `real(a)`。该关系来自算符和实辅助基，
不要求分子轨道满足时间反演对称性。在耦合自旋基中，每一行实标量或 Pauli 因子都与时间反演对易。
按 `[u, Θu]` 排列，右下块等于左上块的复共轭，左下块等于右上块的负复共轭。
因此只变换前半行。部分迹和一般复输入仍计算两半。

## CD 和数值约定

`BuildCD(tolerance, space, backend, light_speed)` 无需辅助基。参考 eT
`src/solvers/cholesky/eri_cd_class.F90` 的壳对候选筛选和分块更新。
每批从最大剩余对角元所在壳对中选至多 16 个候选，用 GEMM 扣除已有列，
在批内重新选主元。保留已接受的列，无需先建立全对矩阵。
四个壳都在同一中心时，角动量之和为奇数的 Coulomb 积分严格为零。
每个 SS 对增加两次微分，仍可按同一宇称规则跳过这些积分。
默认最大剩余对角元阈值为 `1e-8`。`MaxResidual()` 仅对 CD 有效，
它度量残差对角元，无法直接给出总能量误差界。

实 AO 取含对角的对称对。RKB 在实 Hermitian 对坐标下联合分解 LL 与 SS，
非对角实部和虚部带 √2，SS 对用于选主元时乘 `(1/2c)²`。
LL 和 SS 电荷算符在时间反演下不变。若 `Θφ_k = η_k φ_k̄`，则
`(ij|lk) = η_k η_l (ij|k̄l̄)`。两个伙伴都在原壳层内。跨壳层的反向矩阵元
可直接从同一块四中心积分读取，同壳层沿用直接索引以保留对角元的舍入方式。
近简并主元的次序与最终列数可能随浮点舍入变化，停止判据仍为最大剩余对角元。
若采用非默认光速，应传入同一光速。所有返回的 SS 因子遵循未缩放的
GTO 约定。spin-free SS 取解耦自旋基中两个对角块的平均。
`Factors().Real()`、`Factors().Spinor()` 与
`Factors().Spinor(true)` 的轴均为 `[Q,μ,ν]`。每个因子是 Hermitian 矩阵，
两对间做双线性乘积 `(pq|rs) ≈ Σ_Q B[Q,p,q] B[Q,r,s]`，右因子不取共轭。

## 收缩与内存

`GtoSpinorTransform` 按壳层准备实球谐与原生旋量之间的系数及其伴随，
每行至多四项。设 `m` 为旋量 AO 数，`StorageBytes(m)` 在编译期给出映射的容量。
准备时直接枚举非零系数，省去每个角动量的稠密临时矩阵。
`DF` 和非拟合的旋量变换复用这个表示。四分量拟合 J/K 的 LL 投影在 `m < 128`
且预算允许时仍用稠密矩阵，保持小体系 Fock 的求和次序。

三个壳中心重合且角动量和为奇数时，反演对称性使三中心 Coulomb 积分为零。
SS 块的两个动量算符保持总奇偶性。该规则只用于精确重合的中心。

- `GetJKInto<T>(density, j, k)` 写入调用者的矩阵。复数空间 AO 密度的实部、
  虚部分别与实因子收缩。对从空间 AO 拟合得到的二分量 Coulomb，单个密度可
  在解耦自旋基中做 J/K，再变换回原基。一般密度保留四个自旋块，声明为
  Hermitian 时用三个块。联合 RKB 拟合仍用原生 LL、SS 因子。四分量显式传
  `GetJKInto(RkbHamiltonian<>{}, density, j, k)`。重复执行可用既有
  `WithJK` 接口复用工作区。完整辅助面板直接借用只读因子，尾块只在准备时补零。
- `AO2MOInto(request, output)` 用四组轨道选择得到指定的 MO 块。
  `AO2MOFactorsInto` 可只变换一对并选取一段 Q。bra 系数取共轭。
  `FittedMOPairPlan<T>(n, p, q, representation).Bytes()` 给出单线程、
  行主序输出的临时字节数。n 是单个分量的 AO 数。系数面板共用
  `n*(p+q)` 个元素，每个工作线程另需 `n*min(p,q)`、实转复时的
  `n*n` 及需转存时的 `p*q` 个元素。多线程时可指定 Q 行数、线程上限、
  可用字节和是否转存。四指标变换先为两侧较大的工作区和最终写回留出
  空间，再选择一次保留的 Q 行数。相同的有序 MO 对共用一份因子。
  [Wick 构建期生成](wick.md)负责 J/K、AO→MO、普通和反对称积分块的收缩。
- 以 `DFSpace::kDirac` 或 `DFSpace::kRkb` 建立 RI 或 CD 后，含 SSSS 的 Dirac–Coulomb 可从
  DHF、WMK 接到内部收缩的 NEVPT2、CASPT2 和 MRCISD。沿用原 HF 与
  MCSCF 结果调用，例如 `NEVPT2(hf, cas).Run(ctx)`。相关空间按能谱选取
  正能电子列，冻结轨道仍贡献闭壳层能量和势。该四分量 MR 入口拒绝
  Gaunt、Breit、不含 SSSS 和无拟合因子的参考。二分量 X2CAMF 中的
  原子 Breit 修正与此限制无关。
- 需要四指标的既有方法可按壳块、MO 块或完整数组读取拟合积分。
  例如固定轨道本地 MP3–MP6 可直接用三指标块，CCSD 仍需要 MO 积分块，
  部分轨道导数和分布式路径仍会物化四指标数组。自动微分不会对辅助基选择、
  度量截断或 CD 主元选择求导。
- 受控内存与分子共用 `MaxMemory` 预算，包括准备期、驻留因子和执行工作区。
  每组完整因子占 `rank × n² × sizeof(T)` 字节，n 为该组的 AO 数。
  `kDirac` 省去 `kRkb` 的一组复 spin-free SS 因子，保留全部 SS 积分。
  超预算会失败，
  不自动写盘。外部库工作区独立管理，估计的预留量不等于进程实际占用。
- 对满足 `D = w Cocc Cocc†` 的密度，SCF 可以按辅助面板投影占据列，
  复用 `B_Q Cocc` 计算 J 和 K。四分量路径共享 LL、SS 投影，混合块用
  共轭转置恢复。RKB 的 LL、SS 和两个交叉项串行执行，共享一个工作区。
  每组不可变因子的尾面板至多补零一次。`FittedJK::FactorWorkspace`
  和 `ProjectionWorkspace` 可按已知维度在编译期计算常驻矩阵与单线程投影上界。
  准备期按剩余字节数限制并发数，投影与一般密度收缩只计两者峰值。
  一般密度或连单线程投影也放不下时沿用密度矩阵收缩。
  当 LL 由实球谐因子展开时，可以先把大分量占据列变到非耦合基，
  用实 Wick 投影同时处理两种自旋的实部和虚部，在空间基中计算 J，
  最后把 J、K 转回原基。
  在该路径上，SS 投影用因子矩阵的偶数行同时作用于 `C_S` 和 `ΘC_S`，
  再由时间反演补齐奇数行。这一步仅依赖因子对称性，也适用于未配对占据。
  联合 CD 主元的部分迹不足以重建 LL，因此保留复投影。
  旋转矩阵或尾块放不下时先退回原复投影。
- KRHF 对每对 RKB 基函数采用相同的度量缩放，仍检查完整度量。
  只有时间反演偶的拟合因子和逐列严格配对的占据轨道同时满足条件时，
  每对只投影一列。另一列贡献共轭电荷和时间反演后的交换矩阵。
  任意初猜、破缺配对的轨道和一般响应密度不享有这个约化。

## MPI 与 OpenMP

已有 `ExecutionContext& ctx` 时，各 rank 按相同次序调用集体接口。

```cpp
autoqc::DF ri(mol);
ri.Build(ctx, "def2-universal-jkfit");
const auto hf = autoqc::RHF(ri.Molecule()).Run(ctx);
```

根进程构造度量变换并广播，避免简并辅助空间在不同进程上选取不同的基。
各 rank 分担三中心壳行，进程内用 OpenMP，各自持有归并后的完整因子。
跨节点优先分组交换各自持有的下三角壳行。分组不可用或元数据超预算时，
按拥有者依次广播，展开后才发布只读因子。
内存上限按进程计，增加 rank 数不会减少每份 AO 因子的驻留空间。
不传 `ctx` 的 `Build`、`BuildCD` 和独立的 `GetJKInto` 都是本地操作。
`cd.BuildCD(ctx, 1e-8, DFSpace::kDirac)` 按壳对在进程间循环分工。
进程内各线程使用独立的积分工作区，优先从 SS 对开始动态领取任务。
各进程归并残差面板，按同一顺序选取主元。主元之间
有数据依赖，增加进程不会并行化这部分工作。

集体 SCF 按 Q 面板分工。对已验证占据列的四分量 Dirac–Coulomb 联合拟合，
每个 rank 只归并 J 和 K 的 LL、SS 下三角及 K 的完整 LS 块。
同一个密度缓冲即可容纳这些数据，根进程按 Hermitian 关系恢复其余元素。
其他密度、单独请求 J 或 K 以及其他相互作用保留完整归并。
严格 SCF 的单通道大矩阵迭代，在梯度尚未达标且无人读取中间报告时，
可以延后计算完整的 `C†SC − I` 缺陷。收敛判定、最终报告和进度回调保留原检查。
RKB 重叠矩阵严格分块且无需删列时，分别求解两个度量块，用全局谱上限判定
线性相关。KRHF 保留每对相同的缩放和时间反演检查。正交化矩阵也严格分块时，
投影和回变换复用两个非零块。存在耦合或需要删列时仍使用完整度量。

WMK 按第一自由指标划分三个混合积分块。每个 rank 变换自己负责的
`B[Q,p,:]` 行，按 Q 分块交换占据列 `B[Q,p,i]`，通过 Hermitian 关系
恢复 `B[Q,i,p]`。每行由一个 rank 累加所有 Q 面板。
跨节点时只传输下三角轨道对，按各块的共轭规则补齐另一半。
其他两个块与第一个块重合的连续占据前缀也只传一次。
计算梯度时，每个 rank 可从本地 Q 段的 `B[Q,i,p]` 选出 `B[Q,i,j]`，
只归并正规序哈密顿量和广义 Fock 矩阵。单电子和经典能项只计一次。
四分量试步可按电子轨道分摊自由指标，用复共轭和电子对交换组合四个变化项。
密度收缩仅跳过精确为零的项。在四分量单位旋转处，若轨道生成元允许的
电子态与占据轨道组合足够少，响应矩阵只保留这些行和列。非旋转态的梯度
仍完整保留，用于坐标变换的二阶项。内部收缩 MR 的半正则化使用
同一轨道变换，各 rank 分担非等价积分块并复用临时空间。只有构建时已
证明积分对称性的块才能在接收端用置换和共轭恢复。

旋量 MRCISD 的外轨道对达到 48 对时，先变换三指标因子，再逐个固定第一个
外轨道，用 Wick 生成的收缩计算并反对称化积分行。该路径省去完整四指标
外轨道张量及其旋转。单态全 Fock CASPT2 和分块外轨道的 MRCISD
可以按 Wick 输出分工。各 rank 需能驻留同一份跃迁密度，详见
[内部收缩方法的存储与并行约定](icmr.md)。

CASPT2 用 GMRES 求解时，若完整历史放不下，`ICStorage::kAuto` 先预留
HDF5 缓冲，再用各 rank 都能容纳的列数交替保留 Arnoldi 向量和预条件向量。
只有超出的历史向量才读写磁盘。显式内存或磁盘模式保持原有语义。
全 Fock CASPT2 和 MRCISD 的求解器按坐标分块。每个进程只接收自己持有的
最终算子像，虚移位所需的中间算子像和最后的能量计算仍使用完整向量。

CCSD 的分布式路径先按 Q 变换三指标因子，再由各 rank 构建自己持有的
MO 积分块。本地实 RCCSD 利用电子对置换只保留 6 种独立块，实 UCCSD
的 αα、αβ、ββ 分别保留 6、9、6 种。基于实空间 AO 的复 GHF 路径
先合并两个自旋分量的轨道对，再按 Wick 方程做反对称化，不能使用实
八重对称性。这里的 GHF 路径不代表任意原生 2C 或 4C 的 CCSD 参考。

实 RCCSD 和实 MRCISD 可将外轨道收缩 `(ca|db) X[cd,…]` 分为交换偶、奇两个
独立矩阵乘。偶分量保留对角，非对角分别用 `(Xcd + Xdc)/2` 和
`(Xcd − Xdc)/2`，输出用和、差还原。两部分都参与同一个 Wick 节点，
不要求试向量具有预设的交换对称性。该路径仅用于驻内存且预算允许的块。

本地拟合 RCCSD、UCCSD 和 GCCSD 中，Wick 在编译期识别只依赖固定输入的中间量。
RCCSD 流式写盘路径保留独立的内存计划。
预算充足时，首轮保存后续迭代仍会读取的结果，后续直接从缓存读取。
T1、T2 和外轨道算子参与的节点每轮重算。缓存只用于当前求解，
空间不足时按原计划逐轮计算。直接使用 `PrepareRepeat` 的调用方在更改
固定输入前要调用 `Reset()`，包括原地更新。

Wick 生成收缩图时，按输出轴的位置统一内部置换和式的自由指标名。
各项的指标域、自旋、共轭、顺序及相对系数一致时，可以复用同一结果，
整体负号保留在使用该结果的节点上。公开输出保留原有轴顺序。
共享中间量的生存期可能延长，内存计划按生成后的实际依赖计算。

分布式 Wick 计划在编译期按输入依赖确定每个中间量的层级。对于
`(ca|db) X[cd,…]` 的固定左输入，装载时按 `(ab,cd)` 一次排好每块数据。
全局块坐标和边界块大小不变，后续 GEMM 直接读取该布局。每个通信阶段
内，相同层级的不同输出块可以交给同一组 OpenMP 线程，优先处理预计工作量
较大的块。一个输出块始终由同一线程按方程顺序累加。固定积分与随振幅变化
的任务分组执行，重复迭代时只重算后者。

中间块按方程生成顺序分配。相同网格优先让相同坐标落到同一进程，
块数少于进程数时轮换起始进程。只在所有输入都已驻留或已另有接收请求，
且估计工作量不超过每元素两次操作时，跨节点的消费者可以在原接收缓冲区
计算该中间块。计算仍安排在原接收阶段，唯一的全局写入者和归并顺序不变。
