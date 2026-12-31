# SCF 基础设施

按方法包含 `scf/rhf.hpp`、`scf/uhf.hpp`、`scf/rohf.hpp`、`scf/ghf.hpp` 或 `scf/dhf.hpp`，使用相应的 `RHF(mol)`、`UHF(mol)`、`ROHF(mol)`、`GHF(mol)`、`DHF(mol)`：默认 atom 球平均原子密度初猜、
canonical metric 正交化/删秩、CDIIS、密度/Fock damping、level shift、in-core/direct J/K。
方法驱动默认单线程，可通过 `WithExecution` 配置节点内并行。残差与轨道正交性诊断直接使用通用 `MatmulInto(policy, ...)`，与 JK 共用 `threading.hpp` 的阶段预算契约。小矩阵按成本估计保留串行路径，已有 OpenMP team 内不再创建线程组。独立 `SCFWorkspace` 可通过末参数 `ExecutionPolicy` 显式传入同一预算，默认串行；非串行策略要求 BLAS 能力快照支持单线程执行。第三方 BLAS/OpenMP 内部内存仍须另计。DHF 已有完整 RKB 精确 Fock 的基本自洽路径；UNO 独立后处理见下文。已有 SFX2C1e、SO-X2C1e、X2CAMF 原子嵌入、KRHF、EDIIS/ADIIS、原生 SOSCF、AH/CIAH/TRAH 及显式自动后备；已有显式 KDIIS 轨道优化入口；完整相对论方法矩阵和困难体系验收等仍待完成。
默认 GTO 后端为 mdgint；主打 RHF/UHF/GHF、对应 SFX2C1e、DHF 和 X2CAMF-HF。
SFX2C 的 `p.V.p` 与 X2CAMF 的 spin-free SSLL/SSSS 均由 mdgint 提供；
这些路径不要求 libcint。可显式 `.WithBackend(GtoBackend::kLibcint)` 选择 libcint；
SAP 等额外功能仍遵循各自的后端限制。

DHF 的完整验收以 PySCF `scf/dhf.py` 为功能基线，包含其委托接口；下述
RKB J/K、单电子组装和基本自洽路径尚不代表 PySCF DHF 的全部功能已覆盖。


```cpp
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

const auto mol = autoqc::Mole::Create().Atom("H", 0, 0, 0)
    .Atom("H", 0, 0, 1.4).Bohr().Basis("sto-3g").MaxMemory(32).Build();
const auto result = autoqc::RHF(mol).Run();
autoqc::msg::println("E = {:.12f}, converged = {}",
                     result.Report().energy, result.Report().converged);
```

链接安装 SDK 的 `autoqc::sdk`、`autoqc::gto`、`autoqc::native`。
各方法是独立的 CRTP 派生类：`RHF : HartreeFock<RHF, double>`、
`UHF : HartreeFock<UHF, double>`、`ROHF : HartreeFock<ROHF, double>`、`GHF : HartreeFock<GHF, std::complex<double>>`。
共享 `scf/driver.hpp` 的准备流程与 `scf/iteration.hpp` 的 `SCFWorkspace` / `SCFResult`；方法通过
`Filling`、`MakeFrame`、`DensityBlock`、`OneBodyInto`、`FockInto` 提供差异行为，
不使用 restricted/spin-mixed 布尔标记或虚函数。链式设置返回具体派生类型。
专家迭代内核仍接受普通函数，不要求用户算法继承基类；普通调用无需包含 driver。
`scf/checkpoint.hpp` 也不隐式引入具体 HF 方法。已移除原 `scf/hf.hpp` 聚合入口。
DHF 使用 `scf/dhf.hpp`；X2C Hamiltonian 使用 `scf/x2c.hpp`，KRHF 使用 `scf/krhf.hpp`。
`WithSpin(Nalpha-Nbeta)` 设置 UHF/ROHF 自旋；默认取电子数奇偶对应的最小自旋。
RHF 要求偶数电子和零自旋。`WithOptions(SCFOptions)` 设置循环上限、能量/
梯度/密度阈值、相对 overlap cutoff、damping 与已有 `MixingOptions`。
`damping` 保持原有密度混合含义；`fock_damping` 和 `level_shift` 是独立控制，默认均为 0。
达到循环上限返回 `converged=false`，不放宽阈值。


初猜通过 `.WithInitialGuess(InitialGuessKind::kMinao/kCore/kAtom/kHuckel/kModifiedHuckel/kSAP)` 选择。
各方法及 `MakeInitialGuess` 统一默认 `kAtom`；2C/KR 和 DHF 复用同一选择。
`kCore` 为显式的一电子初猜；显式 `kMinao` 对齐 PySCF 2.14 的 ANO 参考与
NRSRHF 占据，通过运行期跨基组 overlap 和保留秩度量逆投影，不做全局电子数重标定。
原子占据和 ANO 列映射为 constexpr 数据；数值积分、投影、对角化仍在运行期执行。
SDK 预编译 `basis/ano-rcc.0.nw`，其占据列已逐元素匹配 H–Cm 的参考 ANO 数据。MINAO 和 AVAS 绑定时核对目录身份。

`kAtom` 使用 `mol/atomic.hpp` 的 `BuildAtomicProblem` 构造中性孤立原子，保留该中心的
基组和核模型；`MakeAtomicReference` 复用 SCF/DIIS，按角动量平均磁分量、求解径向广义
本征问题并设置球平均分数占据。H 的一电子原子不添加自相互作用。相同元素、完整基组身份
和核模型只求解一次，再嵌入各中心；ghost 密度为零，不影响邻近核势。原子不收敛会明确报错。
`kHuckel` 复用这些已占原子轨道，构造 `Hii=εi`、`Hij=0.875*Sij*(εi+εj)`，在最小
原子轨道空间求解，再按分子电子数占据；UHF/ROHF 使用各自自旋人口。奇数电子的自旋和保留
最后一个单占轨道，与 PySCF UHF 自旋和一致，不沿用其仅用于 RHF 的 helper 丢弃奇电子的行为。
`kModifiedHuckel` 使用能量相关系数 `K=1.75+Δ²−0.75Δ⁴`，
`Δ=(εi−εj)/(εi+εj)`、`Hij=K*Sij*(εi+εj)/2`；对角元仍为 `εi`。
零分母或非有限系数明确拒绝，不静默退回普通 Hückel。
UHF/ROHF 默认不添加自旋破缺扰动；GHF 的初猜自旋混合见下文。
UHF 可显式调用 `WithInitialSpinMixing(angle)`，对生成初猜的 HOMO/LUMO 作
alpha/beta 反向旋转。angle 单位为弧度，范围 `[0, pi/4]`，省略参数为 `pi/4`；
默认关闭，0 可关闭，仅允许 `Sz=0`。旋转保持 S 度量正交性和各自电子数，
复用初次对角化的轨道，不增加数值缓冲、Fock 或对角化调用。
显式密度、投影轨道和 checkpoint 输入保持原样；显式选择的 core 初猜也可混合。
无占据轨道或保留空间没有虚轨道时不旋转。此选项不改变科学身份，也不保证找到最低解；
复用的是所选初猜产生的轨道，不承诺与 PySCF 的 MINAO 回退有相同迭代轨迹。

`kSAP` 从原子拟合势叠加构造 `Hguess=T+Vnuc+Ve`，在分子 AO 的 S 度量中
对角化、按电子数占据得到初始密度。它不运行原子 HF 或 DFT，不需要交换关联泛函
或数值积分网格；正式迭代的 Hamiltonian 和 JK 不变。拟合使用 SDK 预编译的
`sap_grasp_large.1.nw`，原始系数 `c` 生成权重 `-c` 的单位电荷高斯势，
不按轨道基组归一化；绑定时校验数据身份。只请求势积分，跳过不需要的动量势核。
这与 SAP-X2C 是不同功能，二者只共用拟合数据和势积分。

```cpp
auto result = autoqc::RHF(mol)
    .WithInitialGuess(autoqc::InitialGuessKind::kSAP)
    .Run();
```

当前 SAP 势积分要求显式 libcint 后端，缺失时拒绝，不改变默认 atom。
点核/有限高斯核各用实际裸核势；ghost 只保留 AO，不产生拟合势源。
拒绝完整核电荷与基组元素不一致的 ECP/有效电荷替代。奇数电子保留一个单占轨道；
不沿用 PySCF 2.14 RHF SAP helper 只双占 `N/2` 个轨道而少一电子的行为。
UHF/ROHF 的原始猜测仍为自旋和密度各半，方法的实际自旋占据在首个物理 Fock 后建立。
专家接口 `MakeSAPDensity(mol,request,cutoff,byte_limit)` 返回自旋和密度，
借用 Mole 的分配资源；Mole 或其资源 owner 必须覆盖返回 buffer 的寿命。
度量删秩使用已有 `WhitenInto`，保留空间容纳不了电子数时明确拒绝。

这些初猜可用于五种 HF：GHF 为自旋对角嵌入，DHF 经球谐→spinor 变换只初始化 LL 块，
后续保留已有 RKB 分阶段初始化。原始初猜先构造一次物理 Fock，再生成符合当前方法占据的
起始行列式；这次构建计入 `exact_fock_calls`。`WithInitialDensity` / 精确 restart 的严格粒子数
与 ROHF 行列式检查保持不变，不能把任意非法密度当作已收敛态。

跨基组初猜可以直接 `.WithInitialGuess(small_basis_result)`；`orbitals/projection.hpp` 的
`OrbitalProjectionWorkspace` 通过 `S_target^+ * S_cross * C_source` 投影，按请求逐列归一化。
目标 Hamiltonian 决定 frame 时，可显式使用
`.WithInitialGuess(small_basis_result, hamiltonian).Run(hamiltonian)`；新的 KRHF
无需先运行一次，已有其他 2C/4C 结果也不改变这里明确指定的目标 frame。
不把投影误称为轨道正交化；消失的占据轨道、错误 frame/电子数、非法 alias 与预算不足会拒绝。
高层立即保存投影密度，后续不借用源结果。

显式密度和投影初猜同时保存目标 AO frame，执行前校验身份与尺寸；
相同维度不能代替相同坐标约定，例如改变 RKB 光速时必须显式重新投影。
同一 frame 的初猜仍可用于其他 Hamiltonian，严格 restart 另外校验 Hamiltonian 身份。
选择内建初猜会清除旧绑定；StableOPT 临时替换初猜后恢复原密度及其 frame。

HDF5 轨道入口为：

```cpp
#include "scf/checkpoint.hpp"
#include "scf/rhf.hpp"

// 从文件恢复源分子、基组及轨道；large_mol 是目标分子。
auto source = autoqc::LoadSCFOrbitals("small.chk");
auto result = autoqc::RHF(large_mol).WithInitialGuess(source).Run();
```

跨基组 checkpoint 投影支持球谐、GHF 自旋分块、native 2C spinor，以及复数 RKB，
要求相同通道数和表示布局。native spinor 使用复数 spinor overlap，不作球谐自旋块复制；
不隐式转换 2C 与 4C。普通 `X2CHF` 可沿用单参数轨道初猜。
RKB 使用大/小分量各自的交叉度量，在平衡坐标中统一截断和逐轨道归一化，并处理
源与目标不同的 `small_component_scale`。投影本身不保证保留目标正能子空间；
DHF 仍通过物理 Fock 的电子分支重新占据，不把源 Dirac-sea 轨道作为电子。
文件名入口拥有源分子和轨道，读取后允许删除文件；复数轨道显式使用
`LoadSCFOrbitals<std::complex<double>>`。它校验完整 generation，但只读取分子、轨道及占据等
必要数值，不加载 D/F/S/H；不是恢复方法配置的通用工厂。原有源方法重载仍可用。
MINAO/atom/Hückel 原子参考限全电子 H–Cm；SAP 拟合数据覆盖 H–Og，
数值验证范围单独报告。不静默回退 ECP/缺失参考；VSAP 不在当前 HF 范围内。
所有初猜准备内存来自 Mole allocator，原子 SCF 热循环与预分配投影执行不新增 AutoQC 堆分配；
BLAS/LAPACK/libcint 的内部内存另计。完整 SCF/性能验收尚未完成。

`result.Report().initial_guess` 单独记录本次初猜的 `atomic_calculations`
和 `exact_fock_calls`。atom/Hückel/modified-Hückel 只统计实际求解的唯一原子，
等价中心复用不重复计数；MINAO、SAP、core、已提供/投影/restart 密度为零。
原 `Report().exact_fock_calls` 仍只统计分子主循环，DHF preliminary stages 仍
另计。原子一电子 Fock 构建也计一次调用，即使该次无需 JK。
这些成功 Run 的计数不包含 Hamiltonian/AMF 原子准备，不能称为进程总 Fock 次数。

低层 `MakeAtomicDensity`、`MakeHuckelDensity`、`MakeInitialGuess` 可在参数末尾
传 `InitialGuessReport*`，成功后覆盖该值，失败保留原值；数值结果和资源来源不变。
`WithAtomicReferences` 直接返回同一计数。诊断是普通值，不保存原子结果或新增缓存；
当前 checkpoint 仍仅保存原有选定诊断，不序列化这组准备计数。

`Report().hamiltonian_preparation` 分开记录本次 Hamiltonian 准备实际执行的
原子 HF 数和精确 Fock 回调数。初猜与 Hamiltonian 各自独立准备；只在各自内部
复用等价原子，不跨用途共享求解或缓存。`AtomicPreparationReport` 是这两组计数的
公共值类型，`InitialGuessReport` 保留为别名。

`X2CAMF::Into` 返回本次准备计数；自定义单电子策略可返回同一类型，已有 void
或其他返回类型仍兼容（不自动推测其内部成本）。`X2CMP::PreparationReport()`
记录构造模型时的原子 HF；之后 `Run(model)` 只复用模型，不重复计入本次准备。
`X2CAtomicModelDensitiesInto` / `X2CModelPotentialInto` 可在末尾传报告指针，
成功时覆盖，失败保留原值。初猜和 MP 的报告输出均预检与借用分子数据的重叠，
发现重叠时在数值分配/写出前拒绝。这里不统计额外的 JK-only picture-change 收缩、
失败准备或第三方内部工作，也不把两组计数混入分子主迭代。

ROHF 共用一套轨道，保存两个自旋密度及物理 Fock；`Coefficients(0/1)` 相同，
`Energies(0/1)` 均为 Roothaan 有效本征值。闭壳层按有效能量排序，开放壳层
在其余轨道中按多数自旋的物理 Fock 对角值选择，允许非连续下标和 beta 多数自旋。
`Fock(h)` 始终是物理 Fock；CDIIS/收敛使用两自旋残差之和，不能分别取范数再相加。
若 `Pc=Dminor*S`、`Po=(Dmajor-Dminor)*S`、`Pv=I-Dmajor*S`，有效 Fock 为
`Fc + A + Aᵀ`，其中 `Fc=(Fa+Fb)/2`、`A=Poᵀ*(Fminor-Fmajor)/2*(Pc-Pv)`。
这是标准 closed/open/virtual Roothaan 分块的等价式，复用本轮已消费的 J/K 缓冲，
包含构建投影算符共 4 次矩阵乘；不增加迭代分配。每轮只对角化一次。
当前 ROHF 初猜/恢复要求两个自旋密度满足正确粒子数、`D*S*D=D` 和嵌套占据空间；
不静默投影不合法输入。密度 damping 会破坏该契约，明确拒绝非零 `damping`；
可用 `fock_damping` 混合迭代用的 Roothaan Fock，保留行列式占据。
已验证 H2 闭壳层、Li/OH、正负自旋、独立分块公式和轨道旋转有限差分。

GHF 使用复数 `2*nao` 密度，轨道占据 0/1，总电子数固定，不固定 Sz，也不提供
`WithSpin`。AO 顺序为全部 alpha 后全部 beta；`AOFrameLayout::kSpinStacked`
和原生 spinor 即使维度相同也不可互换。空间 ERI 仍借用实 s8，不展开自旋 ERI。
四个密度块一次提交给已有混合类型 J/K；J 的两块对角输出均为 `J[Daa]+J[Dbb]`，
交换保留 aa/ab/ba/bb 四块。当前也计算两个未使用的非对角 J 块，尚未优化。
GHF 支持显式复数初猜和 `.chk` 密度恢复；一电子积分的实临时量在准备阶段释放，
SCF 迭代不新增数值分配。
GHF 的内建 MINAO/atom/Hückel/modified-Hückel/SAP 空间密度默认加入
`D_ab(i,i)=0.05*D_aa(i,i)`、`D_ba=D_ab†` 的小幅自旋混合，对齐
PySCF 2.14 的 GHF 初猜行为，帮助离开封闭壳层驻点。S 的非对角自旋块为零，
因此不改变初猜的 `Tr(D*S)`；第一轮物理 Fock 后重新形成合法行列式。
它不限定最终自旋，也不是稳定性保证。`WithInitialSpinMixing(strength)`
接受有限的 `[0,1]` 系数，0 恢复未扰动的内建猜测。该参数属于执行/初猜策略，
不改变 Hamiltonian/方法身份。显式 core、用户密度、checkpoint 和跨基组投影
保持原输入；独立 `MakeInitialGuess` 仍返回未混合的低层密度。
准备期直接写入已有密度，无附加数值 buffer；普通 RHF/UHF/ROHF 路径不调用此钩子。

维护回归覆盖 O2/cc-pVDZ1：未扰动 GHF 可停在较高闭壳层解，默认混合得到
与独立 PySCF 相同的较低解。He/H2/H2O/CH2/O2/C/F/F- 的合法四类 HF ×
in-core/direct 亦有单线程外部数值对照；困难非共线体系和完整性能矩阵仍待验收。

已知矩阵维度、通道数和历史长度时，`SCFWorkspace<T>::Plan` 可在编译期计算
迭代工作区的偏移与 `Bytes()`。该值含混合算法、矩阵和本征求解缓冲区。
J/K 积分、返回结果和后端内部工作区单独计费。准备时仍按实际保留秩和可用
容量选择本征求解配置。

`SCFWorkspace<T>::Run(problem, filling, state, build_fock, initial_density, orbitals)`
是共享专家内核。最后两个参数可省略，默认独立优化各通道；ROHF 通过静态轨道更新策略合并残差与占据。`build_fock(state, effective)` 填写真实 Fock 与迭代 Fock，
不能改变输入密度；当前能量公式固定为 HF 的
`Enuc + 1/2 Σspin Tr[D(H+F)]`，不是任意 DFT 能量泛函。
密度 `C occ C†` 仅在非零占据的首尾列之间执行 GEMM，跳过两端恰为零的占据；
保留区间内的空洞、分数占据及复数共轭，不使用数值截断，也不假定占据连续。
复用已有工作区，全零占据直接产生零密度。
普通轨道更新在维数至少 64、LP64 工作区合法时使用共享 Eigh 的分治驱动；
小矩阵保留 QR。若计划容量超过显式 `SCFWorkspace` 字节限额，准备期改用 QR，
两者都放不下则在分配前拒绝；上游 allocator 申请失败仍直接传播。
scalar/real/integer 容量全部计入 `Bytes()`，执行不增加分配。度量初始化仍用 QR；
Kramers、点群等自定义轨道求解器保持各自路径，不过共享 workspace 仍预留上述容量。
该阈值是已测 CPU/后端的性能策略，不改变 Hamiltonian、占据规则或收敛标准。
CDIIS 使用实系数及正交空间的 `X†(FDS-SDF)X` 残差，复数矩阵保留共轭。
报告梯度为该矩阵的 Frobenius 范数，密度变化为 AO 矩阵 Frobenius 范数。
收敛候选经过一次不混合的本征更新和新的精确 Fock 检查；报告能量/Fock
始终对应当前密度。`exact_fock_calls` 是实际构建次数，`iterations` 是密度更新次数。

结果拥有分子快照、S/H、D/F/C、能量/占据及科学身份；普通用户不传 allocator。
其资源来自 Mole 的共享预算，结果可比原 Mole 和方法对象活得久；结果返回的数值
view 仍须在结果存活时使用。删秩时 C 保留 n×n 容量，尾列为零；能量/占据查询
只返回保留秩。SCF workspace 复用 `TensorMemoryPlan`、LAPACK 和 `MixingWorkspace`，
迭代无新增 AutoQC 分配；第三方 BLAS/libcint/HDF5 内部申请不属于该预算，其各自内存占用尚未独立归因。

`scf/jk.hpp` 的独立 J/K 接口不依赖 SCF 驱动。普通用户可用同步准备作用域，
allocator、runtime 和 workspace 均由入口管理：

```cpp
#include <array>
#include "scf/jk.hpp"

// mol 以及调用方的 density/j/k 矩阵已存在。
autoqc::GtoRequest request(autoqc::GtoBackend::kLibcint,
    autoqc::GtoOperator::kCoulomb, autoqc::AoRepresentation::kSpherical);
autoqc::WithJK(mol, request, autoqc::JKAlgorithm::kDirect,
    autoqc::GtoSymmetry::kS8, 1, [&](const auto& frame, auto& workspace) {
      const std::array input{autoqc::DensityView<double>{frame, density.AsConst()}};
      const std::array output{autoqc::JKOutput<double>{j, k}};
      autoqc::GetJKInto(workspace, input, output);
      // 可更新 density 并重复 GetJKInto，沿用本次准备。
    });
```

`WithJK<A,T>` 的 A 为积分标量、T 为密度/输出标量；实积分与复密度使用
`WithJK<double,std::complex<double>>`，原生 spinor 使用复积分及显式 s1。
包含 `scf/rkb.hpp` 后，第四参数可改为 `RkbHamiltonian<physical>{}`，
由模板固定 DC/Gaunt/Breit、SSSS 和 Coulomb 模型。RKB 的 request 必须为
spinor Coulomb；是否允许第三方内存仍由 `request.memory_mode` 显式决定。

回调只借用 frame/workspace，必须同步完成且不能将其保存到作用域外；函数不返回
这些借用对象。调用方拥有 D/J/K，入口不创建额外结果副本。准备与数值分配来自
Mole allocator；可选末参数 `execution, byte_limit` 受 Mole 上限约束，另计本地
runtime/context 对象。原 plan/workspace 的输入输出与外部 payload 计费不变。
回调抛异常时释放本次准备，已完成的输出不回滚；之后可重新调用。
该入口是本地执行，不初始化 MPI，不支持在已有 OpenMP team 中创建 runtime。
需要自行控制准备寿命、context 或共享 plan 时，继续使用下面的专家接口。

对于 SOMF 等非 Coulomb 算符，可显式准备积分—密度收缩；不需要运行 HF：

```cpp
constexpr std::array scripts{
    autoqc::JKContraction("ijkl,kl->ij"),
    autoqc::JKContraction("ijkl,jk->il"),
    autoqc::JKContraction("ijkl,li->kj")};
autoqc::GtoRequest soc(autoqc::GtoBackend::kLibcint,
    autoqc::GtoOperator::kP1VXP1, autoqc::AoRepresentation::kSpherical);
soc.components = 3;
// density: [nao,nao]；vj/vk/vk2: [3,nao,nao]，均由调用方持有。
autoqc::WithJK(mol, soc, scripts, [&](const auto& frame, auto& workspace) {
  const auto d = autoqc::DensityView<double>{frame, density.AsConst()};
  const std::array inputs{d, d, d};
  const std::array outputs{vj, vk, vk2};
  autoqc::GetJKInto(workspace, inputs, outputs);
});
```

`kP1VXP1` 仅支持 libcint 的实 spherical/cartesian 三分量核；mdgint、spinor
和错误分量数均拒绝，不切换后端。结果保留 libcint 原始符号，不自动加入 SOMF
组合系数或相对论物理因子。每个表达式明确决定密度指标顺序，不隐含转置或
Hermitian 投影。输出始终带首个 component 轴，包括标量算符的 `[1,nao,nao]`。

用户自定义 `get_jk`（包括 SOMF）以节点内 OpenMP 为并行边界，不提供 MPI 收缩。
此重载使用 `JKContractionWorkspace`，只支持同一 AO frame 的四个不同积分指标、
两个密度指标及剩余两个输出指标。采用串行 direct shell 流水，准备轴映射和有限
shell 缓冲区，不存整张 ERI；多个表达式共享一次 shell 积分。准备期计入密度副本、
私有输出、脚本、积分 scratch 和调用方 payload，受 Mole/显式 byte_limit 约束。
执行复用资源；不声称第三方内部零分配或多线程加速。重复调用读取新密度，支持
assign/accumulate；可预检的 shape/frame/alias 错误不修改输出。一次 workspace
不能并发重入。完整多分量 GTO `Into` 暂不开放，应使用 `ComputeBatch` 或上述收缩。

`JKPlan<A>` 借用不可变 `MoleView`，准备 `kInCore` 或 `kDirect` 积分。
大型（≥256 MiB）实 libcint s8 payload 在本地外层 OpenMP 准备阶段先分区触碰存储，
降低按壳层分散写入的首次触页开销；4096 字节是调优粒度，不依赖系统页大小。
这一步计入准备时间，不增加缓冲区或改变积分计算，完整 `Into` 仍负责赋值每个代表值。
`JKWorkspace<A,T>` 为固定 RHS 数准备私有密度、J/K、积分块和面板。
`GetJKInto(workspace, densities, outputs, with_j, with_k, write)` 同步执行。
Mole、allocator 和 plan 必须比 workspace 活得更久；所有调用方 view 必须存活。

Direct 和 InCore 模式均可显式传入半开任务区间：
`workspace.Compute(densities, outputs, with_j, with_k, write, JKTaskRange{begin,end})`。
`TaskCount()` 给出当前收缩的任务数；各区间无交且覆盖整个域时，partial J/K
之和等于完整结果。Direct 的任务仍是 canonical integral batch，原有 OMP
kernel 负责积分对称展开；`DirectTaskCount()` 保留 Direct 专用约束。
InCore s8 以规范 pair 行划分，其他布局以 J/K 计划的有界 K 面板划分，
复用现有 SIMD/GEMM/packing，不展开整张 s8。单 rank 的完整范围使用原完整核。
`JKTaskRange{begin,end,step}` 还可表示步长为正的循环任务序列，默认 step=1；
`Count()` 返回其实际任务数。MPI 服务按 rank 循环分配 canonical task，
分散不同角动量和物理积分分量的代价，不创建逐 quartet 映射表。
准备期按实际 rank 数冻结各阶段的循环分工和任务/积分计数；执行期只选择
对应的 LLLL/SSLL/SSSS 阶段，不重算分工。常驻元数据为 O(1)，没有代价采样
或逐 quartet 映射表。各 rank 的本地 kernel 使用其执行策略中的 OMP 预算。
空区间在 assign 模式写零，accumulate 模式保持旧值；非法范围在写出前拒绝。
`TaskBatches(range)` 返回实际积分调用数；InCore 收缩为零，与面板任务数分开。
`JKReport::integral_batches` 是本次实际提交的 canonical batch 数，
`shell_quartets` 仍表示原 plan 的逻辑域，不能逐 rank 相加。
native spinor 的球谐 Coulomb 转换也使用这个区间；分配任务前须共同核对
`DirectTaskIdentity()`、`DirectTaskRepresentation()` 和 count，不能按外层 spinor
plan 的完整 quartet 数划分后让转换核重复计算全域。

`scf/collective.hpp` 的 `SCFJKService<T,JK>` 是 collective SCF 的 JK 服务层。
先在各 rank 用 local-only context 准备相同 JK，再共同构造 service 和调用
`service.Run(root_callback)`。只有 root 执行 callback，其中可重复调用
`service.Compute(...)`；所有 ranks（包括 root）计算自己唯一的任务区间。
服务按 version/sequence/opcode/representation/RHS/size/symmetry/density-version
字段发布请求，复用已分配的 density/partial J/K，归约到 root 后才应用输出累加。
root 在两次请求之间失败会发 Fail；worker 失败在归约之前共同协调。
每个请求在计算前核对冻结的任务身份，服务期间更换 Coulomb/SSSS 缓存会拒绝；
单 rank 直接使用局域输入输出，多 rank 的相邻 J/K payload 合并为一次归约。
Finish 结束此服务阶段，之后的 SCF 结果发布须由独立固定阶段完成。

RKB 的 `Compute(..., level, optional<JKTaskRange>)` 也可消费阶段内的任务区间。
用 `TaskCount(level)` 查询当前 LLLL/SSLL/SSSS 域。Direct 中 SSLL 与 LLSS
共用一个任务，保留 coupled kernel；InCore 中两者分别消费已有收缩面板。
Pauli 的一个 pair-matrix 任务可执行 SSLL 和 SSSS，
也可读取已显式准备的 SSSS 缓存。因此 `DirectTaskBatches(range,level)` 表示实际
积分调用数，不一定等于任务数。空片写零或按请求保持旧输出；非法范围在写出前拒绝。
这些局域接口不调用 MPI，完整域调用仍使用原来的 OMP 执行方式。

`SCFJKService<complex<double>,RkbJKWorkspace,DiracCoulombLevel::kSSSS>`
在同一服务中接受 `Compute(...,level)`，选择准备期冻结的阶段分工，并发布
显式阶段字段；J/K 系数、分量排列和原有 full/spin-free Coulomb/Gaunt/Breit 约定
由 RKB workspace 保留。服务返回全局实际 integral batches 和完整逻辑 quartet 域，
不把 rank-local 的逻辑计数求和。SSSS 缓存必须在构造服务之前准备，各 rank 的
任务身份、缓存状态和数值模型必须一致；服务期间改变缓存/任务身份会共同拒绝。

service 借用 context、workspace 和 allocator；三者均须活过本阶段。
准备期检查 `min(byte_limit, context.MemoryLimit())`，计入已有 JK、固定控制对象、
`3*rhs*n²*sizeof(T)` staging 和调用方提供的 `other_live_bytes`；
后者必须包含共存的结果、输入和其他 scratch。`PreparedBytes()` 已含 JK 报告的
第三方 external payload，不能再次相加。执行期不新增 AutoQC 动态分配；
MPI、BLAS、OpenMP 内部分配仍是外部开销。
当前 `mf.Run(ctx, hamiltonian)` 的 Direct/InCore 均已接入
RHF/UHF/ROHF/GHF/native X2CHF、DHF、2C/4C KRHF 及对应
`Method<H,W>::Bind` 门面。KRHF 的表示仍由显式 Hamiltonian 类型决定。
所有 ranks 共同调用；root 沿用本地迭代器，各 rank 只计算分配给自己的 JK 任务。
S/Hcore 由 root 的 local-only context 准备，接收容量先共同准入；Finish 后按固定
阶段发布字段化 report、D/F/C、占据和轨道能量，成功后才替换 `LatestResult()`。
每个 rank 的返回结果独立持有本地 Mole/资源共享所有权，可活过 context/runtime。
`RunWithOptimizer(ctx, optimizer, hamiltonian)` 复用相同响应服务；
`RunWithMixingOptimizer(ctx, weights, hamiltonian)` 和
`RunWithSMH(ctx, options, hamiltonian, start_cycle)` 中的策略只在 root 执行。
当前要求 Mole 的显式每 rank 内存上限不超过 `ctx.MemoryLimit()`；
JK 声明的外部容量在本地 Run 及 collective 准备后持续预留分子和进程额度，
覆盖 service、solver、优化器和响应的同时存活期；退出或失败时归还。
求解器准备使用当前可用额度，不能再使用被 JK 外部容量占用的预算。
预留不增加受控 allocation 计数，不表示已测量 MPI/BLAS 内部分配。
本地独立 response 及 KR／双群轨道求解同样在使用期间预留已知外部容量，
回调结束或异常退出时归还。第三方库仍自行分配和释放内部 workspace，
不要求使用 AutoQC allocator；此处只约束 AutoQC 后续可用预算。
合并第三方容量与 solver 峰值的完整准入审计仍未结束。
已验证 1–4 ranks × 1/2 OMP 的分子与收敛策略；不是性能或跨节点验收。
DHF 的 LLLL/SSLL/SSSS staging 沿用原迭代器；显式初始密度仍跳过 staging。
其 Run、2C/4C KRHF 的 DIIS/KDIIS/SOSCF/AH/CIAH/TRAH/SMH 继续使用
同一响应服务。初猜和轨道优化在 root 执行，MPI worker 不重复执行迭代器。
InCore 当前在每个 rank 独立准备并持有完整 ERI，每份均计入该 rank 的内存限额；
MPI 分配的是收缩任务，尚不分布 ERI 存储或首次积分构建。分子 Run/response 和
Dirac/KR 准备入口通过 `JKContractionPolicy` 将 context 的线程预算与 BLAS 能力
传入通用 InCore einsum；Direct 与最多四个 RHS 的 s8 保留专用 worker 路径，
避免嵌套线程数相乘。专家显式传入的 einsum policy 不会被覆盖。首次准备成本与稳态
收缩时间须分开报告，不能据此宣称整个计算已获得同样加速。
`WithResponse(ctx, reference, consume, byte_limit, hamiltonian)` 复用同一
Direct/InCore 服务，为独立响应提供一般实/复扰动的精确物理势；RHF 可显式选择
`WithResponse<SCFStabilityChannel::kRHFSpinBreaking>`。所有 ranks 共同进入，
只有 root 执行返回 void 的 `consume(response, remaining_bytes)`；其借用的
response/workspace 只在回调内有效，回调结果不隐式广播。各 rank 检查参考的
收敛、frame/Hamiltonian 身份及容量，root 提供数值扰动。回调抛错通过服务 Fail
协议使其他 ranks 退出，不替换 `LatestResult()`；回调已写入的自有输出不保证回滚。

`AnalyzeStability(ctx, method, reference, options, hamiltonian...)` 在上述服务上
复用现有物理轨道 chart 与本征求解器。root 选择诊断控制参数并求模，所有 ranks
参加每次响应；服务 Finish 后按字段发布完整 `SCFStabilityReport`，不发送 C++
对象的内存映像。`Method<H,W>::Bind` 同样支持，绑定后省略 Hamiltonian 参数。
内部、RHF 自旋破缺及既有合法 chart 的数学约束不变；该值接口不返回重启轨道。
`WithSCFPhysicalResponse(ctx, ...)` 是 root-only 的同步专家回调入口。

`mf.Stability(ctx, options, hamiltonian...)` 返回各 rank 独立持有的重启轨道和密度，
不修改最近结果。root 在同一响应服务中完成诊断和回溯；Finish 后先发布逐字段报告，
共同检查并分配接收空间，再广播数值。分配失败共同退出，不发布半成品；返回值可在
方法、Mole 和 context 销毁后继续使用。底层数值缓冲区仍使用分子 allocator/lease。

`mf.StableOPT(ctx, options, hamiltonian...)` 复用本地的诊断、旋转、重收敛循环。
只有能量降低且收敛的结果才替换 `LatestResult()`，原初猜配置和旧结果快照保留。
显式目标使用 `source.Stability(ctx, target, options, ...)` 或
`source.StableOPT(ctx, target, options, ...)`；绑定的 H×W×Sym 接口自动传递两侧模型。
目标的数学兼容性和既有约束释放规则不变，不隐式改变 Hamiltonian。
控制 collective 顺序的循环上限、梯度下降许可、诊断域及重收敛路径须在各 rank 一致；
本征求解和回溯的数值控制由 root 决定。零循环预算只诊断，失败保留最后接受的结果。

自定义 JK 的 collective 准备见下节；完整同时存活内存审计、
全 SCF 性能和跨节点验证仍属于本次 goal 的必须完成范围。

| 输入 | 支持 |
| --- | --- |
| 实 Coulomb | s1/s4/s8 in-core；canonical shell direct |
| 复数 spinor 或其他 rank-4 kernel | s1；使用原始 GTO 数值 |
| 密度 | 实/复、任意非 Hermitian、负 stride、共轭读取、多 RHS |
| 输出 | 独立 J/K、赋值或累加、合法 stride；拒绝 alias |

约定为 `J[pq] = Σrs g[pqrs] D[sr]`、`K[ps] = Σqr g[pqrs] D[qr]`。
`DensitySymmetry::kHermitian` 是调用者的数值契约，不是数值验证或投影。
实积分、实密度、一个或两个 RHS 的 S8 行核 K 收缩将完整八项轨道分为 `B+Bᵀ`；
四项先写既有私有工作区，再合并两个方向，对角项自然出现两次。
J 及边界轨道保持通用公式；除下述三个复数 RHS 的混合 Hermitian 路径外，
复数、多 RHS、小尺寸与低预算 fallback 保留通用公式。
B 本身不声明对称性，不能将它的一半丢弃。执行期不申请新内存。
J 所用的严格下三角密度组合 `Dsr+Drs` 每次执行先写入同一工作区，保留原求和顺序；
不加倍对角元，也不复用上一轮的数值。
两个 RHS 在每次执行时分别打包成连续私有平面，复用单 RHS 的 SIMD 行核；仅当
两个密度均声明 Hermitian 时使用上述折叠，混合声明沿用一般密度的行核。
n≥24 时，串行及并行准备期均在预算允许时为每个 worker（含主线程）分配两组 `rhs×n²` double scratch，
计入 `ControlledBytes/PreparedBytes`；不足时使用原有交错布局核。打包和输出布局
恢复均复用这些平面，所有 worker 密度先复制完再转换，避免读取已被转换的主缓冲。
170 AO、两 RHS、16 workers 的两组 scratch 共占 14,796,800 字节。仅计算 J 或 K、
assign/accumulate、负 stride 和原地址数值更新沿用相同公开契约。
串行借用同一行核，不创建 OpenMP team；未提供 context 时也可使用。
按累计 packed 积分数量划分连续 canonical 行，固定各 worker 的输出归属及合并顺序；
相同 worker 数下保持相同累加顺序，不承诺不同线程数之间逐位相同。
验证及成对性能记录见 `tmp/perf/scf-20261102/uhf-s8/` 与 `spatial-s8/`。

`SCFDeterminantFunctional<Potential, density_symmetry>` 默认 `kGeneral`；显式选择
`kHermitian` 要求物理 state 的密度通道满足该契约。内置 SCF 依据编译期 space
绑定和标准 `DensityBlock` 函数身份传递该声明：初始密度仍沿用既有 Hermitian
数值容差验证，后续由 `C occ C†` 及保持 Hermitian 的更新构造。自定义 density
hook 和 GHF spatial 的自旋交叉块保持 `kGeneral`；该策略不改变一般密度响应。
独立验证、性能收益及不利结果见 `tmp/perf/scf-20261102/incore-hermitian/`。
RKB、Gaunt、Breit 的物理符号与 c 因子由上层 Hamiltonian 施加；本层不施加。
`AOFrame` 绑定 AO 排列、径向数值、坐标与表示；核势及电子电荷单独属于方法身份。
同维度异 AO frame 会拒绝，数值变化每次重新读取，不用指针地址推断缓存有效性。

分配使用显式 allocator；普通 Mole 消费者应传 `molecule.GetAllocator()`。
准备期限制为 molecular `MaxMemoryBytes()` 与显式上限的较小值，计入 plan、
调用方 D/J/K、私有结果、面板和已知第三方 payload。`ControlledBytes()` 是
workspace 的自有动态字节，不包括 plan、调用方及外部库。
`ExternalPayloadBytes()` 不代表 libcint/BLAS 的完整进程 RSS。
执行不增加 AutoQC 动态分配；预检错误不修改输出。

当前 RHF/UHF/ROHF/GHF 每轮都全量构建 J/K。增量恒等式 `V[D] = V[D_last] + V[D-D_last]`
不降低预分配容量；它需要结合密度相关筛选才可能减少积分工作。目前 direct 尚无该筛选，
因此未引入增量缓存或开关。RHF 使用自旋求和密度，`V = J - K/2`；UHF 为
`Vσ = J[Dα] + J[Dβ] - K[Dσ]`。物理势与 DIIS 迭代 Fock 始终分开。

实 Coulomb s8、1–4 个密度及单线程 auto/serial 策略下，in-core 顺序读取每个
独立积分一次，同时累加 J/K，不分配 ERI 面板。RHS 数在准备时选择固定实例；
对角和 pair 相等时只加入不同的置换。J 使用 `Dsr+Drs` 的非对角贡献，最终
展开对称自由 pair；K 保留全部非对称分量，复数密度也不假定 Hermitian。
实标量 `WithBorrowedCoulombResponse` 可借用一份已准备的球谐 s4 矩阵。
矩阵须使用与响应相同的 AO 帧、积分后端和默认筛选，保留完整的 pair-exchange
对称性，且数值未乘哈密顿量的 Coulomb 系数。调用方负责所有 rank 上副本一致、
同步调用期间的寿命与共享预算。J/K 直接读取规范行，复用原有任务分工和约简。
其他 in-core 组合复用 `SymmetryEinsumPlan` 的线程/BLAS 能力快照；实密度 J
使用规范 pair 输出后展开，复数密度仍使用 dense 输出。大批量及显式 GEMM/batch
策略保留有界面板路径，不在 Execute 内展开整张 s8。
direct 的实 Coulomb 同样使用规范 pair 的 J 和完整非对称 K 累加，RHS1–4
在调用入口选择固定实例，更多密度使用同一公式的动态循环。spinor/其他算符
保留显式有序指标及 pair-exchange 约定，不套用实 s8 对称性。
当前 direct binding 只允许一个线程、每次消费一个 shell quartet；线程私有
归并、批处理及 JK 密度筛选待实现。
多个调用可共享只读 plan，必须各有 workspace 和输出；多线程执行尚未验证。
测试覆盖独立四指标 oracle、复数/非对称密度、原始 spinor kernels、重复执行、
低预算、无执行分配、坏输入与输出 alias：`unit_test/scf/jk_test.cpp`。

`scf/checkpoint.hpp` 提供显式 serial HDF5 保存和恢复：

```cpp
#include "scf/checkpoint.hpp"

const auto path = autoqc::SaveSCFCheckpoint(result, ".", "scf.chk");
auto method = autoqc::RHF(mol);
method.WithBackend(autoqc::GtoBackend::kLibcint);
const auto restart = autoqc::LoadSCFCheckpoint(method, path.View());
const auto resumed = method.WithRestart(restart).Run();
```

结果入口内部使用 Mole allocator 和串行 ScratchSession；根目录必须已存在，
每次调用在其中新建独立 run 目录，返回拥有路径文本的 `ScratchPath`。
它保留完整 checkpoint，结束临时 I/O 资源；不是覆盖指定完整路径，也不会在 Run 中自动保存。
需要控制路径和保留政策时，仍可用 `SaveSCFCheckpoint(session, result, "scf.chk")`
显式传入 `ScratchSession`。两种入口共用相同序列化和完整 generation 提交。
一个完整 generation 保存分子/基组/max_memory、科学身份、S/H/D/F/C、能量/占据
及迭代诊断。Load 校验全部必需数组和方法/自旋/几何/基组/AO 身份，再读取密度。
`restart.Densities()` 是借用视图，要求具名读取对象持续存活；禁止从临时读取对象取出该视图。
`WithRestart` 复制初始密度，允许释放读取对象；Run 重新计算积分和精确 Fock，
不沿用保存的收敛标志或 DIIS 历史。可改变内存限额、backend 和收敛参数。
严格 restart 仍需调用方提供相同 Mole；跨基组轨道初猜使用上文独立入口。
collective 入口在所有 ranks 的 `Run(ctx)` 返回后调用：

```cpp
const auto path = autoqc::SaveSCFCheckpoint(ctx, result, directory, "scf.chk");
const auto restart = autoqc::LoadSCFCheckpoint(ctx, method, path.View());
autoqc::CollectivePhase(ctx, [&] { method.WithRestart(restart); });
const auto resumed = method.Run(ctx);
```

`SaveSCFCheckpoint(ctx, ...)` 只由 root 进行串行 HDF5 事务，完成后共同发布状态和
拥有文本的路径。目录、文件名、generation、数值来自 root；各 rank 必须同意科学身份、
frame、分子的 layout/state 身份、维数和通道数；相同 AO frame 不允许忽略电荷或核定义差异。
所有 ranks 的容量预检完成后 root 才开始文件操作。文件根目录须已存在，peers 不要求能访问它。
`LoadSCFCheckpoint(ctx, method, ...)` 和 `LoadSCFOrbitals(ctx, method, ...)`
复用同一 schema 校验，仅 root 读取；所有 ranks 在数据广播前完成分子快照和接收缓冲区准入。
路径由 root 提供，其余读取控制及科学定义必须一致。失败共同退出，不返回部分 restart，
不改变方法的最近结果。返回对象不保存 communicator，可独立存活于原 Mole 和 runtime 之后。
H×W×Sym 绑定接口同样适用；`with_orbitals=true` 还发布轨道和占据。
`WithRestart` 仍是可分配内存的本地 setter，collective 流程中用上面的共同 phase 协调失败。
受控缓冲区使用分子 allocator，HDF5 内部缓存属于外部内存。自动周期保存、迭代中 I/O
和 MPI 并行 HDF5 SCF checkpoint 不在此接口中。格式不是 PySCF chkfile 格式。
完整代提交约束见 [checkpoint](checkpoint.md)。

## 自定义精确 JK 准备

`method.RunWithJK(prepare)` 对 RHF/UHF/ROHF/GHF/DHF 开放同步准备回调，复用原有
Fock、占据、DIIS/SOSCF 和收敛循环，不在每轮创建 provider。回调签名为：

```cpp
// RHF/UHF/ROHF/GHF；函数对象可捕获用户自己的参数。
auto prepare = [](const autoqc::Mole& owned, autoqc::GtoRequest request,
                  autoqc::JKAlgorithm algorithm, autoqc::ExecutionContext& context,
                  std::size_t rhs, auto&& consume) {
  const autoqc::JKPlan<double> plan(owned.View(), request, algorithm,
      autoqc::GtoSymmetry::kS8, owned.GetAllocator(), context);
  autoqc::JKWorkspace<double> workspace(plan, rhs, owned.GetAllocator());
  return consume(plan.Frame(), workspace);
};
auto result = autoqc::UHF(mol).RunWithJK(prepare);
```

用户可替换 `workspace`，提供 `Compute(densities, outputs, with_j, with_k, write)`；
GHF 需要复数密度，包含非 Hermitian 自旋交叉块。DHF 的准备回调在 `algorithm` 后
额外接收静态 `RkbHamiltonian<physical>` 配置对象，可直接传给 `RkbJKPlan`；
`decltype(model)::kOptions` 可查询其只读参数。workspace 的 `Compute` 末尾
额外接收 `DiracCoulombLevel`，
必须正确处理 LLLL/SSLL/SSSS 初始化级别及请求的 Gaunt/Breit、小分量缩放。
`consume` 校验完整积分 AO frame；自定义 workspace 的输入/输出还经过共享绑定检查。

这是**请求算符的另一种精确实现**，不是替换 Hamiltonian 的入口；实现者承诺相同积分
约定、误差和线性响应，因此科学身份和 checkpoint 兼容性保持不变。近似、缩放或其他
算符不能借此冒充精确 Coulomb。准备必须恰好同步调用一次 `consume`，传播其报告/异常，
保持 workspace/plan 存活直到返回；不得保存借用的密度、输出或回调，也不能在 Compute
临时申请数值内存。动态数据使用 `owned.GetAllocator()`，遵守 Mole 内存上限，外部库
内存另计；没有隐式 fallback。方法和结果均不保留 provider 引用。

与自定义优化器组合时，NR 调用 `RunWithOptimizer(optimizer, one_body, prepare)`，
DHF 调用 `RunWithOptimizer(optimizer, prepare)`；内部响应使用同一个 provider。
H/W 绑定同样公开 `problem.RunWithJK(prepare)` 和
`problem.RunWithOptimizer(optimizer,prepare)`，完整 H 的 metric/core/常数和身份
继续生效。组合 DHF 的 prepare 在相同位置接收实际 model，而不是默认单位权重的
RkbHamiltonian；用 `actual_model.WithJK(...)` 可直接复用带权 RKB plan/workspace。
原生 DHF 也接受 `RunWithJK(prepare,model)` 及
`RunWithOptimizer(optimizer,model,prepare)`。NR/native2C 的 provider 返回未缩放
Coulomb；RKB 的 provider 返回当前模型的完整物理 J/K。权重只能施加一次，
不能将裸 RKB 核或单位系数结果冒充实际模型。KR 沿用六参数准备回调，在其中
显式借用当前 model 准备 2C/RKB J/K。
独立 `WithResponse` 目前仍按方法的内置精确 JK 设置重新准备，不保留该次 Run 的 provider。
尚无保存任意近似 provider 的通用身份/重启协议，也未将此入口包装为 `WithJK(provider)`。

`RunWithJK(ctx, prepare, hamiltonian, optimizer)` 是 collective 入口；后两项沿用方法
默认值（KR 必须指定 Hamiltonian），optimizer 可省略。H×W×Sym 绑定后调用
`problem.RunWithJK(ctx, prepare, optimizer)`，模型由绑定传入。
绑定入口也支持 `problem.RunWithOptimizer(ctx, optimizer, prepare)`，与本地的
自定义 JK＋优化器组合对应，复用同一 collective 执行路径。X2CHF 的 collective
`RunWithOptimizer(ctx, optimizer, model, weights, prepare_micro, prepare)`
转发能量 DIIS 权重优化、微迭代准备和自定义 JK；未提供的参数保持默认行为。
prepare 的参数及局部 allocator/context 与串行入口一致，每个 rank 各调用一次。
root 从原有迭代器内部进入 prepare，在此之前已经保存本次配置和复制初始密度；
回调修改下一次初猜不会改变本次输入。只有 root 执行迭代/优化器，其他 ranks 服务 JK。

MPI provider 除串行 `Compute` 外，须实现 `SCFJKService` 使用的 frame、RHS、容量、
稳定 task identity/representation/count/batch 查询，并支持带 `JKTaskRange` 的局部
贡献计算；DHF/RKB 还需处理各 Coulomb level。现有 `JKWorkspace` 和 `RkbJKWorkspace`
可以直接使用。未知串行 provider 不会被隐式当成可分区的实现，也不会复制完整 JK 再相加。
`SCFJKCapabilities` 继续决定该 provider 的精确 Hessian 能力，service 只转发该能力。

prepare 必须恰好同步调用一次 consume，并保持 plan/workspace 有效直到返回；
它只能使用传入的 local-only context，不自行执行跨 rank collective。
consume 返回的迭代报告仅在 root 有效；最终 `RunWithJK` 返回结果在各 rank 完整一致。
准备失败、漏调/重复调用、服务内错误及回调返回前的异常均共同退出，成功发布前
不替换最近结果。默认内置 JK 路径保留原有准备实现；新检查不进入乘加热循环。

## 独立四分量 RKB 组装

`scf/rkb.hpp` 的 `RkbOneBodyInto` 显式构造大小分量顺序的 `S₄/H₄`，
`RkbJKPlan`/`RkbJKWorkspace`/`GetJKInto` 可脱离 SCF 计算完整物理 J/K。
此头文件只需 gto/native，不依赖 SDK basis catalog。`scf/dirac.hpp` 继续导出这些
接口，并额外提供 Dirac Hamiltonian 和 SCF 轨道策略。
`DiracOptions` 明确光速（默认 137.03599967994）和 Coulomb/Gaunt/Breit；
底层 `GtoRequest` 必须显式指定 spinor、backend、外部内存策略。

显式 context、单 RHS、至少 64 个 4C AO 的 libcint／mdgint direct/full-Coulomb
工作区可在准备期选择实 Pauli 分量路径；mdgint 路径已通过配对构建与局部／小规模 MPI 验证。
mdgint 的 4／16 实通道及工作区由既有 GtoEngine 提供，不经完整 native spinor ERI 中转。SSLL/LLSS 共享四个实积分分量，
直接与复密度的实部/虚部面板做实 GEMM，再合并固定的 2×2 自旋系数；
四个分量及 J/K、LL/SS 收缩通道在编译期分派；分量维并入 GEMM 的行维或求和维，
每个 shell 方向和通道用一次 GEMM 完成四个分量，再统一归并输出，
无需展开完整复数自旋积分块。固定 Pauli 系数按每行唯一非零位置选择自旋分量，
以符号和实虚部交换完成乘法，避免面板准备和归并中的乘零运算。
SSSS 保留编译期非零项展开及独立的合法 shell 轨道；
两条路径均动态分配到 context 的 worker，并复用原有面板容量。
收缩复用现有 BLAS 面板核，最后变回原生 spinor 顺序；一般复密度无需 Hermitian
或 Kramers 假设。J/K 单独选择、LLLL/SSLL/SSSS 分阶段和累加语义不变。
每个 worker 的积分、面板及 J/K，O(nshell²) shell pair 表、变换和额外 CINTOpt
均在准备期计费；可选准备的预算或分配失败会释放部分状态并准备原生路径。
`Compute` 不临时分配或切换资源，任意 stride/共轭密度复用已有缓冲区打包。
`ForEachIntegralBlock` 始终返回原生未缩放 spinor 块；多 RHS、Gaunt/Breit、
spin-free、其他后端和无 context 的调用保留原生路径。MPI 使用已有阶段任务区间和
SCFJKService 归约；积分 worker 不调用 MPI，单 rank 不再是 Pauli 构造限制。
Pauli pair 矩阵按相邻行交替正反方向遍历，降低循环 MPI 分工与角动量排列的相关性，
不新增任务映射表；SSSS 仍只执行实际 bra pair ≥ ket pair 的代表。
`DirectTaskBatches` 按相同遍历计算任意步长区间和缓存后的调用数，
`DirectTaskIdentity` 包含遍历版本；缓存的规范 pair 次序保持不变。
静态外部容量查询是保守上界，实例查询反映实际准备内容；
libcint/BLAS/OpenMP 的其他内部内存仍单列。

固定分子可在上述 Pauli 工作区显式调用 `workspace.CacheSSSS(byte_limit)`，
一次生成并保存原始 16 分量 SSSS shell 代表块；返回新增 payload 与索引的总字节数。
`byte_limit` 限制新增缓存容量（默认不额外限制），同时仍受原 allocator 与 Mole
总预算约束。缓存为 O(nao⁴) 数值容量，另用 O(nshell²) 前缀偏移；不建立逐
quartet 映射表，不省略分量、不筛选或投影。准备失败释放部分缓存，原工作区
保持可用；重复准备不分配。调用者仍须保证借用的不可变 plan/Mole 存活。

这是独立 `WithJK` 回调内或手动准备工作区时的显式选择；默认 `Direct` 和高层
`Run()` 不自动启用。无 Pauli 路径、禁用 SSSS、in-core、多 RHS、其他后端、
Gaunt/Breit、spin-free 等组合明确拒绝。缓存生成的时间与容量应单独计费，
不把稳态速度视为首次执行速度；过小问题或少量调用未必合算。
后续每次 `GetJKInto` 仍对当前密度收缩，保留一般复密度、J/K、累加与分阶段
语义，不缓存 Fock/密度；`integral_batches` 只统计本次实际积分调用。
原生 `ForEachIntegralBlock` 仍按原接口计算，未复用该 Pauli 缓存。

```cpp
// 在现有 WithJK 回调中，workspace 是 RkbJKWorkspace。
const auto cached_bytes = workspace.CacheSSSS(256'000'000);
autoqc::msg::println("SSSS cache = {} bytes", cached_bytes);
// 之后可对不同的 densities 重复调用 GetJKInto(workspace, densities, outputs)。
```

`SpinorMOIntegralWorkspace(plan, nactive, batch, allocator)` 复用同一实现处理
普通复 spinor `JKPlan<complex<double>>`（用于 gnr）和 `RkbJKPlan`（用于 g4）；
计划类型在编译期选择执行绑定，`RkbMOIntegralWorkspace` 保留为后者的别名。
`RkbMOIntegralWorkspace(plan, nactive, batch, allocator)` 借用同一只读计划，
`Into(frame, C4active, gactive)` 写出复数 chemists' `(pq|rs)`，不反对称化。
direct 路径逐个 shell quartet 流式变换，每个原始 kernel 只计算一次，
SSLL/LLSS 共享原始块。两次 pair-matrix GEMM 将块贡献累加到活性积分，
不使用对复数无效的 real-s8 展开。`Into` 返回 `JKReport`，报告实际积分批次。
这一保证针对单次 MO 变换；MP 参考构造是此前的独立步骤。
in-core 路径仍按轨道对分批构造 `D=C_s C_r†`，用 J 后做 `C†JC`；支持系数的
负 stride/共轭视图和非连续输出。direct 模式无完整 AO 四指标展开，数值工作区
包括 O(batch·nao² + nao·nactive + nactive²) 的共享 JK 工作区。
direct 另有三个 O(max_shell²·nactive²) 连续面板。默认的通用输出布局在
准备期另计一个 nactive⁴ 暂存，积分通过有限性检查后写回。准备时指定
`SpinorMOIntegralLayout::kRowMajor` 可直接向调用者的连续行主序张量
累加，省去暂存和复制。非连续输出会在预检时拒绝，运行中的数值或后端
错误可能使直接累加的输出无效。两种布局都需要调用者提供 nactive⁴ 容量。
相对论 CI 可用 `SpinorMOIntegralLayout::kCanonicalPairs` 准备 direct
工作区，再通过 `FrozenCoreAndPairIntegralsInto` 输出连续行主序的
`<pq||rs>` 矩阵。两对轨道均按较大索引优先的严格三角顺序枚举，每对内部
按升序排列。调用者提供 `C(nactive,2)²` 个元素。壳块按 bra/ket 重新组合
后与轨道对面板相乘，ket 面板含交换差，直接累加到输出。
最后一个构造参数 `max_pair_rows` 可限制轨道对输出的驻留行数。此时由
`FrozenCoreAndPairRowsInto` 一次写出冻结核结果和首个块，再用
`PairRowsInto` 写出其余块。每块地址为 `first_row`，输出是连续行主序，
列宽为 `C(nactive,2)`。准备预算包括一块输出以及两个按块行数缩小的
壳层变换面板。每个非空块遍历一次壳四元组，可由调用者逐块交给存储层。
`X2CCorrActiveSpace` 可在 `JKAlgorithm::kDirect` 后接同一布局选项，
再用 `PairIntegrals()` 借用该矩阵。构造时可传入调用者持有的本地
`ExecutionContext*`，其内存上限参与准备阶段预算。
若构造时同时传入 `SpinorMOPairRowSink`，分子投影只保留活性一体矩阵和轨道
元数据，双电子积分经由一个临时行块发送给调用方。`Report()` 统计所有行块的
壳积分遍历。回调须在返回前消费当前行块，存储的验证与封存由上层适配器负责。
计划、系数、输出、描述符、全部 worker scratch 和已知外部 payload 均纳入
准备期预算；`AdmittedBytes()` 是容量计费，不是进程 RSS。第三方其他内部分配
沿用 JK 的边界。重复 `Into` 不增加 AutoQC 分配；独立调用须有独立工作区。
`FrozenCoreInto(core_density, H4, C4active, hactive, Enuc)` 在同一工作区返回
`Ecore=Enuc+Tr[Dc(H4+(Jc-Kc)/2)]` 并写出 `Ca†(H4+Jc-Kc)Ca`。
输入 H4/Dc 必须有限且 Hermitian，额外调用方 H4、Dc、hactive 容量在执行前
计费，由 `FrozenCoreAdmittedBytes()` 查询（保留既有 gactive 容量）。为复用内存，一次性冻结核准备分别遍历 J/K；
不宣称比融合 JK 更快。单电子输出在完成计算和有限性检查后才写回。
同时需要冻结核与活性积分时，使用
`FrozenCoreAndIntegralsInto(Dc, H4, Ca, hactive, gactive, Enuc)`，返回
`{Ecore, JKReport}`。direct 模式在同一次 shell 遍历中累加 Jc−Kc 和活性积分，
不新增数值工作区；空活性空间仍计算 Ecore。in-core 复用已求出的积分缓存。
报告中的积分次数及计时对应积分变换阶段；不代表完整 MP 准备耗时。
该接口的两个输出需互不 alias；预检失败保持输出，运行中故障可能使输出无效。
这是给定冻结密度的代数变换，不检测电子支或占据幂等性，不自动选择冻结核，
也不是 MP 参考生成或完整 X2Ccorr 正规序修正。
借用的计划及其分子/context 必须存活。布局、身份、预算和 alias 错误在写出前
拒绝，运行中数值或 backend 失败可留下部分结果。该接口提供 X2Ccorr 的
活性二电子积分基础；下述 `X2CCorrActiveSpace` 已将它与 MP 参考及 inactive
Fock 串联，返回 active-vacuum Hamiltonian。

令 `b=1/(2c)`：`S₄=diag(S,b²*spsp)`，`T=spsp/2`，
`H₄=[[V,T],[T,b²*spnucsp-T]]`。Coulomb 的 LLLL、SSLL/LLSS、SSSS
分别乘 `1,b²,b⁴`；LLSS 通过 SSLL 的 pair exchange 收缩，不复制 ERI。
磁核四个 LSLS/LSSL/SLLS/SLSL 块，Gaunt 乘 `-b²`，Breit 乘 `b²`
（原始 Breit 已含 `-1/2`）。Breit 选项表示 DC+Breit，不再加一次 Gaunt。

高级构造器末尾可显式传 `RkbCoulomb::kSpinFree`（在 `byte_limit` 后），只把
SSLL/SSSS 换成所选 libcint/mdgint 的 scalar `p·p` 核；LLLL 和所选磁项不变。
`plan.Coulomb()` 查询该选择，默认 `kFull`，现有 DHF/KRHF 不改变 Hamiltonian。
spin-free 导数核支持 libcint/mdgint spinor；其他后端/表示明确拒绝，不自动回退。
对同一密度，`V_full(Coulomb+magnetic) - V_spin_free(Coulomb)` 给出参考 X2CAMF
使用的两电子自旋相关 Coulomb 加完整磁平均场，其中 `V=J-K`。
两个计划必须使用相同 frame、光速与 SSSS 选项；不能对已经收缩的总 Fock 做
自旋投影来代替算符层的差。此入口不自动生成原子密度或施加 picture change。
压缩实 ERI 的 s8 关系不用于这些复数 spinor 核。

`AOFrameLayout::kRkb` 的身份包含小分量基函数缩放；不同光速不可混用密度。
它标识基函数坐标，**不是**占据电子的 no-pair projector；独立 J/K 允许任意
复数响应密度。完整 DHF 必须另行构造、验证并记录电子子空间。

J/K 支持多 RHS、非 Hermitian/共轭/负 stride 输入、独立选择 J/K 及
assign/accumulate。全部调用方错误在写出前检查；私有结果计算完后写出。
一个只读 plan 可配多个独立 workspace；plan、借用 Mole 和 allocator 必须
存活至各 workspace 销毁。构造阶段显式分配，`Compute` 不新增 AutoQC 分配。

`ControlledBytes()` 是 allocator 实际 live payload；`AdmittedBytes()` 另含
plan/workspace 对象、调用方数值和描述符、各底层已知外部 payload 预留，
不重复计费父子 allocator。外部 payload 沿用 raw JK 的保守计费，非精确 RSS；
BLAS/libcint/OpenMP 内部缓存、allocator 元数据和未界定的第三方分配仍需单列。
构造期间 transient peak 也不等于稳态 `AdmittedBytes()`。

mdgint 的四中心 native／磁积分计划也采用 O(nshell²) 成对描述，按需生成有界 quartet，
不为大基组常驻展开整个四重 shell 域；这项扩展尚待本轮配对验证。
direct 可借用 ExecutionContext 按 shell quartet 并行，SSLL/LLSS 共享一次积分遍历。
libcint 和 mdgint 的 native spinor Coulomb/SSLL/SSSS 直接枚举规范 shell quartet，
复用整数 pair 反解和带符号的 Kramers 伴随关系；允许一般复数密度，不要求密度
满足时间反演对称性。公开积分遍历仍覆盖完整域，报告的逻辑 quartet 数不变。
SSLL/SSSS 及 mdgint spinor Coulomb 每批调度一个代表；libcint 普通 Coulomb、
scalar 导数核及磁项保留每批八项。mdgint 的 worker 数不超过规范代表数，
小体系不创建多余线程及其工作区。伴随映射每个 spinor AO 占一个 `SpinorPartner`
（当前 64 位配置为 16 字节），计入预算；
mdgint 内部数值临时量仍属于未界定的第三方内存，须显式允许外部分配。
JK 每次只向积分 engine 提交一个 quartet，故各 worker 的已知返回 payload 按最大
单 quartet 计费；通用 GTO 的最多 64 项 batch 预算和描述符保持原契约。此修正减少
过度预留，不表示实际 RSS 降幅，也不界定 mdgint 隐藏临时量。通用 GTO 计划仍有
自己的批量容量预检，极小预算可能在 JK binding 前被拒绝。
共享路径在编译期选择每对密度的偶数 lane 构建 J、奇数 lane 构建 K，
不计算未消费的伴随结果；其他核保留通用 JK 路径。数值、工作区和物理系数不变。
MKL 配置下，单个物理 RHS 的复数 SSLL/LLSS 大块（至少 4096 个 ERI）用块级
GEMM 收缩；J 使用 `[pq,rs]`，K 使用 `[ps,qr]` 与 `[pr,qs]` 两种排列。
Kramers 符号分配到密度打包和输出归并，不对密度作共轭或对称投影。
借用伴随 binding 未使用的积分块和首 binding 的奇数 J / 偶数 K 通道作为 scratch，
不增加数值工作区；这仅适用于消费偶数 J / 奇数 K 的内部共享路径。每个 worker
以 `BlasThreadScope(1)` 调用后端并恢复原线程设置；小块、多物理 RHS 和其他 BLAS
配置保留逐元素路径。
普通 spinor Coulomb/SSSS 的单 RHS 也可使用同一块收缩：当前积分块之后的已有
缓冲区容量足够容纳一份排列和两个 pair 向量时才启用，覆盖八种合法壳层置换。
容量不足的大块保留逐元素路径，不为此增加工作区或改变内存准入。
显式 LLLL/SSLL 预收敛见下文；显式 Visscher 后处理见下文。
共享二分量矩阵切片使用 `SpinorBlock`；既有 `GHF::Block` 转调它，保持调用兼容。

普通 Coulomb 的完整 κ=0 spinor 基可先变换密度，用球谐实积分收缩四个复数自旋块，
再变回原基；libcint/mdgint 共用此路径，不施加 Hermitian 或 Kramers 投影。
调用方声明完整密度为 `DensitySymmetry::kHermitian` 时，仅收缩 `aa、bb、ab`
三块，并由 `Kba = Kab†` 恢复第四块；实 Coulomb 交换映射与 adjoint 可交换。
一般密度仍使用四块。两者复用原有四块容量，内部调用结束或抛错时恢复通道描述，
可交替执行，不新增数值内存；此归约也适用于下述显式缓存。
当前限 binary64、无筛选/导数、单 RHS、native 顺序及显式 context；至少 24 个
spinor AO，且球谐 AO 数不小于 worker 数。额外工作区仅在准备阶段分配，失败则
保留 native binding；持久子预算同时限制控制块和准备峰值，并保留调用方 D/J/K
容量。mdgint 按 worker 预留额外 packing/batch 容量，并计入实际
子工作区的已知外部 payload；内部未界定分配仍须单列。组合计划使用保守预检上界，
极紧预算可能在构造 binding 前被拒绝，不保证达到仅用 native 路径的最小预算。

二分量 X2CHF 和 KRHF 的单 RHS 原生 SCF 与响应在满足上述条件时，
`InCore` 直接在 `JKWorkspace` 中保存实球谐 s8，计入工作区预算。
这条路径无需同时保存复数 s1 或直接积分的逐线程工作区。
独立构造 `JKPlan` 时，最后一个可选参数 `native_rhs` 默认为 0，
保留原始积分视图。显式指定 1 且 `SphericalCache()` 为真时，
只能使用相同布局的单 RHS 工作区，`IntegralView()` 会拒绝访问。

已准备上述球谐变换的 `Direct` 工作区 `JKWorkspace<complex<double>>` 可显式调用
`CacheCoulomb(byte_limit)`，保存实球谐原始 s8 ERI；复 spinor 积分本身仍是 s1。
返回值及 `byte_limit` 仅指 ERI payload 字节，元数据、工作区、旧/新 binding 同时
存活的准备峰值仍受原 allocator 和 plan 总预算约束。准备失败保留原工作区；
重复成功调用不再分配。未准备球谐路径的组合明确拒绝，默认 `Direct` 不自动缓存。
可在已有 `WithJK` / `RunWithJK` 的准备回调中启用，之后普通 `GetJKInto` 按当前
密度计算 J/K，不缓存 Fock；支持一般复密度、独立 J/K 和累加，热执行不新增分配。
缓存绑定不可变 plan/Mole，须与其共同存活；准备和计算不得并发。
首次缓存时间、O(nao⁴) payload 与稳态计算应分别计费。

实球谐 s8、三个复数 RHS、前两个密度声明 Hermitian 且准备了并行 workers 时，
K 对前两块仅累加独立的四项置换，随后在各 worker 私有结果中完成 `B+B†`；
自交换 pair 的贡献先减半，第三块仍保留一般复密度的完整置换。J 不变。
上述 native 2C 缓存桥接自动为 `aa、bb` 传递此声明，`ab` 保持一般矩阵；
不要求时间反演对称性，也不对一般输入作投影。串行、小尺寸和无 worker 的绑定
保留原有融合循环；资源容量、调度与合并顺序不变，热执行不新增分配。
设计借鉴 ChronusQ 的分量收缩及 DIRAC 的分量对称性分类，按本项目指标约定独立推导；
源码审计、串行失败原型及 MKL/OpenBLAS 成对结果见
`tmp/perf/scf-20261102/rohf-x2camf/mixed-report.md`。

同一显式缓存路径中，Hermitian 密度的 Coulomb J 只使用总电荷密度
`Daa+Dbb`；K 仍使用独立自旋块。准备总电荷及 J 结果借用第四块原有的空闲容量，
不新增工作区。J/K 分别遍历缓存，J-only 只遍历一次；求和溢出则保留原融合路径。
这是普通自旋无关 Coulomb 的线性性质，并非 X2C 独有；当前优化仅在上述缓存桥接
启用，direct 仍合并计算，避免重复生成积分。`shell_quartets` 报告逻辑壳层范围，
不表示缓存遍历次数。Clang 的完整轨道累加调用使用局部内联提示，其他编译器保留原路径。
KR 的 Hermitian 校验只比较一侧三角及对角，交换指标产生同模的共轭负值；
全矩阵有限性、尺度、时间反演及容差检查均保留。三项实测及最终组合结果见
`tmp/perf/scf-20261102/rohf-x2camf/final-three-report.md`。

## 共用的球平均原子 HF

`scf/atomic.hpp` 提供同一套 `AtomicHFOrbitals<Physical>` 径向求解器和
`MakeAtomicHFReference<Physical>` 函数式驱动。`MakeAtomicReference` 保留原接口，
`atom`、Hückel、modified Hückel 初猜继续使用它；`MakeAtomicDiracReference`
选择 4C 模型。物理策略在编译期确定，不另写一套 SCF 迭代。

NR 按 `l` 分块，各 `m_l` 等占据，每个空间轨道最多 2 个电子；4C 按 `(l,j)`
分块，各 `m_j` 等占据，每个 spinor 最多 1 个电子，两个 j 扇区独立优化径向轨道。
这是孤立原子的球平均约束；普通分子 DHF 保持一般形式。
4C 默认中性原子配置由 `AtomicDiracPopulations(Z)` constexpr 查询（H–Og），
对齐所固定 X2CAMF 参考的配置数据，不是对全部元素 SCF 收敛性的保证。离子或自定义
配置显式给出各扇区总电子数，顺序为 `s1/2,p1/2,p3/2,d3/2,d5/2,...`，
省略的扇区为空。它与 NR 的 NRSRHF 占据表、AOC 算法分别定义。

```cpp
#include <array>
#include "scf/atomic.hpp"
#include "utils/msg.hpp"

const auto atom = autoqc::Mole::Create().Atom("O", 0, 0, 0).Bohr()
    .Basis("sto-3g", 0).MaxMemory(64).Build();
autoqc::GtoRequest request{autoqc::GtoBackend::kLibcint,
    autoqc::GtoOperator::kCoulomb, autoqc::AoRepresentation::kSpinor};
request.memory_mode = autoqc::GtoMemoryMode::kAllowExternal;
constexpr auto physical = autoqc::DiracOptions{
    .interaction = autoqc::DiracInteraction::kBreit};
const autoqc::RkbHamiltonian<physical> h;
const auto result = autoqc::MakeAtomicDiracReference(atom, request, h);
autoqc::msg::println("atomic E = {:.12f}", result.Report().energy);
```

`MakeAtomicDiracReference`、`WithAtomicDiracReference` 和低层 `AtomicRkbOrbitals`
均用 `RkbHamiltonian<physical>` 固定 interaction、光速和 SSSS；默认省略 token
仍为完整 Dirac–Coulomb。它们不再接收运行时 `DiracOptions`，与分子 DHF/X2C
一致。SCF 阈值、JK 策略、扇区占据和资源预算仍是数值准备期参数。

这些原子工具也接受显式组合的 `Hamiltonian<Terms...>`。NR 用
`MakeAtomicReference(atom,request,h,options={},algorithm=kInCore)`；4C 用
`MakeAtomicDiracReference(atom,populations,request,h,options={},algorithm=kInCore)`，
其中 populations 可省略以采用中性配置。显式资源的 WithAtomicDiracReference
同样支持 H，callback 的 problem 包含实际经典常数；能量修正仍在返回 report 中
独立表示。旧 token 接口和默认身份保留。

新组合从实际 H 准备 metric/core、JK 权重、常数和 source identity；单电子仍
省去自场。重用原分数占据/径向引擎，不把球平均密度称为单一 Slater determinant。
准备期验证 S/H 的角向块：同一 l 或 (l,j,kappa) 内磁分量相同，跨扇区为零。
比较在原径向 metric 均衡后使用 `1e-11*max(1,|actual|,|expected|)`，不修改输入。
非球对称或宇称不相容项会失败，不通过平均制造合法性。支持范围仍为 NR 中性
占据表和 RKB 显式配置；原子初猜与 AMF 的默认参考各自独立，不自动继承调用方
另一个模型。libcint Breit 的外部临时分配仍需显式 kAllowExternal。

调用者可先用 `BuildAtomicProblem` 构造孤立中心；接口要求一个全电子核且电子数大于零，
当前不处理 ECP/ghost。返回 `SCFResult` 保留 Mole 和数值结果的共享所有权。
相同 Hamiltonian、基组、核模型和占据配置可以共享结果；不同模型的结果各有科学身份。
4C 系数的前半为负能态、后半为完整正能分支，扇区内按能量排序；跨扇区不承诺全局排序。
负能态始终空占据。当前对照的 X2CAMF C 入口固定 `allint=true`，空角动量扇区
也使用自洽 Fock 分支，不能仅依据 `partialFock` 名称把它们替换成一电子分支。

低层 `AtomicRHFOrbitals`、`AtomicRkbOrbitals` 是公共径向引擎的两个类型名；
prepared policy/迭代工作区显式使用 allocator，执行不新增 AutoQC 分配。
缓存的物理原子度量必须保持不变并存活至 policy 销毁，raw view 不自动检测数据变更或悬空。
NR 保留原有径向删秩；4C 径向度量先按 AO 对角均衡，再在准备期拒绝真实秩亏，等待显式投影 AO/JK 映射。
单电子原子省去自场；当前原子参考不接受 SOSCF/轨道优化器或 level shift，
4C 另拒绝密度 damping。Mole 预算包含全部存活的自有 payload，已知外部 payload
另行预留；BLAS/libcint 内部内存单列。

低层 `BuildAtomicProblem(MoleView, center, allocator, charge=0)` 借用源 basis，
由指定 allocator 保存新原子 metadata，不取得默认资源。
`WithAtomicDiracReference(atom, populations, request, RkbHamiltonian<physical>{}, options, algorithm,
allocator, context, byte_limit, consume)` 在作用域内准备并收敛原子，将
`problem, state, allocator, available_bytes` 传给同步回调，返回 SCFReport。
回调可以在剩余预算内构造 AMF；借用视图和传入的临时 allocator 不得逃出回调。
成功、未收敛和回调异常都释放临时数据；这个准备入口会分配，与 prepared 数值迭代区别。
调用方拥有 context，所有原子数值和 metadata 沿显式资源传递。

原子 RKB 的 direct 路径按 `(l,j)` 准备紧凑的径向 `J−K` 映射。输入仅包含有占据的
径向扇区，输出包含完整正能支所需的空扇区。准备时对输入磁分量求和，输出以一个磁分量
代表整个简并组。球平均密度在时间反演下偶对称，原子 Gaunt/Breit 的直接电流项相消，
交换项仍完整保留。受支持的原始基函数直接使用多极展开，复用与指数无关的角因子，
用共同的高斯径向积分递推得到 Coulomb、Gaunt、Breit 及 spin-free 块。其他基组由
指定积分后端生成所需壳块，再投影到同一径向映射。资源不足时沿用预算内的通用 direct
路径。X2CAMF 复用原子自洽所得的完整 Fock，只额外计算同一密度的 spin-free 修正。

原子 RKB 自洽在正交径向块内构造密度和残差，CDIIS 只存放径向块。固定的一电子算子
单独投影，CDIIS 混合双电子势。原子的 `gradient_tolerance` 检查独立径向残差元素的
最大绝对值，`density_tolerance` 检查按磁简并度加权的正交径向密度 Frobenius 差。
固定收敛投影后重新构建物理 Fock，验证能量和完整正能支。算法参考
[X2CAMF 的球对称原子实现](https://github.com/Warlocat/x2camf)。

## 非 Kramers 限制的原生 2C HF

`scf/x2chf.hpp` 提供 `X2CHF(mol)`，默认 `Run()` 使用 X2CAMF（Breit）。
`Run(X2C1e{})` 显式选择一电子模型。它使用原生 spinor AO、单密度通道和
F=H+J−K，允许奇数电子与非 Kramers 配对的占据，不把 spinor 拆成 α/β 块。
迭代、JK、响应与结果共享所有权沿用既有 Driver；4C Hamiltonian 被拒绝。
`SCFOptions::convergence = SCFConvergence::kPySCFSpinor` 可采用 socutils
`SpinorSCF` 的分子判据。每轮要求 `|ΔE| < energy_tolerance` 且实际 Fock 的
`2‖Cᵥ† F Cₒ‖F < sqrt(energy_tolerance)`。随后以未混合 Fock 再进行一次
对角化并重新计算能量与梯度，能量阈值放宽十倍或梯度阈值放宽三倍，满足其中
之一即可。密度差、轨道正交性和电子数只报告。该模式适用于原生
2C 单通道整数占据的普通迭代，`SCFReport::gradient_norm` 报告上述轨道梯度。
`SCFOptions::progress` 可同步读取每次物理 Fock 求值的 `SCFReport`。回调第二个参数
标记最终复核，集体 SCF 由求解轨道的 rank 调用。
`RunWithOptimizer`、`RunWithJK`、`WithResponse`、`WithRestart` 的默认模型一致。
检查点读取当前须显式传入模型：`LoadSCFCheckpoint(mf, path, 4096, X2CAMF{})`。
显式模型计算后做 Stability/StableOPT 时，也应显式传入相同模型以保持身份一致。
KRHF 仍使用 `KRHF(mol).Run(hamiltonian)` 明确选择 2C 或 4C。

### 编译期 RKB 物理配置

`RkbHamiltonian<DiracOptions{c, interaction, with_ssss}, coulomb>` 将光速、
DC/DCG/DCB、SSSS 和 full/spin-free Coulomb 固定为编译期参数。
把该空配置对象传给 `RkbJKPlan` 的物理参数位置即可；`kTerms` 是编译期生成的
算符、分量和系数表。计划仅保存固定大小的表，执行时读取已准备的项，避免在
每次 `Contraction()` 中重新选择模型。数值输入与预算仍须运行期检查。

旧 `DiracOptions` 接口目前仍可调用同一张表的生成逻辑；这只是迁移中的兼容路径，
DHF 等路径仍在迁移；X2CAMF 的物理配置及 X2C1e/AMF 的去收缩选择
均固定为编译期参数，数值收敛阈值仍为准备期设置。

## 分子 X2CAMF

```cpp
#include "scf/krhf.hpp"
#include "scf/x2camf.hpp"
#include "utils/msg.hpp"

autoqc::X2CAMF<> hamiltonian;  // 默认 Breit，包含 Gaunt 与 gauge。
const auto result = autoqc::KRHF(mol)
    .WithBackend(autoqc::GtoBackend::kLibcint).Run(hamiltonian);
autoqc::msg::println("X2CAMF E = {:.12f}", result.Report().energy);
```

该值策略提供 native 2C frame：分子一电子 X2C 加上中性原子球平均的两电子 AMF。
`X2CAMF<DiracOptions{.interaction = DiracInteraction::kGaunt}>` 等类型在编译期
确定光速、Coulomb/Gaunt/Breit 和 SSSS，原子参考及 full/scalar JK 均使用静态
RKB 项表。默认类型为完整 Breit；不再通过可写 `interaction` 字段切换。
`atomic_algorithm` 默认为 direct，可显式
选择 in-core；`atomic_options` 控制内部原子收敛，默认能量阈值 1e-12、梯度/密度 1e-9。
`X2CAMF<physical, false>` 在原基组构造；默认第二模板参数为 true，复用
一电子 X2C 的完整去收缩和回投。
原子参考保持完整的 RKB 相互作用。球平均 direct 路径在固定 κ 扇区内计算径向积分，
收缩基先收缩密度一侧，再收缩输出一侧；每个工作线程仅暂存一个输入壳对的
4×4 分量块（每个收缩函数对 16 个实数）。去收缩基直接使用原始径向函数。
分子 J/K 在原 AO 基组上使用 Coulomb 算符，可显式选用 RI 或 CD 因子。
Mole、模型、光速、核模型和
去收缩选择进入科学身份；atomic_algorithm 是执行策略，不改变身份。

原子 SO2 使用完整正能分支作 picture change；SO4 是 full Coulomb 加所选全部
磁项的 mean field，减去 scalar Coulomb mean field。各原子块在工作基组中组装，
随后与一电子项一起回投。相同基组 slot、元素及核模型/zeta 的重复原子在本次准备内
复用块；同尺寸不同基组不会混用。缓存不跨调用。Ghost 不贡献本地原子 AMF；
正核电荷必须等于指定元素，当前不支持 ECP。分子离子仍使用中性原子参考。

所有准备使用调用方 allocator 和预算；full/scalar 原子 JK 顺序准备和释放。
原子临时 state 只在同步回调内存活。原子失败或预算不足时不发布分子 S/H。
原子 4C 径向秩亏仍显式拒绝。该近似不是 full two-electron PCC 或真正 AOC。
当前对照覆盖 point 核的轻元素；有限核、重元素和多线程的 X2CAMF 联合验收尚未完成。

### 从 4C 参考准备分子 MMF

`scf/x2cmmf.hpp` 提供 `X2CMMF(reference)`：输入为已收敛、完整秩的 RKB
单通道结果，负能分支必须空占据，且不能带 Visscher 等额外能量修正。准备过程
保留参考结果的共享所有权，求出 U、C2、D2，以及 hMMF=U†F4U−Gnr[D2]。
`X2CHF(mol).Run(model)` 使用普通精确 2C JK；不会在每次 Run 中重新求 4C SCF。
`model.Density()`、`Coefficients()`、`Decoupling()` 返回借用视图，须保持 model 存活。
对 canonical 双群参考，准备按实际能谱选择完整电子支，显式打包非连续列，
occupation 同步选列；已有全局排序参考保留连续视图。新增瞬时 payload 为
`n2c*sizeof(size_t)+2*n2c²*sizeof(complex<double>)`，由参考 Mole 的资源计费，
不假设“后半列”在所有表示中都是电子支。

标量偏移 ½Tr(D2 Gnr−D4 G4) 通过 `EnergyOffset()` 单独提供，Driver 将它写入
报告的 `energy_correction`；`variational_energy` 保留未加该常数的能量。该常数
不改变 Fock/梯度，不能省略后仅凭正确轨道谱宣称总能量一致。模型身份包含参考身份、
准备矩阵和偏移；核模型、光速及相互作用由输入 4C 结果确定。
组合入口的 4C 参考若含额外常数，也会通过参考总能量与核排斥加电子迹能量之差
保存在冻结偏移中。它不作为第二份核排斥或密度依赖势加入。

当前准备保留完整 4C 结果，并持有 6n² 个复数元素（n 为 2C AO 数），均来自
参考 Mole 的显式 allocator；JK/解耦临时工作区在准备后释放，第三方内存另计。
本入口使用参考的原 AO 空间，不隐式去收缩；需要 primitive 参考时应显式准备它。
这不等同 X2CMP 或 QED；MP 来源的 X2Ccorr 使用下述独立的
`X2CMP` 和 `X2CCorrActiveSpace`，不以分子 MMF 替代 MP 参考。

### MP 原子模型密度

`scf/x2cmp.hpp` 的 `X2CAtomicModelDensitiesInto<physical>` 是文献式 (6)
的准备组件，分别写出中性球平均原子的物理 RKB `D4` 和原子解耦 `D2` 的直和。
`D2` 由各原子的 `C2=U_L^{-1} C_L` 及占据构造，不能用分子解耦变换作用于
`D4` 代替。Hamiltonian 由 `DiracOptions` 模板参数固定，direct/incore 只选择
执行策略。相同元素、基组 slot 和核模型的原子在本次调用内复用；ghost 为零。
当前要求 libcint spinor、无 ECP，使用调用方提供的基组，不隐式去收缩。

输出为调用方的 `4n²+n²` 个复数元素；暂存同等容量，另计原子求解及解耦
工作区。显式 allocator 和分子预算约束全部受控分配；第三方内存另计。
输出不得 alias；原子不收敛、非有限密度或预算失败不会发布部分输出。
接口返回实际原子求解次数，不保留跨调用缓存。

同一头文件的 `X2CModelPotentialInto<physical>` 将这两份密度接入分子积分，
按式 (6) 生成 `hMP=U†(h4+G4[D4_atoms])U−Gnr[D2_atoms]`，同时写出
原 AO overlap 和 `U=[R;XR]`。保留该 U，才能按式 (10) 将随后收敛的 MP
轨道回变换为 `C4=U C2`；不能另求一组 X/R。这里包含多中心的相对论积分，
不做 one-center 或 diffuse-exponent 筛选，也不运行分子四分量 SCF。

该准备函数使用显式 allocator/context，预算包含调用方的 `4n²` 个复数输出。
内部常驻暂存 `17n²`，各阶段另有原子求解、JK 或解耦 scratch；阶段工作区依次
释放，第三方内存另计。输出全部暂存，失败不发布。`X2CWorkspace::Decouple`
复用既有工作区，以平衡 RKB 度量求完整正能分支；拒绝度量秩亏及 Dirac 能隙
塌缩，执行时无新增 AutoQC 分配。

`X2CMP<physical>(mol)` 准备并保存 S、hMP 和 U，可直接传给 `X2CHF::Run`。
数值容量为 `4n²` 个复数，使用 Mole allocator，保留已构建 Mole 的 resource
owner；低层借用 Mole 的 allocator 则须由调用方保证存活。SCF 使用普通 2C
Coulomb JK，未加入 MMF 的能量偏移。模型不隐式去收缩，当前准备后端为 libcint。

```cpp
#include "scf/x2chf.hpp"
#include "scf/x2cmp.hpp"

constexpr auto physical = autoqc::DiracOptions{
    137.03599967994, autoqc::DiracInteraction::kBreit};
autoqc::X2CMP<physical> model(mol);
auto mf = autoqc::X2CHF(mol);
mf.WithBackend(autoqc::GtoBackend::kLibcint);
auto result = mf.Run(model);
// c4 是调用方准备的 [2*nao_2c, nao_2c] 输出。
model.BackTransformInto(mf, result, c4);
```

`BackTransformInto` 使用准备时保存的 U，实现式 (10) 的 `C4=U C2`，不重新
求 X/R。它要求结果已收敛，检查分子、frame 及 method/model 身份，拒绝输出
alias；输出和所需 Matmul 布局仍遵循 ndarray 契约。`Decoupling()` 只读借用
U，不能从临时模型取得。数值准备矩阵参与身份，重新准备的不同数值版本不能
冒充同一 U。

同一头文件提供 `X2CCorrActiveSpace(mf, result, model, inactive, active)`，
其中两个选择均为 MP 结果的 spinor 列索引，允许不连续且保留给定顺序。
inactive 须满占据，两个集合不得重复或越界，所有占据轨道须属于其中之一。
构造时用上述同一 U 回变换，再一次遍历相对论积分生成 inactive Fock 和活性 g4。
默认 direct，可显式选 incore。输出拥有自身资源，原 mf/result/model 销毁后仍有效。
`mf` 可为 `X2CHF` 或满足 Kramers 限制的 `KRHF`；后者需要 zquatev。
两种方法的结果身份不同，不能把一个方法的结果交给另一个方法冒充来源。

`CoreEnergy()` 包含核排斥；`OneBody()` 为 inactive Fock 的活性投影；
`TwoBody()` 是原始复 chemists' g4，未反对称化；`NumElectrons()` 为活性电子数。
这是 inactive 参考、active vacuum 下的有效 Hamiltonian，不能再次叠加下述
`delta_h/delta_c`。`ActiveOrbitals()`、`InactiveOrbitals()`、`ReferenceFrame()`
和 `Identity()` 保留列顺序与来源，身份包括本次选择的数值轨道。

持久数值容量为 `a²+a⁴` 个复数，另有 `nc+a` 个索引和资源 lease。
准备临时容量为 `14n²+2n(nc+a)` 个复数，加依次存活的一电子积分或 MO 变换
工作区；n 为 2C AO 数，a/nc 为 active/inactive spinor 数。所有受控分配经过
参考 Mole 的预算，已有 MP/SCF 结果仍计入存活容量。direct 不展开完整 AO⁴。
空 active 允许计算纯冻结核能量；它不实现 CASSCF 迭代或 QED。

### 活性空间涨落势的正规序修正

`scf/x2ccorr.hpp` 的 `X2CCorrNormalOrderInto(g4, gnr, Dref, delta_g, delta_h)`
接收同一正交活性 MO 基中的复 chemists' 积分（未反对称化），写出
`delta_g=g4-gnr`、`delta_h=-V[delta_g,Dref]`，返回常数
`delta_c=Tr(Dref V)/2`，其中
`V[pq]=sum_rs (delta_g[pqrs]-delta_g[psrq]) Dref[sr]`。
将三项一起加到对应 MMF 的常规产生／湮灭算符表达式，才得到文献式 (8)
的正规序涨落势修正；无需再给 chemists' payload 乘 1/4。
参考行列式上的能量和单激发矩阵元保持不变。活性真空 `Dref=0` 时仅有
二电子差分；已经直接用 g4 构造的冻结核 Hamiltonian 不可再加这些反项。

该函数不分配内存，所有容量由调用方提供；支持非连续/共轭输入和非连续输出，
拒绝输出 alias。有限性、密度 Hermitian 及积分的复 pair/conjugate 关系在写出前
检查；算术溢出可能使输出无效。裸 NDArray 不能证明 MO 身份、占据幂等性或
no-pair 参考正确性，这些由高层参考构造者负责，不能用尺寸相同替代。
普通 2C 的 gnr 可用上述 spinor MO 工作区生成；本函数本身只处理调用方输入。
上述 `X2CCorrActiveSpace` 将式 (6)、式 (10) 与 inactive 4C Fock、活性 g4
串联，采用 active-vacuum 表示；本函数另供已有明确参考密度的调用者使用。
本函数只验证给定数值的正规序代数；MP 参考的串联由上述
`X2CCorrActiveSpace` 提供，不由本函数推断。X2Ccorr 改变二电子算符，输出是
供相关方法消费的活性空间 Hamiltonian，而非只替换 hcore 的 SCF 装饰器。

### QED 径向势（尚未接入 AO/SCF）

`scf/qed.hpp` 提供 `QEDRadialPotential(Z).Point(r)` 和 `.Gaussian(r, zeta)`，
返回 `uehling`、`high_frequency`、`low_frequency`、`magnetic` 四个分量。
采用 Flambaum–Ginges PRA 72, 052115 (2005) 的局域自能模型及 Uehling 势，
原子单位，模型求值支持 Z=1–120，包含文献 O₂ 等体系的轻核中心；这不代表
拟合模型在低 Z 具有与重元素相同的物理精度，也不自动跳过轻原子。
标量电子势为前三项之和；磁项的 Hamiltonian 是
`-i gamma·rhat * magnetic`，不能加入标量对角块。未包含 Wichmann–Kroll。
Gaussian 核的 zeta 与 Mole 一致，单位 bohr⁻²；电荷只计入一次。

点核要求 r>0；Gaussian 核允许 r=0，此时磁项严格为零。非法输入、非有限
结果或求积未收敛抛出 `ArrayError`。计算使用有界栈空间，不分配数值堆内存；
Gaussian 采用 64/128/256 点逐级检查，分量差阈值为 `1e-8*max(1,abs(value))`。
这是求积收敛判据，不是该自能近似的物理误差保证。当前直接求积用于准备与验证，
不应在每个 AO 积分采样点重复调用。

`scf/qed_integrals.hpp` 的 `QEDIntegralGrid` 在显式 allocator/budget 下预计算
一个核中心的径向势和角网格；有限核势只在准备期求值。`ShellPairInto` 接收
两个 `GtoSpinorShellValues`、各自绝对坐标、输出和工作区，覆盖输出
`[4, 2*n_bra, 2*n_ket]`，四项顺序同径向接口，行列依次为物理大/小分量。
标量项填 LL/SS，磁项填 LS/SL；无热执行数值分配，可共享只读 grid，
并发调用须独立输出和工作区，allocator 及其上游资源须覆盖 grid 寿命。
`MemoryBytes` 包含 grid 对象和持久采样数组，
不含调用方输出、壳层 plan、`WorkspaceElements*sizeof(complex<double>)`；
预算统计为逻辑字节，非 allocator 后端开销或进程 RSS。

这是固定截断半径及径向/极角节点数的专家接口，尚不自动估计误差，必须比较
半径和网格加密；不能把一次调用当作已收敛的分子积分。预检错误保持输出，
计算中非有限值/后端错误使输出无效。尚未接入分子 QED Hamiltonian、MP 或
X2Ccorr，不能据此调用 QED-SCF。

`QEDOneBodyInto(molecule, c, quadrature, outputs, allocator, byte_limit)`
将全部非零电荷核的四类积分组装为四张完整 RKB AO 矩阵，返回对应 `AOFrame`。
`quadrature` 是显式的 `QEDQuadrature{radius, radial_nodes, polar_nodes}`；
所有核采用同一组数值参数，调用方须自行检查截断半径和网格加密。
函数保留 ghost 上的基组，只跳过其零电荷势，按 Mole 的 spinor AO 顺序组装，
利用 Hermitian 关系处理壳层对；先验证分子布局和身份，再准备临时结果，
全部成功后统一发布四张输出。预算受 `Mole::MaxMemoryBytes()` 等价的分子策略与
显式 byte limit 共同限制，计入四张调用方输出、临时矩阵、壳层 plan、网格和
控制 metadata；输入 Mole/basis 的既有容量由其所有者计费。此入口在准备期
显式分配，不是热迭代 kernel；尚未自动选择收敛网格或接入 MP/QED-SCF。

### X2C 层级扩展范围（尚未全部实现）

按 `plan/scf/ct6c00321.pdf` 第 2.1 节及图 1，非 QED 路径已有 X2C1e、
X2CAMF、X2CMMF、X2CMP，以及 MP 来源的 X2Ccorr 活性 Hamiltonian。
X2CMP 保留多中心及标量两电子 picture change；X2Ccorr 以同一 MP 解耦映射
生成 inactive Fock 和活性 g4，包含涨落势的两电子 picture change。
独立小体系验证覆盖 S/P spinor、Coulomb/Gaunt/Breit、KR/非 KR 及 incore/direct；
重元素与论文性质表仍未完成验收。QED-SCF、X2CMP+QED 和 X2Ccorr+QED 暂缓。
这些是 Hamiltonian/积分接口，不包含 CASSCF 求解器。

## 四分量 DHF 基本自洽路径

`DHF<physical> : HartreeFock<DHF<physical>, std::complex<double>>` 复用相同的迭代、能量、CDIIS、
新鲜物理 Fock 验收和拥有结果的实现。配置示例：

```cpp
#include "scf/dhf.hpp"
#include "utils/msg.hpp"

const auto result = autoqc::DHF<autoqc::DiracOptions{
    .interaction = autoqc::DiracInteraction::kBreit}>(mol)
    .WithBackend(autoqc::GtoBackend::kLibcint).Run();
autoqc::msg::println("E = {:.12f} Eh", result.Report().energy);
const auto electronic = autoqc::ElectronicOrbitals(result);
```

可直接用 `constexpr` 分子规格构造 `DHF(mol)`。若还要在编译期检查电子数、
AO 维数或分子内存，先定义 `constexpr auto plan = mol.Prepare();`，
再用 `DHF(plan)`。两种写法都由驱动在运行期取得分子存储。
本地线程数取自进程资源设置，`MaxMemory` 仍受进程内存上限约束。
见 [HBr 四分量输入](../examples/25_hbr_4c_nevpt2.cpp)，其中
`DHF(mol).DensityFit("cc-pvtz-jkfit")` 让后续 CASSCF 和 NEVPT2
共享同一套 LL、SS 拟合因子。

模板参数固定光速、DC/DC+Gaunt/DC+Breit 和 SSSS；默认构造 `DHF(mol)`
仍选择完整 Dirac–Coulomb。不同物理配置构造不同类型，不再提供运行期
`WithDirac` 修改。此方法不施加 Kramers 限制。
奇电子允许计算并输出 warning，不能据此声称保持时间反演。没有固定 Sz 设置。
科学身份包含 Mole 状态、RKB frame、光速、相互作用及电子分支策略；切换后端或
数值阈值不改变 Hamiltonian 身份。初猜与检查点必须匹配目标配置的 frame 和身份，不能重解释其坐标。

正交化以 `d_i=1/sqrt(S_ii)` 对每个 RKB AO 作对角均衡，再对
`diag(d) S diag(d)` 使用相对特征值阈值，最后把变换转回原 AO 坐标。
这同时消除小分量尺度和紧致原语的范数差异；只消除统一的 `1/(2c)`
会让重元素的小分量度量主导截断。原子 DHF 的径向 sector 使用同一对角均衡，
KRHF 仍检查时间反演和配对。改变 AO 归一化不会单独造成删秩；非正对角拒绝。
当前四分量路径没有平衡删秩后的 AO/JK 映射，DHF/KRHF 均在轨道初始化前
拒绝真正的秩亏，不能只凭剩余维度为偶数推断电子/海态各占一半。
每次轨道更新检查排序能谱在 `-c²` 两侧各有一半，电子数不超过电子分支容量；
分支塌缩报错，不跨能隙填充。
满电子分支和零虚轨道不访问不存在的 LUMO。这里“正能”采用已减去静止能量
的电子分支约定，束缚轨道能量仍可为负。

初猜默认来自 atom，可显式选择 MINAO 或 core/Hcore。显式 `WithInitialDensity`/checkpoint 密度被当作 F[D] 的
种子：先验证 Hermitian/粒子数并计算物理 Fock，再从电子分支重新构造 D，之后
才进入共享 SCF 循环。该额外 Fock 计入 `exact_fock_calls`；初猜不会直接作为
返回的已占据负能态。电子子空间随自洽 Fock 更新，不冻结为 Hcore 的投影。
仍拒绝非零 density damping，因为混合不同步骤的密度会混合电子投影；
支持 Fock damping，level shift 仅作用于电子分支虚轨道。

结果的完整 C/能谱包含未占据的 Dirac sea。`ElectronicOrbitals(result)` 只返回
电子列及其能量/0或1占据、AO frame、Hamiltonian 与数值表示指纹。它要求能谱
全局排序、电子列连续；canonical 双群顺序不一定满足这个借用条件。
`ElectronicOrbitalsInto(result, C, energies, occupations, columns)` 则显式将
电子支写入调用方的 `[n,n/2]` complex 矩阵和三个 `n/2` 长度数组，返回同一种
借用视图。`columns` 是原始列号；形状、alias、分支与有限值在数值输出前预检，
索引 scratch 可在失败时改变。不隐藏分配，源结果或目标 buffers 必须覆盖视图
的使用期。后续轨道优化
不能把完整结果中所有 `occ==0` 的列当电子虚轨道。该视图借用 result，禁止从
临时 result 取得。指纹标识存储的投影表示，不承诺退化子空间内 gauge 不变。
当前 `gradient_norm` 是正交坐标中完整 `FDS-SDF` 的 Frobenius 固定点误差，
不是已实现的 no-pair Hessian 或独立轨道梯度接口。

DHF checkpoint 使用 schema 2，额外保存表示、RKB layout 和小分量尺度；原
非相对论/GHF schema 1 保持不变。恢复仍需调用方给出同一方法定义，校验完整
科学身份并重建物理 Fock，不能从保存的 `converged` 标志直接返回。
已有显式 Coulomb 预收敛及固定电子子空间的 AH/TRAH/内部稳定性；
全部初猜/性质/核梯度、RDHF 和完整 no-pair 二阶/稳定性
仍未覆盖，属于完整 PySCF DHF 验收目标。

### 迭代用 Fock 控制

`SCFOptions::fock_damping` 取 `[0,1)`，将本轮 CDIIS 外推矩阵与上一轮实际
使用的、尚未加 shift 的迭代矩阵按 `(1-d)*Fnew+d*Fprevious` 混合。
首轮没有历史时不混合；DIIS 历史保存原始 effective Fock 与物理残差。
只在启用时预分配一份 `channels*n*n` 缓冲，重复 `Run` 会重置历史。
该调度不是 PySCF 的默认启动轮数调度，不承诺相同迭代轨迹。

`level_shift>=0`（Hartree）在保留的 canonical 轨道中加入
`Δ*(S C)*diag(w)*(S C)†`。RHF/UHF/GHF 的已占据列权重为 0，虚轨道为 1；
ROHF 的闭壳层/开壳层/虚轨道权重为 `0/0.5/1`，支持非连续开壳层和 beta-majority；
DHF 负能态及已占据电子态为 0，只有电子虚轨道为 1。删秩方向不加 shift。
使用上次 canonical C/占据构造算符；若同时启用密度 damping，不能把它等同于
由混合密度直接构造的 `S-SDS`。Shift 复用现有两块工作矩阵。

两种控制均不修改用于报告的物理 Fock。候选收敛轮跳过 DIIS、两类 damping
和 shift，再经未修饰轨道更新及 fresh physical Fock 验收；收敛结果的谱不含 shift。
未收敛结果的 C/谱可能仍来自迭代算符，不应当作已收敛的物理轨道。
方法差异通过 `ShiftWeight` 策略函数提供；没有新增虚函数或按方法布尔分派。

公式参考 [PySCF level shift](https://pyscf.org/_modules/pyscf/scf/hf.html#level_shift)
与 [ROHF effective Fock](https://pyscf.org/_modules/pyscf/scf/rohf.html#get_fock)，
独立实现；DHF 明确排除 Dirac sea。

## 独立 UHF 自然轨道

`orbitals/uno.hpp` 不改变 UHF 的迭代，也不再次计算积分或 Fock：

```cpp
#include "orbitals/uno.hpp"
#include "scf/uhf.hpp"
#include "utils/msg.hpp"

const auto uhf = autoqc::UHF(mol).WithSpin(2).Run();
const auto uno = autoqc::MakeUNOs(uhf);
const auto analysis = autoqc::AnalyzeFractionalOccupations(uno.Occupations());
const auto window = autoqc::SuggestActiveWindow(uno.Occupations());
autoqc::msg::println("UNO electrons = {}, suggested orbitals = {}",
                     analysis.electrons, window.count);
```

接口接受同一 spatial AO frame 的两个自旋通道（含 ROHF 极限），默认要求
SCF 已收敛；诊断未收敛解需显式设置 `UNOOptions::allow_unconverged`。
`NaturalOrbitals` 拥有 overlap、系数、占据、spin density 和分子/资源快照，
可以晚于原 SCFResult 和 Mole 销毁。借用的矩阵视图仍需该结果存活。
当前不支持 GHF/2C/4C 的 spinor NO；自然占据不是 canonical orbital energy。

算法在 `S` 的保留秩中构造 `X†SX=I`，对角化
`(SX)†(Dα+Dβ)(SX)`，返回 `C=XU`，占据降序排列。最大 AO 分量固定列相位；
简并子空间不承诺唯一列顺序，比较与选择应按 projector/整个占据组进行。
不静默裁剪占据；仅允许 `occupation_tolerance` 范围内的浮点边界误差。
默认相对 overlap cutoff 为 `1e-10`。

`Report()` 分别记录原始 `Tr(DS)` 和保留占据之和、实际 cutoff/rank、
`C†SC-I` 最大误差及 `D-C diag(n) C†` 的 Frobenius 范数除以
`max(1,||D||F)`。后者是 AO 坐标下的重构诊断，不承诺对一般坐标缩放不变。
删秩时不能无条件声称全空间密度/电子数守恒。
`SpinDensity()` 是原始 `Dα-Dβ`；`spin_squared` 使用独立自旋 Slater 行列式公式，
只有两个 `Dσ S` 的幂等性与整数粒子数检查通过才给值，否则为 NaN。
`SourceIdentity()` 是来源方法的科学身份；`density_identity` 另对实际
S/Dα/Dβ 和 AO frame 指纹化，不能只用方法身份当作数值缓存版本。

`AnalyzeFractionalOccupations` 将占据分类为近 2、近 1、近 0 或其他分数占据。
`SuggestActiveWindow` 默认选择 `0.02<n<1.98`，向两侧扩展近简并组；返回
`first/count` 和窗口内的实际占据总和，不把分数电子数强制取整，也不自动改变 CAS。

专家接口 `UNOWorkspace<T>(n, allocator, limit).Compute(...)` 复用预分配空间，
支持实/复 spatial 密度、共轭和负 stride 输入。要求输出 C 为 `[n,n]`、
occupations 容量 n、spin density 为 `[n,n]`；超出返回 rank 的列/占据清零。
同一 workspace 只能串行复用，并发需独立 workspace/output。
shape、frame、alias、Hermitian 与数值检查和私有计算均在写出之前完成；
`Compute` 不新增 AutoQC 动态分配。`Bytes()` 包含 workspace 对象和带对齐的
数值容量，不包括调用方输入/输出。高层输出和 workspace 共享 Mole 的内存预算；
BLAS/LAPACK 内部分配仍属于外部内存，不称为进程零 malloc。

数学核复用现有 `EighInto`/`MatmulInto`；参考
[PySCF 自然轨道](https://pyscf.org/_modules/pyscf/mcscf/addons.html#make_natural_orbitals)
和 [UHF 自旋诊断](https://pyscf.org/_modules/pyscf/scf/uhf.html#spin_square)，独立实现。

## Spin-free X2C1e

显式包含 `scf/x2c.hpp`，将单电子 Hamiltonian 作为值策略传给已有驱动：

```cpp
#include "scf/rhf.hpp"
#include "scf/x2c.hpp"
#include "utils/msg.hpp"

const auto mol = autoqc::Mole::Create()
                     .Atom("H", 0, 0, 0).Atom("H", 0, 0, 1.4)
                     .Bohr().Basis("sto-3g").Build();
const auto result = autoqc::RHF(mol)
                        .WithBackend(autoqc::GtoBackend::kLibcint)
                        .Run(autoqc::SFX2C1e{});
autoqc::msg::println("SFX2C1e E = {:.12f}", result.Report().energy);
```

同一接口支持 UHF、ROHF、GHF；GHF 将标量 Hcore 放入两个自旋对角块。
这不是 SO-X2C 或 X2CAMF，也不改变原基组中的精确电子—电子 J/K。
默认完整去收缩；`SFX2C1e<X2COneBodyOptions{.uncontract = false}>` 在原基组解耦。
`X2COneBodyOptions{.light_speed = 1000}` 等模板参数固定光速；默认
137.03599967994 au。光速和去收缩选择不可运行期改写，非法光速在编译期拒绝。
`metric_cutoff` 仍为准备期数值阈值，默认 `1e-13`。不同配置的标量策略均可
用于自旋空间嵌入；spinor X2C/AMF 不满足该标量约束。默认模型的身份保持一致。
模型、光速、去收缩和截断选项全部进入结果的 Hamiltonian 身份。

标量核 `GtoOperator::kScalarPNuclearP` 表示未缩放的 `p V p`，目前只接受
libcint/mdgint spherical；其他后端/表示明确拒绝。给定 S、T、V、W，独立
`SFX2CWorkspace(n, allocator, byte_limit).Compute(S,T,V,W,H,c,cutoff)`
求解 `H_RKB=[[V,T],[T,W/(4c²)-T]]`、`S_RKB=diag(S,T/(2c²))`。
先将小分量坐标乘 `2c`，再正交化 `diag(S,2T)`；恰好选择高于 `-c²`
的 `large_rank` 个电子态，以及低于该边界的 `small_rank` 个海态。电子子空间内
用 Rayleigh 投影重建 FW Hamiltonian，避免
直接使用含巨大负能谱的特征值作为小能量。分别按 S 与 2T 的相对阈值保留大/小分量空间，允许两者秩不同；分支坍缩仍拒绝。
`X2CWorkspace<std::complex<double>>` 复用同一 FW 解耦实现，接受原生 spinor
`S/T/V/W`，其中 `W=<σ·p χ|V|σ·p χ>` 保留自旋相关项。输入是完整 Hermitian
矩阵；接口支持一般复数 Hamiltonian，不自动假设时间反演。数值矩阵和 LAPACK 实数
工作区由对象的 allocator 在准备期分配；`Compute` 不追加分配。
有限性及 Hermitian 缺陷检查使用整矩阵尺度：
`max|A-A†| <= 1e-11*max(1,max|A|)`，与其他 SCF 矩阵检查一致。
这允许大核吸引矩阵的近零项存在舍入噪声，不投影或改写输入；超限和非有限输入仍拒绝。
`SFX2CWorkspace` 保留为 `X2CWorkspace<double>` 的兼容类型名，实数算法未复制。
这是一电子 X2C1e 内核；X2CAMF、Gaunt/Breit 平均场与二电子 picture change
各有独立的物理近似，不能由复数解耦自动推出。

可选调用方输出 `lift` 保存矩形映射 U（4C 行、2C 列），满足 C4=U C2、
U†M4U=S，供参考密度转换和相关积分回变换使用。它须与输入、O2 和内部工作区
不重叠；准备检查失败时两个输出均保持不变，不增加现有工作区容量或执行期分配。

`X2CWorkspace<T>::PictureChange(C,M4,O4,O2[,cutoff,lift])` 对调用者选定的完整电子
分支做算符 FW 变换。C 为 `[2n,n]`，M4/O4 为 `[2n,2n]`，O2 为 `[n,n]`；
C 必须满足 `C†M4C=I`（最大元素误差不超过 `1e-9`），大分量 CL 满秩。
M4、C、O4 使用同一物理 RKB 坐标和小分量缩放，接口不隐式乘 `2c`，也不筛选占据态。
令 S 为 M4 的左上块，`G=CL†SCL`，`U=C G^(-1/2) CL†S`，结果为 `U†O4U`，
满足 `U†M4U=S`，并对电子轨道的酉旋转不变。不形成 CL 的显式逆。
复用已有数值容量，执行不追加 AutoQC 分配；支持共轭/strided 输入和 strided 输出，
拒绝输入输出 alias、非 Hermitian 算符、非正定 G 和大分量降秩，成功前不写输出。
调用者负责电子分支的物理选择与所有视图寿命；这一步本身不生成 AMF 算符。

`SFX2CWorkspace::Compute` 返回 `SFX2CReport{large_rank,small_rank}`。低层降秩必须
显式提供末尾 `retained_overlap` 输出，得到与 H 匹配的有效度量；未提供时仍拒绝秩亏。
该输出允许与输入 S 完全同址同 strides，其他输入/输出 alias 拒绝；数值成功前不写调用方输出。
分子级 `SFX2C1e` 同时回投 H 和有效 S，让共享 SCF 按保留空间占据。满秩时保留原 S，
热执行不新增分配，工作区容量不变；非空问题的大/小分量保留秩均须非零。
高层大分量降秩目前要求 `uncontract=false`：去收缩 primitive 空间的大分量降秩
仍明确拒绝，因为回投前还需使 J/K 的 AO 基函数采用同一投影映射；不能只改 H/S。
去收缩路径允许大分量满秩下的小分量降秩，原 contracted 双电子积分保持一致。

去收缩复用 BasisData 的原始 primitive 顺序与精确指数去重。按归一化径向
系数构造 `chi_contracted=chi_primitive B`，返回 `Bᵀ S B` 与 `Bᵀ H_FW B`。
核模型和中心沿用 Mole，包括 Gaussian 核及 ghost；不自动更换核模型。
公式参考 [PySCF X2C](https://pyscf.org/_modules/pyscf/x2c/x2c.html)，
以已有 NDArray/LAPACK 独立实现；没有复制参考源码。

低层 Compute 只使用已准备的数值缓冲，输入支持 affine stride；H 输出不许与
输入/工作区别名，有效 S 输出仅允许上述精确同址例外。验证和计算在私有缓冲完成后才发布结果。`Bytes()` 包含
工作区对象和对齐后的数值容量，不包含调用方 S/T/V/W/H、BLAS 内部申请或 RSS。
高层 `SFX2C1e::Into` 是一次性准备：所有 basis、映射、积分计划和数值 scratch
均用给定 allocator，受 Mole/max_memory 与显式 byte_limit 限制；执行结束即释放。
高层 HF 迭代不会重复去收缩或解耦。原 NR `Run()` 身份与数值路径保持兼容。

用户自定义单电子策略也可提供 `Identity(method_identity)` 和
`Into(MoleView,GtoRequest,S,H,scratch,allocator,context,byte_limit)`；调用同步完成，
不得保留 scratch/view。策略负责科学身份、资源预检以及 S/H 的正确性。
运行时不引入虚函数、全局 registry 或另一套 SCF 循环。

Checkpoint 用同一策略校验：
`LoadSCFCheckpoint(method,path,4096,hamiltonian)`，然后
`method.WithRestart(restart,hamiltonian).Run(hamiltonian)`。
读取/运行时改变去收缩、光速或换回 NR 均拒绝旧 Hamiltonian 身份；restart
仍只恢复密度，再构造当前模型的物理 Fock。性质 picture change 和 AMF 见下文各自接口；解析核梯度
和独立 X2C 工作基组的跨基组投影尚未实现。

## SNSO：显式的一电子自旋轨道屏蔽

`scf/x2csnso.hpp` 提供 `X2CSNSO<scheme, X2COneBodyOptions>`，与 `X2C1e`
共用解耦、资源及回收缩路径。参数化、光速和去收缩选择均为编译期参数；
`scheme` 支持 `kBoettger`、`kDC`、`kDCB`、`kRowDependent`，默认后者。
它是独立 Hamiltonian，具有独立身份，不叠加 X2CAMF 或 SAP，也不改变默认 X2CAMF。
DC/DCB 是参数的拟合目标，不表示执行完整四分量 DC/DCB 或显式 Breit 两电子积分。

```cpp
#include "scf/krhf.hpp"
#include "scf/x2csnso.hpp"

auto result = autoqc::KRHF(mol).Run(
    autoqc::X2CSNSO<autoqc::SNSOScheme::kRowDependent>{});
```

在去收缩后的 FW Hamiltonian 上，先转到 `[alpha,beta]` 实球谐坐标，保留
`h0=(haa+hbb)/2`，将三个 Pauli 向量分量乘
`1-sqrt(Q(lA,ZA)*Q(lB,ZB)/(ZA*ZB))`，再转回原生 spinor 并回收缩。
Boettger 的 `Q=l(l+1)(2l+1)/3`；其余参数见
[Ehrman 等，JCTC 2023，式 5–6 / 表 2](https://doi.org/10.1021/acs.jctc.3c00479)。
高角动量按该公式延拓，不将参考实现的 l=7 数组上限作为模型限制；当前角变换支持
l≤24，实际积分范围仍由后端决定。不截断负的屏蔽因子。s 耦合保持原值；
非 s 壳层要求完整核电荷，拒绝 ghost/有效电荷替代，不猜测缺失的原子模型。

专家接口 `SNSOWorkspace(mol)` 返回复数标量数量 `4*(4*lmax+2)²`，
全 s 空间返回零；空 Mole 延用分子层的拒绝规则。
`SNSOInto<scheme>(mol,frame,H,workspace)` 原位计算。
H 必须属于同一原生 spinor frame，并为未屏蔽的一电子 SO-X2C Hamiltonian；
低层裸视图不能自动鉴别 AMF/SAP 来源。仅接受正行主 stride、连续列的本地矩阵。
壳层/收缩对复用两张角变换及两个面板，不分配全局 O(N²) 变换或映射缓存，
不新增 AutoQC 动态分配。布局、身份、alias、核源、有限性和 scratch 容量在写出前验证；
运行中后端或数值失败使原位输出无效，不承诺回滚。高层策略沿用私有暂存后发布的语义，
面板计入 Mole/显式预算；第三方 BLAS 内部内存另计。

## SAP-X2C：原子势屏蔽的解耦

`scf/x2csap.hpp` 提供 `SFX2CSAP<X2COneBodyOptions>` 与
`X2CSAP<X2COneBodyOptions>`，分别用于 RHF/UHF/ROHF/GHF 的实标量路径与
原生二分量 X2CHF/KRHF。SF/SO、光速及去收缩均由类型确定；
默认去收缩后解耦、再回收缩，沿用一电子 X2C 的度量删秩限制。

```cpp
#include "scf/krhf.hpp"
#include "scf/x2csap.hpp"

auto result = autoqc::KRHF(mol).Run(autoqc::X2CSAP<>{});
```

实现遵循 [Surjuse/Valeev，JCTC 2026，式 22](https://doi.org/10.1021/acs.jctc.6c00032)：
`H = FW[V+Ve, W+We] - Ve`。减去的是裸 `Ve`，不是 picture-changed 势。
屏蔽数据固定为随安装提供的 `sap_grasp_large.1.nw`；其 source hash 进入
Hamiltonian 身份，加载时校验完整 basis identity。原始拟合系数 `c` 直接生成
权重 `-c` 的单位电荷高斯势，不做轨道收缩归一化或正值投影。
ghost 不产生屏蔽源；非 ghost 要求基组元素与完整核电荷相同，不猜测 ECP 模型。
点核/高斯有限核保留各自的裸 V/W，屏蔽势的核宽独立来自 SAP 拟合。

当前势积分提供方为显式 libcint，其他后端拒绝；不改变电子–电子 JK，
不叠加 SNSO/AMF，也不改变默认 X2CAMF。该模型与 SAP 初猜是两个独立功能。
相对普通一电子 X2C，多保留一张源空间 Ve 矩阵；We 复用已有输出槽。
加载数据、primitive 描述、矩阵、积分 cache/shell panel 均来自显式预算，
最终 S/H 在私有计算成功后发布；第三方 BLAS/LAPACK 内部内存另计。
这里是一次性 Hamiltonian 准备，不宣称整个 Prepare 无分配。

## EDIIS / ADIIS

`method.WithDIIS(DIISKind::kEDIIS)` 或 `kADIIS` 选择原生 simplex 权重求解；
默认仍为 CDIIS。也可在 `SCFOptions.diis` 中选择，并设置
`diis_switch_gradient>0`：物理正交化 commutator 的范数到达该阈值后，单向
切到 CDIIS 并清空历史；默认零表示不自动切换。`SCFOptions.simplex` 控制
权重子问题的迭代限与 KKT 阈值，`mixing.history` 控制共同历史容量。
`mixing` 的 residual-fit、系数限及 damping 参数只用于 CDIIS；共同的
`fock_damping` / `level_shift` 仍位于混合之后、轨道对角化之前。

RHF/UHF/ROHF/GHF/DHF 共用这条路径。ROHF 的模型使用两个物理 spin Fock，
不是 Roothaan effective Fock；被混合的对象仍是迭代用的 effective operator。
DHF 保留电子分支选择，不把能量 proxy 当作最终物理能量。准备的数值容量
与原 CDIIS 相同，借用 fit 缓冲存物理 Fock，不新增一套矩阵历史。

`SCFReport.energy_diis_steps`、`diis_switches`、`simplex_partial_steps` 与
`simplex_kkt_gap` 记录实际模型步、切换和最新子问题状态；partial 仍使用
可行候选，不冒称求得全局极小。每次 Run 清空历史，checkpoint 只恢复密度，
这些诊断不复用旧历史。最终收敛仍必须经过未混合的 fresh physical Fock。
目标函数定义及与 PySCF EDIIS 的系数差异见 `docs/solvers.md`；没有声称完整
M4、困难体系优势或 KDIIS 已完成；SOSCF 状态见下节。

## SMH：OAO 模型与有界微迭代

`scf/smh.hpp` 的 `SMHSpatialModel` 已实现 Qin/Wang/Suo
[JCTC 2024](https://doi.org/10.1021/acs.jctc.4c00893) 的式 19、20、22，
通过 `RHF/UHF/ROHF/ComplexRHF/GHF/X2CHF::RunWithSMH()` 接入精确 macro/模型 micro 循环；
native 2C KRHF 使用下述显式 Hamiltonian 入口。
它仍是近似响应模型，精确 JK 由原 provider 负责。
输入为未删秩、未置换的**对称 Löwdin 正交 AO** 密度；不能直接传普通 AO 密度，
也不能把 canonical whitening 的本征向量列当作保留原子标签的 OAO。
原 AO frame 用作身份锚点；裸矩阵的实际变换约定由调用者保证，接口不自动识别错误基底。

设 μ 属于 A，κ 属于 B，η 使用 Hartree，R 使用 Bohr：
`γᵖ_AB = [R_AB^p + ((η_A+η_B)/2)^(-p)]^(-1/p)`。
Coulomb 的 p=1.92，exchange 的 p=2.27，未引入 sTDDFT 的 `cx^-1` 因子。
`J_μν=δ_μν Σ_κ γᴶ_A,B D_κκ`，`K_μν=γᴷ_A,B D_μν`。
RHF 的 `J-K/2` 和 UHF 的自旋通道组合仍由方法负责，不藏入存储或模型系数。
两组 γ 是不同的拟合响应核，不能据此冒充一张物理 Coulomb ERI。

默认硬度逐项取自用户提供 SI Figure S1 的 Z=1–86 表，以
[CODATA 2022](https://physics.nist.gov/cuu/pdf/factors_2022.pdf) 的
`1 Eh=27.211386245981 eV` 转换。SI 的 Cr=3.3017 eV 与正文示例 3.1567 eV
不一致，这里明确采用 SI 的完整优化表。构造时可显式传每中心的 Hartree 硬度；
无表元素必须提供参数，不静默猜测。模型使用 basis center 的元素身份；ghost 的
基函数标签不等同于核电荷。这里的代数支持不代表 ghost 或相对论 SMH 已通过分子收敛验收。

准备期通过显式 allocator 复制 AO→center 映射和两张 center×center γ 表，
`TensorMemoryPlan` 计入对齐；不保存四指标积分。`Bytes()` 包含对象及自有逻辑容量，
不包含原 Mole、调用方输出/scratch、分配器 backing 或进程 RSS。allocator 的 owner 须保持存活。
`WorkspaceElements(J,K)` 给出 T 元素数：J 使用 `2*ncenter`，K 使用 `nao²`。
执行支持实/复 general 密度、affine stride/共轭输入、J-only/K-only、assign/accumulate；
不投影 Hermitian，不申请新内存。frame/容量/alias/非有限值及累加溢出在写出前拒绝，
assign 不读取旧输出；工作区内容在失败后不保证保留。独立输出和 scratch 可复用只读模型，
尚未运行多线程验证。

`SMHMicroWorkspace<T>(model, S, filling, allocator, options, byte_limit)`
准备完整对称 Löwdin 变换 `X=S^(-1/2)`、逆映射 `Y=X†S`，借用 model，
复制必要数值，不借用输入 S。model 和 allocator owner 必须存活；拒绝临时 model、
删秩 metric、非本地或错误形状。支持一至两组独立空间轨道、固定整数占据；
`SMHMicroWorkspace<complex<double>,true>` 则用于 GHF 的完整 spin-stacked
空间轨道：仅一组占据为 1 的 spinor 列，metric 必须严格为 `I_spin ⊗ S_spatial`。
两组对角 spin block 不同、非零 off-spin metric、错误 frame/通道/占据均拒绝，
不把一般 native spinor metric 投影成这个形式。

GHF 扩展使用 `J_(pσ,qτ)=δ_στ δ_pq Σ_(rυ) γᴶ_p,r D_(rυ,rυ)` 和
`K_(pσ,qτ)=γᴷ_p,q D_(pσ,qτ)`：Coulomb 取自旋迹，exchange 保留完整 αβ/βα 相干。
空间模型的 `SourceFrame()` 保持 native 球谐定义；`SpinFrame()` 从相同分子元数据
生成 α-then-β 身份。微迭代在四个空间 density block 上调用同一个模型，
复用现有 `GHF::FockInto`，不新增积分核或每轮数值内存。
实对称 γ 保持 Hermiticity 和全局 SU(2) 自旋旋转协变性；这是由论文空间模型
与自旋指标公式得到的扩展，不能据此声称论文已验证 GHF，也不能当作 native
Kramers 或 DHF no-pair 模型。

原生 2C 通过构造参数末尾的 `AoRepresentation::kSpinor` 选择实际 native frame
及 `ao_loc[2]` 的 AO→center 映射；默认仍为球谐。保留公开名 `SMHSpatialModel`，
不另建 owning tensor。令 P_A 为 OAO 的中心索引投影，则
`n_A=Tr(P_A D)`、`J=Σ_AB γᴶ_AB n_B P_A`、`K=Σ_AB γᴷ_AB P_A D P_B`。
各中心内的幺正变换与 P_A 对易，因此模型和对称 Löwdin 变换都随该变换协变。
完整 κ=0 的球谐 AO×spin→耦合 spinor 变换逐 shell/contraction 满足此条件；
这依赖实际顺序、归一化和中心标签，不能仅把矩阵维数乘二。
原生 spinor 输入要求 complex，微迭代仅一组占据为 1 的轨道，允许其实际复数
Hermitian metric；不套用 GHF 的 `I_spin⊗S` 限制。
该模式的 `SpinFrame()` 拒绝调用；`SourceFrame()` 才是原生 spinor 身份。

`X2CHF::RunWithSMH(options,hamiltonian,start_cycle)` 与普通 `Run()` 一样默认
X2CAMF，并在准备前检查 Hamiltonian frame。生产计算使用原有复数 s1 积分 JK；
模型不是实 Coulomb s8，也没有更改物理 X2C/AMF Hamiltonian。κ 分支裁剪、
非中心局域的变换、Kramers 和 4C no-pair 微迭代不由这项推导自动授权。

`KRHF::RunWithSMH(options,hamiltonian,start_cycle=3)` 复用相同宏迭代和
Hamiltonian 的 JK 准备接口，支持 native 2C 或下述 RKB no-pair 模式。
KRHF 仍由调用者显式选择 Hamiltonian，没有默认 2C/4C。
专家接口 `SMHMicroWorkspace<complex<double>,false,false,true>` 在构造参数末尾
接收 `SpinorKramersOrderInto` 的 `[u,Theta u]` AO 次序，复制 O(n) 元数据；
调用者保证该次序代表实际时间反演，构造检查完整置换及 partner 同中心。
MO 列为交错 `[c,Theta c]`，占据起点和数目必须为偶数。S、anchor D/F 必须
time-even；不做静默投影。每个占据–虚轨道坐标同时旋转其 partner：同向坐标
使用共轭参数，交叉坐标使用负共轭参数，保留配对、度量正交和电子数。
这是现有 Kramers 轨道图的受约束 Givens 代数，未使用无约束旋转后投影。
原生 AO 的时间反演留在各 shell/中心内，因此中心投影与 Theta 对易；实 γ
模型和完整对称 Löwdin 变换均保持时间反演。此推导不覆盖 RKB no-pair。
所有 order 容量计入 `Bytes()/PreparationBytes()`；数值 panel 沿用原 workspace。
独立 NumPy 8×8 复 metric/三次 micro 参考，以及小 LiH 的 incore/direct
真实复数 ERI 全域 JK 检查覆盖该扩展；不代表困难体系或重元素收敛性已验证。

`DHF<physical>::RunWithSMH(options={},start_cycle=3)` 使用原 DHF 驱动，
保留 Coulomb staging、物理 Hamiltonian 和可选 energy-only Visscher 修正。
`KRHF::RunWithSMH(options,DiracHamiltonian<physical>{},start_cycle)` 则选择
相同的 4C 电子子空间限制，并额外保持 Kramers 配对。
专家模式为 `SMHMicroWorkspace<complex<double>,false,false,kr,true>`；模型
构造参数追加 `AoRepresentation::kSpinor, AOFrameLayout::kRkb, small_scale`。
RKB frame 的 scale 必须与真实 S/H 一致；large/small 中心标签来自实际 shell
映射及其中心局域的 RKB 导数对应，γ 不额外乘第二遍 `1/(2c)`。

RKB 采用现有度量策略的 `W=diag(S_ii^(-1/2))` 归一化，随后
`X=W(WSW)^(-1/2)`、`Y=X†S`；此时 X/Y 一般不是 Hermitian。
OAO 密度为 `Y D Y†`、Fock 为 `X† F X`，仍有 `Tr(D_OAO)=Tr(DS)`。
中心模型的 J/K 公式作用于这些归一化 OAO 标签，保留完整复数 LS/SL exchange
相干；它是独立定义的近似响应模型，不是精确 Gaunt/Breit 的替代或论文原有结果。
拒绝非零 LS overlap、删秩 metric 和错误布局。

每个宏步用真实 Fock 确定电子谱分支；微迭代固定该步正能列张成的空间，
只旋转其内部的占据–虚轨道，海态不作为电子虚轨道，且海态 C 列原样保留。
专家 filling 必须从 `n/2` 起，电子数不超过 `n/2`；每次调用检查当前有序谱
跨越 `-c²` 及正确电子占据。DIIS 的成对 D/F anchor 可以来自不同宏步投影，
不把它们偷偷投影到本次子空间。下一宏步重新更新真实谱和物理收敛判据。
数值临时量复用已有 plan，复制的占据描述另计准备预算；SMH 关闭时保留
普通 DHF workspace 容量。

H/W 组合入口为 `Method<H,W>::Bind(h,mf).RunWithSMH(options,start_cycle)`；
NR、scalar/native X2C 和 RKB 使用各自原生宏迭代。SMH 的中心化学硬度模型
不读取真实 ERI；构造 `SMHSpatialModel` 时可在 `small_component_scale` 后传入
有限的 `interaction_scale`（默认 1），同时缩放辅助 γᴶ/γᴷ，不改变 AOFrame、
`Bytes()` 或执行 scratch。组合入口从 H 取得总 Coulomb 系数；未提供 coupling
接口的原生模型默认使用 1。
允许零或负系数；这不保证辅助模型能加速收敛。Gaunt/Breit 不进入这个近似
密度响应，而保留于每次微迭代的物理 Fock 锚点；下一宏步重建完整带权磁势。
一体项和显式常数仍属于原物理目标，最终收敛判断使用完整物理 Fock/能量。
SMH 不是精确 Hessian，也不改变既有电子支、Kramers、预算和失败回退协议。

ROHF 使用 `SMHMicroWorkspace<double,false,true>`：两组物理 spin Fock/密度和
一套严格相同的 C。每次调用复制当前两行 0/1 占据到准备好的缓冲，检查数目及
minor 子空间嵌套；支持宏迭代选出的非连续 open 列以及 β 为 majority。
两列的占据向量相同时不旋转；closed/open/virtual 的 shift 权重为 0/0.5/1。
微迭代在 OAO 中复用 `ROHF::EffectiveFockInto`，更新一次共享 C，再构造两个
密度；固定本次占据标签，不做内部 open 轨道重排。有效 Fock 的 closed–open、
open–virtual、closed–virtual 元素分别对应 Fminor、Fmajor、(Fα+Fβ)/2，
与物理轨道梯度一致。这是模型的 ROHF 扩展，尚无困难体系收敛性保证。

专家入口 `RefineInto(state, anchor_density, anchor_fock, combine)` 接收
**同系数外推**的 AO Fock/密度锚点，使用式 11、12 的
`h0_model=X† F_anchor X - V_model(Y D_anchor Y†)`。
以 `C_OAO=Y C_AO` 构建当前密度，每步重建模型势，在当前 MO 中做有限
occupied/virtual Jacobi sweep，最后以 `C_AO=X C_OAO` 返回轨道和密度。
默认最多 10 microiterations、每步 8 sweeps，virtual shift 为 0.4 Eh，
目标将最大 occupied/virtual 元素降低至初值的 0.1；不对角化占据或虚轨道内部块。
最近单位阵的实/复旋转保持当前子空间分支，不保证全局 Aufbau 最低解。

`combine` 仅复用方法 `FockInto` 的 J/K 组合代数；接收的私有 state 只绑定 Fock，
另有预备的模型 JK、零 hcore 和输出 span，不能用它调用精确 JK 或能量。
执行不申请新受控内存；`Bytes()` 计对象及对齐的持久容量，
`PreparationBytes()` 另计仅准备期存活的 whitening 实数缓冲；两者都不含借用的
model、调用方状态、allocator backing 或第三方 BLAS/LAPACK 内部分配。
一个 workspace 不可并发复用；独立 workspace 可借用同一个只读 model。

C 原位更新，D 覆盖写入；D 锚点可与输出 D 完全相同，其他不支持的别名拒绝。
输入、占据、metric 正交性及所有候选数值通过检查后才一起发布 C/D；
失败保留调用方 C/D，回调的外部副作用不回滚。Fock、轨道能量、占据不修改，
所以返回的瞬时 state 必须经过下一次精确 macro Fock，才可作为完整物理结果。
共享 ROHF 专家调用还须传入
`orbital_operator(private_state, identity_overlap, scratch, effective)`，仅在给定
缓冲中构造轨道有效算符；private_state 绑定当前模型 D/F/C/占据，能量未绑定。
复用已失效的 JK 缓冲作 4*nao² scratch、whitening 标量区作两个有效矩阵，
另有 2*nao 个持久 double 占据标签；这些容量全部计入准备计划。
`SMHMicroReport` 记录模型构建、迭代、sweep、旋转与密度 RMS；
`model_converged` 只描述模型密度停止条件，不是 SCF 收敛。

普通入口 `mf.RunWithSMH(micro_options, hamiltonian, start_cycle)` 使用分子的
allocator 与内存上限，默认 `start_cycle=3`（cycle 从 0 计），`Run()` 默认行为不变。
例如 `RHF(mol).WithJK(JKAlgorithm::kDirect).RunWithSMH()`；用户不传 allocator。
限制为原空间 AO frame 的 RHF/UHF/ROHF/ComplexRHF 轨道，或上述 spin-stacked
GHF、原生 X2CHF spinor，或上述 DHF/KR 模式，均要求完整 metric 秩，
不与 SOSCF 或其他轨道优化器同时启用。

配对的 `SCFWorkspace<T,true>` 将 `[F,D]` 作为同一个状态，保留原误差空间，
直接复用 CDIIS、EDIIS、ADIIS；最小历史、回退、环形历史和混合阻尼都使用
相同系数。Fock damping 也作用于整组 `[F,D]`；level shift 仅用于宏轨道更新，
微迭代收到的锚点恢复为未 shift 的配对 Fock。普通 `SCFWorkspace<T>` 不增加
密度历史容量。外层 density damping 在微迭代候选之后应用。

ROHF 的 `SCFWorkspace<double,true,true>` 明确混合物理 `[Fα/Fβ,Dα/Dβ]`，
不把非线性的有效 Fock 当作模型锚点。混合之后，使用**当前 determinant 密度**
的投影与混合物理 Fock 重建宏有效算符；占用已经用完的 residual 缓冲，并只为
此模式准备 4*nao² scratch。物理锚点始终未 shift，因此没有额外一套物理 Fock
历史，也不会扩大普通 SCF 的历史或 scratch。此选择只影响显式 SMH；普通 ROHF
`Run()` 保持原有有效 Fock DIIS 路径。

准备时以分子及进程资源的当前可用量预检新 model/micro 容量，已有结果、JK、
SCF 历史等受控分配仍存活，并额外预留 JK 报告的 external payload。
微迭代数值或 backend 错误保留精确宏轨道候选，记录 fallback 后进入下一次真 Fock；
布局、别名、资源等契约错误直接抛出。`SCFReport.smh_calls/iterations/model_builds/`
`sweeps/rotations/fallbacks` 分别记录尝试、成功返回的迭代/旋转和失败次数；
model_builds 在组合模型势时计数，包含失败调用中已进入组合函数的模型构建。
第三方 BLAS/LAPACK 内存仍单独报告，不能据此声称进程零分配。

停止判断只使用精确宏 Fock 的能量、梯度、密度变化与 fresh final check；
模型停止条件不会声明 SCF 收敛。小 H₂ 的 incore/direct RHF/UHF/ComplexRHF/GHF
用于独立全域 ERI 收缩复核；GHF 小矩阵另检查复数相干、自旋协变和独立 NumPy
micro 密度。困难体系、相对论扩展和加速比仍未验证。
ROHF 另以三轨道独立 NumPy 模型、物理能量梯度有限差分、spin-majority 交换与
Li/sto-3g 的两个物理 Fock 全域 ERI 收缩复核。
原生 2C 另以含 p 轨道的 LiH 检查中心局域变换、复 metric 与微迭代协变性，
以 LiH 的 X2C1e incore/direct 检查独立复数 s1 JK/能量；默认 X2CAMF 的小 H₂
用于入口验证，因其在默认 start_cycle 前收敛，该例没有执行模型更新。

## SOSCF 轨道坐标

`scf/soscf.hpp` 的 `SCFOrbitalChart(occupations,allocator,active,limit)`
固定一组参考轨道的非冗余旋转。`occupations` 是 `[channels,norb]` 的 0/1/2
占据快照；多个 channel 共用一套 C，适用于 ROHF 的 α/β 物理占据。
RHF 用单行 2/0；GHF 用复数坐标和单行 1/0。UHF 每套 C 单独使用一个 chart，
但两套坐标必须一起交给 BFGS，且 Fock 构建必须包含自旋间耦合。
`active` 为空表示全部活动，否则只有两个指标都标记为 1 的 pair 才保留。
DHF 可用它明确排除负能轨道；这只约束固定电子子空间，不等于已实现 DHF
自洽 no-pair projector 更新或证明全 DHF 二阶收敛。

按 `p<q` 顺序，保留各 channel 占据向量不同的 pair。每对坐标 z 定义
`U=[[cos(r),-sinc(r)*conj(z)],[sinc(r)*z,cos(r)]]`，`r=abs(z)`。
`RotateInto(Cbase,x,C)` 计算 `Cbase*U0*U1*...`；这是有序乘积坐标，
不能与 `exp(sum K)` 混为一谈。它保持 Cbase 已有的 S 正交性，不修正输入。
`GradientInto(Fmo,x,g,scratch)` 的 Fmo 为 `[channels,norb,norb]`，必须是
当前 C 下的**物理** `C†F_h C`，不能传 Roothaan effective Fock 或阻尼结果。
零点导数为 `g_pq=2*sum_h(n_hp-n_hq)*F_h,qp`；有限 x 使用完整反向链式
求导，复数 g 表示 `dE/dRe(x)+i*dE/dIm(x)`。因此 BFGS 可以在同一固定
坐标系中保存 secant 历史，不能在重设 Cbase 后继续使用旧历史。

元数据容量 `MetadataBytes()` 包括占据与 pair 快照；梯度 scratch 由
`GradientWorkspaceElements()` 给出，为 `2*norb*norb+npair` 个 T。
Rotate/Gradient 不申请动态内存，不访问积分、MPI 或存储。输出与输入、scratch、
chart 元数据不能重叠；支持只读负 stride/共轭输入，输出不得带共轭标记。
元数据、非有限输入、非 Hermitian Fock、别名、容量均预检；梯度先存 scratch
再发布，旋转中的数值溢出则可能使输出无效。raw view 的 AO 身份和
`Cbase†S Cbase=I` 由调用方保证；高层方法仍须检查科学身份与生命周期。
chart 可只读共享，调用必须有独立输出/scratch，源占据数组不必继续存活。

`RotateJvpInto(Cbase,x,dx,dC,scratch)` 和
`RotateVjpInto(Cbase,x,Cseed,xbar,scratch)` 提供同一有序乘积的系数导数，
可接收 MP/CC 的任意系数 cotangent，不要求它具有物理 Fock 的形式。
Cbase 在此边界固定；复数仍按实内积，不能按全纯函数处理。
dx/xbar 对应 x 的完整原始 Storage，支持 origin、padding、负 stride、
重复地址和 conjugate 标记；VJP 对重复地址归并并应用共轭映射的真实伴随。
dC 只覆盖输出矩阵的逻辑元素，保留 padding；Cseed 是逻辑矩阵视图且保持不变。
JVP overwrite，VJP add-to。所有可写 backing spans 与输入、chart metadata、
其他输出和 scratch 都必须分离；无须调用方提供 tape。

`RotateJvpWorkspaceElements(rows)` 为 rows*norb 个 T，
`RotateVjpWorkspaceElements(rows)` 为 2*rows*norb+npair 个 T；
没有坐标或 rows=0 时两者都为零。反向扫描用逆旋转重建前缀，
不保存每个 pair 的完整矩阵。形状、非有限输入、容量和 alias 在写出前检查；
数值运算溢出可能使结果无效。规则是该 chart 的解析一阶微分，不需要链接
Enzyme，也不意味着已提供 relaxed HVP 或相关方法的轨道优化器。

`RotateVjpJvpInto(Cbase,x,dx,Cseed,dCseed,xbar,scratch)` 提供同一实际
有序旋转的方向 pullback：`D[J_chart(x)* Cseed][dx,dCseed]`。
Cbase 固定，xbar 仍是原始坐标 Storage 上的 add-to 结果；复数以实内积解释。
Cseed/dCseed 可各自具有不同 stride/origin/conjugation，均保持只读。
它同时包含前缀方向、反向系数方向和每个 pair 的真实二阶导数，不用原点
Hessian 或另一种指数 chart 的二阶导数代替非零 x 的几何项。

`RotateVjpJvpWorkspaceElements(rows)` 为 `4*rows*norb+npair` 个 T；无坐标或
rows=0 时为零。一组 C/dC、另一组反向状态/方向和最终坐标结果均由调用方
显式提供 scratch；逆旋转重建前缀，不保存逐 pair tape，不新增数值分配。
近零径向函数使用稳定级数，大半径计算避免形成半径平方/立方。适用数值域
要求输入及所需中间值有限；非法 shape/alias、非有限输入和短 scratch 先于
输出写入失败，方向结果先在 scratch 完成后再归并。已有一阶查询和执行不变。
独立测试采用小矩阵指数的混合方向展开，并检查方向差分、双线性对称性、
重复/共轭坐标、并发 scratch 和超大有限半径。该接口不依赖 Enzyme；它只是
完整 relaxed HVP 的 chart 部分，尚不等于振幅/伴随响应和物理 AO2MO/Fock
依赖已经接通。

当前测试覆盖非正交度量、有限位置的实/复梯度、ROHF 共同轨道、UHF 耦合和
冻结轨道。`Reserve(n,channels,allocator)` 可预留全部 pair；`Reset(occupations,active)`
在已分配容量内重绑，不申请新内存。Reset 必须独占 chart，并使旧坐标与 BFGS
历史失效；容量不足会在修改快照前拒绝。


## 原生 SOSCF 与共享迭代器

算法参考用户提供的 [Chaban–Schmidt–Gordon (1997)](../plan/scf/s002140050241.pdf)
和 [Neese (2000)](../plan/scf/1-s2.0-S000926140000662X-main.pdf)，并核对
[ORCA 6.1 SCF 手册 §2.6.6–2.6.7](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html#approximate-second-order-scf-soscf)。
BFGS SOSCF 使用近似逆 Hessian 更新；AH 方向与带信赖域的 TRAH 分别说明，
不以步长截断冒充 TRAH。AutoQC 的梯度度量、启动条件、回退及预算见下文，
不承诺复制 ORCA 的全部默认策略或性能。

`RHF(mol).WithSOSCF().Run()`（以及 UHF/ROHF/GHF/DHF）显式启用原生轨道 BFGS。
可传 `SOSCFOptions`，也可设置 `SCFOptions::soscf`；默认空值保持原 CDIIS 路径，
不准备 SOSCF 数值缓冲。没有调用 Lite/++，也没有把该算法称为 Newton/AH/TRAH。

```cpp
autoqc::SOSCFOptions optimizer;
optimizer.start_gradient = 0.01;
auto result = autoqc::RHF(mol).WithSOSCF(optimizer).Run();
autoqc::msg::println("SOSCF steps={}, trial Focks={}",
                     result.Report().soscf_steps, result.Report().soscf_trials);
```

在现有共享循环内，物理残差小于 `start_gradient` 后固定当前参考轨道，
按实际占据与保留秩重绑 chart。初始对角 Hessian 为
`2*sum_h(n_hp-n_hq)*(F_h,qq-F_h,pp)`，用 `minimum_gap` 正下限处理非正/小分母，
不取绝对值。UHF 两组坐标共享一个 BFGS；ROHF 用共同 C 和两套物理 Fock。
每步限制坐标向量的欧氏范数，用真实 Fock 的能量做 Armijo 回溯。
接受后复用刚构建的 Fock；拒绝恢复 D/F/C/迭代算符，再走原来的常规迭代。
曲率失败清空 BFGS；无下降方向、试探/步数预算耗尽则在本阶段停用 SOSCF。
物理梯度已达到容差时直接交回最终验证；固定 chart 梯度已足够小而完整残差未收敛时回退常规更新，避免在浮点能量分辨率下反复线搜索。最终仍经过已有的物理算符规范化和 fresh-Fock 收敛检查。

默认 `history=8,max_steps=32,line_search_steps=12,max_fock_calls=128`，
`start_gradient=.01,max_step=.2,minimum_gap=1e-3`。启动用现有投影交换子范数，
不是 ORCA 最大梯度分量的同名阈值。`max_step` 是固定 chart 坐标范数上限，
不是 TRAH 信赖域。`max_steps` 限制一个活动阶段；`max_fock_calls` 限制本次 Run
的 SOSCF 试探调用总数。能量/密度/正交性容差保持原设置。
密度阻尼会破坏当前轨道与密度的一致性，因此与 SOSCF 同时设置时拒绝；
Fock 阻尼和 level shift 仍仅用于常规迭代阶段。

`SCFReport` 记录 `soscf_starts/steps/trials/rejected/fallbacks/restarts/gap_corrections`。
`soscf_gradient_norm` 是最近一次方向准备时的固定坐标梯度，不能代替物理残差。
`exact_fock_calls` 包括所有线搜索及最终验证，接受的 Fock 不会重复记账。
DHF 只旋转当前电子分支，仍验收完整物理交换子；若固定子空间不足以继续下降，
回到已有自洽分支对角化。它是受完整残差检查的混合路径，尚不能视作完整的
no-pair Newton/响应/Hessian 或 Kramers SOSCF 实现。

专家入口预先构造 `SCFSOSCFWorkspace<T>` 并作为 `SCFWorkspace::Run` 最后一个
参数传入。它绑定尺寸、轨道分组和 options；不匹配会拒绝。所有 chart 容量、
备份、MO Fock、向量和 BFGS 工作区在 Run 前分配，`Bytes()` 计入对象和缓冲；
`Mole` 高层沿用已有资源与 max_memory。Run 内不申请新 AutoQC 数值或 metadata
内存；BLAS 内部与异常分配另计。一个工作区只顺序使用，每次 Run 清空历史。
轨道试探抛异常时，恢复进入试探前的 D/F/C/effective 后重新抛出；
回调不得修改能量数组、占据、metric 或基点 Hamiltonian，回调的外部状态不回滚。
`exact_fock_calls` 和 `soscf_trials` 在进入 Fock 回调前计数，抛异常的调用也消耗
`max_fock_calls`；轨道/密度准备尚未进入 Fock 时不计数。计数保留实际尝试，
不会随物理缓冲恢复而减少；这不是整个 SCF Run 的事务保证。
当前小分子数值检查不代表困难体系成功率或端到端速度目标已完成。

## 固定轨道基点的密度与 Hessian 响应

同一个 `SCFOrbitalChart` 提供 `DensityResponseAtOriginInto(v,dDmo)` 和
`HessianAtOriginInto(Fmo,response_mo,v,Hv,scratch)`，均在 **x=0** 求值。
前者覆盖写入 `[channels,norb,norb]`，以 `K_qp=v_pq`、
`K_pq=-conj(v_pq)` 生成 `dDmo_h=[K,n_h]`。调用方用现有矩阵操作形成
`dD_AO=Cbase*dDmo*Cbase†`，调用物理响应，再传入
`response_mo_h=Cbase†*dF_h[dD_AO]*Cbase`。UHF 的两个 chart 必须先一起
生成两套密度响应，Fock 响应包含自旋间耦合；ROHF 使用共同 chart 的两行占据。
不能传入阻尼、level shift、effective Fock，或漏掉其他自旋密度的贡献。

Hessian 接口自行补上移动轨道框架的 `[Fmo,K]`，并对有序旋转乘积的反向
梯度精确求导，包含非驻点处的坐标二阶项。它不是只用能隙的 SOSCF 近似。
复数输出仍按实切空间解释，内积是 `Re(u†v)`；算子通常不满足复线性。
可用 `NDArraySpace<complex<double>,double>` 连接现有 Davidson，维数必须
使用实际非冗余 pair 数，不能把预留的未用坐标加入最低根问题。

`HessianWorkspaceElements()` 是 `3*norb²+npair` 个 T；与输入 Fock、响应、
输出及 chart 元数据分开计费，AO 响应和 JK 工作区另外计入方法预算。
执行不分配，scratch 可重复使用；输出在数值检查完成后统一发布。
shape、共轭/重叠输出、别名、Hermiticity、非有限值和容量均检查。
只读负 stride/共轭视图可用；并发使用同一 chart 需要独立工作区及输出。
调用方负责物理响应的自伴性、AO/MO 身份和生命周期，接口不会扫描证明这些性质。

测试用独立全矩阵能量验证非正交 AO 下的 RHF/单自旋/共同 ROHF、耦合 UHF、
复 GHF 及固定电子子空间的密度和梯度差分，并核对实 Hessian 对称性及
Davidson 最低根。下述 AH、TRAH 与内部稳定性入口复用这些响应；完整外部通道和稳定点再优化仍待完成。
冻结负能轨道不等于完整自洽 no-pair/Kramers 响应。

## 物理 AO 响应的准备与组合

显式包含 `scf/response.hpp`，使用
`SCFResponseWorkspace<T>(result,method,allocator,limit)` 准备固定基点的响应。
它复制轨道、占据和物理 MO Fock，记录 AO frame 与 Hamiltonian identity；
准备时检查 `D=C n C†` 的一致性；阻尼后密度与轨道不一致的基点会拒绝，
调用方仍须保证 Fock 属于该密度及同一 Hamiltonian。
原 `SCFResult` 的数值存储随后可销毁，但显式 allocator 的资源必须比工作区
活得久；若 allocator 来自该结果的 molecule，仍须保留相应资源 owner。
共同轨道的 ROHF 合并为一个 chart，UHF 分别保留
两套 chart，坐标按 group 连续排列且没有预留空槽。
`Coordinates/OrbitalGroups/CoordinateOffset/Chart` 给出实际坐标契约。
`GradientInto(g)` 返回基点物理梯度；`ApplyInto(v,Hv,response)` 形成精确 Hv。

`response(frame,dD,dF)` 接收 `[channels,nao,nao]` 的所有只读 AO 密度响应，
必须覆盖写入同形状的物理 Fock 响应。工作区先生成**全部**自旋密度，再调用
一次 callback，因此 UHF 可以统一计算 `δFα=J[δDα+δDβ]-K[δDα]` 和 β 分量。
RHF 是 `J[δD]-.5*K[δD]`；ROHF 返回两套物理自旋 Fock，不能用其 effective
Fock 代替。GHF 必须保留 spin-off-diagonal K；DHF 用同一 RKB/Gaunt/Breit
约定的 `J-K`。现有 `GetJKInto` 与各方法的 `FockInto` 可复用；给 FockInto
传零的 one-body operator，不能加入 hcore 或从巨大相对论 hcore 中做相减。

callback 的 JK/molecule/资源必须存活，并与 `Frame()`、`Identity()` 对应；
裸函数的物理正确性不能由 C++ 类型自动证明。callback 必须同步完成；
并发调用时 JK scratch 也须独立。它不可保存短期 dD/dF view，
也不可重入当前工作区。callback 的所有分配及 JK scratch 独立计费。
正常 Apply 中，每个 channel 用现有 GEMM 做 AO/MO 变换；没有新动态分配。
私有结果全部完成后才写入调用方输出，缺失写入、非有限或非 Hermitian 响应
会拒绝。失败后可重新调用，原输出保留；callback 自行修改外部对象不在此保证内。

`Bytes()` 包括对象、占据/pair 快照与对齐后的数值 backing。数值容量为
`4*channels*n² + n² + max_chart_scratch + 2*Coordinates()` 个 T，另加
memory-plan 对齐；另保留 n 字节 active 列标记。准备时的占据临时缓冲先释放
再分配数值 backing。
limit 同时受 molecule 的 `max_memory` 限制；全方法峰值还要计入结果与 JK。
每个调用者使用独立工作区；普通 SCF 驱动不包含该头文件、不增加此缓冲。

当前分子差分测试包括 RHF 水、UHF/ROHF/GHF/DHF Li、DHF Gaunt/Breit H₂，
均用 STO-3G/libcint，分别运行 in-core 和 direct JK。DHF 的当前 chart 仍是
固定电子子空间，AH/TRAH 混合迭代通过常规对角化刷新电子分支；没有对
no-pair projector 本身求导。KR 约束响应及 `StableOPT` 已有独立入口，见下文。


`utils/newton.hpp` 的 `AugmentedHessianDirectionInto` 可直接消费该固定基点
的 `GradientInto` 与 `ApplyInto`。先建立原 Space 和借用它的
`AugmentedHessianSpace`，准备 Davidson backing、初始子空间和独立 trial/Hp/
step 缓冲。所得 step 通过 `Chart(group).RotateInto` 应用于同一基点轨道；
随后必须重建物理密度、真实 Fock 和总能量，才能决定接受。真实能量下降
与二次模型预测分别记录，不能仅由 AH eigen residual 决定 SCF 收敛。
该方向构件本身不负责完整 SCF，下面的工作区负责将它接入现有驱动。

## 原生 AH 迭代与基点更新

显式包含 `scf/newton.hpp` 后，普通方法入口自动准备 AH：

```cpp
#include "scf/newton.hpp"
#include "scf/rhf.hpp"

auto result = autoqc::RHF(mol).RunWithOptimizer(autoqc::SCFAH{});
// RHF/UHF/ROHF/GHF 可选第二参数 Hamiltonian，如 SFX2C1e{}。
// DHF<physical>(mol).RunWithOptimizer(SCFAH{}) 保留同一编译期相对论配置。
```

`SCFAH{options}` 显式选择 AH；默认 `Run()` 仍使用原收敛策略。共享驱动完成
重叠矩阵降秩和初始占据后，只准备一次固定 chart 与工作区，再进入同一条
迭代循环。资源来自 Mole；不需要预先运行 SCF 或构造伪造的物理结果。
物理响应复用本次准备的 JK，包括 GHF 全 spin blocks 和 DHF 的相互作用选项，
不含 hcore、ROHF effective Fock、阻尼或 level shift。任意保留的初猜密度
先经过常规轨道更新，得到 D=C n C† 后才允许轨道步；ROHF 的初猜约束不放宽。
DHF 仍按其既有初始化规则从猜测 Fock 重选电子分支。

专家也可由同一方法的合法物理 `SCFResult` 准备
`SCFAHWorkspace<T>(reference,method,allocator,options,limit)`。reference 确定
AO/Hamiltonian 身份、保留秩、占据、活动列和固定非冗余 chart；不必已收敛。
准备后交给现有共享驱动：

```cpp
// problem/state/build_fock/filling 使用既有 SCFWorkspace 合同。
// physical_response 与 SCFResponseWorkspace::ApplyInto 的 callback 相同。
auto report = driver.Run(problem, filling, state, build_fock,
                         initial_density, method, &ah_workspace,
                         physical_response);
```

原默认/SOSCF 的驱动调用方式兼容。物理问题、Fock 与响应必须属于准备时的
同一 Hamiltonian；裸 callable 与只携带 AOFrame 的 problem 无法自行证明这一点。
不同 AOFrame、rank、占据、分组或活动列会拒绝；不静默更换旋转空间。

每个 AH 步先无分配更新 C/D/F 基点，形成真实梯度，用已有 Davidson 求 AH
方向并核验 Hp。`SCFAHOptions::orbital_preconditioner` 是 `optional<bool>`：
空值自动选择，普通轨道空间启用，当前固定电子子空间的四分量 RKB 路径保留
单位预条件；显式 true/false 可覆盖。RKB 的近零模在已测扰动初猜中使该近似
增加 Hv 成本，因此自动策略没有强制启用。启用时使用物理 MO Fock 构造
`d_pq=2*sum_h(n_hp-n_hq)*(F_h,qq-F_h,pp)`；共同 ROHF 轨道对
求和两个 spin channel，独立 UHF chart 分别构造。实/虚旋转分量具有相同的
这一项对角曲率。它不含 dF/dD，并非完整 Hessian 对角或稳定性判据。
`SCFResponseWorkspace::OrbitalDiagonalInto(real_output)` 可独立查询，保留负值
和零值，预检/溢出失败不发布部分输出；未绑定的响应拒绝调用。
AH 首元素的模型对角为零。复用 `DiagonalPreconditioner` 对头部/轨道块分别
应用 `(d-lambda)^-1`，采用既有保号的近零分母截断（absolute=1e-12、relative=1e-8），
不改动真实 Hessian、AH 根残差或最终 SCF 容差；真实能量线搜索见下文。
`orbital_preconditioner=false` 保留单位预条件并不申请对角缓冲；
`newton_denominator_corrections` 累计实际正则化分母数。

两条确定性 seed 是 scalar 方向和物理梯度；这不保证覆盖
所有不变子空间，因此不是稳定性认证。`start_gradient` 使用驱动物理残差
范数控制启动，`direction.max_step` 限制坐标范数。内层 H 次数和试探 Fock
次数分别有上限，线搜索用真实能量检验 Armijo 下降。接受后直接复用已计算
的 Fock；下轮重新在接受点求梯度和响应，不跨基点复用旧 Hessian/历史。

AH 失败或线搜索耗尽后禁用当前 AH 阶段，清空 DIIS 历史并回到常规更新。
当实际能量变化落入 `16*epsilon*max(1,abs(E))` 的浮点尺度时，不能仅由
舍入后的 Armijo 判据接受：使用已构建的真实试探 Fock 重设响应基点，核验
轨道梯度范数至少减半；满足则接受并增加 `newton_roundoff_steps`，否则恢复
原状态并回到常规更新。此分支不再继续从已改变的基点尝试缩短步长。
重设/梯度核验不增加 JK 调用或动态分配，最终完整 SCF 残差仍必须通过。
该检查没有降低最终 SCF 能量/密度/残差容差。
线搜索耗尽精确恢复 D/F/C/effective；后端异常可能使状态无效，仍不承诺
异常后的事务回滚。最终能量、密度、交换子、电子数、正交性和 fresh Fock
验收始终由同一个 SCF 驱动负责，AH eigen residual 不替代这些条件。
密度阻尼和同时启用 BFGS/SOSCF 会拒绝，Fock 阻尼/level shift 仅作用于常规阶段。

`SCFReport` 的 `newton_steps/trials/rejected/fallbacks/hessian_calls` 分别记录
接受步、试探、拒绝、回退和真实 Hv 次数；`exact_fock_calls` 包括试探及最终
检查，Hv 单列，二者相加才是本路径的全部 JK 响应/构建次数。
`newton_gradient_norm` 是最近基点梯度，`newton_predicted_reduction` 和
`newton_actual_reduction` 是最近接受步的预测/真实下降。它们不是最终收敛量。
`Reset` 清空阶段状态，重复 Run 不保留旧步骤。

`Bytes()` 包含 workspace 对象、响应快照及 active 元数据、Davidson backing、
四份状态备份、两列 seed、一列 AH trial 和四个物理向量；启用预条件还包括
`(ncoordinate+1)*sizeof(double)` 的对角缓冲，每次物理基点更新后原位重建。
JK、SCF driver、
result 与外部 BLAS/LAPACK 分配另计；总资源由 Mole 原有 allocator/budget 约束。
全部容量在构造时固定。普通入口在初始化后分配一次 AH 工作区，数值迭代内
不新增受控分配；预先准备的专家 Run 仍无受控分配。并发需要独立状态、JK、
AH 与 SCF 工作区；调用 `TryStep` 的专家须先用 `Validate` 完成绑定检查。
专家 Run 的末尾可提供 `prepare(rank, iterate)`，它须同步且仅调用一次
`iterate(workspace_pointer)`，工作区必须活到迭代返回；此准备阶段允许显式分配。

响应和 AH 工作区另有 metadata-only 构造入口：显式 frame/identity/rank、
channels、`occupation(h,i)`、orbital policy 和 allocator。占据数必须有限、非负，
丢弃列占据为零；构造后响应未绑定，Gradient/Apply/Rotate 均拒绝读取，直至
成功 Rebase。不存在把未初始化缓冲当成物理快照的隐式回退。

`SCFResponseWorkspace::Rebase(reference)` 或带显式 frame/identity/rank 与
只读 C/D/F/occupation callbacks 的重载可独立使用。callbacks 必须稳定且不
改变数据。更新前检查形状、别名、有限性、Hermiticity、占据及 D=C n C†，
先暂存全部 MO Fock，最后发布新快照；无效重设保留旧基点。`Rank/Active`
查询准备时的约束；`RotateInto(step,coefficients[channels,n,n])` 从当前快照
旋转轨道，支持合法非连续输出，不修改快照。

实际回归覆盖 RHF 水、UHF/ROHF/GHF/DHF Li 和 Gaunt/Breit H₂，in-core/direct、
重复执行和真实 AH 步；DHF 使用扰动初猜，保留完整物理残差验收并在需要时
回到自洽电子分支更新。这是固定电子子空间的混合 AH，尚非完整 no-pair/KR
Newton；也不是 TRAH、stability、XQC 自动策略或困难体系性能验收。

## 原生 internal stability 的最低模式

`scf/newton.hpp` 提供 `SCFStabilityWorkspace<T>`，复用上述固定基点响应与
现有 Davidson。它以 `NDArraySpace<T,double>` 的**实几何**搜索一条最低
Hessian 模式；复数轨道的实、虚坐标均参与，不能改用复系数 Hermitian
求解器去假定物理响应为复线性。没有显式建立完整轨道 Hessian。

```cpp
// physical 已绑定物理基点；initial/mode 及 callback 的 JK scratch 由调用方持有。
autoqc::SCFStabilityOptions options;
options.eigen.tolerance = {1e-10, 1e-9};
autoqc::SCFStabilityWorkspace<double> stability(
    physical.Coordinates(), allocator, options, remaining_bytes);
auto report = stability.AnalyzeInto(physical, response, initial, mode);
if (report.status == autoqc::SCFStabilityStatus::kUnstable) {
  autoqc::msg::println("negative curvature = {}", report.root.value);
}
```

`initial` 是 `[Coordinates(),nseed]` 的只读 NDArray；允许 stride/共轭视图，
种子数须在 `1..min(real_dimension,max_subspace)` 内。空切空间使用零列。
`mode` 是相同坐标布局的可写一维 NDArray，可非连续，但不能共轭或与
initial/workspace 重叠。可选末参数为已有求解器的函数式 preconditioner；
默认 identity。`options.eigen.nroots` 指定所求最低根数（必须为正），按实际
实切空间维度截断，空切空间内部调整为 0；`restart_keep`/`max_subspace`
仍须容纳有效根数。`report.root` 保留最低根；`workspace.Roots()` 提供全部
根的只读诊断，其借用寿命截至下一次分析或工作区销毁。
初始子空间由调用方选择，应包含希望搜索的自旋/空间对称扇区；零梯度
不能作为唯一种子。小测试可显式给完整实坐标基，大体系不应为此创建
无界 n² 初始表。

准备时保存 options 并检查总容量；`Bytes()` 包括对象、一个梯度向量、
每根的候选向量/本征值/诊断，以及现有 `EigenWorkspace` 的对齐 backing。response
快照、输入/输出、JK scratch 和 callback/第三方内存另计，不能重复计费。
低层调用者传入 molecule 总预算扣除同时存活资源后的剩余容量；本对象
没有 molecule owner，不会把自身 limit 当作全进程内存上限。Execute 不申请
新受控内存。工作区不可复制或重入，每个并发调用需独立 response/JK scratch。

先计算物理轨道梯度范数；超过 `gradient_tolerance`（默认 1e-6）返回
`kNotStationary`，不调用 Hessian、不修改 mode。这个范数使用实际轨道坐标，
不等同于共享 SCF 驱动的 AO commutator 范数。随后在固定基点搜索最低根，
复用真实 H·v 的最终残差检查。`root`、`eigen` 保留残差、预算、回退/失败
原因和实际算子调用计数；仅已收敛且真实残差已核查的候选发布到 mode。

以归一化候选的 `value` 和真实 `residual` 进行保守判定（τ 为默认 1e-6
的 `curvature_tolerance`）：

- `value + residual < -τ`：`kUnstable`，找到了负曲率方向。
- `value - residual >= -τ`：`kNoInstabilityFound`，本次搜索未发现低于阈值的方向。
- 阈值落在两界之间或求解失败：`kInconclusive`，不下稳定性结论。

`mode_valid` 表示本次发布了已验证的归一化模式；阈值附近的 inconclusive
也可能有有效模式。未驻定、算子失败、预算耗尽或未收敛均保留调用方原 mode。
预检异常同样不修改 mode。空切空间没有根，`mode_valid=true` 仅代表空输出有效。

**小残差不能证明找到了全空间最小根。** 不相交的不变子空间可被种子漏掉，
因此 API 不返回一个没有搜索范围限定的 `stable=true`。`kNoInstabilityFound`
也不排除阈值以内的微小负曲率。RHF/UHF/ROHF 的现有实 chart 只覆盖其内部
实旋转；GHF 支持复切空间，DHF 仍限制在固定电子子空间。这不包含额外的
RHF→UHF、UHF→GHF 或实→复通道；这些通道通过下文的显式目标/通道接口选择。
KR 约束响应同样使用独立 chart，不对动态 no-pair projector 求导。
无目标的 `StableOPT()` 在已有内部空间中重收敛，跨方法稳定化须指定目标。
普通 `.Run()` 不隐式执行稳定性检查。

测试包括解析实/复曲率（共轭耦合的实线性响应）、零/负根、漏搜扇区、
驻定性与失败输出，及现有 RHF/UHF/ROHF/GHF/DHF/Gaunt/Breit 的 in-core/direct
物理残差。H₂/STO-3G 的 UHF 对称驻点在 0.74 Å 为正曲率，在 2.5 Å 找到
破缺自旋对称性的负模；独立完整能量差分与使用项目 basis 的 PySCF 2.14
作交叉验证。完整物理实坐标曲率为该例 PySCF `newton_ah` hop 的两倍。
算法分层参考 [PySCF stability](https://pyscf.org/_modules/pyscf/scf/stability.html)
和 [ORCA 6.1 stability 手册](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/stabilityanalysis.html)，
独立实现，没有复制其代码。下文分别说明稳定点再优化与支持的外部通道；
这里的内部曲率测试不能替代那些通道的验证。


### 普通用户的稳定性入口

H/W 绑定使用 `problem.Stability(options={})`、`problem.StableOPT(options={})`，
需包含 `scf/newton.hpp`，例如 `examples/02_scf_rhf_uhf_rohf_ghf.cpp`。两者转发相同的
完整 Hamiltonian 给原有 backend，使用其最近一次结果，不自动先 Run。
原 backend 与 H 都须存活；H 参数变化使旧结果失效。分析结果持有原结果的
共享所有权；StableOPT 保留最后已接受状态并恢复原初猜，不修改旧结果快照。
内部、RHF spin-breaking 诊断及其轨道图沿用下述契约。显式跨方法绑定入口为
`problem.Stability(target)`、`problem.StableOPT(target)`，支持 RHF→UHF、
UHF→GHF、RHF→ComplexRHF、ROHF→UHF 和 KR→X2CHF/DHF；target 也是
`Method<H,W>::Bind(h,backend)` 产生的绑定对象。两边的算符 identity 必须
一致，实际 Mole/frame/占据限制仍检查；不同物理 H 不做自动转换。
默认重载选择相应外部通道，显式 options 不被覆盖；不得把内部或一个外部
通道的结果当作所有变分方向的稳定认证。

`SCFReferenceModels` 仅在同步释放期间借用两侧模型，先检查中性 identity，
源分析和目标重新 SCF 分别使用其对应的完整模型；不伪造 identity 或重解释
存储。转换仍由原 EmbedReference 函数完成，实际转换结果有独立数值所有权。
KR→DHF 保留新组合的带权 4C 模型；旧原生 Dirac 入口保持原类型策略行为。
StableOPT 仅发布已接受的目标解，保留源最近结果和旧快照；拒绝或异常后恢复
初猜并保留最后已接受状态，不承诺回滚此前已接受的整个优化过程。
同一 backend 的绑定共享状态，不可并发操作。

`SCFClassicalEnergy(molecule,model)` 是宏迭代和下降步共享的模型常数查询：
组合 H 中的显式 `ScalarEnergy` 原样保留；缺少 `ClampedNucleiEnergy` 时不添加
核排斥。原生未装饰模型仍默认核排斥。密度相关能量从实际 hcore 和物理响应
计算；MMF/Visscher 等 energy-only 修正保持原有 `VariationalEnergy()` 边界。
常数平移不应改变下降步、曲率或轨道收敛，不能在试探函数中偷偷换回默认模型。

```cpp
#include "scf/newton.hpp"
#include "scf/uhf.hpp"
#include "utils/msg.hpp"

int main() {
  const auto mol = autoqc::Mole::Create()
      .Atom("H", 0, 0, 0).Atom("H", 0, 0, 2.5).Basis("sto-3g").Build();
  autoqc::UHF method(mol);
  method.WithBackend(autoqc::GtoBackend::kLibcint);
  const auto result = method.Run();
  const auto stability = autoqc::AnalyzeStability(method, result);
  autoqc::msg::println("lowest searched curvature = {}", stability.root.value);
}
```

`AnalyzeStability(method,result,options)` 返回独立的 `SCFStabilityReport` 值，
自动准备并释放物理响应、JK、种子和 Davidson scratch，普通调用无需 allocator。
报告在 method/result/molecule 销毁后仍可读取，但不持有模式向量；`mode_valid`
在这里仅表示搜索得到了有效候选。要消费向量或重复执行预先准备的分析，使用
上面的 `AnalyzeInto`。一次普通分析不重新运行 SCF，也不修改其结果。

支持 RHF/UHF/ROHF/GHF 及当前固定电子子空间 DHF；沿用 method 的 backend、
`WithJK` 设置及 DHF 的 Coulomb/Gaunt/Breit 选项。必须是已收敛、同 frame、
channels 和 Hamiltonian identity 的参考。SFX2C 等显式 one-body 装饰器还需
传给分析入口，例如 `AnalyzeStability(method,result,options,SFX2C1e{})`；
漏传或更换装饰器会拒绝，不能把同形状矩阵当作同一 Hamiltonian。

默认种子数为 `min(real_dimension,eigen.block_size,eigen.max_subspace)`。
整个实坐标空间能装入此小块时使用规范基；否则使用固定的 dense 正弦/余弦
种子，复数坐标同时包含实虚分量。既不靠零梯度启动，也不默认建立 n² 映射。
这仍是有界子空间搜索，`kNoInstabilityFound` 的范围限制与专家接口相同。

方法还提供同步 `WithResponse(reference,consume,byte_limit[,one_body])`：
`consume(response,remaining_bytes)` 可将准备好的物理响应组合进自己的算法，
返回值须独立于回调借用的 JK/workspace。不能保存 response、其短期输入/输出
或启动未完成的异步任务。response 接受同 frame 的 `[channels,n,n]` 密度，
输出要求连续行主布局；输入可 stride/共轭，禁止输入输出 alias。普通分析与
SCF 使用同一 `GetJKInto` 和方法的 `FockInto`，不把 hcore 或 ROHF effective
Fock 加入密度响应。

准备预算取 method/result 的 molecule `max_memory` 与显式 byte_limit 的较小值，
先扣参考 `SCFResult::Bytes()`（对象和数值 payload），再扣保留的 JK plan、
workspace、输出和已知 external payload；剩余值用于 physical/eigen/seed/mode。
Mole 元数据及共享 basis owner 仍由既有 molecule allocator 计费，不能重复当作
多个独立 backing。这个已知数值资源预检不表示整个进程 RSS 已被限制：运行时
控制对象、BLAS/OpenMP 缓存及未受控第三方内存另计。热响应复用准备好的 JK；
普通入口每次调用都会重新准备，迭代消费者应使用专家接口。


## 原生 TRAH 普通入口

```cpp
#include "scf/newton.hpp"
#include "scf/uhf.hpp"

auto result = autoqc::UHF(mol).RunWithOptimizer(autoqc::SCFTRAH{});
autoqc::msg::println("E = {:.12f}, Hv = {}", result.Report().energy,
                     result.Report().newton_hessian_calls);
```

`SCFTRAH{options}` 使用 `TrustRegionDirectionInto` 的有界子空间与谱信赖域，
然后用真实 Fock/能量决定接受；默认 Run 不变。RHF/UHF/ROHF/GHF 及当前
固定电子子空间 DHF 可用，支持相同入口的 SFX2C1e、Gaunt/Breit 和初始密度。
DHF 仍可能后备到常规电子分支更新；这不是完整动态 no-pair/Kramers 优化。
专家使用 `SCFTRAHWorkspace<T>`，与 `SCFAHWorkspace<T>` 共享准备、绑定和资源实现；
两者是 `SCFNewtonWorkspace<T,Options>` 的别名，AH 原构造/调用方式保留。

默认初始半径0.4、上下界1e-8/1，开始阈值为最大有限 double（立即允许）。
每次在真实基点构造梯度/H 响应；seed 为最小模型对角方向和确定性实/复混合
方向，另外加入梯度独立部分。默认轨道预条件与 AH 相同，RKB 自动选择单位
预条件。seed 不构成全空间负曲率覆盖证明，SCF 收敛不等于稳定性认证。
内层绝对容差取 `max(direction.tolerance.absolute,micro_gradient_factor*||g||)`，
factor 默认0.1，可设0保持用户固定容差；最终 SCF 仍使用原 fresh-Fock 验收。

令 rho=(E_old-E_trial)/predicted_reduction。可分辨的真实下降：rho<=0.25 接受
并将半径乘0.7，rho>0.75 接受并乘1.2（不超过上界），中间区间保持。
能量上升或非有限结果拒绝，恢复 C/D/F/effective 后缩小半径重试。
当变化处于 `16*epsilon*max(1,abs(E))` 内，只在真实轨道梯度至少减半时接受；
此时 ratio 不可用于判别，报告 NaN，半径保持。未通过时恢复原响应基点并后备。
这些是参考 [TRAH-SCF §II.4](https://arxiv.org/html/2012.08306v1) 和
[ORCA TRAH](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html#trust-region-augmented-hessian-trah-scf)
的独立实现；未复制源码，也不宣称与 ORCA 的内部算法逐项相同。

默认128个接受步、每步最多12次试探、本次 Run 最多256次试探 Fock、4096次 H。
次数/半径耗尽或方向失败后禁用当前阶段，既有 driver 清空混合历史并回到常规
更新。Reset 重设半径与阶段状态，Run 的累计计数不清零。Fock callback 必须仅
按契约构造物理势/effective，不改电子占据或轨道能量；试探中的异常恢复四份
物理缓冲和响应基点后重新抛出，不吞掉错误。

`newton_*` 记录共同的步/试探/拒绝/后备/H/模型与实际下降；`trah_iterations`
和 `trah_restarts` 记录内层，`trah_radius` 是最近试探使用的半径，`trah_ratio`
是该试探比值。checkpoint 仍只保存已有科学状态与核心诊断，不保存优化器历史。

准备容量包括响应、四份物理备份、最多两列 seed、三个轨道向量、可选模型对角
与 TrustRegionWorkspace 全部 backing/metadata。没有分配无用的 AH trial。
Mole/显式 allocator 和预算语义不变，执行不新增受控分配。线程复用当前 driver
与方向求解的能力快照/局部 BLAS scope。当前每次半径重试重建方向子空间，
不跨试探缓存 H-images。AutoTRAH/XQC 风格后备和稳定点优化已有独立入口；
困难体系的性能/成功率验收仍未完成，不以这些小体系测试替代。

## 常规迭代到二阶的自动后备

```cpp
#include "scf/newton.hpp"
#include "scf/uhf.hpp"

auto result = autoqc::UHF(mol).RunWithOptimizer(autoqc::SCFTRAH::Automatic());
// AH 的 XQC 风格后备使用 SCFAH::Automatic()，同一套 SCF driver。
autoqc::msg::println("switch cycle = {}, Hv = {}",
                     result.Report().newton_activation_cycle,
                     result.Report().newton_hessian_calls);
```

这是显式选择的策略，普通 `Run()` 不改变。`SCFAutoOptions` 默认在至少20轮
常规更新后，用最近10个真实 driver 梯度范数拟合
`log10(||FDS-SDF||) = intercept + slope*cycle`（包含既有 ROHF error 合并）。
当 `slope >= -minimum_log_decrease`（默认0.05）时启动所选二阶方法；
`maximum_cycles` 默认32，达到时不再等待斜率。driver 的 cycle 从0开始，
表示已经完成的更新轮数；总轮数仍由 `SCFOptions::max_cycles` 限制，需要给
二阶后备留足轮数。准则参考 ORCA 的对数梯度趋势思想，但这里明确采用
普通最小二乘的有符号斜率，参数含义不冒充 ORCA `AutoTRAHTol` 的内部定义。

`SCFTRAH::Automatic(policy)` / `SCFAH::Automatic(policy)` 返回普通优化器值，
其 `options.automatic` 可显式配置；启用时取代 `start_gradient` 启动条件。
不启用时原 AH/TRAH 行为保留。仍可组合现有 EDIIS/ADIIS 到 CDIIS 的梯度切换。
`SCFAuto` 额外组合原生 SOSCF 与自动 TRAH：CDIIS 阶段达到
`soscf.start_gradient` 后尝试 SOSCF；趋势/轮数触发 TRAH 时，永久停止本次
运行中的 SOSCF 尝试。TRAH 拒绝或耗尽预算时回到常规混合，不回到旧 BFGS
历史。KDIIS 尚未加入这套自动衔接；新增统一状态机按用户要求暂缓。
DHF/KR4C 仍使用固定电子 chart 与常规分支刷新，不对 no-pair projector 求导。

```cpp
autoqc::SCFOptions controls;
controls.diis = autoqc::DIISKind::kADIIS;
controls.diis_switch_gradient = .1;
controls.max_cycles = 128;
autoqc::SCFAuto strategy;  // SOSCF 默认阈值 .01；TRAH 使用上述趋势/轮数规则。
auto result = autoqc::UHF(mol).WithOptions(controls).RunWithOptimizer(strategy);
```

能量 DIIS 到 CDIIS 的切换在轨道策略判定之前完成，记录于 `diis_kind`、
`diis_switches`、`diis_switch_cycle`（零起始 cycle，需结合 switch 次数判断）。
`soscf_activation_cycle` 记录首次 SOSCF 启动，`newton_activation_cycle` 和
`newton_activation` 记录 TRAH 接管周期及原因。SOSCF 只在 CDIIS 阶段启动；
若能量混合迟迟不进入 CDIIS，TRAH 仍能按监控
规则直接接管。能量混合种类和阈值仍由 `SCFOptions` 显式指定，不改变默认
`Run()`。`SCFAuto::soscf` 和 `trah` 分别配置既有求解器，不应再同时指定
`WithSOSCF()`；density damping 仍不兼容。两个工作区在准备期同时分配并按
总容量计费，执行无新增受控分配；因此该组合比单用 SOSCF 或 TRAH 占用更多
内存，预算不足明确拒绝。普通用户不需要传 allocator。

监控只读取现有真实 Fock 的误差，不调用 H 或额外建 Fock；未启动阶段
重设监控时保留原 DIIS 历史，避免改变常规收敛轨迹。触发后从当前
轨道/密度继续，由原二阶接受准则及 fresh-Fock 检查决定收敛。失败继续已有
常规后备，不无限重试一个失败的二阶阶段。`Reset()` 清空该阶段的趋势历史；
重复 cycle 不重复采样，cycle 倒退要求先 Reset，否则拒绝。

报告 `newton_activations`、最近 `newton_activation_cycle`、
`newton_activation`（None/SlowProgress/CycleLimit）以及最近可用
`newton_log_gradient_slope`；尚未拟合过时斜率为 NaN，阶段 Reset 不清除累计报告。这些诊断不作为 checkpoint
优化器状态持久化。种子与最终稳定性限制同前，自动后备不等于 stable=opt。

全部响应和求解工作区仍在准备期预分配，另计 `window` 个 cycle/log-gradient
记录及对象 metadata；没有以自动模式隐藏首次热执行分配。即使未触发也需要
该准备容量，低预算在进入迭代前拒绝。普通默认路径没有新增历史缓冲。


## DHF 的显式 Coulomb 预收敛

```cpp
#include "scf/dhf.hpp"
#include "utils/msg.hpp"
auto result = autoqc::DHF(mol).WithCoulombStaging().Run();
autoqc::msg::println("E = {:.12f}, full Fock = {}, preliminary Fock = {}",
    result.Report().energy, result.Report().exact_fock_calls,
    result.Report().dirac_preliminary_fock_calls);
```

`WithCoulombStaging(max_cycles=32)` 为每个预收敛阶段设轮数上限，0关闭；默认
不启用。显式初始密度/checkpoint 跳过预收敛，直接重建完整物理 Fock。
以下阶段描述针对默认 `with_ssss=true`，省略模型见下一节。
开启时先 LLLL（E阈值1e-2），再 LLLL+SSLL+LLSS（E阈值1e-3），两者梯度和
密度阈值均0.1，沿用其它常规 Fock/DIIS 控制，但不启用轨道优化器。
Gaunt 从第二阶段加入，Breit 只在最后完整 SSSS 阶段加入。
最终阶段使用原 SCFOptions 和所选 SOSCF/AH/TRAH/自动策略，保留完整真实
Fock/电子数/正交性/梯度验收。预收敛达到轮数上限仍可进入下一阶段；
后端异常或电子分支塌缩会传播，不用未收敛的预阶段替代最终验收。

阶段间只传递当前密度，清空混合历史并按新 Fock 重新选择电子轨道；
复用同一个完整 RkbJKPlan/Workspace，不复制 ERI 或重新准备积分。各阶段的
SCFWorkspace 显式准备并依次释放，阶段之间可以申请资源，迭代内 J/K 不新增
受控分配。准备峰值仍按完整积分容量计费，不能声称预阶段节省了 in-core ERI
容量；所有控制对象和第三方缓存仍按原预算边界解释。

`dirac_preliminary_stages/fock_calls/iterations` 分别记录预阶段数、Fock数和
更新轮数；`dirac_preliminary_converged` 表示所有已执行预阶段通过粗阈值。
`exact_fock_calls` 只计最终完整 Hamiltonian 的 Fock，预阶段省略了相互作用项，
因此单列；总构造数为二者之和。`iterations` 和 Newton 激活轮数也属于最终阶段。最终 `converged` 不要求每个预阶段都曾收敛。
科学身份及checkpoint schema不变，因为最终 Hamiltonian 没变。

独立 J/K 可在 `GetJKInto` 的最后一个参数显式传
`DiracCoulombLevel::kLLLL/kSSLL/kSSSS`（默认执行所选模型的全部项）。这是DHF的启动阶段
约定：SSLL中的Gaunt/Breit行为如上；不等同于最终 `with_ssss=False` 模型。
任意实/复响应密度、stride/共轭、J/K选择、accumulate、预算和alias契约保持。

参考 [PySCF DHF kernel/get_jk](https://github.com/pyscf/pyscf/blob/master/pyscf/scf/dhf.py)
的阶段结构独立实现；不是逐行移植。AutoQC仍使用自己的新鲜Fock、密度和
正交性验收，预阶段不能声称与PySCF迭代轨迹逐步相同。完整DHF性质、梯度、RDHF/no-pair等仍是未完成项。

## 显式省略 SSSS

```cpp
auto result = autoqc::DHF<autoqc::DiracOptions{.with_ssss = false}>(mol)
    .WithCoulombStaging().Run();
```

`with_ssss` 默认为 `true`。设为 `false` 只省略 Coulomb `(SS|SS)`，保留
`(LL|LL)`、两个混合块以及选定的全部 Gaunt/Breit 项。此选项改变 Hamiltonian
身份，不改变 AO frame；checkpoint 不得跨该选项重启。SSSS 积分计划和对应
binding 在准备期就不创建，in-core/direct、独立 J/K、响应、SOSCF、AH/TRAH
使用同一个所选模型；热执行不另分配内存。省略模型启用 staging 时仅做 LLLL
预收敛，然后按最终精度求解 SSLL（含所选磁项）。

这是无附加能量修正的省略模型，对应 PySCF `with_ssss=False, ssss_approx=None`。
不自动添加 Visscher 修正；PySCF 的该修正使用小分量 Mulliken 电荷，只进入
能量而不进入 Fock，不能无声用于当前变分梯度/Hessian 和真实能量接受准则。
完整模型的默认科学身份、数值与 checkpoint 兼容性保持不变。

## 显式 Visscher 能量后处理

```cpp
autoqc::DHF<autoqc::DiracOptions{.with_ssss = false}> method(mol);
const auto result = method.Run();
const double correction = method.VisscherCorrection(result);
autoqc::msg::println("E = {:.12f}, Visscher = {:.12e}, corrected = {:.12f}",
    result.Report().energy, correction, result.Report().energy + correction);
```

采用 [PySCF 的分子 Mulliken 版本](https://pyscf.org/_modules/pyscf/scf/dhf.html)：
`q_A = Re sum_{p in A,q} D_SS[p,q] S_SS[q,p]`，
`E_corr = sum_{A>B} q_A q_B / R_AB`（Bohr、Hartree）。不同于原论文的孤立原子
模型电荷；矩阵已在 RKB 坐标中，不再乘小分量缩放因子。ghost 上的基函数人口
照常参与；单中心修正为零。非零人口乘积的中心间距小于 `1e-5` Bohr 拒绝。

高层入口要求同一 Hamiltonian/geometry/frame 的单通道 SSSS 省略结果，拒绝
完整 SSSS 模型上的双计数；允许检查未收敛快照，但不赋予其收敛含义。临时人口
数组通过结果 Mole 的 allocator 分配，每中心一个 double，受方法和结果内存上限
约束，调用结束释放。低层 `DiracVisscherCorrection(mol, density, overlap, charges)`
使用调用方 scratch，无分配；支持复数 Hermitian 及非连续/共轭视图，检查 shape、
frame、有限值、Hermiticity 和 scratch alias。裸 overlap 的 frame/尺度由调用者保证；
scratch 失败后内容未定义，输入不被修改。

此函数只返回修正量，不修改结果；默认 SCF 的 `Report().energy` 是变分能量。
若使用下一节的逐迭代模式，修正已经包含在报告能量中，不能重复相加。
修正后的轨道或核梯度尚未提供。

## 逐迭代 Visscher 能量模式

```cpp
auto result = autoqc::DHF<autoqc::DiracOptions{.with_ssss = false}>(mol)
    .WithVisscherCorrection().Run();
autoqc::msg::println("total = {}, variational = {}, correction = {}",
    result.Report().energy, result.Report().VariationalEnergy(),
    result.Report().energy_correction);
```

此选项默认关闭，只允许 SSSS 省略模型。每轮（包括启动阶段）计算分子小分量
Mulliken 修正，`energy`、`energy_change`、EDIIS/ADIIS 历史和能量停止条件使用
修正后的值。Fock、轨道梯度/Hessian、内部稳定性仍属于原变分 Hamiltonian；
SOSCF/AH/TRAH 的试探步接受和预测/实际下降量使用未修正变分能量，外层再验收
修正能量变化。经验修正没有被伪称为 Fock 的势能导数。普通 SCF 的各项严格
梯度/密度/电子数验收照常，因此不承诺逐步复现 PySCF 的迭代轨迹。

`energy_corrected` 区分修正模式，包括单原子修正恰为零的情况；变分能量独立
保存，`VariationalEnergy()` 不通过两个近似能量相减恢复它。原始后处理入口仍
返回独立修正量。人口 scratch 在准备期按每中心一个 double 分配一次；热循环
复用。低层 Fock builder 可提供 `EnergyCorrection(state)->optional<double>`，
`nullopt` 表示没有修正；该回调须遵循迭代无分配契约。

能量模型进入科学身份。RKB 修正模型使用 checkpoint schema3，`scf_report` 保存
总能量，`scf_energy_correction` 保存 `[correction, variational_energy]`。重启读取
和校验模型，重新构造 Fock 和修正；模型不一致拒绝。未修正 NR/RKB 的 schema1/2
保持不变。专家直接构造 `SCFRestart` 时需传最后的 `energy_corrected=true`；
普通 `LoadSCFCheckpoint(method,...)` 自动取得该选项。native 2C MMF 等非 RKB
修正使用 schema4，仍有14个 dataset，并显式保存实际 frame 与两项修正数据；
旧 schema1/2/3 的格式与读取规则不变。无目标的轨道发现支持四种 schema，
schema4 不被误判为 RKB。文件不是任意 C++ provider 的序列化；MMF 等冻结
Hamiltonian 仍须由调用方提供匹配模型，restart 重新计算物理 Fock 和修正。

H/W 绑定提供 `WithInitialGuess(kind_or_orbitals)`、`WithInitialDensity(...)`、
`WithRestart(snapshot)`；它们配置原 backend 并返回只含借用引用的绑定副本。
内建 kind 仍使用原有原子/MINAO/Hückel/SAP 算法；投影允许不同基组及 H，
精确 restart 则匹配完整 Identity/frame，不能用数值尺寸相同来放宽。
`Frame()`、`Identity()`、`Channels()`、`Molecule()`、`HasEnergyCorrection()`
在首次 Run 前即可查询模型元数据，不隐式 Run/I/O；KR 不依赖上一次计算的 frame。
`Molecule()` 返回借用引用，其 backend 必须存活。

显式包含 `scf/checkpoint.hpp` 后，可用 `SaveSCFCheckpoint(result,directory)`、
`LoadSCFCheckpoint(problem,path)` 和 `LoadSCFOrbitals(problem,path)`，再将返回
对象交给绑定的 restart/初猜入口。SCFRestart 是拥有密度（可选轨道）的快照，
不会把文件中的 Fock 作为已经收敛的新结果。源快照或文件销毁后，已配置的初始
密度仍由 backend 拥有。更多单文件示例见 `examples/README.md`。

## S 度量目标子空间投影

`orbitals/projection.hpp` 的 `MetricProjectorWorkspace<T>(frame, ntarget, allocator, limit)`
提供专家接口 `Compute(frame, S, A, P, metric_cutoff, target_cutoff)`。目标列 A 与 S
必须属于同一 AO frame；裸视图的这一科学对应由调用者保证。准备阶段计费全部数值工作区，
Compute 不申请新内存，返回保留的 metric/target rank。

先用 canonical whitening 得到 X，再对 `X† S A` 做 SVD，保留奇异值大于
`target_cutoff * sigma_max` 的列，令 `B=X U_ret`，输出 `P=B B† S`。
因此 `P²=P`、`P†S=SP`，P 本身通常不是 Hermitian。S 删秩时，目标中的
度量零空间分量被显式舍弃；重复目标不重复计权。空目标返回零投影。
支持实数/复数和本地 affine 输入/输出，拒绝输出 alias、不同 frame、非有限输入、
负定度量和预算不足；失败不发布部分 P。普通接口拒绝 RKB；显式 no-pair 路径见下文。
完整 P 接口保持不变。`MetricProjectorWorkspace<T>::ForFactors(frame, ntarget,
allocator, limit)` 省去完整 P 暂存，`ComputeFactors(frame,S,A,B,dual,...)` 输出
`B` 与 `dual=S B`，两者容量均为 `[n,min(n,ntarget)]`，保留 rank 后的列清零。

拥有型 `MetricProjector<T>(mol,frame,S,A)` 保留分子资源 owner；也可显式传入
`(frame,S,A,allocator,limit,metric_cutoff,target_cutoff)`。后者的 allocator，以及低层
借用型 Mole，须由调用方保证寿命。输入 S/A 只在构造时使用，之后可释放。
`Basis()` / `Dual()` 返回带正确 row stride 的只读保留秩视图；临时对象不能借出视图。
持久 backing 为两份 `n*min(n,ntarget)` 容量（含对齐），不保存完整 P 或 S。
`Bytes()` 包含对象和该 backing；构造预算还计入同时存活的 factor workspace，
分子 allocator 继续约束其他已存活对象及进程上限。

`ApplyWorkspace(nmo)` / `WeightsWorkspace(nmo)` 返回 **T 元素数**，包含输入打包、
低秩乘积与输出暂存；乘 `sizeof(T)` 才是字节。调用方准备 output 和 scratch 后：

```cpp
#include "orbitals/projection.hpp"

// S、A 与 C 的科学对应关系由调用者保证；frame 标识 AO 顺序和几何/基组。
autoqc::MetricProjector<double> projector(mol, frame, S, A);
projector.ApplyInto(frame, C, projected, apply_scratch);  // P C
projector.WeightsInto(frame, C_occ, W_occ, occ_scratch);
projector.WeightsInto(frame, C_vir, W_vir, vir_scratch);
```

权矩阵为 `W=(dual† C)†(dual† C)=C† S P C`。只有 `C† S C=I` 时，其谱才在
`[0,1]`；接口不静默归一化、裁剪或投影任意 C。占据和虚轨道分别调用，再用已有
Hermitian eigensolver 分析各自权重。准备后的 Into 不申请 AutoQC 内存，支持复数、
共轭/负 stride 输入和非连续输出；只读 projector 可并发共享，但各次 output/scratch
必须独立。可预检错误和数值失败不发布部分输出，禁止输出与输入、因子或工作区 alias。
MKL 等第三方内部内存不属于该工作区。完整 AVAS、Kramers 配对选择与
4C no-pair 电子支均不从普通 AO frame 推断。

### 显式 4C no-pair 目标投影

`ElectronicOrbitals(dhf_result).NoPairSpace()` 将已有 DHF 电子支适配成
`NoPairSpaceView<std::complex<double>>`：包含 RKB frame、Hamiltonian/实际电子支
身份和借用的电子列 E。来源结果须活到准备完成；拥有型 projector 不保留 E/S/A。

```cpp
#include "orbitals/projection.hpp"
#include "scf/dhf.hpp"

const auto result = autoqc::DHF(mol).Run();
const auto electronic = autoqc::ElectronicOrbitals(result);
// A4 是同一物理 RKB 坐标中的目标列，包含明确的小分量缩放。
const auto projector = autoqc::NoPairMetricProjector(
    mol, electronic.NoPairSpace(), result.Overlap(), A4);
projector.WeightsInto(result.Frame(), electronic.coefficients, W, scratch);
```

`NoPairMetricProjector` 是 `MetricProjector<std::complex<double>,true>` 的类型别名；
身份字段只存在于该实例，普通 `MetricProjector<T>` 不增加对象元数据容量。
此显式接口先将目标限制到指定电子支：对 `Z=E† S A` 做 SVD，保留
`B=E U_ret`、`dual=S B`，所以 `P=B B†S` 的值域完全在 span(E) 中。
这不是只选大分量 AO，也不将任意正交列自动认证为正能电子态。
低层调用者负责所选分支的谱/物理含义；接口检查 complex-double RKB frame、
`0<ncol(E)<=nAO/2`、有限值与 `max|E†SE-I|<=1e-9`，沿用 S 的 Hermitian/半正定检查。
`NoPairIdentity()` 返回所绑定的 Hamiltonian 和电子支身份；普通 projector 返回空值。
身份供消费者核对，不建立自动缓存或检测任意裸视图的数值变更。

no-pair 路径的 target cutoff 相对
`max(sigma_max(E†SA),sqrt(real Tr(A†SA)))`，避免纯负能目标的投影舍入被重新
归一化成伪目标。阈值为零时由调用者承担保留极小舍入奇异值的后果。
`Report().metric_rank` 在此路径表示显式电子支列数，`target_rank` 不超过该值；
普通路径仍报告 whitening 的度量秩。与电子支 S-正交的负能列权重为零至舍入误差；
任意输入 C 仍不会被接口修改，谱在 `[0,1]` 的条件仍是 `C†SC=I`。

专家用 `MetricProjectorWorkspace<C>::ForNoPairFactors(frame,ntarget,allocator,limit)`
准备同容量工作区，再调用 `ComputeFactors(space,S,A,B,dual,...)`。
它支持共轭/负 stride 的 E/A、strided 输出，预检与私有数值计算成功前不发布结果。
数值容量复用现有 whitening/SVD 缓冲，不存储完整电子投影矩阵；执行不新增分配。
拥有型结果保留 Mole 资源 owner；显式 allocator 版本仍要求调用者保证资源寿命。
这补齐显式 RKB 目标的固定电子支投影，不自动生成原子参考的 1C→4C lift，
不实现动态 no-pair 优化、Kramers 配对闭合或完整 AVAS/CASSCF。

### 原子参考价空间

SDK 的 `orbitals/atomic.hpp` 提供 `AtomicValenceSelector<T=double>`。它共享 MINAO
初猜使用的、经目录身份校验的 ANO-RCC version 0 最小参考，不额外运行原子 HF。
`CenterId` 带分子科学 snapshot 身份；用 `selector.Center(i)` 或
`MakeCenterId(mol.View(),i)` 取得。几何、电荷、基组变更后旧 ID 拒绝，不能只按尺寸重用。

complex-double native spinor 可显式用 `SelectKramers(targets)` 补全同一 κ、相反
`m_j` 的参考分量，随后按原参考 AO 次序去重；普通 `Select` 保留逐分量语义。
补全后验证投影列的 `Theta A_j=phase_j A_partner`，相对坐标最大分量误差须不超过
`1e-9`；不增加原子参考种类或自动改变 Hamiltonian。
`target.KramersProjector(frame,S,metric_cutoff,target_cutoff[,tolerance])` 复用
同一 metric projector，再验证保留因子空间的闭合性。若截断留下奇数秩或破坏
时间反演闭合，明确拒绝，不偷偷扩大目标、修正数值或降级普通投影。

```cpp
const auto selector = autoqc::AtomicValenceSelector<std::complex<double>>(mol);
const auto target = selector.SelectKramers({{selector.Center(0),2,1,0}});
const auto projector = target.KramersProjector(target.Frame(), S_spinor);
```

通用低层检查位于 `utils/kramers.hpp`：
`KramersSubspaceWorkspace(n,rank)` 返回 **complex-double 元素数**，容量为
`max(n,4*n*rank+rank*rank)`；`KramersSubspaceDefect(order,B,dual,scratch)`
只读检查 `B†dual=I` 和两个因子空间对 Theta 的闭合。`order=[u,Theta u]`
须为调用方准备的完整置换，可复用 `SpinorKramersOrderInto` 的 native/RKB 次序。
用 `Rb=dual†Theta B` 与 `Rd=B†Theta dual` 分别重建两个空间；双正交性给出
`Rb Rd†=I`，所以 `P=B dual†` 与 Theta 对易，且不要求 SVD 列显式成对或固定 gauge。
返回 basis/dual 的相对坐标最大分量缺陷及双正交缺陷；前两者不是对任意 AO
缩放不变的度量误差界。空秩合法，非零秩必须为偶数；不修改输入或形成完整 P。
打包、置换检查及乘积都复用显式 scratch；预备后不分配 AutoQC 内存。

高层检查的 order/scratch 来自 Mole 资源并预检剩余预算，准备完成后释放；
只读结果沿用原 owner/Into 合同。此处证明目标投影空间的性质，不证明 Hamiltonian
满足时间反演，也不实现 KRHF 约束优化器、4C 原子目标 lift 或完整 AVAS。

```cpp
#include "orbitals/atomic.hpp"
#include "scf/uhf.hpp"

const auto result = autoqc::UHF(mol).Run();
const auto selector = autoqc::AtomicValenceSelector(mol);
const auto target = selector.Select({{selector.Center(0), 2, 1}}); // 中心0参考2p整组
const auto projector = target.Projector(result.Frame(), result.Overlap());
// 用 projector.WeightsInto 分别分析 result 的 occupied / virtual 列。
```

选择项为 `{center,n,l,angular,kappa}`；后两项可省略。`n=l+1+参考径向序号`
是最小参考的常规标签，不是从分子计算基组任意收缩列推断原子本征量子数。
`angular` 是 native 分量序号（实 p 为 x/y/z）；`kappa=0` 选择完整 spinor 壳，
否则显式选择相应 j 分块。复数入口为 `AtomicValenceSelector<std::complex<double>>`，
默认 native spinor；任意部分分量不承诺 Kramers 封闭。未知参考标签/元素、非法 κ、
不同 snapshot 和低预算拒绝；默认参考数据覆盖 H–Cm 的已定义占据壳，
不虚构未占据极化轨道。显式 GtoRequest 可选择后端/Cartesian；此次数值门仅验证 libcint。

重复请求取并集，输出按父中心、参考壳/收缩和 native 分量排序；支持非连续中心、
同元素不同计算基组和 ghost。选择 ghost 的基函数不引入真实核势或原子电子占据。
空选择不读取参考基组文件。中心/片段构造见 [分子选择接口](mol.md#中心原子壳层和片段)；
独立外部核源和 ECP 算符仍未提供。

`AtomicSubspace<T>` 拥有 `A=S_target^+ S_target,reference[:,selected]` 和
`Labels()`，保留 Mole 资源/定义，来源 Mole、selector 和临时参考销毁后仍有效。
`Coefficients()` 不隐式归一化；`ProjectionReport()` 报告度量保留秩，
`ReferenceIdentity()` / `Identity()` 记录参考数据和实际投影版本。
`Bytes()` 计入结果对象、Mole::Plan 元数据、系数及标签 payload；准备还计费
同时存活的参考解析、source metadata、矩阵/GTO 工作区，服从 Mole/process 上限。
这些属于准备期分配；随后的 projector Into 仍使用显式工作区，不自动增长缓存。

`Projector(frame,S)` 显式构建上一节的幂等投影，要求 frame 相符；不隐藏积分计算。
若参考函数不完全落在目标基组空间内，这个“投影后参考张成空间”的幂等 P，
与直接使用原参考 overlap 的 PySCF AVAS 权重公式不同；不会将两者混作相等的验收。
这仍是 AVAS-ready 基础，不会自动旋转/选择最终 active orbitals。

## 二阶收敛算法与验收边界

当前 `SCFAH` 是已接入驱动的 AH 迭代，**不是 PySCF CIAH 的完成声明**。
独立 `SCFCIAH` 已接入微步/keyframe 流程，见下节；困难体系收敛性及性能对标仍未验收。
当前 `SCFAH::Automatic()` / `SCFTRAH::Automatic()` 提供基于停滞趋势/轮数的后备，
**不是完整 Gaussian XQC 的完成声明**。XQC 风格的常规阶段到二阶阶段交接、
各阶段预算及失败行为须独立验收；不复制或声称等同 Gaussian 未公开的内部代码。
KDIIS 和 SMH 已有显式入口；SMH 支持空间轨道、GHF、2C 和 RKB/KR，
具体模型与 no-pair 边界见前文。包含全部策略的新自动状态机按用户要求暂缓。
Lite/++ 历史系数后端已作为可选组件接入 EDIIS/ADIIS；`SCFAuto` 已组合能量 DIIS→CDIIS→SOSCF→TRAH，
但尚未通过完整困难体系及全程固定计算预算的验收。

二阶算法分别对标，不混用完成状态：TRAH 对标 ORCA；CIAH 对标 PySCF `newton()`；
XQC 对标 Gaussian 的常规 SCF→QC 后备策略；SOSCF 对标 ORCA/GAMESS-US 的
近似二阶轨道优化。SOSCF 与 DIIS 可同样利用迭代历史，但优化变量及模型不同，
不是彼此的别名。对标指公开数学行为与可比数值验收，不表示复制内部实现。

AH 试探期间若 density/Fock/energy callback 抛异常，会恢复原 C/D/F/effective
及响应基点后重新抛出；同一工作区可继续调用。Fock 计数记录实际进入 callback
的尝试，包含抛异常的调用；轨道/密度构造尚未完成时不计 Fock。回滚不包含
callback 自行修改的外部状态；callback 不得修改轨道能量和占据。

### CIAH keyframe 梯度

`SCFResponseWorkspace::GradientAtInto(frame, x, physical_fock, output)` 在既有
有序旋转坐标 x 处计算真实梯度，使用 `C(x)† F[C(x)] C(x)` 及完整坐标导数。
它不调用 JK，不改变保存的 Cbase/Fbase，随后 `ApplyInto` 仍作用于原 Hessian
基点；因此 keyframe 可纠正模型梯度而不偷偷换掉缓存的 Hessian。
Fock 必须来自相同 Hamiltonian 和当前 C(x) 密度，不能传阻尼/effective Fock；
frame 检查不能证明裸矩阵的这一物理承诺。ROHF 使用两套物理 spin Fock，
UHF 使用各自轨道组，复数保留实/虚方向，DHF 仍限制在已有固定电子子空间。

接口复用已有响应 scratch，Bytes 不变；输入支持本地 affine 布局，拒绝
不兼容 frame、非 Hermitian/nonfinite Fock、alias 和非法坐标。结果全部算完
才发布，失败保持调用者 output 与原响应基点。这个接口和变梯度子空间只是
CIAH 的组成部分，由下述 `SCFCIAH` 调度；接口单测不代替完整收敛性验收。

## CIAH 共享驱动入口

```cpp
#include "scf/newton.hpp"
#include "scf/rhf.hpp"
auto result = autoqc::RHF(mol).RunWithOptimizer(autoqc::SCFCIAH{});
```

`SCFCIAHOptions` 控制有界子空间、微步数量/步长、keyframe 间隔及 Fock/Hessian
总预算。微步阶段复用纯 H 矩阵像，随模型梯度改变更新 AH 耦合；在真实 keyframe
计算相同固定坐标中的梯度，检查模型偏差与真实能量下降后才提交物理状态。
模型失准但真实能量下降时，保留该精确 keyframe，并结束微步阶段以重建 Hessian；
能量上升或非有限的试探仍恢复最近接受的 keyframe，没有接受点则后备常规 SCF。
舍入级能差仍要求真实梯度至少减半，不放宽最终收敛阈值。
局部模型被拒绝不会永久关闭 CIAH：常规步后在新基点重建模型；累计 Fock、Hessian
及宏步预算仍限制整个 Run，耗尽时停用该优化器。
异常恢复物理状态后继续抛出，回滚不包含 callback 的外部副作用。最终收敛
由既有 fresh-Fock 检查决定，不由模型梯度决定。

默认每宏步最多12微步、24个子空间列、每4微步触发 keyframe；模型梯度显著
下降时提前校正。步长使用欧氏范数上限0.05，旋转沿用有序乘积，因而不是
PySCF 参数/逐步轨迹的逐项复制。报告 `ciah_micro_steps`、`ciah_keyframes`、
`ciah_gradient_correction`，并复用 `newton_*`、`exact_fock_calls`。
`SCFCIAH::Automatic(policy)` 复用现有停滞监控；普通 `Run()` 默认策略不变。
它不替代独立的 XQC 验收。DHF 仍为现有固定电子子空间，不能据此宣称
完整动态 no-pair CIAH。工作区新增的微步向量和 Q/HQ 均在准备期显式计费。

收敛性硬门槛：统一 Hamiltonian、基组、初猜、占据和误差阈值，在冻结的
普通/困难/失败案例矩阵中，不能劣于对应参考软件。保留参考成功而 AutoQC
失败的案例，分别报告算法本身、常规后备、真实 Fock/H 调用数与耗时；不能
用隐藏后备、放宽阈值或只看最终能量宣称通过。目前小体系通过不代表此门槛已通过。

`SCFStabilityWorkspace::DescendInto` 在当前物理响应上先求稳定性负模，
再沿正、负方向做有界步长回退。调用者提供轨道输出和同步的真实能量回调；
回调须保持相同 Hamiltonian、占据及参考坐标，使用事先准备的密度/Fock
scratch，不得在回调中重设响应基点。接受条件同时要求能量严格下降和达到
负曲率二次模型下降的一定比例。`SCFStabilityStepOptions` 控制最大试探数、
步长上下限与下降比例；返回值记录接受状态、能量、带符号步长和能量评价次数。
这不是 Fock 次数：回调的真实 Fock 调用仍由调用方计数。

试探复用稳定性工作区，不增加数值 backing。拒绝或能量回调异常时轨道输出
恢复为参考轨道；回调自己的密度/Fock scratch 不承诺回滚。参数、输出布局及
工作区别名预检失败不会调用能量回调。`SCFResponseWorkspace::ValidateRotation`
可单独检查旋转输入/输出而不写出。接受的位移尚未自洽，也未证明稳定；必须
重新 SCF 收敛、再做稳定性检查。内置的 `StableOPT()` 将这些步骤连接起来；它不会自动把 RHF 改为 UHF
或扩大 DHF 的允许旋转空间。

`Run()` 返回的 `SCFResult` 是共享只读结果句柄：复制句柄不复制数值矩阵，
方法对象同时保留最近一次成功返回的结果，可通过 `mf.LatestResult()` 查询。
尚未运行时查询报错；再次运行生成新结果，旧句柄继续拥有原来的矩阵与 Mole
快照。这里“成功返回”包括正常返回的未收敛报告；异常退出不替换最近结果。
结果可晚于方法对象销毁，借用的 NDArray 仍须有一个对应结果句柄存活。
方法配置修改不改写已有结果；稳定性等后续操作必须核对结果科学身份。

同一方法对象的 `Run()` 更新最近结果，不支持并发调用；独立方法对象和只读
结果仍可分别使用。共享控制块与 payload 都来自 Mole allocator，控制块中的
资源所有者保持 allocator 存活直至最后释放。`Bytes()` 统计一个逻辑句柄及
payload；共享句柄不能重复计费。Mole 动态 metadata 和标准库实现相关的控制块
另由实际 allocator 预算计入，不能把 `Bytes()` 当作完整进程内存。


包含 `scf/newton.hpp` 后，五种 HF 共享成员接口：

```cpp
autoqc::UHF mf(mol);
const auto original = mf.Run();
const auto analysis = mf.Stability();
const auto optimized = mf.StableOPT();
autoqc::msg::println("stable optimization status = {}", int(optimized.status));
```

这两个入口使用最近一次结果；未运行、未收敛或科学身份不匹配时报错。
`Stability()` 返回 `SCFStabilityResult<T>`，其中 `reference` 保留原结果，
`coefficients`、`density` 持有 `[channel,AO,MO]`、`[channel,AO,AO]` 的连续
重启数据，`step.stability` 是曲率分析报告，`step.accepted` 表示是否找到
降低真实变分能量的位移。未找到负模或位移被拒绝时返回参考轨道与密度。
它不会修改 `mf.LatestResult()`。分析参数通过 `Stability(options)` 传入；
显式一电子装饰器须与 Run 一致，例如 `Stability({}, SFX2C1e{})`。

`StableOPT(options)` 内置负模搜索、下降试探、重新 SCF 和复检，默认最多
10 次重收敛。默认重收敛使用 CIAH，避免常规 DIIS 又回到原鞍点；用户显式
配置 SOSCF 或非零 density damping 时保留该配置。每个已接受结果必须重新
收敛且变分能量降低；失败保留最后一个接受结果。原有初猜配置在返回或异常
时恢复，原先 Run 返回的只读快照不变。`max_cycles=0` 只分析，不做能量试探。

返回的 `SCFStableOPTResult<T>` 包含结果、最终稳定性报告、停止状态、重收敛
次数、能量评价/Fock/Hessian 调用计数，以及最后一次 SCF 报告 `last_scf`。
状态区分未发现不稳定、分析不确定、位移拒绝、重收敛失败、迭代耗尽。
结果中的“未发现不稳定”仍受初始子空间覆盖范围限制，不是全局最小值证明。
例如多根分析和自动稳定化：

```cpp
autoqc::SCFStabilityOptions search;
search.eigen.nroots = 5;
auto analysis = mf.Stability(search);
autoqc::SCFStableOPTOptions optimization;
optimization.stability = search;
auto stable = mf.StableOPT(optimization);
```

显式设置 `options.stability.eigen.nroots` 可求多个最低根，`block_size` 可扩大
初始子空间；自动种子列数至少覆盖有效根数。高层报告保留最低根及收敛根数，
下降沿最低根方向。若最低根已通过真实残差验证，且 `value + residual`
严格小于负曲率阈值，即使其余请求根尚未收敛，也保留这个不稳定方向。
这只适用于正常迭代停止；算子、预条件器或数值故障仍返回不确定。正根仍需
全部请求根收敛，且“未发现不稳定”不排除起始子空间漏掉的不变子空间。
RHF 实自旋破缺及其他已支持的外部通道见下文。点群限制、动态 no-pair
projector 与 KR 约束以外的稳定化仍待实现；KR 内部稳定性和 StableOPT 见 KRHF 节。

### RHF 实自旋破缺响应（专家接口）

`RHF::SpinBreakingResponseInto(jk, frame, delta_density, response)` 复用一个
RHS 的已准备 `JKWorkspace<double,double>`，写出 `-K[delta_density]/2`，
不计算 J，不申请执行期工作区。输入/输出是同一空间的 `[nao,nao]` 矩阵；
错误 frame、布局或 alias 由已有 JK 绑定预检拒绝。

它与 **RHF occupation=2 的 `SCFResponseWorkspace`** 配合使用：
`delta_density` 是该图的共同轨道变化所生成的密度导数，而实际测试方向为
`κα=κ、κβ=−κ`。两自旋的密度导数分别为其一半和负一半，总库仑响应抵消。
保留原 RHF Fock 的独立粒子曲率，再使用此交换响应，即得到该方向的真实
能量二阶导数。由于两个自旋各旋转 κ，所得曲率是单位归一化 UHF
`[κ;−κ]/sqrt(2)` 方向的两倍；不能直接与不同归一化的 Ritz 值混用。

这是外部通道的**线性 Hessian 响应**，不是任意 trial density 的完整物理势。
不能把它代入 UHF 总能量公式，也不能把普通 RHF 共同旋转当作自旋破缺
下降步。生成 restart 时需分别旋转 α/β 并评价完整 UHF 能量。本接口只覆盖
实 RHF→UHF 自旋破缺，不覆盖 real→complex、UHF→GHF 或点群限制。
高层通过显式通道选择诊断，不隐式改变 mf 的波函数类型：

```cpp
autoqc::SCFStabilityOptions options;
options.channel = autoqc::SCFStabilityChannel::kRHFSpinBreaking;
options.eigen.nroots = 5;
auto external = mf.Stability(options);  // mf 为 RHF，且已 Run()
autoqc::msg::println("external curvature = {}",
                     external.step.stability.root.value);
```

默认 `kInternal` 的既有行为不变。独立 `AnalyzeStability(mf, reference,
options)` 也支持此通道；高级 `WithSCFStability` 可以消费借用的最低模式。
报告的 `channel` 保留所选通道，不把内部稳定与外部稳定合并成一个布尔量。
库内在准备期选择响应实例，热 Hessian 不做通道分支；JK 沿用 mf 的后端及
in-core/direct 策略。SFX2C1e 等显式装饰器仍须与 Run 时一致。

`mf.Stability(options)` 同时准备双通道重启候选：`Channels()==2`，
`coefficients` 和 `density` 按 `[alpha/beta,nao,nao]` 保存，
`Density(h)` 返回借用的 `DensityView`（结果存活期间有效）。
`reference` 仍共享持有原 RHF 结果，绝不把它重新标记成 UHF 结果；
`LatestResult()` 不变。独立 `AnalyzeStability` 保持仅诊断，不做能量试探。

仅在最低模式有经过残差验证的负曲率时，分别旋转 α/β 轨道，进行有界
正负步长回溯，并评价完整 UHF 变分能量。以 `DΣ=Dα+Dβ`、`DΔ=Dα−Dβ`
表示，能量为 `Enuc+Tr(DΣh)+Tr(DΣJ[DΣ])/2`
`−(Tr(DΣK[DΣ])+Tr(DΔK[DΔ]))/4`。同一个 JK 工作区执行一次 J 和两次 K；
不能把线性交换响应误当完整物理势。候选及 scratch 共 `7*nao²+p` 个
实数（p 为 RHF 旋转坐标数），计入预算后才准备响应/本征求解器，后者另计。
执行回溯不申请受控数值内存；第三方 BLAS/OpenMP 内部内存仍另计。

`step.accepted` 仅在真实变分能量下降并满足曲率下降判据时为真；否则恢复
参考系数和两个半密度，`step.energy` 保留参考值。这个候选尚未自洽收敛，
也不是稳定性证书。可显式交给 UHF（需要包含 `scf/uhf.hpp`）：

```cpp
if (external.step.accepted) {
  autoqc::UHF target(mf.Molecule());
  const std::array densities{external.Density(0), external.Density(1)};
  target.WithInitialDensity(densities);
  auto result = target.RunWithOptimizer(autoqc::SCFCIAH{});
}
```

示例为非相对论 Hamiltonian；使用显式 SFX2C1e 等装饰器时，目标方法也必须
使用相同装饰器。`PrepareStabilityRestart` 可显式设置外部回溯选项。
同一外部诊断通道用于 UHF/ROHF/GHF/DHF、无效通道值或没有显式目标的
外部 `StableOPT(options)` 时仍明确拒绝。低层 `DescendInto` 仍只接受
内部通道，避免将共同 RHF 旋转当作相反自旋旋转。



### 显式目标的 RHF→UHF 自动稳定化

```cpp
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "scf/newton.hpp"

// rhf 已 Run；两个对象使用相同的不可变体系。
autoqc::UHF uhf(rhf.Molecule());
auto optimized = rhf.StableOPT(uhf);
```

仅提供 RHF 源、UHF 目标这一组合。目标必须与参考具有相同科学状态和 AO
frame，并且 spin=0；资源策略可不同，仍由各自 Mole 的显式预算和已有进程
上限约束。不隐式改变 C++ 方法类型，也不重新标记参考结果的科学身份。
源 RHF 的 `LatestResult()` 永远不变；`changed_method` 表示结果是否已转为
接受的 UHF 结果。没有负根时返回原 RHF 结果，目标完全不动（也无需先 Run）。

内部步骤：验证 RHF 外部负根，产生真实能量下降的双密度候选，按目标的
SCF 配置重收敛，严格检查收敛及变分能量低于源参考，然后复用目标自身的
内部 `StableOPT` 循环。目标未配置 SOSCF/damping 时使用 CIAH；已配置时保留
该选择。`max_cycles` 同时计入首次跨方法重启和后续内部重启；0 只诊断，
1 允许首次重启并做最终内部稳定性复查，不允许第二次重启。完整 SCF 的
迭代限制仍由目标 `SCFOptions` 控制，二者不是同一种计数。

显式选项和 Hamiltonian 装饰器写作：

```cpp
autoqc::SCFStableOPTOptions options;
options.stability.channel = autoqc::SCFStabilityChannel::kRHFSpinBreaking;
options.stability.eigen.nroots = 5;
options.max_cycles = 10;
auto optimized = rhf.StableOPT(uhf, options, autoqc::SFX2C1e{});
```

上例要求 rhf 也以 SFX2C1e 收敛。显式 options 必须选择外部通道；同一
本征求解预算用于两个不同维度的空间，必须分别合法。`external_stability`
保留首次外部诊断；发生转换后 `stability` 为最终 UHF 内部诊断。找到 UHF
内部稳定点不等于通过 UHF→GHF 或 real→complex 等未检查的外部通道。

返回或异常时恢复目标原来的初猜设置。首次接受前的失败恢复目标原有结果；
首次接受后的内部失败保留目标最后一个已接受结果（未必已证明稳定）。
旧 Run 返回值继续独立存活。新的目标初猜副本建立后释放候选矩阵，再准备
SCF，避免让无用候选缓冲区与 SCF 工作区同时占用内存。

报告的 `energy_evaluations` 包含外部及内部下降试探；外部试探的 J/K 调用
单独记为 `external_jk_calls`（每次能量一次 J、两次 K），不冒充完整 Fock。
`exact_fock_calls` 累计实际目标 SCF 及内部稳定化的完整 Fock；`hessian_calls`
同时累计稳定性分析和重收敛期间的 Newton/CIAH Hessian 作用。调用前已有的
源/目标 Run 不计入本次报告。

### UHF 波函数嵌入 GHF 空间

`GHF::EmbedReference(uhf, result[, SFX2C1e{}])` 将已收敛的 UHF 行列式
无损表示为 GHF 结果，不调用 JK、不重新迭代，也不发布到任一方法的
`LatestResult()`。只接受同一分子科学身份、AO frame 和匹配的一电子
Hamiltonian；目前支持非相对论和 spin-free X2C1e。

```cpp
#include "scf/ghf.hpp"
#include "scf/uhf.hpp"
#include "scf/newton.hpp"

autoqc::UHF uhf(mol);
auto result = uhf.Run();
autoqc::GHF ghf(mol);
auto embedded = ghf.EmbedReference(uhf, result);
auto diagnostic = autoqc::AnalyzeStability(ghf, embedded);
```

密度、Fock、重叠和 hcore 的自旋非对角块为零；系数行按 alpha/beta
堆叠，列按 `alpha_i,beta_i` 交错，使删秩后的有效列始终位于前 `2*rank`
列。占据和轨道能量随列移动，不作全局能量排序。新结果通过目标 Mole
的 allocator 分配并保留共享所有权，原结果不变。报告保留源计算的能量、
收敛信息和工作计数，只有 rank 加倍；这些计数不代表又执行了一次 GHF。

嵌入后的 GHF 内部分析覆盖完整的复自旋轨道切空间，包括原 UHF 内部、
自旋混合和虚部旋转方向；它不是隔离后的单一 UHF 外部通道诊断。
默认迭代种子仍不能保证覆盖所有不变子空间。显式目标的 UHF→GHF
自动诊断和稳定化见下节。SFX2C 构建器当前对 ghost 中心的限制仍然适用。


### 显式 GHF 目标的稳定化

已运行的 UHF 对象可直接检查并优化到同一体系的完整复数 GHF 空间：

```cpp
auto candidate = uhf.Stability(ghf);
auto optimized = uhf.StableOPT(ghf);
```

两者内部使用 `EmbedReference`；前者返回复数候选系数/密度和真实能量下降
报告，不修改两个方法的缓存。后者复用 GHF 的内部 `StableOPT`，不另建
收敛循环。目标初猜设置始终恢复；首次接受前的失败、仅诊断、无负根或
候选拒绝保留目标原缓存（原来无结果时仍无结果）。后续失败保留最后一个
已接受的 GHF 结果。源 UHF 缓存始终不变。

返回结果始终是 `SCFResult<complex<double>>`。`changed_method=true` 表示
已接受并发布更低能、收敛的 GHF 结果；为 false 时返回的是原 UHF 行列式的
GHF 表示，不能据此声称发生了物理优化或目标运行。旧返回值独立存活。

`Stability(ghf, search[, SFX2C1e{}])` 和
`StableOPT(ghf, options[, SFX2C1e{}])` 接受原有选项；channel 默认为
`kInternal`，指目标 GHF 的完整切空间；自旋混合专用筛选见下节。源和目标 Hamiltonian 必须匹配。
`max_cycles=0` 仅诊断，正数为 GHF 重启次数上限；目标的 SOSCF/damping
选择保留，未配置时使用 CIAH。候选复制到目标初猜后，其 C/D 缓冲区在
下一轮 SCF 准备前释放。工作计数来自共享循环，不包含先前的源 Run。

这不是隔离后的 UHF→GHF 自旋翻转 Hessian；也会检测 UHF 内部不稳定和
real→complex 方向。其停止状态与起始子空间覆盖限制沿用现有稳定性契约。


### UHF 自旋混合专用通道

```cpp
autoqc::SCFStableOPTOptions options;
options.stability.channel = autoqc::SCFStabilityChannel::kUHFSpinMixing;
auto candidate = uhf.Stability(ghf, options.stability);
auto optimized = uhf.StableOPT(ghf, options);
```

这个通道只选择共线 UHF 的 alpha↔beta 占据—空轨道旋转，包含这些旋转的
实部和虚部，不包含同自旋内部旋转。准备期筛选后坐标数为
`nocc_alpha*nvir_beta + nocc_beta*nvir_alpha` 个复坐标；热 Hessian
计算复用现有 GHF 响应，不在每个乘加中判断自旋。

嵌入结果的 MO 列仍须按 alpha/beta 交错，C 的另一自旋行块严格为零，
D/F 的自旋非对角块也须严格为零。`GHF::SpinMixingOrbitals(reference)`
在准备时检查这些约定，拒绝已混合或列标签不符的结果；不按 shape 猜自旋。
`AnalyzeStability(ghf, embedded, search)` 也可使用同一通道。其梯度和最低根
仅描述选择的方向，不能替代对原 UHF 内部稳定性的检查。

`StableOPT` 首次使用这个外部通道，接受一个更低能的收敛 GHF 结果后，
自动切回完整 GHF 内部空间继续检查。`external_stability` 保留第一次
外部报告，`stability` 保存最终报告；零次重启只给外部诊断。返回失败状态
时仍须检查是否已有接受的结果，不能把整个调用视为事务回滚。

底层 `SCFOrbitalChart` 的第五个构造参数可提供纯的 pair predicate；它只在
准备的计数/填充两遍调用，不保存回调、不增加热执行分配。谓词必须稳定；
容量计入实际选择的 pair 数。`SCFResponseWorkspace` 的 orbital policy 可
提供 `SOSCFPair(group,p,q)`，未提供时沿用全部合法占据差 pair。筛选固定于
准备点；改变轨道标签后需重新准备，不能用旧筛选声称新点仍是共线通道。

### UHF 的独立实→复稳定性通道

实数、共线 UHF 参考可通过显式 GHF 目标检查同自旋虚旋转：

```cpp
autoqc::SCFStabilityOptions search;
search.channel = autoqc::SCFStabilityChannel::kUHFRealToComplex;
auto candidate = uhf.Stability(ghf, search);
autoqc::SCFStableOPTOptions options;
options.stability = search;
auto optimized = uhf.StableOPT(ghf, options);
```

准备阶段验证嵌入参考的交错 α/β 列、自旋块以及 C/D/F/H/S 的实数性，
只选择同自旋、不同占据的轨道对。每个复数存储槽仅代表一个实自由度
`κ = iθ`；Davidson 的维数、根数上限和工作区按该维数计算，使用
`P_imag H P_imag`，不以整个 GHF 空间的最低根代替此通道。
仍要求完整参考梯度满足驻点阈值；不静默丢弃参考数据的虚部。
专家 `SCFStabilityWorkspace` 的此通道要求纯虚初始向量，目前仅接受默认
`IdentityPreconditioner`，避免用户预条件器引入域外旋转。

结果与自旋混合通道一样保留源 UHF 快照；接受下降并重新收敛后，
`StableOPT` 转为完整 GHF 稳定性分析，并在 `external_stability` 保存初始证据。
因此后续优化允许完整 GHF 空间，不承诺最终态仍自旋共线。
未接受新结果时保留目标之前的结果（或尚未运行状态）。此通道不代表
RHF 受限实→复通道，也不代表 ROHF 外稳定性或有自旋轨道耦合的复参考。

该通道的负根重启回归使用边长 2.5 Å 的正方形 H₄/STO-3G：从实 UHF
驻点产生具有非零虚部的下降密度，经一次重启收敛到更低能量，并通过完整
GHF Hessian 检查。direct/incore 均覆盖；这不是对任意初猜的全局收敛保证。

### RHF 的受限复轨道与实→复稳定性

`scf/rhf.hpp` 同时提供 `RHF` 和 `ComplexRHF`。后者只有一套复空间轨道，
占据仍为 2，使用相同的 `J−K/2`、SCF、JK 和优化器内核。普通 `Run()`
以及 `Run(SFX2C1e{})` 保持原有资源约定；结果有独立的科学身份。

```cpp
autoqc::ComplexRHF complex(mol);
complex.WithBackend(autoqc::GtoBackend::kLibcint);
auto diagnostic = rhf.Stability(complex);
auto optimized = rhf.StableOPT(complex);
```

显式目标重载默认选择 `kRHFRealToComplex`，在实参考的纯虚空间轨道旋转
中寻找负根；α/β 共享同一个旋转。原始坐标为共同 `κ`，曲率是两个自旋
贡献之和，不含 `1/sqrt(2)` 坐标归一化。准备期拒绝复参考和错用 UHF 通道。
接受重启后分析完整的**受限复 RHF** 切空间；`kInternal` 的范围由目标方法
决定，不能据此声称 GHF 外通道稳定。H₄/STO-3G 的回归明确覆盖这一差别。

`ComplexRHF::EmbedReference(rhf, result[, SFX2C1e{}])` 保持物理行列维数、
占据、删秩空间和能量，复制到目标 Mole 资源拥有的复结果；不触发 JK/SCF，
不更新目标最近结果。`StableOPT` 复用已有结果发布/回退协议，源实 RHF
快照保持不变；`changed_method` 表示接受并发布了复入口的新结果，RHF
约束始终保留。当前没有新增 ComplexRHF→UHF/GHF 自动转换入口。

受限复轨道使用相同的 HDF5 checkpoint 接口：`LoadSCFCheckpoint(complex, path)`
返回保留方法身份的密度重启，供 `WithRestart` 使用；
`LoadSCFOrbitals<std::complex<double>>(path)` 返回自持有的轨道快照，供
`WithInitialGuess` 做基组投影，不能当作密度重启对象。读取完成后可以关闭/删除
文件；已加载快照及复制完初猜的目标方法不再借用文件或源 Mole。
H₄/STO-3G→cc-pVDZ 回归检查复相位、逐轨道度量归一化、电子数和最终 SCF。
投影初猜不要求幂等；改变基组必须走投影，不能作为精确重启被接受。

专家级 `SCFStabilityStepOptions::allow_gradient_descent` 默认关闭。
显式开启后，`SCFStabilityWorkspace::DescendInto` 在完整内部轨道空间的
`kNotStationary` 参考上可沿归一化负梯度尝试有界 Armijo 回溯，使用真实能量
验收；这用于放开约束后已有一阶下降方向的参考。结果仍为 `kNotStationary`，
`mode_valid=false`，没有 Hessian 根证据；`directional_derivative` 记录步方向
导数，输出 mode 此时是下降方向。拒绝或异常恢复参考轨道，回调的密度/Fock
工作区不保证回滚。不允许用于投影后的外通道，默认负曲率路径保持不变。

ROHF 可显式释放到实 UHF 空间：
```cpp
autoqc::ROHF mf(mol);
auto reference = mf.Run();
autoqc::UHF target(mol);  // WithSpin 必须与源占据匹配。
auto diagnostic = mf.Stability(target);
auto optimized = mf.StableOPT(target);
```
`UHF::EmbedReference(mf, reference[, SFX2C1e{}])` 保留同一行列式及两套
物理 Fock，不把 ROHF effective Fock 当作 UHF Fock。嵌入本身不执行 SCF，
也不更新目标缓存；科学身份、Hamiltonian、AO frame 和自旋人口必须相容。
ROHF 在共同轨道空间驻定时，独立 α/β 旋转仍可能有非零梯度。此时诊断
保留 `kNotStationary`，候选使用负梯度真实能量下降；驻定参考才走负曲率路径。
`StableOPT(target)` 显式启用这一步，再复用 UHF 重收敛及内部稳定性循环。
源 mf 及其返回结果不变；目标仅发布接受且降低能量的收敛结果。
此接口检查的是实 UHF 空间，不代表 GHF 或复轨道空间的稳定性结论。
`StableOPT` 的 `max_cycles=0` 只做诊断、不生成试探步；若显式允许一阶
下降且参考非驻定，返回 `kIterationLimit`，保留 `kNotStationary` 证据。
未接受新结果时，显式目标原有的最近结果（或原本无结果的状态）保持不变。
ROHF→UHF 的维护测试还覆盖驻定 H₂（不发布新结果）、NR 重复 ghost
基函数删秩，以及 SFX2C1e 下 H₂/OH；SFX2C 参考须在嵌入、诊断和优化时
传入同一 decorator。当前 X2C primitive 构造器不支持 ghost，未将二者
组合声明为支持。这些接口测试不替代 SFX2C 外通道的独立数值参考。


## Kramers-constrained orbital coordinates

`scf/soscf.hpp` provides `SCFKramersOrbitalChart(occupations, ao_order,
allocator[, active, byte_limit, select])` for complex-double numerical callers.
The AO order is the full permutation `[u...,Theta u...]`; MO columns are
interleaved `[u0,Theta u0,u1,Theta u1,...]`. Occupations are one row of paired
0/1 values, and active flags must agree within each pair. The chart owns its
occupation, pair and AO-order metadata; raw coefficient views remain borrowed.
The selector must be pure and agree on all four rotations of each allowed
occupied/virtual Kramers-pair block.

Each allowed block has two **complex** coordinates, without sqrt(2) scaling:
A drives `(p,q)` by `z` and `(p+1,q+1)` by `conj(z)`; B drives `(p,q+1)` by
`z` and `(p+1,q)` by `-conj(z)`. The two rotations within each group commute,
and their finite product preserves time reversal. `RotateInto` requires an
already S-orthonormal paired base and checks its time-reversal pairing before
writing; zero padded pairs must be unoccupied and excluded from every rotation.
It does not reorthogonalize or
project the input. `Pairs()` gives one representative per complex coordinate,
not an independent-rotation list or a complete diagonal preconditioner.

`GradientInto` is the exact real-coordinate derivative of the ordered product
at any coordinates: `dE = Re(sum(conj(g)*dx))`. `DensityResponseAtOriginInto`
and `HessianAtOriginInto` use the same chart at the origin; the Hessian includes
nonstationary connection terms. Fock and response inputs are physical Hermitian
MO matrices, with no damping or level shift. They need not be time-even for
this restricted derivative calculation. Expansion and pullback include both
constituent rotations; a single representative's gap misses contributions.

`Bytes()` includes the object and all owned metadata. For N MO columns and c
complex coordinates, gradient/Hessian scratch queries return respectively
`2*N*N+6*c` / `3*N*N+6*c` complex elements. Execution uses only caller-provided
output and scratch, with no new controlled allocations. Inputs, metadata,
output and scratch cannot alias. Layout, size, budget and input failures reject
before publishing output; a numerical failure during rotation invalidates its
partially written output. Distributed views are unsupported. Concurrent uses
need separate output and scratch.

The shared `SCFResponseWorkspace<T,Chart>` and Newton workspace select this
chart at compile time through the orbital policy. The default remains
`SCFOrbitalChart`; a mismatched explicit chart is a compile-time error.
`ValidateBase` checks shape/pairing before a response Rebase commits its new
point. `RotationPair(k,member)` returns one constituent by value; orbital-gap
preconditioning sums both constituents, with no hidden normalization.

## Kramers conventional-SCF orbital policy

`scf/krhf.hpp` provides the expert `SCFKramersOrbitals(frame, order, workspace,
byte_limit)` policy for the existing `SCFWorkspace<std::complex<double>>::Run`.
Its default alias accepts native 2C spinor frames.
`SCFKramersOrbitalsFor<Physical>` composes the same pairing implementation
with a Hamiltonian-specific physical orbital policy; the RKB specialization
uses `RkbSCFOrbitals`, shared with DHF. Obtain the immutable
paired-to-native `order` with `SpinorKramersOrderInto`; retain that metadata and
the explicit workspace for the synchronous Run. Use
`KramersGeneralizedEighWorkspace(frame.dimension, byte_limit)` for its scratch
query. This SCF policy requires the full SDK (`AUTOQC_BUILD_SDK=ON`); consumers
use `find_package(autoqc REQUIRED COMPONENTS sdk kramers)` and link
`autoqc::sdk` plus `autoqc::kramers`. The low-level quaternion utilities remain
usable without the SDK.

The driver caches the paired canonical metric once, in its existing transform
storage. Each Fock is checked for time reversal, reduced and diagonalized with
upstream zquatev, then backtransformed. Output columns are interleaved Kramers
partners `[u0,Theta u0,u1,Theta u1,...]` with duplicated ascending energies.
Each occupied pair has two occupations of one; odd counts or odd starting
columns are rejected. Complete metric pairs are removed together. Discarded
columns are zero, energies infinite, occupations zero.

The policy borrows four n-by-n complex scratch blocks and n doubles, plus
one upstream external temporary accounted by the query. Driver workspace,
caller permutation, state payloads and BLAS/runtime memory are additional;
include all simultaneously live capacities in admission. Run performs no new
AutoQC-owned allocation through this policy; upstream zquatev still allocates
its known private temporary. Concurrent calls need distinct driver and policy
workspaces. Input permutation must not change while the policy is used.

The same pairing implementation backs the `KRHF(mol)` facade described below.
RKB uses balanced metric scaling and positive-energy filling from the shared
physical policy. Its paired rank-truncation path currently requires full rank;
unbalanced large/small maps are rejected. Native AH/CIAH/TRAH use the same
Kramers-constrained chart and physical response. SOSCF and KDIIS select that
same chart at compile time; untyped independent rotation workspaces remain rejected. X2CAMF is available as an explicit Hamiltonian policy; its heavy-element
and finite-nucleus validation remains incomplete. Ordinary RHF/UHF/ROHF/GHF/DHF methods continue
through their established policies in the shared driver.


`SCFKramersOrbitals` 的最后一个可选参数 `relative_tolerance` 默认仍为
`512*epsilon`，统一用于原始矩阵、度量和约化矩阵的完整检查。调用者可按输入
算符的数值精度显式指定，例如由完整复数本征分解构造的 X2C1e 算符可能含
`1e-11` 量级的时间反演舍入误差；这不改变 SCF 能量/梯度收敛阈值，也不投影
外部输入。调用者仍需证明物理时间反演条件和成对占据成立。


## KRHF: Hamiltonian selects 2C or 4C

Include `scf/krhf.hpp` for `KRHF` and `scf/x2c.hpp` for `X2C1e`:

```cpp
#include "scf/krhf.hpp"
#include "scf/x2c.hpp"
#include "utils/msg.hpp"

const auto mol = autoqc::Mole::Create().Atom("O", 0, 0, 0)
    .Atom("H", .8, .6, .1).Atom("H", -.7, .5, -.2)
    .Basis("sto-3g", 0).MaxMemory(64).Build();
autoqc::KRHF mf(mol);
const auto result = mf.WithBackend(autoqc::GtoBackend::kLibcint)
    .Run(autoqc::X2C1e{});
autoqc::msg::println("E = {:.12f} Eh", result.Report().energy);
```

`X2C1e` supplies the molecular spin-orbit one-electron FW Hamiltonian. It
shares integral/decontraction/backprojection code with `SFX2C1e`, with native
spinor `W=<sigma.p chi|V|sigma.p chi>`. Its default decontraction returns
to the original contracted AO space. Use
`X2C1e<X2COneBodyOptions{.uncontract = false}>` for direct contracted-basis
decoupling; light speed is also a template configuration. Hamiltonian identity distinguishes these choices
and spin-free/spinor forms. Exact electron-electron JK remains contracted.

KRHF specifies Kramers closed-shell symmetry; it has no default component
count. `X2C1e` supplies a native 2C frame. `DiracHamiltonian` (include
`scf/dirac.hpp`) supplies a 4C RKB frame, physical metric/positive-energy
occupations and RKB JK. Its `DiracOptions` template argument selects Coulomb, Gaunt or
Breit. `DiracHamiltonian<DiracOptions{.interaction = DiracInteraction::kGaunt}>`
fixes Gaunt at compile time; the template also fixes `with_ssss` and `light_speed`.
`options` is a read-only static snapshot. Atomic-reference metadata shares its
identity recipe; existing default Hamiltonian identities stay valid. For example:

```cpp
const auto two_component = mf.Run(autoqc::X2C1e{});
const auto four_component = mf.Run(autoqc::DiracHamiltonian{});
```

`mf.Frame(hamiltonian)` is a local metadata query before execution.
`mf.Frame()` refers to the latest successful result and throws before the
first result exists. Switching Hamiltonians creates a new owned result while
old snapshots remain valid. Method identity describes Kramers symmetry and the
Mole; Hamiltonian identity distinguishes representation, operator and physical
parameters. `WithInitialDensity(densities, hamiltonian)` and
`WithRestart(restart, hamiltonian)` make the target frame explicit.
`LoadSCFCheckpoint(mf, path, 4096, hamiltonian)` and the method-taking
`LoadSCFOrbitals` overload derive the frame from that Hamiltonian, so a fresh
KRHF can load a checkpoint before its first Run. A previous result from a
different 2C/4C model does not select the restart frame.

The facade prepares JK, Kramers order and metric workspace through Mole
resources and invokes the same shared SCFWorkspace. Physical policies and
JK preparation are selected by the Hamiltonian type; channel counts remain
CRTP compile-time constants. `WithJK`, `WithDIIS`,
`WithInitialGuess`, `WithInitialDensity`, and explicit-Hamiltonian
`RunWithJK(provider, hamiltonian)` reuse established interfaces. Default atom
and explicit core are tested for native spinors. Ordinary spatial methods
keep their established preparation hooks. Results retain the existing shared
ownership; `LatestResult()` changes only after a normal return.

`X2CAMF` (include `scf/x2camf.hpp`) supplies 2C atomic mean-field SOC with
Breit by default. `KRHF::Run()` continues to require an explicit Hamiltonian
so the selected model determines its 2C/4C frame.
Odd-electron/spin-polarized filling is rejected. Four-component filling
occupies only the positive-energy branch, checks the Dirac gap and keeps
negative-energy occupations zero. Include `scf/newton.hpp` for explicit
`RunWithOptimizer(SCFAH{}/SCFCIAH{}/SCFTRAH{}, hamiltonian)`,
`Stability(SCFStabilityOptions{}, hamiltonian)` and
`StableOPT(SCFStableOPTOptions{}, hamiltonian)`. Internal stability is within
the Kramers-restricted tangent space. An explicit unrestricted target releases
that constraint as described below. `WithSOSCF(options).Run(hamiltonian)` uses the paired fixed-coordinate
BFGS path; include `scf/kdiis.hpp` for
`RunWithOptimizer(SCFKDIIS{}, hamiltonian)`. Both retain the physical method's
active electronic subspace. Four-component chart stationarity still requires
conventional branch updates and the shared full-residual convergence checks.

```cpp
#include "scf/newton.hpp"
const auto hamiltonian = autoqc::X2C1e{};
const auto optimized = mf.RunWithOptimizer(autoqc::SCFCIAH{}, hamiltonian);
const auto stability = mf.Stability(autoqc::SCFStabilityOptions{}, hamiltonian);
const auto stable = mf.StableOPT(autoqc::SCFStableOPTOptions{}, hamiltonian);
```

`WithResponse(reference, consume, byte_limit, hamiltonian)` prepares exactly
the same native or RKB JK route as Run and checks the converged reference's
frame/Hamiltonian identity. The synchronous callback receives `(response,
remaining_bytes)`; borrowed JK scratch cannot escape it. `PreparedBytes()` on
native/RKB JK workspaces counts plan, workspace and known external payload,
excluding caller buffers; inputs and outputs must be charged separately.
`WithOrbitals` retains its one-argument callback; an explicit two-argument
callback also receives the full preparation footprint (including scoped
handles, AO order, controlled quaternion scratch and its external temporary).
Its bytes must be deducted from a simultaneously live response/solver budget.
Execution allocates no new AutoQC-owned buffers; BLAS/zquatev allocations remain
external. Concurrent calls require independent mutable workspaces.

Point/Gaussian H2 tests cover X2C1e and 4C DC/Gaunt/Breit derivatives and
perturbed-density SOSCF/KDIIS/AH/CIAH/TRAH restarts. An independent spectral
exponential checks multiple noncommuting KDIIS blocks with complex couplings,
a nonidentity metric and frozen sea; exact/short budgets, empty tangents and
allocation counters are covered. Square H4 tests an internal negative
mode and StableOPT recovery while retaining old result snapshots. These are
functional tests; heavy-element, multithread and convergence/performance parity
across the full planned matrix remain unverified. RKB optimization retains the
existing fixed electronic chart and conventional refresh of the no-pair frame;
it does not implement a dynamically differentiated no-pair projector.

`MoleOwner::AvailableBytes()` is a snapshot of remaining controlled owner and
process capacity. Preparation subtracts known JK/zquatev external payloads
and admits scratch/metadata before allocation; ordinary numerical buffers
still use the existing nested allocator budgets. The snapshot does not reserve
future concurrent external-library memory. Concurrent independent workflows
need an external admission policy; current facade tests are serial.


### 显式释放 Kramers 约束

`KRHF::Stability(target, options, hamiltonian)` 和
`StableOPT(target, options, hamiltonian)` 可将同一行列式交给非 Kramers 目标。
原生 2C 使用 `X2CHF`，4C 使用同物理选项的 `DHF<physical>`：

```cpp
#include "scf/krhf.hpp"
#include "scf/newton.hpp"
#include "scf/x2chf.hpp"

const auto h = autoqc::X2C1e{};
autoqc::KRHF mf(mol);
mf.WithBackend(autoqc::GtoBackend::kLibcint);
const auto reference = mf.Run(h);
autoqc::X2CHF target(mol);
target.WithBackend(autoqc::GtoBackend::kLibcint);
const auto diagnostic = mf.Stability(target, autoqc::SCFStabilityOptions{}, h);
const auto optimized = mf.StableOPT(target, autoqc::SCFStableOPTOptions{}, h);
```

4C 例：包含 `scf/dhf.hpp`，用 `DHF<physical> target(mol)` 配合
`DiracHamiltonian<physical>{}`。
目标 DHF 已在类型中固定 Hamiltonian，释放接口核对该配置后使用原有 DHF
响应和优化路径，不把 decorator 重复叠加。不同核模型、几何、basis、frame、
光速、DC/Gaunt/Breit/SSSS 选择或 Visscher 能量模式不相容时拒绝。
必须显式提供 Hamiltonian 和 options；不新增 KRHF 默认 2C/4C 选择。

`target.EmbedReference(mf, reference, h)` 是独立的一次性准备接口：
保持 S/H/D/F/C、占据、保留秩和能量，改为目标方法身份，复制到目标 Mole
资源，允许源方法/分子先销毁。不调用 JK 或重新对角化，也不发布目标最近结果。
只接受已收敛、配对二元占据的 KRHF 参考；海态占据须为零。

分析使用目标完整的复数实切空间，返回 channel=`kInternal` 是相对于目标而言，
包含允许的 Kramers 破缺方向；它不是单独投影出的 time-reversal-odd 扇区。
不接受 RHF/UHF 的专用外通道枚举。4C 试探只旋转正能电子空间，冻结海态；
后续 DHF 重收敛仍可按原有电子分支规则刷新轨道。物理梯度、真 Fock 与稳定性
判据沿用共享实现，不声称动态 no-pair Hessian。

`StableOPT` 仅在接受了能量降低且收敛的目标结果后更新 target；
`changed_method` 记录是否发布。尚未接受任何目标结果时，稳定、零 macro 预算、步拒绝或失败都保持目标原有
最近结果；接受过的最后结果会保留。源 mf 和旧结果始终保持不变，返回的嵌入
快照仍可独立使用。
点/有限高斯核 H2 的短键与拉伸测试覆盖 X2C1e、4C DC/Gaunt/Breit，
包括负根、海态冻结、预算不足及所有权；不替代重元素与困难体系验收。

## Kollmar KDIIS

```cpp
#include "scf/kdiis.hpp"
#include "scf/rhf.hpp"
auto result = autoqc::RHF(mol).RunWithOptimizer(autoqc::SCFKDIIS{});
```

复用普通五类 HF 和 KRHF 的驱动与 JK，不重复实现 SCF。
`SCFKDIISOptions::mixing` 控制历史（默认 5）与实系数 QR/SVD 拟合。
依据 Kollmar, JCP **105**, 8204–8212 (1996) 和 IJQC **62**, 617–637 (1997)，
在当前 MO 基中计算 `g_qp=2*sum_h((n_hp-n_hq)*F_h,qp)`、
`H1_qp=2*sum_h((n_hp-n_hq)*(F_h,qq-F_h,pp))`，`Q=-g/H1`。
ROHF 对共同轨道的物理 alpha/beta Fock 求和，不能用 effective Fock 能量差替代。
KRHF 每个坐标绑定两组旋转：`g=g0+sign*conj(g1)`，`H1=H10+H11`；
没有额外 sqrt(2) 归一化。两个 quaternion 生成元分量一起进入单个矩阵指数，
不能用逐对旋转的乘积代替。
负或过小分母以显式 `minimum_denominator`（默认 1e-3）正值替换。
外推累计角和 Q 后，以增量的反厄米矩阵指数旋转轨道；累计角相加沿用原文的
非交换近似，并不声称累计角是精确矩阵对数。指数用收敛 Taylor 展开，避免原文
二阶截断再 Schmidt 的正交误差。步范数以 `max_step`（默认 .2，最大 1）限制；
限幅后清空历史。这些保护参数不声称与 ORCA 默认值一致。

低层 `SCFKDIISWorkspace` 显式接收 allocator/limit；`Bytes()` 包含对象、
占据/pair 元数据、角/Q 历史、小矩阵求解、Fock 变换、旋转和 staged 输出。
执行不扩容或申请 AutoQC 数值内存；BLAS/LAPACK 外部内存另计。
工作区独占，复用前 `Reset()` 清空累计角与历史，prepared rank/occupations/空间必须匹配。
成对工作区拥有 AO 排列、占据和 pair 元数据；准备时为所有合法二元占据预留
`2*floor(m/2)*ceil(m/2)` 个坐标（`m=n/2`），以及两倍 expanded pair 容量，
全部计入 `Bytes()`。重新绑定不分配；它改变坐标系，须丢弃旧历史。
不兼容的 density/Fock damping、level shift、EDIIS/ADIIS 或 SOSCF 组合显式拒绝。
`max_steps`（默认 32）限制本阶段；图内梯度达到阈值或步数耗尽后回到常规更新，
并记录 `kdiis_fallbacks`。DHF 当前仅在固定电子 RKB 子空间执行 KDIIS；
剩余电子/负能耦合残差必须由常规电子分支更新消除，不能把图内驻点当作完整收敛。

`kdiis_steps/extrapolations/limited_steps/denominator_corrections` 记录实际行为；
`orbital_diagonalizations` 统计共享驱动的轨道对角化调用。
KDIIS 接受步不进行轨道对角化；初始化和最终 canonical orbitals 仍使用普通驱动。
每步仅一次新物理 Fock，沿用最终 fresh-Fock 收敛检查；无能量单调保证。
`exact_fock_calls` 计入已经进入但抛异常的 Fock 回调，未进入 Fock 的密度准备失败不计数；
`kdiis_steps` 只统计成功完成的步。后端运行中失败使输出无效，不提供事务回滚。
原文与 ORCA 手册不能替代
ROHF/GHF/DHF 扩展或困难体系的独立验证，不声称普遍改善收敛或性能。

## 可选 OpenTrustRegion stability 与轨道优化

`scf/opentrustregion.hpp` 提供显式的单根后端；普通 `mf.Stability()` 仍走 Native。
依赖是调用方使用项目工具链编译的 OpenTrustRegion 3.0.0 LP64，单独链接
`autoqc::opentrustregion`，核心 SDK 不要求 Fortran/OTR。

```cpp
#include "scf/opentrustregion.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

autoqc::RHF mf(mol);
mf.WithBackend(autoqc::GtoBackend::kLibcint);
const auto reference = mf.Run();
const auto analysis = autoqc::AnalyzeOpenTrustRegionStability(mf, reference);
autoqc::msg::println("lowest curvature = {}", analysis.stability.root.value);
```

安装 SDK 的消费者显式配置 `AUTOQC_OPENTRUSTREGION_ROOT`，以
`find_package(autoqc CONFIG REQUIRED COMPONENTS sdk native gto opentrustregion)`
启用组件。静态 OTR 还须传 `AUTOQC_OPENTRUSTREGION_RUNTIME_LIBRARIES`，
例如当前工具链的 `libgfortran.so`。主工程测试可设置
`AUTOQC_ENABLE_OPENTRUSTREGION=ON`；默认关闭。依赖查找不下载库，不选择系统副本。

`OpenTrustRegionCapabilities()` 明确返回：最低一个根、复数实坐标、
固定 no-pair 切空间、KR chart 与轨道优化；并发调用及外部内存受控为 false。
当前仅支持同步宿主串行调用，进入已有 OpenMP team 前拒绝；其他宿主线程上的
并发或嵌套调用未验证，调用方须串行化。OTR 设置并使用其 Fortran RNG；
固定 seed 不代表隔离了其他库的 RNG，也不承诺并发重放。

公共 `WithSCFPhysicalResponse` 复用原有科学身份、表示、通道及 KR orbital
准备规则。已验证的路径包括 RHF/UHF/ROHF/GHF、X2C1e、4C DC/Gaunt/Breit，
2C/4C KR，以及 RHF spin-breaking、RHF real-to-complex 和经 GHF 嵌入的
UHF spin-mixing/real-to-complex。KR 必须传入创建参考时的显式 Hamiltonian；
4C 响应冻结海态，不声称动态 no-pair Hessian。支持的通道沿用共享物理接口，
方法不相容、核/基组/几何身份不匹配或参考未收敛时拒绝。

复数坐标按 Re、Im 展平；imaginary-only 通道只保留 Im。物理梯度/Hessian
已有的系数不再乘二。OTR 的 RMS residual 按维数转换为请求的 Euclidean
容差，禁止遇到首个负 Ritz 值便提前确认模态。返回后额外调用一次物理 HVP，
重算 Rayleigh quotient 和真实 residual；只发布通过验证的规范化模态。
正 Ritz 根仅表示本次搜索未发现负根，不排除未搜索的不变子空间。

专家可用 `SCFOpenTrustRegionWorkspace<T>::AnalyzeInto` 接收输出模态。
工作区通过显式 allocator 准备，`Bytes()` 包含对象及转换/验证缓冲，
`ExternalBytes()` 单列 Fortran/BLAS 预留；`controlled_bytes` 只报告此适配工作区，
不把已单独计费的物理响应、JK 和调用方输出重复相加。高层把额外模态缓冲及
外部预留纳入 Mole 预算。默认外部预留为 8 MiB，是 admission 的估计，
不能限制 Fortran/BLAS 实际申请或充当进程内存硬上界；大问题需调用方调整。
第三方分配与异常运行时内存单独归档，不能称执行零 malloc。

执行不增加 AutoQC 受控分配。回调异常在 C/Fortran 边界内捕获，返回后重抛；
预算、alias、非驻点、调用次数不足或后端失败均不发布输出模态。
零维切空间不调用 OTR。`hessian_calls` 包含最后验证，
`backend_hessian_calls` 为 OTR 计数；原始后端 root、RMS residual 和错误码另列。
诊断不修改方法的最近结果；不提供自动 `StableOPT` 后端切换或速度保证。


OTR 的实际轨道优化通过现有 `RunWithOptimizer` 显式选择：

```cpp
#include "scf/opentrustregion.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

autoqc::RHF mf(mol);
mf.WithBackend(autoqc::GtoBackend::kLibcint);
const auto result = mf.RunWithOptimizer(autoqc::SCFOpenTrustRegion(mol));
autoqc::msg::println("energy = {:.12f} Eh", result.Report().energy);
```

`SCFOpenTrustRegion(mol, options)` 绑定已 Build 的 Mole 的共享资源所有权；
调用方不传 allocator。它复用原生轨道 chart、真实梯度、dF[dD]、轨道旋转和
物理 Fock，不复制 HF 实现。工厂检查资源来源，按方法工作区余额与 Mole/进程
当前可用预算的较小值 admission；普通结果和之前 `Run()` 的结果各自保有所有权。
支持的实际优化路径已覆盖 RHF/UHF/ROHF/GHF、contracted X2C1e、
DHF DC/Gaunt/Breit、2C/4C KR，以及 incore/direct。
KR 的 Hamiltonian 仍须显式传入。开壳层 UHF/ROHF 保持各自占据与共享轨道约束。

每个 trial 从最近提交的轨道基点计算密度和精确物理 Fock，取能量后恢复；
接受步重新计算并检查能量和真实梯度，再提交并重建基点。下降小于浮点能量分辨率
时，只有梯度至少减半才接受。OTR 的 RMS 梯度阈值换算为 Euclidean 阈值；
后端成功不能替代共享 SCF driver 的最终物理收敛检查。接受步清空旧 DIIS 历史。
未接受任何步时恢复入口状态；发生后端失败但已有验证通过的步时保留这些进展，
随后回退常规迭代。回调异常恢复最近提交点，在返回 C/Fortran 后重抛；
整个 `Run()` 无效，不承诺回滚先前已经接受的步，也不发布新最近结果。

`SCFOpenTrustRegionOptimizerOptions` 分别限制接受步、micro 迭代、
物理 trial Fock 和 HVP 次数；这些计数在一次 Run 内累计，不因再次进入 OTR 清零。
`SCFReport` 的 `otr_calls/otr_updates/otr_objective_calls/otr_backend_info`
保存调用和原始错误码，`newton_*` 与 `exact_fock_calls` 沿用公共统计。
已耗尽预算的优化器关闭并回退，不能靠重新进入绕过限制。
不与 SOSCF、density/Fock damping 或 level shift 混用；不引入自动收敛状态机。

专家可显式准备 `SCFOpenTrustRegionOptimizerWorkspace<T, Chart>`。
`ControlledBytes()` 包括对象、物理响应/chart 元数据、四份矩阵的提交快照及
step/gradient/HVP 转换缓冲；`Bytes()` 再包括单列的 `ExternalBytes()` 估计预留。
JK/provider、SCF 主工作区与结果分别计费。准备后 TryStep 不新增 AutoQC 受控分配；
OTR/BLAS 的外部申请仍不受此 allocator 控制。OTR 调用复用 `BlasThreadScope(1)`，
MKL 的局部线程设置退出时恢复，不修改进程全局设置。优化器同样只支持同步串行宿主调用，
不支持同一工作区并发调用。未验证大体系/磁性 KR/所有 X2C Hamiltonian 组合，
不把这些小体系功能检查称为完整 SCF 验收或 PySCF 速度达标。

## 可选 OpenOrbitalOptimizer 固定点后端

`scf/openorbitaloptimizer.hpp` 显式接入 OpenOrbitalOptimizer 0.4.0 的固定点/DIIS
驱动，复用当前物理 Fock、密度、能量和最终 SCF 检查。当前固定源码版本依赖
Eigen 3.4.0（不是旧版描述中的 Armadillo）；核心 SDK 不依赖 Eigen/OOO。

```cpp
#include "scf/openorbitaloptimizer.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

autoqc::RHF mf(mol);
mf.WithBackend(autoqc::GtoBackend::kLibcint);
const auto result = mf.RunWithOptimizer(autoqc::SCFOpenOrbitalOptimizer(mol));
autoqc::msg::println("energy = {:.12f} Eh", result.Report().energy);
```

安装消费者使用
`find_package(autoqc CONFIG REQUIRED COMPONENTS sdk native gto openorbitaloptimizer)`
并链接 `autoqc::openorbitaloptimizer`。显式提供
`AUTOQC_OPENORBITALOPTIMIZER_ROOT` 和 `AUTOQC_EIGEN_ROOT`；允许源码或安装根目录，
不下载、不查找系统副本。header-only 依赖由消费者的同一工具链编译。
主工程测试开关 `AUTOQC_ENABLE_OPENORBITALOPTIMIZER` 默认 OFF。
已有依赖目标与新请求的根目录不一致时拒绝；其他版本尚未验证。

已验证 RHF、UHF、GHF、contracted X2C1e、DHF DC/Gaunt/Breit 的 incore/direct，
包含开壳层及 beta 电子数为零的 UHF。每次外部求解固定当前允许轨道的 span，
在该正交基中提供 Fock，并将外部轨道回变换到相同 AO frame。
4C 冻结当前电子态 span，不允许旋转进海态；Hamiltonian 仍由原来的模板参数确定。
`OpenOrbitalOptimizerCapabilities()` 对 ROHF 共享自旋轨道、KR quaternion chart、
并发调用和外部内存受控均返回 false；这些组合明确拒绝。
其他自定义 pair 旋转限制也必须预检，不能用一般复数本征求解代替约束证明。

OOO 可试算分数占据密度；每次都使用其真实占据构造密度并调用同一精确 Fock，
不静默取整或投影。最终端点须保持给定占据、unitary 轨道变换，重算物理 Fock，
并验证能量下降。能量变化在浮点分辨率内时须至少将真实梯度减半。
后端自己的 `converged()` 只作为诊断；共享 driver 仍执行完整最终收敛检查。
物理 callback 异常恢复入口 D/F/C/effective/occupations 并重抛，失败 Run 不发布新结果。
外部内部异常或 Fock 调用预算耗尽则恢复入口、关闭本次 Run 的 OOO 并回退常规迭代。
最终外部端点不满足契约时也不发布。此前独立结果继续持有共享所有权。

`SCFOpenOrbitalOptimizerOptions` 控制每次外部迭代上限、历史长度、一次 Run 内累计
物理 Fock 上限及外部预留。`SCFReport::ooo_calls/ooo_fock_calls/ooo_steps/ooo_fallbacks`
分别统计外部调用、实际 Fock callback（含最终复算）、接受的外部端点和回退；
`ooo_steps` 不是 OOO 内部每个 DIIS 迭代的次数。
`ooo_backend_converged` 是最近一次完整返回的库诊断。OOO 不调用物理 HVP，
不计入 Newton/Hessian 步；`exact_fock_calls` 仍包含所有实际 Fock 构建。
不与 SOSCF、density/Fock damping 或 level shift 混用，也不引入自动收敛状态机。

专家可准备 `SCFOpenOrbitalOptimizerWorkspace<T>`，所有项目数值/索引数据使用显式
allocator。`ControlledBytes()` 包括对象、物理响应/chart、提交快照、基变换 panels、
转换/梯度 scratch 和索引/占据元数据；`Bytes()` 再加 `ExternalBytes()`。
工厂绑定已 Build Mole 的既有 owner，按 driver 余额及 Mole/进程当前可用预算 admission。
执行不新增受控分配；外部 API 所需 Eigen/STL/settings/history 分配独立预留，默认
16 MiB 是估计，不是外部堆或进程 RSS 硬上界。大问题须调整估计。
同一工作区仅支持同步串行使用；Run 内关闭状态不由每 cycle 的 Reset 重启。
已有 OpenMP team 内拒绝，Eigen 不创建并行 team，MKL 局部线程设置由
`BlasThreadScope(1)` 恢复。未验证大体系、多线程性能和所有 Hamiltonian 组合，
不据小体系功能测试宣称 PySCF 性能验收通过。

核源可与基组中心独立放置（`Nucleus(symbol,x,y,z)` 配合 `GhostAtom`）；
数值仍使用原有 exact Fock/JK 和电子数定义。无 AO 核源可参与 point/Gaussian 核势，
零 AO 的整个体系在 Run 入口拒绝，不进入积分库。此类布局可显式选择 MINAO 的
独立原子参考投影或 SAP/core；它们不要求核位置附有 AO。默认 atom、显式
Hückel/modified Hückel 和默认 X2CAMF/corr 所需的同中心原子参考若不可用则明确拒绝，
不自动改用其他初猜。
这不是 ECP 支持或无声选择原子参考基组。相关核源/AO 身份与完整分子输入 schema 3
见 `docs/mol.md`；支持组合以实际验证报告为准。


通过 `Method<H,W,S>` 绑定的普通群和双群参考可显式释放到同物理 H/AO frame
的 NoSym 或固定轴子群目标：`target.EmbedReference(source, result)` 运输实际列/占据/gauge，
`source.Stability(target)` 和 `source.StableOPT(target)` 使用运输后的目标切空间。
KR 目标保持 TR，general 目标允许破 TR；RKB 恢复海/电子顺序。源结果不被
重新标记或修改，目标只发布接受的解。接口、支持边界和内存合同见
[显式释放到 NoSym 工作空间](point_group.md#显式释放到-nosym-工作空间)。
固定轴子群会重新构造实际 row/copy/TR gauge，详见 point_group.md。
任意旋转轴/一般工作群识别与同一受约束绑定的隐式释放仍未完成。

## 稳定性实际求和域与 Dirac 驻点诊断

`SCFStabilityOptions::orbitals` 默认 `kReference`，保持原轨道 policy。
RKB 正常电子参考被明确报告为 `kFrozenElectronic`：固定当前电子子空间，
只含电子占据—虚轨道旋转。新增 `kDiracStationarity` 使用同一个 chart、
物理 JK response 和工作区，加入电子—海态旋转；海态占据仍为0。仅接受
完整 rank 的 complex RKB 参考及 internal 通道；native 2C、非相对论及
不兼容 frame 在数值执行前拒绝。空间群、multiplet 与 Kramers 约束继续
由实际 policy 实施，不按数组长度推断电子分支，也不假设 canonical 排序
中的电子列连续。

```cpp
#include "scf/dhf.hpp"
#include "scf/newton.hpp"
autoqc::DHF<> mf(mol);
const auto reference = mf.Run();
autoqc::SCFStabilityOptions options;
options.orbitals = autoqc::SCFOrbitalDomain::kDiracStationarity;
const auto diagnostic = mf.Stability(options);
autoqc::msg::println("Dirac curvature = {}", diagnostic.step.stability.root.value);
```

完整 Dirac 能量是 minimax 驻点问题。带海态方向的已验证负曲率报告
`kDiracSaddle`，`dirac_sea_weight` 是所选规范坐标中跨电子/海态 pair 的
实坐标范数比例，不是海态粒子数或物理概率。该诊断返回未位移的 C/D，
不调用试探能量，不发布新的 latest result。`StableOPT` 以及低层
`DescendInto` 拒绝完整 Dirac 域：普通下降不能当作 branch-aware minimax
优化器。后者仍未实现。冻结电子域的默认优化与稳定性流程不变。

`SCFStabilityReport::domain` 记录实际轨道域、驻点类型、导数类型、retained
rank、活动轨道数、实坐标维数、来源/工作群 convention，以及所选 chart
是否允许空间、spin、时间反演破缺。`constraints_verified=true` 表示高层
已从实际 W/chart 确定这些限制；低层专家接口默认没有这项证明。
`within_selected_symmetry` 只证明在所选工作群内诊断。显式子群转换保留来源
群，并报告相对于它释放的空间限制；没有诊断所选域以外的方向。UHF 的
spin 标志表示允许独立 alpha/beta 轨道，不表示已释放固定 Sz；KR/multiplet
TR chart 则禁止时间反演破缺。RHF 的实共享轨道保持 TR，complex 共享轨道
可破坏 TR。`excludes_post_correction` 表示能量后校正（如 Visscher）未进入
variational gradient/Hessian。

RKB 的 `electronic_frame` 是电子列、顺序、数值 C、rank 和方法 identity
组成的表示指纹，随 Rebase 刷新。它保守区分 gauge/列顺序，**不是 gauge
不变 projector identity**；不能用它代替子空间等价证明或失效协议。

已知内置二次 JK response 声明 `kExactEnergyHessian`，表示组合后的轨道
能量 Hessian；自定义 provider 可声明 `kApproximateHessian` 或
`kFixedPointJacobian`。近似 Hessian 可返回曲率/mode，但结论保持
`kInconclusive`；Jacobian 不允许进入 Hermitian 稳定性本征求解。
未声明者为 `kCallerDefined`，沿用旧专家接口的数学承诺，不自动取得精确
导数证明。声明本身也不是数值正确性证明。`Linearize` 将 kind 与已有的
identity/generation 一起冻结；借用期间改变 kind 或重定位点会拒绝。
普通 response action 保持可组合，未新增求解器。

所有新增坐标/metadata 按既有显式 allocator、`Bytes()` 和 Mole owner 预算
计费；海态模式会增加 chart 与 Davidson 存储，不能沿用冻结电子预算。
热 action 不新增 AutoQC 动态分配，vendor BLAS/Fortran/格式化内存另计。
OpenTrustRegion 同样拒绝 Jacobian，近似 response 无精确结论并报告实际
默认域；其入口暂不支持完整 Dirac 域，不把可选后端称为 minimax 优化器。

## 双群 KDIIS

`Method<H,W,SymmetrySpec<DoublePointGroupTable<g>,...,TR>>::Bind(...)
.RunWithOptimizer(SCFKDIIS{})` 复用同一个 KDIIS 历史拟合和反厄米生成元的
指数旋转。支持已注册的 native X2C1e 与 RKB DC/Gaunt/Breit、general/KR
参考及八个固定轴双群；沿用实际 multiplet/TR chart 的占据与活动空间。
梯度通过完整行坐标的等距拉回归约，曲率使用相同缩放；生成元从 chart 的
`[K,n]` 密度响应恢复，不能给每一行独立拟合或漏掉共轭/符号伙伴。
二维 TR chart 使用实坐标，复共轭 irreps 与实 fermion irreps 保留其合法
复坐标。范数限步在规范坐标中统一施加，不重复计算行重数。

零旋转处的 multiplet 梯度直接由 Fock 的两侧矩阵元归约，避免执行通用
有序旋转；保留原有有限旋转梯度及其 scratch 契约。单独的 component
计时不能代表 SCF 总加速。默认独立 pair/旧 KR 的梯度与生成元公式保留。

RKB 仍是当前宏迭代电子子空间内的 KDIIS；非连续 canonical 电子列由
policy 决定，海态不作为虚轨道，单步保留非活动列。完整残差若仍需要
更新电子分支，沿用原宏迭代 fallback；这不是完整 Dirac minimax 优化。

所有 pair/link/occupation metadata、chart scratch 和 mixing backing 都计入
`SCFKDIISWorkspace::Bytes()`。执行不增长 metadata 或向上游分配。显式
`Reset()` 清空历史和坐标，并在下一步从当前占据、标签、活动列重绑定；
未 Reset 的绑定变化会拒绝。rank/frame 变化需要重新准备 workspace。
raw 专家调用者改变 Hamiltonian 或自行重定位参考也必须清除历史，不能
按 Fock 指针复用数值历史。布局/alias/绑定预检先于 state 写出；后端在
构建新 Fock 时失败可能留下部分更新，不能把它当作已接受的 SCF 结果。

`SCFMultipletOrbitalChart::Storage() const&` 提供只读 metadata byte regions
供组合工作区的 alias 预检；禁止对临时 chart 借用。它不转移所有权，
不能越过 chart 生命周期，也不是 checkpoint 序列化接口。


## 双群 SMH 联合微步

`Method<H,W,SymmetrySpec<G,TR>>::Bind(h,mf).RunWithSMH(options,start_cycle)`
现复用同一个 OAO 模型与 Jacobi 微核。八个固定轴双群的 native X2C1e
和 RKB 路径消费实际 canonical irrep/copy/row 标签、占据及电子 active mask；
不要求 occupied 或电子列连续，也不把 AO Kramers 顺序当作 MO 顺序。
每个坐标同时旋转其等价 rows/TR partners；等距 chart 坐标的
`1/sqrt(member_count)` 映射还原实际 Jacobi sine，既不重复计数也不投影输入。

低层 `SMHMicroWorkspace<T,false,false,false,no_pair,Chart>` 在准备时持有
显式 allocator 分配的 chart、active mask、labels 和数值 scratch。`Bytes()`
包含对象及实际 metadata 容量，`PreparationBytes()` 另含临时 whitening 实数组；
执行不扩容。模型、metric 和第三方 BLAS/LAPACK 内存分别计费。旧五参数
`RefineInto` 保留；mapped 入口另传实际 orbital policy，要求 full-rank frame。

anchor 与模型势均在当前 MO gauge 验证 Hermitian、Schur 及选定 TR 关系，
不通过即拒绝。C/D 在私有候选上计算，失败不发布；RKB 非 active 列逐位保留。
F/energies/occupations 保持原值，只有下一次真实物理 Fock 才用于宏收敛判断。
这是冻结电子域的 SMH 模型微步，不是完整 Dirac minimax。计数器及
独立 oracle、失败/预算检查见 `unit_test/scf/symmetry_test.cpp`；
Release/installed SDK 证据见 `tmp/template-design/double-group-smh/`。


## OTR 的联合坐标边界

OTR 复用实际 `SCFCoordinateSpace<T,Chart>`，稳定性分析使用
`SCFStabilitySpace<T,Chart>`。complex spinor 缓冲区并不意味着每个坐标
都有独立虚部；二维 pseudoreal/TR chart 的实坐标只传 R 个实数，
其他合法复坐标传 2R 个。`SCFOpenTrustRegionEncode/Decode<T,Chart>`
保留原默认模板和参数接口；实 chart 拒绝非零虚分量和 imaginary-only 请求。
高层 `AnalyzeOpenTrustRegionStability` 自动沿用物理 chart，并据此报告维数。

低层稳定性转换 scratch 为 `2R*sizeof(T)+3d*sizeof(double)` 加对象，
d 为实际实维数；物理 response、结果和外部 reserve 分别计费。优化器
仍使用同一物理旋转、gradient/Hv、提交/恢复和线程协议，没有新求解器。
`SCFResponseWorkspace::ValidateStorage` 检查完整可见 chart metadata，
在 Rebase、旋转、gradient/Hv 和外部优化器边界复用，执行不新增映射或分配。

OOO 当前 adapter 仅实现每通道独立完整矩阵旋转。KR/multiplet chart
在调用外部算法前明确拒绝，不把普通矩阵旋转当成受约束优化；原合法入口保留。
这不是 OOO 的完整双群支持。全 Dirac stationarity 仍不能送入普通最小化 OTR。

Be/6-31G 的 DIIS 解有负曲率，不能用其较高驻点作为无 TR 优化的逐项
相等 oracle。共同驻点测试使用闭壳层 Ne；Be 的降低能量、负曲率及严格
收敛限制另记在 `tmp/template-design/double-group-otr/`，不修改原阈值。


轨道优化后的验证保留现有两次 fresh-Fock 检查。在已完成真实物理算符
的轨道规范化、能量/梯度/正交性/电子数合格而密度变化单独抖动的情形，
保留同一 C/D 重建物理 Fock，再按原完整收敛条件判断；检查失败即继续
原迭代。容差、精度及 TR 域不变，普通无 orbital-step 的 DIIS 路径不变。
普通和旧 KR chart 也提供只读、仅限 lvalue 的 `Storage()`，因此
response 与既有 KDIIS 预检能检查占据、完整 pair、排序等全部内置 metadata。

X2C 的 SAP/SNSO/AMF/MP/MMF 可直接用相应 `OneBody` 和双群模板组合。
MP/MMF 通常通过 `std::cref(provider)` 借用已经准备的模型；运行不重新
计算冻结来源。除实际 S/h/F 外，准备阶段还检查冻结密度和解耦块的
群/TR 协变性，保留 MMF 能量常数。细节见 [point_group.md](point_group.md)。
