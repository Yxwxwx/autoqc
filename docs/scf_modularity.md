# SCF 模板迁移：架构与执行主干

目标是整个科学计算主干采用 H×W×Sym，旧方法入口作为兼容调用；不是在
旧方法树之外仅增加可选工厂。完整迁移仍在进行中，不能以少数组合可用
代替全方法、状态、响应、checkpoint 和后续 correlated 路径的迁移。

普通 NR 的 RHF/ComplexRHF、UHF/ROHF、GHF 默认执行已在共同驱动中降为
`DefaultElectronicModel<实际W>`：显式包含 NR one-body、电子 Coulomb 和
clamped-nuclei 常数，进入与用户 Hamiltonian 相同的局部 term 绑定。
`Run()`、显式旧 NR 参数和共享 optimizer/JK 入口的默认路径由同一处处理。
显式物理模型和对称模型不被改写；标准默认模型保留旧科学身份，以维持
restart 和 reference 的兼容。只有固定默认组合使用该身份规则。

Fock 的局部 Coulomb 闭合还用于 native X2CHF/KRHF 与 DHF 的已装配 J/K。
`scf/reference.hpp` 按 `ReferenceTraits<W>::Constraint` 选择占据、独立或
共同轨道、ROHF projector 校验/有效 Fock/更新/误差及 level shift；这些
规则已从方法类移出。`SCFReferenceBinding<W,Representation>` 将该参考态
与局部表示连接，确定 density block、通道数及物理 J/K 闭合；同一
GeneralSpinor 在 spatial 表示下有四个 spin blocks，native 2C/RKB 下
仍是完整密度。普通旧方法调用也走这些策略，SMH 的布局/共同轨道选择
不再判断 RHF/ROHF/GHF 等类名。数值 state、积分和优化器不由参考态拥有。
这里 KR 策略仅提供成对 filling；完整反幺正轨道约束继续由准备阶段的
`SCFKramersOrbitalsFor` 执行，RKB 则叠加其 metric/电子支策略，不能把
这个局部参考态策略单独当作已验证的 KR 或 4C problem。
低层 `DHF::Filling` 现按 GeneralSpinor 返回单个 occupation-1 通道，与
既有 DHF 实际 Run 保持一致；它此前误继承了共线两通道 helper。DHF 的
实际电子占据和能量定义没有因此改变。

模板 traits 的公开成员统一为 `kValid` 与 PascalCase 类型别名，例如
`Species`、`Constraint`、`Representation`、`IntegralScalar`。静态物理策略
使用 `kOptions`、`kLightSpeed`、`kUncontract`；实例选项结构的字段不变。
`SCFSourceModel`/`SCFTargetModel` 借用普通模型的左值；临时
`SCFReferenceModels` 包装不延长其 source/target 的寿命。点群绑定需要
显式包含 `scf/symmetry.hpp`，其中的模板特化不能当作未使用依赖删除。

`spaces.hpp` 的 `AoSpace<Species,Representation,Scalar>` 保存既有 AOFrame
值，`SpaceTraits` 区分物种、表示与轨道 scalar；积分 scalar 独立由
`AoRepresentationTraits` 确定。复杂 spatial 轨道仍可使用实 AO 积分。
构造检查表示/layout/分量/缩放；`Validate(mol)` 比较实际源 frame 身份，
不会验证 H、metric 数值 rank、群作用或收敛。frame 不拥有数值或分子。
`LocalSectorCompatible` 仅做结构兼容判断，同尺寸异物种不因此可互换。

共同驱动的默认 frame、积分 frame/layout、one-body 准备及 density/Fock
绑定已使用 `SCFSpaceBinding<W,Space>`。ComplexRHF/GHF 的实到复、spin
stacking 准备共用同一实现，native 2C 直接使用复矩阵；准备阶段的旧
3m²实缓冲仍从Mole allocator取得，常规迭代不新增分配。stacked输出只
清零逻辑区域，保留子视图之外的backing storage。显式物理模型的frame
仍优先，KR的2C/4C由Hamiltonian决定；默认backend space是局部准备规则，
不能代替完整的model-selected prepared spaces/functional/linearization。

内置 RHF/ComplexRHF、UHF/ROHF、GHF 和 X2CHF 的常规迭代/优化器现在接收
`SCFPreparedReference<W,Space>` 值，不再把整个方法对象当作轨道策略。
UHF 初始反向frontier旋转与 GHF 生成初猜混合的公式在该值策略中；选项
在初猜使用前快照一次，无数值所有权，不随随后方法配置修改而变化。
不需要的选项使用空存储。DHF 的 staging、SOSCF、优化器和普通物理响应
使用既有 `RkbSCFOrbitals` 值；KR 继续通过显式H准备成对物理策略。
普通点群内部使用 `PointGroupSCFOrbitals<准备后的参考态类型>`，其借用值
受同步callback的作用域保护。普通物理响应也使用对应值/物理策略。

既有四参数 `WithOrbitals`、显式自定义轨道hook和旧模型hook保持兼容，
包括接收具体方法类型的回调；内置Run与响应通过准备后的值路径执行。
`ReferenceOrbitals()` 只快照参考态几何/初猜配置，不是H/metric/状态版本
已验证的ready token；KR/RKB不能使用通用值替代其物理策略。

迭代、初猜、JK、物理密度、轨道几何及响应复用既有数值实现；一般
space/problem/linearization 与状态生命周期、相对论和破缺稳定性/参考态
转换的完整主干迁移仍须继续。初猜选项的字段与setter保留在便利入口，
公式和内置求解器依赖已迁入上述值策略。

## 架构与当前重点

AutoQC 的总体架构确定为参考 MetaWFN 的 `Hamiltonian × WaveFunction × Symmetry`
模板组合；这是实际科学定义和执行路径的组织方式，不是可选的外部接口层。
H 定义物理项，W 定义参考态和闭合，Sym 定义空间/自旋/时间反演约束；由
traits、concepts 和编译期分派选择合法实现。底层 kernel 只携带必要的类型参数，
不为匹配外观将 H/W/S 强塞进所有矩阵运算。几何、数值矩阵、实际群成立与
收敛仍需运行期验证，编译期类型相容不能替代这些检查。

当前主要工作是 spatial 点群和 spinor 双群的真实绑定、状态及生命周期。
NEO 以用户 HCN `neo_rhf.py` 为基线、最多补 UHF；CQED 以用户 pentacene
`one/0.05/cqed_rhf.py` 为基线、最多补 UHF。PN/QED-NEO、多模和多质子扩展
验收矩阵不再作为当前主线。双群进一步参考本地 DIRAC 26.1 的表示、四元数、
时间反演及大/小分量约定，保留明确的编号/相位转换，不直接套用其全局结构。
这项范围调整来自用户后续明确指示；不是对旧设计文件完成情况的追认。

## 已准备的物理执行对象

`scf/functional.hpp` 的 `SCFJKPotential<W,Space,JK>` 绑定实际单粒子空间、
积分frame、科学identity、已准备JK和显式scratch；数值系数按值冻结。
`SCFDeterminantFunctional` 绑定同一势、S/h/经典常数和按值冻结的filling及
固定energy-only修正。常规Run、优化器密度响应、外部响应及DHF staging
实际消费这些对象。公共迭代通过能力调用绑定的物理trace与试探能量，
普通函数builder保留原trace回退，不强制实现响应或继承。

对象不拥有数值或隐藏分配。其类型键是W、实际Space和JK，而非完整H或
命名方法；旧静态Fock/Density/Effective hook以固定签名函数指针保留，
不捕获方法实例，分派粒度为矩阵。非分配的描述符容量单独计入准备预算；
JK数值scratch沿用原缓冲，不重复计费。响应使用的物理provider选项也按值
冻结；DHF显式保留SSSS响应level，兼容没有默认参数的自定义RKB provider。
Visscher是密度相关的旧修正，
仍由DHF报告层处理，不能当成固定常数快照或已验证的精确变分Hessian。

实际空间先与Mole元数据核验。显式Dirac模型声明RKB表示，KR的4C执行
不再用默认native2C空间对象。自定义模型若改变backend默认表示，声明
`Representation`（或特化 `SCFModelRepresentation`）以提供静态绑定依据。
绑定后核对problem的frame、S/h数据视图、
经典常数和filling；源不匹配在求解写出前拒绝。该检查不扫描全矩阵，
也不能检测调用者通过其他别名修改只读借用数据；使用期间须保持源有效
且不变。独立并发调用需要独立JK和scratch，不能共享一个可变workspace。

`SCFReferenceDriver<Derived,W,R,T>` 接管八个命名入口的实际reference配置：
WaveFunction/表示/积分标量及通道数来自W与空间，初始混合状态只在所需
reference中存放一个double；其他配置为空值并用no_unique_address压缩。
默认值、范围和spin一致性通过已有prepared reference契约检查。命名类
保留原public签名、身份常量和特殊兼容hook；UHF的非static轨道更新仍委托
同一prepared reference数学。RKB/KR仍由实际物理策略提供轨道/metric，
不会因共用配置而改成普通spatial几何或固定2C/4C。

普通点群绑定与ROHF的共享轨道/占据处理现在读取ReferenceTraits的constraint，
不比较三个内置W别名。自定义W需给出一致的public traits，实际H、metric、
占据、group和预算验证仍在原数值准备中执行。这里没有把GeneralSpinor/
Kramers直接放入普通spatial点群路径，也不将valid标志当成物理证明。
旧HartreeFock扩展路径保留；reference driver拒绝不相容的物种/表示/标量，
并在构造时核对派生类metadata与W/R/T。共享层不拥有第二套数值state或solver。

本次Run在进入provider前固定已验证的SCF选项、后端/JK策略、初猜选择和
输入密度状态。已有密度直接转入新结果拥有的缓冲，然后准备一体积分和JK；
不新增密度副本。内置reference策略也在provider前取值，经典常数和固定修正
供同一functional使用。DHF同样固定预收敛阶段和Visscher开关，使报告identity
与这次计算的实际修正一致。同步准备回调可以重设方法的下一次调用配置，
当前求解继续消费已固定的值和结果中的输入，而不重新读取已释放/替换的初猜。

这不是完整方法深拷贝：H、显式legacy有状态hook、provider及其借用数据仍须
遵守同步寿命/不可变性契约，不支持并发修改同一方法。新控制值位于调用栈，
没有新增受控动态分配，Bytes的对象加owned-storage契约不变；完整栈峰值
未测量。实际数值kernel和结果共享所有权保留，后续科学状态失效协议仍待迁移。

响应工作区复用既有C/F/chart快照。AH/TRAH方向求解、CIAH子空间阶段、
原生及OpenTrustRegion稳定性求解实际使用 `Linearize(response)` 的独占同步
借用；作用域内固定基点和响应，禁止 `Rebase`、第二个借用或绕过绑定调用
原始 `ApplyInto`。外部OTR优化器在接受宏步后释放旧绑定，再更新基点并绑定
下一阶段；CIAH精确keyframe梯度仍使用原图，不偷偷改变原Hessian。
异常退出释放借用后才恢复/更新基点，成功Rebase才推进内部generation。
这个计数标识C/F快照更新，不冒充accepted-state的科学版本；原试探回滚保留。

每次Hv拒绝响应重入工作区的数值操作；若响应提供科学identity，在调用前后
核对其与基点一致，失败不提交输出。绑定泛函及缩放响应保留identity，原普通
函数回调仍由调用者保证目标与参数不变。`Bytes()`继续计入对象和所拥有的
动态存储，新工作区成员由sizeof计入；
作用域描述符是固定调用栈借用，不冒充持久存储。沿用原数值缓冲，创建/
执行/释放不新增受控分配；完整调用栈峰值、第三方库和异常分配不在此
保证内。不同工作区可独立使用；同一工作区不支持多线程并发。

借用不是所有权：工作区和响应必须活到作用域结束，raw view寿命、只读别名
以及任意callback参数的科学诚实性仍由调用者保证。这里尚不是完整accepted/
trial state、owner和失效协议，也不赋予任意callback ExactHessian证明。
完整product/local-term、联合KR和NEO/PF/CASCI迁移仍按原计划继续。

## 已落地的边界

- `hamiltonian.hpp`：物种、`OneBody<S,Model>`、`SameSpeciesCoulomb<S>`、
  `ScalarEnergy`、`ClampedNucleiEnergy`、`TermTraits` 和
  `Hamiltonian<Terms...>`；不包含 SCF、WaveFunction、数值 backend 或资源。
- `wavefunction.hpp`：`WaveFunction<Species,Ansatz,Constraint>`、
  `ReferenceTraits` 和 determinant closure；不拥有轨道或求解器状态。
- `spaces.hpp`：上述轻量单粒子空间与结构traits，复用实际AOFrame与身份；
  不依赖SCF solver、MPI或HDF5。
- `scf/functional.hpp`：上述实际AO空间、物理势/能量/响应绑定；复用同一JK
  kernel和参考态闭合，保持显式workspace与同步寿命。
- `scf/mean_field.hpp`：算符准备、`ComposedElectronicHamiltonian` 和
  `TermEvaluator<Term,Closures,Representations>` 的真实局部数值闭合。
  分派键不含完整 Hamiltonian、product wavefunction 或方法类名。
  `DeterminantJKClosure<C,R>` 分离参考态闭合与物理项来源。
- `scf/reference.hpp`：上述 W 参考态规则与局部 reference/representation
  绑定。依赖既有 iteration 中的数值 view/options，不反向进入方法类；
  root `wavefunction.hpp` 仍不依赖 SCF、存储或 solver。
- `method.hpp` / `scf/composition.hpp`：科学组合与执行能力的公开绑定；
  算符准备核心不依赖这个外层工厂。复用共同 Run、优化器和响应，
  不建立第二套迭代器。

`Hamiltonian::Visit` 按 tuple 位置遍历，支持重复 term 类型。未知 term 或
局部组合没有数值 fallback；新增 term 的作者须提供相应 traits/evaluator。
裸 tuple 构造不进行数值准备；当前受支持组合在 Run 中沿用原驱动建立实际
metric、hcore、occupation 和 JK workspace，没有以布尔标记替代物理验证。

## NoSymmetry 分子入口

```cpp
#include "scf/composition.hpp"
#include "scf/rhf.hpp"

const auto h = autoqc::Hamiltonian{
    autoqc::OneBody<autoqc::ElectronSpecies, autoqc::NonrelativisticModel>{},
    autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
    autoqc::ClampedNucleiEnergy{}};
autoqc::RHF mf(mol);
const auto method =
    autoqc::Method<decltype(h), autoqc::RhfWaveFunction>::Bind(h, mf);
const auto result = method.Run();
```

当前支持的 NoSymmetry 组合：

| 一体模型 | 参考态入口 | residual 二电子模型 |
|---|---|---|
| NR、SFX2C1e、SFX2CSAP | RHF、ComplexRHF、UHF、ROHF、GHF | 原 spatial Coulomb |
| X2C1e、X2CAMF、X2CSNSO、X2CSAP、X2CMMF、X2CMP | X2CHF、native 2C KRHF | 原 native spinor Coulomb |
| DiracModel + 显式 Coulomb/Gaunt/Breit | DHF、4C KRHF | 原 RKB DC/DCG/DCB kernels |

普通有限群的 NR 空间轨道路径显式包含 `scf/symmetry.hpp`：

```cpp
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"

using Sym = autoqc::SymmetrySpec<
    autoqc::PointGroupTable<autoqc::PointGroup::kC2v>>;
auto problem = autoqc::Method<decltype(h), autoqc::RhfWaveFunction, Sym>::Bind(h, mf);
auto result = problem.Run();
```

八个普通有限群沿用 `utils/point_group.hpp` 的固定轴、内部 irrep 编号与
convention。当前数值绑定支持 NR RHF/ComplexRHF/UHF/ROHF；C1 沿用原默认入口。
准备时验证实际几何、基组/核源、S/h，使用完整 SALC 与各 irrep 的 metric
本征问题，统一阈值截断。SALC 不假设 S 正交；MO 保持 irrep 分组，块内按
本征值排序，整体能量数组不承诺全局升序。Aufbau 根据全局能量选择占据，
因此占据列可以不连续。ROHF 仍复用原 closed/open 选择，再恢复固定群列序。
同 irrep 的 SOSCF/KDIIS/Newton 坐标使用原轨道图，跨 irrep 本征值交叉不会
重新解释既有坐标。原固定占据优化器的占据改变检查仍保留。

`problem.WithSymmetry(PointGroupSCFRequest)` 返回保存请求值的绑定副本。
`occupations[channel]` 未设置时为 Aufbau；设置后是每个 irrep 的**占据轨道数**，
不是电子数，必须覆盖全部 irrep 且总数/容量相容，组外槽位为零。
ROHF 的两行必须同时指定或同时省略，各 irrep 的少数自旋数不能超过多数。
请求同时保存原点、几何/矩阵验证容差；改变请求或 H 后旧结果不能用于响应。
未知 term 的协变性默认拒绝，扩展者须显式注册 `kPointGroupScalarTerm<T>`，
实际总 S/h 仍要通过数值不变性检查；注册不是跳过验证的许可。

`result.Report().point_group` 记录实际验证的 group、convention、S/h 最大绝对
缺陷及该策略的受控容量。这里没有自动最大群检测或静默降群。直接用原 full
AO incore/direct JK；尚未进行积分对称块筛选或声称按群阶加速。
显式包含 `scf/symmetry.hpp` 后，`result.PointGroupState()` 借用结果共享
payload 中的不可变描述：group/convention、原点与容差、可选占据请求、各通道
保留 MO 的 irrep，以及对应 frame/方法/分子与 C/占据快照身份。复制结果共享
同一缓冲区；借用不能超过最后一个结果 owner 的寿命，禁止从临时 owner 取视图。
NoSymmetry/普通 C1 返回空描述且不分配标签缓冲区。描述是已完成计算的归档，
不是当前任意 H 或 active space 的验证凭证，也不构成完整 CASCI realization。
`Request()` 返回可再次提交的值；`Irreps(channel)` 返回秩长度的只读标签。
需要数值重验时显式调用 `ValidateOrbitals`，并提供 allocator/工作空间预算；
它核对精确 C/占据快照和实际群作用，不把标签或哈希单独当作物理证明。
`PointGroupSCFOrbitals<Backend>::PrepareReference(result)` 仍可显式准备响应策略。
`Bytes()` 是策略对象和持久数值/元数据容量，`PreparationBytes()` 还包括构造期
中心映射及 complex SALC 转换临时量；后者在构造前预检。二者都不是进程 RSS，
原 BLAS/LAPACK/libcint 的外部申请仍按既有边界单独处理。

`SCFStabilityOptions::spatial_symmetry` 区分 `kPreserve` 和 `kRelease`：前者
仅在已验证同 irrep 切空间求解，后者分析完整空间方向，报告保留该选择。
当前保群分析只开放 internal 通道；spin/imaginary 通道须显式选择释放空间
约束。同一绑定释放空间的 StableOPT 尚需新的 working-model/状态衔接，当前
明确拒绝，不会把破群试探重新塞进原约束计算；显式 NoSym 或固定轴子群 target 可以通过
实际轨道运输释放约束，详见 point_group.md。旋转轴检测、一般工作群/约束转换、CASCI 与 NEO/PF 的实际群绑定
仍在实现中，不能据此称 S2–S7 已完成。

双群公开路径也显式包含 `scf/symmetry.hpp`，使用
`SymmetrySpec<DoublePointGroupTable<G>,NoSpinRestriction,Antiunitary>`。
`X2C1e` 的 native 2C general/KR 与既有 typed DC/DCG/DCB 的 RKB DHF/KR 复用同一
数值驱动；H 决定 2C/4C，KR 不默认选择表示。general 可不约化 TR 或明确要求 TR，
KR 必须要求 TR；实际矩阵、行/partner 占据和电子支仍在准备/迭代期验证。
模型持有同步借用 H 与请求值，运行准备由 `SCFMolecularOrbitals` 拥有，结果保存
独立 canonical row/copy/partner/active 快照。双群的 report S/h error 是以
`max(1,scale)` 归一化的缺陷，不能当作普通群字段的绝对缺陷。
详细例子、支持范围及资源合同见 [point_group.md](point_group.md)。

DHF preliminary/final 迭代及 KR 都实际消费选定 policy，SOSCF/原生 Newton 与
内部 response 使用其 chart。双群 SMH 联合微步见文末；显式 NoSym 或固定轴子群工作模型可以
运输参考并分析释放群/TR 的稳定性，不能把保群 Hessian 当完整稳定性。
KDIIS 联合坐标见文末；X2C flavors 的来源检查见 point_group.md，外部 optimizer 的完整双群组合仍待迁移验证。

H 中的各项按顺序累加，重复类型合法。`ScalarEnergy` 为显式常数，
`ClampedNucleiEnergy` 显式加入核排斥；省略后者不会自动补入。原方法默认
入口的核排斥行为保持。完整示例见 `examples/scf_composition.cpp`。

`OneBody<Species,Model>` 值持有 model 的参数，空 NR model 不增加描述符大小。
例如 `OneBody<ElectronSpecies,SFX2C1e<options>>{1., provider}`；模型类型确定
标量/2C 表示，scale 只缩放 hcore。已有 X2C provider 同时生成实际 metric 和
hcore，不能用另算的 NR overlap 替换。一个组合最多一个此类 metric provider，
与另一个 decoupling 或 NR 基础项混用会在编译期拒绝；其余固定一体势可累加。

已准备的 MMF/MP 拥有数值缓冲区，不能隐式复制。用标准 `std::cref` 显式借用：
`OneBody<ElectronSpecies,std::reference_wrapper<const X2CMP<>>>{1.,std::cref(model)}`。
H/backend 及所借用的 model 必须在调用期间存活并保持有效；Run 的结果复制实际
S/hcore 到原有结果缓冲区，仍可在 H、model 和方法销毁后独立存活。
构造这个借用型 H 不申请数值空间，model 所持有的 owner/buffer 合同不变。

MMF 保留原 `EnergyOffset` 的单独报告语义，只加入一次，不能再次作为
`ScalarEnergy` 加入同一偏移；独立的其他显式常数仍合法。当前 MMF 绑定要求
一体与 Coulomb 系数均为 1，不默默缩放整个冻结重构。偏移现在也保留源 4C
结果中的额外常数，Fock/密度响应不含该固定常数的导数。MP 不引入 MMF 偏移。
MMF/MP 的实际 MakeFrame 校验源分子身份，不能用相同尺寸替代空间匹配。

`X2CMP::BackTransformInto(bound,result,...)` 和 `X2CCorrActiveSpace` 现在能
识别组合入口的完整结果身份，并核对实际 MP 快照。当前既有导出器只支持
单位一体/Coulomb、一次核排斥且无额外非零常数或势的标准 MP operator；
其他组合在写出前明确拒绝。完整示例见 `examples/frozen_x2c_composition.cpp`。
`PreparationReport()` 仍单独计量 MP 的一次准备，不在每次 Run 中重复记账。

原 X2C1e/X2CAMF 的 decoupling、有限核、原子参考与残余二电子近似保持；
没有把 AMF 叫作完整两电子 picture change。原子准备报告继续返回，准备期
分配沿用 Mole allocator/budget，组合层没有增加完整矩阵 scratch。
完整安装示例见 `examples/x2c_composition.cpp`。KR 的二维/四维物理空间仍由
所选模型决定，没有把 4C 默认成 2C。

4C 组合额外包含 `scf/dirac_composition.hpp`，方法仍显式包含 `scf/dhf.hpp`
或 `scf/krhf.hpp`。`OneBody<ElectronSpecies,DiracModel<options>>` 只选择
一体模型及光速；`SameSpeciesCoulomb<ElectronSpecies>`、`GauntInteraction`
和 `BreitInteraction` 分别表达二电子物理项。DCB 写 Coulomb+Breit，Breit
已含 Gaunt；当前不支持同时声明 Gaunt 与 Breit。省略 SSSS 时显式使用
`SameSpeciesCoulomb<ElectronSpecies,CoulombApproximation::kOmitSSSS>`。
full/omit 不能混用；同种二电子项可重复，系数在准备时求和。

Coulomb 与磁项系数分别进入原 `RkbTermTable`，原 Gaunt 负号、Breit 缩放和
每个 small 轴的 `1/(2c)` 只应用一次。共用同一 JK workspace 与 J−K 闭合，
没有新的 Fock 或 SCF 主循环。DHF backend 的编译期 physical 参数必须与 H
匹配；KR 从 H 取得实际 frame 及 RKB orbital policy。两者保留原电子支，
不替换成固定 hcore projector。见 `examples/dirac_composition.cpp`。

4C 新组合暂限上述内建项与显式常数；其他一体扩展仍待迁移。
`Bind(h,mf).RunWithSMH(options,start_cycle)` 复用原 OAO 微迭代和宏迭代。
Visscher 开启时只接受单位 Coulomb
系数；它仍是原来的能量后处理，不进入 Fock/梯度。

自定义实 Hermitian AO 一体算符通过 `TermTraits` 和局部 `TermEvaluator`
提供 Validate、AppendIdentity、AccumulateCoreInto，见
`examples/custom_one_body.cpp`；不必修改 term 枚举或 SCF 驱动。
验证须覆盖 AOFrame、shape、Hermiticity、alias 和数据版本；数据改变时
作者必须更新 identity。裸借用无法自动检测所有数据修改或悬空访问。

Bind 借用 H 和 backend，拒绝临时对象；它们及 custom term 借用的数据须在
调用期间存活。Run 返回的结果保留原共享所有权，可独立存活。响应入口核对
组合模型 identity（含 scale 与 provider 已有 Identity），已记录参数改变后
旧结果不能用于当前模型响应。完整参数/缓存失效协议仍在迁移；外部数据的
数值版本和 provider 未编码的准备控制不能仅靠对象地址识别。

Coulomb 系数施加到真实势及其密度响应，含 RHF spin-breaking/CoulombInto
通道，不重复计数。原生 SOSCF 使用同一势回调。SMH 在准备时将中心化学硬度
模型的辅助 J/K 同时乘以总 Coulomb 系数，数值工作区与单位系数版本相同。
它不采样真实 ERI；DCG/DCB 的磁响应在微迭代中保持锚点值，宏步仍重建完整
带权物理 Fock。微迭代的收敛不能代替最终真实能量和 residual 的验收。
这不是对所有收敛器、稳定性和导数接口迁移完成的声明。

包含 `scf/newton.hpp` 后，绑定对象提供 `problem.Stability(options={})` 和
`problem.StableOPT(options={})`。两者使用 backend 最近一次结果和绑定的完整 H，
不隐式执行首次 SCF；结果来自其他模型或 H 参数已经改变时拒绝分析。
沿用原生物理响应及轨道图，NR、X2C、RKB 和 KR 不另建稳定性算法。
宏迭代与试探能量共用 `SCFClassicalEnergy`：显式常数保留，只有 H 包含
`ClampedNucleiEnergy` 才加核排斥；未装饰原生模型保持原有核排斥约定。
`StableOPT` 发布最后已接受的结果，恢复调用前初猜，旧结果保持共享所有权。
显式 `problem.Stability(target)` / `problem.StableOPT(target)` 支持
RHF→UHF、UHF→GHF、RHF→ComplexRHF、ROHF→UHF、KR→X2CHF/DHF。
target 同样由 Method 绑定；源/目标模型的中性算符 identity 必须相等，之后还
检查实际 Mole、AO frame、占据及方法限制。它们可借用不同 H 对象，不能借此
转换不同物理 Hamiltonian。准备时借用 `SCFReferenceModels` 的源、目标模型，
各自的响应、身份和重新 SCF 使用对应模型，未复制稳定化循环。
默认重载选择 RHF spin-breaking 或 real→complex 通道；显式 options 保留原
通道校验，不静默覆盖。KR→4C 保留完整带权模型；旧原生 4C 入口仍从其
backend 类型取得 physical 配置。跨方法释放只在目标接受新解后发布目标，
源状态与旧快照保留；失败保留最后已接受状态并恢复初猜。
这些转换及默认通道选择已由 `SCFReferenceTransitionFor<Source,Target>()`
从 W 的 constraint、标量域和表示推导，不再比较具体方法类名。具备相同
科学契约的用户 CRTP 入口使用同一条嵌入、响应、Stability/StableOPT 路径。
这是静态候选能力，不是实际 H/frame/状态已验证的证书，也不允许逆向投影。
KR 后端声明的 native2C 与目标 RKB 标签不能证明两空间相等；显式 H 的
实际 frame 必须相等，复制不会进行 2C→4C 变换，4C 仍检查 c、相互作用、
SSSS、正能占据和 correction 限制。

闭壳层 spin-breaking 响应、spin-stacked 横向/同自旋虚方向及 restricted
real→complex 轨道图位于 `scf/reference.hpp`。命名类的原 nested policy
名称保留为别名；普通物理响应直接使用对应 reference policy，显式旧
spin-response hook 仍优先。state copy 和 spin stacking 复用同一实现，
数值数据由目标 Mole allocator/budget 分配，拥有独立结果与 ResourceOwner；
准备的 JK/轨道 scratch 仍只在同步 callback 作用域内借用。未增加热路径
分配，也不以此声称完整的 model-selected space/functional/linearization
和版本失效协议已经实现。

内部/外部分析仅覆盖请求的变分域，不代表全局稳定认证。同一 backend 上的
多个绑定共享最近结果，不可并发操作该状态。

可选 OOO/OTR 优化器通过同一个 `problem.RunWithOptimizer(optimizer)` 入口。
`AnalyzeOpenTrustRegionStability(problem,result,options={})` 直接接收绑定，
标量类型由显式 SCFResult 推导并校验，原生显式模板参数调用保持可用。
`problem.WithPhysicalResponse(result,consume,options,limit)` 提供同步物理
response 准备作用域；callback 借用原 backend 的轨道图、响应和剩余预算，
不得保存借用对象。绑定不伪装为轨道策略，不增加 Scalar/chart 别名；KR、
ROHF、外部通道及实际 H 的检查仍由原准备实现完成。OOO 原有 ROHF/KR 限制
保留，OTR/OOO 的第三方内存 reserve 仅是 admission，不是进程堆的硬上限。

原生 KDIIS、AH/CIAH/TRAH 同样经 `problem.RunWithOptimizer(optimizer)` 调用；
SOSCF 仍由 backend 的 `SCFOptions::soscf` 配置，EDIIS/ADIIS 由 `diis` 和
`diis_switch_gradient` 配置。绑定只传递完整 H，原轨道图、物理 Fock、响应与
策略历史归各自的既有求解器管理。能量权重回调使用
`problem.RunWithMixingOptimizer(weights)`，只借用冻结历史的系数目标，不接收
轨道优化问题，也不会被方法持有。无效候选由原 Native simplex 回退；抛出异常
不会替换最近一次结果。显式包含 `utils/mixing_lbfgs.hpp` 后可选 Lite/++，
使用 CMake `mixing_lbfgs` 组件；普通包含不引入 Eigen 或 LBFGS 依赖。
外部 solver 的 Eigen/history 仍是第三方申请，`ControlledBytes()` 只计显式
allocator scratch，不能称整个 SCF 没有动态分配。详见 `docs/solvers.md`。

初猜选择、轨道投影、显式密度和精确 restart 也经同一绑定调用：
`problem.WithInitialGuess(kind_or_orbitals)`、`WithInitialDensity(densities)`、
`WithRestart(snapshot)` 返回廉价绑定副本并配置其引用的 backend，不复制 H 或
产生新的数值 owner。Frame/Identity/Channels/Molecule 查询不 Run 或 I/O，
KR 在首次 Run 前从当前 H 取得 2C/4C frame。投影允许不同基组/H，但精确
restart 要求相同科学身份，二者不可互相替代。

`problem.RunWithJK(prepare)` 和 `RunWithOptimizer(optimizer,prepare)` 复用原生
自定义 JK 扩展，保留完整 H 的 metric/core/常数/identity。NR、2C、KR 的 callback
仍为 `prepare(mol,request,algorithm,context,rhs,consume)`；DHF 为
`prepare(mol,request,algorithm,actual_model,context,rhs,consume)`。DHF 接收当前
带权组合模型，可通过 `actual_model.WithJK(...)` 复用原 RKB plan/workspace。
空间/2C provider 提供未缩放 Coulomb，由已有闭合施加系数一次；RKB provider
提供完整物理 J/K，包含 Coulomb/Gaunt/Breit 权重及 Coulomb staging 级别。
provider 承诺计算该算符，不能静默换成 RI/CD 或省略项。consume 必须在作用域内
同步成功调用恰好一次，不得保存其借用 views；跳过、重复、错误 frame 或异常
不会发布半成品结果。准备和执行仍使用明确的分配来源和调用方工作区。

独立 `WithJK/GetJKInto` 保持原接口，无需创建 Method 或运行 SCF；它们的
operator/request/frame 是显式科学输入。SOMF 的多分量任意收缩不套用实 s8。
实/复数 direct `JKWorkspace` 可额外借用一个本地 `ExecutionContext*`（构造函数
最后参数）；context 必须活到所有 `Compute` 完成，并从宿主线程调用。已有串行
构造保持可用。裸积分重载 `WithJK(..., EinsumExecutionPolicy{threads,
EinsumThreading::kBatch, capabilities})` 为 direct 自动管理该作用域；
`RkbHamiltonian` 重载使用相同的 direct worker 策略，并在准备期合并各物理项的
worker 数值和外部积分内存预算。
RKB 固定收缩表中，J 使用 `D[d,c]`，K 使用 `D[b,c]`；当 `b == d` 时，
准备期只绑定一条共享密度通道，复用已有 RHS 模板核，J/K 结果仍独立计算。
该关系可 `constexpr` 求值，不依赖密度厄米性；混合分量保留两条通道。
每个 worker 的积分引擎、shell block 和 D/J/K 缓冲均在准备期按分子预算预分配，
输出先私有累加再归并，不做逐元素 atomic scatter。准备后的执行不新增
AutoQC 数值分配；BLAS/OpenMP 与 libcint 的外部内存仍单独记录。
direct 累加器在每个执行范围开始时绑定私有 D/J/K 缓冲，并复用已有 RHS 模板
分派；逐 AO 更新不重复计算缓冲区分区。它只借用该 worker 的存储，不增加持久
元数据或可写共享状态，动态 RHS 和一般复数密度仍走同一数学公式。
复数 direct 核跳过积分值恰为零的 AO 累加及其等价项；不使用数值阈值，
不修改积分值，也不改变 provider 调用和逻辑 quartet 计数。实数核通过
`if constexpr` 移除此判断。该值计算优化不宣称支持对这条分支做自动微分。
对于同一 Mole 的原生 libcint spinor Coulomb，direct JK 在准备期建立 O(AO)
的带符号 Kramers partner 映射。LLLL/SSSS 使用八类 shell 变换，SSLL 使用四类；
每个 canonical shell block 只计算一次，再更新不同的等价 shell block。
这是原生 GTO 的时间反演恒等式，AO partner 和 phase 都参与计算；不要求密度
保持 Kramers 对称，不把一般复数 tensor 视为实 s8。固定 shell block 的内部 AO
组合仍完整计算，不重复增加 stabilizer，也不投影或手动置零。
一般 MO/任意复数数组、其他后端、标量导数及 Gaunt/Breit kernels 不套用此归约。
`ForEachIntegralBlock` 仍完整遍历原计划。`JKReport::integral_batches` 计实际
provider 调用批次，`shell_quartets` 计其代表的原计划逻辑 quartet；归约不是筛选。
映射由 workspace allocator 持有并计入预算，生命周期短于该 allocator；各 worker
共享只读映射。数学思路参考 PySCF/ChronusQ 的 shell 归约，独立实现；eT 的私有
Fock 归并和 BAGEL 的分块复用也是性能审计参考，本路径保持精确 direct 积分。

普通 SCF 可用 `mf.WithExecution(ExecutionPolicy{.max_threads = 4,
.mode = ExecutionMode::kOuterParallel}).Run()` 配置同一路径，包括组合 RKB 和
响应计算。默认仍串行；该策略只接受本地串行/外层并行模式，单电子准备与原子
初猜保持宿主串行。每次 Run 在 provider 调用前冻结配置，回调中的配置修改只影响
后续调用。不改变 `Method<H,W,Sym>` 的物理组合。incore 仅并行积分准备，其
einsum 收缩策略保持独立；不承诺改变 incore 收缩的线程数。
`MakeUNOs(problem.Run())` 直接消费已有 SCFResult，保留完整来源 identity 和自有
metric/C/占据；不需要另一套绑定或重跑积分，不能将 UNO 当作新的 SCF 方法。

球平均原子参考同样可以显式接收 `Hamiltonian<Terms...>`：
`MakeAtomicReference(atom,request,h,options,algorithm)` 和
`MakeAtomicDiracReference(atom,populations,request,h,options,algorithm)`。
4C 中性默认占据重载及显式 allocator/context 的 `WithAtomicDiracReference`
也接受 H。复用原径向引擎、分数占据和 JK；不把平均原子重新标成 Slater 参考。
core、耦合权重、常数、能量修正和 owning result 的 identity 来自实际 H。
新组合准备时检查实际 metric/hcore 的球对称、宇称偶径向块；非中心势或度量
拒绝，不静默平均。该检查不增加映射或数值 buffer，也不逐轮扫描。
NR 保持中性原子占据表，RKB 保持显式离子配置、正能支与满径向秩约束；
仍不提供原子 SOSCF 或一般非中心原子求解器。初猜与 AMF 的默认原子准备
各自独立，显式传入的分子 H 不会隐式替换它们的参考或合并缓存。

HDF5 入口显式包含 `scf/checkpoint.hpp`，原 SaveSCFCheckpoint(result,...) 保持。
`LoadSCFCheckpoint(problem,path)` / `LoadSCFOrbitals(problem,path)` 采用完整
绑定模型；无目标的 LoadSCFOrbitals<T>(path) 仍独立发现并拥有源轨道/分子。
schema1/2/3 保持；schema4 保存 native/spin-stacked 的 energy-only 修正及明确
frame（例如 MMF）。普通点群结果使用 schema5，增加 `scf_point_group` uint64
数据集：32 个头字加 `channels*n` 个标签字；截断列填无效标签。双群 schema6
复用该容量，保存 irrep/row/copy/active 与共同 gauge 的定义，明确区分普通标签。
payload 保存
逻辑值而非 C++ 对象或进程 token。总能量、变分能量和修正分别保存。
精确重启必须提供匹配 H 与对称请求；旧 schema 的匹配点群文件仍可读，
但不产生其未保存的标签。轨道加载会核对 C/占据快照和实际群作用；仅密度
重启不额外读取全套 C，也不声称已验证未读取的轨道。随后 Run 重新验证当前
几何、S/h 和密度并生成新描述。跨基组轨道仍是初猜，不能继承源对称性证明。
加载后依然重新构造物理 Fock 和修正，不反序列化任意 C++ Hamiltonian；
调用方须提供匹配的 provider。

```cpp
#include "hamiltonian.hpp"
#include "scf/mean_field.hpp"
#include "wavefunction.hpp"

using Coulomb = autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>;
using Evaluation = autoqc::TermEvaluator<Coulomb,
    std::tuple<autoqc::DeterminantClosure<autoqc::ClosedShell>>,
    std::tuple<autoqc::SpatialAo>>;
// jk: span<const JKOutput<double>>, output: span<const NDArray<double,2>>。
// 这些 views 的科学空间身份由外层已准备的 JK/方法保证。
// Evaluation::AccumulateInto(Coulomb{1.0}, jk, output);
```

## 数值与资源契约

Coulomb/JK 闭合 evaluator 在已有输出上**累加势**，不覆盖 hcore；低层没有额外数值分配。
一体准备 evaluator 则构造实际 metric/hcore，沿用原 provider 的显式准备空间。
调用者提供已有 J/K 和各通道输出，shape、alias、局部 layout、有限 scale
在改写前检查。输入 J/K 对应真实物理密度，不接受按方法任意归一化的半密度。

| 局部 closure | 物理势 |
|---|---|
| ClosedShell、spatial | `scale*(J[D] - K[D]/2)`，D 含 occupation 2 |
| CollinearUnrestricted / HighSpinRohf、spatial | `scale*(J[Da]+J[Db]-K[Dσ])` |
| GeneralSpinor / KramersPaired、native spinor | `scale*(J[D]-K[D])`，一组完整密度 |
| GeneralSpinor、spatial 积分 | 对角 spin block 累加 `scale*(Jaa+Jbb)`，所有 block 减去 `scale*Kστ` |
| SpinPolarized、spatial | `scale*(J[D]-K[D])`，occupation 1 |

交换是 determinant closure 的结果；没有另一个可自由启停的 ExchangeTerm。
scale 是整个正 Coulomb kernel 的物理系数，只施加一次。
这里的 spinor representation 标签描述 native J/K 回调，不决定 KRHF 所选
Hamiltonian 的 2C/4C 分支。KRHF 的完整空间选择仍由显式 Hamiltonian 决定。
proton 的局部 occupation-1 代数可用，不表示 NEO 分子驱动已完成。

GHF 的 spatial JK 按 aa、ab、ba、bb 排列，`kJKChannels=4`，但输出仅一个
完整 spinor 矩阵（`kChannels=1`）。ab/ba 的 J 不进入电荷密度，可以不提供；
四个 K 都必须保留。该低层支持一般复数密度响应，不强制将 off-diagonal
spin coherence 或非 Hermitian 响应置零。

DHF 的 `RkbJKWorkspace` 已按 `RkbHamiltonian` 合并 Coulomb/Gaunt/Breit
物理项及小分量因子。它直接调用 `DeterminantJKClosure<GeneralSpinor,Rkb4C>`
做 J−K，不把总 J/K 冒充一个裸 Coulomb term，也不再次施加 −1/2、光速或
Gaunt 系数。RKB term table、积分、staging、轨道几何及 branch 判据未改写。

RHF/UHF/ROHF 和 native spinor 回调继续调用原 CopyInto 核，保持原来的
加法顺序、RHF 交换系数和 native 单通道 J 计数。新检查与 view 描述符有少量
栈和运行成本；具体测量保存在 `tmp/template-design/mean-field/`，不是加速声明。

## 相对论执行的 reference 边界

`RkbReferenceDriver<Derived, physical, W>` 承担原 DHF 的实际执行：RKB metric、
电子支、分阶段 Coulomb、物理 functional、优化器与 Visscher 能量后处理。
`KramersReferenceDriver<Derived, W>` 承担原 KRHF 的 Hamiltonian 所选物理轨道、
配对 eigensolver 工作区、JK visitor 和响应；2C/4C 仍由显式 Hamiltonian 决定。
两者继续使用同一个 `HartreeFock`/reference/functional 和既有数值核，未增加
数值状态、资源池或另一套迭代算法。`DHF`/`KRHF` 保留为兼容入口。

`DiracCompositionBackend` 不再注册这两个名字，而是检查 reference 的 species、
constraint、determinant closure、标量、表示及静态 Dirac 参数。`Run(model)`
的能力检查和实际 frame/metric/branch/Kramers/预算验证仍然必需；元数据
相容不等于某个分子的时间反演成立。用户 reference 可复用同一执行驱动，
无需改中央类型表，也无需重写 JK、密度、响应或优化器。

默认 RKB 调用也绑定到 `DefaultDiracModel<W,physical>`：core 光速、full/omit
SSSS Coulomb、Gaunt/Breit 和核排斥由静态项组成，实际准备调用组合模型的
`Into`/`WithJK`，不再在 driver 中另建一体积分或默认 JK 分支。旧 identity
兼容留在默认调用入口；模型自身和显式 Hamiltonian 始终编码真实物理参数。
旧 custom-JK 入口收到 `RkbHamiltonian<physical>` 的约定保留，数值核仍由
调用方 provider 提供。默认值绑定只使用小型静态常量和同步借用描述符。

## 多物种的数值边界

`mol/system.hpp` 将 `SpeciesSpec<S>`、`ClassicalSources` 与 `PhysicalSystem`
分开：AO 基组中心、粒子数、质量及经典势源分别声明。质子的粒子数不取自
basis Mole 的电子数，核势通过独立源快照构建，不改写量子核的电荷。
这些描述符借用 Mole/原始选择及其元数据；调用方保证它们存活且不可变。
仅保留基组的 ResourceOwner 不会延长整个 Mole 描述符的寿命。

`SpeciesOneBodyInto` 复用现有 GTO 得到 S 和 `T/m + V`，电子势为负、质子势为正；
仅显式经典源进入 V 和经典核间能。它先暂存 S/h，准备或积分失败不提交正式输出；
scratch 不承诺回滚。`CrossSpeciesIntegralsInto` 复用多输入 shell engine，直接
生成两个独立 AO 空间的正 Coulomb s1 `[ns,ns,nt,nt]`，不复制一份积分引擎。
本边界支持相同 Cartesian 或 spherical 表示的实局部输入。

`scf/product.hpp` 的 `SpeciesDensityView<S>` 保留物种与 AO frame 身份；
`CrossSpeciesCoulombPlan<S,T>` 借用正 ERI，按两个方向计算
`Js[pq]=sum_rs G[pqrs] Dt[sr]` 与 `Jt[rs]=sum_pq G[pqrs] Ds[qp]`。
每个 species 的自旋通道先求和，异物种间没有交换。配套 term evaluator
以 `scale*qs*qt` 累加到各物种的 Fock；`scale` 为正核的额外强度，电荷积
单独施加一次。`Energy` 返回未乘电荷/scale 的 `Tr(Ds Js)`，跨物种能只计一次。
同种 J/K 仍使用原 `JKPlan` 与相同 determinant closure。

`ProductReference` 递归展开局部 reference，组合其 closure；同种重复 sector
在编译期拒绝，UHF 的两个自旋通道属于同一个电子 sector。相同 AO 长度
不能代替物种/空间身份。数值变化每次显式读取，不按 density 指针缓存。

跨物种收缩准备不分配数值缓存，执行仅使用 caller-owned 输出和
`(ns²+nt²)*sizeof(double)` scratch。输出、输入、workspace 及描述符的 alias
在写出前拒绝。GTO 准备 metadata 为显式预算约束的 O(product of shell counts)，
分批 scratch 有界；这是 incore 准备路径，不是大体系 direct/out-of-core 保证。
总数值/metadata 分配有显式 allocator；第三方 optimizer、BLAS 和诊断内存另计。
BLAS 能力快照限制线程，已在 OpenMP team 内执行时不再创建 team；独立输出/
workspace 的并发受 backend concurrent_calls 能力约束。

解析高斯、批边界、错 frame、alias、预算及双向响应有单元测试；真实基组的独立
比较保存在 `tmp/template-design/multispecies/`。这部分完成实际 core/ERI/J/Fock
数值基础，不代表耦合 NEO 收敛、Product 的高层 Method binding 或 PF 已通过。
两组 PB4-D core-density 对照的矩阵误差通过，但总能差为 3.777e-10/2.543e-10 Eh，
超过冻结的 1e-10 门槛；metric 条件数约 4.923e5，原有 s8 J/K 累加存在放大的
舍入误差。这项能量 gate 保持失败，未修改精度、输入或阈值来宣称阶段达标。

## 尚待迁移

任意旋转轴/一般工作群与完整 branch-aware Dirac minimax 优化、更广体系的 X2C/收敛器交叉验收、任意复数 spatial
一体算符及完整 prepare/失效协议尚未完成。全部 SCF 配套能力的完整迁移、约束与
对称性绑定将继续迁入同一局部边界。各既有方法仍可按原入口
使用；完整迁移还包括 SCF 配套算法及规定的 NEO/PF/CASCI 阶段，当前不宣称这些
阶段通过。


当前 stability 已按实际 W/chart 报告所选空间/spin/TR 约束、精确/近似/
caller-defined/Jacobian 类型，默认 RKB 冻结电子域保持不变。显式完整 Dirac
响应实际增加海态旋转并复用物理 JK/Hessian/Davidson；它只是 minimax 驻点
诊断，不是完整分支优化器。低层回调与 Linearization 使用原显式资源与
生命周期，Jacobian 不可送入 Hermitian 稳定性求解，近似 Hessian 不给出精确
稳定结论。可选 OTR 默认域使用同一报告契约，完整 Dirac 域暂拒绝。

KDIIS 已消费实际 multiplet/TR chart，仍调用原 utils KDIIS 拟合和同一个
指数旋转内核；不按 RHF/DHF/KR 名称复制优化器。梯度、曲率、生成元映射与
metadata/历史失效均由同一工作区协调。零旋转梯度在既有 chart 内直接归约，
没有新增公共求解器或生产文件。默认独立/旧 KR 公式保留；其余未完成迁移
继续见上述清单，不能以 KDIIS 接入冒充完整收敛模块迁移。


SMH 也已消费同一个实际 multiplet/TR chart。driver 由 orbital policy
选择 chart，微核保留原 OAO/物理 anchor 代数，只将 Jacobi 坐标展开为
受约束的成员旋转。metadata 在显式准备预算内持有，低层五参数入口保留；
双群路径要求额外传入 orbital policy。严格检查模型本身的 Schur/TR，
避免不相容势在 anchor 相减时抵消而逃过预检。微步完成后才发布 C/D，
下一次精确 Fock 负责物理收敛。此增量不扩大完整 minimax 或外部优化器范围。


OTR 的算法与物理 response 原本已分离，本次修正 conversion/space 策略
使它真正消费 chart 的实维数，避免给实 multiplet/TR 坐标增添虚零模。
稳定性与优化仍共享原 Fortran provider 和原提交/回退逻辑。完整 chart
metadata 由 response 的 `ValidateStorage` 在所有相关输入/输出边界检查。
OOO 当前 adapter 的独立矩阵能力与受约束 chart 不等价；保留原合法
C0 路径，对未实现的 lift 明确拒绝，不引入第二套轨道算法。


轨道优化后的验证保留现有两次 fresh-Fock 检查。在已完成真实物理算符
的轨道规范化、能量/梯度/正交性/电子数合格而密度变化单独抖动的情形，
保留同一 C/D 重建物理 Fock，再按原完整收敛条件判断；检查失败即继续
原迭代。容差、精度及 TR 域不变，普通无 orbital-step 的 DIIS 路径不变。
普通和旧 KR chart 也提供只读、仅限 lvalue 的 `Storage()`，因此
response 与既有 KDIIS 预检能检查占据、完整 pair、排序等全部内置 metadata。

X2C 的 SAP/SNSO/AMF/MP/MMF 现通过既有 `OneBody` evaluator 参与 H/W/S
组合，无新 dispatcher。MMF/MP 的同步 `VisitSymmetrySources` 经 composed
model 转发给准备阶段；实际冻结密度与 LL/LS 解耦块须满足所选群/TR。
此检查不改变原 provider 数值核、内存所有权和 NoSym 执行。


## 原生 spinor 裸 Coulomb 的局部基变换

`JKWorkspace<std::complex<double>>` 的 direct 单密度/native-order/libcint 裸 Coulomb
可在准备期选择实球谐路径：完整 κ=0 基的已知变换 `U` 满足
`D_unc = U D_native U†`，四个自旋块交给既有实积分、复密度的固定 4-RHS JK。
`J_unc = diag(J[Daa+Dbb], J[Daa+Dbb])`，`K_unc[σ,τ] = K[Dστ]`；
再用 `U† F_unc U` 返回原生 frame。一般复数/非 Hermitian 密度及全部 off-diagonal
spin K 都保留，不用实数 s8 关系描述原生复积分，不做投影或修改物理 Hamiltonian。

当前选择范围为 binary64、非导数、outer Schwarz=0、原生维数至少24，
且每个实际 worker 至少有一个实球谐 AO；需要借用显式本地 context。
较小/过度并行问题、多密度、pair-exchange、in-core、SSLL/SSSS、Gaunt/Breit
沿用原路径。该门槛按当前1/4/16线程测试校准，不保证任意形状都有加速。
四自旋通道的模板数固定；角动量变换及完整 AO 映射只准备一次，热循环不解释群或角动量。

变换使用 O(n²) 的 U 和预分配矩阵，不隐式恢复四阶 ERI。原生 worker/engine
保留供完整 `ForEachIntegralBlock` 和预算不足回退；新增实数 plan、worker、
控制块和矩阵均由原 allocator/budget 计费，Compute 不新增显式数值分配。
`ExternalPayloadBytes(plan,context)` 对候选保守预留第二个 CINT optimizer，
实例查询报告实际选择的外部容量；受控计数不包含第三方 BLAS/OpenMP 内部申请。
本地 Matmul 使用既有 BLAS 和恢复式局部线程限制；没有新线程池、MPI 或公开策略开关。
Frame、AO 顺序、完整 raw visitor、输出绑定及物理 response 的具体类型保持原契约。


## RKB 的 SSLL/LLSS 联合收缩

Direct 的两项共用原始 SSLL kernel，但使用不同密度块与自由指标顺序；
现在一次 canonical 积分遍历同时更新两个私有 J/K，随后按原有物理系数合并。
这不假定 SSLL 具有 pair-exchange 对称性，也不要求密度 Hermitian。
联合路径及交换方向使用模板分派；普通 JK 通过 `if constexpr` 消除联合分支，
固定 RHS 沿用现有模板循环，更多 RHS 保留有界的运行期循环。

已有 worker、数值 scratch 和输出所有权保留，新增密度描述符计入原预算；
Compute 不申请新的 AutoQC 内存，未缓存随迭代变化的密度或数值结果。
逻辑 quartet 数仍包含两项，`integral_batches` 只报告实际 provider 调用。
In-core 以及公开的原始积分 visitor 保持原语义。
混合分量仍计算部分未消费的 J/K 通道；只有测量证明值得时才进一步专门化。


## 实数 Coulomb 的完整轨道分派

Direct 收缩在每个壳层块入口检查：两个 pair 内的 shell 均不同，且两个
pair 不相同。此时全部 AO 都有八个不同的置换像，可调用模板固定的完整
轨道核，消除逐 AO 的重复指标判断；退化块保留原有规范域与重数规则。
该判断不要求密度对称，兼容实/复密度、Cartesian/spherical AO 和现有 RHS
分派。不改变积分筛选、精度或收敛阈值，不增加 metadata、数值 workspace
或执行期分配；原生复积分的 Kramers 路径与 in-core 核保持原有规则。


显式声明为 Hermitian 的实数密度，在实 Coulomb direct 的 1/2 RHS 路径使用
固定模板核：只累计一组互为转置的 K 贡献，worker 归并后合并非对角项。
相同 pair 和对角位置分别保留正确重数，不通过除二或投影修正输入。
混合标签、一般/复数密度及其他 RHS 数沿用通用路径；单独 J、输出累加和
资源预检语义不变。不增加工作区、缓存、数值筛选或执行期受控分配。
验证和配对测量见 `tmp/perf/scf-20261102/direct-block/`。


### InCore S8 的本地并行收缩

实 Coulomb S8、1–4 组密度、串行 einsum 策略的 fused 收缩，在借用的本地
`ExecutionContext` 选择 outer parallel 且 AO 数至少 24 时，复用现有 worker
私有 D/J/K；默认 HF 的本地 context 可直接使用。小问题及未提供该 context
的串行调用保留原 fused 核；其他显式 einsum/BLAS 调度与多 RHS 路径保持原策略。
固定 RHS 使用模板特化，但不由尺寸推断密度的 Hermitian 性质。

每个任务处理八个 canonical pair 行，整数反解只在任务入口进行；所有 scatter
仅写私有缓冲，最后归并 J/K 并镜像 J，无逐元素 atomic 或完整索引表。
准备期计入每个附加 worker 的 metadata 和 `3*nao*nao*rhs*sizeof(T)` 容量；
执行期不再申请受控内存。context/plan/workspace 生命周期及宿主线程限制沿用
现有规则，已有 OMP team 内的并行调用在写出前拒绝。

通用实/复密度、负 stride/共轭读取、单独 J/K、assign/accumulate 都保留。
并行归并允许通常的浮点求和次序差异。总峰值可能仍由先前积分生成阶段决定，
不能据此省略新 worker 的常驻容量，也不能把受控零新增分配称为进程零 malloc。
本轮固定工具链、独立 oracle、预算、误差和 before/after 记录位于
`tmp/perf/scf-20261102/incore-omp/`；匹配 PySCF InCore 仍较快，不宣称通用领先。


并行 S8 的 canonical 行还按结构区分内部与边界：当 p>q 时，对每个
r<=p，令 last=(r==p?q:r)，s<last 保证两个 pair 都不含对角且彼此不同。
该内部区间复用编译期完整八重轨道的累加器；s==last 和 p==q 保留通用规则。
不同 pair 之间存在重复指标仍可满足此条件；不要求四个 AO 全不同。
存储代表、求和项、遍历顺序和密度语义保持原样，未隐含乘二或 Hermitian 投影。
此项只消除结构判断，不新增 SIMD/内存/调度设施；误差、资源和性能证据见
tmp/perf/scf-20261102/incore-orbit/。


### 有界的连续行 S8 内核

实积分、实密度、单 RHS 的并行 S8 内部区间使用现有 worker 的 block 缓冲，
准备期为每个 worker（含主 worker）计入额外两张 nao² double 矩阵：
每次执行重新转置当前密度，并把跨行 K 更新先累加到转置布局，结束后归并。
不存在按指针复用数值缓存或 Hermitian 假设；通用边界仍由原轨道累加器处理。
完整向量批次用现有 xsimd，尾部标量处理；不增加 ISA 参数或每元素 CPU 检测。
向量归约允许通常的浮点求和次序差异，不提供跨线程/ISA 的 bitwise 保证。

准备期在基础工作区预算之外检查这两张矩阵的总容量。容量不足就保持 block
为空，执行原 S8 核；基础工作区不足仍在分配前拒绝。执行期不扩容或切换
allocator，所有 block 区域沿用 alias 检查。复数、多 RHS、串行、非 S8 与
显式 einsum 策略保留原路径。整体峰值若由积分生成决定，并不表示新增
常驻容量为零；须单独报告 worker 容量和进程 RSS。

独立 oracle、预算边界、误差、SIMD 采样及有利/不利性能记录位于
tmp/perf/scf-20261102/incore-row/；本轮没有更换 SIMD 库或宣称已全面超过 PySCF。

上述选择依据 plan 声明的预算；底层 allocator 仍可因自身上限或资源占用拒绝
实际分配。此类失败仍报告给调用者，不捕获后偷偷改用其他 allocator。


### InCore ERI 的写入前分配

JKPlan 的 InCore payload 复用 Buffer::CreateForOverwrite；整体 GtoPlan::Into
赋值完成后才发布只读积分视图。不再预先对实 ERI 做一次全量 value-initialize，
全局 GtoAllocate 及其他需要零初值的累加工作区保持原行为。存储容量、
allocator、预算、异常和同步寿命规则不变；分配失败仍抛 std::bad_alloc。

写入覆盖依据实际全量计划：S1 写完整轨道、S4 写两侧 pair，S8 写每个 canonical
代表；零块显式写零，MD 外层 Schwarz 筛选先清空未访问区域。复数的非平凡
默认构造仍按原规则初始化。NaN 预填输出、独立 dense 索引、空/单 AO/奇数 AO、
筛选与分配失败测试见 tmp/perf/scf-20261102/incore-overwrite/。
此优化允许首次物理页触碰发生在并行写入阶段，不宣称减少容量或必然降低 RSS。
