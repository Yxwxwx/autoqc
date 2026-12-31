# Mole 与 Basis：不可变定义、AO 布局和 SDK

`mol/mole_builder.hpp` 提供普通 C++ 的 fluent 入口，直接包含所需模块即可。
完整示例位于 [examples/01_mole_constexpr.cpp](../examples/01_mole_constexpr.cpp)。`Mole` 保存不可变的科学定义，
不拥有 MPI 状态、积分 scratch 或完整 ERI 张量。

`Mole::Create()` 返回按原子数增长的值类型描述，不预留巨大固定容量，也不分配堆
内存。显式 `constexpr` 配合 `static_assert` 才保证编译期求值；直接 `.Build()` 的
链式写法也可使用，执行时不会被宣称必然常量求值。

- 默认长度单位为 Angstrom，电荷为零，普通原子为点核；`.Bohr()` / `.Angstrom()`
  选择输入单位，内部及 `View().centers` 始终使用 Bohr。
- `.Atom("O", x, y, z)` 同时设置基组元素和正常核电荷；`.GhostAtom(...)` 保留基组
  元素并设核电荷零。`.Nucleus(index, NuclearModel::kGaussian, zeta)` 选择高斯核，
  `zeta` 用 Bohr^-2；`.Charge(...)` 设置总电荷。
- `.Basis("cc-pvdz")` 使用安装快照中该名字的最高版本，`.Basis("cc-pvdz", 1)`
  显式指定版本。名字忽略 ASCII 大小写，不查询远端最新版本。
- `.BasisForAtom(2, "sto-3g")` 覆盖指定中心。覆盖优先于全局默认，后续 `.Basis()`
  不会清除覆盖。水分子的这一混合分配有 20 个 spherical AO。
- `.NumAtoms()`、`.NumShells()`、`.NumAOs(AoRepresentation::...)` 返回普通尺寸。
  `.ShellAOs(shell, representation)` 给出半开 AO 范围 `{begin, end}`。这些静态查询
  复用低层的角动量计数规则，无文件 I/O、动态哈希表或 MPI。

cc-pVDZ 水分子的 spherical shell offsets 是 `{0,3,9,14,16,19,21,24}`；
Cartesian / spherical / 完整 spinor AO 数分别是 25 / 24 / 48。

```cpp
constexpr auto mixed = autoqc::Mole::Create()
    .Atom("O", 0, 0, 0).Atom("H", 0, .757, .587).Atom("H", 0, -.757, .587)
    .BasisForAtom(2, "sto-3g").Basis("cc-pvdz", 1);
constexpr auto plan = mixed.Prepare();
static_assert(plan.NumAOs(autoqc::AoRepresentation::kSpherical) == 20);
static_assert(plan.CompiledBytes() > 0);
static_assert(plan.PeakBytes() <= mixed.MaxMemoryBytes());
const auto mol = plan.Build();
```

SDK 为每套目录基组保存分元素的壳顺序、径向和 AO 偏移、归一化系数。
基组分配完整后，`constexpr` 规格可直接记录布局计数和电子数。上例的计划还冻结
中心分配、Bohr 坐标和容量。`Build()` 在运行时核对额度、创建 owner，用各中心的
起始偏移组装 AO 映射。它借用已编译的只读数组，无需打开或解析基组文件。
`DHF(spec)` 可直接使用规格，`DHF(plan)` 可复用显式计划。

`ResidentBytes()` 和 `PeakBytes()` 都已包含 `CompiledBytes()`。这些静态数组计入分子和
进程的可用容量，既不重复分配，也不计入分配器的 `LiveBytes()`。多个独立 Build 共享
同一组静态地址，各自保守预留容量。同一分子的几何快照复用原有预留。

`.BasisFile(path)` 在 Build 的准备期解析自定义 NWChem 文件；这条路径不提供
编译期 AO 查询。高级开发者也可 `.Basis(BasisView)` 或逐中心传入 BasisView，Build
会验证并克隆数值数据。文件名和输入视图须存活到 Build 完成；返回的 Mole 不借用它们。
自定义静态注册仍使用原有 `autoqc_add_basis(FILE|BUNDLE ... SYMBOL ...)`，详见
下文的静态基组注册。没有新增基组解析规则。

`mol.WithGeometry(new_centers, unit)` 无需 allocator，返回新的不可变 Mole，保留
基组和布局身份，更新几何/核模型相关身份。原 Mole 析构后，新对象仍有效。
`mol.View()` 始终借用当前 Mole，不能存活到 owner 析构之后；不执行通信或收集。
低层带 allocator 的构造/WithGeometry 接口继续保留原来的借用契约。

## 分子内存预算

```cpp
constexpr auto spec = autoqc::Mole::Create().MaxMemory(4000)
    .Atom("H", 0, 0, 0).Atom("H", 0, 0, .74).Basis("sto-3g");
static_assert(spec.MaxMemoryBytes() == 4000000000ULL);
const auto mol = spec.Build();
```

`MaxMemory(MB)` 是可 constexpr 求值的整数 MB 配置（1 MB = 1,000,000 bytes），
默认 4000 MB，与 PySCF 的默认单位和数值相同；溢出拒绝，零预算不能 Build。
它随 Atom/Basis/WithGeometry 保留，但不进入几何、基组或积分科学身份。
`mol.MaxMemory()` / `MaxMemoryBytes()` 和 `mol.View().max_memory` 可供准备期查询。
`mol.LocalResourceBytes()` 查询 descriptor-local 资源中的实时 payload；
对于 owning Mole，这是该描述符的元数据。其数值派生分配通过共享
ResourceOwner 计费，不包含在此数值内；低层 borrowed Mole 的 allocator
仍指向本地资源。这个查询不表示共享基组、allocator backing 或进程 RSS。

Build 的基组解析、数值 payload 和元数据使用同一个分子预算；后续方法必须使用
`mol.GetAllocator()`，准备期还须将已存活输入/输出、全部 worker、scratch 和已知
第三方 payload 一并计费。GetAllocator 不预分配全部额度。普通方法自动继承该预算，
不能另取 SystemAllocator 绕过它。底层显式 allocator 接口仍由调用方负责资源来源。

同一 Mole 的几何快照共享预算和基组；独立 Build 各有预算，同时服从现有进程级
`AUTOQC_MEMORY` 上限（默认 256 MiB）。所以允许的容量受两级预算共同限制；需要更大
计算时同时设置进程额度。owner/control-block 的启动分配计入进程预算；HDF5、BLAS
及第三方库不受控的内部内存另报，不将此限额宣传为进程 RSS 硬上限。

持久结果若超过 Mole 的寿命，须同时保留 `mol.ResourceOwner()` 和分配所得 buffer；
低层借用构造没有 owner，其派生分配必须在 Mole 析构前释放。
完整分子 HDF5/MPI 输入 schema 2 保存该设置，旧 schema 1 读取时采用默认值。

## 基组目录和身份

构建 SDK 时，`autoqc_basis_codegen` 用同一个 NWChem 解析器生成目录和只读数值。
每个受支持版本独立编译为静态库的一个成员，含 `constexpr` 壳层、指数、收缩系数和身份。
浮点字面量使用十六进制，保留 binary64 位模式。链接 `autoqc::sdk` 即可，用户的翻译单元
只需目录和数据声明。命名基组的维数、布局和容量可用于 `static_assert`，具体浮点数组在
SDK 的翻译单元中定义。MINAO 和 AVAS 复用已编译的 ANO-RCC，SAP 使用已编译的拟合势。

运行期构造的规格仍按头文件相对路径读取所选版本，核对源文本、数值、布局摘要和
AO 表示。安装目录保留原始文件及 `catalog.json`。修改原始文件不影响已绑定的静态数据，
更新内置基组需要重新构建 SDK 和用户程序。显式自定义文件仍用 `BasisFile`。

本地快照共 924 个版本，815 个受支持，109 个保留拒绝原因。默认版本不受支持时直接
报错，即使存在可用旧版本。目录核验只保证本地快照一致性。

## 低层接口与静态注册

`BasisData::ParseNwchem(text, source, allocator)` 生成拥有数值存储的 basis；
`BasisView` 借用 shell、指数和 contraction-major 系数。源文本身份、数值身份和布局身份
分别记录，不能只按 AO 数判断两套基组相同。`BasisData::Uncontract` 返回新的去收缩数据。

CMake 可在构建期生成 constexpr manifest 和独立数值 payload：

```cmake
autoqc_add_basis(water_basis FILE "${CMAKE_SOURCE_DIR}/basis/cc-pvdz.1.nw"
                 SYMBOL WaterBasis)
target_link_libraries(your_program PRIVATE autoqc::mole water_basis)
```

`FILE` 接收本地 NWChem 文本；`BUNDLE` 接收含 lock/provenance 的目录，两者互斥。
`UNCONTRACT` 显式生成去收缩版本。交叉编译需要指定 host 上的 `AUTOQC_BASIS_CODEGEN`。
目录测试直接使用仓库 `basis/`，无重复单测夹具。

低层 `Mole(assignments, bases, nuclei, charge, unit, allocator)` 将数据组成 AO 布局。
带 allocator 的低层接口保留借用约束；fluent Build 则克隆自定义输入并持有默认资源 lease。
`MoleInput` 提供显式完整输入广播及 HDF5 恢复，恢复后拥有指数、系数、几何与身份数据，
来源对象或文件消失后仍有效。普通 shape/AO 查询无 I/O、无 collective。

## 原生编译入口

`src/main.cpp` 实现安装后的 `autoqc` 命令，用户程序仍是普通 C++23 源码：

```sh
autoqc build h2o.cpp
autoqc run h2o.cpp --memory 2GiB --threads 8
```

build 不执行用户程序，run 在编译成功后执行一次并传播退出码、标准输入输出及信号。
缓存由 CMake 和编译器依赖机制验证；`AUTOQC_CACHE_DIR` 可指定可写位置。
SDK、目录生成和命令行入口不依赖 Python。资源预算及冻结语义见 [allocator](allocator.md)。

数值 SDK 默认在安装时准备 Clang PCH，并预编译默认 RHF/UHF 的本地和 collective
`Run` 入口；分子、基组的 constexpr 接口与自定义 H/W/S 模板边界不变。
`autoqc build/run` 自动调用 `autoqc_precompile_target(program)` 复用它们；普通 CMake
消费者也可在链接 `autoqc::sdk`、`autoqc::native`、`autoqc::gto` 后调用该函数。
`AUTOQC_BUILD_PCH` / `AUTOQC_BUILD_PRECOMPILED_SCF` 控制 SDK 的构建与安装成本。
消费者可用 CMake 选项或 CLI 环境变量 `AUTOQC_USE_PCH=OFF`、
`AUTOQC_USE_PRECOMPILED_SCF=OFF` 独立关闭两项。

两项加速仅用于相同编译器、全局编译选项和构建类型；迁移安装前缀后均自动停用，
避免预编译实现保留旧基组路径。重新安装可在新前缀生成加速文件。
有额外 target 编译选项，或在源码包含头文件前设置配置宏的输入，应关闭 PCH；更改影响
ABI/实现的宏时同时关闭预编译 SCF。未预编译的 Hamiltonian/方法继续正常实例化。
PCH 不支持交叉编译或多配置生成器；不兼容时保留普通头文件路径。
支持内容校验的 Clang 在生成和使用 PCH 时都启用该选项。节点间头文件时间戳
不同时，内容一致仍可复用。若依赖内容已变，需重建 SDK 或关闭 PCH 后重新配置。


综合测试见 `unit_test/mol/mole_test.cpp`，覆盖解析、constexpr 布局、fluent/低层构建、
单位、混合基组、ghost/Gaussian 核、输入所有权、失败释放及可选积分后端。

## 原子最小参考

`mol/atomic.hpp` 的 `WithMinimalAtomicReference` 为 MINAO 初猜和轨道目标选择共享
目录校验后的 ANO 最小收缩，不修改分子或调用原子 SCF。输入中心索引须严格递增；
callback 收到临时 source、local-to-parent 中心映射、临时 allocator 和剩余预算。
source/allocator 只在 callback 内有效，不能返回借用它们的视图或 owning buffer；
需要保留的结果通过父 Mole allocator/owner 创建。默认参考按基组元素建立，
ghost 仍可提供目标 AO；真实原子电子占据由上层初猜/原子方法单独决定。

`CenterId` 是带分子科学 snapshot 身份的中心标识，不等同于核源或原子电子态。
中心/片段接口见下节；独立核源和 ECP 模型仍需后续补齐。
数值原子子空间和使用方式见 [SCF 的原子参考价空间](scf.md#原子参考价空间)。

## 中心、原子、壳层和片段

SDK 的 `mol/selection.hpp` 区分 `CenterId`、`AtomId`、`NuclearSourceId`、
`BasisShellId`；它们不可隐式互换，绑定分子科学 snapshot 的 state hash 和位置。
几何、核模型、电荷或基组改变后须重新取 ID 或显式映射。shell ID 是分子壳实例，
不是基组文件中的 radial template 下标。当前 Mole 的核仍与基函数中心关联：
这些类型并未增加独立外部核源或 ECP。

- `SelectCenters(mol,"O")` 按基组元素选中心，包含 ghost；
  `SelectAtoms` / `SelectNuclearSources` 按当前非零核电荷选真实核关联项。
  `SelectCenters(mol, atoms)` 显式转为基函数中心，不能将原子选择自动当作核势算符。
- `SelectCenters(mol,{id2,id0})` 保留请求顺序，重复、越界和过期 ID 拒绝。
  同样可用 `AtomSelection` / `NuclearSourceSelection` / `BasisShellSelection`
  的带 Mole 构造显式 ID 列表；`SelectShells(mol,centers)` 按该顺序展开壳。
- 选择结果拥有紧凑下标与分子资源 owner；借出 `Indices()` 不拥有结果。
  `.Clone(mol)` 显式复制到相同科学定义的分子资源。低层 borrowed Mole 仍须
  比其派生分配活得更久；不能自动检测任意 raw view 的悬空访问。
- `BuildAtomicProblem(mol,CenterId/AtomId,charge)` 校验域后复用原接口。
  ghost 可以作为中心构造零电子基组问题，不能冒充 AtomId。

片段必须显式给出电荷、参考 `spin=Nalpha-Nbeta` 和核策略：

```cpp
#include "mol/selection.hpp"
#include "scf/uhf.hpp"

const auto mol = autoqc::Mole::Create()
    .Atom("O",0,0,0).Atom("H",0,-1.43,1.1).Atom("H",0,1.43,1.1)
    .Bohr().Basis("sto-3g").MaxMemory(32).Build();
const auto oxygen = autoqc::SelectAtoms(mol,"O");
const auto fragment = autoqc::MakeFragment(mol, oxygen,
    {0,2,autoqc::FragmentNuclei::kSelectedOnly});
const auto result = autoqc::UHF(fragment.Molecule())
    .WithSpin(fragment.Spin()).Run();
```

`kSelectedOnly` 只保留选中中心，按请求顺序复制基组附着、坐标和核模型。
`kGhostEnvironment` 保留父体系全部基函数中心及原顺序，将未选中核的电荷置零，
保留选中核的 point/Gaussian 模型。父分子不修改，父电荷不会被偷偷继承。
核策略只改变该片段的定义，不是对完整父核势矩阵取子块。空 selected-only 因
空 Mole 尚不支持而拒绝；空 ghost-environment 可以定义无真实核的 basis-only 对象。

`MoleFragment` 拥有父/子 snapshot、选择、local-center-to-parent 映射和电子分配。
`Electrons()` 返回 alpha/beta；`Spin()` 支持正负值并检查电子数的范围/奇偶性，
不将它误称为总 S² 或相对论好量子数。`Identity()` 包含子分子与该参考 spin；
`ParentCenters()` / `ParentCenter(child_id)` 明确回到父域。来源对象销毁后结果仍有效。
`Molecule()` 借用该片段，不能从临时片段取出；SCF 接收它后沿用现有结果所有权。
元数据、临时定义和映射均通过父 Mole 资源分配，继续受分子/process 预算约束。

## 本地 AO 注入与置换

`SelectAOs(mol,centers_or_shells,representation)` 展开选中的 native AO；也可显式传
`AOIndex` 列表，支持分量选择与任意重排。`MakeAOIndex` 绑定的是 AOFrame，
它与包含电子/核定义的分子 state hash 不同：仅改变核势不一定改变 AO 基函数空间。
`LabelAO` 给出中心、分子壳、收缩列、l 和 native 角分量，不从任意收缩列推断主量子数。
当前支持 native Cartesian/spherical/spinor；不隐式解释 spin-stacked/RKB/no-pair 空间。

`AOSelection` 保存 `ParentFrame()` / `LocalFrame()` 和 local-to-parent 下标；
普通子集有独立顺序身份，`fragment.AOs(rep)` 则绑定真正的子 Mole frame。
下面四个同步、无分配 Into 操作使用调用方输出：

- `GatherRowsInto(parent_frame,parent,local)` 取系数等矩阵的 AO 行；
  `EmbedRowsInto(local_frame,local,parent)` 先清零父输出再回填选中行。
- `GatherMatrixInto(parent_frame,parent,local)` 在两个 AO 轴上取子矩阵；
  `EmbedMatrixInto(local_frame,local,parent)` 清零并在两个轴上回填。

支持负 stride、复共轭输入和非连续输出；拒绝别名、可写共轭输出、错误 frame/shape，
可预检错误不写输出。row 操作保持列空间不变；matrix 操作的两个轴属于同一 AO 域。
它们是基函数注入/置换，**不是 S-metric 正交投影**，也不负责跨基组或几何投影、
Cartesian/spherical 转换、通信或 HDF5 I/O。核势和 Hamiltonian 必须按子定义重新构造；
即使 ghost-environment 的 AOFrame 与父体系相同，也不能据此认定两者核势相同。

## 核源与 floating basis 的独立位置

`Nucleus(symbol,x,y,z)` 添加带完整核电荷、没有 AO 的物理核源；
`GhostAtom(symbol,x,y,z)` 添加零核电荷的基组中心。普通 `Atom` 同时拥有两者。
既有中心也可显式 `.NoBasis(index)`，之后 `BasisForAtom(index,...)` 可重新绑定基组。
未选择基组的普通 Atom 仍报错，不会被自动解释成无 AO 核源。

```cpp
constexpr auto spec = autoqc::Mole::Create()
    .Nucleus("H", 0, 0, 0).Nucleus("H", 0, 0, .74)
    .GhostAtom("H", 0, 0, -.15).GhostAtom("H", 0, 0, .89)
    .Basis("sto-3g", 0).MaxMemory(128);
static_assert(spec.NumAOs(autoqc::AoRepresentation::kSpherical) == 2);
auto mol = spec.Build();
```

所有位置沿用 Angstrom/Bohr 规则，核模型仍通过
`.Nucleus(index,NuclearModel::kGaussian,zeta)` 设置。电子数与核间排斥只由物理
核电荷决定。`NumAtoms()` 保留既有含 ghost 的中心条目计数；上例为 4，AO 为 2。
带电无 AO 中心有 AtomId/NuclearSourceId，选择其 AO 得到空集；floating center
有 CenterId/AO，不能当作核源。fragment、snapshot、原子定义和选择保持这些角色，
不为无 AO 核源猜测一个参考基组。纯核定义（零 AO）可保存和查询；SCF 在积分前拒绝。

`CenterBasis::HasBasis()` 与显式 `kNoBasis` 区分无 AO 和无效槽号；描述符尺寸不增加。
已有有基组分子的布局/科学哈希规则保持不变。移动无 AO 核源会更新 Mole state，
但不改变 AOFrame；移动 floating basis 会改变 AOFrame。数值密度仍须携带正确 frame，
完整 restart 必须匹配 Hamiltonian/科学身份。

含无 AO 中心的完整分子输入使用 schema 3，槽号以跨平台 UINT64_MAX 标记；
允许零个已存基组的纯核定义。普通写入保留 schema 2，读取兼容 schema 1/2；
旧 schema 中的非法槽号不因新增角色而被接受。HDF5/MPI 编码共享同一显式 payload，
资源仍由 Mole/调用方提供；本轮 MPI 多节点未验证。

这不实现 ECP 的非局域算符。MINAO 的独立原子基投影、SAP 与 core 可以用于此类
floating 布局；依赖同中心原子 HF 基组的 atom/Hückel 以及当前 AMF/corr 原子参考
需显式有效基组，否则拒绝，不以空块或邻近中心的基组替代。
