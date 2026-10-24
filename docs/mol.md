# Mole 与 Basis：不可变定义、AO 布局和 SDK

`mol/mole_builder.hpp` 提供普通 C++ 的 fluent 入口，直接包含所需模块即可。
完整示例位于 [examples/mole.cpp](../examples/mole.cpp)。`Mole` 保存不可变的科学定义，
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
static_assert(mixed.NumAOs(autoqc::AoRepresentation::kSpherical) == 20);
const auto mol = mixed.Build();
```

`.BasisFile(path)` 在 Build 的准备期解析自定义 NWChem 文件；这条路径不提供
编译期 AO 查询。高级开发者也可 `.Basis(BasisView)` 或逐中心传入 BasisView，Build
会验证并克隆数值数据。文件名和输入视图须存活到 Build 完成；返回的 Mole 不借用它们。
自定义静态注册仍使用原有 `autoqc_add_basis(FILE|BUNDLE ... SYMBOL ...)`，详见
下文的静态基组注册。没有新增基组解析规则。

`mol.WithGeometry(new_centers, unit)` 无需 allocator，返回新的不可变 Mole，保留
基组和布局身份，更新几何/核模型相关身份。原 Mole 析构后，新对象仍有效。
`mol.View()` 始终借用当前 Mole，不能存活到 owner 析构之后；不执行通信或收集。
低层带 allocator 的构造/WithGeometry 接口继续保留原来的借用契约。

## 基组目录和身份

打包时用同一个 C++ parser/canonicalizer 读取 `basis/*.版本.nw`，生成紧凑的 constexpr
名字/版本索引、元素索引、去重 shell topology 和身份摘要。指数及收缩系数不进入公共
头文件，也不强制链接全库数值 payload。安装目录保留原始文件及 `catalog.json` 的
SHA-256 快照，运行期仅解析本次选中的文件，每个 Build 内相同选择只加载一次。
当前未保留跨 Build 的数值缓存；反复改几何可复用现有 Mole 的 WithGeometry。

当前本地目录有 924 个版本，815 个由现有解析器完整支持，109 个保留拒绝原因。
ECP/REL 等未支持内容不会被静默丢弃。默认版本若不受支持会明确拒绝，不自动退到
旧版本。Build 同时校验已编译目录、source/value/layout hashes、representation
及逐 shell topology。修改安装数据后会报错，不能静默得到另一套数值。
这证明本地快照一致性，不表示已经核验远端 BSE 的最新内容或来源签名。

Mole、Basis 和默认资源均为头文件实现。命名基组位置由头文件位置和 CMake 导出的相对路径
确定，不再依赖共享 SDK 库。安装包可先移动再编译消费者；已编译程序记录了当时的头文件位置，
移动该安装包后需重新编译，或显式使用 `BasisFile`。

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

综合测试见 `unit_test/mol/mole_test.cpp`，覆盖解析、constexpr 布局、fluent/低层构建、
单位、混合基组、ghost/Gaussian 核、输入所有权、失败释放及可选积分后端。
