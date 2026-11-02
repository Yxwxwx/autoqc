# 有限点群代数

`utils/point_group.hpp` 是 SCF/CASCI 共享群代数的起点，独立于积分、
SCF、BLAS、MPI 和张量置换压缩。当前提供 C1、Ci、C2、Cs、C2h、C2v、
D2、D2h 的编译期群运算、一维表示、对偶、融合、CG 系数和降群。
分子 AO 作用、SALC 和双群代数见下文；普通群 NR SCF 见
[SCF 组合](scf_modularity.md)。自动群识别和 CASCI 尚未完成；双群公开绑定范围见文末。

```cpp
#include "utils/point_group.hpp"

using Group = autoqc::PointGroupTable<autoqc::PointGroup::kD2h>;
static_assert(Group::kOrder == 8);
static_assert(Group::Character(1, 1) == -1);
constexpr auto product = Group::Fuse(1, 2);  // 单通道，重数为 1
static_assert(product[0].irrep == 3);
constexpr auto restricted = autoqc::RestrictPointGroupIrrep<
    autoqc::PointGroup::kD2h, autoqc::PointGroup::kD2>(1);
```

群元素和 irrep 标签分别按生成元的二进制组合和字符编号。
空间操作为固定 Cartesian 轴下的坐标符号变换：

| 群 | 有序生成元 |
|---|---|
| C1 | 无 |
| Ci | inversion |
| C2 | C2z |
| Cs | σxy |
| C2h | C2z、σxy |
| C2v | σyz、σxz |
| D2 | C2z、C2y |
| D2h | σyz、σxz、σxy |

标签不等同于 PySCF/Molpro 编号。`kConvention` 标识本表的轴和生成元规范；
导入外部标签时需要显式转换。`CartesianMatrix` 为 row-major 3×3，
`Representation` 为 row-major 1×1。当前各 irrep 都实一维，CG gauge 为 +1，
`Fuse` 返回 `(irrep,multiplicity)` 数组；局部 XOR 不构成通用双群融合规则。
`CentralSign` 为普通单值表示的 +1，不表示空间反演宇称或时间反演。

`RestrictPointGroupIrrep` 按实际坐标操作检验子群嵌入；例如 C2 与 Cs 虽同构，
固定轴下 Cs 不能被当作 C2 的子群。各表示均一维，降群无需额外基变换。
非法标签和不存在的嵌入抛出标准异常。正常调用不申请动态内存；异常对象的
标准库分配不属于数值 workspace。

这些代数表不能证明具体几何、Hamiltonian、密度或截断空间具有所声明的对称性。
后续 prepare 必须独立完成实际算符、metric、空间闭合和版本检查。

## 带符号的 AO 作用与 SALC

`utils/group_action.hpp` 提供 `SignedPointGroupAction<group>`。表按
`[group_element, source_coordinate]` 排列，约定
`U(g)e_i = phase[g*n+i] e_destination[g*n+i]`。调用者提供并保持这两个表
存活且不可变。构造函数验证完整群乘法、单位元、索引和 ±1 相位；不接受
只有逐操作合法置换、却不满足群乘法的表。正常构造和执行不动态分配。

```cpp
#include "utils/group_action.hpp"

const std::array<std::size_t, 4> destination{0, 1, 1, 0};
const std::array<std::int8_t, 4> phase{1, 1, 1, 1};
const autoqc::SignedPointGroupAction<autoqc::PointGroup::kCi>
    action(2, destination, phase);
std::array<double, 4> coefficients{};
std::array<std::uint16_t, 2> labels{};
action.SALCInto(autoqc::NDArray<double, 2>(coefficients, {2, 2}), labels);
```

`SALCInto` 覆盖调用者的 n×n 矩阵和 n 个 irrep 标签，列按 irrep、坐标轨道的
最小索引排列。对一维表示，每个坐标轨道至多贡献一列；稳定子相位不匹配时
该投影严格为零。得到的完整 SALC 在 Euclidean metric 下正交归一，**不承诺
S 正交归一**。后续仍需使用块内的真实 overlap 做广义本征问题或正交化。
输出支持非重叠 stride；与输入表、对象或标签重叠的写入在写出前拒绝。
固定临时空间为至多 |G| 个索引与 double，而非额外 n×n 矩阵。

`InvarianceError(A)` 返回所有群元素下 `U† A U-A` 的最大绝对元素误差，
支持本地 real/complex、stride 和共轭只读 NDArray；拒绝非有限输入。
该误差不替代相对误差策略、Hermiticity/metric 正定性或完整物理验证。
此接口尚不推导分子的置换表、不检查几何/二体算符，也不签发 prepare token。

已验证八群的带符号 regular action，以及含非平凡 overlap、重复 irrep 和
complex 块的有限模型。H₂/STO-3G 的 libcint overlap、kinetic、nuclear 积分
另做了 Ci 不变性与 SALC 异表示块检查；记录位于
`tmp/template-design/group-action/`。这不构成完整分子对称性或 SCF 验收。

## 从分子构造标量 AO 作用

`mol/symmetry.hpp` 的 `MolecularPointGroupActionInto<group>` 接受不可变的
`Mole`、Cartesian/real-spherical 表示、调用者的 destination/phase 缓冲区和
中心映射 scratch。返回的 view 保留 AOFrame、分子科学身份、原点与几何容差，
其 `action` 可直接调用上述 SALC 与矩阵不变性接口。

这是固定 Cartesian 轴下**显式指定群**的构造，不自动识别最高点群或旋转分子。
默认原点为零，几何容差为 `1e-9` Bohr；容差内的匹配不修改坐标。
每个中心必须有唯一匹配，中心映射还必须满足完整群乘法。
核电荷、非零核源的 point/Gaussian 模型和 ζ、shell 次序、收缩数、指数和
原始系数均须相容。不同 basis slot 可以使用相同的实际径向数据。
ghost、无基核中心及浮动基中心按各自实际电荷与基组参与匹配。
零电荷 ghost 的核模型不进入势，不影响匹配；纯基组元素标签也不替代实际径向数据。
这里只处理 clamped-nuclei 标量空间，不由此推断量子核质量、外场或 spinor 作用。

destination/phase 分别需要 `|G|*nAO` 个 size_t/int8；scratch 需要
`|G|*ncenter` 个 size_t。所有乘法检查溢出，正常调用不申请动态内存。
结果只借用 destination/phase，不借用 scratch 或 Mole；缓冲区由调用者保持
存活且不可变。别名、容量、几何和基组不匹配在改写输出前拒绝；scratch 在失败时
可能已经改变。构造结果描述几何/基组作用，不是完整 Hamiltonian 的 prepare token。

## 二元双群的代数

`utils/double_group.hpp` 提供 `DoublePointGroupTable<group>`，覆盖上述八群的
二元双群。沿用固定 Cartesian 轴，采用 `U(Rπ)=-iσ` 的自旋提升；中心 2π
元素 `kCentral` 与空间反演分开。元素前半为普通群商的规范提升，后半为
对应的 barred partner；乘法由整四元数的符号确定，不用浮点数判定群乘法。
`Generators()` 同时列出提升后的普通生成元和中心元素。

boson irrep 编号沿用普通表，fermion irrep 接在其后。C1*/Ci* 的 fermion
表示实一维；C2*/Cs*/C2h* 为共轭复一维；C2v*/D2*/D2h* 为二维
quaternionic 表示。含独立 inversion 时，fermion 标签按偶/奇宇称排序；
复一维在每个宇称内按 spin-up、spin-down 排列。
`Reality()` 是 irrep 的 Frobenius–Schur 分类，不是 SI 中适配后 Hermitian
矩阵所能采用的实/复/四元数存储类型，也不是时间反演的 ± 本征值。
同一实一维 irrep 中仍可有两份 Kramers partner，二维 irrep 的 partner
则涉及 row；不能只用 `Dual()` 的 irrep 整数代替 partner 信息。

```cpp
#include "utils/double_group.hpp"

using Group = autoqc::DoublePointGroupTable<autoqc::PointGroup::kD2>;
static_assert(Group::kOrder == 8);
static_assert(Group::Dimension(4) == 2);
constexpr auto channels = Group::Fuse(4, 4);
static_assert(channels.size() == 4);  // 四个不同的一维通道，不是 XOR 标签
constexpr auto cg = Group::ClebschGordan(4, 4, 0, 0, 1, 0);
static_assert(cg.real() > .7);
```

`Representation(irrep,g)` 的固定数组前 `dimension²` 个元素是 row-major
复矩阵。`Fuse` 返回最多四个 `(irrep,multiplicity)`，`Dual` 保留复共轭区别。
`ClebschGordan(a,b,c,row_a,row_b,row_c,multiplicity)` 显式区分 row 与通道；
系数矩阵以 `(row_a,row_b)` 为行、`row_c` 为列，满足
`(D_a⊗D_b) C = C D_c`。本组群的 fusion 重数均为一，非零 multiplicity
参数拒绝。非融合目标的
合法 row 返回零。CG gauge 为：一维乘积 +1，一维×二维取首个可用的
四元数 intertwiner，二维×二维按 singlet、phi+、phi−、psi+ Bell 基选择。
这些轴、row/宇称顺序和 gauge 均计入独立的 `kConvention`，不冒充外部软件编号。

`RestrictDoublePointGroupIrrep<parent,subgroup>` 根据实际 Cartesian 嵌入返回
分解及重数，例如 D2* 的二维表示限制到 C1* 后为同一一维表示的两份，
限制到 C2* 后为两个共轭表示。同构而未按固定轴嵌入的群会拒绝。当前限制接口只给分解，不返回降群后的
row/copy 基变换，不能将它当作数值子空间映射。
上述函数均可 constexpr 求值；运行期调用使用有界栈值，无动态存储。
它们用于代数/准备期，不是每个收缩元素都应重新计算的热循环操作。
主工具链 Clang21/libstdc++13 的复数算术不能完整常量求值，因此实现只在
这些有限表内部显式计算实/虚部，公开值仍为 `std::complex<double>`。

群乘法、全部复表示、字符正交、Frobenius–Schur、fusion 字符、CG 幺正性
及其 intertwining 恒等式均在现有 `point_group_test.cpp` 中验证；独立 Pauli
提升与 Bell 基 oracle 位于 `tmp/template-design/double-group/`。数学约定参考
用户提供 SI §1.2；群表和 CG 从生成元独立构造，没有复制外部代码。
**这仅是代数基础**：未验证分子的 spinor/RKB 作用、metric/正能/活性空间
闭合、反幺正 corepresentation 或算符相关 ERI 相位，也不开放相应 Method
数值绑定；S3 整体阶段门仍未完成。

## 原生 spinor、RKB 与反幺正作用

`MonomialGroupAction<Group>` 以只读 destination 和 uint8 相位表描述
`U(g)e_i=i^phase[g*n+i] e_destination[g*n+i]`。构造时验证完整群乘法，
相位严格为0…3，群作用为真正的置换加相位；不保存每个元素的稠密矩阵。
`ApplyInto` 同步覆盖调用者的 complex NDArray，支持只读共轭和非连续输入，
拒绝非局部数组、输出共轭写入及所有输入/输出/元数据别名。预检失败保持输出。
表的 owner 必须保持其存活且不可变，视图复制只复制描述符。

`MonomialAntiunitaryAction` 独立表示 `Theta=J K`，构造时实际验证
`Theta²=eta I`，其中eta由模型提供且只能为±1。`ApplyInto` 包含共轭，
不是普通的线性相位映射；`CommutationError` 核对其与单位群作用的相容性。
例如 `Theta=-K` 的固定点可以是纯虚数，不能按线性负号将它置零。
`InvarianceError` 分别返回最大绝对元素缺陷 `U† A U-A` 与 `J† A J-A*`，
不假定A厄米，也不验证metric正定性或目标态。`IntertwiningError` 支持矩形
映射，分别检查 `U_left A=A U_right` 与 `J_left A*=A J_right`。
这些是实际数值诊断，不是一个宣称全部对称性成立的 token。

`mol/symmetry.hpp` 公开 `MolecularSpinorPointGroupActionInto<group>` 和
`MolecularTimeReversalActionInto`；caller传入与Mole匹配的native-spinor或
RKB AOFrame和所有表缓冲区。前者复用标量路径的中心/基组/核源匹配，
后者沿用已有 `TimeReverseSpinor` 的native Condon–Shortley顺序；输出视图
复制frame、分子身份、原点/容差等值，只借用映射表，不借用Mole或中心scratch。
分子/基组销毁后，表由caller保持存活即可继续描述原作用。它不会自动检测
raw view 悬空，也不会将旧分子身份升级成新几何或新H的验证。

固定轴旋转由原生j,m标签给出：Rz(pi)的相位为exp(-i*pi*m)，Ry(pi)将m变为-m
并乘(-1)^(j-m)，Rx(pi)为二者相位的乘积；improper操作含标量宇称(-1)^l，
barred提升另乘-1。该推导已与PySCF2.14的球谐→spinor变换逐元素核对l0…4。
RKB小分量的**标量场**有相反反演宇称，但完整Dirac反演还含beta；由sigma.p
的协变关系得到大、小**系数块**具有相同映射。这不是复制四个标量分量标签。
原文约束见[Zhang–Liu Appendix A.2](https://arxiv.org/html/2407.10479v2)，
以及用户提供SI的S7–S20；这里的具体quarter-turn映射是独立推导与验证。

每个group准备需要 `|G_double|*frame.dimension` 个size_t destination和同数
uint8相位，以及 `|G_ordinary|*ncenter` 个size_t中心scratch。Theta另需n个
size_t和n个uint8。容量/字节乘法溢出和来源/输出重叠均在写出表之前检查。
正常构造、apply及diagnostics不申请动态数值内存；输入/输出payload和固定
视图描述符由caller计费。中心scratch可以在准备后释放；诊断无额外数值scratch。

维护测试验证全部八群的native/RKB映射、实际角函数及sigma.p导数场、反幺正
平方/共轭/纯虚固定点、别名与失败输出、有限核匹配和源寿命。libcint的原生
复数S/h、RKB S/h、X2C解耦lift及metric保持、完整复数Coulomb S1另做数值检验；
错误小分量宇称与time-odd扰动被数值缺陷区分。Coulomb的测试不推及Gaunt/Breit
各基础kernel的TR符号，也不允许实数s8用于一般spinor积分。

以下适配基与 metric 是公开双群绑定的数值基础。当前这组检查验证实际
一电子 X2C lift 的群/Theta 协变；不能单独作为完整 no-pair 多电子变分域或
S3 验收。公开 SCF 的共同 gauge、切空间和结果生命周期见后文。

## 明确 row/copy 的适配基与 Schur metric

显式包含 `utils/symmetry_basis.hpp`；它是数值准备边界，不由普通 ndarray
或默认 SCF 隐式包含。`MonomialSALCInto<Group>` 使用完整矩阵投影算符
`P_mn=d/|G| sum_g conj(D_mn(g)) U(g)`，而非给字符投影结果贴标签。
在每个坐标轨道内，对 P00 的独立方向复用 MGS2；其余 rows 由同一方向
上的 P_r0 生成，避免独立对角化造成相位或 copy 混淆。输出是完整
Euclidean 正交基 B，不保证 B† S B=I。

`SymmetryBasisLabel` 分别保存 convention、irrep、copy、row；顺序为 irrep
递增，每个 copy 内 row 递增。`CheckSymmetryBasisLabels` 只检查此布局；
`SymmetryBasisCovarianceError` 实际检查所有操作的 `U(g) B=B D(g)`，
支持保留后的矩形基。单独的 label 不能证明物理群、metric、TR 或态成立。

`SymmetryMetricInto` 接收实际群作用、完整 B 及其 labels、Hermitian S，
复用现有 MatmulInto/EighInto，验证 B†B、群协变、S 不变性和 Schur 结构。
每个 irrep 只对 copy block 对角化，并将同一组本征向量用于所有 rows。
统一阈值 `max(absolute_cutoff, relative_cutoff*largest_eigenvalue)` 在所有
irreps 上计算，整个 multiplet 同时保留或丢弃。负谱拒绝容差独立于截断
阈值。首期只支持 canonical whitening，拒绝其他 Whitening 策略，不平均
行间误差、不投影 S；最后再次检查 X† S X 和实际群协变，拒绝被近奇异
正交化放大的行间缺陷。

输出 X 容量为 n×n，前 report.metric.rank 列有效，尾列置零；输出 labels
的有效前缀重新编号 copy，尾部 irrep 为 uint16 最大值。spectrum 按
irrep/copy 顺序排列，同一 copy 各 row 重复同一值，**不是全局排序**。
源 B/S 支持共轭及负 stride，输出可非连续但不得为共轭写视图。所有
数据和映射由调用者持有，函数同步完成，不保留借用或添加 owner。

`MonomialSALCWorkspace<Group>(n)` 报告 complex 和 size_t 元素数及 Bytes：
令 m=min(n,|G|)，分别为 m²+3m 与 m；输出 B、n 个 labels 及输入
映射单独计费。`SymmetryMetricWorkspace<Group>(labels)` 返回已有
LapackWorkspaceSize：6n² complex、n real 加最大 copy block 的完整
SymmetryEighWorkspace（包含 EighInto 自己的 packing）；两个 n² packing slot 已
包含在 6n² 内，不能再加一次。B/S/X、输入/输出 labels 和 n 个 spectrum
是独立 payload。查询溢出、布局、别名和工作区不足均在写结果前拒绝；
数值/backend 失败后结果无效，不承诺事务回滚。正常 Into 不申请显式
上游内存；BLAS/LAPACK 内部分配、格式化与异常属于外部内存。函数不建
OMP team、不修改进程级 BLAS 线程配置，线程策略由调用者控制。

现有测试涵盖十六组普通/双群正则表示的全矩阵投影、Gram 与协变、
复杂坐标 gauge、重复 copy、失败输出和八群实际 native/RKB overlap。
独立复数 copy-space metric 检查整个二维 multiplet 截断、谱、负谱、
破坏对称性、放大后的误差与共轭/负 stride。上述数值准备不等于已经
实现适配 SCF 流形、Kramers corepresentation 或一般 active/no-pair 验证。

## SCF 的完整 row multiplet 切空间

显式包含 `scf/symmetry_orbitals.hpp` 使用
`SCFMultipletOrbitalChart<Group>`。它复用 `SCFOrbitalChart` 的有序旋转、
精确梯度和 Hessian 连接项，只增加 copy 坐标的展开和拉回，不复制优化器。
同一 irrep 的 copy p/q 之间，一个复数坐标 z 在所有 d 个 row pair 上
同时取 z/sqrt(d)。展开矩阵 E 满足 E†E=I：物理全 row 梯度/Hv 通过 E†
拉回，维度因子得到保留；不能把每个 row 当成独立优化变量，也不能只取
一个 row 的梯度。该归一化下，常规 pair chart 的生成元 Frobenius 度量
仍为 2*||z||²。坐标值不是每一行的裸旋转角。

构造参数为 occupations、canonical labels、显式 allocator，以及可选
active、字节上限和稳定的 Select(p,q)；Select 在所有准备遍历中须一致。
labels 可以仅覆盖保留的 rank 前缀，剩余轨道必须未占据。同一 copy 内
各 row 的占据和 active 标记必须相同，筛选条件也必须完整选择或排除
整个 copy pair；不相容请求会拒绝。跨 irrep 或跨 row 的独立旋转不进入
坐标表。d=1 自然退化为普通 pair chart，共轭的一维 irreps 仍保持独立。
奇数粒子占据二维 irrep 的单独 row 不是这个流形，需显式的 stabilizer/
working-group 策略，不能用分数占据绕过检查。

labels 仅在构造/Reset 期间借用，所需 pair、row 重数、归一化和链接由
caller allocator 保存。chart 不保存或验证 AO 群作用、C 的数值协变、
Hamiltonian 或 TR gauge；这些是上层物理准备的责任，不能把构造成功
当作 symmetry realization。`Reserve(n,channels,allocator,limit)` 提前
分配最大容量，`Reset(occupations,labels,active,select)` 不分配；重置
坐标、rank/gauge/群或占据后必须丢弃相应 DIIS/BFGS/KDIIS/Krylov 历史。

令 F 为全部被选择的 row pairs 数，R 为 copy pairs 数，元数据为
`channels*n*sizeof(double) + F*(sizeof(Pair)+sizeof(size_t)) +
R*(sizeof(Pair)+sizeof(size_t)+sizeof(double))`；Bytes 再加 sizeof(chart)。
Reserve 使用 F=R=n*(n-1)/2 的保守容量，执行时不会增长。梯度 scratch
为 2n²+3F+R 个 scalar，Hessian scratch 为 3n²+3F+R；Rotate 和密度
响应无额外数值 scratch。所有 scratch、输出和元数据必须不重叠。
预检不足/非法布局在写结果前拒绝，数值执行失败不承诺事务回滚。
只读 chart 可配独立输出/scratch 并发使用，Reset 需独占；本轮未另跑
并发测试。BLAS/OpenMP 内部分配仍按既有规则作为外部内存。

轨道策略声明 `using OrbitalChart = SCFMultipletOrbitalChart<Group>` 并
提供 `SymmetryLabels(group)` 后，共享 `SCFResponseWorkspace` 和原生
SOSCF 按编译期能力分派准备该 chart。SOSCF 包含展开后的最大 scratch
和所有 chart 元数据；response 的轨道预条件曲率按实际 row 权重求和。
普通/Kramers chart 没有这项接口时沿用原分支。共享响应、SOSCF 及下节的
expert Fock/占据通路由文末的 Method 绑定统一持有共同 gauge 与实际分子
准备对象。一般活性/工作群转换及外部 OOO/OTR 的完整双群兼容仍未完成。

## Scalar copy-block Fock 与占据

`utils/symmetry_basis.hpp` 的 `SymmetryEighInto<Group>` 对已经验证的适配
frame 中的 scalar Hermitian 矩阵求解。它检查 Schur 结构，每个 irrep 的
copy block 只求解一次，把同一组本征向量和本征值复制到所有 rows；
不会平均或投影不相容输入。输出谱按 irrep/copy 排列，不作全局排序。
报告包含 status、backend_info、Hermitian/Schur 缺陷。形状、别名、预算
及数值输入拒绝保持输出；执行中的 backend 失败可留下部分结果。

`SymmetryEighWorkspace<Group>(labels)` 就是最大 copy block 的
`EighWorkspace<complex<double>>(m,false)`。copy 输入直接用 strided
NDArray 视图，复用 EighInto 已计费的 packing；没有第二个 copy 输入
缓冲。公共求解核也用于 metric，原有 metric scratch 容量保持不变。外部
输入由 SymmetryEighInto 完整验证；metric congruence 保留已有源/Schur
及最终 Gram 检查，避免重复的中间 Hermitian 扫描，并只生成随后需要的
row-zero 本征向量。这里分离的是已验证域中的数值核，不是跳过物理验证。
直接输入/输出支持负 stride，输入还支持显式共轭。

高层分子边界显式包含 `scf/symmetry.hpp`，提供
`SCFAdaptedOrbitals<Group,Physical>`；纯数学 chart 仍可单独包含
`symmetry_orbitals.hpp`，不因 RKB 支持而依赖生成的分子 catalog。
首期为前八个 double groups 的单通道 complex native-spinor/RKB expert
策略，Physical 在编译期取 `SCFIndependentOrbitals` 或 `RkbSCFOrbitals`。
要求中心 2π 实际作用为 -I、标签为 fermion，且当前 frame 中 irrep 维数
一致。默认无 TR 约束；联合约束见下文，不扩称为任意群。

构造者提供 frame、实际 monomial action、Euclidean SALC B 及其 labels、
显式 LapackWorkspace、n 个可写 retained labels、n 个 sorting 索引和 n
个 uint8 active 标记。几何/轴/源身份应通过 MolecularSpinorPointGroupActionInto
等上层入口核对；抽象 action 只证明群乘法，不能替代几何验证。Prepare
另外验证实际 B 协变和 S/h 的不变性。无新 allocator/pool 或 owning tensor。

Orthogonalize 使用现有 Physical::PrepareMetric/FinishMetric：RKB 保留
逐 AO 的 metric 归一化及已有 full-rank 限制。Fock 先作 X† F X，再复用
copy-block Eigh，输出 C=X V，保持固定 irrep/copy/row 顺序。原生 Aufbau
先整组按能量排序 multiplets，填充完整的 d 个 rows，然后恢复 canonical
顺序。RKB 也只作整组排序，调用原有 Physical::UpdateOrbitals 和
ElectronicFirst 检查 Dirac gap，再恢复顺序并映射电子支 active 标记；
负能 sea 不进入占据、虚轨道旋转或 level shift。没有重写 no-pair 判据。

可选 occupations span 长度为 Group::kIrrepCount，数值是各 irrep 的
**占据轨道数**，须为 d 的倍数且总数符合 filling；在该 irrep 的可用电子
域内按能量选完整 copies，容量不足拒绝。无 TR 约束的复共轭一维 irreps
可独立选择；奇数电子不能强行占据二维 irrep 的一个 row。

`SCFAdaptedOrbitalWorkspace<Group>(labels)` 为完整 metric workspace 加
n² complex、2n real；额外 real 槽用于整组排序的能量/占据。Bytes 包含
policy 对象、传入 workspace 的容量和三张可写表；B/初始 labels/action
映射、S/h/state、输出 X 是另外的 caller payload。同一个 backing/resource
的容量不能因这里给出逻辑字节数再重复计费。正常数值调用不申请新内存。

policy 是不可复制、独占工作区的借用对象，不延长原始 buffer 的寿命。
Orthogonalize 的 X 在当前 Run 中须保持数值不变；Diagonalize 检查其绑定，
但不宣称可以识别同一 raw 指针下的非法数据修改或所有悬空引用。换 frame/
群/gauge/rank/占据后重新准备并丢弃旧历史。通用 SCFWorkspace 的默认/
nullptr steps 分派现在采用 orbital policy 的 chart 类型；旧 NoSym 类型
仍取原分支，不再将自定义 chart 隐式当作独立 pair chart。

验证含八群 O/STO-3G 的 native X2C h2 与 RKB h4/S 广义本征问题、负能
sea/错误 gap/指定占据及不完整 multiplet 拒绝；以及真实水分子14 native
spinors、libcint S1/既有 JK/einsum 下的完整 dense/适配/适配+SOSCF SCF，
与现有 RHF 核对能量和 D/F。这组低层测试本身不构成公开 Method、完整 DHF/KR 或 working-group
生命周期验收；公开调用与归档范围见后文。

## 同时适配 unitary group 与 Kramers 配对的 Euclidean 基

`SymmetryKramersBasisInto<Group>(action, theta, B, labels, output, order,
scratch)` 显式重选 copy gauge。要求首批八双群的 fermion labels、
Euclidean 正交的完整 rows、实际 `Theta²=-1`、Theta 与群作用对易，
并验证 B 的 Gram、协变和 Theta 闭合。B 可为矩形保留子空间，不能用
“空间群闭合”替代反幺正闭合，也不能直接传入一般 S-正交的 MO。

实一维 irrep 在 copies 内作 Kramers 成对正交化；复一维 irrep 保留
一侧，以实际 Theta 生成 dual sector；二维 irrep 用 row-zero 的
`P_01 Theta` 实结构准备 copy 基，再对两 rows 使用相同 copy 变换。
复用 MGS2 和 MatmulInto，未引入另一套 eigensolver。不按能量近简并猜
partner，不平均或修改 Hamiltonian，也不将 spinor 系数强制转为实数。

输出维持原 canonical irrep/copy/row 顺序，labels 不变。`order` 长度为
r，前半是 A 的**输出列索引**，后半是对应 Theta A；反向作用为 -A。
该 permutation 不是原始 AO 的 Kramers order。若后续使用 paired-basis
数值核，须先以 `P=output[:,order]` 变换相应矩阵为 `P† H P`，不能把
order 直接套到原 AO H 上。实际基、permutation、frame 与后续版本必须
共同保留；单个 irrep/convention 整数不能代替 copy gauge 身份。

`SymmetryKramersBasisWorkspace<Group>(n,labels)` 返回 complex 元素数：
`2*n*r + 2*r*r + 3*r`，其中 r=labels.size()≤n；含输入 packing、候选基、
反幺正 copy 矩阵、变换和 MGS scratch。输出 n*r complex 与 r 个 size_t、
输入及小型 constexpr 群表另计，无 O(n⁴) 映射。正常调用无新增受控分配，
第三方库内存另计。输出/工作区/映射/labels 必须无禁止的 alias；源 B
支持共轭和负 stride。可预检与数值假设拒绝均在 output/order 写入前
完成，scratch 可改变；无异步执行或隐式 owner。

这一步准备共同规范的 Euclidean 基；后续须使用下述联合 metric/Fock
求解才能延续它。下述联合 chart 负责切空间；高层 Method 的实际基规范、
稳定性域切换和 checkpoint 仍须各自验证，不能据此开放尚未完成的组合。

数学约定同时核对 [Peng–Ma–Liu (2009)](https://doi.org/10.1002/qua.22078)
§2.2–2.4 及 [Peng–Hirao (2011)](https://doi.org/10.1007/s00214-011-0891-2)
§4–5。前者区分投影后所需的公共相位与 copy 混合；后者要求表示矩阵满足
`D(g)* = J† D(g) J`。二维 pseudoreal 表示的性质不能直接推广到更高维。
当前八双群保留小型 constexpr 表，无需另建通用 SRM 生成器。积分与
多电子函数的约定参考 [Zhang–Liu (2024), Appendices A/B](https://arxiv.org/abs/2407.10479)，
实现时与 DIRAC 的轴、row 和时间反演规范显式对照。

## 保留联合规范的 metric 与 Fock 求解

`SymmetryKramersEighInto<Group>` 接受已经验证的联合适配 frame 内的 scalar
Hermitian 矩阵。它同时检查 Schur 与时间反演关系，随后按编译期策略复用
现有数值核：实一维 irrep 的 copy block 使用 `KramersEighInto`；复一维
irrep 只解一侧，由复共轭生成 dual sector；二维 irrep 使用实 `EighInto`
求 copy block，对两 rows 应用同一实旋转。二维情形先拒绝超过容差的虚部，
不静默投影破坏 TR 的输入。容差内的 roundoff 与 Hermitian roundoff 同样处理。

输出始终按 canonical irrep/copy/row 排列，配对本征值完全相同；不能将
此顺序直接当作原始 AO 的 paired order。完全简并也保留 partner 关系，
不根据能量近简并猜配对。只需单位群对称的路径仍使用 `SymmetryEighInto`，
允许合法的复 copy block，不增加 TR 检查。

`SymmetryKramersMetricInto(action,theta,B,labels,S,X,retained,spectrum,work)`
复用原有 whitening，额外验证实际 Theta、群对易及 B 的联合规范；统一
阈值保留完整 rows 和完整 Kramers 对。成功后检查 `X† S X`、协变和实际
Theta 配对，前 `report.metric.rank` 列有效，尾部置零。不得把一般 S-正交
MO 直接当作 Euclidean B，也不靠重投影补救不闭合的子空间。

两个 `*Workspace<Group>(labels)` 返回 `KramersEigenWorkspaceSize`，分别
列出 `controlled` 的 complex/real/integer 容量和 `external_bytes`。
copy-block staging 按各 irrep 最大需求复用；metric 再包含原有六个 n²
complex slot 和 n 个 real spectrum 元素。输入、输出和 labels 独立计费。
已知 ZQUATEV 外部临时内存另计；BLAS/LAPACK/OpenMP 的其他内存仍属外部，
不能称为进程零分配。实一维联合块需显式链接可选 `autoqc::kramers`；
没有该 backend 时返回 backend failure，不隐式降级为丢失配对的求解。

正常执行无新增受控分配，支持共轭/负 stride 输入，禁止输入/输出/scratch
及元数据的别名。预检与不符合假设的输入在写输出前拒绝；数值/backend
失败后输出无效，不承诺回滚。真实原子的 native 2C/RKB metric 与八群
独立谱/残差/Gram、三类 partner、完整对截断及失败行为在现有 SCF 对称性
测试中验证。这仍不等于完整 KR/double-group SCF 或其生命周期已经验收。

## 双群与 Kramers 的联合轨道切空间

`SCFJointOrbitalChart<Group>` 是现有
`SCFMultipletOrbitalChart<Group, RequireTimeReversal>` 的别名；默认第二参数
为 `NoTimeReversalReduction`，原有单位群 chart 的布局、归一化和路径不变。
联合 chart 接受一个占据通道，值为 0/1。它复用原有 full chart 的有限旋转、
梯度和 Hv，不重新实现物理导数或收敛器。

实一维 irrep 在同一 sector 内作 symplectic copy 旋转；复一维 irreps
将一个复坐标与 dual sector 的共轭旋转绑定；二维 pseudoreal irrep
只允许实 copy 旋转，并将它应用于两 rows。占据、active 和调用者筛选均须
保持完整 partner，rank 丢弃列必须未占据。canonical label 的 row/copy
规范必须与输入 MO 的实际联合规范一致；chart 本身不持有 AO 作用或
证明物理 Hamiltonian 的对称性，高层 prepare 仍负责实际验证。

每个坐标在两成员上除以 `sqrt(2)`，使展开在实内积下等距。
有限旋转中，两个 partner 操作连续执行；不同坐标的操作不能按原始 pair
字典序交错。梯度和 Hv 按同一实线性映射的伴随拉回。二维空间中的虚方向
在写结果前拒绝；拉回实梯度属于坐标微分，不是投影 Hamiltonian 或张量。

`kRealCoordinates` 让 `SCFCoordinateSpace`、Newton 与内部稳定性使用实际
实维数。二维情形每个 complex 存储 slot 只有一个实自由度，不生成虚方向
零模；其他两类的复坐标保留两个实自由度。内部生成的实 solver seed 显式
进入这个坐标空间，调用者给出的非法虚方向仍拒绝。

联合 chart 的 full pair 数 F=2R，R 为坐标数。沿用上述 metadata 计费，
梯度 scratch 为 `2*n²+7*R` 个 complex，Hv 为 `3*n²+7*R`；输出另计。
Reserve 按三类关系的容量上界分配，Reset 不增长内存，失败的元数据预检
保留旧绑定。所有热执行复用调用者资源，无新增受控分配，支持负 stride
和共轭输入；禁止别名。普通 chart 不增加映射数组或额外数值临时量。

现有测试覆盖八双群的有限多坐标旋转、独立能量差分、诱导响应和完整
Hessian 谱，以及三类代表空间的共享响应/SOSCF/CIAH、二维空间的 AH/TRAH。
有限模型不构成真实分子收敛性验收；公开 Method、KDIIS、SMH、
约束释放和 restart 的分子证据见后文。外部 OOO/OTR 联合支持仍待完成。

## 联合约束的物理 SCF 轨道策略

`SCFAdaptedOrbitals<Group,Physical,RequireTimeReversal>` 在同一策略内接通
实际 AO Theta、联合 metric/Fock 求解和 `SCFJointOrbitalChart<Group>`。
第三参数默认 `NoTimeReversalReduction`，保留原有幺正群路径。
联合构造器最后一个参数须显式传入 `MonomialAntiunitaryAction`；其余
参数及 caller-owned 工作区与上述接口一致。它检查 Theta²=-1、与群
对易、B 的共同规范，以及实际 S/h、supplied D 和每个 Fock 的 TR 不变性。
拒绝 time-odd 输入，不作投影，也不从能量简并猜 partner。

全局能量排序以完整 partner 对为单位，然后调用既有 Physical 占据逻辑，
恢复 canonical irrep/copy/row 顺序。RKB 仍使用原有 Dirac gap 判据；恢复后
occupation 与电子支 active 标记须同时保持 partner 闭合。原生 metric
截断保留完整 pair；RKB 沿用现有 full-rank 限制。实一维 sector 的占据数
须为偶数，复 dual sectors 的指定占据数须相等，二维 sector 保留两 rows。
联合策略只描述一个 0/1 通道；奇数电子不强行套用此流形。

`SCFAdaptedOrbitalWorkspace<Group,RequireTimeReversal>(labels)` 返回联合
metric 的 controlled workspace 加 n² complex、2n real。
`Bytes()` 计 policy、传入 workspace 容量及可写表；B、labels、群/Theta
映射和 SCF 输入输出另计。`ExternalPayloadBytes()` 单列 ZQUATEV 的已知
临时内存上界，构造预算同时预检两者；BLAS/LAPACK/runtime 其他内存仍属
外部内存。热执行不追加受控分配。metadata/预算/别名预检拒绝在写出前；
backend、数值或 Dirac branch 检查失败后，不承诺回滚已写输出。

测试包含八群的实际 O/STO-3G native2C/RKB S/h、pair 截断与错误输入，
以及 C₂v* 下 H₂O/STO-3G 的 native2C、4C/RKB 完整 SCF/SOSCF 和实际 JK 对照。
这层提供 expert 数值策略；分子级 Method、结果/checkpoint 见下文。
工作群转换仍待实现。

## 分子级准备对象的所有权

`SCFMolecularOrbitals<group,Physical,Antiunitary>` 在同一文件中管理上述
expert 策略所借用的全部数据。它接受 built Mole、实际 native/RKB frame、
可选 irrep 占据、origin 和几何/矩阵容差；资源来自所持 Mole 快照的
`GetAllocator()`，并受 Mole/process 额度和显式 limit 约束。
快照共享只读基组和资源 owner，保留自己的几何/layout 元数据；群/Theta
映射、SALC、labels、占据副本和执行工作区均由准备对象持有。源 Mole
或请求数组销毁后仍可使用。低层 borrowed Mole 须先显式取得 owning
快照，或继续使用 caller-buffer 的 `SCFAdaptedOrbitals`。

`View()`、`Basis()`、`Labels()`、`Action()`、`Molecule()` 返回 lvalue
借用视图；联合模式另有 `TimeReversal()`。对象禁止复制和移动，以保持
policy、PMR resource 和全部映射的地址稳定。对象必须覆盖这些视图的
全部使用期；它拥有可写 scratch，同一对象的数值执行需独占。

准备复用现有 molecular action、monomial SALC 和共同 TR regauging。
center/orbit 索引 scratch 共用，regauging 临时面板在执行工作区分配前
释放；无 TR 模式不分配 Theta payload。labels 使用显式资源绑定的 PMR
存储，未放宽 Buffer 的元素类型约束。

`Bytes()` 是对象、快照本地元数据及持久受控 payload；共享基组/owner
不重复计费。`AdmittedBytes()` 再加已知外部 ZQUATEV 上界，
`PreparationBytes()` 取准备受控峰值与执行 admitted bytes 的较大值。
BLAS/LAPACK/runtime 其他外部内存及 caller 的 SCF 输出另计。准备期先做
结构和分阶段容量预检；失败释放私有分配，未交付半成品 policy。
现有 H₂O native2C/RKB SCF/SOSCF 测试已消费该对象，并验证八群、寿命、
重复执行、精确字节额度与不足额度。公开 Method 通过下述同一准备对象
接入 KR/DHF 的实际迭代。


## 双群结果与 checkpoint

`scf/symmetry_state.hpp` 管理结果/归档的只读描述与验证，
`scf/symmetry.hpp` 包含它以保留已有调用。数值仍由同一个 `SCFResult`
拥有；`PointGroupState()` 借用其共享 payload，不另建结果 owner。

双群使用独立 magic，复用原有 `32+n*channels` 个 uint64 words 的容量。
首批限定单通道 native spinor 或 full-rank RKB。header 记录群、convention、
origin、容差、可选十个 irrep 的占据数、是否要求 TR、维数和 retained rank。
每个轨道 word 为 irrep 16 bit、row 16 bit、copy 31 bit、active 1 bit；
copy 溢出拒绝，未保留列使用独立 padding。payload 储存实际 C 的 canonical
irrep/copy/row 顺序，不按能量重排标签。native 全 active，RKB 电子支由
既有 `epsilon > -c²` 判据确定，不能通过交换 active 位改变物理分支。

`IsDoubleGroup()`、`Label(j)`、`Active(j)`、`DoubleGroupRequest()` 查询
这些约定。TR 模式的 `KramersPartner(j)` 返回 `(partner,sign)`，满足
`Theta C_j = sign*C_partner`；实一维在 copy 间、复一维在 dual sectors 间、
伪实二维在 rows 间配对。该映射来自已验证的共同 gauge，未启用 TR 时
拒绝查询。普通群的 `Irreps(channel)` / `Request()` 不接受双群打包 words。

`SCFAdaptedOrbitals::AnnotateReport` 在已有运行完成后验证并写入标签，
不新申请数值内存。结果独立于准备对象和源 Mole 存活。orbital digest 绑定
实际 C、occupation、精确 header 定义及全部标签；不只凭形状或标签推断
数值协变。结构查询不扫描 C；显式 `ValidateOrbitals` 在准备/I/O 阶段验证
实际分子/frame、AO 群作用、可选 Theta、行/partner 占据闭合与电子数。
映射、phase 和 label scratch 由显式 allocator 提供并预检字节额度；
`ValidateEnergies` 独立检查有限值及 RKB active 分支。raw view 的存活和
不可变性仍由调用者保证。

HDF5 schema 6 保存上述双群状态，现有 schema 1–5 保持原接口。
`SaveSCFCheckpoint`、带显式 definition 的 `SCFRestart` 和自动识别的
`SCFCheckpointOrbitals` 均支持该格式；全轨道读写验证 digest 与实际 gauge。
仅加载密度时校验精确 definition 和能量/active 分支，不宣称验证未加载的 C。
验证临时内存和 HDF5 缓存分别计费；归档验证不进入每轮 SCF 热路径。

维护测试覆盖八群 × native/RKB × unitary/TR 的 32 种结果、独立 AO Theta
检验、非法 metadata/低预算/padding，以及四种 H₂ 单电子哈密顿量模型的
checkpoint 往返、密度重启和故障拒绝。该归档测试使用真实 S/h 与现有 SCF
迭代器，但不是完整含 JK 的 HF；完整 HF/SOSCF 证据来自上一节的水分子测试。
公开绑定见下节；显式释放到 NoSym 的参考态运输见文末。


## 公开 H×W×Sym 双群 SCF

显式包含 `scf/symmetry.hpp` 和所用方法头。一个 `DoubleGroupSCFModel`
装饰既有 physical model，复用 `BoundElectronicSCF`、上述分子准备对象、
SCF 迭代器及原生 solver；没有按群复制 HF。`SymmetrySpec` 的 group、spin、
antiunitary、action 四个标签保持独立。本期组合使用 `NoSpinRestriction` 和
`MatterAction`，支持首批八个 double groups。

```cpp
#include "scf/krhf.hpp"
#include "scf/symmetry.hpp"
#include "scf/x2c.hpp"

using S = autoqc::SymmetrySpec<
    autoqc::DoublePointGroupTable<autoqc::PointGroup::kC2v>,
    autoqc::NoSpinRestriction, autoqc::RequireTimeReversal>;
using H = autoqc::Hamiltonian<
    autoqc::OneBody<autoqc::ElectronSpecies, autoqc::X2C1e<>>,
    autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>,
    autoqc::ClampedNucleiEnergy>;
const H h;
autoqc::KRHF mf(mol);  // mol 的实际几何/基组必须满足指定固定轴 C2v。
const auto calculation =
    autoqc::Method<const H, autoqc::KrWaveFunction, S>::Bind(h, mf);
const auto result = calculation.Run();
```

H 决定 2C/4C，KRHF 不隐式选择其中一种。4C 采用相同 S：

```cpp
#include "scf/dhf.hpp"

auto h4 = autoqc::MakeDiracElectronicHamiltonian<autoqc::DiracOptions{}>();
autoqc::DHF<> mf4(mol);
const auto calculation4 =
    autoqc::Method<decltype(h4), autoqc::GhfWaveFunction, S>::Bind(h4, mf4);
const auto result4 = calculation4.Run();
```

Native 2C 注册 `X2C1e`、SAP、SNSO、AMF、MMF、MP 的数学 covariance，配合现有 Coulomb/标量项，
通过 X2CHF 的 general-spinor 或 KRHF 执行。4C 复用已知 DC/DCG/DCB term
配置，保留 omit-SSSS、系数和电子支语义；DHF 的物理配置须与 H 的类型一致。
General-spinor 可选择不约化 TR，或显式 `RequireTimeReversal`；KR 必须要求
TR。固定 Sz/总自旋、未知 transformation 的 term 及不匹配 backend 不提供
绑定。冻结的 MMF/MP 来源还有独立的数值协变性检查，见下文。

类型合法后仍验证实际几何、basis/frame、S/h、输入 D、每轮 F、共同 gauge、
完整 row/partner 占据及 RKB active 闭合。奇数电子可以使用合法的一维 unitary
sector，不能要求 Kramers 闭合或占据半个二维 multiplet。provider 的声明
不是数值证据：违反声明的 time-odd 或非 scalar hcore 会被准备拒绝。

`WithSymmetry(DoubleGroupSCFRequest{...})` 返回修改后的绑定值，支持指定
各 irrep 的 0/1 占据数、origin 和容差。H 与 backend 是同步借用，须覆盖
绑定的使用期；Run 结果持有自己的 Mole/数值/标签，能独立于源 H、方法和
准备对象存活。KR 的原有 NoSym 入口保留；DHF 的 preliminary Coulomb stages、
最终 SCF/SOSCF/optimizer 均消费相同准备 policy。自定义 JK 仍同步消费一次。

准备对象的全部 admitted bytes 从执行额度扣除，已知第三方 workspace 与
JK 外部内存另计。`report.point_group.workspace_bytes` 仍是 policy 自身的
工作空间及已知外部 bound，不是完整 owner 或进程 RSS。SCF 数值执行复用
既有显式资源；`PrepareReference` 恢复已验证快照的实际 labels/active/gauge，
不重新求 metric，也不追加受控分配。既有 response/solver 继续消费同一个 chart。

本期公开测试包含八群 H₂ native general/KR、三类代表群 RKB general/TR/KR、
DCG/DCB 的 direct/incore、H₂O native/RKB SOSCF、native CIAH/TRAH、实际 core
违规拒绝、独立存活、内部 response 和 bound schema6 重启。旧 checkpoint 与
NoSym 功能仍保留。全 S3 仍未完成：双群 SMH/KDIIS 联合坐标见文末，外部 optimizer 兼容仍待验收；
显式 NoSym 或固定轴子群目标可按下节运输参考并释放约束。

## 显式释放到 NoSym 工作空间

`target.EmbedReference(source, result)` 接受同物理 H、同分子/AO frame 的
受约束结果，返回目标拥有的独立参考态；它不运行 SCF，也不发布 target 的
最近结果。`PhysicalIdentity()` 排除 S 请求，`SymmetryIdentity()` 标识约束；
原 `Identity()` 仍包含方法与完整请求，旧 NoSym/checkpoint 身份算法保持。
未知物理模型继续按原完整身份严格比较。

本节以 NoSym 为目标；固定轴子群见下一节。同一参考态支持普通群 RHF/UHF/ROHF 和 native/RKB
spinor；KR→general 也支持。源 canonical 快照须通过实际群/TR 作用、
占据、能量及定义检查。运输只改变 C/能量/占据的列顺序与有符号 gauge，
保持物理 S/h/D/F 和总能量。ROHF 使用共同列顺序；一般目标恢复能量顺序
（RKB 先海再电子）；KR 目标从源 partner 映射构造相邻 `[u,Theta u]`。
KR 不平均不等伙伴能量；不满足精确成对简并则拒绝。

```cpp
#include "scf/symmetry.hpp"
#include "scf/krhf.hpp"
#include "scf/x2chf.hpp"
#include "scf/newton.hpp"

// Inside namespace autoqc, with an existing mol.
using H = Hamiltonian<OneBody<ElectronSpecies, X2C1e<>>,
                      SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
using S = SymmetrySpec<DoublePointGroupTable<PointGroup::kC2v>,
                        NoSpinRestriction, RequireTimeReversal>;
const H h{};
KRHF paired(mol);
X2CHF general(mol);
const auto source = Method<const H, KrWaveFunction, S>::Bind(h, paired);
const auto target = Method<const H, GhfWaveFunction>::Bind(h, general);
const auto reference = source.Run();
const auto transported = target.EmbedReference(source, reference);
const auto analysis = source.Stability(target);
const auto optimized = source.StableOPT(target);
msg::println("energy = {:.12f} Eh", optimized.result.Report().energy);
```

`source.Stability(target)` 消费运输后的实际目标 chart/Hessian，报告空间
约束已释放。目标 W=KR 保留 TR；general W 不强制 TR。`StableOPT(target)`
复用既有下降/SCF 循环，仅发布接受的低能解并恢复用户初猜；初始释放域
诊断保留在 `external_stability`，最终诊断保留在 `stability`。无接受步或
异常时恢复调用前目标结果；返回的运输参考仍可独立存活。共享同一个 backend
的两个绑定也遵守这个规则。接受结果的 checkpoint 使用目标身份及空群元数据。

源校验、索引与复制均使用目标 Mole allocator/owner。临时排序表为
`rank/stride * orbital_groups * sizeof(size_t)`，KR stride=2，其余为1；
ROHF 共用一个 orbital group，其余各物理密度通道一个。实际群校验的
准备 scratch 与结果存储另计，所有并存分配受现有 owner 额度约束。
这不是热执行零分配接口；BLAS/HDF5 的外部申请仍按既有规则另报。

同一受约束绑定的隐式破群优化、任意旋转轴与一般 active-space
转换仍未完成，当前明确拒绝；空间 spin-stacking 的受约束直接嵌入也拒绝。
不能将保群 Hessian 或上述有限释放范围当作完整 S3 验收。


## 固定轴子群与新的工作 gauge

`target.EmbedReference(source, result)` 也接受八个固定轴普通群或双群中的
真正子群（含相同群），以及已声明 TR 的释放。模型对先比较物理 H，再验证
Cartesian 操作包含关系；双群使用同一 lift/bar 约定。对于每个目标操作，
被翻转坐标的 origin 必须与源相同；沿不变坐标平移 origin 不改变该操作。
不允许借“转换”增加原来未证实的空间群或 TR，也不自动调整占据。

普通一维 irrep 直接使用已有 restriction，保持 C/能量/占据的列。
双群在源 MO 基中构造实际受限 monomial action，复用 `MonomialSALCInto`
及 `SymmetryKramersBasisInto` 得到目标 irrep/copy/row 和联合 TR gauge；
不能把原多维 irrep 的标签直接替换为较小群的整数。作用与 Theta 必须保持
源能量、占据、active 类，非零变换系数也必须保持这些类；这里要求精确
简并，不平均外部舍入后不等的伙伴能量。目标 C 由这一酉变换生成，原始
物理 S/h/D/F 与总能量保持；没有重新对角化另一个 Fock 来改变参考密度。

新结果保存目标定义、canonical 标签、active 标记和 C/占据 digest；实际
目标 AO 群/Theta 作用及 S/h/D/F 不变性均重新校验。指定的目标每块占据须
与运输后的实际占据一致。SCF/response 从新快照构造已有轨道策略，求解器
历史重新建立；不复用旧群的 DIIS/Krylov 历史。普通 C1 继续使用既有 NoSym
入口；双群 C1* 仍保留中心 2pi 的 fermion 作用，二者不混用。

例如已有 `h`、`mol` 时（以下在 namespace autoqc 内）：

```cpp
using H = std::remove_cvref_t<decltype(h)>;
using Parent = SymmetrySpec<DoublePointGroupTable<PointGroup::kD2h>,
                             NoSpinRestriction, RequireTimeReversal>;
using Child = SymmetrySpec<DoublePointGroupTable<PointGroup::kC2>>;
KRHF parent_backend(mol);
X2CHF child_backend(mol);  // H 为相应的 native X2C1e；4C 使用 DHF<opts>。
const auto parent = Method<const H, KrWaveFunction, Parent>::Bind(h, parent_backend);
const auto child = Method<const H, GhfWaveFunction, Child>::Bind(h, child_backend);
const auto reference = parent.Run();
const auto transported = child.EmbedReference(parent, reference);
const auto diagnosis = parent.Stability(child);
const auto optimized = parent.StableOPT(child);
msg::println("working group = {}, energy = {:.12f} Eh",
             unsigned(optimized.result.PointGroupState().Group()),
             optimized.result.Report().energy);
```

H 仍决定 native/RKB 表示，KR 不默认决定 2C/4C。`Stability(child)` 的
`spatial_symmetry=kPreserve` 表示保留**目标**子群；它已经可破坏源的较大群。
诊断返回的 reference 包含实际工作群/TR 定义。要求释放目标群的选项必须
配合 NoSym 目标，不能用有群的目标承接一个无约束 trial density。
`StableOPT(child)` 复用同一循环，只发布接受的低能解；第一次变约束诊断
保留在 `external_stability`，最后一次诊断在 `stability`，不重复求 Hessian。
新的群/gauge 身份进入 checkpoint，旧绑定不能静默重启它。

所有准备分配使用目标 Mole 的 allocator/owner。若保留 rank 为 r、目标群
阶数为 G、scalar SALC scratch 为 s，运输数值临时容量为
`(r*r+s)*sizeof(complex<double>)`（无 TR）；有 TR 时为
`(2*r*r+max(s,4*r*r+3*r))*sizeof(complex<double>)`。
另有 `(G*r + (TR?r:0) + r)*sizeof(size_t)` 索引、
`G*r + (TR?r:0)` phase bytes、`r*sizeof(SymmetryBasisLabel)` PMR labels。
结果 payload、Mole/control metadata、对齐和目标 AO 验证工作区并存时由
既有 owner 实时额度约束。运输结果没有常驻轨道求解 policy，故其
`report.point_group.workspace_bytes` 为0；这不表示准备零分配。正常 Run
仍报告自己的 policy workspace。第三方 BLAS/LAPACK/HDF5 内存另计。

本期验证包含 H2 与带 p 角动量/虚轨道的 Be，native/RKB 的全部固定轴子群
关系、TR 保留/释放及奇数电子 unitary 路径；独立重建密度与 C†SC，检查
目标 Hessian 和拉伸 H2 的真实降能，并验证失败回退与新 gauge 重启。
任意旋转轴/一般工作群识别和外部优化器联合 chart 的完整迁移仍属于
未完成的 S3 范围。实际稳定性域、KDIIS/SMH 与 X2C 来源检查见下文。


### 实际稳定性域

`SCFStabilityReport::domain` 从实际 W 与 chart 报告来源/工作群、spin/TR
约束及 real coordinate 维数；子群运输后的诊断保留来源 convention。
TR/multiplet 限制仍由既有坐标实施，不能把工作群内稳定称为无约束稳定。
RKB 默认固定电子子空间；显式 `kDiracStationarity` 加入合法同群电子—海态
方向，复用物理 response，报告 Dirac 鞍点而不做普通能量下降。电子分支按
policy 的 canonical active map 识别，允许其列不连续。
导数类型、frame 指纹和完整限制见 `docs/scf.md` 的稳定性域说明。
任意旋转轴/一般群识别、完整 branch-aware minimax 优化、外部优化器
联合 chart 的完整迁移仍未完成；X2C 来源检查见后节。

### KDIIS 联合坐标

八个固定轴双群的 native X2C1e/RKB 绑定现可使用 `RunWithOptimizer(SCFKDIIS{})`。
同一算法经 chart 的等距梯度、曲率与密度导数映射保留 row/copy/TR 伙伴；
指数的是完整合法生成元，不是对代表 pair 独立旋转。Reset 后重绑定 metadata，
未声明的标签/占据/活动空间变化拒绝，禁止把旧坐标历史带入新域。
实际 Be/6-31G 覆盖八群的 native/RKB、TR 保留/不约化；水分子覆盖 general/KR
及 DC/Gaunt/Breit。独立有限模型用谱指数验证全部相位、非正交 metric、
非连续冻结列和完整 partner 截断。证据位于 `tmp/template-design/double-group-kdiis/`。
SMH 联合微步见下节；可选外部优化器的完整联合支持仍待验收。


### SMH 联合 Jacobi

八个固定轴双群的 native/RKB SMH 现直接使用上述 multiplet/TR chart，
按实际占据、active mask 和 canonical labels 准备联合旋转。每个代表坐标
通过同一 row/sign/conjugation 映射更新全部成员；RKB 非连续海态列冻结。
输入 anchor 和中心模型势均须满足当前 Schur/TR 契约，不静默修正。
支持范围为现有 full-rank OAO 模型；任意旋转轴、外部 joint optimizer
和完整 minimax 并未因此开放。Peng–Ma–Liu 与 Peng–Hirao 的本地原文
保存在 `plan/symm/double_group/`；现有八组表无需改成随机矩阵生成器。


### OTR 实数与复数切空间

双群 OTR 优化与内部稳定性分析现消费实际 chart 的实维数，沿用原
物理 response 和合法联合旋转。实坐标不能通过 complex 缓冲区额外引入
虚方向。完整 metadata alias 检查由 response 公共预检复用。
OOO 当前独立矩阵 adapter 没有受约束的 row/TR lift，仍明确拒绝这类
组合；不能据 OTR 接入宣称所有可选优化器已迁移。完整 minimax、任意
旋转轴等限制仍保留。

### X2C 来源与双群组合

`X2CSAP`、四种 `X2CSNSO`、`X2CAMF`、`X2CMP`、`X2CMMF`
复用既有 provider，支持 native spinor 的同一 H/W/S 绑定。标量
`SFX2C1e`/`SFX2CSAP` 可绑定普通点群；不将标量 AO 冒充 spinor。
`TermTraits::kPointGroupScalar` 仅声明算符协变性，实际 S/h/F、几何与
row/copy/TR 检查仍执行。AMF/MP 原子参考采用原有球平均，不增加另一套原子 HF。

持久 provider 可用同步 `VisitSymmetrySources(consume)` 暴露同一 native
AO frame 的只读方阵。MP 提供 RKB 解耦矩阵的 LL/LS 两块；MMF 另外提供
冻结的 2C 密度。准备阶段逐块检查 shape、有限值、空间群和可选 TR
协变性；解耦块无需 Hermitian。仅最终 hcore 对称不足以接受破缺来源。
检查不复制矩阵、不分配 scratch、不投影修正来源；所借 provider 必须活到
同步运行结束，已有 MMF 所有权保留原 4C 结果。NoSym 不进入此检查。

MMF 的常数修正、MP 的显式预计算/回变换和模型身份沿用原契约，
受限优化器消费同一冻结物理模型及响应；这不代表 X2CCorr 活性 Hamiltonian
已经成为独立 SCF one-body provider。水/C2v 与 Ne/八群的精确测试范围、
误差和安装 SDK 证据见 `tmp/template-design/double-group-x2c/`。
