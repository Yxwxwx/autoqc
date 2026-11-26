# MP：参考绑定与 MP2

目前支持 NoSym 的 RHF / ComplexRHF、ROHF、UHF、标量 GHF resident incore MP2。
`MP<2>` / `MP2` 自动按 W 分派；`RMP<2>` / `RMP2`、`UMP<2>` / `UMP2`、
`GMP<2>` / `GMP2` 分别检查 R/U/G 家族，保留参考身份。
未注册的阶数和参考不能静默降级。
高阶 resident 入口另包含 `mp/series.hpp`；当前 SDK 预生成 3–6 阶，见文末。
单独包含 `mp/mp.hpp` 保持原有 MP2 的依赖和编译边界。

`MPSeriesProfile<n,T>::Kernels` 统一选择高阶 core、结果与方法所用的已编译 provider。
默认注册范围仍为 2–6；新增阶数通过显式 specialization 提供同一 provider 契约，
未注册阶数在编译期拒绝。这个扩展点本身不会自动运行生成器或供应 Enzyme 对象。

构建工具的显式 `--mp-compact-order n Prefix output.hpp` 可从同一方程直接生成
紧凑配方 provider，复用既有 einsum 和导数核；零方程保留原有零输出专化。
默认 `--mp-order` 与已安装 3–6 阶 provider 保持原出口。单独调用生成器只产出
配方。安装后的 `autoqc build` 另负责发现用户代码里的 MP 请求、生成缺失 profile
和链接注册。静态配方、动态计划和数值工作区须分别计费。见 [Wick 文档](wick.md)。

```cpp
#include "mol/mole_builder.hpp"
#include "mp/mp.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

int main() {
  constexpr auto spec = autoqc::Mole::Create()
      .Atom("O", 0, 0, 0)
      .Atom("H", 0, .757, .587)
      .Atom("H", 0, -.757, .587)
      .Basis("sto-3g").MaxMemory(64);
  const auto mol = spec.Build();
  autoqc::RHF hf(mol);
  const auto ref = autoqc::CorrelatedReference(hf, hf.Run());
  const auto result = autoqc::MP2(ref).WithFrozenCore(1).Run();
  autoqc::msg::println("E={} Ecorr={}", result.TotalEnergy(),
                       result.CorrelationEnergy());
}
```

`CorrelatedReference` 保留 typed W、实际 Hamiltonian/model 和 SCFResult 的共享所有权。
模型沿用既有借用协议：自定义 H 及其外部 providers 必须存活到方法完成，不能仅凭
结果 hash 恢复模型。bare driver 只接受身份完全匹配的默认模型；修改所借 H 后拒绝执行。
结果持有原 SCF 数据与 Mole resource lease，振幅不会借用已释放的阶段 scratch。

有效 MO 数读取 SCF report rank；RHF 扫描 0/2 occupations，ROHF/U/G 扫描 0/1，保留有序
occupied/virtual 选择。frozen core 从 occupied 序列前端排除：R 为共享空间轨道数，
U 为每个独立自旋通道的轨道数，G 为一般自旋轨道数；U 的计数必须不超过任一
自旋通道的 occupied 数。不从分配矩阵宽度推断占据。
canonical RHF/UHF/GHF 一次性检查 `C†SC=I`（1e-8）和
`C†FC=diag(eps)`（1e-6×scale）；非 canonical
轨道、非有限值、独立激发的零分母、点群结果与经事后能量修正的参考明确拒绝，不暗加 level shift。

ROHF 仍由 `RMP2(ref)` 调用，保留 ROHF 的共享空间轨道与原 determinant，
不运行 UHF SCF。采用物理 Fα/Fβ 的 occupied/virtual block-Fock 分区；分别在
两自旋 oo/vv 内半正则化，`Fov` 留在扰动中。额外 singles 为
`t_ia=-conj(F_ia)/(eps_a-eps_i)`、`E2_singles=sum F_ia*t_ia`，
不会用 effective Roothaan orbital energies 代替物理自旋 Fock。
支持 alpha 或 beta majority 的嵌套占据；不支持同时有 alpha-only、beta-only
开壳列的非高自旋 determinant。

ROHF frozen core 按原共享列次序取前几个双占据轨道，并在半正则化**之前**排除，
不旋转冻结/活跃子空间。这个顺序与 PySCF 先对全部 oo/vv 半正则化再 frozen-mask
不同；非零冻结核验证使用相同的受限子空间约定，不宣称等于其默认冻结顺序。
结果拥有 `SemiCanonicalCoefficients(spin)` / `SemiCanonicalEnergies(spin)`、
`SinglesAlpha/Beta()` 和 `AmplitudesAA/AB/BB()`；这些 view 的列顺序为 active
occupied 后接 virtual，不能把返回振幅直接解释为原始共享 C 的坐标。
`Report().singles_correlation_energy` 单独报告 singles；三块能量只计 doubles。

采用 chemists `g_iajb=(ia|jb)`，AO2MO 已对第 0/2 腿共轭。
R 的原始振幅 `t_ijab=-conj(g_iajb)/Delta_ijab`，
`Ecorr=sum_ijab (2*g_iajb-g_ibja)*t_ijab`；联合 pair 交换不等于两个独立反对称组。
U 使用独立的 Cα/Cβ 与 aa/ab/bb 三块。aa/bb 储存原始全指标反对称振幅，
`v_ijab=g_iajb-g_ibja`，`t=-conj(v)/Delta`，每块能量为 `sum(v*t)/4`；
ab 保持不同自旋域的矩形形状，`t=-conj(g)/Delta`，能量 `sum(g*t)`，无额外乘二。
结果以 `AmplitudesAA/AB/BB()` 返回只读 NDArray；不展开完整自旋轨道张量。

G 的 C 按 alpha/beta AO 行排列。显式累加四组 σ/τ 的空间 AO2MO，槽位 0/2
各共轭一次，再形成 v。`Amplitudes()` 为原始全域 ijab 反对称振幅，能量 `sum(v*t)/4`。
复数 GHF 不使用实 s8 MO 对称性，不调用相对论积分或将其转换成 UHF。
`Report().spin_occupied/spin_virtuals` 对 U/ROHF 给出两个自旋域；G 仅第一个槽位记录
一般自旋轨道总数。`block_correlation_energies` 对 U 依次为 aa/ab/bb，G 仅第一个槽位。
这些新增块统计当前 R 路径为默认零值；R 总数仍读取 `occupied/virtuals`。

能量/非驻定残差由构建期方程生成，不在运行时执行 Wick 或字符串查找。
自定义 Coulomb scale 来自实际 model，参考常数已包含在 Eref 中，只加入一次。

当前路径显式形成完整 S1 AO ERI，并调用已有 AO2MO；内存不足拒绝，不隐式 restore/spill。
分配来自 Mole allocator，阶段数据使用显式 BudgetAllocator；振幅独立持久分配。
已知数值 buffers/AO2MO 容量预检，GTO 自身准备继续执行它的资源检查。
`Report().controlled_peak_upper_bound_bytes` 是阶段逻辑峰值加持久结果的上界
（ROHF 另含半正则 C/energies/singles），
不等于 backing capacity、进程 RSS 或包含全部第三方内部 scratch 的预测。
已知 GTO 外部 payload 单独预留；BLAS/GTO 未知内部容量明确报告为 external。

`WithBackend` / `WithExecution` 配置积分和 AO2MO，遵守现有 OMP/BLAS 预算。
准备从 OMP team 外调用；生成的 MP2 pointwise/dot 目前串行，未宣称完整方法零 malloc。
U/G 顺序复用两个最大块 scratch；GHF 的四个自旋通道共用一次 AO2MO workspace
准备并逐通道累加，准备成本计入完整 Run；没有跨调用数值缓存或隐式全自旋 AO 积分。
同自旋重复指标显式为零；没有合法独立 pair 时不准备 ERI/变换 workspace。
单电子 U/G 参考在剩余 4096 字节预算下返回零振幅，并验证全部资源释放。

### 球谐 RMP2 的 MPI 与暂存

包含 `mp/distributed.hpp` 后，实或复数 RHF 参考可调用
`RMP2(ref).Run(context)`。各 rank 传入同一数值参考，通常由 collective SCF 生成。
有效 MO 秩、占据选择、系数与轨道能在计算前匹配。现有球谐 Coulomb shell
变换直接生成各 owner 的 MO 面板。每个 rank 按占据指标 `i` 持有完整的 `a` 行组，
因此 `a,b` 交换在本地完成。生成的能量核和本地路径使用同一方程。

`result.Amplitudes()` 返回形状为 `(no*nv, no*nv)` 的只读 GA 视图，
逻辑坐标为 `(i*nv+a,j*nv+b)`。振幅不需要全局 gather。用 `LocalTile` 借用
本地 tile，结果及其借用均须在 context 关闭前释放。
报告中的能量和残差范数已归约，内存及暂存字节数按 rank 报告。

驻留入口无需 HDF5。启用 HDF5 后，`Run(scratch)` 接受
`StorageScope::kRankLocal` 会话。扣除实时预算中的振幅、变换工作区和已知外部
容量后，尽量保留本地半变换行。超出部分写入 HDF5，全体 rank 均可驻留时跳过
创建文件。正常完成后移除半变换文件。此入口当前覆盖闭壳 RMP2 的能量和振幅。

### UMP2、开放壳 RMP2 和 GMP2 的分布式执行

包含 `mp/distributed.hpp` 后，这三种方法也接受 `Run(context)`。每个 owner
持有一个或多个占据轨道 i 的完整 (j,a,b) 块，因此同自旋的虚指标交换在本地完成。
UMP2 和开放壳 RMP2 返回 AA、AB、BB，GMP2 返回一般自旋的反对称块，
并在标量 AO→MO 中保留复数自旋混合。开放壳 RMP2 沿用半正则分区，
`Singles(spin)` 返回相应的半正则 singles 矩阵。

`Run(scratch)` 使用 RankLocal 会话，先在预算内尝试调整变换 tile 并保留全部
半变换。最小驻留方案仍超预算时，分配有界 HDF5 缓存和传输工作区，按剩余
预算保留完整半变换行，其余行写盘。振幅结果按 owner 驻留，并保持参考资源存活。
此入口覆盖分布式基态能量和振幅。

启用 Enzyme 后，`mp/distributed_response.hpp` 的
`SpinMP2DistributedResponse<T, interaction>` 可对同样 owner 布局的实或复数
MO 库仑积分和振幅做 E/R、JVP 与 VJP。输入 tile 采用 (i,j,a,b) 轴序，
反对称由 owner 本地完成，相应能量权重为 1/4。异自旋使用原始 Coulomb
块及权重 1。轨道能的输入和切向量依次对应 i、j、a、b，VJP 在所有 rank
返回归约后的四组实能量伴随。共享轨道能的两个角色须在调用方相加。
能量种子只由 rank 0 提供。工作区由调用方提供，各 rank 不交换完整张量。
UMP2 和 GMP2 均可用 `RunWithCorrelationGradient(context)` 反传分子 AO→MO。
UMP2 的 `CoefficientGradient(spin)` 和 `OrbitalEnergyGradient(spin)`
按两个 UHF 自旋通道返回。GMP2 返回一套复数 MO 系数梯度，行按 α、β
分量叠放，轨道能梯度仍为实数。`Result()` 返回对应的分布式 MP2 结果。
同一入口接受 RankLocal `ScratchSession`。半变换的驻留前缀与写盘后缀
沿用原布局，MO 面板最后一次读取后，原值的位置转存其伴随。AO 窗口
按 producer 分段重算，最终归约仅发送系数矩阵和轨道能向量。

ROHF 的 RMP2 同样支持该入口。它返回共享空间轨道的 `CoefficientGradient()`
和两路物理 AO Fock 的 `FockGradient(spin)`，包含 singles、aa/ab/bb 的贡献。
Fock 梯度按全矩阵内积与 Hermitian 扰动配对。占据、冻结轨道选择和 AO overlap
固定。Fock 导数用全 occupied/virtual 块的 MP2 振幅收缩，因此无需对半正则轨道的
本征向量求导。MPI 各 rank 持有原有双激发振幅的本地 tile，计算第一占据轴的
Fock 响应时只中转一个 tile，最后归约两套 MO Fock 梯度。
接口没有 SCF 响应或核位移导数。

`mp/checkpoint.hpp` 为 UMP2、开放壳 RMP2 和 GMP2 提供相同的
`SaveCheckpoint(session, result, name, generation)` 和
`LoadCheckpoint(context, path, generation)`。文件保存振幅、能量与残差，
可按另一 rank 数重新分配 owner。恢复验证参考数值身份、冻结核与完整代号。
开放壳 RMP2 用原共享轨道和 Fock 重建半正则轨道及 singles，并校验其
数值指纹，以保护文件中 doubles 振幅的轨道基。重新半正则化必须产生
与写入时一致的数值轨道。

### 分布式 RMP2 的 MO 导数

启用 Enzyme 的 SDK 中，包含 `mp/distributed_response.hpp` 后可以直接调用

```cpp
const auto differentiated = autoqc::RMP2(ref).RunWithCorrelationGradient(context);
const auto dc = differentiated.CoefficientGradient();    // [AO, effective MO]
const auto de = differentiated.OrbitalEnergyGradient();  // [effective MO]
const auto& result = differentiated.Result();
```

它返回实数或复数球谐 RHF 的相关能、原布局的分布式振幅，以及每个 rank
都可读取的 MO 系数和实轨道能梯度。梯度以固定参考中的系数和轨道能为
独立变量，复数系数采用实内积。冻结轨道梯度为零。该接口没有 SCF 响应
和核位移导数。结果与借用视图须在 context 关闭前释放。

实现按 owner tile 计算隐式振幅伴随，随正向发布的 MO 积分块立即拉回，
因此积分伴随只需一个 owner tile。已消费的半变换行原位让给其伴随，
然后逐 AO 窗口反向传输并重算球谐 Coulomb 积分。系数和轨道能的归约
只涉及这些小矩阵和向量。

启用 HDF5 后，`RunWithCorrelationGradient(scratch)` 接受
`StorageScope::kRankLocal` 会话。规划先为正反两程留足工作区，
剩余预算按完整行驻留，超出部分使用每 rank 一份暂存分片。
有写盘时，使用一个 owner tile 缓冲消费分片中的正向行，并将伴随写回同一位置。
反向 relay 在所有分片的写阶段结束后重开读句柄。
原始或伴随半变换的完整副本不需要同时保留。纯驻留执行不创建文件。
结果报告分别给出本 rank 的驻留与溢出容量、两程合计读写逻辑字节数和 HDF5
传输用时。容量不足以准备最小方案时返回 workspace 错误。
成功完成后删除暂存文件。失败后由会话的清理策略管理残留分片。

包含 `mp/checkpoint.hpp` 可持久化实数或复数分布式 RMP2 的振幅与能量。
`method.SaveCheckpoint(session, result, "rmp2.chk", generation)` 使用一个串行
或共享 `ScratchSession` 提交完整文件。`method.LoadCheckpoint(context, path,
generation)` 按当前 communicator 的 owner 分配并读取振幅，可在不同 rank 数
重新打开同一文件。恢复需要相同的参考态、实际 MO 系数和轨道能、冻结核以及
Coulomb 缩放。共享路径须对参与的 ranks 可访问。

文件保存逻辑 `(ia,jb)` 数组，校验和按照确定的占据轨道行块计算，与 rank 数
无关。读取前校验参考身份和容量，读取后校验振幅与能量的完整性。写入和读取
复用已有 HDF5 后端，以最多 64 KiB 的每 rank 传输缓冲直接处理本地块。
这份文件恢复 RMP2 结果，相关梯度仍由现有响应入口计算。

`mp/distributed_response.hpp` 的 `RestrictedMP2DistributedResponse<T>`
借用同布局的 `g(ia,jb)`、`t(ia,jb)` 和各 rank 一致的实数占据与虚轨道能。
`ValueResidualInto` 和 `JvpInto` 覆盖调用者提供的残差 tile，返回各 rank
都能读取的同一个能量或能量切向。调用者按 `WorkspaceElements()`
提供每 rank 的工作区，容量随一个 owner tile 而变，空 rank 只需小向量。

`VjpInto` 仅在 rank 0 接收逻辑能量种子，使用各 owner 的残差种子覆盖
积分与振幅 adjoint。轨道能 adjoint 在各 rank 求和，返回值在每个 rank 相同。
复数数据使用实内积，轨道能方向及 adjoint 保持实数。
所有操作集体校验布局、引用及别名。导数调用使用已链接的
`autoqc::mp_autodiff` Enzyme provider，支持有限输入与中间值。
此低层接口计算调用者提供的 MO 输入的导数。

独立验证：水/STO-3G 四 AO 全域变换加显式自旋求和、冻结核、预算耗尽/释放、
共享寿命、自定义缩放 H 和复轨道列相位；另以同一份仓库基组对齐 PySCF 2.14。
另测 Li 的不等自旋域 UMP2、复数自旋混合 GHF 的实际 SCF 与四 AO 全域求和
（包括逐振幅共轭）、水的非零 aa/bb 闭壳极限。PySCF complex GMP2 的默认
incore AO2MO 不支持该输入，参考通过其 `ao2mofn` 接口使用独立 NumPy 四自旋变换；
没有修改 PySCF 方法方程，也没有将该检查当作默认性能基线。
ROHF 的 H₃/OH/STO-3G 与固定 PySCF ROMP2 半正则/singles 函数及独立 NumPy
AO 全域求和交叉验证；另测 β-majority、非连续 D/O/V、闭壳 gauge 旋转、冻结子空间、
自定义 H、输出/预算失败和结果寿命。闭壳水回到 RHF MP2，singles 为数值零。
R/U/G CCSD 与原生 ROCC 的既有能力见 [cc.md](cc.md)。任意阶 MP、完整方法 HVP 与 MPI/OOC AD 尚未完成；
下述局域 E/R 导数须经物理字段和隐式响应才能得到轨道梯度。

紧凑生成的 MP provider 提供 `StaticBytes()` / `StaticIdentity()`，计量共享的配方数组，
不把可执行代码或第三方内部内存计入数组容量。高层 `MP<n>.Run()` 与轨道 workspace
在准备期登记到已有 Mole/process 预算，成功准备后保留到各资源 owner 销毁；重复使用同一表
不重复计费。失败的首次准备撤销临时登记。默认 full provider 没有新增计费分支。
登记复用 `utils/resources.hpp` 的 `ReserveProgramBytes<Provider>(owner)`，与 CC 共用协议。
低层显式 allocator workspace 的调用者仍须将 provider 静态表与动态 `Bytes()` 分别计费。
数值 backend 在开始执行后失败会使输出无效，但已成功准备的表登记仍保留。

## 局域 MP2 E/R 的 Enzyme 导数

`mp/response.hpp` 提供生成方程的数值导数，链接 `autoqc::mp_autodiff`；
启用 `AUTOQC_ENABLE_AUTODIFF` 的 native SDK 自动链接此组件。
普通消费者不加载编译插件。组件依赖 `autoqc::autodiff`，基础 AD 组件不依赖方法。

`MP2Kernel` 明确选择以下相关能或残差（均为原始 full-index 值）：

| kernel | 输入槽顺序 | 逻辑输出 |
| --- | --- | --- |
| `kCanonicalEnergy/Residual` | v[ijab]、t[ijab]；residual 再加 eps_o、eps_v | 1 / ijab |
| `kRestrictedEnergy/Residual` | g[iajb]、t[ijab]；residual 再加 eps_o、eps_v | 1 / ijab |
| `kOppositeSpinEnergy/Residual` | g[iαaαjβbβ]、t[iαjβaαbβ]；residual 再加 eps_oα、eps_oβ、eps_vα、eps_vβ | 1 / iαjβaαbβ |
| `kSinglesEnergy/Residual` | F[ia]、t[ia]；residual 再加 eps_o、eps_v | 1 / ia |

`MP2KernelInputs<kernel,T>` 是固定数量的只读局域 NDArray。支持 double 和
complex<double>。g/v/F、振幅和 energy slots 都是活跃数值；有限数值域内，
复数按实内积求伴随，保留方程本身的共轭。物理 orbital energies 的方向应为实数；
接口对同一多项式的复数扩展求导，不改变高层方法的物理能量/轨道约束。

`MP2JvpInto<kernel,T>(inputs,directions,tangent,workspace)` 覆盖 tangent；
`MP2VjpInto<kernel,T>(inputs,seed,adjoints,workspace)` 累加 adjoints 并保留 seed。
每个 direction/adjoint span 对应整个输入 `Storage()`，包含未被 view 引用的部分；
tangent/seed 是 row-major 逻辑输出，能量长度为1。输入可带 origin、affine stride、
负 stride、共轭和重复读取，物理 adjoint 通过已有 range pullback 累加。
不授予 s8 或其他非 affine layout，也不自动投影振幅或猜测指标域身份。

令 S 为各输入逻辑元素数之和，M 为最大单个输入的逻辑元素数，O 为输出元素数。
`MP2JvpWorkspaceElements` 查询 `2S+O` 个 T，`MP2VjpWorkspaceElements` 查询
`2(S+O+M)` 个 T；空 residual 输出两者均为0，空求和的能量仍有一个零输出。
数值 slots 包含逻辑输入及其 direction/adjoint、primal 输出、私有 seed 和顺序复用的
range pullback scratch。固定大小的 metadata 栈帧和异常运行时容量不计为数值 workspace。
每次调用各自拥有 scratch，无跨调用 tape，不申请新数值堆内存。

rank/shape、借用 metadata、溢出、完整 storage 长度、workspace 和非法 alias
均在写出前检查；输出不能覆盖输入 descriptor、direction/adjoint 控制数组或
shape/stride metadata。调用者负责全部借用对象的寿命与调用期间不变性。
已预检错误保持输出；执行期异常发生后，部分输出或 scratch 可能无效。
本接口不创建线程；可在已有 OMP team 中使用独立输出与工作区调用。

实现从同一 TensorEquation 发射有限域的实虚分量数值入口，Enzyme 在构建期
生成 JVP/VJP；没有手写 MP2 导数方程，也没有生产有限差分 fallback。
原 descriptor primal 出口保持其既有行为，不因微分改变 NaN/Inf 或零项语义。
测试独立枚举物理坐标，并核对原 primal、有限域 primal、解析导数、实内积对偶、
联合方向差分、空域、重复调用、seed/canary、低预算/alias/metadata 拒绝与并发 scratch。

这些是未收敛振幅下的局域相关能/残差导数，尚未组合参考能、AO2MO ActiveC、
ROHF 半正则化依赖、隐式响应或分子总能梯度。它们不代表完整 MP2/CCSD 自动微分、
OO/HVP、MPI/HDF5 或安装后按需生成已经完成。

GMP2 的标量 GHF AO→MO 已复用 AO2MO 的共同四自旋通道入口，
顺序仍为 00/01/10/11；准备一个数值 workspace，复用调用方 panel。
同一层已有当前 C 的通道 JVP/VJP 与共享 C 梯度累加，见 [ao2mo.md](ao2mo.md)。
真实复数自旋混合 Li 轨道的系数导数独立通过，但这不等于 GMP2 总能梯度：
非正则残差、h/F/参考能更新和隐式振幅响应仍未接通。

## 非正则 block-Fock 方程

`MakeBlockFockMP2Equations(MP2Block, resource)` 在 host 端建立精确 E/R 图。
构建时生成 `mp/kernels.hpp` 中的以下冻结计划，均提供 `Execute`、workspace 查询
及与 CC 相同的 `JvpInto` / `VjpInto`，导数链接既有 `autoqc::autodiff`：

| 方程 | EnergyPlan / ResidualPlan 前缀 | 输入顺序 |
| --- | --- | --- |
| 一般反对称自旋轨道 / aa / bb | `BlockFockMP2` | v、t、Foo、Fvv |
| restricted spatial | `RestrictedBlockFockMP2` | g、t、Foo、Fvv |
| 不等 alpha/beta 域 | `OppositeSpinBlockFockMP2` | g、t、Fooα、Fvvα、Fooβ、Fvvβ |
| 一个自旋的 singles | `BlockFockMP2Singles` | Fov、t1、Foo、Fvv |

能量计划仅接收前两个端口；R 的振幅是原始全指标值，不含额外 pair 权重。
占据腿收缩 `-sum_k F[k,i]*t[...,k,...]`，虚腿收缩
`+sum_c F[a,c]*t[...,c,...]`，复数情形不能互换 F 的两条轴。
源项为 `conj(v_ijab)`、`conj(g_iajb)` 或 `conj(F_ia)`；能量沿用既有 RS
二阶收缩。这不是 doubles-only Hylleraas 泛函，也没有把 off-diagonal F 冻结。

计划复用既有 einsum/BLAS/导数 primitive，准备时绑定布局和显式 allocator；
Execute/JVP/VJP 的 numerical workspace 由调用方预检分配。无 eigensolver、
运行期符号展开或路径搜索。全部资源、alias、seed 和线程契约同
[einsum 导数](autodiff.md)；VJP 使用完整原始 Storage 累加。
普通 `MP2(ref).Run()` 的 canonical/ROHF 半正则入口保持原行为。
这些局域方程本身只提供固定参数导数；物理 trial、隐式总梯度和
OO-RSMP2 驱动见后文，MPI/outcore 尚未实现。

独立的 2×2 singles 小模型还组合了新 R 的 JVP/VJP 与已有 GMRES：
先求振幅，再解 `R_t†z=-E_t`，以 `E_p+R_p†z` 验证完整参数方向导数，
并与每个偏移重新求解振幅后的能量差分比较。这是固定 Fov/Foo/Fvv 参数的
隐式响应证据，不是 SCF/MO/参考能依赖已接通的分子梯度，也不对迭代历史求导。

局域测试另将生成的 block-Fock E/R 接到独立坐标上的矩阵自由 GMRES：一般
自旋轨道 doubles 用两个严格反对称 pair，restricted doubles 用 `(ia,jb)` 联合
交换，ab 与 singles 保持 dense。正向为 Expand → 生成 R/JVP → 规范取样；
反向按真实的取样 VJP → 生成 R VJP → Expand VJP 顺序执行，方程的 1/4
保持原定义。实/复数测试检查完整残差、伴随方程及参数改变后重新解振幅的
能量差分，准备后受控分配计数不增长。这是低层坐标/响应组合验证，尚未把
普通 `MP2(ref).Run()` 改成公共的非正则/OO 方法，也不代表四参考完整 OO。

## 当前物理轨道的 RSMP2 绑定

显式包含 `mp/orbital.hpp`。`MP2OrbitalWorkspace` 借用一个已有的
`CorrelatedOrbitalWorkspace<Reference>`，保存同一 H/W 的局域非正则 E/R 计划，
保留实际 Hamiltonian provider。RHF/ComplexRHF 使用空间 doubles；UHF 使用
独立 aa/ab/bb；ROHF 使用共享 C、物理 Fα/Fβ 和各自 occupied/virtual 投影，
不转 UHF；标量 GHF 使用完整一般自旋 Fock 与反对称 v。全部保留 singles，
RHF 的同一空间 singles 能量计两次。返回能量含当前 Eref，参考常数只加一次。

构造支持 `MP2OrbitalWorkspace(fields, frozen_core, execution)`，冻结语义与
既有 MP2 一致；另一个重载接收每个 Fock channel 的有序 occupied/virtual
列 spans。后者复制所选列，检查 rank、occupation、重复及不相交角色，允许
非连续顺序和虚空间子集。原始完整 occupied 密度仍参与物理 F/Eref，不能因
相关空间冻结而删掉其平均场。这里是相关空间选择；后文 OO driver
另对外层轨道 chart 明确施加冻结 mask。

| 调用 | 数值契约 |
| --- | --- |
| `AmplitudeElements()` / `FieldElements()` | 局域容量查询，不求值、不分配、不通信 |
| `Update()` | 从父工作区的当前字段刷新 source/Foo/Fvv，并记录数值 revision |
| `ValueResidualInto(q,r)` | 返回复数/实数总能，覆盖独立坐标残差 r |
| `JvpInto(q,dq,dfields,dr)` | 返回能量切向，覆盖残差切向；空 dfields 表示零方向 |
| `VjpInto(q,seed_E,seed_R,bar_q,bar_fields)` | 实内积下分别累加两个 adjoint，保留 seeds |

父工作区任何 Update/JVP/VJP 都推进数值 revision；随后须显式刷新方法参数，
否则上述数值调用在写出前拒绝。不是凭地址或 shape 复用旧数值。
`dfields` / `bar_fields` 对应父工作区 `Values()` 的完整顺序，使用同一个
`ReferenceEnergyOffset()`；其值、切向、伴随按既有 ActiveC 和真实 chart 组合。
父工作区的 trial 应由合法 S-正交轨道产生；低层原始字段方向仍定义实际数值
映射的代数延拓，不隐式归一化输入 C 或投影原始方向。

独立 q 顺序为各自旋 singles（i,a），然后 doubles：RHF 为复合 `(ia,jb)`
矩阵下三角；GHF 为 `(i>j,a>b)` pair 矩阵；UHF/ROHF 依次 aa pair、矩形
ab（ijab row-major）、bb pair。代表值无额外权重；残差采用规范取样，范数是
独立坐标 Euclidean 范数。伴随使用真实的取样 VJP 和 Expand VJP，不能把
primal pack 当作 Expand 的转置；所有能量系数留在生成方程中。

准备期通过 Mole allocator/剩余预算分配选列、参数缓存、full-index lowering、
导数临时值及最大共享 scratch。`Bytes()` 含该对象和其受控逻辑分配量（包括 metadata），
不含父物理工作区、调用方 q/r/z/Krylov/字段梯度或第三方内部容量。
当前 lowering 明确使用生成 dense E/R 的完整局域 T/R 缓冲；未宣称是压缩
收缩器或已取得压缩内存/性能收益。执行不增长 metadata、不申请新数值内存、
不隐式 spill/restore 或调用 Wick/path search。父工作区必须覆盖其整个寿命；
同一实例不重入，并发调用使用独立的实例、输出和 workspace。
shape、revision 和 alias 在写出前检查；运行中的后端故障可能使输出无效，
不提供事务回滚。JVP/VJP 继续链接 `autoqc::autodiff`，普通 canonical MP2
不因此依赖该头文件或 AD。

维护测试在真实分子四参考上，用独立全域循环检验非驻定 E/R，组合生成
JVP/VJP、矩阵自由 GMRES t/z、物理字段/系数 VJP 与实际 chart VJP，再用
同 chart 重解 t/z 的能量差分检验轨道方向导数。该低层验证与下面的
高层 OO 驱动测试分开，不证明 Hylleraas、relaxed HVP、MPI/OOC AD 或外部速度验收。

## 高层 OO-RSMP2（保留 singles）

启用 `AUTOQC_ENABLE_AUTODIFF` 的 SDK 可直接调用：

```cpp
#include "mp/orbital.hpp"

// ref 是上述 typed CorrelatedReference；backend/execution/frozen 设置从 MP2 继承。
const auto result = autoqc::OO(autoqc::MP2(ref).WithFrozenCore(1))
    .WithGradientTolerance(1e-6).WithMaxIterations(50).Run();
autoqc::msg::println("converged={} E={} |g|={}", result.Converged(),
                     result.TotalEnergy(), result.Report().gradient_norm);
```

这里明确采用 block-Fock H0 的 **RSMP2，包含 singles**，没有替换为 doubles-only
Hylleraas。MethodType 保留实际 Hamiltonian 和参考 W，并以
`OrbitalOptimizedSpec<MPSpec<2>>` 表示优化规范。当前仍只支持 NoSym 的标量四参考。
每个 trial 更新全部物理 h/g/F/Eref，通过现有 GMRES 解 t 与 z；以
`L=Re E+Re(z†R)` 的完整字段 VJP、四腿 AO2MO pullback 和实际 chart VJP
得到梯度，不微分 GMRES/DIIS 的迭代历史。复杂数值使用实内积优化 Re E；
实虚能量分开报告。内层失败不冒充轨道收敛，也不暗加 level shift。

外层复用 `utils/newton.hpp` 的有限历史 BFGS，加最大步长和 Armijo 回溯。
所有历史始终在原始 C0 的固定 pair-product chart 中；不重设 chart。
线程预算继承 MP2 的 `ExecutionPolicy`；内层 solver 的 BLAS 线程数由统一
`ThreadingPlan` 决定（serial/outer 为 1），局部线程 scope 在返回时恢复。
`OOMP2Options.inner.execution` 不覆盖方法执行策略，不在 worker 改全局线程设置。
GTO 不接受 inner-BLAS 调度：共享 AO-source helper 将该准备阶段设为 serial，
MO 变换和相关数值阶段继续保留原策略。
RHF 共享轨道，ROHF 共享 D/O/V 的全部合法跨占据旋转；UHF 两套独立旋转由同一个
实坐标优化器联动；scalar GHF 旋转一般复数自旋轨道。准备时一次检查 `C†SC=I`，
不要求 ROHF 的物理 Fock 在共享轨道下对角。冻结核既从相关求和排除，也从 chart
的两个端点排除，其占据仍参与 F/Eref。有效列数使用 SCF rank。

`OOMP2Options` 配置内层容差、迭代限制、历史数、步长及回溯次数；`WithOptions`
负责预检。`WithMaxIterations(0)` 只计算初始点的能量、t/z 和真实梯度，可能返回
未收敛但有效的初始状态。`Report().output_valid` 区分可用的未收敛结果与内层失败；
无有效结果时数值 view 拒绝读取。最终回溯失败返回最后接受点的完整状态，状态为
`kStagnation`，不把最后一个拒绝点的振幅或梯度混进结果。若仍有 BFGS 历史，先在
重新验证该点后清空历史并重试最速下降；空历史下再次失败才报告停滞，恢复失败则
标记结果无效。`Report().bfgs_restarts` 记录重置次数，不增加工作区或放宽下降条件。
不保证非凸 RS 泛函存在
局部极小值或任意初始参考都收敛。

结果独立拥有 `Coefficients(set)`、`Amplitudes()`、`Lambda()`、`Coordinates(set)`、
`OrbitalGradient(set)`、`Pairs(set)`，并保留原 typed reference 和 Mole resource lease。
数值 views 只读且禁止从临时结果取得；优化轨道并非新 SCF 解。独立振幅布局沿用
`MP2OrbitalWorkspace`：singles 在前，R/G 一块 doubles，U/RO 为 aa/ab/bb。
`Pairs` 和每组 coordinates 一一对应。`Lambda()` 是独立残差坐标中的 z，
不能直接当作未经度量/归一化转换的 full-index 振幅。模型及其外部 provider
沿用已有借用寿命契约。

数值、Krylov、BFGS、chart 元数据及 adjoints 均在迭代前按 Mole allocator 准备；
trial 不增长受控分配。`result_bytes` 计结果动态 payload/元数据；
`resident_allocation_bytes` 计它与迭代期同时存活的 AO ERI、物理/相关 workspace、
solver/chart/scratch 动态分配，不含既有 SCF、调用栈、allocator backing 或 RSS，
也不是整个 Run 准备期峰值。GTO 已知 external payload 另报；第三方 BLAS/LAPACK
内部 workspace 不受此计数控制。当前 resident full-field lowering 保持显式预算，
不宣称 bounded-integral、packed-kernel、热执行进程零 malloc 或性能加速。

实验性 KeepSingles OO-CCSD 与独立 OCCD 见 [cc.md](cc.md)；解析 relaxed HVP、相关方法 MPI/HDF5 与
PySCFAD/hast-ucc 的性能验收仍是后续工作。本地入口在 MPI 构建中使用同一数值路径，
不隐式进入 collective。

保留的失败算例：水/STO-3G 的完整空间 RSMP2（含 singles）在当前下降搜索中
趋向 singles gap 塌缩，返回 `kStagnation`，不宣称驻点；独立 AO/NumPy
block-Fock 半正则计算复核了其能量，初始点轨道 Hessian 有负曲率。
ComplexRHF 相位版本和 ROHF 闭壳极限同样保留为失败行为测试。
这不等于常见 doubles-only OO-MP2 的性质，二者不得混用。

trial 还检查 `||z|| ||R|| + ||t|| ||L_t||` 与原始能量虚部，阈值沿用内层
求解容差在参考能量尺度上的要求，并保留浮点舍入下限。gap 塌缩时，小的绝对
残差不能单独证明能量可靠；未通过检查的 trial 被拒绝，返回前恢复上一有效点。
不会截掉虚部或改变 MP 泛函。该残差加权量是数值一致性指标，不是条件数或
总能量误差的严格界；返回 `kStagnation` 仍不代表驻点。

## Doubles-only Hylleraas OO-MP2

显式编译期选择，与默认含 singles 的 RS 方法及其结果类型区分：

```cpp
const auto result = autoqc::OO<autoqc::MP2Functional::kHylleraas>(
    autoqc::MP2(ref).WithFrozenCore(1)).Run();
```

H/W 和冻结、backend、execution 设置继承原 MP2；MethodType 的优化规范为
`OrbitalOptimizedSpec<HylleraasMP2Spec>`。`Report().functional` 保存实际选择。
`MP2OrbitalWorkspace<Reference, MP2Functional::kHylleraas>` 提供同样的
ValueResidual/JVP/VJP 接口，编译期仅准备 doubles；R/G 一块，U/RO 为 aa/ab/bb。
独立振幅中不留空 singles 槽，ROHF 仍保持同一共享轨道和 D/O/V 外层约束。

设 `R=s+A t`，`B=<Phi|V|u1>`。显式计算
`H2=Re(Eref+B+<t,R>_M)`，等价于物理 Hermitian block-Fock H0 下的
`Eref+2 Re B+<t,A t>_M`，不要求 t 已收敛。完整原始振幅的度量为：

| 块 | `<t,r>_M` |
|---|---|
| R spatial | `sum conj(t_ijab)*(2*r_ijab-r_ijba)` |
| G、aa、bb | `sum conj(t_ijab)*r_ijab/4` |
| ab | `sum conj(t_ijab)*r_ijab` |

度量与压缩代表重数分开；Expand VJP 继续负责代表坐标的真实累加。
JVP 包含 `Re(dB+<dt,R>_M+<t,dR>_M)`；VJP 在能量 B 的 pullback 外，
给 R 增加 `M t` seed，给 t 显式增加 `M R`。因此包含 source 的两次贡献和
block-Fock 的二次项，没有在冻结振幅下只微分 B。泛函输出实值；复数 energy seed
只有实部贡献，残差及其 seed 仍保持复数实内积语义。

在解出 R=0 后，H2 等于 doubles-only 的二阶能量，H2_t 为零。
高层沿用同一 t/z 求解与真实 chart pullback，保留独立内层收敛检验；此时 z
通常接近零，不能与默认 RS 能量收缩对应的 Λ 混用。HVP 仍需振幅响应，
当前 BFGS 不代表解析 Hessian。所有缓冲仍在准备期计费；Hylleraas JVP/VJP
会重算 primal R，未增加跨调用 tape、额外 full-tensor 数值缓存或热分配。

默认 `OO(MP2(ref))` 的含 singles RS 定义不变，完整空间水的三个失败算例继续
保留。两种泛函必须分别比较，不能用 Hylleraas 的驻点掩盖 RS 的未收敛结果。

OOMP2 与 KeepSingles OO-CCSD 复用 `wick/oo.hpp` 的结果寿命与固定 chart
BFGS/Armijo 调度。初始逆模型从单位阵开始，之后以最近接受的正曲率
`min(1,(s·y)/(y·y))` 缩放单位阵；历史清空时恢复单位阵。非有限或非正缩放不采用。
上限保留原单位逆模型的保守尺度，避免小曲率放大初始逆模型。
公开类型、RS/Hylleraas 数学定义、Armijo 条件与容差保持不变；共享调度不将
两类泛函或其伴随混合。

## PySCFAD 的首次独立交叉验证

固定 PySCFAD `190fbb4670de4c989333a5eb49b401efd5395a3b` 的原生非正则
RMP2 路径已用于实 RHF doubles-only 的能量与完整轨道梯度验证。水/STO-3G
和 HF/6-31G 使用相同 AO ERI、Hcore、S、C0 及实际有序 pair chart，在初始点和
最终接受点比较；最大梯度差约 3e-12，能量差约 1e-14 Eh。两套构建分别验证。

AutoQC 使用驻定 Hylleraas 泛函的 VJP；参考实现对其直接能量和振幅迭代求导，
二者仅在内层根收敛后作为同一目标比较。这不能替代默认含 singles RS 方法的
验证，也不是单独的 Enzyme/JAX primitive 比较。计时必须区分准备/首次编译与
预热完整能量＋梯度，并说明参考入口的外层 eager、内部 JIT 和线性求解策略。
最初对照中的 HF 最终接受点未通过 1e-6 轨道驻定门槛。加入有界 BFGS 历史重置后，
曾在 200 步上限内以 86 步达到驻点；再用正曲率的 `s·y/y·y` 设置初始逆 Hessian
尺度，并将尺度限制在 `(0,1]`，同一 HF/6-31G 在默认 50 步预算中以 34 步达到
梯度范数 6.18e-7。旧停滞结果保留，梯度一致和外层驻定分别验证，不保证任意体系收敛。

2026-11-17 在 Slurm CPU 节点的独立复测使用 Xeon Gold 6544Y、Clang 21.1.8、
FP64、单线程 MKL/OpenMP。每个体系在相同初始点和驻定点交替测量七组独立进程；
下表为预热后的完整能量＋轨道梯度中位数，包含当前轨道的场构造与内层冷启动求解，
排除 AO 积分、SCF、外层 OO 优化、准备及首次 JAX 编译。参考为外层 eager、内部 JIT
的原生 PySCFAD RMP2，不代表完整 OO 求解或单独 Enzyme/JAX primitive 的性能。

| 体系/点 | 无 MPI | MPI 构建本地 | PySCFAD | 配对提速中位数 |
|---|---:|---:|---:|---:|
| 水/STO-3G，初始 | 0.750 ms | 0.749 ms | 176.160 ms | 234.7× |
| 水/STO-3G，驻定 | 0.805 ms | 0.810 ms | 308.389 ms | 382.3× |
| HF/6-31G，初始 | 8.363 ms | 8.374 ms | 370.196 ms | 44.3× |
| HF/6-31G，驻定 | 8.268 ms | 8.266 ms | 521.785 ms | 63.2× |

输入逐字节一致；能量、全轨道梯度和独立 full-domain 振幅残差全部通过原阈值。
两套构建本地路径的配对时间比为 0.9998–1.0102；这不验证多 rank 相关方法的性能。
原始样本、MAD/范围、配对置信区间、版本/输入身份和准备成本保存在
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/oo-pyscfad-after/`，旧版测量另存于 `oo-pyscfad/`；复现入口为
该目录的 `verify.slurm`。
CC、complex/R/U/G 的外部比较与完整性能验收继续单列。

## 紧凑振幅的方向反向

`MP2OrbitalWorkspace` 提供 `VjpJvpWorkspaceElements()` 和
`VjpJvpInto(q,dq,field_direction,energy_seed,energy_seed_direction,
residual_seed,residual_seed_direction,qbar,field_bar,scratch)`。
输出是原有 E/R 联合 pullback 的精确方向导数，两个 cotangent 均 add-to。
field_direction 可空表示零；其余坐标、seed 和输出长度须精确匹配。
调用方单独提供 scratch，既有一阶 resident 容量不变；压缩/PSA 的线性
映射使用真实伴随，不把 primal pack 当作反向。每次物理场 revision 改变后
仍须显式 Update，短 workspace/非法 alias 在输出前拒绝。
RS 与 Hylleraas 保持独立：后者额外微分 `<t,M R>` 的左振幅、
残差及其 seed，能量 seed 仅取实部；不会把 doubles-only 泛函替代 RS。
这个出口本身不解 δt/δz，单独调用不是松弛 HVP。

`ResponseWorkspaceElements()` / `ResponseInto(q,z,field_direction,dt,dz,
field_gradient,field_gradient_direction,options,krylov,scratch,root_tolerance)`
在已验证的振幅和伴随根上解 `A δt=−R_f δf`、
`A* δz=−D(L_t)[δt,δf]`，输出当前 field gradient 及其松弛方向导数。
RS 和 Hylleraas 复用 CC 的同一矩阵自由响应实现，不微分 DIIS 历史。
scratch 为 `4n+2V+S_second` 个 T，Krylov backing 单独计费；没有新增持久
数值缓冲或热执行分配。根不满足容差返回 `kInvalidAssumption`；预检失败
保持输出，数值失败时 dt/dz 无效，field 输出仅在两次求解和最终复核成功后
发布。返回报告的工作计数、迭代数和分项时间累计振幅与伴随两次响应求解；
状态与残差描述最后一次求解及最终复核。共享 Krylov backing 不重复计费，
求解器外的物理值、导数准备与最终验证不计入 Krylov 工作计数。

维护测试已将响应与物理 h/g/F/Eref pullback、实际有序 chart 的二阶规则
组合，逐分量验证完整 HVP，并用独立 u/v 检查 `Re⟨u,Hv⟩=Re⟨v,Hu⟩`。
覆盖四参考、可用的实/复数、冻结核、有序子空间和空域，共 54 个 profile；
每个差分偏移重新收敛 t/z，步长仍为 `1e−3…1e−6`。完整向量在各 profile 差分扫描平台上的最大误差
约 `8.65e−11`，归一化范数误差约 `1.25e−10`，交叉对称误差约 `1.03e−15`。
公开 OO 驱动的 `HessianInto` / `WithHessian` 见下文；
高阶 MP、MPI/OOC 响应及全阶段性能验收仍未完成。

## 完整 HVP 的 PySCFAD 对照

同 AO ERI/Hcore/S/C0、同有序 pair chart 和同方向的 doubles-only RHF
Hylleraas 对照覆盖水/STO-3G 与 HF/6-31G 的初始点和优化点。当前固定版本
PySCFAD 的两个优化点与 AutoQC 完整 HVP 相差约 `7.7e−12` 和 `6.3e−12`。
两初始点的能量、梯度和真残差通过，但直接 AD 的 HVP 分别相差约
`7.8e−6`、`7.6e−5`，因此不计为正确性通过的加速比较。

原实现的日志显示初始正则点只做一次振幅更新，而优化点做 9/10 次；
在 `1e−3…1e−6` 扫描中，每个偏移重新求解的梯度差分与 AutoQC HVP
在约 `1e−10` 平台一致，与初始点的直接 AD 结果不一致。这支持迭代提前
停止导致高阶导数不足的解释；未修改上游算法或放松容差，也不使用生产差分。
该版本外层 JIT 因 occupation boolean indexing 拒绝；比较保留原有内部 JIT。
原始失败、逐分量数据、差分扫描和性能范围均保存在 `tmp/perf/` 的完整报告中。

## 公开 OO 轨道 Hessian action

`OOMP2Method::HessianInto(result,direction,output,root_tolerance=1e-10)`
计算保存点上的完整松弛 HVP。`WithHessian(result,consume,root_tolerance)`
准备一次，让回调中的 `apply(direction,output)` 重复使用 AO、计划和工作区。
二者共用实现；默认含 singles RS 与显式 Hylleraas 都支持，类型不能混用。
具体资源、失败及借用契约见 [wick.md](wick.md#公开-oo-轨道-hessian-action)。

`Run(initial_coordinates)` 现在与 CC 一致：输入是原始 C0 的固定、有序 pair
chart 坐标，UHF 按 alpha、beta 两套依次拼接。空 span 使用零初值；非空输入
必须长度匹配且有限，在调用中复制，不保留借用。不改变默认 `Run()` 的方法
定义或外层优化器。停止但 `output_valid=true`、内层 t/z 已收敛的结果也可求 HVP，
不要求外层轨道已驻定。公开接口的位移测试每个点均重新求解 t/z。

## 高阶 MP 的构建期代数与显式 provider

`MakeMPSourceEquation({m,r}, resource)` 生成连接簇系数 `T_r^(m)` 的源项；
`MakeMPMomentEquation(kind,a,b,resource)` 生成因子化波函数的 overlap、F₀ 或 W 矩。
它们是低层通用自旋轨道规则；包含 `mp/series.hpp` 后由同一 `MP<n>(ref)` 工厂绑定高阶方法。
显式 host 出口 `autoqc_wick_codegen --mp-order 6 MPSeries output.hpp` 生成相应
`MPSeriesSource{m}Rank{r}Plan`、`MPSeriesFock{m}Plan`、
`MPSeriesPerturbation{m}Plan` 与 `MPSeriesOverlap{a}_{b}Plan`，提供既有 E/R 核的
Execute/JVP/VJP/方向 VJP 和显式 workspace 契约。没有运行期 Wick 或路径搜索。

分区为 `H−Eref=F₀+W`：F₀ 仅有物理 Fock 的 oo/vv 块，W 含 ov/vo 和全部二体项。
输入依次为四个 Fock occupation blocks、十六个原始反对称积分 blocks，以及
`kMPSeriesAmplitudeOrders` 指定的 `(微扰阶数,激发秩)` 振幅；阶数优先、秩递增。
每个振幅的轴为 occupied 组再 virtual 组，保存原始全指标值，`T_r` 仍含 `1/(r!)²`。
源项不含 `[F₀,T_m]`；canonical/半正则调用方按 `Delta=Σε_v−Σε_o` 求 `T_m=-source/Delta`，
非对角 F₀ 则需解其线性方程，不能擅用 orbital-energy 分母。调用方须预检有限、非零分母与可用 provider，不暗加 level shift。分子级绑定见下节；这个低层 host 出口本身不拥有 SCF/积分状态。

令 `T(λ)=sum_m λ^m T_m`。纯激发彼此对易，且 `[F₀,T]` 仍为纯激发，故
`exp(-T)F₀ exp(T)=F₀+[F₀,T]`。于是 m 阶连接方程为
`[F₀,T_m]+[λ^(m−1)](W exp(T))_connected=0`，源项只读更低阶振幅。
按阶数求解该方程与中间归一化 RS 递推等价：`u_m=[λ^m]exp(T)|Phi>`，
常数投影给出同一逐阶能量；二体 W 的连接性给出 `rank(T_m)<=m+1`。
断开乘积仍可达到更高激发秩，不能据此把 `u_m` 截为 `m+1`。

波函数矩在 host 展开交换的 T 多重集合，指数系数为各重复因子的阶乘倒数；
bra 同时取算符 adjoint 和数值共轭。数值收缩保留这些乘积因子，不默认物化完整 uₘ。
用 `S_ab=<u_a|u_b>`、`F_m=<u_m|F₀|u_m>`、`W_m=<u_m|W|u_m>`，前六阶为：

- `E2=-F1`，`E3=W1`；
- `E4=-F2-E2*S11`；
- `E5=W2-E3*S11-E2*(S12+S21)`；
- `E6=-F3-E4*S11-E3*(S12+S21)-E2*S22`。

这里只需求 T^(1)…T^(floor(n/2))；激发秩与微扰阶数是不同的轴。
`S12` 与 `S21` 独立生成，不能把复数交叉重叠写成 `2*S12`。
所有系数精确保留；逐项最多八次规范化只影响等价项合并，不删合法小项。
metadata 由指定 PMR resource 承担，host 工具默认 64 MiB；溢出或预算不足失败并保留
原输出文件。数值输入、输出、计划 metadata 和 scratch 仍须分别计费，因子化表示
不保证任意尺寸均满足预算；未实现通用 K-panel、压缩高秩输入或分布式高阶执行。
该接口还不等于完整高阶分子 MP、OO、隐式响应、MPI/OOC 或安装后按需发现已经完成。

独立数值验证使用空间标量一、二电子算符加显式 spin delta 构造模型，再作实或复数
occupied/virtual 旋转；另测非零 Fov。生成的 MP2–MP6 与直接 CAR/RS 递推比较，
并逐分量比较因子化得到的 u1/u2/u3。6 occupied / 6 virtual 的复数案例中，
能量最大绝对误差为 `2.78e-17`，波函数系数为 `2.62e-17`，u3 的六重激发范数
为 `3.20e-8`；不是零高秩退化例。该 probe 使用 complex<double>，实数值输入
不等于完整 double 高阶路径验收；double/complex 的 Fock2 Execute/JVP/VJP/
方向 VJP 另有维护测试。以上是局域代数与执行证据，不是分子级高阶驱动验收。


## Resident 高阶分子入口

包含 `mp/series.hpp` 后，`MP<3>`…`MP<6>` 及相应 `RMP/UMP/GMP` 工厂
消费 SDK 已生成的 provider；Clang SDK 的单文件构建可发现缺失阶数并生成、编译、
链接额外 profile。未提供合法 profile 的构建明确失败，不在运行期生成或降阶。
新 profile 仍受构建时间、主机内存和数值预算限制；对象缓存目前仅复用于同一 target/build，
尚未跨不同输入路径共享，不代表任意高阶均已通过数值或性能验收。
只使用 MP2 时继续包含 `mp/mp.hpp`，不解析高阶生成头。

```cpp
#include "mp/series.hpp"
#include "utils/msg.hpp"
// ref 来自已收敛的 typed CorrelatedReference。
const auto result = autoqc::MP<6>(ref).WithFrozenCore(0).Run();
autoqc::msg::println("MP6 total = {:.12f}", result.TotalEnergy());
for (std::size_t n = 2; n < result.Corrections().size(); ++n) {
  autoqc::msg::println("E{} = ({}, {})", n,
      std::real(result.Corrections()[n]), std::imag(result.Corrections()[n]));
}
```

`Corrections()[0]` 是参考能，`[1]` 为 shifted convention 的零，`[2…n]` 为逐阶修正；
`CorrelationEnergy/TotalEnergy/Converged/Report/Reference` 与 MP2 的用途一致。
高阶 `Report` 使用公共诊断字段；`singles_correlation_energy` 与
`block_correlation_energies` 尚未提供高阶分解，不应据它们判断各通道贡献。
结果拥有连接簇 `Amplitudes(grade,rank)`，不是完整 RS 波函数 u_grade。
轴依次为 occupied 与 virtual，保存原始全指标反对称值；Pauli 不可能的 rank
使用只读零广播 view，不能据 `Storage().size()` 猜逻辑元素数。
结果保留共享 SCF/Mole 所有权；借用返回 view 时仍须保持结果及其 metadata 存活。

首个高阶数值候选以明确计费的 MO 自旋坐标执行，R/U/G 与 ROHF 的参考身份不变，
不构造另一个 GHF 参考或重跑 SCF。R 的 occupied/virtual 统计因此也是自旋轨道数；
`Orbital(index)` 给出 `(spin, 原 SCF MO 列)`，索引先 occupied 后 virtual。
冻结核按既有家族约定从原 occupied 列先排除，物理 Fock 与参考能保留冻结核作用。
这个候选不是高效 spin-free R 或 spin-block U 高阶路径的最终性能验收；原 MP2 快路径保持不变。

RHF/UHF/GHF 使用已验证正则轨道的分母；ROHF 则保留共享 C 和物理 Fα/Fβ 的
非对角 oo/vv 块，逐阶以生成的 `[F0,T]` 方程及已有 GMRES 解算。
`WithLinearOptions` 配置该线性求解，不用 effective-ROHF energies，也不把参考改为 UHF。
预检只针对独立、合法的自旋守恒激发；一般 GHF 不施加共线自旋限制。
零/非有限 gap、不可解的 F0、线性解算失败和显著虚能量拒绝，不暗加 shift。

准备期绑定所有源项、Fock action 和矩计划，冻结布局并分配共享 scratch/Krylov；
执行期无新增受控分配。输入、输出、持久 metadata 和数值 scratch 经过 Mole 预算，
完整 S1 AO/MO incore 数据超预算会失败，不暗中写盘。
`controlled_peak_upper_bound_bytes` 是方法准备/执行资源的保守上界，包含物理 workspace
和持久结果，可能同时累加不共存的峰值；不等于进程 RSS。
GTO 已知 payload 单独报告，BLAS/LAPACK 内部容量仍为外部、未受控。

真实分子验证使用 H2/STO-3G（RHF）、H3/STO-3G（ROHF，D/O/V 非空）、
Li/STO-3G（不等自旋 UHF 与复数自旋混合 GHF）。独立参考从 AO 四指标求和、
显式 CAR Hamiltonian 和直接 RS 得到 E2–E6；ROHF 参考用独立带主元消元求 F0，
不复用生产 GMRES 或 Wick 图。两套构建的最大能量误差均为 `1.78e-17`，
u1/u2/u3 最大系数误差为 `3.56e-16`；复 RHF 相位、3/4/5 阶前缀、冻结核、
预算、失败、结果寿命及家族拒绝也由维护测试覆盖。
当时的配对回归共 13 项。集体分子入口和试探轨道导数的验证见下节。

### 分布式高阶方程

`mp/distributed_series.hpp` 中的 `DistributedMPSeriesPlan` 使用 split AOT
provider，SDK 为 MP3–6 随附 `mp/distributed_kernels.hpp` 和 recipe archive。
显式选择 `MPDistributedProvider<T>`。调用方绑定已经发布的
20 个物理场块和各阶连接振幅，残差仍由唯一 tile owner 写入。
各轴使用同一 occupied/virtual 分块，六维和八维振幅仍是原始反对称值。
数学上恒为零的振幅块用未绑定的 view 表示，生成方程会在准备期跳过
所有含该块的项。该约定也适用于其切向与伴随端口。

固定分子轨道上的逐阶求解可通过 `SolveCanonicalTilesInto` 写出不驻留的振幅。
以 `GlobalArray::Layout` 绑定振幅形状和 owner，并以 `WickTileSource` 读取已经
发布的块。调用方提供一个至少容纳最大本地 tile 的可写面板。每个活跃振幅块的
回调在所有 rank 上依次执行，调用一次 `emit(write)`，然后发布新块。`write`
只接收本 rank 的紧凑 tile，借用期限于该调用。分母和 Pauli 零规则与驻留求解
共用。分母和面板容量在首次写出前检查。测试以 RankLocal HDF5 为数据源。

`ValueResidualInto` 返回逐阶能量并覆盖独立输出块；`JvpInto` 覆盖切向，
`VjpInto` 把逐阶能量和各残差种子累加到活动字段与振幅伴随。
包含 `mp/molecular_distributed.hpp` 可直接调用 `MP<4>(ref).Run(context)`。
AO→MO 使用共享的分布式反对称积分发布器。逐阶求解由 tile owner 把生成的
源项除以 `−Δ` 后直接写入连接振幅；每阶开始前发布其依赖的低阶振幅。
ROHF 在冻结核选择后，只在每个物理自旋的 occupied、virtual 子空间内半正则化。
跨占据 Fock 元素仍进入扰动。结果的 `Frame()` 和 `Coefficients()` 描述
振幅所在的 spin-stacked 活动 MO 顺序。返回的 GA 视图须在 context 关闭前释放。
可将 `context` 改为 RankLocal `ScratchSession`。计划先保留全部 AO→MO
半变换，内存不足时按预算保留完整的前缀行，其余行写入 HDF5。变换完成后
删除临时文件。MO 场和簇振幅仍驻留。

`SolveResponseInto` 和 `SolveAdjointInto` 从已收敛的对角 F0 根求
隐式导数。前向逐阶求振幅切向，反向逆阶写残差伴随并累加 MO 字段伴随。
它们包括 F0 的变化，通过已生成的 Wick 导数与 Enzyme 的逐阶能量组合传播。
调用者显式提供振幅切向或伴随的 owner-local 工作区，保持已发布的远程 epoch。
标量参考能的方向或伴随独立提供。此级别以 MO 场为微分输入。
`DistributedMPSeriesPlan::PrepareAdjointResponse(bytes)` 显式准备二阶
工作区。先用 `SolveResponseInto` 和 `SolveAdjointInto` 求振幅方向和
伴随，再用 `SolveAdjointResponseInto` 求伴随方向和 MO 场的松弛 Hessian
作用。生成的 Wick 方向伴随与能量矩的 Enzyme 二阶规则组合。反向按阶求解，
包括 F0 变化对同阶伴随的作用。场方向输出为累加，伴随方向输出为覆盖，
参考能量伴随方向由返回值提供。接口要求调用方准备并发布对应的 GA。

分子入口 `RunWithMOOrbitalGradientInto(context, gradient)` 把矩阵形状为
active occupied × active virtual 的轨道梯度写入调用方缓冲，返回同一求根结果。
`gradient` 与结果的 `Coefficients()` 使用同一 spin-stacked 顺序，轨道旋转
采用 `K[a,i]=z` 和 `K[i,a]=−conj(z)`，实能量方向导数为
`real(sum(conj(gradient[i,a])*z[i,a]))`。对于固定自旋参考，异自旋元素为零。
ROHF 在半正则自旋基中返回结果。反传包括物理 Fock 的密度响应、参考能和
反对称积分。也可传入 RankLocal scratch session；求根和梯度复用同一次
AO→MO，跨盘运输只涉及半变换。

标量 RHF、ROHF、UHF、GHF 可用
`RunWithOrbitalTrialInto(context, coordinates, gradient)` 求有限位移处的
能量和梯度。连续的一维坐标与梯度使用以下顺序。

- RHF 对 α、β 施加同一个空间旋转，按 active occupied 外层和 virtual 内层排序。
- UHF 先 α 后 β，两套轨道独立，各自采用相同的 occupied、virtual 顺序。
- ROHF 以原始共享空间轨道的 `p<q` 遍历顺序，选取 active 闭壳、开壳和虚轨道
  之间的旋转。同一个空间旋转作用于两自旋，梯度合并两路响应。
- GHF 对自旋堆叠轨道按 active occupied 外层和 virtual 内层排序，并保留接受
  occupied × virtual 二维梯度视图的入口。

MPI J/K 以占据密度变化更新参考能和 Fock。每个自旋的 occupied、virtual 分块
半正则化，然后做一次 AO→MO。`Coefficients()` 返回位移后的半正则化系数，
冻结占据保持不变。`OO(MP<4>(reference)).Run(context)` 复用试探入口做
L-BFGS，`State()` 返回接受点的分布式振幅与半正则化系数。
`Coordinates()` 和 `OrbitalGradient()` 返回完整的一维 chart，UHF 两段长度
见 `Report().coordinates`。

用 `OO(MP<4>(reference)).Run(scratch, coordinates)` 或
`method.RunWithOrbitalTrialInto(scratch, coordinates, gradient)` 可为轨道试探提供
RankLocal HDF5 工作区。按当前可用内存保留尽量多的 AO→MO 半变换前缀行，
仅在其余行放不下时写盘。试探完成后删除临时文件；MO 场、振幅和伴随仍驻留。
接受点的 `State().Report()` 记录该试探的半变换驻留及读写量。

`method.RunWithOrbitalHessianInto(context, x, v, gradient, product)` 返回同一
试探点的分子结果，并填写解析梯度和松弛 Hessian 向量积 `H(x)v`。所有向量
使用上述 chart 顺序。线性化固定基点的半正则轨道规范，完整保留 F0 方向的
非对角项，因而无需对简并子空间中的本征向量求导。MOs、物理密度、Fock 和
双电子积分都参与方向传递。振幅和伴随的方向由 Wick 与 Enzyme 规则生成，
chart 的二阶几何由 Givens 旋转回传。该入口使用显式受限资源，方向场和
响应工作区驻留内存。前向响应的右端项缓冲在求解结束后复用于方向伴随。
每次调用重新准备分子状态和 AO→MO。用 RankLocal `scratch` 代替 `context`
可对 Hessian 计算使用同样的半变换驻留与写盘策略。当半变换已写盘或响应场及
方向伴随所需的内存超过余量时，各 rank 暂存基点伴随 Λ，释放其内存后再开始
方向响应。反向收缩分块读回本 rank 的 Λ，返回前重建 `Lambda(...)` 的驻留结果。
`response_io_read_bytes` 和 `response_io_written_bytes` 记录本 rank 的 Λ 逻辑
读写量，和半变换的统计分列。基点振幅、方向张量和返回结果仍需相应的内存预算。

固定轨道的高阶 MP 结果可通过 `mp/checkpoint.hpp` 保存与恢复。调用
`method.SaveCheckpoint(session, result, "mp.chk", generation)` 原子提交，
调用 `method.LoadCheckpoint(context, path, generation)` 在新 rank 数下重建
振幅所有权。文件保存各阶修正、实际半正则系数及 grade/rank 振幅块。恢复前
检查 reference 的基组、轨道规范、物理 Fock、冻结空间、Coulomb scale、
provider 方程和兼容的编译身份。HDF5 通过已有的有界传输处理各逻辑 tile，
振幅保留在新 rank 的本地存储。归档使用 Serial 或 Shared session。

固定轨道高阶 MP 也可直接用
`method.RunToCheckpoint(session, scratch, "mp.chk", generation)` 求解并归档。
`scratch` 使用 RankLocal、各 rank 可读取的路径。求解只保留振幅布局和有界面板，
逐块写出振幅分片。按工作区预算为各振幅块保留 tile 缓存，优先给低阶块。
能完整缓存的块按各 tile 的实际尺寸紧凑存储，其余块使用有限槽位。
发布前释放 MO 积分场和缓存。写出分片时计算摘要，复制到正式文件时重新核对，
再以现有字段和原子提交协议生成 checkpoint。调用返回 `report`、
`corrections`、`path` 和本 rank 振幅暂存读写量。要重建振幅，调用 `LoadCheckpoint`。
此入口的分子计算为固定轨道能量，OO 和导数继续使用各自的入口。

对于上述标量参考的高阶 OO，`OO(method).SaveCheckpoint(session, result, name,
generation)` 另存固定 chart 的已接受位移、梯度、Lambda、状态和接受步数。
`LoadCheckpoint(context, path, generation)` 恢复同一已接受点，
`RunFromCheckpoint(context, path, generation)` 直接使用保存的能量和梯度继续，
新一次试探时才重建 AO→MO 和响应。换 rank 后 T 与 Lambda 均重建所有权。
传入 RankLocal `scratch` 代替 `context` 时，新试探可按同一预算策略暂存半变换。
L-BFGS 曲率历史从空起步，报告迭代次数按本次续跑计数。该协议适用于已完成
的试探点，归档无需保留迭代中的临时数值或 workspaces。

### 高阶能量组合与导数

`mp/response.hpp` 的 `MPSeriesCorrectionsInto<n,T>` 用同一套有限数值递推组合
矩值，覆盖 `E0…En`，其中 `E0=Eref`、`E1=0`。输入容量由
`MPSeriesMomentElements<n>()` 查询：依次为 Eref、F1…Fm、W1…Wfloor((n−1)/2)，
随后是行主序的 Sab 面板。m=floor(n/2)，面板宽为奇数 n 的 m 或偶数 n 的 m−1；
未被方程引用的槽位不活跃。复数 S12/S21 独立输入，不将其替换为 2S12。
例如 n=6 的十个槽是 Eref/F1/F2/F3/W1/W2/S11/S12/S21/S22。

resident 高阶入口实际调用该递推；所有振幅固定后，每个所需矩只计算一次。
矩值保存在既有执行 scratch 的显式计费尾部，不增加独立分配，也不跨振幅版本缓存。
该改变复用同一次计算的 overlap，不宣称已获得某个运行加速比。

启用 autodiff 并链接既有 `autoqc::mp_autodiff` 后，当前预编译 FP64 profile 提供
n=2…6 的 `MPSeriesJvpInto`、`MPSeriesVjpInto` 和 `MPSeriesVjpJvpInto`。
支持 double/complex<double>；这是导数 provider 的范围，不是通用数值递推或 host
代数规则的数学上限。公开的 profile 约束拒绝未编译的阶数与类型。
独立构建的额外阶数 provider 可在首次使用前特化
`kMPSeriesAutodiffAvailable<n>`，并为两种 FP64 类型链接三类导数定义。
编译该独立单元时定义 `AUTOQC_MP_SERIES_AUTODIFF_COMPILE=1` 与既有 Enzyme
编译标志；它只提供通用矩值递推的导数定义，不实例化内置 2…6 阶或 MP2 核。
特化 availability 不会生成代码，也不扩展高阶 MP 方法的积分/振幅 provider；
启用 AD 的 Clang SDK 单文件构建会为缺失阶数生成并链接这些独立导数对象，冷编译
要求原 SDK 匹配的编译器和 Enzyme 插件身份；普通预编译安装范围仍为 2…6。
JVP overwrite；VJP 与方向 VJP 分别 add-to 到输入 adjoint 及其方向，保留 seed；
方向 VJP 也包含 seed_direction。容量与 alias 错误先于写入拒绝，各次调用独立 workspace。

设输入矩数为 M、输出数为 O=n+1，三种 workspace 查询分别为 O、M+2O、2M+4O
个 T。数值数组由调用方提供；复数采用实内积，Enzyme 在构建期生成正反向及嵌套导数，
不手写逐阶梯度，不使整个数值 workspace inactive，也不留下跨调用 tape。
定义域要求输入与中间量有限；数值溢出不具有事务回滚保证。

这些接口只微分矩到能量的组合。完整高阶 MP 导数还需要各阶振幅的三角响应/伴随、
矩的导数和物理 AO→MO/Fock/Eref 链；它们不是现成的高阶 OO 或完整松弛 HVP。

### 高阶连接振幅的独立坐标残差

`mp/series.hpp` 的低层 `MPSeriesResidualWorkspace<n,T>` 将同一 provider 的各阶
source 与 Fock action 接到一般自旋轨道独立坐标：
`R_g = Select([Foo+Fvv,T_g] + source_g(T_<g))`。
这里不是 spatial RCC 或原生 PSA 坐标；上层 R/U/ROHF adapter 仍须实施其真实
自旋与轨道约束。该接口尚未接成完整高阶分子响应、OO 或 MPI 方法。

构造显式接受 allocator、occupied/virtual 数、二十个 F/v block view、字节预算及
执行策略。四个 Fock block 与十六个反对称双电子 block 按各轴的 occupied/virtual
位掩码排列，与生成 provider 槽位一致；调用者保证其数学对称性与物理身份。
view 的 shape/stride 被复制，数值 Storage 仍借用并须存活；不缓存数值，更新同一
Storage 的内容会在下一次执行读取。不是对任意输入静默投影。

振幅按 grade、rank 排列，保留 grade≤floor(n/2)、rank≤grade+1 的独立 colex
代表值，不含阶乘权重。`AmplitudeElements/BlockOffset` 查询平坦坐标边界；
Pauli 不可能的 block 没有独立坐标。`ResidualInto/JvpInto` 覆盖输出，
`VjpInto/VjpJvpInto` 累加振幅和字段 adjoint；方向 VJP 包含变化的 seed。
字段 direction/adjoint 对应原 view 的整个 Storage，保留 padding、stride 与共轭语义。
反向使用真正的 `Select*` 和 `Expand*`，不把 canonical sampling 当作展开的伴随。

该 resident 候选显式计费三组完整指标振幅 lowering、两个最大输出 panel、生成计划
metadata 与最大的 primal/AD scratch。`Bytes()` 包含对象自身和 allocator 活跃容量，
不含借用字段、调用者振幅/输出或第三方 BLAS 内存。构造时预检容量与预算，热执行
不申请新受控内存。每个实例拥有可变 scratch，不能并发复用；并发调用须独立实例。
尺寸、alias 与已知绑定错误在写出前拒绝；运行期 backend 失败后输出无效，不承诺回滚。
导数需链接已有 autodiff provider；不在用户运行期加载 Enzyme 或搜索收缩路径。

需要限制独立振幅空间时，显式选择 `MPSeriesCoordinates::kConstrained`：
残差工作区的第四模板参数、能量别名 `MPSeriesWorkspace<n,T,coordinates>` 的第三参数。
构造时在执行策略之后传入与振幅数相等的 0/1 mask。工作区通过显式 allocator
复制并计费该 metadata，调用者之后修改或释放原 mask 不会改变已准备的约束。
默认 `kGeneral` 拒绝非空 mask，相关数值分支在编译期消除；一般 GHF 不应使用共线自旋 mask。

设 P 为 mask 对应的对角投影，完整函数定义为 `E(Pq)` 和
`P R(Pq)+(I-P)q`，在非根处也成立。禁止坐标的残差是 q、Jacobian 是恒等，
能量不依赖这些坐标；它们不是加入物理方程的 level shift。primal 的禁止坐标为零，
forward/adjoint 对任意 RHS 在这些坐标解恒等方程。VJP 保留已有 adjoint，
残差方向 VJP 的恒等贡献来自 seed 的方向；能量反向没有该恒等项。
调用者负责证明允许的物理子空间、所选自旋 sector 与 H0 可逆性；任意 mask
不自动构成合法的 MP 方法，也不等于已经实现 ROHF/点群轨道适配。

### 能量与三角响应工作区

`MPSeriesWorkspace<n,T>` 是同一个工作区的能量模式别名，通过模板参数
`MPSeriesEquations::kEnergyResidual` 增加既有 F/W/S 生成计划，复用原振幅展开与
scratch。原 `MPSeriesResidualWorkspace<n,T>` 默认仍只准备残差计划，不分配能量面板。
能量模式当前采用已编译 scalar AD profile 的 FP64/complex FP64 范围；规则范围、
provider 范围与实际数值验证范围须分别看待。

`CorrectionsInto(q,Eref,corrections)` 覆盖 E0…En；
`ValueResidualInto(q,Eref,residual)` 返回累计能量并覆盖残差。
`EnergyJvpInto` 返回完整能量方向导数；`EnergyVjpInto` 累加 q/字段伴随并返回 Eref
伴随；`EnergyVjpJvpInto` 累加方向伴随并返回 Eref 伴随的方向。
Eref 始终是独立活跃标量，调用方负责把其伴随传回当前物理参考能。
上述组合直接调用生成矩核和公共标量递推的 Enzyme 导数，不另写逐阶梯度。
矩值、方向、种子与种子方向每次重新计算；S12/S21 及低阶能量依赖不缓存为常数。

`SolveWorkspace<MPSeriesLinearSystem::kPrimal/kForward/kAdjoint>(options,limit)`
返回 caller backing 的 `ModuleMemoryPlan<4>`。其中分别计入最大独立 block 的
GMRES 空间、所需的全坐标 RHS/累加器、最大 block RHS 和原 Storage 大小的字段
零方向或丢弃伴随；primal 只保留 Krylov 与最大 block RHS。
若字段 view 的 Storage 包含大量 padding 或共享大 buffer，计费仍按实际 Storage，
不能用逻辑 shape 代替。上层应使用紧凑绑定并把该 backing 加入方法峰值预算。

`SolveInto` 从零开始覆盖所有连接振幅，按 grade/rank 正向解算。
`LinearizedInto(q,rhs,x,...)` 解 Rq x=rhs；`AdjointInto` 解真正的实内积伴随方程，
不假定非厄米 Jacobian 对称。正向初始化方向缓冲后只展开刚解出的振幅块，后续
各阶复用已展开的低阶响应。反向依次把 source 的伴随贡献归入低阶，再解各 block。
`ResponseInto(q,dfields,dq,...)` 额外检查给定 q 的
残差范数，再解完整隐式响应，包括变化的 Fock action；原子轨道或轨道图的导数由
上层物理适配负责。

这些接口复用已有 GMRES，返回每个 `(grade,rank)` 的 `SolverReport`，其容差与
残差是 block 级定义。任何 block 非收敛都会使完整结果无效；方法层仍须检查完整
物理残差、H0 可逆性和合法自旋/轨道约束。代数上的零 RHS 收敛不证明 MP 分区唯一。
`LinearizedInto` 可在非根处使用；`ResponseInto` 的 root 检查不能替代这些科学预检。
已知尺寸、预算、alias、无效 root 与 options 错误在写入调用方结果前拒绝；执行中的
数值/backend 故障不回滚。所有调用共享已准备的计划，数值 backing 由调用方提供。

维护测试独立构造 CAR 矩和带主元的 RS 解，覆盖实/复数 n=2/3 能量前缀及
n=4 的源项、矩、振幅、响应、伴随、伴随响应与重新求解后的梯度差分；另有标量
spin-independent、真实复数自旋混合模型的独立 RSMP4/轨道方向参考。
这完成的是本地有限 E/R/响应数学边界，尚未作为四类 Mole/轨道流形的高阶 OO
公开方法绑定，也不代表高阶 MPI、存储或端到端性能验收。

### 高阶轨道字段绑定

显式包含 `mp/series_orbital.hpp` 可使用
`MPSeriesOrbitalWorkspace<n,Reference>`；普通 MP2 头不引入高阶 provider。
它借用现有 `CorrelatedOrbitalWorkspace<Reference>`，接收当前物理 Fock、Coulomb
和参考能，不用 SCF orbital energies 替代试探点的 Fock，不重跑或转换参考。
这是局域 resident 工作区，不是已完成的高阶 OO 工厂或分布式方法。
科学计算点的 C 须满足相应正交/轨道流形约束；低层字段导数的 ambient 扩展不替代轨道 chart。

RHF/ROHF 使用共同空间 C，UHF 保留两个独立 C，标量 GHF 使用完整复数自旋混合 C。
共线参考按原 MO 列与 spin 标签打包二十个 F/v block，并生成固定自旋守恒 mask；
GHF 不施加该 mask。UHF 的 beta-alpha Coulomb 通过 pair exchange 读取 ab block，
不增加共轭；反对称积分始终为 `v[pqrs]=g[prqs]-g[psqr]`。同一线性 visitor
承担字段打包和真实转置累加，参考能的伴随只加入一次。

构造可传入 frozen-core 数或显式 ordered occupied/virtual 列；这些选择会被复制。
此候选的 `Occupied/Virtual` 在共线情况下各有 alpha/beta 两组，即使 RHF 只有一组 C。
RHF 两自旋选择必须相同，ROHF 的双占据核只能成对排除；列重复、越界或 occupation
角色不符会拒绝。冻结核仍参与物理 Fock/参考能，仅从相关激发空间排除。
对当前 oo/vv Fock 的 Hermitian 检查与本征值只用于预检合法激发的 H0 可逆性，
不旋转 C 或微分任意本征矢 gauge。空自旋空间与无剩余相关坐标有效。

`ValueResidualInto/JvpInto/VjpInto/VjpJvpInto` 使用独立振幅坐标；字段方向/伴随的
大小与顺序对应整个 `physical.Values()`。JVP 的空字段方向表示零。
VJP 与方向 VJP 均 add-to；变化的能量 seed 和残差 seed 都参与方向 VJP。
所有物理 `Update/Jvp/Vjp/VjpJvp` 都可能推进 revision，之后须显式调用方法的
`Update()`；只比较数值地址不能复用缓存，过期绑定在写出前拒绝。
物理工作区、AO 来源和相应 owner 必须存活；工作区对是同步、不可重入的。

`SolveWorkspace` 复用同一 Core 的 caller-backing 计划；`SolveInto`、
`LinearizedInto`、`AdjointInto` 和短形式 `ResponseInto(q,dfields,dq,...)`
使用分阶正向/反向解算。包含 q/z 的长形式 `ResponseInto` 则复用既有通用隐式响应，
返回字段梯度与完整字段方向梯度；其查询空间另包含通用 Krylov/响应 backing。
准备期和 `Update()` 做科学预检，执行期不增长 metadata 或申请新的受控数值内存。
三组字段 bank、对齐填充、谱检查工作区、Core lowering/计划/AD scratch 均计费；
`Bytes()` 不包含借用的物理工作区、调用方 backing 或第三方内部内存。

维护测试从公开物理 h/F/g 构造独立 CAR 矩阵，在非驻点轨道和随机 q 上检查完整
能量/残差；同时验证原子轨道到 MO 的既有独立测试。四类参考另检查一、二阶方向
导数，以及每个差分点重新解 q/z 后的梯度、响应和松弛 HVP，包含 MO 重排、选择
寿命、冻结核、空空间、alias 和低预算错误。这组底层 HVP 检查以轨道系数 C 为复合
边界。`SCFOrbitalChart` 二阶项和公开 OO 驱动的数值验证见下一节。

## 高阶 RS 轨道优化

显式包含 `mp/series_orbital.hpp` 后，可使用同一个外层驱动优化高阶 RS 能量：

```cpp
#include "mp/series_orbital.hpp"
#include "utils/msg.hpp"

const auto method = autoqc::OO(autoqc::MP<4>(ref));
const auto result = method.WithGradientTolerance(1e-6).Run();
autoqc::msg::println("E={} |g|={}", result.TotalEnergy(),
                       result.Report().gradient_norm);
```

`ref` 是已收敛 SCF 的 typed `CorrelatedReference`。RHF/ROHF 保留共享空间轨道，
ROHF 保留 D/O/V 旋转与 singles；UHF 使用两套独立轨道，scalar GHF 支持一般复数
自旋混合。目标是 block-Fock 分区的累计 RS 能量，包含每个 trial 的参考能、物理
Fock 与四腿 AO2MO 更新；不冻结低阶能量或 overlap 依赖。

`OOMPOptions` 配置内层精度与既有 BFGS/回溯；`WithMaxIterations(0).Run(point)`
只评估给定 chart 点的内层根、伴随和完整梯度。高阶 primal/adjoint 使用逐阶三角求解，
不把非线性的全部阶方程当成一个线性系统。分块求解后仍检查完整残差和 Lagrangian
驻定条件。失败返回状态，禁止读取无效振幅/系数/逐阶能量。

`OOMPResult` 拥有 C、chart 坐标、梯度、独立振幅、伴随及 `Corrections()` 的 E0…En；
E0 是当前参考能，E1 为零。参考及资源共享所有权随结果保留。所有动态存储通过分子的
allocator/max_memory 策略获得；热迭代不增加受控分配。第三方库内存仍单独处理。
既有 `OOMP2Options/Report/Method/Result` 名称保留为相应类型的别名，MP2 的
RS/Hylleraas 选择方式不变，普通 MP2 不包含高阶 provider。

`HessianInto` / `WithHessian` 复用现有实际 `SCFOrbitalChart` 的一阶与二阶链路，
包含振幅和伴随响应；完整响应目前仍使用公共矩阵自由 GMRES。与实际 chart 的重收敛
梯度差分比较，不能用系数空间 HVP 代替它。维护验证针对 MP3/4；provider 可生成范围
与已数值验证范围分别报告，不据此宣称所有阶数、MPI、outcore 或自动微分性能已验收。

高阶 RS 含 singles 的泛函也存在非变分下降与小能隙问题：保留的
H₂(1.1 Å)/H₃/STO-3G 四参考算例中，当前 BFGS 下降未收敛，状态为
`kStagnation`；不能将它们报告为 OO 驻点。维护测试另以 Li/STO-3G 验证
ROHF、UHF 与真实复数 GHF 的 MP3/4 局部驻点，并与独立行列式 RS 参考比较；
RHF 使用压缩 H₂ 的局部分支。这些正例不保证任意体系或初点都收敛。差分验证不要求
外层优化收敛，但每个差分点的振幅和伴随必须重新收敛。

外部对照必须匹配基组的具体版本：当前默认 `Basis("sto-3g")` 选择目录的 v1，
PySCF 内置 STO-3G 对应较早的数据。参考计算显式读取同一份
`basis/sto-3g.1.nw`；不因同名基组的输入差异放松误差阈值。Li 的 D/O/V 全非空，
使用非驻点初始 chart、完整振幅/伴随、真实轨道更新和原有共享/独立轨道流形，
没有加入 level shift 或删除 singles。完整 MP3/4 局部梯度/HVP、驻点与 MPI-enabled
local 路径分别验证；相关方法的实际分布式 MPI、outcore 和一般高阶 profile
仍属于后续验收。
