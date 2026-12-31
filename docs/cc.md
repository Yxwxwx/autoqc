# CC：分子 R/U/G CCSD 与构建期 E/R

当前已生成 canonical 一般自旋轨道 CCSD、closed-shell spatial RCCSD 及原生 UHF
自旋块的完整能量、singles 和 doubles 残差。生成代码位于 `cc/kernels.hpp`，不需要运行期 Wick 或 path search。
`cc/cc.hpp` 提供 NoSym RHF/ComplexRHF、ROHF、UHF 与标量 GHF 的 resident incore 分子入口。
`CC<2>` / `CCSD` 自动绑定实际 H/W，`RCC<2>` / `RCCSD` 与 `GCC<2>` / `GCCSD`
分别检查 R/G 家族；`UCC<2>` / `UCCSD` 检查 U 家族。ROHF 的 `RCCSD` 绑定下述
原生 PSA-T[1]R[1] flavor。`cc/orbital.hpp` 另提供实验性 KeepSingles OO-CCSD 与本地 relaxed HVP；
分子 RCCSD/GCCSD 的 collective 入口和高阶 resident profile 见下文。

固定轨道 UCCSD 在准备期绑定一张共享收缩图，能量与五个自旋残差块复用
公共中间量。生成器只做精确代数合并，执行期使用显式工作区。若共享计划或
工作区无法通过内存准入，继续使用逐输出的生成核。

实闭壳层 RCCSD 的共享图在生成时归并 Coulomb 八重置换等价的积分访问。
同一 MO 系数框架支撑这项等价，积分数值保持原始权重。复数及通用自旋轨道
执行路径按各自的积分契约构建。
实 UCCSD 同样归并 aa 和 bb 的八重置换。ab 每对的指标使用各自的自旋轨道
系数，只在各对内部归并交换。

固定轨道实 CCSDT 使用反对称积分的带符号等价排列。OpenMP 下上游收缩按
工作量调度，终端按规范坐标连续写出。小型实 CCSD 自动调度会选择每次
GEMM 一个线程，调用者显式指定的线程策略优先。


`cc/kernels.hpp` 另有构建期生成的 CCD 能量与 doubles 残差：
`CanonicalCCDEnergyPlan/CanonicalCCDDoublesPlan`、对应 `RestrictedCCD...`，
以及 `UnrestrictedCCDEnergyPlan` 和 `UnrestrictedCCDDoublesAA/AB/BBPlan`。
生成器将 `{2}` 直接交给同一个 connected-cluster 规则；它们没有 T1 项，也不计算 R1。
接口沿用 CCSD 的固定输入槽位，未使用的 T1 槽位不参与数值或 JVP/VJP。
`cc/orbital.hpp` 的 `OCCD(ref)` 已将这些核接到独立 T₂/z₂ 求解与轨道优化；
`OO(CCSD(ref))` 仍保留 singles，二者不是同一方法。普通固定轨道 `CCD(ref).Run()`
便利入口尚未提供。

```cpp
#include "cc/cc.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

int main() {
  constexpr auto spec = autoqc::Mole::Create()
      .Atom("O", 0, 0, 0).Atom("H", 0, .757, .587)
      .Atom("H", 0, -.757, .587).Basis("sto-3g").MaxMemory(64);
  const auto mol = spec.Build();
  autoqc::RHF hf(mol);
  const auto ref = autoqc::CorrelatedReference(hf, hf.Run());
  const auto result = autoqc::CCSD(ref).WithFrozenCore(1).Run();
  autoqc::msg::println("E={} converged={}", result.TotalEnergy(), result.Converged());
}
```

`CCSDOptions` 设置能量/残差阈值、迭代上限及已有 `MixingOptions`。
每步先评价真实 E/R，再做预条件 Jacobi，复用 `mixing.hpp` 的实系数 DIIS；
拟合误差取 Jacobi 步，收敛始终检查物理 R 与能量变化。
达到迭代上限返回最后一次已验证状态并标记未收敛，不假报成功；非有限数或零 gap 抛错。
`.Singles()` / `.Doubles()` 返回只读 `ia` / `ijab` 视图，结果持有 SCF 共享数据与 Mole
资源 lease，不能从临时结果借用振幅。复数能量通过 Scalar 返回，并在 Report 中保留实虚部。
自定义 H/provider 仍须满足既有借用寿命；修改借用 H 后拒绝重新执行，不能按类型回退默认 H。

### 实数 RCCSD 的 HDF5 积分暂存

启用 HDF5 后包含 `cc/storage.hpp`。球谐 RHF 参考可通过
`RCCSD(ref).Run(scratch)` 使用已有 `ScratchSession`，其 scope 为
`StorageScope::kRankLocal`，执行 context 为本地或单 rank。按需注册至多两个暂存文件。
分块 AO→MO 将实 Coulomb `vvvv` 保存为 s4 轨道对矩阵。
CC 默认优先让张量驻留内存。对于提供 `ScratchSession` 的入口，先按 Mole 的
`MaxMemory`、进程剩余额度和执行 context 的剩余额度三者的最小值规划，再将
放不下的完整行写入 HDF5。AO 规模和张量形状规则可在编译期确定，准备期用实际有效
MO 秩、冻结轨道、对称布局和 rank 分工计算字节数。
预算包含仍存活的结果、元数据、通信与计算工作区、I/O 缓冲和已知外部容量。
第三方库的未受控内存单独报告。预算充足时只分配计算需要的内存。
分别核算 AO→MO 准备期和 CC 迭代期的同时存活内存，各自为工作区和实际需要的 HDF5
缓冲及缓存留出空间。
DIIS 历史、候选振幅和能隙在写盘前计入迭代预算，迭代开始前才分配。
准备期可用这部分容量多保留积分。若落盘的 `vvvv` 能一次读回，先关闭文件并释放
读取缓冲，再让求解缓冲接管腾出的容量。
用两个阶段都能负担的余量尽量保留每步都会使用的 `vvvv` 行，再用准备期余量保留
AO→MO 半变换的完整行。仅将超出容量的后缀写入 HDF5。两块都能驻留时直接执行内存变换，
无需文件或 HDF5 缓冲。需要写盘时，规划器先在现有 AO 积分面板下尝试更窄的后半变换
批次，以减少暂存工作区并让更多行留在内存。驻留量相同时优先使用较宽的批次。
半变换释放后，迭代开始前用空出的容量一次读回尽可能多的 `vvvv` 行。只有仍超出迭代
预算的行才逐步读取。如果能全部读回，文件会在迭代前关闭并删除。
首对由同一组实 MO 构成，半变换只保存 `p >= q` 的轨道对，
共 `nMO * (nMO + 1) / 2` 行。输出按 Wick 字段需要恢复两个次序，对角只写一次。
生成的残差图省去这项的内存绑定，迭代读取面板后累加
`sum_cd (ac|bd) * (t2[ijcd] + t1[ic]*t1[jd])`。
剩余的 Wick 方程、收敛阈值与 DIIS 沿用内存路径。每次成功执行后释放本次暂存文件。
报告分别给出受控内存峰值、外部容量估计、选定的驻留与写盘 payload，并单列
`vvvv` 的初始驻留、写盘和一次性读回字节数。每步需要再读取的字节数等于
`integral_virtual_spill_bytes - integral_virtual_reload_bytes`。
振幅、残差和 DIIS 仍需驻留在内存。暂存积分文件仅用于本次求解。

### 分布式同自旋梯子

`cc/distributed.hpp` 的 `PrepareDistributedCCParticleLadder` 接收按占据对分布的
`T[(ij),(cd)]` 和输出，以及按虚轨道归约对分块的 `W[(cd),(ab)]`。各对按严格三角
存原始代表值。对 `c>d` 求和已包含完整指标公式里的 `1/2`，所以无需再缩放。
执行和切向收缩复用 `GlobalArrayGemmPlan`，伴随通过 `OwnerRowsVjpInto` 分块归约。
`CCParticleLadderJacobianInto` 在固定相互作用下叠加实 Fock 能隙，并直接在
`GlobalArraySolverSpace` 的紧凑本地向量上应用算子。使用
`CCParticleLadderJacobianInto<true>` 应用其伴随，可作为 `GlobalArrayFgmresInto`
的矩阵自由作用。每次使用已有计划的同一份通信工作区，Krylov 向量保留在各自 owner 上。

`PrepareDistributedCCHoleLadder` 将占据对相互作用按与振幅相同的输出行分布。
以 canonical 自旋轨道约定记 `W[(ij),(kl)] = v[k,l,i,j]`，空穴项为
`sum_{k>l} W[(ij),(kl)] * t[(kl),(ab)]`，同样已包含完整求和中的 `1/2`。
前向广播有界振幅面板，振幅伴随归约到对应行的 owner。两者共用一个面板工作区。
`CoefficientVjpInto` 直接累加本地相互作用伴随，允许复数相互作用和种子。
先调用空穴计划的 `Execute`，再调用 `CCParticleLadderJacobianInto` 并取 `beta=1`，
可得到能隙和两个梯子的合成作用。伴随分别选用两个接口的 `<true>`。
这些计划是同自旋梯子的独立快速路径。

### 分布式 canonical CCSD 方程

`wick/distributed.hpp` 的 `DistributedWickEquationPlan` 可直接消费
`cc/kernels.hpp` 生成的 `CompactCanonicalCCSD{Energy,Singles,Doubles}PlanRecipeData`。
三个计划使用同一套 canonical 自旋轨道绑定顺序，分别计算相关能及完整的 singles
和 doubles 残差。每个指标空间的各个出现位置使用一致的规则切块，允许尾块；输入
为秩 2/4 的 GlobalArray，稠密输入和振幅可分布存储。局部面板复用构建时冻结的
einsum 路径。标量求和的分块各处理一次，残差输出只有 tile owner 写入。

将计划的第三个模板参数设为 `true` 并链接 `autoqc::autodiff`，可调用
`ValueJvp`、`ResidualJvpInto`、`ValueVjpInto` 和 `ResidualVjpInto`。
方向、种子和伴随使用相同的逻辑分块，VJP 向调用者提供的初始伴随累加。实内积下的
局部导数复用 Enzyme 数值入口，MPI 阶段负责传递活动面板。能量 VJP 的同一个种子
传给所有 rank，工作按分块唯一分配。
VJP 中默认构造的伴随 view 表示冻结该输入。冻结输入保留原值，反向跳过
只通往冻结输入的分支，并省去相应的全局梯度块。
多 rank 下同一次求值的重复操作数可复用现有的打包 tile，缓存随求值结束失效。
需要跨项复用时，可在所有必需工作区准备好之后调用
`PrepareRemotePanelCache(remaining_bytes)`。可选的第二个参数指定不可变输入前缀
的长度。这些输入须在计划的整个生命周期内保持不变，远程面板才可跨次保留。
导数计划还可用
`PrepareCotangentBuffer(remaining_bytes)` 在本 rank 合并同一目标 tile 的伴随贡献。
默认每个缓冲最多 32 个槽。有不可变输入时，读取缓存可用最多 512 个槽，
并为变化中的输入保留独立的槽。索引和数据合计仍最多 512 KiB。
读取缓存发生索引冲突时，在同一分区内查找相邻槽。
伴随合并在槽位冲突时先尝试相邻槽，再按需发送旧贡献，返回前发送其余贡献并同步目标。
启用缓冲会改变累加顺序。
预算不足或本地执行时使用直接路径。
变化中的输入缓存每次求值前清空，更新仍通过已有 `Sync()` 发布。
方向数据使用独立的操作数面板。

多 rank 调用者用 GA 的 `OpenRemoteAccess` 和 `Sync` 发布只读输入、JVP 方向和
VJP 伴随缓冲；残差及残差种子采用本地 tile。输入与伴随在执行期间各自独立，
VJP 返回前同步全部伴随。计划的预算包含本地计划元数据、面板和数值工作区。
运行期通信故障可能留下已发送的部分贡献，此时调用者应丢弃本次输出。

`cc/distributed_ccsd.hpp` 的
`DistributedCanonicalCCSDResult<T>::Run(context, allocator, fields, occupied, virtuals)`
从已准备的 20 个 canonical Fock/ERI 字段和占据、虚轨道能量求解稳态振幅。
输入沿用上面的发布约定，轨道能量在各 rank 一致。支持规则切块和空 rank。
初值由 `f_ai` 和 `v_abij` 除以负轨道能隙构造。振幅、残差和 DIIS 历史
由 tile owner 本地持有，归约物理残差范数与拟合内积。小 DIIS 拟合在 rank 0
求解后广播系数。返回的只读振幅视图借用结果持有的存储，context 和 allocator
须比结果长寿。可选预算计入新增的结果、计划和工作区，输入容量由调用者先行计费。
求解器和稳态伴随先完成必需空间的分配。稳态伴随优先用剩余额度准备伴随合并缓冲，
然后准备远程输入面板缓存，两者都按 doubles、singles、能量的顺序分配。
跨节点时，原始迭代只跨次保留固定 Fock/ERI，变化中的振幅每次重读。
稳态伴随的整个线性求解都在同一收敛根上，因此也可跨次保留该根的振幅。

返回结果的 `AdjointInto(allocator, fields, gradients)` 重新验证物理残差，
用 Enzyme VJP 和 owner-local GMRES 解 $R_t^*\lambda=-E_t^*$。
doubles 伴随投影为 $(I-P_{ij})(I-P_{ab})/4$，定义在原始全指标
的实内积上，复数振幅的 Krylov 系数为实数。每次矩阵向量乘只累计 T1/T2
伴随，两种激发秩和 Krylov 向量按原 tile owner 存放。
线性残差通过验证后，向已发布的字段输出累加 $E_H^*+R_H^*\lambda$。
返回的 `SolverReport::backing_bytes` 含当前 rank 的工作区峰值，
输入与调用者的梯度存储需另外计费。
这里的梯度作用于准备好的 Fock/ERI。下文的分子 GCCSD 入口继续沿轨道旋转求导。

### 分布式 canonical CCSDT

高阶 canonical CC 的驻留求解在跨节点时，从通过预算预检后的剩余内存准备远端面板缓存。
各收缩计划只跨迭代保留固定的 Fock 和 ERI 面板，每次计算仍从本轮振幅读取活动面板。
同节点使用原有直接读取。缓存不足时按可用容量准备，整个迭代结束后随计划释放。

包含 `cc/distributed_hierarchy.hpp` 和 SDK 生成的 `cc/distributed_kernels.hpp`。
`DistributedCCHierarchyResult<T, CCDistributedTileProvider<T>>::Run`
接收与 canonical CCSD 相同顺序的 20 个已准备的 Fock/反对称 ERI 字段、
两组预条件轨道能量、`CCSDOptions` 和显式预算。振幅从零开始，T₁/T₂/T₃
随各自的 GA tile owner 分布。保留 full-index 振幅约定，重复指标和可选的自旋
禁戒分量在迭代中清零。预算计入返回振幅、GA 元数据、残差、预条件、
Wick 面板和 DIIS；输入字段和构建期只读配方另计。

`DistributedCCHierarchyPlan<T, CCDistributedTileProvider<T>, true>`
在同一绑定上计算 E/R 及其 JVP/VJP。VJP 向现有伴随累加，使用全指标实内积。
调用者负责按上述 GA epoch 规则发布输入、方向和伴随。底层结果借用执行
context 和 allocator。

已收敛的 canonical 结果可调用 `AdjointInto(context, allocator, fields, bars)`。
该方法重新验证原始残差，在每组独立交替的 full-index 激发子空间求解
$R_t^*λ=-E_t^*$，再把 $E_H^*+R_H^*λ$ 累加到已发布的 Fock 和 ERI
伴随。Krylov 用实内积，秩 $r$ 的投影含 $1/(r!)^2$。输入字段须与求解时
一致。可省略冻结伴随输出；显式自旋标签约束的根暂未支持此接口。

标量 GHF 的分子入口为 `GCC<3>(ref).Run(context)` 或
`CCSDT(ref).Run(context)`，包含 `cc/hierarchy_orbital.hpp`。
它沿用分子 GCCSD 的 spin-stacked AO→MO、冻结核 MO 选择和 owner-local
Fock/反对称 ERI 发布，再求解同一组构建期 E/R 的全部三个激发秩。
`Amplitudes<3>()` 返回全指标分布式只读视图。结果保留分子的内存资源，
执行 context 需要活到结果释放。此分子入口的积分和振幅均驻留内存。
同一方法的 `RunWithOrbitalGradientInto(context, gradient)` 返回任一 owner 上
一致的复数 occupied×virtual 轨道梯度。也可在 `context` 和 `gradient`
之间传入按 occupied、virtual 排列的 Givens chart 参数，使输出对应于该点的
坐标导数。它用验证后的收敛根伴随连接现有 Fock/ERI 和参考能的轨道响应，
输出在所有检查成功后写入。此接口需要 Enzyme 数值库。
HDF5 构建下，`RunAndSaveCheckpoint(session, name, generation)` 可保存达到
迭代上限的 T₁/T₂/T₃，`RunCollectiveFromCheckpoint(context, path, generation)`
按当前 owner 直接恢复三组张量，重算 E/R 并建立新的 DIIS 历史。检查点校验
分子定义、MO frame 与冻结核、方程和构建指纹，以及振幅的逻辑 tile 校验和。
单 rank 写入使用 `kSerial`，多 rank 使用 `kShared`。相同逻辑切块下可以改变
rank 数。检查点传输复用既有 64 KiB 有界工作区。可选 `kRankLocal` scratch
沿用 AO→MO 的半变换暂存策略。需要继续求轨道梯度时可用
`RunWithOrbitalGradientFromCheckpointInto(context, path, gradient, generation)`。
它恢复右态并重新求解伴随后写出梯度。CCSDT 的振幅和导数迭代工作区仍驻留内存。

同时包含 `cc/hierarchy_orbital.hpp` 和 `cc/distributed_orbital.hpp` 后，
`OO(GCC<3>(ref)).Run(context, coordinates)` 使用现有 collective BFGS 与线搜索，
优化 CCSDT 实能量。每次试探使用上一个接受点的右态与左态作初值，并按各激发
秩的独立坐标范数限制根位移。返回接受点的系数、坐标、梯度与分布式 CCSDT 状态。
`State().LocalLambda<3>()` 借用本 rank 的 Λ₃，顺序与 T₃ 的本地 GA tile 一致。
`Report()` 区分外层迭代上限、驻点收敛及输出有效性。
HDF5 构建下，`SaveCheckpoint(session, result)` 保存接受点的轨道系数、Givens
坐标、梯度、T₁/T₂/T₃ 与 Λ₁/Λ₂/Λ₃。单 rank 写入使用 `kSerial`，多 rank
使用 `kShared`。`LoadCheckpoint(context, path)` 按当前 owner 恢复数据，可改变
rank 数。`RunFromCheckpoint(context, path)` 从接受点重算 E/R 和伴随，并用新的
BFGS 历史继续优化。检查点校验有序 MO frame、冻结核、生成方程、构建与完整载荷。

`RelaxedHessianInto(context, allocator, fields, direction, output)` 在固定 MO
坐标系下计算 canonical GCCSDT 实能量对 Fock 和反对称 ERI 的松弛 Hessian
作用。方向遵守同一物理张量约定，各未绑定方向按零处理。它重用右态并依次求解
Λ、T 的一阶响应和 Λ 的一阶响应，再向选定的输出字段累加结果。输入与输出
的远程访问由调用方按 `AdjointInto` 的约定管理。报告对应最后进入的线性求解，
受控工作区由 `byte_limit` 限制。线性求解未验证收敛时不写入字段输出。

跨节点且振幅驻留内存时，解析梯度和 Hessian 作用复用固定的 Fock、ERI
和右态 T 的远端 tile。同一收缩内对同一目标 tile 的伴随贡献先在本 rank
合并，再由 owner 累加。读缓存与合并缓冲共用每条方程的容量上限。每条
方程还可准备有界的两侧传输，每 rank 同时保留最多四个发送包，单包数值载荷
最多 64 KiB。各 rank 共同决定能否启用，工作区不足时沿用单边累加。所有缓冲
取自求解器工作区预留后的剩余预算。本轮贡献全部收到后才发布输出。每次响应
重新建立缓存，切向数据按当前值读取。

`GCC<3>(ref).RunWithOrbitalHessianInto(context, coordinates, direction, output)`
求解同一分子轨道坐标点的 CCSDT 右态与伴随，并返回松弛实能量的
Hessian–向量积。坐标和方向使用相同的 occupied×virtual Givens 顺序及
复数实内积。解析计算包括轨道旋转的二阶项、当前密度引起的 Fock 响应、
反对称 ERI、参考态能量以及 T、Λ 的响应。所有 rank 传入相同的坐标和方向，
收敛验证成功后各 rank 得到完整的轨道向量输出。分布式数值字段保持本地
tile 所有权，密集临时量仅用在轨道矩阵和 chart。工作区计入分子和
context 的预算。此入口适用于目前的标量 GHF CCSDT。

传入 rank-local `ScratchSession` 时，`GCC<3>(ref).Run(scratch)` 优先在
当前预算内驻留求解，预算不足时切换到 HDF5 振幅迭代。也可传
`CCAmplitudeStorage::kHdf5` 显式选择写盘路径。两种布局使用相同的 Wick
残差方程，写盘路径逐 tile 生成残差和 Jacobi 步，在剩余容量内保留 DIIS
历史和可复用面板，按迭代轮换完整的 rank-local 振幅文件。跨节点时
scratch 目录须对所有参与 rank 可读。收敛或达到迭代上限后释放 MO 字段，
各 rank 仅把最终结果的 owner-local 振幅读回内存。报告记录逻辑振幅读写、
DIIS 历史驻留与读写，以及预留的外部 HDF5 缓存容量。

只需保留 HDF5 结果时，可用
`GCC<3>(ref).RunToCheckpoint(checkpoint_session, scratch_session, name, generation)`。
它返回 `(CCSDReport, ScratchPath)`。与 `Run(scratch)` 的驻留结果不同，
此入口释放 MO 字段后，将最后一代 T₁/T₂/T₃ 从 rank-local 暂存逐 tile
写入可重启的检查点。每个 rank 只需一个振幅 tile 和有界 I/O 缓冲区。
两个 session 共用同一 context。迭代 session 使用 `kRankLocal`，检查点
session 在单 rank 使用 `kSerial`，多 rank 使用 `kShared`。写入沿用科学身份、
逻辑 tile 校验和与完整代次提交协议，可用 `RunCollectiveFromCheckpoint`
在不同 rank 数下读取到内存并续算。

在同一 `RunToCheckpoint` 调用的末尾传入 `restart_path, restart_generation`
即可全程写盘续算。输入检查点按当前 rank 的 tile 所有权逐块读取，在开始
Wick 迭代前校验科学身份、代次和完整振幅摘要。读取阶段也仅用一个振幅 tile
和有界 I/O 缓冲区。求解从保存的振幅重建 DIIS 历史，并写入指定的输出代次。

`RunWithOrbitalGradientInto(scratch, coordinates, gradient, solver, storage)`
也可对写盘右态求解析轨道梯度。它从已关闭的迭代代次读取 T₁/T₂/T₃ tile，
重验右态残差，并求解同一个实内积伴随方程。Krylov 基向量可按内存预算保留
一部分，`CCAmplitudeStorage::kHdf5` 可强制将它们写盘。Λ、当前工作向量
和场梯度分块仍驻留内存。右态在梯度求解完成、MO 字段释放后读回到返回对象。
`kAuto` 优先驻留，准备空间不足时允许重试写盘。

将轨道梯度输出视图作为第三个参数传给
`RunToCheckpoint(checkpoint_session, scratch_session, gradient, name, generation,
restart_path, restart_generation, solver)`，可在同一固定参考轨道上完成写盘
续算、解析伴随和检查点发布。右振幅与 Krylov 基向量保持写盘，求解阶段
仍需驻留 Λ、投影工作向量和场梯度 tile。调用返回 `(CCSDReport, ScratchPath)`，
并在两套方程验证收敛、检查点成功提交后填充 `gradient`。检查点保存
T₁/T₂/T₃，轨道梯度写入调用方视图。

`RunWithOrbitalHessianInto(scratch, coordinates, direction, output, solver, storage)`
可在固定相同 Givens chart 的前提下使用写盘右态。解析松弛响应和驻留接口一致，
包括右态、伴随、场及 chart 的二阶项。求轨道梯度时已验证的 Λ 直接用于
后续的 T 和 Λ 方向响应。三次线性求解均可使用写盘 GMRES。`kHdf5`
可以强制写盘；自动模式在右态切换到 HDF5 后仍按可用预算保留 Arnoldi 基列。
恒等预条件器复用 Arnoldi 基，驻留工作区按 `restart + 5` 条向量计费。
右态迭代、场导数读取
和 Krylov 基向量的传输使用有界缓冲。写盘 GMRES 从残差 tile 验证右态，
直接在求解器的残差工作向量中生成各线性方程的右端项。真残差复核复用已提交
候选解的缓冲。调用方提供解向量的路径可在五条工作向量放不下时改用四条：
候选解与残差共享缓冲，完成候选解提交后，把右端项逐块读入并原位计算
`b - A*x`。跨节点时，写盘梯度和 Hessian 也可在预留求解器和文件空间后
准备两侧累加。MPI 归约与复核频率沿用原设置。右态已写盘且响应预算紧张时，
首次伴随求解可直接从 GMRES 工作区写出已验证的 Λ。内存充足时使用三条
完整的 rank-local 工作向量。任一 rank 的预算容纳不了通常的紧凑模式时，
所有 rank 统一切到两向量模式，调用者自备解向量的入口也支持该模式。
候选解、真残差和算子像复用两条 Arnoldi 工作向量。周期起点另存 HDF5，
被复核覆盖的基列可按需读回。算子仍需两个独立的 rank-local 输入和输出缓冲，
两向量模式额外需要传输缓冲和小型投影矩阵。
后续从各 rank 自己的文件按所属 tile 读入 Wick 工作区。Λ 文件预留
40 KiB HDF5 缓存和 4 KiB I/O 工作区。报告分别记录 Krylov 工作区（含
重启基点）、右端项和 Λ 的逻辑读写字节，Λ 计数见
`scratch_solution_read_bytes` 和 `scratch_solution_written_bytes`。
场分块、当前方向响应及投影工作区仍驻留内存。

写盘 GMRES 在预算不足以保留指定重启长度的投影矩阵时，可缩短重启周期。
各 rank 使用各自预算可容纳长度的最小值。自动写盘和显式全盘都沿用原有
收敛阈值与真残差复核。

分布式 `OO(GCC<3>(ref))` 可用
`.WithAmplitudeStorage(CCAmplitudeStorage::kHdf5).Run(scratch, coordinates)`
让右态迭代和伴随 GMRES 写盘。显式写盘模式在下一个试探步前把接受点的 T
和 Λ 暂存到同一份 rank-local scratch，释放旧振幅。自动模式优先使用预算内
的驻留和写盘迭代，仅在保留旧振幅仍遇到工作区不足时暂存接受点。试探步按
tile 热启动 T 并检查根位移，通过后读取 Λ 热启动伴随。若所有试探被拒绝，
恢复最近接受点。报告的 `root_spill_bytes` / `root_reload_bytes` 记录每 rank
的接受点传输字节，独立于右态迭代与伴随 GMRES 的传输量。

`Run(scratch, coordinates)` 返回驻留的 T 和 Λ。只需保存接受点时使用
`RunToCheckpoint(session, scratch, coordinates)`，返回 `{report, path}`。
试探步的 T 按 tile 写盘，伴随求解完成后保存 Λ，接受点与试探点使用两个
rank-local 槽位。结束时直接将接受点按 tile 写成现有 OO checkpoint，包含
坐标、系数、梯度和 T/Λ 的完整数据与校验摘要。若内层初始根失败，路径为空；
若线搜索停滞但已有有效接受点，则保存该接受点，报告保留停滞状态。
`RunToCheckpoint(session, scratch, {}, name, generation, restart_path, restart_generation)`
按当前 rank 所有权读取旧 checkpoint，将 T 和 Λ 逐 tile 写入新的 rank-local
scratch。科学身份、代次和校验摘要通过后才进入优化。续跑只返回新报告与路径，
初始坐标沿用 checkpoint。`LoadCheckpoint` 和 `RunFromCheckpoint` 仍返回
驻留的 T/Λ。伴随求解的 Λ 及其工作向量仍需内存。更高激发秩及其他参考的高阶
MPI OO 仍待支持。

### 分子 RCCSD 和 GCCSD 的 collective 入口

包含 `cc/molecular_distributed.hpp` 后，`RCCSD(ref).Run(context)`
接受 NoSym 的实数或复数球谐 RHF 参考。各 rank 提供相同的数值参考和有序 MO，
支持冻结核。AO→MO 直接发布 `(pq|rs)` 空间 Coulomb tile，CCSD 迭代
使用原生空间 Wick 方程和分布式 DIIS。Doubles 服从
`t[i,j,a,b] = t[j,i,b,a]`，保留重复占据或虚轨道指标的分量。
单 rank 在容量允许时复用本地求解和振幅存储。结果通过 GA 视图提供本地
振幅 tile，持有 Mole 资源，须在 context 关闭前释放。

实数 RCCSD 选定必须使用的分解图后，`CCSDFieldLayout` 按 Wick 生成的输入表
筛选 MO 积分。当前图读取 16 种占据与虚轨道组合中的 6 种。给定 tile 宽度、
轨道数和分工，`LocalBytes<T>(ranks, process)` 可在编译期统计本地字段及其
描述符。振幅、DIIS 和收缩缓存另计。重启、轨道响应及保留通用回退的路径
仍准备完整的积分字段。

启用 HDF5 时，`RCCSD(ref).Run(context, scratch)` 使用属于该 context 的
`RankLocal` 会话。规划优先驻留 AO→MO 半变换行，预算仍不足时才按 rank
写出超额行，变换后删除。迭代字段和振幅仍需驻留。

`DistributedRestrictedCCSDResult<T>::AdjointInto` 可对调用方保留的分布式
Fock/Coulomb 字段求收敛相关能的伴随。分子 `Run(context)` 会释放这些临时字段。

`RunWithOrbitalGradientInto(context, coordinates, gradient)` 也接受实数或复数
球谐 RHF。省略 coordinates 时在原参考点求导，传入 RankLocal 会话可按预算暂存
半变换。梯度为同一有序旋转 chart 的 active occupied × virtual 实内积梯度。
空间路径用闭壳层 `2J-K` 更新物理 Fock，在参考能量中计入占据权重 2，
按 Coulomb 的共轭顺序拉回全部四条积分腿。冻结轨道保持原位。

`OO(RCCSD(ref)).Run(context)` 及 scratch 重载复用下文的 KeepSingles
驱动。RCCSD 根追踪按 `(ia,jb)` 联合交换的独立 doubles 坐标计量。
OO 接受点的 HDF5 文件可保存并恢复实数或复数 RCCSD 的 C、κ、梯度、T 和 Λ，
使用独立于 GCCSD 的科学身份与 Wick 配方。下文的三种接受点接口可直接用于
RCCSD。固定轨道的分布式振幅续算见下文，文件也绑定实际 MO 相位和轨道顺序。

#### 标量 GHF

包含 `cc/molecular_distributed.hpp` 后，`GCCSD(ref).Run(context)`
接受球谐 AO 上的标量 GHF 参考。各 rank 提供相同的 SCF 参考数据，入口
检查实际 MO 系数、Fock、能隙和有序 active 轨道。rank 0 投影 Fock，
AO→MO 由各 rank 处理自己的 bra 行批次。

复数变换包含 α/β 的两电子自旋求和。接收一块 (q) 指标的完整 ket
切片后，直接组装 (v_{pqrs}=(pr|qs)-(ps|qr))。
AO→MO 批次跨过占据或虚轨道的 tile 边界时，发布各自连续且互不重叠的区段，
每个积分元素有唯一写入者。奇数占据也可使用宽度为 4 的 Wick 分块。
只保留分布式半变换、当前切片和
各 owner 的 Fock/ERI，不构造全量 AO/MO 积分副本。求解阶段在释放
变换工作区后用已有 canonical Wick 方程迭代。结果保留 Mole 资源，
调用者的 context 必须活到结果释放。
单 rank 且 context 可覆盖 Mole 的可用额度时优先复用本地 GCCSD 求解。
对齐满足时振幅缓冲直接移交给 GA，其余情况按预算重排。紧预算可使用分块路径。

启用 HDF5 时，`GCCSD(ref).Run(scratch)` 接受 `RankLocal` scratch session，
使用该 session 的执行 context。容量计划先计入已分配字段、AO→MO 工作区、
tile 和预算中的外部库缓存，再让各 rank 保留尽可能多的完整半变换行。
若能全部驻留则不创建文件。其余行按 rank 写入 HDF5，变换完成后删除。
RCCSD 和 GCCSD 的单数据集暂存文件采用连续布局和小额元数据缓存，
将可用空间留给数值行及顺序读写缓冲。
`Report()` 给出当前 rank 的驻留与写盘字节数。迭代使用的分布式 Wick 字段、
振幅和工作区仍需驻留。

`ExecutionContext` 入口提供
`GCCSD(ref).RunWithOrbitalDerivative(context, i, a, z)`，
返回收敛的 GCCSD 结果及总能量实部在当前参考点的方向导数。
`i` 和 `a` 分别是 active occupied 和 virtual 的零基序号。
旋转以 `K[a,i]=z`、`K[i,a]=-conj(z)` 定义，冻结轨道保持不动。
分布式隐式伴随复用 Wick 场的 VJP。方向收缩包含四条积分腿、
Fock 的占据密度项和参考能量项。各 owner 仅收缩自己的场伴随，
以有界面板读取所需原始积分，最后归约一个实数。
启用 HDF5 时，也可传入
`GCCSD(ref).RunWithOrbitalDerivative(scratch, i, a, z)`。
若半变换行写入 scratch，先回读并完成 MO 字段发布，再释放暂存文件和
I/O 工作区。伴随使用这些驻留字段，字段伴随、Krylov 工作区与振幅也须驻留。
两个入口均计算固定几何、指定参考点的一条轨道方向。
`GCCSD(ref).RunWithOrbitalGradientInto(context, gradient)` 及接受
`ScratchSession` 的同名入口则用一次振幅迭代和一次隐式伴随计算完整轨道梯度。
每个 rank 提供形状为 `[active occupied, virtual]` 的可写本地矩阵。
非重叠的跨步布局也可使用。对 `K[a,i]=z`，方向导数为
`real(conj(gradient[i,a])*z)`。各 owner 使用本地场伴随与原始场 tile
计算贡献，只归约这个二维矩阵。输出在各 rank 成功后才写入。
冻结轨道不在坐标中。

可在 context 或 `ScratchSession` 后再传入 `std::span<const std::complex<double>>`
来评价固定 chart 中的试探点。坐标按 active occupied × virtual 行优先排列，
依次应用复数 Givens 旋转，约定 `K[a,i]=x[i,a]`、`K[i,a]=-conj(x[i,a])`。
每个 rank 提供相同的点。返回的能量和振幅对应试探轨道，输出是对这些输入坐标的
梯度。若用 `d` 表示坐标方向，则导数是
`real(sum(conj(gradient[i,a]) * d[i,a]))`。

准备期将 SCF 的物理 Fock 投影到试探轨道，用分布式反对称积分对活性密度差
收缩后更新 Fock 和参考能量。冻结密度仍计入参考能量，并在密度差中抵消。
求解保留所有非对角 Fock 项，对角值只用于预条件。隐式伴随先得到试探点处的
occupied–virtual 切空间梯度，再通过同一有序旋转的反向传播拉回输入坐标。
该接口也供下述分布式 OO 驱动评价试探点。

### 分布式 KeepSingles OO-CCSD

```cpp
#include "cc/distributed_orbital.hpp"

const auto result = autoqc::OO(autoqc::GCCSD(ref)).Run(context);
if (result.Report().output_valid) {
  const auto orbitals = result.Coefficients();
  const auto t2 = result.State().Doubles();
  const auto lambda2 = result.State().LambdaDoubles();
}
```

标量 GHF 参考支持固定 chart 的 BFGS 和 Armijo 搜索。可传入初始坐标，顺序与
试探点接口一致。结果拥有全部有效 MO 系数、坐标、梯度和分布式 T1/T2、Λ1/Λ2。
Λ 是收敛相关能对残差方程的实内积伴随。GCCSD doubles 以带正负号的完整
排序存储，RCCSD doubles 保持联合交换。MO 系数保留原列序和冻结列。各 rank 使用相同控制参数和初始点，共享的
`ExecutionContext` 须活到结果和 GA 借用视图释放。

每个后续试探点用上一接受点的 T 和 Λ 初始化，再按当前物理场分别收敛。
`max_root_step` 用独立激发坐标范数约束相邻接受点的振幅距离。
这是局部根追踪条件；近简并点仍可能停滞。拒绝的试探点释放候选状态，
保留上一接受点的系数、T、Λ 和梯度。`Converged()` 表示满足外层梯度阈值。
截断能量的虚部记录在报告中，优化目标为实部。

启用 HDF5 可用 RankLocal `ScratchSession` 替换 context。只暂存放不下的
AO→MO 半变换行，接受与试探状态同时记入预算。当前每个试探点重新准备
AO→MO 和 Wick 工作区，内层采用 CCSD DIIS 及 Λ GMRES。
`hot_controlled_allocations` 记录已准备 CC 振幅循环的受控分配，
不含每次试探点的准备。分布式 OO Hessian 与迭代场流式读写仍需验收。

### 分布式 OO-CCSD 接受点重启

```cpp
const auto method = autoqc::OO(autoqc::GCCSD(ref));
const auto partial = method.WithMaxIterations(4).Run(context);
const auto path = method.SaveCheckpoint(checkpoint, partial, "oo.chk", 7);
const auto resumed = method.RunFromCheckpoint(context, path.View(), 7);
```

HDF5 快照保存最后一个有效接受点的 C、κ、梯度、分布式 T1/T2 和 Λ1/Λ2，
以及接受点的能量、收敛状态和残差。checkpoint session 为单 rank 串行或
多 rank 共享会话。保存完成后才发布 generation，较旧或重复 generation
会被拒绝。

`LoadCheckpoint(context, path, generation)` 校验保存的数据并按当前 rank
分配振幅，可用于读取接受点。`RunFromCheckpoint` 在相同固定 chart
重建 Fock 和积分，用 T 和 Λ 作热启动，并按当前内层阈值复核原问题和伴随。
继续执行时重新建立 BFGS 历史，迭代上限按本次调用计数。可选的末尾参数接受
使用恢复 context 的 RankLocal 积分暂存会话。

文件校验绑定基组和几何、Hamiltonian、有效轨道顺序和数值参考相位、冻结核、
方程、标量和工具链身份。按照逻辑 tile 计算校验和，rank 数与 owner 分配
可在读取时改变。分配时计入当前会话的 I/O 缓冲和实际 owner 的 payload。

### 从 CCSD 振幅续算

启用 HDF5 后，包含 `cc/checkpoint.hpp`。本地 RCCSD（含复数）、原生 UCCSD、
标量 GCCSD 和 ROHF 的 PSA-CCSD 可将一次 `Run()` 返回的振幅保存为完整
generation，再从该状态继续迭代。

```cpp
const auto method = autoqc::RCCSD(ref).WithFrozenCore(1);
auto options = method.Options();
options.max_iterations = 4;
const auto partial = method.WithOptions(options).Run();
const auto path = method.SaveCheckpoint(serial_session, partial, "rccsd.chk", 1);
const auto result = method.RunFromCheckpoint(context, path.View(), 1);
```

保存使用调用方提供的串行 `ScratchSession`。generation 提交成功后才替换同名旧文件。
恢复需要相同的科学参考态，包括各自旋的实际 MO 系数、排列和相位、轨道能、
Fock、冻结轨道及 Coulomb 缩放。UCCSD 保存两个 singles 块和 aa/ab/bb
三个 doubles 块。PSA-CCSD 保存九个独立空间振幅块，并校验双占、单占、虚轨道
分区及多数自旋。文件校验后将振幅直接读入求解器所拥有的缓冲，
重新计算积分、能量和残差，使用新的 DIIS 历史和本次设置的迭代上限。
已有收敛的振幅仍会经过一次能量和残差检查。默认读取当前完整 generation，
也可显式要求指定 generation。

实数球谐 RCCSD 可把 `RunFromCheckpoint` 的第一个参数换成独立的
`kRankLocal` 积分暂存 session，按当前预算重新选择积分驻留和写盘。
该接口需要单 rank context，保存时机由调用方决定。

### 分布式固定轨道 CCSD 续算

`cc/checkpoint.hpp` 提供 `DistributedCanonicalCCSDResult<T>::RunAndSaveCheckpoint`
和 `RunFromCheckpoint`，也可用 `DistributedRestrictedCCSDResult<T>` 保存
空间 RCCSD。调用者提供同一组已发布的 Fock/ERI 字段、有序轨道能量和
非零的四字标识。该标识须编码轨道 frame、选择顺序、Hamiltonian 来源和数据版本。
保存期间字段和轨道数据保持只读。文件另校验实际字段数值、方程指纹、标量类型及
振幅校验和，记录编译器标识和保存时的收敛状态。

单 rank 写入用 `kSerial`，多 rank 用 `kShared` 的 `ScratchSession`。
文件只发布完整 generation。读取由当前 context 的 owner 直接接收 T1/T2，
允许改变 rank 数并支持空 owner，要求同一逻辑切块。传输使用现有 HDF5
checkpoint/IOPlan，传输缓冲每 rank 最多 64 KiB。串行 HDF5 通过 root 分块转发，
Parallel HDF5 按 owner 访问。缓存和元数据另计。
续算初始化能隙并在读入的振幅上重算能量和残差，使用本次的 DIIS 历史和迭代上限。
该接口保存和恢复 CCSD 振幅，轨道以及左态由更高层方法负责。

球谐 RHF 和标量 GHF 可从分子入口保存和恢复分布式 RCCSD 和 GCCSD 振幅。
`RCCSD(ref).RunAndSaveCheckpoint(session, "rccsd.chk", generation)`
返回本次结果及已提交的文件路径。可以降低 `max_iterations` 以保存未收敛的振幅。
`RunCollectiveFromCheckpoint(context, path, generation)` 使用当前 rank 分布继续迭代。
`RunWithOrbitalGradientFromCheckpointInto(context, path, gradient, generation)`
在收敛后计算完整轨道梯度。分子入口校验几何、基组、实际 SCF 参考、AO 后端及
冻结核设定，然后重建 Fock/ERI。改变分块引起的末位舍入差异允许续算。
若需按预算暂存半变换，
可在这些入口的最后一个参数传入同一 context 的独立 `kRankLocal` 会话。
活动占据和虚轨道都须非空。单 rank 存档也使用分布式入口的逻辑切块。
续算使用新的 DIIS 历史，梯度会重新求解左态。

## 方程与归一化

`cc/equations.hpp` 的 `MakeCanonicalCCEquation` 接受激发秩集合和投影秩，
`MakeCanonicalCCSDEquations` 取 T1+T2，返回 E/R1/R2。
H 使用 reference-normal-ordered Fock 和反对称二电子积分：
`H_N=sum f_pq {a†p aq} + (1/4)sum v_pqrs {a†p a†q as ar}`；
输入 f 已包含参考占据的平均场，不能传入裸 h 后再次按本式理解。
这里 `Canonical` 指标准算符/全指标约定，出口保留完整 f，不丢弃非对角块。
`v_pqrs=g_prqs-g_psqr`，chemists g 定义包含第 0、2 腿共轭。
`T_k` 全指标系数为 `1/(k!)²`；t 的轴为 occupied 组再 virtual 组。
能量输出是 `<Phi|exp(-T)H_N exp(T)|Phi>`，不包含 Eref。

生成采用 connected-cluster 恒等式 `<P (H_N exp(T))_connected>`：H 的至多四个
quasiparticle annihilation arms 必须连到 T，每个 T vertex 至少直接连接一次。
根节点内部不做 contraction；它的 normal-order braces 只产生换位符号。
枚举满足投影秩的 T rank tuples，保留精确指数/簇阶乘；不把 disconnected 项带进热执行。
H 连接与外部投影匹配同一 T vertex 的同域反对称组时，仅选第一个未配对的腿，
将等价腿数乘入精确系数。交换这两个腿产生的 CAR 符号与振幅置换符号相消，
因此无需枚举随后会合并的阶乘个配对。不同 T vertices、不同域与 H 根节点不做此归并；
自由指标分配给哪个 vertex 仍完整枚举，原始 `1/(r!)²` 约定不变。
这与二体 H、纯 occupied→virtual、彼此对易的 T 的四重 BCH 等价。
不适用于 UnitaryCC，也未作为原生 spin-free ROCC 的理论授权。

秩和指标用动态 typed 数据表达，没有固定字符池；整数溢出与资源不足明确失败。
稳定分子出口的验收以 CCSD 与下述 OCCD 为基线；可选 CCSDT resident 入口见下文，
不能从可接受 rank 参数推导出任意高秩性能已验收。
独立矩阵 determinant enumeration 仅出现在 tiny oracle，未作为生产数值实现。

host 工具另有显式激发集合出口：
`autoqc_wick_codegen --cc-ranks 1,2,3 CanonicalCCSDT output.hpp`。
它沿同一规则生成 `CanonicalCCSDTProjection0/1/2/3Plan<T>`，分别输出 E/R₁/R₂/R₃；
输入槽依次为四个 Fock occupation blocks、十六个反对称积分 blocks，以及按升秩排列的 T。
每个 Tᵣ 的 occupied、virtual 两组分别反对称，payload 保存原始全指标值，不能预乘阶乘或 pair 权重。
重复、零或非法秩拒绝；生成失败保留原输出，成功关闭临时文件后替换。
构建期受控内存上限为 64 MiB，整数或资源超限明确失败。
该显式出口在生成前执行有界的精确整项合并；当前 `{1,2,3}` 的 E/R₁/R₂/R₃
从 6/63/458/2334 项化为 3/31/178/1005 项。它依赖输入声明的反对称性，
不改变原始全指标约定。full provider 另生成跨 E/R 的精确二元共享程序，
由 `CCResidualWorkspace` 在准备期按剩余预算选择；原投影 Plans 保留作导数和
预算不足时的 direct 候选。`UsesSharedContractions()` 返回选择结果，热执行不分配。
共享导数通过显式准备接口，在结果、求解器和相位内存入预算后尝试绑定；
`UsesSharedDerivatives()` 查询实际选择。固定轨道 E/R 不因此预分配大规模 shadow。
高阶 OO 和完整 Hessian 入口完成其准备后会尝试共享 JVP/VJP/方向 VJP；
预算不足时保持原有导数计划。
新程序按中间量寿命复用 caller-owned 数值空间；只复用当前一次调用的值，不缓存变化中的 T。
固定轨道 CCSD 和 tile 出口不受这一共享执行选择影响；完整契约见 `docs/wick.md`。
RHF 的共享 CCSD 轨道 workspace 在一次同步伴随求解内复用已验证固定点的原值，
通过求解器的 pullback 回调执行转置乘法；不增加跨调用缓存或指针身份假设。
再次求解会刷新当前振幅和物理字段，普通 `VjpInto()` 仍独立刷新；外部输出、
工作区和 alias 校验保留。其他参考和未选择共享计划的路径沿用原有行为。
Slurm 单核合成 CCSDT 测量中，共享导数的完整原值刷新基线相对原路径
加速约 1.06–2.12 倍；后续仅刷新必要原值的版本，JVP/VJP/方向 VJP 在该基线之上
分别再快约 1.96–2.06/1.78–1.85/1.20–1.23 倍。
(no,nv)=(4,8) 的受控绑定内存仍为 213.73 MB，原 direct 路径为 16.74 MB。
时间包含每次必要原值刷新，准备和第三方内存另计。逐形状的时间、误差、预算与
MPI 构建本地路径比较见 `docs/wick.md`；它不是分布式或完整分子 HVP 性能验收。
没有收缩项的严格零方程生成零 workspace 的 plan：primal 为 `output=beta*output`，
JVP 覆盖为零，VJP/VJPJVP 保持已有 cotangent；仍检查形状、冻结输出维数和 alias。
tangent、seed 必须恰为逻辑输出元素数，超长或不足均在修改输出前拒绝。
例如 `{3}` 的能量为零，R₃ 仍由真实收缩计算，不能用零能量代替完整方程。
CCSDT 头由 SDK 构建依赖生成并安装；普通 CCSD 不包含它，保持原有头文件边界；
实/复数非零 T₃ 的 E/R 与独立费米算符矩阵一致。通用复数核的 JVP/VJP/方向 VJP
沿用现有收缩导数接口，通过差分、实内积对偶和二阶对称性检查；这不是高阶分子轨道 HVP。
另以实/复数非驻定 T₁/T₂/T₃ 和保持输入对称性的方向，对照独立费米算符矩阵的
`exp(-T) (δH + [H,δT]) exp(T)` 检查全部 E/R 的 JVP。此式使用纯激发的
`[T,δT]=0`；验证方向保留反对称组和 H 的 Hermitian 关系，不把任意 full-storage
扰动当成合法物理坐标。
可选 `cc/hierarchy_orbital.hpp` 将这些核接入 `CC<3>(ref).Run()` 的 R/RO/U/G
分子路径；实现、独立数值验证和性能验收须分开记录。

高阶生成的独立数学检查另覆盖完整 T₁…T₄ 的 4 occupied/4 virtual 模型，以及
T₅-only 的 5 occupied/5 virtual 模型。以自旋无关空间 H 加 genuine-complex 自旋混合，
独立逐算符作用得到有限 `exp(-T) H_N exp(T)|Phi>`，检查 E/R 的选定规范分量、
occupied/virtual 换位和重复指标零值，最高阶残差均非零。这是 host 方程的抽样检查，
不是完整高阶分子求解或全部生成核的数值/AD 验收；determinant 枚举只用于 tiny oracle。

显式输出分块出口为 `autoqc_wick_codegen --cc-tile-ranks 2 CCD output.hpp`，
生成 `CCDTileProjection0Plan<T>` / `CCDTileProjection2Plan<T>`。构造参数为
`(allocator, inputs, output_tile, origin, workspace_limit, execution)`，其中 origin
按完整输出的 occupied 组再 virtual 组排列；Execute/导数接口沿用 full plan。
它与 `--cc-ranks` 使用相同的精确方程和整项合并，默认分子入口保持 full 路径。
仅计算请求的自由指标范围，完整 reduction axes 与 dense 输入仍由调用方提供，
无隐式全输出、全量 restore 或运行期 Wick/path search。

维护测试以独立矩阵检查非零 CCD tile/JVP，并覆盖实/复数、负 stride/共轭、
VJP add-to、方向 VJP、alpha/beta、空块、alias 和低预算拒绝。
T₅-only 的 5+5 genuine-complex 夹具另执行一个非零规范 R₅ 及物理 JVP：
完整输入 156,412,560 字节，primal/JVP scratch 分别 400/880 字节，
reverse 查询仍需 156,262,496 字节，并验证在总预算不足时拒绝分配。
这些局域生成核尚未接入高阶分子求解、压缩振幅执行、MPI/OOC 或高阶轨道 HVP。

`autoqc_wick_codegen --cc-compact-tile-ranks 1,2,3 Prefix output.hpp [--split]`
另生成同一 `PrefixTileProvider<T>` 契约的紧凑配方，复用 `WickEquationPlan` 与现有
einsum 核，不为每项展开独立 C++ 成员函数。`--split` 将常量表放在相邻 `.cpp`，
调用方须编译链接它；provider 的 `StaticBytes()` / `StaticIdentity()` 供显式预算计费。
Clang SDK 对缺失的 CC profile 使用该 split 路径，经既有 CMake archive 编译和链接；
已安装的 profile 保留原路径。常量表本身不要求 Enzyme 插件，也不代表新增了高阶分子 AD。
高层轨道 workspace 在计算剩余预算前登记静态表容量，准备失败回滚，成功后保留到资源
owner 销毁；后续求解失败不撤销已提交登记。低层调用者仍须分别计费静态表、完整输入和
reverse workspace。构建和数值失败均不允许隐式降阶或运行期生成。
完整 `{1,2,3,4,5}` 的局域核已在 5 occupied/5 virtual 的 genuine-complex 标量模型上
与独立 CAR 相似变换比较全部 251 个独立坐标，E/R 最大绝对误差约 `3.9e-16`；
T5 及其对 R3/R4 的贡献非零。该夹具的静态配方约 17.3 MB、受控动态峰值约
1.304 GB，不能把小输出 tile 解释为小总内存。这不是完整分子 CC5、OO 或 MPI 验收。

## RHF 自旋求和

`SpinTraceClosedShellCCSD` 从同一组一般自旋轨道方程生成空间 E/R。
spin Kronecker constraints 用连通分量消去，每个未固定分量贡献精确因子 2，
不枚举全部 spin assignments。singles 取 alpha；doubles 取 alpha-beta→alpha-beta。

`t_so = delta_ia delta_jb t_ijab - delta_ib delta_ja t_ijba`。
空间 t2 是原始代表值，具有 `t_ijab=t_jiba`；不是两个独立反对称 pair，
不带 sqrt(2) 权重。f 为相同的两组自旋块，v 按直接/交换拆为 chemists g。
不使用实 s8 假设，支持普通复数空间轨道；必须由 RHF 方法提供正确的域和模型身份。
已显式带 alpha/beta 标记的 host 指标拒绝进入这个 general-spin 追踪入口。
生成核返回完整 dense 物理投影残差；文末的压缩 binding 提供真实 storage VJP 与
方程伴随 z，不能把裸存储 cotangent 直接当成归一化的物理左态 Λ。

## 原生 UHF 自旋块

`SpinResolveUnrestrictedCCSD` 在 host 构建期从同一 canonical 方程解析 collinear
自旋。f/t1 的 spin delta 和 g 的直接/交换项产生约束；枚举未固定的连通自旋分量，
对 T2 检查占据/虚空间的自旋计数守恒。aa/bb 已是独立反对称组，不再套用 RHF 的
空间 direct-minus-exchange 振幅定义；ab 通过 occupied/virtual 两组自旋重排分别取符号。
来自完整 T2/4 的归一化保留，ab 的四个等价全自旋项合并后无额外乘二。

生成的 `kUnrestrictedCCSDSlots` 是唯一数值 layout 表：0–7 为两组四块 Fock，
8–55 为 aa/ab/bb 三组各16块 chemists g，56–57 为 alpha/beta t1，58–60 为
原始 aa/ab/bb t2。不同自旋长度独立；beta-alpha 的 g 用 pair exchange 访问 ab，
不误用 complex 独立 pair swap。六个 prepared plans 对应 E、R1a/R1b、R2aa/R2ab/R2bb。
热执行不解释自旋规则，也不形成完整自旋轨道 T 或 MO ERI。

`UnrestrictedCCSDMethod` 使用同一空间 AO S1 源，依次变换 aa/ab/bb 的独立系数集合，
顺序复用一个 full active-MO buffer 和最大执行 scratch；两套 Fock 保留实际 C†FσC。
结果提供 `SinglesAlpha/Beta()`、`DoublesAA/AB/BB()` 只读视图，持有同一资源 lease。
五块在一个显式 Buffer 中对齐；DIIS 向量中的对齐空隙始终为零并计费。
残差范数为五个原始块的欧氏范数，不是完整自旋展开域或独立 pair 的归一化 metric。
U 的 frozen core 对每个 spin 各冻结指定数目的 occupied，超过任一占据数即拒绝。

R/U/G 共用函数式 `CCSDIterateInto`：方法提供物理 E/R callback，solver 复用既有
DIIS/Jacobi，只修改显式传入的振幅、残差、候选和报告，未引入 std::function 或另一套 solver。
当前分子 UHF 入口使用既有 double UHF；complex 原生自旋块 kernels 单独验证，不冒充
已有 ComplexUHF driver。UCC 表示 unrestricted CC，不是 exp(T−T†)。

### 分子 UCCSD 的 collective 入口

包含 `cc/distributed_uccsd.hpp` 后可调用 `UCCSD(ref).Run(context)`。
各 rank 提供同一套球谐 UHF 参考和数值 MO，支持冻结核和空自旋域。
AO→MO 把 AA、AB 和 BB 的 Coulomb tile 直接发布给逻辑 owner。AA 和 AB
复用 α bra 半变换，随后释放明确计费的缓冲。五路振幅、残差和 DIIS 历史
按各自 owner 存放，不分配全量 AO 或 MO ERI。同自旋重复指标的 doubles
残差为零，五个振幅块沿用本地路径的约定。

驻留求解在准备阶段按本 rank 的 Wick 收缩依赖记录唯一远端 tile。固定
Fock/ERI 在发布后预读一次，振幅在每轮发布后批量预读。六条方程共享
缓存，MPI 初始化线程完成读取。缓存和键计入分子预算，优先接纳振幅，
其余 tile 由原读取路径处理。

值收缩在每个 Wick 项的一组求和轮次前校验面板绑定。轮次之间更新输入
数值，复用固定的输出和工作区。

实数分布式值方程在构建期合并满足 Coulomb 对称性的项。同自旋 ERI
可交换对内指标和指标对，异自旋 ERI 只交换对内指标。无 scratch、
固定轨道的多 rank 求解只准备生成方程及初始振幅所需的 24 个 ERI 字段。
复数值方程与原始字段的伴随保留通用布局。

固定轨道的实数多 rank 驻留求解对同自旋残差的每组等价 tile 只计算一个
代表。交换占据指标对内或虚指标对内的轴时各乘 −1，并将结果写到相应
owner。全部写入完成后才进入 DIIS。镜像复用一个计入预算的 tile 缓冲，
预算不足时执行全域残差。振幅和异自旋残差继续使用完整的 owner 布局。

结果的 `SinglesAlpha/Beta()` 和 `DoublesAA/AB/BB()` 提供本地 owner
可读的 GA 视图。结果及借用的视图须在 context 关闭前释放。
当单 rank 的预算能接纳本地求解时，结果直接复用其振幅缓冲。
启用 HDF5 后，`UCCSD(ref).Run(context, scratch)` 接受同一 context 的 RankLocal
`ScratchSession`。准备期先尝试全驻留，必要时在工作区、输出和 HDF5 缓存计费后
保留尽可能多的完整半变换行，把其余行写盘。AA 消费后，AB 读取同一 α 半变换；
预算允许时一次读回一批完整行，紧预算时只读当前矩形面板。BB 使用同一个暂存文件槽，
每个阶段完成即删除，全部驻留时不创建文件。

`Report().integral_resident_bytes` 为本 rank 两个自旋阶段最大的驻留半变换容量，
`integral_spill_bytes` 为两个阶段写出的逻辑 payload 之和。分布式 Wick 字段、振幅、
残差和拟合工作区仍驻留。Jacobi 更新复用拟合候选区，省去一条完整候选向量。

同一 RankLocal 会话可用于 DIIS 历史暂存。当各 rank 的完整历史都能驻留时，
无需创建暂存文件。内存不足时，为既有 QR/SVD 拟合和传输预留空间，再按各
owner 的预算保留尽可能多的振幅、误差快照，其余写入 HDF5。历史长度、拟合和
阻尼规则保持一致。外存采用明确预算的一条回读向量和 4–64 KiB 的传输缓冲，
另预留 64 KiB HDF5 缓存。与 AO→MO 半变换依次复用同一个暂存文件槽。
`CCSDReport::diis_history_resident_bytes` 记录历史有效负载驻留容量，
`diis_history_spill_bytes` 和 `diis_history_reload_bytes` 是该 rank 的累计 I/O。
跨节点且历史需要写盘时，先为 DIIS 保留最小工作空间，再用剩余容量缓存
远程面板。收缩期间六组方程还共用当轮闲置的拟合数据缓冲。更新振幅后，
下一轮重新填充这份缓存。
磁盘历史路径按 owner tile 计算残差和轨道能隙预条件，直接向历史槽发布
预条件后的误差，不在内存中形成整条残差向量。片段按原本地振幅布局保存，
已驻留历史槽接受相同的分块写入。每轮用全部本地 tile 的二范数得到全局
收敛判据。最后一次判定收敛时可能已写完该轮误差槽，省去第二遍残差收缩。
`CCSDReport::streamed_residual` 表示启用了这条路径。主振幅、分布式左态
仍驻留。内存可容纳完整 DIIS 拟合矩阵时沿用原拟合路径。否则逐块读取
HDF5 历史误差，把增广矩阵压缩成小型 Householder QR 三角因子。
各 rank 只交换这些因子，仍使用原有秩判据和小型最小二乘求解。
复数误差拆成实部与虚部，外推系数保持实数。应用权重时重新逐块读取快照，
无需容纳整条误差快照或完整拟合矩阵。实数路径可在收缩期间临时借用
QR 缓冲作远程面板缓存。`CCSDReport::blocked_diis` 表示启用了有界拟合。

### UCCSD 主振幅写盘

`UCCSD(ref).Run(context, scratch)` 在 RankLocal 会话下可将固定轨道
UCCSD 的主振幅切换为 HDF5。当工作区连驻留振幅、能隙和一个更新向量都
容不下时，准备期选择此路径。也可传入
`UCCSDAmplitudeStorage::kHdf5` 显式使用。跨节点要求会话的
`shared_path=true`，使每个进程能够读取其他 owner 已关闭的分片。

每轮从已发布的一代读出振幅，按块将预条件残差及更新写入 DIIS 历史。
原有 QR/SVD 求得的外推系数用于逐块生成下一代。允许驻留的历史随
预算确定。写入完成且所有句柄关闭后才发布下一代。此路径用零振幅起步，
收敛后释放相关积分和迭代工作区，再将最终振幅逐块读入方法结果。
`CCSDReport::archived_amplitudes` 和振幅读写字节报告所用路径。
固定轨道首次求解以及单点轨道导数可使用此路径。轨道方向导数和
完整轨道梯度的 scratch 重载也接受同一个存储选项，包含有限旋转的坐标点。
伴随执行期间，Wick 从已关闭的 HDF5 振幅分片按块读取原值，Enzyme
只处理内存里的 tile。恒等预条件的伴随 GMRES 复用一组 Arnoldi 基。
预算不足以容纳常驻基时，将可容纳的前缀留在内存，其余按列暂存。
右振幅可以独立留在内存。显式使用 kHdf5 时，整组 Arnoldi 基写盘。
正交化和线性组合使用有界分段，相邻 Arnoldi 步复用当前和新产生的列。
写盘 GMRES 在残差工作向量内生成右端项，暂存一次，只在验证真残差时回读。
`adjoint_rhs_spill_bytes` 和 `adjoint_rhs_reload_bytes` 独立记录其读写量。
Wick 反传逐 tile 取用当前向量的种子。
左态、矩阵作用所需的向量和场伴随仍驻留。续算和 OO 保留原有入口。

### 固定轨道 UCCSD 分布式续算

同时包含 `cc/distributed_uccsd.hpp` 和 `cc/checkpoint.hpp` 后，可将达到迭代
上限的五组振幅保存为 HDF5 checkpoint，并在其他 MPI 布局继续求解。

```cpp
const auto [partial, file] =
    method.WithOptions(first_stage).RunAndSaveCheckpoint(checkpoint);
const auto converged =
    method.RunCollectiveFromCheckpoint(context, file.View());
```

多 rank 保存使用可访问同一路径的 Shared `ScratchSession`，单 rank 可使用 Serial
会话。恢复要求相同的分子、物理参考轨道及其相位、冻结选择、积分后端和
Wick 方程。文件校验逻辑 tile，rank 数可改变。可选的 RankLocal 暂存会话用于
半变换写盘。`RunCollectiveFromCheckpoint` 从保存的振幅启动一轮求解，重新
积累 DIIS 历史。

### 分子 UCCSD 的轨道方向导数

`UCCSD(ref).RunWithOrbitalDerivative(context, spin, i, a, direction, solver)`
返回收敛的 UCCSD 结果和固定几何下总能量实部的方向导数。spin 0/1 分别为
α/β，i 和 a 使用扣除冻核后各自占据和虚轨道空间的坐标。方向对应
`dC_i = direction * C_a` 与 `dC_a = -conj(direction) * C_i`。
启用 HDF5 后可用同一执行 context 的 RankLocal `ScratchSession` 取代
context，AO→MO 按同一暂存预算准备。

伴随由五组固定点残差和 Wick reverse 规则建立。GMRES 验证左态后，按
`Re(E)` 的约定累加 Fock 和原始 Coulomb 的场伴随。AA/BB doubles
投影分别沿占据和虚指标反对称，AB 保留完整一般矩形域。轨道导数包含
变换四腿、两套物理 Fock 的总电荷 J 与本自旋 K 密度响应，以及参考能。
输入和输出场按 owner 计费；没有全量交换振幅。这个方向导数出口在收敛
的 UHF 参考点求值。


完整 α、β 梯度可用 `RunWithOrbitalGradientInto(context, {alpha, beta}, solver)`
一次求出。每个输出形状为相应自旋的 `{nocc, nvir}`，行、列分别按扣除冻核后的
占据和虚轨道顺序。允许不重叠的跨距视图，输出覆盖旧值。两路共享一次右态和一次伴随
求解。Coulomb 场的四腿在积分 owner 上处理，Fock 场伴随经自伴的 J/K 线性映射
回传到密度。这一步的全局归约只传两套小矩阵和梯度。

另一重载 `RunWithOrbitalGradientInto(context, coordinates, {alpha, beta}, solver)`
接受两路按同一顺序展开的轨道坐标。它从参考的两组系数沿各自 `SCFOrbitalChart`
旋转，更新全部场、两套物理 Fock 和参考能。返回值为该点的收敛 UCCSD 状态，
梯度通过实际旋转的 VJP 回传到输入坐标。这个有限旋转接口目前要求 NoSym UHF。
启用 HDF5 时两个完整梯度重载都可以传入 RankLocal `ScratchSession`。

### 分布式 OO-UCCSD

包含 `cc/distributed_orbital.hpp` 后，可在 NoSym UHF 参考上优化两套轨道。

```cpp
const auto oo = autoqc::OO(autoqc::UCCSD(ref)).WithGradientTolerance(1e-7);
const auto result = oo.Run(context);
if (result.Report().output_valid) {
  const auto beta = result.Coefficients(1);
  const auto lambda_ab = result.State().LambdaDoubles(1);
}
```

可选初始坐标按 α 后接 β、每块按占据行和虚轨道列展开；缺省为零。
`Coordinates(spin)` 和 `OrbitalGradient(spin)` 保持这个顺序，`Coefficients(spin)`
返回完整有效 MO 空间，冻结列保留在原位置。左态的 singles 按 α/β、doubles
按 AA/AB/BB 编号。右、左态按 owner 分布，结果须在 context 关闭前释放。

每个试探点在新的物理场重新验证右态和伴随，使用上一接受点的振幅与左态温启动。
根距离按独立振幅计量；拒绝试探点后保留上一接受点的能量、两套轨道、梯度和左右态。
启用 HDF5 时可传入同一 context 的 RankLocal `ScratchSession`。预算不足时可暂存
AO→MO 半变换、迭代振幅、DIIS 历史和逐列 Arnoldi 基。也可通过
`oo.WithAmplitudeStorage(UCCSDAmplitudeStorage::kHdf5)` 显式选择写盘。
同一选项适用于从 checkpoint 继续的试探点。已接受的 T 按本地 tile 写入新迭代
的第一代，根距离按同样的独立振幅计量。接受点的 T、Λ 和当前矩阵作用向量仍需要内存。

启用 HDF5 后，`oo.SaveCheckpoint(session, result)` 提交最近接受点的两套 C、
轨道坐标、梯度、五块振幅和五块左态。保存使用单 rank 的 Serial 会话或多 rank
可访问同一路径的 Shared 会话。`oo.LoadCheckpoint(context, path.View())` 按新
communicator 恢复各 owner 的块，`oo.RunFromCheckpoint(context, path.View())`
复核保存点的右态和伴随，然后用新线搜索历史继续。向续算传入独立的
RankLocal 会话即可使用上述写盘策略。

恢复要求相同的分子、物理参考轨道及其相位、冻结选择、积分后端和 Wick 方程身份。
checkpoint 校验每个逻辑 tile 和两套小矩阵，rank 数可以变化。

## 标量 GHF

GHF 直接消费同一个空间 AO S1 源。对 alpha/beta 行的系数窗口执行四组 σ/τ
变换，顺序求和后形成 `v_pqrs=g_prqs-g_psqr`；不套用 real s8 MO 对称性。
Fock 使用完整 generalized `C†FC`，包含自旋非对角部分，不调用相对论积分
也不把 GHF 转成 UHF。`T2` 与 `R2` 保留原始全域 ijab，分别对 i/j、a/b 反对称，
重复指标为零，能量里的 1/4 已在生成方程中；残差范数是完整存储域的欧氏范数，
不是独立 pair 坐标的归一化 metric。

R/G 共用 `CCSDMethod` 的准备过程，plan 类型和积分规则用
`if constexpr`/类型别名选择。RHF 仍只做一次 AO2MO 并使用 spatial 方程；
GHF 使用既有 canonical 一般自旋轨道 E/R。求解循环与 U 共享；未新增求解器或运行期家族分派。
冻结计数在 R 为共享空间轨道数，在 G 为单个 occupied 自旋轨道数。

RHF 与 GHF 均不是 ROHF 专化或 UCC 改名。ROHF 的分子入口使用以下独立 PSA flavor；
一般秩 coupling/metric 的代数验证不等于高秩数值 provider 已完成。

## PSA 独立坐标与数值内核

`cc/rocc.hpp` 提供局域 `ExpandPSACCSDInto` / `ProjectPSACCSDInto`，是
PSA[1] cluster / R[1] dual projection 的 SD 数值边界；分子 `RCCSD(rohf)` 位于 `cc/cc.hpp`。
定义来自 [Wang Part I](https://arxiv.org/html/2403.10128v1) 的式30–31和
[Part II](https://arxiv.org/html/2412.11029v1) 的式4–12；独立实现，未复制参考源码。
这里只在 `T1|Phi>` 层级自旋适配，不声称完全 spin-adapted。

调用方明确提供同一空间基的 D/O/V（双占据、alpha单占据、外部）次序，
beta-majority 需先按物理意义重标自旋。低层 kernel 只检尺寸，不替代上层轨道身份验证。
九个 `PSACCSDTensor` 槽依次为 DV、DO、OV、DDVV、DDVO、DDOO、ODVV、ODVO、OOVV。
`PSACCSDStorageShapes/StorageRank` 查询容量并检查三角数和形状乘积溢出。

| 块 | 独立存储 | 约定 |
| --- | --- | --- |
| DV、DO、OV | 二维 dense | 原始 spatial singles |
| DDVV | 一维三角 | 复合 `(i,a)` 对称 pair，含对角，无隐含权重 |
| DDOO、OOVV | 二维 pair matrix | 两个严格反对称 pair，重复指标为零 |
| DDVO、ODVV、ODVO | 四维 dense | 无额外 pair 交换声明 |

Expand 输出五个原始 fermionic 块 t1a/t1b/t2aa/t2ab/t2bb，沿用 native CC E/R ABI；
例如 mixed sector 带1/2、两个严格 pair 的 sector 带2，不能把所有空间振幅直接复制。
D/O/V=2/2/2 时保存72个独立值。物理 residual 再经 R[1] 的 dual 组合返回独立坐标；
Project 是 residual projection，**不是 Expand 的 VJP**；两者的真实存储伴随由独立的
`cc/response.hpp` 提供（见下节）。
两函数覆盖输出，不分配数值或 metadata；允许 affine stride/只读共轭输入，拒绝重叠
输出、输入输出alias及共轭输出，所有可预检错误先于写出。调用方保留数据及metadata寿命。
五个完整 native 自旋块需显式计费；没有隐藏 restore、全自旋 tensor 或全局池。

独立测试通过费米算符直接作用验证 real/complex、全部sector、闭壳和空域、负stride/
共轭、alias/overflow，并核对非驻定振幅下 `Expand → 已生成native E/R → Project`
与 literal `e^-T H e^T` 的相同投影。只在测试枚举 tiny determinant，生产没有枚举。
一般秩 coupling 的构建期定义见下节；高秩数值E/R、导数、MPI/OOC 和完整 OMP 性能
验收尚未完成，不能据此关闭M2或整个项目。

### ROHF 分子入口

`RCCSD(CorrelatedReference(rohf, result))` 仍属于 R 家族，并保留实际 H/W 身份。
`SelectPSACCSDColumns` 从真实的两个 0/1 occupations 选共享 D/O/V；冻结的是原始
列序中的双占轨道，选择先于变换。beta-majority 自动重标内部自旋，
`MajoritySpin()` 与 Report 的物理 alpha/beta 计数记录该关系。

两组系数必须相同且 S-正交；不用 effective-ROHF energies，也不独立旋转 alpha/beta C。
仅变换一次共享空间 Coulomb g；两个物理 `C†FσC` 和 g 的 occupation 子块为借用 affine
视图，直接绑定六个 native 自旋块数值 plan。每轮执行 Expand→E/R→Project，
求解的是 PSA 受限 cluster 和双正交 residual，不是 UCCSD-on-ROHF。
对角预条件器取两个物理自旋 Fock 对角的均值，完整非正则 F 仍参与残差。
残差范数是九类独立 raw 坐标的欧氏范数，不是 Hilbert metric 加权范数。

结果拥有压缩振幅、映射与 SCF 共享 lease。`.Domains()` 返回 D/O/V 数目，
`.Columns()` 返回对应原始 MO 列，`.Amplitudes(PSACCSDTensor::kDDVV)` 等仅借用只读存储。
所有五类 native T/R、两个 F、共享 g、DIIS、padding、plan metadata 和最大复用
scratch 都由 Mole 显式资源计费；热点不申请新的受控内存。BLAS/积分库内部内存仍为外部容量。
当前分子路径是 resident incore/local，MPI-enabled 构建也不自动成为 collective。

独立 H3/STO-3G 参考只用 PySCF 生成 ROHF 轨道/积分，再用九个 determinant 的
字面 creation/annihilation 矩阵、PSA 算符/dual 和 `exp(-T)H exp(T)` 求根，
不调用 PySCF 的 CC residual。闭壳 O=0 与已匹配的 RCCSD 能量核对；
自定义缩放 H 保留实际模型与失效检查。

### PSA 的一般秩科学约定

固定 profile 为 `PSA-T[1]R[1]-biorthogonal-v1`，即纯激发的部分自旋适配
cluster，以及同一算符空间的双正交投影。固定这一层级不保证截断态自旋纯，增加
激发秩也不自动保证 FCI；不能拿别的 spin-adaptation level 的结果作相等性参考。
闭壳 O=0 时恢复 spin-free cluster 空间。

对正交MO基中每个秩k及 canonical spatial hole/particle multiset：D holes、V particles 最多重复
两次，O holes/particles各自严格不重复；O hole固定alpha，O particle固定beta。
枚举particle的唯一排列，hole次序不再重复枚举；配对中其余自旋显式求和。
每个原始generator为 `E/k!`，只含 occupied→virtual quasiparticle creators。
`MakePSACouplingBasis` 在显式PMR上调用现有Wick CAR，精确删除零项/相关列，
按lexicographic配对次序选首个独立generator；没有固定字符池、rank≤4分支或轨道数上限。
同一个 tuple 的独立coupling数可以小于合法配对数，例如一个开壳triples签名为4→3。

独立坐标q是所选B列的系数，`T_k=sum_c q_c B_c`。构建期计算精确
`M=B†B`、`P=M^-1 B†`，故 `PB=I`、`B†=MP`。这里B列在纯激发CAR monomial
正交基中表示；没有数值determinant枚举、LeastSquares、容差删列或运行期metric求解。
M与P是rank、D/O/V和重复模式的常量；数值provider在构建期冻结这些模式，
不在准备/迭代期调用host代数或建立全局稠密metric。

SD数值接口保留已冻结的raw坐标：generic `E/2!` 与其间只有常数换基。
single、mixed sector为排列；DDVV非对角composite pair带2、对角带1，
两个strict pair的sector带4。若 `B_SD=B_generic A`，则
`P_SD=A^-1 P_generic`、`M_SD=A† M_generic A`。
真实存储域Expand的VJP仍是该实际线性映射的共轭转置；Hilbert metric中的P
不能直接当作full native数组的Euclidean VJP。SD 的真实存储伴随现已单独实现；
一般秩 coupling 的数值线性映射与真实伴随见下节；高阶分子 CC/OO 的完整接入仍未完成。

任意k的cluster项互相对易：每项均为偶数个纯quasiparticle creator，TT没有可收缩边。
对于至多二体normal-ordered H，最多四个annihilation arms，因此BCH4严格终止，
不是数值截断。投影定义为 `P exp(-T)(H-Eref)exp(T)|Phi>`。
OO保持共享空间C，只允许同一个kappa中的D↔O、D↔V、O↔V变化；冻结空间不得混入
active，trial需更新实际H/F/Eref。实验性 OO-CCSD 接口与失败边界见文末。

literal spin-occupation oracle验证闭壳rank1–5维数1/2/5/14/42、开壳rank3/5、
Pauli模式、SD总维数72/14、`PB=I`与`B†=MP`；独立NumPy原始配对矩阵另核对rank。
rank5是非零coupling及投影验证，不是rank5 CC残差/provider验收。
目前沿用checked int64有理数；如21!或任何中间量超范围明确抛错，不回退double。
生成复杂度仍有阶乘增长，受caller PMR预算约束；未声称任意高阶已实用。

## 高阶 resident CC 工作区与分子 profile

`cc/hierarchy.hpp` 的 `CCResidualWorkspace<Provider,...>` 消费 host 生成的
`PrefixProvider<T>`：固定的 `Scalar/kRanks/Plans` 和原有 E/R plans。
20 个只读 F/v occupation blocks 在 prepare 借用，shape/stride 复制到工作区；
其后按秩接 full-index T。固定轨道的 `CC<r>(ref).Run()` 只为展开后的 T
分配一组存储，收缩 scratch 仅按 E/R 计费。导数工作区还会分配 T 的方向和
伴随，并按各操作的最大 scratch 计费。两种模式都计费持久 metadata 和
可复用的面板。低层以 `WickContractionMode::kValue` 准备时，导数调用
在写入前报告 workspace 错误。
每次 E/R 调用只展开一次各阶 T，不在每条收缩中重复 restore。
这里只提供显式 resident lowering，预算不足拒绝；没有隐藏 OOC/fallback。

独立一般自旋轨道坐标使用 colex；可附冻结 PSA providers 使用 spatial `E/k!`
独立坐标。E/R、JVP、VJP、方向 VJP 都通过同一生成核和真实线性伴随组合，
VJP add-to 并保留 seeds。raw field 的导数 span 覆盖原始 Storage，包括 padding。
工作区可重复使用，但因持有数值 banks 而不可重入；并发调用使用独立工作区。
`Bytes()` 含自身及受控动态存储，不重复叠加 plans 已计入的 packing。
共享只读常量、第三方内部内存和进程 RSS 另计。

显式包含 `cc/hierarchy_orbital.hpp` 提供分子绑定：

```cpp
#include "cc/hierarchy_orbital.hpp"

// ref 为 typed CorrelatedReference；沿用既有 SCF/Mole 的共享寿命。
auto options = autoqc::CCSDOptions{};
options.residual_tolerance = 1e-10;
const auto result = autoqc::CCSDT(ref).WithOptions(options).Run();
const auto t3 = result.Amplitude(3);
```

安装包预生成 CCSDT，并通过 `cc/quadruples.hpp` 提供 CCSDTQ。
`CC<r>` 按 reference 自动分派，`RCC<r>` / `UCC<r>` / `GCC<r>`
在编译期检查 family。R 同时覆盖 RHF、complex-RHF 及采用原生
PSA-T[1]R[1] 的 ROHF。UHF 保留独立 Cα/Cβ 和固定 Nα/Nβ。
`autoqc build` 根据单文件的编译期方法请求生成额外激发秩，例如 CC5。
缺少已编译 profile 的直接 SDK 构建会在编译或准备期报告错误。

低层 `CCResidualWorkspace` 的 field direction/adjoint 各有20个槽，必须分别覆盖
原输入的完整 `Storage()`（包含 padding）；零方向使用等长零缓冲。分子适配层
允许空的物理 field direction，并在已准备的 bank 中补零，不在执行时分配内存。
工作区持有可变 scratch，不能并发复用同一实例；并发调用使用独立实例。

这里的 `Amplitude(k)` 是一维独立坐标，而不是 full-index `t_k`：
R/RO 使用所选 `E/k!` 系数，G 使用递增 hole/particle colex 代表。
U 在同一 colex 顺序中过滤不守恒自旋的激发：第 r 阶独立数为
`Σa C(noα,a) C(noβ,r-a) C(nvα,a) C(nvβ,r-a)`，代表值不附阶乘权重。
hole 先 α 后 β，particle 亦然；每一侧按 colex 排列，particle 侧变化最快。
U 的通道0/1固定为 α/β，不随 majority 改名。准备期保存线性 injection/gather
索引和五组 canonical banks，均显式计费；VJP 使用真实转置并累加到已有 adjoint。
UCCSDT 固定轨道计算也可用 `UCC<3>(ref).Run(context)`，提供按 tile
分布的 `Amplitudes<rank>()` 和 `Report().spin_occupied/spin_virtuals`。
占据轴按 α、β 排列，虚轴也按 α、β 排列。AO→MO 使用 UHF 的独立 Cα/Cβ，
右态迭代保留 `Nα/Nβ`，收缩复用公共全指标 lowering。
`Run(scratch, CCAmplitudeStorage::kHdf5)` 以 rank-local HDF5 存放迭代中的右态，
DIIS 历史按预算驻留或写盘，返回时恢复各 owner 的振幅。

`RunWithOrbitalGradientInto(context, coordinates, gradient, solver)` 使用
同一分布式右态和固定自旋的隐式伴随。坐标按行优先展平，梯度视图为
`[noα+noβ, nvα+nvβ]`，各轴均先 α 后 β。跨自旋坐标必须为零，
对应梯度位置写零。省略坐标时在参考轨道处计算。也可传入 rank-local
`ScratchSession` 使用写盘右态及 GMRES。收敛结果的
`LocalLambda<rank>()` 给出与右振幅 owner-local tile 排列一致的 Λ，
其中改变固定自旋电子数的分量为零。

`RunWithOrbitalHessianInto(context, coordinates, direction, output, solver)`
求完整松弛的轨道 Hessian 向量积。输入方向与坐标采用同一布局，跨自旋分量
必须为零，输出对应位置写零。右态线性响应及其伴随都限制在固定自旋空间。
也可用 rank-local scratch 进行写盘右态与 GMRES。

`OO(UCC<3>(ref)).Run(context, coordinates)` 复用分布式 BFGS 和同根步长
检查。输入按 α、β 顺序拼接两块展平的同自旋坐标，各块按占据、虚轨道顺序
布局。结果的 `Coefficients(spin)`、`Coordinates(spin)` 和
`OrbitalGradient(spin)` 保留两条独立自旋通道。
`.WithAmplitudeStorage(CCAmplitudeStorage::kHdf5).Run(scratch, coordinates)`
支持写盘试探和接受点 T/Λ 的临时暂存。返回时恢复接受点的驻留振幅。
OO-UCCSDT 的 `SaveCheckpoint`、`LoadCheckpoint` 和
`RunFromCheckpoint` 保存和恢复两套轨道、坐标、梯度以及 T₁/T₂/T₃、
Λ₁/Λ₂/Λ₃。`RunToCheckpoint(session, scratch, coordinates)` 直接发布接受点。
提供旧路径和代次时可按当前 rank 布局逐 tile 读取并继续优化。同步校验通过后
才使用文件中的 T/Λ。输出模式返回报告和路径，伴随工作向量仍需驻留。
OO-UCCSDT 的专用 spin-block 核和 MPI 性能验收仍待完成。
原有 UCCSD 的分块快路径保留。

UCCSDT 固定轨道的 `RunAndSaveCheckpoint` 和
`RunCollectiveFromCheckpoint` 使用与 GCCSDT 相同的 T₁/T₂/T₃ 数据集和
提交协议。`RunToCheckpoint(session, scratch, name, generation, path, old_generation)`
按当前 rank 布局逐 tile 恢复并续算，将新一代写盘后返回报告和路径。
独立的 UCCSDT 身份包含所选 α/β 轨道及顺序、自旋占据、轨道系数与
Fock 矩阵。相同张量尺寸的其他自旋扇区会被拒绝。
结果独立持有 q 与有序 MO 列；RO 列的通道0表示 majority，通道1表示 minority，
`MajoritySpin()` 给出其物理自旋。普通 CCSD 的既有 raw blocks 和接口不变。

物理 `C/h/g/F/Eref` 及其版本沿用 `CorrelatedOrbitalWorkspace`。
`CCHierarchyOrbitalWorkspace` 复用 MP 的 F/v 打包及其转置；更新 physical 后必须
显式 `Update()`，失效版本在写出前拒绝。native RO 只使用共享 C 的 D/O/V，
没有转 UHF。Jacobi gap 只作预条件，R/RO 用物理自旋 Fock 对角的均值；
完整非对角 Fock 仍参与生成残差。求解器沿用 DIIS + Jacobi，结果保留 singles。

当前为实验性本地 incore 实现，保留原 CCSD/CCD fast paths。
`OO(CCSDT(ref))` 复用现有 OO 调度；`OOCCSDOptions` 继续设置 primal、adjoint 和
外层收敛条件。其方法类型保留 `CCSpec<3>`，T1 始终保留，不能用 OCCD 代替。
`Run()` 返回共享资源寿命的独立 q/Λ/C/κ；`WithHessian` / `HessianInto` 使用
同一生成导数、GMRES 的 δt/δΛ 和真实轨道 chart 二阶，生产路径不做差分。
旧 CCSD 与高阶工作区共用 `cc/response.hpp` 的 Λ 求解，避免复制另一套算法。

OO 结果的 `Amplitude(block)` / `Adjoint(block)` 沿用既有从0开始的块号；
高阶 profile 的三块依次为独立 q1/q2/q3，与普通固定轨道结果的
`Amplitude(excitation_rank)` 区分。结果类型包含具体工作区，不能把 CCSDT 的
OO 结果当作 CCSD 结果交给 Hessian action。R/RO 的维护测试已验证完整松弛 HVP；
一般复数 scalar G 的 H6²⁺ 非驻定点另与独立 CAR 参考逐分量对照，梯度最大误差
3.5e-14，两个 HVP 方向的最大误差不超过1.1e-10。有/无 MPI 构建使用相同本地路径；
这里不代表分布式 CC。该近简并 G fixture 显式使用 `adjoint.restart=128`，
默认30的 Krylov 周期在规定预算内不足；没有降低精度或改用更低阶方法。
2026-11-17 的 Slurm CPU 配对验证已通过上述 G 的完整维护测试：
H₆²⁺/STO-3G、424 个独立振幅坐标，非零 T₃ 范数 1.80e-2；
包含中心/偏移点重新收敛 t/Λ、两个完整 HVP、双线性对称性和一次外层下降。
能量方向差分误差 5.66e-13 Eh，HVP 最大绝对/归一化误差
8.77e-12/1.31e-11，对称误差 6.31e-17；受控热分配为零。
无 MPI/MPI 构建本地路径分别耗时 1190.08/1191.29 秒，每套固定单 CPU；
这一次正确性运行不构成统计性能比较或外层驻点验收。
命令、源码/二进制身份和完整日志见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/ghf-after-shared-ad-validation.json`。
此前 600 秒超时的记录保留；本次只延长测量预算，未改变算例、精度或方法。
必要原值刷新版本随后重新通过两套配置的 R/RO/U/G 完整维护响应检查：
R/RO/U 合计每套约 43 秒，G 分别为 662.46/658.65 秒，保持相同的误差、
非零 T₃、中心 Newton 7 步/455 次矩阵作用及零受控热分配。
这是各一次完整正确性检查的耗时观测，未作为七组独立性能比较；原约 1190 秒记录保留。
新版本命令、身份和结果见同目录 `derivative-values-extended-validation.json`。
整个 M6 尚未验收。UHF 高阶新增验证记录见
`tmp/perf/wick-enzyme-20261113/cc-unrestricted-20261116/`；
四重激发各参考的完整数值/性能验收、更高秩分子入口、
MPI/OOC/checkpoint 及按需 method discovery 仍需完成。

原生实 UHF 的破缺自旋 H₄ 小模型有独立 q1/q2/q3=8/18/8，非零 T3，
CCSDT 与 FCI 相差约2.95e-4 Eh，避免以满激发极限代替截断方法检查。
有/无 MPI 构建的本地维护测试均通过：随机非收敛 E/R 对独立 CAR 的最大误差
2.3e-16，非驻定轨道能量方向差分误差3.0e-11，完整松弛 HVP 最大误差1.7e-11；
另检查两组独立轨道方向、VJP 累加、seed、失效版本、alias、结果寿命和零受控热分配。
这些是正确性证据；没有据此宣称 MPI 分布式 CC 或高阶 U 性能门槛通过。
补充探针在双配置下验证 H₆²⁺ 的 α/β 多数自旋、冻结核和独立结果寿命：
q1/q2/q3=14/54/46，冻结每自旋一个核后为6/3/0；随机 E/R 最大误差9e-16。
另以 β-only 轨道方向重收敛 t/Λ 差分，松弛 HVP 最大误差2.4e-12。

### 四重激发与独立输出坐标

`cc/quadruples.hpp` 单独包含较大的 `{1,2,3,4}` provider 和 rank4 PSA coupling，
提供 `CC<4>(ref)` / `CCSDTQ(ref)`，沿用同一方法、参考约束和求解器。
普通 CCSD/CCSDT 无需包含该生成头。R/RO 仍采用原生 PSA-T[1]R[1]，
U 保留两个系数集，G 保留一般自旋轨道；安装和 SDK 依赖同时包含该 provider。
固定小模型已分别验证 R/RO/U/G 的非零 T4 收敛能量；RO 包含多数自旋镜像，
G 包含真正复数自旋混合、随机 T1–T4 的独立 CAR E/R 和一、二阶方向导数。
这些局域数值证据不代表任意尺寸性能或分布式 CC 已通过。

`DistributedPSACoupling<T>` 在一维 PSA 独立坐标与二维 colex 自旋轨道代表
之间转换。展开使用生成的 B，投影使用对偶 P。两种 VJP 分别按真实转置累加。
计划按输出 owner 预排耦合项，执行只读取所需的输入 tile。调用方通过
`WorkspaceElements()` 查询本 rank 的临时面板容量。

RHF/ROHF 的 `RCC<3>(ref).Run(context)` 使用原生 PSA-T[1]R[1]。MPI 的
DIIS 和收敛范数都在独立坐标上计算，生成的 Wick 收缩在 owner-local
自旋轨道 tile 上执行。结果的 `Amplitudes<rank>()` 返回一维分布式 PSA
坐标，次序与本地 `Amplitude(rank)` 一致。ROHF 保留共享轨道和独立的两套
Fock 矩阵，报告的自旋计数按物理 α/β 排列。
在 H₄ 和 β 多数自旋 LiH⁺ 上，四个 rank 均持有非空的三阶坐标 tile，
逐元素振幅与本地解的最大差异均小于 5e-16。

`RunAndSaveCheckpoint(session)` 写出各阶 PSA 独立振幅，默认文件名为
`rccsdt.chk` 或 `roccsdt.chk`。`RunCollectiveFromCheckpoint(context, path)`
可恢复未收敛的振幅并继续求解。摘要覆盖逻辑坐标、PSA 与 Wick 配方和
物理参考态，允许换 rank 数、重新分 tile。已验证 β 多数自旋 LiH⁺ 的
1→4 rank 续算及不同自旋扇区拒绝。

内存预算容纳两套全指标工作块时优先使用驻留路径。预算不足时，收缩按需从
colex 代表值生成全指标振幅 tile，并将残差的规范代表直接写回 colex 布局。
`CCSDReport::streamed_residual` 表示启用了分块残差。独立振幅和 colex 代表值
仍驻留内存。β 多数自旋 LiH⁺ 的四 rank 测试中，两条路径的能量与
振幅完全一致，分块路径的受控峰值在最大 rank 上降低约 113 kB。该小算例的
分块路径更慢。

包含 `cc/distributed_psa_response.hpp` 可为 RHF/ROHF 准备独立 PSA 坐标
上的能量和残差导数。构造时绑定分布式 Fock/积分场与振幅布局，
`SetAmplitudes` 更新右态，`JvpInto` 接受场和振幅方向，
`VjpInto` 将能量与残差的伴随贡献加到调用方提供的场和振幅缓冲区。
场与其方向及伴随沿用 Wick 的远程访问 epoch 契约。反向传播对展开执行
带符号的全排列求和，对规范代表提取只回填规范位置。计划的数值工作块
驻留内存，执行复用准备时分配的工作区。此接口提供分布式振幅方程导数。

`PrepareDirectionalPullback()` 为 `VjpJvpInto` 分配额外面板和数值工作块。
后者累加 VJP 沿场、独立振幅及能量和残差 seed 的方向导数，残差 seed 的
空指针表示零方向。三阶开壳层合成算例在四 rank 与 VJP 中心差分的
最大绝对差为 1.77e-12。该接口可用于构造松弛 Hessian 的伴随响应右端。

在已准备的 PSA 方程上，`RelaxedHessianInto(lambda, direction, output)`
验证当前 T 和 Λ 的残差，再用一个复用的 GMRES 工作区求 T 和 Λ 的线性
响应。结果累加到调用方选择的 Fock 和反对称积分块，远程访问沿用
`VjpInto` 的契约。驻点检查或线性求解失败时保持字段输出。
这一接口的方向定义在固定 MO 场上。三阶开壳层算例在四 rank
与重新收敛 T 和 Λ 后的梯度中心差分相差至多 1.06e-12。

`RCC<3>(ref).RunWithLambda(context, solver)` 在右态收敛后求解
`Rₜᵀ Λ = −Eₜ`。矩阵自由 GMRES 使用各 rank 持有的独立 PSA 坐标，
`Lambda<rank>()` 与 `Amplitudes<rank>()` 采用相同布局和坐标顺序。
`LambdaReport()` 报告伴随状态及验证后的残差，只有 `output_valid`
为真时才能读取 Λ。这个重载使用驻留工作区。β 多数自旋 LiH⁺/STO-3G
的四 rank 三阶 Λ 分布在四个 owner 上，全部 Λ 分量与本地解析伴随的
最大绝对差为 5.36e-14。

`RunWithLambda(scratch, solver)` 和 `RunWithOrbitalGradientInto(scratch, …)`
接受 rank-local HDF5 scratch。默认先准备驻留 GMRES，内存不足时保留预算
内能容纳的 Arnoldi 列，只将其余列和用于残差复核的右端项写盘。
显式传入 `CCAmplitudeStorage::kHdf5` 时，右态迭代和所有 Arnoldi 列走写盘路径。
报告分别记录基向量、右端项的读写量及 HDF5 cache 预留。写盘伴随把三阶及以上右态
保留为反对称组合指标矩阵，每阶保留 `C(no,r) × C(nv,r)` 个规范代表，
由 Wick 执行器按需展开所读的 tile。返回的 T/Λ、积分场、
方向和拉回用的张量仍占用内存。方法执行完毕后删除临时文件。
右态快照内可复用已展开的 tile。缓存在求解工作区之后使用剩余预算，
每 rank 最多 64 KiB，且不超过该 rank 省去的右态 payload 的一半。
更新右态时清空缓存；预算装不下一个 tile 时按需展开。
LiH⁺/STO-3G 的强制写盘验证覆盖无 MPI、MPI 构建本地执行和四 rank。
对本地解析参考的 Λ 和轨道梯度最大绝对误差分别为 5.36e-14 和 2.89e-14。

`RCC<3>(ref).RunWithOrbitalGradientInto(context, gradient, solver)`
在当前共享轨道帧求解左右态，并写出松弛的总能量轨道梯度。输出是
`[D+O+V, D+O+V]`，按去除冻结核后的 D、O、V 顺序排列。
元素 `gradient[p,q]` 对应将 `C_p` 沿 `C_q` 旋转的方向。
RHF 只有 D↔V，ROHF 保留 D↔O、D↔V 和 O↔V。其余元素为零。
反传包含参考能和 Fock 对密度的依赖，返回对象保留 Λ。
β 多数自旋 LiH⁺/STO-3G 的三类旋转均有非零导数，无 MPI、本地 MPI 构建
和四 rank 与本地 AO 系数反传的最大绝对差均为 2.89e-14。

`RunWithOrbitalGradientInto(context, coordinates, gradient, solver)`
接受同一 D/O/V 顺序下按 `(p,q)` 字典序排列的跨区旋转参数。有限点
使用 `SCFOrbitalChart` 的顺序 Givens 旋转更新共享轨道。AO→MO 使用这套
系数，参考能和物理 Fock 随占据密度一起更新。输出仍是同一矩阵布局，
对应输入参数的梯度。β 多数自旋 LiH⁺ 的有限点在上述三种路径上均与
本地解析梯度相差至多 1.57e-13，重收敛总能量的方向差分误差为 9.75e-12。

`RCC<3>(ref).RunWithOrbitalHessianInto(context, coordinates, direction, output)`
在相同有限点计算松弛实能量的 Hessian–向量积。方向使用同一组
字典序 Givens 参数，输出仍是 D/O/V 的跨区上三角矩阵。计算包含 T 与 Λ 的
线性响应、Fock 密度和参考能的导数，以及 Givens 旋转的二阶链式项。
工作区驻留各 rank 内存，只有求解验证成功后才写入调用方输出。
β 多数自旋 LiH⁺ 的四 rank 结果与本地解析 HVP 最大相差 2.09e-14，
与重收敛轨道梯度的中心差分最大相差 9.90e-11。
传入 rank-local `ScratchSession` 时，Λ、T 的方向响应和 Λ 的方向响应均可使用
HDF5 GMRES。默认逐次根据可用内存决定是否写盘，也可显式选择
`CCAmplitudeStorage::kHdf5`。返回的读写字节数合计三次线性求解，HDF5 缓存
记录最大同时预留量。方向上的积分场和张量工作区仍占用各 rank 的内存。
同一 LiH⁺ 算例显式写盘时，无 MPI、MPI 构建本地执行和四 rank 的 HVP
与本地解析参考最大相差 2.09e-14，三次求解的右端项均已实际写盘。
四 rank 的写盘路径按块展开高阶右态后，单 rank 最大受控峰值减少 46,793 B，
与本地解析参考的最大差保持在 2.09e-14。

包含 `cc/distributed_orbital.hpp` 后，可调用
`OO(RCC<3>(ref)).Run(context, initial_point)` 执行驻留分布式轨道优化。
RHF 使用共享 D↔V 坐标，ROHF 使用上述三类跨区坐标。线搜索以最近接受
点的分布式 T 和 Λ 热启动，用独立 PSA 振幅的相对步长约束根跟踪。
返回结果保留最近接受点的系数、坐标、梯度和左右态。ROHF 的坐标与梯度
按同一字典序呈列向量。该入口的左右态和求解工作区驻留内存。
β 多数自旋 LiH⁺/STO-3G 在四 rank 上从有限初始点接受一步，总能量下降
2.75e-10 Eh，与本地优化接受点的总能量差为 8.88e-16 Eh。

RHF/ROHF 的 OO-CCSDT 可用 `SaveCheckpoint(session, result)` 保存接受点，
用 `LoadCheckpoint(context, path)` 读取，或用
`RunFromCheckpoint(context, path, generation)` 以保存的轨道坐标和左右态继续优化。
检查点保存轨道系数、坐标、梯度、求解报告和各阶独立 PSA 振幅 T/Λ。
读取时按当前 rank 数重新分配振幅块，检查冻结核、参考轨道帧和 Wick 生成方案的一致性。
同一 LiH⁺ 算例验证了单 rank 保存、四 rank 续算一步再保存，以及两套构建的单 rank 回读。
接受点的检查点通过完整 payload 校验，续算接受点与从原坐标启动所得能量相差低于 1e-15 Eh。

`Run(scratch, initial_point)` 和 `RunFromCheckpoint(context, path, generation, &scratch)`
接受 rank-local HDF5 工作区。预算不足时可将右态迭代或伴随的 GMRES 基向量写盘。
`WithAmplitudeStorage(CCAmplitudeStorage::kHdf5)` 显式选择写盘。写盘试探可将最近
接受点的 T/Λ 暂存到 rank-local 文件，按块读取旧 T 进行热启动和根跟踪，并把旧 Λ
直接读入新求解缓冲。默认策略先使用驻留右态，伴随空间不足时可单独切到写盘。
若整次试探仍因空间不足而失败，则重试分块写盘试探。已有接受点会先暂存，后续从
该根热启动。试探失败后重新装回接受的根。返回结果持有压缩 T/Λ，临时文件清理
后仍可保存正式检查点。
LiH⁺ 的显式写盘路径验证了单 rank 保存、四 rank 续算及单 rank 回读；四 rank
的两次热启动评估合计 9 次右态迭代，接受一步后能量与驻留续算相同至输出精度。
同一检查点的单 rank 试探被根跟踪拒绝时，重新读回已接受的根，能量和轨道坐标保持一致。

只需发布检查点时，用 `RunToCheckpoint(output, scratch, initial_point, name, generation)`。
续算时改传空的 `initial_point`，并在末尾提供旧路径和代次。读取旧检查点时，T/Λ 按当前
rank 的分块写入临时文件。若线搜索结束时接受点仍在盘上，从临时文件逐块写出并校验
正式检查点。返回值为优化报告和路径。试探的解析伴随从已收敛的右态文件逐块构建
Wick 输入，省去独立 PSA 右态的内存副本。残差伴随种子投影到规范坐标后，
由拥有输出 tile 的 rank 写入已有 Wick 面板，省去全展开的种子缓冲。写盘
Λ 求解在预算低于整向量 GMRES 门槛时逐块从 HDF5 读取种子并写回投影结果。
每个 rank 读取自己拥有的 PSA 块，规范种子的跨 rank 贡献通过 GlobalArray 累加。
Λ 算子把振幅伴随直接归并到规范分块。最终轨道梯度计算只生成需要的分子场伴随。
完整 HVP 的前向响应与线性化伴随也可在驻留工作区不足时使用分块求解。
独立分子 HVP 显式选择 HDF5 时，优先从归档的 T 分块构建 Wick 输入，跳过完整
PSA T 结果缓冲。若读取器和响应工作区无法同时容纳，回退到读回 T 结果后再执行响应。
自动模式因工作区不足重试时也可使用归档 T 路径。
HVP 导入 T 后关闭右态读取器，将释放的缓存预算用于准备 Wick 计划和响应求解器。
无热启动的独立归档 HVP 也会保留已验证的 Λ 求解文件。梯度和 HVP 按块读取收敛解，
HVP 在迭代前关闭 Λ 读取器。需要返回 Λ 的入口继续提供驻留结果。
收敛后，δT 保存在规范坐标分块中，δΛ 复用已有的规范缓冲，Wick 混合伴随逐块读取
所需的方向。分块前向与伴随算子直接读取规范分块，展开限于当前 Wick 面板。
前向残差直接写规范代表，伴随按置换符号把振幅贡献累加到规范分块。
Wick 输入、规范工作张量和分子场的伴随输出仍驻留。
验证成功后把新根的 T/Λ 写到临时文件。
写盘求解及其解析伴随在准备时枚举 PSA 耦合项，直接建立每个 rank 的局部执行表。
内存预算不再包含各 rank 重复存储的全局耦合表。
局部执行表超出预算时，归档路径按需枚举同一组耦合项，暂存空间随 tile 大小调整。
残差投影可从每个独立坐标的一个耦合代表计算轨道间隙。
写盘迭代从已有投影映射恢复空间轨道索引，在一个 tile 内计算并复用 Jacobi 分母。
四阶及以上的写盘残差可在同一 rank 内复用相同的收缩。准备阶段按操作数、
共轭规则和自由指标分组，把各项系数及输出轴排列保留到规范坐标累加阶段。
重复收缩直接写入其根节点的存储顺序。归并阶段按该顺序读取本 rank 拥有的
规范分量，发布时恢复标准 tile 布局。
工作表在 DIIS 和打开文件所需空间确定后按剩余预算分配，空间不足时沿用逐 tile 求值。
同节点多 rank 的高阶写盘求解在剩余预算内批量准备不变的远端积分面板。
压缩振幅的远端面板在同一轮内复用，新一轮开始时清空。
同节点的小规模高阶 PSA 在写盘准备时比较最高活跃阶的规范输出分块。
多 rank 下，如果宽度 3 能启用更多 rank，且最忙 rank 的有效输出块总容量至多为宽度 4
的一半，则采用宽度 3。单 rank 下，五阶及以上且有效输出块总容量至多为原来的四分之一时，
也采用宽度 3。已有检查点和轨道试探沿用固定布局。
ROHF LiH⁺ 验证了四 rank 接受新试探并从盘上发布新根，以及单 rank 拒绝试探并发布旧根。
两份文件均通过跨配置回读和数据摘要校验。四 rank 验收的单 rank 可用预算为
9,024,148 B。伴随阶段逐块导入连续的压缩右态，使用较小的只读分片缓存。

`RCC<3>(ref).Run(rank_local_scratch)` 允许预算不足时将放不下的 DIIS 历史
写到各 rank 的 HDF5 临时文件。内存充足时，DIIS 历史全部驻留，不创建
历史文件。可通过 `CCSDReport` 的 `diis_history_resident_bytes`、
`diis_history_spill_bytes` 和 `diis_history_reload_bytes` 查询驻留及读写量。
临时历史在求解结束时清理，正式 checkpoint 仍保存独立振幅。

若分块与 DIIS 写盘仍无法满足预算，`Run(rank_local_scratch)` 会尝试主振幅
写盘。`Run(rank_local_scratch, CCAmplitudeStorage::kHdf5)` 可显式选择这条路径。
求解结束后，仅将最终独立振幅读回结果，清理 scratch 后仍可使用。

要让主振幅也按块写盘，可用
`RCC<3>(ref).RunToCheckpoint(session, scratch, name, generation)`。
传入旧路径和代次时，按当前 rank 的布局读取旧振幅，并在迭代中逐块读写
独立坐标。返回值为报告和正式 checkpoint 路径。colex 中间量与预条件数据
仍使用内存。β 多数自旋 LiH⁺ 验证了 1 rank 写出未收敛振幅、4 rank 续算、
单 rank 读回的完整流程。

`UCC<4>(ref)` 和 `GCC<4>(ref)` 的分布式入口使用单独生成并预编译的
收缩配方。固定轨道计算沿用三阶的 `Run(context)`、HDF5
`RunAndSaveCheckpoint`、`RunCollectiveFromCheckpoint` 和
`RunToCheckpoint`，四阶振幅使用 `Amplitudes<4>()` 或 checkpoint
中的 `t4` 数据集。默认文件名分别为 `uccsdtq.chk` 和 `gccsdtq.chk`。
H₄/STO-3G 的 UCCSDTQ 和复数 GCCSDTQ 均从无 MPI 的未收敛 checkpoint
在四个 rank 上流式续算，两者的收敛总能与独立 FCI 相差约 4.6e-13 Eh。
GCCSDTQ 使用复数自旋旋转后的破缺对称 UHF 参考，四阶振幅只有一个 tile。

带分布式 provider 的高阶方法也可使用
`OO(CC<r>(ref)).Run(context, coordinates)`，或传入 RankLocal `ScratchSession`
和振幅写盘策略。优化器按 provider 的激发阶数调用分子能量与松弛梯度，沿用
UHF 的独立自旋 chart 和 RHF/ROHF 的 PSA 分区。现有独立 OO 归档 schema
保留 CCSD 与 CCSDT 的旧格式。四阶及以上通过相同的 `SaveCheckpoint`、
`LoadCheckpoint`、`RunFromCheckpoint` 和 `RunToCheckpoint` 接口归档，
按阶保存 `t1`…`tN` 与 `lambda1`…`lambdaN`，并校验激发阶数、收缩配方及
参考态身份。读取时按当前 communicator 重建 tile ownership。`RunToCheckpoint`
可在 RankLocal scratch 与正式检查点之间直接传送块，并返回报告与路径。

带分布式 Hessian provider 的高阶 OO 方法也接受
`RunStationary(context, coordinates)` 和 `RunStationary(scratch, coordinates)`。
驻点路径按松弛轨道梯度范数验收试探步，因此可以收敛到鞍点。计算非零方向的
解析 Hessian 作用时，沿用最近接受的 T/Λ 根并重备分子场和线性响应。零方向直接
返回零，外层 GMRES 工作区一次分配。HDF5 重载使用既有的 rank-local 内存
预算与振幅及响应写盘策略。
PSA 路径先检查接受点 Λ 在当前分子场下的真残差。达到绝对容差时直接复用 Λ，
其余情况走原有 Λ GMRES。H₄ 的驻留回归中，13 次 Λ 准备只启动了 3 次 GMRES。
分块 PSA 只发布残差的规范代表。整块无法同时包含严格递增的占据和虚轨道指标时，
分块残差、右态方向残差及其伴随可跳过该块。方向伴随的两组种子都有相同的规范支撑，
因此也使用同一规则。
ROHF 的驻留单 rank 入口在执行上下文可容纳本地预算时复用准备型本地求解，
并将接受点发布为原有的分块 T/Λ 结果。准备工作区不足时使用分布式分块求解。
LiH⁺/STO-3G 的单 rank 测试同时验证了全部分量的检查点写回和读回。
同一体系在四 rank 强制写盘下完成一个解析 Hessian 接受步。按相同接受坐标重收敛的
本地参考与四 rank 结果的 193 个分量最大绝对差为 9.28e−13；沿该步的独立梯度
差分给出 Newton 相对残差 0.002588。
同一初始点在四 rank 强制 HDF5 下完整接受三步，使用 16 次非零 Hessian 作用，
梯度范数降至 1.02e−10。同坐标复核的 193 个分量最大绝对差为 7.36e−13。
保留前一轨道步的有界 Hessian 方向作为下一步的右预条件时，同一用例以 14 次
非零作用完成三步，梯度范数为 6.88e−11。两套本地构建在同坐标复核的最大
绝对差均为 6.74e−13。四 rank 受控峰值从 9,720,849 B 增至 9,726,034 B。
破缺自旋的 H₄/STO-3G OO-UCCSDT 使用 `max_step=0.6` 时，两套本地构建和
四 rank 强制 HDF5 均接受七步，梯度范数为 `3.42e−9`。四 rank 对照本地的
α/β 轨道坐标、梯度、系数及 T/Λ 全部分量，最大绝对差为 `4.05e−12`。
该 UHF 参考在同一非零起始轨道点，预算比对应驻留峰值低 8,192 B 时，
提供 RankLocal scratch 可自动写盘求解 T/Λ。四 rank 的受控预算与峰值分别
为 11,667,112 B 和 11,467,069 B，T、Λ 及两组轨道梯度与驻留解最大差
为 `1.43e−14`。两套本地构建也通过预算拒绝/自动切换对照。
同一几何的复数自旋混合 GHF 用例，从附近加入两个复数自旋翻转方向后，
两套本地构建和四 rank 强制 HDF5 均接受一步，梯度范数为 `6.52e−9`，
四 rank 对照本地的实部、虚部最大分量差为 `1.66e−12`。

RHF H₄/STO-3G 的 OO-RCCSDT 在四个非零坐标处分别测试驻留、低预算拒绝、
以及提供 RankLocal scratch 后的自动切换。两套本地构建在约 9.78 MB 的
可用预算下均写盘求解 Λ，T、Λ 和轨道梯度与驻留解最大差为 `2.80e−17`。
实际同节点四 rank 采用统一的 9,773,704 B 预算，自动路径受控峰值为
9,711,763 B，最忙 rank 的逻辑 Λ 写入和重读分别为 2,856 B 和 57,664 B，
全部 T、Λ 和轨道梯度最大差为 `2.37e−13`。写盘临时文件随会话清理。

RHF H₄/STO-3G 的保留 singles 的 OO-RCCSDT 从四个非零 Givens 坐标出发。
无 MPI 本地、MPI 构建本地与四 rank RankLocal HDF5 均接受一步，总能量
下降 `3.44e−11 Eh`；两套本地结果逐项一致，四 rank 的轨道、梯度和 T1–T3、
Λ1–Λ3 与本地的最大差为 `4.17e−16`。四个 rank 各持有一个三阶 tile，
写盘路径记录了右态写入、重读和伴随基写入。用例覆盖有限坐标处的首个接受步。

H₄/STO-3G 的 OO-UCCSDTQ 在八个非零初始 Givens 坐标处达到驻定。两套本地
构建和实际四 rank 强制 HDF5 路径均给出约 `1.79e−11` 的梯度范数、
`5.38e−2` 的 T4 范数，能量与独立 FCI 相差 `1.84e−12 Eh`。
每条路径都返回有效四阶 Λ 和按当前坐标变换的轨道。该四电子用例覆盖
全 CI 极限的轨道不变性，另需非驻点算例验证四阶线搜索与轨道 HVP。

同一算例的 OO 检查点通过了无 MPI 单 rank 写出、实际四 rank 分块续算和
MPI 构建本地单 rank 读回。T、Λ、轨道系数、坐标和梯度在逐项比较中一致，
错误代次被拒绝。该流程发布正式检查点时只返回报告和路径。

另一个固定 MO 的复数 GCCSDTQ 算例使用四个占据、四个虚轨道和 16 个 T4 tile。
四个 rank 都持有非零 T4。无 MPI、MPI 构建本地及实际四 rank 的相关能与
独立的 70 行列式 FCI 相差 `1.49e−13 Eh`；Wick E/R 的 JVP/VJP 点积误差均低于
`8.1e−15`，热执行中的受控分配次数为零。固定振幅的一阶响应和完整松弛
Hessian 分开验证。

同一布局下，用固定的复数反对称振幅验证了只绑定 T1/T4 方向的 JVP。
分布式 Wick 跳过无活跃输入的项，单活跃位置直接调用普通收缩；VJP 的种子
按原加法顺序推进仿射偏移。cu11 单核单次配对，准备后的 JVP 从 13.75 s 降至
7.34 s，VJP 从 16.34 s 降至 13.97 s。两套构建及实际四 rank 的点积误差低于
`2.25e−14`，执行期间无新增受控分配。这些时间只覆盖固定振幅的一阶收缩。

驻留、实际含四阶及以上激发的松弛 Hessian 在预算允许时使用 Fock 能隙右
预条件，复用现有 GMRES 基列，另需一条工作向量和实数能隙表。收敛按原
方程的真残差判定。同一 16-tile 算例在实际四 rank 上完成了固定 MO 的
松弛 Hessian，独立 FCI 二阶差分误差为 `6.07e−9`。初始伴随各做 17 次
Jacobian 作用，真残差由 `1.02e−6` 降到 `9.64e−13`。驻留和写盘预算测试、
不同 MPI 布局的等资源时间分别记录。
同一 Hamiltonian 的单 tile 配对本地验证在两套 MPI 配置均通过，与四 rank
多 tile 的方向收缩相差 `1.47e−15`。

host 的 `--cc-tile-ranks` 另输出 `PrefixTileProvider<T>`，可由同一个
`CCResidualWorkspace` 消费。输入 T 各阶仍只展开一次并显式计费；输出逐独立
colex 坐标调用已准备的单元素 tile，不物化带等价分量的完整高阶残差。
每个 block 的 canonical 向量在两个预分配缓冲中复用，PSA 的 P/P† 作用于这些
向量；reverse 对每个输出点回传对应 seed，不能把 primal 压缩当作其伴随。
计划、完整输入、canonical 缓冲、worker scratch 和 metadata 均计入资源预算。
这仍是 resident 路径，不代表输入 T 已变成 outcore 或全压缩收缩。

三阶及以上的显式 T 展开在 Pauli 零占多数时先清零输出，再枚举 canonical
分量的两个独立带符号排列；较密的空间保留原有逐位置映射。选择仅依赖尺寸，
不改变数值、归一化或布局约定，不创建排列表或动态缓冲。负 stride、共轭输入
及输出预检沿用原契约；低阶展开和真实 storage adjoint 的定义不变。

tile 的 `Execute` 在 alpha/beta 后、导数 `*Into` 在 gemm 回调后，可接收可选
`span<const size_t> origin`。空 span 沿用构造位置；位置变化复用只读形状/stride
计划，不申请 metadata。范围、布局和 origin 与可写缓冲的 alias 在写出前拒绝。
并发调用仍须各用独立输出和 workspace。经典固定 origin 调用保持兼容。

当前四重激发选择该 canonical 输出策略；大维数的面板粒度、有限候选择优及
跨方程 CSE 尚待性能验收。原有 full 输出 provider 保留，普通 rank3 profile
不切换执行算法。新维护测试覆盖多 origin、负 stride/共轭输入、实/复数 E/R、
JVP、累加 VJP/方向 VJP及 origin 失败行为；实际通过状态以本轮验证报告为准。

超过 512 项的 full/tiled 方程按每 64 项生成不内联的小段，限制编译器的寄存器分配
规模。容量查询、完整预检、primal 和导数各自分段；全部预检仍先于数值写出，
项的累加顺序、精确系数和 beta 仅施加一次的规则不变。

## 高阶 PSA 的冻结数值耦合

`autoqc_wick_codegen --psa-rank 3 PSARank3 output.hpp` 生成与轨道数无关的
重复指标/自旋签名及精确有理 B/P 系数，最后才转为 FP64。构建配置生成 rank 1–4；
生成规则没有 rank=3 上限，仍受 checked rational、时间和显式 host 内存预算限制。
常规 CCSD 头不包含这些可选表，也不改变原 SD raw 坐标。

`cc/coupling.hpp` 中 `PSAExcitationLayout<Provider>(allocator,d,o,v,budget)`
准备稀疏映射；坐标按非递减空间 hole/particle 多重集排序，每组取
lexicographic 配对中首批线性独立的 `E/k!`。一般自旋轨道端使用
`WickExcitationLayout<rank>` 的独立 colex 代表值，不是 full-index payload。
其 hole 顺序为 alpha(D,O), beta(D)，particle 为 alpha(V), beta(O,V)。
D/O/V 的科学身份由上层绑定保证；这个低层数值布局不从尺寸推断空间可交换性。

`ExpandInto<T>(q,t)`、`ProjectInto<T>(r,rq)` 覆盖输出，
`ExpandVjpInto<T>(seed_t,bar_q)`、`ProjectVjpInto<T>(seed_q,bar_r)` 累加真实
Euclidean 伴随并保留 seed；实系数使复数版本适用于实内积。JVP 使用同一线性映射，
这不是把双对偶 P 冒充 B†。四个入口在写入前检查长度及不允许的别名。

布局只持有经预算计费的稀疏索引/系数，空间与实际耦合非零项成正比；不保存
全张量或全局稠密 Gram 矩阵。`Bytes()` 包括对象和自身 backing，调用方
另计共享只读常量表、输入/输出 payload、完整 T 展开及 E/R/AD workspace。低预算在 prepare 拒绝；
执行无新增分配、host CAR、排序或 metric 求解。只读布局可由独立输出并发复用。

维护测试用独立 literal creation/annihilation 和原始配对列验证 rank 1–3 的
闭/开壳 B；另验 `PB=I`、`M(Px)=B†x`、实/复数真实伴随及资源/错误行为，
包含 LiH⁺ 对应的 D/O/V=1/1/4 triples 空间。此层不实现分子高阶求解器、MPI
通信或 AD transport，也不意味着 `CC<3>(ref).Run()` 已可用。

## 数值出口与资源

- 一般自旋轨道：`CanonicalCCSDEnergyPlan`、`CanonicalCCSDSinglesPlan`、`CanonicalCCSDDoublesPlan`。
- RHF 空间：`RestrictedCCSDEnergyPlan`、`RestrictedCCSDSinglesPlan`、`RestrictedCCSDDoublesPlan`。

R/G 出口固定 22 个 NDArray 槽：0–3 是 f 的 occupation blocks，4–19 是 v（空间出口为 g）
的 blocks，20 是 t1，21 是 t2。block 的第 axis 位为 1 表示 virtual，0 为 occupied。
输出轴为 scalar、`ia`、`ijab`。实际轨道域身份由上层方法检查，长度不能代替身份。

构建期使用现有 DP 选完整二叉树，冻结一个占据/虚轨道代价轮廓；准备期仅绑定尺寸、
stride、共轭、输出布局、线程策略与容量。每个 plan 的 metadata 使用显式 allocator。
`WorkspaceElements/Bytes` 只计数值 scratch，不包含 metadata、输入/输出和第三方容量。
各项顺序复用最大 scratch；Execute 不增长 metadata，不请求受控上游分配。

`Execute` 实现 alpha/beta，beta 只施加一次；全部项先预检，之后开始写出。
可预见的形状/layout/alias/工作区错误保持输出；执行中后端故障可能使部分输出无效。
const plan 可配独立输出与 scratch 并发使用，线程能力和已有 team 语义复用 einsum。
BLAS/OMP 内部分配仍属外部内存；当前未完成 CC 的完整 OMP 扩展性或性能验收。

RHF/UHF/GHF 分子入口复用 `wick/reference.hpp` 的 retained-rank canonical/metric 验证与
occupied/virtual 选择；ROHF 按上节验证共享 C 与物理 F。扫描真实 occupations，支持非连续列；
冻结核按相应 occupied 原始顺序排除。
先形成完整 S1 AO ERI，经已有 AO2MO 得到 active MO chemists g，再一次打包 f/g 或 f/v blocks；
Fock 使用真实 `C†FC`，不丢弃小的非对角元素。Coulomb scale 来自实际 model，
冻结空间的平均场留在参考 Fock 中，参考常数只计一次。

数值 backing、DIIS 与生成 plan 的 metadata 均在准备期通过 Mole allocator/阶段预算分配，
普通调用者不用管理 allocator。热迭代不增加受控分配。
已知数值容量使用保守上界预检，准备期 metadata/GTO 继续由实际 owner 预算限制；
`controlled_peak_upper_bound_bytes` 为阶段逻辑峰值加结果振幅与其持久映射（若有），不是 backing/RSS 或完整外部容量。
GHF 准备期另用一个 full active-MO panel 累加四组变换，所有容量在准备前计入预算，
GTO 元数据与 AO2MO workspace 分阶段释放。大体系当前不隐式切换 outcore。`WithExecution` 统一积分、AO2MO、E/R 和 DIIS 线程预算；
准备须在 OMP team 外，节点内/BLAS 线程不超预算。MPI-enabled 构建可执行此本地入口，
不代表已有 MPI CCSD；现有 1/2 线程数值检查也不能代替性能扩展性测量。

## 验证与限制

此前的验收用独立 literal creation/annihilation 矩阵构造 H、T，比较显式 BCH 与有限
`exp(-T)Hexp(T)`；在随机非驻定 t 上检查完整 E/R，实数/一般复数和 RHF 空间均覆盖。
资源检查包含临时生成指标寿命、低预算、失败释放、预检保持输出和 Execute 分配计数。
先前的 CCSD 验收使用仓库 STO-3G 基组，对齐实际重跑的 PySCF2.14
水分子/冻结核与缩放 H2；另检查复数 MO 相位与非连续列、1/2 线程、未收敛返回和结果寿命。
GHF 使用 Li/STO-3G 的实际复数自旋混合 SCF，比较 PySCF 的默认 complex GCCSD
以及独立 literal Hamiltonian 的 120 维固定电子数基态；该 tiny case 的 CCSD 与 FCI
一致不代表任意 3 电子体系 CCSD 都精确。另检查非零 singles、逐振幅 gauge 协变、
双独立反对称性、冻结核、H2 的 R/G 闭壳极限、实际缩放 H 与标量参考常数。

日常 `cc_test` 保留 RCCSDT、UCCSDT 和 OO-CCSDT。MPI 配置另外用真实双 rank
运行同一个 RCCSDT 用例。前两例和独立数值参考比较，后者检查非驻点的轨道更新。

跨方程 CSE 已用于 full provider；实 RHF KeepSingles 的轨道工作区还可按预算选择
通用精确因子化图。其他参考及高阶 profile 的进一步因子化/复用仍未验收，
未合并的等价项可能重复计算。
不能把方程正确、生成成功或 BLAS 调用当成已快于 PySCF/hast-ucc；局域 E/R 的
Enzyme primitive 导数见下节；固定几何 CC 根的轨道梯度和本地完整 HVP 见文末，核梯度尚未实现。

U 的补充验证包括两组不等 spin 域的随机非驻定 complex t，与独立完整自旋展开的
canonical E/R 对比；该 general kernel 已单独对照 literal BCH/exp 矩阵。
覆盖交换符号、非零 aa/bb、alpha/beta 维数失配、低 scratch 写出前拒绝、Execute 受控分配计数。
实际 Li/STO-3G 对齐 PySCF UCCSD（Cα≠Cβ、非零 beta singles），水的非零 aa/bb 与 R 闭壳极限，
并验证 frozen/empty、寿命、低预算、1/2线程、未收敛返回和缩放 H。
这些正确性结果不代替原生 U 路径的性能验收；小形状的多 plan 元数据可能比 G 更多。

标量 GCCSD 的四通道 AO→MO 现在复用共同 dense 入口，保持原积分顺序、
自旋求和及后续反对称化，数值 workspace 从逐通道准备改为单次准备。
局域 ActiveC 的四通道导数已通过 `cc/orbital.hpp` 与生成 CCSD E/R、当前物理
Fock/Eref 和伴随解连接，支持固定几何的根轨道梯度；实验性高层 OO-CCSD 驱动见文末。

## 生成 E/R 的局域一阶导数

生成的 canonical、restricted 和 unrestricted 收缩计划提供
`JvpWorkspaceElements(inputs)` / `VjpWorkspaceElements(inputs)` 与
`JvpInto(inputs, directions, tangent, workspace)` /
`VjpInto(inputs, seed, adjoints, workspace)`。方向和梯度端口与原有 E/R 的
固定输入槽位一一对应；每个端口覆盖原始 Storage，而 tangent/seed 使用逻辑输出
顺序。连接 `autoqc::autodiff`，不在普通用户编译中加载 Enzyme 插件。

值与导数共用原有冻结的 term plans、精确系数和输入共轭；非线性节点调用已有
Enzyme Matmul 导数，线性搬运保留真实 scatter-add。全部端口、布局、别名和容量
检查先于累加。JVP 覆盖输出，VJP 累加并保留 seed，重复使用的完整同一 adjoint
缓冲可合并，部分重叠被拒绝。工作区为各 term 导数的最大容量，JVP 另加一个
逻辑输出面板；不是把所有 term 的数值中间量同时相加。详见
[autodiff.md](autodiff.md) 的保守 resident 容量和线程约定。

这部分是给定 Fock、积分和振幅端口的代数 E/R 导数，不是已收敛 CC 总能量梯度。
原生 ROCC 的 SD 坐标展开/投影伴随见下节；分子试探轨道上的 h/F/Eref
更新、隐式振幅响应与完整本地 relaxed HVP 组合见文末；局域 E/R 导数本身不能
代替这些物理依赖。当前不提供分布式或 outcore 导数；下面的性能对照仅覆盖
同定义的局域 CCSD 轨道梯度。

2026-11-17 的独立对照验证了水/STO-3G 的两个固定轨道点：公共
`OO(CCSD(ref)).WithMaxIterations(0)` 的十个完整轨道梯度分量与原生
PySCFAD RCCSD 一致，两套构建的最大能量误差 4.27e-14 Eh、梯度误差
1.37e-13、归一化范数误差 1.63e-13，受控热分配为零。
C₀、h、S、全部 AO ERI 和 pair/坐标逐项核对相同；每点重新收敛 t/Λ 并更新物理参考能，
不使用旧 MP 的能量或梯度作参考。准备后执行器另与原生 `RCCSDLite + SCFLite`
整体 JIT 的完整向量及独立步长扫描一致。
PySCFAD 0.3.4/JAX 0.9.2 使用 FP64、内置隐式求导和 1e-13 GMRES 容差；
legacy 入口通过绑定其已有工厂参数设置该容差，Lite 使用已有构造参数，未改库源码。
legacy 默认 1e-6 导致约 3e-8 梯度误差的平台，失败记录保留。
命令、全部物理输入校验、源码身份和误差见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/cc-pyscfad/comparison.json`。
这证明该两点的同定义完整梯度，不代表外层驻点、其他参考或核梯度。

同日 CPU 作业 276497 在一块插槽预留 16 个物理核，数值调用固定单核，
OMP/BLAS 均为 1。七组独立进程交替测量，表中为准备后完整能量与轨道梯度的
中位耗时；每次从零振幅/伴随开始，包含 chart、物理场、根求解和 pullback，
不包含 SCF、AO 积分来源、绑定、SDK 编译或首次 JIT。

| 轨道点 | AutoQC / ms | MPI 构建本地执行 / ms | PySCFAD legacy / ms | PySCFAD 整体 JIT Lite / ms |
|---|---:|---:|---:|---:|
| 0 | 80.66 | 81.27 | 7132.29 | 2.222 |
| 1 | 122.90 | 123.69 | 7621.41 | 2.275 |

相对 legacy 的配对加速为 88.66× / 62.10×，但整体 JIT 比 AutoQC 快约
36 / 54 倍，最快参考的性能目标尚未达到。首次 Lite JIT 另测约 15.40 秒，
不混入稳态对照，也不代表总启动耗时。MPI 构建本地执行的配对耗时比为
1.008 / 1.006，95% 区间均包含 1；这不证明分布式 CC 性能。

随后正式实 RHF/KeepSingles 的共享 E/R、VJP 在同一水分子两点重新进行七组
独立进程配对，并同时重测最快的 PySCFAD Lite；每次梯度都从零振幅求真实内层根。
Slurm CPU、Xeon Gold 6544Y、单 CPU/OMP1/BLAS1，严格 FP64：

| 轨道点 | 原 direct / ms | 共享路径 / ms | MPI 构建本地 / ms | PySCFAD Lite / ms | 配对加速 |
|---|---:|---:|---:|---:|---:|
| 0 | 52.244 | 31.092 | 31.926 | 2.215 | 1.680× |
| 1 | 56.683 | 33.545 | 34.520 | 2.261 | 1.684× |

梯度最大绝对/向量范数误差为 1.41e-13/1.47e-13，受控热分配为零。
CC 工作区从 1,372,664 增至 3,471,856 字节，绑定中位数约 2.84→5.62 ms；
这里的工作区字节不是完整进程峰值。最快外部参考仍明显领先，首次 Lite JIT
另计约 15.35 s，不能据此宣称稳态目标已达到。MPI 本地时间比为
1.0266/1.0250，95% 区间分别为 [1.0210,1.0332]/[1.0219,1.0344]；
没有将差异计作通信或宣称完整 MPI 性能门槛通过。
冻结二进制的七组 ABBA 复核随后得到 MPI 本地比值 1.0276/1.0286，
95% 区间为 [1.0180,1.0317]/[1.0183,1.0314]；相同二进制的前后重复
中位差异约 0.1%。这个约 2.8% 的差异可重复，不能当作通信成本或完全归于噪声；
原始数据另存于同目录的 `shared-main-mpi-recheck-*`。
正式有/无 MPI 构建及 37+50 项 CTest 均通过，合计墙钟约 128 s。
命令、身份、误差、MAD、配对区间、首次执行及内存分项见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/cc-pyscfad/shared-main-performance-report.md`。
全部离散度、配对区间、首次调用、内存与工作量见同目录的
`performance-report.md`、`performance-summary.json`。后续预条件与重复校验优化
另行验证，不能把尚未完成的结果计入本表。


### 分布式 ROCCSD 数值算子

`cc/distributed_rocc.hpp` 提供 `DistributedPSACCSDPlan<T, derivatives>`。
九个 PSA 紧凑块保存独立振幅和投影残差，沿用 D/O/V 次序、原始代表值
以及 R[1] 投影。计划将 owner-local 振幅展开为已有 Wick kernel 的五个
数值自旋块，再把残差投影回各 owner 的 PSA 块。输入为已变换的 56 个
Fock/ERI 字段。调用方提供字段、native 工作数组与通信面板，
物理字段使用调用方管理的只读 epoch。计划内部的 Wick 工作区由显式分配器准备。

`ValueResidualInto` 返回相关能并写出投影残差。开启导数后，
`JvpInto` 输入紧凑振幅与物理场切向，`VjpInto` 接收相关能和紧凑
残差种子，并加到紧凑振幅及所绑定的活动场伴随。展开与投影各用自己的
存储转置。两种转置复用同一常系数行规则，MPI 在有界的 tile 缓存里合并
局部贡献后才归约。本地写入由 tile owner 完成，转置所需的远程贡献通过 GA
tile 求和。

包含同一头文件后，`RCCSD(ref).Run(context)` 可直接求球谐 ROHF 的 PSA-CCSD。
从共享 D/O/V 轨道生成一次分布式 AO→MO，引入两套物理 Fock。三个 Wick
自旋 ERI 布局由同一变换发布。DIIS 在九个紧凑振幅的 owner-local 向量上运行，
内积与残差范数通过 context 归约。结果的 `Amplitudes(PSACCSDTensor)`
返回该块的分布式视图，rank 由其存储格式确定。结果与借用视图须在关闭 context
之前释放。

\`Run(scratch)\` 接受 RankLocal HDF5 会话。规划先尝试完整驻留，再用
剩余预算保留完整半变换行，将超出的后缀写盘。完成发布后删除临时文件。
最终 MO Wick 字段与 DIIS 向量仍需驻留。

\`cc/checkpoint.hpp\` 提供 \`SaveCheckpoint(session, distributed_result)\`
和 \`RunCollectiveFromCheckpoint(context, path, generation)\`。共享检查点
保存九个独立振幅块和求解状态，以逻辑 tile 校验并重建当前 rank 所有权。
恢复要求同一科学参考、占据分区、积分后端和数值轨道基，验证完整提交的
代次和振幅指纹，再从保存的振幅继续求解。DIIS 历史在恢复时重新建立。
可另传入 RankLocal scratch 会话处理恢复时的半变换。

收敛根的共享轨道导数使用 PSA 残差的实际伴随方程。`RunWithOrbitalDerivative`
接受按活动 D/O/V 排列的跨区下标 `p < q` 及旋转方向。
`RunWithOrbitalGradientInto(context, gradient)` 计算全部方向，输出为
活动轨道数的方阵，仅上三角的跨区元素有贡献。两者均支持 RankLocal scratch。

`RunWithOrbitalGradientInto(context, coordinates, gradient)` 求一个非零
轨道点的能量、紧凑振幅和梯度。坐标按活动 D/O/V 下标对 `(p,q)` 的字典序
排列，包含 D/O、D/V、O/V。两组自旋使用同一组有序 Givens 旋转，
更新两套物理 Fock 和参考能，求根后把梯度拉回该坐标系。坐标和梯度长度
均为 `D*O + (D+O)*V`。也可用 RankLocal scratch 执行该入口。
该入口报告试探点的能量；结果中的 `Reference()` 是定义坐标的原始 SCF
参考。固定参考振幅 checkpoint 拒绝试探点结果。

包含 `cc/distributed_orbital.hpp` 后，`OO(RCCSD(ref)).Run(context)`
使用同一坐标排列和现有 BFGS/Armijo 调度。后续试探点从上次接受的原始
紧凑振幅出发，并按 `max_root_step` 检查新根距离。
`Coordinates()` 和 `OrbitalGradient()` 以列向量返回。
`State().Lambda(block)` 借用与振幅布局相同的独立 PSA 伴随块。
保存 OO 接受点时，HDF5 存储紧凑 T/Λ、共享轨道 C、坐标和梯度。
`LoadCheckpoint` 按新的 rank 数重建各块所有权；`RunFromCheckpoint` 以保存的
T/Λ 热启动，并从同一个固定 chart 继续。多 rank 轨道 Hessian 仍未提供。

### 原生 ROCC 的 SD 坐标伴随

显式包含 `cc/response.hpp`。`ExpandPSACCSDVjpInto(inputs, seed, adjoints)`
接收九个 compact 输入的原始布局、五个 native seed 视图和九个完整 Storage adjoint
span；`ProjectPSACCSDVjpInto` 则接受五个 native 输入、九个 compact seed 和五个
Storage adjoint span。两者在实内积下精确转置实际实现的线性映射，不施加 Hilbert
metric、不假定 seed 反对称，也不把 pair 权重重复乘入。

VJP 累加并保留 seed；方向/伴随覆盖完整原始 Storage，包括未访问 padding。
负 stride、零 stride、输入共轭分别按实际地址 scatter-add 和共轭 pullback 处理。
两个 formal port 的完整同一 adjoint span 可以合并，部分重叠、input/seed/metadata
别名及形状失配均在写出前拒绝。无额外 workspace、数值分配、metadata 分配或 MPI。
这些线性规则不需要 Enzyme 链接；与生成 E/R 组合时仍链接 `autoqc::autodiff`。
不缓存数值或 tape，并发调用须提供独立 adjoint 输出。

JVP 直接将方向 span 用 `input.Rebind(direction, input.Origin())` 绑定相同布局后，
调用原有 `ExpandPSACCSDInto` / `ProjectPSACCSDInto`；两函数本就是常系数线性映射。
例如固定 F/g、native E/R 已绑定当前 `Expand(q)` 时，前向为
`Expand(dq) → generated E/R.JvpInto → Project(dR)`；反向为
`ProjectVjp(seed_R) → generated E/R.VjpInto → ExpandVjp(bar_t)`，能量 seed 在
对应 E 的 VJP 中仅加入一次。F/g 的导数端口单独继续向上游传递。

稳定测试覆盖所有 SD sector、任意 native seed、每个实/虚 Storage 基向量、
padding/广播/共轭/反向布局、重复累加、alias 和空域。D/O/V=1/1/2 的非驻定
real/complex 标量模型还检验完整组合的 JVP/VJP；独立 creation/annihilation 矩阵
以 `dHbar=[Hbar,dT]` 给出解析方向参考，另扫步长检查方向差分。
该节验证固定 F/g 的 native ROCC 代数链；当前字段及收敛根的轨道导数见文末。
一般秩 AD/OO、核梯度、MPI/outcore 导数及 PySCFAD 性能验收仍未完成；
CCSD 的局域实验性 OO 入口见文末。

## 当前轨道与独立 CCSD 坐标

显式包含 `cc/orbital.hpp`。`CCSDOrbitalWorkspace<Reference>` 借用
`CorrelatedOrbitalWorkspace<Reference>`，将当前物理 Fock、MO Coulomb 和 Eref
接到上述生成 E/R；不会隐式执行 SCF、半正则化或振幅求解。

- `CCSDOrbitalWorkspace(fields, frozen_core, execution)` 按参考占据选择空间；
  显式 `occupied/virtuals` 重载接受有序子空间并复制其索引。
- `AmplitudeElements()` 查询紧凑 q/R 长度；`Amplitude(q, block)` 借用只读块。
  RHF 为 dense singles 和 `(ia,jb)` 联合交换三角 doubles；GHF 为 dense
  singles 和两组严格反对称 pair。UHF 依次为 t1a/t1b/aa/ab/bb，ab 保持矩形。
  ROHF 采用上述九块 PSA 原始代表值；没有隐含权重。
- ROHF 的两个选择通道采用 majority/minority 顺序，共享 D/O/V 的顺序必须一致。
  Fock 则映射到原始物理自旋；不解除共享轨道约束。
- `ValueResidualInto(q,r)` 返回含 Eref 的总能并覆盖独立残差。
  `JvpInto(q,dq,dfields,dr)` 返回总能方向导数并覆盖 dr；空 dfields 表示
  仅对 q 求导。dfields 使用父工作区完整原始存储，包括 Eref。
- `PrepareExecution()` 在调用者的结果与 solver scratch 入预算后，尝试为实 RHF、
  KeepSingles 的 CCSD 准备跨 E/R 共享原值与 VJP。`UsesSharedContractions()`
  查询实际选择。依次尝试通用精确因子化图、原 CSE 图、原 direct 路径；
  `UsesFactoredContractions()` 区分前两者。准备前按实际维数预检原值与完整 shadow
  的已知容量下界，metadata/scratch 仍按实际计划入预算。预算不足保留可容纳的
  原路径，失败释放临时容量，可在释放预算后重试，
  成功后的重复准备不分配。OO 高层入口自动调用，低层工作区须显式调用。
  原值、shadow、scratch、metadata 和控制块均由既有 phase 计费；
  每次执行使用当前 T/F/g，不按地址缓存数值。JVP、方向 VJP 与其他参考仍使用原计划。
- `VjpInto(q,energy_seed,residual_seed,qbar,field_bar)` 在实内积下累加
  两组 adjoints，保留 seeds。Expand/Project 使用各自真实伴随；它们不能互换。
  qbar 是原始独立坐标 cotangent，不是归一化物理 Λ。

父工作区每次更新或求导后，用 `Update()` 重新绑定字段版本；失效绑定在写出前
拒绝。形状、占据域、重复列、alias 和容量在准备/调用边界检查。q、输出和导数
buffer 由调用者显式提供；构造时计费准备三组 native 输入/残差、plan metadata
及最大 primal/JVP/VJP scratch，热调用不增长这些容量。`Bytes()` 只含本对象及
其控制的分配，不重复计算父工作区、调用方 q/R 或第三方 BLAS 内部内存。
固定对象中的 plan metadata 也占容量；调用者做方法整体 admission 时应计入
`sizeof(CCSDOrbitalWorkspace<Reference>)`，不能只读取 allocator 的 live bytes。

实例为同步 resident、本地且不可重入；父对象和借用来源必须存活，独立并发调用
需要独立工作区。后端执行中失败可能留下部分输出。公开 OO 驱动见下文；当前不提供 HVP、MPI collective 或 outcore。
既有 `CCSD(ref).Run()` 行为不变。


### 当前 CC 根的伴随

`GapsInto(span<double>)` 覆盖独立 q 坐标的 Jacobi 分母，用于现有
`CCSDIterateInto`。它只决定预条件器，真实 E/R 保留所有非对角 Fock 项。
ROHF 使用物理自旋 Fock 对角的平均值，并按实际选择的 D/O/V 索引取值。
零或非有限分母在写出前拒绝，不暗加 level shift。

`AdjointInto(q, z, field_gradient, linear, krylov, scratch, primal_tolerance)`
对固定字段、已收敛的 q 解 `R_q† z = -E_q`，覆盖完整原始物理字段的
`E_fields + R_fields† z`。复数使用实内积，目标为 Re E；z 是独立残差坐标
上的 storage adjoint，不直接等同于物理归一化 Λ。q 保持只读；调用者必须提供
有限的 z 初猜，零初猜与复用上一点 z 均可。这里不会对 DIIS 历史求导。

实 RHF KeepSingles 的共享图在伴随 RHS 和 GMRES 作用中显式只请求振幅
cotangent，最后一次仍计算完整 Lagrangian 字段梯度并检查真残差与有限性。
其他参考和 standalone `VjpInto` 保留完整导数语义；零 energy seed 不代表
调用者放弃字段梯度。底层 `CCAdjointInto` 的额外三参数 amplitude callback
是显式选择，原四参数完整 pullback overload 保持兼容，scratch 查询不变。


伴随与伴随响应使用同一组轨道 gap 作右预条件；它不替换原始 Jacobian。
零或非有限的近似 gap 回退为单位预条件，其他布局/资源错误仍抛出。
在退化方向上，满足真残差并不唯一确定伴随；响应须沿用邻近点从中心 z
暖启动时的修正空间，不能独立换回另一种预条件。通用 MP 响应默认仍用单位预条件。
对角值借用已结束使用的 scratch，伴随及响应的容量查询均不增加。

返回 `SolverReport`。先检查真实 R 范数，超过 `primal_tolerance` 返回
`kInvalidAssumption`、`output_valid=false`，保留 z 和 field_gradient。
成功必须同时满足 GMRES 和重新计算的 `E_q + R_q† z` 容差；返回的
`true_residual` 是后者的原始坐标范数。字段梯度必须有限才发布。
`output_valid` 不能由单独的估计残差推断。数值求解失败时 z 可能是部分迭代值，
field_gradient 保持原值，两者都不能当作已收敛导数使用。

`AdjointWorkspaceElements()` 查询 `3*AmplitudeElements()+FieldElements()` 个 T；
另行准备 `GmresWorkspace(NDArraySpace<T>(n), linear)` 和对应 `SolverWorkspace`。
查询检查溢出，scratch、Krylov backing、输出、q、父字段及相关 metadata 必须按
接口要求互不重叠；容量/alias/版本检查先于写出。热调用不扩容或申请数值内存，
第三方 BLAS/LAPACK 内部内存仍独立计算。

该局域伴随可继续组合父工作区和真实 `SCFOrbitalChart` 的 VJP，得到同一光滑
CC 根分支的轨道梯度。测试在每个扰动点重新收敛 t/z，以前向根响应、直接算符
E/R 和能量差分交叉验证；线性响应预测和上一点伴随只作为初猜，不能代替最终
残差验证。这些冻结/子空间算例仅检验全 chart 字段导数；下述 OO 驱动另生成并
检查冻结旋转 mask。
公开 OO 驱动及本地完整 HVP 入口见下文；核梯度和相关 MPI/outcore AD 尚未完成。

## KeepSingles OO-CCSD（实验性本地入口）

```cpp
#include "cc/orbital.hpp"

const auto method = autoqc::OO(autoqc::CCSD(ref).WithFrozenCore(1));
const auto result = method.WithGradientTolerance(1e-6).Run();
if (result.Report().output_valid) {
  autoqc::msg::println("E={} converged={} gradient={}", result.TotalEnergy(),
                       result.Converged(), result.Report().gradient_norm);
}
```

该入口保留 T1/T2 和对应独立坐标伴随，优化同一收敛根上的 Re E；不等同于
OCCD 或 Brueckner。支持上述 NoSym R/ComplexRHF、U、scalar G 与原生 PSA RO。
每个 trial 使用真实 chart 更新 C、MO 积分、物理 Fock 和 Eref；内层复用
`CCSDIterateInto` 与 `AdjointInto`，不对 DIIS 或迭代历史求导。

`OOCCSDOptions` 分开设置外层 BFGS/Armijo、`primal` 与 `adjoint` 容差。
从 CC 方法继承冻结、backend、execution 和 primal 设置，默认将 primal 能量/残差
阈值收紧到至多 1e-13/1e-12；显式 `WithOptions` 可覆盖。
DIIS 达到迭代上限后，最多执行 `OOCCSDOptions::newton_iterations`（默认 8）次
Newton 修正，使用生成的残差 JVP 与既有 GMRES。每步振幅改变量的范数限制为
`max_root_step * max(1, ||t||)`；允许中间残差上升，最终仍须满足原残差和能量阈值。
设置为 0 可关闭。修正复用后续 Λ 的 Krylov 和 scratch，
`primal_newton_steps/primal_newton_matvecs` 记录实际工作，失败仍返回无效结果。BFGS 使用固定 C0 chart，
未做隐式 rebase。可用 `Run(initial_coordinates)` 提供同一 chart 的完整有序坐标，
缺省为零；span 在调用中复制，不保留借用。
两层递推的初始逆模型采用最近接受的正曲率缩放 `min(1,(s·y)/(y·y)) I`，
只接受有限正值；初次迭代与历史重置使用单位阵。不放宽 Armijo 或梯度判据。

R/RO 共享 C，U 分别优化两个 C，G 保留一般 complex spin mixing。冻结 occupied
的两个旋转端点均排除，RO 按物理 spin 与 majority/minority 映射生成 D/O/V mask。
`max_root_step` 限制相邻接受点的原始独立振幅距离：这是局部分支启发式，不能保证
全局同根或 Jacobian 可逆。数值内层失败导致回溯；其他布局/资源错误仍明确抛出。

只在接受 trial 后提交 q/z；回溯耗尽会重新计算上一接受点的 C/q/z/gradient。
若恢复也失败，`output_valid=false`；不得读取数值结果。有效但未驻定的结果保留
最后接受点，`Converged()` 为 false，报告 `kIterationLimit` 或 `kStagnation`。
成功恢复且历史非空时，清空 BFGS 历史并重试最速下降；同一点的空历史搜索失败
即停滞，不反复重试。`Report().bfgs_restarts` 记录次数；恢复失败不触发重试。
不承诺任意体系/default 50 步收敛：H3/STO-3G 的 PSA RO 试验在 50 和 200 步内均
未驻定；保留其失败证据，不能用小体系精确极限的零梯度代替普遍收敛验收。

本地 `OO(method).RunStationary(initial_point)` 以松弛轨道梯度为求根目标。
它在同一 Givens chart 内用解析 Hessian 作用和 GMRES 求 Newton 方向，按梯度
范数下降回溯，并沿用 T/Λ 收敛及右根连续性检查。它允许收敛到鞍点。
响应和数值暂存预先准备，`Report().orbital_hessian_matvecs` 记录外层线性求解
的 Hessian 调用数。`Run()` 仍按能量下降执行 L-BFGS。

`OOCCSDResult` 拥有 C、q/z、chart 坐标、gradient、pair 和 occupied/virtual 选择，
同时保留参考结果/分配资源 lease；可独立于方法、driver 和 Mole 局部变量存活。
支持移动、不支持复制或基类切片。`Coefficients/Coordinates/OrbitalGradient/Pairs`、
`Amplitude(block)/Adjoint(block)` 只借用 lvalue 结果，后两者的 shape/stride 由结果自身
保存。`Lambda()` 是原始独立残差的 storage adjoint，不隐含物理归一化。
`TotalEnergy/CorrelationEnergy` 为 Re E，`Report().imaginary_energy` 保留 Im E。

普通入口继承 Mole allocator/max_memory；准备期分配所有内层与外层缓冲，
热执行不增长 AutoQC 控制的分配。`result_bytes` 是结果的动态存储，
`resident_allocation_bytes` 包含同时存活的源 AO ERI、物理/相关/solver/chart 动态
容量；`fixed_metadata_bytes` 另行预留主要固定对象容量，不是完整调用栈或 RSS。
第三方积分 payload 和未受控 BLAS/LAPACK workspace 单独报告。
与 OOMP2 共用 `wick/oo.hpp` 的结果寿命和固定 chart BFGS 调度，未另建求解器。
本节 `Run()` 使用 resident/local 路径。标量 GHF 的 collective 入口见上文。
独立 OCCD 与完整本地 relaxed HVP 见下节；普遍收敛、MPI/HDF5 与 CC 的 PySCFAD 性能验收仍未完成。

## OCCD：独立的 doubles-only 轨道目标

```cpp
#include "cc/orbital.hpp"

const auto result = autoqc::OCCD(ref).WithGradientTolerance(1e-6).Run();
// 积分后端、冻结核和执行策略从来源方法继承，未执行来源 CCSD：
const auto configured = autoqc::OO<autoqc::CCSinglesPolicy::kOmit>(
    autoqc::CCSD(ref).WithFrozenCore(1));
```

`OOCCSDMethod/OOCCSDResult/CCSDOrbitalWorkspace<Reference, policy>` 的默认
policy 为 `kKeep`；`kOmit` 选择真实的 CCD AOT 方程，不准备或执行 R₁ plan。
方法描述符是 `OrbitalOptimizedSpec<CCDSpec>`，报告保存 `singles_policy`。
求解坐标只有独立压缩 t₂ 与 z₂：原有 block 编号保留，singles block 是空视图，
不是零值 singles 未知量。Native ABI 的完整形状 T₁ 槽仍有预分配零缓冲，成本计费。

目标为 `Re(Eref + <exp(-T2) H_N exp(T2)>)`，满足自己的投影 R₂=0；
伴随解 `R2_t2* z2 = -E_t2`，使用真实压缩映射 VJP 和实内积，随后拉回全部
h/g/F/Eref、活跃系数与实际固定 C₀ chart。不是 Brueckner singles 条件，
也不是在已求解的 CCSD 根上删去 T₁。

RHF/ComplexRHF 保留联合 pair 交换；UHF 独立 aa/ab/bb；标量 GHF 保留一般
复数自旋混合。ROHF 使用上述 PSA-T[1]R[1] flavor 的六个 doubles sector，
限制 cluster 与 projection 均不含 singles，仍是部分自旋适配。其已有完整 PSA
映射使用两块预分配的零值/丢弃 singles 缓冲，共 `2*(d*v+d*o+o*v)` 个 Scalar；
缓冲与所有 native slots、plans、solver/DIIS/BFGS/adjoint scratch 一并计费。
它不转换成 UHF，也不宣称完全自旋适配。

复用现有 OO 的资源、失败状态、根分支距离检查与结果 lease；热执行没有新增
受控分配。可在 `WithMaxIterations(0).Run(kappa)` 验证任意 chart 点的内层根和
完整轨道梯度，达到迭代上限不假报驻定。低预算与非法输入在既有边界拒绝。
目前仅 resident 本地路径；未提供相关方法 MPI/OOC 或核梯度。
低层松弛响应与完整 chart HVP 的组合验证见下文。

## 紧凑振幅的方向反向

`CCSDOrbitalWorkspace` 提供 `VjpJvpWorkspaceElements()` 和
`VjpJvpInto(q,dq,field_direction,energy_seed,energy_seed_direction,
residual_seed,residual_seed_direction,qbar,field_bar,scratch)`。
输出是原有 E/R 联合 pullback 的精确方向导数，两个 cotangent 均 add-to。
field_direction 可空表示零；其余坐标、seed 和输出长度须精确匹配。
调用方单独提供 scratch，既有一阶 resident 容量不变；压缩/PSA 的线性
映射使用真实伴随，不把 primal pack 当作反向。每次物理场 revision 改变后
仍须显式 Update，短 workspace/非法 alias 在输出前拒绝。
KeepSingles 与 OmitSingles 使用各自生成核和独立未知量，不增加 T1/z1 占位。
这个出口本身不解 δt/δz，单独调用不是松弛 HVP。

`ResponseWorkspaceElements` / `ResponseInto` 解已验证 (t,z) 根上的
`A δt=−R_f δf` 和 `A* δz=−D(L_t)[δt,δf]`，返回当前 field gradient 及其
松弛方向导数。使用原有 GMRES 和 VJP/JVP/方向 VJP；Krylov backing 单独
计费，scratch 为 `4n+2V+S_second` 个 T。根或伴随不满足给定容差时返回
`kInvalidAssumption`，不能把任意未收敛 t/z 当成隐式解。预检错误不修改
输出；数值求解失败使 δt/δz 无效，field 输出仅在两次求解和最终残差复核
成功后发布。报告的工作量、计时及迭代数累计两次 Krylov 求解，复用的 backing
只计一次；状态、容差与残差描述最后一次求解及最终复核。线性求解选项的次数
限制分别作用于每次求解，求解外的 E/R 与导数调用不归入 Krylov 计数。正向响应也必须
先通过既有 GMRES 的真残差检查。物理 C pullback 和实际 chart 二阶须继续
组合；该入口不是冻结 t/z 的二阶偏导，也不对 DIIS 历史求导。

响应数值实现与 MP 共用 `wick/oo.hpp` 的函数，不增加求解器或持久数值缓冲。
维护测试已组合上述完整链路，比较每个 HVP 分量与逐点重收敛 t/z 后的
梯度差分，并用独立 u/v 验证交叉双线性对称性。四参考的 KeepSingles / OCCD、
实/复数、冻结核、有序子空间及空域共 48 个 profile，完整向量在各 profile 差分扫描平台上的最大误差
约 `3.06e−10`，归一化范数误差约 `3.79e−10`，交叉对称误差约 `1.19e−15`。
不是只验证一个 `vᵀHv` 标量；公开 OO 一键 HVP 入口见下文。
高阶方法、MPI/OOC 响应及完整性能验收仍未完成。

## 公开 OO 轨道 Hessian action

`OOCCSDMethod::HessianInto(result,direction,output,root_tolerance=1e-10)`
与 `WithHessian(result,consume,root_tolerance)` 对 KeepSingles 与 OCCD 分别
使用各自保存的 t/z 和未知量。它们与 MP 共用同一物理场/chart/响应组合，
没有第二套求解器；示例及统一契约见
[wick.md](wick.md#公开-oo-轨道-hessian-action)。

方法必须持有结果对应的同一不可变 SCF payload、模型和冻结设置。独立重跑的
SCF 即使几何/基组相同也不能代替原 C0。外层未收敛不妨碍求 HVP，但保存的
t/z 必须通过当前根容差验证。返回 `SolverReport` 描述最后一次伴随响应与
最终检查，不是全计算的累计迭代/时间或全部资源峰值。

H₂O/STO-3G 的非驻点 RCCSD 用同一组 AO 积分和十维 Givens 坐标，
在两个非零方向比较完整松弛 HVP。与 PySCFAD 0.3.4 内置隐式求导相比，
最大分量差为 3.01e−13，最大归一化二范数差为 1.16e−9。
PySCFAD 重收敛轨道梯度的中心差分在步长 2e−4 下最大分量差为 5.10e−11。
两套构建的本地结果一致。原始记录见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/cc-pyscfad/rccsd-hvp-report.md`。

通用非 PSA 的共享 `CCResidualWorkspace` 对准备期允许的单线程图直接采样
最终规范残差，省去完整残差的等价排列复制。求和、中间量、原始系数、输入
展开及导数接口沿用原实现；其他图、PSA 和多线程预算保持原路径。该改动只
减少输出排列工作，不代表积分/T 输入已经全程压缩，也不代表 MP/CC 的
对称性求和域归约或分布式收缩已经完成。小型固定 SD/T E/R 的外部对照和
限制记录在 `tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/cc-pyscfad/`。
