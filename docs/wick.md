# Wick 构建期代数

`wick/wick.hpp` 是 host 方程生成的基础层，不是 MP/CC 数值执行器。
目前实现精确有理数/复相位、typed indices、系数 tensor 的共轭标记、
半线性置换组合、Slater determinant 正规序与 Hermitian adjoint。
`wick/graph.hpp` 提供拥有 metadata 的 `TensorEquation`；
`mp/equations.hpp` 已生成 canonical 自旋轨道 MP2 doubles 能量/残差。
RHF/复数 RHF、ROHF、UHF 和标量 GHF 的分子 MP/CC 支持范围见
[MP](mp.md) 和 [CC](cc.md)。ROHF 的 CC 使用原生 PSA flavor。

生成器检查各步骤的输入、输出和首次写入。生成程序的读集合、末次使用位置和
导数依赖在编译期确定。准备期复用这些信息和固定的指标顺序，按实际维度、
步幅及可用空间分配中间量与打包区。

## 编译期交换项识别

对生成序列中连续的四阶 `X − PX − QX + PQX`，编译器检查两次交换是否
作用在互不重叠的指标对上，并验证四项的输入、输出、共轭、系数和写入顺序。
大块连续数据在一次遍历中分别计算所有对应位置，包括重复指标。每个输出按
原顺序累加，既不假定 X 已反对称，也不添加投影归一化系数。逐步计时、
求导、跨执行复用以及使用压缩专用核时仍执行原序列。

四项允许共同系数为 ±1 或 ±1/2。若其结果单独写入中间量，随后只乘标量，
且两个交换中有一个正好作用于最后两轴，生成程序可把这两轴的反对称性
传给旋量 MRCISD 的外部积分收缩。原有四参数回调继续接收完整输入。

## RI 与 CD 的 Wick 降阶

构建期 `WickFactorizeCoulomb` 接收显式的积分张量 ID 和因子 ID。
每次出现四指标积分时，生成独立的辅助求和指标 Q，再由 Wick 选择收缩路径。
只给出 direct 时采用化学家记号
`(pq|rs) = Σ_Q B[Q,p,q] B[Q,r,s]`。同时给出 exchange 时输入为
`<pq||rs> = (pr|qs) − (ps|qr)`，生成两个带符号的项。复数因子的乘积为
双线性，原积分上的共轭传递到两个因子。辅助域与轨道域必须互异。

`autoqc_wick_codegen --factors output.hpp` 生成 `WickFactorAO2MO`、
`WickFactorERI`、`WickFactorAntisymmetric`、`WickFactorJ` 和
`WickFactorK`。输入与输出遵循 `WickEquationPlan` 的绑定和工作区约定。
单项配方在输入数不超过 3、输入总轴数不超过 8 且配方紧凑时，将
`EinsumPlan` 的元数据保存在计划对象内。此时 `MetadataBytes()` 为 0，
仍需计入对象自身和 `WorkspaceBytes()`。实际形状、步长和共轭标记在绑定时
校验，正向和反向导数沿用同一计划。大配方继续使用显式分配的元数据。
AO→MO 用 `B[Q,μ,ν], C[μ,p], D[ν,q]` 得到 `C† B_Q D`；
J、K 使用 `B[Q,p,q], B'[Q,r,s]` 和 `D[s,r]` 或 `D[q,r]`，
输出分别为 `J[p,q]`、`K[p,s]`。支持矩形轨道块和不同系数集。

独立生成任意阶规范自旋轨道方程可用
`--mp-factor-order 4 FMP fmp.hpp` 和
`--cc-factor-ranks 1,2 FCC fcc.hpp`。参数顺序为 OO、VO、OV、VV
四个 Fock 块，其次是相同顺序的四个三指标因子，最后是原顺序的振幅块。
CC 使用分块输出计划，MP 使用全输出计划。两者均支持 `--split`。
拟合分子的本地固定轨道 MP3–MP6 对非负 Coulomb 系数直接绑定四个
三指标块。Fock 取自含冻结轨道的物理 SCF 结果，二体缩放的平方根
分配到两个因子。普通 MP2 和 CCSD 先变换三指标因子，再为现有求解器
生成 MO 积分块。负二体缩放、自定义高阶 MP 和使用完整 AO 积分实现
导数的入口仍可由拟合因子还原四指标数据。

## 分子方法验收范围

下表覆盖标量 Hamiltonian 的 RHF、ROHF、UHF 和 GHF 参考。
E/R 表示能量和振幅残差。轨道导数按实际轨道旋转坐标定义。

| 能力 | 已验证 | 剩余验收 |
| --- | --- | --- |
| 本地 MP/CC | 四种参考的 MP2/CCSD 分子求解和非零五重振幅的 CC5 分子对照。H₆ 的 RHF 和 H₆⁺ 的 ROHF 对各自独立行列式投影 CC5 能量差均小于 5.64e−13 Eh。H₆⁺ 的 UCC5 和复数自旋混合 GCC5 与独立 FCI 相差约 7.7e−12 Eh。复数标量固定振幅 CC5 的完整 E/R 对独立枚举最大差约 3.9e−16 | 较大分子的资源和性能 |
| Enzyme 与轨道优化 | 四种参考的本地 MP3/4 轨道响应和 HVP；本地 OO-CCSDT 小模型 HVP；RHF 完整 RCCSD 轨道梯度和两个方向的松弛 HVP 与 PySCFAD 对齐，最大分量差分别为 1.4e−13 和 3.01e−13；RHF、ROHF、破缺自旋 UHF 与复数自旋混合 GHF 的三阶 OO-CC 均在实际四 rank 强制 HDF5 下达到驻点 | 其余高阶及分布式响应范围见 [CC](cc.md) |
| OpenMP 对照 | 四核 UCCSD，含 MO 积分准备和求解。相对 Block2 Wick/HAST-UCC，H₂O/6-31G 为 16.0×/67.2×，开壳层 OH/aug-cc-pVDZ 最新对照为 6.37×/19.69×。固定振幅 E/R 对照覆盖四核 RCCSD 对 Block2 的 1.10–3.90×、两组实自旋守恒 GCCSDT 对 Block2 的 2.19–2.76×，以及两组 UCCSDT 对 HAST-UCC 的 2.33–7.46× | 固定振幅计时范围是准备后的 E/R。原生 PSA 与真复数 GHF 的同定义外部性能对照尚缺 |
| MPI | 四种参考的分布式 MP4 分子 HVP 与本地解析值、重收敛差分对照。LiH 双节点 GCCSDT 轨道 HVP 与本地解析值最大差为 4.6e−14。复数 GCCSDTQ 的四 rank、16-tile 固定 MO Hessian 与 FCI 二阶差分相差 6.07e−9。四种 CCSD 方法已有同节点等核对照，OH/aug-cc-pVDZ 的 UCCSD 在同一分配下无 MPI 四线程、单节点 4×1、单节点 2×2 分别用时 0.329、0.295、0.334 s | 小 RCCSD 的 2×2、4×1 分别比四线程本地多约 0.36、0.68 ms，其中包含首 rank 线程更少的差额。跨节点计时见原始记录 |
| HDF5 | 四种标量参考的三阶 OO-CC 均已验证跨 rank 数续算。OO-UCCSDTQ 的 manifest 与发布故障均保留旧代并可重试。Wick JVP 跨 owner 读取和 VJP 按 owner 写盘均与独立求和一致。RHF、ROHF、UHF 的三阶 OO-CC 自动写盘覆盖两套本地和实际四 rank。UCCSDT 与 GCCSDT 均在实际多 rank 实测前向工作区小于单条向量。RHF 和 ROHF 的分子 HVP 在两套本地及实际四 rank 由预算自动切换 PSA 分块 GMRES。ROCCSDT 分块 HVP 的振幅输入和输出直接使用规范块，在两套本地和实际双 rank 与驻留结果的最大差为 4.496e−16 | PSA 的单条向量超过工作区已用四 rank 实数、复数合成算例对照。无热启动的独立 PSA HVP 从 RankLocal HDF5 分块导入 T 和已验证的 Λ 解行。Wick 输入、规范工作块和分子场伴随仍驻留 |
| 已安装 SDK | 两套构建从单文件生成、链接并完成四种参考的本地 CC5 分子求解，另验证独立非零五重坐标的 CC5 JVP/VJP；多翻译单元 PCH/ThinLTO 的 MP7 按需生成及 JVP 执行；RHF/ROHF RCCSDT 和复数 GCCSDTQ 在两套本地及实际双 rank 通过；复数 RHF 分派为 R 的构建期检查通过 | 其他高阶分子导数组合的端到端安装验证 |

原始性能和验证记录在 `tmp/perf/wick-enzyme-20261113/`，分别见
`wick-comparison/`、`series-distributed/molecular-hessian/report.md`、
`cc-hierarchy-distributed/psa-oo-bounded-publication/report.md`、
`cc-hierarchy-distributed/rhf-oo-restart/report.md`、
`sdk-cc5/report.md`、`sdk-cc5/rocc5-mpi-investigation.md`、`sdk-multitu-pch/report.md`、
`streamed-gmres/report.md` 和
`cc-rank5-20261116/cc-pyscfad/rccsd-hvp-report.md`。固定振幅性能对照见
`cc-rank5-20261116/cc-pyscfad/wick-acceptance-20261118.md`。复用这些证据，后续验证
仅运行受影响的配对用例和覆盖剩余验收项的代表算例。

| 标量参考 | 已验证的本地点值与 E/R | 已验证的导数与轨道优化 | 代表性的 MPI / RankLocal HDF5 证据 | 安装与性能证据 |
| --- | --- | --- | --- | --- |
| RHF，`double` | RMP2–6、RCCSD–Q 小模型；H₆ RCC5 逐振幅独立对照 | MP2 及 RCCSD 与 PySCFAD 围绕同一轨道坐标比较；OO-MP3/4、OO-RCCSDT 松弛 HVP | 分子 MP4 HVP；RCCSDT 固定轨道四 rank；OO-RCCSDT 四 rank 驻点与紧预算自动写盘 | 安装版单文件本地 RCC5、RHF Hylleraas HVP 及双 rank RCCSDT；水分子 RCCSD 在三种基组上对四核 Block2 的固定振幅 E/R 对照 |
| ROHF，`double` | 原生 ROMP 分区与 PSA-T[1]R[1] CC；MP2–6、CCSD–Q 小模型；H₆⁺ ROCC5 逐振幅独立对照 | OO 保留 D/O/V 与共享 C；OO-MP3/4、OO-ROCCSDT 松弛 HVP | 分子 MP4 HVP；OO-ROCCSDT 四 rank 驻点与紧预算自动写盘；OO-MP3 与 ROCCSDT 检查点更换 rank 数续算；双 rank ROCC5 从零振幅完成 HDF5 收敛，209 个振幅读回与本地最大差 7.98e−16 | 安装版单文件本地 ROCC5、ROHF AD 消费者及双 rank ROCCSDT；同定义 PSA 方法外部性能尚未对照 |
| UHF，`double` | UMP2–6、UCCSD–Q 小模型；UCC5 非零 T5 与独立 FCI 对照 | 独立 Cα/Cβ 的 OO-MP3/4、OO-UCCSDT 松弛 HVP | 分子 MP4 HVP；四 rank UCCSDT 写盘驻点与紧预算自动写盘；OO-UCCSDTQ 跨 rank 续算 | 安装版单文件 UCC5；四核 UCCSD 的 Block2 Wick/HAST-UCC 对照 |
| 标量 GHF，`complex<double>` | 真实复数自旋混合 GMP2–6、GCCSD–Q 小模型；GCC5 分子能量和 T5 范数与独立参考对照 | OO-MP3/4 及非驻点 GCCSDT 完整松弛 HVP 与重收敛差分对照 | 分子 MP4 HVP 及归档往返；双节点 GCCSDT 松弛 HVP；四 rank GCCSDTQ 固定轨道二阶响应及 T4 写盘续算 | 安装版单文件本地 GCC5、实际双 rank GCCSDTQ 与 GCC5；真复数 Wick 性能尚未外部对照 |

真复数 H₆⁺/STO-3G 的 GCC5 分布式驻留求解使用规范振幅、残差及 DIIS
历史，按 `r!` 缩放第 `r` 阶求解向量以保持全域范数。保留一份展开的
右态供 Wick 输入及既有结果视图使用。此前全域迭代在每 rank 4,000 MB
下同步拒绝执行。当前在同一预算下完成实际双 rank 的两步对照，受控峰值
954,790,640 B，2,303 个检查值与本地解的最大差为 9.474e−14。
见 `sdk-cc5/packed-root-report.md`。
高阶分布式 Wick 残差若能跨归约轮次独占已有的 einsum 根结果缓冲，则在该
布局累加后一次写入目标布局。八阶复数定向收缩在同节点双 rank 的中位耗时
从 6.582 ms 降到 4.549 ms，逐元素绝对误差至多 3.973e−15，计划内存为
14,952 B。见 `wick-root-sum/report.md`。选区稀疏时，高阶复数 Wick 还可复用
同一归约轮的输入面板，直接求选中的坐标。含排列、共轭及尾块的八阶定向收缩，
双 rank 中位耗时从 9.804 ms 降到 4.460 ms，逐元素绝对误差至多 9.931e−16。
同一 H₆⁺/STO-3G 输入的安装版实际双 rank 冷启动在 27 步收敛，能量对独立
FCI 的差为 1.068e−11 Eh，规范五重范数对独立 CAR 的差为 4.769e−15，
受控峰值为 1,017,473,512 B。固定两步、同节点同两核的无 MPI、MPI 构建
本地、实际 MPI 单 rank 和双 rank 分别用时 76.65、75.27、76.32 和 78.95 秒。
四种布局能量一致。在另一台 CPU 节点的同一对物理核上，完整收敛的无 MPI
1×2 与实际 2×1 分别为 712.79 和 766.73 秒，两边均为 27 步且能量一致。
该完整对照为单次样本。见 `wick-point-residual/report.md` 与
`sdk-cc5/complex-cc5-equal-core-report.md`。

复数非共线 GCC5 的 `RunToCheckpoint` 将右态和 DIIS 历史以规范分块写入
RankLocal HDF5，支持从零振幅启动或经科学身份与校验和验证的检查点续算。Wick 按需展开输入分块，正式检查点保留原有
逻辑布局。H₆⁺/STO-3G 在每 rank 810 MB 上限下完成两次更新，写出
840,350,000 B 的完整 T5 数据集。两套本地及实际双 rank 的受控峰值均低于
529 MB，读回的规范 T5 范数与驻留参考相差 3.0e−20，交换符号和 Pauli 零元
逐点一致。同一预算下从单 rank 检查点续算至双 rank，全部 21 个规范 T5
分量与驻留连续迭代的最大差为 1.05e−18。检查点使用固定物理分块校验，
计算分块可以随 MPI 布局选择。旧的平衡分块检查点也可在流式入口读入。
规范种子的转置传播按置换分组并复用面板，稀疏切片使用既有 einsum VJP。
对于覆盖全部激发的小空间，归档伴随从当前右态构造初始 Λ。设
`ψ = exp(T)|0⟩`，用 `exp(T)†ψ / ⟨ψ|ψ⟩` 的激发分量初始化左态。
该准备在预算内读取规范右态，只保留线性大小的数值缓冲和索引。
最终仍由 GMRES 的真实残差判定是否接受，预算或激发空间超出适用范围时沿用原求解。
同一 H₆⁺/STO-3G 在 810 MB 上限下，两套本地和实际双 rank 均完成 Λ、
35 个复数轨道梯度分量及新检查点发布。每 rank 受控峰值低于 561 MB，
Λ 真残差低于 7.0e−14，五重 Λ 范数与独立行列式结果的绝对差为
7.82e−13，跨布局梯度最大差为 8.33e−18。
同一对物理核上，无 MPI 1×2 与实际 MPI 2×1 分别用时 478.00 和
451.18 秒，两者能量和五重 Λ 范数一致。该等核对照为单次样本。
见 `sdk-cc5/complex-cc5-archive-report.md`、`sdk-cc5/complex-cc5-restart-report.md`
及 `sdk-cc5/complex-cc5-packed-left-report.md`。

构建期 MP/CC 规则分别接受阶数与激发秩。已安装基础配方为 MP2–6、CCSD–Q，
另有单文件按需生成的 MP7 和 CC5。复数 RHF 沿用 R 家族的复数核，已有真实轨道
相位与导数检查。分子用例、几何、误差与科学约定见 [MP](mp.md) 和 [CC](cc.md)。

驻留分子 RCCSD、UCCSD 和复数 GCCSD 的多 rank 路径可共享 Wick 因式分解执行器。
GCCSD 使用 canonical 自旋轨道方程，保留复数共轭与 Pauli 零项约定。拉伸 H₄
的同节点 2×2 和 4×1 分别从 2,530、1,770 ms 降到 65、44 ms，四线程本地
约 231 ms。逐轨道复相位验证得到非零虚部 T2，并核对全部振幅。
RCCSD 保留原来的全域 singles/doubles 排列。H₂O/6-31G 同节点 2×2 和 4×1
采用因式分解及合并 tile 后中位数约为 23、17 ms。对同节点、固定轨道、
至多 16 AO 的实数驻留问题，rank 0 复用本地求解器，各 rank 接收有界振幅后
保留各自的输出 tile。这个选择将两种布局降至约 9.14、9.46 ms，同次本地
四线程约 8.78 ms。驻留受预算限制时继续使用分布式配方。
ROCCSD 与复数 GCCSD 的同节点对照见 `wick-comparison/ccsd-mpi-families/report.md`。
输入和残差保持原 GA owner，中间量选择兼顾节点间面板传输与计算负载的
owner。准备期确定依赖阶段和各 rank 的收缩，把同一 owner 的读取段合并
成有界模式。执行直接从已完成的源 tile 读取，复用已分配的接收区。
只依赖固定场的完整中间量在首轮计算并传输一次，持续复用到固定输入重新加载。
中间量归属优先降低每轮重复的传输，分别限制首轮和稳态的估算计算量，
并把固定场的一次性传输纳入比较。同节点的跨 rank 读取按统一代价计入，
跨节点读取采用更高代价。
节点内用现有 OpenMP 调度执行同一指令的独立输出 tile。每个 tile 的
累加顺序固定，worker 使用单线程 BLAS 和独占暂存。准备期预算不足时
按原 tile 顺序串行执行选中的收缩组。
同一指令中具有相同步长和形状的 tile 任务共享只读收缩计划。每个任务
仍按自己的地址绑定输入、输出和暂存。准备期按单线程 worker 或原有
执行策略分别存放计划，迭代期间直接使用已得到的计划。
分块宽度随轨道域增大，候选每轴最多 16 个轨道，
并预检振幅 tile 数和显式预算。剩余预算容纳不了这份计划时，继续采用原分布式收缩。
AO→MO 回调覆盖完整 ket tile 时，在同一目标 tile 内合并连续的 q 平面。
实数驻留 UCCSD 在 q、r、s 三轴均完整时还能合并相邻 p 平面。
扩大的暂存受已有传输大小限制，并在半变换及 AB 重放工作区之外按需申请。
实数驻留 UCCSD 还可按 ket 壳对暂存 rank 本地已经求出的原始 AO 积分，
供 α、β 半变换共用。每 rank 最多额外缓存 2 MiB，并先预留变换工作区。
缓存绑定当前 GTO 计划和分子状态，容量用完的壳对照常计算。
原半变换 p 行块大于每 rank 平均工作量时，UCCSD 按活跃轨道数和 rank 数
缩小行块。OH/aug-cc-pVDZ 四 rank 的 p 行由 `14/14/4/0` 改为
`8/8/8/8`，复用的 α 半变换及其 AB 发布采用同一行块。

分块方向导数使用 `ForEachResidualJvpTile`。布局型方向由
`WickTileSource` 提供紧凑 tile，来源按绑定编号和 GA 身份预检。
输出布局仅提供形状与 owner，可与同形方向共享描述符。读回调和消费
回调均在 MPI 初始化线程执行，且只能做局部工作。HDF5 传输在回调中
完成，Enzyme 接收的是已经读入内存的面板。

`WickTileSink` 将反向增量累加到 owner 的 tile 段，可和驻留目标混用。分布式
写盘先用 `PrepareCotangentExchange` 预留有界交换缓冲。写入回调只做本地工作，
调用者保证布局与文件实际数据相符，输入与输出在文件中无重叠。写入失败时，
交换完成后由所有 rank 抛出错误，本轮目标内容应丢弃。

分块 `ResidualVjpJvpFromTiles` 同时接收种子及其方向的读取回调。输入方向可按
`WickTileSource` 读取，混合伴随可通过 `WickTileSink` 累加，沿用同一套交换和预检。

`DiskBlockGmresInto` 将右端、解、残差和 Arnoldi 基存放在每个 rank 的
HDF5 scratch 中。求解时只驻留向量块和小规模投影数据，预算另计 HDF5
缓存预留量。调用方用块读写实现算子，并在真残差通过后消费解。当前联调
覆盖同 owner 的 Wick JVP 和 MPI 空 owner。跨 owner 读写另用一个矩阵收缩验证。

分子层次 CC 梯度在无需返回驻留 Λ，且显式选择 HDF5 或完整工作向量超出
可用预算时使用分块 GMRES。紧凑伴随路径的工作区申请失败后，可在原有写盘
右态上改用分块路径。回退须在发布物理场伴随之前完成。Wick VJP
先累加原始伴随 tile，再按两组独立反对称投影及其归一化将贡献送交目标 owner。
求解全程不保留完整的驻留 Krylov 向量；真残差通过后，才用写盘 Λ 回拉物理场。

分子层次 CC HVP 在显式 HDF5 或已归档根上的紧凑响应工作区不足时，使用分块 GMRES
求前向振幅和左响应。自动回退在写入物理场伴随之前发生，复用已验证的根和 Λ。
每次前向算子作用
先关闭上一轮快照的读者，再按 rank 写入方向 tile。写端全部关闭后，由 Wick JVP
读取 owner 分片。前向求解器预留工作区后，剩余预算可用于最多 1 MiB 的分片 tile
缓存。每次发布方向使旧缓存失效，前向求解结束后释放缓存。收敛的前向方向保留
在同一快照，供后续混合伴随读取。左响应的右端和算子作用复用梯度的分块反对称
投影，并借用已空闲的 HVP 面板读入原始 tile。预算紧时，置换结果按 GMRES
已有缓冲的块长打包，按原 tile 内偏移累加，省去一整块投影缓冲。高激发块各只有一个全局 tile
时，投影可在其 owner 上完成。跨 owner 投影与各 Wick 方程依次共用同一套
MPI 交换缓冲，方程返回前完成当前交换。真残差通过后按块读取解并回拉物理场。

## 数学与资源约定

`WickRational` 约分后保存有符号 64 位分子与正 64 位分母，运算前交叉约分，
每个整数中间量检查溢出。超限抛出 `ArrayError(kOverflow)`，不会切换为浮点，
也不按阈值删除小项。这是当前明确的容量限制，尚非多精度任意阶实现。
`WickExactScalar` 分开保存实部和虚部；只在数值 emitter 边界转换标量。

指标由 label、space identity、occupied/virtual 和 spin 共同标识。
space identity 必须反映基、轨道选择和顺序；长度相同不能授权交换。
`kGeneral` spin 表示一般自旋轨道，不是 alpha/beta wildcard。
ROHF 的一个开壳空间轨道应分别描述为 occupied alpha 与 virtual beta。

`WickNormalOrder` 应用 CAR，occupied creation 是 hole annihilation，
virtual annihilation 是 particle annihilation。结果的 quasiparticle creators
置于左侧，同组按 typed index 确定顺序；保留符号 Kronecker deltas。
它不做求和指标消元、dummy 重命名、spin summation 或任意群规范化。
`WickTerm::Adjoint` 共轭系数和 tensor uses，并反转/取共轭算符串。
`WickVacuumExpectation` 只生成完全收缩的 perfect matchings，直接得到
`<Phi|word|Phi>` 的符号 delta 展开，不生成随后会被丢弃的 open-operator 项；
其结果同样经过独立 determinant 期望值检查。

`WickSymmetryAction` 作用为 `(I,z) -> (I[order], phase*conj^c(z))`，
`lhs.Compose(rhs, resource)` 先作用 rhs。相位必须为精确单位模；
组合包含对 rhs 相位的必要共轭，不枚举阶乘大小的群。
它仅描述变换，不自动授予某个 tensor 该对称性，也不将反线性固定点判为零。

所有动态容器使用显式 PMR resource，可接现有 `PmrResource` / `BudgetAllocator`。
term 不可隐式复制，`Clone(resource)` 将四个直接容器复制到指定资源；
`WickTensorUse::indices` 仍借用调用方 build arena，须存活到所有 uses 完成。
resource 必须覆盖 term/expression 的寿命；失败不修改输入，不回退默认分配器。
这是构建期分配契约，不意味着已有无分配的 CC/AD 热执行路径。

## 方程与首个 AOT 出口

`WickTerm::summed_indices` 显式声明求和域。`TensorEquation::FromExpression`
要求算符已消去，验证 free/summed scopes，以 delta 连通分量消元。
free-free delta 保留为输出约束；纯求和连通分量保留为维度因子，
因此 `sum_ij delta_ij = n`，两个独立 trace 则为 `n*n`。
方程拥有输出和所有输入的指标数组，不依赖源展开 arena 的寿命。

构建期合并用显式 PMR 索引定位候选，仍逐字段精确比较；哈希不是科学身份，
碰撞不授权合并。项保留首次出现的顺序，中途抵消为零后仍可被后续精确项恢复，
最后才移除零项。索引在本次构建结束时释放，不进入数值执行路径。

`WickTensorUse::antisymmetric_split` 是方法规则提供的受信任声明：
非零时两侧各为独立反对称组，指标域必须分别相同。
规范化排序并累计 parity，重复符号指标判零，不枚举阶乘大小的群。
它适用于一般自旋轨道振幅/反对称化积分，不能授予 spatial RCC t2
或实 Coulomb s8。dummy 按固定 operand 次序的首次出现重命名并精确合并；
相同 tensor ID 的多个等价 operand 次序尚未做完备图同构规范化，可能漏合并，
但不会据此丢项或近似系数。

`TensorEquation::Coalesce(resource)` 显式执行一次精确整项合并，重新规范化
operand/dummy 次序与已声明的反对称组。结果独立拥有目标 resource 上的 metadata，
源方程不变；共轭、闭合 delta 的维数因子和输出约束保留，合法小系数不按阈值删去。
一次排序可能暴露下一次才可合并的等价项；它不是完备图同构或跨方程中间量 CSE。
显式 `--cc-ranks` 出口最多执行八次，达到固定表示即停止；预算耗尽只会漏合并，
不会截断物理方程。默认 MP2/CCSD/orbital 生成出口保持原有表示。

纯激发 CC 的生成器还在配对时合并同一 T 反对称组的等价未配对腿，用精确重数
补回贡献，避免先枚举阶乘个相同项再规范化。此归并不合并不同 vertex 或自由指标域，
也不授权一般 open-shell spin-free 算符使用相同规则。已有 MP2/CCSD/orbital、CCSDT
与 T₅-only 的生成源码保持不变；改变的是 host 生成成本，不是数值执行的工作量。

`MakeCanonicalMP2Equations` 从 `V_N T2` 和投影的 `F_N T2+V_N` 做 Wick 展开，
按全指标 `T2=1/4 sum_ijab t_ijab a†a a†b aj ai` 归一化。
得到 `E_corr=1/4 sum v_ijab t_ijab`、
`R_ijab=conj(v_ijab)+(eps_a+eps_b-eps_i-eps_j)t_ijab`。
该规则仅为 canonical doubles；ROHF 的物理 spin-Fock 分区由方法层准备。
`MakeSemiCanonicalMP2SinglesEquations` 另生成每个自旋的
`E=sum F_ia*t_ia`、`R=conj(F_ia)+(eps_a-eps_i)t_ia`，
经 `SemiCanonicalMP2SinglesEnergyInto/ResidualInto` 执行。singles 不被
canonical HF 的 Brillouin 条件删去，ROHF 的半正则化与冻结约定见 MP 文档。

`MakeRestrictedMP2Equations` 通过显式自旋求和得到 spatial MP2：
`E_corr=sum (2*g_iajb-g_ibja)*t_ijab`，
`R_ijab=conj(g_iajb)+Delta_ijab*t_ijab`。
这里 t 的两个 pair 只具有联合交换关系，不是两个独立反对称组。

`tools/wick_codegen.cpp` 在 native 构建期生成固定槽位 C++，编译成
`CanonicalMP2EnergyInto` / `CanonicalMP2ResidualInto` 和对应的
`RestrictedMP2EnergyInto` / `RestrictedMP2ResidualInto`；UHF ab 的独立自旋域
由 `MakeOppositeSpinMP2Equations` 生成 `OppositeSpinMP2EnergyInto/ResidualInto`，
保留不同的 alpha/beta 维数且无交换或额外重数。运行入口只接收
固定数量的 NDArray views，不调用 host Wick、字符串查找或动态 path search；
输出覆盖，支持一般 affine strides/共轭输入，所有 shape/alias 检查先于写出。
数据类型使用现有 `LapackScalar`：double / complex<double>。

显式 provider 出口以独占 pending 文件生成完整内容，成功关闭后逐块比较已有文件；
字节相同时保留目标及其修改时间，变化时原子替换。生成失败保留原目标，也不会删除
其他发布者的 pending 文件。此行为避免相同生成结果反复触发模板消费者重编译，
不改变方程或代替安装后的 method discovery/cache 身份校验。

主机生成的显式 `BudgetAllocator` 复用 `AUTOQC_MEMORY` 容量策略，默认 256 MiB，
支持既有 B/KiB/MiB/GiB 单位。预算不足或配置非法会失败并保留已有 provider，
不自动扩大预算、降低阶数或改用运行期生成；host 峰值与数值执行 workspace 分开报告。

这个早期 pointwise/dot 出口串行执行。R/U/G 分子 MP 的 MPI collective
执行入口和验证范围见 [MP](mp.md)。

`EmitPointwiseEquation` 只支持 pointwise 方程和 scalar full-domain dot，
不支持的矩阵收缩在生成前拒绝，后续应经现有 einsum/BLAS lowering。
不在此另建通用数值执行器。MP2 生成文件位于两套 build 的
`generated/mp/kernels.hpp`，由 SDK 构建依赖生成并安装；规则/工具进入内容指纹。
主机工具 `autoqc_wick_codegen` 随 SDK 安装，并导出 CMake executable target
`autoqc::wick_codegen`，供构建期生成使用。Clang SDK 的单文件 CLI 现在从
`WickBuildRequest` 的结构化 AST 提取缺失的方法请求；CC rank 复用已安装的 CC(4)
或调用既有生成器产生紧凑 split tile provider 与 PSA 表，再用普通 C++ archive 编译和链接。
用户包含 `cc/hierarchy_orbital.hpp` 并调用 `CC<r>(ref)`；不扫描源码猜 rank，
不运行用户 main，不提供运行期符号 fallback。
生成头文件按 SDK/编译命令、生成器与模块内容身份校验；产物改变会重新生成。
Clang 发现与单次生成分别限时 120 秒，AST/命令数据库输入分别限 64/16 MiB；
这些是输入容量限制，不是编译器或 CMake 进程 RSS 上限。失败不发布 ready 状态，
CLI 不执行旧二进制。普通 CMake 消费者可调用 `autoqc_prepare_wick_target(target)`。
多翻译单元共享同一份 profile 归档。对使用 `target_precompile_headers` 的 Clang/Ninja
目标，发现阶段直接读取 CMake 的文本包装头，随后正常构建并复用含已选 profile 的 PCH。
已编译的 SDK PCH 仍可用于发现。用户 PCH 与 CMake 的模块依赖响应文件不传入
生成的 provider 对象编译。
缺失的 MP/CC profile 通过 `method.hpp` 的 `WickBuildRequest` 基类进入同一轮
结构化 AST，已安装的 profile 不产生请求；请求按家族与阶数去重，而非解析类型名。
缺失 MP 阶数使用同一 host 规则生成分离的配方头文件/数据 `.cpp`；普通 CMake archive
将每阶数据和导数编译为独立对象，再由生成的 profile 注册并链接，不要求用户管理 codegen。
默认预编译 MP2–6 不变；更高阶仍受生成器时间/内存及数值方法预算限制，不宣称任意阶均已实测。
启用 AD 的 SDK 为新 MP 阶数编译实数和复数的 JVP/VJP/方向 VJP，须有匹配的 Clang/Enzyme
及原 SDK 插件 hash。独立导数对象使用严格浮点、普通 native 编译，用户/data 可使用 ThinLTO；
调用方 PCH 保留，provider 编译不导入该 PCH。无 AD 的 SDK 只生成 primal profile。
已编译的应用和缓存对象不加载 Enzyme；缓存缺失需要重新编译时才检查插件。
archive 内容、源配方、SDK、编译器、编译命令和生成器身份参与校验；普通命中不重编译。
当前对象缓存限于同一 target/build，尚未跨不同用户输入路径共享。
MP 与 CC 请求共用归档流程；仅常量数据的 CC 对象不要求 Enzyme 插件，混合归档中的
MP 导数对象仍执行插件身份检查。新增请求集合会产生新的归档构建，不保证跨集合逐阶复用。
manifest 在依赖分析前检查生成产物，缺失/损坏会重新准备；失败不执行旧二进制。
安装版单文件 CC5 已在两套 MPI 配置验证归档损坏、生成失败和恢复。失败时旧
可执行文件仍在磁盘，`autoqc run` 返回错误且没有进入用户 `main`。恢复后重建
归档，下一次热命中保持生成产物及程序的修改时间。
两套冷安装还从单文件按需生成实数 CC5。生成的 CC 配方复用安装的导数数值层；
251 个坐标的解析对照覆盖非零五重残差、振幅和场的方向，以及 VJP 对偶关系。
VJP 最大误差为 4.44e−16，热执行的显式受控分配为零。两套程序的动态链接
列表均无 Enzyme，未发现未替换的 `__enzyme_*` 符号。
跨平台请求发现、完整任意高阶方法及其性能验收仍未完成。
有限域模式 `WickPointwiseMode::kFiniteRealified` 从同一方程生成实虚分量数值入口，
只在 `AUTOQC_FINITE_KERNELS_COMPILE` 的隔离编译或验证中展开。
`autoqc::mp_autodiff` 用它生成八个 MP2 E/R kernel 的实际 JVP/VJP；普通 primal
出口保留原行为。矩阵收缩仍拒绝走此 scalar emitter，须接既有 GEMM/einsum。
这不等于完整 MP/CC 的分子梯度或 OO。

`EmitContractionEquation` 为每项 1–12 个 operand 的方程生成 prepared class，
复用现有 `EinsumPlan`；`EmitBinaryContractionEquation` 保留二元限定入口。
指标用整数 labels，不引入固定字符池。host 复用既有 DP，搜索一般二叉树，
目前冻结一个 occupied=16、virtual=64 的代价轮廓，不宣称对任意尺寸最优。
准备期绑定实际尺寸、strides、共轭与输出布局；每项只导入一个固定路径，
没有运行期 path search。裸 NDArray 槽位只验证布局与尺寸；实际轨道域身份
和数学对称性由调用该出口的方法准备期保证，不能从长度相同推断。
多个项顺序复用最大 scratch，`beta` 只施加一次。
各项通过 `EinsumPlan::ValidateExecution` 全部预检后才开始写出；可预见的
布局、alias、预算错误保持输出，后端运行中失败则可能使输出无效。
不支持超过当前 executor 容量的 operand 数、输出 delta 约束和闭合维度因子，明确拒绝。
`TensorEquation::Generate` 可同步接收临时 term，在其指标 arena 释放前归一化并拥有
metadata；不保存 producer 或借用生成过程的局部数组。

`WickContractionOutput::kCompact` 直接从方程生成整数槽位、labels、合并顺序和
系数表，共用 `WickEquationPlan<T,Data>`，避免为每个项重复生成整套成员函数。
准备期仍逐项绑定既有 einsum，不在执行期解析方程或搜索路径；计划数组和动态
metadata 使用显式 allocator，不随项数增长栈对象。arena 按计划数设置块容量，避免
高项数方程销毁时反复遍历过长的块链；容量仍由调用方预算限制。
`StaticBytes()` 单列共享配方容量，
`MetadataBytes()` 包含动态计划的 arena backing；方法预算还须加上对象、输入/输出和
调用方查询的 primal/AD scratch，不能只统计 workspace。
JVP 覆盖连续输出切向；VJP 和方向 VJP 向完整输入 Storage 累加，重复 binding
正确归并。方向 VJP 只累加 pullback 的方向导数，普通 VJP 是独立调用；包含变化 seed。
实数 T 拒绝复系数方程。所有绑定（包括未使用输入）、各项布局、别名和容量在写出前
检查；后端运行中故障仍可能留下无效的部分结果。该模式没有自动数值缓存，也不等于
压缩振幅存储或高阶方法的 MPI/OOC 完成。

主机工具的 `--mp-compact-order n Prefix output.hpp --split` 将配方数组声明放在
`output.hpp`、定义放在同目录的 `output.hpp.cpp`，后者可独立编译复用；调用方必须链接
这个数据对象。默认仍在头文件内生成 constexpr 数组，full/tile 出口不变。
拆分只移动静态数据，不改变数值精度、求和次序或动态准备内存；配方值不再可用于
消费者的 constant evaluation，数组容量及 `StaticBytes()` 仍可编译期查询。
路径支持空格，头文件名拒绝引号、换行和反斜线。两个文件均生成并关闭后才发布，
内容不变保留时间戳；生成或预算失败保留原文件。发布本身不是跨文件原子事务，
消费者必须等待工具成功，不能在失败后使用旧 ready 状态或并发读取一半产物。
该低层工具只生成配方文件；SDK 通过上述请求发现和归档流程管理编译对象与缓存。

`EmitContractionEquation(..., WickContractionOutput::kTile)` 显式生成输出分块计划。
host 固定每条输入腿对应的 free axis；准备期绑定全域尺寸、tile origin/shape 和 affine
布局，执行时只改变自由指标的视图范围，求和域保持完整。`WickInputTile` 仅在栈上拥有
该项的 shape metadata，不可复制或移动；数值 storage、strides 和源 owner/lease 仍借用，
生成核保证临时 views 在使用期间有效。它不是压缩存储或通用 K-panel executor。
原始输入可更换数值，不能改变冻结的域尺寸、布局或共轭状态；并发执行需要独立输出/scratch。
`kCompactTile` 用相同的固定路径和 `WickInputTile`，将每条输入腿的 free-axis 编码放入
紧凑配方；`WickEquationPlan` 在编译期选择分块分支，普通 `kCompact` 不保存分块状态。
其构造与执行参数和 `kTile` 一致，可在保持输出 shape/布局及全域尺寸的前提下切换 origin。
静态 free-axis 表计入 `StaticBytes()`，计划 metadata 和数值 scratch 仍分别计费。
输出分块不压缩输入，也不提供有界 K-panel 或 MPI 通信。
JVP 返回 tile 的 row-major 切向；VJP/方向 VJP 向各输入的完整原始 Storage 累加，
包含 origin、负 stride 和共轭的真实 pullback。reverse workspace 仍可能达到完整输入大小，
必须独立查询和预检；小 primal/JVP scratch 不代表总内存小。生成的 full/tile 导数均在
写出前检查 tangent/seed 的精确长度；执行不申请新的受控数值内存。

`cc/equations.hpp` 的首个未投影中间量为
`Y_ijab=(1/2)sum_cd W_abcd*t_ijcd+sum_c f_ac*t_ijcb`，
生成 `cc/kernels.hpp` 中的 `CCParticleLadderPlan`。系数对应原始全指标域，
不隐含压缩重数；该部分表达式不能授权压缩输出，也不是完整 CCSD 求解器。

## 当前轨道的物理数值与导数

`wick/orbital.hpp` 的 `CorrelatedOrbitalWorkspace<Reference>` 在固定 AO
积分、几何和 Hamiltonian 下，接收每次更新的 C，计算完整有效 MO 空间的
`h=C†Hcore C`、chemists g、物理 Fock 和 Eref。`orbital_equations.hpp`
是 host 方程规则；构建时输出独立的 `wick/orbital_kernels.hpp`，沿用
既有 frozen einsum 和 Enzyme Matmul，不在 trial 中生成方程或搜索路径。

RHF/complex-RHF 使用一套 C、0/2 占据及 `F=h+J−K/2`；ROHF 使用共享 C
和两组 0/1 占据；UHF 使用独立 Cα/Cβ 和 aa/ab/bb 三组积分；标量 GHF
使用 α/β AO 直和上的复 C，显式求和四个自旋通道。ROHF/UHF 分别构建
`Fσ=hσ+Jα+Jβ−Kσ`，GHF 保留自旋混合交换。所有占据轨道都参与
F/Eref，包括以后从相关激发中冻结的核。经典常数只加一次，二电子 scale
来自所绑定的实际 model，不能从参考类型恢复默认 Hamiltonian。

通常用同步 continuation 保证借用 AO 源的寿命：

```cpp
#include "utils/msg.hpp"
#include "wick/orbital.hpp"

autoqc::WithCorrelatedOrbitalWorkspace(
    ref, backend, execution, [&](auto& trial) {
      const auto c = trial.BaseCoefficients();
      trial.Update(c);  // 也可传入同布局、不同数值的 C
      autoqc::msg::println("Eref={}", trial.ReferenceEnergy(trial.Values()));
    });
```

低层构造器借用未缩放的空间 AO Coulomb S1 源；调用方保证 frame、数值来源
和寿命。工作区保留 typed reference 的共享所有权，模型 provider 继续遵守
原借用协议。有效列数来自 SCF report rank；完整 Storage 可含未使用列或 padding。
当前 C 必须保持准备时的 shape、stride、origin、Storage 大小和 conjugation。
普通 raw C view 的数据寿命由调用方保证，不能自动检测任意悬空地址。

`Values()` 是 h/F/g/Eref 的连续 payload；`OneBody/Fock/Coulomb(data)` 提供
对应只读视图，也能解释同布局的 tangent/seed。它们借用工作区的 shape/stride
metadata，工作区和数据都必须存活。JVP overwrite tangent；VJP 对完整 C Storage
adjoint add-to，并保留 seed；两者每次重算当前 primal。共享的 C 腿正确归并，
UHF 的两套外部 adjoint 要独立。Hcore、AO 积分、占据和经典常数在此 C 导数
边界固定；这不是核梯度，也不对 SCF 的迭代历史求导。

`VjpJvpWorkspaceElements` / `VjpJvpInto(c,dc,seed,dseed,adjoints,scratch)`
提供完整 h/g/F/Eref pullback 的方向导数；使用相同实内积和完整 C Storage
add-to，包含变化 field seed，以及 GHF 四个自旋通道。AO、Hcore、占据和
经典常数仍固定。scratch 为 `3V+D+max(S_JVP,S_VJP,S_second)` 个 T，
其中 V 是 Values 容量，D 是丢弃的固定输入 cotangent 容量；本方热执行
不新增分配，原有一阶准备容量不变。该调用重算 primal 并推进 Revision，
下游 MP/CC binding 必须显式 Update；它本身不解 t/z 响应。

`ReferenceState()` 借用本工作区保留的实际 typed reference，不能从临时对象取出。
`Revision()` 是成功/尝试数值更新的版本计数；Update/JVP/VJP/方向 VJP 的 primal 重算
都会推进它，下游参数缓存必须显式刷新。后端失败后结果无效，版本本身不证明
一次计算成功。`ReferenceEnergyOffset()` 是 Eref 在 `Values()`/tangent/seed 中
的位置。这些 getter 都是本地查询，不触发求值或通信。

`JvpWorkspaceElements/VjpWorkspaceElements` 给出调用方 scratch（T 元素数）。
准备期通过 Mole allocator 分配 metadata、数值 payload 和 value scratch；
`Bytes()` 为对象大小加本工作区的动态 live bytes，借用 AO/SCF、调用方 AD
buffer、allocator backing 和第三方内部内存另计。当前为有预算的 resident
全 MO 实现，空间成本含 g 的 O(rank⁴)，不隐式 spill。热执行不增长 metadata
或申请本方数值内存。容量、布局、alias 和模型失效先检查后写出；运行中
backend 故障可能使结果无效。实例不可重入，并发调用要各有独立工作区。

这个边界完成 C→h/g/F/Eref 的一阶依赖。实际 chart 有独立的一阶规则；
`mp/orbital.hpp` 现把四参考 RSMP2 的生成 E/R 接到这些字段，维护测试组合
独立振幅 t/z 响应、物理 C pullback 和 chart pullback，验证当前点总能方向导数。
公共本地 OO-MP2（RS/Hylleraas）、OO-CCSD/OCCD 的入口与梯度链路见
[mp.md](mp.md#当前物理轨道的-rsmp2-绑定) 和 [cc.md](cc.md)。
目前已验证的高阶 HVP、MPI/OOC 导数与剩余驻点门槛见上表和方法文档。

## 验证与后续边界

`unit_test/wick/wick_test.cpp` 保留一个独立行列式对照。它在两个模式、
四种参考占据下枚举长度 0–6 的 21,844 个算符串，核对正规序和真空期望值。
此前的验收另测了符号 delta、域、共轭相位、整数边界和资源释放/耗尽。
四自旋轨道标量模型从 spatial h/ERI 加 spin delta 构造，再施加真正复数
alpha/beta 混合的酉变换，检查 Hermitian Hamiltonian、参考能与正规序重建。
同一小模型的独立有限矩阵 RS 递推验证至十阶的 2m+1 能量公式，
不代表已有生产 MP10；真实分子 MP2 使用单独的四 AO 全域求和 oracle
及按同一基组重跑的 PySCF 验证。
新增检查包括 delta traces、metadata 寿命/资源耗尽、5+5 反对称组、
随机复振幅 MP2 E/R、生成代码的 real/complex 数值、独立 pair 能量、
重复执行、空域、负 stride、共轭和写出前错误拒绝。
二元收缩另检查实/复数、奇数 K、alpha/beta、多项覆盖、元数据释放/耗尽、
1/2 线程预算、现有 OMP team 中独立输出/workspace 并发，以及执行期受控分配计数。

完整 CCSD 的新增验证独立构造 occupation-vector H/T 矩阵，比较完整四重 BCH 与
`exp(-T) H exp(T)`，再检查 host 和生成 C++ 的 E/R；一般复数模型混合 alpha/beta。
另以相同空间轨道的实/复数 RHF 模型核对完整 spin trace，并检查第五重对易子。
显式激发集合的 host 生成出口见 [cc.md](cc.md)。高阶验证沿用上述独立算符矩阵，
以三个 occupied、三个 virtual 的实数及真正自旋混合复数标量模型，比较非零 T₃ 的完整 CCSDT
E/R₁/R₂/R₃；不把小矩阵 oracle 搬入生产执行器，也不由此宣称高阶分子接口已经完成。
跨方程 CSE/因子化沿用同一 `WickTerm`/`TensorEquation`；已接入范围与资源契约见下文，
不另建 tensor runtime。
原生 ROCC 已实现 PSA-T[1]R[1]-biorthogonal-v1 的局域分子 CCSD，
采用独立 cluster/dual 和共享 D/O/V；它不是 UCC 改名，也不宣称完全自旋适配。
一般秩的数学生成与高秩数值 provider 的边界见 [cc.md](cc.md)。
PySCFAD 的 RCCSD 轨道梯度数值对照和 Block2 Wick/HAST-UCC 的四核性能对照，
以及 AD、OO、MPI/HDF5 的剩余验收项见开头的分子方法验收表。

算法来源为用户授权的 `Yxwxwx/wick_qc@8af471e459d3ca3c15c31d1df920db97aa1e6d7a`
符号核心，按 AutoQC 的 exact/PMR/namespace 契约重新适配；许可见
`wick_qc.LICENSE`。该模块不依赖 wick_qc 的执行库。

## 生成方程的二阶方向出口

prepared E/R plans 由同一 emitter 生成 `VjpJvpWorkspaceElements` /
`VjpJvpInto`，计算变化输入和变化 seed 下的一阶 pullback 的方向导数。
它继续借用冻结的 einsum tree，复用 Enzyme 一阶数值原语的精确双线性组合；
没有按 MP/CC 阶数另写导数方程，也不进行运行期展开或 tracing。
内存、复数实内积、alias、add-to 和 seed 契约见
[autodiff.md](autodiff.md#冻结收缩图的-directional-vjp)。
`wick/oo.hpp` 的函数式矩阵自由响应由 MP2（RS/Hylleraas）和 CCSD/OCCD
共同调用，使用已有 GMRES 解 δt/δz，不引入第二套求解器。方法绑定负责
自身缓存、资源和 alias 校验；共同实现预检 shape/Krylov、验证 t/z 根、
两次真残差及最终伴随响应残差。调用方提供 `4n+2V+S_second` 个 T 和独立
Krylov backing；场梯度及其方向导数仅在数值成功后发布，失败时 δt/δz 无效。
既有一阶路径的持久容量不变。

MP 的 54 个 profile、CC 的 48 个 profile 已组合物理字段与实际有序 chart
二阶，逐分量比较完整 HVP 与逐点重收敛 t/z 的梯度差分，并用独立方向
检查交叉双线性对称性；各自覆盖四参考、可用 dtype 和冻结/有序/空域。
这不是只核对 `vᵀHv`；公开 OO 驱动的接口见下文。
PySCFAD 的两个 RHF Hylleraas 优化点 HVP 已对齐；两正则初始点的上游直接 AD
与重收敛梯度差分不一致，保留为失败项，见 [mp.md](mp.md#完整-hvp-的-pyscfad-对照)。
高阶方法、MPI/OOC 与最终性能阶段仍须完成。

## 公开 OO 轨道 Hessian action

MP/CC 的 OO 方法提供同名的 `HessianInto(result,v,out)` 和
`WithHessian(result,consume)`，类型保留 MP 泛函及 CC singles policy。
普通用户不需要组装物理场、伴随/Krylov、AO2MO 或 chart 工作区：

```cpp
#include <array>

#include "mol/mole_builder.hpp"
#include "mp/orbital.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"

int main() {
  constexpr auto spec = autoqc::Mole::Create()
      .Atom("H", 0, 0, 0).Atom("H", 0, 0, .74)
      .Basis("sto-3g").MaxMemory(32);
  const auto mol = spec.Build();
  autoqc::RHF hf(mol);
  const auto ref = autoqc::CorrelatedReference(hf, hf.Run());
  const auto method = autoqc::OO(autoqc::MP2(ref));
  const std::array<double, 1> point{.02}, direction{.01};
  const auto result = method.WithMaxIterations(0).Run(point);
  std::array<double, 1> hvp{};
  const auto report = method.HessianInto(result, direction, hvp);
  autoqc::msg::println("valid={} H*v={}", report.output_valid, hvp[0]);
  method.WithHessian(result, [&](auto& apply) {
    const auto repeated = apply(direction, hvp);
    autoqc::msg::println("prepared valid={} H*v={}",
                         repeated.output_valid, hvp[0]);
  });
}
```

使用启用 autodiff 的 SDK；CMake 消费者链接既有 `autoqc::autodiff`，单文件
CLI 使用该安装配置的链接设置。CC 改用 `cc/orbital.hpp` 和 `OO(CCSD(ref))`，
OCCD 使用既有的 `OCCD(ref)`。方向/输出按结果各 coefficient set 的
`Coordinates(set)` 拼接，UHF 为 alpha 后 beta；复杂坐标使用实内积。
传入保存点的方向，不能把另一套 rebase/exponential chart 当成同一坐标。

同一方法与结果须共享不可变 SCF payload、模型和冻结策略；形状相同不代表
同一参考。方法配置决定积分后端、线程和响应求解设置；所有数值数据和动态
metadata 来自 Mole allocator，现有结果与 lease 保持存活并计入可用预算。
准备入口从 OMP team 外调用；`WithHessian` 的 action 只在回调内有效，同一
action 不可重入。每次并发计算要有独立的准备作用域/工作区，并满足后端 concurrent_calls 能力
和总线程预算；独立工作区本身不保证后端可并发。当前只提供本地
resident 路径，不暗中调用 MPI、HDF5、runtime Wick 或 AD tracing。

HVP 包含 dt/dz、完整 h/g/F/Eref pullback 和实际有序 chart 的方向二阶。
复用的 t/z 先验证根（默认 `root_tolerance=1e-10`）；这不要求外层驻定。
新方向会重算当前物理 primal 并刷新方法 revision，不按指针缓存旧值。
接口不修改原结果。非法长度、alias、非有限方向、参考/冻结失配和预算失败
在写出前拒绝；方向/输出不可 alias，输出也不能覆盖结果或 SCF 输入。
输出是 overwrite，不读取原 out。数值求解失败返回无效报告并保留 out；
后端异常可传播，内部状态无效但原结果/out 保留。全部分量计算且有限后才发布。

准备持有 AO S1、物理/方法 payload、chart metadata、Krylov 和显式 scratch。
除 Krylov 外，新增数值缓冲为
`3*ΣC_storage + 2*n + 3*V + K + S_response + S_physicalAD + S_chartAD` 个 T；
Krylov backing 按 plan 的字节查询另计，不能混用元素数与字节。
`S_response=4*n+2*V+S_second` 已含其内部 field 缓冲，不能再重复计费。
physical/chart AD scratch 在顺序阶段取最大需求复用，K 为私有完整输出候选。
准备期间的临时 occupations、固定对象与 metadata 也受预算约束；峰值不能
只看上述稳态数值缓冲。第三方库内部申请、allocator backing 和进程 RSS
分别报告。热 action 不新增本方数值或 metadata 分配。

## 任意秩一般费米振幅的独立坐标

`wick/contraction.hpp` 的 `WickExcitationLayout<rank>(no,nv)` 描述两个独立的
反对称指标组，容量为 `C(no,rank) × C(nv,rank)`。每组取递增 tuple，以
`sum_j C(index[j],j+1)` 的 colex 顺序编号；保存原始代表值，不乘阶乘。
它用于一般自旋轨道 T，不是 spatial RCC 的联合交换或 ROHF PSA 坐标。
轨道域、spin、顺序和物理身份仍由上层 adapter 检查，尺寸不能授权跨域交换。

`Coordinates/Map` 用 checked 整数组合数和二分反解，无浮点 sqrt、位串或 128 轨道上限；
重复指标的符号为零。`Elements` 查询独立容量，`FullElements` 单独检查全指标容量，
因此查询可容纳的压缩空间不要求完整展开也可容纳。对象只有固定数组，无动态 metadata。

`ExpandInto(q,t)` 显式覆盖调用方给出的全指标输出；`SelectInto(r,rq)` 仅采样规范分量，
不是对任意数据的归一化投影。只有完整 residual 的反对称性已经由算符定义证明时，
才能用该采样作为独立方程，不能通过丢弃非规范分量制造对称性。
这两个函数均无隐式 restore、数值分配或 MPI；完整输出必须单独纳入调用方预算。

线性 JVP 使用 direction-rebound 输入调用同一 primal 映射。
`ExpandVjpInto/SelectVjpInto` 是实内积下各自的真实伴随：seed 按逻辑输出行主序，
adjoint 覆盖原输入整个 `Storage`，采用 add-to 并保留 seed；支持负 stride、共轭和
只读 broadcast 输入。非法形状、字节溢出和 alias 在写入前拒绝。
独立、无别名的代表坐标满足 `Select Expand=I`，但
`Expand† Expand=(rank!)² I`，不能把 Select 当作 Expand 的 VJP。

维护测试用独立的三阶 Kronecker-delta 行列式验证符号、重数与任意非反对称 seed；
另将这些映射接入已生成的 triples MP Fock action，在四个独立坐标上调用既有
GMRES、JVP/VJP，核对字面小矩阵解、响应、伴随和重新解根后的方向差分。
该响应检查使用明确的范数目标，只验证数值边界，不代表完整高阶 MP 能量、
三角伴随、OO 或 MPI/HDF5 已完成；显式全指标转换也不是压缩收缩的性能实现。

## 跨方程二元公共子表达式

`wick/optimize.hpp` 的 `WickContractionProgram::Build(equations, resource)`
在 host 构建期将独立方程分成二元收缩，并跨方程共享精确相同的中间量。
`Nodes()` 返回拓扑次序的拥有型方程；`Outputs()` 保存各源方程根节点的位置。
源方程可先释放，指定 PMR resource 仍须覆盖结果寿命。它不拥有数值张量或 AD tape，
本身不执行数值计算；下面的 emitter 将它接入 full CC provider。

`BuildFactored(equations, resource)` 还尝试精确分配律：只合并拥有相同公共
operand（包括域、轴序与共轭）且剩余求和边界完全一致的项，递归生成线性和的
中间量。沿用同一 DP 模型，只有估算节省为正才提取；不按数值截断，不引入手写
CC 方程。原 `Build` 的 CSE 行为保留。`Stats().original_*` 始终针对输入方程。
宿主端在拆分二元乘积后，按输出轴位置统一内部和式的自由指标名。仅当每一项
的结构和顺序都匹配，且系数一致或整体差一个负号时，才复用和式并向上传递符号。
公共输出仍保留独立的槽位和轴序。
因子化可增加导数保留值，不能仅凭较少乘法推断内存或运行更优。

共享键保留各轴 space、occupation、spin、顺序、共轭和已声明反对称组；哈希只筛选
候选，再做精确结构比较。系数、规范化符号与根项前因子分开保留，小系数不截断。
目前接收至多十二个非空 tensor operands 的每项；维数因子、输出 delta 约束、重复
输出 ID、同 ID 的冲突域，以及把任一输出用作输入的有环/依赖方程集明确拒绝。
零方程可保留为空根。分配失败释放部分结果，不修改源方程或切换资源。

收缩路径复用现有 DP，固定模型按 occupied=16、其他域=64 估算大小；这只影响合法
路径选择，不是实际维数或运行时 FLOP/内存报告。`Stats()` 的模型计数不代表提速。
`EmitContractionProgram` 生成固定的数值步骤和域见证、源 binding、输出及寿命表。
`wick/program.hpp` 的 `WickContractionWorkspace<T,Data>` 仅在绑定期从这些表导入
一元/二元 EinsumPlan，不运行符号代数、字符串 lookup 或 contraction path 搜索。
数值缓冲由调用方提供，`ValueElements(inputs)` 按实际维数和 ModuleMemoryPlan
计算容量；只读输入保留 Origin/conjugate，shape/strides 由 workspace 复制保存。
按首次消费顺序执行中间量，在最后消费后复用其空间；各根输出保留到下次 Execute。
`Output/Slot` 不开放已过期中间量。严格零根显式覆盖为零，无伪造标量存储。

普通 `Execute` 先验证全部步骤与 scratch，之后重新计算当前数据，不按地址缓存数值；
可预检错误不会修改数值缓冲。后端执行异常可能留下部分结果，此时全部输出无效。
metadata 使用显式 allocator 的私有 arena，`MetadataBytes()` 报告其 backing；
数值 backing、metadata 和第三方 BLAS 内存分别计费。热执行不增长 metadata 或申请
本方数值内存。同一绑定不可重入，并发调用使用独立 workspace 和符合后端能力的线程预算。
这是本地数值执行器，不负责 MPI、HDF5 或运行期求导程序生成。

对一批仅部分输入变化的值计算，`PrepareRepeat<varies>(allocator, bytes)`
按叶编号在编译期标记依赖，只保存不变子图传给可变步骤的最终值。
`Execute(scratch, batch)` 首次写入这些值，后续在相应步骤恢复它们。
批次仅供创建它的绑定与准备时指定的兼容绑定使用，两者的不变输入必须相同。
输入被原位覆盖也需要先 `batch.Reset()`。预算不足时空批次沿用普通执行。

full CC provider 同时保留原投影 Plans 与 `ContractionData`。`CCResidualWorkspace`
在原导数计划与 scratch 已入预算后尝试绑定共享 primal；剩余资源不足或 scratch 不适合时，
准备期选择原 direct executor，Execute 不临时分配或切换资源。
`UsesSharedContractions()` 可查询实际选择。E/R 采用当前独立振幅展开和 residual 采样；
共享导数采用显式 `WickContractionMode::kDerivative` 准备模式；默认
`kValue` 保留较小的原值工作区。`ValueElements(inputs,mode)` 与构造模式必须一致。
导数模式延长全部二元乘法输入的原值寿命；一元线性步骤的过期原值仍可复用。
`ShadowElements(inputs)` 在绑定前无分配地查询完整 shadow bank，
与 derivative 绑定后的 `ShadowElements()` 一致；叶节点按完整 Storage 计费，保留非连续/负 stride。
`ShadowElements()` 查询每个完整 shadow bank，`DerivativeWorkspaceElements()`
查询包含临时输出的 scratch，二者不重复计费。JVP 需要一个 bank，方向 VJP 需要
方向、普通 bar 和方向 bar 三个 bank；均由调用方提供。

在同一固定数值点先 `Execute`，再初始化叶方向或根 seed，调用 `JvpInto`、
`VjpInto`、`VjpJvpInto`；最后一个同时包含变化 seed 的方向导数。
JVP 覆盖所有私有切向量（包括严格零根）；reverse 在初始化的叶 bar 上累加。
准备后首次 Execute 之前的导数调用会拒绝；输入数值改变后必须重新 Execute，
raw view 不会自动检测数值变化或悬空。Execute 后端中途失败使保留值无效。
写出前验证完整 bank/scratch 的容量和别名，包括输入、数值缓冲及计划的 metadata
arena。布局在绑定时验证，shape/stride 快照和 bank 分区由工作区持有，导数执行时
复用该验证结果，并重新核对各计划的后端和线程状态。共享 VJP 按已准备的一元/二元
路径调用既有 Forward、SeedRoot 和 ReverseNode 数值 primitive。
工作区与原值寿命不变，单独调用公开 einsum 导数接口仍执行完整检查。

共享计划中已验证的一步二元乘积复用 Enzyme 的矩阵乘积伴随规则。旧输出的
系数为零且不参与求导，因此可以省去旧输出的清零和重复布局检查。种子仍由
调用方保留，数值工作区按原容量计费。

单输入、无归约且源为连续存储时，一元排列/对角选择的 VJP 按已绑定的输出
stride 增量推进地址，直接累加叶 bar，省去整块 storage 的临时清零和 add-back。
每个贡献仍先执行零初始化归一化并跳过零贡献，保持共轭、带符号零和已有 bar
的处理。广播、非连续源和归约保留原聚合顺序；容量仍按原最坏情况计费。

`VjpInto<active_leaves>(bank,scratch)` 可显式给出编译期叶节点 bool 数组。
只保证所选叶的累加 cotangent，其余 bank（包括未选叶）仍是 scratch；调用方
照常清零完整 bank 并设置根 seeds。依赖传播合并同一生产者的全部项，reverse
跳过没有所选叶依赖的项，并将各操作数的依赖传入已有 einsum/Matmul reverse，
避免只需一侧 cotangent 时计算另一侧 GEMM、清零和 scatter。
局部收缩树按冻结结构传播依赖，不按 seed 数值猜测活跃性。普通非模板 `VjpInto`
仍计算全部叶。原值保留、容量和全部预检不变，不减少 bank 的计费。


仅需要导数时可用 `ExecuteDerivativeValues(scratch)` 代替完整 `Execute`。
它在编译期从所有二元操作数向前追溯依赖，保留所需一元生产者的全部累加项；
数值调用只刷新这些原值，不计算无消费者的最终原值输出。
JVP 仍产生全部切向根，方向 reverse 仍包含变化 seed。
该调用要求 derivative 模式，并使未刷新的 `Output/Slot` 读取拒绝；
重新调用完整 `Execute` 后恢复原值输出。容量、别名和全部步骤的预检不省略。
不增加数值缓存或按地址复用数据，工作区容量不变。

`CCResidualWorkspace::PrepareSharedDerivatives()` 在准备期尝试增加共享导数；
结果、DIIS/Krylov 和其余相位 scratch 应先入预算。数值操作不自动调用此准备接口。
OO/Hessian 的高阶方法适配器在这些分配完成后调用 `PrepareExecution()`；
固定轨道仅计算 E/R 时保留较小的原值绑定。
三个 bank、导数 scratch、新旧绑定同时存活的准备峰值都受资源上限限制。
候选失败会完整释放新 backing 并保留原绑定；`UsesSharedDerivatives()` 报告实际选择。
高层每次导数都刷新当前输入的必要原值，避免按地址复用变化中的 T。
准备共享导数成功时沿共享程序执行，其他情况使用原计划。

原投影 Plans 的任意 full-storage 数值延拓仍可独立调用；
不能用不满足 v 反对称性的任意数据来要求优化前后在流形外相同。
默认 MP/CCSD 和 canonical tile provider 不受该选项影响。
旧原型与探索性计时保留在 `tmp/`；共享导数的当前集成验证单独记录，
旧计时不作为当前生产接口或多 rank 验收。

2026-11-17，Slurm CPU 节点 Xeon Gold 6544Y、Clang 21.1.8、FP64、单线程
MKL/OpenMP、固定单 CPU，七组交替的独立进程对测量完整 `ValueResidualInto`：
包含 q 展开、完整 E/R 和规范残差采样，不含准备；相同复数反对称输入与精度。

| (no,nv) | 原路径 | 共享路径 | 配对加速中位数 | 原/共享绑定内存 |
|---|---:|---:|---:|---:|
| (3,3) | 10.656 ms | 5.740 ms | 1.859× | 6.79 / 10.92 MB |
| (3,6) | 42.306 ms | 28.434 ms | 1.486× | 8.34 / 12.78 MB |
| (4,8) | 193.178 ms | 134.110 ms | 1.442× | 16.74 / 22.86 MB |

绑定内存包含对象、原导数计划、数值 banks/panels/scratch 和私有 metadata backing；
借用的输入、外部 q/结果、共享的只读编译程序表及第三方内存另计，不等于进程 RSS。
最大绝对/归一化误差分别不超过 2.23e-17/6.31e-17；热执行本方分配为零。
MPI 构建本地路径与无 MPI 的配对时间比为 0.983–0.999，置信区间包含约 1；
它不验证分布式 CC。这是合成收缩自比较，不代表分子收敛、hast-ucc 或 AD 的加速。
完整样本、MAD/置信区间、准备时间、精确容量和复现脚本保存在
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/program-benchmark-report.md`。
修复后无 MPI 37 项、MPI 50 项 CTest 均通过，包含实际双 rank 基础设施测试，
并行总计约 144 秒；两套已安装 SDK 的头文件检查均通过。

同日使用实际 `CCResidualWorkspace` 的共享导数接口，按相同配置完成七组交替的
独立进程对。下表包含每次重新计算当前原值、q 展开、规范残差采样/seed scatter、
真实 q pullback 和输出 bar 清零，不含准备。方向保持输入声明的反对称性；
field bar 经独立枚举的反对称 Expand 伴随后比较，而非比较流形外的数值延拓。

| (no,nv) | 操作 | 原路径 | 共享路径 | 配对加速中位数 |
|---|---|---:|---:|---:|
| (3,3) | JVP | 16.679 ms | 10.652 ms | 1.569× |
| (3,3) | VJP | 22.272 ms | 11.545 ms | 1.936× |
| (3,3) | 方向 VJP | 56.638 ms | 26.640 ms | 2.119× |
| (3,6) | JVP | 58.332 ms | 53.762 ms | 1.081× |
| (3,6) | VJP | 79.074 ms | 58.424 ms | 1.352× |
| (3,6) | 方向 VJP | 209.228 ms | 139.240 ms | 1.504× |
| (4,8) | JVP | 283.456 ms | 267.436 ms | 1.058× |
| (4,8) | VJP | 408.267 ms | 298.646 ms | 1.367× |
| (4,8) | 方向 VJP | 1119.339 ms | 754.599 ms | 1.483× |

原/共享导数绑定内存在三个形状依次为 6.79/16.25、8.34/47.72、16.74/213.73 MB
（十进制）。最大形状增加约 12.8 倍，包含保留的二元原值、三个完整 shadow bank、
scratch、原 direct 导数计划、对象和 metadata；借用输入/结果、第三方内存和 RSS
另计。它是受预算约束的可选准备策略，不能作为通用低内存收益。
最大绝对误差不超过 1.10e-15，JVP 归一化误差不超过 1.30e-16，reverse 低于
1e-15；受控热执行分配为零。MPI 构建本地路径的配对时间比中位数为
0.999–1.013，未观察到稳定的实质回退；这仍不验证分布式相关方法。
本次维护代码的 37+50 项配对 CTest 通过，总墙时约 145 秒，包含实际双 rank
基础设施测试。完整样本、MAD/置信区间、准备时间、SDK 检查及复现命令见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/program-ad-benchmark-report.md`。
这些合成数值导数自比较不代表完整分子 HVP、hast-ucc 或 PySCFAD 的加速。

随后对相同算例进行七组独立进程配对的原值刷新优化实验：JVP 额外加速
1.96–2.06×，VJP 1.78–1.85×，方向 VJP 1.20–1.23×，受控绑定内存完全相同。
例如 (4,8) 的无 MPI JVP/VJP/方向 VJP 从 266.57/295.89/742.53 ms 降至
135.82/166.25/619.70 ms。这是相对上面的共享导数基线的前后比较，非外部软件比较；
全部形状、误差、直接路径对照、MAD/置信区间和容量见
`tmp/perf/wick-enzyme-20261113/cc-rank5-20261116/derivative-values-report.md`。
最小形状的首次 MPI 本地 VJP 测量中位数慢约 3.1%，置信区间较宽并包含 1，
该不利结果保留。随后对相同公共 VJP 用七组独立 ABBA block 复核，每组四进程、
每个内部组连续计时 16 次再换算为单次；MPI 本地/无 MPI 的配对比中位数为
0.993，95% 区间为 [0.966,0.998]，未复现稳定的实质退化。
复核仅覆盖这个本地准备后执行场景，不能推及分布式 CC；命令、A/A 样本和全部
block 见 `derivative-values-mpi-recheck-summary.json` 及同目录日志。
候选源码与当前维护头一致，配对生产构建及
87 项维护回归随后均通过，总测试墙时约 144 秒，包含实际双 rank 基础设施路径。
新版本的 R/RO/U 高阶完整响应检查也在两套配置通过，三者合计每套约 43 秒；
G 的后续完整 HVP 单独记录，不用隔离实验代替它。
生产构建/测试命令、源码身份和结果见同目录的
`derivative-values-production-validation.json`。

已声明反对称性的源张量限定了合法输入域。导数方向也须属于相应切空间；比较不同
化简表示的 VJP 时，应通过 Expand 的真实伴随返回独立坐标。两个等价表达式在合法
流形外的延拓可以不同，因此不能要求任意 full-storage 扰动或未经投影的全存储
cotangent 相同。这里的坐标 pullback 与 `1/4` 等方程前因子仍是不同操作。


### 显式规范输出采样

`WickContractionWorkspace::CanSampleExcitations()` 表示准备期已验证所有输出
均有偶数 rank、前后两组各有一致尺寸、最终贡献仅为纯重排且输出没有消费者。
当前仅为单线程计划启用。`SampleElements(root)` 查询容量，
`ExecuteExcitationSamplesInto(outputs, scratch)` 按原指令顺序直接累加两个递增
元组的 colex 代表；标量输出容量为 1。这是完整表达式的显式采样，不赋予单项
反对称性、不投影、不乘阶乘，也不缩减尚未证明不变性的求和域。

容量、alias、外部 backing、全部原计划的后端/线程条件在写出前验证。
每个输出首项覆盖且不读旧值，后续项累加；零系数不读源数值，空域不访问。
源偏移随组合计数器增量更新，避免每个代表重新计算全部轴的地址。
只使用 O(rank) 栈上组合计数器和逐输出的固定容量 metadata，热执行没有新增
受控分配。完整输入、value/shadow banks 和既有 scratch 仍全部计费。
采样后完整 `Output`/相应 `Slot` 不可读；普通 `Execute` 可恢复它们。
无输出消费者保证保留的 binary operands 足以沿用 JVP/VJP，规范种子的反向
仍需正确 scatter，不能附加对称因子。预检失败保留输出，执行中故障使结果无效。

实数 RHF 的共享 RCCSD 路径采用 `WickSampleLayout::kJointExchange`，直接写出
标量能量、完整 singles 和 `(ia,jb)` 下三角 doubles。它依赖完整 doubles 残差的
联合交换关系，保留原值中间量供伴随求解。线程数或图结构不满足采样条件时，
仍执行完整输出并提取规范坐标。

## 非 affine 的压缩输入绑定

`WickContractionWorkspace<T, Data>::Binding` 为 `WickContractionInput<T, Data::kRank>`。
`Dense(view, domains)` 与 `Packed(payload, domains, groups)` 都只借用数值，复制小型
shape/stride/domain 描述。`IndexSpace` 必须标识真实科学空间及版本；同长度不授权交换。
`groups` 按逻辑轴次序分组，每组大小至少为 1，并完整覆盖逻辑轴；同组各轴须为同一域。
大小为 1 的组不压缩，其余组为独立全反对称组，物理轴长度为 `C(n,k)`，使用
`WickExcitationLayout` 的 colex 次序、原始代表值、交换符号和重复指标零值约定。
这是一项显式的构造者数学承诺，不会每次扫描数值或执行隐式投影。
同一分组也可用 `TrustedDense(view, domains, groups)` 声明在 affine 数据上，例如
已知反对称的 MO 积分块。调用者更新数据时须继续满足该声明。

向原有 workspace 传入 `span<const Binding>`，用相应 `ValueElements(inputs)` 申请
values，再按 `WorkspaceElements()` 申请 scratch。构造过程验证整张图中的指标域，
只对消费压缩叶输入的节点准备有限 M/N/K 面板；其余节点仍使用原有 `EinsumPlan`。
面板尺寸按显式字节上限缩小，所有常驻描述均由既有 metadata arena 分配；
`MetadataBytes()` 包含其 backing。Execute 不分配，不隐藏完整振幅或积分的 restore。
更新同一 payload 的数值后再次执行会重新读取，不凭地址缓存数值。
准备期可缓存小反对称组的整数地址和符号表。表条目合计受执行预算与 4 MiB
中的较小值限制，容器和对齐额外计入 metadata；大组仍按组合索引计算。

仅当缩并标签同属两个操作数各自声明的反对称组、在每个操作数内各出现一次、域相同，
且交换不移动自由指标时，K 域才改为递增组合，并乘该子组的阶乘重数。方程系数独立保留，
例如同自旋 ladder 原式的 `1/2` 与二重求和重数相抵。另一操作数没有相应声明时，
保持全域求和，不能无条件乘二。普通共轭不改变实符号反对称关系；不推断 Hermitian
或实轨道 s8 关系。只出现在一个操作数上的独立自由反对称子组可以先计算规范坐标，
再带符号更新全输出；累计多个项时，每项独立应用自己的对称性。对满足上述采样入口
条件的输出，一元排列项也可直接从压缩源读取规范坐标。
组合指标与连续面板的调度参考 [hast-ucc 的收缩实现](https://github.com/Yxwxwx/hast-ucc/blob/dca686af2c8e9056911cf331a46029b1db68e961/src/ctr.cpp)；
数值计算复用 AutoQC 的 GEMM 和线程策略。

当前这条绑定入口提供 **primal**，中间量与输出仍为 affine dense；普通 dense 输入的
原有构造和导数路径保留。压缩叶的 `Slot()` 不能伪装返回逻辑 dense NDArray，导数
刷新会拒绝，不能据此宣称通用压缩 AD 已实现。当前面板准备串行，可使用预算内的
BLAS 线程；已有 OpenMP team 内复用现有线程契约，不建立嵌套 team。各次并发调用
需要独立 workspace、values 和输出；只读 payload 可共享并由调用者保证寿命。

此分组格式不表示 Coulomb 对称 pair/s8 或 RCC spatial 的联合交换；这些布局仍使用
`utils/symmetry.hpp` 中各自的契约，不能当作两个反对称组传入。本入口也未接通分布式
压缩数据或压缩中间量的自动选择，不代表高层 MP/CC 已全面避免振幅展开。

## 通用 Wick 数值执行基础架构（`packed.hpp` 与 `program.hpp`）

`src/wick/packed.hpp` 与 `src/wick/program.hpp` 为所有基于 `WickContractionWorkspace` 的上层方法（NEVPT2、CASPT2、FIC-MRCISD 及用户自定义高阶收缩）提供 **100% 方法无关** 的高性能数值执行能力（不包含任何具体量子化学方法、特定积分约定或物理对称性假设）：

1. **打包面板微核与组合加速（`WickFastBinomial` / `WickContractionPanels`）**：
   - `WickFastBinomial(n, k)` 以编译期查表与无除法递推替代循环组合数计算，`GroupMap` 使用紧凑 `int32_t` 索引与预解码坐标。
   - 连续单轴/双轴与 `TrustedDense` 声明自动触发 **K 域反对称约化**（例如两体反对称积分与打包高阶密度缩并时，K 轴缩减为严格递增组合并乘精确阶乘重数，避免重复计算）。
   - `WickExecutionPolicy` 与 `WickExecutionProfile` / `WickStepProfile` 提供显式、无全局状态的执行策略与逐 step 剖析（decode / packA / packB / GEMM / scatter / 对称跳块数 / 实际 GEMM 乘加数）。

2. **有界跨 step 缓存、叶版本与外层并发计划（`operand_cache_bytes` / `leaf_epochs` / `WickTaskTeamPlan`）**：
   - `WickExecutionPolicy::operand_cache_bytes` 在严格受控字节预算内允许对被多条指令重复消费的打包叶（`kJointPairs` / `kSplitPairs`）做一次性展开缓存，并通过显式 `leaf_epochs` 与 `RebindLeaves(...)` 保证数据刷新时精确失效，无指针地址猜缓存。
   - `WickTaskTeamPlan` / `WickComputeOuterWorkers` / `WickParallelForTasks` 提供与方法无关的并发任务数与嵌套 OpenMP/BLAS 线程分配，仅在每 worker 内存受控且不引起 DRAM 带宽/MKL 串行退化时启用外层并发；大内存 GEMM/面板工作负载保持单外层 + 全核内层并行。
   - `ICMRProgramRunner` 在 `RebindLeaves` 路径复用已规划 workspace（`NEVPT2`、`CASPT2` 与 `FIC-MRCISD` 均共享该执行路径）。

3. **通用规范输出与单写者打包中间量（`WickCanonicalOutputSpec` / `WickCanonicalUnaryKernel`）**：
   - 调用方可通过 `WickCanonicalOutputSpec` 显式请求仅计算每个反对称/规范等价类的代表坐标（不展开冗余全张量），配合 `WickCanonicalUnaryKernel` 直接在规范布局执行重排与累加。
   - 当某中间槽仅由单条反对称指令写入、且全部消费者支持打包读取且逻辑元素数不低于 `min_pack_intermediate_elems`（默认 `65536`）时，准备期自动以紧凑规范格式存储该中间量，同步降低显式工作区峰值与内存带宽占用。

4. **通用 Abelian 群分块执行（`WickAbelianGroup` / `WickTensorSymmetry` / `WickSymPropRule`）**：
   - `WickAbelianGroup` 描述任意阶数 $\le 16$ 的有限 Abelian 群（标量点群 `C1`–`D2h`、相对论双点群对角 Abelian 子群 `C1*`–`D2h*` 或用户自定义群），`WickTensorSymmetry<rank>` 记录张量各轴的群元素表及总对称扇区（支持动态随 `RebindLeaves` 更新扇区而无需重新规划）。
   - `WickDeriveStepSymmetry` 沿收缩图自动推导每个中间量与输出的有效对称约束；`WickContractionPanels` 与 `WickCanonicalUnaryKernel` 仅对守恒扇区执行打包与 GEMM，零贡献扇区整块跳过。
   - 对于稠密步长（非打包叶）的对称分块，通过通用代价门 `IsBeneficialForSymmetry`（仅 `inputs == 2 && k > 1 && batch * m * n * k >= 65536`）过滤微小或外积步骤，避免元数据和解码开销。

5. **通用半线性张量变换（`WickSemilinearTransform`）**：
   - `WickSemilinearTransform<T, rank>` 以纯代数方式表示每轴带单格置换与单位模复相位的线性/反线性（可选共轭）张量变换：
     $$(L\cdot A)_{i_1\dots i_r} = \text{global\_phase}\cdot\Big(\prod_a \eta_a(i_a)\Big)\,\operatorname{conj}^c\!\big(A_{\pi_1(i_1)\dots\pi_r(i_r)}\big)$$
   - 提供 `WickSemilinearComposeInto`、`WickSemilinearInverseInto`、`WickSemilinearApplyDenseInto` 及打包反对称专用核 `WickSemilinearApplyAntisymPackedInto<k>`（直接操作 colex 打包张量，无需展开稠密 $n^{2k}$ 缓冲）。上层物理方法可在完成严格数值审计后复用该代数原语进行对称轨道复现。
