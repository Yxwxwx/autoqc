# SCF 模板迁移阶段记录

本记录是增量实现证据，完整 A/B 线尚未完成。B0 采用用户接受的当前功能版本，
源码快照和身份位于 `tmp/template-design/b0/`；不把先前未运行的验收改写为通过。
用户再次确认当前阶段可直接验收，按此采用该功能版本作为后续重构基线；
这项人工验收不代表完整项目书的后续实现或未运行测试已经通过。

最新增量是固定轴子群/TR 弱化的实际工作 gauge 转换，见
`tmp/template-design/subgroup-transport/report.md`。复用现有 SALC/Kramers
构造器、SCFResult、响应和 StableOPT：新 row/copy/partner/active 标签与实际
AO/Theta/S/h/D/F 检查共同验证；不重标旧标签，不重新求 Fock 改变参考密度。
258 项相关维护测试、六项直接复跑及六项独立安装版检查通过。269 组密度/metric
检查最大密度误差 5.552e-17、C†SC−I 缺陷 7.772e-16，四组目标曲率对照最大差
2.207e-15。H2/Be native/RKB 覆盖全部26条固定轴双群子群关系，普通
RHF/UHF/ROHF 覆盖25条带约束来源关系；拉伸 H2 保留 C2 工作群并真实降能，
接受态及独立存活参考均以新 gauge 重启。原五参数验证成员函数类型保留。
任意旋转轴/工作群识别、完整 spin/TR/RKB 响应域、收敛器联合 chart 和
S3/CASCI 完整阶段仍未完成；性能与编译成本详见该报告。五种 NoSym E/D/F 与上一冻结版本逐位一致，
十组原路径计时变化 −0.064%～+0.410%，未见实质回退。最终构建1057.35s，
主动中止以修复旧成员函数指针签名的部分构建622.63s，均保留原始记录。

上一轮 NoSym 释放的原始证据继续保留：
最新增量是显式 NoSym 工作模型的约束释放，见
`tmp/template-design/constraint-release/report.md`：物理身份与约束身份分离，
实际运输 C/占据/Kramers gauge，复用目标 Stability/StableOPT，保留结果所有权、
失败回退与 checkpoint 身份。252 项相关维护测试、六项直接复跑与六项安装版
检查通过；17 组独立密度重建最大误差 2.220e-16，六组 NoSym 曲率对照最大差
3.213e-11。一般子群转换、完整收敛器组合及 S3/CASCI 阶段仍未完成。

## 本轮接入

| 路径 | 当前落点 |
|---|---|
| RHF / ComplexRHF | occupation-2 的 J−K/2 已使用局部 evaluator |
| UHF / ROHF | 两个物理密度通道的 Jα+Jβ−Kσ 已使用局部 evaluator |
| native X2CHF / KRHF | 单个完整 spinor 密度的 J−K 已使用局部 evaluator |
| GHF 空间 spin-block | 四通道 JK 的局部 Coulomb evaluator 已接入 |
| DHF/RKB | 已装配 J/K 共用 determinant 闭合；DC/DCG/DCB term 组合已接入 DHF/4C KRHF，完整配套迁移待完成 |
| NoSymmetry 的实 spatial H/W 组合 | NR/SFX2C1e/SFX2CSAP、一体扩展、常数、Coulomb 接入既有 spatial 方法 |
| NoSymmetry 的 native 2C H/W 组合 | X2C1e/AMF/SNSO/SAP/MMF/MP 接入 X2CHF/KRHF，沿用原复数 JK 与 KR 轨道约束 |
| 普通有限群的 NR H/W/S | 八群的 RHF/ComplexRHF/UHF/ROHF、实际 metric/占据和切空间已接入；完整对称性阶段门待完成 |
| 双群 native/RKB H/W/S | X2C1e general/KR 与 typed DC/DCG/DCB DHF/KR 的真实运行、canonical 结果/schema6、内部 response 已接入；完整 S3 待完成 |
| 完整 H/W/S prepare、优化器/工具迁移 | 部分接入；固定轴子群已运输，持久 realization、任意工作群和完整迁移待完成 |
| NEO/PF、完整群约化、CASCI | 仍按项目书推进，未验收 |

最新双群公开接入的改动、正式测试、数值与性能证据见
`tmp/template-design/double-group-binding/report.md`；接口见
[point_group.md](point_group.md)。本记录下文保留各历史增量的原始范围与测量，
不把它们当作当前完整阶段门通过，也不覆盖尚未通过的 fixed-core 能量 gate。

上一轮公开双群阶段的正式核验：246 项相关维护测试与九项安装版重复检查通过；
42 组真实 HF 对照最大能量差 1.421e-13 Eh，D/F 最大绝对误差 1.087e-10。
RHF/UHF/ROHF/KRHF/DHF 的五组 NoSym E/D/F 逐位一致，八组原路径计时变化
均在 0.24% 内；新水分子双群+TR 路径分别比 NoSym 慢约 4.27%/1.96%，
不是加速结论。完整 S3、约束释放、其余收敛组合和 CASCI 仍未完成。

具体 API 和物理系数见 `scf_modularity.md`。bare H 不依赖 SCF/W；局部数值
evaluator 的键不含完整 H 或完整 product W。未知组合没有零值或成功 fallback。

## 实际验证

- CMake/Clang21.1.8、C++23、warnings-as-errors：3/3 maintained MeanField 测试通过。
- 从既有 hf_test.cpp 抽取的 4/4 回归通过：H₂ 的 RHF/UHF direct/incore、
  Li UHF 及结果寿命、水 RHF DIIS、ROHF 有效 Fock/轨道方向导数。
- KRHF/X2CHF 的原生 complex Fock 回调额外 1/1 检查通过。
- 以上 focused legacy 测试为了 source-header overlay 明确使用仓库基组绝对路径；
  数值断言保留。该初始增量未运行整个 HF suite、全相对论方法矩阵或新 H/W/S 分子入口；
  后续分子入口验证见下文。
- 所有改动的 C++ 文件已经按仓库配置格式化并重建相关目标。

## 局部 Fock before/after

同一 mu01 CPU0、Release/Clang21.1.8、libstdc++13.3、串行，n=64；
已有 JK 输入，相同数学输出。每次预热 100 次，再批量 20000 次，before/after
交替 7 组。表中为微秒中位数与 IQR；包括 hcore 拷贝、势累加和 effective 输出拷贝。

| 路径 | before μs (IQR) | after μs (IQR) | 变化 |
|---|---:|---:|---:|
| RHF | 6.828649 (0.045861) | 6.983303 (0.063559) | +2.26% |
| UHF | 18.257091 (0.051408) | 18.683520 (0.104550) | +2.34% |
| ROHF | 18.239063 (0.056789) | 18.645258 (0.132023) | +2.23% |

这里测得的是约 2.3% 的局部开销，没有超过本计划 5% 的默认定位门槛，
不构成任何加速或完整 SCF 性能等价声明。新增的全绑定预检、view 描述符和
分离调用边界解释了这项成本；原 CopyInto 和加法顺序保持。

没有新增数值堆分配；临时输出 view 数量固定为局部通道数。外部库内存沿用
原合同，未测量本轮进程 RSS/完整 SCF 峰值。微基准二进制从 95,184 到
100,688 bytes（约 +5.8%，包含新的验证代码）；这不是完整应用大小或内存增量。
编译耗时及模板实例化统计尚未测量。

复现工程、冻结 before 二进制、最终 after 二进制、逐组日志、timings.json、
源码 hashes、focused legacy 测试与 XML 均在 `tmp/template-design/mean-field/`。
最终重建的 after 二进制 SHA256 与计时二进制相同。构建命令：

```sh
tools/dev-env.sh cmake --build tmp/scf/build-sdk --target mean_field_test -j 1
tools/dev-env.sh taskset -c 0 ctest --test-dir tmp/scf/build-sdk -R '^MeanField\.' --output-on-failure
tools/dev-env.sh cmake --build tmp/template-design/mean-field/build -j 1
tools/dev-env.sh taskset -c 0 tmp/template-design/mean-field/build/legacy_test
python3 tmp/template-design/mean-field/measure.py
```

S1/M1 的完整公开绑定与全部 C0 迁移仍未通过；此阶段记录不能替代最终验收。


## GHF / RKB 闭合增量

`DeterminantJKClosure` 将参考态 Wick 闭合与 physical term 分开。GHF 的
spatial 四 JK 通道已接入；DHF 对已完成物理组合的 J/K 调用通用 J−K 闭合，
RKB 的 Gaunt/Breit 系数、kernel、staging 和变分域保持。此处没有声称
Gaunt/Breit 的完整公共 Hamiltonian tuple / prepare 已迁移。

验证：格式化后 5/5 maintained MeanField 测试通过；3/3 既有 HF 回归通过，
包括复数全局 spin rotation 的 GHF（含 direct/incore 与 checkpoint）、
H₂ direct/incore DC/DCG/DCB，Li/Ne DHF，及 metric/电子支/预分配检查。
完整原 HF suite 和 stability/导数全矩阵未运行。

计时环境沿用 mu01 / Xeon Gold 6526Y / CPU0 / 单线程 / Clang21 Release；
64 维完整 complex 输出，GHF 使用 32 维 spatial JK，DHF 使用 64 维已装配 JK。
输入、加法与输出范围相同，预热 100、每组批量 20000，交替 7 组；
比较对象为本增量之前的 GHF/DHF Fock 回调，不是整个 SCF。

| 路径 | before μs (IQR) | after μs (IQR) | 变化 |
|---|---:|---:|---:|
| GHF | 29.897621 (0.036291) | 27.812419 (0.050971) | -6.97% |
| DHF | 25.616371 (0.072070) | 25.620158 (0.029618) | +0.01% |

GHF 避免按四个 strided spin block 分别复制 hcore，改为完整矩阵复制；
DHF 本例无实质变化。没有宣称端到端 SCF 加速。

对共同闭合实现的 RHF/UHF/ROHF 再次交替 7 组复核，比较其最初
迁移前二进制与本轮最终代码（相同 n=64 real 输出）：

| 路径 | 原始 before μs | 本轮 after μs | 累计变化 |
|---|---:|---:|---:|
| RHF | 6.839887 | 6.922412 | +1.21% |
| UHF | 18.238535 | 18.528246 | +1.59% |
| ROHF | 18.251100 | 18.532102 | +1.54% |

本例均未超过 5% 门槛。原始 2.3% 开销记录保留，上表是当前版本的新测量，
没有以平均值掩盖单项回退。所有组数据、IQR、命令、二进制与测试 XML 在
`tmp/template-design/spin-closure/`。可重放 `measure.py` 和
`measure_independent.py`，运行前需按该目录 CMake 工程重建对应消费者。
本轮仍无新数值 workspace；未测量完整进程峰值或模板编译耗时。

## NoSymmetry 实际分子组合入口

`Method<H,W,NoSymmetry>::Bind(h,mf)` 已连接原 SCF 驱动，支持 RHF、
ComplexRHF、UHF、ROHF、GHF。实 NR 一体项及用户一体项累加到实际 hcore；
显式常数进入同一能量泛函。Coulomb 系数同步进入势及响应，没有另建求解器。
核排斥在此新模型中必须由 `ClampedNucleiEnergy` 显式声明。

格式化并重建后，5 项 MeanField 与 3 项 Composition 测试全部通过：

- H₂ 上五种方法与原入口一致，结果在模型和方法销毁后仍可存活。
- 水分子外加 `0.2*S` 与标量 `0.125`，CDIIS 和实际发生轨道更新的 SOSCF
  得到解析的 `2.125 Eh` 位移；错误 AOFrame 在发布结果前拒绝。
- 一体项 0.7、Coulomb 0.8 的解析能量与密度响应一致，覆盖内部及 RHF
  spin-breaking/CoulombInto；旧模型 identity、NaN 和不支持的 SMH 系数拒绝。
- 编译期拒绝不匹配 W、未实现的对称性、无物种常数模型、未知 term、
  仅有元数据的 backend 和临时 H/backend。

共享 driver/NR helper 的最终变更后，还重建并通过既有 focused 回归
5/5（独立密度通道）及 3/3（GHF/DHF/metric），断言沿用原测试。

原生低层数值内存继续复用原 workspace；未新增完整矩阵缓存。
SDK 安装包含两个纯 C++ 示例，CLI 使用配置编译器、标准库 flags 和
native/GTO targets，构建身份也包含根目录 H/W/Method headers。
全部实验、安装前缀、CLI cache、日志及原始性能数据位于
`tmp/template-design/composition/`。

最终安装后的两个示例经 CLI 编译运行通过：H₂ 能量
`-1.116714325176 Eh`、梯度 `9.206e-16`；水分子自定义一体项示例得到
`2.000000000000 Eh` 位移。该示例不含测试中的额外 `0.125` 常数。

完整水分子/STO-3G RHF 单线程计时：冻结 B0 原入口与新 NoSymmetry 组合入口，
同一 mu01 CPU0 / Clang21 Release / libstdc++13 / MKL，每进程预热 4 次，
每组计时 20 次全新 SCF，before/after 交替 7 组：

| 入口 | 每次 SCF 中位数 μs | IQR μs |
|---|---:|---:|
| B0 原入口 | 8397.43005 | 11.9062 |
| 新组合入口 | 8338.21815 | 11.2416 |

比值为 0.99295，说明本例未见实质回退；不作为普遍加速结论。两者能量
`-74.96308295573901 Eh`、梯度 `5.995721925e-14`，每 20 次运行均为
200 次 exact Fock / 160 次迭代。最终重建 after 二进制与计时文件 SHA256
相同，原始 7 组数据和 before 头文件 B0 一致性证据保留在 benchmark/。

复现命令（从仓库根目录执行；CLI 安装前缀见该目录 install.log）：

```sh
tools/dev-env.sh cmake --build tmp/scf/build-sdk --target composition_test mean_field_test -j 1
tools/dev-env.sh taskset -c 0 ctest --test-dir tmp/scf/build-sdk -R '^(Composition|MeanField)\.' --no-tests=error --output-on-failure
tools/dev-env.sh taskset -c 0 tmp/template-design/composition/install/bin/autoqc run examples/scf_composition.cpp --cache-dir tmp/template-design/composition/cache --threads 1 --memory 128MiB --jobs 1
python3 tmp/template-design/composition/benchmark/measure.py
```

该增量当时仍限于 NoSymmetry、实 spatial 一体项和既有电子方法；完整 2C/4C
Hamiltonian 组合、非平凡对称性、NEO/PF/CASCI 尚未完成。非单位 Coulomb
系数的 SMH 明确拒绝。未运行完整 C0 矩阵、大规模体系、MPI/AD、RSS 或
模板编译成本测试；本记录不是完整 S1/M1 或后续阶段验收。

## SFX2C / native X2C 组合增量（2026-10-31）

`OneBody<Species,Model>` 现在携带实际 model 参数，空 NR model 仍不增加
描述符大小。SFX2C1e、X2C1e、X2CAMF 的局部 evaluator 直接调用原 provider
Into，并保留其实际 metric、decoupling、原子准备报告和资源 admission。
没有复制 X2C/AMF 数值算法，也没有新增整矩阵 staging。SFX2C 接入五种
spatial 方法；后两者接入 X2CHF 和 native 2C KRHF。

一个组合最多一个 decoupled metric provider，不能隐式组合两个模型的
metric，也不能混入另一个 NR 基础项。静态检查同时核对 representation 和
真实 provider callable，只有 metadata 的伪 provider 不会获得支持。
Coulomb 系数覆盖完整 native 势及密度响应；KR 回调现在同时支持 void 与
有返回值消费者，原 4C 路径也沿用该修正。没有把 KR 的所有 Hamiltonian
视为 2C；4C 物理项组合仍待迁移。

针对性检查包括：五种 spatial reference 的相同 S/hcore、能量和粒子数；
刻意裁掉一个 metric 方向的 He 算例保持 rank=1、物理粒子数与原入口能量，
且 retained overlap 明显不同于原 AO metric；
native X2C/AMF 的完整 spinor frame、能量、结果容量和原子准备计数；
H₂ 上 hcore 0.7 / Coulomb 0.8 的解析能量及复数密度响应；低预算、alias、
NaN 与 stale metric 参数拒绝。KR 的既有 4C DC 响应额外检查两种 callback
形式相同。独立 PySCF 冻结矩阵项保留 1e-8 门槛，先前测试误用 STO-3G `.1`
而非参考 `.0` 导致约 2.2e-8 偏差，已修正输入，首轮失败日志保留。

最终按仓库配置格式化并重建后，14/14 项 MeanField/Composition 测试通过，
其中包含启用 zquatev 的 native 2C 与既有 KRHF/4C 回调验证。

新安装示例 `examples/x2c_composition.cpp` 通过 CLI 编译运行，默认
X2CAMF/H₂ 得到 `-1.116712313670 Eh`、梯度 `7.164e-16`。

性能比较为本增量之前的已安装原生 policy 入口与当前组合入口，不是外部软件
或原始 B0 的全量比较。mu01 CPU0、单线程、Clang21.1.8 Release、GCC13
标准库、MKL2025 LP64、libomp；相同水/STO-3G `.0`、同几何和阈值。
每进程预热 4 次，NR/SFX2C 每组 16 次、X2C1e 每组 8 次完整新 SCF，交替 7 组。

| 模型 | before μs (IQR) | after μs (IQR) | 变化 | result bytes |
|---|---:|---:|---:|---:|
| NR | 8260.057375 (15.132750) | 8273.363312 (21.681312) | +0.161% | 3776 |
| SFX2C | 9768.770062 (27.064750) | 9767.841125 (16.335438) | -0.010% | 3776 |
| X2C1e | 22295.649375 (47.526500) | 22297.405875 (56.341250) | +0.008% | 17384 |

本例未见实质回退，没有宣称加速。before/after 的能量、Fock/迭代计数与
result bytes 相同，梯度分别约 `9.55e-11 / 1.17e-10 / 1.73e-9`。
result bytes 仅计结果对象合同内容量，不是进程或准备期峰值。未新增数值
矩阵 scratch；原 X2C/原子 HF/第三方库仍按既有合同分开计费。

复现数据和完整命令位于 `tmp/template-design/relativistic-composition/`：
测试 XML、安装/CLI 日志、前后两套 benchmark CMake cache、逐组日志、
timings.json 与源码/二进制 identity 均在此处。

```sh
tools/dev-env.sh cmake --build tmp/scf/build-sdk --target composition_test mean_field_test -j 1
tools/dev-env.sh taskset -c 0 ctest --test-dir tmp/scf/build-sdk -R '^(Composition|MeanField)\.' --no-tests=error --output-on-failure
python3 tmp/template-design/relativistic-composition/benchmark/measure.py
```

其他 X2C flavors、完整 4C/Hamiltonian term 组合、全部 C0 配套能力、非平凡
symmetry、NEO/PF/CASCI 仍未完成。未复测完整 C0、MPI/AD、大体系、进程峰值
或模板编译成本，不以本增量宣告 S1/M2 及完整项目达标。

## 4C 物理项组合增量（2026-10-31）

`scf/dirac_composition.hpp` 现在将独立 Dirac 一体项、Coulomb、Gaunt/Breit
及显式常数绑定到既有 DHF/4C KRHF。没有新建 SCF 循环；DHF 的原循环增加
模型输入，原入口走编译期默认分支，保留 staging、电子支、初猜、优化器及
能量后处理。KR 沿用原 RKB orbital policy 和 Kramers 策略。

`DiracModel<options>` 只定义一体模型及光速；二电子项单独出现在 H。
`CoulombApproximation::kOmitSSSS` 显式选择 SSSS omission。配置在编译期
确定 DC/DCG/DCB、RKB scale 和 full/omit，DHF backend 参数必须一致。
重复的同种二电子项在准备时求和；Coulomb 与磁项分别加权，原 RKB 表中的
small 分量因子、Gaunt 符号、Breit 缩放不变，不额外添加 Gaunt。
混合 Gaunt+Breit、混合 full/omit、缺失/重复 Dirac 基础项及不匹配 backend
均拒绝。新绑定同时检查真实 Run capability，不把类型标签当作数值支持。

格式化、重建后 **18/18** 项 MeanField/Composition 测试通过，包含之前的
NR/SFX2C/native 2C 回归，以及本增量：

- H₂ 的 DHF/KRHF × direct/incore × DC/DCG/DCB、DC omit，比较 metric、
  hcore、能量、粒子数、物理梯度、电子支占据、结果容量及 staging。
- Coulomb 0.8、Gaunt/Breit 0.35、一体项 0.7 的独立原算符线性组合检查：
  在实际密度上分别取得未加权 C 与 C+magnetic J/K，再重构 Fock、能量和
  密度响应。包含 full/omit；磁项非零，误差门槛为矩阵 1e-11、能量 1e-10。
- 非中心对称 HeH⁺ 上，DHF/KRHF 的 AH 与 CIAH 都实际执行 Newton 步及
  Hessian 调用，原入口与组合入口能量一致，最终梯度小于 1e-7。
- NaN、过期磁系数、低预算和 alias 拒绝；可预检失败保持输出/最近结果，
  失败数值分配释放后 live bytes 为零。DHF 响应同时支持 void/value 回调。
  模型 JK provider 仍须恰好消费一次数值回调；跳过回调却返回成功的伪 provider
  在发布结果前拒绝，保留此前最近结果。

`examples/dirac_composition.cpp` 已随 SDK 安装，通过 CLI 编译运行：
DCB/H₂ 能量 `-1.116712274448 Eh`，梯度 `5.820e-12`。

性能在 mu01 CPU0、单线程、Clang21.1.8 Release、libstdc++13、MKL2025
LP64/libomp 上比较上一增量安装的原生入口与本增量组合入口。输入均为
H₂ 1.4 Bohr、STO-3G `.1`、libcint direct/core 初猜；DHF staging 关闭。
每进程预热 4 次、每批 30 次完整新 SCF，before/after 交替 7 组：

| 路径 | before μs (IQR) | after μs (IQR) | 变化 | result bytes |
|---|---:|---:|---:|---:|
| NR 原入口对照 | 2604.973367 (3.600200) | 2609.546800 (14.613900) | +0.176% | 1800 |
| DC | 7039.682733 (24.011700) | 7049.494667 (18.900567) | +0.139% | 6728 |
| DCG | 11001.066600 (94.467033) | 10983.470933 (31.489100) | -0.160% | 6728 |
| DCB | 20754.896567 (33.670300) | 20753.522367 (93.194000) | -0.007% | 6728 |

表中采用最终 provider 消费检查完成后的重建与复测；此前版本的样本和二进制
另行保留在 benchmark/before-provider-guard，不混用版本支持结论。

本例未见实质回退；不是通用性能结论。每项前后能量、迭代/Fock 计数和
result bytes 一致；4C 每批均为 90 次迭代 / 120 次 exact Fock，梯度约
8.06e-12 / 2.19e-12 / 5.82e-12。result bytes 不代表准备峰值或进程 RSS。
新代码只增加固定元数据和准备期系数处理，不新增数值矩阵 scratch；第三方
分配沿用原合同。编译成本、进程峰值和代表性多线程尚未测量。

实际改动：`hamiltonian.hpp`、`scf/rkb.hpp`、`scf/dirac.hpp`、
`scf/dhf.hpp`、`scf/driver.hpp`、`scf/composition.hpp`，新增独立 4C
组合头文件；扩展既有 composition test，新增安装示例和必要 CMake 导出。
原 `RkbTermTable` 物理公式不变，权重在准备时施加；热 Compute 不增加显式分配。

复现安装、cache、日志、XML、前后 CMake cache、原始 7 组 JSON 与精确身份在
`tmp/template-design/dirac-composition/`：

```sh
tools/dev-env.sh cmake --build tmp/scf/build-sdk --target composition_test mean_field_test -j 1
tools/dev-env.sh taskset -c 0 ctest --test-dir tmp/scf/build-sdk -R '^(Composition|MeanField)\.' --no-tests=error --output-on-failure
python3 tmp/template-design/dirac-composition/benchmark/measure.py
```

新组合的 SMH sampler 暂明确拒绝；原生 C0 SMH 入口保留。新 Visscher 路径
只允许单位 Coulomb 系数，完整 checkpoint/stability/stable-opt/外部 provider
和其他配套能力迁移仍待验收。其他 X2C flavors、非平凡 symmetry、NEO/PF、
CASCI 和全量 C0/性能/编译门槛保持原目标，S1/M2 与整体 goal 尚未完成。

## 其余既定 X2C 模型与冻结快照（2026-10-31）

四种 SNSO、scalar/spinor SAP-X2C、MMF/MP 均接入原局部一体 evaluator 和
共享 SCF。没有复制解耦、屏蔽、原子 HF 或迭代数值算法。`std::cref` 允许
显式借用不可复制的已准备模型；OneBody/value 与借用形式都消费实际 provider。
新增的是 model 身份/frame/offset 协调，数值缓冲区继续由原 model/Mole 所有。

MMF 保留 `energy_corrected/energy_correction/variational_energy` 的原报告语义，
冻结偏移只加入一次；新的 MMF 组合只支持单位一体/Coulomb 系数。额外独立
`ScalarEnergy` 仍正确进入能量，不能再次加入同一 MMF 偏移。
另修正原 MMF 的常数来源假设：在旧 G2/G4 偏移之外，加入源 4C 总能量与
`Enuc + 0.5 Tr[D(h+F)]` 的差，因此新组合参考中的额外常数不会丢失。
该常数不进入 Fock/响应。MMF 的 Into 同时补齐 locality/conjugation、
Mole alias 和显式容量预检；预算错误在复制输出前拒绝。

MP 的 `BackTransformInto` 和 `X2CCorrActiveSpace` 共用结果身份解析：
原生入口仍用原 model/method 身份，组合入口核对实际冻结 MP provider 和
完整 H 身份。现有 MP 导出只接受单位一体/Coulomb、一次核排斥及无额外
非零常数/势的标准算符；其他组合明确拒绝，不丢项。此限制不表示这些算符
在物理上不可变换，后续完整 active exporter 仍须实现。

最终格式化并重建后 **21/21** 项 MeanField/Composition 测试通过，新增三组：

- 水/STO-3G `.0` 的四种 SNSO 与 scalar/spinor SAP：原入口与新入口 metric、
  hcore、能量和容量一致，屏蔽产生非零 p-shell 修正。覆盖 X2CHF/KRHF，
  scalar SAP 另测 RHF/GHF；其他 scalar 方法复用已验证的一体接入路径。
- H–F 的 MMF：独立 PySCF 冻结 DCB 能量在 1e-8 内；4C 额外常数 0.125
  被保留，再加独立 0.25 常数只计一次。保持原能量报告字段、两种 native
  reference；创建借用 H 不减少可用数值容量。源 model/H/method 销毁后
  返回结果仍可读；错误分子、缩放、低预算和 alias 拒绝且保留输出/最近结果。
- HeH⁺ 的 MP：原/新能量、C4=U C2、标准 X2Ccorr 的 h/g/Ecore 一致；
  一次原子准备报告不在每次 Run 重复计数，非零附加常数的导出明确拒绝。

另从原维护测试抽取 MMF 回归（断言不变，仅固定相同 `.0` 基组的绝对路径），
在最终安装 SDK 上重建并运行通过，覆盖 DC/DCG/DCB 三种 H–F 参考的独立
PySCF 能量和偏移。这保护原公式的既有结果，不替代全量 HF suite。

新安装示例 `examples/frozen_x2c_composition.cpp` 通过实际 SDK CLI 编译运行：
MP/H₂ `E=-1.116722449793 Eh`，X2Ccorr 为 2 电子、4 spinors。

性能比较前一增量已安装原生 policy 入口与本增量组合入口，同一 mu01 CPU0、
单线程、Clang21.1.8 Release、libstdc++13、MKL2025 LP64/libomp、libcint。
SAPS/SNSO 为水/STO-3G `.0`、contracted X2C；NR/MMF/MP 为 H₂ 1.4 Bohr、
STO-3G `.1`。每进程预热 4 次，每批 12 次完整新 SCF，交替 7 组；冻结模型
只准备一次，其准备时间单独计量，不混入重复 Run。

| 路径 | before μs (IQR) | after μs (IQR) | 变化 | result bytes |
|---|---:|---:|---:|---:|
| NR 原入口对照 | 2586.448167 (29.160500) | 2599.595417 (7.581083) | +0.508% | 1800 |
| SFX2CSAP | 8010.344000 (41.016417) | 8065.323583 (277.122250) | +0.686% | 3776 |
| SNSO row-dependent | 17921.781833 (30.171084) | 17930.528417 (36.011750) | +0.049% | 17384 |
| MMF | 885.400667 (3.524917) | 897.513250 (4.412750) | +1.368% | 2824 |
| MP | 882.944833 (5.930667) | 899.749250 (7.995416) | +1.903% | 2824 |

各项能量、Fock/迭代计数及结果容量一致，最终梯度均低于 1e-7。
冻结模型的小尺寸 metadata/frame/参数预检有可测成本，未超过默认 5% 定位门槛，
不宣称加速。原始不利样本保留：after 首组 SNSO 为 24092.69 μs，SAPS
的 IQR 也较大；表中按预注册中位数报告，没有删除样本。

准备期单独计时中位数 (IQR)：MMF before 725.577 (19.089) μs、after
728.129 (13.833) μs；MP before 10934.104 (21.295) μs、after
11014.890 (43.087) μs。MMF 计时不含另行完成的 4C 参考求解。
本例 MMF 持久 payload 1536 bytes，另保留 4C result 6728 bytes；MP payload
1024 bytes，另持有 Mole owner。它们共享同一资源来源，不能重复计作 backing
capacity。结果容量、payload 与进程峰值不同；本轮未测 RSS/完整峰值或编译成本。

改动集中在 `scf/composition.hpp`、`scf/iteration.hpp` 与现有
`x2csnso.hpp/x2csap.hpp/x2cmmf.hpp/x2cmp.hpp`，扩展原测试及一个 SDK 示例，
没有新生产文件/依赖。所有临时数据、安装、源/二进制身份及完整命令在
`tmp/template-design/x2c-flavor-composition/`。

```sh
tools/dev-env.sh cmake --build tmp/scf/build-sdk --target composition_test mean_field_test -j 1
tools/dev-env.sh taskset -c 0 ctest --test-dir tmp/scf/build-sdk -R '^(Composition|MeanField)\.' --no-tests=error --output-on-failure
python3 tmp/template-design/x2c-flavor-composition/benchmark/measure.py
```

当前既定 X2C 一体/冻结模型已有实际组合入口；完整 C0 的优化器、初猜、
checkpoint、stability/stable-opt、SMH/外部 provider 等全矩阵仍待迁移验收。
非平凡 symmetry、NEO/PF、CASCI、完整资源/编译/性能阶段门均保持原目标。
没有以本增量宣称 M2/M3 或整体 goal 完成。

## 2026-10-31：SMH 收敛策略接入 H/W 组合

本增量延续完整六文档目标，属于 M3 的一部分；不宣布 M3 或整体完成。
上一轮仅核对测试记录，没有实现推进；本轮完成以下接口、测试和安装验证。

`BoundElectronicSCF::RunWithSMH(options={},start_cycle=3)` 转发给同一个
backend 和临时借用 H 的模型。DHF 保留原 `RunWithSMH(options,start_cycle)`，
增加 model 重载供绑定入口使用，未复制 SCF 主循环或 Jacobi 数值算法。
NR/scalar/native X2C 从模型 `CoulombScale()`、RKB 从其 Coulomb coupling
取得系数。准备阶段将辅助 γᴶ/γᴷ 同时乘该系数；不增加模型字段、panel 或
hot-path 分配。移除了新 4C 组合及非单位 Coulomb 系数的原 SMH 拒绝门。

源码审计纠正了一个重要区别：`SMHSpatialModel` 使用论文的中心化学硬度
近似，并不采样真实 ERI。微迭代仍为 `F_anchor+M(D)-M(D_anchor)`；DCG/DCB
磁势留在 anchor，下一宏步重建完整带权物理磁响应。这不等同于精确
Gaunt/Breit Hessian，也没有改变物理 Hamiltonian、RKB 归一化、电子支或
Kramers 配对。最终能量与收敛判断继续由物理宏步给出。

### 本轮正确性与资源证据

Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，mu01 单线程。
格式化后，现有 CMake 的 **23/23** MeanField/Composition 测试通过；
从原 `hf_test.cpp` 提取的 **6/6** SMH 回归通过（仅替换绝对 basis 路径）。

- 新测试用独立中心核公式检查实/复数辅助 J/K 的 1、0.6、0、−0.4 系数，
  negative stride/conjugate、J/K flags、assign/accumulate；误差断言 2e−15。
  `BudgetAllocator` 确认 Compute 不新增受控分配，活跃 bytes 与原 `Bytes()`
  的动态部分一致；非有限系数及低预算拒绝，输出保持。
- HeH+ / sto-3g.1 的 RHF/ComplexRHF/UHF/ROHF/GHF、scalar X2C、native
  X2CHF/KRHF 组合均实际发生微旋转，物理能量与普通 Run 的最大差为
  2.22e−16 Eh，最终 Fock 最大差 2.16e−12。这里的 ROHF 是闭壳层嵌入，
  不能替代开壳层全矩阵验收。非法 options 和控制元数据预算耗尽均保留最近结果。
  PMR 元数据耗尽按现有接口抛 `std::bad_alloc`；数值预检使用 `ArrayError`。
- 独立权重测试使用一体 0.7、Coulomb 0.8、Gaunt/Breit 0.35 和常数 0.125；
  DCG/full、DCB/full、DCB/omit-SSSS 各有 DHF/KRHF。用原未缩放积分计划
  分别重建 Coulomb 与磁项，再独立组合物理 Fock/能量及响应，保留 staging。
- 原回归覆盖 OAO、native 2C 的非零虚部、RKB 微迭代电子海冻结与 KR，以及
  LiH 的 DHF/KR direct/incore 最终物理全域 JK 检查。

| 检查 | 最大绝对误差 | 归一化范数误差 |
|---|---:|---:|
| 原实 OAO 独立四指标参考 | 1.11e−16 | 1.78e−16 |
| 原复 OAO 独立四指标参考 | 1.12e−16 | 1.78e−16 |
| 新带权 DCG/DCB 物理 Fock（六组合上界） | 4.44e−16 | 1.68e−16 |
| 原 8 维 RKB micro（DHF/KR 上界） | 2.75e−15 | 5.43e−15 |
| 原 LiH 4C direct/incore 物理 Fock（四组合上界） | 7.99e−15 | 9.79e−16 |

新带权 4C 能量回算误差不超过 8.9e−16 Eh，最终 gradient 不超过 1.36e−11。
8 维 RKB 独立参考中 micro `Bytes()/PreparationBytes()` 分别为 DHF
13992/14360、KR 14096/14464 bytes；后者已包含前者，不能相加。这不包括
借用的中心模型、调用方状态或第三方 BLAS/LAPACK 内存，也不是进程峰值。
缩放准备不改变上述数值存储规模。完整 RSS/backing/第三方峰值未测。

首轮新增低预算测试错误地期待 `ArrayError`，实际为 PMR 的 `std::bad_alloc`；
已修正测试的接口预期。失败日志保留为 `first-test.log/first-results.xml`，
最终通过日志和 XML 独立保存，没有修改数值精度来过测。

### 本轮端到端对照

比较迁移前的 `x2c-flavor-composition/install` 原生 SMH 与当前 H/W 绑定入口，
不是完整 B0 性能验收，也不是与无 SMH 的算法加速比。固定 Xeon Gold 6526Y、
CPU0、单线程、Release，HeH+ / sto-3g.1 / 1.4 Bohr，core guess，单位物理系数，
SMH(max_iterations=3,start=0)，DCB/DHF 两段 Coulomb 预迭代。
每个样本预热 4 次、批量 12 次完整 SCF，before/after 交替 7 组，包含准备与
执行，排除 Mole 构造。下表为中位数 (IQR)，单位 μs。

| 模式 | 原生 before | 绑定 after | 变化 | 结果 bytes |
|---|---:|---:|---:|---:|
| NR/RHF | 2690.647417 (27.871666) | 2710.988917 (29.887916) | +0.756% | 1800 |
| X2C1e/X2CHF | 4334.959417 (28.680834) | 4374.696083 (19.645583) | +0.917% | 2824 |
| DCB/DHF | 21297.244500 (39.104666) | 21345.645083 (263.001250) | +0.227% | 6728 |

能量、物理 Fock 调用数、微迭代/旋转次数、宏迭代次数和结果容量一致；没有超过本计划
默认 5% 定位门槛，不宣称模板化加速。DCB after 的离散度更大，所有不利样本
保留在原始日志。12 次的 Fock/micro/iteration 计数在 JSON 中按批量总数记录。

安装后 CLI 成功编译并运行 `examples/dirac_composition.cpp` 的真实绑定 SMH：
`DCB E=-1.116712274448 Eh, gradient=6.040e−12`。生产改动仅涉及
`scf/composition.hpp/dirac_composition.hpp/driver.hpp/dhf.hpp/smh.hpp`，
扩展原 composition 测试与 DCB 示例，无新生产文件或依赖。修改的七个维护用 C++
文件均按仓库配置 clang-format，最后 dry-run 通过；之后相关构建/测试通过。
未运行 clangd/clang-tidy、Git 或集群任务。

复现入口及原始证据均在 `tmp/template-design/smh-composition/`：

```sh
bash tmp/template-design/smh-composition/reproduce.sh
```

尚未复测 MMF/MP/SAP/SNSO 的完整 SMH 矩阵、困难开壳层和第三方收敛后端；
完整 C0 的 stability/stable-opt、初猜/checkpoint 等公共能力迁移仍在进行。
S1–S7、NEO/PF、CASCI 和最终资源/编译/性能阶段门保持原要求，不能据此
将其记为完成。

## 2026-10-31：内部 Stability/StableOPT 与模型常数能量

本增量继续 M3 公共能力迁移。`BoundElectronicSCF` 新增
`Stability(options={})`、`StableOPT(options={})`，直接把实际 H 模型交给原有
backend。复用原 `WithSCFPhysicalResponse`、轨道图、矩阵自由 Hessian、
Davidson、回溯及 accepted-state 循环，未新增稳定性算法或数值 owner。
需包含 `scf/newton.hpp`；无最近结果、H/方法身份不符或参数已改变时拒绝。

修复了源码审计发现的实际错误：两个稳定性重启能量函数都固定加
`NuclearRepulsion`，会漏掉组合 H 的常数，也会给没有 ClampedNucleiEnergy 的
H 添加未请求的项。新增一个无分配的 `SCFClassicalEnergy(molecule,model)` 查询，
NR/2C 与 4C 宏迭代和两种重启路径共用它。无装饰原生模型仍按原约定加核排斥；
MMF/Visscher 等 energy-only 修正仍留在 `VariationalEnergy()` 的既有边界外。

### 独立数值和失败行为

固定 Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，mu01 单线程。
格式化后 **25/25** MeanField/Composition 测试通过，原有稳定性提取回归
**4/4** 通过。提取测试仅将默认 basis 路径写成对应的绝对 sto-3g.1 路径；
覆盖内部分析、旧快照、稳定化、显式 RHF→UHF、拒绝/异常恢复和稳定源不启动目标。

- 新组合比较 NR RHF/ComplexRHF/UHF/ROHF/GHF、scalar X2C、native X2CHF/KR
  的原生/组合内部稳定性；另有真正三电子 HeH 的开壳层 ROHF。
- 带独立系数的 DC/full、DCG/full、DCB/full、DCB/omit-SSSS 各检查 DHF/KR 内部分析
  和 `StableOPT(max_cycles=0)`；一体 0.7、Coulomb 0.8、磁项 0.35、常数 0.125。
  它们不是不稳定 KR/4C 实际稳定化循环的完整验收。
- H2 / sto-3g.0 / 2.5 Å 的 UHF 驻点使用一体 0.7、Coulomb 0.8、常数 ±3.25，
  分别包含或省略 ClampedNucleiEnergy。四组合均能接受负曲率下降，内置
  StableOPT 随后到达更低、收敛且未发现内部不稳定的解；旧密度逐元素保持。
- 同一 H 的 RHF spin-breaking 下降诊断也用完整独立 s1 ERI 全域求和回算。
  UHF/RHF 试探能量及稳定化最终能量通过 1e−10 Eh 绝对误差阈值。
- 无结果、非法 nroots、改变 ScalarEnergy 的 stale identity 和资源耗尽均拒绝；
  预算失败归还已准备 scratch，保持最近结果。数值预检报 ArrayError::kWorkspace，
  PMR/allocator 耗尽可报 std::bad_alloc，未将二者伪装成单一错误类型。

独立有限差分不调用生产索引/旋转/Hessian：直接对两组占据列做 sin/cos 旋转，
从完整 ERI 算 E(alpha,beta)，构造 2×2 二阶差分矩阵并解析求最低根。
四个常数组合的解析响应根均为 −0.8266647636；原始全部步长结果保留：

| 旋转步长 | 四组合最大绝对根误差 | 对应归一化误差（除以根绝对值） |
|---|---:|---:|
| 1e−2 | 1.18e−4 | 1.43e−4 |
| 1e−3 | 1.19e−6 | 1.44e−6 |
| 1e−4 | 5.62e−7 | 6.80e−7 |

按冻结策略，最终步长达到 `max(1e−7,1e−6*abs(root))` 的误差阈值；较大步长
的截断误差和最小步长的舍入影响均公开，没有改变精度或删掉不利步长。
GoogleTest/CTest 对成功输出有 1024-byte 截断，因此额外保存该单项的完整
`oracle.log`，不是从截断 XML 推断所有步长已记录。

用相同源码分别链接本增量前后的 SDK 得到常数错误的直接反例：

| H2，无核排斥，常数 −3.25 | before | after |
|---|---:|---:|
| 原驻点能量 / Eh | −3.841662129000403 | −3.841662129000403 |
| 最低根 | −0.8266647635796 | −0.8266647635796 |
| 接受下降步 | false | true |
| 报告能量 / Eh | −3.841662129000403（保留原点） | −3.857728577845862 |

### 本地性能与安装

before 是 `smh-composition/install` 的原生 Stability，after 是当前真正的
H/W 绑定 Stability，均在相同单位系数的 HeH+ / sto-3g.1 / 1.4 Bohr 上分析。
普通 SCF 在计时外先收敛；计时包含每次响应、metadata、workspace 准备和分析，
不是只计裸 Hv。Xeon Gold 6526Y / CPU0 / 单线程 / Clang21 Release；
预热 4、每样本批量 12、交替 7 组，报告中位数 (IQR)，单位 μs。

| 内部稳定性路径 | before | after | 变化 | 返回结果计费 bytes |
|---|---:|---:|---:|---:|
| NR/UHF | 640.988000 (3.339166) | 649.034250 (8.585250) | +1.255% | 2504 |
| X2C1e/X2CHF | 732.905833 (7.396833) | 742.133417 (6.552333) | +1.259% | 3848 |
| DCB/DHF | 17796.535583 (46.754333) | 17789.051167 (59.019833) | −0.042% | 9288 |

各组参考能量、最低根、Hv/试探次数及返回容量一致；12 次批量 Hv 调用数
分别为 36、60、96，稳定点无下降试探。未超过本计划默认 5% 定位门槛，
不宣称模板化加速。DCB 的差异小于离散度；所有原始样本保留。
返回计费为 reference.Bytes()、外层对象扣除重复 reference 描述符，以及两张
返回 C/D buffer 的逻辑容量；不含共享 Mole owner、响应/特征求解 scratch、
allocator backing 或第三方内存。准备期本来就会分配，不能称整个 Stability
零 malloc。本增量没有增加热 Hv 上游分配；完整 RSS/峰值/编译成本未测。

安装后 CLI 编译并运行更新的 `examples/scf_composition.cpp`，实际调用
Run/Stability/StableOPT，输出 `E=-1.116714325176 Eh`、内部曲率 `4.514722`。
生产改动为原 `composition.hpp/iteration.hpp/driver.hpp/dhf.hpp/newton.hpp`，
加原测试/示例和文档；无新生产文件、依赖或 solver。七个修改的维护用 C++
文件已格式化，格式化后的构建/测试通过；最终 dry-run 通过。未运行
Git、clangd/clang-tidy、Slurm 或第三方重编译。

所有源码/安装身份、完整日志、XML、计时 JSON、反例和命令保存在
`tmp/template-design/stability-composition/`，复现入口：

```sh
bash tmp/template-design/stability-composition/reproduce.sh
```

仍需迁移新绑定对象之间的显式外部方法释放（RHF→UHF、UHF→GHF、real→complex、
KR→general spinor），及 C0 全量初猜/checkpoint、原子/导出和可选后端矩阵。
非平凡对称性、NEO/PF、CASCI、完整编译/资源/性能门槛仍未完成；本增量不代表
M3 或完整六文档目标达标。

## 2026-10-31：显式跨方法稳定化的 H/W 绑定

新增 `from.Stability(to)` / `from.StableOPT(to)`，其中两边都是 Method 绑定，
支持 RHF→UHF、UHF→GHF、RHF→ComplexRHF、ROHF→UHF、KR→X2CHF/DHF。
默认重载选择相应通道，显式 options 仍按原契约检查，不覆盖错误通道。
原生 RHF→UHF 增加与既有 spin-breaking 诊断相同的显式目标分析重载。

审计发现原外部接口只接受一个模型，并在 KR→DHF 时把旧 Dirac 装饰器折叠为
backend 的固有 physical 配置。它不能直接表达新组合的源/目标闭合和完整权重。
现以 `SCFReferenceModels` 在同步调用期间借用两侧模型；中性 identity（用相同
空 method seed）必须相等，之后仍检查实际 Mole、frame、占据及方法条件。
不同 H 对象可具有相同 identity，物理不同的 H 不能借此释放。

原 EmbedReference 转换核、物理 response、Davidson、回溯及 StableOPT 循环
保持复用：源侧分析取 source model，目标侧重 SCF/内部分析取 target model。
KR→DHF 的新组合保留带权模型；旧原生调用继续从 DHF 类型取得 physical。
没有为转换伪造 identity，也没有为了绕过检查先克隆一个旧参考。
转换结果原本就需要独立数值表示，仍使用已有拥有结果的实现。

### 实际验证

固定工具链 Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，
mu01、CPU0、单线程。格式化后 **27/27** MeanField/Composition 测试通过，
**9/9** 原有提取回归通过；未提交集群作业或重编译第三方库。

| 新绑定检查 | 实际范围与结果 |
|---|---|
| RHF→UHF | 一体0.7、Coulomb0.8、常数±3.25，有/无核排斥四组合；实际下降和目标稳定化，能量由独立完整 s1 ERI 求和回算，阈值1e−10 Eh |
| UHF→GHF | 拉伸 H2，独立 α/β 嵌入 spin-stacked；D 逐元素误差阈值1e−13，实际接受并收敛到低于原点0.1 Eh以上的状态，gradient<1e−7 |
| ROHF→UHF | 三电子 HeH；同一 H 的源/目标 identity、参考能量和显式释放调用，源共享轨道结果保留 |
| RHF→ComplexRHF | HeH+ 稳定源，正确 imaginary 通道、不隐式发布空目标；真正负模路径由旧 H4 回归和新绑定端到端计时覆盖 |
| KR→X2CHF | 拉伸 H2，一体0.7、Coulomb0.8、常数−3.25；完整矩阵复制逐元素相等，实际释放到更低且收敛的 general spinor 解 |
| KR→DHF | DC/DCG/DCB，磁项0.35（有磁项时），其余同上；保留 RKB frame/正能轨道规则，目标 identity 包含完整 H，实际稳定化 |
| 拒绝/所有权 | 不同 H（包括只改常数）、异分子、错误通道和目标预算耗尽；源快照和最后已接受目标保留，空目标不被伪发布，失败后受控容量归还 |

新 KR 释放检查的 D/F 复制使用逐元素相等断言；RHF→UHF 最终能量与同 H 的
内部 UHF StableOPT 在1e−10 Eh内一致。目标接受后只更新目标，源最近结果不变；
旧拥有结果继续独立存活，拒绝/异常保留最后已接受状态，不承诺整段优化回滚。
目标1 MB预算被保留至剩余1024 bytes时，分析/稳定化均抛 std::bad_alloc，
恢复后仍剩1024 bytes，目标保持无最近结果。

原9项回归从 `hf_test.cpp` 提取，仅替换对应 basis 绝对路径；包括 RHF→complex
的独立既定负根 −0.001963630145774、最终 H4 能量 −1.401098906928518 Eh，
以及 RHF→UHF、UHF→GHF、ROHF释放、秩亏/嵌入、源/目标状态恢复。
KR原回归还覆盖点核与 Gaussian 有限核、近/远 H2、native 2C、DC/DCG/DCB，
近端不启动稳定目标，远端实际接受下降；不等同于重元素或困难体系完整验收。

### 端到端对照

before 为 `stability-composition/install` 的旧原生 provider 入口，after 为当前
实际成对绑定入口。计时包括每次源 SCF、外部下降和目标重新收敛，排除 Mole
构造；表中 Fock/Hv/cycle 计数是 StableOPT 报告的计数，不包括另行启动的源
普通 SCF 调用。源固定 core guess；目标显式接收下降密度，不使用独立初猜。
两边固定 max_cycles128、能量1e−12、gradient/density1e−9；H4源使用同一
CIAH，imaginary eigenspace设置32列。

Xeon Gold6526Y / CPU0 / 单线程 / Clang21 Release；预热4、批量12、交替7组，
单位μs，中位数(IQR)。KR/DHF均完整单位系数DCB；RHF的H也为单位NR+核排斥。

| 模式 | before | after | 变化 | 最终 result bytes |
|---|---:|---:|---:|---:|
| RHF→UHF，H2/sto-3g.0/2.5Å | 6490.285250 (35.462666) | 6500.198167 (59.538500) | +0.153% | 1864 |
| KR→DCB DHF，同一H2 | 78551.499083 (66.669000) | 78558.366917 (2377.714584) | +0.009% | 6728 |
| RHF→ComplexRHF，方形H4/sto-3g.1/边长2.5Å | 7910.361667 (9.426584) | 7918.662750 (22.471417) | +0.105% | 2824 |

最终能量、Fock/Hv/cycle计数和容量一致，能量比较阈值1e−10 Eh，gradient<1e−7。
每批12次 StableOPT 的 Fock/Hv/cycle 分别为120/96/12、144/240/12、156/324/12。
最终能量分别为 −0.933867203132951、−0.933893634479231、−1.401098906928518 Eh。
没有稳定实质回退证据，也不宣称模板化加速。KR after 首组80839.724167μs且
IQR较大，原始不利样本全部保留，没有以其他项平均收益掩盖它。

模型对只有借用引用，signature查询和转发不新增数值buffer；准备和嵌入仍有
原本的显式分配，不能宣称整个 workflow 零malloc。结果bytes沿用已有SCF
计费接口，不是全工作流峰值；未测进程RSS/backing/第三方峰值或编译成本。
所有性能结论限于上述小例和计时范围，不替代完整B0性能验收。

更新的安装后 `scf_composition.cpp` 通过 CLI 编译/运行，实际调用
Run、内部Stability及显式UHF目标StableOPT，输出 −1.116714325176 Eh 和内部
曲率4.514722；平衡H2外部稳定，保留未执行目标的原有行为。

生产修改集中于 `composition.hpp/iteration.hpp/driver.hpp/newton.hpp` 及原
`rhf.hpp/uhf.hpp/ghf.hpp` 嵌入函数，扩展原测试和单文件示例，无新生产文件。
九个修改的维护用C++文件已按仓库配置格式化，格式化后构建/测试通过，最终
format dry-run通过；未运行Git、clangd/clang-tidy。全部源码/安装/二进制身份、
原始XML/日志/JSON与命令在 `tmp/template-design/external-stability/`：

```sh
bash tmp/template-design/external-stability/reproduce.sh
```

这完成本轮显式外部绑定接入，不宣称全部C0或M3完成。各X2C flavor、全部
初猜/checkpoint、原子/导出及可选收敛后端的完整组合矩阵仍需验收；S1–S7、
NEO/PF、CASCI及最终资源/编译/性能阶段门保留原目标。

## 2026-10-31：初猜、checkpoint 与 restart 的 H/W 绑定

`BoundElectronicSCF` 接入原 backend 的初猜、显式密度和 restart 准备接口。
`WithInitialGuess`、`WithInitialDensity`、`WithRestart` 返回轻量绑定副本，
仍修改同一个被借用的 backend，不复制拥有的数值结果。轨道源和 restart
使用 C++23 requires 检查所需能力及 scalar 可转换性，拒绝错误类型和
complex→real 的隐式丢弃。实际 frame、占据、身份、预算验证沿用原实现。

新增只读 `Molecule/Frame/Identity/Channels/HasEnergyCorrection` 查询；Frame
由当前 Hamiltonian 的 `FrameFor` 取得，fresh KR 在 Run 之前也能选择 native
2C 或具有指定光速的 RKB，不能误用上一次 Run 留下的 frame。查询不执行 SCF
或文件操作。`LoadSCFCheckpoint(bound, path)` 和 `LoadSCFOrbitals(bound, path)`
与原生入口共用 `SCFRestart`；保存仍显式接收已有结果。

### 修复 corrected native checkpoint

审计发现旧实现把所有 energy_corrected 结果限定为 RKB，导致合法 native 2C
MMF 不能保存；原 LoadSCFCheckpoint 又只从 HasVisscherCorrection 判断修正。
现在依据模型实际 EnergyOffset（含 optional 空值语义）或原方法 Visscher
开关判断修正模式，保持原始 provider、identity 和修正，不丢弃常数。

| schema | 实际布局 | 数据集数量 | 本轮行为 |
|---|---|---:|---|
| 1 | 未修正 native / spin-stacked | 12 | 保持原格式和读取 |
| 2 | 未修正 RKB | 13 | 保持原格式和读取 |
| 3 | 修正 RKB，含 Visscher | 14 | 保持原格式和读取 |
| 4 | 修正 native / spin-stacked，含 MMF | 14 | 显式 frame 和 energy correction |

schema 4 使用已有两个可选数组：frame 的3个double和correction的2个double，
不增加新存储框架。发现式读取验证合法 layout、representation、scale=1、
完整 frame identity/dimension；精确 restart 还要求当前 Hamiltonian identity
及修正模式匹配。保存、读取和 restart 不会序列化或重建任意自定义 provider；
MMF 的原准备模型仍须由调用方保留，并在 Run 中重新构建物理 Fock/修正能量。
跨 basis 或 Hamiltonian 的轨道投影是独立初猜操作，不能冒充精确 restart。

### 实际验证

Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，mu01、CPU0、
单线程。五个修改的维护用 C++ 文件已按项目配置格式化，重新构建后
**31/31** MeanField/Composition 测试、**9/9** 原有 checkpoint/投影回归通过。
新增四个维护测试中的模板实例覆盖：

| 检查 | 实际范围 |
|---|---|
| builtin 初猜与显式 D | HeH+：RHF/ComplexRHF/UHF/ROHF/GHF、X2CHF/KR；MINAO/atom/Hückel/modified Hückel/SAP/core，最终 E 与相同 H 的 core 解在1e−10 Eh内，gradient<1e−7；错误 frame/kind 拒绝且最近结果保留 |
| interrupted checkpoint | 上述参考及 DHF/KR RKB；一体0.7、Coulomb0.8、常数0.125，4C 使用 c=90、Breit0.35；max_cycles=1 后精确 restart 和轨道初猜，删除文件、销毁读取快照后仍可 Run；错误 H 被拒绝 |
| 跨 basis/H 投影 | H2 sto-3g.1→6-31g.1，并改变一体和 Coulomb；直接源轨道及文件发现式轨道均收敛到目标参考 E（1e−10 Eh），电子数2；精确 restart 拒绝不同 basis |
| MMF 修正与所有权 | X2CHF/KR native2C；直接读取 header 证明 schema4，检查 C/frame、total/variational E（1e−10 Eh）、correction（1e−13 Eh）；文件删除后精确 restart/投影继续可用 |
| 编译期边界 | 无所需能力的 int、complex→real guess/restart 被拒绝，合法 SCFResult/SCFRestart 被接受 |

原九项回归从原 hf_test.cpp 提取，测试体仅替换 basis 绝对路径；覆盖普通/
Dirac/SFX2C、显式保存 session、轨道拥有源 Mole、complex phase、spin-stacked/
RKB 发现，以及 fresh KR 不同 Hamiltonian 的 frame。旧 SDK 单独生成的真实
schema3文件由新SDK读取并成功重启，E=−1.116727630132203 Eh；此检查没有用
新实现自行写入旧版本来替代兼容性证据。同一 MMF 原生探针 before 保存报
ArrayError code6，after 保存/读取/restart 成功，E=−1.116727630159060 Eh，
correction=1.236621928921e−6 Eh。

安装后的 `scf_composition.cpp` 仍在无参数时只计算；显式传输出目录才保存、
读取并 restart，CLI 实际运行 E=−1.116714325176 Eh。测试临时目录来自 CMake
的当前 binary dir，本次全部数据留在 tmp，无生产代码隐式 I/O。

### 重启流程 before/after

before 为 external-stability/install 旧原生入口，after 为本轮绑定入口。
固定 H2/sto-3g.1/1.4Bohr、64MB，单位NR/DCB，CPU0、单线程、Clang21 Release。
源 Run 和保存不计时；计时 LoadSCFCheckpoint（32byte IO workspace）、
WithRestart、完整物理 Run。预热4次、每组12次、交替7组；I/O 为 warm page
cache，不代表冷盘带宽。单位μs，中位数(IQR)：

| 模式 | before | after | 中位变化 | 最终结果bytes |
|---|---:|---:|---:|---:|
| NR/RHF | 4418.102083 (85.218917) | 4438.323833 (102.879500) | +0.458% | 1800 |
| DCB/DHF | 22809.861917 (137.533750) | 22798.626167 (62.320250) | −0.049% | 6728 |

两边 E/gradient、每批 Fock/cycle 和结果容量一致：NR为36/24，DCB为48/24；
最终 E 分别−1.116714325175751、−1.116712274448274 Eh。原始不利样本全部保留
（例如NR after4535.686667μs）。这两个小例未见>5%实质回退，不宣称加速。
轻量查询和转发没有新增数值 buffer，restart/投影继续使用原显式分配；不能
把整个 workflow 称为零malloc。result bytes不是总峰值，未测进程RSS、HDF5
cache/BLAS等第三方峰值或编译成本。

源码、安装包、二进制身份，XML、原始日志、计时JSON及复现脚本均留在
`tmp/template-design/restart-composition/`：

```sh
bash tmp/template-design/restart-composition/reproduce.sh
```

生产改动为 composition.hpp/checkpoint.hpp/iteration.hpp，扩展同一维护测试、
CMake测试目录宏和既有示例；无新生产文件或依赖。不运行Git、clangd/tidy、
集群作业或重编译第三方。本轮未运行全部C0、MPI/AD、大体系或完整初猜与
Hamiltonian笛卡尔积。原子/UNO/standalone JK、可选优化后端及完整迁移矩阵
仍需逐项验收，非平凡Symmetry、NEO/PF、CASCI和最终阶段门仍属原完整目标。

## 2026-10-31：自定义 JK provider 与独立轨道工具

`BoundElectronicSCF` 新增 `RunWithJK(prepare)` 和
`RunWithOptimizer(optimizer,prepare)`，转发至已有 driver。此前 DHF 同时提供
model 和 prepare 会被 static_assert 拒绝，且派发顺序优先使用 model 内置 JK。
现在显式 provider 优先，收到同一个完整带权模型；无 provider 的原路径保持。
KR 补充 optimizer/model/prepare 重载，仍用原 HartreeFock 循环和轨道策略。

NR/native2C/KR 保留六参数 prepare；DHF 保留第4个 physical model 参数，组合
调用时传实际 model，原生调用仍传原 RkbHamiltonian。空间/native2C 的 provider
返回未缩放 Coulomb，原闭合施加系数一次；RKB provider 返回带实际 Coulomb/
Gaunt/Breit 系数和 staging 约定的完整物理 J/K。provider 是同一科学算符的
精确执行替换，不授权静默 RI/CD；不引入任意近似 provider 的身份或持久化协议。
prepare 必须同步且恰好成功调用 consume 一次，不能保留 workspace/views。

独立 `WithJK/GetJKInto` 已经支持显式 operator/frame、多 RHS、general complex
密度、J/K 开关和 assign/accumulate，本轮保留它们，不增加重复的 owning wrapper。
UNO 已直接消费 SCFResult，无需另一套绑定或 driver；新测试证明组合结果可以
进入原后处理。原子函数虽独立于 driver，但目前各自的 NR/RKB 原子模型仍需
审计/迁移，不能把这些接口的存在视为任意组合原子 Hamiltonian 已完成。

### 验证与实现边界

固定 Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，mu01、
CPU0、单线程。六个修改的维护用 C++ 文件格式化并重新构建后，**70/70** 测试
通过：33 MeanField/Composition、12 JK、25 UNO/投影/原子子空间；另有
**2/2** 从原 hf_test.cpp 提取的自定义 provider 回归通过（仅 basis 查询替换为
本地显式文件，临时源码格式化）。没有重编译第三方或提交集群任务。

| 新检查 | 实际内容 |
|---|---|
| 13个参考/模型组合 | HeH+ sto-3g.1：五种NR参考、X2CHF/KR native2C、DHF/KR各DC/DCG/DCB；core0.7、Coulomb0.8、磁项0.35、常数0.125；custom direct provider 与相同 H 的默认入口 E差≤1e−10 Eh，gradient<1e−7，完整 frame/identity 相同 |
| 两种实际优化器 | 每个组合通过同一 provider 执行 CIAH 和显式 TRAH，检查 newton_steps>0、最终 E/gradient；DHF 的 LLLL/SSLL/SSSS 均有真实 provider 调用 |
| 失败和所有权 | wrong frame、漏调/重复 consume、完成后抛异常，最近已接受结果及受控容量保留；资源保留至仅余1024bytes时拒绝，失败后容量仍为1024bytes，释放后恢复 |
| UNO | 三电子 HeH 的 UHF/ROHF 组合；源 Mole/H/backend/result 销毁后，独立全域循环验证 CᵀSC=I、C n Cᵀ=Dα+Dβ、spin density=Dα−Dβ、电子数3及完整 SourceIdentity，阈值1e−10 |
| 原有路径 | 两项原回归覆盖四种NR driver 和 DC/DCG/DCB staging/优化器；维护 JK/UNO 测试保护 SOMF、complex/stride、独立稠密 oracle、资源失败和退化子空间等原有行为 |

首次自动 TRAH 检查有真实失败：小体系在切换前收敛，newton_steps为0。保留
失败日志，测试改为显式 TRAH，未删除实际执行断言、改变精度或物理模型。
首轮还发现 jk_test 使用生成 basis catalog 却未链接 SDK；将该SDK测试登记在原SDK分支并链接
autoqc::sdk，SDK关闭时不登记依赖目录的测试；该配置本轮未实际构建。

嵌套 generic JK callback 触发 Clang21 前端在旧 local BuildFock 的依赖
decltype 字段处崩溃。将同一 adapter 移为 HartreeFock 私有类模板，保留两个
借用引用和 EnergyOffset 语义，之后完整构建/测试通过。原回溯和预处理源码
留在本轮 tmp 目录；未更换编译器或降低回调覆盖。原 MMF 修正路径也由上述
组合测试保护。

### 本地端到端对照

before 为 restart-composition/install 的原生自定义 provider，after 为当前
绑定入口。两边使用同一 benchmark.cpp、相同 H2/sto-3g.1/1.4Bohr、单位NR/DCB、
64MB、core guess、能量1e−12及gradient/density1e−9。计时包括每次 direct JK
准备和完整新 SCF，排除 Mole 构造；无 Coulomb staging。预热4次、每组12次、
交替7组，CPU0单线程。单位μs，中位数(IQR)：

| 模式 | before | after | 中位变化 | 结果bytes |
|---|---:|---:|---:|---:|
| RHF/custom direct | 2621.525250 (11.675500) | 2629.419833 (14.065334) | +0.301% | 1800 |
| DCB/custom direct | 55435.295750 (71.044666) | 55405.332667 (106.766500) | −0.054% | 6728 |

全部样本的 E、Fock/cycle 计数和容量一致；每批分别36/24、48/36，E分别为
−1.116714325175751、−1.116712274448273 Eh。原始不利样本保留，没有>5%实质
运行回退证据，不宣称模板化加速。转发与 ModelFock 只借用已有数据，没有新增
数值 buffer；原准备/求解仍有显式分配，第三方内存另计。未测总工作流峰值、
RSS或第三方峰值，不把result bytes当作峰值或零malloc证据。

安装后 scf_composition.cpp 经实际 CLI 编译/运行，普通/custom direct 都输出
−1.116714325176 Eh。Ninja日志记录该示例编译24.849s、链接0.331s（不含CMake
配置）；维护测试TU最终重编译251.177s，包含上述13组合及原有大型矩阵。
这些是本轮绝对成本，不是相同功能的前后编译比较。模板实例化/完整编译成本
优化阶段门仍未完成，不能根据运行性能推断编译性能。

四个生产头文件 composition.hpp/driver.hpp/dhf.hpp/krhf.hpp，以及原测试、
CMake依赖、既有示例和文档有修改；无新生产文件或数值算法。格式化、安装匹配
及二进制身份记录在 `tmp/template-design/jk-provider-composition/`，复现：

```sh
bash tmp/template-design/jk-provider-composition/reproduce.sh
```

未运行全部C0、MPI/AD、大体系或可选优化器后端；未执行Git、clangd/tidy。
本轮只完成这项M3接入，原子模型、全部配套能力矩阵、Symmetry、NEO/PF、CASCI
与完整阶段门继续保留原目标，不宣称M3或整个goal完成。

## 2026-10-31：球平均原子参考的 Hamiltonian 组合

`MakeAtomicReference`、`MakeAtomicDiracReference` 和显式资源的
`WithAtomicDiracReference` 新增 H 重载，共用原 AtomicHFOrbitals 径向引擎。
NR core、Coulomb 系数、经典常数和 energy-only offset 来自实际 H；RKB 的
light speed、SSSS、Coulomb/Gaunt/Breit 来自同一组合，经原 RkbJKPlan 施加
权重一次。owning result identity 在原原子定义/配置 identity 上加入完整 H。
旧默认/token 入口、旧身份和占据表保留；初猜与 AMF 仍各自独立准备原子参考。

球平均参考保留原分数占据语义，不被重新标为 Slater determinant。
新增 H 准备时检查实际 S/hcore 的 Schur 径向块：同一 l 或 (l,j,kappa) 的
各磁分量相同，跨扇区为零；检查在原 metric 均衡后使用
`1e−11*max(1,|actual|,|expected|)`。不修改矩阵，不静默平均非中心输入。
标准旧核保留原准备路径，不为它重复扫描。检查复用已有径向索引，无新数值
buffer、全张量映射或数值缓存。准备后仍使用原 JK/SCFWorkspace。

原私有 ModelFock 移为 iteration.hpp 的共享 SCFModelFock，原分子及原子
driver 共用相同固定 offset 协议；不复制求解器。新增适配对象/准备报告的
固定 metadata 纳入原子 scratch 预检。第三方分配单独沿用既有声明。
libcint Breit 的组合 kernel 仍需要显式 kAllowExternal；初步探针未允许时
如实拒绝，启用后通过，没有静默放宽请求或后端 fallback。

### 实际验证

Clang21.1.8/C++23/libstdc++13.3/MKL2025 LP64/libomp，mu01、CPU0、单线程。
五个修改的维护 C++ 文件格式化并重建后，**72/72** 维护测试通过；从原
hf_test.cpp 提取的 **5/5** 原子回归也通过（仅默认 basis 查询改为相同版本的
显式文件，per-atom catalog 查询保留）。

| 检查 | 证据和范围 |
|---|---|
| NR 独立解析 oracle | H/He 单个 exponent0.8 的归一化 s-GTO；core0.7、Coulomb0.8、常数0.125；直接用 T=1.2、V=−2Z√(1.6/π)、J=2√(0.8/π) 回算 E/F，阈值1e−10/1e−12；H省去自场 |
| NR 球平均/自定义项 | C/sto-3g.1：整体乘0.7加0.125后 E/F 按相同比例，D/metric不变；三个p占据2/3。自定义δS势使E增加Neδ，固定offset与经典常数分别保留；非球对称势、非球对称metric、NaN offset拒绝且容量恢复 |
| RKB 实际组合 | C/sto-3g.1，c=90，DC/DCG/DCB及DCB omitSSSS；统一缩放加常数的E/F/D/占据关系满足1e−10；H临时值销毁后结果继续可用，frame和完整H身份正确 |
| 非均匀权重 | core0.7、Coulomb0.8、磁项0.35、常数0.125；incore/direct/scoped E相等至1e−10，电子数6、gradient<1e−7，未用统一缩放代替该检查 |
| scoped资源 | 显式tracked allocator/context；正常返回、低预算拒绝、consumer抛异常均释放数值内存；默认resource分配次数不增长，失败不调用consumer |
| 原有原子回归 | H/C/Fe cc-pVDZ独立能量、分数占据/删秩、有限高斯核/原子构造、4C单电子拥有结果、默认/显式Dirac身份、scoped O原子incore/direct及异常路径 |
| 受影响分子路径 | 其余70维护测试继续通过，包括原有初猜、X2CAMF、MMF、JK、稳定化与轨道工具的已覆盖组合；不等同于全量C0 |

NR解析测试的空间是一维；C检查包含p扇区，4C包含实际非平凡j/kappa块。
不把 primitive 或 round-trip 当作全部原子模型证明。原5项回归保留独立预期值
和原容差，未为了迁移更换精度/投影/fast-math。安装后示例实际运行同一个H的
分子/原子接口，原子H E=−0.466581850378 Eh，分子H2 E=−1.116714325176 Eh。

### before/after

before 为 jk-provider-composition/install 的原生原子入口，after 为当前 H
重载。两边相同 He/sto-3g.1、64MB、默认阈值、单位 NR/DCB、incore、显式允许
外部内存。计时包含完整 owning preparation/solve，排除 Mole 构造；预热4次、
每组12次、交替7组，CPU0单线程。单位μs，中位数(IQR)：

| 模式 | before | after | 中位变化 | 结果bytes |
|---|---:|---:|---:|---:|
| NR | 2587.205083 (44.490250) | 2582.377000 (20.006500) | −0.187% | 1760 |
| DCB | 9746.917667 (45.737333) | 9724.874917 (25.601917) | −0.226% | 2824 |

E、Fock/cycle计数及结果容量一致：每批分别36/24、48/36，E分别为
−2.807783956614195、−2.807805263469568 Eh。小幅差异处于波动范围，不宣称
加速；原始不利样本全部保留。独立探针还验证了原子/H均销毁后的NR
结果生存期（E=−2.682783956614195 Eh）及非法 NR/Dirac H 类型边界。相同
benchmark.cpp 的两份 Ninja 编译耗时为16.498s/16.799s，安装示例编译25.173s、
链接0.189s；这些单次编译记录不构成完整编译回归或显著性结论。result bytes并非过程峰值，未测RSS/第三方峰值
或完整编译成本，不由此宣称零malloc或全量性能验收。

生产修改为 atomic.hpp/iteration.hpp/driver.hpp，扩展原测试、示例和文档；
无新生产文件/依赖，未改积分递推或SIMD，未运行Git、clangd/tidy或集群任务。
完整源码/安装/二进制身份、原始XML/日志/JSON、复现脚本留在
`tmp/template-design/atomic-composition/`：

```sh
bash tmp/template-design/atomic-composition/reproduce.sh
```

仍沿用 NR 中性占据表、RKB 显式离子配置/正能支/满径向秩边界，不提供一般
非中心原子求解器或原子SOSCF。本轮未运行全量C0、MPI/AD、可选优化器后端、
全部核模型/基组矩阵、大体系与完整编译成本门槛。全部M3、统一Symmetry、
NEO/PF、CASCI及最终阶段门仍属原完整目标，goal保持active。

## 2026-10-31：可选 OOO/OTR 收敛与物理响应能力

`AnalyzeOpenTrustRegionStability(problem,result,options)` 现在直接接收 H/W
绑定。原入口依赖 Method::Scalar，绑定故意不是轨道策略，不能补一个 Scalar
别名后让 KR/ROHF 等被通用 chart 错误分类。新增同步
`WithPhysicalResponse` 能力及 WithSCFPhysicalResponse 绑定重载，仍用原
backend/model 准备 chart、物理响应和预算。标量从显式结果推导并约束；原生
显式 Method/OneBody 模板参数调用也编译验证，错误 scalar 在 requires 中拒绝。

OOO/OTR 优化器的 `RunWithOptimizer` 转发本来已可使用，因此未重写算法。
本轮验证它们确实消费完整 H 的 metric/core、权重、常数、frame/identity；
普通方法、KR、RKB 及外部通道继续走原来的科学准备，没有新 driver、数值
buffer、资源池、后端枚举或 Scalar/chart facade。Callback 只在同步 scope
内借用 physical/response/remaining budget，不得保留。

### 实际验证

Clang21.1.8 / C++23 / libstdc++13.3 / MKL2025 LP64 / libomp，mu01 CPU0单线程。
五个修改的维护 C++ 文件已按仓库配置格式化，最终重建后 **91/91** 相关测试
通过：此前72项加19项OOO/OTR测试，后者包括16项原测试和3项新组合检查。

| 项目 | 范围与结果 |
|---|---|
| OOO 优化 | HeH+/sto-3g.1，core0.7/Coulomb0.8/磁项0.35/常数0.125；RHF/ComplexRHF/UHF/GHF、X2CHF、DHF DC/DCG/DCB，incore/direct；实际 ooo_calls/ooo_steps>0，E同H参考差≤1e−10、gradient<1e−7，frame/identity/最近结果正确 |
| OTR 优化及曲率 | 上述方法及ROHF、KR native2C、KR DC/DCG/DCB，共13组合，incore/direct；实际 otr_calls/newton_steps>0。每个最终解的OTR曲率与原生Davidson在1e−7内一致，mode有效、residual≤1e−8 |
| 外部通道 | 拉伸H2实RHF，完整H含−3.25常数、无核排斥项；spin-breaking负根<-0.01，OTR与原生曲率一致，分析不修改最近结果 |
| 失败/能力 | 不同resource owner的optimizer拒绝且最近结果/容量保留；改变H常数后拒绝旧reference；limit=0拒绝。OOO保留ROHF/KR不支持条件，未用无约束路径冒充支持 |
| 原有保护 | 原OOO/OTR的callback恢复、重复执行、控制workspace、预算、线程环境、非驻定/空切空间、complex realification、外部通道等测试全部通过 |
| 类型接口 | 新绑定接受正确scalar、拒绝complex→real错误；原生显式模板参数调用保留。首轮新增static fixture误将const H传给非const Method，修正fixture，未放宽生产绑定契约 |

所有能量/曲率比较使用相同H和轨道域，不要求解除约束后的最终解等于受约束解。
OOO/OTR原有外部内存reserve分别保留；reserve是admission，不是第三方heap
硬上限，也不等于实际RSS。低层数值算法、误差、thread设置和回退逻辑未改。

安装后的独立单文件消费者经导出sdk/native/gto/openorbitaloptimizer/
opentrustregion组件编译并运行，显式指向已有固定工具链依赖，没有重新构建
第三方。OOO与OTR均得E=−2.765083158414 Eh，OTR曲率3.686197358。
这是CMake导出接口验证，不宣称CLI已自动配置可选依赖。

### before/after

before 为 atomic-composition/install 的原生 OTR 入口，after 为当前 H/W 绑定。
同一 benchmark.cpp，HeH+/sto-3g.1/1.4Bohr、128MB、单位NR/DCB、core guess，
energy1e−12、gradient/density1e−9。完整新SCF/OTR准备与优化计时，Mole构造
排除；曲率分析单独在计时外。预热4次、每组12次、交替7组，CPU0单线程。
单位μs，中位数(IQR)：

| 模式 | before | after | 变化 | 结果bytes |
|---|---:|---:|---:|---:|
| RHF/OTR | 2717.308083 (6.519917) | 2716.834250 (6.622916) | −0.017% | 1800 |
| DCB/OTR | 24520.035250 (47.697000) | 24548.302583 (43.310417) | +0.115% | 6728 |

全部样本的 E、Fock/cycle/HVP/step/OTR计数和容量一致；每批分别为
156/60/60/36/24及180/84/300/36/24。E分别−2.834060879187832及
−2.834075102727708 Eh，gradient<1e−7。计时外各14次曲率分别为
5.142479397455和1.380704083522，residual≤5.571e−16。未见>5%实质回退，
不宣称加速，原始不利样本保留。result bytes不是总峰值，未测RSS/第三方峰值
或完整编译成本，不把转发无新buffer写成整个workflow零malloc。

修改集中于 composition.hpp/newton.hpp/opentrustregion.hpp、原两个可选模块
测试和文档；无新生产文件或依赖。全部XML/原始日志/JSON、安装与源码匹配、
二进制身份和复现命令在 `tmp/template-design/optional-convergence/`：

```sh
bash tmp/template-design/optional-convergence/reproduce.sh
```

本轮未运行全量C0、MPI/AD、大体系、完整X2C flavor×可选策略矩阵、LBFGS
能量DIIS后端或完整编译成本门槛；未执行Git、clangd/tidy、Slurm或第三方重编译。
全部M3、统一Symmetry、NEO/PF、CASCI和最终阶段门继续保留原完整目标。

## 2026-10-31：原生收敛策略与能量 DIIS 组合矩阵

本轮补齐实际组合路径的回归证据，没有重写求解器或增加生产接口。
`RunWithMixingOptimizer` 原本已传递完整 H；KDIIS、SOSCF、AH/CIAH/TRAH
也已复用原驱动、轨道图及响应。80 个生产头文件与上一阶段安装快照逐一
SHA256 相同。改动只有现有 composition 测试、其可选组件链接和文档。
普通构建的 `AUTOQC_ENABLE_MIXING_LBFGS` 默认仍为 OFF；本地验证显式开启，
使用已有 Eigen/Lite/++ 源码，不下载或重建第三方。

固定 HeH+/sto-3g.1、1.4Bohr、charge+1、96MB、core guess；一体0.7、
Coulomb0.8、磁项0.35、显式常数0.125。参考解用同一完整 H 的 CDIIS。
14 种绑定包括 NR RHF/ComplexRHF/UHF/ROHF/GHF、SFX2C RHF、native2C
X2CHF/KRHF，以及 DC/DCG/DCB 各自的 DHF/KRHF；全部分别执行 incore/direct。
这验证不同收敛器对同一算符的一致性，不是新的外部科学 oracle 或困难体系
收敛性横评。

| 检查 | 实际结果 |
|---|---|
| EDIIS/ADIIS | 拒绝候选后 Native 回退计数等于能量步数；重复 Run 首次历史维数均为1，能量步数/Fock调用数一致；随后恰好一次切换 CDIIS |
| Lite/++ | 两个后端分别优化两种冻结历史模型；实际目标评价和能量步数均非零，候选仍经原有可行性/能量/KKT检查，允许 Native 回退 |
| KDIIS/SOSCF/AH/CIAH/TRAH | 全矩阵各有真实接受步骤，Newton各有Hv调用；非仅检查Run可编译或最终收敛标记 |
| 共同输出 | 相同frame/identity/result容量；相对CDIIS的能量差≤1e−10 Eh，fresh physical gradient<1e−7，逐元素Fock差≤2e−7 |
| 失败与资源 | 抛出权重回调不替换旧结果且回收临时资源；负权重候选回退；预算耗尽保留旧结果；安装消费者另验证历史容量不足拒绝且容量不泄漏 |
| 原有局部保护 | mixing 的 simplex/KDIIS/complex/history/alias/准备后受控分配检查，及 SOSCF 的梯度/Hv有限差分、KR轨道图/资源/重置检查通过 |

最终格式化并重建后 **67/67** CTest 通过：33个Composition、19个Mixing、
15个SOSCF，用时29.15s；其中新增3个组合检查，首次单独运行共7.744s。
工具链仍为Clang21.1.8/C++23/libstdc++13.3/libomp/MKL2025 LP64，mu01
CPU0单线程，编译-j1。新增测试最初误把DHF的DiracOptions模板参数写成
DiracInteraction，修正测试fixture后重建；错误日志保留，没有放宽生产契约。
该次完整composition对象编译325.222s，来自Ninja日志；这是单次观察，
不能当作受控的编译耗时对照。

安装后的独立CMake消费者显式链接sdk/native/gto/mixing_lbfgs，四种
EDIIS/ADIIS × Lite/++ 调用均得到 **−1.336511729843 Eh**，各5个能量步、
0次Native回退。`ControlledBytes()`各96B，仅含两个history向量；Eigen与
第三方内部历史属于外部申请，没有进程峰值保证。方法不持有callback，
并发拟合需独立adapter。普通头文件未增加Eigen/LBFGS依赖。

完整XML、源码/安装身份、日志、独立消费者及复现命令保存在
`tmp/template-design/convergence-matrix/`：

```sh
bash tmp/template-design/convergence-matrix/reproduce.sh
```

本轮未改生产数值代码，未新增运行加速声明或重复before/after计时；未执行
全量C0/HF、自动策略所有切换/回退矩阵、全部X2C flavor、MPI/AD、大体系、
第三方/RSS峰值或完整编译成本验收。未运行Git、clangd/tidy或集群任务。
完整M3/S0–S7/NEO/CQED/CASCI和最终阶段门仍未达成，目标保持active。

## 2026-10-31：普通有限群的实际 SCF 与切空间

新增紧凑 API 边界 `scf/symmetry.hpp`，不增加另一套 SCF/JK/本征或收敛算法。
`Method<H,W,SymmetrySpec<PointGroupTable<G>>>` 对八个普通有限群提供 NR
RHF/ComplexRHF/UHF/ROHF 绑定；C1 保留原 NoSymmetry 分支。群表仍 constexpr，
数值 policy 不以群类型实例化：有限群 dispatch 仅在准备几何/代数表时进行，
同一 Backend/H 复用同一个数值策略类型。实际 H 仍独立于参考态和对称描述。

准备复用已有 signed AO action 与 SALC；检查几何、基组/核源及真实 S/h 的
不变性。SALC 只保证 Euclidean 正交，各块的实际 metric 仍需本征求解，
按全局相同阈值处理秩损失。完整 AO JK 保留 exact incore/direct。
固定 irrep 列序防止不同 irrep 能级交叉改变已准备坐标的含义；Aufbau 通过
全局能量索引选择占据。ROHF 临时排序以调用原 closed/open 选择，再恢复列序，
没有复制物理 Fock。显式 irrep 占据为运行期请求，按通道计占据轨道数。

绑定现在按值保存轻量 model，仍借用原 H/backend；原 model 只有一个 H 引用，
NoSymmetry 绑定大小及数学路径不变。`WithSymmetry` 返回请求值的绑定副本，
不会修改原请求。未知 term 的协变性须显式注册，仍验证总 S/h；注册不能代替
数值检查。异常不发布结果，失败的原地准备清除可用秩，所有受控缓冲区在构造
前预算检查。`Bytes` 与 `PreparationBytes` 分别计算持久及构造峰值需求，
原有第三方申请不是受控数值 workspace，也不是进程 RSS 保证。

原生收敛器沿用 `SOSCFPair` 等坐标策略。稳定性显式区分
`SCFSpatialSymmetryDomain::kPreserve/kRelease`，结果记录所分析的域；保群
Hessian 不是全空间认证。同一绑定释放空间的 StableOPT 当前拒绝，避免破群
试探又被约束回原模型；完整 working-group 迁移仍是未完成项目。

### 实际验证

Clang21.1.8/C++23/libstdc++13.3/MKL2025 LP64/libomp，mu01 Gold6526Y，
CPU0单线程，构建-j1；8个改动维护 C++ 文件按仓库配置格式化并重新构建。
最终 **97/97** 相关测试通过，共37.80s：5个新增SCFPointGroup、33个Composition、
5个MeanField、12个JK、15个SOSCF、5个OOO、14个OTR及8个已有群/AO作用测试。

| 检查 | 结果 |
|---|---|
| 八群/两种JK | H2在固定轴上的C1/Ci/C2/Cs/C2h/C2v/D2/D2h，incore/direct与完整AO同状态解一致 |
| 真分子与占据 | H2O RHF/ComplexRHF、H2O+ UHF/ROHF，非正交S、显式irrep占据；E差≤1e−10、D/F逐元素差≤2e−7、fresh gradient<1e−7，实际SOSCF/KDIIS接受步骤 |
| Newton/响应 | 水分子CIAH实际步数>0；保群坐标数小于完整空间；独立枚举pair映射后g与完整路径对应分量≤1e−12、Hv≤1e−10，完整响应的禁阻分量≤1e−10；两域最低根与mode均有效 |
| 失败/失效 | 未注册term、破坏几何/h、错误占据、非法domain/容差、旧请求reference、alias、负metric/非有限本征值和预算耗尽拒绝；保留上次结果、资源回收；失败准备不再开放旧标签 |
| 资源/列序 | 低层持久及准备峰值等于显式BudgetAllocator统计+策略对象；重复准备/本征/能级交叉不增加受控申请；跨irrep能量交换时标签列序不变 |
| 安装SDK | 导出组件编译消费者；已安装原单文件composition例子增加Ci调用并实际通过，E=−1.116714325176 Eh，无Python生产依赖 |

测试最初的NDArray view构造错误（stride span与固定array不同）已修正。后来
预算夹具沿用创建额外共享资源Mole之前的available值，改为分配前查询；未放宽
生产预算。固定Python工具链环境无NumPy，数值oracle改用本机已有Anaconda
Python3.12.7/NumPy1.26.4；没有安装新包。错误日志均保留。

独立PySCF2.14 oracle使用同一sto-3g.1.nw、Bohr几何、核模型、电荷/自旋和
C2v；其hf_symm/uhf_symm源码哈希与指定commit602f8b3完全一致。
参考[分块eig/占据](https://github.com/pyscf/pyscf/blob/602f8b3cce90fd71e07f1a60b37be643d7efccbd/pyscf/scf/hf_symm.py)
与[UHF梯度约束](https://github.com/pyscf/pyscf/blob/602f8b3cce90fd71e07f1a60b37be643d7efccbd/pyscf/scf/uhf_symm.py)，
C++算法独立实现。F误差在AutoQC密度上重新调用独立PySCF势核比较；D比较
独立收敛解，近零量采用绝对误差，另保存归一化Frobenius误差。

| 方法 | AutoQC E/Eh | abs ΔE | max ΔF | max ΔD |
|---|---:|---:|---:|---:|
| RHF | −74.96308295573905 | 7.11e−14 | 1.78e−14 | 4.61e−12 |
| UHF | −74.65590503608590 | 1.42e−14 | 2.13e−14 | 1.95e−10 |
| ROHF | −74.65389318480659 | 1.56e−13 | 1.07e−14 | 2.24e−11 |

### before/after 与限制

before为convergence-matrix/install，after为本轮安装SDK。相同消费者源文件、
上述三个分子/方法，单位H、core guess、E1e−12、gradient/density1e−9，完整
Run含结果和JK/对称准备，排除Mole构造。每进程4次预热、每批20次，7组交替
before/after/symmetry，63条批次样本；计时期间无本轮编译。单位μs，中位数(IQR)：

| 方法 | before NoSym | after NoSym | after C2v | NoSym变化 |
|---|---:|---:|---:|---:|
| RHF | 3359.034800 (8.435150) | 3356.772500 (10.348800) | 3350.251650 (10.256600) | -0.067% |
| UHF | 3763.310400 (8.550350) | 3758.932400 (19.820450) | 3716.632900 (13.084225) | -0.116% |
| ROHF | 3458.344800 (8.407975) | 3464.216200 (13.513300) | 3457.475300 (10.160575) | +0.170% |

每批Fock/cycle计数各版本完全相同，分别220/200、320/300、200/180；能量一致。
结果增加40B的轻量群验证报告：RHF3776→3816B，UHF/ROHF5048→5088B，
不是整个workflow峰值。未见NoSym>5%回退；这些小形状的C2v端到端比值分别
1.0019×、1.0114×、1.0019×，不作为显著或通用加速证据。
追加非有限本征值保护后重测；此前源码的样本保存在pre-overflow/。另一次
运行未在开始前显式确认oracle session结束，样本保存在session-order-check/；
上表采用之后明确确认旧任务已结束的串行运行，未删除此前样本。

源码、安装/二进制身份、XML、原始样本、oracle、来源与复现命令均在
`tmp/template-design/point-group-scf/`。运行：

```sh
bash tmp/template-design/point-group-scf/reproduce.sh
```

本轮未验证全量C0、MPI/AD、大体系、完整编译/进程峰值；未实现最大群/旋转轴
检测、scalar supersymmetry、双群/TR/spinor、完整持久化realization或群释放
StableOPT、active/CASCI/NEO/PF群绑定。S2及后续完整阶段门仍未通过，原目标
保持active。无Git、clangd/tidy、Slurm或第三方重编译。

## 普通群状态持久化与二元双群代数增量

这一步继续原六文档目标，不把归档视图或群表当作完整 symmetry realization。
普通 NR SCF 的实际群作用保持上一轮；完整 C0、群释放 StableOPT、双群分子
绑定、NEO/PF 和 CASCI 仍未完成。

### 实现与边界

- `scf/iteration.hpp` / `driver.hpp` 在既有共享结果中显式持有普通群元数据，
  分配发生在数值执行前，使用 Mole allocator/owner；复制结果共享同一缓冲区。
  原四参数结果初始化回调优先保留，只有不匹配时才使用五参数内部回调，避免
  旧可变参数回调收到额外参数。未新增 owning Tensor、资源池或优化器。
- `scf/symmetry.hpp` 提供 `PointGroupState()` 只读归档，保存 group/convention、
  原点/容差/占据请求、各通道 MO 标签及 C/占据快照身份；上下文绑定 frame、
  方法与分子。视图不超过 owner 寿命，临时 owner 取视图被拒绝。标签不是
  当前 H 的物理证书；响应仍检查匹配请求并验证实际列。列分类复用
  `utils/group_action.hpp::OrbitalIrrepsInto`，不重复字符解释逻辑。
- `scf/checkpoint.hpp` 新增 schema5 的 `scf_point_group` uint64 数据集，
  32 个头字加 `channels*n` 个标签字；截断列用无效标签。旧 schema1..4
  保持，旧点群文件不凭空产生标签，新的 Run 重新构造。仅密度重启不额外读取
  全套 C；轨道读取同时核对快照与实际群作用。跨基组轨道仍仅是初猜。
- 新增独立头文件 `utils/double_group.hpp`，345行，提供八个二元双群的实际
  乘法/逆/生成元、复表示、维数、dual/reality/central sign、多通道 fusion、
  带 row/通道参数的归一 CG，以及实际固定轴子群分解。中心 2π 与 inversion
  分开；C2* 的共轭一维、D2* 的二维自乘四通道及限制后的重数分别保留。
  正常代数调用没有动态存储。限制接口尚不返回 row/copy 数值基变换。
  **没有据此开放双群 Method 数值绑定**。

双群从固定轴 Pauli 提升独立推导，参考用户 SI §1.2；无外部代码复制。
CG gauge、fermion row/宇称序和轴纳入独立 convention。irrep 的 FS 分类
与 SI 中适配 Hermitian 数组的实/复/四元数存储类型明确区分。Clang21/
libstdc++13 的复数常量算术限制有失败探针留档，有限表内部以实/虚部计算，
公开类型仍是 std::complex<double>；未改工具链/ABI/语言标准。

所有维护测试仍在原有 `unit_test/scf/symmetry_test.cpp`、`composition_test.cpp`、
`hf_test.cpp` 和 `unit_test/utils/point_group_test.cpp`。两个 CMake 文件更新测试
临时路径和头文件导出；`examples/scf_composition.cpp` 展示标签与两种重启；
README、`docs/scf_modularity.md` 和 `docs/point_group.md` 更新契约。

### 当前源码验证

mu01 / Xeon Gold6526Y、Clang21.1.8、C++23/libstdc++13.3、MKL2025 LP64、
libomp。C++ 改动按仓库 clang-format 格式化，warnings-as-errors 重编。
最终 **102+18=120 个不重复用例通过，无失败或跳过**，分组耗时38.41s与85.19s。
包括7项SCFPointGroup、33项Composition及既有物理/优化器回归；8项PointGroup
含3项新增双群数学测试。初轮117项通过记录及回调兼容修复前的记录保留，
当前验收使用最后一次 XML。旧 HF discovery 重复项经正常重编重新生成后消失。

| 检查 | 证据 |
|---|---|
| 实/复 RHF、UHF、ROHF 归档及生命周期 | 固定占据/非零原点、复制共享、方法/Mole销毁后存活 |
| 失败与预算 | 非法头/约定/标签、错误请求、轨道快照、零预算/上游耗尽拒绝；最后结果保留 |
| checkpoint | schema5 round trip、轨道发现、旧schema1点群fixture、既有schema2/3/4及2C/4C/KR重启 |
| 回调兼容 | 旧 variadic 初始化收到4个参数；内部元数据回调仍工作 |
| 八个二元双群 | 乘法/结合律、全部表示乘法、字符正交、FS、fusion字符、CG幺正与intertwining |
| 子群 | Q8→C1*的两份同irrep、Q8→C2*的共轭对、宇称限制和不相容固定轴拒绝 |
| 独立 oracle | Python直接Pauli矩阵提升、反幺正自旋恒等式、Bell基四通道；不是分子/TR总门槛 |
| 安装后SDK | 82个头文件逐一与源比较；单文件SCF/双群示例编译运行；普通/Ci checkpoint重启均成功 |

独立SDK的三组实SCF数据在本轮 before/after 比较中，能量绝对误差、D/F最大
绝对误差和归一化Frobenius误差均为0。外部PySCF横评沿用上一轮记录，本轮
未重新声称独立外部验证。双群CG数值检查阈值1e-14，未降低精度或开启fast-math。

### 端到端时间与容量

before为上一轮point-group-scf安装快照；after为本轮安装后的独立consumer。
固定CPU0/单线程、默认NUMA first-touch，未额外numactl绑定；相同ISA提供库、
libcint incore、STO-3G水(7AO)，RHF中性、UHF/ROHF阳离子，core初猜，能量
阈值1e-12、梯度/密度1e-9。计时完整Run（含准备/结果），不含Mole构建。
所有编译/回归进程确认结束后，4次预热、每批20次、7组正反序交替；微秒中位数
与IQR如下。Fock调用和迭代次数各路径before/after一致。

| 方法 | NoSym before μs (IQR) | NoSym after μs (IQR) | 变化 |
|---|---:|---:|---:|
| RHF | 3355.9068 (13.5403) | 3368.9322 (17.2917) | +0.388% |
| UHF | 3768.7827 (7.4634) | 3752.5550 (13.0103) | -0.431% |
| ROHF | 3462.6065 (15.6993) | 3461.7539 (11.6093) | -0.025% |

| 方法 | Sym before μs (IQR) | Sym after μs (IQR) | 变化 |
|---|---:|---:|---:|
| RHF | 3346.5972 (4.0448) | 3362.6132 (7.7943) | +0.479% |
| UHF | 3712.0321 (9.8319) | 3716.4446 (8.9398) | +0.119% |
| ROHF | 3454.3567 (8.8875) | 3467.5919 (8.7279) | +0.383% |

这些小算例没有观察到超过3%的默认路径回退；归档后的Sym增量约0.1–0.5%。
不据此声称一般加速或大体系无回退。

| 方法 | NoSym before B | NoSym after B | Sym after B | Sym标签payload B |
|---|---:|---:|---:|---:|
| RHF | 3816 | 3864 | 4176 | 312 |
| UHF | 5088 | 5136 | 5504 | 368 |
| ROHF | 5088 | 5136 | 5504 | 368 |

这里为SCFResult::Bytes逻辑容量，不是峰值RSS：NoSym增加48B空Buffer描述符，
不增加标签分配；Sym另加8*(32+channels*n)B。分子及共享控制块按原allocator
单独计费。轨道重验scratch为|G|*(n+ncenter)个size_t、|G|*n个int8和rank个uint16，
在准备前检查预算。原BLAS/LAPACK/libcint/HDF5及标准库的外部分配不在这些数值
容量中，本轮未测完整进程或编译峰值内存。

原始JSON/日志、源码/安装身份、XML及复现脚本在
`tmp/template-design/point-group-state/`；双群oracle/编译探针及数学测试在
`tmp/template-design/double-group/`。复现：

```sh
bash tmp/template-design/point-group-state/reproduce.sh
python3 tmp/template-design/double-group/lift_oracle.py
```

未运行完整C0、MPI/AD和大体系性能矩阵；没有把代数表作为实际spinor/RKB/TR、
正能/活性闭合或算符相关ERI规则的验收。完整M0–M6/S0–S7/C0–C7、NEO/PF
仍须继续，goal保持active。未运行Git、clangd/tidy、Slurm或第三方重编译。

## 原生 spinor/RKB 单位群与反幺正作用增量

这一步把双群代数接到真实AO/场/算符，但尚不开放双群SCF绑定。原六份文档
的完整目标仍进行；不是用群表、只读归档或一电子lift替代完整S3/SCF/CI验收。

### 改动与数学契约

`src/utils/group_action.hpp` 增加 `MonomialGroupAction<Group>` 与独立的
`MonomialAntiunitaryAction`，保留原±1标量快路径。表为destination与uint8
四分之一相位，完整乘法/逆所需的表示关系和反幺正平方都实际检查。
`ApplyInto`、matrix invariance和矩形intertwining全部同步、显式输出、
不分配数值内存；拒绝局部shape、别名、输出共轭写入、非有限输入错误。
反幺正apply包含共轭，支持eta=+1下的纯虚固定点，不按线性负号置零。
它报告 `J† A J-A*` 与 `J_left A*-A J_right`，不把Theta当普通群元素。
头文件助手统一外部inline链接，安装后另用两个TU验证同一函数实体。

`src/mol/symmetry.hpp` 将原标量几何/核源/基组匹配提取为共享准备，再增加
`TransformSpinorAO`、`MolecularSpinorPointGroupActionInto<group>` 和
`MolecularTimeReversalActionInto`。全八群native/RKB均用O(|G|n)置换+相位，
没有O(|G|n²)稠密群矩阵。native按现有kappa块与mj顺序；RKB从完整Dirac
作用和sigma.p协变推导，正确区别小分量标量场的反宇称与系数块的相同作用。
这是独立推导，不是将NR标签复制到四个分量。参考用户SI S7-S20及
[原文Appendix A.2](https://arxiv.org/html/2407.10479v2)。

返回的view复制frame/分子身份/原点/容差值，只借用caller映射表；不保留Mole、
基组或center scratch。scratch在准备后可释放，映射表须保持存活且不可变。
普通raw view不能自动检测悬空或来源变化。没有生成宣称H/active/状态全部
验证通过的token，诊断不覆盖Hermiticity、metric正定性或任意目标空间闭合。

仅修改这两个生产头文件、原有utils/point_group_test.cpp、mol/symmetry_test.cpp、
scf/symmetry_test.cpp，以及本记录和docs/point_group.md。没有新生产文件、
资源池、Tensor、solver或H/W派生树，没有改写GTO/mdgint/SIMD/旧KR算法。

### 实际验证

Clang21.1.8、C++23/libstdc++13.3、MKL2025 LP64/libomp、mu01 Gold6526Y。
五个改动C++文件按仓库clang-format格式化并重建，warnings-as-errors保持。
最终 **26/26** 个不重复的针对性用例通过（10 PointGroup、7 MolecularSymmetry、
9 SCFPointGroup），无失败或跳过，总0.93s。原有普通八群SCF、stability、
checkpoint及本轮新算符检查均在这个范围内；不是完整C0/整个HF suite。

| 检查 | 实际证据 |
|---|---|
| 复映射与反幺正 | 与dense矩阵乘法比对；负stride/共轭输入，平方、commutation、矩形map、纯虚固定点 |
| 失败与寿命 | alias/shape/overflow/NaN拒绝，失败输出保留；有限Gaussian核ζ不相容拒绝；Mole销毁后caller表仍有效 |
| 八群native/RKB | 表的实际群乘法、中心-1、Theta相容性；构造不增加tracked分配 |
| 独立角动量oracle | PySCF2.14 sph2spinor的l0…4、40个操作及native time-reversal map全部一致 |
| 实际角函数 | 解析GTO值和sigma.p导数场，包含小分量beta因子及Theta；去掉所需符号产生非零缺陷 |
| 实际backend | libcint复数S/T/V/W，RKB S/h，X2C一电子lift与metric保持；time-odd扰动拒绝 |
| 完整复Coulomb | 显式S1、八群所有操作及Theta共轭关系；错误real-s8请求拒绝 |
| 安装与链接 | 82个安装头文件与源一致；独立C++SDK RKB例子、两个TU的inline实体链接检查通过 |

| 数值诊断 | 最大误差 |
|---|---:|
| S/h矩阵绝对缺陷 | 5.684342e-14 |
| S/h缺陷除以max(1,最大元素) | 1.796935e-15 |
| X2C lift群/Theta intertwining绝对缺陷 | 6.012736e-14 |
| lift† S4 lift−S2最大元素 | 2.997602e-15 |
| 现有Compute与Decouple的一电子h2差异 | 4.618528e-14 |
| Coulomb最大绝对缺陷 | 5.898060e-17 |
| Coulomb全操作聚合归一Frobenius缺陷 | 4.765058e-18 |

这些数值使用STO-3G的O原子（native10/RKB20）与point核；有限核的新增检查
针对来源匹配，不声称本轮新增了有限核积分实现。坏的小分量宇称仍能构成
抽象表示，但RKB h4数值不变性会失败，不能用群乘法单独证明物理正确。
Coulomb验证不推广为Gaunt/Breit各基础kernel共用一个TR符号。
X2C结果只证明所测试的一电子正能lift闭合及metric保持，不代表一般no-pair
多电子变分流形、active选择或全部X2C/AMF近似已通过群验证。

### 资源与默认路径

调用者提供每个action的 `|G_double|*n` 个size_t和同数uint8，Theta另为
n个size_t/n个uint8，中心scratch为 `|G_ordinary|*ncenter` 个size_t。
所有计数/字节乘法检查溢出；完整来源、输出表之间的重叠在写出前拒绝。
固定view描述符按sizeof各类型计入caller栈/元数据；输入/输出payload也由
caller持有。apply和diagnostics的额外数值scratch为0，不代表进程零malloc。
GTO/LAPACK/HDF5/标准库格式化等既有外部分配仍单独看待。

before为上一轮point-group-state安装SDK，after为本轮安装SDK；相同源consumer、
CPU0/OMP1/MKL1、默认NUMA first-touch、同ISA提供库及Release参数。
三组小型7AO水/阳离子，incore libcint，core初猜；Mole构建不计时，完整Run
准备/执行/结果均计入。所有build/test进程确认terminal后，4预热/20次批量，
7组正反序交替。linkage修复前原始样本保存在pre-linkage/，最终使用后续重测。

| 方法 | NoSym before μs (IQR) | NoSym after μs (IQR) | 变化 |
|---|---:|---:|---:|
| RHF | 3359.7213 (17.3908) | 3353.2005 (15.0093) | -0.194% |
| UHF | 3756.3319 (13.5398) | 3760.6807 (15.9347) | +0.116% |
| ROHF | 3456.9940 (18.3081) | 3457.8324 (15.4010) | +0.024% |

| 方法 | 普通Sym before μs (IQR) | 普通Sym after μs (IQR) | 变化 |
|---|---:|---:|---:|
| RHF | 3355.4639 (15.5967) | 3355.6732 (16.0498) | +0.006% |
| UHF | 3719.4810 (8.6860) | 3723.8326 (10.8417) | +0.117% |
| ROHF | 3465.8176 (12.3564) | 3467.9900 (8.2145) | +0.063% |

Fock调用/迭代次数不变。before/after能量、D/F最大绝对误差和归一Frobenius
误差均为0；SCFResult::Bytes未变（NoSym RHF3864/UHF与ROHF5136；Sym
RHF4176/UHF与ROHF5504）。这些小形状未出现超过3%的稳定回退，不作一般
大体系或双群SCF加速声明。未测完整RSS或compiler峰值；编译耗时观察另有日志。

复现、XML、源码/安装/二进制身份和原始JSON/日志在
`tmp/template-design/spinor-action/`：

```sh
bash tmp/template-design/spinor-action/reproduce.sh
```

本轮没有完整C0/MPI/AD、大体系、双群SCF求解、TR/corepresentation多电子状态、
Gaunt/Breit符号、一般subspace/active验证。适配基row/copy、保持multiplet的
metric/tangent、KR/working-group和完整S3-S7/M0-M6/C0-C7/NEO/PF/CASCI仍待
继续，目标保持active。未执行Git、clangd/tidy、Slurm或第三方/工具链重编译。

## S3 增量：矩阵投影适配基与完整 multiplet 的 metric 准备

新增 `utils/symmetry_basis.hpp`（493行），CMake导出；普通默认SCF与既有
物理driver均未修改。明确irrep/row/copy/convention，矩阵投影P_r0生成
一致的rows；复用MGS2/MatmulInto/EighInto，Schur metric在copy空间
对角化，统一阈值保留完整multiplet，并检查最终metric与实际协变。
不作行平均或隐式投影，不因此开放双群Method绑定。

格式化后重建，相关29/29测试通过：包含十六组普通/双群正则表示的
独立全矩阵projector、复数gauge、别名/短workspace/空/overflow，
八群实际native10/RKB20 overlap，已知复数copy-space谱及完整二维截断，
以及放大后的破缺误差拒绝、负stride/共轭输入。安装SDK的83个源头文件
与源码一致，另有1个既有生成catalog头；安装consumer严格C++23验证通过。

性能证据与限制（mu01 CPU0、OMP/MKL1、7组交替，详见原始报告）：

| 群/n | SALC μs | 完整Schur准备 μs | 原有dense whitening μs |
|---|---:|---:|---:|
| D2*/16 | 44.672 | 77.732 | 12.241 |
| C1*/16 | 10.016 | 42.402 | 17.773 |
| D2*/64 | 184.701 | 1250.351 | 234.603 |
| C1*/64 | 42.419 | 681.642 | 310.194 |
| D2*/128 | 374.423 | 5376.427 | 1203.266 |
| C1*/128 | 88.453 | 3371.320 | 1556.253 |

当前Schur准备包含完整验证和回变换，所有测例均慢于dense；尚未分项
隔离瓶颈，不宣称新路径加速。重复调用复用B，但仍重验basis/operator；
后续须在严格身份/版本/寿命证明下研究prepare复用。最大X X†全空间
绝对误差 2.5535e-15，归一Frobenius 2.4312e-15。
Schur scratch为6n² complex+n real+最大copy block完整EighWorkspace，
pack已包含，payload单计；Into无新增受控分配，第三方内存单独处理。

默认RHF/UHF/ROHF全Run变化分别为 -0.042%, +0.326%, +0.244%；普通Sym变化分别为 -0.114%, -0.031%, +0.081%。
能量/D/F误差均为0，Fock/迭代数和结果bytes未变；不能外推到大体系。

完整时间/IQR/误差/内存表、复现命令、XML、源码与二进制identity见
`tmp/template-design/symmetry-basis/report.md` 与 `reproduce.sh`。仍需适配
SCF occupations/copy tangent/response、KR/TR、subgroup row变换和工作群
生命周期、一般active/no-pair与算符规则；完整C0/S3-S7/M0-M6、NEO/PF
和C0-C7 CASCI尚未完成，goal保持active。本轮未跑MPI/AD/并发caller
或完整C0，未执行Git、clangd/tidy、Slurm或第三方/工具链重建。

## S3 增量：保持完整 rows 的 copy 轨道 chart

新增 `scf/symmetry_orbitals.hpp`（454行），复用既有 SCFOrbitalChart 的
旋转、梯度、Hessian连接项；每个copy坐标按z/sqrt(d)展开到所有rows，
梯度/Hv用同一映射的伴随拉回，E†E=I。占据、active及筛选必须保留完整
multiplet，拒绝单独冻结或占据某个row；共轭一维irreps保持独立。

共同response与SOSCF通过编译期SymmetryLabels能力接入，不复制优化器。
SOSCF计入新的展开scratch和chart元数据；预条件曲率按物理row权重求和。
chart只在准备时借用labels，数值底层仍需上层证明实际C/H的群作用，
不因这个API自动开放真实分子双群Method绑定，也不将空间群等同于KR。

格式化后重建：48/48相关测试通过，含独立全矩阵能量/密度与差分梯度/Hv、
实/复d1、d2重复copy、非零坐标和非canonical基、两通道耦合；低预算、
别名、非有限输入、空图、rank尾部及重置容量行为。实际共享response和
一次下降能量的SOSCF试探通过，执行没有新增受控分配；一/两通道预留
SOSCF及response的Bytes与受控存活空间一致，少1字节拒绝。

| d/通道 | 梯度最大绝对误差 | Hv最大绝对误差 | Hv归一范数误差 |
|---|---:|---:|---:|
| 1/1 | 6.5061e-11 | 2.3791e-08 | 3.5060e-08 |
| 1/2 | 7.7552e-11 | 2.7225e-08 | 5.8381e-08 |
| 2/2 | 9.0738e-11 | 1.6897e-08 | 3.2522e-08 |

元数据为c*n*8+F*(sizeof(Pair)+sizeof(size_t))+R*(sizeof(Pair)+sizeof(size_t)
+sizeof(double))，Bytes另含chart对象；梯度/Hv scratch分别为2n²+3F+R和
3n²+3F+R个scalar。SOSCF维持已有保守最大容量，不声称内存已按R缩减。
安装后仅链接core的n4/d2 consumer通过：metadata112B，gradient624B，
Hv880B，酉性误差0。84个安装源头与源码一致，另有1个生成catalog；
既有physical drivers和群表未改，只有soscf/response与新header变化。

同CPU0/OMP/MKL1，7组交替默认全Run的RHF/UHF/ROHF变化为 +0.077%, -0.056%, +0.045%；
普通Sym变化为 -0.120%, -0.269%, +0.090%。能量/D/F误差0，结果
bytes、迭代/Fock数未变，不能推及大体系/双群SCF加速。上一轮完整Schur
准备仍慢于dense，本轮没有隐瞒或解决这个性能限制。

详情、IQR、复现命令和原始证据在`tmp/template-design/multiplet-chart/`。
下一步为适配Fock copy块对角化与完整占据/残差、KR/TR共同规范与工作群
生命周期；仍未完成真实分子双群SCF和完整C0/S3-S7/M0-M6、NEO/PF/CASCI。
未跑全C0、MPI/AD/并发caller，没有Git、clangd/tidy、Slurm或第三方重建。

## S3 增量：scalar Schur Fock 与 native/RKB 轨道策略

`utils/symmetry_basis.hpp` 的 SymmetryEighInto 复用现有 EighInto，在
copy 空间求解并完整复制 rows；metric 共享内核且不增加 scratch。
`scf/symmetry.hpp` 增加显式调用方资源的 SCFAdaptedOrbitals，Physical
在编译期选择原 independent/RKB 策略，完整 multiplet 占据、临时能量
排序后恢复 canonical 顺序，保留原 ElectronicFirst/sea/gap 规则。
`iteration.hpp` 的默认 steps 使用策略的 chart；纯数学 chart 头未改。
没有新增生产文件，也没有据此开放高层双群 Method 或 KR/TR 约束。

格式检查、受影响目标重建和 **50/50** 相关测试通过。实际 water/STO-3G
C2v* native spinor SCF 与 dense/RHF 能量差低于 1e-13 Eh，SOSCF 接受
17步；共享 JK 在同一非驻点的全40/约化10个复数坐标上，g/Hv 最大
绝对误差为 5.55e-17/4.44e-16。八双群的真实原子 native X2C-h2/S 与
RKB-h4/S 广义本征问题通过，后者最大归一残差 1.79e-14。
Into/SCF/response 无新增受控分配；外部库内存不宣称为零。
安装SDK的84个源头与源码一致，另有1个生成catalog；独立调用通过。

mu01 CPU0、OMP/MKL1、7组交替：NoSym RHF/UHF/ROHF 全Run变化为
-0.312%/+0.062%/+0.447%，ordinary Sym 为 -0.087%/+0.218%/-0.189%；
ordinary Sym 的E/D/F误差为0，NoSym能量及迭代数不变（未另导出D/F）。
完整Schur准备仍比dense慢，各例相对上一版变化为
-0.303%～+1.711%，scratch不变。混合微基准的 D2*/16 dense +4.007%
结果保留；同输入独立WhitenInto前后二进制完全相同，7组中位数变化
-0.014%。混合程序的上下文影响未完全定位，不作通用无回退声明。

完整支持边界、时间/IQR/误差/内存表与复现命令见
`tmp/template-design/multiplet-fock/report.md` 和 `reproduce.sh`。
仍需KR/TR与三类partner的共同规范、高层双群Method结果/checkpoint/
stability/工作群生命周期、一般active/no-pair及算符闭合，以及完整
C0/S3-S7/M0-M6、NEO/PF/CASCI。未跑全C0、并发/MPI/AD、GCC13或大体系；
goal保持active，不以本增量代替整体验收。

## S3 增量：群作用与 Kramers 的共同 Euclidean 基

`utils/symmetry_basis.hpp` 增加显式 SymmetryKramersBasisInto/Workspace，
从实际 U/Theta 和 Euclidean 正交适配基构造共同 copy gauge：实1D配对
copies，复1D配对dual sectors，二维irrep配对rows。复用MGS2/Matmul，
校验真实Gram/covariance/Theta闭合及最终partner相位；拒绝不闭合子空间，
不平均Hamiltonian。输出保留canonical列序，另给[A,Theta A]列索引；
该顺序不能直接当成原始AO的permutation。未新增生产文件或修改driver。

格式化、严格诊断构建及 **52/52** 相关测试通过。八双群在非平凡复数
copy gauge下，最大partner绝对/归一误差为2.78e-15/2.65e-15，独立
projector误差不超过4.45e-16。真实native10/RKB20的16项构造及变换后
S/h的既有Kramers输入检查通过；正反闭合rank2、短workspace、别名、
坏标签、错误Theta平方/对易、非有限/负stride/overflow与输出保持均覆盖。
scratch为(2nr+2r²+3r)个complex，正常Into无新增受控分配；安装后的
纯native consumer通过，84个安装源头与源码一致，另1个生成catalog。

mu01 CPU0/OMP-MKL1、7组交替默认全Run：NoSym RHF/UHF/ROHF变化
+0.111%/-0.144%/-0.222%，ordinary Sym为+0.056%/+0.086%/-0.077%。
能量和迭代/Fock数不变；导出的ordinary Sym E/D/F误差0。没有新函数
端到端加速结论，原完整Schur准备慢于dense的限制仍在。

详情与复现见 `tmp/template-design/kramers-basis/report.md`。该函数只
准备Euclidean共同规范；普通metric/eigh仍可能重选gauge，下一步须
联合metric/Fock与KR chart，再接高层Method、owner/version、stability/
checkpoint及工作群生命周期。完整C0/M0-M6/S0-S7、NEO/PF/CASCI仍待
完成；本轮未跑全C0、分子KR/4C完整SCF、并发/MPI/AD或大规模测试。

## 架构主干增量：默认执行迁入 H×W 绑定

本次目标是整个软件的架构改变，不是给旧方法树增加组合接口。已将实际
operator preparation、ComposedElectronicHamiltonian、准备报告及核排斥
能从外层 composition/iteration 下移到 mean_field；默认 NR 的共同
RunWithOptimizer 将 RHF/ComplexRHF、UHF/ROHF、GHF 降为固定标准 H 与实际
W 的绑定，再执行同一个数值循环。旧 one-body builder 也进入 operator-only
tuple；显式 H/S 不被替换。共改四个生产头，无新生产文件或独立 solver。

固定默认模型保留旧科学 identity；显式用户 H 仍使用自己的参数与身份。
迁移中发现并修正组合 core 固定球谐导致的兼容风险，O/cc-pVDZ 的15个
Cartesian/14个 spherical AO 与原 kernel 逐元素比较通过。核排斥、NR
core 和准备报告原实现片段保持逐字节一致。默认路径见证测试直接观察
进入 PrepareOneBody 的类型，覆盖旧参数、optimizer、结果独立存活和
显式常数项，不能仅以 Method::Bind 可调用作为迁移证据。

格式化、严格诊断构建及 **116/116** 相关测试通过：40项 composition/
mean-field、24项既有HF选择集、52项相关对称性测试，无跳过。hf_test
完整源重新编译，但完整HF/C0没有在本轮运行。安装SDK中84个源头与源码
一致，另1个生成catalog；只包含rhf.hpp的旧调用可用。旧SDK实际写出的
H2 checkpoint 由新SDK读取并续算，能量误差0；不据此宣称全模型restart
兼容均已验证。

mu01 CPU0/OMP-MKL1、7组交替，直接 backend.Run() 的RHF/UHF/ROHF全程
中位数变化为 -0.003%/-0.101%/-0.099%，既有ordinary-Sym路径为
-0.262%/+0.145%/+0.141%；native E/D/F误差均0。没有稳定实质回退证据，
也不把该小波动解释成加速。单次三个SDK消费者干净构建为60.34/58.97秒，
最大RSS为665580/672404 KiB，仅作一次观测，不作编译加速结论。

完整证据与复现见 `tmp/template-design/default-composition/report.md`。
下一步继续把named方法中的reference填充/密度/切空间及space规则归位，
使functional、linearization、响应与结果生命周期消费同一H/W/S来源；旧
入口最终只保留兼容调用。剩余账本在该目录migration-map.md/next.md。
联合KR metric/Fock/chart、高层工作群、全C0/M0–M6/S0–S7、NEO/PF/QED-NEO
及CASCI仍属原goal，未完成，不因本次主干迁移或接口数量而缩减。

## 架构主干增量：参考态规则归入 W/表示绑定

新增紧凑的 `scf/reference.hpp`，把 closed/collinear/general/KR 占据、
ROHF projector 校验、有效Fock、共同轨道更新/占据、误差和level shift
移出方法类；七个ROHF算法与校验函数体和旧实现逐字节一致。共同driver
通过 `SCFReferenceOrbitals<W>` 和 `SCFReferenceBinding<W,R>` 调用这些
规则；density blocks、物理J/K闭合与通道数来自同一局部绑定。ROHF头缩为
入口，RHF/GHF和native KR/X2C重复定义已删除，DHF自有Run也复用W filling。
RKB的metric/电子支/update和KR完整Theta约束仍保留各自的物理策略。

SMH的stacked/KR/common-orbital及paired physical anchor选择由约束/表示
决定，去掉该路径的命名方法判断。一个没有中央注册的新名字backend已
在正负spin方向执行真实ROHF+SMH，E/D/F与原ROHF一致；这里的验收证据
是实际主干调用，不是新增接口可用性。CMake安装/指纹纳入新头，无新
数值solver、动态内存池或第三方依赖。

格式化后最终源码重建，**128/128**相关测试通过，无跳过：43项
Composition/MeanField、33项既有HF选择集、52项相关对称性测试。HF的167
项完整源重新编译，运行期只执行冻结选择集。安装SDK的85个源头与源码
一致，另1个生成catalog；旧rhf.hpp-only和新reference.hpp-only程序通过。
旧SDK写出的同一个NR H2 checkpoint由新SDK续算，能量误差0。

mu01 CPU0/OMP-MKL1、7组交替：实际默认Run的RHF/UHF/ROHF中位数变化为
+0.142%/+0.290%/+0.043%，ordinary-Sym为+0.157%/+0.034%/+0.022%；native
E/D/F最大绝对和归一范数误差均0。属于小幅波动，没有稳定>3%回退证据，
不宣称加速。初次与短checkpoint启动重叠的计时完整保留在overlap-probe，
正式比较为所有build/replay进程结束后独立重跑的完整7组。

详情、误差/时间表和复现命令见
`tmp/template-design/reference-policies/report.md`。一般space、canonical
prepared functional/linearization、版本/寿命、剩余named stability/
release/embedding及初猜钩子仍需迁移；本次不等于完整ReferenceModel验收。
全C0/M0–M6/S0–S7、联合KR与群生命周期、NEO/PF/QED-NEO/CASCI仍未完成；
本轮未跑全C0、并发/MPI/AD/GCC13或大体系多线程，goal保持active。

## 架构主干增量：单粒子空间与共享准备

新增 `spaces.hpp`：AoSpace复用实际AOFrame值，traits区分物种、表示、
轨道scalar与积分scalar；结构兼容不等于数值H/metric/群已验证。
共同driver的默认frame/integral布局、one-body准备、density/Fock绑定已
接入 `SCFSpaceBinding<W,Space>`。ComplexRHF/GHF和native X2C/KR重复准备
hook已移除，composition读取同一表示scalar来源，native/RKB frame工厂
复用原MakeAOFrame身份算法。显式H的frame仍优先，KR的2C/4C选择不变。
旧GHF清零整个Storage、覆盖视图之外数据的行为也已修正：现在只清零逻辑输出区域。

格式化后固定源码的语法/优化构建通过，**131/131**相关测试通过，无跳过：
46Composition/MeanField、33既有HF选择集、52相关对称性；完整167项HF源
重新编译，未运行完整HF/C0。新增测试检查物种/scalar/表示、frame身份与
RKB缩放、直接零额外受控分配/单次phase-lift分配及释放、子视图sentinel、
alias输出保持及独立命名spin-stacked backend执行真实GHF。

安装86个源头+1生成catalog与源码一致，rhf/reference/spaces-only程序和
旧SDK实际checkpoint重放通过。mu01 CPU0/OMP-MKL1，7组交替默认完整Run
的RHF/UHF/ROHF变化为+0.020%/−0.066%/−0.003%，ordinary-Sym为
−0.273%/+0.034%/+0.271%；native E/D/F最大绝对及归一范数误差均0。
不把小幅波动解释成加速，未宣称全方法/大体系无回退或编译加速。

详情与复现见 `tmp/template-design/space-binding/report.md`。下一步仍需
actual model-selected prepared spaces、统一functional/linearization和
state/owner/version，去除solver对named Derived的残留依赖并保留UHF
初猜旋转等状态选项。backend默认局部space不等于KR4C实际prepared space；
完整B0/C0/M0–M6/S0–S7、KR/群生命周期、NEO/PF/QED-NEO和CASCI保持原范围。
本轮未跑全C0、并发/MPI/AD/GCC13、全部旧文件或大型多线程，goal继续active。

## 架构主干增量：实际迭代与响应使用参考态值

`SCFPreparedReference<W,Space>` 现在承载既有参考态几何及初猜选项快照。
内置RHF/ComplexRHF/UHF/ROHF/GHF/X2CHF的常规Run、SOSCF和其他优化器
实际收到该值；DHF的stage/迭代/优化器/SMH和普通物理响应改用原有
RkbSCFOrbitals值，KR保留原成对物理策略。普通点群内部使用准备后的
参考态类型，普通物理response也沿同一几何来源执行。没有新数值算法。

UHF初始反向frontier旋转和GHF生成初猜混合的原公式移出方法类；字段和
setter保留便利入口，同一次Run在初猜使用前只快照一次。数值分配顺序
未改，不增加新的同时存活数值缓冲。配置值无method/Mole指针、无新动态
分配，可在方法配置改变/析构后存活。旧公开四参数WithOrbitals及模型
hook函数体保持逐字节一致，具体类型回调和显式自定义geometry继续有效；
内置执行走准备后的值路径。该值不是完整H/metric/state验证凭证。

格式化、固定源码语法及优化构建通过，**140/140**相关测试通过，无跳过：
49Composition/MeanField、39旧HF选择集、52相关对称性。完整167项HF源
重新编译，未运行全部HF/C0。新增测试观察实际optimizer策略类型、四种
ordinary-Sym装饰类型、快照次数、方法析构后解析正负旋转/混合和旧hook；
旧门增补初猜混合、DHF staging/SSSS和4C SMH/KR。

安装86个源头+1生成catalog与源码一致，独立prepared-only示例和旧SDK
实际checkpoint重放通过。mu01 CPU0/OMP-MKL1，7组交替默认完整Run的
RHF/UHF/ROHF中位数变化为+0.021%/+0.158%/−0.034%，ordinary-Sym为
+0.467%/−0.217%/−0.204%；native E/D/F绝对及归一误差均0，迭代/Fock数
和result bytes未变。不作通用加速或编译速度结论。

完整证据/复现见 `tmp/template-design/reference-values/report.md`。
canonical实际model-selected spaces/functional/linearization/state/owner/
version与剩余named stability/release/embedding仍待迁移；Fock callback
仍可能依赖Derived类型。完整B0/C0/M0–M6/S0–S7、KR/群生命周期、NEO/PF/
QED-NEO/CASCI保持原范围。未跑全C0、并发/MPI/AD/GCC13或大规模多线程，
goal仍active，不因本增量通过而宣称整个架构完成。


## 参考态释放成为实际公共能力（继续 M2/M3）

本轮改变 driver/newton/composition 的实际 EmbedReference、Stability、
StableOPT、物理响应和默认通道选择：从参考态 constraint、scalar 和表示
推导转换候选，删除对具体 RHF/UHF/ROHF/GHF/ComplexRHF/KRHF/X2CHF
类名的比较。公共 reference 层拥有 spin-breaking 响应、restricted
imaginary、spin-stacked 横向/同自旋 imaginary 图和 state copy/stack；
命名入口保留原 nested policy 别名，ComplexRHF 显式 <OneBody> 写法薄转发。
这是真正的依赖/公式归属迁移，原共同 SCF/DIIS/CIAH 数值循环及发布/异常恢复
没有重写。默认 Run 和 Newton 数值主体的原始 hash 对比保留。

静态能力包括显式 ReferenceTraits::kValid 禁用检查，不能替代实际源/目标
模型 identity、frame、占据/分支和预算验证。KR 的实际 native/RKB frame
来自 Hamiltonian，复制只接受实际相等的 frame；不是 2C/4C 变换。4C
物理参数、SSSS、correction 与正能占据限制保留。结果由目标 Mole 的
allocator/budget 与 ResourceOwner 独立拥有，借用的 JK/chart 仍限于同步
callback；source/latest 与旧 snapshot 不被覆盖。

最终格式化、冻结后，以固定 Clang21.1.8/C++23 配置 -j1 优化构建；mu01
CPU0/OMP1/MKL1 相关测试 **161/161** 通过，无失败/跳过（52 Composition+
MeanField、57 HF、52 SOSCF/点群/分子对称性）。新增三项实际覆盖无命名
方法的用户参考态在四种普通释放中的运行与稳定性、两个 spin channel、
KR native 释放和错误RKB frame拒绝，另含合法/非法静态转换及旧模板写法。
首轮新增用例错误地用显式 internal options 请求自旋释放，被生产检查正确
拒绝；修正测试指定 spin-breaking，没有放宽校验。已停止/重启的构建和
早期失败日志保留，不计入最终统计。

安装SDK/旧文件续算/同源计时的最终原始记录和复现命令统一在
`tmp/template-design/reference-release/`；详细验证结果以该目录的最终
`report.md`、XML/JSON 和 source/install/binary hashes 为准。
本段不把相关选择集当作完整C0，也不声明本轮有通用加速、编译加速或进程
零malloc。完整 canonical model-selected space/functional/linearization、
state/H/frame/owner/version、联合KR/高层群生命周期、NEO/PF/QED-NEO/
CASCI 与原 M0–M6/S0–S7/B0/C0 范围保持 active/incomplete。

本轮安装SDK的 consumer、checkpoint_replay 和 rhf/reference/spaces/prepared/
release-only 七个程序构建通过；五个独立smoke均通过，旧SDK写出的同一个
NR H2 checkpoint新旧续算能量误差0。
同源单核四预热/20完整Run一批/七组交替测量（小体系、共享mu01）：

| 方法 | 默认Run中位数变化 | ordinary Sym变化 | E/D/F最大绝对及归一范数误差 |
|---|---:|---:|---:|
| RHF | -0.154% | +0.099% | 0 |
| UHF | +0.393% | -0.242% | 0 |
| ROHF | +0.130% | +0.056% | 0 |

迭代/Fock次数、结果bytes相同，未见这些小例的实质回退，不推广通用加速。
详见 `tmp/template-design/reference-release/report.md` 的绝对时间/IQR、
误差/结果内存表和原始JSON；完整C0、大规模/多线程、进程峰值和全部旧文件未测。


## 物理泛函进入实际SCF主干（继续M2/M3）

新增真实执行边界 `scf/functional.hpp`，common Run、DHF staging、优化器
响应及外部响应共用已准备的 `SCFJKPotential`/`SCFDeterminantFunctional`。
实际空间、科学identity、JK/scratch、系数/filling/固定修正值在准备时绑定；
物理trace与轨道试探能量也由该绑定提供，既有普通函数builder保留回退。
类型键为W/实际Space/JK及必要provider选项，不含完整H或命名方法；
旧静态Fock/Density/Effective hook以固定签名保留，无方法实例捕获。
DHF原局部J−K与响应组装删除，staging及密度相关Visscher报告修正保留。
显式SSSS响应选项冻结，兼容Compute没有默认level的自定义RKB provider。

Dirac模型声明RKB表示，KR的4C执行实例化实际RKB空间并核对Mole/frame；
迭代前核对problem的数据视图、经典常数及filling。原C/F/chart快照复用，
有identity的响应在每次Hv写出前与线性化点核对，缩放包装转发identity。
固定参数和小型filling值复制，不额外拥有数值；描述符容量在准备余量中
计费，scratch复用原缓冲。raw借用的存活/不可变性和任意扩展函数的科学
定义仍由调用者保证，不能据此宣称完整版本/owner/lease协议已完成。

严格组合和完整HF语法检查、改动C++格式化及冻结后的配置优化构建通过。
最终 **166/166** 相关测试通过，无失败/跳过：55 Composition+MeanField、
59 HF选择集、52 SOSCF/点群/分子对称性。独立J/K oracle覆盖实/复RHF、
UHF/ROHF、spin-stacked、native/RKB潜势及响应/能量一致；还覆盖参数快照、
frame/alias/低scratch拒绝、错误响应身份不写出和旧静态hook保留。

完整HF编译曾发现自定义RKB provider缺少显式response level，已修复该
调用约定并加入原有custom-JK/staging运行门，没有修改provider签名或放宽
检查。安装检查另发现新头漏进显式清单，已补上现有CMake安装及SDK指纹
输入；这些早期失败不计为最终证据，日志保留。

原SDK程序、旧文件续算和同源计时的最终源/安装/二进制hash、XML/JSON、
绝对时间/IQR/误差/内存与复现命令保存在 `tmp/template-design/physical-functional/`。
完整B0/C0/M0–M6/S0–S7、状态/owner/lease与Krylov版本生命周期、联合KR/
高层群生命周期、product/local-term、NEO/PF/QED-NEO及CASCI范围仍active。
不以本轮相关门替代完整C0或大规模/多线程验收。

本轮安装后87源头+1生成catalog与当前源码一致；八个独立程序构建、
六个smoke及旧SDK同一NR H2 checkpoint续算通过。单核同源四预热/20完整
Run每批/七组交替测量：

| 方法 | 默认Run中位数变化 | ordinary Sym变化 | E/D/F最大绝对及归一范数误差 |
|---|---:|---:|---:|
| RHF | +0.085% | -0.079% | 0 |
| UHF | +0.350% | +0.275% | 0 |
| ROHF | +0.086% | +0.330% | 0 |

迭代/Fock次数和结果bytes相同；绝对时间/IQR、误差、内存表及原始数据在
`tmp/template-design/physical-functional/report.md`。未观察到这些小例的
实质回退，不推广到全部方法/规模或多线程；完整C0、进程峰值、所有旧
模型文件与可选后端仍未验证。


## 固定线性化进入真实迭代流程（继续 M2/M3）

AH/TRAH方向求解、CIAH子空间、原生及OpenTrustRegion稳定性/优化器实际消费
`SCFResponseWorkspace::Linearize`的同步独占借用，复用原C/F/chart快照和
数值kernel。借用期间不能Rebase、重复绑定或旁路更换响应；响应执行前后
核对可用的科学identity，并禁止数值重入。接受/异常恢复边界先释放借用再
更新基点。内部generation标识快照更新，不冒充accepted-state科学版本。

保留原Bytes对象加owned-storage契约和全部精确预算断言，新工作区成员由
sizeof计费；固定栈借用不冒充持久分配，完整栈/进程峰值未测量。早期过计
scope容量暴露的测试失败及修正保留在日志，未放宽数值和低预算拒绝。
三个生产头和一个成熟composition测试文件改动，没有新增生产文件或算法。

最终格式化、冻结源码、固定工具链-j1优化构建后，187/187相关测试通过，
无失败/跳过：57 Composition+MeanField、59 HF、52 SOSCF/点群/分子对称性、
19 OpenTrustRegion/OpenOrbitalOptimizer。安装87源头+1生成头与源码一致，
八个同源SDK程序构建、六个smoke与旧NR H2 checkpoint续算通过。
mu01 CPU0/OMP1/MKL1、四预热/20Run每批/七组交替默认Run回归：

| 方法 | native中位数变化 | ordinary Sym变化 | E/D/F最大绝对及归一误差 |
|---|---:|---:|---:|
| RHF | -0.084% | -0.141% | 0 |
| UHF | +0.132% | -0.167% | 0 |
| ROHF | -0.045% | -0.086% | 0 |

原始时间/IQR、误差/结果容量、XML及身份hash见
`tmp/template-design/linearization-scope/report.md`。小例未见实质回退，不表示
新scope、全部迭代器、大体系或多线程的全面性能验证。未跑完整C0/all HF、
并发压力/GCC13/MPI/AD、全部旧模型文件或进程峰值；未运行Git/clangd/tidy。
BoundElectronicSCF仍借用Backend，canonical准备/owner和accepted-trial/H/
frame/branch/kernel失效协议仍待实际迁移。完整M0–M6/S0–S7/B0/C0、联合KR/
高层群生命周期、product/local-term、NEO/PF/QED-NEO和CASCI原范围不变，
goal仍active/incomplete；同步借用不是整套架构完成的凭据。


## Run准备消费固定值与结果拥有的初猜（继续 M2/M3）

常规driver和DHF在调用provider前固定本次选项、后端/JK策略、初猜状态；
已有密度直接拷入新结果的缓冲，再调用一体/JK准备，删除晚读取方法输入
的路径。内置reference策略、经典常数/固定修正在同一准备阶段取值；DHF
同时固定staging和Visscher开关，使当前执行与入口identity一致。方法的
后续配置修改和初猜释放只影响后续Run，不重定向当前求解。

两个生产头合计净增17行，无新接口、生产文件或第二数值driver，无新增
密度副本。Bytes及全部原精确预算断言保留；控制值在同步栈，完整栈/进程
峰值未测量。H/Backend/provider和显式legacy有状态hook的同步借用仍是
允许的合同；这里没有深拷贝整个方法，也没有宣称完整owner/版本失效完成。

同一新增探针源分别使用上一轮/当前两个头，三项旧实现反例均失败，当前
均通过。覆盖五种spatial实/复参考的配置/输入重设、一体回调和失败不
发布latest，以及DHF有/无显式密度的staging/修正。最终冻结源码-j1优化
构建后190/190相关门通过，保留原187项：60 Composition+MeanField、59 HF、
52 SOSCF/点群/分子对称性、19 OTR/OOO，无失败或跳过。
87源头+1生成头与源码一致，八个同源SDK程序、六个smoke、旧NR H2 checkpoint
续算通过。mu01 CPU0/OMP1/MKL1，四预热/20完整Run一批/七组交替：

| 方法 | native中位数变化 | ordinary Sym变化 | E/D/F绝对及归一误差 |
|---|---:|---:|---:|
| RHF | +0.249% | +0.119% | 0 |
| UHF | +0.084% | +0.127% | 0 |
| ROHF | -0.015% | +0.221% | 0 |

绝对时间/IQR、误差/结果容量、XML、源码/安装/二进制hash及复现见
`tmp/template-design/run-preparation/report.md`。小例不证明通用加速，完整
C0/all-HF、大体系/多线程、并发压力、GCC13/MPI/AD、全部旧模型文件及
进程峰值未跑；未运行Git/clangd/tidy/Slurm或重建第三方。完整M0–M6/
S0–S7/B0/C0、canonical state/H/frame/occupation/branch/kernel失效、联合
KR/高层群生命周期/SO3/linear、product/local-term、NEO/PF/QED-NEO和CASCI
全部原范围保持active/incomplete；继续迁移真实依赖，不以转发接口验收。


## Reference配置与普通点群选择按traits迁移（继续M2/M3）

八个旧入口实际共用SCFReferenceDriver<Derived,W,R,T>，接管W/表示/积分
标量/通道以及初始混合配置。UHF/GHF的私有配置与验证不再各写一份；
旧类名、public签名、identity常量、独有兼容hook和RKB/KR物理策略保留。
普通点群绑定与ROHF的两处占据/共享轨道处理，从内置W类型名比较改为
ReferenceTraits的constraint；新增未注册W的真实计算发现并验证这一迁移。
没有新增生产文件、数值state、solver或资源池，相关生产头4012→4001行。

同源兼容探针核对八个旧入口sizeof/alignof、通道、完整科学identity和
public签名，当前Clang ABI均不变。新增三项维护测试覆盖自定义collinear
W的H2常规/点群/CIAH实际优化、配置范围/spin/输入与快照合同，以及自定义
open-shell W的Li/点群、ROHF两通道请求拒绝与失败不发布latest。数值与旧
入口独立调用一致。错误物种/表示/标量/closure有编译期负例，未放宽原数值
或预算断言。

格式化、冻结源码和固定工具链-j1优化构建后193/193相关门通过，无失败/
跳过：63 Composition+MeanField、59 HF、52 SOSCF/点群/分子对称性、19
OTR/OOO。安装87源头+1生成头匹配，九个SDK程序构建、七个smoke与旧NR H2
checkpoint续算通过。新增driver-only实例从自定义W执行计算并保留独立
结果，实际依赖不包含命名HF头。mu01 CPU0/OMP1/MKL1，四预热/20完整Run
每批/七组交替默认回归：

| 方法 | native中位数变化 | ordinary Sym变化 | E/D/F最大绝对及归一误差 |
|---|---:|---:|---:|
| RHF | +0.150% | +0.126% | 0 |
| UHF | -0.380% | +0.154% | 0 |
| ROHF | -0.416% | +0.391% | 0 |

原始兼容/依赖记录、时间/IQR、误差/结果容量、XML、源码/安装/二进制身份
与复现见 `tmp/template-design/reference-driver/report.md`。小例不代表通用
加速或跨版本/跨平台二进制layout承诺。全部C0/all-HF、大体系/多线程、
并发压力、GCC13/MPI/AD、所有旧模型文件及进程峰值未跑；无Git/clangd/
tidy/Slurm或第三方重建。完整M0–M6/S0–S7/B0/C0、实际状态/失效、联合KR/
高层群生命周期、SO3/linear、product/local-term、NEO/PF/QED-NEO和CASCI
原范围不变，整个架构goal仍active/incomplete，不以本轮共享层宣布完成。

## 相对论执行驱动与无注册 reference（后续架构迁移）

`dhf.hpp` 的实际 RKB 执行已迁入 `RkbReferenceDriver<Derived,physical,W>`；
`krhf.hpp` 的物理轨道准备、JK/response/optimizer 执行已迁入
`KramersReferenceDriver<Derived,W>`。旧类保留兼容入口，未复制数值实现。
`dirac_composition.hpp` 删除 DHF/KRHF 名称特化，按 reference 的物种、constraint、
closure、标量、表示及静态物理参数绑定；真实 frame/metric/branch/TR/预算检查保留。
无新增生产文件、数值状态或资源池；三个生产头合计1442→1516行。

冻结源码、clang-format 和 -j1 Release 构建后，195/195门通过：65组合/mean-field、
59 HF、52 SOSCF/点群、19 OTR/OOO。两项新维护测试从未注册 W 执行
DC/DCG/DCB、KR2C/4C、实际 CIAH、失败/低预算及独立结果寿命检查。
八个旧入口的选定调用合同、大小/对齐/通道/科学身份保持一致；不承诺跨平台ABI。
安装后自定义reference程序通过；原实现生成的RKB/KR4C/KR2C checkpoint均可
由原入口和新用户reference续算，最大能量差3.6e-15 Eh。

mu01 Xeon Gold6526Y、CPU0、OMP/MKL1，4预热、20完整Run/批、7组交替：

| 算例 | before/after中位数 μs | 变化 | E/D/F最大绝对及归一误差 |
|---|---:|---:|---:|
| DHF DC | 7285.191 / 7265.887 | -0.265% | 0 |
| DHF DCB | 21117.633 / 21120.903 | +0.015% | 0 |
| KR DC | 7301.744 / 7286.973 | -0.202% | 0 |
| KR 2C | 9089.952 / 9056.870 | -0.364% | 0 |

RHF/UHF/ROHF dense与C2v对照变化均在±0.3%内；对象与结果计费字节不变。
无通用加速声明。文件/安装/二进制身份、IQR、原始误差、XML和复现命令见
`tmp/template-design/relativistic-driver/report.md`。全部C0、大体系/多线程、
MPI/AD/GCC及进程峰值未测。默认RKB仍有旧的一体准备选择分支；完整状态/失效、
联合KR/群生命周期、NEO/PF/QED-NEO、CASCI等原目标仍active/incomplete，
不能把本轮实际执行共享当作整个H×W×Sym架构完成。

## 默认 RKB 准备路径迁移

上节记录的默认 RKB 一体准备旁路已删除。默认入口选择小型静态
`DefaultDiracModel<W,physical>`，将固定光速 core、full/omit SSSS Coulomb、
Gaunt/Breit 与核排斥交给现有组合模型的 `Into`/`WithJK`。SMH/响应权重同样
来自实际模型；原物理核、电子支、staging、Visscher 与显式 custom-JK 类型保持。
旧 identity 兼容仅留在默认入口，模型自身保留完整算符/参数 identity；新增
跨参数 identity 和默认/显式响应的双向错误绑定拒绝，不能跨 backend 丢失物理身份。
两生产头993→1012行，无新增生产文件、solver、数值缓冲区或资源池。

最终格式化、源码冻结和单线程 Release 构建后197/197门通过：67组合/mean-field、
59 HF、52 SOSCF/点群、19 OTR/OOO。新增两项维护测试覆盖六静态配置的原一体
积分对照、默认/显式模型的实际Fock/响应、identity拒绝、alias/低预算、SSSS省略、
Visscher、staging、custom-JK原类型和CIAH真实Newton步。八个旧入口的选定合同、
大小/对齐/通道/旧identity一致。安装SDK及原实现默认RKB checkpoint续算通过，
最大能量差3.6e-15 Eh。

mu01 Xeon Gold6526Y、CPU0、OMP/MKL1，4预热、20完整Run/批、7组交替：
DC/DCG/DCB的full/omit SSSS与Visscher共7例，E/D/F最大绝对及归一误差均0，
中位数变化+0.030%～+0.408%；dense/点群对照在±0.5%内。受控结果字节不变，
无通用加速或进程峰值声明。详细时间/IQR、源/安装/二进制身份、原始JSON/XML
及复现见 `tmp/template-design/default-dirac/report.md`。

全部C0、大体系/多线程、MPI/AD/GCC和进程峰值未测。完整状态/失效、联合KR/群、
SO3/linear、product/local-term、NEO/PF/QED-NEO与CASCI原范围仍active/incomplete。
固定NEO/CQED源脚本已另存只读哈希审计，未执行或复制进生产；这不算多物种实现。


## 原生多物种数值基础（M2/M3 继续，独立能量 gate 未通过）

`mol/system.hpp` 将 typed AO space、粒子数、质量及显式经典势源分开，
`SpeciesOneBodyInto` 通过既有 GTO 组装 S 与 T/m+V，独立源快照不改写量子核电荷。
`scf/product.hpp` 将真实 mixed s1 ERI 绑定到双向 Coulomb 收缩；物理自旋密度先
求和，跨物种无 exchange，电荷积只计一次。ProductReference 展开局部 closure，
编译期拒绝重复 species。原有同种 JK/closure 保留，pp J−K 在单质子情形仍计算。
这部分包含真实 core/ERI/J/Fock 执行，不代表 Product 的高层 Method 或联合迭代已完成。

准备及数值内存有显式 allocator，跨物种执行仅需 (ns²+nt²) doubles scratch。
GTO 任务 metadata 是预算约束的壳组合，batch scratch 有界；不宣称大体系 direct。
原始 Mole/selection/数值视图由调用者保持存活。线程使用现有能力快照和 MKL 局部
scope，已有 team 不再创建 team，独立 workspace 并发要求 backend 许可。

Clang21.1.8/C++23/libstdc++13.3/libomp/MKL2025 LP64/xsimd14.3，mu01 Xeon6526Y
CPU0，-j1 Release；格式及安装版 SDK 消费者编译通过。213 项维护测试通过且无跳过：
Composition/MeanField71、HF59、SOSCF/点群52、OTR/OOO19、JK12。新增解析高斯、
81 shell 跨批、异物种/错 frame、质量/计数/预算/alias、负 stride 和双向响应测试。

PySCF2.14 独立核与 dense 公式使用统一的单位范数 Cartesian AO；原始 d+ 输出先
做明确的基坐标转换，再形成初猜密度。HeHHe+/def2-SVP/PB4-D 和 LiH+/STO-3G/
PB4-D 的 metric/core 最大绝对误差 ≤1.776e-15，mixed ERI ≤1.332e-15，J/F ≤2.502e-12。
但两组独立总能差为3.777e-10/2.543e-10 Eh，超过冻结1e-10门槛，**此 gate 保持失败**。
PB4-D metric 条件数4.923e5，密度最大984/1114；用同一 packed pp 积分独立扩展累加，
原有 double s8 J/K 给出的 pp 自作用能误差为2.330e-10/9.431e-11 Eh，另有独立积分/
收缩舍入差。ContractS8 与 before 快照逐字一致，未改变生产精度、投影、输入或阈值。
这些初猜不是收敛耦合 NEO，不把矩阵通过冒充能量通过。

跨物种稳态中位数25.305/5.283 μs，scratch6800/5288 B，热执行受控新增分配0；
阶段受控 live/peak 为1696248/2330224、677192/810120 B。共享默认资源含 Mole/basis/
控制块，live/peak 为1754112/2388088、715976/848904 B，不与嵌套阶段字节重复相加。
已知常驻第三方 JK payload301360/297432 B，准备阶段及 vendor 无界内部 scratch 另计；
两例进程观察峰值24320 KiB，不能把受控字节解释为进程硬上限。

相同源码电子控制作7组交替测量，每进程预热4次、每组20次完整 Run；own 编译进程
结束后计时。RHF/UHF/ROHF 的 E/D/F 误差0，native 中位数变化+0.027%/−0.325%/+0.036%，
C2v 为+0.161%/−0.184%/−0.034%，不声明通用加速或编译提速。原始数据、命令、XML、
源码与安装/二进制 hash 及非零退出的能量检查保存在 `tmp/template-design/multispecies/`。

本阶段不宣称通过全部 gate。未跑完整C0、大体系、MPI/AD/GCC13；Product 联合 SCF、
CDIIS/CIAH/TRAH、N-PP、导出、PF/CS/PN/QED-NEO、CASCI 与统一群/失效生命周期仍未完成。
原完整 M0–M6/S0–S7/B0/C0/C0–C7 目标保持 active/incomplete；没有 Git、clangd/tidy、
Slurm 或第三方重建。


新增实际 response-domain 增量：同一 RKB workspace/chart 支持显式完整
Dirac stationarity 坐标，物理 DC/Gaunt/Breit response 不变；默认冻结电子
路径保留。报告选定空间/spin/TR 与 exact/approximate/Jacobian 域，冻结
linearization kind；完整 Dirac 鞍点拒绝普通 StableOPT 下降。有限差分、
失败行为、旧 gate 和 installed SDK 证据存于
`tmp/template-design/response-domain/`。完整 branch-aware minimax 优化、
全部原始 S3/S4-S7/CASCI 门槛仍未完成，早先 NEO fixed-core 能量失败保持失败。

双群 KDIIS 增量：实际支持八个固定轴双群的 native/RKB 联合坐标，沿用
原拟合与指数旋转；复用 chart 的等距梯度/曲率/密度响应，处理 TR 三类
关系和非连续电子分支。Reset 清历史并重绑定，预检完整 metadata alias，
准备预算包含保守预留的全部 map 与 scratch。零旋转梯度新增直接归约。
Be/6-31G、水分子、独立谱指数/有限差分、安装后 SDK、旧 KDIIS/默认路径
保留验证及真实计时见 `tmp/template-design/double-group-kdiis/`。
SMH/其他 X2C/外部 joint optimizer、完整 minimax 及原始 CASCI/NEO/PF 门槛
仍未完成；不覆盖此前未通过的 fixed-core 能量门槛。


双群 SMH 增量沿用现有中心模型、whitening 和 Jacobi 微核，统一消费
实际 native/RKB multiplet/TR chart，不按方法名新增求解器。八组分子控制、
独立 linked-Jacobi、非连续电子/海态、空 chart、受控分配/预算、metadata alias
和私有 C/D 失败发布均纳入维护测试。完整冻结后的 Release、安装后 SDK
及旧默认/SMH 数值与性能保留证据见 `tmp/template-design/double-group-smh/`。
其余 X2C/外部 joint optimizer、完整 minimax 和原始 CASCI/NEO/PF 门槛
仍未完成，先前 fixed-core 能量失败仍保留。


双群 OTR 增量修复实际实数切空间被按普通复数空间展开的问题；优化与
稳定性转换统一沿用物理 chart，原 gradient/Hv、旋转、资源与提交逻辑保留。
response 的公共 alias 预检覆盖完整映射 metadata。OOO 的矩阵 adapter
未实现联合 row/TR lift，现提前明确拒绝，而非错误实例化普通 chart。
独立 Hessian、共同驻点分子对照、安装后 SDK 与旧路径保留证据见
`tmp/template-design/double-group-otr/`。原 Be 对照失败记录保留；其 DIIS
负曲率和两个严格 4C 收敛个例单独报告，不用更改容差掩盖。
这不完成所有 SCF/CASCI/NEO/PF 门槛，之前 fixed-core 能量失败仍保留。

Be 严格收敛问题经独立诊断定位为重复对角化造成的密度抖动；共享
orbital-step 驱动新增物理规范化后的两次原容差确认，不放宽判据。固定
同一密度、显式释放到 NoSym 后从头计算 JK/能量作对照，避免把沿软模
移动的另一次 SCF 当作同一数值点。原失败与64/256周期日志保留。


X2C H/W/S 增量沿用实际 SAP/SNSO/AMF/MP/MMF 数值核，补齐
OneBody 对称性注册。MP 的 LL/LS、MMF 的冻结密度和 LL/LS 由
composed model 同步转发给已准备的群/TR action；只检查，不复制或投影。
标量 SFX2C1e/SFX2CSAP 通过普通点群路径。
新增精确验收范围、错误拒绝、Release/安装 SDK、旧路径保留与时序原始
结果位于 `tmp/template-design/double-group-x2c/`，以最终 report/identity
实际通过项为准。并未完成整个 S3/C0 或后续 CASCI/NEO/PF，原 PB4-D
能量 gate 仍保持失败；OOO 联合 lift、一般旋转群和完整 Dirac minimax
仍属于剩余项。
