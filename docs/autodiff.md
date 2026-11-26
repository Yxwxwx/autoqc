# 自动微分：affine、GEMM 与局域打包

`utils/autodiff.hpp` 提供 `AffineJvpInto<T>` 和 `AffineVjpInto<T>`，支持
float、double 及对应复数，求导数学映射
`alpha * (conjugate_x ? conj(x) : x) + beta * y`。
这是有限输入、有限中间值域内的导数接口；不改变 `CopyInto` 对 NaN/Inf、
零系数跳过读取和允许原地操作的 primal 契约，也不宣称对这些特殊值求导。

```text
-DAUTOQC_ENABLE_AUTODIFF=ON
-DAUTOQC_ENZYME_PLUGIN=/absolute/path/to/ClangEnzyme-21.so
```

组件为 `autoqc::autodiff`。Enzyme 仅用于编译该组件，默认构建仍关闭 AD；
普通消费者链接预编译导数，无需自行加载插件。可选组件随 CMake 导出，
插件 SHA256 和启用状态进入 SDK 构建身份。当前工具链验证限 Clang 21.1.8。
实现保存在同一个头文件中；CMake 仅在构建导数组件时编译该头文件并加载插件。
基础 AD 与方法导数组件均显式关闭 Enzyme 默认开启的 derivative fast-math，
并保留 `-ffp-contract=off`；插件身份与严格浮点策略共同参与 SDK 缓存指纹。

- x、y、alpha、beta 均活动，长度和共轭标志为常量。
- JVP 覆盖输出 tangent；VJP 累加输入及两项系数 adjoint，保留 seed。
- 复数使用实内积定义，覆盖共轭和零 alpha/beta。
- 输出、adjoint、workspace 彼此及与所有只读输入不得重叠；
  所有 shape/overflow/workspace/alias 检查先于写入。
- JVP 工作区为 N 个 T，VJP 为 2N 个 T，分别通过
  `AffineJvpWorkspaceElements<T>` / `AffineVjpWorkspaceElements<T>` 查询。
  工作区不拥有数据，调用者可放入现有 `ModuleMemoryPlan` 的 worker/phase slot。
  VJP 重算 primal，无跨调用 tape；调用返回即可复用工作区。
  这些数值仅计调用者缓冲，不包括编译器栈帧和 C++ 异常运行时。

## 实现边界

JVP/VJP 作用于实内积定义的数学映射，复数共轭不按全纯导数处理。有限域内采用显式
实虚部分量计算，避免编译器复数 runtime 及临时构造引入隐藏 tape；此约束不改变普通
NDArray 的特殊值语义。VJP 重算 primal，返回后不保留跨调用 tape。

日常测试位于 `unit_test/utils/autodiff_test.cpp`，用一个实数和复数仿射用例
核对解析 JVP/VJP、实内积对偶、共轭及活跃系数。组件为可选配置。
GTO 生产 AD 不在当前范围，梯度积分应由积分库明确实现并验证。

## GEMM custom rules

`GemmJvpInto<T>` / `GemmVjpInto<T>` 对连续 row-major、无转置的
`C = alpha*A*B + beta*C_old` 求导，`dimensions={M,N,K}`。
支持 float、double 和对应复数；原有重载的 **alpha/beta 为常量**；下述 array 重载将二者设为活跃数值。
复数仍用实内积 `Re sum(conj(x)*y)`，不把转置当作共轭转置。

- 常量重载的 JVP 覆盖 `alpha*(dA*B+A*dB)+beta*dC_old`。
- VJP 累加 `conj(alpha)*seed*B†`、`conj(alpha)*A†*seed`、`conj(beta)*seed`。
- 输入与所有 adjoint/output/workspace 必须分离；只读输入可以共享。
  输入 spans 精确为 M*K、K*N、M*N，adjoints 与相应输入同长。
- JVP workspace 查询 `GemmJvpWorkspaceElements<T>(dimensions)`，为 M*N 个 T；
  VJP 查询 `GemmVjpWorkspaceElements<T>(dimensions)`，为 2*M*N 个 T。
  分别用于重算 primal，以及 primal/私有 seed。VJP 不改变调用方 seed；无跨调用 tape。
- shape、LP64 范围、字节溢出、alias、工作区及空 backend 先于写出检查。
  运行中 backend 故障抛出 ArrayError，此时部分输出可能无效，不承诺事务回滚。
- 常量重载中，零 M/N 不写输出；K=0 或 alpha=0 不贡献 A/B adjoint；beta=0 不读旧 C。
  本接口的微分域仍为有限输入/中间量，不改变普通 Matmul 的特殊值契约。

在隔离的 Enzyme TU 内实际注册 primal、forward、augment、reverse，并通过 Enzyme
编译调用。固定调用结构明确包含 primal/shadow 指针，shape、常量 scale 与 backend
只用于离散绑定，数值 A/B/C/output 的 shadow 均显式传入；不把数值 workspace 标 inactive。
augment 重算 primal 后返回空 tape；当前 JVP/VJP 各执行一次 primal 和两次 derivative GEMM。
这不是最少 GEMM 次数或高性能验收声明。

`DerivativeGemm<T>` 沿用 `BlasGemm<T>` 的现有函数指针 ABI，默认由调用方编译配置选择
已有 Native/MKL/OpenBLAS 后端，不在 AD 组件中重造 GEMM 或加载编译插件。
调用方保留其 BLAS 线程 scope；组件不设置进程级线程数、不调用 MPI/HDF5、不隐式分配数值缓冲。
后端必须实现该 ABI 的 N/C 操作与错误返回；用户通常保留默认参数。
第三方 BLAS 内部容量独立于这里的 caller-owned workspace。

上述紧凑矩阵重载不携带 N/T/C 或 stride 参数；一般矩阵/Matmul 重载见后文，
batch 与二阶规则尚未提供。生成 MP/CC E/R 与 ActiveC AO2MO 的组合见文末。
普通用户继续链接预编译 `autoqc::autodiff`，不需要自行安装或运行 Enzyme。

### 活跃 alpha/beta

同名 array 重载接收 `scale={alpha,beta}`：JVP 另收 `dscale`，VJP 另收调用方的
`span<T,2> scale_adjoint` 并累加，不要求初值为零。其余 add-to、seed、alias、
资源和 backend 规则保持一致。

`GemmJvpWorkspaceElements<T, true>(dimensions)` 为 3MN 个 T，
`GemmVjpWorkspaceElements<T, true>(dimensions)` 为 4MN 个 T；默认模板参数仍为 false，
原有常量接口的容量和调用方式不变。额外槽位是活跃 product 与其 shadow、primal 输出，
VJP 再保存 seed 的私有副本；所有 numeric workspace 明确传入 Enzyme。

构建时让 Enzyme 对 `P=A*B`、`C=alpha*P+beta*C_old` 的组合求导，
复用已注册 GEMM product 和既有 affine kernel，不另写一套标量梯度。
`dC=dalpha*P+alpha*(dA*B+A*dB)+dbeta*C_old+beta*dC_old`；
两个标量伴随分别累加 `sum(seed*conj(P))` 与 `sum(seed*conj(C_old))`。
即使 alpha 或 beta 数值为零，相应标量的导数一般仍非零，不能丢掉 product/旧 C。
只把 alpha/beta 明确设为常量的旧接口才使用相应零系数跳过读取。

准备好的 product 调用描述符在 AD 入口外构造；入口只读取固定 shape/backend，
数值 product、output、scale 都保留显式 shadow。当前验证是组合的一阶导数；
不能据此宣称自定义规则已支持 HVP 或完整 MP/CC 微分。

## affine pack/unpack 的存储伴随

显式包含 `utils/ndarray.hpp` 后，`PackRangeJvpInto<T>` /
`PackRangeVjpInto<T>` 对现有 `PackRangeInto` 的逻辑窗口求导。
支持四种标量、任意动态 rank、非零 origin、转置、负 stride 和共轭。
方向和输入 adjoint 对应完整 `Storage()`，而不是只有逻辑 shape 的连续副本；
重复地址或 broadcast 的 VJP 将每次读取的 seed 加回同一个物理地址，
共轭读取将 seed 共轭后加回。这是未归一化的真实伴随，不是普通 unpack 或对称投影。

`UnpackRangeJvpInto<T>` / `UnpackRangeVjpInto<T>` 将覆盖操作表达为
`new_storage = old_storage` 后，向窗口指定的物理地址写入 packed 值。
layout 必须不共轭且可证明不重叠。JVP 保留窗口外的旧 storage tangent；
VJP 将被覆盖地址的 seed 加到 packed adjoint，其余 seed 加到 old-storage adjoint，
被覆盖地址不贡献 old-state adjoint。空窗口是旧 storage 的恒等映射。

- Pack 的输出数 K 为窗口长度；unpack 的输出数 N 为完整 storage 长度，包含 padding。
  `RangeJvpWorkspaceElements<T>(output_count)` 为 output_count 个 T，
  `RangeVjpWorkspaceElements<T>(output_count)` 为两倍，用于 primal 和私有 seed。
- JVP 覆盖输出，VJP 累加 adjoint 并保留调用者 seed；同步返回后可复用工作区，
  不保存跨调用 tape，不申请新的数值堆内存。
- 每次调用先检查借用 metadata 的边界、shape、overflow、工作区及 alias；
  所有写缓冲彼此分离，并与全部输入 storage、shape/stride metadata 分离。
  调用者负责这些借用数据的寿命和调用期间不变性。
- 每次并发调用必须有独立输出和 workspace；单次 pack reverse 由一个 owner
  累加重复地址，不依赖 atomic。此接口没有隐藏 MPI、HDF5 或线程设置。

规则在隔离组件内实际注册到 Enzyme，primal 复用现有 range helpers；
普通 NDArray 的实现和依赖保持不变。该能力只覆盖 affine 存储映射，
不等于非 affine s8、一般 selection、完整 Matmul 或 MP/CC/ActiveC 的导数，
也不宣称支持二阶方向规则。

## 局域 Matmul 布局规则

`MatmulJvpInto<T>` / `MatmulVjpInto<T>` 接收三个动态 rank-2 只读 NDArray，
对应 `alpha*A*B + beta*C_old`；本重载中 alpha/beta 为常量。
输出 tangent 和 seed 为长度 MN 的 row-major 逻辑矩阵，方向与 adjoint 则分别
对应 A/B/C_old 的完整底层 storage。输入允许非零 origin、padding、转置、
共轭/adjoint、负 stride，以及 broadcast/重复地址；VJP 将重复读取贡献相加，
不把同尺寸或同地址描述符当成可交换的物理空间。

常量系数 VJP 的可选重载在 `c_old` 后接收 `std::array<bool,3> active`，
分别选择 A/B/C_old 的 cotangent。未选择的 adjoint 保持原值；所有 adjoint
仍须有完整 storage 长度并通过相同别名、容量和 metadata 检查。工作区沿用
原查询的最坏情况容量。选择来自数学依赖，不按输入或 seed 的数值是否为零判断；
Enzyme 的同一个 Matmul custom reverse rule 跳过未选择的矩阵乘和写回。
原重载的 ABI 和全部输入求导语义不变；活跃 alpha/beta 重载仍计算全部输入。

primal 和导数规则复用 `ArrayMatmulInto` / `DescribeMatrix` 的现有 N/T/C 后端与
显式 packing。对可证明不重叠的输入，reverse 直接向对应 stride 的物理 adjoint
做 beta=1 矩阵乘；必要的输出转换由已有 Matmul packing 完成。非重叠性无法证明时，
使用显式的逻辑梯度缓冲再由一个 owner scatter-add。共轭输入的梯度使用实内积：
先得到逻辑矩阵的 adjoint，再以共轭 pullback 返回物理 storage。
C_old 的合法非重叠 adjoint 复用已有 CopyInto 的连续/stride 路径；
只有重复地址需要逐项归并。

`MatmulJvpWorkspaceElements<T>(a,b,c_old)` 为 MN 加 forward 所需 packing，
`MatmulVjpWorkspaceElements<T>(a,b,c_old)` 为 2MN 加各阶段 scratch 的最大值，
后者包括必要的输入/输出 packing 或逻辑梯度归并缓冲。所有数量单位为 T；
不是把顺序执行的每次 GEMM 工作区相加。连续 NN 布局无需额外 packing，
保留 MN/2MN 容量。工作区查询和执行均检查 shape、overflow、BLAS 范围；
所有 storage、seed、输出、workspace 及原始 shape/stride metadata 的非法 alias
在写出前拒绝。并发调用各自拥有输出/workspace，调用者遵守后端 concurrent_calls
能力与已有线程 scope；接口本身不创建 team 或修改 BLAS 线程数。

JVP 覆盖输出，VJP 累加三个 storage adjoint、保留 seed 和 storage 未被逻辑输入
引用的部分；C_old 的 padding 不属于数学输出，因此没有输出侧恒等贡献。
需要整块 storage 的部分覆盖语义时，显式组合前述 UnpackRange 规则。
运行时后端失败可使输出或工作区部分无效，不承诺事务回滚。

这些规则实际注册到隔离的 Enzyme 组件，并使用显式 primal/shadow buffers、
固定大小 descriptor 和可复用 scratch；不保存跨调用 tape。常量接口之外的活跃系数重载见下节；当前 Matmul
尚未提供 batch、非 affine selection/压缩布局或二阶规则；
连续 NN GEMM 原有的 active alpha/beta 接口仍可使用。完整方法导数和 ActiveC
需要后续组合，不能由本 primitive 的通过推断完成。

### Matmul 的活跃 alpha/beta

同名 array 重载接收 `scale={alpha,beta}`；JVP 再接收 `dscale`，VJP 再接收
`span<T,2> scale_adjoint`，累加两个系数 adjoint。形状/stride 等 metadata 固定，
A/B/C_old 及两个标量都活动。原常量接口与查询的容量和 ABI 保留；显式
`MatmulJvpWorkspaceElements<T,true>` / `MatmulVjpWorkspaceElements<T,true>`
查询新重载，`<T,false>` 等价于原 `<T>` 查询。

一般布局由 Enzyme 对 `P=A*B`、`Q=logical(C_old)`、
`Y=alpha*P+beta*Q` 的组合求导：product 复用已注册 Matmul，Q 复用 range pack，
最后复用 affine kernel。没有另写一套标量梯度。α/β 即使为零，仍须计算其导数
所需的 P/Q；这与明确将系数设为常量时的零系数跳读语义不同。

一般布局工作区为 JVP `5MN + forward_packing`、VJP
`6MN + max_phase_reverse_scratch` 个 T；分别存放 product 及其 shadow、
逻辑 C_old 及其 shadow、primal 输出，以及 VJP 的私有 seed。
数值 workspace 保持显式活动，VJP 将两个内部 adjoint 槽清零后交给 Enzyme。
无跨调用 tape，用户 seed 保留，外部 storage 与 scalar adjoint 都是 add-to。

三个输入均为连续 row-major 且无需复数共轭时，直接复用现有 active GEMM，
只需 `3MN/4MN` 个 T。可带非零 origin 和额外 storage；只对实际逻辑区间
求导，padding adjoint 保留。布局选择是离散绑定判断，不进行运行期 AD。
所有分支均在写出前验证完整 storage、metadata、输出、系数 adjoint 和工作区
之间的 alias/容量，且继承现有 backend/thread scope。

## 方法层导数

MP2 的生成 E/R 数值导数在 `mp/response.hpp` / `autoqc::mp_autodiff`，
见 [mp.md](mp.md)。该组件依赖基础 `autoqc::autodiff`；基础组件仍可独立使用。
两者共用隔离编译时的 Enzyme ABI 声明和 buffer alias 检查，不让 utils 包含物理方法。
方法的完整分子导数与隐式响应仍需后续接入；ActiveC 及物理参考更新见下节。

## AO2MO 的 ActiveC

`ao2mo/response.hpp` 在现有变换层组合 Matmul 的一阶规则，逐次读取当前 C，
覆盖四条系数腿、0/2 槽共轭、列选择、重复地址和实 AO→复 MO 的 pullback。
数值 scratch 由调用方提供；没有跨调用 tape，也不为普通 AO2MO 强制启用 AD。
具体 API、容量、共同 C 的梯度累加和当前 resident 限制见 [ao2mo.md](ao2mo.md)。
标量 GHF 的四通道值/JVP/VJP 及物理复数轨道方向验证现已接通；
`wick/orbital.hpp` 将其与当前 C 的 h、物理 Fock、Eref 更新及 JVP/VJP
组合，覆盖四类标量参考和实际 model；资源、寿命与 resident 限制见
[wick.md](wick.md)。这不是完整相关能梯度：方法绑定、振幅隐式响应和
实际轨道 chart 仍需上层组合。

## Frozen local contractions

`utils/einsum_response.hpp` adds `EinsumJvp/VjpWorkspaceElements<T>(plan, inputs)`
and `EinsumJvp/VjpInto<T>`. They borrow the existing immutable `EinsumPlan`,
including a consteval plan, and execute its frozen tree. They do not search a
path, build an AD graph or differentiate PMR/allocator metadata. Nonlinear nodes
use the existing compiled Enzyme Matmul providers; affine transport and unary
sums have explicit linear pullbacks. Include/link `autoqc::autodiff` when calling
these functions. Ordinary primal einsum needs neither this header nor AD linking.

Directions and adjoints address full original input storage. Tangent/seed use
logical row-major output order, independently of the primal output binding.
`alpha` is constant: JVP overwrites the derivative of `alpha*expression`; VJP
adds its real-inner-product pullback and preserves seed. Equal complete adjoint
spans may coalesce repeated input ports; partial overlap is rejected. Readonly
inputs may overlap. Input, control metadata, output and scratch aliases are
preflighted before writes. Raw borrowed data/metadata must remain alive and
immutable throughout the call. Backend failure can invalidate partial results.

The selected VJP overload accepts one activity bit per input before the
workspace argument. Supply full adjoint storage for active inputs and empty
spans for inactive inputs. The frozen tree still reads the primal inputs.
Its reverse traversal skips branches without an active leaf. The workspace
query returns the same worst-case capacity for either overload.

Let P be the sum of all internal node sizes and S the sum of full leaf storage
lengths (counting each formal input port). For each binary node let Q be its
existing packing count, and M/N/K its collapsed matrix sizes. The explicit
resident reservation is `2P + max(2Q+2MN)` for JVP and
`2P + S + max(2Q+4MN+2MK+2NK)` for VJP, in scalar elements. Unary-only nodes
need no matrix scratch. Empty logical output needs zero; an identity/permutation
JVP may need zero scratch even for nonempty output. These are conservative
reservations, not a claim of minimal liveness memory. Inputs, outputs, plan
metadata, allocator backing and vendor runtime memory are separate.

The traversal retains only needed computations: pullbacks read child primal
values and child directions, so the terminal value/tangent is omitted; JVP
still computes its terminal tangent. Derivative-only Matmul providers also
omit their private primal result through a compile-time specialization.
Active-scalar compositions retain the primal result they consume. Public
workspace queries remain conservative and unchanged; scratch contents are
not returned primal values.

Primals are recomputed; private full-storage leaf and intermediate cotangents
are zeroed before reverse, then merged by one owner. Padding is preserved.
Direct affine matrix layouts reuse N/T/C; other layouts reuse the plan's pack
and scatter their adjoints, including negative/broadcast/diagonal/conjugate maps.
Batches and nodes run serially outside BLAS; existing backend capability/thread
scopes constrain BLAS calls and reuse an enclosing OpenMP team. No new team,
atomic scatter, persistent tape, metadata growth or numerical heap allocation
is introduced by traversal. This first derivative path is resident/local;
distributed AD, bounded outcore, active alpha and HVP are not supplied here.

Generated contraction plans in `cc/kernels.hpp` expose `JvpWorkspaceElements`,
`VjpWorkspaceElements`, `JvpInto` and `VjpInto` for their existing E/R bindings.
They reuse those same prepared term plans, constant exact-emitted coefficients
and one shared scratch area; JVP additionally reserves one logical output panel.
Complete input/port validation precedes term accumulation. This differentiates
the supplied algebraic E/R inputs, not molecular preparation, SCF iterations,
implicit amplitude response or a total orbital energy. Full four-reference
method gradients and the final PySCFAD comparison remain separate gates.

Native PSA SD coordinate transport is provided separately in `cc/response.hpp`:
its storage VJPs are the actual transposes of Expand and R[1] Project, with
arbitrary seeds and real-inner-product complex conjugation. The projection dual
is not substituted for Expand's adjoint. See [cc.md](cc.md) for buffer contracts
and the independently checked fixed-F/g ROCC E/R derivative composition; total
molecular response and OO are still incomplete.

Noncanonical MP2 block-Fock E/R plans in `mp/kernels.hpp` use the same frozen
contraction derivatives as CCSD, with full oo/vv matrices active instead of only
diagonal eps. The existing `mp_autodiff` finite-provider ABI is unchanged; these
new plans link `autoqc::autodiff`. See [mp.md](mp.md) for the four representations
and the distinction between raw RS E/R derivatives and a relaxed total gradient.

`SCFOrbitalChart::RotateJvpInto/RotateVjpInto` supplies the exact first-order
coordinate transport for its actual ordered pair product, using an analytic
real-linear rule. It composes with the compiled Enzyme contraction/AO2MO rules;
it does not differentiate a surrogate matrix exponential or SCF iteration
history. Storage/seed/workspace contracts are in [scf.md](scf.md). General
correlated implicit gradients, OO and relaxed HVP remain separate requirements.

## 对称坐标的线性传输

`utils/symmetry.hpp` 的 `ConvertSymmetryJvpInto/VjpInto` 给显式展开、规范
取样及归一化/未归一化投影提供真实线性规则；支持纯置换/符号的复数振幅
布局，继续拒绝复数实-Coulomb 八重对称声明。规则不需要 Enzyme，且无动态
映射、scratch 或跨调用 tape。原始 storage 与逻辑 payload 的导数坐标、
add-to、alias 和归一化见 [ndarray.md](ndarray.md#显式转换的线性导数)。

`mp/orbital.hpp` 的 `MP2OrbitalWorkspace` 将生成非正则 E/R、独立振幅坐标和
上述物理字段绑定，提供值/JVP/VJP；参数缓存以实际数值 revision 失效。
实分子四参考测试以 GMRES 解 t/z，并经物理 C 与真实 chart pullback 验证
RSMP2 总能方向导数（含 singles、冻结及有序子集）。高层 `OO(MP2(ref)).Run()`
复用该链，先解 t/z，再以真实 chart 梯度执行固定坐标 BFGS；明确保留 singles，
不证明 Hylleraas/CC/HVP/MPI/OOC AD 完成。
接口、内存和关联空间边界见 [mp.md](mp.md#当前物理轨道的-rsmp2-绑定)。

`MP2Functional::kHylleraas` 的 doubles-only 路径显式微分完整驻定泛函，
在生成 E/R 导数之外组合 Hilbert metric 的固定线性/双线性规则；它不是只冻结 t
微分 MP2 线性能量。其复数实值输出、度量和与 RS/singles 的区别见
[mp.md](mp.md#doubles-only-hylleraas-oo-mp2)。当前仍无 relaxed HVP 或 MPI/OOC AD。

`cc/orbital.hpp` 将现有生成 CCSD E/R 的 JVP/VJP 与当前轨道物理字段及独立振幅
连接，覆盖 R/U/G 与 ROHF PSA 的真实线性映射伴随；契约见 [cc.md](cc.md)。
现可用 `CCSDOrbitalWorkspace::AdjointInto` 在验证收敛的 CC 根上解伴随，
组合物理字段和实际 chart 的 VJP 得到固定几何的轨道梯度；尚无高层 OO/HVP。

`cc/orbital.hpp` 的实验性 `OO(CCSD(ref))` 已将当前轨道、真实 CC 根伴随和 chart
pullback 接成拥有结果的本地 KeepSingles 流程。q/z 仅在接受点提交，失败回溯需恢复
并重新验证上一点；报告明确区分内层、外层和数值结果有效性。它没有实现 relaxed
HVP、相关 MPI/outcore AD 或普遍收敛保证；接口与资源限制见 [cc.md](cc.md)。

实 RHF doubles-only OO-MP2 的首批实际 PySCFAD 总能/完整轨道梯度交叉验证
见 [mp.md](mp.md)。它使用相同 AO 数据与真实 pair chart，区分驻定 Hylleraas
pullback 和参考实现的迭代微分；不能据此宣称默认 RS、CC、HVP 或所有 JAX
路径的验收完成。

## 冻结收缩图的 directional VJP

`EinsumVjpJvpWorkspaceElements<T>(plan, inputs)` 和
`EinsumVjpJvpInto<T>(plan, inputs, directions, seed, seed_direction, adjoints,
workspace, alpha, gemm)` 计算
`adjoints += D[J(x)* seed][directions, seed_direction]`，即
`(D J(x)[directions])* seed + J(x)* seed_direction`。星号是实内积伴随，
复数方向同时包含实部与虚部；`alpha` 保持常数。seed 和 seed_direction 采用
稠密逻辑输出顺序，directions/adjoints 对应原始完整 Storage，保留 stride、
origin、共轭、padding、广播及重复指标的真实 scatter 语义。

实现复用同一不可变收缩树和已隔离编译的 Enzyme 一阶 Matmul 规则：先得到
所有 primal/tangent，再执行普通 reverse 和 directional reverse。二元乘积的
反向对两个 primal 因子线性，因此方向项复用该反向规则在 tangent 因子处的
值；线性 reduction/permutation 的 Jacobian 不依赖 primal，没有这项。
不使用有限差分或运行期 AD，不要求 vendor BLAS 能直接二阶求导。

设 P 为全部内部 primal 元素，L 为各输入完整 Storage 元素之和（共享输入按
各 formal port 分别计数），S 为一阶 reverse 的公共 pack/primitive scratch，
则需要 `4P+2L+S` 个 T。包括调用内的 primal、tangent、两组 cotangent；
scratch 顺序复用，无跨调用 tape 或新增受控分配。query 检查容量溢出；
预检 layout、形状、alias、backend/线程能力及 scratch 后才写出。允许多个
adjoint port 指向同一完整缓冲，拒绝部分重叠及与输入、方向、seed、metadata
或 workspace 的别名；加到输出并保留全部只读数据。并发调用需独立输出和
workspace，线程边界与一阶接口相同。

`EmitContractionEquation` 同时生成 prepared plan 的
`VjpJvpWorkspaceElements(inputs)` 和
`VjpJvpInto(inputs, directions, seed, seed_direction, ports, workspace)`。
覆盖已生成的 block-Fock MP2、CCSD、CCD 和物理字段收缩；不改变既有一阶
接口或 `mp_autodiff` pointwise ABI。所有项的元数据/输出在首次累加前预检。

这是局域方程的二阶方向规则。完整 relaxed HVP 还需 t/z response、物理
AO2MO/Fock/reference 更新的二阶链和实际 orbital chart 二阶项；当前公共
OO 方法尚未提供完整 HVP，不能将本接口或 BFGS 当成该能力。
