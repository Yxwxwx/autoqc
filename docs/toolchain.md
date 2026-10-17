# Linux 工具链与验证记录

最新的 allocator/ndarray 项目 A 验收见 [infrastructure.md](infrastructure.md)。下文保留分阶段历史记录；旧测试计数、性能与各节的“本轮”不能替代该最新验收。

更新日期：2026-10-16。当前 native 配置已迁移到 MKL 2025.0；`ndarray.hpp` 包含本地视图、Matmul、LAPACK 和 einsum 规划/执行，支持仅用尺寸/布局在 C++20 编译期构建完整收缩计划，显式 MPI 广播/归约已验证。下文记录编译期计划与 experimental SIMD 的实测和限制。公开契约见 [ndarray.md](ndarray.md) 和 [allocator.md](allocator.md)。下方保留 2026-10-13 的工具链初始验收记录，历史 OpenBLAS 探针结果不代表 MKL 已通过同样的 MPI 检查。

## MKL 迁移验证（2026-10-15）

`native-release`、`native-debug` 均使用 `AUTOQC_NUMERICS_BACKEND=MKL`。通过官方 CMake target `MKL::MKL` 链接动态 LP64 库。按后续多线程要求，OpenMP profile 使用 MKL `intel_thread`，并显式复用 LLVM libomp；Serial profile 保持 sequential。GCC/OpenMP 对应 gnu_thread 与同一 GNU runtime，尚未验证该多线程组合。不接受 ILP64、与所选 runtime 不符的线程层或静态 MKL 配置，安装后的 native consumer 也执行同样的检查。MKL 内部工作缓冲属于第三方内存，不计入 autoqc allocator 的逻辑分配量。

`tools/dev-env.sh` 使用独立前缀 `/software/Applications/intel/mkl/2025.0`，不能将站点 Intel 总目录加入 CMake 搜索路径，否则会误发现另一套 MPI。脚本默认 `OMP_NUM_THREADS=1`，MKL 线程数跟随该显式预算，固定 LP64 并禁止嵌套团队；数值核不修改进程全局线程配置。OpenBLAS 保留为 `-DAUTOQC_NUMERICS_BACKEND=OpenBLAS`，关闭 `AUTOQC_ENABLE_NUMERICS` 时使用 Native 实现，core 不引入 MKL。

迁移初期的串行 MKL 验证：MKL Release 和 Debug 各 61/61、OpenBLAS Release 61/61、Native core 63/63 GoogleTest 通过，覆盖四种标量类型的 N/T/C GEMM、视图和 einsum。独立安装 consumer 通过双线程并发复数 GEMM、实/复数 LAPACKE `_work` 特征值计算与复数特征对残差检查；运行时映射只有 MKL 2025.0 和 LLVM libomp，没有 libiomp/libgomp。非法后端、ILP64、线程层及链接方式的配置拒绝检查通过。

证据：`tmp/mkl-{configure,build,test,debug-test}.log`、`tmp/mkl-migration/{core-test,openblas-test,consumer-test}.log`；consumer 源码在 `tmp/mkl-migration/consumer/`。修改的 C++ 文件已运行仓库配置的 clang-format。

微基准使用同一份 `tmp/benchmarks/blas_benchmark.cpp`，Xeon Gold 6526Y、Clang 21.1.8 Release、单线程，无 fast-math 或 march=native；每例预热、按约 15 ms 批次重复，取 5 批中位数。192³ 的 D GEMM：OpenBLAS 为 177–183 µs，MKL 为 146–150 µs（约 1.20–1.23 倍）；Z GEMM 为 590–595 µs 与 572–590 µs，基本持平。19 个基准算例的校验和一致，逐元素正确性由 GoogleTest 覆盖。原始数据为 `tmp/mkl-migration/{openblas,mkl}.csv`；没有锁定 CPU 频率，这不是普遍加速承诺。

NumPy 1.26.4 默认携带 MKL 2023.1；仅设置库搜索路径不足以替换它。基准进程需在进入清洁环境后显式预加载同一套 MKL 2025.0：

```sh
tools/dev-env.sh env OMP_NUM_THREADS=1 \
  MKL_THREADING_LAYER=SEQUENTIAL \
  LD_PRELOAD=/software/Applications/intel/mkl/2025.0/lib/libmkl_rt.so.2 \
  /software/Applications/anaconda/anaconda3-2024.10-1/bin/python benchmark.py
```

已用 `threadpoolctl` 和 `/proc/self/maps` 验证该进程使用 MKL 2025.0 sequential、单线程，并通过复数矩阵乘及共轭转置参考比较，记录在 `tmp/mkl-migration/numpy-runtime.log`。这只是公平基准的环境验证，尚未证明 einsum 领先 NumPy。

## Einsum 自动线程调度与计算节点基准

`EinsumPlan` 的末尾可传 `EinsumExecutionPolicy{16, EinsumThreading::kAuto}`；预算默认 1，调用者显式提供可用核数。自动选择每一步的串行、batch 外层并行或 GEMM 内部并行。模型比较计算量、打包量、batch 尾部负载不均和团队启动成本，并受线程预算及工作区限制约束。当前启动成本常量是初始启发式，不是跨硬件校准结论。`kSerial`、`kBatch`、`kGemm` 可用于受控对照；没有 batch 的步骤无法使用 batch 并行。

工作区预先包含每个 batch worker 的私有打包空间；预算不足会限制外层 worker 数。节点间仍按依赖顺序执行，保留已有中间结果的生命周期和空间复用。MKL 内部线程数使用可恢复的线程局部设置；外层 worker 调用串行 GEMM，在已有 OpenMP 区域内执行计划时不启动嵌套团队。`Schedule(step)` 可查看计划所选模式与线程上限，实际团队还受 OpenMP runtime 限制。单个 GEMM 的打包、根结果拷贝以及独立图分支的并行尚待优化。

`tmp/benchmarks/einsum_benchmark.cpp` 提供 14 个算例，`--list` 输出表达式、尺寸和数据类型：矩阵乘、TCCG 风格的 `ikl,ljk->ij` / `imjn,lnkm->ijkl`、四指标 AO→MO 变换，以及 64 批矩阵乘／打包收缩；最后两项为带共轭输入的单次和批量复数收缩。原方程参考 [HPAC/tccg](https://github.com/HPAC/tccg)，没有复制该项目源代码。输入为确定性合成数据，不是真实分子积分。实数 AO→MO 的 24 阶算例不运行 NumPy 未优化八重循环，其余均比较默认、`optimize=True` 和预先规划路径。共轭算例在 Python 计时前构造共轭数组，C++ 使用共轭读取视图；数值相同，但输入准备和物理表示不同。

提交 `sbatch tmp/benchmarks/benchmark-einsum.slurm`：单节点、单任务、最多 16 个物理核，分别测试 1/4/16 线程，不在 mu01 执行性能测量。每个算例/策略独立进程，预热后取 5 批中位数；计划构建、执行、显式数据/工作区/计划元数据峰值和 RSS 分开报告。Python 额外记录 tracemalloc 可见的临时分配，不能将它当作所有 MKL/TBLIS 内部分配。原始输出逐元素比较容差为 `rtol=atol=2e-10`。

当前脚本同时比较 pip 安装的 pytblis，提交前准备隔离环境：

```sh
/software/Applications/anaconda/anaconda3-2024.10-1/bin/python -m venv --system-site-packages tmp/pytblis/venv
tmp/pytblis/venv/bin/python -m pip install --only-binary=:all: --report tmp/pytblis/install.json pytblis==0.0.16
sbatch tmp/benchmarks/benchmark-einsum.slurm
```

本次使用 CPython 3.12 ABI3 manylinux x86_64 wheel，SHA256 `b913214c908ca72a5060aed163d14b327e92ce45575d123cdd6233882073c74b`，沿用 NumPy 1.26.4；没有源码编译或针对 CPU 重建 TBLIS。`tmp/benchmarks/einsum_numpy.py EXECUTABLE OUTPUT_DIR --pytblis-python PYTHON` 比较 pytblis 默认 `optimize=True` 与复用 greedy 路径两种模式，保留其默认复数处理方式，分别记录规划和执行时间、版本、运行库、线程池及额外一次执行中的 `np.einsum` 回退次数。省略该参数仍可只测 NumPy。

该 Linux wheel 自带 GNU libgomp。pytblis worker 单独运行，显式 `set_num_threads(1/4/16)`，将其进程中的 NumPy MKL 设为 sequential，检查只有一套 OpenMP runtime；autoqc 与原 NumPy 基线各用独立进程维持原线程配置。因此这是 pip 安装包的端到端对照，不是统一底层 runtime 的内核对照，也不代表源码构建 TBLIS 的上限。安装来源见 [PyPI](https://pypi.org/project/pytblis/)，上游说明见 [pytblis](https://github.com/chillenb/pytblis)。

Slurm `256625` 在 cu08 完成（0:0，16 核，52 秒），此前 `256620` 回归 63/63 通过后因 NumPy runtime 检查失败退出。最终作业全部策略通过 NumPy 数值对照。16 核示例（µs）：

| 算例 | 串行 | 自动 | 固定 GEMM 并行 | 固定 batch 并行 |
| --- | ---: | ---: | ---: | ---: |
| 实数 1024² 矩阵乘 | 19023 | 2066 | 2067 | 19021 |
| 64 批实数 64² 矩阵乘 | 463 | 172 | 318 | 167 |
| 64 批实数打包收缩，其他维度 12 | 434 | 48 | 433 | 48 |
| 64 批复数打包收缩，其他维度 12 | 710 | 75 | 713 | 76 |

后续 Slurm `256639`（4 核）完成最终回归及 SDK 安装：MKL Release、Debug 各 64/64，Native core 65/65；新增已有 OpenMP 团队内调用时的数值及线程局部设置恢复测试。`256643`（4 核）完成安装后的 threaded MKL consumer 验证及 einsum ASan/UBSan/LSan 17/17 检查；第三方 MKL/libomp 二进制没有插桩。已有 MKL target 绑定另一套 OpenMP runtime 时，安装配置也会明确拒绝。

结果和运行库路径在 `tmp/einsum-slurm-256625/t{1,4,16}/results.json`。两侧均为 MKL 2025.0、相同线程数，但 OpenMP runtime 不同：autoqc 使用 LLVM libomp，Conda NumPy 使用 Intel libiomp，始终隔离到不同进程，拒绝同进程混用。[NumPy 的 mkl-service](https://github.com/IntelPython/mkl-service/blob/master/mkl/_mklinitmodule.c) 用库名判断兼容性，且 Conda RPATH 会重新载入其 Intel runtime，故没有用强制忽略冲突的方式跑基准。此差异限制跨程序速度归因，但不影响 autoqc 内四种线程策略的对照。

在 `256625` 阶段，batch 收缩明显领先优化后的 NumPy，但单次高阶收缩仍有落后（例如实数六指标收缩自动 1231 µs，NumPy 预规划 309 µs），促使后续优化打包与结果重排。不要只报告相对 NumPy 默认八重循环的巨大比值。

### 打包与最终输出优化（2026-10-15）

`ndarray.hpp` 的 Pack 和 CopyInto 改为仅解码外层坐标，内层按固定步长搬运，保留负步长、广播和复数共轭语义。最终 GEMM 的物理输出顺序与调用者布局一致时直接写输出，合并 alpha/beta，跳过中间复制；其他输出布局继续走通用路径。计划仍保留适用于所有输出布局的工作区上界，没有以减少支持的布局换取空间。

Slurm `256644` 在 cu08 用同一个 16 核分配交替运行修改前后程序，分别测 1/4/16 线程。12 个算例所有模式均通过 NumPy 逐元素比较，工作区字节数前后相同。16 核自动模式结果（µs）：

| 算例 | 修改前 | 修改后 | 前后加速 | NumPy 预规划 |
| --- | ---: | ---: | ---: | ---: |
| 实数三阶打包收缩，维度 64 | 875 | 299 | 2.93× | 348 |
| 实数六指标收缩，维度 16 | 1228 | 249 | 4.93× | 314 |
| 实数 AO→MO，维度 24 | 6147 | 1438 | 4.27× | 4286 |
| 64 批实数 64² 矩阵乘 | 175 | 23 | 7.55× | 9330 |
| 64 批复数打包收缩，其他维度 12 | 74 | 23 | 3.31× | 2001 |

这是本次三项优化的端到端合计收益，不是独立测量的单个函数收益。NumPy runtime 差异仍如上所述；部分单次收缩仅略快于优化 NumPy，不能据此宣称普遍大幅领先。此处 NumPy 对照是 einsum，尚未另加 `np.matmul(out=...)` 专项基线。

原始数据为 `tmp/einsum-slurm-256644/{before,after}/t{1,4,16}/results.json`，二进制和源码哈希见该目录 `metadata.json`；汇总见 `tmp/einsum-packing/summary.json`。Slurm `256646` 等待上述 16 核作业结束后才申请 4 核，完成 Release/Debug 各 66/66、Native core 67/67、ndarray/einsum ASan+UBSan+LSan 40/40，以及安装后的 MKL consumer 1/1。C++ 修改已按仓库 clang-format 检查，三个 SDK 安装均更新。没有运行 TSan，也未给第三方二进制插桩。

## LAPACK 工作区接口验证（2026-10-15）

新增 `src/utils/lapack.hpp` 的 MKL/OpenBLAS LP64 `_work` 边界，在 `ndarray.hpp` 中实现实数/复数 Eigh、经济型 SVD、线性求解和最小范数最小二乘。输入保留，输出只在后端成功后提交，执行不查询/申请工作区；数学与失败约定见 [ndarray.md](ndarray.md)。CMake 配置探针检查所用 D/Z 符号，安装包含新头文件。

Slurm `256651` 在 4 核分配中完成（0:0）：MKL Release/Debug 各 77/77、Native core 69/69、OpenBLAS 76/76；ndarray/einsum/lapack 的 ASan+UBSan+LSan 51/51。覆盖最低及推荐工作区、负 stride、复数共轭、被忽略的三角区/对角虚部、本征残差、SVD 重构/正交性、多 RHS、奇异失败、秩亏/欠定最小范数解和阈值边界。日志 `tmp/lapack/verify-256651.log`；三套 SDK 已安装。没有给供应商二进制插桩或验证非 Linux 后端。

## ndarray 的显式 MPI 支持（2026-10-15）

`AUTOQC_ENABLE_MPI=ON` 为 native target 导出 `AUTOQC_USE_MPI`，在 `ndarray.hpp` 中启用 `MpiArrayContext`、`MpiBroadcastInto`、`MpiAllreduceSumInto`。core 保持没有 MPI 头文件/链接依赖。通信器、输出、打包空间均来自调用方；普通视图和局部计算不触发通信。接口及失败边界见 [ndarray.md](ndarray.md)。

历史脚本已移至 `tmp/utils-cleanup/verify-ndarray-mpi-legacy.slurm`，不适用于当前每节点一个 rank 的约束。当时为单节点 4 ranks × 2 cores，共 8 核，Open MPI 显式 `slot:PE=2` / core binding。Slurm `256670` 在 cu02 完成（0:0，53 秒）：MKL Release/Debug 各 79/79、Native core 69/69，另以 Native GEMM＋OpenMP 验证 2/4-rank 测试。日志 `tmp/ndarray-mpi-256670.log` 中的依赖检查为 Open MPI 5.0.6、MKL 2025.0、LLVM libomp，没有混入 Intel MPI 或另一套 OpenMP runtime。

最终 MPI 套件每个 rank 有 7 个测试，包含四种实数/复数类型、跨 rank 不同 stride、复数共轭、原地归约、子通信器、标量、空数组、65 维动态元数据、一个 rank 的预检失败、不同 root/形状/类型/操作的共同拒绝、worker 线程拒绝，以及带空任务 rank 的本地 einsum＋OpenMP＋归约。Slurm `256672` 的 Release/Debug/Native 2/4-rank 测试和独立安装 consumer 均通过；consumer 仅通过安装 target 使用公开 Eigh 和 MPI 归约接口。该作业最后因 MPI Sanitizer 的泄漏报告失败（退出 8），不能记为全部通过。

原始泄漏报告位于 `tmp/ndarray-mpi/final-256672.log`，分配栈在 Open MPI、PMIx、hwloc 等第三方组件。Slurm `256674` 用不包含 autoqc 的 `tmp/ndarray-mpi/mpi-only.cpp` 在 2/4 ranks 复现约 21–24 KB 的退出泄漏（各进程报告不完全相同），日志 `tmp/ndarray-mpi/mpi-only-{2,4}.log`。随后仅关闭 MPI 测试的 LSan（`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1`），两组 ASan/UBSan 测试通过；没有隐藏或修复这项第三方泄漏，也没有宣称 MPI LSan 通过。autoqc 显式资源的执行期分配计数不变、释放后 live bytes 归零；非 MPI 的完整 LSan 检查见上一节。第三方二进制未插桩。

本轮未验证多节点通信、超过 INT_MAX 元素的实际 payload（仅检验计数分块边界）、故障恢复或通信吞吐扩展性；没有实现分布式 Tensor 调度器。三个 SDK 安装已更新，修改的 C++ 文件已按仓库配置格式化。

## Einsum 预算选路与 NumPy matmul 对照（2026-10-15）

Auto/DP 的普通路径超出工作区预算时，新增至多 12 输入、8192 候选扩展的备用搜索，直接复用布局分析、打包和中间结果放置；不会把“最大单个张量大小”误当成峰值工作区。保持 Greedy 的单一路径行为。不保证全局最优，也不把搜索未找到路径解释成不存在可行路径。契约见 [ndarray.md](ndarray.md)。生产头文件净增 77 行。

先用 `(2×3)(3×32)(32×8)` 复现原实现的预算拒绝，再加入实数、共轭/负 stride 复数、预归约中间结果和字节边界测试。Slurm `256710` 在 cu11（Xeon Gold 6542Y，16 核预算，Clang 21.1.8 / MKL 2025.0）完成，0:0，2 分 34 秒：Release/Debug 各 82/82、core 72/72、einsum ASan+UBSan+LSan 21/21；SDK 已更新。

放大为 `(64×96)(96×1024)(1024×256)`、MKL sequential 的实测：

| 路径 | 工作区 | FLOP | 规划 | 执行 |
| --- | ---: | ---: | ---: | ---: |
| 不限预算 | 640 KiB | 46,137,344 | 4.37 µs | 443.28 µs |
| 320 KiB 预算 | 320 KiB | 53,477,376 | 9.08 µs | 505.40 µs |

结果最大绝对差 `3.98e-13`，执行没有新增显式资源分配；该例用约 14% 的执行时间换取一半工作区，并非声称降低内存总能加速。

12 个普通算例在同一分配上比较修改前后 1/4/16 线程，每种策略均与 NumPy 逐元素比较。线程调度和工作区尺寸逐例一致；执行时间几何平均的前后比约 1.003/0.996/0.997，规划时间平均变化在 1% 内。初次有一个 16 线程算例约 6.5% 波动，Slurm `256713` 在同一 cu11 节点交替复测三组，修改前后中位数 361.8/359.1 µs，没有复现该下降。未锁 CPU 频率；不以这一轮噪声宣称普遍加速。

新增 `np.matmul(..., out=...)` 基线后，16 核结果如下：

| 算例 | autoqc | NumPy matmul | NumPy 耗时 / autoqc 耗时 |
| --- | ---: | ---: | ---: |
| 实数 1024² GEMM | 2111 µs | 2097 µs | 0.99× |
| 复数 512² GEMM | 800 µs | 838 µs | 1.05× |
| 64 批实数 64² GEMM | 28.7 µs | 386.7 µs | 13.49× |

单次 GEMM 与 NumPy matmul 基本持平，不能用较慢的 einsum 基线声称普遍大幅领先。该轮高阶单次收缩相对 NumPy 预规划仍只有约 1.12–1.27×，AO→MO 约 2.68–3.35×，batch 打包收缩约 76–85×；完整性能目标仍继续优化。OpenMP runtime 差异仍保留上述限制。

证据：`tmp/einsum-budget/256710/{before,after}/t{1,4,16}/results.json`、`budget.txt`、`summary.json`、`final.sha256`；复测 `tmp/einsum-budget/recheck-256713/`；CPU 信息 `tmp/einsum-budget/cu11-lscpu.txt`（独立 1 核作业 `256714`）。本轮 C++ 已按仓库配置格式化。

## 并行打包与 pip pytblis 对照（2026-10-15）

`ndarray.hpp` 在已有线程预算内并行打包至少 256 KiB 的操作数，按连续行块划分工作；Batch worker 不再启动内层团队。两个操作数本来就需要打包时，末级收缩可在 batch/M/N 各组内跟随输出轴次序，减少最终排列复制。没有增加数值工作区，也没有改变公开接口。

Slurm `256718` 在 cu11（Xeon Gold 6542Y，Clang 21.1.8 / MKL 2025.0，最多 16 个物理核）完成，0:0，3 分 14 秒。同一次分配内对照修改前后、1/4/16 核、12 个算例；autoqc 四种调度均与 NumPy 和 pip wheel pytblis 0.0.16 逐元素校验通过。pytblis 的默认和预规划模式均记录，所有 worker 的额外回退探针中 `np.einsum` 调用次数为零；这不表示没有其他 NumPy 辅助操作。全部模式的工作区字节数前后相同。

以下是 16 核预算、autoqc Auto 调度、复用计划的执行时间，单位 µs；加速比均为“对照耗时 / 修改后耗时”，大于 1 表示 autoqc 更快。

| 算例 | 修改前 | 修改后 | 本轮加速 | NumPy 预规划 | pytblis 预规划 | 相对 pytblis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 实数 GEMM，1024² | 2103.1 | 2125.6 | 0.99× | 6878.5 | 3412.4 | 1.61× |
| 实数 `ikl,ljk->ij`，各轴 64 | 356.2 | 82.8 | 4.30× | 497.1 | 656.5 | 7.93× |
| 实数 `imjn,lnkm->ijkl`，各轴 16 | 363.2 | 120.9 | 3.01× | 414.4 | 165.8 | 1.37× |
| 实数 AO→MO，各轴 8 | 30.3 | 30.3 | 1.00× | 96.2 | 344.3 | 11.36× |
| 实数 AO→MO，各轴 24 | 2011.1 | 691.4 | 2.91× | 5288.3 | 647.4 | 0.94× |
| 64 批实数 GEMM，64² | 28.2 | 28.7 | 0.98× | 10436.9 | 3239.5 | 112.86× |
| 64 批实数 `bikl,bljk->bij`，各轴 12 | 16.0 | 16.5 | 0.97× | 1197.0 | 979.9 | 59.37× |
| 复数 GEMM，512² | 814.6 | 808.9 | 1.01× | 2320.1 | 1672.1 | 2.07× |
| 复数 `ikl,ljk->ij`，各轴 32 | 98.5 | 64.3 | 1.53× | 124.7 | 172.0 | 2.67× |
| 复数 `imjn,lnkm->ijkl`，各轴 12 | 208.8 | 77.7 | 2.69× | 253.1 | 127.9 | 1.65× |
| 复数 AO→MO，各轴 7 | 33.3 | 32.0 | 1.04× | 108.9 | 341.3 | 10.67× |
| 64 批复数 `bikl,bljk->bij`，各轴 12 | 25.3 | 26.5 | 0.95× | 2216.8 | 1002.7 | 37.77× |

12 个算例的修改前/后加速比几何平均为：1 核 1.03×、4 核 1.28×、16 核 1.51×，不是应用整体加速。24 阶实数 AO→MO 仍比 pytblis 慢约 6.8%，单次 GEMM 相对 NumPy matmul 仍基本持平，不能声称所有算例全面领先。

首轮 `256717` 暴露出逐行打包 lambda 未内联导致的复数小批量退步，已改为连续行块。最终独立作业 `256719`（16 核，5 秒，0:0）对复数三指标、小 AO→MO 和批量收缩做三组交替复测：单线程三指标和小 AO→MO 基本持平；批量复数在 1/4/16 核仍分别慢约 1.3%/3.8%/1.6%，保留这一小幅退步记录。三指标复数在 4/16 核复测快 1.42×/1.59×。

最终 Release/Debug 各 84/84（含 2/4 rank MPI CTest）、core 74/74、einsum ASan+UBSan+LSan 23/23 全部通过，三个 SDK 已更新。新增测试覆盖大块并行打包、复数共轭、负 stride、非等长输出轴排序、alpha/beta、工作区边界和显式分配次数；C++ 已格式化，Python AST 和 Slurm bash 语法检查通过。没有运行 TSan，也没有给第三方 MKL/TBLIS/OpenMP 二进制插桩。

完整证据：`tmp/pytblis/verify-256718/{before,after}/t{1,4,16}/results.json`、`summary.json`、`final.sha256`、`lscpu.txt`；交替复测 `tmp/pytblis/recheck-256719/results.json`；pip 来源和 wheel 哈希 `tmp/pytblis/install.json`。此前 `256715` 因解析 venv Python 的 symlink 丢失虚拟环境而失败；改用绝对路径后 `256716` 基线及后续两轮完整作业均成功。上述 pytblis 结果只代表安装的 wheel，线程运行库差异及第三方内存计量限制仍适用。

## 最终布局复制并行（2026-10-15）

计算节点上的临时分阶段探针 `256721` 确认：24 阶 AO→MO 在 16 核下，最终串行布局复制的一次预热调用约耗时 448 µs。该探针含计时/输出开销，仅用于定位瓶颈；下表采用无插桩程序的端到端测量。

`ndarray.hpp` 将原 `CopyInto` 元素循环提取为内部范围复制，最终布局复制达到 256 KiB 时按完整连续行块并行，使用调用方执行预算。Serial 策略和已有 OpenMP 团队内执行保持串行，公开接口不变。输入/输出/工作区的预检仍在启动线程前完成，覆盖复数共轭、负 stride、alpha/beta 和零 beta 不读取旧输出；不添加数值临时区。

Slurm `256722`，cu11 / Xeon Gold 6542Y，16 核预算，Clang 21.1.8 / MKL 2025.0，COMPLETED 0:0，3 分 9 秒。修改前后各 12 个算例、1/4/16 核、全部调度策略均与 NumPy 和 pip pytblis 0.0.16 比较通过（`rtol=atol=2e-10`）；工作区字节数前后相同，pytblis 的 `np.einsum` 回退探针计数仍为零。

16 核 Auto 模式的复用计划执行时间，单位 µs：

| 算例 | 修改前 | 修改后 | 本轮加速 | NumPy 预规划 | pytblis 预规划 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实数 GEMM，1024² | 2125.8 | 2106.1 | 1.01× | 6796.2 | 3406.5 |
| 实数 `ikl,ljk->ij`，各轴 64 | 82.4 | 82.6 | 1.00× | 437.0 | 491.5 |
| 实数 `imjn,lnkm->ijkl`，各轴 16 | 105.9 | 104.8 | 1.01× | 412.0 | 166.8 |
| 实数 AO→MO，各轴 8 | 30.1 | 30.3 | 1.00× | 95.4 | 335.1 |
| 实数 AO→MO，各轴 24 | 699.0 | 284.1 | 2.46× | 5258.7 | 646.2 |
| 64 批实数 GEMM，64² | 29.1 | 28.9 | 1.00× | 10170.0 | 3267.9 |
| 64 批实数打包收缩，各轴 12 | 15.8 | 15.9 | 1.00× | 1171.4 | 1009.9 |
| 复数 GEMM，512² | 839.7 | 809.2 | 1.04× | 1905.0 | 1674.9 |
| 复数 `ikl,ljk->ij`，各轴 32 | 63.1 | 63.9 | 0.99× | 127.5 | 169.1 |
| 复数 `imjn,lnkm->ijkl`，各轴 12 | 76.5 | 77.4 | 0.99× | 254.7 | 137.6 |
| 复数 AO→MO，各轴 7 | 32.0 | 32.1 | 1.00× | 108.8 | 339.5 |
| 64 批复数打包收缩，各轴 12 | 27.9 | 27.3 | 1.02× | 2088.3 | 1010.5 |

大尺寸 AO→MO 本轮快 2.46×，相对 NumPy 预规划快 18.51×、相对 pip pytblis 预规划快 2.27×，消除了上一轮记录的 pytblis 落后项。4 核同一项从 856.7 降至 539.0 µs；1 核基本持平。其他算例的变化主要在几个百分点内，不能将本轮收益推广为所有操作都加速。单次 GEMM 与 NumPy matmul 的基本持平结论仍适用。

Release/Debug 各 85/85（含 MPI 2/4 rank CTest）、core 75/75、einsum ASan+UBSan+LSan 24/24 通过，三个 SDK 已更新。新增大型最终复制测试使用非等长轴和不整除线程数的行数，检查转置/恒等、共轭、连续/反向带 padding 输出、alpha/beta、Auto/Serial、执行分配次数及资源释放。Slurm `256723`（4 核，7 秒，0:0）重新验证安装后的 core consumer 与 native MPI/LAPACK consumer；均只使用 SDK 导出 target。C++ 格式检查通过。 Slurm `256739`（4 核，13 秒，0:0）补验 OpenBLAS 数学测试 63/63，以及安装后 core SDK 的 256 MiB constexpr/runtime 预分配 consumer；4 KiB 预算拒绝时，上游分配次数为零。

原始记录：`tmp/einsum-output-profile/verify-256722/{before,after}/t{1,4,16}/results.json`、`summary.json`、`final.sha256`；探针代码/结果 `tmp/einsum-output-profile/256721/`；consumer 日志 `tmp/einsum-output-profile/consumer-256723.log`。没有运行 TSan、多节点 MPI、超 INT_MAX 的真实消息或源码构建 TBLIS；这些范围仍未验证。

## C++20 编译期路径与 experimental SIMD

生产改动仍在单个 `src/utils/ndarray.hpp` 中。`MakeEinsumPath<T>` 将常量表达式及 shape 的解析和 DP 移至编译期；`EinsumPlan` 的新构造入口复用该次序。实际 stride、共轭、工作区和线程调度仍在运行期处理。动态 shape 使用原入口，静态路径超出实际工作区预算时拒绝执行，具体契约和示例见 [ndarray.md](ndarray.md#编译期路径规划)。

Slurm `256850` 在 cu12 / Xeon Gold 6544Y 完成（0:0，16 核，3 分 59 秒），使用 Clang 21.1.8、GCC 13 标准库、MKL 2025.0 / LLVM libomp，未加 `-march=native` 或 fast-math。五输入 AO→MO 的运行期 plan 构造结果（µs）：

| 算例与线程预算 | 字符串解析＋DP | 编译期路径 | 构造加速 |
| --- | ---: | ---: | ---: |
| 实数各轴 8，1 核 | 11.26 | 6.52 | 1.73× |
| 实数各轴 24，16 核 | 11.37 | 6.57 | 1.73× |
| 复数各轴 7，16 核 | 11.13 | 6.58 | 1.69× |

九个 shape/线程组合的构造收益为 1.67–1.73×，执行工作区、FLOP 和数值相同。plan 的 PMR 元数据峰值从 8392 降至 7408 字节；独立静态路径值的 `sizeof(path)` 不在这一统计中。预规划后的执行算法不变，不把同轮执行时间波动归为编译期加速。五种无效常量表达式和运行期 shape 输入均验证编译失败；8 输入链在 Clang 默认 constexpr 步数预算下通过，12 输入上限不等于所有表达式均能在默认编译预算内完成。

复制优化合并源/目标共有的连续内层维度，并为单位缩放的连续复数复制使用 `std::experimental::fixed_size_simd`，可融合共轭读取。只向量处理正常、非零分量；遇到零、次正规数、NaN、Inf 或尾部保留原有复数运算。相同源码分别启用/关闭手动 SIMD 的实测：65,537 个 complex double 的共轭 `CopyInto` 从 80.64 降至 50.75 µs，快 1.59×；这是公开 API 的单线程测量，包含其预检和标量尾部。

完整复数 AO→MO 各轴 7 在 `256850` 的 1/4/16 核预算下，SIMD 开关对照快 1.06/1.04/1.08×。另在 cu09 / Xeon Gold 6542Y 的 Slurm `256882`（0:0，16 核，1 分 6 秒），每项交替三次并绑定 core，得到约 1.04/1.05/1.06×。同轮实数对照在约 ±4% 内，实数路径没有手动 SIMD，不能把此前单轮实数时间差归功于它。未锁 CPU 频率，两个节点的数据只在各自轮次内比较。

本轮全部优化相对开始前版本的配对结果，来自 `256882`，执行时间为 µs：

| 算例与线程预算 | 本轮修改前 | 当前 | 加速 |
| --- | ---: | ---: | ---: |
| 复数 `imjn,lnkm->ijkl`，各轴 12，1 核 | 709.13 | 525.92 | 1.35× |
| 复数 AO→MO，各轴 7，1 核 | 125.19 | 100.64 | 1.24× |
| 复数 AO→MO，各轴 7，16 核 | 120.50 | 101.27 | 1.19× |
| 64 批复数打包收缩，各轴 12，16 核 | 79.94 | 76.46 | 1.05× |

上述整体收益包含连续维度合并和打包共轭分支特化，不全来自 SIMD。批量复数打包算例相对同轮关闭 SIMD 的构建却慢约 5–7%，即使它直接写输出、不执行 SIMD 复制；两个构建的普通复数打包内核指令字节相同，确切原因未定位。保留这项差异，不宣称所有算例加速，也不据此为不执行复制的算例添加尺寸特判。

手动 SIMD 打包原型因完整收缩下降约 5–25% 而删除；通用复数 alpha/beta 缩放原型也没有稳定收益，未保留。临时缩放原型首次数值失败由测试捕获（`256831`，FAILED），修正后的原型仍无性能收益；`256868` SDK 补验因测试误用现有接口不支持的跨类型复制而失败，修正消费者后由 `256882` 通过。这两个失败作业不计为完整通过。

`256850` 完成 Release/Debug 各 90/90（含 MPI 2/4 rank CTest）、无后端 core 80/80、ndarray/einsum ASan+UBSan+LSan 51/51，以及关闭 SIMD 后 einsum 28/28。14 个算例在 1 核串行、4/16 核四种策略下均通过 NumPy 和 pip pytblis 0.0.16 逐元素比较；SIMD 开关的工作区和 FLOP 逐例一致。Python 共轭输入准备在计时外，C++ 融合读取，因此不是物理输入表示完全相同的内核对照。第三方运行库和内存计量限制沿用上文。

`256882` 补验 GCC 13.3.0 core 的 ndarray/einsum 50/50、OpenBLAS 数学测试 68/68，以及只链接安装 target 的 core/native 静态路径＋SIMD 复制消费者。三个 SDK 的 ndarray 头与源码逐字节一致；格式检查通过。SIMD 头缺失时保留标量实现，显式禁用分支已测，但未测试其他标准库、其他操作系统或 TSan。

原始记录：`tmp/einsum-static-simd/final-256850/`（静态路径、公开复制、全部 NumPy/pytblis 对照及二进制 hash）、`finish-256882/{simd-paired,original-paired}/results.json`、`compile-checks/`；对应作业日志为该目录的 `final-256850.log`、`finish-256882.log`。基准可在计算节点使用 `einsum_benchmark CASE OUTPUT THREADS MODE static` 比较静态路径，目前支持 case 3/4/10；省略 `static` 使用运行期路径，常规 Slurm 入口仍为 `tmp/benchmarks/benchmark-einsum.slurm`。

## 完整 einsum 计划的编译期构建验证

本轮假定所有尺寸已能在编译期获得，AO 积分和 MO 系数数值仍未知。`MakeEinsumPlan` 只接收 `StaticEinsumPath`、布局和策略，使用定长元数据完成与运行期入口相同的构建流程；运行期绑定真正的数组并调用同一执行实现。它补齐了上一节仅编译收缩次序、仍需运行期布局分析和元数据分配的边界。接口、完整示例及冻结布局契约见 [ndarray.md](ndarray.md#完整计划在编译期构建)。生产头从 2549 增至 2727 行，没有新生产文件或依赖。

Slurm `257171` 在 cu05 / Xeon Gold 6544Y 完成（0:0，16 核，2 分 45 秒），Clang 21.1.8 / GCC 13 标准库、MKL 2025.0 / LLVM libomp。Release/Debug 各 92/92（含 MPI 2/4 ranks）、无后端 core 82/82、ndarray/einsum ASan+UBSan+LSan 53/53、GCC 13.3 core 数组/收缩 52/52、OpenBLAS 数学 70/70 全部通过。此前 `257170` 在 Clang 与 sanitizer 通过后因 GCC 对标量计划空元数据的零长度比较报 `-Wnonnull` 而失败；让空容器保持有效地址后重跑通过，没有关闭警告，不把失败作业计为完整通过。

新增实数/复数 AO→MO 测试用不等长 MO 维度、负 stride、共轭、反向输出及 alpha/beta 与独立四重 AO 指标枚举比较。编译计划也覆盖单目归约、对角、ellipsis、广播、标量、空归约、并发独立工作区；尺寸/stride/共轭/别名或工作区错误均在写入输出前拒绝。原有显式资源、预算备用路径和多 rank 测试保持通过。

安装后 core/native 独立 Debug 消费者各 2/2，通过命令行参数在运行期改变所有系数和 AO 积分，得到相应不同输出。它们只有四个调用方数值 buffer 的显式上游申请，执行前后分配计数不变，释放后 live bytes 为零。`llvm-nm` 检查未优化可执行文件没有 `Build`、`Init`、`ImportPath`、`Contract`、`MakeEinsumPlan` 或 `MakeEinsumPath` 的运行期规划函数符号，源码也没有运行期 plan 构造入口调用。三个安装目录的头与源码逐字节一致。

独立严格 C++20 编译探针在完全未定义数值数组时，构建 `nao=24` 的四步计划、静态断言 7,962,624 字节工作区和 63,700,992 FLOP；`nao=512` 同样能仅以尺寸构建，元数据对象与 `nao=8` 一样大，没有申请 AO 张量存储。预算少一个字节、非法线程预算、运行期线程参数、损坏的收缩次序及 BLAS 整数越界分别在编译期拒绝；8 输入完整计划在 Clang 默认 constexpr 预算下通过。没有因此声称任意 12 输入网络都可在默认编译预算内完成。

同一 16 核分配内，对实数 `nao=8/24` 与复数 `nao=7`，交替三次比较普通入口、仅编译路径、完整编译计划，分别测试 1/4/16 核预算和四种调度。每例的 FLOP、工作区和自动调度一致；完整编译计划的运行期构建字段为 0，表示根本没有该步骤，并非给空循环计时。普通入口构造约 44–49 µs，仅编译路径约 27 µs。五输入计划的 PMR 元数据峰值分别为 8392 / 7408 / 0 字节；完整常量对象本身为 **15,024 字节**，应另外计入静态存储。PMR 为零不表示计划总内存为零。

三个编译计划在所有策略和线程预算下共 54 份输出直接与 NumPy 预规划及 pip wheel pytblis 0.0.16 比较，使用 `rtol=atol=2e-10`，全部通过；这组输入观察到的最大绝对误差为 0，不作为一般跨线程位一致承诺。运行期入口的全部 14 项也重新通过 16 核 NumPy/pytblis 检查。运行库隔离、Python 预共轭和第三方内存限制沿用上文。

数值执行并非统一加速。Slurm `257172` 同一 cu05 节点再做六次交替、轮换顺序、core binding 的配对复测（0:0，16 核，27 秒）。下表只统计执行，不加上已消除的规划时间，单位 µs；小算例在 Auto 下仍为串行，16 核表示预算：

| 算例与线程预算 | 运行期计划复用 | 完整编译计划复用 | 执行加速 |
| --- | ---: | ---: | ---: |
| 实数 AO→MO，nao=8，1 核 | 84.11 | 56.92 | 1.48× |
| 实数 AO→MO，nao=24，1 核 | 6324.34 | 5992.80 | 1.06× |
| 复数 AO→MO，nao=7，1 核 | 92.23 | 51.98 | 1.77× |
| 实数 AO→MO，nao=8，16 核预算 | 59.46 | 49.18 | 1.21× |
| 实数 AO→MO，nao=24，16 核 | 789.62 | 829.03 | 0.95× |
| 复数 AO→MO，nao=7，16 核预算 | 75.69 | 43.09 | 1.76× |

大实数 16 核的约 5% 下降在首轮约为 7%；保留这一结果。小实数的收益则在两轮间变化较大，不承诺上表加速普遍成立。普通入口的七项修改前后配对在 1/4/16 核的几何平均加速约为 0.98/1.02/0.98×，单项波动更大。没有锁 CPU 频率或独占整节点，未定位所有差异来源，不能声称新增入口对普通入口绝对无性能影响。

`257172` 另用相同独立翻译单元、Clang `-std=c++20 -O3 -fsyntax-only` 测量三轮前端构建成本；这是包含头文件解析与常量求值的总时间，不包含代码生成、链接或真实应用全量构建：

| 常量构建内容 | 前端墙钟中位数 | 编译器峰值 RSS 中位数 |
| --- | ---: | ---: |
| 仅五输入路径，nao=8 | 1.06 s | 186.4 MiB |
| 完整计划，nao=8 | 1.14 s | 193.6 MiB |
| 完整计划，nao=24 | 1.15 s | 193.4 MiB |
| 完整计划，nao=512 | 1.15 s | 194.7 MiB |

因此这条路线在尺寸、输入布局和策略固定时已验证可行，可靠的结构收益是消除运行期规划及其分配。实际数值吞吐、常量元数据容量和编译成本仍应按应用衡量；大核长时间重复执行可以继续复用较快的运行期计划。基组解析到 constexpr `nao` 的生成链路、其他标准库/平台、TSan 未在本轮实现或验证。

复现入口：`sbatch tmp/einsum-constexpr-plan/verify.slurm` 与 `recheck.slurm`；主基准 `einsum_benchmark CASE OUTPUT THREADS MODE compiled` 支持 case 3/4/10、线程预算 1/4/16，`static` 保留上一节仅编译路径的比较。原始数据为 `tmp/einsum-constexpr-plan/verify-257171/`（测试、SDK 符号、54 份引用检查、三种构建方式和 NumPy/pytblis）、`recheck-257172/`（配对复测和前端成本）、`compile-checks/`（正/负编译），源码与基准 hash 在主验证目录的 `final.sha256`。

## 代码规范检查（2026-10-16）

`ndarray.hpp` 的编译期和运行期入口已合并解析、校验及逻辑规划，保持单文件和现有数值执行实现。按仓库 80 列、Google 大括号规则格式化，优先保证规范和可读性，行数不作为硬限制。标量使用空标签，不再接受标量省略号表达式。

使用 `/home/Yxwxwx/clangd/llvm/bin/` 中的 clangd、clang-format、clang-tidy 21.1.0，编译器仍为 Clang 21.1.8。上一轮数组整理移除了 8 个不被工具识别的 constexpr 命名重复项，并补上私有成员尾下划线规则。本轮保留启用的检查集合，将 `WarningsAsErrors` 统一设为 `'*'`；样式和性能检查也必须通过。

完整范围是 `src/` 的四个头文件和 `unit_test/` 的六个翻译单元，同时覆盖 native/MKL 和 core/native-GEMM 分支。修复大括号、命名、显式构造、特殊成员、冗余 inline、比较器及测试中的移动对象访问、数值转换和整数除法。输入保留测试按字节比较，覆盖 NaN payload 和 signed zero。

删除公共 enum 宽度和隐式只读视图转换的 lint 抑制。所有八个项目 enum 改用 `std::uint8_t`；`MemoryResult` 的值/错误构造以及可写到只读的 `NDArray` 转换均为 `explicit`。这是源接口和 ABI 调整，SDK 与调用方须一起重新编译，不能混用旧对象文件。此平台上 Allocator、MemoryError、MemoryResult<size_t>、Buffer<double>、动态 NDArray、NDArraySlice、线程策略及运行期 EinsumPlan 的总大小保持不变。

局部例外仅用于契约本身：标准 BasicLockable 的 `lock/unlock`、与 PMR vector 共用实现所需的标准容器方法名、MPI C API 的 `MPI_IN_PLACE` 宏，以及三个故意无效 enum 的负例。均以具体检查名限定并说明用途；没有扩大过滤范围或关闭检查。

检查使用对应 preset 的编译数据库；工具安装不带 `omp.h`，需显式指定编译器的 resource directory。示例：

```sh
tools/dev-env.sh /home/Yxwxwx/clangd/llvm/bin/clang-tidy src/utils/ndarray.hpp \
  -p tmp/native-release \
  --extra-arg=-resource-dir=/home/Yxwxwx/Applications/llvm-21.1.8-release/lib/clang/21
```

clangd 分别检查四个头文件和全部测试的 native/core 配置；`--tweaks=none` 仅关闭编辑器重构操作的自测，不关闭编译诊断、include 检查或配置中的 lint。clang-tidy 使用仓库默认 header filter 检查完整源码和测试，不另加范围缩窄参数。

全部基准源码、Python 对比程序和 Slurm 基准入口位于 `tmp/benchmarks/`，CMake 的可选 benchmark target 也从此处读取源码。规范化验证、前后配对结果和编译成本记录位于 `tmp/ndarray-compact/`；未增加项目顶层目录。

本轮严格清理的原始诊断、源码快照、检查入口及回归记录放在 `tmp/tidy-cleanup/`。修改前完整检查导出 195 条诊断（含同一模板位置的不同实例诊断）；后续检查仍使用相同配置和范围。

最终 Slurm 作业 `257209` 的 10 组 clang-tidy 检查全部为零项目诊断；`257212` 的 18 组 clangd 检查全部为零诊断。`257211` 完成格式校验、Release 96/96、Debug 96/96、core 86/86、ASan/UBSan/LSan 94/94、GCC core 86/86、OpenBLAS 93/93、安装 SDK consumer 各 2/2，以及 19 组预期成功/拒绝的编译探针。MPI 回归包含 2/4 rank；sanitizer 配置不含 MPI 或第三方库插桩。

同一作业在 cu12（Xeon Gold 6542Y、Clang 21.1.8 Release、MKL LP64 + LLVM libomp）对修改前后执行 51 组配对基准，每组交替运行五次。1/4/16 核几何平均相对速度为 1.000/1.001/0.997×，单项范围 0.969–1.019×；数值、工作区、调度、数据峰值及计划大小全部一致，常量计划执行仍无规划分配。未锁频或独占整节点，不宣称吞吐提升；本轮没有重跑 NumPy/pip pytblis 横评。原始配对数据为 `tmp/tidy-cleanup/verify-257211/paired/results.json`，源码及二进制 hash 为同目录上一级的 `final.sha256`。

## 已锁定的本机配置

| 组件 | 实际配置与位置 |
| --- | --- |
| Clang / LLVM | 21.1.8，Release，assertions OFF；`/home/Yxwxwx/Applications/llvm-21.1.8-release` |
| OpenMP | 同一 LLVM 发行版的 libomp；上述前缀的 `lib/x86_64-unknown-linux-gnu/libomp.so` |
| C++ 标准库 | Clang 选择系统 GCC 13 头文件；运行时为 `/software/Applications/gcc/13.3.0/lib64/libstdc++.so.6` |
| CMake / Ninja | CMake 3.31.0 站点 module；`/home/Yxwxwx/Applications/ninja` 1.13.2 |
| MPI | Open MPI 5.0.6，GCC 13.3.0 module；`/software/Applications/openmpi/5.0.6-gcc-13.3.0` |
| BLAS / LAPACK | MKL 2025.0，LP64，OpenMP profile 使用 intel_thread + LLVM libomp，Serial profile 使用 sequential；`/software/Applications/intel/mkl/2025.0`。可选 OpenBLAS 0.3.34 serial |
| HDF5 | 1.14.5，serial C API，非 threadsafe；`/software/Applications/cpplib/hdf5/1.14.5-gcc` |
| GoogleTest | 1.15.0，站点静态库；`/software/Applications/googletest/1.15.0` |
| GCC 检查 | `/software/Applications/gcc/13.3.0/bin/g++`，仅 core 的 C++20 可移植性检查 |

实测标准库宏为 `_GLIBCXX_RELEASE=13`、`__GLIBCXX__=20240904`、`_GLIBCXX_USE_CXX11_ABI=1`；系统头文件与 module 运行库来自不同安装位置，本记录只证明这组组合通过了所列测试。搜索路径记录在 `tmp/phase1/clang-stdlib-search.log`，运行库记录在 `tmp/phase1/sdk-consumer-libraries.log`。

`tools/dev-env.sh` 在子 shell 中清理 module、加载上述依赖并固定搜索路径，不修改调用者的 shell。它清除预加载库、隐式头文件路径和外部编译标志，默认单线程 MKL、固定单线程 OpenBLAS、禁止 OpenMP 动态调整和嵌套团队。本站启动环境的无限栈限制会导致 LLVM 工具启动异常，脚本只在子进程将栈设为 8192 KiB；编译、格式化及测试均从该入口运行。

### 源码与构建来源

LLVM 使用 [官方 21.1.8 release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-21.1.8) 的 `llvm-project-21.1.8.src.tar.xz`：

```text
SHA256 4633a23617fa31a3ea51242586ea7fb1da7140e426bd62fc164261fe036aa142
签名指纹 FFB3368980F3E6BB5737145A316C56D064CACBA5
```

发行签名已验证，公钥来自官方发布密钥文件；独立 keyring 未建立个人信任认证。源码、签名、校验记录、构建日志和 Slurm 脚本保存在 `/home/Yxwxwx/Applications/autoqc-toolchain-21.1.8/`。最终安装作业为 `254903`，`COMPLETED / 0:0`；`build/installation.complete` 记录了工具版本、Release 和 assertions OFF。

构建脚本为 `tools/build_llvm.sh`，对应站点提交入口为上述目录的 `build-llvm.slurm`。构建启用 clang、lld、LLVM shared library、开发头文件、CMake package、compiler-rt 和 host OpenMP；目标为 X86，关闭 offload 与上游大型测试。最大编译并行度 8，链接并行度 1。LLVM 21 会自动加入 UBSan/LSan，显式 sanitizer 列表使用 `asan;tsan`，避免重复配置。没有安装或调用 clangd / clang-tidy。

21.1.8 是本项目锁定的 LLVM 21 候选版本，不是“最新 LLVM”的声明。选择依据包含 [Enzyme v0.0.302 的 CI 配置](https://github.com/EnzymeAD/Enzyme/blob/v0.0.302/.github/workflows/ccpp.yml)；本轮没有编译 Enzyme 插件，不能据此宣称 AD 组合已验证。

OpenBLAS 使用 [官方 0.3.34 release](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34)，源码 SHA256 与官方 release asset digest 一致：

```text
cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed
```

来源记录及完整 `build.slurm` 在 `/home/Yxwxwx/Applications/autoqc-openblas-0.3.34/`，作业 `254908` 为 `COMPLETED / 0:0`。使用 Clang 21.1.8 和 GCC 13.3.0 gfortran，构建共享库、CBLAS、LAPACKE 和 LAPACK：

```text
USE_THREAD=OFF  USE_OPENMP=OFF  USE_LOCKING=ON  INTERFACE64=OFF
DYNAMIC_ARCH=ON  TARGET=CORE2  DYNAMIC_LIST=CORE2;HASWELL;SKYLAKEX
NUM_THREADS=64
```

这里的 `NUM_THREADS` 控制内部并发调用缓冲容量，库实际报告 `SINGLE_THREADED`，线程数为 1、parallel mode 为 0。动态库不依赖 libgomp/libomp。原有含 libgomp 的 OpenBLAS 安装保留，当前 profile 使用独立前缀。

## 构建、测试与安装

下面命令从仓库根目录执行，不会自动下载第三方依赖：

```sh
cd /home/Yxwxwx/code/autoqc
tools/dev-env.sh cmake --preset native-release
tools/dev-env.sh cmake --build --preset native-release
tools/dev-env.sh ctest --preset native-release
tools/dev-env.sh cmake --install tmp/native-release
```

`core-only`、`native-release`、`native-debug` 三个 preset 的构建目录都在 `tmp/`；安装前缀分别为 `tmp/sdk-<preset>`。mu01 构建使用 1 个并行任务，CTest 串行执行各测试。正式回归测试使用 `unit_test/` 下的 GoogleTest；临时探针、基准与日志均放在 `tmp/`。

`autoqc::core` 导出 allocator、ndarray、blas、lapack 头文件和 C++20 要求，不链接第三方数值库。独立 consumer 可直接写：

```cmake
find_package(autoqc 0.1 CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE autoqc::core)
```

需要本次选择的依赖组合时，用 `find_package(autoqc CONFIG REQUIRED COMPONENTS native)` 和 `autoqc::native`。native 是依赖集合 target，目前不表示已经实现科学、存储或分布式 API；HDF5 的 C package 检查需要 consumer 启用 C 语言。

支持的配置项为 `AUTOQC_THREAD_BACKEND=Serial|OpenMP`、`AUTOQC_ENABLE_MPI`、`AUTOQC_ENABLE_STORAGE`、`AUTOQC_ENABLE_NUMERICS`、`AUTOQC_NUMERICS_BACKEND=MKL|OpenBLAS` 和 `AUTOQC_ALLOCATOR=System`。不支持的线程/allocator 取值会报错；显式启用却缺失的依赖也会使配置失败。关闭测试及所有可选组件时，不查找 GoogleTest、MPI、OpenMP、HDF5、MKL、OpenBLAS 或 LLVM。

安装目录中的 `share/autoqc/autoqc-build-info.txt` 记录编译器、所选能力与配置/头文件 fingerprint。此 fingerprint 用于辨认构建，不是不同工具链之间的 ABI 兼容证明。

本工作区独立 consumer 的复现命令：

```sh
tools/dev-env.sh cmake -S tmp/sdk-consumer -B tmp/sdk-consumer-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -Dautoqc_DIR="$PWD/tmp/sdk-native-release/lib/cmake/autoqc"
tools/dev-env.sh cmake --build tmp/sdk-consumer-build --parallel 2
tools/dev-env.sh ctest --test-dir tmp/sdk-consumer-build --output-on-failure
```

它只使用已安装 SDK，没有 `add_subdirectory` 或源码头文件路径；还检查没有引入 MPI/HDF5/OpenMP/LLVM targets。按临时文件统一放 `tmp/` 的约定，consumer 是独立 CMake 项目，但物理位置仍在本仓库的临时目录。另从仓库外的工作目录执行了配置/构建/测试，并清除了 MPI、HDF5、OpenBLAS 等 package 搜索变量。

## 初始工具链验收范围（2026-10-13，历史记录）

| 检查 | 结果与证据 |
| --- | --- |
| Clang C++20 / LLVM 开发包 | concepts、span、PMR、complex、source_location 程序通过；独立 LLVM CMake consumer 1/1 通过 |
| allocator Debug / Release | 三个 preset 各 19/19 GoogleTest 通过；`tmp/phase1/<preset>-test.log` |
| allocator sanitizer | Clang ASan + UBSan + LSan 19/19 通过；`tmp/phase1/zig-sanitized-test.log` |
| GCC core | GCC 13.3.0 Release，19/19 GoogleTest 通过；`tmp/phase1/gcc-test.log` |
| 安装消费 | 只链接 `autoqc::core` 的独立 consumer 1/1 通过；`tmp/phase1/sdk-consumer-test.log` |
| 配置契约 | 无可选依赖的 core 成功，非法选项和缺失依赖明确失败；`tmp/phase1/config-contracts.log` |
| 混合并行 | 1×1、1×2、2×1、2×2 和 worker 失败注入通过；`tmp/phase1/clean-shell-hybrid.log` |
| 2×4 扩展检查 | Slurm `254948` 已提交；记录时为 `PENDING (AssocGrpCpuLimit)`，尚未通过 |

最终回归从 `env -i` 启动的 shell 加载 `tools/dev-env.sh` 完成；各 preset、sanitizer 和混合探针均重新执行，完成标记为 `tmp/phase1/final-clean-shell.log`。修改的 C++ 文件已使用 Clang 21.1.8 的 clang-format 和仓库配置格式化；没有运行 Git、clangd 或 clang-tidy。

混合探针源文件为 `tmp/toolchain/{main.cpp,numerics.hpp,storage.hpp}`，链接已安装的 `autoqc::native`。小规模验证在 mu01 上完成，遵守当前用户 cgroup 的 4 CPU / 16 GiB 限额，不使用 oversubscribe。8 CPU 的 2×4 检查在计算节点队列等待资源，不重复提交。

探针检查的行为包括：

- double/complex GEMM 的 N/T/C 组合、非紧凑 leading dimension、alpha/beta 及 beta=0 时的 NaN 输出；与独立标量循环比较。
- `LAPACKE_dsyev_work` / `LAPACKE_zheev_work` 的 workspace 查询和显式资源分配，特征对残差/正交性容差为 `2e-12`；检查 LP64 整数边界。
- `MPI_THREAD_FUNNELED`、自有 communicator、非均匀任务分配及空 rank；MPI 调用只在初始化线程执行，非阻塞归约完成前保留 buffer owner。
- 每线程独立固定 scratch，热点循环没有新的 autoqc 上游申请；worker 异常在并行区域内捕获，再由主线程协调 ranks 退出。
- HDF5 实数及显式 compound complex 数据的关闭/重开、完整往返、hyperslab 更新/读取和零长度数据集。使用每 rank 文件及同步 C API，没有执行 Parallel HDF5 collective I/O。
- 进程实际加载的 MPI、HDF5、OpenBLAS 前缀，以及仅有一套 LLVM libomp；拒绝混入 libgomp、libiomp 和额外 malloc interposer。检查实际 OpenMP team、CPU 绑定与进程线程数。

以下历史探针只适用于当时的 OpenBLAS SDK，其源码使用 OpenBLAS 专属头文件及运行库检查。当前 MKL 安装消费验证见上方记录；尚未重跑 MKL 的 MPI 混合探针。原 4 CPU 以内组合的命令：

```sh
tools/dev-env.sh cmake -S tmp/toolchain -B tmp/toolchain-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -Dautoqc_DIR="$PWD/tmp/sdk-native-release/lib/cmake/autoqc"
tools/dev-env.sh cmake --build tmp/toolchain-build --parallel 2
tools/dev-env.sh ctest --test-dir tmp/toolchain-build -V -j 1 \
  -R '^hybrid_(1x1|1x2|2x1|2x2|worker_error)$'
```

`tmp/toolchain/verify.slurm` 在 8 CPU 分配中执行全部六项。用 `squeue -j 254948` / `sacct -j 254948` 查询现有作业，日志为 `tmp/phase1/verify-254948.log`。

Sanitizer 检查只针对 allocator，不将第三方二进制库算作已插桩：

```sh
tools/dev-env.sh cmake -S . -B tmp/allocator-zig-sanitized -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined
tools/dev-env.sh cmake --build tmp/allocator-zig-sanitized --parallel 2
tools/dev-env.sh env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir tmp/allocator-zig-sanitized --output-on-failure -j 1
```

## 内存计量与基准的边界

BudgetAllocator 只计量经过它的逻辑字节；arena backing、子分配和进程 RSS 分开报告。探针为每个 worker 预留 4 KiB scratch，单 rank autoqc 分配预算为 1 MiB，HDF5 raw cache 为 64 KiB、metadata cache 上限为 1 MiB。HDF5 其他内部结构、OpenBLAS packing 缓冲、MPI/libomp、线程栈、系统分配器及异常运行时仍是外部开销，没有伪装成 allocator 控制的内存。

本轮小算例峰值 RSS 约 17–22 MiB/rank；探针用 256 MiB/rank 作为进程内存验收上限，队列作业申请 4 GiB。该检查是小算例的观测门槛，不是通用运行时内存预算器，也不证明真实大规模算例的峰值。2×2 正常算例的 autoqc 逻辑峰值最高为 8768 字节/rank，最终 live bytes 和 live allocation count 为零。

`tmp/allocator-benchmark.cpp` 比较改造前的本仓库 PMR 实现与新接口：mu01 / Xeon Gold 6526Y，Clang 21.1.8，`-O3 -DNDEBUG -std=c++20`，单线程；预热 1 轮、测量 5 轮，每轮 500000 次 256 个 double 的分配/使用/释放/reset，backing 仅分配一次。每次循环时间中位数为旧版 17.532 ns、新版 10.362 ns，原始数据见 `tmp/phase1/allocator-benchmark-{old,new}.log`。这是可内联、允许编译器优化的微基准，未固定 CPU 频率，不据此推断系统分配器或量化计算的普遍加速。

未验证：Enzyme/AD、TCMalloc/oneTBB allocator、Parallel HDF5、多节点 MPI、macOS/Windows/WASM，以及科学方法。未执行上游 LLVM/OpenBLAS 的完整测试套件或 TSan 测试；本轮检查只覆盖上表列出的 Linux SDK 组合。
