# BLAS 能力与线程契约

`blas.hpp` 是薄的 row-major GEMM 适配，支持 N/T/adjoint，包含 LP64 参数预检和
native 回退。`BlasGemm` 本身不分配工作区、不改变线程设置；调用方必须提供合法存储
和不与只读输入重叠的输出。MKL/OpenBLAS 内部的缓存和 scratch 属于外部内存。

对复双精度 `A A†`，MKL 和 CBLAS 在输入地址、行距一致且系数为实时可调用
HERK，并用共轭转置补齐另一半。β 为零时不读旧输出。β 非零时，只有原矩阵
逐元素严格 Hermitian 才能这样做，否则使用通用 GEMM。

`NDArraySpace::Axpy` 在实双精度向量长度至少为 4096 时调用 CBLAS DAXPY，
复双精度向量长度至少为 128 时调用 ZAXPY。两者都要求系数非零、长度满足 ABI、
向量连续、互不重叠且无共轭标记。其他情况和 Native 后端
沿用 `CopyInto`，保留别名检查、步长和复共轭语义。

Clang/GCC 的 x86 OpenBLAS 路径在 GEMM 返回后、CPU/OS 支持 AVX 时清理上半寄存器，
避免第三方 kernel 遗留的 AVX 状态使后续 SSE 代码变慢。独立的函数调用保持调用者
活跃向量的 ABI 约定，不改变 MXCSR、舍入或精度；其他平台/后端不执行该操作。
能力检查读取编译器缓存，不逐次执行 CPUID。此修复来自同一程序中诊断 GEMM 后
libcint `exp` 热点的对照实验，证据见 `tmp/perf/scf-20261102/threading-unification/`。

`ConfiguredBlasCapabilities()` 返回当前 SDK 的 constexpr 配置契约。
`GetBlasCapabilities()` 用于宿主串行初始化时读取实际后端；OpenBLAS 配置查询写入
vendor 的共享缓冲区，不能在多个 worker 中反复查询。能力值只包含枚举、bool 和 int，
不拥有动态内存。`Name()` 返回静态名称，`kIntegerLimit` 是本适配接受的 int 边界。

| 配置 | 局部线程覆盖 | 默认并发调用 | 固定线程数 |
| --- | --- | --- | --- |
| native | 无 | 支持 | 1 |
| MKL sequential | 无 | 支持 | 1 |
| MKL + OpenMP | MKL thread-local | 支持 | 0：局部覆盖 |
| OpenBLAS serial | 本适配不提供 | 已确认 USE_LOCKING 时支持，否则 unknown | 1 |
| 未识别 CBLAS | 不提供 | unknown | 0：unknown |

默认构造的能力描述保持 unknown，不会隐式授予线程/并发能力；普通策略默认使用上述
Configured 快照。MKL 的并发契约依据其
[线程安全说明](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2024-1/improving-performance-with-threading.html)。

CMake 的 OpenBLAS 目标保留 serial component，在本机配置阶段串行探测 USE_LOCKING；
成功才导出 `AUTOQC_OPENBLAS_CONCURRENT`。交叉编译不执行这个探测，并发能力保持
unknown。探测结果和头文件共同进入 SDK fingerprint。配置后的 SDK 仍要求使用匹配的
依赖库；宿主替换库或改变设置后，应重新获取、核对能力。

OpenBLAS 单线程构建不能据此推断并发安全，见
[OpenBLAS FAQ](https://www.openmathlib.org/OpenBLAS/docs/faq/#how-can-i-use-openblas-in-multi-threaded-applications)。
安装的 0.3.34 提供新的 local setter 符号，但本适配采用固定进程配置，不调用它，也不
把它列为本适配已验证的覆盖能力。没有任何 worker 调用 OpenBLAS 的进程级 setter。

`BlasThreadScope(n)` 只在 threaded MKL 下应用正数请求，析构恢复之前的局部设置。
`IsApplied()` 只有确实调用了支持的局部覆盖才为 true；不支持或 n≤0 返回 false，
不伪装成功。恢复先前值（包括表示继承全局设置的 0）避免 OpenMP worker 复用时泄漏
策略，符合 [MKL 文档](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-1/mkl-set-num-threads-local.html)。
这是线程上限请求，vendor 仍可因矩阵大小或运行时限制使用更少线程。

## Einsum 策略

`EinsumExecutionPolicy{max_threads, threading, blas}` 保存值类型的能力快照。
前两个参数的既有写法不变，第三个默认使用 ConfiguredBlasCapabilities。宿主可显式
提供已验证的快照；不能为不支持的后端宣称 local override，也不能篡改已知的固定
线程数。未识别 CBLAS 的固定线程数和并发安全须由宿主声明。

    auto capabilities = autoqc::GetBlasCapabilities();  // 初始化阶段一次
    autoqc::EinsumExecutionPolicy policy{
        16, autoqc::EinsumThreading::kAuto, capabilities};

| 调度枚举 | 真实执行方式 | 必要条件 |
| --- | --- | --- |
| kSerial | 单个调用者、BLAS 1 线程 | 可局部设为 1，或固定为 1 |
| kBatch（OuterParallel） | 外层 OpenMP、多批 GEMM 各 1 线程 | 上述条件、后端并发安全、足够 worker packing |
| kGemm（InnerBlas） | 外层独占、串行调度 BLAS 调用、库内并行 | 支持局部覆盖，或实际固定线程数匹配且不超过预算 |

Auto 只从可执行模式选择。显式 kBatch/kGemm 保留既有偏好语义：无并行收益/能力或
worker 不足时可报告 kSerial，不会把串行说成多线程。固定为 N>1 的后端不能伪装
Serial/Outer；线程数未知或超预算时，无法执行的计划在准备阶段以 kBackend 拒绝。
`Schedule()` 描述准备好的模式和上限，不能据此断言每次 vendor 实际启动相同线程数。
native 回退类型（例如 long double）通过 `BackendCapabilities()` 如实报告 native，
不会继承 MKL 的 InnerBlas 能力。

进入任何现有 OpenMP region（包括 num_threads(1) 的 serialized region）后，不新建
嵌套 team；BLAS 必须能串行运行。多 worker 的现有 team 还要求后端允许并发调用。
threaded 配置要求 OpenMP 3.0 以上，以便正确查询 serialized region 的层级；
不支持该 API 的工具链应使用 Serial 配置。
可预检失败在写输出前拒绝；零输出/alpha=0 无需调用 BLAS。未知/不允许并发的后端
在普通串行调用中要求宿主独占，无法自动侦测任意 std::thread、任务或外部库的竞争。
调用方须为各个同时执行的请求分配互不超额的线程预算、输出和 scratch。

MatmulInto 和 LAPACK Into 保留调用方管理 BLAS 线程的契约，不隐式套用 einsum 策略。
其 raw backend 调用及第三方运行时开销须单独预算，不能把 workspace=0 解释为进程
零 malloc 或 RSS 被 AutoQC 完整控制。

## LAPACK 与失败语义

`utils/lapack.hpp` 接收 column-major 矩阵及显式工作区，实数与复数路径独立。
常用分解、求解与特征值接口通过成熟后端执行；维数、leading dimension、LP64 范围、
容量和非支持 alias 在调用前校验。底层分解可覆盖输入，数值失败不承诺回滚。
高层 Into 调用与 workspace 查询位于 `ndarray.hpp`。workspace=0 仅表示不需要调用方
临时区，不代表第三方库没有缓存或内部申请。

`EighWorkspace<T>(n, optimal, driver)` 和 `EighInto(..., workspace, driver)`
默认采用 `EighDriver::kQr`；显式 `kDivideConquer` 使用 `syevd/heevd`，仍返回全部
升序本征值及本征向量。查询和执行必须指定相同驱动；分治需要更多 scalar/real
工作区及 integer 工作区，三者都由调用方分配并预检。`optimal=false` 使用后端
规定的最小容量，执行不查询或分配。空矩阵、lower-triangle/共轭/stride、输入保留
及失败时不发布输出的语义不变；退化本征空间内的向量表示可能随驱动改变。

测试见 `unit_test/utils/blas_test.cpp` 与 `unit_test/utils/lapack_test.cpp`。
