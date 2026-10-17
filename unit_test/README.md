# 基础设施测试

`utils/` 对应 `src/utils/`。构建入口为本目录的 CMakeLists，所有编译产物及测试
临时数据写入仓库 `tmp/` 下的构建目录。正式测试不依赖 `tmp/` 中预先存在的源码。

| 文件 | 范围 |
| --- | --- |
| allocator_test.cpp | 显式分配、预算、arena 和失败路径 |
| ndarray_test.cpp、einsum_test.cpp | 本地视图、布局、缩并、工作区与数值正确性 |
| blas_test.cpp、lapack_test.cpp | 实复数后端、转置/共轭及失败边界 |
| memory_plan_test.cpp | 单次 backing 布局及跨 phase 生命周期 |
| parallel_test.cpp、parallel_mpi_test.cpp | 本地执行、MPI 上下文、协议与线程边界 |
| ndarray_mpi_test.cpp | 显式数组广播/归约与方法层组合 |
| ndarray_distributed_test.cpp | 分布式 NDArray、tile、远程访问及可选 GEMM 计划 |
| storage_test.cpp、storage_integration_test.cpp | HDF5 类型/schema、有界 I/O 与跨 rank 读取 |
| scratch_test.cpp、checkpoint_test.cpp | 文件资源生命周期及完整 checkpoint 提交 |

所有测试带 `utils` 标签；多 rank 测试另带 `mpi` 标签，模块标签可组合筛选。
默认 native test preset 排除 `mpi`，避免在单节点误启动多个 rank。

```sh
ctest --test-dir tmp/native-release -LE mpi --output-on-failure
ctest --test-dir tmp/native-release -L mpi -N
```

跨节点验证应在分配好的 2/3/4 节点中运行，每节点一个 rank、每 rank 两个
OpenMP worker，最多 8 核。通过 CMake 的 `MPIEXEC_EXECUTABLE`、
`MPIEXEC_NUMPROC_FLAG`、`MPIEXEC_PREFLAGS`、`MPIEXEC_POSTFLAGS` 配置集群启动器。
例如使用已正确绑定计算资源的 Open MPI，可将 PREFLAGS 配为
`--map-by;ppr:1:node:PE=2;--bind-to;core`。网络接口选择由集群环境负责。
只有两个节点时可用 `-L mpi -R '2Ranks$|HostSingle$'`，不要运行 3/4-rank 项。
完整 `StorageMpi.CrossRankRead` 需要四个节点和共享工作目录，依次用 2 rank 写入、
3/4 rank 读取。正式源码不内嵌站点 IP、临时启动器或固定机器路径。

启用 HDF5 且所选 Python 能导入 NumPy/h5py 时，CMake 注册两个 Python
互操作驱动；可通过 `Python3_EXECUTABLE` 指定解释器。未安装这些可选依赖时，
C++ 测试仍然运行，但不算作已覆盖 Python 互操作。真实 Parallel HDF5 测试还要求
MPI-enabled HDF5；串行 HDF5 的 RootStreaming 通过不能替代该验证。

Benchmark 保留在 `tmp/`，不作为默认构建目标或单元测试依赖。
