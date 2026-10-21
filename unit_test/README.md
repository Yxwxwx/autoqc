# 单元测试

所有正式测试使用 GoogleTest，构建与临时数据均写入仓库 `tmp/`。
`utils/` 每个模块一个 `.cpp`；`mol/mole_test.cpp` 展示和验证分子模块的完整使用流程。

| 文件 | 范围 |
| --- | --- |
| utils/allocator_test.cpp | 显式资源、预算、arena、失败释放 |
| utils/memory_plan_test.cpp | phase 布局复用、对象生命周期和对齐 |
| utils/simd_test.cpp | SIMD 尾部、融合 FMA 与退路 |
| utils/ndarray_test.cpp | 本地视图、einsum、显式 MPI 与分布式数组 |
| utils/blas_test.cpp、utils/lapack_test.cpp | 实复数后端、转置/共轭、工作区和数值失败 |
| utils/parallel_test.cpp | OpenMP、MPI 生命周期、协议及线程限制 |
| utils/storage_test.cpp | HDF5 schema、有界 I/O 和分布式读写 |
| utils/scratch_test.cpp、utils/checkpoint_test.cpp | 文件资源、清理及 generation 提交 |
| utils/autodiff_test.cpp | 可选 affine JVP/VJP |
| mol/mole_test.cpp | Basis 解析/生成布局、Mole 构建与所有权、I/O、积分及并行消费 |

```sh
ctest --test-dir tmp/native-release -LE mpi --output-on-failure
ctest --test-dir tmp/native-release -L mol -LE mpi --output-on-failure
ctest --test-dir tmp/native-release -L utils -LE mpi --output-on-failure
```

基组直接使用仓库 `basis/`，不另存重复数据。可选功能按实际构建配置注册检查。
MPI 分支从相同模块文件独立编译，由自定义 GoogleTest main 负责 MPI 生命周期；
仅在有节点分配时运行 `mpi` 标签，每节点一个 rank、节点内 OpenMP，最多使用 16 核。
CMake 的 `MPIEXEC_*` 由调用方配置，不在正式源码中写入站点启动器或网络地址。

PySCF/h5py 参考、性能基准及安装 CLI 专项探针属于 `tmp/` 中的独立验证，
不再作为正式单测目标；GoogleTest/SDK 不要求 Python。
