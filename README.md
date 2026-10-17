# autoqc

C++20 量子化学项目。当前实现是供后续科学方法复用的基础设施，尚不包含完整的
量子化学计算方法。

## 代码布局

- `src/utils/`：显式 allocator、NDArray、BLAS/LAPACK、内存规划、OpenMP/MPI、
  HDF5、scratch 和 checkpoint；所有项目类型仍在 `autoqc` 命名空间。
- `unit_test/utils/`：对应的 C++ 测试及可选 NumPy/h5py 互操作测试。
- `cmake/`：可安装的 `autoqc::core` / `autoqc::native` 配置与依赖发现。
- `docs/`：接口契约及注明验证范围的历史报告。
- `tmp/`：被忽略的构建、安装、benchmark、临时探针及日志。

代码统一使用 `#include "utils/ndarray.hpp"` 等路径。安装后头文件位于
`include/autoqc/utils/`；链接导出的 CMake target 即可沿用同样的 include。
没有保留旧的根目录头文件转发层。

NDArray 优先提供本地及节点内 OpenMP 运算，MPI 显式用于跨节点。科学方法决定
跨节点的数据分布和调度；MPI 支持不得牺牲本地性能，具体要求和当前验证缺口见
[ndarray](docs/ndarray.md)。内存来源和工作区必须显式提供。

## 构建与测试

需要 CMake 3.28+、C++20 编译器和 Ninja；构建测试还需要 GoogleTest。
原生后端按选项查找 OpenMP、MPI、HDF5 及 MKL/OpenBLAS，不自动下载依赖。
本集群的工具链由 `tools/dev-env.sh` 提供；其他环境可直接使用 CMake。

```sh
tools/dev-env.sh cmake --preset core-only
tools/dev-env.sh cmake --build --preset core-only
tools/dev-env.sh ctest --preset core-only
tools/dev-env.sh cmake --install tmp/core-only
```

`native-release` / `native-debug` preset 启用原生后端，其默认测试仅运行本地项。
在计算节点运行编译和数值测试，跨节点测试另行申请资源，每节点一个 MPI rank。
测试分类、启动器配置与 Python 依赖见 [unit_test/README.md](unit_test/README.md)。
编辑器和严格诊断配置见 [TOOLING.md](TOOLING.md)。
