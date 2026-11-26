# 核心功能测试

正式测试均使用 GoogleTest；每个模块只保留代表性的功能、数值、资源和失败路径检查，
由 CTest 按模块注册一次。历史组合矩阵、性能探针和外部 Python 对照不进入默认测试。

**两套配置的 CTest 条目合计不得超过 100，全部测试总耗时不得超过 5 分钟。**
该预算不包含配置、编译和静态分析。新增用例应替换重复场景，避免穷举方法与选项的笛卡尔积。

- `wick/`：精确代数/AOT 方程及完整 CCSD E/R 的独立矩阵验证。
- `mp/`、`cc/`：R/U/G MP2 与 CCSD、ROHF MP2 singles/半正则化与 PSA ROCCSD、冻结核、复数自旋混合/列重排与资源寿命。
- `utils/`：内存所有权/预算、实复数线性代数、NDArray/einsum/对称压缩、affine/GEMM 实复数 AD、solver、I/O。
- `mol/`：编译期基组、分子所有权、积分及 mdgint/libcint 对照。
- `scf/`：主打 HF 方法、关键收敛策略、稳定性、checkpoint、H/W/S 组合和代表性点群/双群。
- `ao2mo/`、`orbitals/`：实数/spinor 变换、分块写盘及轨道分析。
- MPI 保留 1/2 rank 核心检查；节点内使用 OpenMP。可选依赖只在启用时测试。
- CI 运行 FCI、CASCI 和可选的 native block2 DMRG 测试。相对论 SDK 示例可独立运行。

在分配的计算节点上，先完成 `build/` 和 `build-mpi/` 的构建，再执行：

```sh
tools/dev-env.sh ctest --test-dir build -j 4 --output-on-failure
tools/dev-env.sh ctest --test-dir build-mpi -j 4 --output-on-failure
```

两条命令的累计墙钟时间须小于 300 秒；同时核对两套 `ctest -N` 的总条目数。
MPI 启动器及绑核参数由调用方通过 CMake 的 `MPIEXEC_*` 配置。
基组使用仓库 `basis/`，测试数据与日志写入 `tmp/`，不在源码目录生成临时文件。
