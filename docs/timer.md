# Timer

`utils/timer.hpp` 提供不分配内存的计时和重置。wall time 使用单调时钟；CPU time
累计当前进程的全部线程，不包含子进程，可能大于 wall time。CPU 时钟不可用或
发生回绕时返回 NaN。计时器本身不负责同步并行任务。

```cpp
#include "utils/timer.hpp"

autoqc::Timer<std::chrono::milliseconds> timer;
// 执行并等待计算完成。
timer.Print();  // wall time: ... ms, cpu time: ... ms
const auto [wall, cpu] = timer.Elapsed();
timer.Reset();
```

模板支持 `nanoseconds`、`microseconds`、`milliseconds`、`seconds`（默认）、
`minutes`、`hours`，结果为浮点数。`Print(stream)` 可写入调用方提供的输出流。
所有输出经过 [msg](msg.md)。格式化/输出的运行库分配不属于计时器的无分配保证。
