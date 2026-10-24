# msg：编译期 verbose 与统一输出

维护代码的文本输出只经过 `utils/msg.hpp`，标准库输出后端只出现在这个头文件。
默认 `autoqc::msg` 是 `Msg<3>`；算法可按编译期参数选用 `Msg<verbose>`，没有全局
可变 logger、运行期级别判断或消息容器。

```cpp
#include "utils/msg.hpp"

autoqc::msg::print("energy = {:.12f}", energy);
autoqc::msg::println(" Eh");
autoqc::Msg<2>::println<4>("info {}", value);  // 编译期关闭
autoqc::Msg<5>::println<4>("info {}", value);
autoqc::msg::println<0>(stderr, "error: {}", reason);
```

级别为 1 error、2 warning、3 note、4 info、5–9 debug；级别不大于 verbose 时输出。
verbose=0 关闭普通消息，显式级别 0 保留强制诊断/协议输出。`if constexpr` 移除关闭的
格式化和 I/O，但 C++ 调用参数仍会求值；昂贵参数用
`if constexpr (Msg<verbose>::template Enabled<level>())` 在调用处保护；依赖类型的
`print`/`println` 调用也需要 `template` 消歧。

`print`/`println` 使用标准 `format_string` 检查格式，可显式传 `ostream&` 或 `FILE*`。
`format_to`/`format_to_n` 是同名标准函数的薄封装；`write(FILE*, string_view)` 保留原始
字节并返回写入数。这些数据操作不受 verbose 过滤，避免破坏生成代码或二进制文件。
文件打开/关闭和科学数据存储继续由其所有者管理。

`AUTOQC_USE_STD_PRINT` 自动检测 `<print>`；设为 0 可强制流后端，设为 1 要求标准库支持。
同一程序各编译单元使用一致配置。可用时转发 `std::print/println`，否则默认将
`std::format_to` 写入 `std::cout`；显式文件/流直接写入其已有缓冲，不创建结果字符串。
格式化、I/O 缓冲及标准异常的内部内存属于标准库外部内存，不能视为 allocator 受控。
封装不额外保证整行原子性、MPI 同步或强制刷新。
