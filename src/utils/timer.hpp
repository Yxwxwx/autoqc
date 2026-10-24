#ifndef AUTOQC_UTILS_TIMER_HPP
#define AUTOQC_UTILS_TIMER_HPP

#include <chrono>
#include <ctime>
#include <limits>
#include <ostream>
#include <ratio>

#include "utils/msg.hpp"

namespace autoqc {

// CPU time includes all threads in this process, so it may exceed wall time.
// Reading/resetting allocates nothing. Output uses the supplied stream/runtime.
template <class Unit = std::chrono::seconds>
class Timer {
 public:
  struct Times {
    double wall, cpu;
  };
  Timer() {
    Reset();
  }
  void Reset() {
    cpu_start_ = std::clock();
    wall_start_ = Clock::now();
  }
  Times Elapsed() const {
    const auto wall = Clock::now();
    const auto cpu = std::clock();
    using Duration = std::chrono::duration<double, typename Unit::period>;
    const double seconds =
        cpu_start_ == static_cast<std::clock_t>(-1) ||
                cpu == static_cast<std::clock_t>(-1) || cpu < cpu_start_
            ? std::numeric_limits<double>::quiet_NaN()
            : (static_cast<double>(cpu) - static_cast<double>(cpu_start_)) /
                  CLOCKS_PER_SEC;
    return {Duration(wall - wall_start_).count(),
            Duration(std::chrono::duration<double>(seconds)).count()};
  }
  void Print(std::ostream& output) const {
    const auto elapsed = Elapsed();
    msg::println(output, "wall time: {} {}, cpu time: {} {}", elapsed.wall,
                 kUnitName, elapsed.cpu, kUnitName);
  }
  void Print() const {
    const auto elapsed = Elapsed();
    msg::println("wall time: {} {}, cpu time: {} {}", elapsed.wall, kUnitName,
                 elapsed.cpu, kUnitName);
  }

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr const char* kUnitName = [] {
    using Period = typename Unit::period;
    if constexpr (std::ratio_equal_v<Period, std::nano>) {
      return "ns";
    } else if constexpr (std::ratio_equal_v<Period, std::micro>) {
      return "us";
    } else if constexpr (std::ratio_equal_v<Period, std::milli>) {
      return "ms";
    } else if constexpr (std::ratio_equal_v<Period, std::ratio<1>>) {
      return "s";
    } else if constexpr (std::ratio_equal_v<Period, std::ratio<60>>) {
      return "min";
    } else {
      static_assert(std::ratio_equal_v<Period, std::ratio<3600>>,
                    "Timer units: nanoseconds through hours");
      return "h";
    }
  }();
  Clock::time_point wall_start_;
  std::clock_t cpu_start_;
};

}  // namespace autoqc

#endif  // AUTOQC_UTILS_TIMER_HPP
