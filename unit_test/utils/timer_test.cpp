#include "utils/timer.hpp"

#include <chrono>
#include <cmath>
#include <sstream>
#include <string>
#include <thread>

#include <gtest/gtest.h>

namespace autoqc {

TEST(Timer, MeasuresElapsedWallAndProcessCpuTimeAndResets) {
  Timer<std::chrono::milliseconds> timer;
  const auto start = timer.Elapsed();
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const auto elapsed = timer.Elapsed();
  EXPECT_GE(elapsed.wall - start.wall, 5.);
  ASSERT_TRUE(std::isfinite(elapsed.cpu));
  EXPECT_GE(elapsed.cpu, start.cpu);
  timer.Reset();
  const auto reset = timer.Elapsed();
  EXPECT_GE(reset.wall, 0.);
  EXPECT_GE(reset.cpu, 0.);
  EXPECT_LT(reset.wall, elapsed.wall);
}

TEST(Timer, PrintsBothTimesInEachSelectedUnit) {
  const auto check = []<class Unit>(const char* unit) {
    const auto before = std::chrono::steady_clock::now();
    const Timer<Unit> timer;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::ostringstream output;
    timer.Print(output);
    const auto after = std::chrono::steady_clock::now();
    std::istringstream input(output.str());
    std::string wall, time, wall_unit, cpu, cpu_unit;
    double wall_value = -1, cpu_value = -1;
    input >> wall >> time >> wall_value >> wall_unit >> cpu >> time >>
        cpu_value >> cpu_unit;
    ASSERT_FALSE(input.fail());
    EXPECT_EQ(wall, "wall");
    EXPECT_EQ(cpu, "cpu");
    EXPECT_EQ(wall_unit, std::string(unit) + ',');
    EXPECT_EQ(cpu_unit, unit);
    EXPECT_GE(wall_value, 0.);
    EXPECT_GE(cpu_value, 0.);
    const double seconds =
        std::chrono::duration<double>(
            std::chrono::duration<double, typename Unit::period>(wall_value))
            .count();
    EXPECT_GE(seconds, .001);
    EXPECT_LE(seconds,
              std::chrono::duration<double>(after - before).count() * 1.00001);
    EXPECT_EQ(output.str().back(), '\n');
  };
  check.operator()<std::chrono::nanoseconds>("ns");
  check.operator()<std::chrono::microseconds>("us");
  check.operator()<std::chrono::milliseconds>("ms");
  check.operator()<std::chrono::seconds>("s");
  check.operator()<std::chrono::minutes>("min");
  check.operator()<std::chrono::hours>("h");
}

}  // namespace autoqc
