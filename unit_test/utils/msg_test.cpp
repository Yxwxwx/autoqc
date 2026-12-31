#include "utils/msg.hpp"

#include <cstdio>
#include <sstream>

#include <gtest/gtest.h>

namespace autoqc {

static_assert(!Msg<0>::Enabled<1>());
static_assert(Msg<3>::Enabled<3>());
static_assert(!Msg<3>::Enabled<4>());
static_assert(Msg<9>::Enabled<9>());

TEST(Msg, FiltersAtCompileTimeAndPreservesFormatting) {
  std::ostringstream output;
  Msg<0>::println<1>(output, "hidden {}", 17);
  Msg<2>::print<2>(output, "warning {:04x}: ", 42);
  Msg<2>::println<3>(output, "hidden note");
  Msg<2>::println<1>(output, "{{{:.2f}}}", 1.25);
  Msg<0>::print<0>(output, "unconditional");
  EXPECT_EQ(output.str(), "warning 002a: {1.25}\nunconditional");
}

TEST(Msg, DefaultOutputNewlinesAndExplicitStderr) {
  testing::internal::CaptureStdout();
  msg::print("value={}", 7);
  msg::println(" {}", "ok");
  msg::println();
  Msg<0>::println("hidden");
  EXPECT_EQ(testing::internal::GetCapturedStdout(), "value=7 ok\n\n");
  testing::internal::CaptureStderr();
  msg::println<0>(stderr, "error {}", 5);
  static_assert(noexcept(msg::ReportError("failed")));
  msg::ReportError("invalid {}");
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "error 5\ninvalid {}\n");
}

}  // namespace autoqc
