#include "utils/msg.hpp"

#include <array>
#include <cstdio>
#include <memory>
#include <ostream>
#include <sstream>
#include <streambuf>
#include <string_view>
#include <system_error>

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
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "error 5\n");
}

TEST(Msg, BoundedFormattingAndRawWritesAreNotVerboseMessages) {
  std::array<char, 4> buffer{};
  const auto formatted = Msg<0>::format_to_n(buffer.data(), 3, "{}", 12345);
  EXPECT_EQ(formatted.size, 5);
  EXPECT_EQ(formatted.out, buffer.data() + 3);
  EXPECT_EQ(std::string_view(buffer.data(), 3), "123");
  using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
  File file(std::tmpfile(), std::fclose);
  ASSERT_NE(file, nullptr);
  const std::string_view bytes("a\0b", 3);
  ASSERT_EQ(Msg<0>::write(file.get(), bytes), bytes.size());
  msg::println<0>(file.get(), "{}", 17);
  ASSERT_EQ(std::fflush(file.get()), 0);
  ASSERT_EQ(std::fseek(file.get(), 0, SEEK_SET), 0);
  std::array<char, 6> actual{};
  ASSERT_EQ(std::fread(actual.data(), 1, actual.size(), file.get()),
            actual.size());
  EXPECT_EQ(std::string_view(actual.data(), actual.size()),
            std::string_view("a\0b17\n", 6));
}

TEST(Msg, FailedStreamsAreReportedAndDisabledMessagesDoNotTouchThem) {
  class FailedBuffer : public std::streambuf {
    int_type overflow(int_type) override {
      return traits_type::eof();
    }
  } buffer;
  std::ostream output(&buffer);
  EXPECT_NO_THROW(Msg<0>::println<1>(output, "disabled"));
  EXPECT_THROW(msg::println(output, "visible"), std::system_error);
}

}  // namespace autoqc
