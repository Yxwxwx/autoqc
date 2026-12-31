#ifndef AUTOQC_UTILS_MSG_HPP
#define AUTOQC_UTILS_MSG_HPP

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <format>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <string_view>
#include <system_error>
#include <utility>

#include "utils/cast.hpp"

#if __has_include(<print>)
#include <print>

#endif
#ifndef AUTOQC_USE_STD_PRINT
#if defined(__cpp_lib_print) && __cpp_lib_print >= 202207L
#define AUTOQC_USE_STD_PRINT 1
#else
#define AUTOQC_USE_STD_PRINT 0
#endif
#endif
#if AUTOQC_USE_STD_PRINT && !defined(__cpp_lib_print)
#error "AUTOQC_USE_STD_PRINT requires standard-library <print> support"
#endif

namespace autoqc {

// Levels: 0 unconditional, 1 error, 2 warning, 3 note, 4 info, 5..9 debug.
// Filtering is compile-time; disabled messages do not format or write.
// Argument expressions still evaluate before entering the wrapper.
// Standard-library formatting, I/O buffering and exceptions are external
// memory.
template <int verbose = 3>
struct Msg {
  static_assert(verbose >= 0 && verbose <= 9);
  template <int level = 3>
  static constexpr bool Enabled() {
    static_assert(level >= 0 && level <= 9);
    return level <= verbose;
  }
  template <int level = 3, class... Args>
  static void print(std::format_string<Args...> format, Args&&... args) {
    if constexpr (Enabled<level>()) {
#if AUTOQC_USE_STD_PRINT
      std::print(format, std::forward<Args>(args)...);
#else
      Output<false>(std::cout, format, std::forward<Args>(args)...);
#endif
    }
  }
  template <int level = 3, class... Args>
  static void println(std::format_string<Args...> format = "", Args&&... args) {
    if constexpr (Enabled<level>()) {
#if AUTOQC_USE_STD_PRINT
      std::println(format, std::forward<Args>(args)...);
#else
      Output<true>(std::cout, format, std::forward<Args>(args)...);
#endif
    }
  }
  template <int level = 3, class... Args>
  static void print(std::ostream& output, std::format_string<Args...> format,
                    Args&&... args) {
    if constexpr (Enabled<level>()) {
      Output<false>(output, format, std::forward<Args>(args)...);
    }
  }
  template <int level = 3, class... Args>
  static void println(std::ostream& output,
                      std::format_string<Args...> format = "", Args&&... args) {
    if constexpr (Enabled<level>()) {
      Output<true>(output, format, std::forward<Args>(args)...);
    }
  }
  template <int level = 3, class... Args>
  static void print(std::FILE* output, std::format_string<Args...> format,
                    Args&&... args) {
    if constexpr (Enabled<level>()) {
      Output<false>(output, format, std::forward<Args>(args)...);
    }
  }
  template <int level = 3, class... Args>
  static void println(std::FILE* output,
                      std::format_string<Args...> format = "", Args&&... args) {
    if constexpr (Enabled<level>()) {
      Output<true>(output, format, std::forward<Args>(args)...);
    }
  }
  // Formatting and raw data writes are never filtered by verbosity.
  template <class Output, class... Args>
  static auto format_to(Output output, std::format_string<Args...> format,
                        Args&&... args) {
    return std::format_to(output, format, std::forward<Args>(args)...);
  }
  template <class Output, class... Args>
  static auto format_to_n(Output output, std::iter_difference_t<Output> count,
                          std::format_string<Args...> format, Args&&... args) {
    return std::format_to_n(output, count, format, std::forward<Args>(args)...);
  }
  static std::size_t write(std::FILE* output, std::string_view bytes) {
    return bytes.empty() ? 0
                         : std::fwrite(bytes.data(), 1, bytes.size(), output);
  }

  // Exception handlers cannot safely invoke the potentially throwing formatter.
  static void ReportError(std::string_view message) noexcept {
    for (const auto part : {message, std::string_view{"\n"}}) {
      if (write(stderr, part) != part.size()) {
        return;
      }
    }
  }

 private:
  // Stream directly into existing FILE buffering, without an owning string.
  class FileIterator {
   public:
    // Standard output-iterator spellings.
    // NOLINTNEXTLINE(readability-identifier-naming)
    using difference_type = std::ptrdiff_t;
    // NOLINTNEXTLINE(readability-identifier-naming)
    using iterator_category = std::output_iterator_tag;
    explicit FileIterator(std::FILE* output) : output_(output) {}
    FileIterator& operator*() {
      return *this;
    }
    FileIterator& operator++() {
      return *this;
    }
    FileIterator operator++(int) {
      return *this;
    }
    FileIterator& operator=(char value) {
      if (std::fputc(as<unsigned char>(value), output_) == EOF) {
        throw std::system_error(errno == 0 ? EIO : errno,
                                std::generic_category());
      }
      return *this;
    }

   private:
    std::FILE* output_;
  };
  template <bool newline, class... Args>
  static void Output(std::ostream& output, std::format_string<Args...> format,
                     Args&&... args) {
    auto end = std::format_to(std::ostreambuf_iterator<char>(output), format,
                              std::forward<Args>(args)...);
    if constexpr (newline) {
      *end++ = '\n';
    }
    if (end.failed()) {
      throw std::system_error(EIO, std::generic_category());
    }
  }
  template <bool newline, class... Args>
  static void Output(std::FILE* output, std::format_string<Args...> format,
                     Args&&... args) {
#if AUTOQC_USE_STD_PRINT
    if constexpr (newline) {
      std::println(output, format, std::forward<Args>(args)...);
    } else {
      std::print(output, format, std::forward<Args>(args)...);
    }
#else
    auto end = std::format_to(FileIterator(output), format,
                              std::forward<Args>(args)...);
    if constexpr (newline) {
      *end = '\n';
    }
#endif
  }
};

// Intentional standard-library-like public spelling.
// NOLINTNEXTLINE(readability-identifier-naming)
using msg = Msg<>;

}  // namespace autoqc

#endif  // AUTOQC_UTILS_MSG_HPP
