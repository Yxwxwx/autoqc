#ifndef AUTOQC_UTILS_CAST_HPP
#define AUTOQC_UTILS_CAST_HPP

#include <utility>

namespace autoqc {

template <class To, class From>
  requires requires(From&& value) {
    static_cast<To>(std::forward<From>(value));
  }
constexpr To as(From&& value) noexcept(
    noexcept(static_cast<To>(std::forward<From>(value)))) {
  return static_cast<To>(std::forward<From>(value));
}

}  // namespace autoqc

#endif  // AUTOQC_UTILS_CAST_HPP
