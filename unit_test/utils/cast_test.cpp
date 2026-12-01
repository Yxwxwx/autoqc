#include "utils/cast.hpp"

#include <complex>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

namespace autoqc {

enum class CastIndex : unsigned { kFirst = 1 };

template <class To, class From>
concept CanCast = requires(From&& value) { as<To>(std::forward<From>(value)); };

struct CastNumber {
  explicit constexpr operator int() & noexcept {
    return 1;
  }
  explicit constexpr operator int() const& noexcept {
    return 2;
  }
  explicit constexpr operator int() && {
    return 3;
  }
};

static_assert(as<int>(3.5) == 3);
static_assert(as<double>(42) == 42.0);
static_assert(as<long>(10) + 5 == 15L);
static_assert(as<unsigned char>(300) == 44);
static_assert(as<unsigned long long>(7) == 7ULL);
static_assert(as<unsigned>(-1) == ~0U);
static_assert(as<long double>(as<float>(-1.5)) == -1.5L);
static_assert(as<std::complex<double>>(2.0) == std::complex<double>{2.0, 0.0});
static_assert(as<std::complex<double>>(std::complex<float>{1.0F, -2.0F}) ==
              std::complex<double>{1.0, -2.0});
static_assert(as<CastIndex>(1U) == CastIndex::kFirst);
static_assert(as<unsigned>(CastIndex::kFirst) == 1U);
static_assert(
    std::is_same_v<decltype(as<const int&>(std::declval<int&>())), const int&>);
static_assert(CanCast<int, CastNumber&>);
static_assert(!CanCast<int, std::complex<double>>);
static_assert(!CanCast<int&, const int&>);
static_assert(noexcept(as<double>(42)));
static_assert(noexcept(as<int>(std::declval<CastNumber&>())));
static_assert(!noexcept(as<int>(CastNumber{})));

TEST(Cast, ForwardsValueCategoriesAndPreservesReferences) {
  CastNumber number;
  EXPECT_EQ(as<int>(number), 1);
  EXPECT_EQ(as<int>(std::as_const(number)), 2);
  EXPECT_EQ(as<int>(std::move(number)), 3);
  int value = 7;
  EXPECT_EQ(&as<const int&>(value), &value);
  as<int&>(value) = 12;
  EXPECT_EQ(value, 12);
}

}  // namespace autoqc
