#include "utils/simd.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

namespace autoqc {

#if defined(AUTOQC_RUNTIME_SIMD)
TEST(Simd, RuntimeIsaRequiresCompleteCpuFeatures) {
  __builtin_cpu_init();
  const bool avx2 =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  const bool avx512 = avx2 && __builtin_cpu_supports("avx512f") &&
                      __builtin_cpu_supports("avx512cd") &&
                      __builtin_cpu_supports("avx512dq") &&
                      __builtin_cpu_supports("avx512vl");
  EXPECT_EQ(SimdRuntimeIsa(), avx512 ? SimdIsa::kAvx512
                              : avx2 ? SimdIsa::kAvx2
                                     : SimdIsa::kBaseline);
}
#endif

template <class T>
static void CheckPartial() {
  using Batch = SimdBatch<T>;
  constexpr auto width = Batch::size;
  std::array<T, width + 2> input{}, output{};
  const T guard(97), padding(1);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = T(i + 2);
  }
  for (std::size_t count = 0; count <= width; ++count) {
    output.fill(guard);
    const auto value = SimdLoadPartial<Batch>(input.data() + 1, count, padding);
    std::array<T, width> lanes;
    value.store_unaligned(lanes.data());
    for (std::size_t i = 0; i < width; ++i) {
      EXPECT_EQ(lanes[i], i < count ? input[i + 1] : padding);
    }
    SimdStorePartial(value, output.data() + 1, count);
    EXPECT_EQ(output[0], guard);
    for (std::size_t i = 1; i < output.size(); ++i) {
      EXPECT_EQ(output[i], i <= count ? input[i] : guard);
    }
  }
  SimdStorePartial(SimdLoadPartial<Batch>(nullptr, 0), nullptr, 0);
}

TEST(Simd, PartialLoadsAndStoresKeepGuardsAndPadding) {
  CheckPartial<float>();
  CheckPartial<double>();
  CheckPartial<std::complex<float>>();
  CheckPartial<std::complex<double>>();
}

TEST(Simd, GeneratePreservesLaneOrder) {
  using Batch = SimdBatch<double>;
  const auto value =
      SimdGenerate<Batch>([](auto lane) { return double(lane) * 3. - 2.; });
  for (std::size_t i = 0; i < Batch::size; ++i) {
    EXPECT_EQ(value.get(i), double(i) * 3. - 2.);
  }
}

template <class T>
static void CheckFma() {
  using Batch = SimdBatch<T>;
  const auto small = std::ldexp(T(1), std::is_same_v<T, float> ? -13 : -27);
  const T x = 1 + small, y = 1 - small;
  const volatile T product = x * y;
  ASSERT_EQ(product - T(1), T(0));
  std::array<T, Batch::size> result;
  SimdFma(Batch(x), Batch(y), Batch(-1)).store_unaligned(result.data());
  const T reference = std::fma(x, y, T(-1));
  ASSERT_NE(reference, T(0));
  EXPECT_EQ(SimdFma(x, y, T(-1)), reference);
  for (const T value : result) {
    EXPECT_EQ(value, reference);
  }
  const T inf = std::numeric_limits<T>::infinity();
  EXPECT_TRUE(std::isnan(SimdFma(inf, T(0), T(1))));
  SimdFma(Batch(inf), Batch(0), Batch(1)).store_unaligned(result.data());
  for (const T value : result) {
    EXPECT_TRUE(std::isnan(value));
  }
  SimdFma(Batch(-T(0)), Batch(1), Batch(-T(0))).store_unaligned(result.data());
  EXPECT_TRUE(std::signbit(SimdFma(-T(0), T(1), -T(0))));
  for (const T value : result) {
    EXPECT_EQ(value, 0);
    EXPECT_TRUE(std::signbit(value));
  }
}

TEST(Simd, FmaRetainsSingleRoundingAndSpecialValues) {
  CheckFma<float>();
  CheckFma<double>();
}

}  // namespace autoqc
