#include "utils/simd.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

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

}  // namespace autoqc
