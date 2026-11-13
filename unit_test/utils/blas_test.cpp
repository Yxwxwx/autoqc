#include "utils/blas.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

#if defined(AUTOQC_USE_MKL)
#include <mkl_service.h>
#endif

namespace autoqc {

TEST(Blas, ThreadScopeReportsActualOverrideAndRestoresIt) {
  BlasThreadScope invalid(0);
  EXPECT_FALSE(invalid.IsApplied());
#if defined(AUTOQC_USE_MKL) && defined(AUTOQC_BLAS_THREADED)
  const auto previous = mkl_get_max_threads();
  {
    BlasThreadScope outer(2);
    EXPECT_TRUE(outer.IsApplied());
    EXPECT_EQ(mkl_get_max_threads(), 2);
    {
      BlasThreadScope inner(1);
      EXPECT_TRUE(inner.IsApplied());
      EXPECT_EQ(mkl_get_max_threads(), 1);
    }
    EXPECT_EQ(mkl_get_max_threads(), 2);
  }
  EXPECT_EQ(mkl_get_max_threads(), previous);
#else
  BlasThreadScope unsupported(2);
  EXPECT_FALSE(unsupported.IsApplied());
  BlasThreadScope serial(1);
  EXPECT_FALSE(serial.IsApplied());
  EXPECT_TRUE(GetBlasCapabilities().SupportsThreads(1));
#endif
}

template <class T>
T BlasTestValue(double real, double imag = 0) {
  if constexpr (std::is_arithmetic_v<T>) {
    return T(real);
  } else {
    return T(real, imag);
  }
}
template <class T>
void CheckBlasLayouts(std::size_t first = 1, std::size_t last = 9,
                      decltype(&BlasGemm<T>) gemm = &BlasGemm<T>) {
  constexpr std::array operations{
      BlasOperation::kNone, BlasOperation::kTranspose, BlasOperation::kAdjoint};
  constexpr double tolerance =
      std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>
          ? 3e-5
          : 2e-13;
  for (auto oa : operations) {
    for (auto ob : operations) {
      for (std::size_t m = first; m <= last; ++m) {
        for (std::size_t n = first; n <= last; ++n) {
          for (std::size_t k : {0u, 1u, 3u, 8u, 17u, 32u, 33u}) {
            for (bool accumulate : {false, true}) {
              SCOPED_TRACE(::testing::Message()
                           << int(oa) << ',' << int(ob) << ':' << m << ',' << n
                           << ',' << k << ':' << accumulate);
              const auto lda = (oa == BlasOperation::kNone ? k : m) + 2;
              const auto ldb = (ob == BlasOperation::kNone ? n : k) + 3;
              const auto ldc = n + 2;
              std::array<T, 1536> a{}, b{}, c{};
              for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] = BlasTestValue<T>(static_cast<double>(i % 17) / 19 - .4,
                                        static_cast<double>(i % 7) / 11 - .2);
                b[i] = BlasTestValue<T>(static_cast<double>(i % 13) / 17 - .3,
                                        static_cast<double>(i % 5) / 7 - .1);
                c[i] = BlasTestValue<T>(-91, 13);
              }
              const T alpha = BlasTestValue<T>(.7, -.3),
                      beta = accumulate ? BlasTestValue<T>(-.2, .4) : T{};
              for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  c[i * ldc + j] =
                      accumulate
                          ? BlasTestValue<T>(.1, -.6)
                          : BlasTestValue<T>(
                                std::numeric_limits<double>::quiet_NaN());
                }
              }
              const auto initial = c;
              ASSERT_TRUE(gemm(oa, ob, m, n, k, alpha, a.data(), lda, b.data(),
                               ldb, beta, c.data(), ldc));
              const auto read = [](const auto& data, std::size_t row,
                                   std::size_t col, std::size_t ld,
                                   BlasOperation op) {
                T value = data[op == BlasOperation::kNone ? row * ld + col
                                                          : col * ld + row];
                if constexpr (!std::is_arithmetic_v<T>) {
                  if (op == BlasOperation::kAdjoint) {
                    value = std::conj(value);
                  }
                }
                return value;
              };
              for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  T expected{};
                  for (std::size_t q = 0; q < k; ++q) {
                    expected += read(a, i, q, lda, oa) * read(b, q, j, ldb, ob);
                  }
                  expected = alpha * expected;
                  if (accumulate) {
                    expected += beta * initial[i * ldc + j];
                  }
                  EXPECT_LE(std::abs(c[i * ldc + j] - expected),
                            tolerance * (1 + std::abs(expected)));
                }
              }
              for (std::size_t q = 0; q < c.size(); ++q) {
                if (q / ldc >= m || q % ldc >= n) {
                  EXPECT_EQ(c[q], initial[q]);
                }
              }
            }
          }
        }
      }
    }
  }
}
#if defined(AUTOQC_RUNTIME_SIMD)
extern "C" const BlasGemmKernels* AutoqcBlasBaseline();
extern "C" const BlasGemmKernels* AutoqcBlasAvx2();
extern "C" const BlasGemmKernels* AutoqcBlasAvx512();

#endif

TEST(Blas, DoubleAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<double>();
  CheckBlasLayouts<double>(31, 33);
}
TEST(Blas, ComplexDoubleAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<std::complex<double>>();
  CheckBlasLayouts<std::complex<double>>(31, 33);
}

#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)

#endif

TEST(Blas, InvalidArgumentsNeverWriteOutput) {
  double a = 2, b = 3, c = 71;
  const auto n = BlasOperation::kNone;
  // Deliberately unnamed enum value tests argument rejection before writing.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_FALSE(BlasGemm(static_cast<BlasOperation>(99), n, 1, 1, 1, 1., &a, 1,
                        &b, 1, 0., &c, 1));
  EXPECT_FALSE(BlasGemm(n, n, 1, 1, 1, 1., &a, 0, &b, 1, 0., &c, 1));
  EXPECT_FALSE(BlasGemm(n, n, 1, 1, 1, 1., &a, 1, &b, 0, 0., &c, 1));
  EXPECT_FALSE(BlasGemm(n, n, 1, 1, 1, 1., &a, 1, &b, 1, 0., &c, 0));
  EXPECT_FALSE(BlasGemm(n, n, 1, 1,
                        std::size_t(std::numeric_limits<int>::max()) + 1, 1.,
                        &a, 1, &b, 1, 0., &c, 1));
  EXPECT_EQ(c, 71);
}

}  // namespace autoqc
