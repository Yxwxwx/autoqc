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

#include "utils/simd.hpp"

namespace autoqc {

TEST(Blas, MixedRealComplexPaddingAndPreflight) {
  const auto check = []<class R>() {
    using C = std::complex<R>;
    const std::array<R, 4> a{R{1}, R{2}, R{3}, R{4}};
    const std::array<C, 6> b{C{1, 2},  C{3, 4},  C{99},
                             C{2, -1}, C{4, -2}, C{99}};
    std::array<C, 6> c{};
    c.fill(C{99});
    ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 2,
                         C{1}, a.data(), 2, b.data(), 3, C{}, c.data(), 3));
    EXPECT_EQ(c[0], C(5, 0));
    EXPECT_EQ(c[1], C(11, 0));
    EXPECT_EQ(c[3], C(11, 2));
    EXPECT_EQ(c[4], C(25, 4));
    EXPECT_EQ(c[2], C(99));
    EXPECT_EQ(c[5], C(99));
    const auto saved = c;
    EXPECT_FALSE(BlasGemm(BlasOperation::kNone, BlasOperation::kAdjoint, 2, 2,
                          2, C{1}, a.data(), 2, b.data(), 3, C{}, c.data(), 3));
    EXPECT_FALSE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 2,
                          C{1}, a.data(), 2, b.data(), 3, C{0, 1}, c.data(),
                          3));
    EXPECT_FALSE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 2,
                          C{1}, a.data(), 2, b.data(),
                          std::size_t(std::numeric_limits<int>::max()), C{},
                          c.data(), 3));
    EXPECT_EQ(c, saved);
    ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 0,
                         C{1}, a.data(), 2, b.data(), 3, C{}, c.data(), 3));
    EXPECT_EQ(c[0], C{});
    EXPECT_EQ(c[4], C{});
    EXPECT_EQ(c[2], C{99});
  };
  check.template operator()<float>();
  check.template operator()<double>();
}

TEST(Blas, DotcDotuNegativeLogicalIncrementsAndLp64Validation) {
  using C = std::complex<double>;
  std::array<C, 5> x{{{1, 2}, {2, -1}, {3, .2}, {-1, 4}, {2, 3}}};
  std::array<C, 5> y{{{2, 1}, {-1, 3}, {2, -2}, {4, 1}, {1, -1}}};
  for (bool conjugate : {false, true}) {
    C value{}, oracle{};
    for (std::size_t i = 0; i < 5; ++i) {
      oracle += (conjugate ? std::conj(x[4 - i]) : x[4 - i]) * y[i];
    }
    ASSERT_TRUE(
        BlasDotc<C>(5, x.data() + 4, -1, y.data(), 1, value, conjugate));
    EXPECT_NEAR(std::abs(value - oracle), 0, 3e-14);
  }
  double result = 7;
  EXPECT_TRUE(BlasDotc<double>(0, nullptr, 0, nullptr, 0, result));
  EXPECT_EQ(result, 0);
  result = 7;
  EXPECT_FALSE(BlasDotc<double>(BlasCapabilities::kIntegerLimit + 1, nullptr, 1,
                                nullptr, 1, result));
  EXPECT_EQ(result, 7);
}

TEST(Blas, CapabilitySnapshotAndScalarFallbackAreExplicit) {
  static_assert(BlasCapabilities{}.concurrent_calls == BlasSupport::kUnknown);
  static_assert(!BlasCapabilities{}.SupportsThreads(1));
  constexpr auto configured = ConfiguredBlasCapabilities();
  static_assert(BlasCapabilitiesCompatible(configured));
  static_assert(BlasCapabilitiesFor<long double>().backend ==
                BlasBackend::kNative);
  static_assert(BlasCapabilitiesFor<long double>().SupportsThreads(1));
  static_assert(!BlasCapabilitiesFor<long double>().SupportsThreads(2));
  const auto observed = GetBlasCapabilities();
  EXPECT_EQ(observed.backend, configured.backend);
  EXPECT_FALSE(observed.Name().empty());
  EXPECT_TRUE(BlasCapabilitiesCompatible(observed));
  EXPECT_FALSE(observed.SupportsThreads(0));
  EXPECT_FALSE(observed.SupportsThreads(-1));
#if defined(AUTOQC_USE_OPENBLAS)
  EXPECT_EQ(observed.fixed_threads, openblas_get_num_threads());
  EXPECT_EQ(observed.threading, BlasThreadBackend::kSerial);
  EXPECT_FALSE(observed.local_thread_override);
  const std::string_view config(openblas_get_config());
  if (config.find("USE_LOCKING") != std::string_view::npos) {
    EXPECT_EQ(observed.concurrent_calls, BlasSupport::kSupported);
  }
#endif
  auto invalid = configured;
  invalid.local_thread_override = !configured.local_thread_override;
  EXPECT_FALSE(BlasCapabilitiesCompatible(invalid));
  invalid = configured;
  invalid.fixed_threads = -1;
  EXPECT_FALSE(BlasCapabilitiesCompatible(invalid));
}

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
TEST(Blas, AllAvailableRuntimeKernelsPreserveLayoutsAndBounds) {
  using Getter = const BlasGemmKernels* (*)();
  const std::array<Getter, 3> entries{AutoqcBlasBaseline, AutoqcBlasAvx2,
                                      AutoqcBlasAvx512};
  for (std::size_t isa = 0; isa <= static_cast<std::size_t>(SimdRuntimeIsa());
       ++isa) {
    SCOPED_TRACE(isa);
    const auto& kernels = *entries[isa]();
    CheckBlasLayouts<float>(31, 33, kernels.real_float);
    CheckBlasLayouts<double>(31, 33, kernels.real_double);
    CheckBlasLayouts<std::complex<float>>(31, 33, kernels.complex_float);
    CheckBlasLayouts<std::complex<double>>(31, 33, kernels.complex_double);
  }
}
#endif

TEST(Blas, DoubleAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<double>();
  CheckBlasLayouts<double>(31, 33);
}
TEST(Blas, ComplexDoubleAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<std::complex<double>>();
  CheckBlasLayouts<std::complex<double>>(31, 33);
}
TEST(Blas, FloatAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<float>();
  CheckBlasLayouts<float>(31, 33);
}
TEST(Blas, ComplexFloatAllLayoutsAndTileRemainders) {
  CheckBlasLayouts<std::complex<float>>();
  CheckBlasLayouts<std::complex<float>>(31, 33);
}

#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
template <class T>
static void CheckBlasVectorBoundaries() {
  constexpr auto width = SimdBatch<T>::size;
  constexpr T guard = -91;
  for (auto operation : {BlasOperation::kNone, BlasOperation::kTranspose,
                         BlasOperation::kAdjoint}) {
    for (std::size_t m : {1u, 2u, 3u, 4u, 5u, 7u}) {
      for (std::size_t n : {width - 1, width, width + 1, 2 * width - 1,
                            2 * width, 2 * width + 1}) {
        for (std::size_t k : {4u, 5u, 17u}) {
          for (const T beta : {T(0), T(.25)}) {
            SCOPED_TRACE(::testing::Message()
                         << static_cast<int>(operation) << ':' << m << ',' << n
                         << ',' << k << ':' << beta);
            const auto lda = (operation == BlasOperation::kNone ? k : m) + 3;
            const auto ldb = n + 2, ldc = n + 3;
            std::array<T, 1024> a{}, b{}, c{};
            ASSERT_LE(1 + k * ldb, b.size());
            ASSERT_LE(1 + m * ldc, c.size());
            c.fill(guard);
            for (std::size_t i = 0; i < a.size(); ++i) {
              a[i] = T(static_cast<int>(i % 17) - 8) / T(19);
              b[i] = T(static_cast<int>(i % 13) - 6) / T(17);
            }
            for (std::size_t i = 0; i < m; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                c[1 + i * ldc + j] =
                    beta == 0 ? std::numeric_limits<T>::quiet_NaN() : T(.1);
              }
            }
            ASSERT_TRUE(BlasGemm(operation, BlasOperation::kNone, m, n, k,
                                 T(.7), a.data() + 1, lda, b.data() + 1, ldb,
                                 beta, c.data() + 1, ldc));
            for (std::size_t i = 0; i < m; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                long double sum = 0;
                for (std::size_t q = 0; q < k; ++q) {
                  const T left =
                      a[1 + (operation == BlasOperation::kNone ? i * lda + q
                                                               : q * lda + i)];
                  sum += static_cast<long double>(left) * b[1 + q * ldb + j];
                }
                const auto expected = T(.7) * sum + beta * T(.1);
                EXPECT_LE(std::abs(c[1 + i * ldc + j] - expected),
                          32 * std::numeric_limits<T>::epsilon() *
                              (1 + std::abs(expected)));
              }
            }
            for (std::size_t q = 0; q < c.size(); ++q) {
              if (q == 0 || (q - 1) / ldc >= m || (q - 1) % ldc >= n) {
                EXPECT_EQ(c[q], guard);
              }
            }
          }
        }
      }
    }
  }
}

TEST(Blas, RealVectorBoundariesKeepOffsetsPaddingAndZeroBeta) {
  CheckBlasVectorBoundaries<float>();
  CheckBlasVectorBoundaries<double>();
}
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
TEST(Blas, ZeroAlphaAndEmptyReductionDoNotReadInputs) {
  using T = std::complex<double>;
  const auto n = BlasOperation::kNone;
  T c(std::numeric_limits<double>::quiet_NaN(), 3);
  EXPECT_TRUE(BlasGemm(n, n, 1, 1, 3, T{}, static_cast<const T*>(nullptr), 0,
                       static_cast<const T*>(nullptr), 0, T{}, &c, 1));
  EXPECT_EQ(c, T{});
  c = T(2, 3);
  EXPECT_TRUE(BlasGemm(n, n, 1, 1, 0, T(1), static_cast<const T*>(nullptr), 0,
                       static_cast<const T*>(nullptr), 0, T(.5, -1), &c, 1));
  EXPECT_EQ(c, T(4, -.5));
}
TEST(Blas, ReadOnlyInputsMayAlias) {
  using T = std::complex<double>;
  const std::array<T, 4> a{T(1, 2), T(3, -1), T(-2, 1), T(.5, 2)};
  std::array<T, 4> c{};
  ASSERT_TRUE(BlasGemm(BlasOperation::kAdjoint, BlasOperation::kNone, 2, 2, 2,
                       T(1), a.data(), 2, a.data(), 2, T{}, c.data(), 2));
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_EQ(c[i * 2 + j],
                std::conj(a[i]) * a[j] + std::conj(a[2 + i]) * a[2 + j]);
    }
  }
}

#if !defined(AUTOQC_USE_CBLAS) && !defined(AUTOQC_USE_MKL)
TEST(Blas, ComplexExceptionalProductsMatchStandardArithmetic) {
  using T = std::complex<double>;
  const double inf = std::numeric_limits<double>::infinity(),
               nan = std::numeric_limits<double>::quiet_NaN();
  const std::array values{T{},         T(1, -2),  T(inf, 1),      T(0, inf),
                          T(inf, inf), T(nan, 3), T(1e308, 1e308)};
  const auto same = [](double actual, double expected) {
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(actual));
    } else {
      EXPECT_EQ(actual, expected);
    }
  };
  for (auto a : values) {
    for (auto b : values) {
      T c, sum{};
      sum += a * b;
      const T expected = T(1) * sum;
      ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kTranspose, 1,
                           1, 1, T(1), &a, 1, &b, 1, T{}, &c, 1));
      same(c.real(), expected.real());
      same(c.imag(), expected.imag());
    }
  }
}
TEST(Blas, ExceptionalComplexLanesAndConjugation) {
  using T = std::complex<double>;
  const double inf = std::numeric_limits<double>::infinity();
  const std::array values{T(1, 2), T(1e308, 1e308), T(inf, 0), T(0, inf), T{}};
  for (auto oa : {BlasOperation::kNone, BlasOperation::kTranspose,
                  BlasOperation::kAdjoint}) {
    for (auto ob : {BlasOperation::kNone, BlasOperation::kTranspose,
                    BlasOperation::kAdjoint}) {
      std::array<T, 25> a{}, b{}, c{};
      for (std::size_t i = 0; i < 25; ++i) {
        a[i] = values[i % 5];
        b[i] = values[(i / 5 + i) % 5];
      }
      ASSERT_TRUE(BlasGemm(oa, ob, 5, 5, 5, T(.5, -.25), a.data(), 5, b.data(),
                           5, T{}, c.data(), 5));
      for (std::size_t i = 0; i < 5; ++i) {
        for (std::size_t j = 0; j < 5; ++j) {
          T sum{};
          for (std::size_t k = 0; k < 5; ++k) {
            T av = a[oa == BlasOperation::kNone ? i * 5 + k : k * 5 + i];
            T bv = b[ob == BlasOperation::kNone ? k * 5 + j : j * 5 + k];
            if (oa == BlasOperation::kAdjoint) {
              av = std::conj(av);
            }
            if (ob == BlasOperation::kAdjoint) {
              bv = std::conj(bv);
            }
            sum += av * bv;
          }
          const T expected = T(.5, -.25) * sum;
          for (auto parts :
               {std::array{c[i * 5 + j].real(), expected.real()},
                std::array{c[i * 5 + j].imag(), expected.imag()}}) {
            if (std::isnan(parts[1])) {
              EXPECT_TRUE(std::isnan(parts[0]));
            } else {
              EXPECT_EQ(parts[0], parts[1]);
            }
          }
        }
      }
    }
  }
}

#endif
}  // namespace autoqc
