#include "mdgint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "boys.hpp"
#include "kernels.hpp"
#include "runtime.hpp"

namespace mdgint {

template <class T>
static T Sample(std::size_t index) {
  const auto value = static_cast<double>(static_cast<int>(index % 19) - 9) / 13;
  if constexpr (std::is_arithmetic_v<T>) {
    return T(value);
  } else {
    return T(value, .2 * std::cos(static_cast<double>(index)));
  }
}

template <class T>
static std::complex<long double> Wide(T value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return {static_cast<long double>(value), 0};
  } else {
    return {value.real(), value.imag()};
  }
}

template <class T>
static void CheckGemm() {
  using Op = BlasOperation;
  for (const auto op_a : {Op::kNone, Op::kTranspose, Op::kAdjoint}) {
    for (const auto op_b : {Op::kNone, Op::kTranspose, Op::kAdjoint}) {
      for (const auto shape : {std::array<std::size_t, 3>{1, 1, 1},
                               {4, 4, 3},
                               {3, 9, 7},
                               {7, 17, 11}}) {
        const auto [m, n, k] = shape;
        const auto a_rows = op_a == Op::kNone ? m : k;
        const auto a_cols = op_a == Op::kNone ? k : m;
        const auto b_rows = op_b == Op::kNone ? k : n;
        const auto b_cols = op_b == Op::kNone ? n : k;
        const auto lda = a_cols + 2, ldb = b_cols + 3, ldc = n + 1;
        std::vector<T> a(a_rows * lda), b(b_rows * ldb), output(m * ldc);
        for (std::size_t i = 0; i < a.size(); ++i)
          a[i] = Sample<T>(i);
        for (std::size_t i = 0; i < b.size(); ++i)
          b[i] = Sample<T>(i + 5);
        for (std::size_t i = 0; i < output.size(); ++i)
          output[i] = Sample<T>(i + 3);
        const auto previous = output;
        const auto alpha = Sample<T>(7), beta = Sample<T>(2);
        ASSERT_TRUE(BlasGemm(op_a, op_b, m, n, k, alpha, a.data(), lda,
                             b.data(), ldb, beta, output.data(), ldc));
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            std::complex<long double> sum{};
            for (std::size_t q = 0; q < k; ++q) {
              auto left =
                  Wide(a[op_a == Op::kNone ? i * lda + q : q * lda + i]);
              auto right =
                  Wide(b[op_b == Op::kNone ? q * ldb + j : j * ldb + q]);
              if (op_a == Op::kAdjoint)
                left = std::conj(left);
              if (op_b == Op::kAdjoint)
                right = std::conj(right);
              sum += left * right;
            }
            const auto expected =
                Wide(alpha) * sum + Wide(beta) * Wide(previous[i * ldc + j]);
            using Real = decltype(std::real(T{}));
            constexpr long double tolerance =
                std::is_same_v<Real, float>
                    ? 2e-6L
                    : (std::is_same_v<Real, long double> ? 2e-15L : 2e-12L);
            EXPECT_LT(std::abs(Wide(output[i * ldc + j]) - expected),
                      tolerance);
          }
          EXPECT_EQ(output[i * ldc + n], previous[i * ldc + n]);
        }
      }
    }
  }
}

TEST(Matrix, AllBackendsTransposesAndComplexArithmetic) {
  CheckGemm<float>();
  CheckGemm<double>();
  CheckGemm<long double>();
  CheckGemm<std::complex<float>>();
  CheckGemm<std::complex<double>>();
  CheckGemm<std::complex<long double>>();
}

TEST(Matrix, ZeroTermsAndRejectedDimensionsPreserveOutput) {
  using Op = BlasOperation;
  std::array<double, 9> c;
  c.fill(std::numeric_limits<double>::quiet_NaN());
  EXPECT_TRUE(BlasGemm<double>(Op::kNone, Op::kNone, 3, 3, 0, 1, nullptr, 0,
                               nullptr, 0, 0, c.data(), 3));
  EXPECT_EQ(c, (std::array<double, 9>{}));
  c.fill(7);
  EXPECT_FALSE(BlasGemm<double>(Op::kNone, Op::kNone, 3, 3, 2, 1, c.data(), 2,
                                c.data(), 3, 0, c.data(), 2));
  EXPECT_FALSE(BlasGemm<double>(Op::kNone, Op::kNone,
                                std::numeric_limits<std::size_t>::max(), 3, 2,
                                1, nullptr, 2, nullptr, 3, 0, c.data(), 3));
  EXPECT_EQ(c[0], 7);
  EXPECT_TRUE(BlasGemm<double>(Op::kNone, Op::kNone, 0, 3, 2, 1, nullptr, 0,
                               nullptr, 0, 0, nullptr, 0));
  EXPECT_TRUE(BlasGemm<double>(Op::kTranspose, Op::kAdjoint, 3, 3, 9, 0,
                               nullptr, 0, nullptr, 0, 2, c.data(), 3));
  EXPECT_EQ(c[8], 14);
}

TEST(Matrix, RealTimesComplexAndNativeBypass) {
  using C = std::complex<double>;
  const std::array<double, 6> a{1, 2, 3, -1, .5, 2};
  const std::array<C, 6> b{C{1, 2}, C{3, 4},  C{5, 6},
                           C{7, 8}, C{9, 10}, C{11, 12}};
  std::array<C, 4> result{};
  ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 3,
                       C{1}, a.data(), 3, b.data(), 2, C{}, result.data(), 2));
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      C expected{};
      for (std::size_t q = 0; q < 3; ++q)
        expected += a[i * 3 + q] * b[q * 2 + j];
      EXPECT_EQ(result[i * 2 + j], expected);
    }
  }
  const auto previous = result;
  EXPECT_FALSE(BlasGemm(BlasOperation::kNone, BlasOperation::kTranspose, 2, 2,
                        3, C{1}, a.data(), 3, b.data(), 2, C{}, result.data(),
                        2));
  EXPECT_EQ(result, previous);
  std::array<double, 4> native{};
  BlasNativeGemm<double, BlasOperation::kNone, BlasOperation::kTranspose>(
      2, 2, 3, 1, a.data(), 3, a.data(), 3, 0, native.data(), 2);
  EXPECT_DOUBLE_EQ(native[0], 14);
  EXPECT_DOUBLE_EQ(native[1], 6);
}

TEST(Boys, IndependentIntegralQuadrature) {
  for (const double x : {0., .125, 1., 25., 60., 128.}) {
    std::array<double, 29> actual{};
    Boys<double>(actual, x, 1e-14);
    for (const int n : {0, 1, 8, 25, 28}) {
      constexpr int steps = 8192;
      long double integral = 0;
      for (int i = 0; i <= steps; ++i) {
        const long double t = static_cast<long double>(i) / steps;
        const auto weight = i == 0 || i == steps ? 1 : (i % 2 ? 4 : 2);
        integral += weight * std::pow(t, 2 * n) * std::exp(-x * t * t);
      }
      integral /= 3 * steps;
      EXPECT_NEAR(actual[n], static_cast<double>(integral), 2e-12);
    }
  }
}

TEST(Integrals, IndependentPrimitiveValuesAndFiniteNucleus) {
  const Shell s{{0, 0, 0}, 0, {.5}, {1}, 1};
  const auto pi = std::numbers::pi;
  EXPECT_NEAR(ComputeCart(Operator::Overlap, s, s)[0], std::pow(pi, 1.5),
              2e-13);
  EXPECT_NEAR(ComputeCart(Operator::Kinetic, s, s)[0], .75 * std::pow(pi, 1.5),
              2e-13);
  const std::vector<Nucleus> point{{{0, 0, 0}, 1, 0}};
  const std::vector<Nucleus> gaussian{{{0, 0, 0}, 1, 1}};
  EXPECT_NEAR(ComputeCart(Operator::Nuclear, s, s, point)[0], -2 * pi, 2e-13);
  EXPECT_NEAR(ComputeCart(Operator::Nuclear, s, s, gaussian)[0],
              -std::sqrt(2.) * pi, 2e-13);
  const double eri = std::sqrt(2.) * std::pow(pi, 2.5);
  EXPECT_NEAR(ComputeCart(Operator::Coulomb, s, s, s, s)[0], eri, 2e-12);
  EXPECT_NEAR(ComputeSph(Operator::Coulomb, s, s, s, s)[0],
              eri / (16 * pi * pi), 2e-13);
  const auto spinor = ComputeSpinor(Operator::Overlap, s, s);
  ASSERT_EQ(spinor.size(), 4);
  EXPECT_NEAR(spinor[0].real(), std::pow(pi, 1.5) / (4 * pi), 2e-13);
  EXPECT_EQ(spinor[1], std::complex<double>{});
  EXPECT_EQ(spinor[2], std::complex<double>{});
  EXPECT_EQ(spinor[0], spinor[3]);
}

TEST(Integrals, RepresentationsPrecisionOperatorsAndBatch) {
  const std::array shells{Shell{{0, .1, 0}, 1, {.4, 1.1}, {.8, -.2}, 1},
                          Shell{{.3, 0, .2}, 0, {.7}, {1.2}, 1},
                          Shell{{0, -.2, .1}, 1, {.6, 1.3}, {1, .3}, 1},
                          Shell{{.1, .1, -.3}, 0, {.9}, {.7}, 1}};
  const std::vector<Nucleus> nuclei{{{0, 0, .1}, 2, 2}, {{.3, .1, 0}, 1, 0}};
  const Accuracy extended{Arithmetic::Extended, 1e-18};
  for (const auto op : {Operator::Overlap, Operator::Kinetic, Operator::Nuclear,
                        Operator::OverlapSS, Operator::NuclearSS}) {
    const auto actual = ComputeSpinor(op, shells[0], shells[1], nuclei);
    const auto reference =
        ComputeSpinor(op, shells[0], shells[1], nuclei, extended);
    ASSERT_EQ(actual.size(), reference.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
      EXPECT_LT(std::abs(actual[i] - reference[i]), 2e-11);
  }
  for (const auto op :
       {Operator::Coulomb, Operator::CoulombSSLL, Operator::CoulombSSSS,
        Operator::GauntLSLS, Operator::GauntLSSL, Operator::BreitLSLS,
        Operator::BreitLSSL}) {
    const auto actual =
        ComputeSpinor(op, shells[0], shells[1], shells[2], shells[3]);
    const auto reference =
        ComputeSpinor(op, shells[0], shells[1], shells[2], shells[3], extended);
    ASSERT_EQ(actual.size(), reference.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
      EXPECT_LT(std::abs(actual[i] - reference[i]), 2e-10);
  }
  const std::array<ShellRange, 4> ranges{
      ShellRange{std::span(shells).subspan(0, 1), {}},
      ShellRange{std::span(shells).subspan(1, 1), {}},
      ShellRange{std::span(shells).subspan(2, 1), {}},
      ShellRange{std::span(shells).subspan(3, 1), {}}};
  const auto actual = ComputeSphBatch(Operator::Coulomb, ranges);
  const auto reference = ComputeSph(Operator::Coulomb, shells[0], shells[1],
                                    shells[2], shells[3], extended);
  ASSERT_EQ(actual.size(), reference.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    EXPECT_NEAR(actual[i], reference[i], 2e-12);
  EXPECT_THROW(ComputeCart(Operator::Nuclear, shells[0], shells[1],
                           {{{0, 0, 0}, 1, -1}}),
               std::invalid_argument);
  EXPECT_THROW(Components(7, Representation::Cartesian), std::invalid_argument);
  const ShellBatchView empty{};
  EXPECT_TRUE(ComputeSphBatch(Operator::Coulomb, empty).empty());
}

#if defined(MDGINT_TEST_RUNTIME)
extern "C" const IntegralKernelTable* MdgintBaseline();
extern "C" const IntegralKernelTable* MdgintAvx2();
extern "C" const IntegralKernelTable* MdgintAvx512();
TEST(Integrals, EverySupportedRuntimeIsa) {
  __builtin_cpu_init();
  const std::array getters{MdgintBaseline, MdgintAvx2, MdgintAvx512};
  const bool avx2 =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  const bool avx512 = avx2 && __builtin_cpu_supports("avx512f") &&
                      __builtin_cpu_supports("avx512cd") &&
                      __builtin_cpu_supports("avx512dq") &&
                      __builtin_cpu_supports("avx512vl");
  const std::size_t count = avx512 ? 3 : avx2 ? 2 : 1;
  EXPECT_EQ(SimdWidth(), count == 3 ? 8 : count == 2 ? 4 : 0);
  const Shell s{{.1, 0, 0}, 0, {.5}, {1}, 1};
  const auto expected = ComputeCart(Operator::Coulomb, s, s, s, s);
  for (std::size_t i = 0; i < count; ++i) {
    const auto actual =
        getters[i]()->cartesian.two(Operator::Coulomb, s, s, s, s, {});
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_NEAR(actual[0], expected[0], 2e-12);
  }
}
#endif

}  // namespace mdgint
