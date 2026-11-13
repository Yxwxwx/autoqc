#include "mdgint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "boys.hpp"
#include "kernels.hpp"
#include "runtime.hpp"

namespace mdgint {

TEST(Integrals, SpinFreeOutletsMatchIndependentSShellMoments) {
  const Shell a{{0, 0, 0}, 0, {.7}, {1}}, b{{0, 0, 0}, 0, {1.1}, {1}},
      c{{0, 0, 0}, 0, {.9}, {1}}, d{{0, 0, 0}, 0, {1.3}, {1}};
  const double p = 1.8, q = 2.2, total = p + q;
  const double pi = std::numbers::pi;
  const double eri = 2 * std::pow(pi, 2.5) / (p * q * std::sqrt(total));
  const double left = 1 / p + .5 / total, right = 1 / q + .5 / total;
  const double ssll = 4 * .7 * 1.1 * eri * left / (16 * pi * pi);
  const double ssss = 16 * .7 * 1.1 * .9 * 1.3 * eri *
                      (left * right + .5 / (total * total)) / (16 * pi * pi);
  const std::vector<Nucleus> nuclei{{{0, 0, 0}, 2, 0}};
  for (const auto arithmetic : {Arithmetic::FP64, Arithmetic::Extended}) {
    const Accuracy accuracy{arithmetic};
    const auto cart =
        ComputeCart(Operator::ScalarNuclearSS, a, b, nuclei, accuracy);
    ASSERT_EQ(cart.size(), 1U);
    EXPECT_NEAR(cart[0], -8 * pi * .7 * 1.1 * 2 / (p * p), 1e-12);
    const auto sph =
        ComputeSph(Operator::ScalarNuclearSS, a, b, nuclei, accuracy);
    ASSERT_EQ(sph.size(), 1U);
    EXPECT_NEAR(sph[0], cart[0] / (4 * pi), 1e-12);
    for (const auto op :
         {Operator::ScalarCoulombSSLL, Operator::ScalarCoulombSSSS}) {
      const auto values = ComputeSpinor(op, a, b, c, d, accuracy);
      ASSERT_EQ(values.size(), 16U);
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
          for (std::size_t k = 0; k < 2; ++k)
            for (std::size_t l = 0; l < 2; ++l) {
              const double expected =
                  i == j && k == l
                      ? (op == Operator::ScalarCoulombSSLL ? ssll : ssss)
                      : 0;
              EXPECT_LE(
                  std::abs(values[((i * 2 + j) * 2 + k) * 2 + l] - expected),
                  1e-12);
            }
      EXPECT_THROW(ComputeSph(op, a, b, c, d, accuracy), std::invalid_argument);
    }
  }
}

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

TEST(Matrix, PreparedJitKernelLifetimesAndFallbacks) {
  using Op = BlasOperation;
  constexpr std::size_t m = 3, n = 5, k = 7, ldc = 8;
#if defined(MDGINT_TEST_MKL_JIT)
  ASSERT_TRUE(BlasGemmKernel::Enabled());
  {
    BlasGemmKernel probe(Op::kNone, Op::kNone, 8, 8, 8, 1., 8, 8, 0., 8);
    if (!probe.Ready()) {
      GTEST_SKIP() << "MKL did not generate a JIT kernel on this host";
    }
  }
#else
  EXPECT_FALSE(BlasGemmKernel::Enabled());
#endif
  const auto active = BlasGemmKernel::ActiveKernels();
  for (const auto op_a : {Op::kNone, Op::kTranspose, Op::kAdjoint}) {
    for (const auto op_b : {Op::kNone, Op::kTranspose, Op::kAdjoint}) {
      for (const auto beta : {0., -.5}) {
        const auto lda = (op_a == Op::kNone ? k : m) + 2;
        const auto ldb = (op_b == Op::kNone ? n : k) + 3;
        std::vector<double> a((op_a == Op::kNone ? m : k) * lda),
            b((op_b == Op::kNone ? k : n) * ldb), c(m * ldc, -123.);
        for (std::size_t i = 0; i < a.size(); ++i) {
          a[i] = Sample<double>(i);
        }
        for (std::size_t i = 0; i < b.size(); ++i) {
          b[i] = Sample<double>(i + 4);
        }
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            c[i * ldc + j] =
                beta ? .25 : std::numeric_limits<double>::quiet_NaN();
          }
        }
        BlasGemmKernel kernel(op_a, op_b, m, n, k, .75, lda, ldb, beta, ldc);
#if defined(MDGINT_TEST_MKL_JIT)
        EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active + kernel.Ready());
#else
        EXPECT_FALSE(kernel.Ready());
#endif
        const auto previous = c;
        EXPECT_FALSE(kernel.ComputeInto(nullptr, b.data(), c.data()));
        for (std::size_t i = 0; i < c.size(); ++i) {
          EXPECT_TRUE(c[i] == previous[i] ||
                      (std::isnan(c[i]) && std::isnan(previous[i])));
        }
        if (!kernel.ComputeInto(a.data(), b.data(), c.data())) {
          ASSERT_TRUE(BlasGemm(op_a, op_b, m, n, k, .75, a.data(), lda,
                               b.data(), ldb, beta, c.data(), ldc));
        }
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            long double sum = 0;
            for (std::size_t q = 0; q < k; ++q) {
              sum += static_cast<long double>(
                         a[op_a == Op::kNone ? i * lda + q : q * lda + i]) *
                     b[op_b == Op::kNone ? q * ldb + j : j * ldb + q];
            }
            EXPECT_NEAR(c[i * ldc + j], .75L * sum + beta * .25L, 2e-12);
          }
          for (std::size_t j = n; j < ldc; ++j) {
            EXPECT_EQ(c[i * ldc + j], -123.);
          }
        }
      }
      EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active);
    }
  }
  const auto maximum = std::numeric_limits<std::size_t>::max();
  for (const auto shape : {std::array<std::size_t, 6>{0, 1, 1, 1, 1, 1},
                           {1, 1, 0, 1, 1, 1},
                           {2, 3, 4, 3, 3, 3},
                           {2, 3, 4, 4, 2, 3},
                           {2, 3, 4, 4, 3, 2},
                           {2, 3, 4, maximum, 3, 3},
                           {maximum, 1, 1, 1, 1, 1}}) {
    BlasGemmKernel invalid(Op::kNone, Op::kNone, shape[0], shape[1], shape[2],
                           1., shape[3], shape[4], 0., shape[5]);
    EXPECT_FALSE(invalid.Ready());
    double output = -17;
    EXPECT_FALSE(invalid.ComputeInto(&output, &output, &output));
    EXPECT_EQ(output, -17);
  }
  BlasGemmKernel invalid(static_cast<Op>(255), Op::kNone, 1, 1, 1, 1., 1, 1, 0.,
                         1);
  EXPECT_FALSE(invalid.Ready());
  EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active);
#if defined(MDGINT_TEST_MKL_JIT)
  {
    std::array<std::optional<BlasGemmKernel>, BlasGemmKernel::kKernelLimit + 1>
        kernels;
    std::size_t prepared = 0;
    for (auto& kernel : kernels) {
      kernel.emplace(Op::kNone, Op::kNone, 8, 8, 8, 1., 8, 8, 0., 8);
      prepared += kernel->Ready();
    }
    EXPECT_LE(prepared, BlasGemmKernel::kKernelLimit - active);
    EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active + prepared);
    EXPECT_FALSE(kernels.back()->Ready());
  }
  EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active);
#endif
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

TEST(Integrals, CachedRelativisticPairsPreservePrimitiveContractions) {
  const std::array<Shell, 4> shells{
      Shell{{.1, -.2, 0}, 4, {.6, 1.3}, {.7, -.2}, 1},
      Shell{{-.3, .1, .2}, 3, {.8, 1.6}, {-.4, .5}, 1},
      Shell{{.2, .3, -.1}, 4, {.7, 1.4}, {.6, -.3}, 1},
      Shell{{-.1, 0, .4}, 3, {.9, 1.7}, {.5, .2}, 1}};
  for (const auto op : {Operator::CoulombSSSS, Operator::BreitLSSL}) {
    const auto actual =
        ComputeSpinor(op, shells[0], shells[1], shells[2], shells[3]);
    std::vector<std::complex<long double>> sum(actual.size());
    for (int quartet = 0; quartet < 16; ++quartet) {
      auto primitive = shells;
      for (int axis = 0; axis < 4; ++axis) {
        const int index = (quartet >> axis) & 1;
        primitive[axis].exponents = {shells[axis].exponents[index]};
        primitive[axis].coefficients = {shells[axis].coefficients[index]};
      }
      const auto values = ComputeSpinor(op, primitive[0], primitive[1],
                                        primitive[2], primitive[3]);
      ASSERT_EQ(values.size(), actual.size());
      for (std::size_t i = 0; i < values.size(); ++i) {
        sum[i] += std::complex<long double>(values[i]);
      }
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
      EXPECT_LE(std::abs(std::complex<long double>(actual[i]) - sum[i]),
                1e-11L + 1e-10L * std::abs(sum[i]));
    }
  }
  const auto forward = ComputeSpinor(Operator::CoulombSSSS, shells[0],
                                     shells[1], shells[0], shells[1]);
  auto a = shells[0], b = shells[1];
  std::reverse(a.exponents.begin(), a.exponents.end());
  std::reverse(a.coefficients.begin(), a.coefficients.end());
  std::reverse(b.exponents.begin(), b.exponents.end());
  std::reverse(b.coefficients.begin(), b.coefficients.end());
  const auto reversed = ComputeSpinor(Operator::CoulombSSSS, a, b, a, b);
  ASSERT_EQ(forward.size(), reversed.size());
  for (std::size_t i = 0; i < forward.size(); ++i) {
    EXPECT_LE(std::abs(forward[i] - reversed[i]),
              1e-11 + 1e-10 * std::abs(forward[i]));
  }
}

TEST(Integrals, SphericalWorkspacePreservesGeneralContractionSplitting) {
  constexpr std::size_t kOrbitals = 18;
  constexpr auto kExpanded = 2 * kOrbitals;
  const std::array primitive{
      Shell{{.1, -.2, 0}, 4, {.6}, {1.}}, Shell{{-.3, .1, .2}, 4, {.7}, {1.}},
      Shell{{.2, .3, -.1}, 4, {.8}, {1.}}, Shell{{-.1, 0, .4}, 4, {.9}, {1.}}};
  auto expanded = primitive;
  for (auto& shell : expanded) {
    shell.exponents.push_back(shell.exponents[0]);
    shell.coefficients = {.5, .5, 1.25, -.25};
    shell.contractions = 2;
  }
  for (const auto op : {Operator::CoulombSSSS, Operator::GauntLSLS}) {
    SCOPED_TRACE(static_cast<int>(op));
    const auto reference = ComputeSpinor(op, primitive[0], primitive[1],
                                         primitive[2], primitive[3]);
    const auto actual =
        ComputeSpinor(op, expanded[0], expanded[1], expanded[2], expanded[3]);
    ASSERT_EQ(reference.size(), kOrbitals * kOrbitals * kOrbitals * kOrbitals);
    ASSERT_EQ(actual.size(), kExpanded * kExpanded * kExpanded * kExpanded);
    ASSERT_TRUE(std::all_of(
        actual.begin(), actual.end(), [](std::complex<double> value) {
          return std::isfinite(value.real()) && std::isfinite(value.imag());
        }));
    // Each contraction sums to the original Gaussian, including the signed one.
    double maximum_ratio = 0;
    for (std::size_t i = 0; i < kExpanded; ++i) {
      for (std::size_t j = 0; j < kExpanded; ++j) {
        for (std::size_t k = 0; k < kExpanded; ++k) {
          const auto base =
              ((i % kOrbitals * kOrbitals + j % kOrbitals) * kOrbitals +
               k % kOrbitals) *
              kOrbitals;
          for (std::size_t l = 0; l < kExpanded; ++l) {
            const auto expected = reference[base + l % kOrbitals];
            const auto index =
                ((i * kExpanded + j) * kExpanded + k) * kExpanded + l;
            maximum_ratio = std::max(maximum_ratio,
                                     std::abs(actual[index] - expected) /
                                         (1e-11 + 1e-10 * std::abs(expected)));
          }
        }
      }
    }
    EXPECT_LE(maximum_ratio, 1.);
  }
}

TEST(Integrals, GeneralRelativisticContractionsMatchIndependentMoments) {
  using C = std::complex<double>;
  const Shell a{{.1, -.2, 0}, 3, {15.4333}, {931.1993365008237}};
  const Shell b{{-.3, .1, .2}, 3, {6.1172}, {116.07906235589964}};
  const Shell c{{.2, .3, -.1},
                3,
                {15.4333, 6.1172, 2.4246, .961, .3809, .151},
                {123.85893525892872, 86.58561393510075, -9.784577991935436,
                 -.5641350837011556, .1355846337835889, .007305141037882769,
                 -901.6710986788859, 159.457383112215, -20.855789154886477,
                 2.6728952630969354, -.3104688793862315, .0237604693624168,
                 865.5276670087007, -100.37728203772042, 3.485825128518327,
                 .8927921247522965, -.24219862294597258, .026792731745702805},
                3};
  auto d = c;
  d.center = {-.1, 0, .4};
  // Cu/ANO-RCC raw anchors from independent Laplace quadrature/joint Gaussian
  // moments, with analytic solid harmonics; 32/48-point results agree <7e-17.
  // libcint differs by up to 3.54e-11 here; MD Extended is not the oracle.
  const auto index = [](int i, int j, int k, int l) {
    return ((static_cast<std::size_t>(i) * 14 + j) * 42 + k) * 42 + l;
  };
  const auto ssss = ComputeSpinor(Operator::CoulombSSSS, a, b, c, d);
  const auto check = [](C actual, C expected) {
    EXPECT_LE(std::abs(actual - expected), 1e-11 + 1e-10 * std::abs(expected));
  };
  check(ssss[index(0, 0, 27, 20)], {.04617302548906603, .09703895919085310});
  check(ssss[index(5, 5, 20, 27)], {-.04617302548906603, .09703895919085308});
  check(ssss[index(8, 6, 41, 37)], {.13574011645264550, .19803045787266069});
  check(ssss[index(9, 8, 24, 8)], {.09522355184989596, .18832526002568620});
  check(ssss[index(10, 11, 23, 11)], {-.09522355184989597, .18832526002568619});
  check(ssss[index(11, 13, 34, 38)], {.13574011645264550, -.19803045787266069});
  const auto breit = ComputeSpinor(Operator::BreitLSSL, a, b, c, d);
  check(breit[index(9, 9, 23, 22)], {-.02442384969499036, .03918654341852884});
  check(breit[index(10, 10, 24, 25)], {.02442384969499036, .03918654341852884});
}

TEST(Integrals, SingleCoulombOutputReservationMatchesDispatch) {
  std::array<ShellShape, 4> shapes{
      {{3, 1, 1}, {4, 1, 1}, {5, 1, 1}, {4, 1, 1}}};
#if defined(MDGINT_TEST_RUNTIME) && !defined(MDGINT_NATIVE_BLAS)
  EXPECT_EQ(CoulombOutputBufferCount(shapes), SimdWidth() == 8 ? 2U : 1U);
#else
  EXPECT_EQ(CoulombOutputBufferCount(shapes), 1U);
#endif
  EXPECT_EQ(CoulombOutputBufferCount(shapes, {Arithmetic::Extended, 1e-18}),
            1U);
  shapes[0].primitives = 2;
  EXPECT_EQ(CoulombOutputBufferCount(shapes), 1U);
  shapes[0].primitives = 1;
  std::swap(shapes[0], shapes[2]);
  std::swap(shapes[1], shapes[3]);
  EXPECT_EQ(CoulombOutputBufferCount(shapes), 1U);
}

TEST(Integrals, BoundedPairPanelsPreserveSplitGaussians) {
  const std::array primitive{
      Shell{{.1, -.2, 0}, 1, {.6}, {1.}}, Shell{{-.3, .1, .2}, 1, {.7}, {1.}},
      Shell{{.2, .3, -.1}, 1, {.8}, {1.}}, Shell{{-.1, 0, .4}, 1, {.9}, {1.}}};
  auto expanded = primitive;
  for (std::size_t axis = 0; axis < expanded.size(); ++axis) {
    const std::size_t count = axis < 2 ? 2 : 64;
    expanded[axis].exponents.assign(count, primitive[axis].exponents[0]);
    expanded[axis].coefficients.assign(count, 1. / count);
  }
  const auto reference =
      ComputeSpinor(Operator::CoulombSSSS, primitive[0], primitive[1],
                    primitive[2], primitive[3]);
  const auto actual = ComputeSpinor(Operator::CoulombSSSS, expanded[0],
                                    expanded[1], expanded[2], expanded[3]);
  ASSERT_EQ(actual.size(), reference.size());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_LE(std::abs(actual[i] - reference[i]),
              1e-11 + 1e-10 * std::abs(reference[i]));
  }
}

TEST(Integrals, PartialPairCachePreservesSameShellIndices) {
#if defined(MDGINT_NATIVE_BLAS)
  GTEST_SKIP()
      << "The high-angular-momentum cache stress requires a BLAS backend";
#else
  const Shell a{{.1, -.2, .3}, 6, {.7}, {1.}};
  const Shell b{{-.3, .1, .2}, 5, {.9}, {1.}};
  auto expanded_a = a, expanded_b = b;
  expanded_a.exponents.assign(4, .7);
  expanded_b.exponents.assign(4, .9);
  // Zero padding reaches partial storage without changing either Gaussian;
  // the active last pair lies outside the first panel.
  expanded_a.coefficients = expanded_b.coefficients = {0, 0, 0, 1};
  const auto reference = ComputeSpinor(Operator::CoulombSSSS, a, b, a, b);
  const auto actual = ComputeSpinor(Operator::CoulombSSSS, expanded_a,
                                    expanded_b, expanded_a, expanded_b);
  ASSERT_EQ(actual.size(), reference.size());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_LE(std::abs(actual[i] - reference[i]),
              1e-11 + 1e-10 * std::abs(reference[i]));
  }
#endif
}

TEST(Integrals, MagneticReflectionsPreserveAxesPhasesAndEnumValues) {
  using C = std::complex<double>;
  static_assert(static_cast<unsigned>(Operator::Coulomb) == 3);
  static_assert(static_cast<unsigned>(Operator::BreitLSSL) == 11);
  static_assert(static_cast<unsigned>(Operator::GauntSLLS) == 12);
  const std::array<Shell, 4> shells{
      Shell{{.1, -.2, 0},
            0,
            {1.3, .6},
            {4.076194676091413, -.6521429393853635},
            1},
      Shell{{-.3, .1, .2},
            1,
            {1.6, .8},
            {-8.25156310024685, 4.336693644523376, 1.347469099573675,
             1.6996229032449808},
            2},
      Shell{{.2, .3, -.1},
            2,
            {1.4, .7},
            {7.118333739796425, -1.0581466412912297},
            1},
      Shell{{-.1, 0, .4},
            3,
            {1.7, .9},
            {4.852145715074762, .4640121998124439},
            1}};
  constexpr std::array operators{Operator::GauntSLLS, Operator::GauntSLSL,
                                 Operator::BreitSLLS, Operator::BreitSLSL};
  constexpr std::array sources{Operator::GauntLSSL, Operator::GauntLSLS,
                               Operator::BreitLSSL, Operator::BreitLSLS};
  // Independent libcint6.2, normalized raw coefficients, distinct
  // l/nctr/centers.
  constexpr std::array anchors{C(-1.2036870438155258, 1.4123197456921488),
                               C(-1.1336423049926607, 1.4396727910399236),
                               C(.9301705538454964, -.9699362201044827),
                               C(.8510970920498692, -.9648623766884691)};
  for (const auto arithmetic : {Arithmetic::FP64, Arithmetic::Extended}) {
    const Accuracy accuracy{arithmetic, 1e-18};
    for (std::size_t mode = 0; mode < operators.size(); ++mode) {
      const auto actual = ComputeSpinor(operators[mode], shells[0], shells[1],
                                        shells[2], shells[3], accuracy);
      const auto source = ComputeSpinor(sources[mode], shells[1], shells[0],
                                        shells[3], shells[2], accuracy);
      ASSERT_EQ(actual.size(), 2 * 12 * 10 * 14);
      ASSERT_EQ(source.size(), actual.size());
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 12; ++j) {
          for (std::size_t k = 0; k < 10; ++k) {
            for (std::size_t l = 0; l < 14; ++l) {
              EXPECT_EQ(actual[((i * 12 + j) * 10 + k) * 14 + l],
                        std::conj(source[((j * 2 + i) * 14 + l) * 10 + k]));
            }
          }
        }
      }
      const auto index =
          mode % 2 == 0 ? (8 * 10 + 3) * 14 + 4 : (8 * 10 + 9) * 14 + 12;
      EXPECT_LE(std::abs(actual[index] - anchors[mode]),
                1e-11 + 1e-10 * std::abs(anchors[mode]));
      EXPECT_THROW(ComputeSph(operators[mode], shells[0], shells[1], shells[2],
                              shells[3]),
                   std::invalid_argument);
    }
  }
  auto large = shells[0];
  large.exponents = {1};
  large.contractions = 32768;
  large.coefficients.assign(32768, 1);
  EXPECT_THROW(ComputeSpinor(Operator::GauntSLLS, large, large, large, large),
               std::length_error);
}

TEST(Integrals, PreparedPauliChannelsAndIndependentAnchors) {
  const std::array<Shell, 4> shells{
      Shell{{0.1, -0.2, 0.0},
            0,
            {1.3, 0.6},
            {4.076194676091413, -0.6521429393853635},
            1},
      Shell{{-0.3, 0.1, 0.2},
            1,
            {1.6, 0.8},
            {-8.25156310024685, 4.336693644523376, 1.347469099573675,
             1.6996229032449808},
            2},
      Shell{{0.2, 0.3, -0.1},
            2,
            {1.4, 0.7},
            {7.118333739796425, -1.0581466412912297},
            1},
      Shell{{-0.1, 0.0, 0.4},
            3,
            {1.7, 0.9},
            {4.852145715074762, 0.4640121998124439},
            1}};
  const std::array<ShellShape, 4> shapes{
      {{0, 2, 1}, {1, 2, 2}, {2, 2, 1}, {3, 2, 1}}};
  // libcint 6.2, raw contraction-major coefficients, component-major spherical.
  constexpr std::array ssll{0.003066850556537732, -0.074501025118980477,
                            -0.019496184970349429, -0.32598461776360782};
  constexpr std::array ssss{
      -0.023798753055256944, -0.025184352190655977, -0.081583482311040068,
      0.064221038842577516,  -0.061337481218420052, -0.091665194123763338,
      0.081478052286222374,  0.68698181641100331,   0.056951621593293367,
      -0.083865741668014721, -0.35390773698688288,  -0.18256983358627207,
      0.077002488071522338,  -0.81944498703684943,  -0.28796771114663156,
      -4.7900837936961977};
  for (const auto arithmetic : {Arithmetic::FP64, Arithmetic::Extended}) {
    const Accuracy accuracy{arithmetic, 1e-18};
    for (const auto op : {Operator::CoulombSSLL, Operator::CoulombSSSS}) {
      const auto plan = PreparePauli(op, shells[0], shells[1], shells[2],
                                     shells[3], accuracy);
      EXPECT_EQ(plan.Shape(), (std::array<std::size_t, 4>{1, 6, 5, 7}));
      const auto reference = op == Operator::CoulombSSLL
                                 ? std::span<const double>(ssll)
                                 : std::span<const double>(ssss);
      EXPECT_EQ(plan.Components(), reference.size());
      EXPECT_EQ(plan.MetadataBytes(), sizeof(plan));
      EXPECT_EQ(plan.WorkspaceBytes(),
                PauliWorkspaceBytes(op, shapes, accuracy));
      const auto values = ComputePauli(op, shells[0], shells[1], shells[2],
                                       shells[3], accuracy);
      ASSERT_EQ(values.size(), plan.OutputSize());
      for (std::size_t component = 0; component < reference.size();
           ++component) {
        EXPECT_LE(
            std::abs(values[component * 210 + 137] - reference[component]),
            1e-11 + 1e-10 * std::abs(reference[component]));
      }
    }
  }
}

TEST(Integrals, SinglePrimitivePauliMatchesSplitContractionAndZeroWeight) {
  std::array<Shell, 4> shells{
      Shell{{.1, -.2, .3}, 0, {.7}, {.4}}, Shell{{-.3, .1, .2}, 1, {.9}, {-.5}},
      Shell{{.2, .3, -.1}, 2, {.8}, {.6}}, Shell{{-.1, 0, .4}, 3, {.6}, {.7}}};
  auto split = shells;
  split[0].exponents.push_back(split[0].exponents[0]);
  split[0].coefficients = {.2, .2};
  for (const auto arithmetic : {Arithmetic::FP64, Arithmetic::Extended}) {
    const Accuracy accuracy{arithmetic, 1e-18};
    for (const auto op : {Operator::CoulombSSLL, Operator::CoulombSSSS}) {
      const auto one = PreparePauli(op, shells[0], shells[1], shells[2],
                                    shells[3], accuracy);
      const auto two =
          PreparePauli(op, split[0], split[1], split[2], split[3], accuracy);
      EXPECT_LT(one.WorkspaceBytes(), two.WorkspaceBytes());
      const auto values = ComputePauli(op, shells[0], shells[1], shells[2],
                                       shells[3], accuracy);
      const auto reference =
          ComputePauli(op, split[0], split[1], split[2], split[3], accuracy);
      ASSERT_EQ(values.size(), reference.size());
      for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_TRUE(std::isfinite(values[i]));
        EXPECT_LE(std::abs(values[i] - reference[i]),
                  1e-11 + 1e-10 * std::abs(reference[i]));
      }
      auto tiny = shells;
      tiny[0].coefficients[0] = 1e-200;
      tiny[1].coefficients[0] = -1e-200;
      const auto zero =
          ComputePauli(op, tiny[0], tiny[1], tiny[2], tiny[3], accuracy);
      for (const auto value : zero)
        EXPECT_EQ(value, 0.);
    }
  }
}

TEST(Integrals, PreparedPauliResourcesAndIndependentWorkspaces) {
  std::array<Shell, 4> shells{
      Shell{{.1, -.2, .3}, 0, {.7, .8, .9, 1.}, {1, 1, 1, 1}},
      Shell{{-.3, .1, .2}, 0, {.9}, {1}}, Shell{{.2, .3, -.1}, 0, {.8}, {1}},
      Shell{{-.1, 0, .4}, 0, {.6}, {1}}};
  const auto plan = PreparePauli(Operator::CoulombSSLL, shells[0], shells[1],
                                 shells[2], shells[3]);
  std::vector<std::byte> bytes(plan.WorkspaceBytes() + 128, std::byte{0x5a});
  void* data = bytes.data();
  auto available = bytes.size();
  ASSERT_NE(
      std::align(plan.Alignment(), plan.WorkspaceBytes(), data, available),
      nullptr);
  const auto workspace =
      std::span(static_cast<std::byte*>(data), plan.WorkspaceBytes());
  const auto poison = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 6> storage{poison, 7, 7, 7, 7, poison};
  const auto output = std::span(storage).subspan(1, 4);
  EXPECT_THROW(plan.ComputeInto(output.first(3), workspace),
               std::invalid_argument);
  EXPECT_THROW(plan.ComputeInto(output, workspace.first(workspace.size() - 1)),
               std::invalid_argument);
  EXPECT_THROW(
      plan.ComputeInto(output, std::span(static_cast<std::byte*>(data) + 1,
                                         workspace.size())),
      std::invalid_argument);
  EXPECT_THROW(plan.ComputeInto(output, workspace, static_cast<WriteMode>(99)),
               std::invalid_argument);
  const auto old_angular = shells[0].angular;
  shells[0].angular = 1;
  EXPECT_THROW(plan.ComputeInto(output, workspace), std::invalid_argument);
  shells[0].angular = old_angular;
  EXPECT_EQ(output[0], 7);
  EXPECT_EQ(output[3], 7);
  std::vector<double> shared(workspace.size() / sizeof(double) + 16, 7.);
  void* overlap = shared.data();
  auto shared_size = shared.size() * sizeof(double);
  ASSERT_NE(std::align(64, workspace.size(), overlap, shared_size), nullptr);
  const auto saved = shared;
  EXPECT_THROW(plan.ComputeInto(std::span(static_cast<double*>(overlap), 4),
                                std::span(static_cast<std::byte*>(overlap),
                                          workspace.size())),
               std::invalid_argument);
  EXPECT_EQ(shared, saved);
  EXPECT_THROW(plan.ComputeInto(shells[0].coefficients, workspace),
               std::invalid_argument);
  std::fill(workspace.begin(), workspace.end(), std::byte{0xff});
  plan.ComputeInto(output, workspace);
  const std::array reference{output[0], output[1], output[2], output[3]};
  plan.ComputeInto(output, workspace, WriteMode::Add);
  for (std::size_t i = 0; i < 4; ++i)
    EXPECT_DOUBLE_EQ(output[i], 2 * reference[i]);
  EXPECT_TRUE(std::isnan(storage.front()));
  EXPECT_TRUE(std::isnan(storage.back()));
  const auto prefix = static_cast<std::byte*>(data) - bytes.data();
  EXPECT_TRUE(std::all_of(bytes.begin(), bytes.begin() + prefix,
                          [](auto x) { return x == std::byte{0x5a}; }));
  EXPECT_TRUE(std::all_of(bytes.begin() + prefix + workspace.size(),
                          bytes.end(),
                          [](auto x) { return x == std::byte{0x5a}; }));
  std::array<std::array<double, 4>, 2> results{};
  std::array<std::vector<std::byte>, 2> worker_bytes;
  for (auto& b : worker_bytes)
    b.resize(workspace.size() + 63);
  const auto run = [&](std::size_t worker) {
    void* start = worker_bytes[worker].data();
    auto count = worker_bytes[worker].size();
    if (!std::align(64, workspace.size(), start, count))
      return;
    plan.ComputeInto(results[worker],
                     {static_cast<std::byte*>(start), workspace.size()});
  };
  std::jthread first(run, 0), second(run, 1);
  first.join();
  second.join();
  EXPECT_EQ(results[0], reference);
  EXPECT_EQ(results[1], reference);
  shells[0].coefficients.assign(4, 0);
  const auto zero = PreparePauli(Operator::CoulombSSLL, shells[0], shells[1],
                                 shells[2], shells[3]);
  EXPECT_EQ(zero.WorkspaceBytes(), 0);
  std::fill(output.begin(), output.end(), 7.);
  zero.ComputeInto(output, {}, WriteMode::Add);
  EXPECT_EQ(output[0], 7);
  zero.ComputeInto(output, {});
  EXPECT_EQ(output[0], 0);
  EXPECT_EQ(output[3], 0);
  constexpr std::array<ShellShape, 4> too_large{
      {{0, 1, 32768}, {0, 1, 32768}, {0, 1, 32768}, {0, 1, 32768}}};
  EXPECT_THROW(PauliWorkspaceBytes(Operator::CoulombSSSS, too_large),
               std::length_error);
  EXPECT_THROW(PreparePauli(Operator::Coulomb, shells[0], shells[1], shells[2],
                            shells[3]),
               std::invalid_argument);
  auto large = shells[1];
  large.contractions = 32768;
  large.coefficients.assign(32768, 1);
  for (const auto accuracy :
       {Accuracy{}, Accuracy{Arithmetic::Extended, 1e-18}}) {
    EXPECT_THROW(ComputeSpinor(Operator::CoulombSSSS, large, large, large,
                               large, accuracy),
                 std::length_error);
    EXPECT_THROW(
        ComputeSph(Operator::Coulomb, large, large, large, large, accuracy),
        std::length_error);
  }
}

TEST(Integrals, MagneticPauliReconstructsIndependentSpinorPath) {
  using Complex = std::complex<double>;
  const std::array<Shell, 4> shells{
      Shell{{.1, -.2, .3}, 0, {.7}, {.4}}, Shell{{-.3, .1, .2}, 0, {.9}, {-.6}},
      Shell{{.2, .3, -.1}, 0, {.8}, {.5}}, Shell{{-.1, 0, .4}, 0, {.6}, {.7}}};
  // Explicit spin matrices; s spinors are ordered beta,alpha.
  const Complex i(0, 1);
  const std::array<std::array<Complex, 4>, 4> tau{{{{0., i, i, 0.}},
                                                   {{0., 1., -1., 0.}},
                                                   {{i, 0., 0., -i}},
                                                   {{1., 0., 0., 1.}}}};
  for (const auto arithmetic : {Arithmetic::FP64, Arithmetic::Extended}) {
    const Accuracy accuracy{arithmetic, 1e-18};
    for (const auto op :
         {Operator::GauntLSLS, Operator::GauntLSSL, Operator::GauntSLLS,
          Operator::GauntSLSL, Operator::BreitLSLS, Operator::BreitLSSL,
          Operator::BreitSLLS, Operator::BreitSLSL}) {
      const auto real = ComputePauli(op, shells[0], shells[1], shells[2],
                                     shells[3], accuracy);
      const auto reference = ComputeSpinor(op, shells[0], shells[1], shells[2],
                                           shells[3], accuracy);
      ASSERT_EQ(real.size(), 16);
      ASSERT_EQ(reference.size(), 16);
      const std::array<ShellShape, 4> shapes{
          {{0, 1, 1}, {0, 1, 1}, {0, 1, 1}, {0, 1, 1}}};
      const auto plan = PreparePauli(op, shells[0], shells[1], shells[2],
                                     shells[3], accuracy);
      EXPECT_EQ(plan.Components(), 16);
      EXPECT_EQ(plan.WorkspaceBytes(),
                PauliWorkspaceBytes(op, shapes, accuracy));
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
          for (int c = 0; c < 2; ++c)
            for (int d = 0; d < 2; ++d) {
              Complex value{};
              for (int p = 0; p < 4; ++p)
                for (int q = 0; q < 4; ++q)
                  value += real[p + 4 * q] * tau[p][(1 - a) * 2 + 1 - b] *
                           tau[q][(1 - c) * 2 + 1 - d];
              const auto expected = reference[((a * 2 + b) * 2 + c) * 2 + d];
              EXPECT_LE(std::abs(value - expected),
                        1e-11 + 1e-10 * std::abs(expected));
            }
    }
  }
}

TEST(Integrals, PauliBatchPreservesTaskOrderTailsAndResources) {
  std::array<std::array<Shell, 4>, 17> inputs;
  for (std::size_t t = 0; t < inputs.size(); ++t) {
    inputs[t] = {Shell{{.1 + .01 * t, -.2, .3}, 0, {.7}, {.4}},
                 Shell{{-.3, .1, .2}, 0, {.9}, {-.6}},
                 Shell{{.2, .3, -.1}, 0, {.8}, {t % 5 == 4 ? 0. : .5}},
                 Shell{{-.1, 0, .4}, 0, {.6}, {.7}}};
  }
  const auto aligned = [](std::vector<std::byte>& storage, std::size_t n) {
    void* data = storage.data() + 64;
    auto available = storage.size() - 64;
    if (!std::align(64, std::max<std::size_t>(n, 1), data, available))
      throw std::logic_error("test workspace alignment");
    return std::span(static_cast<std::byte*>(data), n);
  };
  for (const auto op :
       {Operator::CoulombSSLL, Operator::CoulombSSSS, Operator::GauntLSLS,
        Operator::GauntLSSL, Operator::GauntSLLS, Operator::GauntSLSL,
        Operator::BreitLSLS, Operator::BreitLSSL, Operator::BreitSLLS,
        Operator::BreitSLSL}) {
    std::vector<PreparedPauli> plans;
    for (const auto& x : inputs)
      plans.push_back(PreparePauli(op, x[0], x[1], x[2], x[3]));
    for (const auto count : {0UZ, 1UZ, 3UZ, 4UZ, 5UZ, 7UZ, 8UZ, 9UZ, 17UZ}) {
      const auto tasks = std::span<const PreparedPauli>(plans).first(count);
      const auto requirements = QueryPauliBatch(tasks);
      const std::array<ShellShape, 4> shapes{
          {{0, 1, 1}, {0, 1, 1}, {0, 1, 1}, {0, 1, 1}}};
      EXPECT_LE(requirements.workspace_bytes,
                PauliBatchWorkspaceBytes(op, shapes, count));
      EXPECT_EQ(requirements.active_tasks, count - count / 5);
      if (requirements.simd_width)
        EXPECT_GE(requirements.issued_lanes, requirements.active_tasks);
      std::vector<std::byte> storage(requirements.workspace_bytes + 192,
                                     std::byte{0x5a});
      const auto work = aligned(storage, requirements.workspace_bytes);
      std::fill(work.begin(), work.end(), std::byte{0xff});
      const auto poison = std::numeric_limits<double>::quiet_NaN();
      std::vector<double> guarded(requirements.output_size + 2, poison);
      const auto output =
          std::span(guarded).subspan(1, requirements.output_size);
      ComputePauliBatchInto(tasks, output, work);
      std::vector<double> reference(output.size());
      std::size_t offset = 0;
      for (const auto& plan : tasks) {
        plan.ComputeInto(
            std::span(reference).subspan(offset, plan.OutputSize()),
            work.first(plan.WorkspaceBytes()));
        offset += plan.OutputSize();
      }
      ASSERT_EQ(offset, output.size());
      for (std::size_t j = 0; j < output.size(); ++j)
        EXPECT_LE(std::abs(output[j] - reference[j]),
                  1e-11 + 1e-10 * std::abs(reference[j]));
      ComputePauliBatchInto(tasks, output, work, WriteMode::Add);
      for (std::size_t j = 0; j < output.size(); ++j)
        EXPECT_LE(std::abs(output[j] - 2 * reference[j]),
                  1e-11 + 1e-10 * std::abs(2 * reference[j]));
      EXPECT_TRUE(std::isnan(guarded.front()));
      EXPECT_TRUE(std::isnan(guarded.back()));
      const auto prefix = work.data() - storage.data();
      EXPECT_TRUE(std::all_of(storage.begin(), storage.begin() + prefix,
                              [](auto v) { return v == std::byte{0x5a}; }));
      EXPECT_TRUE(std::all_of(storage.begin() + prefix + work.size(),
                              storage.end(),
                              [](auto v) { return v == std::byte{0x5a}; }));
      if (count == 17) {
        const auto saved = guarded;
        EXPECT_THROW(
            ComputePauliBatchInto(tasks, output, work.first(work.size() - 1)),
            std::invalid_argument);
        EXPECT_THROW(ComputePauliBatchInto(tasks, output, work.subspan(1)),
                     std::invalid_argument);
        EXPECT_THROW(ComputePauliBatchInto(tasks, output, work,
                                           static_cast<WriteMode>(99)),
                     std::invalid_argument);
        inputs.back()[0].angular = 1;
        EXPECT_THROW(ComputePauliBatchInto(tasks, output, work),
                     std::invalid_argument);
        inputs.back()[0].angular = 0;
        const double exponent = inputs.back()[0].exponents[0];
        inputs.back()[0].exponents.clear();
        EXPECT_THROW(ComputePauliBatchInto(tasks, output, work),
                     std::invalid_argument);
        inputs.back()[0].exponents.push_back(exponent);
        EXPECT_TRUE(
            std::equal(output.begin(), output.end(), saved.begin() + 1));
        std::array<std::vector<std::byte>, 2> scratch;
        std::array<std::vector<double>, 2> concurrent;
        for (int n = 0; n < 2; ++n) {
          scratch[n].resize(work.size() + 192);
          concurrent[n].resize(output.size());
        }
        const auto run = [&](int n) {
          ComputePauliBatchInto(tasks, concurrent[n],
                                aligned(scratch[n], work.size()));
        };
        std::jthread first(run, 0), second(run, 1);
        first.join();
        second.join();
        for (const auto& values : concurrent)
          for (std::size_t j = 0; j < values.size(); ++j)
            EXPECT_LE(std::abs(values[j] - reference[j]),
                      1e-11 + 1e-10 * std::abs(reference[j]));
      }
    }
  }
  auto higher = inputs[0][0];
  higher.angular = 1;
  auto general = inputs[0][0];
  general.contractions = 2;
  general.coefficients = {.3, -.2};
  std::vector<PreparedPauli> mixed;
  mixed.push_back(PreparePauli(Operator::CoulombSSLL, higher, inputs[0][1],
                               inputs[0][2], inputs[0][3]));
  mixed.push_back(PreparePauli(Operator::CoulombSSSS, general, inputs[0][1],
                               inputs[0][2], inputs[0][3]));
  mixed.push_back(PreparePauli(Operator::GauntSLSL, inputs[0][0], inputs[0][1],
                               inputs[0][2], inputs[0][3],
                               {Arithmetic::Extended, 1e-18}));
  const auto mixed_requirement = QueryPauliBatch(mixed);
  EXPECT_EQ(mixed_requirement.simd_width, 0);
  std::vector<std::byte> mixed_storage(mixed_requirement.workspace_bytes + 192);
  const auto mixed_work =
      aligned(mixed_storage, mixed_requirement.workspace_bytes);
  std::vector<double> mixed_output(mixed_requirement.output_size),
      mixed_reference(mixed_requirement.output_size);
  ComputePauliBatchInto(mixed, mixed_output, mixed_work);
  std::size_t mixed_offset = 0;
  for (const auto& plan : mixed) {
    plan.ComputeInto(
        std::span(mixed_reference).subspan(mixed_offset, plan.OutputSize()),
        mixed_work.first(plan.WorkspaceBytes()));
    mixed_offset += plan.OutputSize();
  }
  EXPECT_EQ(mixed_output, mixed_reference);
  for (auto& x : inputs)
    x[0].coefficients[0] = 0.;
  std::vector<PreparedPauli> empty;
  for (const auto& x : inputs)
    empty.push_back(PreparePauli(Operator::BreitLSSL, x[0], x[1], x[2], x[3]));
  const auto requirement = QueryPauliBatch(empty);
  EXPECT_EQ(requirement.active_tasks, 0);
  EXPECT_EQ(requirement.workspace_bytes, 0);
  std::vector<double> output(requirement.output_size, 17.);
  ComputePauliBatchInto(empty, output, {}, WriteMode::Add);
  EXPECT_TRUE(std::all_of(output.begin(), output.end(),
                          [](double x) { return x == 17.; }));
  ComputePauliBatchInto(empty, output, {});
  EXPECT_TRUE(std::all_of(output.begin(), output.end(),
                          [](double x) { return x == 0.; }));
}

#if defined(MDGINT_TEST_RUNTIME)
extern "C" const IntegralKernelTable* MdgintBaseline();
extern "C" const IntegralKernelTable* MdgintAvx2();
extern "C" const IntegralKernelTable* MdgintAvx512();
TEST(Integrals, PreparedJitCoulombPreservesIndependentAnchors) {
  const std::array<Shell, 4> shells{
      Shell{{0, 0, 0}, 2, {.9}, {2.1699702389422084}},
      Shell{{.3, -.2, .1}, 2, {.9}, {2.1699702389422084}},
      Shell{{-.4, .1, .25}, 3, {.961}, {1.803590686282681}},
      Shell{{.2, .3, -.15}, 3, {.961}, {1.803590686282681}}};
  // Independent full-quartet reference, five selected components in public
  // [5,5,7,7] order; no production indexing or round-trip is used here.
  const auto actual = MdgintBaseline()->spherical.two(
      Operator::Coulomb, shells[0], shells[1], shells[2], shells[3], {});
  ASSERT_EQ(actual.size(), 1225);
  const std::array<std::size_t, 5> indices{0, 1, 17, 222, 1224};
  const std::array<double, 5> values{.18791983155612724, .1074345294368177,
                                     .003194523616604942, .003628138442248381,
                                     .18713893144919547};
  for (std::size_t i = 0; i < indices.size(); ++i) {
    EXPECT_NEAR(actual[indices[i]], values[i], 1e-11);
  }
  const auto active = BlasGemmKernel::ActiveKernels();
  const auto repeated = MdgintBaseline()->spherical.two(
      Operator::Coulomb, shells[0], shells[1], shells[2], shells[3], {});
  EXPECT_EQ(repeated, actual);
  EXPECT_EQ(BlasGemmKernel::ActiveKernels(), active);
}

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
    for (const auto op : {Operator::CoulombSSLL, Operator::CoulombSSSS}) {
      const auto plan = getters[i]()->prepare_pauli(op, s, s, s, s, {});
      const std::array<ShellShape, 4> shapes{
          {{0, 1, 1}, {0, 1, 1}, {0, 1, 1}, {0, 1, 1}}};
      EXPECT_EQ(plan.WorkspaceBytes(),
                getters[i]()->pauli_workspace(op, shapes, {}));
      std::vector<std::byte> bytes(plan.WorkspaceBytes() + 63);
      void* data = bytes.data();
      auto space = bytes.size();
      ASSERT_NE(std::align(64, plan.WorkspaceBytes(), data, space), nullptr);
      std::vector<double> output(plan.OutputSize(),
                                 std::numeric_limits<double>::quiet_NaN());
      plan.ComputeInto(output,
                       {static_cast<std::byte*>(data), plan.WorkspaceBytes()});
      const auto reference = ComputePauli(op, s, s, s, s);
      for (std::size_t j = 0; j < output.size(); ++j)
        EXPECT_NEAR(output[j], reference[j], 2e-12);
    }
  }
  const std::array<Shell, 4> mixed{
      Shell{{.1, -.2, 0}, 4, {.6, 1.3}, {.7, -.2}, 1},
      Shell{{-.3, .1, .2}, 3, {.8, 1.6}, {-.4, .5}, 1},
      Shell{{.2, .3, -.1}, 4, {.7, 1.4}, {.6, -.3}, 1},
      Shell{{-.1, 0, .4}, 3, {.9, 1.7}, {.5, .2}, 1}};
  for (const auto op :
       {Operator::CoulombSSLL, Operator::CoulombSSSS, Operator::GauntLSLS,
        Operator::GauntLSSL, Operator::GauntSLLS, Operator::GauntSLSL,
        Operator::BreitLSLS, Operator::BreitLSSL, Operator::BreitSLLS,
        Operator::BreitSLSL}) {
    const auto reference =
        ComputeSpinor(op, mixed[0], mixed[1], mixed[2], mixed[3]);
    for (std::size_t isa = 0; isa < count; ++isa) {
      const auto actual = getters[isa]()->spinor.two(op, mixed[0], mixed[1],
                                                     mixed[2], mixed[3], {});
      ASSERT_EQ(actual.size(), reference.size());
      for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_LE(std::abs(actual[i] - reference[i]),
                  1e-11 + 1e-10 * std::abs(reference[i]));
      }
    }
  }
}
#endif

}  // namespace mdgint
