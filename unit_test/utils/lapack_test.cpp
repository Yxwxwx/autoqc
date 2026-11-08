#include "utils/lapack.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/kramers.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {
static_assert(std::to_underlying(LapackError::kUnavailable) == -10000);
static_assert(std::to_underlying(LapackError::kInvalidWorkspace) == -10001);
template <class T>
T LapackTestValue(double real, double imag = 0) {
  if constexpr (std::is_same_v<T, double>) {
    return real;
  } else {
    return {real, imag};
  }
}
template <class T>
Buffer<T> LapackTestBuffer(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  if (!result) {
    throw std::bad_alloc();
  }
  return std::move(result.Value());
}
template <class T>
struct LapackTestSpace {
  BudgetAllocator<> budget{SystemAllocator()};
  Buffer<T> scalar;
  Buffer<double> real;
  Buffer<int> integer;
  explicit LapackTestSpace(LapackWorkspaceSize size)
      : scalar(LapackTestBuffer<T>(budget.GetAllocator(), size.scalar)),
        real(LapackTestBuffer<double>(budget.GetAllocator(), size.real)),
        integer(LapackTestBuffer<int>(budget.GetAllocator(), size.integer)) {}
  LapackWorkspace<T> Get() {
    return {scalar.Span(), real.Span(), integer.Span()};
  }
};
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
template <class T>
void CheckEigh() {
  std::array<T, 36> raw{}, vec{};
  raw.fill(LapackTestValue<T>(std::numeric_limits<double>::quiet_NaN()));
  NDArray<T, 2> a(raw, {3, 3}, {8, -2}, 4), q(vec, {3, 3}, {1, 5});
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      a.At({i, j}) =
          i == j ? LapackTestValue<T>(static_cast<double>(3 + i),
                                      std::numeric_limits<double>::quiet_NaN())
                 : LapackTestValue<T>(.2 * static_cast<double>(i + j + 1),
                                      .3 * static_cast<double>(i - j));
    }
  }
  const auto original = raw;
  std::array<double, 6> eval{};
  NDArray<double, 1> w(eval, {3}, {-2}, 4);
  const auto input = a.Conjugate();
  for (bool optimal : {false, true}) {
    LapackTestSpace<T> space(EighWorkspace<T>(3, optimal));
    const auto allocations = space.budget.Stats().allocations;
    ASSERT_EQ(EighInto(input, w, q, space.Get()), 0);
    EXPECT_EQ(space.budget.Stats().allocations, allocations);
    for (std::size_t j = 0; j < 3; ++j) {
      if (j) {
        EXPECT_LE(w.At({j - 1}), w.At({j}));
      }
      for (std::size_t i = 0; i < 3; ++i) {
        T residual = -w.At({j}) * q.At({i, j}), orth{};
        for (std::size_t k = 0; k < 3; ++k) {
          const T entry = i == k ? T(3 + i)
                                 : (i > k ? input.At({i, k})
                                          : ArrayConjugate(input.At({k, i})));
          residual += entry * q.At({k, j});
          orth += ArrayConjugate(q.At({k, i})) * q.At({k, j});
        }
        EXPECT_LT(std::abs(residual), 1e-11);
        EXPECT_LT(std::abs(orth - T(i == j)), 1e-12);
      }
    }
  }
  // Input preservation includes NaN payloads and signed zeros.
  EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span(raw)),
                                 std::as_bytes(std::span(original))));
}
TEST(Lapack, RealEighStridesAndWorkspace) {
  CheckEigh<double>();
}
TEST(Lapack, ComplexEighConjugationAndIgnoredTriangle) {
  CheckEigh<std::complex<double>>();
}

template <class T>
void CheckSvd() {
  for (auto shape : {std::array<std::size_t, 2>{3, 2}, {2, 4}}) {
    const auto m = shape[0], n = shape[1], r = std::min(m, n);
    std::array<T, 32> raw{}, uu{}, vv{};
    std::array<double, 4> ss{};
    NDArray<T, 2> a(raw, shape, {8, -2}, 2 * (n - 1));
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        a.At({i, j}) = LapackTestValue<T>(
            static_cast<double>((i * 3 + j * 2) % 7) + .3,
            static_cast<double>(i + 1) * .2 - static_cast<double>(j) * .4);
      }
    }
    NDArray<T, 2> u(uu, {m, r}, {1, 5}), vh(vv, {r, n}, {8, 1});
    NDArray<double, 1> s(ss, {r}, {2});
    const auto original = raw;
    for (bool optimal : {false, true}) {
      LapackTestSpace<T> space(SvdWorkspace<T>(m, n, optimal));
      const auto allocations = space.budget.Stats().allocations;
      ASSERT_EQ(SvdInto(a, s, u, vh, space.Get()), 0);
      EXPECT_EQ(space.budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          T sum{};
          for (std::size_t k = 0; k < r; ++k) {
            sum += u.At({i, k}) * s.At({k}) * vh.At({k, j});
          }
          EXPECT_LT(std::abs(sum - a.At({i, j})), 1e-11);
        }
      }
      for (std::size_t i = 0; i < r; ++i) {
        EXPECT_GE(s.At({i}), 0);
        if (i) {
          EXPECT_GE(s.At({i - 1}), s.At({i}));
        }
        for (std::size_t j = 0; j < r; ++j) {
          T left{}, right{};
          for (std::size_t k = 0; k < m; ++k) {
            left += ArrayConjugate(u.At({k, i})) * u.At({k, j});
          }
          for (std::size_t k = 0; k < n; ++k) {
            right += vh.At({i, k}) * ArrayConjugate(vh.At({j, k}));
          }
          EXPECT_LT(std::abs(left - T(i == j)), 1e-12);
          EXPECT_LT(std::abs(right - T(i == j)), 1e-12);
        }
      }
    }
    EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span(raw)),
                                   std::as_bytes(std::span(original))));
  }
}
TEST(Lapack, RealEconomySvdTallAndWide) {
  CheckSvd<double>();
}
TEST(Lapack, ComplexEconomySvdReturnsAdjoint) {
  CheckSvd<std::complex<double>>();
}

template <class T>
void CheckSolve() {
  std::array<T, 4> raw{T(2), LapackTestValue<T>(1, .3),
                       LapackTestValue<T>(.5, -.7), T(3)};
  std::array<T, 4> bb{T(1), T(3), T(2), T(4)}, xx{};
  NDArray<T, 2> a(raw, {2, 2}), b(bb, {2, 2}), x(xx, {2, 2});
  LapackTestSpace<T> space(SolveWorkspace<T>(2, 2));
  ASSERT_EQ(SolveInto(a, b, x, space.Get()), 0);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_LT(std::abs(a.At({i, 0}) * x.At({0, j}) +
                         a.At({i, 1}) * x.At({1, j}) - b.At({i, j})),
                1e-12);
    }
  }
  raw = {T(1), T(2), T(2), T(4)};
  const auto saved = xx;
  EXPECT_GT(SolveInto(a, b, x, space.Get()), 0);
  EXPECT_EQ(xx, saved);
}
TEST(Lapack, RealSolveMultipleRhsAndSingularFailure) {
  CheckSolve<double>();
}
TEST(Lapack, ComplexSolveMultipleRhsAndSingularFailure) {
  CheckSolve<std::complex<double>>();
}

template <class T>
void CheckLeastSquares() {
  const T c = std::is_same_v<T, double> ? T(2) : LapackTestValue<T>(0, 2);
  const std::array<T, 2> coeff{LapackTestValue<T>(3, -1),
                               LapackTestValue<T>(1, 2)};
  std::array<T, 6> raw{}, bb{};
  std::array<T, 4> xx{};
  std::array<double, 2> ss{};
  NDArray<T, 2> a(raw, {3, 2}), b(bb, {3, 2}), x(xx, {2, 2});
  NDArray<double, 1> s(ss, {2});
  for (std::size_t i = 0; i < 3; ++i) {
    a.At({i, 0}) = T(i + 1);
    a.At({i, 1}) = T(i + 1) * c;
    for (std::size_t j = 0; j < 2; ++j) {
      b.At({i, j}) = T(i + 1) * coeff[j] + T(i == 0 ? 2 : i == 1 ? -1 : 0);
    }
  }
  LapackTestSpace<T> space(LeastSquaresWorkspace<T>(3, 2, 2));
  const auto allocations = space.budget.Stats().allocations;
  const auto result = LeastSquaresInto(a, b, x, s, space.Get());
  ASSERT_EQ(result.info, 0);
  EXPECT_EQ(result.rank, 1);
  EXPECT_EQ(space.budget.Stats().allocations, allocations);
  for (std::size_t j = 0; j < 2; ++j) {
    EXPECT_LT(std::abs(x.At({0, j}) - coeff[j] / 5.), 1e-12);
    EXPECT_LT(std::abs(x.At({1, j}) - ArrayConjugate(c) * coeff[j] / 5.),
              1e-12);
  }
}
TEST(Lapack, RealLeastSquaresMinimumNormAndRank) {
  CheckLeastSquares<double>();
}
TEST(Lapack, ComplexLeastSquaresMinimumNormAndRank) {
  CheckLeastSquares<std::complex<double>>();
}
TEST(Lapack, UnderdeterminedLeastSquaresAndCutoffEquality) {
  std::array<double, 6> raw{1, 0, 0, 0, 1, 0};
  std::array<double, 2> bb{2, 3}, ss{};
  std::array<double, 3> xx{};
  NDArray<double, 2> a(raw, {2, 3}), b(bb, {2, 1}), x(xx, {3, 1});
  NDArray<double, 1> s(ss, {2});
  LapackTestSpace<double> space(LeastSquaresWorkspace<double>(2, 3, 1));
  EXPECT_EQ(LeastSquaresInto(a, b, x, s, space.Get()).rank, 2);
  EXPECT_EQ(xx, (std::array{2., 3., 0.}));
  raw[4] = .5;
  EXPECT_EQ(LeastSquaresInto(a, b, x, s, space.Get(), .5).rank, 1);
  EXPECT_EQ(xx, (std::array{2., 0., 0.}));
  for (double cutoff : {0., 1., 2.}) {
    EXPECT_EQ(LeastSquaresInto(a, b, x, s, space.Get(), cutoff).rank, 2);
    EXPECT_EQ(xx, (std::array{2., 6., 0.}));
  }
}
TEST(Lapack, PreflightErrorsPreserveOutputs) {
  std::array<double, 4> raw{2, 1, 1, 3}, out{8, 8, 8, 8};
  std::array<double, 2> values{7, 7};
  NDArray<double, 2> a(raw, {2, 2}), q(out, {2, 2});
  NDArray<double, 1> w(values, {2});
  LapackTestSpace<double> space(EighWorkspace<double>(2));
  auto short_space = space.Get();
  short_space.scalar = short_space.scalar.first(1);
  EXPECT_THROW(EighInto(a, w, q, short_space), ArrayError);
  EXPECT_THROW(EighInto(a, w, a, space.Get()), ArrayError);
  auto aliased = space.Get();
  aliased.real = aliased.scalar.first(2);
  EXPECT_THROW(EighInto(a, w, q, aliased), ArrayError);
  raw[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(EighInto(a, w, q, space.Get()), ArrayError);
  EXPECT_EQ(out, (std::array{8., 8., 8., 8.}));
  EXPECT_EQ(values, (std::array{7., 7.}));
}
#else
TEST(Lapack, DisabledProviderIsExplicit) {
  EXPECT_THROW(EighWorkspace<double>(2), ArrayError);
  EXPECT_THROW(SvdWorkspace<std::complex<double>>(2, 3), ArrayError);
}
#endif
TEST(Lapack, EmptyDimensionsAndIntegerOverflow) {
  NDArray<double, 2> a({}, {0, 0}), q({}, {0, 0});
  NDArray<double, 1> w({}, {0});
  EXPECT_EQ(EighInto(a, w, q, LapackWorkspace<double>{}), 0);
  EXPECT_EQ(SvdInto(a, w, q, q, LapackWorkspace<double>{}), 0);
  const auto large =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  EXPECT_THROW(EighWorkspace<double>(large), ArrayError);
  EXPECT_THROW(SvdWorkspace<double>(large, 2), ArrayError);
  EXPECT_THROW(SolveWorkspace<double>(2, large), ArrayError);
}
TEST(Lapack, KramersWorkspaceAdmissionAndEmptyProblem) {
  const auto size = KramersEighWorkspace(4);
  EXPECT_EQ(size.controlled.scalar, 16U);
  EXPECT_EQ(size.controlled.real, 2U);
  EXPECT_EQ(size.external_bytes,
            (6100U + 223U * 2) * sizeof(std::complex<double>));
  EXPECT_EQ(KramersEighWorkspace(4, size.Bytes()).Bytes(), size.Bytes());
  EXPECT_THROW(KramersEighWorkspace(4, size.Bytes() - 1), ArrayError);
  EXPECT_THROW(KramersEighWorkspace(3), ArrayError);
  EXPECT_THROW(KramersEighWorkspace(65536), ArrayError);
  EXPECT_THROW(
      KramersEighWorkspace(std::numeric_limits<std::size_t>::max() - 1),
      ArrayError);
  EXPECT_EQ(KramersEighInto({{}, {0, 0}}, {{}, {0}}, {{}, {0, 0}}, {}), 0);
  const auto metric = KramersMetricWorkspace(4);
  EXPECT_EQ(metric.controlled.scalar, 32U);
  EXPECT_EQ(metric.controlled.real, 4U);
  EXPECT_EQ(metric.external_bytes, size.external_bytes);
  EXPECT_THROW(KramersMetricWorkspace(4, metric.Bytes() - 1), ArrayError);
  EXPECT_EQ(KramersMetricInto({{}, {0, 0}}, {{}, {0, 0}}, {}).rank, 0U);
  const auto generalized = KramersGeneralizedEighWorkspace(4);
  EXPECT_EQ(generalized.controlled.scalar, 64U);
  EXPECT_EQ(generalized.controlled.real, 4U);
  EXPECT_EQ(generalized.external_bytes, size.external_bytes);
  EXPECT_EQ(KramersGeneralizedEighWorkspace(4, generalized.Bytes()).Bytes(),
            generalized.Bytes());
  EXPECT_THROW(KramersGeneralizedEighWorkspace(4, generalized.Bytes() - 1),
               ArrayError);
  const auto empty = KramersGeneralizedEighInto({{}, {0, 0}}, {{}, {0, 0}},
                                                {{}, {0}}, {{}, {0, 0}}, {});
  EXPECT_EQ(empty.rank, 0U);
  EXPECT_EQ(empty.info, 0);
}

#ifndef AUTOQC_USE_ZQUATEV
TEST(Lapack, KramersUnavailableDoesNotPublish) {
  using Complex = std::complex<double>;
  std::array<Complex, 4> raw{1., 0., 0., 1.}, result{7., 8., 9., 10.};
  std::array<double, 1> eigen{3.};
  const auto saved = result;
  LapackTestSpace<Complex> space(KramersEighWorkspace(2).controlled);
  EXPECT_EQ(KramersEighInto({raw, {2, 2}}, {eigen, {1}}, {result, {2, 2}},
                            space.Get()),
            std::to_underlying(LapackError::kUnavailable));
  EXPECT_EQ(result, saved);
  EXPECT_EQ(eigen[0], 3.);
  LapackTestSpace<Complex> metric(KramersMetricWorkspace(2).controlled);
  EXPECT_EQ(
      KramersMetricInto({raw, {2, 2}}, {result, {2, 2}}, metric.Get()).info,
      std::to_underlying(LapackError::kUnavailable));
  EXPECT_EQ(result, saved);
  LapackTestSpace<Complex> generalized(
      KramersGeneralizedEighWorkspace(2).controlled);
  EXPECT_EQ(
      KramersGeneralizedEighInto({raw, {2, 2}}, {raw, {2, 2}}, {eigen, {1}},
                                 {result, {2, 2}}, generalized.Get())
          .info,
      std::to_underlying(LapackError::kUnavailable));
  EXPECT_EQ(result, saved);
  EXPECT_EQ(eigen[0], 3.);
}
#else
TEST(Lapack, KramersPackedStridesSpectrumAndTimeReversal) {
  using Complex = std::complex<double>;
  for (const std::size_t dimension : {2U, 4U, 8U, 44U}) {
    const auto half = dimension / 2;
    std::array<Complex, 46UZ * 44> raw{}, result{}, reference{};
    std::array<double, 44> eigen{}, expected{};
    const auto ld = static_cast<std::ptrdiff_t>(dimension + 2);
    NDArray<Complex, 2> input(raw, {dimension, dimension}, {1, ld});
    NDArray<Complex, 2> vectors(result, {dimension, dimension}, {ld, -1},
                                dimension - 1);
    NDArray<Complex, 2> oracle(reference, {dimension, dimension});
    for (std::size_t i = 0; i < half; ++i) {
      for (std::size_t j = i; j < half; ++j) {
        const Complex a =
            i == j ? Complex(static_cast<double>(i + 1))
                   : Complex(std::sin(static_cast<double>(i + j)),
                             .3 * std::cos(static_cast<double>(i + 2 * j)));
        const Complex b =
            i == j ? Complex{} : Complex(.1 * static_cast<double>(i + j), .2);
        input.At({i, j}) = a;
        input.At({j, i}) = std::conj(a);
        input.At({i + half, j}) = b;
        input.At({j + half, i}) = -b;
      }
    }
    for (std::size_t i = 0; i < half; ++i) {
      for (std::size_t j = 0; j < half; ++j) {
        input.At({i, j + half}) = -std::conj(input.At({i + half, j}));
        input.At({i + half, j + half}) = std::conj(input.At({i, j}));
      }
    }
    const auto saved = raw;
    LapackTestSpace<Complex> space(KramersEighWorkspace(dimension).controlled);
    LapackTestSpace<Complex> dense(EighWorkspace<Complex>(dimension));
    for (const bool conjugated : {false, true}) {
      const NDArray<const Complex, 2> source(raw, {dimension, dimension},
                                             {1, ld}, 0, conjugated);
      ASSERT_EQ(KramersEighInto(source, {eigen, {half}}, vectors, space.Get()),
                0);
      ASSERT_EQ(EighInto(source, NDArray<double, 1>(expected, {dimension}),
                         oracle, dense.Get()),
                0);
      double residual = 0, gram_defect = 0, spectrum = 0;
      for (std::size_t i = 0; i < dimension; ++i) {
        spectrum = std::max(
            spectrum, std::abs(eigen[i % half] - expected[2 * (i % half)]));
        EXPECT_NEAR(eigen[i % half], expected[2 * (i % half)], 1e-10);
        for (std::size_t j = 0; j < dimension; ++j) {
          Complex product{}, gram{};
          for (std::size_t k = 0; k < dimension; ++k) {
            product += source.At({i, k}) * vectors.At({k, j});
            gram += std::conj(vectors.At({k, i})) * vectors.At({k, j});
          }
          residual = std::max(
              residual,
              std::abs(product - eigen[j % half] * vectors.At({i, j})));
          gram_defect = std::max(gram_defect,
                                 std::abs(gram - static_cast<double>(i == j)));
        }
      }
      EXPECT_LT(residual, 1e-10);
      EXPECT_LT(gram_defect, 1e-10);
      msg::println(
          "Kramers dim={} conjugated={} residual={:.3e} gram={:.3e} "
          "spectrum={:.3e}",
          dimension, conjugated, residual, gram_defect, spectrum);
      for (std::size_t i = 0; i < half; ++i) {
        for (std::size_t j = 0; j < half; ++j) {
          EXPECT_EQ(vectors.At({i, j + half}),
                    -std::conj(vectors.At({i + half, j})));
          EXPECT_EQ(vectors.At({i + half, j + half}),
                    std::conj(vectors.At({i, j})));
        }
      }
      EXPECT_EQ(raw, saved);
    }
  }
}

TEST(Lapack, KramersRejectsBeforePublishing) {
  using Complex = std::complex<double>;
  std::array<Complex, 16> input{}, output{};
  std::array<double, 2> values{7, 8};
  NDArray<Complex, 2> a(input, {4, 4}), q(output, {4, 4});
  for (std::size_t i = 0; i < 4; ++i) {
    a.At({i, i}) = static_cast<double>(i % 2 + 1);
  }
  output.fill(Complex(19, 3));
  const auto saved = output;
  const auto size = KramersEighWorkspace(4);
  LapackTestSpace<Complex> space(size.controlled);
  const auto call = [&](std::size_t limit) {
    return KramersEighInto(a.AsConst(), {values, {2}}, q, space.Get(), limit);
  };
  EXPECT_THROW(call(size.Bytes() - 1), ArrayError);
  a.At({3, 3}) = 3.;  // Hermitian but not time-reversal symmetric.
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  a.At({3, 3}) = 2.;
  a.At({0, 0}) = Complex(1, .1);
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  a.At({0, 0}) = 1.;
  auto short_space = space.Get();
  short_space.scalar = short_space.scalar.first(15);
  EXPECT_THROW(KramersEighInto(a.AsConst(), {values, {2}}, q, short_space),
               ArrayError);
  EXPECT_THROW(KramersEighInto(a.AsConst(), {values, {2}}, a, space.Get()),
               ArrayError);
  auto alias_space = space.Get();
  alias_space.scalar = output;
  EXPECT_THROW(KramersEighInto(a.AsConst(), {values, {2}}, q, alias_space),
               ArrayError);
  a.At({0, 0}) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  EXPECT_EQ(output, saved);
  EXPECT_EQ(values, (std::array<double, 2>{7, 8}));
}

TEST(Lapack, KramersGeneralizedComplexMetricAndKnownSpectrum) {
  using Complex = std::complex<double>;
  constexpr std::size_t kDimension = 6, kHalf = 3;
  std::array<Complex, 36> transform{}, h{}, s{}, result{};
  const std::array<double, 3> expected{-.8, .2, 1.4};
  std::array<double, 3> eigen{};
  // General, nonunitary self-dual L; S=L†L, H=L† diag(e,e) L.
  for (std::size_t i = 0; i < kHalf; ++i) {
    for (std::size_t j = 0; j < kHalf; ++j) {
      const Complex a(
          2 * static_cast<double>(i == j) + .05 * static_cast<double>(i + j),
          .02 * static_cast<double>(i + j + 1));
      const Complex b(.03 * static_cast<double>(i + 1),
                      -.04 * static_cast<double>(j + 1));
      transform[i * 6 + j] = a;
      transform[(i + 3) * 6 + j + 3] = std::conj(a);
      transform[(i + 3) * 6 + j] = b;
      transform[i * 6 + j + 3] = -std::conj(b);
    }
  }
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      for (std::size_t k = 0; k < 6; ++k) {
        const auto term =
            std::conj(transform[k * 6 + i]) * transform[k * 6 + j];
        h[i * 6 + j] += expected[k % 3] * term;
        s[i * 6 + j] += term;
      }
    }
  }
  const auto metric_size = KramersMetricWorkspace(6);
  LapackTestSpace<Complex> metric_space(metric_size.controlled);
  std::array<Complex, 36> whitening{};
  const NDArray<Complex, 2> x(whitening, {6, 6}, {6, -1}, 5);
  const auto prepared = KramersMetricInto({s, {6, 6}}, x, metric_space.Get(),
                                          1e-12, metric_size.Bytes());
  ASSERT_EQ(prepared.info, 0);
  ASSERT_EQ(prepared.rank, 6U);
  double whitening_defect = 0;
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      Complex gram{};
      for (std::size_t p = 0; p < 6; ++p) {
        for (std::size_t q = 0; q < 6; ++q) {
          gram += std::conj(x.At({p, i})) * s[p * 6 + q] * x.At({q, j});
        }
      }
      whitening_defect = std::max(whitening_defect,
                                  std::abs(gram - static_cast<double>(i == j)));
    }
  }
  EXPECT_LT(whitening_defect, 1e-12);
  // Reuse the prepared metric for distinct H without another S eigensolve.
  const auto metric_allocations = metric_space.budget.Stats().allocations;
  for (const double shift : {0., .7}) {
    std::array<Complex, 36> reduced{}, reduced_vectors{};
    std::array<double, 3> reduced_eigen{};
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 6; ++j) {
        for (std::size_t p = 0; p < 6; ++p) {
          for (std::size_t q = 0; q < 6; ++q) {
            reduced[i * 6 + j] += std::conj(x.At({p, i})) *
                                  (h[p * 6 + q] + shift * s[p * 6 + q]) *
                                  x.At({q, j});
          }
        }
      }
    }
    ASSERT_EQ(KramersEighInto({reduced, {6, 6}}, {reduced_eigen, {3}},
                              {reduced_vectors, {6, 6}}, metric_space.Get()),
              0);
    for (std::size_t i = 0; i < 3; ++i) {
      EXPECT_NEAR(reduced_eigen[i], expected[i] + shift, 1e-12);
    }
  }
  EXPECT_EQ(metric_space.budget.Stats().allocations, metric_allocations);
  msg::println("Kramers cached metric defect={:.3e}", whitening_defect);
  const auto saved_whitening = whitening;
  EXPECT_THROW(KramersMetricInto({s, {6, 6}}, x, metric_space.Get(), 1e-12,
                                 metric_size.Bytes() - 1),
               ArrayError);
  auto short_metric = metric_space.Get();
  short_metric.scalar =
      short_metric.scalar.first(short_metric.scalar.size() - 1);
  EXPECT_THROW(KramersMetricInto({s, {6, 6}}, x, short_metric), ArrayError);
  EXPECT_THROW(KramersMetricInto({s, {6, 6}}, {s, {6, 6}}, metric_space.Get()),
               ArrayError);
  EXPECT_EQ(whitening, saved_whitening);
  const auto saved_h = h, saved_s = s;
  const auto size = KramersGeneralizedEighWorkspace(kDimension);
  LapackTestSpace<Complex> space(size.controlled);
  const auto allocations = space.budget.Stats().allocations;
  NDArray<Complex, 2> vectors(result, {6, 6}, {6, -1}, 5);
  for (const bool conjugated : {false, true}) {
    const NDArray<const Complex, 2> hv(h, {6, 6}, {6, 1}, 0, conjugated);
    const NDArray<const Complex, 2> sv(s, {6, 6}, {6, 1}, 0, conjugated);
    const auto report = KramersGeneralizedEighInto(
        hv, sv, {eigen, {3}}, vectors, space.Get(), 1e-12, size.Bytes());
    ASSERT_EQ(report.info, 0);
    ASSERT_EQ(report.rank, 6U);
    double residual = 0, metric_defect = 0, pairing_defect = 0;
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_NEAR(eigen[i % 3], expected[i % 3], 1e-12);
      for (std::size_t j = 0; j < 6; ++j) {
        Complex hc{}, sc{}, gram{};
        for (std::size_t k = 0; k < 6; ++k) {
          hc += hv.At({i, k}) * vectors.At({k, j});
          sc += sv.At({i, k}) * vectors.At({k, j});
          for (std::size_t l = 0; l < 6; ++l) {
            gram += std::conj(vectors.At({k, i})) * sv.At({k, l}) *
                    vectors.At({l, j});
          }
        }
        residual = std::max(residual, std::abs(hc - eigen[j % 3] * sc));
        metric_defect = std::max(metric_defect,
                                 std::abs(gram - static_cast<double>(i == j)));
      }
    }
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        pairing_defect = std::max({pairing_defect,
                                   std::abs(vectors.At({i, j + 3}) +
                                            std::conj(vectors.At({i + 3, j}))),
                                   std::abs(vectors.At({i + 3, j + 3}) -
                                            std::conj(vectors.At({i, j})))});
      }
    }
    EXPECT_LT(residual, 1e-12);
    EXPECT_LT(metric_defect, 1e-12);
    EXPECT_LT(pairing_defect, 1e-12);
    EXPECT_EQ(space.budget.Stats().allocations, allocations);
    EXPECT_EQ(h, saved_h);
    EXPECT_EQ(s, saved_s);
    msg::println(
        "Kramers generalized conjugated={} residual={:.3e} metric={:.3e} "
        "pairing={:.3e}",
        conjugated, residual, metric_defect, pairing_defect);
  }
}

TEST(Lapack, KramersGeneralizedDropsWholePairsAndRejectsInvalidMetrics) {
  using Complex = std::complex<double>;
  std::array<Complex, 36> h{}, s{}, result{};
  std::array<double, 3> eigen{};
  const std::array<double, 9> a{7, .3, .2, .3, 2, .4, .2, .4, 6};
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      h[i * 6 + j] = h[(i + 3) * 6 + j + 3] = a[i * 3 + j];
    }
    s[i * 6 + i] = s[(i + 3) * 6 + i + 3] = static_cast<double>(i);
  }
  const auto size = KramersGeneralizedEighWorkspace(6);
  LapackTestSpace<Complex> space(size.controlled);
  NDArray<Complex, 2> vectors(result, {6, 6});
  const auto call = [&](std::size_t limit) {
    return KramersGeneralizedEighInto({h, {6, 6}}, {s, {6, 6}}, {eigen, {3}},
                                      vectors, space.Get(), 1e-12, limit);
  };
  const auto report = call(size.Bytes());
  ASSERT_EQ(report.info, 0);
  ASSERT_EQ(report.rank, 4U);
  EXPECT_NEAR(eigen[0], (5 - std::sqrt(1.32)) / 2, 1e-12);
  EXPECT_NEAR(eigen[1], (5 + std::sqrt(1.32)) / 2, 1e-12);
  EXPECT_EQ(eigen[2], 0);
  double projected = 0, omitted = 0, metric = 0;
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(vectors.At({i, 4}), Complex{});
    EXPECT_EQ(vectors.At({i, 5}), Complex{});
    for (std::size_t j = 0; j < 4; ++j) {
      Complex residual{};
      for (std::size_t k = 0; k < 6; ++k) {
        residual +=
            (h[i * 6 + k] - eigen[j % 2] * s[i * 6 + k]) * vectors.At({k, j});
      }
      auto& maximum = i % 3 == 0 ? omitted : projected;
      maximum = std::max(maximum, std::abs(residual));
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      Complex gram{};
      for (std::size_t k = 0; k < 6; ++k) {
        gram +=
            std::conj(vectors.At({k, i})) * s[k * 6 + k] * vectors.At({k, j});
      }
      metric = std::max(metric, std::abs(gram - static_cast<double>(i == j)));
    }
  }
  EXPECT_LT(projected, 1e-12);
  EXPECT_LT(metric, 1e-12);
  EXPECT_GT(omitted, .1);
  msg::println(
      "Kramers rank-loss projected={:.3e} metric={:.3e} omitted={:.3e}",
      projected, metric, omitted);
  // Tiny positive and roundoff-negative eigenvalues are discarded in pairs.
  for (double small : {1e-14, -1e-16}) {
    s[0] = s[21] = small;
    const auto near_singular = call(size.Bytes());
    ASSERT_EQ(near_singular.info, 0);
    EXPECT_EQ(near_singular.rank, 4U);
  }
  s[0] = s[21] = 0;
  const auto saved = result;
  const auto saved_values = eigen;
  EXPECT_THROW(call(size.Bytes() - 1), ArrayError);
  auto short_space = space.Get();
  short_space.scalar = short_space.scalar.first(short_space.scalar.size() - 1);
  EXPECT_THROW(KramersGeneralizedEighInto({h, {6, 6}}, {s, {6, 6}},
                                          {eigen, {3}}, vectors, short_space),
               ArrayError);
  EXPECT_THROW(
      KramersGeneralizedEighInto({h, {6, 6}}, {s, {6, 6}}, {eigen, {3}},
                                 {s, {6, 6}}, space.Get()),
      ArrayError);
  s[0] = s[21] = -.1;
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  s[0] = s[21] = 0;
  s[7] = 1.1;  // Break the metric's pair symmetry.
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  s.fill(0);
  EXPECT_THROW(call(size.Bytes()), ArrayError);
  EXPECT_EQ(result, saved);
  EXPECT_EQ(eigen, saved_values);
}
#endif
}  // namespace autoqc
