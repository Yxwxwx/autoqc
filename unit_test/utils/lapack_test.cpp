#include "utils/lapack.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <span>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {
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
}  // namespace autoqc
