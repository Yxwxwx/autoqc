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
#include "utils/cast.hpp"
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
          i == j ? LapackTestValue<T>(as<double>(3 + i),
                                      std::numeric_limits<double>::quiet_NaN())
                 : LapackTestValue<T>(.2 * as<double>(i + j + 1),
                                      .3 * as<double>(i - j));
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
        a.At({i, j}) =
            LapackTestValue<T>(as<double>((i * 3 + j * 2) % 7) + .3,
                               as<double>(i + 1) * .2 - as<double>(j) * .4);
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

#else
TEST(Lapack, DisabledProviderIsExplicit) {
  EXPECT_THROW(EighWorkspace<double>(2), ArrayError);
  EXPECT_THROW(SvdWorkspace<std::complex<double>>(2, 3), ArrayError);
}
#endif

#ifndef AUTOQC_USE_ZQUATEV

#else

TEST(Lapack, KramersGeneralizedComplexMetricAndKnownSpectrum) {
  using Complex = std::complex<double>;
  constexpr std::size_t kDimension = 6, kHalf = 3;
  std::array<Complex, 36> transform{}, h{}, s{}, result{};
  const std::array<double, 3> expected{-.8, .2, 1.4};
  std::array<double, 3> eigen{};
  // General, nonunitary self-dual L; S=L†L, H=L† diag(e,e) L.
  for (std::size_t i = 0; i < kHalf; ++i) {
    for (std::size_t j = 0; j < kHalf; ++j) {
      const Complex a(2 * as<double>(i == j) + .05 * as<double>(i + j),
                      .02 * as<double>(i + j + 1));
      const Complex b(.03 * as<double>(i + 1), -.04 * as<double>(j + 1));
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
      whitening_defect =
          std::max(whitening_defect, std::abs(gram - as<double>(i == j)));
    }
  }
  EXPECT_LT(whitening_defect, 1e-12);
  auto invalid = h;
  invalid.back() += 1.;
  EXPECT_THROW(KramersCheckHermitian({invalid, {6, 6}}, 1e-12, 2), ArrayError);
  invalid.back() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(KramersCheckHermitian({invalid, {6, 6}}, 1e-12, 2), ArrayError);
  EXPECT_THROW(KramersCheckHermitian({h, {6, 6}}, 1e-12, 0), ArrayError);
  // Each component of the time-reversal defect fits, its norm exceeds 1e-12.
  const Complex b{4e-13, 4e-13};
  const std::array<Complex, 4> pair{1., b, std::conj(b), 1.};
  EXPECT_THROW(KramersCheckHermitian({pair, {2, 2}}, 1e-12, 2), ArrayError);
  EXPECT_NO_THROW(KramersCheckHermitian({pair, {2, 2}}, 1.2e-12, 2));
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
                              {reduced_vectors, {6, 6}}, metric_space.Get(),
                              kMaxAllocation,
                              512 * std::numeric_limits<double>::epsilon(),
                              shift == 0 ? 1 : 2),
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
        metric_defect =
            std::max(metric_defect, std::abs(gram - as<double>(i == j)));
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

#endif
}  // namespace autoqc
