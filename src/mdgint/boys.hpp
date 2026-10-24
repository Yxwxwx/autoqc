#ifndef AUTOQC_MDGINT_SRC_BOYS_HPP
#define AUTOQC_MDGINT_SRC_BOYS_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifndef MDGINT_SIMD_WIDTH
#define MDGINT_SIMD_WIDTH 0
#endif
#if MDGINT_SIMD_WIDTH > 1
#include <immintrin.h>

#include "utils/simd.hpp"
#endif

namespace mdgint {

// Adapted from LibintX boys/chebyshev.h and math/interpolate/chebyshev.h,
// Copyright (C) 2020-2023 Andrey Asadchev and Edward F. Valeev.
// Commit dd5bb8b9536c913a; LGPL-3.0, see LibintX-LICENSE and LibintX-COPYING.
// Preserve native long-double nodes and full-pivot LU without an Eigen
// dependency.
struct BoysInterpolation {
  std::array<long double, 8> nodes;
  std::array<std::array<long double, 8>, 8> polynomial{}, lu{};
  std::array<int, 8> row_swaps{}, column_swaps{};
};
extern const BoysInterpolation kBoysInterpolation;

struct alignas(64) BoysPolynomial {
  std::array<double, 8> coefficients{};
};
inline long double BoysInterpolationSample(long double argument, int order) {
  long double denominator = order + .5L;
  long double term = std::exp(-argument) / (2 * denominator), sum = term,
              previous;
  do {
    previous = term;
    denominator += 1;
    term = previous * argument / denominator;
    sum += term;
  } while (term > sum * (static_cast<long double>(1e-16) / 10) ||
           previous < term);
  return sum;
}
// Share the immutable native coefficients across every ISA implementation.
extern const std::array<BoysPolynomial, 820 * 26> kBoys25;
template <int kMaximum>
inline std::vector<BoysPolynomial> MakeBoysInterpolationTable() {
  constexpr int limit = 117;
  std::vector<BoysPolynomial> values((static_cast<std::size_t>(limit) * 7 + 1) *
                                     (kMaximum + 1));
  for (int bin = 0; bin < limit * 7; ++bin) {
    std::array<std::array<double, 8>, kMaximum + 1> samples{};
    for (int k = 0; k < 8; ++k) {
      const long double x = (bin + .5L + kBoysInterpolation.nodes[k]) / 7;
      const long double exponential = std::exp(-x);
      long double value = BoysInterpolationSample(x, kMaximum);
      samples[kMaximum][k] = static_cast<double>(value);
      // Positive downward recurrence reuses one series for every order.
      for (int order = kMaximum; order > 0; --order) {
        value = (2 * x * value + exponential) / (2 * order - 1);
        samples[order - 1][k] = static_cast<double>(value);
      }
    }
    for (int order = 0; order <= kMaximum; ++order) {
      std::array<long double, 8> chebyshev{}, polynomial{};
      std::copy(samples[order].begin(), samples[order].end(),
                chebyshev.begin());
      for (int k = 0; k < 8; ++k) {
        std::swap(chebyshev[k], chebyshev[kBoysInterpolation.row_swaps[k]]);
      }
      for (int column = 0; column < 8; ++column) {
        for (int row = column + 1; row < 8; ++row) {
          chebyshev[row] -=
              chebyshev[column] * kBoysInterpolation.lu[row][column];
        }
      }
      for (int column = 7; column >= 0; --column) {
        chebyshev[column] /= kBoysInterpolation.lu[column][column];
        for (int row = 0; row < column; ++row) {
          chebyshev[row] -=
              chebyshev[column] * kBoysInterpolation.lu[row][column];
        }
      }
      for (int k = 7; k >= 0; --k) {
        std::swap(chebyshev[k], chebyshev[kBoysInterpolation.column_swaps[k]]);
      }
      for (int i = 0; i < 8; ++i) {
        for (int k = 0; k <= i; ++k) {
          polynomial[k] += chebyshev[i] * kBoysInterpolation.polynomial[i][k];
        }
      }
      for (int k = 0; k < 8; ++k) {
        values[bin * (kMaximum + 1) + order].coefficients[k] =
            static_cast<double>(polynomial[k]);
      }
    }
  }
  return values;
}
template <int kMaximum>
[[gnu::noinline]] inline const auto& BoysInterpolationTable() {
  if constexpr (kMaximum == 25) {
    return kBoys25;
  } else {
    static const auto kTable = MakeBoysInterpolationTable<kMaximum>();
    return kTable;
  }
}
template <int kMaximum>
inline void ChebyshevBoys(double argument, std::span<double> result,
                          const BoysPolynomial* table) {
  constexpr int segments = 117 * 7;
  const double scaled = argument * 7.;
  if (scaled >= segments) {
    const double inverse = 1 / argument;
    result[0] = 0.88622692545275801365 * std::sqrt(inverse);
    for (int n = 1; n < static_cast<int>(result.size()); ++n) {
      result[n] = result[n - 1] * (n - .5) * inverse;
    }
    return;
  }
  const int bin = static_cast<int>(scaled);
  const double x = std::fma(argument, 7., -(bin + .5));
  const auto* row = table + static_cast<std::ptrdiff_t>(bin) * (kMaximum + 1);
  std::array<std::array<double, 2>, kMaximum + 1> sums{};
  double power = 1;
  for (int k = 0; k < 8; k += 2) {
    for (int n = 0; n < static_cast<int>(result.size()); ++n) {
      sums[n][0] += row[n].coefficients[k] * power;
      sums[n][1] += row[n].coefficients[k + 1] * power;
    }
    power *= x * x;
  }
  for (int n = 0; n < static_cast<int>(result.size()); ++n) {
    result[n] = sums[n][0] + x * sums[n][1];
  }
}

template <int kMaximum>
inline void ChebyshevBoys(double argument, std::span<double> result) {
  ChebyshevBoys<kMaximum>(argument, result,
                          BoysInterpolationTable<kMaximum>().data());
}

template <typename Real>
inline void Boys(std::span<Real> result, Real argument, Real tolerance) {
  assert(!result.empty());
  const int maximum = static_cast<int>(result.size()) - 1;
  if constexpr (std::is_same_v<Real, double>) {
    if (maximum <= 8) {
      ChebyshevBoys<8>(argument, result);
    } else if (maximum <= 12) {
      ChebyshevBoys<12>(argument, result);
    } else if (maximum <= 25) {
      ChebyshevBoys<25>(argument, result);
    } else {
      ChebyshevBoys<28>(argument, result);
    }
    return;
  }
  if (argument == 0) {
    for (int n = 0; n <= maximum; ++n) {
      result[n] = Real(1) / (2 * n + 1);
    }
  } else if (argument < std::max(Real(40), Real(maximum + 10))) {
    const Real scale = std::exp(-argument);
    Real term = Real(1) / (2 * maximum + 1), sum = term;
    for (int k = 1; k < 1000; ++k) {
      term *= 2 * argument / (2 * maximum + 2 * k + 1);
      sum += term;
      const Real ratio = 2 * argument / (2 * maximum + 2 * k + 3);
      if (ratio < 1 && term * ratio <= tolerance * sum * (1 - ratio)) {
        break;
      }
      if (k == 999) {
        throw std::runtime_error("Boys series did not converge");
      }
    }
    // The positive series bounds its remaining tail; downward recurrence is
    // stable here.
    result[maximum] = scale * sum;
    for (int n = maximum - 1; n >= 0; --n) {
      result[n] = (2 * argument * result[n + 1] + scale) / (2 * n + 1);
    }
  } else {
    result[0] = Real(0.5) * std::sqrt(std::numbers::pi_v<Real> / argument) *
                std::erf(std::sqrt(argument));
    const Real exponential = std::exp(-argument);
    for (int n = 0; n < maximum; ++n) {
      result[n + 1] = ((2 * n + 1) * result[n] - exponential) / (2 * argument);
    }
  }
}

#if MDGINT_SIMD_WIDTH > 1
template <int kWidth>
struct QuartetPacket {
  static_assert(kWidth == 4 || kWidth == 8);
  using Arch = std::conditional_t<kWidth == 4, xsimd::fma3<xsimd::avx2>,
                                  xsimd::avx512dq>;
  using Vector = autoqc::SimdBatch<double, Arch>;
  Vector value{0.};
  [[gnu::always_inline]] double operator[](int lane) const {
    return value.get(lane);
  }
};

// LibintX uses paired AVX2 loads even when the integral packet has eight lanes.
template <int kWidth, int kOrder, int kMaximum = (kOrder <= 25 ? 25 : 28)>
[[gnu::always_inline]] inline void QuartetBoys(
    const QuartetPacket<kWidth>& argument, [[maybe_unused]] double tolerance,
    std::array<QuartetPacket<kWidth>, kOrder + 1>& result,
    const BoysPolynomial* table) {
  static_assert(kOrder <= kMaximum && kWidth % 4 == 0);
  constexpr int segments = 117 * 7;
  using Vector = typename QuartetPacket<kWidth>::Vector;
  const Vector scaled = argument.value * 7.;
  const auto asymptotic = scaled >= Vector(segments);
  static_assert(sizeof(QuartetPacket<kWidth>) == sizeof(Vector) &&
                sizeof(Vector) == kWidth * sizeof(double));
  static_assert(std::is_standard_layout_v<QuartetPacket<kWidth>>);
  if (xsimd::any(asymptotic)) {
    // A separate positive bound keeps inactive division safe after select
    // folding.
    const Vector inverse = xsimd::select(asymptotic, Vector(1.), Vector(0.)) /
                           xsimd::max(argument.value, Vector(1.));
    Vector value = 0.88622692545275801365 * xsimd::sqrt(inverse);
    result[0].value = value;
    for (int n = 1; n <= kOrder; ++n) {
      value = value * (n - .5) * inverse;
      result[n].value = value;
    }
    if (xsimd::all(asymptotic)) {
      return;
    }
  } else {
    for (auto& entry : result) {
      entry.value = Vector(0.);
    }
  }
  std::array<int, kWidth> indices{};
  std::array<double, kWidth> x{};
  // SLP can evaluate conversions from skipped lanes; keep their input finite.
  const Vector interpolation_scaled = xsimd::min(scaled, Vector(segments));
  const Vector interpolation_argument =
      xsimd::min(argument.value, Vector(117.));
  for (int lane = 0; lane < kWidth; ++lane) {
    if (asymptotic.get(lane)) {
      continue;
    }
    const int bin = int(interpolation_scaled.get(lane));
    indices[lane] = bin * (kMaximum + 1);
    x[lane] =
        std::fma(double(interpolation_argument.get(lane)), 7., -(bin + .5));
  }
  __m256d combined[kWidth / 2][kOrder + 1]{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
  for (int lane = 0; lane < kWidth; lane += 2) {
    if (asymptotic.get(lane) && asymptotic.get(lane + 1)) {
      continue;
    }
    const double x0 = x[lane] * x[lane], x1 = x[lane + 1] * x[lane + 1];
    const __m256d even = _mm256_setr_pd(1., 1., x0, x1);
    const __m256d odd =
        even * _mm256_setr_pd(x[lane], x[lane + 1], x[lane], x[lane + 1]);
    for (int n = 0; n <= kOrder; ++n) {
      const auto* a = table[indices[lane] + n].coefficients.data();
      const auto* b = table[indices[lane + 1] + n].coefficients.data();
      const __m256d first =
          _mm256_load_pd(a) + _mm256_load_pd(a + 4) * _mm256_set1_pd(x0 * x0);
      const __m256d second =
          _mm256_load_pd(b) + _mm256_load_pd(b + 4) * _mm256_set1_pd(x1 * x1);
      combined[lane / 2][n] = even * _mm256_unpacklo_pd(first, second) +
                              odd * _mm256_unpackhi_pd(first, second);
    }
  }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
  for (int n = 0; n <= kOrder; ++n) {
    alignas(64) std::array<double, kWidth> values;
    for (int lane = 0; lane < kWidth; lane += 4) {
      const auto a = combined[lane / 2][n], b = combined[lane / 2 + 1][n];
      const auto value =
          _mm256_permute2f128_pd(a, b, 0x21) + _mm256_blend_pd(a, b, 0b1100);
      _mm256_store_pd(values.data() + lane, value);
    }
    result[n].value += xsimd::select(asymptotic, Vector(0.),
                                     Vector::load_aligned(values.data()));
  }
}

template <int kWidth, int kOrder, int kMaximum = (kOrder <= 25 ? 25 : 28)>
[[gnu::always_inline]] inline void QuartetBoys(
    const QuartetPacket<kWidth>& argument, double tolerance,
    std::array<QuartetPacket<kWidth>, kOrder + 1>& result) {
  QuartetBoys<kWidth, kOrder, kMaximum>(
      argument, tolerance, result, BoysInterpolationTable<kMaximum>().data());
}

#endif

}  // namespace mdgint

#endif
