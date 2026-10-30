#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#if MDGINT_SIMD_WIDTH > 1
#include <stdexcept>

#include "utils/simd.hpp"
#endif

#include "boys.hpp"
#include "core.hpp"
#include "gto.hpp"
#include "mdgint.hpp"

namespace mdgint {

// One-electron MD kernels adapted from LibintX ao/md/md2.cc, dd5bb8b9536c913a.
// Copyright (C) 2020-2023 Andrey Asadchev and Edward F. Valeev.
// LGPL-3.0; see LibintX-LICENSE and LibintX-COPYING.

template <int kOrder, typename Real = double>
[[gnu::always_inline]] static inline std::array<Real, HermiteCount(kOrder)>
FixedNuclearRInline(
    Real exponent, const Vec3& origin, const std::array<Real, 3>& shift,
    std::span<const Nucleus> nuclei, double tolerance
#if MDGINT_SIMD_WIDTH > 1
    ,
    [[maybe_unused]] std::span<const NuclearPacket> packed_nuclei = {}
#endif
) {
  std::array<Real, HermiteCount(kOrder)> result{};
  constexpr int maximum = kOrder <= 8 ? 8 : 12;
  [[maybe_unused]] const auto* boys_table =
      std::is_same_v<Real, double> ? BoysInterpolationTable<maximum>().data()
                                   : nullptr;
#if MDGINT_SIMD_WIDTH > 1
  if constexpr (std::is_same_v<Real, double>) {
    constexpr int width = MDGINT_SIMD_WIDTH;
    using Packet = QuartetPacket<width>;
    using Vector = typename Packet::Vector;
    std::array<Vector, HermiteCount(kOrder)> accumulated{};
    for (std::size_t start = 0; start < nuclei.size(); start += width) {
      std::array<Vector, 3> delta;
      Packet charge;
      if (!packed_nuclei.empty()) {
        const auto& packet = packed_nuclei[start / width];
        for (int axis = 0; axis < 3; ++axis) {
          delta[axis] =
              (Vector(origin[axis]) - packet.center[axis]) + shift[axis];
        }
        charge.value = packet.charge;
      } else {
        for (int axis = 0; axis < 3; ++axis) {
          delta[axis] = autoqc::SimdGenerate<Vector>([&](auto lane) {
            const auto& nucleus =
                nuclei[std::min(start + lane, nuclei.size() - 1)];
            return (origin[axis] - nucleus.center[axis]) + shift[axis];
          });
        }
        charge.value = autoqc::SimdGenerate<Vector>([&](auto lane) {
          return start + lane < nuclei.size() ? nuclei[start + lane].charge
                                              : 0.;
        });
      }
      Packet argument;
      argument.value = exponent * (delta[0] * delta[0] + delta[1] * delta[1] +
                                   delta[2] * delta[2]);
      std::array<Packet, kOrder + 1> boys;
      QuartetBoys<width, kOrder, maximum>(argument, tolerance, boys,
                                          boys_table);
      std::array<Vector, kOrder + 1> radial;
      double power = 1.;
      for (int n = 0; n <= kOrder; ++n) {
        radial[n] = power * boys[n].value;
        power *= -2 * exponent;
      }
      const auto emit = [&](auto state) {
        accumulated[HermiteIndex(decltype(state)::kPowers)] +=
            -charge.value * state.value;
      };
      VisitRStates<kOrder>(emit, delta, radial,
                           std::make_index_sequence<kOrder + 1>{});
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
      for (int lane = 0; lane < width; ++lane) {
        result[i] += accumulated[i].get(lane);
      }
    }
  } else
#endif
  {
    const Real radial_tolerance =
        std::is_same_v<Real, double>
            ? Real(tolerance)
            : std::min(Real(tolerance),
                       4 * std::numeric_limits<Real>::epsilon());
    for (const auto& nucleus : nuclei) {
      if (nucleus.charge == 0.) {
        continue;
      }
      std::array<Real, 3> delta;
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] =
            (Real(origin[axis]) - Real(nucleus.center[axis])) + shift[axis];
      }
      std::array<Real, kOrder + 1> radial;
      const Real argument =
          exponent *
          (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
      if constexpr (std::is_same_v<Real, double>) {
        ChebyshevBoys<maximum>(argument, std::span<double>(radial), boys_table);
      } else {
        Boys(std::span<Real>(radial), argument, radial_tolerance);
      }
      Real power = 1;
      for (int n = 0; n <= kOrder; ++n) {
        radial[n] *= power;
        power *= -2 * exponent;
      }
      const auto emit = [&](auto state) {
        result[HermiteIndex(decltype(state)::kPowers)] +=
            -Real(nucleus.charge) * state.value;
      };
      VisitRStates<kOrder>(emit, delta, radial,
                           std::make_index_sequence<kOrder + 1>{});
    }
  }
  return result;
}

template <int kOrder, typename Real = double>
static std::array<Real, HermiteCount(kOrder)> FixedNuclearR(
    Real exponent, const Vec3& origin, const std::array<Real, 3>& shift,
    std::span<const Nucleus> nuclei, double tolerance
#if MDGINT_SIMD_WIDTH > 1
    ,
    std::span<const NuclearPacket> packed_nuclei = {}
#endif
) {
  return FixedNuclearRInline<kOrder>(exponent, origin, shift, nuclei, tolerance
#if MDGINT_SIMD_WIDTH > 1
                                     ,
                                     packed_nuclei
#endif
  );
}

template <int kA, int kB, typename Output = double>
static void FixedNuclearPrimitive(
    Output alpha, const Vec3& center_a, Output beta, const Vec3& center_b,
    std::span<const Nucleus> nuclei, Output coefficient, double tolerance,
    Output* cartesian
#if MDGINT_SIMD_WIDTH > 1
    ,
    std::span<const NuclearPacket> packed_nuclei = {}
#endif
) {
  constexpr int na = (kA + 1) * (kA + 2) / 2, nb = (kB + 1) * (kB + 2) / 2;
  const Output exponent = alpha + beta;
  std::array<Output, 3> difference, center;
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = Output(center_a[axis]) - Output(center_b[axis]);
    center[axis] = -(beta / exponent) * difference[axis];
  }
  const auto nuclear = [&] {
    if constexpr (kA + kB <= 4) {
      return FixedNuclearRInline<kA + kB>(exponent, center_a, center, nuclei,
                                          tolerance
#if MDGINT_SIMD_WIDTH > 1
                                          ,
                                          packed_nuclei
#endif
      );
    } else {
      return FixedNuclearR<kA + kB>(exponent, center_a, center, nuclei,
                                    tolerance
#if MDGINT_SIMD_WIDTH > 1
                                    ,
                                    packed_nuclei
#endif
      );
    }
  }();
  coefficient *= 2 * std::numbers::pi_v<Output> / exponent;
  const PairHermite<Output, kA, kB> hermite(alpha, beta, difference);
  const auto row = [&]<std::size_t kI>() {
    constexpr auto a = kAngularPowers[HermiteCount(kA - 1) + kI / nb];
    constexpr auto b = kAngularPowers[HermiteCount(kB - 1) + kI % nb];
    constexpr int px = a[0] + b[0], py = a[1] + b[1], pz = a[2] + b[2];
    const auto* ex = hermite.Axis(0, a[0], b[0]);
    const auto* ey = hermite.Axis(1, a[1], b[1]);
    const auto* ez = hermite.Axis(2, a[2], b[2]);
    Output sum = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
    for (int z = 0; z <= pz; ++z) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
      for (int y = 0; y <= py; ++y) {
        const Output yz = ey[y] * ez[z];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
        for (int x = 0; x <= px; ++x) {
          sum += nuclear[HermiteIndex({x, y, z})] * ex[x] * yz;
        }
      }
    }
    cartesian[kI] += coefficient * sum;
  };
  [&]<std::size_t... kJ>(std::index_sequence<kJ...>) {
    const auto column = [&](auto j) {
      [&]<std::size_t... kI>(std::index_sequence<kI...>) {
        (row.template operator()<kI * nb + decltype(j)::value>(), ...);
      }(std::make_index_sequence<na>{});
    };
    (column(std::integral_constant<std::size_t, kJ>{}), ...);
  }(std::make_index_sequence<nb>{});
}

template <int kA, int kB, typename Real = double>
static void FixedCartesianToPure(const Real* cartesian, int cartesian_stride,
                                 Real* output, int output_stride) {
  constexpr int ca = (kA + 1) * (kA + 2) / 2, cb = (kB + 1) * (kB + 2) / 2;
  constexpr int sa = 2 * kA + 1, sb = 2 * kB + 1;
  std::array<std::array<Real, sa>, cb> intermediate{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
  for (int m = 0; m < sa; ++m) {
    std::array<Real, cb> column{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
    for (int a = 0; a < ca; ++a) {
      const double coefficient =
          kNativePureCoefficients<kA>[a * sa + NativeOrbitalIndex<true>(m, sa)];
      if (coefficient == 0.) {
        continue;
      }
      for (int b = 0; b < cb; ++b) {
        column[b] += coefficient * cartesian[a * cartesian_stride + b];
      }
    }
    for (int b = 0; b < cb; ++b) {
      intermediate[b][m] = column[b];
    }
  }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
  for (int m = 0; m < sb; ++m) {
    std::array<Real, sa> column{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
    for (int b = 0; b < cb; ++b) {
      const double coefficient =
          kNativePureCoefficients<kB>[b * sb + NativeOrbitalIndex<true>(m, sb)];
      if (coefficient == 0.) {
        continue;
      }
      for (int a = 0; a < sa; ++a) {
        column[a] += coefficient * intermediate[b][a];
      }
    }
    for (int a = 0; a < sa; ++a) {
      output[a * output_stride + m] = column[a];
    }
  }
}

// Adapted from LibintX ao/md/md2.cc, commit dd5bb8b9536c913a.
// Copyright (C) 2020-2023 Andrey Asadchev and Edward F. Valeev.
// LGPL-3.0; see LibintX-LICENSE and LibintX-COPYING.
template <int kA, int kB, Operator kOp, typename Real>
static void FixedMetricPrimitive(Real alpha, Real beta,
                                 const std::array<Real, 3>& difference,
                                 Real coefficient, Real* cartesian) {
  static_assert(kOp == Operator::Overlap || kOp == Operator::Kinetic);
  constexpr int na = (kA + 1) * (kA + 2) / 2, nb = (kB + 1) * (kB + 2) / 2;
  constexpr int extra = kOp == Operator::Kinetic ? 2 : 0;
  constexpr bool transpose = kOp == Operator::Kinetic && kB > kA;
  constexpr int left = transpose ? kB : kA, right = transpose ? kA : kB;
  constexpr int right_count = transpose ? na : nb;
  std::array<Real, 3> shift = difference;
  if constexpr (transpose) {
    for (auto& value : shift) {
      value = -value;
    }
  }
  const PairHermite<Real, left, right + extra, 0> hermite(
      transpose ? beta : alpha, transpose ? alpha : beta, shift);
  const Real pi = [] {
    if constexpr (std::is_floating_point_v<Real>) {
      return std::numbers::pi_v<Real>;
    } else {
      return Real(std::numbers::pi);
    }
  }();
  const Real scale = pi / (alpha + beta);
  using std::sqrt;
  coefficient *= scale * sqrt(scale);
  constexpr int left_count = (left + 1) * (left + 2) / 2;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
  for (int i = 0; i < left_count; ++i) {
    const auto a = kAngularPowers[HermiteCount(left - 1) + i];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
    for (int j = 0; j < right_count; ++j) {
      const auto b = kAngularPowers[HermiteCount(right - 1) + j];
      const Real x = hermite.Axis(0, a[0], b[0])[0];
      const Real y = hermite.Axis(1, a[1], b[1])[0];
      const Real z = hermite.Axis(2, a[2], b[2])[0];
      Real value = x * y * z;
      if constexpr (kOp == Operator::Kinetic) {
        const Real ket_exponent = transpose ? alpha : beta;
        const Real raised = hermite.Axis(0, a[0], b[0] + 2)[0] * y * z +
                            x * hermite.Axis(1, a[1], b[1] + 2)[0] * z +
                            x * y * hermite.Axis(2, a[2], b[2] + 2)[0];
        Real lowered = 0;
        const int lx = b[0] * (b[0] - 1), ly = b[1] * (b[1] - 1),
                  lz = b[2] * (b[2] - 1);
        if (lx) {
          lowered += lx * hermite.Axis(0, a[0], b[0] - 2)[0] * y * z;
        }
        if (ly) {
          lowered += ly * x * hermite.Axis(1, a[1], b[1] - 2)[0] * z;
        }
        if (lz) {
          lowered += lz * x * y * hermite.Axis(2, a[2], b[2] - 2)[0];
        }
        value = ket_exponent * (2 * right + 3) * value -
                2 * ket_exponent * ket_exponent * raised - Real(.5) * lowered;
      }
      const int index = transpose ? j * nb + i : i * nb + j;
      cartesian[index] += coefficient * value;
    }
  }
}

#if MDGINT_SIMD_WIDTH > 1
template <int kA, int kB, Operator kOp>
static std::vector<double> FixedMetricPacket(const Shell& a, const Shell& b,
                                             Representation representation) {
  static_assert(kOp == Operator::Overlap || kOp == Operator::Kinetic);
  using Vector = typename QuartetPacket<MDGINT_SIMD_WIDTH>::Vector;
  constexpr int na = (kA + 1) * (kA + 2) / 2, nb = (kB + 1) * (kB + 2) / 2;
  constexpr int width = Vector::size;
  std::array<double, static_cast<std::size_t>(na) * nb> cartesian{};
  std::array<Vector, 3> difference;
  double distance = 0.;
  for (int axis = 0; axis < 3; ++axis) {
    const double delta = a.center[axis] - b.center[axis];
    difference[axis] = Vector(delta);
    distance += delta * delta;
  }
  const bool pure = representation == Representation::Spherical;
  const double norm_a =
      pure ? std::sqrt((2 * kA + 1) / (4 * std::numbers::pi)) : 1.;
  const double norm_b =
      pure ? std::sqrt((2 * kB + 1) / (4 * std::numbers::pi)) : 1.;
  if (a.exponents.size() >
      std::numeric_limits<std::size_t>::max() / b.exponents.size()) {
    throw std::length_error("Primitive pair count exceeds size_t");
  }
  const auto count = a.exponents.size() * b.exponents.size();
  for (std::size_t consumed = 0; consumed < count;) {
    const auto begin = consumed;
    const int active =
        static_cast<int>(std::min<std::size_t>(width, count - begin));
    consumed += active;
    std::array<double, width> alpha, beta, coefficient;
    for (int lane = 0; lane < width; ++lane) {
      const auto index = begin + std::min(lane, active - 1);
      const auto ia = index / b.exponents.size(),
                 ib = index % b.exponents.size();
      alpha[lane] = a.exponents[ia];
      beta[lane] = b.exponents[ib];
      const double amplitude = std::exp(-alpha[lane] * beta[lane] /
                                        (alpha[lane] + beta[lane]) * distance);
      const double ci = norm_a * a.coefficients[ia],
                   cj = norm_b * b.coefficients[ib];
      coefficient[lane] = lane < active ? amplitude * ci * cj : 0.;
    }
    const Vector weight = Vector::load_unaligned(coefficient.data());
    const auto inactive = xsimd::abs(weight) <= Vector(0.);
    if (xsimd::all(inactive)) {
      continue;
    }
    // Zero-weight lanes must remain finite before reduction.
    const Vector alpha_values = xsimd::select(
        inactive, Vector(1.), Vector::load_unaligned(alpha.data()));
    const Vector beta_values = xsimd::select(
        inactive, Vector(1.), Vector::load_unaligned(beta.data()));
    auto displacement = difference;
    for (auto& axis : displacement) {
      axis = xsimd::select(inactive, Vector(0.), axis);
    }
    std::array<Vector, static_cast<std::size_t>(na) * nb> packed{};
    FixedMetricPrimitive<kA, kB, kOp>(alpha_values, beta_values, displacement,
                                      weight, packed.data());
    // Preserve primitive order across packets before the spherical transform.
    for (int i = 0; i < na * nb; ++i) {
      for (int lane = 0; lane < active; ++lane) {
        cartesian[i] += packed[i].get(lane);
      }
    }
  }
  if (!pure) {
    return {cartesian.begin(), cartesian.end()};
  }
  constexpr int sa = 2 * kA + 1, sb = 2 * kB + 1;
  std::vector<double> output(static_cast<std::size_t>(sa) * sb);
  FixedCartesianToPure<kA, kB>(cartesian.data(), nb, output.data(), sb);
  return output;
}
#endif

template <int kL, typename Real>
static std::array<Real, HermiteCount(kL)> ScaledMonomials(
    const std::array<Real, 3>& shift, Real coefficient) {
  std::array<Real, HermiteCount(kL)> values;
  values[0] = coefficient;
  // Carry the amplitude through the dependency tree before tiny coordinate
  // products.
  NativeForEach<HermiteCount(kL) - 1>([&](auto i) {
    constexpr auto step = NativeRRecurrence<kL>::kTable[i + 1];
    values[i + 1] = values[step.idx1] * shift[step.axis];
  });
  return values;
}

template <int kL, typename Real, int kLow = 0>
static std::vector<Real> SolidMetric(Operator op, const Shell& a,
                                     const Shell& b) {
  constexpr int ns = 2 * kL + 1, nc = (kL + 1) * (kL + 2) / 2;
  static_assert(kLow == 0 || kLow == 1);
  const bool left = kLow ? a.angular > b.angular : a.angular != 0;
  const int stride = left ? b.contractions : 1;
  std::vector<Real> output(static_cast<std::size_t>(a.contractions) *
                           b.contractions * ns * (2 * kLow + 1));
  std::array<Real, 3> difference;
  Real distance = 0;
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = Real(a.center[axis]) - Real(b.center[axis]);
    distance += difference[axis] * difference[axis];
  }
  const Real norm_a =
      std::sqrt((2 * a.angular + 1) / (4 * std::numbers::pi_v<Real>));
  const Real norm_b =
      std::sqrt((2 * b.angular + 1) / (4 * std::numbers::pi_v<Real>));
  for (std::size_t ia = 0; ia < a.exponents.size(); ++ia) {
    for (std::size_t ib = 0; ib < b.exponents.size(); ++ib) {
      const Real alpha = a.exponents[ia], beta = b.exponents[ib],
                 exponent = alpha + beta;
      const Real reduced = alpha * beta / exponent;
      const Real amplitude = std::exp(-reduced * distance);
      const Real scale = std::numbers::pi_v<Real> / exponent;
      const Real volume = scale * std::sqrt(scale);
      std::array<Real, 3> shift{};
      if constexpr (kL != 0) {
        for (int axis = 0; axis < 3; ++axis) {
          shift[axis] = (left ? -beta : alpha) / exponent * difference[axis];
        }
      }
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          const Real ci = norm_a * a.coefficients[ca * a.exponents.size() + ia];
          const Real cj = norm_b * b.coefficients[cb * b.exponents.size() + ib];
          Real coefficient = amplitude * ci * cj;
          if (coefficient == 0) {
            continue;
          }
          coefficient *= volume;
          if (op == Operator::Kinetic) {
            coefficient *= reduced * ((2 * kL + 3) - 2 * reduced * distance);
          }
          // Gaussian averaging leaves a harmonic polynomial unchanged.
          const auto monomials = ScaledMonomials<kL>(shift, coefficient);
          if constexpr (kLow == 1) {
            assert(op == Operator::Overlap);
            std::array<Real, 3> other_shift;
            for (int axis = 0; axis < 3; ++axis) {
              other_shift[axis] =
                  (left ? alpha : -beta) / exponent * difference[axis];
            }
            const Real covariance = Real(.5) / exponent;
            NativeForEach<ns>([&](auto m) {
              std::array<Real, 3> values{};
              NativeForEach<nc>([&](auto c) {
                constexpr auto powers =
                    kAngularPowers[HermiteCount(kL - 1) + c];
                constexpr Real weight = NativePureCoefficient<Real>(
                    kL, NativeOrbitalIndex<true>(m, ns) - kL, powers);
                if constexpr (weight != 0) {
                  NativeForEach<3>([&](auto axis) {
                    Real value =
                        other_shift[axis] * monomials[HermiteCount(kL - 1) + c];
                    if constexpr (powers[axis] > 0) {
                      constexpr auto lower = [=] {
                        auto p = powers;
                        --p[axis];
                        return p;
                      }();
                      value += covariance * Real(powers[axis]) *
                               monomials[HermiteIndex(lower)];
                    }
                    values[axis] += weight * value;
                  });
                }
              });
              for (int axis = 0; axis < 3; ++axis) {
                const int row = left ? ca * ns + m : ca * 3 + axis;
                const int cols = b.contractions * (left ? 3 : ns);
                const int col = left ? cb * 3 + axis : cb * ns + m;
                output[row * cols + col] += values[axis];
              }
            });
            continue;
          }
          const int block = left ? ca * ns * b.contractions + cb
                                 : (ca * b.contractions + cb) * ns;
          NativeForEach<ns>([&](auto m) {
            Real value = 0;
            NativeForEach<nc>([&](auto c) {
              constexpr auto powers = kAngularPowers[HermiteCount(kL - 1) + c];
              constexpr Real weight = NativePureCoefficient<Real>(
                  kL, NativeOrbitalIndex<true>(m, ns) - kL, powers);
              if constexpr (weight != 0) {
                value += weight * monomials[HermiteCount(kL - 1) + c];
              }
            });
            output[block + m * stride] += value;
          });
        }
      }
    }
  }
  return output;
}

template <Powers kC, int kAxis = -1, typename Real, std::size_t kNP,
          std::size_t kNM>
static Real NuclearMomentDot(const std::array<Real, kNP>& polynomial,
                             const std::array<Real, kNM>& moment) {
  static_assert(kNP >= HermiteCount(kC[0] + kC[1] + kC[2]));
  static_assert(kNM >= HermiteCount(kC[0] + kC[1] + kC[2] + (kAxis >= 0)));
  static constexpr auto kBinomial = [](int n, int k) consteval {
    int value = 1;
    for (int i = 1; i <= k; ++i) {
      value = value * (n - i + 1) / i;
    }
    return value;
  };
  Real value = 0;
  NativeForEach<kC[0] + 1>([&](auto x) {
    NativeForEach<kC[1] + 1>([&](auto y) {
      NativeForEach<kC[2] + 1>([&](auto z) {
        constexpr Powers remaining{kC[0] - x, kC[1] - y, kC[2] - z};
        constexpr Powers powers = [=] {
          Powers p{x, y, z};
          if constexpr (kAxis >= 0) {
            ++p[kAxis];
          }
          return p;
        }();
        constexpr int weight =
            kBinomial(kC[0], x) * kBinomial(kC[1], y) * kBinomial(kC[2], z);
        value += Real(weight) * polynomial[HermiteIndex(remaining)] *
                 moment[HermiteIndex(powers)];
      });
    });
  });
  return value;
}

template <int kOrder, typename Real>
static auto AsymptoticNuclearMonomials(const std::array<Real, 3>& direction,
                                       Real coefficient) {
  std::array<Real, HermiteCount(kOrder)> result;
  result[0] = coefficient;
  // F_n/F_(n-1)=(n-1/2)/T in the existing Boys asymptotic domain.
  NativeForEach<HermiteCount(kOrder) - 1>([&](auto i) {
    constexpr auto c = kAngularPowers[i + 1];
    constexpr auto step = NativeRRecurrence<kOrder>::kTable[i + 1];
    result[i + 1] = result[step.idx1] * direction[step.axis] *
                    Real(c[0] + c[1] + c[2] - .5);
  });
  return result;
}

template <int kL, int kLow, typename Real>
static auto PureNuclearMoments(Real exponent, const Vec3& origin,
                               const std::array<Real, 3>& shift,
                               std::span<const Nucleus> nuclei, double tolerance
#if MDGINT_SIMD_WIDTH > 1
                               ,
                               std::span<const NuclearPacket> packed_nuclei
#endif
) {
  constexpr int order = kL + kLow, count = HermiteCount(order);
  constexpr int derivative_count = kLow ? HermiteCount(kL - 1) : 0;
  std::pair<std::array<Real, count>, std::array<Real, derivative_count>>
      result{};
#if MDGINT_SIMD_WIDTH > 1
  if constexpr (std::is_same_v<Real, double>) {
    constexpr int width = MDGINT_SIMD_WIDTH;
    using Packet = QuartetPacket<width>;
    using Vector = typename Packet::Vector;
    std::pair<std::array<Vector, count>, std::array<Vector, derivative_count>>
        accumulated{};
    const auto* table = BoysInterpolationTable<8>().data();
    for (const auto& packet : packed_nuclei) {
      std::array<Vector, 3> delta;
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] =
            (packet.center[axis] - Vector(origin[axis])) - shift[axis];
      }
      Packet argument;
      argument.value = exponent * (delta[0] * delta[0] + delta[1] * delta[1] +
                                   delta[2] * delta[2]);
      std::array<Packet, order + 1> boys;
      QuartetBoys<width, order, 8>(argument, tolerance, boys, table);
      const auto far = (argument.value >= Vector(117.));
      if (xsimd::any(far)) [[unlikely]] {
        std::array<Vector, 3> regular_delta = delta, direction;
        const Vector safe_argument = xsimd::max(argument.value, Vector(1.));
        for (int axis = 0; axis < 3; ++axis) {
          direction[axis] = delta[axis] / safe_argument;
          direction[axis] = xsimd::select(far, direction[axis], Vector(0.));
          regular_delta[axis] =
              xsimd::select(far, Vector(0.), regular_delta[axis]);
        }
        const auto regular =
            ScaledMonomials<order>(regular_delta, -packet.charge);
        const auto asymptotic = AsymptoticNuclearMonomials<order>(
            direction, -packet.charge * boys[0].value);
        NativeForEach<count>([&](auto i) {
          constexpr auto c = kAngularPowers[i];
          constexpr int n = c[0] + c[1] + c[2];
          Vector value = regular[i] * boys[n].value;
          value = xsimd::select(far, asymptotic[i], value);
          accumulated.first[i] += value;
          if constexpr (kLow && n < kL) {
            Vector difference =
                regular[i] * (boys[n].value - boys[n + 1].value);
            difference = xsimd::select(
                far, asymptotic[i] * (1. - (n + .5) / safe_argument),
                difference);
            accumulated.second[i] += difference;
          }
        });
        continue;
      }
      std::array<Vector, count> monomials;
      NativeForEach<count>([&](auto i) {
        if constexpr (i == 0) {
          monomials[i] = -packet.charge;
        } else {
          constexpr auto step = NativeRRecurrence<order>::kTable[i];
          monomials[i] = monomials[step.idx1] * delta[step.axis];
        }
        constexpr auto c = kAngularPowers[i];
        constexpr int n = c[0] + c[1] + c[2];
        accumulated.first[i] += monomials[i] * boys[n].value;
        if constexpr (kLow && n < kL) {
          accumulated.second[i] +=
              monomials[i] * (boys[n].value - boys[n + 1].value);
        }
      });
    }
    for (int i = 0; i < count; ++i) {
      for (int lane = 0; lane < width; ++lane) {
        result.first[i] += accumulated.first[i].get(lane);
      }
    }
    for (int i = 0; i < derivative_count; ++i) {
      for (int lane = 0; lane < width; ++lane) {
        result.second[i] += accumulated.second[i].get(lane);
      }
    }
  } else
#endif
  {
    for (const auto& nucleus : nuclei) {
      if (nucleus.charge == 0.) {
        continue;
      }
      std::array<Real, 3> delta;
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] =
            (Real(nucleus.center[axis]) - Real(origin[axis])) - shift[axis];
      }
      const Real argument =
          exponent *
          (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
      std::array<Real, order + 1> boys;
      if constexpr (std::is_same_v<Real, double>) {
        ChebyshevBoys<8>(argument, std::span<double>(boys),
                         BoysInterpolationTable<8>().data());
      } else {
        Boys(std::span<Real>(boys), argument,
             std::min(Real(tolerance),
                      4 * std::numeric_limits<Real>::epsilon()));
      }
      if (argument >= Real(117.)) [[unlikely]] {
        std::array<Real, 3> direction;
        for (int axis = 0; axis < 3; ++axis) {
          direction[axis] = delta[axis] / argument;
        }
        const auto asymptotic = AsymptoticNuclearMonomials<order>(
            direction, -Real(nucleus.charge) * boys[0]);
        for (int i = 0; i < count; ++i) {
          const auto c = kAngularPowers[i];
          const int n = c[0] + c[1] + c[2];
          result.first[i] += asymptotic[i];
          if constexpr (kLow) {
            if (n < kL) {
              result.second[i] += asymptotic[i] * (1 - Real(n + .5) / argument);
            }
          }
        }
        continue;
      }
      const auto monomials =
          ScaledMonomials<order>(delta, -Real(nucleus.charge));
      for (int i = 0; i < count; ++i) {
        const auto c = kAngularPowers[i];
        const int n = c[0] + c[1] + c[2];
        result.first[i] += monomials[i] * boys[n];
        if constexpr (kLow) {
          if (n < kL) {
            result.second[i] += monomials[i] * (boys[n] - boys[n + 1]);
          }
        }
      }
    }
  }
  return result;
}

template <int kA, int kB, typename Real>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::flatten]]
#endif
static std::vector<Real> PureNuclear(const Shell& a, const Shell& b,
                                     std::span<const Nucleus> nuclei,
                                     const Accuracy& accuracy) {
  constexpr bool left = kA >= kB;
  constexpr int high = left ? kA : kB, low = left ? kB : kA;
  static_assert(low <= 1);
  constexpr int nc = (high + 1) * (high + 2) / 2;
  constexpr int sa = 2 * kA + 1, sb = 2 * kB + 1, ns = 2 * high + 1;
  const int cols = b.contractions * sb;
  std::vector<Real> output(static_cast<std::size_t>(a.contractions) * sa *
                           cols);
  std::vector<Real> cartesian(static_cast<std::size_t>(a.contractions) *
                              b.contractions * nc * (2 * low + 1));
  const Shell& h = left ? a : b;
  const Shell& l = left ? b : a;
  std::array<Real, 3> difference;
  Real distance = 0;
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = Real(h.center[axis]) - Real(l.center[axis]);
    distance += difference[axis] * difference[axis];
  }
  const Real norm_a = std::sqrt((2 * kA + 1) / (4 * std::numbers::pi_v<Real>));
  const Real norm_b = std::sqrt((2 * kB + 1) / (4 * std::numbers::pi_v<Real>));
#if MDGINT_SIMD_WIDTH > 1
  std::array<NuclearPacket, 1> local_nuclei;
  std::vector<NuclearPacket> owned_nuclei;
  std::span<NuclearPacket> packed_nuclei;
  if constexpr (std::is_same_v<Real, double>) {
    const auto count =
        (nuclei.size() + MDGINT_SIMD_WIDTH - 1) / MDGINT_SIMD_WIDTH;
    if (count <= local_nuclei.size()) {
      packed_nuclei = std::span(local_nuclei).first(count);
    } else {
      owned_nuclei.resize(count);
      packed_nuclei = owned_nuclei;
    }
    PackNuclei(nuclei, packed_nuclei);
  }
#endif
  for (std::size_t ia = 0; ia < a.exponents.size() && !nuclei.empty(); ++ia) {
    for (std::size_t ib = 0; ib < b.exponents.size(); ++ib) {
      const Real alpha = a.exponents[ia], beta = b.exponents[ib],
                 p = alpha + beta;
      std::array<Real, 3> pa, pb;
      for (int axis = 0; axis < 3; ++axis) {
        pa[axis] = -(left ? beta : alpha) / p * difference[axis];
        pb[axis] = (left ? alpha : beta) / p * difference[axis];
      }
      const auto moments = PureNuclearMoments<high, low>(
          p, h.center, pa, nuclei, accuracy.boys_tolerance
#if MDGINT_SIMD_WIDTH > 1
          ,
          packed_nuclei
#endif
      );
      const Real amplitude = std::exp(-alpha * beta / p * distance);
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          const Real ci = norm_a * a.coefficients[ca * a.exponents.size() + ia];
          const Real cj = norm_b * b.coefficients[cb * b.exponents.size() + ib];
          const Real coefficient =
              amplitude * ci * cj * (2 * std::numbers::pi_v<Real> / p);
          if (coefficient == 0) {
            continue;
          }
          const auto polynomial = ScaledMonomials<high>(pa, coefficient);
          const auto block =
              (static_cast<std::size_t>(ca) * b.contractions + cb) * nc *
              (2 * low + 1);
          NativeForEach<nc>([&](auto c) {
            constexpr auto powers = kAngularPowers[HermiteCount(high - 1) + c];
            const Real v = NuclearMomentDot<powers>(polynomial, moments.first);
            if constexpr (!low) {
              cartesian[block + c * (2 * low + 1)] += v;
            } else {
              NativeForEach<3>([&](auto axis) {
                Real value = pb[axis] * v + NuclearMomentDot<powers, axis>(
                                                polynomial, moments.first);
                if constexpr (powers[axis] != 0) {
                  constexpr auto lower = [=] {
                    auto c = powers;
                    --c[axis];
                    return c;
                  }();
                  value += Real(powers[axis]) / (2 * p) *
                           NuclearMomentDot<lower>(polynomial, moments.second);
                }
                cartesian[block + c * (2 * low + 1) + axis] += value;
              });
            }
          });
        }
      }
    }
  }
  for (int ca = 0; ca < a.contractions; ++ca) {
    for (int cb = 0; cb < b.contractions; ++cb) {
      const auto block = (static_cast<std::size_t>(ca) * b.contractions + cb) *
                         nc * (2 * low + 1);
      // Harmonic self-traces vanish before projection; these are not Cartesian
      // API values.
      NativeForEach<ns>([&](auto m) {
        NativeForEach<2 * low + 1>([&](auto j) {
          Real value = 0;
          NativeForEach<nc>([&](auto c) {
            constexpr auto powers = kAngularPowers[HermiteCount(high - 1) + c];
            constexpr Real weight = NativePureCoefficient<Real>(
                high, NativeOrbitalIndex<true>(m, ns) - high, powers);
            if constexpr (weight != 0) {
              value += weight * cartesian[block + c * (2 * low + 1) + j];
            }
          });
          const int row = left ? ca * sa + m : ca * sa + j;
          const int col = left ? cb * sb + j : cb * sb + m;
          output[row * cols + col] += value;
        });
      });
    }
  }
  return output;
}

template <int kA, int kB, Operator kOp>
static std::vector<double> FixedOne(const Shell& a, const Shell& b,
                                    std::span<const Nucleus> nuclei,
                                    Representation representation,
                                    const Accuracy& accuracy) {
#if MDGINT_SIMD_WIDTH > 1
  if constexpr (kOp == Operator::Kinetic && kA >= 4 && kB > kA) {
    if (representation == Representation::Spherical && a.contractions == 1 &&
        b.contractions == 1 && a.exponents.size() * b.exponents.size() >= 4) {
      return FixedMetricPacket<kA, kB, kOp>(a, b, representation);
    }
  }
#endif
  if constexpr (kOp == Operator::Overlap &&
                ((kA >= 2 && kB == 1) || (kB >= 2 && kA == 1))) {
    if (representation == Representation::Spherical) {
      return SolidMetric<std::max(kA, kB), double, 1>(kOp, a, b);
    }
  }
  if constexpr (kOp == Operator::Nuclear &&
                ((kA >= 4 && kB <= 1) || (kB >= 4 && kA <= 1))) {
    if (representation == Representation::Spherical) {
      return PureNuclear<kA, kB, double>(a, b, nuclei, accuracy);
    }
  }
  if constexpr ((kA == 0 || kB == 0) && kOp != Operator::Nuclear) {
    if (representation == Representation::Spherical) {
      return SolidMetric<kA + kB, double>(kOp, a, b);
    }
  }
  constexpr int na = (kA + 1) * (kA + 2) / 2, nb = (kB + 1) * (kB + 2) / 2;
  const int rows = a.contractions * na, cols = b.contractions * nb;
  std::vector<double> cartesian(static_cast<std::size_t>(rows) * cols);
  double distance = 0;
  std::array<double, 3> difference;
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = a.center[axis] - b.center[axis];
    distance += difference[axis] * difference[axis];
  }
  const double norm_a =
      representation == Representation::Spherical
          ? std::sqrt((2 * kA + 1) / (4 * std::numbers::pi_v<double>))
          : 1.0;
  const double norm_b =
      representation == Representation::Spherical
          ? std::sqrt((2 * kB + 1) / (4 * std::numbers::pi_v<double>))
          : 1.0;
#if MDGINT_SIMD_WIDTH > 1
  std::array<NuclearPacket, 1> local_nuclei;
  std::vector<NuclearPacket> owned_nuclei;
  std::span<NuclearPacket> packed_nuclei;
  if constexpr (kOp == Operator::Nuclear) {
    const std::size_t count =
        (nuclei.size() + MDGINT_SIMD_WIDTH - 1) / MDGINT_SIMD_WIDTH;
    if (count <= local_nuclei.size()) {
      packed_nuclei = std::span(local_nuclei).first(count);
    } else {
      owned_nuclei.resize(count);
      packed_nuclei = owned_nuclei;
    }
    PackNuclei(nuclei, packed_nuclei);
  }
#endif
  const auto primitive = [&](double alpha, double beta, double coefficient,
                             double* output) {
    if constexpr (kOp == Operator::Nuclear) {
      FixedNuclearPrimitive<kA, kB>(alpha, a.center, beta, b.center, nuclei,
                                    coefficient, accuracy.boys_tolerance, output
#if MDGINT_SIMD_WIDTH > 1
                                    ,
                                    packed_nuclei
#endif
      );
    } else {
      FixedMetricPrimitive<kA, kB, kOp, double>(alpha, beta, difference,
                                                coefficient, output);
    }
  };
  for (std::size_t ia = 0;
       ia < a.exponents.size() && (kOp != Operator::Nuclear || !nuclei.empty());
       ++ia) {
    for (std::size_t ib = 0; ib < b.exponents.size(); ++ib) {
      const double alpha = a.exponents[ia], beta = b.exponents[ib];
      const double amplitude =
          std::exp(-alpha * beta / (alpha + beta) * distance);
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          const double ci =
              norm_a * a.coefficients[ca * a.exponents.size() + ia];
          const double cj =
              norm_b * b.coefficients[cb * b.exponents.size() + ib];
          const double coefficient = amplitude * ci * cj;
          if (coefficient == 0.) {
            continue;
          }
          primitive(
              alpha, beta, coefficient,
              cartesian.data() +
                  (static_cast<std::ptrdiff_t>(ca) * b.contractions + cb) * na *
                      nb);
        }
      }
    }
  }
  if (representation == Representation::Cartesian) {
    if (a.contractions > 1 || b.contractions > 1) {
      std::vector<double> ordered(cartesian.size());
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          for (int i = 0; i < na; ++i) {
            std::copy_n(
                cartesian.data() +
                    ((static_cast<std::ptrdiff_t>(ca) * b.contractions + cb) *
                         na +
                     i) *
                        nb,
                nb,
                ordered.data() +
                    (static_cast<std::ptrdiff_t>(ca) * na + i) * cols +
                    static_cast<std::ptrdiff_t>(cb) * nb);
          }
        }
      }
      cartesian.swap(ordered);
    }
    return cartesian;
  }
  constexpr int sa = 2 * kA + 1, sb = 2 * kB + 1;
  const int output_cols = b.contractions * sb;
  std::vector<double> output(static_cast<std::size_t>(a.contractions) * sa *
                             output_cols);
  for (int ca = 0; ca < a.contractions; ++ca) {
    for (int cb = 0; cb < b.contractions; ++cb) {
      FixedCartesianToPure<kA, kB, double>(
          cartesian.data() +
              (static_cast<std::ptrdiff_t>(ca) * b.contractions + cb) * na * nb,
          nb,
          output.data() + static_cast<std::ptrdiff_t>(ca) * sa * output_cols +
              static_cast<std::ptrdiff_t>(cb) * sb,
          output_cols);
    }
  }
  return output;
}

using FixedOneFunction = std::vector<double> (*)(const Shell&, const Shell&,
                                                 std::span<const Nucleus>,
                                                 Representation,
                                                 const Accuracy&);
static constexpr auto kFixedOneFunctions =
    []<std::size_t... kI>(std::index_sequence<kI...>) {
      return std::array<FixedOneFunction, sizeof...(kI)>{
          &FixedOne<(kI % 49) / 7, kI % 7, static_cast<Operator>(kI / 49)>...};
    }(std::make_index_sequence<147>{});

std::vector<double> NativeOne(Operator op, const Shell& a, const Shell& b,
                              const std::vector<Nucleus>& nuclei,
                              Representation representation,
                              const Accuracy& accuracy) {
  return kFixedOneFunctions[static_cast<int>(op) * 49 + a.angular * 7 +
                            b.angular](a, b, nuclei, representation, accuracy);
}

template <typename Real>
std::vector<Real> OneImpl(Operator op, const Shell& a, const Shell& b,
                          const std::vector<Nucleus>& nuclei,
                          Representation representation,
                          const Accuracy& accuracy) {
  const bool gaussian_nuclei =
      op == Operator::Nuclear &&
      std::any_of(nuclei.begin(), nuclei.end(),
                  [](const Nucleus& n) { return n.zeta != 0; });
  if constexpr (std::is_same_v<Real, double>) {
    if (op == Operator::Overlap || op == Operator::Kinetic ||
        (op == Operator::Nuclear && !gaussian_nuclei)) {
      return NativeOne(op, a, b, nuclei, representation, accuracy);
    }
  }
  if (op == Operator::Overlap && representation == Representation::Spherical &&
      std::min(a.angular, b.angular) == 1 &&
      std::max(a.angular, b.angular) >= 2) {
    using Metric = std::vector<Real> (*)(Operator, const Shell&, const Shell&);
    static constexpr auto kMetrics = []<std::size_t... kI>(
                                         std::index_sequence<kI...>) {
      return std::array<Metric, sizeof...(kI)>{&SolidMetric<kI, Real, 1>...};
    }(std::make_index_sequence<kMaxAngular + 1>{});
    return kMetrics[std::max(a.angular, b.angular)](op, a, b);
  }
  if (representation == Representation::Spherical &&
      (a.angular == 0 || b.angular == 0) &&
      (op == Operator::Overlap || op == Operator::Kinetic)) {
    using Metric = std::vector<Real> (*)(Operator, const Shell&, const Shell&);
    static constexpr auto kMetrics =
        []<std::size_t... kI>(std::index_sequence<kI...>) {
          return std::array<Metric, sizeof...(kI)>{&SolidMetric<kI, Real>...};
        }(std::make_index_sequence<kMaxAngular + 1>{});
    return kMetrics[a.angular + b.angular](op, a, b);
  }
  if constexpr (!std::is_same_v<Real, double>) {
    if (op == Operator::Nuclear && !gaussian_nuclei &&
        representation == Representation::Spherical &&
        ((a.angular >= 4 && b.angular <= 1) ||
         (b.angular >= 4 && a.angular <= 1))) {
      using Nuclear =
          std::vector<Real> (*)(const Shell&, const Shell&,
                                std::span<const Nucleus>, const Accuracy&);
      static constexpr std::array<Nuclear, 12> kErnels{
          &PureNuclear<4, 0, Real>, &PureNuclear<4, 1, Real>,
          &PureNuclear<5, 0, Real>, &PureNuclear<5, 1, Real>,
          &PureNuclear<6, 0, Real>, &PureNuclear<6, 1, Real>,
          &PureNuclear<0, 4, Real>, &PureNuclear<1, 4, Real>,
          &PureNuclear<0, 5, Real>, &PureNuclear<1, 5, Real>,
          &PureNuclear<0, 6, Real>, &PureNuclear<1, 6, Real>};
      const int high = std::max(a.angular, b.angular),
                low = std::min(a.angular, b.angular);
      const int index = (a.angular < b.angular ? 6 : 0) + 2 * (high - 4) + low;
      return kErnels[index](a, b, nuclei, accuracy);
    }
  }
  const auto ac = PowersFor(a.angular, true), bc = PowersFor(b.angular, true);
  const int na = static_cast<int>(ac.size()), nb = static_cast<int>(bc.size());
  const int rows = a.contractions * na, cols = b.contractions * nb;
  std::vector<Real> cart(static_cast<std::size_t>(rows) * cols);
  const auto hermite = PowersFor(a.angular + b.angular, false);
  RTable<Real> rtable(a.angular + b.angular);
  std::array<Real, HermiteCount(kMaxPairOrder)> nuclear_storage;
  std::span<Real> nuclear(nuclear_storage.data(),
                          op == Operator::Nuclear ? hermite.size() : 0);
  for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
    if (op == Operator::Nuclear && nuclei.empty()) {
      break;
    }
    for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
      Pair<Real> pair(a, ia, b, ib, 0, op == Operator::Kinetic ? 2 : 0, false);
      const Real overlap_factor =
          pair.amplitude *
          std::pow(std::numbers::pi_v<Real> / pair.exponent, Real(1.5));
      bool finite_nuclear = false;
      if (op == Operator::Nuclear) {
        SumNuclearHermite(pair, a, b, ib, std::span<const Nucleus>(nuclei),
                          Real(accuracy.boys_tolerance), rtable, nuclear);
        if constexpr (std::is_same_v<Real, double>) {
          finite_nuclear =
              std::all_of(nuclear.begin(), nuclear.end(),
                          [](double x) { return std::isfinite(x); });
        }
      }
      for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
          Real value = 0;
          if (op == Operator::Nuclear) {
            value = ContractNuclearHermite(pair, ac[i], bc[j],
                                           std::span<const Real>(nuclear),
                                           finite_nuclear);
            value *=
                (2 * std::numbers::pi_v<Real> / pair.exponent) * pair.amplitude;
          } else {
            value = pair.Coefficient(ac[i], bc[j], {0, 0, 0}) * overlap_factor;
            if (op == Operator::Kinetic) {
              const Real beta = b.exponents[ib];
              value *= beta * (2 * b.angular + 3);
              for (int d = 0; d < 3; ++d) {
                Powers raised = bc[j], lowered = bc[j];
                raised[d] += 2;
                lowered[d] -= 2;
                value -= 2 * beta * beta * overlap_factor *
                         pair.Coefficient(ac[i], raised, {0, 0, 0});
                if (bc[j][d] >= 2) {
                  value -= Real(0.5) * bc[j][d] * (bc[j][d] - 1) *
                           overlap_factor *
                           pair.Coefficient(ac[i], lowered, {0, 0, 0});
                }
              }
            }
          }
          for (int ca = 0; ca < a.contractions; ++ca) {
            const Real wa = a.coefficients[ca * a.exponents.size() + ia];
            for (int cb = 0; cb < b.contractions; ++cb) {
              const Real wb = b.coefficients[cb * b.exponents.size() + ib];
              cart[(ca * na + i) * cols + cb * nb + j] += wa * wb * value;
            }
          }
        }
      }
    }
  }
  if (representation == Representation::Cartesian) {
    return cart;
  }
  std::vector<int> dims{rows, cols};
  auto first = TransformAxis(cart, dims, 0, a);
  const auto second = TransformAxis(first, dims, 1, b);
  return second;
}

template <Representation kRep>
static std::vector<double> ComputeOne(Operator op, const Shell& bra,
                                      const Shell& ket,
                                      const std::vector<Nucleus>& nuclei,
                                      Accuracy accuracy) {
  Validate(op, 2, false);
  Validate(bra);
  Validate(ket);
  Validate(accuracy);
  Validate(nuclei);
  if (accuracy.arithmetic == Arithmetic::Extended) {
    const auto result =
        OneImpl<long double>(op, bra, ket, nuclei, kRep, accuracy);
    return {result.begin(), result.end()};
  }
  return OneImpl<double>(op, bra, ket, nuclei, kRep, accuracy);
}

std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const std::vector<Nucleus>& nuclei,
                                Accuracy accuracy) {
  return ComputeOne<Representation::Cartesian>(op, a, b, nuclei, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const std::vector<Nucleus>& nuclei,
                               Accuracy accuracy) {
  return ComputeOne<Representation::Spherical>(op, a, b, nuclei, accuracy);
}

template std::vector<double> OneImpl<double>(Operator, const Shell&,
                                             const Shell&,
                                             const std::vector<Nucleus>&,
                                             Representation, const Accuracy&);
template std::vector<long double> OneImpl<long double>(
    Operator, const Shell&, const Shell&, const std::vector<Nucleus>&,
    Representation, const Accuracy&);

}  // namespace mdgint
