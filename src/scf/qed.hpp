#ifndef AUTOQC_SCF_QED_HPP
#define AUTOQC_SCF_QED_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#include "utils/allocator.hpp"

namespace autoqc {

struct QEDRadialValues {
  double uehling, high_frequency, low_frequency, magnetic;
};

// Flambaum/Ginges PRA72,052115 (2005), Eqs6,7,9,10 (arXiv:physics/0507067).
// Electron Hamiltonian, atomic units: scalar=U+high+low;
// Hmag=-i*gamma.dot(rhat)*magnetic. This is an approximate SE model,
// not an AO integral or a complete QED-SCF Hamiltonian; no Wichmann-Kroll.
// Model evaluation supports Z=1..120, including light centers in molecules.
// This does not extend the published physical-accuracy validation to low Z.
// Evaluation owns no heap workspace;
// bounded quadrature throws ArrayError on nonconvergence/nonfinite results.
class QEDRadialPotential {
 public:
  explicit QEDRadialPotential(std::uint32_t charge,
                              double light_speed = 137.03599967994)
      : charge_(charge), light_speed_(light_speed) {
    ArrayRequire(charge >= 1 && charge <= 120 && std::isfinite(light_speed) &&
                     light_speed > charge,
                 ArrayErrorCode::kNumeric);
  }
  QEDRadialValues Point(double radius) const {
    ArrayRequire(std::isfinite(radius) && radius > 0, ArrayErrorCode::kNumeric);
    return Checked(PointValues(radius));
  }
  // Normalized Gaussian nuclear density, zeta in bohr^-2, as in Mole.
  // Magnetic vector convolution includes the angular projection; at r=0
  // it is exactly zero. 64/128 (then256) node comparison checks refinement.
  QEDRadialValues Gaussian(double radius, double zeta) const {
    ArrayRequire(
        std::isfinite(radius) && radius >= 0 && std::isfinite(zeta) && zeta > 0,
        ArrayErrorCode::kNumeric);
    const auto low = GaussianValues<64>(radius, zeta);
    const auto high = GaussianValues<128>(radius, zeta);
    if (Converged(low, high)) {
      return Checked(high);
    }
    const auto refined = GaussianValues<256>(radius, zeta);
    ArrayRequire(Converged(high, refined), ArrayErrorCode::kNumeric);
    return Checked(refined);
  }

 private:
  static bool Converged(const std::array<long double, 4>& a,
                        const std::array<long double, 4>& b) {
    for (std::size_t i = 0; i < 4; ++i) {
      if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
          std::abs(a[i] - b[i]) > 1e-8L * std::max(1.L, std::abs(b[i]))) {
        return false;
      }
    }
    return true;
  }
  static QEDRadialValues Checked(const std::array<long double, 4>& a) {
    for (auto value : a) {
      ArrayRequire(std::isfinite(value) &&
                       std::abs(value) <= std::numeric_limits<double>::max(),
                   ArrayErrorCode::kNumeric);
    }
    return {static_cast<double>(a[0]), static_cast<double>(a[1]),
            static_cast<double>(a[2]), static_cast<double>(a[3])};
  }
  template <class F>
  static long double Integrate(F&& f, long double a, long double b,
                               std::size_t& remaining) {
    const auto recurse = [&](auto&& self, long double l, long double r,
                             long double fl, long double fm, long double fr,
                             long double whole, long double tolerance,
                             int depth) -> long double {
      ArrayRequire(remaining >= 2, ArrayErrorCode::kNumeric);
      remaining -= 2;
      const auto mid = (l + r) / 2;
      const auto f1 = f((l + mid) / 2), f2 = f((mid + r) / 2);
      const auto left = (mid - l) * (fl + 4 * f1 + fm) / 6;
      const auto right = (r - mid) * (fm + 4 * f2 + fr) / 6;
      const auto delta = left + right - whole;
      if (std::abs(delta) <= 15 * tolerance ||
          std::abs(delta) <= 128 * std::numeric_limits<long double>::epsilon() *
                                 (std::abs(left) + std::abs(right))) {
        return left + right + delta / 15;
      }
      ArrayRequire(depth > 0, ArrayErrorCode::kNumeric);
      return self(self, l, mid, fl, f1, fm, left, tolerance / 2, depth - 1) +
             self(self, mid, r, fm, f2, fr, right, tolerance / 2, depth - 1);
    };
    const auto fa = f(a), fm = f((a + b) / 2), fb = f(b);
    return recurse(recurse, a, b, fa, fm, fb, (b - a) * (fa + 4 * fm + fb) / 6,
                   1e-15L, 40);
  }

  std::array<long double, 4> PointValues(long double r) const {
    const long double c = light_speed_, z = charge_;
    constexpr auto pi = std::numbers::pi_v<long double>;
    std::size_t remaining = 262144;
    const auto x = 2 * c * r;
    const auto upper = std::acosh(1 + 64 / x);
    const auto uehling = Integrate(
        [&](auto u) {
          const auto t = std::cosh(u), s2 = 1 / (t * t);
          return (1 - s2) * (1 + s2 / 2) * std::exp(-x * t);
        },
        0, upper, remaining);
    // u=v^4 smooths the logarithmic endpoint singularity of Eq. (10).
    const auto high = Integrate(
        [&](auto v) {
          if (v == 0) {
            return 0.L;
          }
          const auto u = v * v * v * v, t = std::cosh(u), s2 = 1 / (t * t);
          return 4 * v * v * v *
                 ((1 - s2 / 2) *
                      (2 * std::log(std::sinh(u)) + 4 * std::log(c / z + .5L)) -
                  1.5L + s2) *
                 std::exp(-x * t);
        },
        0, std::sqrt(std::sqrt(upper)), remaining);
    const auto magnetic =
        Integrate(
            [&](auto u) {
              const auto t = std::cosh(u), y = x * t;
              // The two O(y) terms cancel: retain accuracy near the origin.
              const auto value =
                  y < 1e-3L
                      ? y * y *
                            (.5L +
                             y * (-1.L / 3 +
                                  y * (1.L / 8 + y * (-1.L / 30 + y / 144))))
                      : -std::expm1(-y) - y * std::exp(-y);
              return value / (y * y);
            },
            0, upper, remaining) +
        2 / ((std::exp(2 * upper) + 1) * x * x);
    const auto a = (z - 80) / c;
    const auto factor =
        (1.071L - 1.976L * a * a - 2.128L * a * a * a + .169L * a * a * a * a) *
        c * r / (c * r + .07L * (z / c) * (z / c));
    return {
        -2 * z * uehling / (3 * pi * c * r), factor * z * high / (pi * c * r),
        (.074L + .35L * z / c) * z * z * z * z / (c * c * c) * std::exp(-z * r),
        z * magnetic / pi};
  }
  template <std::size_t nodes>
  std::array<long double, 4> GaussianValues(long double r,
                                            long double zeta) const {
    constexpr auto pi = std::numbers::pi_v<long double>;
    const auto root = std::sqrt(zeta), radius = r * root;
    const auto begin = std::sqrt(std::max(0.L, radius - 10));
    const auto end = std::sqrt(radius + 10);
    ArrayRequire(std::isfinite(radius) && end > begin,
                 ArrayErrorCode::kNumeric);
    std::array<long double, 4> result{};
    for (std::size_t i = 0; i < nodes; ++i) {
      auto x = std::cos(pi * (static_cast<long double>(i) + .75L) /
                        (static_cast<long double>(nodes) + .5L));
      long double derivative = 0;
      bool converged = false;
      for (int iteration = 0; iteration < 32; ++iteration) {
        long double p = 1, previous = 0;
        for (std::size_t j = 1; j <= nodes; ++j) {
          const auto old = previous;
          previous = p;
          p = ((2 * j - 1) * x * previous - (j - 1) * old) / j;
        }
        derivative = nodes * (x * p - previous) / (x * x - 1);
        const auto change = p / derivative;
        x -= change;
        if (std::abs(change) <
            4 * std::numeric_limits<long double>::epsilon()) {
          converged = true;
          break;
        }
      }
      ArrayRequire(converged, ArrayErrorCode::kNumeric);
      const auto v = (begin + end + (end - begin) * x) / 2, t = v * v;
      const auto a = 2 * t * radius;
      long double weight;
      if (std::abs(a) < 1e-3L) {
        const auto a2 = a * a;
        weight = 4 / std::sqrt(pi) * t * t *
                 std::exp(-t * t - radius * radius) *
                 (1 + a2 / 6 + a2 * a2 / 120 + a2 * a2 * a2 / 5040);
      } else {
        weight = t / (std::sqrt(pi) * radius) *
                 std::exp(-(t - radius) * (t - radius)) * -std::expm1(-2 * a);
      }
      const auto projection =
          std::abs(a) < 1e-3L
              ? a * (1.L / 3 + a * a * (-1.L / 45 + a * a * (2.L / 945)))
              : 1 / std::tanh(a) - 1 / a;
      weight *= (end - begin) / ((1 - x * x) * derivative * derivative) * 2 * v;
      const auto value = PointValues(t / root);
      for (std::size_t term = 0; term < 4; ++term) {
        result[term] += weight * value[term] * (term == 3 ? projection : 1);
      }
    }
    return result;
  }

  std::uint32_t charge_;
  double light_speed_;
};
}  // namespace autoqc
#endif  // AUTOQC_SCF_QED_HPP
