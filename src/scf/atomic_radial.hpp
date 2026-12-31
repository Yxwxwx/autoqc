#ifndef AUTOQC_SCF_ATOMIC_RADIAL_HPP
#define AUTOQC_SCF_ATOMIC_RADIAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "utils/cast.hpp"

namespace autoqc {

// Multipole integrals for normalized one-center primitive RKB spinors. The
// angular factors depend only on the two kappa sectors and component pattern.
class AtomicRadialIntegral {
 public:
  static constexpr int kAngularLimit = 6;
  static constexpr int kSectors = 2 * kAngularLimit + 1;

  struct Primitive {
    double exponent, norm;
  };
  class Quartet;
  enum class Operator : std::uint8_t { kCoulomb, kSpinFree, kGaunt, kBreit };
  struct Coefficients {
    double main = 0;
    std::array<double, 4> divergence{};
  };
  using Expansion = std::array<Coefficients, 2 * kAngularLimit + 2>;
  const Expansion& Multipoles() const& {
    return coefficients_;
  }
  const Expansion& Multipoles() const&& = delete;

  // Spin-free uses the large-component angular factors. Gaunt uses only
  // the current-current part of the corresponding Breit expansion.
  static AtomicRadialIntegral Exchange(int target, int source,
                                       std::array<std::size_t, 4> roles,
                                       Operator op) {
#ifdef AUTOQC_SDK_ANGULAR
    extern const Expansion kAtomicExchange[8][kSectors][kSectors];
    const auto [a, b, c, d] = roles;
    const bool magnetic = op >= Operator::kGaunt;
    if (target >= 0 && target < kSectors && source >= 0 && source < kSectors &&
        a <= 1 && c <= 1 && b == (a ^ magnetic) && d == (c ^ magnetic)) {
      const auto channel =
          op == Operator::kSpinFree ? 0UZ : 4UZ * magnetic + 2UZ * a + c;
      AtomicRadialIntegral result(target, source, roles, false, op);
      result.exchange_ = true;
      result.last_ = result.Last();
      result.coefficients_ = kAtomicExchange[channel][target][source];
      return result;
    }
#endif
    return {target, source, roles, true, op};
  }

  AtomicRadialIntegral() = default;
  AtomicRadialIntegral(int target, int source, std::array<std::size_t, 4> roles,
                       bool exchange, Operator op)
      : target_(Kappa(target)),
        source_(Kappa(source)),
        roles_(roles),
        exchange_(exchange),
        op_(op) {
    const auto [a, b, c, d] = roles_;
    if (!exchange) {
      coefficients_[0].main = 2 * std::abs(source_);
      return;
    }
    const auto ja = 2 * std::abs(target_) - 1;
    const auto jb = 2 * std::abs(source_) - 1;
    const bool magnetic = op >= Operator::kGaunt;
    const bool coupled = op != Operator::kSpinFree;
    const auto aa = a && coupled ? -target_ : target_;
    const auto ab = b && coupled ? -source_ : source_;
    const auto ba = d && coupled ? -target_ : target_;
    const auto bb = c && coupled ? -source_ : source_;
    const double phase = a == d || !magnetic ? 1. : -1.;
    const int spin_rank = magnetic ? 1 : 0;
    last_ = Last();
    for (int l = std::max(0, std::abs(ja - jb) / 2 - spin_rank); l <= last_;
         ++l) {
      auto& coefficient = coefficients_[l];
      for (int m = -jb; m <= jb; m += 2) {
        const auto left = Transition(aa, ab, -ja, m, l, magnetic);
        const auto right = Transition(ba, bb, -ja, m, l, magnetic);
        if (magnetic) {
          coefficient.main +=
              phase * ((left[0] - left[1]) * (right[0] - right[1]) +
                       2 * (left[2] * right[2] + left[3] * right[3]));
        } else {
          coefficient.main += (left[0] + left[1]) * (right[0] + right[1]);
        }
        if (op == Operator::kBreit) {
          const std::array scalar{
              Transition(target_, source_, -ja, m, l, false),
              Transition(-target_, -source_, -ja, m, l, false)};
          for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < 2; ++q) {
              coefficient.divergence[2 * p + q] +=
                  phase * (scalar[p][0] + scalar[p][1]) *
                  (scalar[q][0] + scalar[q][1]);
            }
          }
        }
      }
    }
  }

  double operator()(const Quartet& quartet) const {
    const auto [a, b, c, d] = roles_;
    const auto [p, q, r, s] = quartet.primitives_;
    const auto left = exchange_ ? r : q;
    const auto right = exchange_ ? q : r;
    const auto left_kappa = exchange_ ? source_ : target_;
    const auto right_kappa = exchange_ ? target_ : source_;
    const auto x = Product(Orbital(target_, p.exponent, a),
                           Orbital(left_kappa, left.exponent, b));
    const auto y = Product(Orbital(source_, s.exponent, c),
                           Orbital(right_kappa, right.exponent, d));
    const auto& moments = exchange_ ? quartet.exchange_ : quartet.direct_;
    double value = 0;
    for (int l = 0; l <= last_; ++l) {
      const auto& coefficient = coefficients_[l];
      if (coefficient.main != 0) {
        const bool scalar = op_ == Operator::kSpinFree;
        const auto xl = scalar && a ? Gradient(target_, left_kappa, p.exponent,
                                               left.exponent, l)
                                    : x;
        const auto yl = scalar && c ? Gradient(source_, right_kappa, s.exponent,
                                               right.exponent, l)
                                    : y;
        value += coefficient.main * moments.Evaluate(xl, yl, l, false);
      }
    }
    if (op_ == Operator::kBreit) {
      // Breit = -j1.j2/r - (div j1)(div j2)|r|/2 after integration by parts.
      const auto divergence = [](int first, int second, double u, double v,
                                 bool small_bra) {
        return std::array{Product(Orbital(first, u, 0, small_bra),
                                  Orbital(second, v, 0, !small_bra)),
                          Product(Orbital(first, u, 1), Orbital(second, v, 1))};
      };
      const auto dx = divergence(target_, source_, p.exponent, r.exponent, a);
      const auto dy = divergence(target_, source_, q.exponent, s.exponent, d);
      value = -value;
      for (int l = 0; l <= last_; ++l) {
        const auto& coeff = coefficients_[l].divergence;
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < 2; ++j) {
            if (coeff[2 * i + j] != 0) {
              value -= .5 * coeff[2 * i + j] *
                       moments.Evaluate(dx[i], dy[j], l, true);
            }
          }
        }
      }
    }
    return value * (p.norm * q.norm) * (r.norm * s.norm);
  }

 private:
  static constexpr auto kFactorial = [] {
    std::array<long double, 40> result{};
    result[0] = 1;
    for (std::size_t i = 1; i < result.size(); ++i) {
      result[i] = result[i - 1] * i;
    }
    return result;
  }();
  static int Kappa(int sector) {
    return sector % 2 ? (sector + 1) / 2 : -sector / 2 - 1;
  }
  static int Angular(int kappa) {
    return kappa < 0 ? -kappa - 1 : kappa;
  }
  static double Sign(int integer) {
    return integer % 2 ? -1. : 1.;
  }
  static long double Wigner(int a, int b, int c, int x, int y, int z) {
    if (std::abs(x) > a || std::abs(y) > b || std::abs(z) > c ||
        x + y + z != 0 || c < std::abs(a - b) || c > a + b) {
      return 0;
    }
    const auto& f = kFactorial;
    const auto shape =
        f[a + b - c] * f[a - b + c] * f[b + c - a] / f[a + b + c + 1];
    const auto magnetic =
        f[a + x] * f[a - x] * f[b + y] * f[b - y] * f[c + z] * f[c - z];
    const auto begin = std::max({0, b - c - x, a - c + y});
    const auto end = std::min({a + b - c, a - x, b + y});
    long double sum = 0;
    for (int k = begin; k <= end; ++k) {
      sum += Sign(k) / (f[k] * f[a + b - c - k] * f[a - x - k] * f[b + y - k] *
                        f[c - b + x + k] * f[c - a - y + k]);
    }
    return Sign(a - b - z) * std::sqrt(shape * magnetic) * sum;
  }
  static double Coupling(int kappa, int two_m, int spin) {
    const auto l = Angular(kappa);
    const auto sign = spin == 0 ? 1 : -1;
    const auto width = as<double>(2 * l + 1);
    const auto x = sign * two_m / width;
    return kappa < 0 ? std::sqrt((1 + x) * .5)
                     : -sign * std::sqrt((1 - x) * .5);
  }
  static std::array<double, 4> Transition(int p, int q, int mp, int mq, int l,
                                          bool all_spin) {
    const auto a = Angular(p), b = Angular(q);
    std::array<double, 4> result{};
    if ((a + b + l) % 2 || l < std::abs(a - b) || l > a + b) {
      return result;
    }
    const auto factor = std::sqrt(as<long double>((2 * a + 1) * (2 * b + 1))) *
                        Wigner(a, l, b, 0, 0, 0);
    constexpr std::array spins{std::array{0, 0}, std::array{1, 1},
                               std::array{0, 1}, std::array{1, 0}};
    for (std::size_t i = 0; i < (all_spin ? 4UZ : 2UZ); ++i) {
      const auto [sa, sb] = spins[i];
      const auto ma = (mp + 2 * sa - 1) / 2;
      const auto mb = (mq + 2 * sb - 1) / 2;
      result[i] =
          as<double>(factor * Sign(ma) * Coupling(p, mp, sa) *
                     Coupling(q, mq, sb) * Wigner(a, l, b, -ma, ma - mb, mb));
    }
    // The common sqrt((2L+1)/(4pi)) cancels the multipole prefactor.
    return result;
  }

  struct Radial {
    int degree;
    std::array<double, 3> factors;
    int count;
  };
  static Radial Orbital(int kappa, double exponent, bool small,
                        bool laplacian = false) {
    const auto l = Angular(kappa);
    if (small) {
      return kappa < 0
                 ? Radial{l + 1, {-2 * exponent}, 1}
                 : Radial{l - 1, {as<double>(2 * l + 1), -2 * exponent}, 2};
    }
    if (laplacian) {
      return {l, {-2 * exponent * (2 * l + 3), 4 * exponent * exponent}, 2};
    }
    return {l, {1}, 1};
  }
  static Radial Product(Radial a, Radial b) {
    Radial result{a.degree + b.degree, {}, a.count + b.count - 1};
    for (int i = 0; i < a.count; ++i) {
      for (int j = 0; j < b.count; ++j) {
        result.factors[i + j] += a.factors[i] * b.factors[j];
      }
    }
    return result;
  }
  static Radial Gradient(int p, int q, double a, double b, int l) {
    const int u = Angular(p), v = Angular(q);
    auto radial = Product({u - 1, {as<double>(u), -2 * a}, 2},
                          {v - 1, {as<double>(v), -2 * b}, 2});
    // Integrate the spherical Laplacian of the product against Y_lm.
    radial.factors[0] += (u * (u + 1) + v * (v + 1) - l * (l + 1)) * .5;
    return radial;
  }

  // Integrate the outer odd radial power first using a finite upper-gamma
  // sum. Both orderings use positive terms, even for very unequal exponents.
  struct Moments {
    Moments(double a, double b, int max_power) {
      const auto inverse = 1 / (a + b);
      const std::array inverse_exponents{1 / a, 1 / b};
      double half_gamma = std::sqrt(std::numbers::pi * inverse) * .25;
      for (int sum = 0; sum <= max_power; ++sum) {
        for (std::size_t side = 0; side < 2; ++side) {
          const double base = half_gamma * inverse_exponents[side];
          values[side][sum][0] = base;
          for (int n = 1; n <= sum; ++n) {
            values[side][sum][n] = base + n * inverse_exponents[side] *
                                              values[side][sum - 1][n - 1];
          }
        }
        half_gamma *= (sum + .5) * inverse;
      }
    }
    double Outer(int inside, int outside, int side) const {
      return values[side][inside + outside][outside];
    }
    double Both(int p, int q, int l, int inner, int outer) const {
      return Outer((p + l + 2 + inner) / 2, (q - l + outer) / 2, 1) +
             Outer((q + l + 2 + inner) / 2, (p - l + outer) / 2, 0);
    }
    double Evaluate(Radial a, Radial b, int l, bool distance) const {
      double result = 0;
      for (int i = 0; i < a.count; ++i) {
        if (a.factors[i] == 0) {
          continue;
        }
        for (int j = 0; j < b.count; ++j) {
          if (b.factors[j] == 0) {
            continue;
          }
          const auto p = a.degree + 2 * i, q = b.degree + 2 * j;
          const auto value = distance ? Both(p, q, l, 2, 0) / (2 * l + 3) -
                                            Both(p, q, l, 0, 2) / (2 * l - 1)
                                      : Both(p, q, l, 0, 0);
          result += a.factors[i] * b.factors[j] * value;
        }
      }
      return result;
    }
    static constexpr auto kExtent = 2 * kAngularLimit + 5;
    std::array<std::array<std::array<double, kExtent>, kExtent>, 2> values;
  };

 public:
  // All operators on this quartet share the same two radial Gaussian pairs.
  class Quartet {
    friend class AtomicRadialIntegral;

   public:
    Quartet(Primitive p, Primitive q, Primitive r, Primitive s, int angular)
        : primitives_{p, q, r, s},
          direct_(p.exponent + q.exponent, s.exponent + r.exponent,
                  angular + 4),
          exchange_(p.exponent + r.exponent, s.exponent + q.exponent,
                    angular + 4) {}

   private:
    std::array<Primitive, 4> primitives_;
    Moments direct_, exchange_;
  };

 private:
  int Last() const {
    return std::min(
        2 * kAngularLimit + 1,
        std::abs(target_) + std::abs(source_) - 1 + (op_ >= Operator::kGaunt));
  }
  Expansion coefficients_{};
  int target_ = 0, source_ = 0, last_ = 0;
  std::array<std::size_t, 4> roles_{};
  bool exchange_ = false;
  Operator op_ = Operator::kCoulomb;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_ATOMIC_RADIAL_HPP
