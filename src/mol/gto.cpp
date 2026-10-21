#include "mol/gto.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>

#include "mol/basis.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

static long double AngularLogNorm(std::array<std::uint32_t, 3> powers) {
  const auto l = ArraySizeAdd(ArraySizeAdd(powers[0], powers[1]), powers[2]);
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  long double result =
      std::lgamma(static_cast<long double>(l) + 1.5L) - std::log(2.L);
  for (auto power : powers) {
    result -= std::lgamma(static_cast<long double>(power) + .5L);
  }
  return result / 2;
}
double CartesianAngularNormalization(std::array<std::uint32_t, 3> powers) {
  return static_cast<double>(std::exp(AngularLogNorm(powers)));
}

static void CompensatedAdd(long double value, long double& sum,
                           long double& correction) {
  const auto next = sum + value;
  correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                 : (value - next) + sum;
  sum = next;
}
void NormalizeRadialCoefficientsInto(BasisView basis, std::size_t shell_index,
                                     std::span<double> output) {
  ArrayRequire(shell_index < basis.shells.size(), ArrayErrorCode::kBounds);
  auto selected = basis;
  selected.shells = basis.shells.subspan(shell_index, 1);
  ValidateBasis(selected);
  const auto& shell = selected.shells[0];
  ArrayRequire(output.size() == ArrayMultiply(shell.nprim, shell.nctr));
  ArrayRequire(
      !ArrayRangesOverlap(output.data(), output.size_bytes(),
                          basis.exponents.data(),
                          basis.exponents.size_bytes()) &&
          !ArrayRangesOverlap(output.data(), output.size_bytes(),
                              basis.coefficients.data(),
                              basis.coefficients.size_bytes()) &&
          !ArrayRangesOverlap(output.data(), output.size_bytes(),
                              basis.shells.data(), basis.shells.size_bytes()),
      ArrayErrorCode::kAliasing);
  const auto exponents =
      basis.exponents.subspan(shell.exponent_offset, shell.nprim);
  const auto coefficients =
      basis.coefficients.subspan(shell.coefficient_offset, output.size());
  const long double power = static_cast<long double>(shell.l) + 1.5L;
  for (std::size_t c = 0; c < shell.nctr; ++c) {
    double scale = 0;
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      scale = std::max(scale, std::abs(coefficients[c * shell.nprim + p]));
    }
    long double norm = 0, correction = 0, absolute_sum = 0;
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      const long double cp =
          static_cast<long double>(coefficients[c * shell.nprim + p]) / scale;
      for (std::size_t q = 0; q <= p; ++q) {
        const long double cq =
            static_cast<long double>(coefficients[c * shell.nprim + q]) / scale;
        const long double a = exponents[p], b = exponents[q];
        const auto ratio =
            std::sqrt(std::min(a, b)) / std::sqrt(std::max(a, b));
        const auto overlap = std::pow(2 * ratio / (1 + ratio * ratio), power);
        const auto term = (p == q ? 1.L : 2.L) * cp * cq * overlap;
        absolute_sum += std::abs(term);
        CompensatedAdd(term, norm, correction);
      }
    }
    norm += correction;
    // shortcut: reject cancellation near extended roundoff; use higher
    // precision when such contractions are required instead of returning a
    // spurious norm.
    ArrayRequire(std::isfinite(norm) &&
                     norm > 32 * std::numeric_limits<long double>::epsilon() *
                                absolute_sum,
                 ArrayErrorCode::kNumeric);
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      const long double cp =
          static_cast<long double>(coefficients[c * shell.nprim + p]) / scale;
      if (cp == 0) {
        output[c * shell.nprim + p] = 0;
        continue;
      }
      const auto log_primitive =
          (std::log(2.L) +
           power * (std::log(2.L) +
                    std::log(static_cast<long double>(exponents[p]))) -
           std::lgamma(power)) /
          2;
      const auto value = std::copysign(
          std::exp(std::log(std::abs(cp)) + log_primitive - std::log(norm) / 2),
          cp);
      ArrayRequire(std::isfinite(value) &&
                       std::abs(value) <= std::numeric_limits<double>::max(),
                   ArrayErrorCode::kNumeric);
      const auto coefficient = static_cast<double>(value);
      ArrayRequire(coefficient != 0, ArrayErrorCode::kNumeric);
      output[c * shell.nprim + p] = coefficient;
    }
  }
}

// Expand the associated Legendre polynomial and (x+i*y)^m, then divide by
// each Cartesian angular norm. Accumulation stays extended through
// cancellation.
static long double SolidHarmonic(std::uint32_t angular, int signed_m,
                                 std::array<std::uint32_t, 3> powers,
                                 const std::array<long double, 49>& factorial) {
  const int l = static_cast<int>(angular), m = std::abs(signed_m);
  const int x = static_cast<int>(powers[0]), y = static_cast<int>(powers[1]);
  long double sum = 0, correction = 0;
  for (int k = 0; k <= (l - m) / 2; ++k) {
    for (int j = 0; j <= m; ++j) {
      if ((j % 2 == 0) != (signed_m >= 0) || x - m + j < 0 || y - j < 0 ||
          (x - m + j) % 2 || (y - j) % 2) {
        continue;
      }
      const int ix = (x - m + j) / 2, iy = (y - j) / 2, iz = k - ix - iy;
      if (iz < 0) {
        continue;
      }
      const auto term =
          factorial[2 * l - 2 * k] * factorial[m] /
          (std::ldexp(1.L, l) * factorial[l - k] * factorial[l - m - 2 * k] *
           factorial[ix] * factorial[iy] * factorial[iz] * factorial[j] *
           factorial[m - j]);
      CompensatedAdd((k + j / 2) % 2 ? -term : term, sum, correction);
    }
  }
  const auto norm =
      std::sqrt((2 * l + 1) * factorial[l - m] /
                (4 * std::numbers::pi_v<long double> * factorial[l + m]));
  return (sum + correction) * norm * (m == 0 ? 1.L : std::sqrt(2.L));
}
void CartesianToSphericalInto(std::uint32_t l, NDArray<double, 2> output) {
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  const auto cart = AngularSize(l, AoRepresentation::kCartesian),
             sph = AngularSize(l, AoRepresentation::kSpherical);
  ArrayRequire(!output.IsDistributed() && output.shape()[0] == cart &&
               output.shape()[1] == sph);
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  std::array<long double, 49> factorial{};
  factorial[0] = 1;
  for (std::size_t i = 1; i < factorial.size(); ++i) {
    factorial[i] = factorial[i - 1] * i;
  }
  for (std::size_t a = 0; a < cart; ++a) {
    const auto powers = CartesianPowers(l, a);
    const auto angular_norm = std::exp(AngularLogNorm(powers));
    for (std::size_t b = 0; b < sph; ++b) {
      output.At({a, b}) = static_cast<double>(
          SolidHarmonic(l, SphericalMagneticNumber(l, b), powers, factorial) /
          angular_norm);
    }
  }
}

void SphericalToSpinorInto(std::uint32_t l,
                           NDArray<std::complex<double>, 2> output, int kappa) {
  const auto spinor = SpinorAngularSize(l, kappa),
             sph = AngularSize(l, AoRepresentation::kSpherical);
  ArrayRequire(!output.IsDistributed() && output.shape()[0] == 2 * sph &&
               output.shape()[1] == spinor);
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  for (std::size_t column = 0; column < spinor; ++column) {
    const auto label = LabelSpinor(l, column, kappa);
    for (int spin = 0; spin < 2; ++spin) {
      const int magnetic = (label.two_mj + (spin == 0 ? -1 : 1)) / 2;
      const auto ll = static_cast<double>(2 * l + 1);
      const double fraction =
          (ll + (spin == 0 ? 1 : -1) * label.two_mj) / (2 * ll);
      const double cg = label.kappa < 0
                            ? std::sqrt(fraction)
                            : (spin == 0 ? -1 : 1) * std::sqrt(1 - fraction);
      for (std::size_t row = 0; row < sph; ++row) {
        const int real_m = SphericalMagneticNumber(l, row);
        std::complex<double> value{};
        if (magnetic == 0 && real_m == 0) {
          value = cg;
        } else if (magnetic != 0 && std::abs(real_m) == std::abs(magnetic)) {
          const auto coefficient = cg * std::numbers::sqrt2 / 2 *
                                   (magnetic > 0 && magnetic % 2 ? -1 : 1);
          value = real_m > 0
                      ? std::complex<double>(coefficient, 0)
                      : std::complex<double>(
                            0, magnetic > 0 ? coefficient : -coefficient);
        }
        output.At({static_cast<std::size_t>(spin) * sph + row, column}) = value;
      }
    }
  }
}
}  // namespace autoqc
