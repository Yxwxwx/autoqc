#ifndef AUTOQC_MOL_AUTOAUX_HPP
#define AUTOQC_MOL_AUTOAUX_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <span>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "utils/cast.hpp"

namespace autoqc {

// BSE and runtime custom bases use one prescription. Only the first
// exponent and length vary within each even-tempered angular channel.
struct AutoAuxPlan {
  struct Channel {
    double first = 0;
    std::size_t count = 0;
  };
  std::uint32_t element = 0;
  std::size_t size = 0;
  std::array<Channel, 25> channels{};

  static constexpr std::size_t Valence(std::uint32_t z) {
    return z <= 2 ? 0 : z <= 20 ? 1 : z <= 56 ? 2 : 3;
  }
  constexpr double Ratio(std::size_t l) const {
    constexpr std::array kRatio{1.8, 2., 2.2, 2.2, 2.2, 2.3, 3., 3.};
    return kRatio[l <= 2 * Valence(element) ? 0
                                            : std::min(l, kRatio.size() - 1)];
  }
  constexpr std::size_t NumShells() const {
    ArrayRequire(
        element > 0 && element <= 118 && size && size <= channels.size(),
        ArrayErrorCode::kLayout);
    std::size_t count = 0;
    for (auto i = 0UZ; i < size; ++i) {
      ArrayRequire(channels[i].count > 0, ArrayErrorCode::kLayout);
      ArrayRequire(channels[i].first > 0 &&
                       channels[i].first <= std::numeric_limits<double>::max(),
                   ArrayErrorCode::kNumeric);
      count = ArraySizeAdd(count, channels[i].count);
    }
    return count;
  }
  MemoryResult<BasisData> Build(BasisDigest source, Allocator allocator) const {
    const auto count = NumShells();
    auto result = BasisData::Allocate({count, count, 1}, allocator);
    if (result) {
      auto& basis = result.Value();
      basis.coefficients_.Data()[0] = 1.;
      ForEach([&](const auto& shell, double exponent) {
        basis.shells_.Data()[shell.exponent_offset] = shell;
        basis.exponents_.Data()[shell.exponent_offset] = exponent;
      });
      basis.Identify(source, BasisTransform::kPreserve);
    }
    return result;
  }
  template <class Emit>
  constexpr void ForEach(Emit&& emit) const {
    (void)NumShells();
    std::size_t offset = 0;
    for (auto l = 0UZ; l < size; ++l) {
      const auto [first, count] = channels[l];
      const auto end = ArraySizeAdd(offset, count);
      auto exponent = first;
      // Preserve the ascending multiplication order, expose tight first.
      for (auto i = end; i > offset; --i) {
        emit(RadialShell{element, as<std::uint32_t>(l), 1, 1, i - 1, 0},
             exponent);
        if (i > offset + 1) {
          ArrayRequire(
              exponent <= std::numeric_limits<double>::max() / Ratio(l),
              ArrayErrorCode::kNumeric);
          exponent *= Ratio(l);
        }
      }
      offset = end;
    }
  }
};

// Stoychev, Auer & Neese, JCTC 13, 554 (2017), doi:10.1021/acs.jctc.6b01041.
// ORCA AutoAuxSize=1, tight B. The effective exponent matches <r>.
inline AutoAuxPlan PrepareAutoAux(BasisView orbital, std::uint32_t z,
                                  std::pmr::memory_resource* resource) {
  struct Range {
    double lower = std::numeric_limits<double>::max();
    double upper = 0, effective = 0;
  };
  std::array<Range, 25> ranges{};
  std::size_t highest = 0;
  std::pmr::vector<double> normalized(resource);
  for (std::size_t i = 0; i < orbital.shells.size(); ++i) {
    const auto& shell = orbital.shells[i];
    if (shell.element != z) {
      continue;
    }
    const auto l = shell.l;
    ArrayRequire(l < ranges.size(), ArrayErrorCode::kLayout);
    highest = std::max(highest, as<std::size_t>(l));
    ArrayRequire(
        shell.nprim && ArraySizeAdd(shell.exponent_offset, shell.nprim) <=
                           orbital.exponents.size(),
        ArrayErrorCode::kLayout);
    const auto a =
        orbital.exponents.subspan(shell.exponent_offset, shell.nprim);
    auto& range = ranges[l];
    const auto [low, high] = std::ranges::minmax(a);
    range.lower = std::min(range.lower, low);
    range.upper = std::max(range.upper, high);
    if (shell.nprim == 1) {
      range.effective = std::max(range.effective, high);
      continue;
    }
    normalized.resize(ArrayMultiply(shell.nprim, shell.nctr));
    NormalizeRadialCoefficientsInto(orbital, i, normalized);
    for (std::size_t c = 0; c < shell.nctr; ++c) {
      const auto coeff =
          std::span(normalized).subspan(c * shell.nprim, shell.nprim);
      long double sum = 0, correction = 0;
      for (std::size_t p = 0; p < a.size(); ++p) {
        for (std::size_t q = 0; q <= p; ++q) {
          const auto exponent = as<long double>(a[p]) + a[q];
          GtoCompensatedAdd((p == q ? 1.L : 2.L) * coeff[p] * coeff[q] /
                                std::pow(exponent, as<int>(l) + 2),
                            sum, correction);
        }
      }
      // <r> Gamma(l+3/2) / Gamma(l+2) = 1 / sqrt(2 alpha_eff).
      const auto radius = (sum + correction) * std::tgamma(l + 1.5L) / 2;
      ArrayRequire(radius > 0 && std::isfinite(radius),
                   ArrayErrorCode::kNumeric);
      range.effective =
          std::max(range.effective, as<double>(0.5L / (radius * radius)));
    }
  }

  constexpr std::array kScale{20., 7., 4., 4., 3.5, 2.5, 2., 2.};
  const auto valence = AutoAuxPlan::Valence(z);
  const auto limit =
      std::min(2 * highest, std::max(2 * valence, highest + (z <= 18 ? 1 : 2)));
  ArrayRequire(limit < ranges.size(), ArrayErrorCode::kLayout);
  AutoAuxPlan result{z, limit + 1};
  for (std::size_t l = 0; l <= limit; ++l) {
    Range pair;
    for (std::size_t i = 0; i <= highest; ++i) {
      for (std::size_t j = i; j <= highest; ++j) {
        if (j - i > l || i + j < l || ranges[i].upper == 0. ||
            ranges[j].upper == 0.) {
          continue;
        }
        pair.lower = std::min(pair.lower, ranges[i].lower + ranges[j].lower);
        pair.upper = std::max(pair.upper, ranges[i].upper + ranges[j].upper);
        pair.effective =
            std::max(pair.effective, ranges[i].effective + ranges[j].effective);
      }
    }
    const bool tight = l <= 2 * valence;
    const auto upper = tight ? std::min(kScale[l] * pair.effective, pair.upper)
                             : pair.effective;
    ArrayRequire(std::isfinite(upper) && upper > 0, ArrayErrorCode::kNumeric);
    auto& channel = result.channels[l];
    channel.first = pair.lower;
    for (double a = pair.lower;; a *= result.Ratio(l)) {
      ArrayRequire(std::isfinite(a) && a > 0, ArrayErrorCode::kNumeric);
      ++channel.count;
      if (a >= upper * (1 - 16 * std::numeric_limits<double>::epsilon())) {
        break;
      }
    }
  }

  return result;
}
}  // namespace autoqc
#endif  // AUTOQC_MOL_AUTOAUX_HPP
