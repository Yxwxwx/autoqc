#ifndef AUTOQC_MOL_AUXILIARY_HPP
#define AUTOQC_MOL_AUXILIARY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/basis_catalog.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"

namespace autoqc {

// One auxiliary assignment per orbital center. Keep ghosts, omit bare nuclei.
// A borrowed Mole's allocator dies with its descriptor. Give the owned
// auxiliary data a resource lease in that case.
class AuxiliaryBasis {
 public:
  explicit AuxiliaryBasis(const Mole& primary, std::string_view name = {})
      : owner_(primary.ResourceOwner()
                   ? primary.ResourceOwner()
                   : MoleOwner::Create(primary.View().max_memory)),
        resource_(owner_->GetAllocator()),
        payloads_(&resource_),
        names_(&resource_) {
    const auto input = primary.View();
    const auto allocator = owner_->GetAllocator();
    const bool automatic = CompareBasisName(name, "autoaux") == 0;
    const auto* requested =
        name.empty() || automatic ? nullptr : &FindBasis(name);
    std::pmr::vector<CenterBasis> centers(&resource_);
    std::pmr::vector<BasisView> views(&resource_);
    for (const auto center : input.assignments) {
      if (!center.HasBasis()) {
        centers.push_back(center);
        continue;
      }
      const auto z = center.element;
      std::size_t prev = 0;
      while (prev < centers.size() &&
             (input.assignments[prev].element != z ||
              input.assignments[prev].basis_slot != center.basis_slot)) {
        ++prev;
      }
      if (prev < centers.size()) {
        centers.push_back(centers[prev]);
        continue;
      }
      const auto orbital = input.bases[center.basis_slot];
      const auto* entry = name.empty() ? DefaultFit(orbital, z) : requested;
      if (entry) {
        (void)ElementShells(*entry, z);
        const auto found = std::ranges::find(names_, entry->name);
        if (found != names_.end()) {
          centers.push_back({z, as<std::size_t>(found - names_.begin())});
          continue;
        }
      }
      auto data = entry ? LoadMoleBasis({entry, {}, {}}, allocator,
                                        primary.MaxMemoryBytes())
                        : AutoAux(orbital, z, allocator);
      if (!data) {
        throw std::bad_alloc{};
      }
      centers.push_back({z, views.size()});
      payloads_.push_back(std::move(data).Value());
      views.push_back(payloads_.back().View());
      names_.push_back(entry ? entry->name : "autoaux");
    }
    ArrayRequire(!views.empty(), ArrayErrorCode::kLayout);
    molecule_.emplace(centers, views, input.centers, input.charge,
                      LengthUnit::kBohr, allocator, input.max_memory);
  }

  MoleView View() const& {
    return molecule_->View();
  }
  MoleView View() const&& = delete;

  std::string_view Name(std::size_t center) const {
    const auto assignments = View().assignments;
    ArrayRequire(center < assignments.size(), ArrayErrorCode::kBounds);
    const auto slot = assignments[center].basis_slot;
    return slot == kNoBasis ? std::string_view{} : names_[slot];
  }

 private:
  // Match the actual orbital payload, never infer a family from AO counts.
  const BasisCatalogEntry* DefaultFit(BasisView orbital, std::uint32_t z) {
    for (const auto& entry : kBasisCatalog) {
      if (!entry.reason.empty() || entry.Identity() != orbital.identity) {
        continue;
      }
      for (const auto suffix : {"-jkfit", "-rifit", ""}) {
        std::pmr::string key(entry.name, &resource_);
        if (*suffix) {
          key.append(suffix);
        } else if (entry.name.starts_with("def2-") ||
                   entry.name.starts_with("sto-") || entry.name == "3-21g" ||
                   entry.name.starts_with("6-31")) {
          key = "def2-universal-jkfit";
        } else {
          break;
        }
        try {
          const auto& fit = FindBasis(key);
          (void)ElementShells(fit, z);
          return &fit;
        } catch (const BasisError&) {
          // Missing family or element in the installed BSE snapshot.
        }
      }
      break;
    }
    return nullptr;
  }

  // Stoychev, Auer & Neese, JCTC 13, 554 (2017), doi:10.1021/acs.jctc.6b01041.
  // ORCA AutoAuxSize=1, tight B. The effective exponent matches <r>, so
  // scales as 1/<r>^2. Use all-electron Z as in BSE's AutoAux convention.
  MemoryResult<BasisData> AutoAux(BasisView orbital, std::uint32_t z,
                                  Allocator allocator) {
    struct Range {
      double lower = std::numeric_limits<double>::max();
      double upper = 0, effective = 0;
    };
    std::array<Range, 25> ranges{};
    std::size_t highest = 0;
    std::pmr::vector<double> normalized(&resource_);
    for (std::size_t i = 0; i < orbital.shells.size(); ++i) {
      const auto& shell = orbital.shells[i];
      if (shell.element != z) {
        continue;
      }
      const auto l = shell.l;
      highest = std::max(highest, as<std::size_t>(l));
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
    constexpr std::array kRatio{1.8, 2., 2.2, 2.2, 2.2, 2.3, 3., 3.};
    const std::size_t valence = z <= 2 ? 0 : z <= 20 ? 1 : z <= 56 ? 2 : 3;
    const auto limit = std::min(
        2 * highest, std::max(2 * valence, highest + (z <= 18 ? 1 : 2)));
    ArrayRequire(limit < ranges.size(), ArrayErrorCode::kLayout);
    std::pmr::vector<double> exponents(&resource_);
    std::pmr::vector<RadialShell> shells(&resource_);
    for (std::size_t l = 0; l <= limit; ++l) {
      Range pair;
      for (std::size_t i = 0; i <= highest; ++i) {
        for (std::size_t j = i; j <= highest; ++j) {
          if (j - i > l || i + j < l || !ranges[i].upper || !ranges[j].upper) {
            continue;
          }
          pair.lower = std::min(pair.lower, ranges[i].lower + ranges[j].lower);
          pair.upper = std::max(pair.upper, ranges[i].upper + ranges[j].upper);
          pair.effective = std::max(pair.effective,
                                    ranges[i].effective + ranges[j].effective);
        }
      }
      const bool tight = l <= 2 * valence;
      const auto upper = tight
                             ? std::min(kScale[l] * pair.effective, pair.upper)
                             : pair.effective;
      ArrayRequire(std::isfinite(upper) && upper > 0, ArrayErrorCode::kNumeric);
      const auto ratio =
          tight ? kRatio[0] : kRatio[std::min(l, kRatio.size() - 1)];
      const auto begin = exponents.size();
      for (double a = pair.lower;; a *= ratio) {
        ArrayRequire(std::isfinite(a), ArrayErrorCode::kNumeric);
        shells.push_back({z, as<std::uint32_t>(l), 1, 1, exponents.size(), 0});
        exponents.push_back(a);
        if (a >= upper * (1 - 16 * std::numeric_limits<double>::epsilon())) {
          break;
        }
      }
      std::ranges::reverse(std::span(exponents).subspan(begin));
    }
    constexpr std::array kUnit{1.};
    BasisView generated{shells, exponents, kUnit, {}};
    generated.identity.source_hash = orbital.identity.source_hash;
    generated.identity = IdentifyBasis(generated);
    return BasisData::Clone(generated, allocator);
  }

  std::shared_ptr<const MoleOwner> owner_;
  PmrResource resource_;
  std::pmr::vector<BasisData> payloads_;
  std::pmr::vector<std::string_view> names_;
  std::optional<Mole> molecule_;
};

}  // namespace autoqc
#endif  // AUTOQC_MOL_AUXILIARY_HPP
