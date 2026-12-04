#ifndef AUTOQC_CI_DMRG_OCCUPATION_HPP
#define AUTOQC_CI_DMRG_OCCUPATION_HPP

#include <cstddef>
#include <cstdint>
#include <optional>

#include "utils/ndarray.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <block2.hpp>
#include <memory>
#include <memory_resource>
#include <string>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#endif

namespace autoqc {

struct DMRGChargeDefects {
  std::size_t holes = 0;
  std::size_t particles = 0;
  constexpr bool operator==(const DMRGChargeDefects&) const = default;
};

enum class DMRGOccupationProjection : std::uint8_t {
  kCAS,
  kExternal,
  kSinglesDoubles,
};

// Orbital counts in I | A | E order. The frozen orbitals are absent.
struct DMRGOccupation {
  std::size_t inactive = 0;
  std::size_t active = 0;
  std::size_t external = 0;
  std::size_t active_electrons = 0;
  std::size_t capacity = 0;

  constexpr bool operator==(const DMRGOccupation&) const = default;

  static constexpr std::size_t kMaxDefects = 2;

  constexpr std::size_t SiteCount() const {
    return ArraySizeAdd(ArraySizeAdd(inactive, active), external);
  }
  constexpr std::size_t TotalElectrons() const {
    return ArraySizeAdd(ArrayMultiply(inactive, capacity), active_electrons);
  }
  constexpr void Validate() const {
    ArrayRequire((capacity == 1 || capacity == 2) && active != 0 &&
                     active_electrons <= ArrayMultiply(active, capacity),
                 ArrayErrorCode::kShape);
    (void)ArrayMultiply(SiteCount(), capacity);
  }
  constexpr bool Allows(DMRGChargeDefects d) const {
    if (d.holes > kMaxDefects || d.particles > kMaxDefects ||
        d.holes > ArrayMultiply(inactive, capacity) ||
        d.particles > ArrayMultiply(external, capacity)) {
      return false;
    }
    const auto occupied = ArraySizeAdd(active_electrons, d.holes);
    return d.particles <= occupied &&
           occupied - d.particles <= ArrayMultiply(active, capacity);
  }
  constexpr bool Contains(DMRGChargeDefects d,
                          DMRGOccupationProjection projector) const {
    if (!Allows(d)) {
      return false;
    }
    const bool cas = d == DMRGChargeDefects{};
    switch (projector) {
      case DMRGOccupationProjection::kCAS:
        return cas;
      case DMRGOccupationProjection::kExternal:
        return !cas;
      case DMRGOccupationProjection::kSinglesDoubles:
        return true;
    }
    return false;
  }
};

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

// Same bounds for ordinary chains and chains with either endpoint fused.
// Empty exact sectors are legal and have no target at the last cut.
template <class S, class Info = block2::MPSInfo<S>>
class DMRGOccupationMPSInfo final : public Info {
 public:
  using Basis = std::vector<std::shared_ptr<block2::StateInfo<S>>>;

  template <class Target>
  DMRGOccupationMPSInfo(DMRGOccupation occupation,
                        std::optional<DMRGChargeDefects> exact, S vacuum,
                        const Target& target, const Basis& basis,
                        std::size_t inactive_sites, std::size_t external_sites,
                        PmrResource& resource)
      : Info(SiteCount(basis), vacuum, target, basis, false),
        occupation_(occupation),
        exact_(exact),
        inactive_sites_(SiteExtent(occupation.inactive, inactive_sites)),
        external_sites_(SiteExtent(occupation.external, external_sites)),
        resource_(resource) {
    occupation_.Validate();
    ArrayRequire(basis.size() == ArraySizeAdd(ArraySizeAdd(inactive_sites_,
                                                           occupation.active),
                                              external_sites_),
                 ArrayErrorCode::kShape);
    this->set_bond_dimension_fci();
  }

  void set_bond_dimension_full_fci(S left_vacuum, S right_vacuum) override {
    using State = block2::StateInfo<S>;
    if (left_vacuum == S(S::invalid)) {
      left_vacuum = this->vacuum;
    }
    if (right_vacuum == S(S::invalid)) {
      right_vacuum = this->vacuum;
    }
    const auto n = as<std::size_t>(this->n_sites);
    const auto make = [&](auto&& value) {
      return std::allocate_shared<State>(
          std::pmr::polymorphic_allocator<State>(&resource_),
          std::forward<decltype(value)>(value));
    };
    const auto trim = [&](State& state, bool left, std::size_t traversed) {
      const auto sites = left ? inactive_sites_ : external_sites_;
      if (traversed > sites) {
        return;
      }
      const auto expected =
          left && traversed ? (sites == 1 ? occupation_.inactive : traversed) *
                                  occupation_.capacity
                            : 0UZ;
      const auto required = exact_ ? (left ? exact_->holes : exact_->particles)
                                   : DMRGOccupation::kMaxDefects;
      const auto origin = left ? left_vacuum.n() : right_vacuum.n();
      for (int q = 0; q < state.n; ++q) {
        const auto number = as<std::int64_t>(state.quanta[q].n()) - origin;
        const auto defect = left ? as<std::int64_t>(expected) - number : number;
        if (defect < 0 || !std::in_range<std::size_t>(defect) ||
            as<std::size_t>(defect) > required ||
            (exact_ && traversed == sites &&
             as<std::size_t>(defect) != required)) {
          state.n_states[q] = 0;
        }
      }
      state.collect();
    };
    this->left_dims_fci[0] = make(left_vacuum);
    trim(*this->left_dims_fci[0], true, 0);
    for (auto i = 0UZ; i < n; ++i) {
      this->left_dims_fci[i + 1] = make(State::tensor_product(
          *this->left_dims_fci[i], *this->basis[i], S(S::invalid)));
      trim(*this->left_dims_fci[i + 1], true, i + 1);
    }
    this->right_dims_fci[n] = make(right_vacuum);
    trim(*this->right_dims_fci[n], false, 0);
    for (auto i = n; i != 0; --i) {
      this->right_dims_fci[i - 1] = make(State::tensor_product(
          *this->basis[i - 1], *this->right_dims_fci[i], S(S::invalid)));
      trim(*this->right_dims_fci[i - 1], false, n - i + 1);
    }
  }

  std::shared_ptr<block2::MPSInfo<S>> shallow_copy(
      const std::string& tag) const override {
    auto result = std::allocate_shared<DMRGOccupationMPSInfo>(
        std::pmr::polymorphic_allocator<DMRGOccupationMPSInfo>(&resource_),
        *this);
    result->tag = tag;
    this->shallow_copy_to(result);
    return result;
  }

 private:
  static int SiteCount(const Basis& basis) {
    ArrayRequire(std::in_range<int>(basis.size()), ArrayErrorCode::kOverflow);
    return as<int>(basis.size());
  }

  static std::size_t SiteExtent(std::size_t orbitals, std::size_t sites) {
    ArrayRequire(sites == orbitals || (orbitals > 1 && sites == 1),
                 ArrayErrorCode::kShape);
    return sites;
  }

  DMRGOccupation occupation_;
  std::optional<DMRGChargeDefects> exact_;
  std::size_t inactive_sites_;
  std::size_t external_sites_;
  PmrResource& resource_;
};

#endif

}  // namespace autoqc

#endif  // AUTOQC_CI_DMRG_OCCUPATION_HPP
