#ifndef AUTOQC_MCSCF_STATES_HPP
#define AUTOQC_MCSCF_STATES_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

#include "method.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"

namespace autoqc {

enum class MCSCFActiveBackend : std::uint8_t { kSTP, kFCI, kDMRG, kCASSCF };
enum class MCSCFCIBasis : std::uint8_t { kSU2, kSz, kSpinor };
enum class MCSCFStatus : std::uint8_t {
  kConverged,
  kIterationLimit,
  kStepRejected
};

struct MCSCFWMKReport {
  std::size_t microsteps = 0, solves = 0, updates = 0, actions = 0;
  double reduction = 0.;
};

struct MCSCFRoot {
  std::uint16_t irrep;
  std::size_t index;
  std::optional<std::uint16_t> twice_spin;

  constexpr bool operator==(const MCSCFRoot&) const = default;
};

template <class Irrep>
  requires(std::integral<Irrep> || std::is_enum_v<Irrep>)
constexpr MCSCFRoot Root(Irrep irrep, std::size_t index,
                         std::optional<std::uint16_t> twice_spin = {}) {
  const auto label = as<std::uintmax_t>(irrep);
  ArrayRequire(label <= std::numeric_limits<std::uint16_t>::max(),
               ArrayErrorCode::kBounds);
  return {as<std::uint16_t>(label), index, twice_spin};
}

template <std::size_t n>
class MCSCFStates {
 public:
  explicit constexpr MCSCFStates(std::array<MCSCFRoot, n> roots)
      : roots_(roots) {
    ArrayRequire(n != 0, ArrayErrorCode::kShape);
    ratios_.fill(1.);
    for (auto i = 0UZ; i < n; ++i) {
      ArrayRequire(roots_[i].index < kMaxAllocation, ArrayErrorCode::kBounds);
      for (auto j = 0UZ; j < i; ++j) {
        ArrayRequire(roots_[i] != roots_[j], ArrayErrorCode::kLayout);
      }
    }
  }

  template <std::size_t count>
  constexpr MCSCFStates Weights(const std::array<double, count>& ratios) const {
    ArrayRequire(count == n, ArrayErrorCode::kShape);
    auto result = *this;
    if constexpr (count == n) {
      result.ratios_ = ratios;
      (void)result.Scale();
    }
    return result;
  }

  constexpr const std::array<MCSCFRoot, n>& Targets() const& {
    return roots_;
  }
  const std::array<MCSCFRoot, n>& Targets() const&& = delete;

  // Multiplicities describe disjoint, completed physical target levels.
  // The result contains the weight of one physical member of each level.
  constexpr std::array<double, n> MemberWeights(
      const std::array<std::size_t, n>& multiplicity) const {
    const auto scale = Scale();
    double sum = 0.;
    std::array<double, n> weights{};
    for (auto i = 0UZ; i < n; ++i) {
      ArrayRequire(multiplicity[i] != 0, ArrayErrorCode::kShape);
      weights[i] = ratios_[i] / scale;
      sum += weights[i] * as<double>(multiplicity[i]);
    }
    for (auto& weight : weights) {
      weight /= sum;
    }
    return weights;
  }

 private:
  constexpr double Scale() const {
    double maximum = 0.;
    for (auto value : ratios_) {
      ArrayRequire(value >= 0. && value <= std::numeric_limits<double>::max(),
                   ArrayErrorCode::kNumeric);
      maximum = std::max(maximum, value);
    }
    ArrayRequire(maximum > 0., ArrayErrorCode::kNumeric);
    return maximum;
  }

  std::array<MCSCFRoot, n> roots_;
  std::array<double, n> ratios_{};
};

template <class T>
concept MCSCFStateArgument =
    std::same_as<T, MCSCFRoot> || std::integral<T> || std::is_enum_v<T>;

template <MCSCFStateArgument... Target>
constexpr auto States(Target... targets) {
  constexpr auto n = sizeof...(Target);
  std::array<MCSCFRoot, n> roots{};
  std::array<bool, n> shorthand{};
  auto position = 0UZ;
  const auto append = [&]<class T>(T target) {
    if constexpr (std::same_as<T, MCSCFRoot>) {
      roots[position] = target;
    } else {
      const auto label = as<std::uintmax_t>(target);
      auto index = 0UZ;
      for (auto i = 0UZ; i < position; ++i) {
        index += shorthand[i] && roots[i].irrep == label;
      }
      roots[position] = Root(target, index);
      shorthand[position] = true;
    }
    ++position;
  };
  (append(targets), ...);
  return MCSCFStates(roots);
}

template <MCSCFStateArgument T, std::size_t n>
constexpr auto States(const std::array<T, n>& targets) {
  return std::apply([](auto... target) { return States(target...); }, targets);
}

struct MCSCFLevel {
  MCSCFRoot target;
  std::uint16_t partner_irrep;
  std::size_t multiplicity;
  double member_weight;
};

// Resolve representation and time-reversal closure before allocating root
// banks. Partner irrep may coincide with the target irrep; a Kramers level
// can still require two independent physical members in that case.
template <class Symmetry, bool spatial, std::size_t n>
constexpr auto MCSCFLevels(const MCSCFStates<n>& states, std::size_t electrons,
                           std::uint16_t default_twice_spin = 0) {
  using Group = typename Symmetry::GroupType;
  constexpr bool kDouble = requires { Group::kDoubleGroup; };
  constexpr bool kPaired =
      std::same_as<typename Symmetry::AntiunitaryType, RequireTimeReversal>;
  static_assert(!spatial || !kDouble);
  static_assert(!kPaired || kDouble);
  std::array<MCSCFLevel, n> levels{};
  std::array<std::size_t, n> multiplicities{};
  for (auto i = 0UZ; i < n; ++i) {
    auto root = states.Targets()[i];
    ArrayRequire(root.irrep < Group::kIrrepCount, ArrayErrorCode::kBounds);
    if constexpr (spatial) {
      root.twice_spin = root.twice_spin.value_or(default_twice_spin);
      ArrayRequire(*root.twice_spin <= electrons &&
                       (*root.twice_spin % 2 == electrons % 2),
                   ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(!root.twice_spin, ArrayErrorCode::kLayout);
      if constexpr (kDouble) {
        ArrayRequire(Group::CentralSign(root.irrep) == (electrons % 2 ? -1 : 1),
                     ArrayErrorCode::kLayout);
      }
    }
    const auto dual = kPaired ? Group::Dual(root.irrep) : root.irrep;
    auto members = std::size_t(Group::Dimension(root.irrep));
    if constexpr (kPaired) {
      if (dual != root.irrep) {
        members *= 2;
      } else if (electrons % 2 != 0) {
        members = std::max(2UZ, members);
      }
    }
    for (auto j = 0UZ; j < i; ++j) {
      const auto& prior = levels[j].target;
      ArrayRequire((prior.irrep != root.irrep && prior.irrep != dual) ||
                       prior.index != root.index ||
                       prior.twice_spin != root.twice_spin,
                   ArrayErrorCode::kLayout);
    }
    levels[i] = {root, dual, members, 0.};
    multiplicities[i] = members;
  }
  const auto weights = states.MemberWeights(multiplicities);
  for (auto i = 0UZ; i < n; ++i) {
    levels[i].member_weight = weights[i];
  }
  return levels;
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_STATES_HPP
