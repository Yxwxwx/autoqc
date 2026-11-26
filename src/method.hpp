#ifndef AUTOQC_METHOD_HPP
#define AUTOQC_METHOD_HPP

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "utils/point_group.hpp"

namespace autoqc {

// Only missing numerical profiles inherit this compiler-visible build request.
enum class WickMethodKind : std::uint8_t { kMP = 0, kCC = 1 };
template <WickMethodKind kind, std::size_t order>
struct WickBuildRequest {};

struct NoSpinRestriction {};
struct FixedSz {};
struct FixedTotalSpin {};
struct NoTimeReversalReduction {};
struct RequireTimeReversal {};
struct MatterAction {};
template <class Group, class Spin = NoSpinRestriction,
          class Antiunitary = NoTimeReversalReduction,
          class Action = MatterAction>
struct SymmetrySpec {
  using GroupType = Group;
  using SpinType = Spin;
  using AntiunitaryType = Antiunitary;
  using ActionType = Action;
};
using NoSymmetry = SymmetrySpec<PointGroupTable<PointGroup::kC1>>;

template <std::size_t n>
struct MPSpec {
  static_assert(n >= 1);
  static constexpr std::size_t kPerturbationOrder = n;
};
struct HylleraasMP2Spec {};
template <class Specification>
struct OrbitalOptimizedSpec {
  using SpecificationType = Specification;
};
enum class CCSinglesPolicy : std::uint8_t { kKeep, kOmit };
template <std::size_t rank>
struct CCSpec {
  static_assert(rank >= 1);
  static constexpr std::size_t kExcitationRank = rank;
  static constexpr CCSinglesPolicy kSinglesPolicy = CCSinglesPolicy::kKeep;
};
struct CCDSpec {
  static constexpr std::size_t kExcitationRank = 2;
  static constexpr CCSinglesPolicy kSinglesPolicy = CCSinglesPolicy::kOmit;
};
template <class Reference, class Specification>
struct CorrelatedWaveFunction {
  using ReferenceType = Reference;
  using SpecificationType = Specification;
};

// A binding is available only when its numerical adapter is actually supplied.
// Static compatibility is not a certificate of molecular symmetry or
// convergence.
template <class H, class W, class S, class Backend>
struct MethodBindingTraits {
  static constexpr bool kValid = false;
};

template <class H, class W, class S = NoSymmetry>
struct Method {
  using HamiltonianType = H;
  using WaveFunctionType = W;
  using SymmetryType = S;
  template <class Backend>
    requires MethodBindingTraits<std::remove_cv_t<H>, W, S, Backend>::kValid
  static auto Bind(H& hamiltonian, Backend& backend) {
    return MethodBindingTraits<std::remove_cv_t<H>, W, S, Backend>::Bind(
        hamiltonian, backend);
  }
  template <class Backend>
  static auto Bind(H&&, Backend&) = delete;
  template <class Backend>
  static auto Bind(H&, Backend&&) = delete;
};

}  // namespace autoqc
#endif  // AUTOQC_METHOD_HPP
