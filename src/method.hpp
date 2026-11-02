#ifndef AUTOQC_METHOD_HPP
#define AUTOQC_METHOD_HPP

#include <type_traits>

#include "utils/point_group.hpp"

namespace autoqc {

struct NoSpinRestriction {};
struct FixedSz {};
struct FixedTotalSpin {};
struct NoTimeReversalReduction {};
struct RequireTimeReversal {};
struct MatterAction {};
struct JointMatterPhotonAction {};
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
