#ifndef AUTOQC_SCF_FUNCTIONAL_HPP
#define AUTOQC_SCF_FUNCTIONAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

class RkbJKWorkspace;

// An explicit physical model overrides the backend's local preparation layout.
template <class Model, class R, class = void>
struct SCFModelRepresentation {
  using Type = R;
};
template <class Model, class R>
struct SCFModelRepresentation<Model, R,
                              std::void_t<typename Model::Representation>> {
  using Type = typename Model::Representation;
};
template <class Backend, class Model>
using SCFModelSpace = AoSpace<
    typename ReferenceTraits<typename Backend::WaveFunctionType>::Species,
    typename SCFModelRepresentation<
        Model, typename Backend::CoulombRepresentation>::Type,
    typename Backend::Scalar>;

template <LapackScalar T>
using SCFFockHook = void (*)(SCFStateView<T>, NDArray<const T, 2>,
                             std::span<const JKOutput<T>>, std::span<T>);

// The original JK assembly, shared by prepared functionals and legacy hooks.
// Options are physical provider options (e.g. an RKB staging level), never a
// second coefficient applied to already assembled J/K.
template <class W, class Space, class JK, class DensityBlock, class... Options>
void SCFJKApplyInto(const AOFrame& integral_frame, JK& jk,
                    std::span<typename SpaceTraits<Space>::Scalar> values,
                    DensityBlock&& density_block,
                    SCFStateView<typename SpaceTraits<Space>::Scalar> state,
                    NDArray<const typename SpaceTraits<Space>::Scalar, 2> hcore,
                    std::span<typename SpaceTraits<Space>::Scalar> effective,
                    double scale, DensitySymmetry symmetry,
                    SCFFockHook<typename SpaceTraits<Space>::Scalar> fock,
                    const Options&... options) {
  using T = typename SpaceTraits<Space>::Scalar;
  using Binding = SCFSpaceBinding<W, Space>;
  constexpr auto rhs = Binding::kJKChannels;
  const auto m = integral_frame.dimension, count = ArrayMultiply(m, m);
  ArrayRequire(values.size() >= ArrayMultiply(2 * rhs, count),
               ArrayErrorCode::kWorkspace);
  std::array<DensityView<T>, rhs> densities;
  std::array<JKOutput<T>, rhs> outputs;
  for (std::size_t h = 0; h < rhs; ++h) {
    densities[h] = {integral_frame, density_block(h), symmetry};
    outputs[h] = {
        NDArray<T, 2>(values.subspan(2 * h * count, count), {m, m}),
        NDArray<T, 2>(values.subspan((2 * h + 1) * count, count), {m, m})};
  }
  std::array<JKOccupied<T>, rhs> occupied;
  if constexpr (!Binding::kSpinStacked && requires { jk.OccupiedColumns(); }) {
    const auto limit = jk.OccupiedColumns();
    if (limit) {
      for (auto h = 0UZ; h < rhs; ++h) {
        occupied[h] = SCFOccupiedColumns(state, h, densities[h].matrix,
                                         outputs[h].j, outputs[h].k, limit);
        if (!occupied[h].weight) {
          break;
        }
        densities[h].occupied = &occupied[h];
      }
    }
  }
  if constexpr (!std::is_same_v<
                    JK, JKWorkspace<typename Binding::IntegralScalar, T>> &&
                !std::is_same_v<JK, RkbJKWorkspace>) {
    CheckJKBindings(
        integral_frame, rhs, std::span<const DensityView<T>>(densities),
        std::span<const JKOutput<T>>(outputs), true, true, GtoWrite::kAssign);
  }
  ArrayRequire(std::isfinite(scale) && fock, ArrayErrorCode::kNumeric);
  jk.Compute(densities, outputs, true, true, GtoWrite::kAssign, options...);
  if (scale != 1) {
    for (const auto& output : outputs) {
      CopyInto(output.j.AsConst(), output.j, T{scale});
      CopyInto(output.k.AsConst(), output.k, T{scale});
    }
  }
  fock(state, hcore, outputs, effective);
}

// Synchronous, non-owning density functional. Space/coefficients are values;
// the prepared JK, scratch and numeric views must remain live during use.
// Static function hooks preserve extensions without a whole-method type key
// or a method instance. Dispatch happens once per matrix, never per integral.
template <class W, class Space, class JK, class ResponseOptions = std::tuple<>>
class SCFJKPotential {
 public:
  using Scalar = typename SpaceTraits<Space>::Scalar;
  using Binding = SCFSpaceBinding<W, Space>;
  static constexpr SCFResponseKind kResponseKind =
      SCFJKCapabilities<JK>::kResponseKind;
  using StateBlock = NDArray<const Scalar, 2> (*)(SCFStateView<Scalar>,
                                                  std::size_t);
  using DenseBlock = NDArray<const Scalar, 2> (*)(NDArray<const Scalar, 3>,
                                                  std::size_t);
  SCFJKPotential(
      MoleView molecule, Space space, AOFrame integral_frame,
      BasisDigest identity, JK& jk, std::span<Scalar> scratch, double scale = 1,
      SCFFockHook<Scalar> fock = &Binding::template FockInto<Scalar>,
      StateBlock state_block =
          [](SCFStateView<Scalar> state, std::size_t h) {
            return Binding::DensityBlock(state, h).AsConst();
          },
      DenseBlock dense_block = &Binding::template DensityBlock<Scalar>,
      DensitySymmetry response_symmetry = DensitySymmetry::kGeneral,
      ResponseOptions response_options = {})
      : space_(space),
        integral_frame_(integral_frame),
        identity_(identity),
        jk_(jk),
        scratch_(scratch),
        scale_(scale),
        fock_(fock),
        state_block_(state_block),
        dense_block_(dense_block),
        response_symmetry_(response_symmetry),
        response_options_(response_options) {
    ArrayRequire(response_symmetry <= DensitySymmetry::kHermitian,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(scale_) && fock_ && state_block_ && dense_block_,
                 ArrayErrorCode::kNumeric);
    space_.Validate(molecule);
    ArrayRequire(
        integral_frame_ == MakeAOFrame(molecule, integral_frame_.representation,
                                       integral_frame_.layout,
                                       integral_frame_.small_component_scale),
        ArrayErrorCode::kLayout);
    const auto frame = space_.Frame();
    if constexpr (Binding::kSpinStacked) {
      ArrayRequire(integral_frame_ ==
                       MakeAOFrame(molecule, AoRepresentation::kSpherical),
                   ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(frame == integral_frame_, ArrayErrorCode::kLayout);
    }
    const auto count =
        ArrayMultiply(integral_frame_.dimension, integral_frame_.dimension);
    ArrayRequire(
        scratch_.size() >= ArrayMultiply(2 * Binding::kJKChannels, count),
        ArrayErrorCode::kWorkspace);
  }
  AOFrame Frame() const {
    return space_.Frame();
  }
  const Space& SingleParticleSpace() const& {
    return space_;
  }
  const Space& SingleParticleSpace() const&& = delete;
  const BasisDigest& Identity() const {
    return identity_;
  }
  std::size_t MetadataBytes() const {
    return sizeof(*this);
  }
  std::span<Scalar> Scratch() const {
    return scratch_;
  }
  template <class... Options>
  void FockInto(SCFStateView<Scalar> state, NDArray<const Scalar, 2> hcore,
                std::span<Scalar> effective,
                DensitySymmetry symmetry = DensitySymmetry::kGeneral,
                const Options&... options) const {
    CheckState(state, hcore, effective);
    SCFJKApplyInto<W, Space>(
        integral_frame_, jk_, scratch_,
        [&](std::size_t h) { return state_block_(state, h); }, state, hcore,
        effective, scale_, symmetry, fock_, options...);
  }
  // A complete physical response, without hcore, damping or effective ROHF F.
  void operator()(const AOFrame& frame, NDArray<const Scalar, 3> density,
                  NDArray<Scalar, 3> output) const {
    const auto n = Frame().dimension;
    const std::array shape{Binding::kChannels, n, n};
    ArrayRequire(frame == Frame(), ArrayErrorCode::kLayout);
    ArrayRequire(std::ranges::equal(density.shape(), shape) &&
                     std::ranges::equal(output.shape(), shape),
                 ArrayErrorCode::kShape);
    ArrayRequire(output.IsContiguous(), ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, density);
    ArrayCheckScratch(scratch_, density, output);
    const auto values =
        output.Storage().subspan(output.Origin(), output.Size());
    const SCFStateView<Scalar> state{
        frame, Binding::kChannels, {}, values, {}, {}, {}};
    const std::array<Scalar, 1> zero{};
    std::apply(
        [&](const auto&... options) {
          SCFJKApplyInto<W, Space>(
              integral_frame_, jk_, scratch_,
              [&](std::size_t h) { return dense_block_(density, h); }, state,
              NDArray<const Scalar, 2>(zero, {n, n}, {0, 0}), values, scale_,
              response_symmetry_, fock_, options...);
        },
        response_options_);
  }

 private:
  void CheckState(SCFStateView<Scalar> state, NDArray<const Scalar, 2> hcore,
                  std::span<Scalar> effective) const {
    const auto n = Frame().dimension;
    const auto count = ArrayMultiply(Binding::kChannels, ArrayMultiply(n, n));
    ArrayRequire(state.frame == Frame() && state.channels == Binding::kChannels,
                 ArrayErrorCode::kLayout);
    ArrayRequire(state.density.size() == count && state.fock.size() == count &&
                     effective.size() == count && hcore.shape()[0] == n &&
                     hcore.shape()[1] == n,
                 ArrayErrorCode::kShape);
    ArrayRequire(
        !ArrayRangesOverlap(state.density.data(), state.density.size_bytes(),
                            state.fock.data(), state.fock.size_bytes()) &&
            !ArrayRangesOverlap(state.density.data(),
                                state.density.size_bytes(), effective.data(),
                                effective.size_bytes()) &&
            (effective.data() == state.fock.data() ||
             !ArrayRangesOverlap(state.fock.data(), state.fock.size_bytes(),
                                 effective.data(), effective.size_bytes())),
        ArrayErrorCode::kAliasing);
    ArrayCheckScratch(scratch_, hcore);
    ArrayCheckScratch(scratch_,
                      NDArray<const Scalar, 1>(state.density, {count}),
                      NDArray<Scalar, 1>(state.fock, {count}),
                      NDArray<Scalar, 1>(effective, {count}));
    for (std::size_t h = 0; h < state.channels; ++h) {
      ArrayCheckOutput(state.Fock(h), hcore, state.Density(h));
    }
  }
  Space space_;
  AOFrame integral_frame_;
  BasisDigest identity_;
  JK& jk_;
  std::span<Scalar> scratch_;
  double scale_;
  SCFFockHook<Scalar> fock_;
  StateBlock state_block_;
  DenseBlock dense_block_;
  DensitySymmetry response_symmetry_;
  [[no_unique_address]] ResponseOptions response_options_;
};

// Physical energy/Fock and its density response share the same prepared
// potential. Effective orbital operators are reference geometry, not dF/dD.
template <class Potential,
          DensitySymmetry density_symmetry = DensitySymmetry::kGeneral>
class SCFDeterminantFunctional {
 public:
  static_assert(density_symmetry <= DensitySymmetry::kHermitian);
  using Scalar = typename Potential::Scalar;
  using Binding = typename Potential::Binding;
  using EffectiveHook = void (*)(const SCFProblemView<Scalar>&,
                                 SCFStateView<Scalar>,
                                 std::span<const SCFOccupation>,
                                 std::span<Scalar>, std::span<Scalar>);
  SCFDeterminantFunctional(
      Potential& potential, SCFProblemView<Scalar> problem,
      std::span<const SCFOccupation> filling,
      std::optional<double> correction = std::nullopt,
      EffectiveHook effective = &Binding::EffectiveFockInto)
      : potential_(potential),
        problem_(problem),
        correction_(correction),
        effective_(effective) {
    ArrayRequire(potential.Frame() == problem.frame &&
                     filling.size() == Binding::kChannels && effective,
                 ArrayErrorCode::kLayout);
    std::ranges::copy(filling, filling_.begin());
    ArrayRequire(!correction || std::isfinite(*correction),
                 ArrayErrorCode::kNumeric);
    const auto n = problem.frame.dimension;
    for (auto matrix : {problem.overlap, problem.hcore}) {
      ArrayRequire(matrix.shape()[0] == n && matrix.shape()[1] == n,
                   ArrayErrorCode::kShape);
      ArrayCheckScratch(potential.Scratch(), matrix);
    }
    ArrayRequire(std::isfinite(problem.nuclear_energy),
                 ArrayErrorCode::kNumeric);
  }
  template <class... Options>
  void BuildInto(SCFStateView<Scalar> state, std::span<Scalar> effective,
                 DensitySymmetry symmetry, const Options&... options) const {
    if constexpr (std::is_same_v<typename Binding::Constraint, HighSpinRohf>) {
      ArrayRequire(
          !ArrayRangesOverlap(state.fock.data(), state.fock.size_bytes(),
                              effective.data(), effective.size_bytes()),
          ArrayErrorCode::kAliasing);
    }
    potential_.FockInto(state, problem_.hcore, effective, symmetry, options...);
    effective_(problem_, state, filling_, potential_.Scratch(), effective);
  }
  void operator()(SCFStateView<Scalar> state,
                  std::span<Scalar> effective) const {
    BuildInto(state, effective, density_symmetry);
  }
  const BasisDigest& Identity() const {
    return potential_.Identity();
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(sizeof(*this), potential_.MetadataBytes());
  }
  std::optional<double> EnergyCorrection(SCFStateView<Scalar>) const {
    return correction_;
  }
  double ClassicalEnergy() const {
    return problem_.nuclear_energy;
  }
  void AccumulateTraces(SCFStateView<Scalar> state, std::size_t channel,
                        double& energy, double& electrons) const {
    SCFAccumulateTraces(problem_, state, channel, energy, electrons);
  }
  double VariationalEnergy(SCFStateView<Scalar> state) const {
    return SCFEnergy(problem_, state);
  }
  double Energy(SCFStateView<Scalar> state) const {
    return VariationalEnergy(state) + correction_.value_or(0);
  }
  void ValidateProblem(const SCFProblemView<Scalar>& problem,
                       std::span<const SCFOccupation> filling) const {
    ArrayRequire(problem.frame == problem_.frame &&
                     problem.nuclear_energy == problem_.nuclear_energy &&
                     filling.size() == filling_.size(),
                 ArrayErrorCode::kLayout);
    const auto same = [](auto a, auto b) {
      return a.data() == b.data() && std::ranges::equal(a.shape(), b.shape()) &&
             std::ranges::equal(a.strides(), b.strides()) &&
             a.IsConjugated() == b.IsConjugated();
    };
    ArrayRequire(same(problem.overlap, problem_.overlap) &&
                     same(problem.hcore, problem_.hcore),
                 ArrayErrorCode::kLayout);
    for (std::size_t h = 0; h < filling.size(); ++h) {
      ArrayRequire(filling[h].count == filling_[h].count &&
                       filling[h].first == filling_[h].first &&
                       filling[h].weight == filling_[h].weight,
                   ArrayErrorCode::kLayout);
    }
  }
  void operator()(const AOFrame& frame, NDArray<const Scalar, 3> density,
                  NDArray<Scalar, 3> output) const {
    ApplyDensityResponseInto(frame, density, output);
  }
  void ApplyDensityResponseInto(const AOFrame& frame,
                                NDArray<const Scalar, 3> density,
                                NDArray<Scalar, 3> output) const {
    potential_(frame, density, output);
  }

 private:
  Potential& potential_;
  SCFProblemView<Scalar> problem_;
  std::array<SCFOccupation, Binding::kChannels> filling_{};
  std::optional<double> correction_;
  EffectiveHook effective_;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_FUNCTIONAL_HPP
