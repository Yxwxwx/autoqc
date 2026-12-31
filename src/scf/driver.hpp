#ifndef AUTOQC_SCF_DRIVER_HPP
#define AUTOQC_SCF_DRIVER_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hamiltonian.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/collective.hpp"
#include "scf/functional.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "scf/rkb.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "spaces.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

enum class SCFStabilityChannel : std::uint8_t {
  kInternal,
  kRHFSpinBreaking,
  kUHFSpinMixing,
  kUHFRealToComplex,
  kRHFRealToComplex
};

constexpr bool IsImaginaryStabilityChannel(SCFStabilityChannel channel) {
  return channel == SCFStabilityChannel::kUHFRealToComplex ||
         channel == SCFStabilityChannel::kRHFRealToComplex;
}

struct RkbSCFOrbitals;
struct SCFStabilityOptions;
struct SCFStableOPTOptions;

template <class W, class R, class T>
concept SCFReferenceCompatible =
    LapackScalar<T> && ReferenceTraits<W>::kValid &&
    std::same_as<typename ReferenceTraits<W>::Species, ElectronSpecies> &&
    std::same_as<typename ReferenceTraits<W>::Closure,
                 DeterminantClosure<typename ReferenceTraits<W>::Constraint>> &&
    LocalSectorCompatible<W, AoSpace<ElectronSpecies, R, T>>();

// Shared molecular preparation and execution; the included method supplies
// its physical Fock and occupation contract through CRTP hooks. The iteration
// kernel also accepts ordinary functions without requiring inheritance.
template <class Derived, LapackScalar T>
class HartreeFock : public SCFIndependentOrbitals {
  template <class, LapackScalar>
  friend class HartreeFock;

 public:
  using Scalar = T;
  using IntegralScalar = double;

 protected:
  // Optional provider diagnostics are values; legacy return types are ignored.
  template <class Prepare>
  static AtomicPreparationReport CollectPreparation(Prepare&& prepare) {
    if constexpr (std::is_same_v<
                      std::remove_cvref_t<decltype(std::forward<Prepare>(
                          prepare)())>,
                      AtomicPreparationReport>) {
      return std::forward<Prepare>(prepare)();
    } else {
      (void)std::forward<Prepare>(prepare)();
      return {};
    }
  }

 private:
  friend Derived;
  template <class D, class Wave, class Rep, LapackScalar S>
    requires SCFReferenceCompatible<Wave, Rep, S>
  friend class SCFReferenceDriver;
  template <class D, DiracOptions options, class Wave>
    requires(
        SCFReferenceCompatible<Wave, Rkb4C, std::complex<double>> &&
        std::same_as<typename ReferenceTraits<Wave>::Constraint, GeneralSpinor>)
  friend class RkbReferenceDriver;
  template <class D, class Wave>
    requires(
        SCFReferenceCompatible<Wave, Spinor2C, std::complex<double>> &&
        std::same_as<typename ReferenceTraits<Wave>::Constraint, KramersPaired>)
  friend class KramersReferenceDriver;
  explicit HartreeFock(const Mole& molecule)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        spin_(as<int>(molecule.View().electrons % 2)) {}

 protected:
  ~HartreeFock() = default;

 public:
  HartreeFock(const HartreeFock&) = delete;
  HartreeFock& operator=(const HartreeFock&) = delete;
  const SCFResult<Scalar>& LatestResult() const& {
    ArrayRequire(latest_result_.has_value(), ArrayErrorCode::kLayout);
    return *latest_result_;
  }
  const SCFResult<Scalar>& LatestResult() const&& = delete;
  template <class Source, class Models>
    requires SCFConstraintRelease<Source, Derived, Models>
  SCFResult<T> EmbedReference(const Source& source,
                              const SCFResult<T>& reference,
                              const Models& models) const {
    const auto& from = SCFSourceModel(models);
    const auto& to = SCFTargetModel(models);
    const auto& target = static_cast<const Derived&>(*this);
    ArrayRequire(reference.Report().converged &&
                     reference.Frame() == source.FrameFor(from) &&
                     reference.Identity() == from.Identity(source.Identity()),
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::in_range<std::int64_t>(molecule_.View().electrons),
                 ArrayErrorCode::kOverflow);
    const auto filling = Derived::Filling(
        static_cast<std::int64_t>(molecule_.View().electrons), spin_);
    ArrayRequire(reference.Channels() == filling.size(),
                 ArrayErrorCode::kLayout);
    for (std::size_t h = 0; h < filling.size(); ++h) {
      double count = 0;
      for (double value : reference.Occupations(h)) {
        count += value;
      }
      ArrayRequire(count == double(filling[h].count) * filling[h].weight,
                   ArrayErrorCode::kLayout);
    }
    return from.ReleaseReference(target, reference, to);
  }
  template <class Source, class OneBody>
    requires(SCFReferenceTransitionFor<Source, Derived>() ==
             SCFReferenceTransition::kUnpaired)
  SCFResult<T> EmbedReference(const Source& source,
                              const SCFResult<T>& reference,
                              const OneBody& hamiltonian) const {
    const auto& target = static_cast<const Derived&>(*this);
    const auto& source_model = SCFSourceModel(hamiltonian);
    const auto& target_model = SCFTargetModel(hamiltonian);
    if constexpr (requires {
                    source_model.ReleaseReference(target, reference,
                                                  target_model);
                  }) {
      ArrayRequire(
          reference.Report().converged &&
              reference.Frame() == source.FrameFor(source_model) &&
              reference.Identity() == source_model.Identity(source.Identity()),
          ArrayErrorCode::kLayout);
      return source_model.ReleaseReference(target, reference, target_model);
    }
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() == 1 &&
            reference.Frame() == source.Frame(source_model) &&
            reference.Frame() == Frame() &&
            reference.Molecule().View().state_hash ==
                molecule_.View().state_hash &&
            reference.Identity() == source_model.Identity(source.Identity()),
        ArrayErrorCode::kLayout);
    const auto identity = [&] {
      if constexpr (std::derived_from<Derived, RkbSCFOrbitals>) {
        constexpr auto physical = [] {
          using SourceModel = SCFSourceModelType<OneBody>;
          if constexpr (requires { SourceModel::kDiracOptions; }) {
            return SourceModel::kDiracOptions;
          } else {
            return SourceModel::kOptions;
          }
        }();
        ArrayRequire(
            physical.light_speed == Derived::kOptions.light_speed &&
                physical.interaction == Derived::kOptions.interaction &&
                physical.with_ssss == Derived::kOptions.with_ssss &&
                !target.HasVisscherCorrection(),
            ArrayErrorCode::kLayout);
        if constexpr (kSeparateSCFModels<OneBody>) {
          return target_model.Identity(target.Identity());
        } else {
          return target.Identity();
        }
      } else {
        return target_model.Identity(target.Identity());
      }
    }();
    const auto n = reference.Frame().dimension, rank = reference.Report().rank;
    ArrayRequire(
        rank <= n && rank % 2 == 0 &&
            reference.Frame().representation == AoRepresentation::kSpinor,
        ArrayErrorCode::kShape);
    double electrons = 0;
    for (std::size_t i = 0; i < rank; i += 2) {
      const auto occupation = reference.Occupations()[i];
      ArrayRequire((occupation == 0 || occupation == 1) &&
                       reference.Occupations()[i + 1] == occupation &&
                       (target.SOSCFActive(rank, i) || occupation == 0),
                   ArrayErrorCode::kLayout);
      electrons += 2 * occupation;
    }
    ArrayRequire(electrons == molecule_.View().electrons,
                 ArrayErrorCode::kLayout);
    return SCFCopyReference<T>(molecule_, Frame(), identity, reference);
  }
  template <class Source, class OneBody = NonrelativisticOneBody>
    requires(SCFReferenceEmbedding<Source, Derived>() &&
             SCFSpatialReferenceModel<SCFSourceModelType<OneBody>> &&
             SCFSpatialReferenceModel<SCFTargetModelType<OneBody>>)
  SCFResult<T> EmbedReference(
      const Source& source, const SCFResult<typename Source::Scalar>& reference,
      const OneBody& hamiltonian = {}) const {
    constexpr auto transition = SCFReferenceTransitionFor<Source, Derived>();
    const auto& source_model = SCFSourceModel(hamiltonian);
    const auto& target_model = SCFTargetModel(hamiltonian);
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() ==
                SCFReferenceBinding<
                    typename Source::WaveFunctionType,
                    typename Source::CoulombRepresentation>::kChannels &&
            reference.Frame() == source.Frame() &&
            reference.Identity() == source_model.Identity(source.Identity()) &&
            reference.Molecule().View().state_hash ==
                molecule_.View().state_hash,
        ArrayErrorCode::kLayout);
    if constexpr (transition != SCFReferenceTransition::kSpinMixing &&
                  requires {
                    source_model.ReleaseReference(
                        static_cast<const Derived&>(*this), reference,
                        target_model);
                  }) {
      return source_model.ReleaseReference(static_cast<const Derived&>(*this),
                                           reference, target_model);
    }
    ArrayRequire(!reference.Report().point_group.active,
                 ArrayErrorCode::kLayout);
    const auto identity = target_model.Identity(Identity());
    if constexpr (transition == SCFReferenceTransition::kSpinMixing) {
      return SCFStackSpinReference(molecule_, Frame(), identity, reference);
    } else {
      ArrayRequire(reference.Frame() == Frame(), ArrayErrorCode::kLayout);
      if constexpr (transition ==
                    SCFReferenceTransition::kIndependentOrbitals) {
        const auto filling =
            Derived::Filling(molecule_.View().electrons, spin_);
        for (std::size_t h = 0; h < reference.Channels(); ++h) {
          double count = 0;
          for (double value : reference.Occupations(h)) {
            count += value;
          }
          ArrayRequire(count == as<double>(filling[h].count),
                       ArrayErrorCode::kLayout);
        }
      }
      return SCFCopyReference<T>(molecule_, Frame(), identity, reference);
    }
  }
  auto Stability() const;
  template <class... OneBody>
  auto Stability(SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  auto Stability(ExecutionContext& context) const;
  template <class... OneBody>
  auto Stability(ExecutionContext& context, SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  auto StableOPT(ExecutionContext& context);
  template <class... OneBody>
  auto StableOPT(ExecutionContext& context, SCFStableOPTOptions options,
                 const OneBody&... hamiltonian);
  auto StableOPT();
  template <class... OneBody>
  auto StableOPT(SCFStableOPTOptions options, const OneBody&... hamiltonian);

 private:
  template <class Observe, class... OneBody>
  auto StableOPTObserved(ExecutionContext* context, SCFStableOPTOptions options,
                         const Observe& observe, const OneBody&... hamiltonian);

 public:
  template <class Target>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StableOPT(Target& target) const;
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StableOPT(Target& target, SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto Stability(const Target& target) const;
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto Stability(const Target& target, SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceEmbedding<Derived, Target>())
  auto Stability(const Target& target) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto Stability(const Target& target, SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceEmbedding<Derived, Target>())
  auto StableOPT(Target& target) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto StableOPT(Target& target, SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StableOPT(ExecutionContext& context, Target& target) const;
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StableOPT(ExecutionContext& context, Target& target,
                 SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto Stability(ExecutionContext& context, const Target& target) const;
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto Stability(ExecutionContext& context, const Target& target,
                 SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceEmbedding<Derived, Target>())
  auto Stability(ExecutionContext& context, const Target& target) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto Stability(ExecutionContext& context, const Target& target,
                 SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires(SCFReferenceEmbedding<Derived, Target>())
  auto StableOPT(ExecutionContext& context, Target& target) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto StableOPT(ExecutionContext& context, Target& target,
                 SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;

 private:
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StableOPTTarget(ExecutionContext* context, Target& target,
                       SCFStableOPTOptions options,
                       const OneBody&... hamiltonian) const;
  template <class Target, class... OneBody>
    requires(SCFReferenceTransitionFor<Derived, Target>() ==
             SCFReferenceTransition::kOppositeSpin)
  auto StabilityTarget(ExecutionContext* context, const Target& target,
                       SCFStabilityOptions options,
                       const OneBody&... hamiltonian) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto StabilityTarget(ExecutionContext* context, const Target& target,
                       SCFStabilityOptions options,
                       const OneBody&... hamiltonian) const;
  template <class Target, class... OneBody>
    requires(
        SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
        (SCFConstraintRelease<Derived, Target, OneBody> || ...))
  auto StableOPTTarget(ExecutionContext* context, Target& target,
                       SCFStableOPTOptions options,
                       const OneBody&... hamiltonian) const;

 public:
  Derived& WithOptions(SCFOptions options) {
    Derived::ValidateOptions(options);
    options_ = options;
    return static_cast<Derived&>(*this);
  }
  Derived& WithSOSCF(SOSCFOptions options = {}) {
    auto configured = options_;
    configured.soscf = options;
    return WithOptions(configured);
  }
  Derived& WithDIIS(DIISKind kind) {
    auto options = options_;
    options.diis = kind;
    return WithOptions(options);
  }
  Derived& WithJK(JKAlgorithm algorithm) {
    algorithm_ = algorithm;
    return static_cast<Derived&>(*this);
  }
  // Preparation stays serial; JK and diagnostics share this local thread
  // budget.
  Derived& WithExecution(ExecutionPolicy policy) {
    ArrayRequire(policy.mode <= ExecutionMode::kOuterParallel,
                 ArrayErrorCode::kThread);
    execution_ = policy;
    return static_cast<Derived&>(*this);
  }
  Derived& WithBackend(GtoBackend backend) {
    backend_ = backend;
    return static_cast<Derived&>(*this);
  }
  const Mole& Molecule() const {
    return molecule_;
  }
  std::size_t Channels() const {
    return Derived::kChannels;
  }
  AOFrame Frame() const {
    if constexpr (requires {
                    static_cast<const Derived&>(*this).ConfiguredFrame();
                  }) {
      return static_cast<const Derived&>(*this).ConfiguredFrame();
    } else {
      return static_cast<const Derived&>(*this).MakeFrame(molecule_.View());
    }
  }
  template <class OneBody>
  AOFrame FrameFor(const OneBody& hamiltonian) const {
    if constexpr (requires { hamiltonian.MakeFrame(molecule_.View()); }) {
      return hamiltonian.MakeFrame(molecule_.View());
    } else {
      return Frame();
    }
  }
  template <class OneBody>
  AOFrame IntegralFrameFor(MoleView molecule,
                           const OneBody& hamiltonian) const {
    if constexpr (requires { hamiltonian.MakeFrame(molecule); }) {
      return hamiltonian.MakeFrame(molecule);
    } else {
      return Derived::IntegralFrame(molecule);
    }
  }
  static AOFrame MakeFrame(MoleView molecule) {
    return SCFSpaceBinding<typename Derived::WaveFunctionType,
                           SCFBackendSpace<Derived>>::MakeFrame(molecule);
  }
  static NDArray<T, 2> DensityBlock(SCFStateView<T> state,
                                    std::size_t channel) {
    return SCFSpaceBinding<typename Derived::WaveFunctionType,
                           SCFBackendSpace<Derived>>::DensityBlock(state,
                                                                   channel);
  }
  static NDArray<const T, 2> DensityBlock(NDArray<const T, 3> density,
                                          std::size_t channel) {
    return SCFSpaceBinding<typename Derived::WaveFunctionType,
                           SCFBackendSpace<Derived>>::DensityBlock(density,
                                                                   channel);
  }
  template <class Build>
  static void OneBodyInto(Build&& build, const Mole& molecule,
                          NDArray<T, 2> overlap, NDArray<T, 2> hcore,
                          NDArray<T, 2> scratch) {
    SCFSpaceBinding<
        typename Derived::WaveFunctionType,
        SCFBackendSpace<Derived>>::OneBodyInto(std::forward<Build>(build),
                                               molecule, overlap, hcore,
                                               scratch);
  }
  static auto Filling(std::int64_t electrons, std::int64_t spin) {
    return SCFReferenceOrbitals<typename Derived::WaveFunctionType>::Filling(
        electrons, spin);
  }
  static AOFrame IntegralFrame(MoleView molecule) {
    return SCFSpaceBinding<typename Derived::WaveFunctionType,
                           SCFBackendSpace<Derived>>::IntegralFrame(molecule);
  }
  static constexpr GtoSymmetry IntegralStorage() {
    return SCFSpaceBinding<typename Derived::WaveFunctionType,
                           SCFBackendSpace<Derived>>::IntegralStorage();
  }
  template <class OneBody>
  AtomicPreparationReport PrepareOneBody(const Mole& owned, GtoRequest request,
                                         const OneBody& hamiltonian,
                                         NDArray<Scalar, 2> overlap,
                                         NDArray<Scalar, 2> hcore,
                                         NDArray<Scalar, 2> scratch,
                                         ExecutionContext& context) const {
    AtomicPreparationReport report;
    const auto build = [&](auto s, auto h, auto work) {
      report.Add(CollectPreparation([&] {
        return hamiltonian.Into(owned.View(), request, s, h, work,
                                owned.GetAllocator(), context,
                                owned.MaxMemoryBytes());
      }));
    };
    Derived::OneBodyInto(build, owned, overlap, hcore, scratch);
    return report;
  }

 protected:
  auto MakeReferenceOrbitals(double initial_spin_mixing = 0,
                             bool supplied_density = false) const {
    return SCFPreparedReference<typename Derived::WaveFunctionType,
                                SCFBackendSpace<Derived>>(initial_spin_mixing,
                                                          supplied_density);
  }

 public:
  template <class OneBody, class Consume>
  decltype(auto) WithOrbitals(const Mole& owned, const OneBody& model,
                              std::size_t external, Consume&& consume) const {
    if constexpr (requires {
                    model.WithOrbitals(
                        owned, static_cast<const Derived&>(*this), external,
                        std::forward<Consume>(consume));
                  }) {
      return model.WithOrbitals(owned, static_cast<const Derived&>(*this),
                                external, std::forward<Consume>(consume));
    } else {
      return consume(static_cast<const Derived&>(*this));
    }
  }
  template <class OneBody, class Consume, class Reference>
  decltype(auto) WithOrbitals(const Mole& owned, const OneBody& model,
                              std::size_t external, Consume&& consume,
                              const Reference& reference) const {
    if constexpr (requires {
                    model.WithReferenceOrbitals(owned, reference, external,
                                                std::forward<Consume>(consume));
                  }) {
      return model.WithReferenceOrbitals(owned, reference, external,
                                         std::forward<Consume>(consume));
    } else if constexpr (requires {
                           model.WithOrbitals(
                               owned, static_cast<const Derived&>(*this),
                               external, std::forward<Consume>(consume));
                         }) {
      return model.WithOrbitals(owned, static_cast<const Derived&>(*this),
                                external, std::forward<Consume>(consume));
    } else {
      return consume(reference);
    }
  }

  // Old entry points delegate to the same local reference/space binding.
  static void FockInto(SCFStateView<T> state, NDArray<const T, 2> hcore,
                       std::span<const JKOutput<T>> jk,
                       std::span<T> effective) {
    SCFSpaceBinding<typename Derived::WaveFunctionType,
                    SCFBackendSpace<Derived>>::FockInto(state, hcore, jk,
                                                        effective);
  }
  static void EffectiveFockInto(const SCFProblemView<T>& problem,
                                SCFStateView<T> state,
                                std::span<const SCFOccupation> filling,
                                std::span<T> scratch, std::span<T> effective) {
    SCFReferenceOrbitals<typename Derived::WaveFunctionType>::EffectiveFockInto(
        problem, state, filling, scratch, effective);
  }
  static std::size_t OrbitalGroup(std::size_t channel) {
    return SCFReferenceOrbitals<
        typename Derived::WaveFunctionType>::OrbitalGroup(channel);
  }
  static void ValidateOptions(const SCFOptions& options) {
    SCFReferenceOrbitals<typename Derived::WaveFunctionType>::ValidateOptions(
        options);
  }
  static void ValidateInitial(const SCFProblemView<T>& problem,
                              std::span<const SCFOccupation> filling,
                              SCFStateView<T> state, bool initial,
                              NDArray<T, 2> product, NDArray<T, 2> scratch) {
    SCFReferenceOrbitals<typename Derived::WaveFunctionType>::ValidateInitial(
        problem, filling, state, initial, product, scratch);
  }
  static void MergeErrors(SCFStateView<T> state, std::span<T> error) {
    SCFReferenceOrbitals<typename Derived::WaveFunctionType>::MergeErrors(
        state, error);
  }
  static double ShiftWeight(SCFStateView<T> state,
                            std::span<const SCFOccupation> filling,
                            std::size_t rank, std::size_t channel,
                            std::size_t column) {
    return SCFReferenceOrbitals<
        typename Derived::WaveFunctionType>::ShiftWeight(state, filling, rank,
                                                         channel, column);
  }
  template <class Diagonalize>
  static void UpdateOrbitals(SCFStateView<T> state,
                             std::span<const SCFOccupation> filling,
                             std::size_t rank, bool initial,
                             NDArray<T, 2> scratch, Diagonalize&& diagonalize) {
    SCFReferenceOrbitals<typename Derived::WaveFunctionType>::UpdateOrbitals(
        state, filling, rank, initial, scratch,
        std::forward<Diagonalize>(diagonalize));
  }

  BasisDigest Identity() const {
    const auto method = static_cast<const Derived&>(*this).MakeIdentity();
    const auto* factors = molecule_.View().coulomb;
    if (!factors) {
      return method;
    }
    BasisHash hash;
    hash.Text("autoqc-fitted-hf-v1");
    for (auto byte : method) {
      hash.Byte(byte);
    }
    for (auto byte : factors->identity) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-nonrelativistic-coulomb-hf-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    hash.Word(as<std::uint64_t>(Frame().representation));
    hash.Word(Derived::kIdentity);
    hash.Word(std::bit_cast<std::uint64_t>(as<std::int64_t>(spin_)));
    return hash.Finish();
  }
  Derived& WithInitialDensity(std::span<const DensityView<Scalar>> densities) {
    return SetInitialDensity(densities, Frame());
  }

 protected:
  void ValidateInitialDensity(const AOFrame& frame) const {
    if (!initial_density_.Size()) {
      return;
    }
    ArrayRequire(initial_density_frame_ && *initial_density_frame_ == frame,
                 ArrayErrorCode::kLayout);
    ArrayRequire(initial_density_.Size() ==
                     ArrayMultiply(Channels(), ArrayMultiply(frame.dimension,
                                                             frame.dimension)),
                 ArrayErrorCode::kShape);
  }
  Derived& SetInitialDensity(std::span<const DensityView<Scalar>> densities,
                             const AOFrame& frame) {
    const auto n = frame.dimension;
    ArrayRequire(densities.size() == Channels(), ArrayErrorCode::kShape);
    for (const auto& density : densities) {
      ArrayRequire(density.frame == frame && density.matrix.shape()[0] == n &&
                       density.matrix.shape()[1] == n,
                   ArrayErrorCode::kLayout);
      SCFCheckHermitian(density.matrix);
    }
    auto data =
        GtoAllocate<Scalar>(molecule_.GetAllocator(),
                            ArrayMultiply(Channels(), ArrayMultiply(n, n)));
    for (std::size_t h = 0; h < Channels(); ++h) {
      CopyInto(
          densities[h].matrix,
          NDArray<Scalar, 2>(data.Span().subspan(h * n * n, n * n), {n, n}));
    }
    initial_density_ = std::move(data);
    initial_density_frame_ = frame;
    guess_density_ = false;
    restart_identity_.reset();
    return static_cast<Derived&>(*this);
  }

 public:
  // Explicitly project occupied source MOs through the target AO metric.
  // Unlike WithRestart, a different source basis or Hamiltonian is allowed.
  template <class Source, class OneBody = NonrelativisticOneBody>
  Derived& WithInitialGuess(const Source& source,
                            const OneBody& one_body = {}) {
    GtoRequest request(backend_, GtoOperator::kOverlap,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto frame = FrameFor(one_body);
    auto density = ProjectInitialOrbitals<Scalar>(
        molecule_, frame, Channels(), source, request, options_.overlap_cutoff);
    initial_density_ = std::move(density);
    initial_density_frame_ = frame;
    guess_density_ = true;
    restart_identity_.reset();
    return static_cast<Derived&>(*this);
  }
  Derived& WithInitialGuess(InitialGuessKind kind) {
    ArrayRequire(kind <= InitialGuessKind::kSAP, ArrayErrorCode::kLayout);
    initial_density_ = {};
    initial_density_frame_.reset();
    restart_identity_.reset();
    guess_ = kind;
    guess_density_ = false;
    return static_cast<Derived&>(*this);
  }
  template <class Restart, class OneBody = NonrelativisticOneBody>
  Derived& WithRestart(const Restart& restart, const OneBody& one_body = {}) {
    ArrayRequire(restart.Identity() == one_body.Identity(Identity()),
                 ArrayErrorCode::kLayout);
    SetInitialDensity(restart.Densities(), FrameFor(one_body));
    restart_identity_ = restart.Identity();
    return static_cast<Derived&>(*this);
  }

 protected:
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class RequestedSpace = void, class JK, class Consume>
  static auto ConsumeResponse(MoleView molecule, const BasisDigest& identity,
                              const AOFrame& frame,
                              const AOFrame& integral_frame, JK& jk,
                              std::span<Scalar> values, std::size_t remaining,
                              Consume&& consume) {
    using Space = std::conditional_t<std::is_void_v<RequestedSpace>,
                                     SCFBackendSpace<Derived>, RequestedSpace>;
    if constexpr (channel == SCFStabilityChannel::kRHFSpinBreaking) {
      if constexpr (requires { typename Derived::SpinBreakingResponse; }) {
        if constexpr (std::same_as<typename Derived::SpinBreakingResponse,
                                   SCFClosedShellSpinResponse>) {
          return consume(SCFClosedShellSpinResponseFor<JK>(frame, jk),
                         remaining);
        } else {
          return consume(typename Derived::SpinBreakingResponse(frame, jk),
                         remaining);
        }
      } else {
        static_assert(
            SCFReferenceIs<Derived, ClosedShell, SpatialAo, double>());
        return consume(SCFClosedShellSpinResponseFor<JK>(frame, jk), remaining);
      }
    } else {
      const SCFJKPotential<typename Derived::WaveFunctionType, Space, JK>
          response(
              molecule, Space(frame), integral_frame, identity, jk, values, 1,
              &Derived::FockInto,
              [](SCFStateView<Scalar> state, std::size_t h) {
                return Derived::DensityBlock(state, h).AsConst();
              },
              &Derived::DensityBlock);
      ArrayRequire(response.MetadataBytes() <= remaining,
                   ArrayErrorCode::kWorkspace);
      return consume(response, remaining - response.MetadataBytes());
    }
  }

 public:
  // The callback borrows prepared JK scratch for this synchronous call only.
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class Consume, class OneBody = NonrelativisticOneBody>
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const OneBody& hamiltonian = {}) const {
    static_assert(channel == SCFStabilityChannel::kInternal ||
                  channel == SCFStabilityChannel::kRHFSpinBreaking);
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(reference.Frame() == FrameFor(hamiltonian) &&
                     reference.Channels() == Derived::kChannels &&
                     reference.Identity() == hamiltonian.Identity(Identity()),
                 ArrayErrorCode::kLayout);
    const auto& owned = reference.Molecule();
    const auto limit = std::min(
        {byte_limit, owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes()});
    ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    const auto available = limit - reference.Bytes();
    const auto allocator = owned.GetAllocator();
    Runtime runtime;
    ExecutionContext context(runtime, execution_);
    GtoRequest request(
        backend_, GtoOperator::kCoulomb,
        IntegralFrameFor(owned.View(), hamiltonian).representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    constexpr auto rhs = Derived::kJKChannels;
    const JKPlan<typename Derived::IntegralScalar> plan(
        owned.View(), request, algorithm_, Derived::IntegralStorage(),
        allocator, context, available, {}, rhs);
    JKWorkspace<typename Derived::IntegralScalar, Scalar> jk(
        plan, rhs, allocator,
        JKContractionPolicy(algorithm_, Derived::IntegralStorage(), rhs,
                            context.Policy()),
        JKIntegralOrder::kNative, &context);
    const auto count =
        ArrayMultiply(plan.Frame().dimension, plan.Frame().dimension);
    const auto elements = channel == SCFStabilityChannel::kInternal
                              ? ArrayMultiply(2 * rhs, count)
                              : 0;
    auto used = ArraySizeAdd(plan.MetadataBytes(), plan.PayloadBytes());
    used = ArraySizeAdd(used, ArraySizeAdd(sizeof(jk), jk.ControlledBytes()));
    used = ArraySizeAdd(used,
                        ArraySizeAdd(jk.ExternalPayloadBytes(),
                                     ArrayMultiply(elements, sizeof(Scalar))));
    ArrayRequire(used <= available, ArrayErrorCode::kWorkspace);
    const auto owner = owned.ResourceOwner();
    const auto external =
        owner->ReserveExternalBytes(jk.ExternalPayloadBytes());
    auto values = GtoAllocate<Scalar>(allocator, elements);
    const auto remaining = std::min(available - used, owner->AvailableBytes());
    const auto run_response = [&]() {
      if constexpr (requires { hamiltonian.CoulombScale(); }) {
        const auto scale = hamiltonian.CoulombScale();
        const auto scaled_consume = [&](const auto& response,
                                        std::size_t remaining) {
          return consume(ScaledCoulombResponse{response, scale}, remaining);
        };
        return ConsumeResponse<channel, SCFModelSpace<Derived, OneBody>>(
            owned.View(), reference.Identity(), reference.Frame(), plan.Frame(),
            jk, values.Span(), remaining, scaled_consume);
      } else {
        return ConsumeResponse<channel, SCFModelSpace<Derived, OneBody>>(
            owned.View(), reference.Identity(), reference.Frame(), plan.Frame(),
            jk, values.Span(), remaining, std::forward<Consume>(consume));
      }
    };
    if constexpr (std::is_void_v<decltype(run_response())>) {
      run_response();
      context.Close();
      runtime.Shutdown();
    } else {
      auto result = run_response();
      context.Close();
      runtime.Shutdown();
      return result;
    }
  }

 protected:
  static constexpr JKPairing Pairing() {
    using W = typename Derived::WaveFunctionType;
    return std::same_as<typename ReferenceTraits<W>::Constraint, KramersPaired>
               ? JKPairing::kKramers
               : JKPairing::kGeneral;
  }
  static JKProjection Projection(std::span<const SCFOccupation> filling) {
    if constexpr (Derived::kJKChannels == Derived::kChannels) {
      return {std::ranges::max(filling, {}, &SCFOccupation::count).count, false,
              Pairing()};
    }
    return {};
  }

  // Same prepared task domain for SCF iterations and standalone responses.
  // Only consume runs on root; every rank participates until it returns.
  template <class OneBody, class Consume>
  void WithCollectiveJK(
      ExecutionContext& context, const SCFResult<Scalar>& result,
      const AOFrame& integral_frame, const OneBody& hamiltonian,
      std::size_t limit, std::size_t other_live_bytes, Consume&& consume,
      std::span<const double> borrowed_pairs = {},
      std::optional<JKAlgorithm> response_algorithm = {}) const {
    constexpr bool kRkb = [] {
      if constexpr (requires { typename OneBody::Representation; }) {
        return std::same_as<typename OneBody::Representation, Rkb4C>;
      } else {
        return false;
      }
    }();
    std::size_t live_bytes = 0;
    context.Validate([&] {
      live_bytes = ArraySizeAdd(result.Bytes(), other_live_bytes);
      ArrayRequire(live_bytes <= limit && limit <= context.MemoryLimit(),
                   ArrayErrorCode::kWorkspace);
    });
    const auto available = limit - live_bytes;
    const auto algorithm = response_algorithm.value_or(algorithm_);
    const auto allocator = result.Molecule().GetAllocator();
    auto local = context.Local(context.Policy());
    GtoRequest request(backend_, GtoOperator::kCoulomb,
                       integral_frame.representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    using Integral = typename Derived::IntegralScalar;
    constexpr auto rhs = Derived::kJKChannels;
    using Plan = std::conditional_t<kRkb, RkbJKPlan, JKPlan<Integral>>;
    using Work =
        std::conditional_t<kRkb, RkbJKWorkspace, JKWorkspace<Integral, Scalar>>;
    const auto owner = result.Molecule().ResourceOwner();
    std::optional<decltype(owner->ReserveExternalBytes(0))> external;
    std::optional<Plan> plan;
    std::optional<Work> work;
    CollectivePhase(context, [&] {
      if constexpr (kRkb) {
        constexpr auto physical = [] {
          if constexpr (requires { OneBody::kDiracOptions; }) {
            return OneBody::kDiracOptions;
          } else {
            return OneBody::kOptions;
          }
        }();
        const auto coupling = [&] {
          if constexpr (requires { hamiltonian.CouplingCoefficients(); }) {
            return hamiltonian.CouplingCoefficients();
          } else {
            return std::array{1., 1.};
          }
        }();
        plan.emplace(result.Molecule().View(), request, algorithm,
                     RkbHamiltonian<physical>{}, allocator, local, available,
                     coupling[0], coupling[1]);
        work.emplace(*plan, rhs, allocator,
                     JKContractionPolicy(algorithm, GtoSymmetry::kS1, rhs,
                                         local.Policy()),
                     &local, Pairing());
      } else {
        const auto pairs = [&] {
          if constexpr (std::same_as<Integral, double>) {
            return borrowed_pairs;
          } else {
            return std::span<const Integral>{};
          }
        }();
        const auto storage =
            pairs.empty() ? Derived::IntegralStorage() : GtoSymmetry::kS4;
        plan.emplace(result.Molecule().View(), request, algorithm, storage,
                     allocator, local, available, pairs, rhs);
        // A borrowed pair matrix uses the same canonical row tasks as s8.
        const auto policy_storage = pairs.empty() ? storage : GtoSymmetry::kS8;
        work.emplace(
            *plan, rhs, allocator,
            JKContractionPolicy(algorithm, policy_storage, rhs, local.Policy()),
            JKIntegralOrder::kNative, &local,
            response_algorithm || !plan->Fitted()
                ? JKProjection{}
                : Projection(Derived::Filling(
                      as<std::int64_t>(result.Molecule().View().electrons),
                      spin_)));
      }
      external.emplace(
          owner->ReserveExternalBytes(work->ExternalPayloadBytes()));
    });
    constexpr auto level = [] {
      if constexpr (kRkb) {
        return DiracCoulombLevel::kSSSS;
      } else {
        return nullptr;
      }
    }();
    SCFJKService<Scalar, Work, level> service(
        context, integral_frame, rhs, *work, allocator, limit, live_bytes);
    service.Run(std::forward<Consume>(consume));
    local.Close();
  }

  template <SCFStabilityChannel channel, class Consume, class OneBody>
  void WithCollectiveResponse(
      ExecutionContext& context, const SCFResult<Scalar>& reference,
      Consume&& consume, std::size_t byte_limit, const OneBody& hamiltonian,
      SCFSphericalCoulombView source = {},
      std::optional<JKAlgorithm> response_algorithm = {}) const {
    const auto& owned = reference.Molecule();
    const auto limit =
        std::min({byte_limit, owned.MaxMemoryBytes(),
                  molecule_.MaxMemoryBytes(), context.MemoryLimit()});
    std::optional<AOFrame> integral_frame;
    context.Validate([&] {
      ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
      integral_frame = IntegralFrameFor(owned.View(), hamiltonian);
    });
    const auto algorithm = response_algorithm.value_or(algorithm_);
    const auto pairs =
        std::same_as<Scalar, double> && algorithm == JKAlgorithm::kInCore &&
                source.backend == backend_ && source.frame == *integral_frame
            ? source.pairs
            : std::span<const double>{};
    std::array<std::uint64_t, BasisDigest{}.size() + 4> words{};
    std::copy(reference.Identity().begin(), reference.Identity().end(),
              words.begin());
    words[BasisDigest{}.size()] = as<std::uint64_t>(algorithm);
    words[BasisDigest{}.size() + 1] = as<std::uint64_t>(backend_);
    words[BasisDigest{}.size() + 2] = as<std::uint64_t>(channel);
    words[BasisDigest{}.size() + 3] = pairs.size();
    context.MatchWords(words);
    WithCollectiveJK(
        context, reference, *integral_frame, hamiltonian, limit, 0,
        [&](auto& jk) {
          const auto count = ArrayMultiply(integral_frame->dimension,
                                           integral_frame->dimension);
          const auto elements =
              channel == SCFStabilityChannel::kInternal
                  ? ArrayMultiply(2 * Derived::kJKChannels, count)
                  : 0;
          auto used = ArraySizeAdd(reference.Bytes(), jk.PreparedBytes());
          used = ArraySizeAdd(used, ArrayMultiply(elements, sizeof(Scalar)));
          ArrayRequire(used <= limit, ArrayErrorCode::kWorkspace);
          auto values = GtoAllocate<Scalar>(owned.GetAllocator(), elements);
          const auto apply = [&](const auto& response, std::size_t remaining) {
            if constexpr (requires { hamiltonian.CoulombScale(); }) {
              static_assert(
                  std::is_void_v<decltype(consume(
                      ScaledCoulombResponse{response,
                                            hamiltonian.CoulombScale()},
                      remaining))>,
                  "collective response callbacks return void on root");
              consume(
                  ScaledCoulombResponse{response, hamiltonian.CoulombScale()},
                  remaining);
            } else {
              static_assert(
                  std::is_void_v<decltype(consume(response, remaining))>,
                  "collective response callbacks return void on root");
              consume(response, remaining);
            }
          };
          ConsumeResponse<channel, SCFModelSpace<Derived, OneBody>>(
              owned.View(), reference.Identity(), reference.Frame(),
              *integral_frame, jk, values.Span(), limit - used, apply);
        },
        pairs, algorithm);
  }

 public:
  // Collective; the callback borrows a complete response only on root.
  // Caller-owned callback results are not implicitly broadcast.
  // The optional pair matrix is replicated and immutable for this call.
  // The caller charges its storage to the live memory outside byte_limit.
  // The response may select its J/K algorithm without changing the reference.
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class Consume, class OneBody = NonrelativisticOneBody>
  void WithResponse(ExecutionContext& context,
                    const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const OneBody& hamiltonian = {},
                    SCFSphericalCoulombView source = {},
                    std::optional<JKAlgorithm> response_algorithm = {}) const {
    static_assert(channel == SCFStabilityChannel::kInternal ||
                  channel == SCFStabilityChannel::kRHFSpinBreaking);
    context.Validate([&] {
      ArrayRequire(reference.Frame() == FrameFor(hamiltonian) &&
                       reference.Channels() == Derived::kChannels &&
                       reference.Identity() == hamiltonian.Identity(Identity()),
                   ArrayErrorCode::kLayout);
    });
    WithCollectiveResponse<channel>(context, reference,
                                    std::forward<Consume>(consume), byte_limit,
                                    hamiltonian, source, response_algorithm);
  }

  template <class Consume>
    requires std::same_as<Scalar, double>
  void WithBorrowedCoulombResponse(ExecutionContext& context,
                                   const SCFResult<Scalar>& reference,
                                   Consume&& consume, std::size_t byte_limit,
                                   SCFSphericalCoulombView source) const {
    WithResponse(context, reference, std::forward<Consume>(consume), byte_limit,
                 NonrelativisticOneBody{}, source);
  }

  SCFResult<Scalar> Run() const {
    return Run(NonrelativisticOneBody{});
  }
  template <class OneBody>
  SCFResult<Scalar> Run(const OneBody& hamiltonian) const;
  template <class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> Run(ExecutionContext& context,
                        const OneBody& hamiltonian = {}) const;
  // prepare(owned_molecule, request, algorithm, context, rhs, consume) must
  // synchronously call consume(integral_frame, workspace) once. The workspace
  // supplies exact Coulomb Compute with the ordinary GetJKInto contract.
  template <class Prepare, class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare,
                              const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, prepare);
  }
  template <class Prepare, class OneBody = NonrelativisticOneBody,
            class Optimizer = std::nullptr_t>
  SCFResult<Scalar> RunWithJK(ExecutionContext& context, const Prepare& prepare,
                              const OneBody& hamiltonian = {},
                              const Optimizer& optimizer = nullptr) const {
    return RunWithOptimizer(context, optimizer, hamiltonian, nullptr, nullptr,
                            prepare);
  }
  // Synchronous borrowed coefficient optimizer; no callback is retained.
  template <class WeightOptimizer, class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> RunWithMixingOptimizer(
      WeightOptimizer& weights, const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, nullptr, weights);
  }
  template <class WeightOptimizer, class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> RunWithMixingOptimizer(
      ExecutionContext& context, WeightOptimizer& weights,
      const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(context, nullptr, hamiltonian, weights);
  }
  // Paper Appendix26/27: pair F/D mixing before the bounded model microloop.
  template <class OneBody = NonrelativisticOneBody,
            class Prepare = std::nullptr_t>
    requires requires {
      SCFSpaceBinding<typename Derived::WaveFunctionType,
                      SCFBackendSpace<Derived>>::kJKChannels;
    }
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options = {},
                               const OneBody& hamiltonian = {},
                               std::size_t start_cycle = 3,
                               const Prepare& prepare = nullptr) const {
    return RunWithSMHContext(nullptr, options, hamiltonian, start_cycle,
                             prepare);
  }
  template <class OneBody = NonrelativisticOneBody,
            class Prepare = std::nullptr_t>
    requires requires {
      SCFSpaceBinding<typename Derived::WaveFunctionType,
                      SCFBackendSpace<Derived>>::kJKChannels;
    }
  SCFResult<Scalar> RunWithSMH(ExecutionContext& context,
                               SMHMicroOptions options = {},
                               const OneBody& hamiltonian = {},
                               std::size_t start_cycle = 3,
                               const Prepare& prepare = nullptr) const {
    return RunWithSMHContext(&context, options, hamiltonian, start_cycle,
                             prepare);
  }

 private:
  template <class OneBody, class Prepare>
  SCFResult<Scalar> RunWithSMHContext(ExecutionContext* context,
                                      SMHMicroOptions options,
                                      const OneBody& hamiltonian,
                                      std::size_t start_cycle,
                                      const Prepare& prepare) const {
    const auto validate = [&] {
      options.Validate();
      if constexpr (requires { hamiltonian.ValidateSMH(); }) {
        hamiltonian.ValidateSMH();
      }
      ArrayRequire(!options_.soscf, ArrayErrorCode::kLayout);
      (void)ArrayMultiply(options_.max_cycles,
                          ArraySizeAdd(options.max_iterations, 1));
    };
    if (context) {
      context->Validate(validate);
    } else {
      validate();
    }
    const auto scale = SMHCoulombScale(hamiltonian);
    const auto prepare_micro = [&](const Mole& owned, const auto& problem,
                                   auto filling, Allocator allocator,
                                   std::size_t limit, auto&& iterate,
                                   const auto& orbitals) {
      return WithSMHMicro(options, start_cycle, owned, problem, filling,
                          allocator, limit, iterate, orbitals, scale);
    };
    if (context) {
      return RunWithOptimizer(*context, nullptr, hamiltonian, nullptr,
                              prepare_micro, prepare);
    }
    return RunWithOptimizer(nullptr, hamiltonian, prepare, nullptr,
                            prepare_micro);
  }

 protected:
  template <class Filling, class Iterate, class Orbitals>
  auto WithSMHMicro(SMHMicroOptions options, std::size_t start_cycle,
                    const Mole& owned, const SCFProblemView<Scalar>& problem,
                    Filling filling, Allocator allocator, std::size_t limit,
                    Iterate&& iterate, const Orbitals& orbitals,
                    double interaction_scale = 1) const {
    limit = std::min(limit, owned.ResourceOwner()->AvailableBytes());
    using Constraint = typename ReferenceTraits<
        typename Derived::WaveFunctionType>::Constraint;
    using Chart = SCFOrbitalChartFor<Orbitals>;
    constexpr bool mapped = requires { orbitals.SymmetryLabels(0); };
    constexpr bool kramers = std::same_as<Constraint, KramersPaired> && !mapped;
    constexpr bool no_pair = std::derived_from<Orbitals, RkbSCFOrbitals>;
    constexpr auto representation =
        (!std::same_as<typename Derived::CoulombRepresentation, SpatialAo> ||
         no_pair)
            ? AoRepresentation::kSpinor
            : AoRepresentation::kSpherical;
    const SMHSpatialModel model(
        owned.View(), allocator, {}, {}, limit, representation,
        no_pair ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
        no_pair ? problem.frame.small_component_scale : 1, interaction_scale);
    constexpr bool spin_stacked =
        std::same_as<Constraint, GeneralSpinor> &&
        std::same_as<typename Derived::CoulombRepresentation, SpatialAo>;
    constexpr bool shared_orbitals = std::same_as<Constraint, HighSpinRohf>;
    const auto& frame = [&]() -> const AOFrame& {
      if constexpr (spin_stacked) {
        return model.SpinFrame();
      } else {
        return model.SourceFrame();
      }
    }();
    ArrayRequire(problem.frame == frame, ArrayErrorCode::kLayout);
    const auto order = [&]() -> std::span<const std::size_t> {
      if constexpr (kramers) {
        return orbitals.KramersOrder();
      } else {
        return {};
      }
    }();
    std::array<SCFOccupation, 2> micro_filling{};
    ArrayRequire(filling.size() <= micro_filling.size(),
                 ArrayErrorCode::kShape);
    std::ranges::copy(filling, micro_filling.begin());
    if constexpr (no_pair) {
      micro_filling[0].first = problem.frame.dimension / 2;
    }
    const auto fixed = ArraySizeAdd(model.Bytes(), sizeof(micro_filling));
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    SMHMicroWorkspace<Scalar, spin_stacked, shared_orbitals, kramers, no_pair,
                      Chart>
        micro(model, problem.overlap,
              std::span(micro_filling).first(filling.size()), allocator,
              options, limit - fixed, order);
    const auto orbital_operator = [&] {
      if constexpr (shared_orbitals) {
        return [&](auto proposed, auto overlap, auto scratch, auto effective) {
          Derived::EffectiveFockInto(
              SCFProblemView<Scalar>{proposed.frame, overlap, {}, 0}, proposed,
              filling, scratch, effective);
        };
      } else {
        return nullptr;
      }
    }();
    return iterate([&](std::size_t cycle, auto current, auto d, auto f,
                       SCFReport& report) {
      if (cycle < start_cycle) {
        return;
      }
      ++report.smh_calls;
      try {
        const auto step = micro.RefineInto(
            current, d, f,
            [&](auto proposed, auto zero, auto jk, auto output) {
              ++report.smh_model_builds;
              Derived::FockInto(proposed, zero, jk, output);
            },
            orbital_operator, orbitals);
        report.smh_iterations += step.iterations;
        report.smh_sweeps = ArraySizeAdd(report.smh_sweeps, step.sweeps);
        report.smh_rotations =
            ArraySizeAdd(report.smh_rotations, step.rotations);
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kNumeric &&
            error.Code() != ArrayErrorCode::kBackend) {
          throw;
        }
        // RefineInto preserves the already prepared exact macro candidate.
        ++report.smh_fallbacks;
      }
    });
  }

 public:
  template <class Optimizer, class OneBody = NonrelativisticOneBody,
            class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t>
  SCFResult<Scalar> RunWithOptimizer(
      const Optimizer& optimizer, const OneBody& hamiltonian = {},
      const Prepare& prepare = nullptr,
      WeightOptimizer&& weight_optimizer = nullptr,
      const MicroPrepare& prepare_micro = nullptr) const {
    return RunWithContext(
        nullptr, nullptr, nullptr, optimizer, hamiltonian, prepare,
        std::forward<WeightOptimizer>(weight_optimizer), prepare_micro);
  }

  template <class Optimizer, class OneBody = NonrelativisticOneBody,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t, class Prepare = std::nullptr_t>
  SCFResult<Scalar> RunWithOptimizer(
      ExecutionContext& context, const Optimizer& optimizer,
      const OneBody& hamiltonian = {}, WeightOptimizer&& weights = nullptr,
      const MicroPrepare& prepare_micro = nullptr,
      const Prepare& custom_prepare = nullptr) const {
    if constexpr (std::same_as<OneBody, NonrelativisticOneBody> &&
                  std::same_as<typename Derived::CoulombRepresentation,
                               SpatialAo>) {
      return RunWithOptimizer(
          context, optimizer,
          DefaultElectronicModel<typename Derived::WaveFunctionType>{},
          std::forward<WeightOptimizer>(weights), prepare_micro,
          custom_prepare);
    } else {
      constexpr bool kRkb = [] {
        if constexpr (requires { typename OneBody::Representation; }) {
          return std::same_as<typename OneBody::Representation, Rkb4C>;
        } else {
          return false;
        }
      }();
      std::optional<AOFrame> frame, integral_frame;
      BasisDigest identity{};
      context.Validate([&] {
        Derived::ValidateOptions(options_);
        frame = FrameFor(hamiltonian);
        integral_frame = IntegralFrameFor(molecule_.View(), hamiltonian);
        ArrayRequire((frame->layout == AOFrameLayout::kRkb) == kRkb,
                     ArrayErrorCode::kLayout);
        identity = hamiltonian.Identity(Identity());
        ArrayRequire(!restart_identity_ || *restart_identity_ == identity,
                     ArrayErrorCode::kLayout);
        ValidateInitialDensity(*frame);
        // Mole's shared allocator also charges live prior results and metadata.
        // A multi-rank caller must choose a per-rank molecular ceiling.
        ArrayRequire(molecule_.MaxMemoryBytes() <= context.MemoryLimit(),
                     ArrayErrorCode::kWorkspace);
      });
      std::array<std::uint64_t, BasisDigest{}.size() + 3> identity_words{};
      std::copy(identity.begin(), identity.end(), identity_words.begin());
      identity_words[BasisDigest{}.size()] = as<std::uint64_t>(algorithm_);
      identity_words[BasisDigest{}.size() + 1] = as<std::uint64_t>(backend_);
      identity_words[BasisDigest{}.size() + 2] = Derived::kChannels;
      context.MatchWords(identity_words);
      const auto point_definition = SCFPointGroupDefinition(hamiltonian);
      auto local = context.Local(context.Policy());
      GtoRequest request(backend_, GtoOperator::kOverlap,
                         integral_frame->representation);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      auto [result, preparation] = PrepareCollectiveResult(
          context, *frame, identity, point_definition,
          [&](const Mole& owned, auto overlap, auto hcore, auto scratch) {
            return CollectPreparation([&] {
              return static_cast<const Derived&>(*this).PrepareOneBody(
                  owned, request, hamiltonian, overlap, hcore, scratch, local);
            });
          });
      if constexpr (!std::same_as<Prepare, std::nullptr_t>) {
        constexpr auto level = [] {
          if constexpr (kRkb) {
            return DiracCoulombLevel::kSSSS;
          } else {
            return nullptr;
          }
        }();
        WithSCFJKService<Scalar, level>(
            context, *integral_frame, Derived::kJKChannels,
            result.Molecule().GetAllocator(), molecule_.MaxMemoryBytes(),
            ArraySizeAdd(result.Bytes(), initial_density_.Bytes()),
            [&](auto&& ready) {
              const auto prepare = [&](const Mole& owned, GtoRequest req,
                                       JKAlgorithm algorithm,
                                       ExecutionContext& jk_context,
                                       std::size_t rhs, auto&& execute) {
                return custom_prepare(
                    owned, req, algorithm, jk_context, rhs,
                    [&](const AOFrame& actual, auto& workspace) {
                      const auto external =
                          owned.ResourceOwner()->ReserveExternalBytes(
                              workspace.ExternalPayloadBytes());
                      return ready(actual, workspace, execute);
                    });
              };
              if (context.Rank() == 0) {
                (void)RunWithContext(&context, &result, &preparation, optimizer,
                                     hamiltonian, prepare,
                                     std::forward<WeightOptimizer>(weights),
                                     prepare_micro);
              } else {
                auto req = request;
                req.op = GtoOperator::kCoulomb;
                (void)prepare(result.Molecule(), req, algorithm_, local,
                              Derived::kJKChannels, [](const AOFrame&, auto&) {
                                return SCFReport{};
                              });
              }
            });
      } else {
        WithCollectiveJK(
            context, result, *integral_frame, hamiltonian,
            molecule_.MaxMemoryBytes(), initial_density_.Bytes(),
            [&](auto& jk) {
              const auto prepare = [&](const Mole&, GtoRequest, JKAlgorithm,
                                       ExecutionContext&, std::size_t,
                                       auto&& consume) {
                return consume(*integral_frame, jk);
              };
              (void)RunWithContext(&context, &result, &preparation, optimizer,
                                   hamiltonian, prepare,
                                   std::forward<WeightOptimizer>(weights),
                                   prepare_micro);
            });
      }
      PublishCollectiveResult(context, result, point_definition);
      local.Close();
      latest_result_ = result;
      return result;
    }
  }

 private:
  template <class Optimizer, class OneBody, class Prepare,
            class WeightOptimizer, class MicroPrepare>
  SCFResult<Scalar> RunWithContext(
      ExecutionContext* outer, SCFResult<Scalar>* prepared,
      const AtomicPreparationReport* one_body_report,
      const Optimizer& optimizer, const OneBody& hamiltonian,
      const Prepare& prepare, WeightOptimizer&& weight_optimizer,
      const MicroPrepare& prepare_micro) const {
    if constexpr (std::same_as<OneBody, NonrelativisticOneBody> &&
                  std::same_as<typename Derived::CoulombRepresentation,
                               SpatialAo>) {
      const DefaultElectronicModel<typename Derived::WaveFunctionType> model;
      return RunWithContext(
          outer, prepared, one_body_report, optimizer, model, prepare,
          std::forward<WeightOptimizer>(weight_optimizer), prepare_micro);
    } else {
      const auto options = options_;
      const auto backend = backend_;
      const auto algorithm = algorithm_;
      const auto execution = outer ? outer->Policy() : execution_;
      const auto guess_kind = guess_;
      const bool supplied_density = initial_density_.Size() != 0;
      const bool guess_density =
          guess_density_ ||
          (!supplied_density && guess_kind != InitialGuessKind::kCore);
      const bool have_density = supplied_density || guess_density;
      Derived::ValidateOptions(options);
      ArrayRequire(molecule_.NumShells() > 0, ArrayErrorCode::kShape);
      if constexpr (!std::is_same_v<Optimizer, std::nullptr_t>) {
        ArrayRequire(!options.soscf && options.damping == 0,
                     ArrayErrorCode::kLayout);
      }
      const auto identity = hamiltonian.Identity(Identity());
      ArrayRequire(!restart_identity_ || *restart_identity_ == identity,
                   ArrayErrorCode::kLayout);
      const auto frame = FrameFor(hamiltonian);
      const auto interaction_scale = [&] {
        if constexpr (requires { hamiltonian.CoulombScale(); }) {
          return hamiltonian.CoulombScale();
        } else {
          return 1.;
        }
      }();
      ArrayRequire(std::isfinite(interaction_scale), ArrayErrorCode::kNumeric);
      ValidateInitialDensity(frame);
      ArrayRequire(std::in_range<std::int64_t>(molecule_.View().electrons),
                   ArrayErrorCode::kOverflow);
      const auto electrons =
          static_cast<std::int64_t>(molecule_.View().electrons);
      const auto spin = as<std::int64_t>(spin_);
      constexpr std::size_t channels = Derived::kChannels;
      const auto filling = Derived::Filling(electrons, spin);
      const auto point_definition = SCFPointGroupDefinition(hamiltonian);
      const auto initialize = [&](const Mole& owned, NDArray<Scalar, 2> overlap,
                                  NDArray<Scalar, 2> hcore,
                                  SCFStateView<Scalar> state,
                                  std::span<std::uint64_t> point_words) {
        // Transfer the supplied input to result-owned storage before any
        // provider can reset the method's next invocation configuration.
        if (supplied_density) {
          std::ranges::copy(initial_density_.Span(), state.density.begin());
        }
        const auto reference = [&] {
          if constexpr (requires {
                          static_cast<const Derived&>(*this)
                              .ReferenceOrbitals();
                        }) {
            return static_cast<const Derived&>(*this).ReferenceOrbitals();
          } else {
            return std::tuple<>{};
          }
        }();
        const auto nuclear_energy =
            SCFClassicalEnergy(owned.View(), hamiltonian);
        const auto correction = [&]() -> std::optional<double> {
          if constexpr (requires { hamiltonian.EnergyOffset(); }) {
            return hamiltonian.EnergyOffset();
          } else {
            return std::nullopt;
          }
        }();
        const auto allocator = owned.GetAllocator();
        const auto n = state.frame.dimension;
        const auto spatial_frame = IntegralFrameFor(owned.View(), hamiltonian);
        const auto m = spatial_frame.dimension;
        std::optional<Runtime> runtime;
        if (!outer) {
          runtime.emplace();
        }
        auto context = outer ? outer->Local() : ExecutionContext(*runtime);
        GtoRequest request(backend, GtoOperator::kOverlap,
                           spatial_frame.representation);
        request.memory_mode = GtoMemoryMode::kAllowExternal;
        const auto preparation =
            one_body_report ? *one_body_report : CollectPreparation([&] {
              return static_cast<const Derived&>(*this).PrepareOneBody(
                  owned, request, hamiltonian, overlap, hcore, state.Fock(0),
                  context);
            });
        request.op = GtoOperator::kCoulomb;
        constexpr std::size_t rhs = Derived::kJKChannels;
        std::size_t consumed = 0;
        bool completed = false;
        auto execute = [&](const AOFrame& integral_frame, auto& jk) {
          if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            ArrayRequire(++consumed == 1, ArrayErrorCode::kLayout);
          }
          ArrayRequire(integral_frame == spatial_frame,
                       ArrayErrorCode::kLayout);
          const auto owner = owned.ResourceOwner();
          // Collective preparation already holds the same charge on every rank.
          const auto external = owner->ReserveExternalBytes([&] {
            if constexpr (requires { jk.ExternalPayloadBytes(); }) {
              return outer ? std::size_t{0} : jk.ExternalPayloadBytes();
            } else {
              return std::size_t{0};
            }
          }());
          auto jk_values = GtoAllocate<Scalar>(
              allocator, ArrayMultiply(2 * rhs, ArrayMultiply(m, m)));
          SCFWorkspace<
              Scalar, !std::is_same_v<MicroPrepare, std::nullptr_t>,
              std::same_as<typename ReferenceTraits<
                               typename Derived::WaveFunctionType>::Constraint,
                           HighSpinRohf> &&
                  !std::is_same_v<MicroPrepare, std::nullptr_t>>
              workspace(n, channels, allocator, options,
                        owner->AvailableBytes(), execution);
          const SCFProblemView<Scalar> problem{state.frame, overlap.AsConst(),
                                               hcore.AsConst(), nuclear_energy};
          using Space = SCFModelSpace<Derived, OneBody>;
          using JK = std::remove_reference_t<decltype(jk)>;
          SCFJKPotential<typename Derived::WaveFunctionType, Space, JK>
              potential(
                  owned.View(), Space(state.frame), spatial_frame, identity, jk,
                  jk_values.Span(), interaction_scale, &Derived::FockInto,
                  [](SCFStateView<Scalar> current, std::size_t h) {
                    return Derived::DensityBlock(current, h).AsConst();
                  },
                  &Derived::DensityBlock);
          // Only the standard physical channel view inherits D = C occ C†.
          constexpr auto density_symmetry = [] {
            using Block =
                NDArray<Scalar, 2> (*)(SCFStateView<Scalar>, std::size_t);
            if constexpr (!decltype(potential)::Binding::kSpinStacked &&
                          requires {
                            static_cast<Block>(&Derived::DensityBlock);
                          }) {
              return static_cast<Block>(&Derived::DensityBlock) ==
                             static_cast<Block>(&HartreeFock::DensityBlock)
                         ? DensitySymmetry::kHermitian
                         : DensitySymmetry::kGeneral;
            } else {
              return DensitySymmetry::kGeneral;
            }
          }();
          const SCFDeterminantFunctional<decltype(potential), density_symmetry>
              build(potential, problem, filling, correction,
                    &Derived::EffectiveFockInto);
          const auto metadata = build.MetadataBytes();
          ArrayRequire(metadata <= owned.MaxMemoryBytes() - workspace.Bytes(),
                       ArrayErrorCode::kWorkspace);
          const auto execution_limit = owned.MaxMemoryBytes() - metadata;
          InitialGuessReport guess_report;
          if (!supplied_density && guess_density) {
            const auto guess = MakeInitialGuess<Scalar>(
                owned, state.frame, channels, request, guess_kind,
                options.overlap_cutoff, filling, &guess_report);
            std::ranges::copy(guess.Span(), state.density.begin());
            if constexpr (requires(const Derived& method) {
                            method.MixInitialGuess(state);
                          }) {
              static_cast<const Derived&>(*this).MixInitialGuess(state);
            } else if constexpr (requires {
                                   reference.MixInitialGuess(state);
                                 }) {
              reference.MixInitialGuess(state);
            }
          }
          const auto consume_orbitals = [&](const auto& orbitals,
                                            std::size_t prepared_bytes = 0) {
            ArrayRequire(prepared_bytes <= execution_limit - workspace.Bytes(),
                         ArrayErrorCode::kWorkspace);
            const auto remaining =
                std::min(execution_limit - workspace.Bytes() - prepared_bytes,
                         owner->AvailableBytes());
            using Chart = SCFOrbitalChartFor<std::decay_t<decltype(orbitals)>>;
            std::optional<SCFSOSCFWorkspace<Scalar, Chart>> soscf;
            if (options.soscf) {
              soscf.emplace(n, channels, allocator, *options.soscf, orbitals,
                            remaining);
            }
            const auto iterate = [&](auto&& micro) {
              if constexpr (std::is_same_v<Optimizer, std::nullptr_t>) {
                return workspace.Run(
                    problem, std::span(filling).first(channels), state, build,
                    have_density, orbitals, soscf ? &*soscf : nullptr, nullptr,
                    nullptr, guess_density, weight_optimizer, micro);
              } else {
                return workspace.Run(
                    problem, std::span(filling).first(channels), state, build,
                    have_density, orbitals,
                    static_cast<SCFSOSCFWorkspace<Scalar>*>(nullptr), build,
                    [&](std::size_t rank, auto&& iterate) {
                      return optimizer(state, identity, rank, orbitals,
                                       allocator, remaining, iterate);
                    },
                    guess_density, weight_optimizer, micro);
              }
            };
            auto report = [&] {
              if constexpr (std::is_same_v<MicroPrepare, std::nullptr_t>) {
                return iterate(nullptr);
              } else {
                const auto available = std::min(
                    owned.ResourceOwner()->AvailableBytes(), remaining);
                return prepare_micro(owned, problem,
                                     std::span(filling).first(channels),
                                     allocator, available, iterate, orbitals);
              }
            }();
            report.initial_guess = guess_report;
            report.hamiltonian_preparation = preparation;
            if constexpr (requires {
                            orbitals.AnnotateReport(report, state, point_words);
                          }) {
              orbitals.AnnotateReport(report, state, point_words);
            }
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
              completed = true;
            }
            return report;
          };
          if constexpr (requires {
                          static_cast<const Derived&>(*this)
                              .ReferenceOrbitals();
                        }) {
            if constexpr (requires {
                            static_cast<const Derived&>(*this).WithOrbitals(
                                owned, hamiltonian, metadata, consume_orbitals,
                                reference);
                          }) {
              return static_cast<const Derived&>(*this).WithOrbitals(
                  owned, hamiltonian, metadata, consume_orbitals, reference);
            } else {
              return static_cast<const Derived&>(*this).WithOrbitals(
                  owned, hamiltonian, metadata, consume_orbitals);
            }
          } else {
            return static_cast<const Derived&>(*this).WithOrbitals(
                owned, hamiltonian, metadata, consume_orbitals);
          }
        };
        auto jk_context = outer ? outer->Local(execution)
                                : ExecutionContext(*runtime, execution);
        const auto report = [&] {
          if constexpr (std::is_same_v<Prepare, std::nullptr_t>) {
            const JKPlan<typename Derived::IntegralScalar> plan(
                owned.View(), request, algorithm, Derived::IntegralStorage(),
                allocator, jk_context, kMaxAllocation, {}, rhs);
            JKWorkspace<typename Derived::IntegralScalar, Scalar> jk(
                plan, rhs, allocator,
                JKContractionPolicy(algorithm, Derived::IntegralStorage(), rhs,
                                    jk_context.Policy()),
                JKIntegralOrder::kNative, &jk_context, Projection(filling));
            return execute(plan.Frame(), jk);
          } else {
            return prepare(owned, request, algorithm, jk_context, rhs, execute);
          }
        }();
        if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
          ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
        }
        jk_context.Close();
        context.Close();
        if (runtime) {
          runtime->Shutdown();
        }
        return report;
      };
      const auto result = InitializeResult(prepared, channels, frame, identity,
                                           point_definition, initialize);
      if (!prepared) {
        latest_result_ = result;
      }
      return result;
    }
  }

 protected:
  template <class Initialize>
  SCFResult<Scalar> InitializeResult(
      SCFResult<Scalar>* prepared, std::size_t channels, AOFrame frame,
      BasisDigest identity, std::span<const std::uint64_t> point_definition,
      Initialize&& initialize) const {
    if (prepared) {
      ArrayRequire(prepared->Frame() == frame &&
                       prepared->Identity() == identity &&
                       prepared->Channels() == channels,
                   ArrayErrorCode::kLayout);
      prepared->InitializeValues(std::forward<Initialize>(initialize));
      return *prepared;
    }
    CheckSCFMemory(frame, channels, !point_definition.empty(), kMaxAllocation);
    return SCFResult<Scalar>(molecule_, channels, frame, identity,
                             std::forward<Initialize>(initialize),
                             point_definition);
  }
  void CheckSCFMemory(const AOFrame& frame, std::size_t channels, bool symmetry,
                      std::size_t limit) const {
    const auto bytes = molecule_.ResourceOwner()
                           ? molecule_.AvailableBytes(limit)
                           : molecule_.MaxMemoryBytes();
    SCFResult<Scalar>::MinimumMemory(frame.dimension, channels,
                                     options_.mixing.history,
                                     options_.fock_damping != 0, symmetry)
        .Require(bytes);
  }
  template <class Prepare>
  auto PrepareCollectiveResult(ExecutionContext& context, AOFrame frame,
                               BasisDigest identity,
                               std::span<const std::uint64_t> point_definition,
                               const Prepare& prepare) const {
    context.MatchWords(point_definition);
    std::optional<SCFResult<Scalar>> result;
    context.Validate([&] {
      if (context.Rank() == 0) {
        CheckSCFMemory(frame, Derived::kChannels, !point_definition.empty(),
                       context.MemoryLimit());
      }
      result.emplace(SCFResult<Scalar>::Allocate(
          molecule_, Derived::kChannels, frame, identity, point_definition));
    });
    AtomicPreparationReport preparation;
    const auto n = frame.dimension;
    CollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        preparation = prepare(
            result->Molecule(), NDArray<Scalar, 2>(result->Part(0), {n, n}),
            NDArray<Scalar, 2>(result->Part(1), {n, n}),
            NDArray<Scalar, 2>(result->Part(3).first(n * n), {n, n}));
      }
    });
    context.Broadcast(result->Part(0), 0);
    context.Broadcast(result->Part(1), 0);
    return std::pair{*result, preparation};
  }
  // Finish has ended the service loop; errors use the common result phase.
  void PublishCollectiveResult(
      ExecutionContext& context, SCFResult<Scalar>& result,
      std::span<const std::uint64_t> point_definition) const {
    SCFReportWire wire;
    CollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        wire.Encode(result.Report());
      }
    });
    context.Broadcast(std::span(wire.words), 0);
    context.Validate([&] {
      result.report_ = wire.Decode();
      ArrayRequire(
          result.report_.rank <= result.Frame().dimension &&
              result.report_.point_group.active == !point_definition.empty(),
          ArrayErrorCode::kLayout);
    });
    context.Broadcast(
        result.payload_->values.Span().subspan(result.memory_.offsets[2]), 0);
    context.Broadcast(result.payload_->real.Span(), 0);
    context.Broadcast(result.payload_->point_group.Span(), 0);
    context.Validate([&] {
      if (!point_definition.empty()) {
        ArrayRequire(result.payload_->point_group.Span()[std::to_underlying(
                         SCFPointGroupWord::kRank)] == result.report_.rank,
                     ArrayErrorCode::kLayout);
      }
    });
  }
  void SetSpin(int spin) {
    spin_ = spin;
  }

 private:
  Mole molecule_;
  mutable std::optional<SCFResult<Scalar>> latest_result_;
  int spin_;
  SCFOptions options_;
  Buffer<Scalar> initial_density_;
  std::optional<AOFrame> initial_density_frame_;
  InitialGuessKind guess_ = InitialGuessKind::kAtom;
  bool guess_density_ = false;
  std::optional<BasisDigest> restart_identity_;
  JKAlgorithm algorithm_ = JKAlgorithm::kInCore;
  ExecutionPolicy execution_;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
};

// Reference configuration is selected by W and its local representation. Named
// entry points retain their public compatibility hooks, not another state or
// numerical implementation. Empty configuration adds no per-method storage.
template <class Derived, class W, class R, LapackScalar T>
  requires SCFReferenceCompatible<W, R, T>
class SCFReferenceDriver : public HartreeFock<Derived, T> {
  using Core = HartreeFock<Derived, T>;
  using Constraint = typename ReferenceTraits<W>::Constraint;
  using Space = AoSpace<typename ReferenceTraits<W>::Species, R, T>;
  using Binding = SCFSpaceBinding<W, Space>;
  using Initial =
      std::conditional_t<std::same_as<Constraint, CollinearUnrestricted> ||
                             Binding::kSpinStacked,
                         std::tuple<double>, std::tuple<>>;

 public:
  using WaveFunctionType = W;
  using CoulombRepresentation = R;
  using IntegralScalar = typename AoRepresentationTraits<R>::IntegralScalar;
  static constexpr std::size_t kChannels = Binding::kChannels;
  static constexpr std::size_t kJKChannels = Binding::kJKChannels;
  auto ReferenceOrbitals() const
    requires(!std::same_as<Constraint, KramersPaired> &&
             !std::same_as<R, Rkb4C>)
  {
    return SCFPreparedReference<W, Space>(InitialSpinMixing(),
                                          this->initial_density_.Size() != 0);
  }

 protected:
  ~SCFReferenceDriver() = default;

 private:
  friend Derived;
  template <class D, class Wave, class Rep, LapackScalar S>
    requires SCFReferenceCompatible<Wave, Rep, S>
  friend class SCFReferenceDriver;
  template <class D, DiracOptions options, class Wave>
    requires(
        SCFReferenceCompatible<Wave, Rkb4C, std::complex<double>> &&
        std::same_as<typename ReferenceTraits<Wave>::Constraint, GeneralSpinor>)
  friend class RkbReferenceDriver;
  template <class D, class Wave>
    requires(
        SCFReferenceCompatible<Wave, Spinor2C, std::complex<double>> &&
        std::same_as<typename ReferenceTraits<Wave>::Constraint, KramersPaired>)
  friend class KramersReferenceDriver;
  SCFReferenceDriver(const SCFReferenceDriver&) = delete;
  SCFReferenceDriver& operator=(const SCFReferenceDriver&) = delete;
  explicit SCFReferenceDriver(const Mole& molecule) : Core(molecule) {
    static_assert(
        std::same_as<typename Derived::WaveFunctionType, W> &&
        std::same_as<typename Derived::CoulombRepresentation, R> &&
        std::same_as<typename Derived::Scalar, T> &&
        std::same_as<typename Derived::IntegralScalar, IntegralScalar> &&
        Derived::kChannels == kChannels && Derived::kJKChannels == kJKChannels);
  }

 protected:
  Derived& SetInitialSpinMixing(double mixing)
    requires(std::tuple_size_v<Initial> != 0)
  {
    // Reuse the prepared reference's range/geometry contract.
    (void)SCFPreparedReference<W, Space>(mixing);
    if constexpr (std::same_as<Constraint, CollinearUnrestricted>) {
      ArrayRequire(mixing == 0 || this->spin_ == 0, ArrayErrorCode::kLayout);
    }
    std::get<0>(initial_) = mixing;
    return static_cast<Derived&>(*this);
  }
  Derived& SetReferenceSpin(int spin) {
    if constexpr (std::same_as<Constraint, CollinearUnrestricted>) {
      ArrayRequire(spin == 0 || InitialSpinMixing() == 0,
                   ArrayErrorCode::kLayout);
    }
    this->SetSpin(spin);
    return static_cast<Derived&>(*this);
  }

 private:
  double InitialSpinMixing() const {
    if constexpr (std::tuple_size_v<Initial> == 0) {
      return 0;
    } else {
      return std::get<0>(initial_);
    }
  }
  [[no_unique_address]] Initial initial_ = [] {
    if constexpr (Binding::kSpinStacked) {
      return Initial{.05};
    } else {
      return Initial{};
    }
  }();
};

template <class Derived, LapackScalar T>
template <class OneBody>
SCFResult<T> HartreeFock<Derived, T>::Run(const OneBody& hamiltonian) const {
  return RunWithOptimizer(nullptr, hamiltonian);
}

template <class Derived, LapackScalar T>
template <class OneBody>
SCFResult<T> HartreeFock<Derived, T>::Run(ExecutionContext& context,
                                          const OneBody& hamiltonian) const {
  return RunWithOptimizer(context, nullptr, hamiltonian);
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_DRIVER_HPP
