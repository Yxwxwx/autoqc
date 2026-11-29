#ifndef AUTOQC_SCF_COMPOSITION_HPP
#define AUTOQC_SCF_COMPOSITION_HPP

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

struct SMHMicroOptions;
struct SCFStabilityOptions;
struct SCFStableOPTOptions;
enum class InitialGuessKind : std::uint8_t;

template <class H, class W, class Backend,
          class ModelPolicy = ComposedElectronicHamiltonian<
              H, W, typename Backend::CoulombRepresentation>>
class BoundElectronicSCF {
 public:
  using Scalar = typename Backend::Scalar;
  using WaveFunctionType = W;
  using Model = ModelPolicy;
  auto HamiltonianModel() const {
    return model_;
  }
  template <class Request>
    requires requires(Model& model, const Request& request) {
      model.SetSymmetry(request);
    }
  BoundElectronicSCF WithSymmetry(const Request& request) const {
    auto configured = *this;
    configured.model_.SetSymmetry(request);
    return configured;
  }
  const Mole& Molecule() const& {
    return backend_.Molecule();
  }
  const Mole& Molecule() const&& = delete;
  AOFrame Frame() const {
    return backend_.FrameFor(HamiltonianModel());
  }
  BasisDigest Identity() const {
    return HamiltonianModel().Identity(backend_.Identity());
  }
  BasisDigest PhysicalIdentity() const {
    return SCFPhysicalModelIdentity(HamiltonianModel(),
                                    Molecule().View().state_hash);
  }
  BasisDigest SymmetryIdentity() const {
    return SCFSymmetryModelIdentity(HamiltonianModel());
  }
  std::size_t Channels() const {
    return backend_.Channels();
  }
  bool HasEnergyCorrection() const {
    return SCFHasEnergyCorrection(backend_, HamiltonianModel());
  }
  BoundElectronicSCF WithInitialGuess(InitialGuessKind kind) const {
    backend_.WithInitialGuess(kind);
    return *this;
  }
  template <class Source>
    requires requires(const Source& source) {
      { source.Frame() } -> std::convertible_to<AOFrame>;
      source.Molecule().View();
      source.Channels();
      source.Occupations(std::size_t{0});
      {
        source.Coefficients(std::size_t{0}).At({std::size_t{0}, std::size_t{0}})
      } -> std::convertible_to<typename Backend::Scalar>;
    }
  BoundElectronicSCF WithInitialGuess(const Source& source) const {
    backend_.WithInitialGuess(source, HamiltonianModel());
    return *this;
  }
  BoundElectronicSCF WithInitialDensity(
      std::span<const DensityView<typename Backend::Scalar>> densities) const {
    const auto model = HamiltonianModel();
    if constexpr (requires { backend_.WithInitialDensity(densities, model); }) {
      backend_.WithInitialDensity(densities, model);
    } else {
      backend_.WithInitialDensity(densities);
    }
    return *this;
  }
  template <class Restart>
    requires requires(const Restart& restart) {
      { restart.Identity() } -> std::convertible_to<BasisDigest>;
      {
        restart.Densities()
      } -> std::convertible_to<
          std::span<const DensityView<typename Backend::Scalar>>>;
    }
  BoundElectronicSCF WithRestart(const Restart& restart) const {
    backend_.WithRestart(restart, HamiltonianModel());
    return *this;
  }
  template <class Provider>
    requires requires(const Model& model, const Provider& provider) {
      model.RequireReferenceModel(provider);
    }
  BasisDigest ModelIdentity(const Provider& provider) const {
    const auto model = HamiltonianModel();
    model.RequireReferenceModel(provider);
    return model.Identity(backend_.Identity());
  }
  auto Run() const {
    return backend_.Run(HamiltonianModel());
  }
  auto Run(ExecutionContext& context) const {
    return backend_.Run(context, HamiltonianModel());
  }
  template <class Optimizer>
  auto RunWithOptimizer(ExecutionContext& context,
                        const Optimizer& optimizer) const {
    return backend_.RunWithOptimizer(context, optimizer, HamiltonianModel());
  }
  template <class Optimizer, class Prepare>
    requires requires(Backend& backend, ExecutionContext& context,
                      const Optimizer& optimizer, const Prepare& prepare,
                      const Model& model) {
      backend.RunWithJK(context, prepare, model, optimizer);
    }
  auto RunWithOptimizer(ExecutionContext& context, const Optimizer& optimizer,
                        const Prepare& prepare) const {
    return backend_.RunWithJK(context, prepare, HamiltonianModel(), optimizer);
  }
  template <class OH, class OW, class OB, class OM>
    requires requires(Backend& target, const OB& source,
                      const SCFResult<typename OB::Scalar>& reference,
                      const SCFReferenceModels<OM, Model>& models) {
      target.EmbedReference(source, reference, models);
    }
  auto EmbedReference(const BoundElectronicSCF<OH, OW, OB, OM>& source,
                      const SCFResult<typename OB::Scalar>& reference) const {
    const auto from = source.HamiltonianModel();
    const auto to = HamiltonianModel();
    return backend_.EmbedReference(source.backend_, reference,
                                   SCFReferenceModels(from, to));
  }
  template <class Prepare>
    requires requires(Backend& backend, const Prepare& prepare,
                      const Model& model) { backend.RunWithJK(prepare, model); }
  auto RunWithJK(const Prepare& prepare) const {
    return backend_.RunWithJK(prepare, HamiltonianModel());
  }
  template <class Prepare, class Optimizer = std::nullptr_t>
    requires requires(Backend& backend, ExecutionContext& context,
                      const Prepare& prepare, const Model& model,
                      const Optimizer& optimizer) {
      backend.RunWithJK(context, prepare, model, optimizer);
    }
  auto RunWithJK(ExecutionContext& context, const Prepare& prepare,
                 const Optimizer& optimizer = nullptr) const {
    return backend_.RunWithJK(context, prepare, HamiltonianModel(), optimizer);
  }
  template <class Options = SCFStabilityOptions>
    requires requires(Backend& backend, const Options& options,
                      const Model& model) { backend.Stability(options, model); }
  auto Stability(const Options& options = {}) const {
    return backend_.Stability(options, HamiltonianModel());
  }
  template <class Options = SCFStableOPTOptions>
    requires requires(Backend& backend, const Options& options,
                      const Model& model) { backend.StableOPT(options, model); }
  auto StableOPT(const Options& options = {}) const {
    return backend_.StableOPT(options, HamiltonianModel());
  }
  template <class OH, class OW, class OB, class OM,
            class Options = SCFStabilityOptions>
    requires requires(Backend& source, OB& target,
                      const SCFReferenceModels<Model, OM>& models) {
      source.Stability(target, Options{}, models);
    }
  auto Stability(const BoundElectronicSCF<OH, OW, OB, OM>& target) const {
    Options options;
    if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                  SCFReferenceTransition::kOppositeSpin) {
      options.channel = decltype(options.channel)::kRHFSpinBreaking;
    } else if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                         SCFReferenceTransition::kComplexOrbitals) {
      options.channel = decltype(options.channel)::kRHFRealToComplex;
    }
    return Stability(target, options);
  }
  template <class OH, class OW, class OB, class OM, class Options>
    requires requires(Backend& source, OB& target, const Options& options,
                      const SCFReferenceModels<Model, OM>& models) {
      source.Stability(target, options, models);
    }
  auto Stability(const BoundElectronicSCF<OH, OW, OB, OM>& target,
                 const Options& options) const {
    const auto from = HamiltonianModel();
    const auto to = target.HamiltonianModel();
    return backend_.Stability(target.backend_, options,
                              SCFReferenceModels(from, to));
  }
  template <class OH, class OW, class OB, class OM,
            class Options = SCFStableOPTOptions>
    requires requires(Backend& source, OB& target,
                      const SCFReferenceModels<Model, OM>& models) {
      source.StableOPT(target, Options{}, models);
    }
  auto StableOPT(const BoundElectronicSCF<OH, OW, OB, OM>& target) const {
    Options options;
    if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                  SCFReferenceTransition::kOppositeSpin) {
      options.stability.channel =
          decltype(options.stability.channel)::kRHFSpinBreaking;
    } else if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                         SCFReferenceTransition::kComplexOrbitals) {
      options.stability.channel =
          decltype(options.stability.channel)::kRHFRealToComplex;
    }
    return StableOPT(target, options);
  }
  template <class OH, class OW, class OB, class OM, class Options>
    requires requires(Backend& source, OB& target, const Options& options,
                      const SCFReferenceModels<Model, OM>& models) {
      source.StableOPT(target, options, models);
    }
  auto StableOPT(const BoundElectronicSCF<OH, OW, OB, OM>& target,
                 const Options& options) const {
    const auto from = HamiltonianModel();
    const auto to = target.HamiltonianModel();
    return backend_.StableOPT(target.backend_, options,
                              SCFReferenceModels(from, to));
  }
  template <class Options = SCFStabilityOptions>
    requires requires(ExecutionContext& context, Backend& backend,
                      const Options& options, const Model& model) {
      backend.Stability(context, options, model);
    }
  auto Stability(ExecutionContext& context, const Options& options = {}) const {
    return backend_.Stability(context, options, HamiltonianModel());
  }
  template <class Options = SCFStableOPTOptions>
    requires requires(ExecutionContext& context, Backend& backend,
                      const Options& options, const Model& model) {
      backend.StableOPT(context, options, model);
    }
  auto StableOPT(ExecutionContext& context, const Options& options = {}) const {
    return backend_.StableOPT(context, options, HamiltonianModel());
  }
  template <class OH, class OW, class OB, class OM,
            class Options = SCFStabilityOptions>
    requires requires(ExecutionContext& context, Backend& source, OB& target,
                      const SCFReferenceModels<Model, OM>& models) {
      source.Stability(context, target, Options{}, models);
    }
  auto Stability(ExecutionContext& context,
                 const BoundElectronicSCF<OH, OW, OB, OM>& target) const {
    Options options;
    if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                  SCFReferenceTransition::kOppositeSpin) {
      options.channel = decltype(options.channel)::kRHFSpinBreaking;
    } else if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                         SCFReferenceTransition::kComplexOrbitals) {
      options.channel = decltype(options.channel)::kRHFRealToComplex;
    }
    return Stability(context, target, options);
  }
  template <class OH, class OW, class OB, class OM, class Options>
    requires requires(ExecutionContext& context, Backend& source, OB& target,
                      const Options& options,
                      const SCFReferenceModels<Model, OM>& models) {
      source.Stability(context, target, options, models);
    }
  auto Stability(ExecutionContext& context,
                 const BoundElectronicSCF<OH, OW, OB, OM>& target,
                 const Options& options) const {
    const auto from = HamiltonianModel();
    const auto to = target.HamiltonianModel();
    return backend_.Stability(context, target.backend_, options,
                              SCFReferenceModels(from, to));
  }
  template <class OH, class OW, class OB, class OM,
            class Options = SCFStableOPTOptions>
    requires requires(ExecutionContext& context, Backend& source, OB& target,
                      const SCFReferenceModels<Model, OM>& models) {
      source.StableOPT(context, target, Options{}, models);
    }
  auto StableOPT(ExecutionContext& context,
                 const BoundElectronicSCF<OH, OW, OB, OM>& target) const {
    Options options;
    if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                  SCFReferenceTransition::kOppositeSpin) {
      options.stability.channel =
          decltype(options.stability.channel)::kRHFSpinBreaking;
    } else if constexpr (SCFReferenceTransitionFor<Backend, OB>() ==
                         SCFReferenceTransition::kComplexOrbitals) {
      options.stability.channel =
          decltype(options.stability.channel)::kRHFRealToComplex;
    }
    return StableOPT(context, target, options);
  }
  template <class OH, class OW, class OB, class OM, class Options>
    requires requires(ExecutionContext& context, Backend& source, OB& target,
                      const Options& options,
                      const SCFReferenceModels<Model, OM>& models) {
      source.StableOPT(context, target, options, models);
    }
  auto StableOPT(ExecutionContext& context,
                 const BoundElectronicSCF<OH, OW, OB, OM>& target,
                 const Options& options) const {
    const auto from = HamiltonianModel();
    const auto to = target.HamiltonianModel();
    return backend_.StableOPT(context, target.backend_, options,
                              SCFReferenceModels(from, to));
  }
  template <class Options = SMHMicroOptions>
    requires([] {
              if constexpr (requires { Model::kSupportsSMH; }) {
                return Model::kSupportsSMH;
              } else {
                return true;
              }
            }()) &&
            requires(Backend& backend, const Options& options,
                     const Model& model) {
              backend.RunWithSMH(options, model, std::size_t{3});
            }
  auto RunWithSMH(const Options& options = {},
                  std::size_t start_cycle = 3) const {
    return backend_.RunWithSMH(options, HamiltonianModel(), start_cycle);
  }
  template <class Options = SMHMicroOptions>
  auto RunWithSMH(ExecutionContext& context, const Options& options = {},
                  std::size_t start_cycle = 3) const {
    return backend_.RunWithSMH(context, options, HamiltonianModel(),
                               start_cycle);
  }
  template <class Optimizer>
    requires requires(Backend& backend, const Optimizer& optimizer,
                      const Model& model) {
      backend.RunWithOptimizer(optimizer, model);
    }
  auto RunWithOptimizer(const Optimizer& optimizer) const {
    return backend_.RunWithOptimizer(optimizer, HamiltonianModel());
  }
  template <class Optimizer, class Prepare>
    requires requires(Backend& backend, const Optimizer& optimizer,
                      const Prepare& prepare, const Model& model) {
      backend.RunWithOptimizer(optimizer, model, prepare);
    }
  auto RunWithOptimizer(const Optimizer& optimizer,
                        const Prepare& prepare) const {
    return backend_.RunWithOptimizer(optimizer, HamiltonianModel(), prepare);
  }
  template <class Optimizer>
    requires requires(Backend& backend, Optimizer& optimizer,
                      const Model& model) {
      backend.RunWithMixingOptimizer(optimizer, model);
    }
  auto RunWithMixingOptimizer(Optimizer& optimizer) const {
    return backend_.RunWithMixingOptimizer(optimizer, HamiltonianModel());
  }
  template <class Optimizer>
  auto RunWithMixingOptimizer(ExecutionContext& context,
                              Optimizer& optimizer) const {
    return backend_.RunWithMixingOptimizer(context, optimizer,
                                           HamiltonianModel());
  }
  template <class Reference, class Consume>
    requires requires(Backend& backend, const Reference& reference,
                      Consume&& consume, const Model& model) {
      backend.WithResponse(reference, std::forward<Consume>(consume),
                           kMaxAllocation, model);
    }
  auto WithResponse(const Reference& reference, Consume&& consume,
                    std::size_t limit = kMaxAllocation) const {
    return backend_.WithResponse(reference, std::forward<Consume>(consume),
                                 limit, HamiltonianModel());
  }
  template <class Reference, class Consume>
  void WithResponse(ExecutionContext& context, const Reference& reference,
                    Consume&& consume,
                    std::size_t limit = kMaxAllocation) const {
    backend_.WithResponse(context, reference, std::forward<Consume>(consume),
                          limit, HamiltonianModel());
  }
  template <class Reference, class Consume>
    requires requires(const Backend& backend, ExecutionContext& context,
                      const Reference& reference, Consume&& consume,
                      const Model& model) {
      backend.WithResponse(context, reference, std::forward<Consume>(consume),
                           kMaxAllocation, model, JKAlgorithm::kDirect);
    }
  void WithDirectResponse(ExecutionContext& context, const Reference& reference,
                          Consume&& consume, std::size_t limit) const {
    backend_.WithResponse(context, reference, std::forward<Consume>(consume),
                          limit, HamiltonianModel(), JKAlgorithm::kDirect);
  }
  template <class Reference, class Consume>
    requires requires(const Backend& backend, ExecutionContext& context,
                      const Reference& reference, Consume&& consume,
                      const Model& model, SCFSphericalCoulombView source) {
      backend.WithResponse(context, reference, std::forward<Consume>(consume),
                           kMaxAllocation, model, source);
    }
  void WithBorrowedCoulombResponse(ExecutionContext& context,
                                   const Reference& reference,
                                   Consume&& consume, std::size_t limit,
                                   SCFSphericalCoulombView source) const {
    backend_.WithResponse(context, reference, std::forward<Consume>(consume),
                          limit, HamiltonianModel(), source);
  }
  template <class Reference, class Consume, class Options>
    requires requires(const Backend& backend, const Reference& reference,
                      Consume&& consume, const Options& options,
                      const Model& model) {
      WithSCFPhysicalResponse(backend, reference,
                              std::forward<Consume>(consume), options,
                              kMaxAllocation, model);
    }
  auto WithPhysicalResponse(const Reference& reference, Consume&& consume,
                            const Options& options,
                            std::size_t limit = kMaxAllocation) const {
    return WithSCFPhysicalResponse(backend_, reference,
                                   std::forward<Consume>(consume), options,
                                   limit, HamiltonianModel());
  }
  template <class Reference, class Consume, class Options>
  void WithPhysicalResponse(ExecutionContext& context,
                            const Reference& reference, Consume&& consume,
                            const Options& options,
                            std::size_t limit = kMaxAllocation) const {
    WithSCFPhysicalResponse(context, backend_, reference,
                            std::forward<Consume>(consume), options, limit,
                            HamiltonianModel());
  }

 private:
  template <class, class, class, class>
  friend class BoundElectronicSCF;
  template <class, class, class, class>
  friend struct MethodBindingTraits;
  BoundElectronicSCF(const H& h, Backend& backend)
      : model_(h), backend_(backend) {}
  BoundElectronicSCF(Model model, Backend& backend)
      : model_(std::move(model)), backend_(backend) {}
  Model model_;
  Backend& backend_;
};

template <class W, class Backend, class... Terms>
consteval bool ElectronicCompositionCompatible() {
  return requires(Backend& backend) {
    requires ReferenceTraits<W>::kValid;
    requires std::same_as<typename ReferenceTraits<W>::Species,
                          ElectronSpecies>;
    typename Backend::WaveFunctionType;
    typename Backend::CoulombRepresentation;
    typename Backend::Scalar;
    requires std::same_as<typename Backend::WaveFunctionType, W>;
    requires(std::same_as<typename Backend::CoulombRepresentation, SpatialAo> ||
             std::same_as<typename Backend::CoulombRepresentation, Spinor2C>);
    typename AoSpace<ElectronSpecies, typename Backend::CoulombRepresentation,
                     typename Backend::Scalar>;
    requires(
        LocalSectorCompatible<
            W, AoSpace<ElectronSpecies, typename Backend::CoulombRepresentation,
                       typename Backend::Scalar>>());
    requires(
        ElectronicCompositionTerm<Terms, W,
                                  typename Backend::CoulombRepresentation>() &&
        ...);
    requires(
        CompositionMetricCompatible<W, typename Backend::CoulombRepresentation>(
            std::type_identity<Hamiltonian<Terms...>>{}));
    requires requires(const ComposedElectronicHamiltonian<
                      Hamiltonian<Terms...>, W,
                      typename Backend::CoulombRepresentation>& model) {
      {
        backend.Run(model)
      } -> std::same_as<SCFResult<typename Backend::Scalar>>;
    };
    requires((std::same_as<typename TermTraits<Terms>::Species,
                           std::tuple<ElectronSpecies>>) ||
             ...);
  };
}

template <class... Terms, class W, class Backend>
  requires(ElectronicCompositionCompatible<W, Backend, Terms...>())
struct MethodBindingTraits<Hamiltonian<Terms...>, W, NoSymmetry, Backend> {
  static constexpr bool kValid = true;
  static auto Bind(const Hamiltonian<Terms...>& h, Backend& backend) {
    return BoundElectronicSCF<Hamiltonian<Terms...>, W, Backend>(h, backend);
  }
  static auto Bind(const Hamiltonian<Terms...>&&, Backend&) = delete;
  static auto Bind(const Hamiltonian<Terms...>&, Backend&&) = delete;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_COMPOSITION_HPP
