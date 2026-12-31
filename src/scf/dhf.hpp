#ifndef AUTOQC_SCF_DHF_HPP
#define AUTOQC_SCF_DHF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "orbitals/projection.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/functional.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

#ifdef AUTOQC_GTO_BACKEND
#include "df.hpp"
#include "mol/auxiliary.hpp"
#endif

namespace autoqc {

// PySCF's molecular-Mulliken variant of the energy-only Visscher model.
// overlap is the same RKB metric as density.frame (raw-view caller contract).
// Scratch contains one population per center; its contents are unspecified on
// failure. Inputs are never changed. No Fock/gradient correction is implied.
inline double DiracVisscherCorrection(
    const Mole& molecule, DensityView<std::complex<double>> density,
    NDArray<const std::complex<double>, 2> overlap, std::span<double> charges) {
  const auto mol = molecule.View();
  const auto frame =
      MakeAOFrame(mol, AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                  density.frame.small_component_scale);
  const auto n = frame.dimension, m = n / 2, atoms = mol.centers.size();
  const std::array shape{n, n};
  ArrayRequire(density.frame == frame &&
                   std::ranges::equal(density.matrix.shape(), shape) &&
                   std::ranges::equal(overlap.shape(), shape),
               ArrayErrorCode::kLayout);
  ArrayRequire(charges.size() >= atoms, ArrayErrorCode::kWorkspace);
  charges = charges.first(atoms);
  ArrayCheckScratch(charges, density.matrix);
  ArrayCheckScratch(charges, overlap);
  CheckJKMoleculeOutput(mol, NDArray<double, 2>(charges, {atoms, 1}));
  SCFCheckHermitian(density.matrix);
  SCFCheckHermitian(overlap);
  const auto offsets =
      mol.layout.ao_loc[as<std::size_t>(AoRepresentation::kSpinor)];
  for (std::size_t a = 0; a < atoms; ++a) {
    double population = 0;
    const auto first = offsets[mol.layout.atom_shell_offsets[a]];
    const auto last = offsets[mol.layout.atom_shell_offsets[a + 1]];
    for (std::size_t p = first; p < last; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        // Both matrices are in scaled RKB coordinates already.
        population += std::real(density.matrix.At({m + p, m + q}) *
                                overlap.At({m + q, m + p}));
      }
    }
    ArrayRequire(std::isfinite(population), ArrayErrorCode::kNumeric);
    charges[a] = population;
  }
  double energy = 0;
  for (std::size_t a = 0; a < atoms; ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto product = charges[a] * charges[b];
      if (product == 0) {
        continue;
      }
      const auto& x = mol.centers[a].position;
      const auto& y = mol.centers[b].position;
      const double distance = std::hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
      ArrayRequire(std::isfinite(distance) && distance >= 1e-5,
                   ArrayErrorCode::kNumeric);
      energy += product / distance;
    }
  }
  ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
  return energy;
}

// Non-Kramers-restricted four-component HF. The electronic spectral branch
// follows the self-consistent Fock; no fixed-hcore projector is substituted.
template <class Derived, DiracOptions physical, class W = GhfWaveFunction>
  requires(SCFReferenceCompatible<W, Rkb4C, std::complex<double>> &&
           std::same_as<typename ReferenceTraits<W>::Constraint, GeneralSpinor>)
class RkbReferenceDriver
    : public SCFReferenceDriver<Derived, W, Rkb4C, std::complex<double>>,
      public RkbSCFOrbitals {
 public:
  using Base = SCFReferenceDriver<Derived, W, Rkb4C, std::complex<double>>;
  using Scalar = typename Base::Scalar;
  using IntegralScalar = Scalar;
  using WaveFunctionType = W;
  using CoulombRepresentation = Rkb4C;
  using Base::Frame;
  using Base::Identity;
  using Base::MergeErrors;
  using Base::OrbitalGroup;
  using Base::ValidateInitial;
  static_assert(RkbHamiltonian<physical>::kTerms.count > 0);
  static constexpr auto kOptions = physical;
  auto ReferenceOrbitals() const {
    return RkbSCFOrbitals{};
  }
  Derived& WithVisscherCorrection(bool enabled = true) {
    ArrayRequire(!enabled || !kDirac.with_ssss, ArrayErrorCode::kLayout);
    visscher_ = enabled;
    return static_cast<Derived&>(*this);
  }
  bool HasVisscherCorrection() const {
    return visscher_;
  }
  // Zero disables staging; an explicit initial/restart density bypasses it.
  Derived& WithCoulombStaging(std::size_t max_cycles = 32) {
    coulomb_staging_cycles_ = max_cycles;
    return static_cast<Derived&>(*this);
  }
  using RkbSCFOrbitals::ElectronicFirst;
  using RkbSCFOrbitals::FinishMetric;
  using RkbSCFOrbitals::Initialize;
  using RkbSCFOrbitals::PrepareMetric;
  using RkbSCFOrbitals::ShiftWeight;
  using RkbSCFOrbitals::SOSCFActive;
  using RkbSCFOrbitals::UpdateOrbitals;
  using RkbSCFOrbitals::ValidateOptions;
  const DiracOptions& Dirac() const {
    return kDirac;
  }
  AOFrame MakeFrame(MoleView molecule) const {
    return SCFSpaceBinding<WaveFunctionType, SCFBackendSpace<Derived>>::
        MakeFrame(molecule, kDirac.SmallScale());
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-self-consistent-rkb-electronic-branch-dhf-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    for (auto byte : Frame().identity) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(kDirac.light_speed));
    hash.Word(as<std::uint64_t>(kDirac.interaction));
    if (!kDirac.with_ssss) {
      hash.Text("omit-ssss");
    }
    if (visscher_) {
      hash.Text("molecular-mulliken-visscher-energy-v1");
    }
    return hash.Finish();
  }

  using Base::FockInto;
  template <class Consume, class Model = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const Model& model = nullptr) const {
    const auto& hamiltonian = BindHamiltonian(model);
    // Legacy identity belongs to this entrance, not to a reusable model.
    const auto identity = [&] {
      if constexpr (std::same_as<Model, std::nullptr_t>) {
        return Identity();
      } else {
        return hamiltonian.Identity(Identity());
      }
    }();
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(reference.Frame() == Frame() && reference.Channels() == 1 &&
                     reference.Identity() == identity,
                 ArrayErrorCode::kLayout);
    const auto& owned = reference.Molecule();
    const auto limit = std::min(
        {byte_limit, owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes()});
    ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    const auto available = limit - reference.Bytes();
    const auto allocator = owned.GetAllocator();
    Runtime runtime;
    ExecutionContext context(runtime, this->execution_);
    GtoRequest request(backend_, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto weights = hamiltonian.CouplingCoefficients();
    const RkbJKPlan plan(owned.View(), request, algorithm_,
                         RkbHamiltonian<physical>{}, allocator, context,
                         available, weights[0], weights[1]);
    RkbJKWorkspace jk(
        plan, 1, allocator,
        JKContractionPolicy(algorithm_, GtoSymmetry::kS1, 1, context.Policy()),
        &context);
    const auto elements =
        ArrayMultiply(2, ArrayMultiply(Frame().dimension, Frame().dimension));
    auto used = ArraySizeAdd(sizeof(plan), plan.ControlledBytes());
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
    const auto run = [&] {
      return ConsumeResponse(owned.View(), reference.Identity(),
                             reference.Frame(), plan.Frame(), jk, values.Span(),
                             remaining, std::forward<Consume>(consume));
    };
    if constexpr (std::is_void_v<decltype(run())>) {
      run();
      context.Close();
      runtime.Shutdown();
    } else {
      auto result = run();
      context.Close();
      runtime.Shutdown();
      return result;
    }
  }

  template <class Consume, class Model = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  void WithResponse(ExecutionContext& context,
                    const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const Model& model = nullptr) const {
    const auto& hamiltonian = BindHamiltonian(model);
    context.Validate([&] {
      const auto identity = [&] {
        if constexpr (std::same_as<Model, std::nullptr_t>) {
          return Identity();
        } else {
          return hamiltonian.Identity(Identity());
        }
      }();
      ArrayRequire(reference.Frame() == Frame() && reference.Channels() == 1 &&
                       reference.Identity() == identity,
                   ArrayErrorCode::kLayout);
    });
    Base::template WithCollectiveResponse<SCFStabilityChannel::kInternal>(
        context, reference, std::forward<Consume>(consume), byte_limit,
        hamiltonian);
  }

  // Explicit energy postprocessing, including for an unconverged snapshot.
  // Report().energy and all variational optimization/stability data stay
  // intact.
  double VisscherCorrection(const SCFResult<Scalar>& result) const {
    ArrayRequire(!kDirac.with_ssss && result.Frame() == Frame() &&
                     result.Identity() == Identity() && result.Channels() == 1,
                 ArrayErrorCode::kLayout);
    const auto& owned = result.Molecule();
    const auto atoms = owned.View().centers.size();
    const auto limit =
        std::min(owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes());
    ArrayRequire(
        result.Bytes() <= limit &&
            ArrayMultiply(atoms, sizeof(double)) <= limit - result.Bytes(),
        ArrayErrorCode::kWorkspace);
    auto charges = GtoAllocate<double>(owned.GetAllocator(), atoms);
    return DiracVisscherCorrection(
        owned, {result.Frame(), result.Density(), DensitySymmetry::kHermitian},
        result.Overlap(), charges.Span());
  }

  SCFResult<Scalar> Run() const {
    return RunWithOptimizer(nullptr);
  }
  SCFResult<Scalar> Run(ExecutionContext& context) const {
    return RunWithOptimizer(context, nullptr);
  }
  template <class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> Run(ExecutionContext& context, const Model& model) const {
    return RunWithOptimizer(context, nullptr, model);
  }
  template <class Optimizer, class Model = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t, class Prepare = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  SCFResult<Scalar> RunWithOptimizer(
      ExecutionContext& context, const Optimizer& optimizer,
      const Model& model = nullptr, WeightOptimizer&& weights = nullptr,
      const MicroPrepare& prepare_micro = nullptr,
      const Prepare& custom_prepare = nullptr) const {
    const auto& hamiltonian = BindHamiltonian(model);
    AOFrame frame{};
    BasisDigest identity{};
    context.Validate([&] {
      ValidateOptions(options_);
      frame = Frame();
      ArrayRequire(hamiltonian.MakeFrame(molecule_.View()) == frame,
                   ArrayErrorCode::kLayout);
      const auto coupling = hamiltonian.CouplingCoefficients();
      ArrayRequire(!visscher_ || coupling[0] == 1., ArrayErrorCode::kLayout);
      if constexpr (std::same_as<Model, std::nullptr_t>) {
        identity = Identity();
      } else {
        identity = hamiltonian.Identity(Identity());
      }
      ArrayRequire(!restart_identity_ || *restart_identity_ == identity,
                   ArrayErrorCode::kLayout);
      ValidateInitialDensity(frame);
      ArrayRequire(molecule_.MaxMemoryBytes() <= context.MemoryLimit(),
                   ArrayErrorCode::kWorkspace);
    });
    std::array<std::uint64_t, BasisDigest{}.size() + 3> words{};
    std::copy(identity.begin(), identity.end(), words.begin());
    words[BasisDigest{}.size()] = as<std::uint64_t>(algorithm_);
    words[BasisDigest{}.size() + 1] = as<std::uint64_t>(backend_);
    words[BasisDigest{}.size() + 2] = coulomb_staging_cycles_;
    context.MatchWords(words);
    const auto point_definition = SCFPointGroupDefinition(hamiltonian);
    auto local = context.Local(context.Policy());
    GtoRequest request(backend_, GtoOperator::kOverlap,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    auto [result, preparation] = Base::PrepareCollectiveResult(
        context, frame, identity, point_definition,
        [&](const Mole& owned, auto overlap, auto hcore, auto scratch) {
          return hamiltonian.Into(owned.View(), request, overlap, hcore,
                                  scratch, owned.GetAllocator(), local,
                                  owned.MaxMemoryBytes());
        });
    if constexpr (!std::same_as<Prepare, std::nullptr_t>) {
      WithSCFJKService<Scalar, DiracCoulombLevel::kSSSS>(
          context, frame, 1, result.Molecule().GetAllocator(),
          molecule_.MaxMemoryBytes(),
          ArraySizeAdd(result.Bytes(), initial_density_.Bytes()),
          [&](auto&& ready) {
            const auto prepare = [&](const Mole& owned, GtoRequest req,
                                     JKAlgorithm algorithm, const auto& actual,
                                     ExecutionContext& jk_context,
                                     std::size_t rhs, auto&& execute) {
              return custom_prepare(
                  owned, req, algorithm, actual, jk_context, rhs,
                  [&](const AOFrame& integral_frame, auto& workspace) {
                    const auto external =
                        owned.ResourceOwner()->ReserveExternalBytes(
                            workspace.ExternalPayloadBytes());
                    return ready(integral_frame, workspace, execute);
                  });
            };
            if (context.Rank() == 0) {
              (void)RunWithContext(
                  &context, &result, &preparation, optimizer, prepare,
                  std::forward<WeightOptimizer>(weights), prepare_micro, model);
            } else {
              auto req = request;
              req.op = GtoOperator::kCoulomb;
              const auto peer = [&](const auto& actual) {
                (void)prepare(result.Molecule(), req, algorithm_, actual, local,
                              std::size_t{1}, [](const AOFrame&, auto&) {
                                return SCFReport{};
                              });
              };
              if constexpr (std::same_as<Model, std::nullptr_t>) {
                peer(RkbHamiltonian<physical>{});
              } else {
                peer(hamiltonian);
              }
            }
          });
    } else {
      Base::WithCollectiveJK(
          context, result, frame, hamiltonian, molecule_.MaxMemoryBytes(),
          initial_density_.Bytes(), [&](auto& jk) {
            const auto prepare = [&](const Mole&, GtoRequest, JKAlgorithm,
                                     const auto&, ExecutionContext&,
                                     std::size_t, auto&& consume) {
              return consume(frame, jk);
            };
            (void)RunWithContext(
                &context, &result, &preparation, optimizer, prepare,
                std::forward<WeightOptimizer>(weights), prepare_micro, model);
          });
    }
    Base::PublishCollectiveResult(context, result, point_definition);
    local.Close();
    latest_result_ = result;
    return result;
  }
  template <class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> Run(const Model& model) const {
    return RunWithOptimizer(nullptr, nullptr, nullptr, nullptr, model);
  }
  template <class Optimizer, class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> RunWithOptimizer(const Optimizer& optimizer,
                                     const Model& model) const {
    return RunWithOptimizer(optimizer, nullptr, nullptr, nullptr, model);
  }
  template <class Optimizer, class Model, class Prepare>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> RunWithOptimizer(const Optimizer& optimizer,
                                     const Model& model,
                                     const Prepare& prepare) const {
    return RunWithOptimizer(optimizer, prepare, nullptr, nullptr, model);
  }
  template <class WeightOptimizer, class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> RunWithMixingOptimizer(WeightOptimizer& weights,
                                           const Model& model) const {
    return RunWithOptimizer(nullptr, nullptr, weights, nullptr, model);
  }
  template <class WeightOptimizer, class Model = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  SCFResult<Scalar> RunWithMixingOptimizer(ExecutionContext& context,
                                           WeightOptimizer& weights,
                                           const Model& model = nullptr) const {
    return RunWithOptimizer(context, nullptr, model, weights);
  }
  template <class Model = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  SCFResult<Scalar> RunWithSMH(ExecutionContext& context,
                               SMHMicroOptions options = {},
                               const Model& model = nullptr,
                               std::size_t start_cycle = 3) const {
    return RunWithSMHContext(&context, options, start_cycle, model);
  }
  template <class Model = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options = {},
                               std::size_t start_cycle = 3,
                               const Model& model = nullptr) const {
    return RunWithSMHContext(nullptr, options, start_cycle, model);
  }

 private:
  template <class Model>
  SCFResult<Scalar> RunWithSMHContext(ExecutionContext* context,
                                      SMHMicroOptions options,
                                      std::size_t start_cycle,
                                      const Model& model) const {
    const auto validate = [&] {
      options.Validate();
      ArrayRequire(!options_.soscf, ArrayErrorCode::kLayout);
      (void)ArrayMultiply(options_.max_cycles,
                          ArraySizeAdd(options.max_iterations, 1));
    };
    if (context) {
      context->Validate(validate);
    } else {
      validate();
    }
    const auto scale = SMHCoulombScale(BindHamiltonian(model));
    const auto prepare_micro = [&](const Mole& owned, const auto& problem,
                                   auto filling, Allocator allocator,
                                   std::size_t limit, auto&& iterate,
                                   const auto& orbitals) {
      return Base::WithSMHMicro(options, start_cycle, owned, problem, filling,
                                allocator, limit, iterate, orbitals, scale);
    };
    if (context) {
      return RunWithOptimizer(*context, nullptr, model, nullptr, prepare_micro);
    }
    return RunWithOptimizer(nullptr, nullptr, nullptr, prepare_micro, model);
  }

 public:
  template <class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options, const Model& model,
                               std::size_t start_cycle = 3) const {
    return RunWithSMH(options, start_cycle, model);
  }
  template <class Prepare>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare) const {
    return RunWithOptimizer(nullptr, prepare);
  }
  template <class Prepare, class Model>
    requires DiracSCFModel<Model, physical>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare,
                              const Model& model) const {
    return RunWithOptimizer(nullptr, prepare, nullptr, nullptr, model);
  }
  template <class Prepare, class Model = std::nullptr_t,
            class Optimizer = std::nullptr_t>
    requires(std::same_as<Model, std::nullptr_t> ||
             DiracSCFModel<Model, physical>)
  SCFResult<Scalar> RunWithJK(ExecutionContext& context, const Prepare& prepare,
                              const Model& model = nullptr,
                              const Optimizer& optimizer = nullptr) const {
    return RunWithOptimizer(context, optimizer, model, nullptr, nullptr,
                            prepare);
  }
  template <class WeightOptimizer>
  SCFResult<Scalar> RunWithMixingOptimizer(WeightOptimizer& weights) const {
    return RunWithOptimizer(nullptr, nullptr, weights);
  }
  template <class Optimizer, class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t, class Model = std::nullptr_t>
    requires(!std::same_as<Optimizer, ExecutionContext> &&
             !DiracSCFModel<Prepare, physical> &&
             (std::same_as<Model, std::nullptr_t> ||
              DiracSCFModel<Model, physical>))
  SCFResult<Scalar> RunWithOptimizer(
      const Optimizer& optimizer, const Prepare& prepare = nullptr,
      WeightOptimizer&& weight_optimizer = nullptr,
      const MicroPrepare& prepare_micro = nullptr,
      const Model& model = nullptr) const {
    return RunWithContext(nullptr, nullptr, nullptr, optimizer, prepare,
                          std::forward<WeightOptimizer>(weight_optimizer),
                          prepare_micro, model);
  }

 private:
  template <class Optimizer, class Prepare, class WeightOptimizer,
            class MicroPrepare, class Model>
  SCFResult<Scalar> RunWithContext(
      ExecutionContext* outer, SCFResult<Scalar>* prepared,
      const AtomicPreparationReport* one_body_report,
      const Optimizer& optimizer, const Prepare& prepare,
      WeightOptimizer&& weight_optimizer, const MicroPrepare& prepare_micro,
      const Model& model) const {
    const auto options = options_;
    const auto backend = backend_;
    const auto algorithm = algorithm_;
    const auto execution = outer ? outer->Policy() : this->execution_;
    const auto guess_kind = guess_;
    const bool corrected = visscher_;
    const auto staging_cycles = coulomb_staging_cycles_;
    const bool supplied_density = initial_density_.Size() != 0;
    const bool initial_guess_density =
        guess_density_ ||
        (!supplied_density && guess_kind != InitialGuessKind::kCore);
    ValidateOptions(options);
    if constexpr (!std::is_same_v<Optimizer, std::nullptr_t>) {
      ArrayRequire(!options.soscf && options.damping == 0,
                   ArrayErrorCode::kLayout);
    }
    (void)kDirac.SmallScale();
    const auto& hamiltonian = BindHamiltonian(model);
    // Legacy identity belongs to this entrance, not to a reusable model.
    const auto identity = [&] {
      if constexpr (std::same_as<Model, std::nullptr_t>) {
        return Identity();
      } else {
        return hamiltonian.Identity(Identity());
      }
    }();
    ArrayRequire(hamiltonian.MakeFrame(molecule_.View()) == Frame(),
                 ArrayErrorCode::kLayout);
    const auto weights = hamiltonian.CouplingCoefficients();
    ArrayRequire(!corrected || weights[0] == 1., ArrayErrorCode::kLayout);
    ArrayRequire(!restart_identity_ || *restart_identity_ == identity,
                 ArrayErrorCode::kLayout);
    const auto frame = Frame();
    ValidateInitialDensity(frame);
    const auto electrons = molecule_.View().electrons;
    ArrayRequire(electrons <= frame.dimension / 2, ArrayErrorCode::kShape);
    if (electrons % 2) {
      msg::println<2>(
          stderr,
          "DHF: odd-electron non-Kramers state; time-reversal symmetry is not "
          "imposed.");
    }
    const auto filling = Base::Filling(electrons, this->spin_);
    const auto reference_orbitals = ReferenceOrbitals();
    const auto point_definition = SCFPointGroupDefinition(hamiltonian);
    auto result = Base::InitializeResult(
        prepared, 1, frame, identity, point_definition,
        [&](const Mole& owned, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, SCFStateView<Scalar> state,
            std::span<std::uint64_t> point_words) {
          if (supplied_density) {
            std::ranges::copy(initial_density_.Span(), state.density.begin());
          }
          const auto nuclear_energy =
              SCFClassicalEnergy(owned.View(), hamiltonian);
          const auto allocator = owned.GetAllocator();
          const auto n = frame.dimension, count = ArrayMultiply(n, n);
          std::optional<Runtime> runtime;
          if (!outer) {
            runtime.emplace();
          }
          auto context = outer ? outer->Local() : ExecutionContext(*runtime);
          GtoRequest request(backend, GtoOperator::kOverlap,
                             AoRepresentation::kSpinor);
          request.memory_mode = GtoMemoryMode::kAllowExternal;
          const auto preparation =
              one_body_report
                  ? *one_body_report
                  : hamiltonian.Into(owned.View(), request, overlap, hcore,
                                     state.Fock(0), allocator, context,
                                     owned.MaxMemoryBytes());
          request.op = GtoOperator::kCoulomb;
          std::size_t consumed = 0;
          bool completed = false;
          auto execute = [&](const AOFrame& integral_frame, auto& jk) {
            ArrayRequire(++consumed == 1, ArrayErrorCode::kLayout);
            ArrayRequire(integral_frame == frame, ArrayErrorCode::kLayout);
            using Workspace = std::remove_reference_t<decltype(jk)>;
            const auto owner = owned.ResourceOwner();
            const auto external = owner->ReserveExternalBytes([&] {
              if constexpr (requires { jk.ExternalPayloadBytes(); }) {
                return outer ? std::size_t{0} : jk.ExternalPayloadBytes();
              } else {
                return std::size_t{0};
              }
            }());
            auto values =
                GtoAllocate<Scalar>(allocator, ArrayMultiply(2, count));
            const SCFProblemView<Scalar> problem{
                frame, overlap.AsConst(), hcore.AsConst(), nuclear_energy};
            auto charges = GtoAllocate<double>(
                allocator, corrected ? owned.View().centers.size() : 0);
            using Space = SCFBackendSpace<Derived>;
            SCFJKPotential<WaveFunctionType, Space, Workspace,
                           std::tuple<DiracCoulombLevel>>
                potential(
                    owned.View(), Space(frame), integral_frame, identity, jk,
                    values.Span(), 1, &Derived::FockInto,
                    [](SCFStateView<Scalar> current, std::size_t h) {
                      return Derived::DensityBlock(current, h).AsConst();
                    },
                    &Derived::DensityBlock, DensitySymmetry::kHermitian,
                    std::tuple{DiracCoulombLevel::kSSSS});
            const SCFDeterminantFunctional<decltype(potential)> functional(
                potential, problem, filling, std::nullopt,
                &Derived::EffectiveFockInto);
            ArrayRequire(functional.MetadataBytes() <= owned.MaxMemoryBytes(),
                         ArrayErrorCode::kWorkspace);
            const auto execution_limit =
                owned.MaxMemoryBytes() - functional.MetadataBytes();
            struct FockBuilder {
              const Mole& molecule;
              AOFrame frame;
              const decltype(functional)& functional;
              NDArray<const Scalar, 2> overlap;
              std::span<double> charges;
              bool corrected;
              DiracCoulombLevel level = DiracCoulombLevel::kSSSS;
              void operator()(SCFStateView<Scalar> current,
                              std::span<Scalar> effective) const {
                functional.BuildInto(current, effective,
                                     DensitySymmetry::kHermitian, level);
              }
              void ValidateProblem(
                  const SCFProblemView<Scalar>& problem,
                  std::span<const SCFOccupation> filling) const {
                functional.ValidateProblem(problem, filling);
              }
              double ClassicalEnergy() const {
                return functional.ClassicalEnergy();
              }
              void AccumulateTraces(SCFStateView<Scalar> current, std::size_t h,
                                    double& energy, double& electrons) const {
                functional.AccumulateTraces(current, h, energy, electrons);
              }
              double VariationalEnergy(SCFStateView<Scalar> current) const {
                return functional.VariationalEnergy(current);
              }
              std::optional<double> EnergyCorrection(
                  SCFStateView<Scalar> current) const {
                if (!corrected) {
                  return std::nullopt;
                }
                return DiracVisscherCorrection(
                    molecule,
                    {frame, current.Density(0).AsConst(),
                     DensitySymmetry::kHermitian},
                    overlap, charges);
              }
            };
            const FockBuilder build{owned,          frame,
                                    functional,     overlap.AsConst(),
                                    charges.Span(), corrected};
            const auto consume_orbitals = [&](const auto& orbitals,
                                              std::size_t prepared_bytes = 0) {
              ArrayRequire(prepared_bytes <= execution_limit,
                           ArrayErrorCode::kWorkspace);
              const auto remaining = std::min(execution_limit - prepared_bytes,
                                              owner->AvailableBytes());
              using Chart =
                  SCFOrbitalChartFor<std::decay_t<decltype(orbitals)>>;
              bool guess_density = initial_guess_density;
              InitialGuessReport guess_report;
              if (!supplied_density && guess_density) {
                const auto guess = MakeInitialGuess<Scalar>(
                    owned, frame, 1, request, guess_kind,
                    options.overlap_cutoff, {}, &guess_report);
                std::ranges::copy(guess.Span(), state.density.begin());
              }
              SCFReport preliminary;
              bool have_density = supplied_density || guess_density;
              if (staging_cycles && !supplied_density) {
                for (auto level :
                     {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL}) {
                  if (level == DiracCoulombLevel::kSSLL && !kDirac.with_ssss) {
                    break;
                  }
                  auto controls = options;
                  controls.max_cycles = staging_cycles;
                  controls.energy_tolerance =
                      level == DiracCoulombLevel::kLLLL ? 1e-2 : 1e-3;
                  controls.gradient_tolerance = controls.density_tolerance = .1;
                  controls.soscf.reset();
                  // Each phase releases its driver scratch before preparing the
                  // next.
                  SCFWorkspace<Scalar> stage(n, 1, allocator, controls,
                                             remaining, execution);
                  auto phase_build = build;
                  phase_build.level = level;
                  const auto report = stage.Run(
                      problem, filling, state, phase_build, have_density,
                      orbitals,
                      static_cast<SCFSOSCFWorkspace<Scalar, Chart>*>(nullptr),
                      nullptr, nullptr, guess_density, weight_optimizer);
                  ++preliminary.dirac_preliminary_stages;
                  preliminary.dirac_preliminary_fock_calls =
                      ArraySizeAdd(preliminary.dirac_preliminary_fock_calls,
                                   report.exact_fock_calls);
                  preliminary.dirac_preliminary_iterations =
                      ArraySizeAdd(preliminary.dirac_preliminary_iterations,
                                   report.iterations);
                  preliminary.dirac_preliminary_converged &= report.converged;
                  have_density = true;
                  guess_density = false;
                }
              }
              SCFWorkspace<Scalar,
                           !std::is_same_v<MicroPrepare, std::nullptr_t>>
                  workspace(n, 1, allocator, options, remaining, execution);
              std::optional<SCFSOSCFWorkspace<Scalar, Chart>> soscf;
              if (options.soscf) {
                soscf.emplace(n, 1, allocator, *options.soscf, orbitals,
                              remaining - workspace.Bytes());
              }
              const auto iterate = [&](auto&& micro) {
                if constexpr (std::is_same_v<Optimizer, std::nullptr_t>) {
                  return workspace.Run(
                      problem, filling, state, build, have_density, orbitals,
                      soscf ? &*soscf : nullptr, nullptr, nullptr,
                      guess_density, weight_optimizer, micro);
                } else {
                  return workspace.Run(
                      problem, filling, state, build, have_density, orbitals,
                      static_cast<SCFSOSCFWorkspace<Scalar, Chart>*>(nullptr),
                      functional,
                      [&](std::size_t rank, auto&& iterate) {
                        return optimizer(
                            state, identity, rank, orbitals, allocator,
                            remaining - workspace.Bytes(), iterate);
                      },
                      guess_density, weight_optimizer, micro);
                }
              };
              auto report = [&] {
                if constexpr (std::is_same_v<MicroPrepare, std::nullptr_t>) {
                  return iterate(nullptr);
                } else {
                  const auto available =
                      std::min(owned.ResourceOwner()->AvailableBytes(),
                               remaining - workspace.Bytes());
                  if constexpr (requires {
                                  prepare_micro(owned, problem, filling,
                                                allocator, available, iterate,
                                                orbitals);
                                }) {
                    return prepare_micro(owned, problem, filling, allocator,
                                         available, iterate, orbitals);
                  } else {
                    return prepare_micro(owned, problem, filling, allocator,
                                         available, iterate);
                  }
                }
              }();
              report.initial_guess = guess_report;
              report.hamiltonian_preparation = preparation;
              report.dirac_preliminary_stages =
                  preliminary.dirac_preliminary_stages;
              report.dirac_preliminary_fock_calls =
                  preliminary.dirac_preliminary_fock_calls;
              report.dirac_preliminary_iterations =
                  preliminary.dirac_preliminary_iterations;
              report.dirac_preliminary_converged =
                  preliminary.dirac_preliminary_converged;
              if constexpr (requires {
                              orbitals.AnnotateReport(report, state,
                                                      point_words);
                            }) {
                orbitals.AnnotateReport(report, state, point_words);
              }
              completed = true;
              return report;
            };
            return Base::WithOrbitals(owned, hamiltonian,
                                      functional.MetadataBytes(),
                                      consume_orbitals, reference_orbitals);
          };
          auto jk_context = outer ? outer->Local(execution)
                                  : ExecutionContext(*runtime, execution);
          const auto report = [&] {
            if constexpr (!std::same_as<Prepare, std::nullptr_t>) {
              // A custom provider must receive the same weighted physical
              // model as core/identity preparation, including staging terms.
              if constexpr (!std::same_as<Model, std::nullptr_t>) {
                return prepare(owned, request, algorithm, hamiltonian,
                               jk_context, std::size_t{1}, execute);
              } else {
                return prepare(owned, request, algorithm,
                               RkbHamiltonian<physical>{}, jk_context,
                               std::size_t{1}, execute);
              }
            } else {
              return hamiltonian.WithJK(owned, request, algorithm, jk_context,
                                        std::size_t{1}, execute);
            }
          }();
          ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
          jk_context.Close();
          context.Close();
          if (runtime) {
            runtime->Shutdown();
          }
          return report;
        });
    if (!prepared) {
      latest_result_ = result;
    }
    return result;
  }

  friend Derived;
  RkbReferenceDriver(const RkbReferenceDriver&) = delete;
  RkbReferenceDriver& operator=(const RkbReferenceDriver&) = delete;
  explicit RkbReferenceDriver(const Mole& molecule) : Base(molecule) {}

 protected:
  ~RkbReferenceDriver() = default;

 private:
  template <class Model>
  static decltype(auto) BindHamiltonian(const Model& model) {
    if constexpr (std::same_as<Model, std::nullptr_t>) {
      return DefaultDiracModel<WaveFunctionType, physical>{};
    } else {
      return (model);
    }
  }
  using Base::algorithm_;
  using Base::backend_;
  using Base::ConsumeResponse;
  using Base::guess_;
  using Base::guess_density_;
  using Base::initial_density_;
  using Base::latest_result_;
  using Base::molecule_;
  using Base::options_;
  using Base::restart_identity_;
  using Base::ValidateInitialDensity;
  static constexpr auto kDirac = physical;
  std::size_t coulomb_staging_cycles_ = 0;
  bool visscher_ = false;
};

// Compatibility entrance; the reference driver owns the RKB execution path.
template <DiracOptions physical = DiracOptions{}>
class DHF final : public RkbReferenceDriver<DHF<physical>, physical> {
  using Driver = RkbReferenceDriver<DHF<physical>, physical>;

 public:
  using Base = typename Driver::Base;
  using Model = DefaultDiracModel<GhfWaveFunction, physical>;
  Model HamiltonianModel() const {
    return {};
  }
  explicit DHF(const Mole& molecule) : Driver(molecule) {}
  template <std::size_t atoms>
  explicit DHF(const MoleSpec<atoms>& spec)
      : DHF(spec.Build(), LocalPolicy()) {}
  template <std::size_t atoms>
  explicit DHF(const MolePlan<atoms>& plan)
      : DHF(plan.Build(), LocalPolicy()) {}

  ExecutionPolicy LocalExecution() const {
    return this->execution_;
  }
#ifdef AUTOQC_GTO_BACKEND
  // The new reference retains the fitted molecule's shared factor storage.
  DHF DensityFit(AuxiliaryBasis::Request auxiliary = {},
                 double cutoff = 1e-10) && {
    DF fit(this->Molecule());
    fit.Build(auxiliary, DFSpace::kDirac, cutoff,
              EinsumPolicyFor(LocalExecution()));
    return DHF(fit.Molecule(), LocalExecution());
  }
  DHF DensityFit(ExecutionContext& context,
                 AuxiliaryBasis::Request auxiliary = {},
                 double cutoff = 1e-10) && {
    DF fit(this->Molecule());
    fit.Build(context, auxiliary, DFSpace::kDirac, cutoff);
    return DHF(fit.Molecule(), context.Policy());
  }
  template <std::size_t shells>
  DHF DensityFit(const DFPlan<shells>& plan, double cutoff = 1e-10) && {
    ArrayRequire(plan.Space() == DFSpace::kDirac, ArrayErrorCode::kLayout);
    DF fit(this->Molecule());
    fit.Build(plan, cutoff, EinsumPolicyFor(LocalExecution()));
    return DHF(fit.Molecule(), LocalExecution());
  }
  template <std::size_t shells>
  DHF DensityFit(ExecutionContext& context, const DFPlan<shells>& plan,
                 double cutoff = 1e-10) && {
    context.Require(plan.Space() == DFSpace::kDirac, ArrayErrorCode::kLayout);
    DF fit(this->Molecule());
    fit.Build(context, plan, cutoff);
    return DHF(fit.Molecule(), context.Policy());
  }
#endif
  DHF& WithVisscherCorrection(bool enabled = true) {
    return Driver::WithVisscherCorrection(enabled);
  }
  DHF& WithCoulombStaging(std::size_t max_cycles = 32) {
    return Driver::WithCoulombStaging(max_cycles);
  }

 private:
  DHF(const Mole& molecule, ExecutionPolicy policy) : Driver(molecule) {
    this->WithExecution(policy);
  }
  static ExecutionPolicy LocalPolicy() {
    const auto threads = AcquireDefaultResources()->Threads();
    return {
        threads,
        threads > 1 ? ExecutionMode::kOuterParallel : ExecutionMode::kSerial,
        LocalSchedule::kStatic, GetBlasCapabilities()};
  }
};

// Borrowed electronic columns; the source result or explicit destination
// buffers must outlive the view. Identity fingerprints the actual coefficients.
struct DiracElectronicSpace {
  AOFrame frame;
  BasisDigest hamiltonian, identity;
  NDArray<const std::complex<double>, 2> coefficients;
  std::span<const double> energies, occupations;
  NoPairSpaceView<std::complex<double>> NoPairSpace() const {
    return {frame, {hamiltonian, identity}, coefficients};
  }
};
inline BasisDigest SCFDiracElectronicIdentity(
    const BasisDigest& identity,
    NDArray<const std::complex<double>, 2> coefficients) {
  BasisHash hash;
  hash.Text("autoqc-stored-dirac-electronic-projector-v1");
  for (auto byte : identity) {
    hash.Byte(byte);
  }
  hash.Word(coefficients.shape()[1]);
  for (std::size_t i = 0; i < coefficients.Size(); ++i) {
    const auto value = coefficients.Read(coefficients.LinearOffset(i));
    for (auto component : {value.real(), value.imag()}) {
      ArrayRequire(std::isfinite(component), ArrayErrorCode::kNumeric);
      hash.Word(std::bit_cast<std::uint64_t>(component == 0 ? 0. : component));
    }
  }
  return hash.Finish();
}
inline DiracElectronicSpace ElectronicOrbitals(
    const SCFResult<std::complex<double>>& result) {
  ArrayRequire(
      result.Frame().layout == AOFrameLayout::kRkb && result.Channels() == 1,
      ArrayErrorCode::kLayout);
  const auto first = RkbSCFOrbitals::ElectronicFirst(
      result.Energies(), .5 / result.Frame().small_component_scale);
  const auto occupations = result.Occupations();
  for (std::size_t i = 0; i < occupations.size(); ++i) {
    ArrayRequire(occupations[i] == 0 || (i >= first && occupations[i] == 1),
                 ArrayErrorCode::kNumeric);
  }
  const auto full = result.Coefficients();
  const auto n = result.Frame().dimension;
  const NDArray<const std::complex<double>, 2> coefficients(
      full.Storage(), {n, first}, {as<std::ptrdiff_t>(n), 1}, first);

  return {result.Frame(),
          result.Identity(),
          SCFDiracElectronicIdentity(result.Identity(), coefficients),
          coefficients,
          result.Energies().subspan(first),
          occupations.subspan(first)};
}
// Explicit bounded gather for non-affine electronic columns in canonical
// symmetry order. columns is caller scratch and may change on failure.
inline DiracElectronicSpace ElectronicOrbitalsInto(
    const SCFResult<std::complex<double>>& result,
    NDArray<std::complex<double>, 2> coefficients, std::span<double> energies,
    std::span<double> occupations, std::span<std::size_t> columns) {
  const auto frame = result.Frame();
  const auto n = frame.dimension, count = n / 2;
  RkbSCFOrbitals::ValidateFrame(frame);
  ArrayRequire(
      result.Channels() == 1 && result.Report().rank == n &&
          !coefficients.IsConjugated() && coefficients.shape()[0] == n &&
          coefficients.shape()[1] == count && energies.size() == count &&
          occupations.size() == count && columns.size() == count,
      ArrayErrorCode::kShape);
  const NDArray<double, 1> energy_output(energies, {count}),
      occupation_output(occupations, {count});
  const NDArray<const double, 1> source_energies(result.Energies(), {n}),
      source_occupations(result.Occupations(), {n});
  const auto check = [&](auto output) {
    ArrayCheckOutput(output, result.Overlap(), result.Hcore(), result.Density(),
                     result.Fock(), result.Coefficients(), source_energies,
                     source_occupations);
  };
  check(coefficients);
  check(energy_output);
  check(occupation_output);
  ArrayCheckOutput(coefficients, energy_output, occupation_output);
  ArrayCheckOutput(energy_output, occupation_output);
  ArrayCheckScratch(columns, coefficients, energy_output, occupation_output,
                    result.Overlap(), result.Hcore(), result.Density(),
                    result.Fock(), result.Coefficients(), source_energies,
                    source_occupations);
  const auto light_speed = .5 / frame.small_component_scale;
  RkbSCFOrbitals::ElectronicColumnsInto(result.Energies(), light_speed,
                                        columns);
  for (std::size_t j = 0; j < n; ++j) {
    const auto filling = result.Occupations()[j];
    ArrayRequire(
        (filling == 0 || filling == 1) &&
            (result.Energies()[j] > -light_speed * light_speed || filling == 0),
        ArrayErrorCode::kNumeric);
  }
  for (auto j : columns) {
    for (std::size_t p = 0; p < n; ++p) {
      ArrayRequire(SolverFinite(result.Coefficients().At({p, j})),
                   ArrayErrorCode::kNumeric);
    }
  }
  for (std::size_t j = 0; j < count; ++j) {
    energies[j] = result.Energies()[columns[j]];
    occupations[j] = result.Occupations()[columns[j]];
    for (std::size_t p = 0; p < n; ++p) {
      coefficients.At({p, j}) = result.Coefficients().At({p, columns[j]});
    }
  }
  return {frame,
          result.Identity(),
          SCFDiracElectronicIdentity(result.Identity(), coefficients.AsConst()),
          coefficients.AsConst(),
          energies,
          occupations};
}

DiracElectronicSpace ElectronicOrbitals(
    const SCFResult<std::complex<double>>&&) = delete;

}  // namespace autoqc
#endif  // AUTOQC_SCF_DHF_HPP
