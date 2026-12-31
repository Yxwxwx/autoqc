#ifndef AUTOQC_SCF_ITERATION_HPP
#define AUTOQC_SCF_ITERATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hamiltonian.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/soscf.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

enum class SCFConvergence : std::uint8_t { kStrict, kPySCFSpinor };

template <class HF>
ExecutionPolicy SCFLocalExecution(const HF& hf) {
  if constexpr (requires { hf.LocalExecution(); }) {
    return hf.LocalExecution();
  }
  return {};
}

struct SCFReport;

struct SCFOptions {
  std::size_t max_cycles = 64;
  double energy_tolerance = 1e-10, gradient_tolerance = 1e-7;
  double density_tolerance = 1e-7, overlap_cutoff = 1e-10;
  double damping = 0;
  MixingOptions mixing;
  double fock_damping = 0, level_shift = 0;
  DIISKind diis = DIISKind::kCDIIS;
  // Zero keeps the selected energy model; positive switches once to CDIIS.
  double diis_switch_gradient = 0;
  SimplexOptions simplex;
  std::optional<SOSCFOptions> soscf;
  SCFConvergence convergence = SCFConvergence::kStrict;
  // Synchronous observer of the physical Fock evaluation, on the solver rank.
  void (*progress)(const SCFReport&, bool verification) = nullptr;
  void Validate() const {
    mixing.Validate();
    simplex.Validate();
    if (soscf) {
      soscf->Validate();
      ArrayRequire(damping == 0, ArrayErrorCode::kLayout);
    }
    ArrayRequire(diis <= DIISKind::kADIIS &&
                     convergence <= SCFConvergence::kPySCFSpinor &&
                     std::isfinite(diis_switch_gradient) &&
                     diis_switch_gradient >= 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(max_cycles > 0, ArrayErrorCode::kShape);
    for (double value : {energy_tolerance, gradient_tolerance,
                         density_tolerance, overlap_cutoff}) {
      ArrayRequire(std::isfinite(value) && value > 0, ArrayErrorCode::kNumeric);
    }
    ArrayRequire(overlap_cutoff < 1 && std::isfinite(damping) && damping >= 0 &&
                     damping < 1 && std::isfinite(fock_damping) &&
                     fock_damping >= 0 && fock_damping < 1 &&
                     std::isfinite(level_shift) && level_shift >= 0,
                 ArrayErrorCode::kNumeric);
  }
};
enum class SCFNewtonActivation : std::uint8_t {
  kNone,
  kSlowProgress,
  kCycleLimit
};

using InitialGuessReport = AtomicPreparationReport;

template <class Model>
BasisDigest SCFPhysicalModelIdentity(const Model& model,
                                     const BasisDigest& base = {}) {
  if constexpr (requires { model.PhysicalIdentity(base); }) {
    return model.PhysicalIdentity(base);
  } else {
    return model.Identity(base);
  }
}
template <class Model>
BasisDigest SCFSymmetryModelIdentity(const Model& model) {
  if constexpr (requires { model.SymmetryIdentity(); }) {
    return model.SymmetryIdentity();
  } else {
    return {};
  }
}

// Borrowed models of the same physical operator. Symmetry requests may differ;
// closure-dependent changes of the physical operator still reject release.
template <class Source, class Target>
struct SCFReferenceModels {
  const Source& source;
  const Target& target;
  SCFReferenceModels(const Source& from, const Target& to)
      : source(from), target(to) {
    ArrayRequire(
        SCFPhysicalModelIdentity(source) == SCFPhysicalModelIdentity(target),
        ArrayErrorCode::kLayout);
    const auto from_symmetry = SCFSymmetryModelIdentity(source);
    const auto to_symmetry = SCFSymmetryModelIdentity(target);
    if (from_symmetry != to_symmetry && to_symmetry != BasisDigest{}) {
      if constexpr (requires { source.RequireReferenceTarget(target); }) {
        source.RequireReferenceTarget(target);
      } else {
        ArrayRequire(false, ArrayErrorCode::kLayout);
      }
    }
  }
};
template <class Model>
inline constexpr bool kSeparateSCFModels = false;
template <class Source, class Target>
inline constexpr bool kSeparateSCFModels<SCFReferenceModels<Source, Target>> =
    true;

template <class Model>
  requires(!kSeparateSCFModels<std::remove_cvref_t<Model>>)
const Model& SCFSourceModel(const Model& model) {
  return std::as_const(model);
}
template <class Model>
  requires(!kSeparateSCFModels<std::remove_cvref_t<Model>>)
const Model& SCFSourceModel(const Model&&) = delete;
template <class Source, class Target>
const Source& SCFSourceModel(const SCFReferenceModels<Source, Target>& models) {
  return models.source;
}
template <class Model>
  requires(!kSeparateSCFModels<std::remove_cvref_t<Model>>)
const Model& SCFTargetModel(const Model& model) {
  return std::as_const(model);
}
template <class Model>
  requires(!kSeparateSCFModels<std::remove_cvref_t<Model>>)
const Model& SCFTargetModel(const Model&&) = delete;
template <class Source, class Target>
const Target& SCFTargetModel(const SCFReferenceModels<Source, Target>& models) {
  return models.target;
}

struct SFX2C1ePolicy;
struct NonrelativisticOneBody;
template <class Model>
using SCFSourceModelType =
    std::remove_cvref_t<decltype(SCFSourceModel(std::declval<const Model&>()))>;
template <class Model>
using SCFTargetModelType =
    std::remove_cvref_t<decltype(SCFTargetModel(std::declval<const Model&>()))>;
template <class Model>
concept SCFSpatialReferenceModel =
    std::same_as<Model, NonrelativisticOneBody> ||
    std::derived_from<Model, SFX2C1ePolicy> || requires {
      typename Model::Representation;
      requires std::same_as<typename Model::Representation, SpatialAo>;
    };

template <class Method, class Model>
BasisDigest SCFModelIdentity(const Method& method, const Model& model) {
  if constexpr (requires { method.ModelIdentity(model); }) {
    return method.ModelIdentity(model);
  } else {
    return model.Identity(method.Identity());
  }
}

template <class Method, class Model>
bool SCFHasEnergyCorrection(const Method& method, const Model& model) {
  if constexpr (requires { model.EnergyOffset(); }) {
    const std::optional<double> correction{model.EnergyOffset()};
    ArrayRequire(!correction || std::isfinite(*correction),
                 ArrayErrorCode::kNumeric);
    return correction.has_value();
  } else if constexpr (requires { method.HasVisscherCorrection(); }) {
    return method.HasVisscherCorrection();
  } else {
    return false;
  }
}

class SCFPointGroupStateView;
enum class SCFPointGroupWord : std::uint8_t {
  kDimension = 25,
  kChannels,
  kRank,
  kOrbitalIdentity
};
struct SCFPointGroupStorage {
  static constexpr std::uint64_t kMagic = 0x4151435047530001ULL;
  static constexpr std::uint64_t kDoubleMagic = 0x4151435047530002ULL;
  static constexpr std::size_t kHeaderWords = 32;
  static constexpr std::uint64_t kInvalidIrrep = 65535;
  static bool ValidMagic(std::uint64_t word) {
    return word == kMagic || word == kDoubleMagic;
  }
  static constexpr std::size_t Words(std::size_t n, std::size_t channels) {
    return ArraySizeAdd(kHeaderWords, ArrayMultiply(n, channels));
  }
};
template <class Model>
auto SCFPointGroupDefinition(const Model& model) {
  if constexpr (requires { model.SymmetryDefinition(); }) {
    return model.SymmetryDefinition();
  } else {
    return std::array<std::uint64_t, 0>{};
  }
}

struct SCFPointGroupReport {
  bool active = false;
  PointGroup group = PointGroup::kC1;
  std::uint64_t convention = 0;
  double metric_error = 0, core_error = 0;
  std::size_t workspace_bytes = 0;
};

struct SCFReport {
  std::size_t iterations = 0, exact_fock_calls = 0, rank = 0;
  std::size_t orbital_diagonalizations = 0;
  std::size_t kdiis_steps = 0, kdiis_extrapolations = 0,
              kdiis_limited_steps = 0, kdiis_denominator_corrections = 0,
              kdiis_fallbacks = 0;
  double kdiis_gradient_norm = 0;
  double energy = 0, energy_change = 0, gradient_norm = 0, density_change = 0;
  // Optional energy-only model; Fock/gradients still differentiate the base.
  double energy_correction = 0, variational_energy = 0;
  double VariationalEnergy() const {
    return energy_corrected ? variational_energy : energy;
  }
  double electrons = 0, orthogonality_error = 0;
  std::size_t energy_diis_steps = 0, diis_switches = 0,
              simplex_partial_steps = 0, simplex_fallback_steps = 0;
  std::size_t diis_switch_cycle = 0;
  double simplex_kkt_gap = 0, soscf_gradient_norm = 0;
  std::size_t soscf_activation_cycle = 0;
  std::size_t soscf_starts = 0, soscf_steps = 0, soscf_trials = 0,
              soscf_rejected = 0, soscf_fallbacks = 0, soscf_restarts = 0,
              soscf_gap_corrections = 0;
  std::size_t newton_steps = 0, newton_trials = 0, newton_rejected = 0,
              newton_fallbacks = 0, newton_hessian_calls = 0,
              newton_denominator_corrections = 0, newton_roundoff_steps = 0;
  double newton_gradient_norm = 0, newton_predicted_reduction = 0,
         newton_actual_reduction = 0;
  std::size_t ooo_calls = 0, ooo_fock_calls = 0, ooo_steps = 0,
              ooo_fallbacks = 0;
  std::size_t otr_calls = 0, otr_updates = 0, otr_objective_calls = 0;
  std::size_t ciah_micro_steps = 0, ciah_keyframes = 0;
  double ciah_gradient_correction = 0;
  std::size_t smh_calls = 0, smh_iterations = 0, smh_model_builds = 0,
              smh_sweeps = 0, smh_rotations = 0, smh_fallbacks = 0;
  std::size_t trah_iterations = 0, trah_restarts = 0;
  double trah_radius = 0, trah_ratio = 0;
  std::size_t dirac_preliminary_stages = 0, dirac_preliminary_fock_calls = 0,
              dirac_preliminary_iterations = 0;
  std::size_t newton_activations = 0, newton_activation_cycle = 0;
  double newton_log_gradient_slope = std::numeric_limits<double>::quiet_NaN();
  // Preparation is reported separately from the molecular SCF loop.
  InitialGuessReport initial_guess;
  AtomicPreparationReport hamiltonian_preparation;
  SCFPointGroupReport point_group;
  int otr_backend_info = 0;
  bool converged = false;
  bool energy_corrected = false;
  DIISKind diis_kind = DIISKind::kCDIIS;
  bool ooo_backend_converged = false;
  bool dirac_preliminary_converged = true;
  SCFNewtonActivation newton_activation = SCFNewtonActivation::kNone;
};
// Channel counts and initial filling; an orbital policy may select
// noncontiguous occupied columns in the retained metric subspace.
struct SCFOccupation {
  std::size_t count = 0, first = 0;
  double weight = 1;
};
template <class T>
struct SCFProblemView {
  AOFrame frame;
  NDArray<const T, 2> overlap, hcore;
  double nuclear_energy = 0;
};

// Expert, contiguous channel-major storage. C columns beyond the retained
// metric rank are zero, with energy +infinity and occupation zero.
template <class T>
struct SCFStateView {
  AOFrame frame;
  std::size_t channels;
  std::span<T> density, fock, coefficients;
  std::span<double> energies, occupations;
  NDArray<T, 2> Matrix(std::span<T> storage, std::size_t channel) const {
    const auto n = frame.dimension, count = ArrayMultiply(n, n);
    return {storage.subspan(ArrayMultiply(channel, count), count), {n, n}};
  }
  NDArray<T, 2> Density(std::size_t channel) const {
    return Matrix(density, channel);
  }
  NDArray<T, 2> Fock(std::size_t channel) const {
    return Matrix(fock, channel);
  }
  NDArray<T, 2> Coefficients(std::size_t channel) const {
    return Matrix(coefficients, channel);
  }
};

// Density guesses and trial steps need not match the current MOs.
// Reuse caller scratch to certify D = w C C^H before applying that identity.
template <class T>
JKOccupied<T> SCFOccupiedColumns(SCFStateView<T> state, std::size_t channel,
                                 NDArray<const T, 2> density,
                                 NDArray<T, 2> weighted, NDArray<T, 2> product,
                                 std::size_t limit) {
  const auto n = state.frame.dimension;
  if (!limit || channel >= state.channels) {
    return {};
  }
  const auto count = ArrayMultiply(state.channels, n);
  if (state.occupations.size() != count ||
      state.coefficients.size() != ArrayMultiply(count, n) ||
      !density.IsContiguous() || density.IsConjugated() ||
      !product.IsContiguous() ||
      !std::ranges::equal(density.shape(), std::array{n, n}) ||
      !std::ranges::equal(product.shape(), density.shape())) {
    return {};
  }
  const auto occ = state.occupations.subspan(channel * n, n);
  const auto first =
      std::ranges::find_if(occ, [](double x) { return x != 0.; });
  if (first == occ.end() || (*first != 1. && *first != 2.)) {
    return {};
  }
  const auto past =
      std::find_if(first, occ.end(), [&](double x) { return x != *first; });
  const auto start = as<std::size_t>(first - occ.begin()),
             cols = as<std::size_t>(past - first);
  if (cols > limit ||
      !std::all_of(past, occ.end(), [](double x) { return x == 0.; })) {
    return {};
  }
  const auto c = state.Coefficients(channel)
                     .SliceAxis(1, NDArraySlice::Range(start, start + cols))
                     .AsConst();
  const auto w = weighted.SliceAxis(1, NDArraySlice::Range(0, cols));
  CopyInto(c, w, T(*first));
  MatmulInto(w, c.Adjoint(), product);
  if (!std::equal(product.data(), product.data() + density.Size(),
                  density.data())) {
    return {};
  }
  return {c, *first};
}

// Shared fixed model correction for physical Fock builders. Keeping this at
// namespace scope avoids Clang21's dependent local-class/lambda capture bug.
template <LapackScalar T, class Physical, class Model>
struct SCFModelFock {
  Physical& physical;
  const Model& model;
  void operator()(SCFStateView<T> current, std::span<T> effective) const {
    physical(current, effective);
  }
  std::optional<double> EnergyCorrection(SCFStateView<T>) const {
    if constexpr (requires { model.EnergyOffset(); }) {
      return model.EnergyOffset();
    } else {
      return std::nullopt;
    }
  }
};

// Shared physical traces; views are bound once per channel, outside hot sums.
template <class T>
void SCFAccumulateTraces(const SCFProblemView<T>& problem,
                         SCFStateView<T> state, std::size_t channel,
                         double& energy, double& electrons) {
  const auto d = state.Density(channel), f = state.Fock(channel);
  for (std::size_t p = 0; p < state.frame.dimension; ++p) {
    for (std::size_t q = 0; q < state.frame.dimension; ++q) {
      energy += .5 * std::real(d.At({q, p}) *
                               (problem.hcore.At({p, q}) + f.At({p, q})));
      electrons += std::real(d.At({q, p}) * problem.overlap.At({p, q}));
    }
  }
}
template <class T>
double SCFEnergy(const SCFProblemView<T>& problem, SCFStateView<T> state) {
  double energy = problem.nuclear_energy, electrons = 0;
  for (std::size_t h = 0; h < state.channels; ++h) {
    SCFAccumulateTraces(problem, state, h, energy, electrons);
  }
  return energy;
}

// Shared macrocycle control. Numerical callbacks retain their own local
// spaces, workspaces and history; a candidate is verified by a fresh cycle.
template <class Evaluate, class Advance, class ValidState>
SCFReport RunSCFCycles(const SCFOptions& options, SCFReport report,
                       Evaluate&& evaluate, Advance&& advance,
                       ValidState&& valid_state,
                       bool spinor_orbital_gradient = false) {
  options.Validate();
  const bool pyscf_spinor = options.convergence == SCFConvergence::kPySCFSpinor;
  ArrayRequire(!pyscf_spinor || spinor_orbital_gradient,
               ArrayErrorCode::kLayout);
  const double gradient_tolerance = pyscf_spinor
                                        ? std::sqrt(options.energy_tolerance)
                                        : options.gradient_tolerance;
  report.converged = false;
  double last_energy = std::numeric_limits<double>::infinity();
  double last_variational_energy = last_energy;
  bool final_check = false;
  for (std::size_t cycle = 0;; ++cycle) {
    report.iterations = cycle + (pyscf_spinor && !final_check ? 1 : 0);
    evaluate(cycle, report);
    report.energy_change = report.energy - last_energy;
    const auto variational_change =
        report.VariationalEnergy() - last_variational_energy;
    ArrayRequire(
        std::isfinite(report.energy) && std::isfinite(report.gradient_norm),
        ArrayErrorCode::kNumeric);
    if (options.progress) {
      options.progress(report, final_check);
    }
    const auto energy_change = std::abs(report.energy_change);
    if (pyscf_spinor && final_check) {
      report.converged = energy_change < 10 * options.energy_tolerance ||
                         report.gradient_norm < 3 * gradient_tolerance;
      break;
    }
    const bool candidate =
        pyscf_spinor
            ? energy_change < options.energy_tolerance &&
                  report.gradient_norm < gradient_tolerance
            : energy_change <= options.energy_tolerance &&
                  report.gradient_norm <= gradient_tolerance &&
                  report.density_change <= options.density_tolerance &&
                  report.orthogonality_error <= 1e-9 && valid_state(report);
    if (candidate && final_check) {
      report.converged = true;
      break;
    }
    if (cycle + 1 == options.max_cycles && !(pyscf_spinor && candidate)) {
      break;
    }
    final_check = candidate;
    last_energy = report.energy;
    last_variational_energy = report.VariationalEnergy();
    advance(cycle, candidate, variational_change, report);
  }
  return report;
}

template <class T>
struct SCFInitialization {
  NDArray<const T, 2> orbital_operator;
  bool keep_density = false;
  std::size_t exact_fock_calls = 0;
};

// Default orbital update for independently optimized density channels.
struct SCFIndependentOrbitals {
  static std::size_t OrbitalGroup(std::size_t channel) {
    return channel;
  }
  static bool SOSCFActive(std::size_t rank, std::size_t column) {
    return column < rank;
  }
  static void ValidateOptions(const SCFOptions& options) {
    options.Validate();
  }
  template <class T>
  static void ValidateInitial(const SCFProblemView<T>&,
                              std::span<const SCFOccupation>, SCFStateView<T>,
                              bool, NDArray<T, 2>, NDArray<T, 2>) {}
  template <class T>
  static NDArray<const T, 2> PrepareMetric(const SCFProblemView<T>& problem,
                                           NDArray<T, 2>) {
    return problem.overlap;
  }
  template <class T>
  static void FinishMetric(const SCFProblemView<T>&, NDArray<T, 2>) {}
  template <class T, class FockBuilder>
  static SCFInitialization<T> Initialize(const SCFProblemView<T>& problem,
                                         SCFStateView<T>, bool initial_density,
                                         FockBuilder&&, std::span<T>) {
    return {problem.hcore, initial_density, 0};
  }
  template <class T>
  static void MergeErrors(SCFStateView<T>, std::span<T>) {}
  template <class T>
  static double ShiftWeight(SCFStateView<T> state,
                            std::span<const SCFOccupation> filling, std::size_t,
                            std::size_t channel, std::size_t column) {
    return 1 - state.occupations[channel * state.frame.dimension + column] /
                   filling[channel].weight;
  }
  template <class T, class Diagonalize>
  static void UpdateOrbitals(SCFStateView<T> state,
                             std::span<const SCFOccupation>, std::size_t, bool,
                             NDArray<T, 2>, Diagonalize&& diagonalize) {
    for (std::size_t channel = 0; channel < state.channels; ++channel) {
      diagonalize(channel);
    }
  }
};

template <LapackScalar T, bool paired_density = false,
          bool physical_anchor = false>
class SCFWorkspace {
  static_assert(!physical_anchor || paired_density);

 public:
  using Space = NDArraySpace<T, double>;
  // The fixed layout uses LAPACK's documented minima. Backend queries can
  // enlarge either workspace only after the process limit is known.
  struct Plan {
    Space space, errors, states;
    MixingWorkspacePlan<Space, Space> mixing;
    EighDriver driver;
    LapackWorkspaceSize lapack;
    TensorMemoryPlan<T, physical_anchor ? 8 : 7> numeric;
    TensorMemoryPlan<double, 2> real;

    constexpr Plan(std::size_t n, std::size_t channels, std::size_t history,
                   bool damping = false, std::size_t history_elements = 0,
                   EighDriver method = EighDriver::kQr, bool optimal = false)
        : space(ArrayProduct(std::array{channels, n, n})),
          errors(history_elements ? history_elements
                                  : space.StorageElements(1)),
          states(
              ArrayMultiply(errors.StorageElements(1), paired_density ? 2 : 1)),
          mixing(MixingWorkspacePlan<Space, Space>::Prepare(
              states, errors, history, kMaxAllocation, kMaxAllocation, true,
              true, optimal)),
          driver(method),
          lapack(EighWorkspace<T>(n, optimal, method)) {
      ArrayRequire(n && channels, ArrayErrorCode::kShape);
      ArrayRequire(history_elements <= space.StorageElements(1) &&
                       (!paired_density || !history_elements),
                   ArrayErrorCode::kLayout);
      numeric.Add(std::array{n, n});
      numeric.Add(std::array{n, n});
      // The temporary metric product is dead when Eigh packs the projection.
      numeric.Add(std::array{lapack.scalar});
      const auto blocks =
          paired_density ? ArrayMultiply(2, channels) : channels;
      numeric.Add(std::array{blocks, n, n});
      numeric.Add(std::array{channels, n, n});
      numeric.Add(std::array{channels, n, n});
      if (damping || physical_anchor) {
        numeric.Add(std::array{damping ? blocks : 0UZ, n, n});
      }
      if constexpr (physical_anchor) {
        numeric.Add(std::array{4UZ, n, n});
      }
      real.Add(std::array{n});
      real.Add(std::array{lapack.real});
    }
    constexpr std::size_t Bytes() const {
      auto bytes = ArraySizeAdd(sizeof(SCFWorkspace), mixing.Bytes());
      bytes = ArraySizeAdd(bytes, ArraySizeAdd(numeric.Bytes(), real.Bytes()));
      return ArraySizeAdd(bytes, ArrayMultiply(lapack.integer, sizeof(int)));
    }
  };
  SCFWorkspace(std::size_t n, std::size_t channels, Allocator allocator,
               SCFOptions options = {}, std::size_t byte_limit = kMaxAllocation,
               ExecutionPolicy execution = {}, std::size_t history_elements = 0)
      : n_(n),
        channels_(channels),
        options_(options),
        execution_(execution),
        plan_(SelectPlan(n, channels, options, history_elements, byte_limit)) {
    ArrayRequire(execution.max_threads > 0 &&
                     execution.mode <= ExecutionMode::kInnerBlas,
                 ArrayErrorCode::kThread);
    ArrayRequire(BlasCapabilitiesCompatible(execution.blas) &&
                     execution.blas.SupportsThreads(1),
                 ArrayErrorCode::kBackend);
    if (plan_.errors.Dimension() >= 65536 &&
        execution.mode == ExecutionMode::kOuterParallel &&
        execution.max_threads > 1 &&
        options_.mixing.execution.max_threads == 1 &&
        execution.blas.local_thread_override &&
        execution.blas.SupportsThreads(execution.max_threads)) {
      options_.mixing.execution = {execution.max_threads, execution.blas};
    }
    const auto take = [](auto result) {
      if (!result) {
        throw std::bad_alloc{};
      }
      return std::move(result).Value();
    };
    numeric_ = take(plan_.numeric.Allocate(allocator));
    real_ = take(plan_.real.Allocate(allocator));
    integer_ = take(Buffer<int>::Create(allocator, plan_.lapack.integer));
    mixing_storage_ = take(plan_.mixing.Allocate(allocator));
    mixing_.emplace(plan_.mixing, plan_.states, plan_.errors,
                    mixing_storage_.Span());
  }
  SCFWorkspace(const SCFWorkspace&) = delete;
  SCFWorkspace& operator=(const SCFWorkspace&) = delete;
  ~SCFWorkspace() = default;
  std::size_t Bytes() const {
    return plan_.Bytes();
  }

  std::size_t Rank() const {
    return rank_;
  }
  // Reuse the metric/eigensolver prepared by Run. Its immutable metric and
  // backing remain valid while these local kernels are in use.
  template <class Trace>
  void AccumulateLocalResidualsInto(const SCFProblemView<T>& problem,
                                    SCFStateView<T> state,
                                    std::span<T> effective, std::span<T> errors,
                                    SCFReport& report, Trace&& trace) {
    RequirePrepared(problem, state);
    ArrayRequire(effective.size() == state.fock.size() &&
                     errors.size() == state.fock.size(),
                 ArrayErrorCode::kShape);
    const NDArray<T, 1> error_storage(errors, {errors.size()});
    ArrayCheckOutput(
        error_storage, problem.overlap, problem.hcore,
        NDArray<const T, 1>(effective, {effective.size()}),
        NDArray<const T, 1>(state.density, {state.density.size()}),
        NDArray<const T, 1>(state.fock, {state.fock.size()}),
        NDArray<const T, 1>(state.coefficients, {state.coefficients.size()}));
    ArrayCheckScratch(numeric_.Span(), error_storage);
    ArrayCheckScratch(real_.Span(), error_storage);
    ArrayCheckScratch(integer_.Span(), error_storage);
    ArrayCheckScratch(mixing_storage_.Span(), error_storage);
    ArrayCheckScratch(state.energies, error_storage);
    ArrayCheckScratch(state.occupations, error_storage);
    AccumulateLocalResiduals(problem, state, effective, errors, report,
                             std::forward<Trace>(trace));
  }
  template <class Orbitals>
  std::size_t AdvanceLocalInto(const SCFProblemView<T>& problem,
                               std::span<const SCFOccupation> filling,
                               SCFStateView<T> state, std::span<T> effective,
                               bool candidate, const Orbitals& orbitals) {
    RequirePrepared(problem, state);
    ArrayRequire(
        filling.size() == channels_ && effective.size() == state.fock.size(),
        ArrayErrorCode::kShape);
    const NDArray<T, 1> operator_storage(effective, {effective.size()});
    ArrayCheckScratch(numeric_.Span(), operator_storage);
    ArrayCheckScratch(real_.Span(), operator_storage);
    ArrayCheckScratch(integer_.Span(), operator_storage);
    ArrayCheckScratch(mixing_storage_.Span(), operator_storage);
    ArrayCheckOutput(operator_storage, problem.overlap, problem.hcore);
    for (auto buffer : {state.density, state.fock, state.coefficients}) {
      ArrayCheckScratch(buffer, operator_storage);
      ArrayCheckScratch(filling, NDArray<T, 1>(buffer, {buffer.size()}));
    }
    for (auto buffer : {state.energies, state.occupations}) {
      ArrayCheckScratch(buffer, operator_storage);
      ArrayCheckScratch(filling, NDArray<double, 1>(buffer, {buffer.size()}));
    }
    for (const auto& occupation : filling) {
      ArrayRequire(std::isfinite(occupation.weight) && occupation.weight > 0 &&
                       occupation.weight <= 2 && occupation.first <= rank_ &&
                       occupation.count <= rank_ - occupation.first,
                   ArrayErrorCode::kShape);
    }
    return AdvanceLocal(problem, filling, state, effective, candidate,
                        orbitals);
  }

  template <class FockBuilder, class Orbitals>
  SCFReport Run(const SCFProblemView<T>& problem,
                std::span<const SCFOccupation> filling, SCFStateView<T> state,
                FockBuilder&& build_fock, bool initial_density,
                const Orbitals& orbitals, std::nullptr_t) {
    return Run(problem, filling, state, std::forward<FockBuilder>(build_fock),
               initial_density, orbitals,
               static_cast<SCFSOSCFWorkspace<T, SCFOrbitalChartFor<Orbitals>>*>(
                   nullptr));
  }
  // build_fock(state, effective): writes the physical state.fock and a separate
  // iteration Fock. Optional EnergyCorrection(state) -> optional<double>
  // changes reporting, energy mixing and stopping; orbital trials use the base
  // energy. Optional prepare(rank, iterate) runs once after orbital
  // initialization; it must synchronously call iterate(steps) once, keeping
  // steps alive. No AutoQC allocations in the numerical loop. Backend failure
  // invalidates state.
  // paired_density adds [F,D] state history. micro(cycle,state,Danchor,Fanchor,
  // report) runs after orbital updates with unshifted same-weight anchors;
  // it must preserve the candidate on failure and must not declare convergence.
  // physical_anchor mixes physical spin Focks and rebuilds the method orbital
  // operator using current determinant projectors, as required for ROHF.
  template <class FockBuilder, class Orbitals = SCFIndependentOrbitals,
            class Steps = SCFSOSCFWorkspace<T, SCFOrbitalChartFor<Orbitals>>,
            class Response = std::nullptr_t, class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class Micro = std::nullptr_t>
  SCFReport Run(const SCFProblemView<T>& problem,
                std::span<const SCFOccupation> filling, SCFStateView<T> state,
                FockBuilder&& build_fock, bool initial_density = false,
                const Orbitals& orbitals = {}, Steps* orbital_steps = nullptr,
                Response&& response = nullptr, Prepare&& prepare = nullptr,
                bool guess_density = false,
                WeightOptimizer&& weight_optimizer = nullptr,
                Micro&& micro = nullptr) {
    static_assert(paired_density ==
                  !std::is_same_v<std::remove_cvref_t<Micro>, std::nullptr_t>);
    Validate(problem, filling, state);
    const bool pyscf_spinor =
        options_.convergence == SCFConvergence::kPySCFSpinor;
    if (pyscf_spinor) {
      ArrayRequire(
          std::same_as<T, std::complex<double>> && !paired_density &&
              problem.frame.representation == AoRepresentation::kSpinor &&
              problem.frame.layout == AOFrameLayout::kNative &&
              filling.size() == 1 && filling.front().first == 0 &&
              filling.front().weight == 1 && options_.damping == 0 &&
              !orbital_steps && std::same_as<Prepare, std::nullptr_t>,
          ArrayErrorCode::kLayout);
    }
    if constexpr (requires {
                    {
                      build_fock.ValidateProblem(problem, filling)
                    } -> std::same_as<void>;
                  }) {
      build_fock.ValidateProblem(problem, filling);
    }
    if constexpr (paired_density) {
      ArrayRequire(!options_.soscf && orbital_steps == nullptr,
                   ArrayErrorCode::kLayout);
    }
    const BlasThreadScope blas(1);
    orbitals.ValidateOptions(options_);
    if constexpr (requires { orbitals.ValidateOptimizer(orbital_steps); }) {
      orbitals.ValidateOptimizer(orbital_steps);
    } else if constexpr (requires {
                           orbitals.ValidateOptimizer(orbital_steps != nullptr);
                         }) {
      orbitals.ValidateOptimizer(orbital_steps != nullptr);
    }

    if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
      ArrayRequire(!options_.soscf && options_.damping == 0,
                   ArrayErrorCode::kLayout);
    } else {
      if constexpr (std::is_same_v<Steps, SCFSOSCFWorkspace<
                                              T, SCFOrbitalChartFor<Steps>>>) {
        ArrayRequire(options_.soscf.has_value() == (orbital_steps != nullptr),
                     ArrayErrorCode::kWorkspace);
        if (orbital_steps) {
          orbital_steps->Validate(problem, state, orbitals, *options_.soscf);
        }
      } else {
        ArrayRequire(orbital_steps != nullptr && !options_.soscf,
                     ArrayErrorCode::kWorkspace);
        orbital_steps->Validate(problem, state, orbitals, options_);
      }
      if (orbital_steps) {
        orbital_steps->Reset();
      }
    }
    ArrayRequire(!guess_density || initial_density, ArrayErrorCode::kLayout);
    orbitals.ValidateInitial(problem, filling, state,
                             initial_density && !guess_density, Matrix(1),
                             Matrix(2));
    if (initial_density) {
      double electrons = 0, expected = 0;
      for (std::size_t channel = 0; channel < channels_; ++channel) {
        SCFCheckHermitian(state.Density(channel).AsConst());
        expected +=
            filling[channel].weight * as<double>(filling[channel].count);
        for (std::size_t p = 0; p < n_; ++p) {
          for (std::size_t q = 0; q < n_; ++q) {
            electrons += std::real(state.Density(channel).At({q, p}) *
                                   problem.overlap.At({p, q}));
          }
        }
      }
      ArrayRequire(std::isfinite(electrons) &&
                       (guess_density || std::abs(electrons - expected) <=
                                             1e-8 * std::max(1., expected)),
                   ArrayErrorCode::kNumeric);
    }
    prepared_frame_.reset();
    split_metric_ = false;
    if constexpr (requires {
                    orbitals.Orthogonalize(problem, Matrix(0),
                                           options_.overlap_cutoff);
                  }) {
      rank_ =
          orbitals.Orthogonalize(problem, Matrix(0), options_.overlap_cutoff);
      ArrayRequire(rank_ > 0 && rank_ <= n_, ArrayErrorCode::kShape);
    } else {
      auto eigenvalues = plan_.real.Bind(real_.Span(), 0);
      const auto metric = orbitals.PrepareMetric(problem, Matrix(1));
      auto first = 0UZ;
      split_metric_ = problem.frame.layout == AOFrameLayout::kRkb &&
                      n_ >= 192 && n_ % 2 == 0 &&
                      SplitMetric(metric, eigenvalues);
      if (!split_metric_) {
        ArrayRequire(EighInto(metric, NDArray<double, 1>(eigenvalues, {n_}),
                              Matrix(0), Lapack()) == 0,
                     ArrayErrorCode::kBackend);
        const auto cutoff = options_.overlap_cutoff * eigenvalues.back();
        ArrayRequire(eigenvalues.back() > 0 && eigenvalues.front() >= -cutoff,
                     ArrayErrorCode::kNumeric);
        first = as<std::size_t>(
            std::upper_bound(eigenvalues.begin(), eigenvalues.end(), cutoff) -
            eigenvalues.begin());
      }
      rank_ = n_ - first;
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < rank_; ++j) {
          Matrix(0).At({i, j}) =
              Matrix(0).At({i, first + j}) / std::sqrt(eigenvalues[first + j]);
        }
      }
      ArrayRequire(rank_ > 0, ArrayErrorCode::kNumeric);
      orbitals.FinishMetric(problem, Matrix(0, n_, rank_));
      split_metric_ = split_metric_ && SeparateComponents(Matrix(0).AsConst());
    }
    if constexpr (requires { orbitals.ValidateRank(problem.frame, rank_); }) {
      orbitals.ValidateRank(problem.frame, rank_);
    }
    if constexpr (paired_density) {
      ArrayRequire(rank_ == n_, ArrayErrorCode::kLayout);
    }
    for (const auto& occupation : filling) {
      ArrayRequire(occupation.first <= rank_ &&
                       occupation.count <= rank_ - occupation.first,
                   ArrayErrorCode::kShape);
    }
    const auto initialization = [&] {
      if (guess_density) {
        build_fock(state, Part(3).first(plan_.space.StorageElements(1)));
        for (std::size_t h = 0; h < channels_; ++h) {
          SCFCheckHermitian(state.Matrix(Part(3), h).AsConst());
        }
        return SCFInitialization<T>{state.Matrix(Part(3), 0).AsConst(), false,
                                    1};
      }
      return orbitals.Initialize(problem, state, initial_density, build_fock,
                                 Part(3).first(plan_.space.StorageElements(1)));
    }();
    std::size_t initial_diagonalizations = 0;
    orbitals.UpdateOrbitals(
        state, filling, rank_, true, Matrix(1), [&](std::size_t channel) {
          ++initial_diagonalizations;
          DiagonalizeOrbitals(guess_density
                                  ? state.Matrix(Part(3), channel).AsConst()
                                  : initialization.orbital_operator,
                              state, channel, filling[channel], orbitals);
        });
    for (std::size_t channel = 0; channel < channels_; ++channel) {
      if (!initialization.keep_density) {
        Density(state, channel, orbitals);
      }
    }
    prepared_frame_ = problem.frame;
    const auto iterate = [&](auto* orbital_steps) {
      if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
        ArrayRequire(orbital_steps != nullptr, ArrayErrorCode::kWorkspace);
        if constexpr (requires { orbitals.ValidateOptimizer(orbital_steps); }) {
          orbitals.ValidateOptimizer(orbital_steps);
        }
        orbital_steps->Validate(problem, state, orbitals, options_);
        orbital_steps->Reset();
      }
      if constexpr (!requires { orbitals.DensityChange(); }) {
        std::ranges::copy(state.density, Part(5).begin());
      }
      MixingHistory history;
      bool energy_diis = options_.diis != DIISKind::kCDIIS;
      SCFReport initial_report;
      initial_report.orbital_diagonalizations = initial_diagonalizations;
      initial_report.diis_kind = options_.diis;
      initial_report.rank = rank_;
      initial_report.exact_fock_calls = initialization.exact_fock_calls;
      double expected_electrons = 0;
      for (const auto& occupation : filling) {
        expected_electrons += occupation.weight * as<double>(occupation.count);
      }
      bool have_previous_fock = false, have_current_fock = false;
      bool verify_stationary = false, stationary_canonicalized = false;
      const auto mixed_state = Part(3);
      const auto effective = mixed_state.first(plan_.space.StorageElements(1));
      // The full C^H S C defect cannot affect a nonstationary SCF step.
      // Always compute it for observers, optimizer hooks and returned reports.
      const bool lazy_metric =
          n_ >= 192 && channels_ == 1 && !pyscf_spinor && !options_.progress &&
          !orbital_steps &&
          !requires(SCFReport& r) {
            orbitals.RecheckStationaryReference(r, options_);
          } &&
          !requires(SCFReport& r, std::size_t channel, NDArray<T, 2> error) {
            orbitals.ResidualInto(state, channel, error, r, Part(1));
          };
      return RunSCFCycles(
          options_, initial_report,
          [&](std::size_t cycle, SCFReport& report) {
            const bool defer = lazy_metric && cycle + 1 < options_.max_cycles;
            if (!have_current_fock) {
              build_fock(state, effective);
              ++report.exact_fock_calls;
            }
            have_current_fock = false;
            constexpr bool bound_traces =
                requires(double& energy, double& electrons) {
                  {
                    build_fock.ClassicalEnergy()
                  } -> std::convertible_to<double>;
                  {
                    build_fock.AccumulateTraces(state, std::size_t{}, energy,
                                                electrons)
                  } -> std::same_as<void>;
                };
            if constexpr (bound_traces) {
              report.energy = build_fock.ClassicalEnergy();
            } else {
              report.energy = problem.nuclear_energy;
            }
            report.gradient_norm = report.density_change = report.electrons = 0;
            report.orthogonality_error = 0;
            AccumulateLocalResiduals(
                problem, state, effective, Part(4), report,
                [&](std::size_t channel, double& energy, double& particles) {
                  if constexpr (requires {
                                  orbitals.AccumulateTraces(problem, state,
                                                            channel, energy,
                                                            particles);
                                }) {
                    orbitals.AccumulateTraces(problem, state, channel, energy,
                                              particles);
                  } else if constexpr (bound_traces) {
                    build_fock.AccumulateTraces(state, channel, energy,
                                                particles);
                  } else {
                    SCFAccumulateTraces(problem, state, channel, energy,
                                        particles);
                  }
                },
                orbitals, defer);
            report.variational_energy = report.energy;
            if constexpr (requires { build_fock.EnergyCorrection(state); }) {
              const auto correction = build_fock.EnergyCorrection(state);
              report.energy_corrected = correction.has_value();
              report.energy_correction = correction.value_or(0.);
              ArrayRequire(std::isfinite(report.energy_correction),
                           ArrayErrorCode::kNumeric);
              report.energy += report.energy_correction;
            }
            orbitals.MergeErrors(state, Part(4));
            if (pyscf_spinor) {
              report.gradient_norm =
                  SpinorOrbitalGradient(state, filling.front().count);
            } else {
              if constexpr (requires {
                              orbitals.GradientNorm(
                                  state.Matrix(Part(4), 0).AsConst());
                            }) {
                report.gradient_norm =
                    orbitals.GradientNorm(state.Matrix(Part(4), 0).AsConst());
              } else {
                report.gradient_norm =
                    Norm(NDArray<const T, 1>(Part(4), {Part(4).size()}));
              }
            }
            if (defer && report.gradient_norm <= options_.gradient_tolerance) {
              CheckOrthogonality(problem.overlap, state, 0, report);
            }
            if constexpr (requires { orbitals.DensityChange(); }) {
              report.density_change = orbitals.DensityChange();
            } else {
              // The next advance records the new density before damping.
              auto delta = Part(5).first(state.density.size());
              for (std::size_t i = 0; i < delta.size(); ++i) {
                delta[i] -= state.density[i];
              }
              report.density_change =
                  Norm(NDArray<const T, 1>(delta, {delta.size()}));
            }
          },
          [&](std::size_t cycle, bool candidate, double variational_change,
              SCFReport& report) {
            if constexpr (!requires { orbitals.DensityChange(); }) {
              std::ranges::copy(state.density, Part(5).begin());
            }
            if constexpr (requires {
                            orbitals.RecheckStationaryReference(report,
                                                                options_);
                          }) {
              if (cycle > 0 &&
                  orbitals.RecheckStationaryReference(report, options_) &&
                  std::abs(report.electrons - expected_electrons) <=
                      1e-9 * std::max(1., expected_electrons)) {
                if (!stationary_canonicalized) {
                  report.orbital_diagonalizations += AdvanceLocal(
                      problem, filling, state, effective, true, orbitals);
                  stationary_canonicalized = true;
                }
                // Verify the canonicalized projector without another
                // eigensolve amplifying roundoff.
                return;
              }
              stationary_canonicalized = false;
            }
            if (!candidate && energy_diis &&
                options_.diis_switch_gradient > 0 &&
                report.gradient_norm <= options_.diis_switch_gradient) {
              energy_diis = false;
              history = {};
              ++report.diis_switches;
              report.diis_kind = DIISKind::kCDIIS;
              report.diis_switch_cycle = report.iterations;
            }
            bool physical_final_step = false, stationary_point = false;
            if (orbital_steps && (cycle != 0 || !initialization.keep_density)) {
              stationary_point =
                  std::abs(report.energy_change) <= options_.energy_tolerance &&
                  report.gradient_norm <= options_.gradient_tolerance &&
                  report.orthogonality_error <= 1e-9 &&
                  std::abs(report.electrons - expected_electrons) <=
                      1e-9 * std::max(1., expected_electrons);
              // After physical canonicalization, verify the same C/D with fresh
              // Focks instead of repeatedly amplifying density roundoff.
              if (stationary_point && stationary_canonicalized &&
                  ((!candidate &&
                    report.density_change > options_.density_tolerance) ||
                   (candidate && verify_stationary))) {
                verify_stationary = true;
                have_current_fock = false;
                return;
              }
              verify_stationary = false;
              if (candidate ||
                  report.gradient_norm <= options_.gradient_tolerance) {
                bool preserve_history = false;
                if constexpr (requires {
                                orbital_steps->PreserveMixingHistoryOnReset();
                              }) {
                  preserve_history =
                      orbital_steps->PreserveMixingHistoryOnReset();
                }
                orbital_steps->Reset();
                physical_final_step = candidate || !preserve_history;
                if (!preserve_history) {
                  history = {};
                }
              } else {
                const auto attempts = [&] {
                  return report.soscf_trials + report.soscf_fallbacks +
                         report.newton_trials + report.newton_fallbacks +
                         report.kdiis_fallbacks + report.ooo_fock_calls +
                         report.ooo_fallbacks;
                };
                const auto attempted = attempts();
                auto optimization_report = report;
                optimization_report.energy = report.VariationalEnergy();
                optimization_report.energy_change = variational_change;
                optimization_report.energy_correction = 0;
                optimization_report.energy_corrected = false;
                const auto variational_energy = [&] {
                  if constexpr (requires {
                                  {
                                    build_fock.VariationalEnergy(state)
                                  } -> std::convertible_to<double>;
                                }) {
                    return build_fock.VariationalEnergy(state);
                  } else {
                    return SCFEnergy(problem, state);
                  }
                };
                const auto step = [&] {
                  using ActiveSteps =
                      std::remove_pointer_t<decltype(orbital_steps)>;
                  if constexpr (std::is_same_v<
                                    ActiveSteps,
                                    SCFSOSCFWorkspace<
                                        T, SCFOrbitalChartFor<ActiveSteps>>>) {
                    return orbital_steps->TryStep(
                        state, effective, rank_, orbitals, build_fock,
                        [&](std::size_t h) { Density(state, h); },
                        variational_energy, optimization_report,
                        options_.gradient_tolerance);
                  } else {
                    return orbital_steps->TryStep(
                        state, effective, rank_, orbitals, build_fock,
                        [&](std::size_t h) { Density(state, h); },
                        variational_energy, optimization_report,
                        options_.gradient_tolerance, response);
                  }
                };
                const bool accepted = step();
                optimization_report.energy = report.energy;
                optimization_report.energy_change = report.energy_change;
                optimization_report.energy_correction =
                    report.energy_correction;
                optimization_report.energy_corrected = report.energy_corrected;
                report = optimization_report;
                if (accepted) {
                  stationary_canonicalized = false;
                  history = {};
                  have_previous_fock = false;
                  have_current_fock = true;
                  return;
                }
                if (attempted != attempts()) {
                  history = {};
                  have_previous_fock = false;
                }
              }
            }
            if constexpr (paired_density) {
              if constexpr (physical_anchor) {
                std::ranges::copy(state.fock, effective.begin());
              }
              std::ranges::copy(state.density,
                                mixed_state.subspan(effective.size()).begin());
            }
            if (!candidate) {
              const auto size = effective.size();
              if (energy_diis) {
                history = PushEnergyDIISHistoryInto(
                    *mixing_, history,
                    NDArray<const T, 1>(mixed_state, {mixed_state.size()}),
                    NDArray<const T, 1>(state.density, {size}),
                    NDArray<const T, 1>(state.fock, {size}), report.energy);
                const auto fitted = EnergyDIISInto(
                    *mixing_, history,
                    NDArray<T, 1>(mixed_state, {mixed_state.size()}),
                    options_.diis, options_.simplex, weight_optimizer);
                ++report.energy_diis_steps;
                report.simplex_fallback_steps += fitted.used_fallback;
                report.simplex_kkt_gap = fitted.kkt_gap;
                report.simplex_partial_steps +=
                    fitted.status != SolverStatus::kConverged;
              } else {
                const auto mix = [&] {
                  history = PushMixingHistoryInto(
                      *mixing_, history,
                      NDArray<const T, 1>(mixed_state, {mixed_state.size()}),
                      NDArray<const T, 1>(Part(4), {size}));
                  (void)DIISInto(
                      *mixing_, history,
                      NDArray<T, 1>(mixed_state, {mixed_state.size()}),
                      options_.mixing);
                };
                if constexpr (requires {
                                orbitals.MixCDIIS(
                                    *mixing_, history,
                                    state.Matrix(effective, 0),
                                    state.Matrix(Part(4), 0).AsConst(), Part(1),
                                    options_.mixing);
                              }) {
                  if (plan_.errors.StorageElements(1) == size) {
                    mix();
                  } else {
                    orbitals.MixCDIIS(*mixing_, history,
                                      state.Matrix(effective, 0),
                                      state.Matrix(Part(4), 0).AsConst(),
                                      Part(1), options_.mixing);
                  }
                } else {
                  mix();
                }
              }
            }
            if (options_.fock_damping != 0) {
              const auto previous = Part(6);
              if (!candidate && have_previous_fock) {
                for (std::size_t i = 0; i < mixed_state.size(); ++i) {
                  mixed_state[i] =
                      (1 - options_.fock_damping) * mixed_state[i] +
                      options_.fock_damping * previous[i];
                }
              }
              // Cache the unshifted iteration operator, never the physical
              // Fock.
              std::ranges::copy(mixed_state, previous.begin());
              have_previous_fock = true;
            }
            const auto orbital_effective = [&] {
              if constexpr (physical_anchor) {
                auto proposed = state;
                proposed.fock = effective;
                orbitals.EffectiveFockInto(problem, proposed, filling, Part(7),
                                           Part(4));
                return Part(4);
              } else {
                return effective;
              }
            }();
            if constexpr (paired_density && !physical_anchor) {
              if (!candidate && options_.level_shift != 0) {
                std::ranges::copy(effective, Part(4).begin());
              }
            }
            report.orbital_diagonalizations +=
                AdvanceLocal(problem, filling, state, orbital_effective,
                             candidate, orbitals);
            stationary_canonicalized = stationary_point && physical_final_step;
            if constexpr (paired_density) {
              if (!candidate) {
                if constexpr (!physical_anchor) {
                  if (options_.level_shift != 0) {
                    std::ranges::copy(Part(4), effective.begin());
                  }
                }
                micro(cycle, state,
                      std::span<const T>(mixed_state.subspan(effective.size())),
                      std::span<const T>(effective), report);
              }
            }
            if (!candidate && options_.damping != 0) {
              for (std::size_t i = 0; i < state.density.size(); ++i) {
                state.density[i] = (1 - options_.damping) * state.density[i] +
                                   options_.damping * Part(5)[i];
              }
            }
          },
          [&](const SCFReport& report) {
            return std::abs(report.electrons - expected_electrons) <=
                   1e-9 * std::max(1., expected_electrons);
          },
          pyscf_spinor);
    };
    if constexpr (std::is_same_v<Prepare, std::nullptr_t>) {
      return iterate(orbital_steps);
    } else {
      return prepare(rank_, iterate);
    }
  }

 private:
  double SpinorOrbitalGradient(SCFStateView<T> state, std::size_t occupied) {
    for (auto i = 0UZ; i < rank_; ++i) {
      ArrayRequire(state.occupations[i] == (i < occupied ? 1. : 0.),
                   ArrayErrorCode::kLayout);
    }
    if (!occupied || occupied == rank_) {
      return 0.;
    }
    const auto c = state.Coefficients(0).AsConst();
    const auto co = c.SliceAxis(1, NDArraySlice::Range(0, occupied));
    const auto cv = c.SliceAxis(1, NDArraySlice::Range(occupied, rank_));
    const auto product = Matrix(1, n_, occupied);
    const auto virtuals = rank_ - occupied;
    const NDArray<T, 2> gradient(
        Part(2).first(ArrayMultiply(virtuals, occupied)), {virtuals, occupied});
    MatmulInto(state.Fock(0), co, product);
    MatmulInto(cv.Adjoint(), product, gradient);
    // socutils SpinorSCF inherits PySCF's get_grad with the factor of two.
    return 2 * Norm(gradient);
  }
  template <class Trace, class Orbitals = std::nullptr_t>
  void AccumulateLocalResiduals(const SCFProblemView<T>& problem,
                                SCFStateView<T> state, std::span<T> effective,
                                std::span<T> errors, SCFReport& report,
                                Trace&& trace,
                                const Orbitals& orbitals = nullptr,
                                bool defer_metric = false) {
    const auto s = problem.overlap;
    const auto threading = ResidualExecution();
    for (std::size_t channel = 0; channel < channels_; ++channel) {
      const auto d = state.Density(channel), f = state.Fock(channel);
      const int threads = ThreadingFor(execution_).outer_threads;
      SCFCheckHermitian(f.AsConst(), threads);
      SCFCheckHermitian(state.Matrix(effective, channel).AsConst(), threads);
      trace(channel, report.energy, report.electrons);
      auto error = state.Matrix(errors, channel);
      if constexpr (requires {
                      orbitals.ResidualInto(state, channel, error, report,
                                            Part(1));
                    }) {
        orbitals.ResidualInto(state, channel, error, report, Part(1));
        continue;
      }
      const auto projected = Matrix(2, rank_, rank_);
      const auto x = Matrix(0, n_, rank_);
      const auto occupied =
          SCFOccupiedColumns(state, channel, d.AsConst(), Matrix(1), Matrix(2),
                             n_ >= 192 ? n_ / 8 : 0);
      if (occupied.weight) {
        // X^H F D S X = (X^H F Cw) (X^H S^H C)^H and similarly for S D F.
        const auto c = occupied.columns;
        const auto cols = c.shape()[1];
        const auto panel = [&](auto lane, auto rows) {
          return NDArray<T, 2>(Part(1).subspan(lane * n_ * cols, rows * cols),
                               {rows, cols});
        };
        auto tmp = panel(0UZ, n_), a = panel(1UZ, rank_), b = panel(2UZ, rank_);
        const auto term = [&](auto l, auto r, T alpha, T beta) {
          MatmulInto(threading, l, c, tmp);
          MatmulInto(threading, x.Adjoint(), tmp, a);
          MatmulInto(threading, r.Adjoint(), c, tmp);
          MatmulInto(threading, x.Adjoint(), tmp, b);
          MatmulInto(threading, a, b.Adjoint(), projected, {},
                     alpha * T(occupied.weight), beta);
        };
        term(f, s, T{1}, T{});
        term(s, f, T{-1}, T{1});
      } else {
        MatmulInto(threading, f, d, Matrix(1));
        MatmulInto(threading, Matrix(1), s, error);
        MatmulInto(threading, s, d, Matrix(1));
        MatmulInto(threading, Matrix(1), f, error, {}, T{-1}, T{1});
        MetricProduct<false>(error.AsConst(), x, Matrix(1, n_, rank_),
                             threading);
        MetricProduct(x.Adjoint(), Matrix(1, n_, rank_), projected, threading);
      }
      if (rank_ != n_) {
        std::ranges::fill(error.Storage(), T{});
      }
      const auto range = NDArraySlice::Range(0, rank_);
      CopyInto(projected.AsConst(),
               error.SliceAxis(0, range).SliceAxis(1, range));
      if (!defer_metric) {
        CheckOrthogonality(s, state, channel, report);
      }
    }
  }
  EinsumExecutionPolicy ResidualExecution() const {
    return {execution_.max_threads,
            execution_.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
                                                      : EinsumThreading::kAuto,
            execution_.blas};
  }
  void CheckOrthogonality(NDArray<const T, 2> s, SCFStateView<T> state,
                          std::size_t channel, SCFReport& report) {
    const auto threading = ResidualExecution();
    const int threads = ThreadingFor(execution_).outer_threads;
    const auto projected = Matrix(2, rank_, rank_);
    const auto c = Columns(state.Coefficients(channel));
    if (split_metric_ && SeparateComponents(s)) {
      MetricProduct(s, c, Matrix(1, n_, rank_), threading);
    } else {
      MatmulInto(threading, s, c, Matrix(1, n_, rank_));
    }
    MatmulInto(threading, c.Adjoint(), Matrix(1, n_, rank_), projected);
    auto defect = report.orthogonality_error;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static) reduction( \
        max : defect) if (threads > 1 && rank_ >= 256 && !omp_get_level())
#endif
    for (std::size_t i = 0; i < rank_; ++i) {
      for (std::size_t j = 0; j < rank_; ++j) {
        defect = std::max(defect,
                          std::abs(projected.At({i, j}) - T(i == j ? 1 : 0)));
      }
    }
    report.orthogonality_error = defect;
  }
  template <class Orbitals>
  std::size_t AdvanceLocal(const SCFProblemView<T>& problem,
                           std::span<const SCFOccupation> filling,
                           SCFStateView<T> state, std::span<T> effective,
                           bool candidate, const Orbitals& orbitals) {
    std::size_t diagonalizations = 0;
    orbitals.UpdateOrbitals(
        state, filling, rank_, false, Matrix(1), [&](std::size_t channel) {
          ++diagonalizations;
          if (!candidate && options_.level_shift != 0) {
            ShiftInto(problem.overlap, state, filling, channel, orbitals,
                      state.Matrix(effective, channel));
          }
          DiagonalizeOrbitals(state.Matrix(effective, channel).AsConst(), state,
                              channel, filling[channel], orbitals);
        });
    for (std::size_t channel = 0; channel < channels_; ++channel) {
      Density(state, channel, orbitals);
    }
    return diagonalizations;
  }
  void RequirePrepared(const SCFProblemView<T>& problem,
                       SCFStateView<T> state) const {
    ArrayRequire(prepared_frame_ && *prepared_frame_ == problem.frame &&
                     state.frame == problem.frame &&
                     state.channels == channels_ && rank_ > 0,
                 ArrayErrorCode::kLayout);
    const auto values = ArrayMultiply(channels_, ArrayMultiply(n_, n_));
    ArrayRequire(state.density.size() == values &&
                     state.fock.size() == values &&
                     state.coefficients.size() == values &&
                     state.energies.size() == channels_ * n_ &&
                     state.occupations.size() == channels_ * n_,
                 ArrayErrorCode::kShape);
    std::array<std::span<const std::byte>, 5> regions{
        std::as_bytes(state.density), std::as_bytes(state.fock),
        std::as_bytes(state.coefficients), std::as_bytes(state.energies),
        std::as_bytes(state.occupations)};
    for (std::size_t i = 0; i < regions.size(); ++i) {
      ArrayCheckScratch(regions[i], problem.overlap, problem.hcore);
      for (auto work :
           {std::as_bytes(numeric_.Span()), std::as_bytes(real_.Span()),
            std::as_bytes(integer_.Span()),
            std::as_bytes(mixing_storage_.Span()),
            std::as_bytes(std::span(this, 1))}) {
        ArrayRequire(!ArrayRangesOverlap(regions[i].data(), regions[i].size(),
                                         work.data(), work.size()),
                     ArrayErrorCode::kAliasing);
      }
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!ArrayRangesOverlap(regions[i].data(), regions[i].size(),
                                         regions[j].data(), regions[j].size()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  static Plan SelectPlan(std::size_t n, std::size_t channels,
                         const SCFOptions& options,
                         std::size_t history_elements, std::size_t limit) {
    options.Validate();
    ArrayRequire(!history_elements || options.diis == DIISKind::kCDIIS,
                 ArrayErrorCode::kLayout);
    const auto prepare = [&](EighDriver driver, bool optimal) {
      return Plan(n, channels, options.mixing.history,
                  options.fock_damping != 0, history_elements, driver, optimal);
    };
    const auto minimum = prepare(EighDriver::kQr, false);
    ArrayRequire(minimum.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    if (n >= 64 &&
        LapackEighWorkspace<T>(n, false, EighDriver::kDivideConquer).info ==
            0) {
      auto dc = prepare(EighDriver::kDivideConquer, true);
      if (dc.Bytes() <= limit) {
        return dc;
      }
    }
    auto qr = prepare(EighDriver::kQr, true);
    if (qr.Bytes() <= limit) {
      return qr;
    }
    return minimum;
  }

  std::span<T> Part(std::size_t slot) {
    const auto data = plan_.numeric.Bind(numeric_.Span(), slot);
    return slot == 2 ? data.first(n_ * n_) : data;
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows = 0,
                       std::size_t columns = 0) {
    return {Part(slot),
            {rows ? rows : n_, columns ? columns : n_},
            {as<std::ptrdiff_t>(n_), 1}};
  }
  template <class U>
  NDArray<U, 2> Columns(NDArray<U, 2> matrix) {
    return {matrix.Storage(), {n_, rank_}, {as<std::ptrdiff_t>(n_), 1}};
  }
  LapackWorkspace<T> Lapack() {
    return {plan_.numeric.Bind(numeric_.Span(), 2),
            plan_.real.Bind(real_.Span(), 1), integer_.Span()};
  }
  bool SeparateComponents(NDArray<const T, 2> m) const {
    const auto half = n_ / 2;
    for (auto i = 0UZ; i < half; ++i) {
      for (auto j = 0UZ; j < half; ++j) {
        if (m.At({i, half + j}) != T{} || m.At({half + i, j}) != T{}) {
          return false;
        }
      }
    }
    return true;
  }
  // RKB large and small components can be orthogonalized independently,
  // but the rank cutoff applies to the spectrum of the complete metric.
  bool SplitMetric(NDArray<const T, 2> metric, std::span<double> values) {
    if (!SeparateComponents(metric)) {
      return false;
    }
    const auto half = n_ / 2;
    const BlasThreadScope scope(DiagonalizationThreads(n_));
    std::ranges::fill(Part(0), T{});
    for (auto start : {0UZ, half}) {
      const auto range = NDArraySlice::Range(start, start + half);
      ArrayRequire(
          EighInto(metric.SliceAxis(0, range).SliceAxis(1, range),
                   NDArray<double, 1>(values.subspan(start, half), {half}),
                   Matrix(0).SliceAxis(0, range).SliceAxis(1, range), Lapack(),
                   plan_.driver) == 0,
          ArrayErrorCode::kBackend);
    }
    const auto [lo, hi] = std::ranges::minmax(values);
    return hi > 0 && lo > options_.overlap_cutoff * hi;
  }
  // Only the metric factor (left or right) is block diagonal.
  template <bool left = true, bool lower = false>
  void MetricProduct(auto a, auto b, NDArray<T, 2> out,
                     const auto&... policy) const {
    if (!split_metric_) {
      MatmulInto(policy..., a, b, out);
      return;
    }
    const auto half = n_ / 2;
    for (auto start : {0UZ, half}) {
      const auto r = NDArraySlice::Range(start, start + half);
      // Only the lower triangle of a projected Fock matrix goes to Eigh.
      if constexpr (left) {
        auto y = b.SliceAxis(0, r);
        auto z = out.SliceAxis(0, r);
        if constexpr (lower) {
          const auto cols = NDArraySlice::Range(0, start + half);
          y = y.SliceAxis(1, cols);
          z = z.SliceAxis(1, cols);
        }
        MatmulInto(policy..., a.SliceAxis(0, r).SliceAxis(1, r), y, z);
      } else {
        auto x = a.SliceAxis(1, r);
        auto z = out.SliceAxis(1, r);
        if constexpr (lower) {
          const auto rows = NDArraySlice::Range(start, n_);
          x = x.SliceAxis(0, rows);
          z = z.SliceAxis(0, rows);
        }
        MatmulInto(policy..., x, b.SliceAxis(0, r).SliceAxis(1, r), z);
      }
    }
  }
  void Project(NDArray<const T, 2> matrix, NDArray<T, 2> output) {
    const auto x = Matrix(0, n_, rank_);
    MetricProduct<false, true>(matrix, x, Matrix(2, n_, rank_));
    MetricProduct<true, true>(x.Adjoint(), Matrix(2, n_, rank_), output);
  }
  template <class Orbitals>
  void ShiftInto(NDArray<const T, 2> overlap, SCFStateView<T> state,
                 std::span<const SCFOccupation> filling, std::size_t channel,
                 const Orbitals& orbitals, NDArray<T, 2> fock) {
    const auto sc = Matrix(1, n_, rank_), weighted = Matrix(2, n_, rank_);
    MatmulInto(overlap, Columns(state.Coefficients(channel)), sc);
    for (std::size_t j = 0; j < rank_; ++j) {
      const auto weight =
          orbitals.ShiftWeight(state, filling, rank_, channel, j);
      ArrayRequire(std::isfinite(weight) && weight >= 0 && weight <= 1,
                   ArrayErrorCode::kNumeric);
      for (std::size_t i = 0; i < n_; ++i) {
        weighted.At({i, j}) = sc.At({i, j}) * weight;
      }
    }
    MatmulInto(weighted, sc.Adjoint(), fock, {}, T(options_.level_shift), T{1});
  }
  int DiagonalizationThreads(std::size_t dimension) const {
    const auto& blas = execution_.blas;
    const auto threads = std::same_as<T, std::complex<double>> &&
                                 dimension >= 192 &&
                                 execution_.mode != ExecutionMode::kSerial &&
                                 blas.local_thread_override &&
                                 blas.SupportsThreads(execution_.max_threads)
                             ? execution_.max_threads
                             : 1;
    const auto plan =
        ThreadingPlan{1, threads}.ForCurrentTeam(blas, execution_.max_threads);
    return blas.local_thread_override ? plan.blas_threads : 1;
  }
  template <class Orbitals>
  void DiagonalizeOrbitals(NDArray<const T, 2> fock, SCFStateView<T> state,
                           std::size_t channel, SCFOccupation filling,
                           const Orbitals& orbitals) {
    if constexpr (requires {
                    orbitals.Diagonalize(fock, state, channel, filling,
                                         Matrix(0, n_, rank_).AsConst(),
                                         DiagonalizationThreads(rank_));
                  }) {
      orbitals.Diagonalize(fock, state, channel, filling,
                           Matrix(0, n_, rank_).AsConst(),
                           DiagonalizationThreads(rank_));
    } else if constexpr (requires {
                           orbitals.Diagonalize(fock, state, channel, filling,
                                                Matrix(0, n_, rank_).AsConst());
                         }) {
      orbitals.Diagonalize(fock, state, channel, filling,
                           Matrix(0, n_, rank_).AsConst());
    } else if constexpr (requires {
                           orbitals.Diagonalize(fock, state, channel, rank_);
                         }) {
      orbitals.Diagonalize(fock, state, channel, rank_);
    } else {
      Diagonalize(fock, state, channel, filling);
    }
  }
  void Diagonalize(NDArray<const T, 2> fock, SCFStateView<T> state,
                   std::size_t channel, SCFOccupation filling) {
    const BlasThreadScope scope(DiagonalizationThreads(rank_));
    const auto projected = Matrix(1, rank_, rank_);
    Project(fock, projected);
    auto values = state.energies.subspan(channel * n_, n_);
    // Consume the column-major eigenvectors before reusing the LAPACK
    // workspace.
    auto work = Lapack();
    ArrayLapackSpace(work, EighWorkspace<T>(rank_, false, plan_.driver),
                     projected);
    ArrayRequire(ArrayEighPacked(projected, work, plan_.driver) == 0,
                 ArrayErrorCode::kBackend);
    std::copy_n(work.real.data(), rank_, values.data());
    auto c = state.Coefficients(channel);
    if (rank_ != n_) {
      std::ranges::fill(c.Storage(), T{});
    }
    MetricProduct(Matrix(0, n_, rank_),
                  ArrayColumnMatrix(work.scalar, rank_, rank_), Columns(c));
    std::fill(values.begin() + as<std::ptrdiff_t>(rank_), values.end(),
              std::numeric_limits<double>::infinity());
    auto occupations = state.occupations.subspan(channel * n_, n_);
    std::ranges::fill(occupations, 0.);
    std::fill_n(occupations.begin() + as<std::ptrdiff_t>(filling.first),
                filling.count, filling.weight);
  }
  template <class Orbitals = std::nullptr_t>
  void Density(SCFStateView<T> state, std::size_t channel,
               const Orbitals& orbitals = nullptr) {
    if constexpr (requires { orbitals.DensityInto(state, channel); }) {
      orbitals.DensityInto(state, channel);
      return;
    }
    const auto occupations = state.occupations.subspan(channel * n_, rank_);
    std::size_t first = 0, last = rank_;
    while (first < last && occupations[first] == 0) {
      ++first;
    }
    while (first < last && occupations[last - 1] == 0) {
      --last;
    }
    // Orbital policies may leave holes or fractional weights in this window.
    const auto c = Columns(state.Coefficients(channel))
                       .SliceAxis(1, NDArraySlice::Range(first, last));
    auto weighted =
        Matrix(1).SliceAxis(1, NDArraySlice::Range(0, last - first));
    for (std::size_t p = 0; p < n_; ++p) {
      for (std::size_t i = 0; i < last - first; ++i) {
        weighted.At({p, i}) = c.At({p, i}) * occupations[first + i];
      }
    }
    MatmulInto(weighted, c.Adjoint(), state.Density(channel));
  }
  void Validate(const SCFProblemView<T>& problem,
                std::span<const SCFOccupation> filling,
                const SCFStateView<T>& state) {
    ArrayRequire(problem.frame == state.frame && state.frame.dimension == n_ &&
                     state.channels == channels_ && filling.size() == channels_,
                 ArrayErrorCode::kLayout);
    const auto count = ArrayMultiply(channels_, ArrayMultiply(n_, n_));
    for (auto size :
         {state.density.size(), state.fock.size(), state.coefficients.size()}) {
      ArrayRequire(size == count, ArrayErrorCode::kShape);
    }
    ArrayRequire(state.energies.size() == channels_ * n_ &&
                     state.occupations.size() == channels_ * n_,
                 ArrayErrorCode::kShape);
    for (auto input : {problem.overlap, problem.hcore}) {
      ArrayRequire(input.shape()[0] == n_ && input.shape()[1] == n_,
                   ArrayErrorCode::kShape);
      SCFCheckHermitian(input);
    }
    ArrayRequire(std::isfinite(problem.nuclear_energy),
                 ArrayErrorCode::kNumeric);
    for (auto occupation : filling) {
      ArrayRequire(std::isfinite(occupation.weight) && occupation.weight > 0 &&
                       occupation.weight <= 2,
                   ArrayErrorCode::kNumeric);
    }
    const std::array regions{std::as_bytes(state.density),
                             std::as_bytes(state.fock),
                             std::as_bytes(state.coefficients),
                             std::as_bytes(state.energies),
                             std::as_bytes(state.occupations),
                             std::as_bytes(numeric_.Span()),
                             std::as_bytes(real_.Span()),
                             std::as_bytes(integer_.Span()),
                             std::as_bytes(mixing_storage_.Span()),
                             std::as_bytes(std::span(this, 1)),
                             std::as_bytes(std::span(filling))};
    for (std::size_t i = 0; i < regions.size(); ++i) {
      ArrayCheckScratch(regions[i], problem.overlap, problem.hcore);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!ArrayRangesOverlap(regions[i].data(), regions[i].size(),
                                         regions[j].data(), regions[j].size()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  std::size_t n_, channels_, rank_ = 0;
  std::optional<AOFrame> prepared_frame_;
  bool split_metric_ = false;
  SCFOptions options_;
  ExecutionPolicy execution_;
  Plan plan_;
  Buffer<T> numeric_;
  Buffer<double> real_;
  Buffer<int> integer_;
  Buffer<std::byte> mixing_storage_;
  std::optional<
      MixingWorkspace<NDArraySpace<T, double>, NDArraySpace<T, double>>>
      mixing_;
};

// Owns geometry and the shared molecular resource, including for a low-level
// Mole that originally borrowed radial data. No solver workspace escapes.
template <LapackScalar T>
class SCFResult {
 public:
  // Solver-rank lower bound. Auxiliary factors and previous results are
  // already live on the owner. JK, initial guesses and optional accelerators
  // admit their own backend-specific scratch when the provider binds.
  static constexpr MemoryFootprint MinimumMemory(std::size_t n,
                                                 std::size_t channels,
                                                 std::size_t history,
                                                 bool damping = false,
                                                 bool symmetry = false) {
    const auto words =
        symmetry ? SCFPointGroupStorage::Words(n, channels) : 0UZ;
    const auto resident = StorageBytes(Values(n, channels), n, channels, words);
    const typename SCFWorkspace<T>::Plan iteration(n, channels, history,
                                                   damping);
    return {resident, ArraySizeAdd(resident, iteration.Bytes())};
  }

  template <class Initialize>
  SCFResult(const Mole& molecule, std::size_t channels,
            AoRepresentation representation, BasisDigest identity,
            Initialize&& initialize)
      : SCFResult(molecule, channels,
                  MakeAOFrame(molecule.View(), representation), identity,
                  std::forward<Initialize>(initialize)) {}
  template <class Initialize>
  SCFResult(const Mole& molecule, std::size_t channels, AOFrame frame,
            BasisDigest identity, Initialize&& initialize,
            std::span<const std::uint64_t> point_group_definition = {})
      : SCFResult(molecule, channels, frame, identity, point_group_definition,
                  AllocateOnly{}) {
    InitializeValues(std::forward<Initialize>(initialize));
  }
  SCFResult(const SCFResult&) = default;
  SCFResult& operator=(const SCFResult&) = default;
  SCFResult(SCFResult&&) noexcept = default;
  SCFResult& operator=(SCFResult&&) noexcept = default;
  ~SCFResult() = default;
  // Logical handle/payload bytes, counted once per shared result. Mole metadata
  // and the STL control block are additional allocator-accounted storage.
  std::size_t Bytes() const {
    return ArraySizeAdd(ArraySizeAdd(sizeof(*this), sizeof(Payload)),
                        ArraySizeAdd(ArraySizeAdd(payload_->values.Bytes(),
                                                  payload_->real.Bytes()),
                                     payload_->point_group.Bytes()));
  }
  const SCFReport& Report() const {
    return report_;
  }
  SCFPointGroupStateView PointGroupState() const&;
  SCFPointGroupStateView PointGroupState() const&& = delete;
  const AOFrame& Frame() const {
    return frame_;
  }
  const BasisDigest& Identity() const {
    return identity_;
  }
  const Mole& Molecule() const& {
    return payload_->molecule;
  }
  std::size_t Channels() const {
    return channels_;
  }
  NDArray<const T, 2> Overlap() const& {
    return Matrix(0, 0);
  }
  NDArray<const T, 2> Hcore() const& {
    return Matrix(1, 0);
  }
  NDArray<const T, 2> Density(std::size_t channel = 0) const& {
    return Matrix(2, channel);
  }
  NDArray<const T, 2> Fock(std::size_t channel = 0) const& {
    return Matrix(3, channel);
  }
  NDArray<const T, 2> Coefficients(std::size_t channel = 0) const& {
    return Matrix(4, channel);
  }
  std::span<const double> Energies(std::size_t channel = 0) const& {
    ArrayRequire(channel < channels_, ArrayErrorCode::kBounds);
    return payload_->real.Span().subspan(channel * frame_.dimension,
                                         report_.rank);
  }
  std::span<const double> Occupations(std::size_t channel = 0) const& {
    ArrayRequire(channel < channels_, ArrayErrorCode::kBounds);
    return payload_->real.Span().subspan(
        (channels_ + channel) * frame_.dimension, report_.rank);
  }

  const Mole& Molecule() const&& = delete;
  NDArray<const T, 2> Overlap() const&& = delete;
  NDArray<const T, 2> Hcore() const&& = delete;
  NDArray<const T, 2> Density(std::size_t = 0) const&& = delete;
  NDArray<const T, 2> Fock(std::size_t = 0) const&& = delete;
  NDArray<const T, 2> Coefficients(std::size_t = 0) const&& = delete;
  std::span<const double> Energies(std::size_t = 0) const&& = delete;
  std::span<const double> Occupations(std::size_t = 0) const&& = delete;

 private:
  template <class, LapackScalar>
  friend class HartreeFock;
  struct AllocateOnly {};
  static constexpr TensorMemoryPlan<T, 5> Values(std::size_t n,
                                                 std::size_t channels) {
    TensorMemoryPlan<T, 5> values;
    for (int i = 0; i < 2; ++i) {
      values.Add(std::array{n, n});
    }
    for (int i = 0; i < 3; ++i) {
      values.Add(std::array{channels, n, n});
    }
    return values;
  }
  static constexpr std::size_t StorageBytes(
      const TensorMemoryPlan<T, 5>& values, std::size_t n, std::size_t channels,
      std::size_t point_words) {
    return ArraySizeAdd(
        ArraySizeAdd(values.Bytes(), ArrayProduct(std::array{2UZ, channels, n,
                                                             sizeof(double)})),
        ArrayMultiply(point_words, sizeof(std::uint64_t)));
  }
  static SCFResult Allocate(const Mole& molecule, std::size_t channels,
                            AOFrame frame, BasisDigest identity,
                            std::span<const std::uint64_t> point_definition) {
    return SCFResult(molecule, channels, frame, identity, point_definition,
                     AllocateOnly{});
  }
  SCFResult(const Mole& molecule, std::size_t channels, AOFrame frame,
            BasisDigest identity,
            std::span<const std::uint64_t> point_group_definition, AllocateOnly)
      : payload_(MakePayload(molecule)),
        frame_(frame),
        channels_(channels),
        identity_(identity) {
    ArrayRequire(
        frame_ == MakeAOFrame(payload_->molecule.View(), frame_.representation,
                              frame_.layout, frame_.small_component_scale),
        ArrayErrorCode::kLayout);
    const auto n = frame_.dimension;
    memory_ = Values(n, channels);
    const auto real_size = ArrayMultiply(2, ArrayMultiply(channels, n));
    const auto point_words = point_group_definition.empty()
                                 ? 0
                                 : SCFPointGroupStorage::Words(n, channels);
    ArrayRequire(
        point_group_definition.empty() ||
            (point_group_definition.size() ==
                 SCFPointGroupStorage::kHeaderWords &&
             SCFPointGroupStorage::ValidMagic(point_group_definition[0])),
        ArrayErrorCode::kLayout);
    ArrayRequire(StorageBytes(memory_, n, channels, point_words) <=
                     payload_->molecule.MaxMemoryBytes(),
                 ArrayErrorCode::kWorkspace);
    payload_->values =
        GtoAllocate<T>(payload_->molecule.GetAllocator(), memory_.elements);
    payload_->real =
        GtoAllocate<double>(payload_->molecule.GetAllocator(), real_size);
    if (point_words) {
      payload_->point_group = GtoAllocate<std::uint64_t>(
          payload_->molecule.GetAllocator(), point_words);
      std::ranges::fill(payload_->point_group.Span(),
                        SCFPointGroupStorage::kInvalidIrrep);
      std::ranges::copy(point_group_definition,
                        payload_->point_group.Span().begin());
      payload_->point_group
          .Span()[std::to_underlying(SCFPointGroupWord::kDimension)] = n;
      payload_->point_group
          .Span()[std::to_underlying(SCFPointGroupWord::kChannels)] = channels;
    }
  }
  template <class Initialize>
  void InitializeValues(Initialize&& initialize) {
    const auto n = frame_.dimension;
    const auto point_words = payload_->point_group.Size();
    const SCFStateView<T> state{frame_,
                                channels_,
                                Part(2),
                                Part(3),
                                Part(4),
                                payload_->real.Span().first(channels_ * n),
                                payload_->real.Span().subspan(channels_ * n)};
    if constexpr (std::is_invocable_v<Initialize, const Mole&, NDArray<T, 2>,
                                      NDArray<T, 2>, SCFStateView<T>>) {
      report_ = initialize(payload_->molecule, NDArray<T, 2>(Part(0), {n, n}),
                           NDArray<T, 2>(Part(1), {n, n}), state);
    } else {
      report_ = initialize(payload_->molecule, NDArray<T, 2>(Part(0), {n, n}),
                           NDArray<T, 2>(Part(1), {n, n}), state,
                           payload_->point_group.Span());
    }
    ArrayRequire(report_.point_group.active == (point_words != 0),
                 ArrayErrorCode::kLayout);
    if (point_words) {
      ArrayRequire(payload_->point_group.Span()[std::to_underlying(
                       SCFPointGroupWord::kRank)] == report_.rank,
                   ArrayErrorCode::kLayout);
    }
  }
  std::span<T> Part(std::size_t slot) {
    return memory_.Bind(payload_->values.Span(), slot);
  }
  NDArray<const T, 2> Matrix(std::size_t slot, std::size_t channel) const {
    ArrayRequire(channel < (slot < 2 ? 1 : channels_), ArrayErrorCode::kBounds);
    const auto n = frame_.dimension, count = n * n;
    return {payload_->values.Span().subspan(
                memory_.offsets[slot] + channel * count, count),
            {n, n}};
  }

  struct Payload {
    explicit Payload(const Mole& source)
        : molecule(
              source.WithGeometry(source.View().centers, LengthUnit::kBohr)) {}
    Mole molecule;
    Buffer<T> values;
    Buffer<double> real;
    Buffer<std::uint64_t> point_group;
  };
  static std::shared_ptr<Payload> MakePayload(const Mole& molecule) {
    if (!molecule.ResourceOwner()) {
      const auto owned =
          molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr);
      return MakePayload(owned);
    }
    using Owner = std::shared_ptr<const MoleOwner>;
    return std::allocate_shared<Payload>(
        ResourceAllocator<Payload, Owner>(molecule.GetAllocator(),
                                          molecule.ResourceOwner()),
        molecule);
  }
  std::shared_ptr<Payload> payload_;
  AOFrame frame_;
  std::size_t channels_;
  BasisDigest identity_;
  TensorMemoryPlan<T, 5> memory_;
  SCFReport report_;
};

// Energy constants belong to the chosen model, including an explicit absence
// of clamped nuclei. Energy-only corrections stay outside the variational part.
template <class Model = std::nullptr_t>
double SCFClassicalEnergy(MoleView molecule, const Model& model = nullptr) {
  if constexpr (requires { model.ClassicalEnergy(molecule); }) {
    const double energy = model.ClassicalEnergy(molecule);
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    return energy;
  } else {
    return NuclearRepulsion(molecule);
  }
}

// Public one-body builder contract; scientific identity composes with the
// method identity, while ordinary NR calls retain their existing identity.
struct NonrelativisticOneBody {
  BasisDigest Identity(const BasisDigest& method) const {
    return method;
  }
  void Into(MoleView molecule, GtoRequest request, NDArray<double, 2> s,
            NDArray<double, 2> h, NDArray<double, 2> scratch,
            Allocator allocator, ExecutionContext& context,
            std::size_t limit) const {
    // Compatibility one-body provider lowers to the same operator evaluator.
    // It has no Coulomb/classical term: direct callers requested only T+V.
    using H = Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>>;
    const H hamiltonian;
    const ComposedElectronicHamiltonian<H, RhfWaveFunction> model(hamiltonian);
    (void)model.Into(molecule, request, s, h, scratch, allocator, context,
                     limit);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_ITERATION_HPP
