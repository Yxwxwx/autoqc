#ifndef AUTOQC_SCF_OPENTRUSTREGION_HPP
#define AUTOQC_SCF_OPENTRUSTREGION_HPP

#include <opentrustregion.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/mean_field.hpp"
#include "scf/response.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "scf/newton.hpp"
#include "utils/msg.hpp"

namespace autoqc {

// Realification is an isometry for the existing real-coordinate HF gradient.
template <LapackScalar T, class Chart = SCFOrbitalChart>
void SCFOpenTrustRegionDecode(std::span<const double> input,
                              NDArray<T, 1> output, bool imaginary = false) {
  const auto n = output.Size();
  const auto count = ArrayMultiply(
      n, !std::same_as<T, double> && !kSCFRealCoordinates<Chart> && !imaginary
             ? 2
             : 1);
  ArrayRequire(!imaginary || !kSCFRealCoordinates<Chart>,
               ArrayErrorCode::kLayout);
  ArrayRequire(input.size() == count, ArrayErrorCode::kShape);
  for (std::size_t k = 0; k < n; ++k) {
    if constexpr (std::same_as<T, double>) {
      output.At({k}) = input[k];
    } else if constexpr (kSCFRealCoordinates<Chart>) {
      output.At({k}) = T(input[k]);
    } else {
      output.At({k}) = imaginary ? T(0, input[k]) : T(input[k], input[k + n]);
    }
    ArrayRequire(SolverFinite(output.At({k})), ArrayErrorCode::kNumeric);
  }
}
template <LapackScalar T, class Chart = SCFOrbitalChart>
void SCFOpenTrustRegionEncode(NDArray<const T, 1> input,
                              std::span<double> output,
                              bool imaginary = false) {
  const auto n = input.Size();
  const auto count = ArrayMultiply(
      n, !std::same_as<T, double> && !kSCFRealCoordinates<Chart> && !imaginary
             ? 2
             : 1);
  ArrayRequire(!imaginary || !kSCFRealCoordinates<Chart>,
               ArrayErrorCode::kLayout);
  ArrayRequire(output.size() == count, ArrayErrorCode::kShape);
  for (std::size_t k = 0; k < n; ++k) {
    const auto value = input.At({k});
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    if constexpr (std::same_as<T, double>) {
      output[k] = value;
    } else if constexpr (kSCFRealCoordinates<Chart>) {
      ArrayRequire(value.imag() == 0, ArrayErrorCode::kLayout);
      output[k] = value.real();
    } else if (imaginary) {
      output[k] = value.imag();
    } else {
      output[k] = value.real();
      output[k + n] = value.imag();
    }
  }
}
inline void SCFOpenTrustRegionLog(const char* message,
                                  std::exception_ptr& error) noexcept {
  try {
    msg::println<1>(stderr, "OpenTrustRegion: {}", message);
  } catch (...) {
    if (!error) {
      error = std::current_exception();
    }
  }
}

struct SCFOpenTrustRegionCapabilities {
  std::size_t lowest_roots = 1;
  bool complex_coordinates = true, frozen_no_pair = true, kramers_chart = true;
  bool orbital_optimization = true, concurrent_calls = false;
  bool controlled_external_allocations = false;
};
constexpr SCFOpenTrustRegionCapabilities OpenTrustRegionCapabilities() {
  return {};
}

// Optional LP64 backend: one lowest root, synchronous serial invocation.
// Fortran/BLAS storage is external; reserve is admission, not a heap bound.
struct SCFOpenTrustRegionOptions {
  SCFStabilityChannel channel = SCFStabilityChannel::kInternal;
  SCFSpatialSymmetryDomain spatial_symmetry =
      SCFSpatialSymmetryDomain::kPreserve;
  double gradient_tolerance = 1e-6, curvature_tolerance = 1e-6,
         residual_tolerance = 1e-8;
  std::size_t max_iterations = 100, max_hessian_calls = 4096;
  std::size_t external_reserve_bytes = 8 * 1024 * 1024;
  std::int32_t seed = 89173;
  SCFStabilityOptions PhysicalOptions() const {
    SCFStabilityOptions result;
    result.channel = channel;
    result.spatial_symmetry = spatial_symmetry;
    result.gradient_tolerance = gradient_tolerance;
    result.curvature_tolerance = curvature_tolerance;
    return result;
  }
  static void ValidateExecution() {
#if defined(_OPENMP)
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
  }
  void Validate(std::size_t dimension) const {
    static_assert(sizeof(c_int) == 4, "OpenTrustRegion requires LP64");
    const auto maximum =
        static_cast<std::size_t>(std::numeric_limits<c_int>::max());
    ArrayRequire(dimension <= maximum && max_iterations > 0 &&
                     max_iterations < maximum && max_hessian_calls > 0 &&
                     max_hessian_calls < maximum &&
                     external_reserve_bytes > 0 && seed >= 0,
                 ArrayErrorCode::kShape);
    for (double value : {gradient_tolerance, curvature_tolerance}) {
      ArrayRequire(std::isfinite(value) && value >= 0,
                   ArrayErrorCode::kNumeric);
    }
    ArrayRequire(std::isfinite(residual_tolerance) && residual_tolerance > 0,
                 ArrayErrorCode::kNumeric);
    (void)PhysicalOptions().EigenOptions(dimension);
  }
};

struct SCFOpenTrustRegionReport {
  SCFStabilityReport stability;
  int backend_info = 0;
  std::size_t hessian_calls = 0, backend_hessian_calls = 0;
  std::size_t controlled_bytes = 0, external_reserved_bytes = 0;
  double backend_root = std::numeric_limits<double>::quiet_NaN();
  double backend_residual_rms = std::numeric_limits<double>::quiet_NaN();
  bool used_backend = false;
};

// This boundary owns only conversion/verification scratch. The physical chart
// owns dF[dD] scratch. An instance and its borrowed views are exclusive to a
// call.
template <LapackScalar T, class CoordinateChart = SCFOrbitalChart>
class SCFOpenTrustRegionWorkspace {
 public:
  SCFOpenTrustRegionWorkspace(std::size_t coordinates, Allocator allocator,
                              SCFOpenTrustRegionOptions options = {},
                              std::size_t limit = kMaxAllocation)
      : space_(coordinates, options.channel), options_(options) {
    options_.Validate(space_.Dimension());
    ArrayRequire(ArraySizeAdd(Bytes(), ExternalBytes()) <= limit,
                 ArrayErrorCode::kWorkspace);
    values_ = AllocateSolverBuffer<T>(allocator, ArrayMultiply(2, coordinates));
    real_ = AllocateSolverBuffer<double>(allocator,
                                         ArrayMultiply(3, space_.Dimension()));
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(2, space_.StorageElements(1)),
                                   sizeof(T)),
                     ArrayMultiply(ArrayMultiply(3, space_.Dimension()),
                                   sizeof(double))));
  }
  std::size_t ExternalBytes() const {
    return space_.Dimension() ? options_.external_reserve_bytes : 0;
  }
  template <class Chart, class Response>
  SCFOpenTrustRegionReport AnalyzeInto(SCFResponseWorkspace<T, Chart>& physical,
                                       Response&& response,
                                       NDArray<T, 1> mode) {
    static_assert(kSCFRealCoordinates<Chart> ==
                  kSCFRealCoordinates<CoordinateChart>);
    const auto kind = SCFResponseKindOf(response);
    ArrayRequire(
        kind != SCFResponseKind::kFixedPointJacobian &&
            physical.OrbitalDomain() != SCFOrbitalDomain::kDiracStationarity,
        ArrayErrorCode::kLayout);
    const auto n = space_.StorageElements(1), dimension = space_.Dimension();
    ArrayRequire(physical.Coordinates() == n && mode.Size() == n &&
                     !mode.IsDistributed() && !mode.IsConjugated(),
                 ArrayErrorCode::kShape);
    physical.ValidateVectorOutput(mode);
    ArrayCheckScratch(values_.Span(), mode);
    ArrayCheckScratch(real_.Span(), mode);
    ArrayCheckScratch(std::span(this, 1), mode);
    ArrayCheckScratch(std::span(&physical, 1), mode);
    options_.ValidateExecution();
    const BlasThreadScope threads(1);
    SCFOpenTrustRegionReport result;
    result.controlled_bytes = Bytes();
    result.external_reserved_bytes = ExternalBytes();
    auto& report = result.stability;
    report.domain = SCFPhysicalStabilityDomain(physical, kind);
    report.domain.real_coordinates = dimension;
    report.channel = options_.channel;
    report.spatial_symmetry = options_.spatial_symmetry;
    report.eigen.solve.output_valid = false;
    const auto x = Vector(0);
    physical.GradientInto(x);
    report.gradient_norm = space_.Norm(x);
    if (!std::isfinite(report.gradient_norm)) {
      report.eigen.termination = report.eigen.solve.status =
          SolverStatus::kNonfinite;
      return result;
    }
    if (report.gradient_norm > options_.gradient_tolerance) {
      report.status = SCFStabilityStatus::kNotStationary;
      return result;
    }
    if (!dimension) {
      report.status = kind == SCFResponseKind::kApproximateHessian
                          ? SCFStabilityStatus::kInconclusive
                          : SCFStabilityStatus::kNoInstabilityFound;
      report.eigen.solve.status = SolverStatus::kConverged;
      return result;
    }
    auto diagonal = real_.Span().first(dimension);
    auto candidate = real_.Span().subspan(dimension, dimension);
    auto verification = real_.Span().subspan(2 * dimension, dimension);
    physical.OrbitalDiagonalInto(NDArray<double, 1>(diagonal.first(n), {n}));
    for (std::size_t k = n; k < dimension; ++k) {
      diagonal[k] = diagonal[k - n];
    }
    auto linearization = physical.Linearize(response);
    using Callback = Context<decltype(linearization)>;
    Callback context{*this, linearization};
    auto settings = stability_settings_init();
    settings.context = &context;
    settings.logger = Callback::Log;
    settings.verbose = 0;
    settings.seed = options_.seed;
    settings.n_iter = static_cast<c_int>(options_.max_iterations);
    settings.n_extra_trial_vectors = 1;
    settings.n_random_trial_vectors =
        static_cast<c_int>(std::min<std::size_t>(2, dimension / 2));
    settings.stop_on_instability = false;
    settings.hess_symm = true;
    settings.conv_tol =
        options_.residual_tolerance / std::sqrt(double(dimension));
    settings.stability_thresh = -options_.curvature_tolerance;
    stability_state_type state{};
    c_bool stable = false;
    result.used_backend = true;
    result.backend_info = stability_check(
        diagonal.data(), Callback::Apply, static_cast<c_int>(dimension),
        &stable, &settings, &state, candidate.data());
    result.backend_hessian_calls =
        static_cast<std::size_t>(std::max(c_int{0}, state.n_hess_x));
    result.backend_root = state.min_eigval;
    result.backend_residual_rms = state.residual_rms;
    if (context.error) {
      std::rethrow_exception(context.error);
    }
    result.hessian_calls = context.calls;
    report.eigen.backend_info = result.backend_info;
    report.eigen.solve.iterations =
        static_cast<std::size_t>(std::max(c_int{0}, state.iteration));
    if (result.backend_info || context.limited) {
      report.eigen.termination = report.eigen.solve.status =
          context.limited ? SolverStatus::kMatvecLimit
                          : SolverStatus::kBackendFailure;
      return result;
    }
    double norm = 0;
    for (double value : candidate) {
      norm = std::hypot(norm, value);
    }
    if (!std::isfinite(norm) || norm == 0) {
      report.eigen.termination = report.eigen.solve.status =
          SolverStatus::kNonfinite;
      return result;
    }
    for (double& value : candidate) {
      value /= norm;
    }
    if (Callback::Apply(candidate.data(), verification.data(), &context)) {
      if (context.error) {
        std::rethrow_exception(context.error);
      }
      result.hessian_calls = context.calls;
      report.eigen.termination = report.eigen.solve.status =
          SolverStatus::kMatvecLimit;
      return result;
    }
    result.hessian_calls = context.calls;
    double eigenvalue = 0, residual = 0;
    for (std::size_t k = 0; k < dimension; ++k) {
      eigenvalue += candidate[k] * verification[k];
    }
    for (std::size_t k = 0; k < dimension; ++k) {
      residual =
          std::hypot(residual, verification[k] - eigenvalue * candidate[k]);
    }
    const bool verified = std::isfinite(eigenvalue) &&
                          std::isfinite(residual) &&
                          residual <= options_.residual_tolerance;
    const auto status = !std::isfinite(eigenvalue) || !std::isfinite(residual)
                            ? SolverStatus::kNonfinite
                            : (verified ? SolverStatus::kConverged
                                        : SolverStatus::kIterationLimit);
    report.root = {eigenvalue,
                   residual,
                   std::max(1., std::abs(eigenvalue)),
                   options_.residual_tolerance,
                   status,
                   verified};
    report.eigen.termination = report.eigen.solve.status = status;
    report.eigen.solve.work.a_calls = report.eigen.solve.work.a_vectors =
        context.calls;
    if (std::isfinite(residual)) {
      report.eigen.solve.Verify(residual);
    }
    if (!verified) {
      return result;
    }
    Decode(candidate.data(), x);
    CopyInto(x.AsConst(), mode);
    report.mode_valid = true;
    report.eigen.available_roots = report.eigen.converged_roots = 1;
    report.eigen.solve.output_valid = true;
    report.status = eigenvalue < -options_.curvature_tolerance
                        ? SCFStabilityStatus::kUnstable
                        : SCFStabilityStatus::kNoInstabilityFound;
    if (kind == SCFResponseKind::kApproximateHessian) {
      report.status = SCFStabilityStatus::kInconclusive;
    }
    return result;
  }

 private:
  NDArray<T, 1> Vector(std::size_t index) {
    const auto n = space_.StorageElements(1);
    return {values_.Span().subspan(index * n, n), {n}};
  }
  void Decode(const double* input, NDArray<T, 1> output) const {
    SCFOpenTrustRegionDecode<T, CoordinateChart>(
        {input, space_.Dimension()}, output,
        IsImaginaryStabilityChannel(options_.channel));
  }

  template <class Response>
  struct Context {
    SCFOpenTrustRegionWorkspace& workspace;
    Response& response;
    std::exception_ptr error = nullptr;
    std::size_t calls = 0;
    bool limited = false;
    static c_int Apply(const double* input, double* output,
                       void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      if (self.calls == self.workspace.options_.max_hessian_calls) {
        self.limited = true;
        return 1;
      }
      try {
        ++self.calls;
        const auto x = self.workspace.Vector(0), y = self.workspace.Vector(1);
        self.workspace.Decode(input, x);
        self.response(x.AsConst(), y);
        SCFOpenTrustRegionEncode<T, CoordinateChart>(
            y.AsConst(), {output, self.workspace.space_.Dimension()},
            IsImaginaryStabilityChannel(self.workspace.options_.channel));
        return 0;
      } catch (...) {
        self.error = std::current_exception();
        return 1;
      }
    }
    static void Log(const char* message, void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      SCFOpenTrustRegionLog(message, self.error);
    }
  };
  SCFStabilitySpace<T, CoordinateChart> space_;
  SCFOpenTrustRegionOptions options_;
  Buffer<T> values_;
  Buffer<double> real_;
};

template <class Method, class... OneBody, LapackScalar T>
  requires(
      requires { requires std::same_as<T, typename Method::Scalar>; } ||
      requires(const Method& method) {
        { method.Run() } -> std::same_as<SCFResult<T>>;
      })
SCFOpenTrustRegionReport AnalyzeOpenTrustRegionStability(
    const Method& method, const SCFResult<T>& reference,
    SCFOpenTrustRegionOptions options = {}, const OneBody&... hamiltonian) {
  options.ValidateExecution();
  options.Validate(0);
  return WithSCFPhysicalResponse(
      method, reference,
      [&](auto& physical, auto&& response, std::size_t available) {
        const auto n = physical.Coordinates();
        const auto bytes = ArrayMultiply(n, sizeof(T));
        ArrayRequire(bytes <= available, ArrayErrorCode::kWorkspace);
        using Chart =
            typename std::remove_cvref_t<decltype(physical)>::OrbitalChart;
        SCFOpenTrustRegionWorkspace<T, Chart> workspace(
            n, reference.Molecule().GetAllocator(), options, available - bytes);
        auto mode =
            AllocateSolverBuffer<T>(reference.Molecule().GetAllocator(), n);
        auto result = workspace.AnalyzeInto(physical, response,
                                            NDArray<T, 1>(mode.Span(), {n}));
        result.stability.domain = SCFPhysicalStabilityDomain(
            physical, SCFResponseKindOf(response),
            SCFSelectedStabilityDomain<Method, Chart>(
                reference, options.PhysicalOptions()));
        result.stability.domain.real_coordinates =
            SCFStabilitySpace<T, Chart>(n, options.channel).Dimension();
        return result;
      },
      options.PhysicalOptions(), kMaxAllocation, hamiltonian...);
}

struct SCFOpenTrustRegionOptimizerOptions {
  std::size_t max_steps = 64, max_micro_steps = 64;
  std::size_t max_fock_calls = 256, max_hessian_calls = 4096;
  std::size_t external_reserve_bytes = 8 * 1024 * 1024;
  double start_gradient = std::numeric_limits<double>::max(), trust_radius = .4;
  std::int32_t seed = 89173;
  void Validate(std::size_t dimension) const {
    SCFOpenTrustRegionOptions base;
    base.max_iterations = ArraySizeAdd(max_steps, 1);
    base.max_hessian_calls = max_hessian_calls;
    base.external_reserve_bytes = external_reserve_bytes;
    base.seed = seed;
    base.Validate(dimension);
    const auto maximum =
        static_cast<std::size_t>(std::numeric_limits<c_int>::max());
    ArrayRequire(max_steps && max_micro_steps && max_micro_steps < maximum &&
                     max_fock_calls && max_fock_calls < maximum,
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(start_gradient) && start_gradient > 0 &&
                     std::isfinite(trust_radius) && trust_radius > 0,
                 ArrayErrorCode::kNumeric);
  }
};

// A failed foreign call preserves the last verified committed frame. Exceptions
// leave the overall Run invalid; they never cross the C/Fortran boundary.
template <LapackScalar T, class Chart = SCFOrbitalChart>
class SCFOpenTrustRegionOptimizerWorkspace {
 public:
  using OrbitalChart = Chart;
  template <class Occupation, class Orbitals>
  SCFOpenTrustRegionOptimizerWorkspace(
      const AOFrame& frame, const BasisDigest& identity, std::size_t rank,
      std::size_t channels, Occupation&& occupation, const Orbitals& orbitals,
      Allocator allocator, SCFOpenTrustRegionOptimizerOptions options = {},
      std::size_t limit = kMaxAllocation)
      : physical_(frame, identity, rank, channels,
                  std::forward<Occupation>(occupation), orbitals, allocator,
                  PhysicalLimit(options, limit)),
        space_(physical_.Coordinates()),
        options_(options),
        n_(frame.dimension),
        channels_(channels) {
    options_.Validate(space_.Dimension());
    memory_.Add(std::array{
        ArrayMultiply(4, ArrayMultiply(channels_, ArrayMultiply(n_, n_)))});
    memory_.Add(std::array{ArrayMultiply(3, physical_.Coordinates())});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto allocated = memory_.Allocate(allocator);
    if (!allocated) {
      throw std::bad_alloc();
    }
    storage_ = std::move(allocated.Value());
  }
  std::size_t ControlledBytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(physical_.Bytes() - sizeof(physical_), memory_.Bytes()));
  }
  std::size_t ExternalBytes() const {
    return space_.Dimension() ? options_.external_reserve_bytes : 0;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(ControlledBytes(), ExternalBytes());
  }
  void Reset() {
    disabled_ = false;
  }
  template <class Orbitals>
  void Validate(const SCFProblemView<T>& problem, SCFStateView<T> state,
                const Orbitals& orbitals, const SCFOptions& options) const {
    SCFOpenTrustRegionOptions::ValidateExecution();
    ArrayRequire(!options.soscf && options.damping == 0 &&
                     options.fock_damping == 0 && options.level_shift == 0,
                 ArrayErrorCode::kLayout);
    CheckState(state);
    ArrayRequire(problem.frame == physical_.Frame(), ArrayErrorCode::kLayout);
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(
          orbitals.OrbitalGroup(h) == (physical_.OrbitalGroups() == 1 ? 0 : h),
          ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      ArrayRequire(bool(orbitals.SOSCFActive(physical_.Rank(), i)) ==
                       physical_.Active(i),
                   ArrayErrorCode::kLayout);
    }
    CheckMemory(state, problem.overlap, problem.hcore);
  }
  template <class Orbitals, class Build, class Density, class Energy,
            class Response>
  bool TryStep(SCFStateView<T> state, std::span<T> effective, std::size_t rank,
               const Orbitals&, Build&& build, Density&& density,
               Energy&& energy, SCFReport& report, double gradient_tolerance,
               Response&& response) {
    SCFOpenTrustRegionOptions::ValidateExecution();
    const BlasThreadScope threads(1);
    CheckState(state);
    ArrayRequire(
        rank == physical_.Rank() && effective.size() == state.density.size(),
        ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance > 0 &&
                     std::isfinite(report.energy),
                 ArrayErrorCode::kNumeric);
    CheckMemory(state, NDArray<T, 1>(effective, {effective.size()}));
    const std::array regions{
        std::as_bytes(state.density),      std::as_bytes(state.fock),
        std::as_bytes(state.coefficients), std::as_bytes(effective),
        std::as_bytes(state.energies),     std::as_bytes(state.occupations)};
    for (std::size_t i = 0; i < regions.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!ArrayRangesOverlap(regions[i].data(), regions[i].size(),
                                         regions[j].data(), regions[j].size()),
                     ArrayErrorCode::kAliasing);
      }
    }
    const auto fallback = [&] {
      disabled_ = true;
      ++report.newton_fallbacks;
      return false;
    };
    if (disabled_ || report.gradient_norm > options_.start_gradient) {
      return false;
    }
    if (!space_.Dimension() || report.newton_steps >= options_.max_steps ||
        report.newton_trials >= options_.max_fock_calls ||
        report.newton_hessian_calls >= options_.max_hessian_calls) {
      return fallback();
    }
    Rebase(state);
    physical_.GradientInto(Vector(1));
    const auto initial_norm = space_.Norm(Vector(1));
    ArrayRequire(std::isfinite(initial_norm), ArrayErrorCode::kNumeric);
    if (initial_norm <= gradient_tolerance) {
      return fallback();
    }
    Save(state, effective);
    using Callbacks = Context<
        std::remove_reference_t<Build>, std::remove_reference_t<Density>,
        std::remove_reference_t<Energy>, std::remove_reference_t<Response>>;
    Callbacks context{*this,  state,    effective, build,         density,
                      energy, response, report,    report.energy, initial_norm};
    auto settings = solver_settings_init();
    settings.context = &context;
    settings.logger = Callbacks::Log;
    settings.verbose = 0;
    settings.seed = options_.seed;
    settings.n_macro =
        static_cast<c_int>(options_.max_steps - report.newton_steps + 1);
    settings.n_micro = static_cast<c_int>(options_.max_micro_steps);
    settings.start_trust_radius = options_.trust_radius;
    settings.conv_tol =
        gradient_tolerance / std::sqrt(double(space_.Dimension()));
    settings.stability = false;
    settings.line_search = false;
    settings.n_random_trial_vectors =
        static_cast<c_int>(std::min<std::size_t>(2, space_.Dimension() / 2));
    settings.stability_settings.n_extra_trial_vectors = 1;
    settings.stability_settings.n_random_trial_vectors =
        settings.n_random_trial_vectors;
    settings.stability_settings.stop_on_instability = false;
    solver_state_type status{};
    ++report.otr_calls;
    const auto steps_before = report.newton_steps;
    report.otr_backend_info =
        solver(Callbacks::Update, Callbacks::Trial,
               static_cast<c_int>(space_.Dimension()), &settings, &status);
    context.linearization.reset();
    Restore(state, effective);
    Rebase(state);
    if (context.error) {
      std::rethrow_exception(context.error);
    }
    if (report.otr_backend_info || context.limited) {
      disabled_ = true;
      ++report.newton_fallbacks;
    }
    if (report.newton_steps == steps_before) {
      if (!disabled_) {
        (void)fallback();
      }
      return false;
    }
    return true;
  }

 private:
  static std::size_t PhysicalLimit(
      const SCFOpenTrustRegionOptimizerOptions& options, std::size_t limit) {
    options.Validate(0);
    const auto fixed = sizeof(SCFOpenTrustRegionOptimizerWorkspace) -
                       sizeof(SCFResponseWorkspace<T, Chart>);
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    return limit - fixed;
  }
  void CheckState(SCFStateView<T> state) const {
    const auto count = ArrayMultiply(channels_, ArrayMultiply(n_, n_));
    ArrayRequire(
        state.frame == physical_.Frame() && state.channels == channels_ &&
            state.density.size() == count && state.fock.size() == count &&
            state.coefficients.size() == count &&
            state.energies.size() == channels_ * n_ &&
            state.occupations.size() == channels_ * n_,
        ArrayErrorCode::kShape);
  }
  template <class... Arrays>
  void CheckMemory(SCFStateView<T> state, const Arrays&... arrays) const {
    physical_.ValidateStorage(
        arrays..., NDArray<const T, 1>(state.density, {state.density.size()}),
        NDArray<const T, 1>(state.fock, {state.fock.size()}),
        NDArray<const T, 1>(state.coefficients, {state.coefficients.size()}),
        NDArray<const double, 1>(state.energies, {state.energies.size()}),
        NDArray<const double, 1>(state.occupations,
                                 {state.occupations.size()}));
    for (auto region :
         {std::as_bytes(storage_.Span()), std::as_bytes(std::span(this, 1))}) {
      ArrayCheckScratch(region, arrays...);
      for (auto values : {state.density, state.fock, state.coefficients}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
      for (auto values : {state.energies, state.occupations}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  void Rebase(SCFStateView<T> state) {
    physical_.Rebase(
        state.frame, physical_.Identity(), physical_.Rank(),
        [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
        [&](std::size_t h) { return state.Density(h).AsConst(); },
        [&](std::size_t h) { return state.Fock(h).AsConst(); },
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * n_ + i];
        });
  }
  void Save(SCFStateView<T> state, std::span<T> effective) {
    auto saved = memory_.Bind(storage_.Span(), 0);
    const auto count = state.density.size();
    std::ranges::copy(state.density, saved.begin());
    std::ranges::copy(state.fock, saved.begin() + count);
    std::ranges::copy(state.coefficients, saved.begin() + 2 * count);
    std::ranges::copy(effective, saved.begin() + 3 * count);
  }
  void Restore(SCFStateView<T> state, std::span<T> effective) {
    const auto saved = memory_.Bind(storage_.Span(), 0);
    const auto count = state.density.size();
    std::copy_n(saved.begin(), count, state.density.begin());
    std::copy_n(saved.begin() + count, count, state.fock.begin());
    std::copy_n(saved.begin() + 2 * count, count, state.coefficients.begin());
    std::copy_n(saved.begin() + 3 * count, count, effective.begin());
  }
  NDArray<T, 1> Vector(std::size_t index) {
    const auto n = physical_.Coordinates();
    return {memory_.Bind(storage_.Span(), 1).subspan(index * n, n), {n}};
  }
  template <class Build, class Density, class Energy, class Response>
  struct Context {
    SCFOpenTrustRegionOptimizerWorkspace& work;
    SCFStateView<T> state;
    std::span<T> effective;
    Build& build;
    Density& density;
    Energy& energy;
    Response& response;
    SCFReport& report;
    double base_energy, base_norm;
    std::exception_ptr error = nullptr;
    bool initialized = false, limited = false;
    std::optional<typename SCFResponseWorkspace<
        T, Chart>::template Linearization<Response>>
        linearization{};
    template <class Action>
    c_int Guard(Action&& action) noexcept {
      try {
        return action();
      } catch (...) {
        error = std::current_exception();
        linearization.reset();
        try {
          work.Restore(state, effective);
          work.Rebase(state);
        } catch (...) {
          // Preserve the original callback failure; this Run is invalid.
          return 1;
        }
        return 1;
      }
    }
    bool Evaluate(const double* step, double& value) {
      if (report.newton_trials >= work.options_.max_fock_calls) {
        limited = true;
        return false;
      }
      SCFOpenTrustRegionDecode<T, Chart>({step, work.space_.Dimension()},
                                         work.Vector(0));
      work.physical_.RotateInto(
          work.Vector(0).AsConst(),
          NDArray<T, 3>(state.coefficients,
                        {work.channels_, work.n_, work.n_}));
      for (std::size_t h = 0; h < work.channels_; ++h) {
        density(h);
      }
      ++report.exact_fock_calls;
      ++report.newton_trials;
      build(state, effective);
      value = energy();
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
      return true;
    }
    static c_int Hessian(const double* x, double* y, void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      return self.Guard([&]() -> c_int {
        if (self.report.newton_hessian_calls >=
            self.work.options_.max_hessian_calls) {
          self.limited = true;
          return 1;
        }
        ++self.report.newton_hessian_calls;
        SCFOpenTrustRegionDecode<T, Chart>({x, self.work.space_.Dimension()},
                                           self.work.Vector(0));
        ArrayRequire(self.linearization.has_value(), ArrayErrorCode::kLayout);
        (*self.linearization)(self.work.Vector(0).AsConst(),
                              self.work.Vector(2));
        SCFOpenTrustRegionEncode<T, Chart>(self.work.Vector(2).AsConst(),
                                           {y, self.work.space_.Dimension()});
        return 0;
      });
    }
    static c_int Trial(const double* step, double* value,
                       void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      return self.Guard([&]() -> c_int {
        ++self.report.otr_objective_calls;
        if (!self.Evaluate(step, *value)) {
          return 1;
        }
        self.work.Restore(self.state, self.effective);
        return 0;
      });
    }
    static c_int Update(const double* step, double* value, double* gradient,
                        double* diagonal, hess_x_fp* hessian,
                        void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      return self.Guard([&]() -> c_int {
        ++self.report.otr_updates;
        if (self.initialized) {
          if (self.report.newton_steps >= self.work.options_.max_steps) {
            self.limited = true;
            return 1;
          }
          if (!self.Evaluate(step, *value)) {
            return 1;
          }
          self.linearization.reset();
          self.work.Rebase(self.state);
          self.work.physical_.GradientInto(self.work.Vector(1));
          const auto norm = self.work.space_.Norm(self.work.Vector(1));
          ArrayRequire(std::isfinite(norm), ArrayErrorCode::kNumeric);
          const auto resolution = 16 * std::numeric_limits<double>::epsilon() *
                                  std::max(1., std::abs(self.base_energy));
          const bool roundoff =
              std::abs(*value - self.base_energy) <= resolution;
          if ((!roundoff && *value >= self.base_energy) ||
              (roundoff && norm > .5 * self.base_norm)) {
            ++self.report.newton_rejected;
            self.work.Restore(self.state, self.effective);
            self.work.Rebase(self.state);
            return 1;
          }
          self.report.newton_actual_reduction = self.base_energy - *value;
          self.report.newton_roundoff_steps += roundoff;
          self.base_energy = *value;
          self.base_norm = norm;
          ++self.report.newton_steps;
          self.work.Save(self.state, self.effective);
        } else {
          self.initialized = true;
          for (std::size_t k = 0; k < self.work.space_.Dimension(); ++k) {
            ArrayRequire(step[k] == 0, ArrayErrorCode::kNumeric);
          }
          *value = self.base_energy;
        }
        self.report.newton_gradient_norm = self.base_norm;
        SCFOpenTrustRegionEncode<T, Chart>(
            self.work.Vector(1).AsConst(),
            {gradient, self.work.space_.Dimension()});
        const auto n = self.work.physical_.Coordinates();
        self.work.physical_.OrbitalDiagonalInto(
            NDArray<double, 1>({diagonal, n}, {n}));
        for (std::size_t k = n; k < self.work.space_.Dimension(); ++k) {
          diagonal[k] = diagonal[k - n];
        }
        self.linearization.emplace(
            self.work.physical_.Linearize(self.response));
        *hessian = Hessian;
        return 0;
      });
    }
    static void Log(const char* message, void* opaque) noexcept {
      auto& self = *static_cast<Context*>(opaque);
      SCFOpenTrustRegionLog(message, self.error);
    }
  };
  SCFResponseWorkspace<T, Chart> physical_;
  SCFCoordinateSpace<T, Chart> space_;
  SCFOpenTrustRegionOptimizerOptions options_;
  std::size_t n_, channels_;
  TensorMemoryPlan<T, 2> memory_;
  Buffer<T> storage_;
  bool disabled_ = false;
};

// Bind the already built molecule's resource; no second pool or implicit
// origin.
class SCFOpenTrustRegion {
 public:
  explicit SCFOpenTrustRegion(const Mole& molecule,
                              SCFOpenTrustRegionOptimizerOptions options = {})
      : owner_(molecule.ResourceOwner()), options_(options) {
    ArrayRequire(static_cast<bool>(owner_), ArrayErrorCode::kLayout);
    options_.Validate(0);
  }
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFOpenTrustRegionOptions::ValidateExecution();
    ArrayRequire(allocator == owner_->GetAllocator(), ArrayErrorCode::kLayout);
    SCFOpenTrustRegionOptimizerWorkspace<T, SCFOrbitalChartFor<Orbitals>>
        workspace(
            state.frame, identity, rank, state.channels,
            [&](std::size_t h, std::size_t i) {
              return state.occupations[h * state.frame.dimension + i];
            },
            orbitals, allocator, options_,
            std::min(limit, owner_->AvailableBytes()));
    return iterate(&workspace);
  }

 private:
  std::shared_ptr<const MoleOwner> owner_;
  SCFOpenTrustRegionOptimizerOptions options_;
};

}  // namespace autoqc
#endif
