#ifndef AUTOQC_UTILS_MIXING_HPP
#define AUTOQC_UTILS_MIXING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct MixingOptions {
  std::size_t history = 6, minimum_history = 2;
  double damping = 1, rank_cutoff = 1e-12, coefficient_limit = 1e6;
  SolverExecutionPolicy execution;
  bool profile = false;
  void Validate() const {
    (void)SolverThreads(execution);
    ArrayRequire(history > 0 && minimum_history > 0);
    ArrayRequire(std::isfinite(damping) && damping >= 0 && damping <= 1 &&
                     std::isfinite(rank_cutoff) && rank_cutoff > 0 &&
                     rank_cutoff < 1 && std::isfinite(coefficient_limit) &&
                     coefficient_limit > 0,
                 ArrayErrorCode::kNumeric);
  }
};
// Explicit caller state. Numeric snapshots live in the supplied workspace;
// copying this cursor does not snapshot or prolong those buffers' lifetime.
struct MixingHistory {
  std::size_t size = 0, first = 0;
};
struct MixingReport {
  SolverTimings timings;
  SolverStatus status = SolverStatus::kPartial;
  std::size_t history_size = 0, rank = 0, dropped = 0, backing_bytes = 0;
  double fitted_residual = std::numeric_limits<double>::quiet_NaN();
  double coefficient_norm = 0;
  bool extrapolated = false;
  bool output_valid = true;
  int backend_info = 0;
};

template <class StateSpace, class ErrorSpace>
class MixingWorkspacePlan {
 public:
  using Scalar = typename ErrorSpace::Scalar;
  static_assert(std::is_convertible_v<Scalar, typename StateSpace::Scalar>,
                "The state space must accept the fitted coefficient field");
  static MixingWorkspacePlan Prepare(const StateSpace& states,
                                     const ErrorSpace& errors,
                                     std::size_t history_capacity,
                                     std::size_t limit = kMaxAllocation) {
    ArrayRequire(history_capacity > 0 &&
                 history_capacity <= BlasCapabilities::kIntegerLimit);
    const auto h = history_capacity;
    auto lapack = LeastSquaresWorkspace<Scalar>(h, h, 1);
    const auto small = ArraySizeAdd(ArrayMultiply(h, h), ArrayMultiply(5, h));
    const std::array requests{
        ModuleMemorySlot::For<typename StateSpace::StorageScalar>(
            states.StorageElements(h), 0, 1, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<typename StateSpace::StorageScalar>(
            states.StorageElements(1), 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<typename ErrorSpace::StorageScalar>(
            errors.StorageElements(h), 0, 1, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<typename ErrorSpace::StorageScalar>(
            errors.StorageElements(h + 1), 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<Scalar>(small, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(h, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(h, 0, 1, MemoryPurpose::kControl),
        ModuleMemorySlot::For<Scalar>(lapack.scalar, 0, 1,
                                      MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(lapack.real, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(lapack.integer, 0, 1,
                                   MemoryPurpose::kPhase)};
    return {ModuleMemoryPlan<10>::Prepare(requests, false, limit), h};
  }
  const ModuleMemoryPlan<10>& Memory() const {
    return memory_;
  }
  std::size_t Capacity() const {
    return capacity_;
  }
  std::size_t Bytes() const {
    return memory_.Bytes();
  }
  MemoryResult<Buffer<std::byte>> Allocate(Allocator allocator) const {
    return memory_.Allocate(allocator);
  }

 private:
  MixingWorkspacePlan(ModuleMemoryPlan<10> memory, std::size_t capacity)
      : memory_(memory), capacity_(capacity) {}
  ModuleMemoryPlan<10> memory_;
  std::size_t capacity_;
};

template <class StateSpace, class ErrorSpace>
class MixingWorkspace {
 public:
  using Scalar = typename ErrorSpace::Scalar;
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>& plan,
                  const StateSpace& states, const ErrorSpace& errors,
                  std::span<std::byte> storage)
      : plan_(plan),
        states_(states),
        errors_(errors),
        resources_(plan.Memory(), storage),
        storage_(storage.first(plan.Bytes())) {
    ArrayRequire(
        plan.Memory().Slot(0).bytes ==
            ArrayMultiply(states.StorageElements(plan.Capacity()),
                          sizeof(typename StateSpace::StorageScalar)) &&
        plan.Memory().Slot(2).bytes ==
            ArrayMultiply(errors.StorageElements(plan.Capacity()),
                          sizeof(typename ErrorSpace::StorageScalar)));
    for (const auto& region :
         {std::pair<const void*, std::size_t>{&plan, sizeof(plan)},
          {&states, sizeof(states)},
          {&errors, sizeof(errors)}}) {
      ArrayRequire(!ArrayRangesOverlap(storage_.data(), storage_.size(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
    resources_.BeginPhase(0);
  }
  MixingWorkspace(MixingWorkspacePlan<StateSpace, ErrorSpace>&&,
                  const StateSpace&, const ErrorSpace&,
                  std::span<std::byte>) = delete;
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>&&,
                  const StateSpace&, const ErrorSpace&,
                  std::span<std::byte>) = delete;
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>&,
                  const StateSpace&&, const ErrorSpace&,
                  std::span<std::byte>) = delete;
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>&,
                  const StateSpace&, const ErrorSpace&&,
                  std::span<std::byte>) = delete;
  const StateSpace& States() const {
    return states_;
  }
  const ErrorSpace& Errors() const {
    return errors_;
  }
  const auto& Plan() const {
    return plan_;
  }
  auto StateStorage() const {
    return states_.Bind(
        resources_.template Get<typename StateSpace::StorageScalar>(0),
        plan_.Capacity());
  }
  auto Candidate() const {
    return states_.Column(
        states_.Bind(
            resources_.template Get<typename StateSpace::StorageScalar>(1), 1),
        0);
  }
  auto ErrorStorage() const {
    return errors_.Bind(
        resources_.template Get<typename ErrorSpace::StorageScalar>(2),
        plan_.Capacity());
  }
  auto FitStorage() const {
    return errors_.Bind(
        resources_.template Get<typename ErrorSpace::StorageScalar>(3),
        plan_.Capacity() + 1);
  }
  std::span<Scalar> Small() const {
    return resources_.template Get<Scalar>(4);
  }
  std::span<double> SingularValues() const {
    return resources_.template Get<double>(5);
  }
  std::span<int> Mapping() const {
    return resources_.template Get<int>(6);
  }
  LapackWorkspace<Scalar> Lapack() const {
    return {resources_.template Get<Scalar>(7),
            resources_.template Get<double>(8),
            resources_.template Get<int>(9)};
  }
  void Validate(MixingHistory history) const {
    ArrayRequire(
        history.size <= plan_.Capacity() && history.first < plan_.Capacity(),
        ArrayErrorCode::kBounds);
  }
  std::size_t Position(MixingHistory history, std::size_t index) const {
    Validate(history);
    ArrayRequire(index < history.size);
    return (history.first + index) % plan_.Capacity();
  }
  template <class X>
  void CheckState(X x) const {
    states_.ValidateVector(x);
    states_.CheckStorage(storage_, x);
  }
  template <class X>
  void CheckError(X x) const {
    errors_.ValidateVector(x);
    errors_.CheckStorage(storage_, x);
  }

 private:
  const MixingWorkspacePlan<StateSpace, ErrorSpace>& plan_;
  const StateSpace& states_;
  const ErrorSpace& errors_;
  ModuleResources<10> resources_;
  std::span<std::byte> storage_;
};

template <LapackScalar Coefficient = double, class StateSpace, class ErrorSpace>
auto DIISWorkspace(const StateSpace& states, const ErrorSpace& errors,
                   const MixingOptions& options = {},
                   std::size_t limit = kMaxAllocation) {
  options.Validate();
  static_assert(std::same_as<Coefficient, typename ErrorSpace::Scalar>,
                "Real coefficients are default: use a realified ErrorSpace or "
                "explicitly select complex coefficients");
  return MixingWorkspacePlan<StateSpace, ErrorSpace>::Prepare(
      states, errors, options.history, limit);
}
template <LapackScalar Coefficient = double, class Space>
auto AndersonWorkspace(const Space& space, const MixingOptions& options = {},
                       std::size_t limit = kMaxAllocation) {
  options.Validate();
  static_assert(std::same_as<Coefficient, typename Space::Scalar>,
                "Real coefficients are default: use a realified Space or "
                "explicitly select complex coefficients");
  return MixingWorkspacePlan<Space, Space>::Prepare(
      space, space, ArraySizeAdd(options.history, 1), limit);
}
template <class S, class E, class X, class F>
MixingHistory PushMixingHistoryInto(MixingWorkspace<S, E>& workspace,
                                    MixingHistory history, X state, F error) {
  workspace.Validate(history);
  workspace.CheckState(state);
  workspace.CheckError(error);
  ArrayRequire(std::isfinite(workspace.States().Norm(state)) &&
                   std::isfinite(workspace.Errors().Norm(error)),
               ArrayErrorCode::kNumeric);
  const auto capacity = workspace.Plan().Capacity();
  const auto index = (history.first + history.size) % capacity;
  workspace.States().Copy(
      state, workspace.States().Column(workspace.StateStorage(), index));
  workspace.Errors().Copy(
      error, workspace.Errors().Column(workspace.ErrorStorage(), index));
  if (history.size == capacity) {
    history.first = (history.first + 1) % capacity;
  } else {
    ++history.size;
  }
  return history;
}

// D is built from original error snapshots, orthogonalized in ErrorSpace, then
// solved through its small R by SVD. Dependent-column R coefficients survive;
// neither an error Gram matrix nor a normal equation is formed.
template <class S, class E>
MixingReport FitMixingDifferencesInto(MixingWorkspace<S, E>& workspace,
                                      MixingHistory history,
                                      const MixingOptions& options,
                                      bool consecutive) {
  using Scalar = typename E::Scalar;
  const auto& space = workspace.Errors();
  const auto h = workspace.Plan().Capacity(), columns = history.size - 1;
  auto fit = workspace.FitStorage(), errors = workspace.ErrorStorage();
  auto small = workspace.Small();
  auto r = ArrayColumnMatrix(small.first(columns * columns), columns, columns);
  auto gamma = small.subspan(h * h, h);
  auto projected = small.subspan(h * h + h, h);
  auto scratch = small.subspan(h * h + 2 * h, 3 * h);
  const auto latest =
      space.Column(errors, workspace.Position(history, history.size - 1));
  for (std::size_t j = 0; j < columns; ++j) {
    auto difference = space.Column(fit, j);
    const auto left = space.Column(errors, workspace.Position(history, j));
    if (consecutive) {
      space.Copy(space.Column(errors, workspace.Position(history, j + 1)),
                 difference);
      space.Axpy(Scalar{-1}, left, difference);
    } else {
      space.Copy(left, difference);
      space.Axpy(Scalar{-1}, latest, difference);
    }
  }
  NDArray<Scalar, 2> empty({}, {0, columns});
  MixingReport report;
  const auto qr = [&] {
    const SolverTimingScope timing(
        options.profile ? &report.timings.orthogonalization : nullptr);
    return OrthogonalizeBlockInto(space, space.Slice(fit, 0, 0),
                                  space.Slice(fit, 0, columns), empty, r,
                                  workspace.Mapping(), scratch,
                                  {GramSchmidt::kMgs2, 0, options.rank_cutoff});
  }();
  report.history_size = history.size;
  report.rank = qr.rank;
  report.dropped = qr.dropped;
  report.backing_bytes = workspace.Plan().Bytes();
  if (qr.status != SolverStatus::kConverged) {
    report.status = qr.status;
    return report;
  }
  if (!qr.rank) {
    report.status = SolverStatus::kBreakdown;
    return report;
  }
  for (std::size_t i = 0; i < qr.rank; ++i) {
    projected[i] = (consecutive ? Scalar{1} : Scalar{-1}) *
                   space.Dotc(space.Column(fit, i), latest);
  }
  auto active_r = NDArray<Scalar, 2>(r.Storage(), {qr.rank, columns},
                                     {1, static_cast<std::ptrdiff_t>(columns)});
  const auto ls = [&] {
    const SolverTimingScope timing(
        options.profile ? &report.timings.small_matrix : nullptr);
    return LeastSquaresInto(
        active_r, ArrayColumnMatrix(projected.first(qr.rank), qr.rank, 1),
        ArrayColumnMatrix(gamma.first(columns), columns, 1),
        NDArray<double, 1>(workspace.SingularValues().first(qr.rank),
                           {qr.rank}),
        workspace.Lapack(), options.rank_cutoff);
  }();
  report.backend_info = ls.info;
  report.rank = ls.rank;
  if (ls.info) {
    report.status = SolverStatus::kBackendFailure;
    return report;
  }
  if (!ls.rank) {
    report.status = SolverStatus::kBreakdown;
    return report;
  }
  double coefficient_norm = 0;
  for (auto value : gamma.first(columns)) {
    if (!SolverFinite(value)) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    coefficient_norm = std::hypot(coefficient_norm, std::abs(value));
  }
  report.coefficient_norm = coefficient_norm;
  if (coefficient_norm > options.coefficient_limit) {
    report.status = SolverStatus::kStagnation;
    return report;
  }
  report.status = SolverStatus::kConverged;
  return report;
}

template <class S, class E, class Output>
MixingReport DIISInto(MixingWorkspace<S, E>& workspace, MixingHistory history,
                      Output output, const MixingOptions& options = {}) {
  using Scalar = typename E::Scalar;
  options.Validate();
  workspace.Validate(history);
  workspace.CheckState(output);
  const BlasThreadScope threads(SolverThreads(options.execution));
  ArrayRequire(history.size > 0 &&
               options.history == workspace.Plan().Capacity());
  const auto& states = workspace.States();
  const auto& errors = workspace.Errors();
  const auto latest = workspace.Position(history, history.size - 1),
             h = workspace.Plan().Capacity();
  const auto fallback = [&](MixingReport report) {
    states.Copy(states.Column(workspace.StateStorage(), latest), output);
    return report;
  };
  if (history.size < options.minimum_history || history.size < 2) {
    MixingReport report;
    report.history_size = history.size;
    report.backing_bytes = workspace.Plan().Bytes();
    return fallback(report);
  }
  auto report = FitMixingDifferencesInto(workspace, history, options, false);
  if (report.status != SolverStatus::kConverged) {
    return fallback(report);
  }
  auto gamma = workspace.Small().subspan(h * h, h);
  Scalar last{1};
  for (std::size_t i = 0; i + 1 < history.size; ++i) {
    last -= gamma[i];
  }
  double coefficient_norm = std::abs(last);
  for (std::size_t i = 0; i + 1 < history.size; ++i) {
    coefficient_norm = std::hypot(coefficient_norm, std::abs(gamma[i]));
  }
  report.coefficient_norm = coefficient_norm;
  if (!SolverFinite(last) || coefficient_norm > options.coefficient_limit) {
    report.status = SolverStatus::kStagnation;
    return fallback(report);
  }
  auto candidate = workspace.Candidate();
  auto fitted = errors.Column(workspace.FitStorage(), h);
  states.Copy(states.Column(workspace.StateStorage(), latest), candidate);
  states.Scale(Scalar(1 - options.damping) + Scalar(options.damping) * last,
               candidate);
  errors.Copy(errors.Column(workspace.ErrorStorage(), latest), fitted);
  errors.Scale(last, fitted);
  for (std::size_t i = 0; i + 1 < history.size; ++i) {
    const auto index = workspace.Position(history, i);
    states.Axpy(Scalar(options.damping) * gamma[i],
                states.Column(workspace.StateStorage(), index), candidate);
    errors.Axpy(gamma[i], errors.Column(workspace.ErrorStorage(), index),
                fitted);
  }
  report.fitted_residual = errors.Norm(fitted);
  if (!std::isfinite(report.fitted_residual) ||
      !std::isfinite(states.Norm(candidate))) {
    report.status = SolverStatus::kNonfinite;
    return fallback(report);
  }
  states.Copy(candidate, output);
  report.extrapolated = true;
  return report;
}

// Kollmar (1997), Eqs. (89), (95), (99): snapshots are accumulated orbital
// angles theta and method-supplied perturbative steps Q=-g/H1_diag. Minimize
// ||sum(c_i Q_i)||, then return sum(c_i(theta_i+Q_i)). The caller applies the
// incremental rotation theta_next-theta_current, not theta_next itself.
template <class Space, class Output>
MixingReport KDIISInto(MixingWorkspace<Space, Space>& workspace,
                       MixingHistory history, Output output,
                       const MixingOptions& options = {}) {
  using Scalar = typename Space::Scalar;
  ArrayRequire(&workspace.States() == &workspace.Errors(),
               ArrayErrorCode::kLayout);
  auto report = DIISInto(workspace, history, output, options);
  const auto& space = workspace.States();
  const auto step =
      report.extrapolated
          ? space.Column(workspace.FitStorage(), workspace.Plan().Capacity())
          : space.Column(workspace.ErrorStorage(),
                         workspace.Position(history, history.size - 1));
  space.Axpy(Scalar(options.damping), step, output);
  report.output_valid = std::isfinite(space.Norm(output));
  if (!report.output_valid) {
    report.status = SolverStatus::kNonfinite;
  }
  return report;
}

// Caller supplies (x_k,f_k=G(x_k)-x_k). h is DIFFERENCE capacity, so the
// workspace retains h+1 snapshots. Fit residual never implies outer
// convergence.
template <class Space, class Output>
MixingReport AndersonInto(MixingWorkspace<Space, Space>& workspace,
                          MixingHistory history, Output output,
                          const MixingOptions& options = {}) {
  using Scalar = typename Space::Scalar;
  options.Validate();
  workspace.Validate(history);
  workspace.CheckState(output);
  const BlasThreadScope threads(SolverThreads(options.execution));
  ArrayRequire(&workspace.States() == &workspace.Errors(),
               ArrayErrorCode::kLayout);
  ArrayRequire(history.size > 0 &&
               workspace.Plan().Capacity() == ArraySizeAdd(options.history, 1));
  const auto& space = workspace.States();
  const auto latest = workspace.Position(history, history.size - 1),
             h = workspace.Plan().Capacity();
  auto candidate = workspace.Candidate();
  const auto form_fallback = [&] {
    space.Copy(space.Column(workspace.StateStorage(), latest), candidate);
    space.Axpy(Scalar(options.damping),
               space.Column(workspace.ErrorStorage(), latest), candidate);
  };
  form_fallback();
  MixingReport report;
  report.history_size = history.size;
  report.backing_bytes = workspace.Plan().Bytes();
  if (history.size >= options.minimum_history && history.size >= 2) {
    report = FitMixingDifferencesInto(workspace, history, options, true);
    if (report.status == SolverStatus::kConverged) {
      const auto gamma = workspace.Small().subspan(h * h, h);
      auto fitted = space.Column(workspace.FitStorage(), h);
      space.Copy(space.Column(workspace.ErrorStorage(), latest), fitted);
      for (std::size_t i = 0; i + 1 < history.size; ++i) {
        const auto first = workspace.Position(history, i),
                   second = workspace.Position(history, i + 1);
        space.Axpy(-gamma[i], space.Column(workspace.StateStorage(), second),
                   candidate);
        space.Axpy(gamma[i], space.Column(workspace.StateStorage(), first),
                   candidate);
        space.Axpy(Scalar(-options.damping) * gamma[i],
                   space.Column(workspace.ErrorStorage(), second), candidate);
        space.Axpy(Scalar(options.damping) * gamma[i],
                   space.Column(workspace.ErrorStorage(), first), candidate);
        space.Axpy(-gamma[i], space.Column(workspace.ErrorStorage(), second),
                   fitted);
        space.Axpy(gamma[i], space.Column(workspace.ErrorStorage(), first),
                   fitted);
      }
      report.fitted_residual = space.Norm(fitted);
      report.extrapolated = true;
    }
  }
  if (!std::isfinite(space.Norm(candidate)) ||
      (report.extrapolated && !std::isfinite(report.fitted_residual))) {
    form_fallback();
    report.status = SolverStatus::kNonfinite;
    report.extrapolated = false;
  }
  report.output_valid = std::isfinite(space.Norm(candidate));
  space.Copy(candidate, output);
  return report;
}

// Scoped automatic resources: history and output remain explicit, and no
// workspace view may escape the continuation. This also supports opaque Space.
template <LapackScalar Coefficient = double, class S, class E, class Function>
decltype(auto) WithDIISWorkspace(const S& states, const E& errors,
                                 const MixingOptions& options,
                                 Function&& function) {
  using Return = std::invoke_result_t<Function, MixingWorkspace<S, E>&>;
  static_assert(std::is_void_v<Return> || std::same_as<Return, MixingReport>,
                "Only a value report may escape the scoped workspace");
  const auto plan = DIISWorkspace<Coefficient>(states, errors, options);
  auto lease = AcquireDefaultResources();
  auto backing = plan.Allocate(lease->GetAllocator());
  if (!backing) {
    throw std::bad_alloc();
  }
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  return std::forward<Function>(function)(workspace);
}
template <LapackScalar Coefficient = double, class Space, class Function>
decltype(auto) WithAndersonWorkspace(const Space& space,
                                     const MixingOptions& options,
                                     Function&& function) {
  using Return = std::invoke_result_t<Function, MixingWorkspace<Space, Space>&>;
  static_assert(std::is_void_v<Return> || std::same_as<Return, MixingReport>,
                "Only a value report may escape the scoped workspace");
  const auto plan = AndersonWorkspace<Coefficient>(space, options);
  auto lease = AcquireDefaultResources();
  auto backing = plan.Allocate(lease->GetAllocator());
  if (!backing) {
    throw std::bad_alloc();
  }
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  return std::forward<Function>(function)(workspace);
}

// These optimize history coefficients, never electronic orbital rotations.
enum class DIISKind : std::uint8_t { kCDIIS, kEDIIS, kADIIS };
struct SimplexOptions {
  std::size_t max_iterations = 4096;
  double gradient_tolerance = 1e-10;
  void Validate() const {
    ArrayRequire(max_iterations > 0 && std::isfinite(gradient_tolerance) &&
                     gradient_tolerance > 0,
                 ArrayErrorCode::kNumeric);
  }
};
struct SimplexReport {
  SolverStatus status = SolverStatus::kPartial;
  std::size_t iterations = 0;
  double value = 0, kkt_gap = 0;
  bool used_fallback = false;
};

// Finite symmetric Q; objective b.c + .5 c.Q.c. Scratch holds three n-vectors.
// Multi-start pair minimization gives a feasible stationary candidate, not a
// proof of the global minimum for an indefinite Q. Outputs publish last.
inline SimplexReport NativeSimplexInto(NDArray<const double, 1> linear,
                                       NDArray<const double, 2> quadratic,
                                       NDArray<double, 1> coefficients,
                                       std::span<double> scratch,
                                       SimplexOptions options = {}) {
  options.Validate();
  const auto n = linear.Size();
  (void)ArrayMultiply(ArraySizeAdd(n, 1), options.max_iterations);
  ArrayRequire(n > 0 && quadratic.shape()[0] == n &&
                   quadratic.shape()[1] == n && coefficients.Size() == n,
               ArrayErrorCode::kShape);
  ArrayRequire(!linear.IsDistributed() && !quadratic.IsDistributed() &&
                   !coefficients.IsDistributed() &&
                   !coefficients.IsConjugated(),
               ArrayErrorCode::kLayout);
  ArrayRequire(scratch.size() >= ArrayMultiply(3, n),
               ArrayErrorCode::kWorkspace);
  ArrayCheckOutput(coefficients, linear, quadratic);
  ArrayCheckScratch(scratch, linear, quadratic, coefficients);
  for (std::size_t i = 0; i < n; ++i) {
    ArrayRequire(std::isfinite(linear.At({i})), ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < n; ++j) {
      const auto a = quadratic.At({i, j}), b = quadratic.At({j, i});
      ArrayRequire(std::isfinite(a) && std::isfinite(b) &&
                       std::abs(a - b) <=
                           1e-12 * std::max({1., std::abs(a), std::abs(b)}),
                   ArrayErrorCode::kNumeric);
    }
  }
  // Subtracting shift * 11^T is constant on the simplex. Strict diagonal
  // dominance of the shifted symmetric Hessian certifies convexity there.
  const long double shift =
      n > 1 ? .5L * quadratic.At({0, 1}) + .5L * quadratic.At({1, 0}) : 0;
  bool convex = true;
  for (std::size_t i = 0; i < n && convex; ++i) {
    long double radius = 0, scale = std::abs(shift);
    for (std::size_t j = 0; j < n; ++j) {
      const long double value =
          .5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i});
      scale += std::abs(value) + std::abs(shift);
      if (i != j) {
        radius += std::abs(value - shift);
      }
    }
    const auto margin = 64 * std::numeric_limits<double>::epsilon() *
                        static_cast<long double>(n) * scale;
    convex =
        std::isfinite(scale) && quadratic.At({i, i}) - shift - radius > margin;
  }
  auto current = scratch.first(n), best = scratch.subspan(n, n),
       gradient = scratch.subspan(2 * n, n);
  const auto evaluate = [&](std::span<const double> c) {
    long double value = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const long double shifted =
          static_cast<long double>(linear.At({i})) - linear.At({0});
      long double g = shifted;
      for (std::size_t j = 0; j < n; ++j) {
        g += (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) * c[j];
      }
      gradient[i] = static_cast<double>(g);
      value += .5L * c[i] * (g + shifted);
      ArrayRequire(std::isfinite(gradient[i]), ArrayErrorCode::kNumeric);
    }
    const auto result = static_cast<double>(value);
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
    return result;
  };
  SimplexReport report;
  // A common energy offset is irrelevant on the simplex; remove it before
  // comparing models or gradients, and restore it only in the final report.
  double vertex_value = std::numeric_limits<double>::infinity();
  std::size_t vertex = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const long double shifted =
        static_cast<long double>(linear.At({i})) - linear.At({0});
    const auto value =
        static_cast<double>(.5L * ((shifted + quadratic.At({i, i})) + shifted));
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    if (value < vertex_value) {
      vertex_value = value;
      vertex = i;
    }
  }
  report.value = std::numeric_limits<double>::infinity();
  for (std::size_t start = 0; start <= n; ++start) {
    std::ranges::fill(current, start == n ? 1. / static_cast<double>(n) : 0.);
    if (start < n) {
      current[start] = 1.;
    }
    const auto initial = evaluate(current);
    if (initial < report.value) {
      report.value = initial;
      std::ranges::copy(current, best.begin());
    }
    for (std::size_t iteration = 0; iteration < options.max_iterations;
         ++iteration) {
      const auto value = evaluate(current);
      double gap = 0;
      const auto least = *std::ranges::min_element(gradient);
      for (std::size_t i = 0; i < n; ++i) {
        if (current[i] > 0) {
          gap = std::max(gap, gradient[i] - least);
        }
      }
      double change = 0, step = 0;
      std::size_t from = 0, to = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (current[i] == 0) {
          continue;
        }
        for (std::size_t j = 0; j < n; ++j) {
          if (i == j) {
            continue;
          }
          const auto slope = gradient[j] - gradient[i];
          const auto curvature = quadratic.At({i, i}) + quadratic.At({j, j}) -
                                 quadratic.At({i, j}) - quadratic.At({j, i});
          ArrayRequire(std::isfinite(slope) && std::isfinite(curvature),
                       ArrayErrorCode::kNumeric);
          const auto trial =
              curvature > 0 ? std::clamp(-slope / curvature, 0., current[i])
                            : current[i];
          const auto delta = trial * (slope + .5 * trial * curvature);
          ArrayRequire(std::isfinite(delta), ArrayErrorCode::kNumeric);
          if (delta < change) {
            change = delta;
            step = trial;
            from = i;
            to = j;
          }
        }
      }
      ++report.iterations;
      if (step == 0 || (gap <= options.gradient_tolerance &&
                        -change <= 32 * std::numeric_limits<double>::epsilon() *
                                       std::max(1., std::abs(value)))) {
        break;
      }
      current[from] -= step;
      current[to] += step;
    }
    if (convex) {
      double sum = 0;
      for (auto c : current) {
        sum += c;
      }
      ArrayRequire(std::isfinite(sum) && sum > 0, ArrayErrorCode::kNumeric);
      for (auto& c : current) {
        c /= sum;
      }
    }
    const auto value = evaluate(current);
    if (convex && value <= vertex_value) {
      double gap = 0;
      const auto least = *std::ranges::min_element(gradient);
      for (std::size_t i = 0; i < n; ++i) {
        if (current[i] > 0) {
          gap = std::max(gap, gradient[i] - least);
        }
      }
      if (gap <= options.gradient_tolerance) {
        std::ranges::copy(current, best.begin());
        break;
      }
    }
    if (value < report.value) {
      report.value = value;
      std::ranges::copy(current, best.begin());
    }
  }
  double sum = 0;
  for (auto c : best) {
    sum += c;
  }
  ArrayRequire(std::isfinite(sum) && sum > 0, ArrayErrorCode::kNumeric);
  for (auto& c : best) {
    c /= sum;
  }
  report.value = evaluate(best);
  if (report.value > vertex_value) {
    std::ranges::fill(best, 0.);
    best[vertex] = 1.;
    report.value = evaluate(best);
  }
  const auto minimum = *std::ranges::min_element(gradient);
  for (std::size_t i = 0; i < n; ++i) {
    if (best[i] > 0) {
      report.kkt_gap = std::max(report.kkt_gap, gradient[i] - minimum);
    }
  }
  report.status = report.kkt_gap <= options.gradient_tolerance
                      ? SolverStatus::kConverged
                      : SolverStatus::kPartial;
  report.value += linear.At({0});
  ArrayRequire(std::isfinite(report.value), ArrayErrorCode::kNumeric);
  for (std::size_t i = 0; i < n; ++i) {
    coefficients.At({i}) = best[i];
  }
  return report;
}

// Cross(i,j) is the real dual pairing of physical density i and derivative j.
// The caller freezes its Hamiltonian and pairing convention for this history.
template <class Cross, class Energy>
void EnergyDIISModelInto(DIISKind kind, std::size_t newest, Cross&& cross,
                         Energy&& energy, NDArray<double, 1> linear,
                         NDArray<double, 2> quadratic,
                         std::span<double> scratch) {
  const auto n = linear.Size();
  ArrayRequire((kind == DIISKind::kEDIIS || kind == DIISKind::kADIIS) &&
                   newest < n && quadratic.shape()[0] == n &&
                   quadratic.shape()[1] == n,
               ArrayErrorCode::kShape);
  ArrayRequire(!linear.IsDistributed() && !quadratic.IsDistributed() &&
                   !linear.IsConjugated() && !quadratic.IsConjugated(),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(linear, quadratic);
  ArrayCheckOutput(quadratic);
  ArrayRequire(scratch.size() >= ArrayMultiply(3, n),
               ArrayErrorCode::kWorkspace);
  ArrayCheckScratch(scratch, linear, quadratic);
  // Validate callback values before modifying model buffers.
  for (std::size_t i = 0; i < n; ++i) {
    ArrayRequire(std::isfinite(energy(i)), ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < n; ++j) {
      ArrayRequire(std::isfinite(cross(i, j)), ArrayErrorCode::kNumeric);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      quadratic.At({i, j}) = cross(i, j);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    scratch[i] = quadratic.At({i, i});
    scratch[n + i] = quadratic.At({i, newest});
    scratch[2 * n + i] = quadratic.At({newest, i});
  }
  for (std::size_t i = 0; i < n; ++i) {
    linear.At({i}) = kind == DIISKind::kEDIIS
                         ? energy(i)
                         : 2 * (scratch[n + i] - scratch[newest]);
    ArrayRequire(std::isfinite(linear.At({i})), ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j <= i; ++j) {
      const auto sum = quadratic.At({i, j}) + quadratic.At({j, i});
      const auto q = kind == DIISKind::kEDIIS
                         ? -.5 * (scratch[i] + scratch[j] - sum)
                         : sum - scratch[n + i] - scratch[2 * n + j] -
                               scratch[n + j] - scratch[2 * n + i] +
                               2 * scratch[newest];
      ArrayRequire(std::isfinite(q), ArrayErrorCode::kNumeric);
      quadratic.At({i, j}) = quadratic.At({j, i}) = q;
    }
  }
}

template <class S, class E, class State, class Density, class Derivative>
MixingHistory PushEnergyDIISHistoryInto(MixingWorkspace<S, E>& workspace,
                                        MixingHistory history, State state,
                                        Density density, Derivative derivative,
                                        double energy) {
  static_assert(std::same_as<typename E::Scalar, double>);
  workspace.Validate(history);
  workspace.CheckError(derivative);
  ArrayRequire(std::isfinite(energy) &&
                   std::isfinite(workspace.Errors().Norm(derivative)),
               ArrayErrorCode::kNumeric);
  const auto index =
      (history.first + history.size) % workspace.Plan().Capacity();
  const auto result = PushMixingHistoryInto(workspace, history, state, density);
  workspace.Errors().Copy(
      derivative, workspace.Errors().Column(workspace.FitStorage(), index));
  workspace.SingularValues()[index] = energy;
  // Energy mixing does not use the prepared least-squares kernel. Reuse its
  // scalar buffer for the physical cross traces; only the new row/column
  // changes.
  const auto h = workspace.Plan().Capacity();
  auto cross = workspace.Lapack().scalar.first(h * h);
  const auto& space = workspace.Errors();
  const auto pair = [&](std::size_t i, std::size_t j) {
    const auto value = space.Dotc(space.Column(workspace.ErrorStorage(), i),
                                  space.Column(workspace.FitStorage(), j));
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    return value;
  };
  for (std::size_t i = 0; i < result.size; ++i) {
    const auto slot = workspace.Position(result, i);
    cross[index * h + slot] = pair(index, slot);
    cross[slot * h + index] =
        slot == index ? cross[index * h + slot] : pair(slot, index);
  }
  return result;
}

// Uses the same ring buffers as CDIIS with a different semantic role. Reset
// history before switching modes. Coefficients remain in Small()[h*h+h:...].
template <class S, class E, class Output,
          class WeightOptimizer = std::nullptr_t>
SimplexReport EnergyDIISInto(MixingWorkspace<S, E>& workspace,
                             MixingHistory history, Output output,
                             DIISKind kind, SimplexOptions options = {},
                             WeightOptimizer&& optimize = nullptr) {
  static_assert(std::same_as<typename E::Scalar, double>);
  options.Validate();
  workspace.Validate(history);
  workspace.CheckState(output);
  const auto n = history.size, h = workspace.Plan().Capacity();
  ArrayRequire(n > 0, ArrayErrorCode::kShape);
  auto small = workspace.Small();
  NDArray<double, 2> quadratic(small.first(n * n), {n, n});
  NDArray<double, 1> linear(small.subspan(h * h, h).first(n), {n});
  NDArray<double, 1> coefficients(small.subspan(h * h + h, h).first(n), {n});
  const auto cross = [&](std::size_t i, std::size_t j) {
    return workspace.Lapack().scalar[workspace.Position(history, i) * h +
                                     workspace.Position(history, j)];
  };
  EnergyDIISModelInto(
      kind, n - 1, cross,
      [&](std::size_t i) {
        return workspace.SingularValues()[workspace.Position(history, i)];
      },
      linear, quadratic, small.subspan(h * h + 2 * h, 3 * h));
  SimplexReport report;
  bool accepted = false;
  if constexpr (!std::same_as<std::remove_cvref_t<WeightOptimizer>,
                              std::nullptr_t>) {
    // The external solver only sees the frozen coefficient model, never JK.
    FillInto(coefficients, std::numeric_limits<double>::quiet_NaN());
    if (optimize(linear.AsConst(), quadratic.AsConst(), coefficients,
                 options)) {
      auto gradient = small.subspan(h * h + 2 * h, n);
      long double sum = 0, value = 0;
      long double vertex = std::numeric_limits<long double>::infinity();
      bool feasible = true;
      for (std::size_t i = 0; i < n; ++i) {
        const double c = coefficients.At({i});
        feasible = feasible && std::isfinite(c) && c >= 0 && c <= 1;
        sum += c;
        const long double shifted =
            static_cast<long double>(linear.At({i})) - linear.At({0});
        long double g = shifted;
        for (std::size_t j = 0; j < n; ++j) {
          g += (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) *
               coefficients.At({j});
        }
        gradient[i] = static_cast<double>(g);
        feasible = feasible && std::isfinite(gradient[i]);
        value += .5L * c * (g + shifted);
        vertex = std::min(vertex, shifted + .5L * quadratic.At({i, i}));
      }
      const double least = *std::ranges::min_element(gradient);
      for (std::size_t i = 0; i < n; ++i) {
        if (coefficients.At({i}) > 0) {
          report.kkt_gap = std::max(report.kkt_gap, gradient[i] - least);
        }
      }
      report.value = static_cast<double>(value + linear.At({0}));
      accepted = feasible && std::abs(sum - 1) <= 1e-12L &&
                 std::isfinite(report.value) && value <= vertex &&
                 report.kkt_gap <= options.gradient_tolerance;
      if (accepted) {
        report.status = SolverStatus::kConverged;
      }
    }
  }
  if (!accepted) {
    report =
        NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), coefficients,
                          small.subspan(h * h + 2 * h, 3 * h), options);
    report.used_fallback =
        !std::same_as<std::remove_cvref_t<WeightOptimizer>, std::nullptr_t>;
  }
  const auto& space = workspace.States();
  auto candidate = workspace.Candidate();
  space.Copy(
      space.Column(workspace.StateStorage(), workspace.Position(history, 0)),
      candidate);
  space.Scale(coefficients.At({0}), candidate);
  for (std::size_t i = 1; i < n; ++i) {
    space.Axpy(
        coefficients.At({i}),
        space.Column(workspace.StateStorage(), workspace.Position(history, i)),
        candidate);
  }
  ArrayRequire(std::isfinite(space.Norm(candidate)), ArrayErrorCode::kNumeric);
  space.Copy(candidate, output);
  return report;
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_MIXING_HPP
