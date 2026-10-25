#ifndef AUTOQC_UTILS_MIXING_HPP
#define AUTOQC_UTILS_MIXING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/orthogonalization.hpp"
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
auto DiisWorkspace(const StateSpace& states, const ErrorSpace& errors,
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
                                     {1, std::ptrdiff_t(columns)});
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
MixingReport DiisInto(MixingWorkspace<S, E>& workspace, MixingHistory history,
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
decltype(auto) WithDiisWorkspace(const S& states, const E& errors,
                                 const MixingOptions& options,
                                 Function&& function) {
  using Return = std::invoke_result_t<Function, MixingWorkspace<S, E>&>;
  static_assert(std::is_void_v<Return> || std::same_as<Return, MixingReport>,
                "Only a value report may escape the scoped workspace");
  const auto plan = DiisWorkspace<Coefficient>(states, errors, options);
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

}  // namespace autoqc
#endif  // AUTOQC_UTILS_MIXING_HPP
