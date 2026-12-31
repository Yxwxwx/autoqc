#ifndef AUTOQC_UTILS_MIXING_HPP
#define AUTOQC_UTILS_MIXING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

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

inline std::size_t DistributedMixingFactorElements(std::size_t history,
                                                   std::size_t ranks) {
  return ArrayMultiply(
      history, ArraySizeAdd(ArrayMultiply(history, ArraySizeAdd(ranks, 3)), 2));
}

template <class StateSpace, class ErrorSpace>
class MixingWorkspacePlan {
 public:
  using Scalar = typename ErrorSpace::Scalar;
  static_assert(std::is_convertible_v<Scalar, typename StateSpace::Scalar>,
                "The state space must accept the fitted coefficient field");
  static constexpr MixingWorkspacePlan Prepare(
      const StateSpace& states, const ErrorSpace& errors,
      std::size_t history_capacity, std::size_t limit = kMaxAllocation,
      std::size_t resident_history = kMaxAllocation, bool full_fit = true,
      bool full_candidate = true, bool optimal = true) {
    ArrayRequire(history_capacity > 0 &&
                 history_capacity <= BlasCapabilities::kIntegerLimit);
    const auto h = history_capacity;
    const auto resident = std::min(h, resident_history);
    auto lapack = LeastSquaresWorkspace<Scalar>(h, h, 1, optimal);
    if constexpr (std::same_as<Scalar, double> &&
                  std::same_as<typename ErrorSpace::StorageScalar, double> &&
                  requires { errors.Context(); }) {
      const auto ranks = as<std::size_t>(errors.Context().Size());
      if (full_fit && resident == h && ranks > 1 && ranks <= h) {
        lapack.scalar =
            std::max(lapack.scalar, DistributedMixingFactorElements(h, ranks));
      }
    }
    const auto small = ArraySizeAdd(ArrayMultiply(h, h), ArrayMultiply(5, h));
    const std::array requests{
        ModuleMemorySlot::For<typename StateSpace::StorageScalar>(
            states.StorageElements(resident), 0, 1, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<typename StateSpace::StorageScalar>(
            states.StorageElements(full_candidate ? 1 : 0), 0, 1,
            MemoryPurpose::kPhase),
        ModuleMemorySlot::For<typename ErrorSpace::StorageScalar>(
            errors.StorageElements(resident), 0, 1, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<typename ErrorSpace::StorageScalar>(
            errors.StorageElements(full_fit ? h + 1 : 0), 0, 1,
            MemoryPurpose::kPhase),
        ModuleMemorySlot::For<Scalar>(small, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(h, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(h, 0, 1, MemoryPurpose::kControl),
        ModuleMemorySlot::For<Scalar>(lapack.scalar, 0, 1,
                                      MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(lapack.real, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(lapack.integer, 0, 1,
                                   MemoryPurpose::kPhase)};
    return {ModuleMemoryPlan<10>::Prepare(requests, false, limit), h, resident};
  }
  constexpr const ModuleMemoryPlan<10>& Memory() const {
    return memory_;
  }
  constexpr std::size_t Capacity() const {
    return capacity_;
  }
  constexpr std::size_t ResidentHistory() const {
    return resident_;
  }
  constexpr std::size_t Bytes() const {
    return memory_.Bytes();
  }
  MemoryResult<Buffer<std::byte>> Allocate(Allocator allocator) const {
    return memory_.Allocate(allocator);
  }

 private:
  constexpr MixingWorkspacePlan(ModuleMemoryPlan<10> memory,
                                std::size_t capacity, std::size_t resident)
      : memory_(memory), capacity_(capacity), resident_(resident) {}
  ModuleMemoryPlan<10> memory_;
  std::size_t capacity_, resident_;
};

template <class StateSpace, class ErrorSpace>
class MixingWorkspace {
 public:
  using Scalar = typename ErrorSpace::Scalar;
  static constexpr bool kExternalHistory = false;
  static constexpr bool kBlockedFit = false;
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>& plan,
                  const StateSpace& states, const ErrorSpace& errors,
                  std::span<std::byte> storage)
      : MixingWorkspace(plan, states, errors, storage, false) {}

 protected:
  MixingWorkspace(const MixingWorkspacePlan<StateSpace, ErrorSpace>& plan,
                  const StateSpace& states, const ErrorSpace& errors,
                  std::span<std::byte> storage, bool external_history)
      : plan_(plan),
        states_(states),
        errors_(errors),
        resources_(plan.Memory(), storage),
        storage_(storage.first(plan.Bytes())) {
    ArrayRequire(external_history || plan.Capacity() == plan.ResidentHistory(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        plan.Memory().Slot(0).bytes ==
            ArrayMultiply(states.StorageElements(plan.ResidentHistory()),
                          sizeof(typename StateSpace::StorageScalar)) &&
        plan.Memory().Slot(2).bytes ==
            ArrayMultiply(errors.StorageElements(plan.ResidentHistory()),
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

 public:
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
        plan_.ResidentHistory());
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
        plan_.ResidentHistory());
  }
  auto StateSnapshot(std::size_t index) const {
    return states_.Column(StateStorage(), index);
  }
  auto ErrorSnapshot(std::size_t index) const {
    return errors_.Column(ErrorStorage(), index);
  }
  template <class X, class F>
  void StoreSnapshot(std::size_t index, X state, F error) {
    states_.Copy(state, StateSnapshot(index));
    errors_.Copy(error, ErrorSnapshot(index));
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
template <class Workspace>
static auto AdvanceMixingHistory(const Workspace& workspace,
                                 MixingHistory history) {
  workspace.Validate(history);
  const auto capacity = workspace.Plan().Capacity();
  const auto index = (history.first + history.size) % capacity;
  if (history.size == capacity) {
    history.first = (history.first + 1) % capacity;
  } else {
    ++history.size;
  }
  return std::pair{index, history};
}

template <class Workspace, class X, class F>
static MixingHistory CommitMixingHistory(Workspace& workspace,
                                         MixingHistory history, X state,
                                         F error) {
  const auto [index, next] = AdvanceMixingHistory(workspace, history);
  workspace.CheckError(error);
  ArrayRequire(SolverFiniteNorm(workspace.States(), state) &&
                   SolverFiniteNorm(workspace.Errors(), error),
               ArrayErrorCode::kNumeric);
  workspace.StoreSnapshot(index, state, error);
  return next;
}

template <class Workspace, class X, class F>
MixingHistory PushMixingHistoryInto(Workspace& workspace, MixingHistory history,
                                    X state, F error) {
  workspace.CheckState(state);
  return CommitMixingHistory(workspace, history, state, error);
}

// The method may form its update in Candidate before the fit starts. The fit
// can reuse this storage as soon as the history snapshot has been committed.
template <class Workspace, class F>
MixingHistory PushStagedMixingHistoryInto(Workspace& workspace,
                                          MixingHistory history, F error) {
  return CommitMixingHistory(workspace, history, workspace.Candidate(), error);
}

// Factor the vertically stacked previous triangle and incoming rows.
// Keeping the augmented RHS column retains the least-squares residual.
template <class Load>
static void FoldMixingRows(std::span<double> factor, std::span<double> work,
                           std::size_t n, std::size_t incoming, Load&& load) {
  const auto rows = ArraySizeAdd(n, incoming);
  const auto count = ArrayMultiply(rows, n);
  ArrayRequire(rows <= BlasCapabilities::kIntegerLimit &&
                   work.size() >= ArraySizeAdd(count, 2 * n),
               ArrayErrorCode::kWorkspace);
  auto matrix = work.first(count);
  for (std::size_t c = 0; c < n; ++c) {
    auto column = matrix.subspan(c * rows, rows);
    std::ranges::copy(factor.subspan(c * n, n), column.begin());
    load(column.subspan(n), c);
  }
  auto tau = work.subspan(count, n);
  auto scratch = work.subspan(count + n, n);
  ArrayRequire(LapackQr(as<int>(rows), as<int>(n), matrix.data(), tau.data(),
                        scratch.data(), as<int>(scratch.size())) == 0,
               ArrayErrorCode::kNumeric);
  std::ranges::fill(factor, 0.);
  for (std::size_t c = 0; c < n; ++c) {
    std::ranges::copy(matrix.subspan(c * rows, c + 1),
                      factor.subspan(c * n, c + 1).begin());
  }
}

template <class Workspace>
static MixingReport SolveMixingFactorsInto(
    Workspace& workspace, NDArray<typename Workspace::Scalar, 2> active_r,
    std::span<typename Workspace::Scalar> projected, MixingReport report,
    const MixingOptions& options) {
  const auto h = workspace.Plan().Capacity(), columns = active_r.shape()[1];
  auto gamma = workspace.Small().subspan(h * h, h);
  const auto fit_small = [&] {
    const SolverTimingScope timing(
        options.profile ? &report.timings.small_matrix : nullptr);
    return LeastSquaresInto(
        active_r,
        ArrayColumnMatrix(projected.first(active_r.shape()[0]),
                          active_r.shape()[0], 1),
        ArrayColumnMatrix(gamma.first(columns), columns, 1),
        NDArray<double, 1>(
            workspace.SingularValues().first(active_r.shape()[0]),
            {active_r.shape()[0]}),
        workspace.Lapack(), options.rank_cutoff);
  };
  LeastSquaresResult ls;
  if constexpr (requires { workspace.Errors().Context(); }) {
    auto& context = workspace.Errors().Context();
    if (context.Size() > 1) {
      using Scalar = typename Workspace::Scalar;
      // The projected RHS is dead after the fit. Reuse its space to send the
      // coefficients and LAPACK integer status in one broadcast.
      auto payload = workspace.Small().subspan(h * h, columns + 2);
      auto status = payload.last(2);
      context.Validate([&] {
        if (context.Rank() == 0) {
          ls = fit_small();
          if (ls.info || !ls.rank) {
            std::ranges::fill(gamma.first(columns), Scalar{});
          }
          status[0] = Scalar(as<double>(ls.info));
          status[1] = Scalar(as<double>(ls.rank));
        }
      });
      context.Broadcast(payload, 0);
      ls = {as<int>(std::real(status[0])),
            as<std::size_t>(std::real(status[1]))};
    } else {
      ls = fit_small();
    }
  } else {
    ls = fit_small();
  }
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

// D is built from original error snapshots, orthogonalized in ErrorSpace, then
// solved through its small R by SVD. Dependent-column R coefficients survive;
// neither an error Gram matrix nor a normal equation is formed.
template <class Workspace, class Space, class Matrix, class Vector>
static MixingReport FitMixingMatrixInto(Workspace& workspace,
                                        const Space& space, Matrix fit,
                                        Vector latest, MixingHistory history,
                                        const MixingOptions& options,
                                        bool consecutive) {
  using Scalar = typename Workspace::Scalar;
  const auto h = workspace.Plan().Capacity(), columns = history.size - 1;
  auto small = workspace.Small();
  auto r = ArrayColumnMatrix(small.first(columns * columns), columns, columns);
  auto projected = small.subspan(h * h + h, h);
  auto scratch = small.subspan(h * h + 2 * h, 3 * h);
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
                                     {1, as<std::ptrdiff_t>(columns)});
  return SolveMixingFactorsInto(workspace, active_r, projected, report,
                                options);
}

inline std::size_t MixingWorkers(SolverExecutionPolicy policy,
                                 std::size_t panels) {
  if (panels < 2 || policy.blas.concurrent_calls != BlasSupport::kSupported ||
      !policy.blas.SupportsThreads(1)) {
    return 1;
  }
  return std::min(panels, as<std::size_t>(SolverThreads(policy)));
}

// Reduce the rank-local augmented QR factors in rank order. Empty and thin
// ranks contribute zero-padded triangles. Only the small factor is exchanged.
template <class Workspace, class Space, class Vector, class T>
static MixingReport FitAugmentedDIISInto(Workspace& workspace,
                                         const Space& space, NDArray<T, 2> fit,
                                         Vector latest, MixingHistory history,
                                         const MixingOptions& options) {
  constexpr bool kDistributed = requires { space.Context(); };
  const auto n = history.size, columns = n - 1;
  const auto square = ArrayMultiply(n, n);
  auto backing = workspace.Lapack().scalar;
  auto ranks = 1UZ, self = 0UZ;
  if constexpr (kDistributed) {
    ranks = as<std::size_t>(space.Context().Size());
    self = as<std::size_t>(space.Context().Rank());
  }
  auto factors = backing.first(ArrayMultiply(ranks, square));
  auto local = factors.subspan(self * square, square);
  auto merged = backing.subspan(factors.size(), square);
  auto work = backing.subspan(factors.size() + square);
  MixingReport report;
  report.history_size = n;
  report.backing_bytes = workspace.Plan().Bytes();
  {
    const SolverTimingScope timing(
        options.profile ? &report.timings.orthogonalization : nullptr);
    const auto factor = [&] {
      std::ranges::fill(factors, 0.);
      ArrayRequire(fit.IsContiguous(ArrayOrder::kColumnMajor),
                   ArrayErrorCode::kLayout);
      // Real DIIS coefficients minimize the Euclidean norm of the
      // interleaved real and imaginary components, including for spinors.
      const auto rows =
          ArrayMultiply(fit.shape()[0], std::same_as<T, double> ? 1UZ : 2UZ);
      if (rows == 0) {
        return;
      }
      if constexpr (!kDistributed) {
        // Append short row panels to R so the history is read once and the
        // QR working set stays in cache. Reuse the admitted fit storage.
        const auto history_buffer = workspace.ErrorStorage();
        ArrayRequire(history_buffer.IsContiguous(ArrayOrder::kColumnMajor),
                     ArrayErrorCode::kLayout);
        const auto* src =
            reinterpret_cast<const double*>(history_buffer.data());
        const auto* rhs = reinterpret_cast<const double*>(latest.data());
        const std::span tmp(reinterpret_cast<double*>(fit.data()),
                            ArrayMultiply(rows, n));
        // Give each lane a triangle and a panel in the existing fit storage.
        // Merge in lane order even if OpenMP supplies fewer workers.
        const auto lanes =
            MixingWorkers(options.execution, rows / std::max(16384UZ, 8 * n));
        const auto chunk = rows / lanes, width = n * chunk;
        const auto partial = [&](auto lane) {
          return lanes == 1 ? local : tmp.subspan(width * lane, square);
        };
        ForEachWorker(as<int>(lanes), [&](int worker, int team) {
          const BlasThreadScope limit(
              lanes > 1 && options.execution.blas.local_thread_override ? 1
                                                                        : 0);
          for (auto lane = as<std::size_t>(worker); lane < lanes;
               lane += team) {
            auto qr = partial(lane);
            std::ranges::fill(qr, 0.);
            const auto scratch =
                tmp.subspan(width * lane + square, width - square);
            const auto end = lane + 1 == lanes ? rows : chunk * (lane + 1);
            for (auto start = lane * chunk; start < end; start += 4096) {
              const auto count = std::min(end - start, 4096UZ);
              FoldMixingRows(qr, scratch, n, count, [&](auto panel, auto c) {
                if (c == columns) {
                  std::copy_n(rhs + start, count, panel.begin());
                } else {
                  const auto* col =
                      src + workspace.Position(history, c) * rows + start;
                  for (auto k = 0UZ; k < count; ++k) {
                    panel[k] = col[k] - rhs[start + k];
                  }
                }
                ArrayRequire(
                    std::ranges::all_of(
                        panel, [](double x) { return std::isfinite(x); }),
                    ArrayErrorCode::kNumeric);
              });
            }
          }
        });
        if (lanes > 1) {
          for (auto lane = 0UZ; lane < lanes; ++lane) {
            FoldMixingRows(local, work, n, n, [&](auto panel, auto c) {
              std::ranges::copy(partial(lane).subspan(c * n, n), panel.begin());
            });
          }
        }
      } else {
        space.Copy(latest, space.Column(fit, columns));
        const std::span values(reinterpret_cast<double*>(fit.data()),
                               ArrayMultiply(rows, n));
        ArrayRequire(std::ranges::all_of(
                         values, [](double x) { return std::isfinite(x); }),
                     ArrayErrorCode::kNumeric);
        ArrayRequire(LapackQr(as<int>(rows), as<int>(n), values.data(),
                              work.data(), work.data() + n, as<int>(n)) == 0,
                     ArrayErrorCode::kNumeric);
        for (std::size_t c = 0; c < n; ++c) {
          std::ranges::copy_n(values.data() + c * rows, std::min(rows, c + 1),
                              local.begin() + c * n);
        }
      }
      ArrayRequire(
          std::ranges::all_of(local, [](double x) { return std::isfinite(x); }),
          ArrayErrorCode::kNumeric);
    };
    if constexpr (kDistributed) {
      auto& context = space.Context();
      context.Validate(factor);
      // Each compact slot has exactly one nonzero contributor.
      context.Sum(factors);
      context.Validate([&] {
        std::ranges::fill(merged, 0.);
        for (std::size_t rank = 0; rank < ranks; ++rank) {
          const auto remote = factors.subspan(rank * square, square);
          FoldMixingRows(merged, work, n, n, [&](auto panel, std::size_t c) {
            std::ranges::copy(remote.subspan(c * n, n), panel.begin());
          });
        }
      });
    } else {
      factor();
      merged = local;
    }
  }
  // The augmented triangle's final row is zero in every difference column.
  // Its RHS entry adds a constant to the objective and cannot affect the fit.
  const auto h = workspace.Plan().Capacity();
  auto small = workspace.Small();
  auto triangle = small.first(columns * columns);
  auto rhs = small.subspan(h * h + h, columns);
  for (std::size_t c = 0; c < columns; ++c) {
    std::ranges::copy_n(merged.begin() + c * n, columns,
                        triangle.begin() + c * columns);
    rhs[c] = -merged[columns * n + c];
  }
  report = SolveMixingFactorsInto(workspace,
                                  ArrayColumnMatrix(triangle, columns, columns),
                                  rhs, report, options);
  report.dropped = columns - report.rank;
  return report;
}

template <class Workspace>
MixingReport FitMixingDifferencesInto(Workspace& workspace,
                                      MixingHistory history,
                                      const MixingOptions& options,
                                      bool consecutive) {
  using Scalar = typename Workspace::Scalar;
  const auto& space = workspace.Errors();
  const auto h = workspace.Plan().Capacity(), columns = history.size - 1;
  auto fit = workspace.FitStorage();
  const auto latest = [&] {
    const auto current =
        workspace.ErrorSnapshot(workspace.Position(history, history.size - 1));
    if constexpr (Workspace::kExternalHistory) {
      const auto copy = space.Column(fit, h);
      space.Copy(current, copy);
      return copy;
    } else {
      return current;
    }
  }();
  const auto differences = [&] {
    for (std::size_t j = 0; j < columns; ++j) {
      auto difference = space.Column(fit, j);
      if (consecutive) {
        space.Copy(workspace.ErrorSnapshot(workspace.Position(history, j + 1)),
                   difference);
        space.Axpy(Scalar{-1},
                   workspace.ErrorSnapshot(workspace.Position(history, j)),
                   difference);
      } else {
        space.Copy(workspace.ErrorSnapshot(workspace.Position(history, j)),
                   difference);
        space.Axpy(Scalar{-1}, latest, difference);
      }
    }
  };
  using Space = std::remove_cvref_t<decltype(space)>;
  constexpr bool kDistributed =
      std::same_as<decltype(fit), NDArray<double, 2>> &&
      requires { space.Context(); };
  using Resident =
      MixingWorkspace<std::remove_cvref_t<decltype(workspace.States())>, Space>;
  constexpr bool kLocal =
      std::same_as<Workspace, Resident> &&
      (std::same_as<Space, NDArraySpace<double>> ||
       std::same_as<Space, NDArraySpace<std::complex<double>, double>>);
  if constexpr (!Workspace::kExternalHistory && (kDistributed || kLocal)) {
    const auto n = history.size;
    // For tall resident errors, one QR also avoids repeated sweeps of
    // the entire history. Distributed errors exchange one triangle per rank.
    auto processes = 1UZ;
    bool use_qr = false;
    if constexpr (kDistributed) {
      processes = as<std::size_t>(space.Context().Size());
      use_qr = processes > 1;
    } else {
      // Leave room in the existing tall matrix for the appended triangle,
      // a row panel and the two length-n LAPACK vectors.
      use_qr = space.Dimension() >= 65536 && n <= space.Dimension() / 8;
    }
    if (!consecutive && use_qr && processes <= n &&
        workspace.Lapack().scalar.size() >=
            DistributedMixingFactorElements(n, processes)) {
      try {
        if constexpr (kDistributed) {
          differences();
        }
        return FitAugmentedDIISInto(workspace, space, fit, latest, history,
                                    options);
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kNumeric) {
          throw;
        }
        MixingReport report;
        report.status = SolverStatus::kNonfinite;
        report.history_size = n;
        report.backing_bytes = workspace.Plan().Bytes();
        return report;
      }
    }
  }
  differences();
  return FitMixingMatrixInto(workspace, space, fit, latest, history, options,
                             consecutive);
}

// Fits the original error snapshots. State materialization is independent of
// the least-squares calculation, so callers may consume one output block.
template <class Workspace>
static MixingReport FitDIISCoefficients(Workspace& workspace,
                                        MixingHistory history,
                                        const MixingOptions& options,
                                        typename Workspace::Scalar& last) {
  using Scalar = typename Workspace::Scalar;
  workspace.Validate(history);
  const auto h = workspace.Plan().Capacity();
  ArrayRequire(history.size > 0 && options.history == h);
  if (history.size < options.minimum_history || history.size < 2) {
    MixingReport report;
    report.history_size = history.size;
    report.backing_bytes = workspace.Plan().Bytes();
    return report;
  }
  auto report = [&] {
    if constexpr (requires { workspace.FitBlocks(history, options); }) {
      return workspace.FitBlocks(history, options);
    } else {
      return FitMixingDifferencesInto(workspace, history, options, false);
    }
  }();
  if (report.status != SolverStatus::kConverged) {
    return report;
  }
  auto gamma = workspace.Small().subspan(h * h, h);
  last = Scalar{1};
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
    return report;
  }
  return report;
}

template <class Workspace, class Output>
MixingReport DIISInto(Workspace& workspace, MixingHistory history,
                      Output output, const MixingOptions& options = {}) {
  using Scalar = typename Workspace::Scalar;
  options.Validate();
  workspace.CheckState(output);
  const BlasThreadScope threads(SolverThreads(options.execution));
  Scalar last{};
  auto report = FitDIISCoefficients(workspace, history, options, last);
  const auto& states = workspace.States();
  const auto& errors = workspace.Errors();
  const auto h = workspace.Plan().Capacity();
  const auto latest = workspace.Position(history, history.size - 1);
  const auto fallback = [&](MixingReport report) {
    if constexpr (requires { workspace.CopyLatestState(latest, output); }) {
      workspace.CopyLatestState(latest, output);
    } else {
      states.Copy(workspace.StateSnapshot(latest), output);
    }
    return report;
  };
  if (report.status != SolverStatus::kConverged) {
    return fallback(report);
  }
  const auto gamma = workspace.Small().subspan(h * h, history.size - 1);
  auto candidate = workspace.Candidate();
  if constexpr (requires {
                  workspace.ApplyBlocks(history, options, gamma, last);
                }) {
    report.fitted_residual =
        workspace.ApplyBlocks(history, options, gamma, last);
  } else {
    auto fitted = errors.Column(workspace.FitStorage(), h);
    const auto combine = [&](const auto& space, auto snapshot, auto dst,
                             Scalar weight, Scalar scale) {
      using S = std::remove_cvref_t<decltype(space)>;
      using Resident = MixingWorkspace<std::remove_cvref_t<decltype(states)>,
                                       std::remove_cvref_t<decltype(errors)>>;
      if constexpr (std::same_as<Workspace, Resident> &&
                    std::same_as<Scalar, double> &&
                    (std::same_as<S, NDArraySpace<double>> ||
                     std::same_as<
                         S, NDArraySpace<std::complex<double>, double>>)) {
        // Use the physical column order only when every column of the
        // selected prefix is live, including a full, wrapped history.
        const auto rows = space.Dimension();
        if (rows >= 65536 && rows <= BlasCapabilities::kIntegerLimit &&
            (history.first == 0 || history.size == h)) {
          auto coefficients = workspace.Small().last(history.size);
          coefficients[latest] = weight;
          for (auto i = 0UZ; i < gamma.size(); ++i) {
            coefficients[workspace.Position(history, i)] = scale * gamma[i];
          }
          const auto storage = snapshot(0).Storage();
          const NDArray<const double, 2> x(
              std::span(reinterpret_cast<const double*>(storage.data()),
                        ArrayMultiply(history.size, rows)),
              {history.size, rows});
          const NDArray<const typename S::Scalar, 2> c(coefficients,
                                                       {1, history.size});
          NDArray<double, 2> y(
              std::span(reinterpret_cast<double*>(dst.data()), rows),
              {1, rows});
          const auto lanes = MixingWorkers(options.execution, rows / 65536);
          if (lanes == 1) {
            MatmulInto(c, x, y);
          } else {
            ForEachWorker(as<int>(lanes), [&](int tid, int team) {
              const BlasThreadScope limit(
                  options.execution.blas.local_thread_override ? 1 : 0);
              const auto chunk = rows / team;
              const auto range = NDArraySlice::Range(
                  chunk * tid, tid + 1 == team ? rows : chunk * (tid + 1));
              MatmulInto(c, x.SliceAxis(1, range), y.SliceAxis(1, range));
            });
          }
          return;
        }
      }
      space.Copy(snapshot(latest), dst);
      space.Scale(weight, dst);
      for (auto i = 0UZ; i < gamma.size(); ++i) {
        space.Axpy(scale * gamma[i], snapshot(workspace.Position(history, i)),
                   dst);
      }
    };
    combine(
        states, [&](auto i) { return workspace.StateSnapshot(i); }, candidate,
        Scalar(1 - options.damping) + Scalar(options.damping) * last,
        Scalar(options.damping));
    combine(
        errors, [&](auto i) { return workspace.ErrorSnapshot(i); }, fitted,
        last, Scalar{1});
    report.fitted_residual = errors.Norm(fitted);
  }
  if (!std::isfinite(report.fitted_residual) ||
      !SolverFiniteNorm(states, candidate)) {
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
  report.output_valid = SolverFiniteNorm(space, output);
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
  report.output_valid = SolverFiniteNorm(space, candidate);
  if (!report.output_valid ||
      (report.extrapolated && !std::isfinite(report.fitted_residual))) {
    form_fallback();
    report.status = SolverStatus::kNonfinite;
    report.extrapolated = false;
    report.output_valid = SolverFiniteNorm(space, candidate);
  }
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
  ArrayRequire(!coefficients.IsConjugated(), ArrayErrorCode::kLayout);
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
                        as<long double>(n) * scale;
    convex =
        std::isfinite(scale) && quadratic.At({i, i}) - shift - radius > margin;
  }
  auto current = scratch.first(n), best = scratch.subspan(n, n),
       gradient = scratch.subspan(2 * n, n);
  const auto evaluate = [&](std::span<const double> c) {
    long double value = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const long double shifted =
          as<long double>(linear.At({i})) - linear.At({0});
      long double g = shifted;
      for (std::size_t j = 0; j < n; ++j) {
        g += (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) * c[j];
      }
      gradient[i] = as<double>(g);
      value += .5L * c[i] * (g + shifted);
      ArrayRequire(std::isfinite(gradient[i]), ArrayErrorCode::kNumeric);
    }
    const auto result = as<double>(value);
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
        as<long double>(linear.At({i})) - linear.At({0});
    const auto value =
        as<double>(.5L * ((shifted + quadratic.At({i, i})) + shifted));
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    if (value < vertex_value) {
      vertex_value = value;
      vertex = i;
    }
  }
  report.value = std::numeric_limits<double>::infinity();
  for (std::size_t start = 0; start <= n; ++start) {
    std::ranges::fill(current, start == n ? 1. / as<double>(n) : 0.);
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
  ArrayRequire(!linear.IsConjugated() && !quadratic.IsConjugated(),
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
  ArrayRequire(
      std::isfinite(energy) && SolverFiniteNorm(workspace.Errors(), derivative),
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
            as<long double>(linear.At({i})) - linear.At({0});
        long double g = shifted;
        for (std::size_t j = 0; j < n; ++j) {
          g += (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) *
               coefficients.At({j});
        }
        gradient[i] = as<double>(g);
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
      report.value = as<double>(value + linear.At({0}));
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
  ArrayRequire(SolverFiniteNorm(space, candidate), ArrayErrorCode::kNumeric);
  space.Copy(candidate, output);
  return report;
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_MIXING_HPP
