#ifndef AUTOQC_UTILS_THREADING_HPP
#define AUTOQC_UTILS_THREADING_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace autoqc {

// Keep worker exceptions inside the parallel region until the team has joined.
template <class F>
void ForEachWorker(int outer, F&& worker_body) {
#ifdef _OPENMP
  if (outer <= 1 || omp_get_level() != 0) {
    worker_body(0, 1);
    return;
  }
  std::mutex lock;
  std::exception_ptr error;
#pragma omp parallel num_threads(outer)
  {
    try {
      worker_body(omp_get_thread_num(), omp_get_num_threads());
    } catch (...) {
      const std::lock_guard guard(lock);
      if (!error) {
        error = std::current_exception();
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
#else
  (void)outer;
  worker_body(0, 1);
#endif
}

enum class ExecutionMode : std::uint8_t { kSerial, kOuterParallel, kInnerBlas };
enum class LocalSchedule : std::uint8_t { kStatic, kDynamic };
struct ExecutionPolicy {
  int max_threads = 1;
  ExecutionMode mode = ExecutionMode::kSerial;
  LocalSchedule schedule = LocalSchedule::kStatic;
  BlasCapabilities blas = ConfiguredBlasCapabilities();
  std::size_t transfer_bytes = std::size_t{64} * 1024;
};
enum class EinsumThreading : std::uint8_t { kAuto, kSerial, kBatch, kGemm };
struct EinsumExecutionPolicy {
  int max_threads = 1;
  EinsumThreading threading = EinsumThreading::kAuto;
  BlasCapabilities blas = ConfiguredBlasCapabilities();
  constexpr bool AllowsOuter() const {
    return (threading == EinsumThreading::kAuto ||
            threading == EinsumThreading::kBatch) &&
           blas.concurrent_calls == BlasSupport::kSupported &&
           blas.SupportsThreads(1);
  }
};
struct EinsumSchedule {
  EinsumThreading threading = EinsumThreading::kSerial;
  int threads = 1;
};

// Independent workspaces may contain both local kernels and BLAS calls.
// Fix the worker count before binding storage, including the serial lane.
struct TaskTeamPlan {
  int outer_workers = 1, inner_threads = 1;

  static constexpr TaskTeamPlan Prepare(std::size_t tasks, int threads,
                                        std::size_t worker_limit,
                                        std::size_t worker_bytes,
                                        std::size_t available) {
    ArrayRequire(threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(!tasks || worker_bytes <= available,
                 ArrayErrorCode::kWorkspace);
#ifdef _OPENMP
    if !consteval {
      if (omp_get_level() != 0) {
        return {};
      }
    }
    auto cap = std::min(tasks, as<std::size_t>(threads));
    if (worker_limit) {
      cap = std::min(cap, worker_limit);
    }
    if (worker_bytes) {
      cap = std::min(cap, available / worker_bytes);
    }
    // When a team cannot occupy half the cores, use the inner parallelism.
    if (cap >= 2 && cap >= (as<std::size_t>(threads) + 1) / 2) {
      return {as<int>(cap), threads / as<int>(cap)};
    }
#else
    (void)worker_limit;
#endif
    return {1, threads};
  }
};

// Workers construct private scratch once and dynamically claim tasks.
template <class WorkerBody>
void ParallelForTasks(std::size_t tasks, TaskTeamPlan plan,
                      const BlasCapabilities& blas, WorkerBody&& body) {
  if (!tasks) {
    return;
  }
  ArrayRequire(plan.outer_workers > 0 && plan.inner_threads > 0,
               ArrayErrorCode::kThread);
#ifdef _OPENMP
  if (omp_get_level() != 0) {
    plan = {};
  }
#endif
  const EinsumExecutionPolicy inner{plan.inner_threads,
                                    plan.inner_threads > 1
                                        ? EinsumThreading::kAuto
                                        : EinsumThreading::kSerial,
                                    blas};
  std::size_t serial = 0;
  std::atomic<std::size_t> cursor{0};
  auto next = [&]() -> std::optional<std::size_t> {
    const auto i = plan.outer_workers == 1
                       ? serial++
                       : cursor.fetch_add(1, std::memory_order_relaxed);
    if (i >= tasks) {
      return std::nullopt;
    }
    return i;
  };
  ForEachWorker(plan.outer_workers,
                [&](int id, int team) { body(id, team, inner, next); });
}

// Value-only phase budget. No runtime initialization or process-global setters.
struct ThreadingPlan {
  int outer_threads = 1;
  int blas_threads = 1;

  constexpr void Validate(const BlasCapabilities& backend, int budget) const {
    ArrayRequire(budget > 0 && outer_threads > 0 && blas_threads > 0 &&
                     outer_threads <= budget / blas_threads,
                 ArrayErrorCode::kThread);
    ArrayRequire(backend.SupportsThreads(blas_threads),
                 ArrayErrorCode::kBackend);
    if (outer_threads > 1) {
#ifndef _OPENMP
      throw ArrayError(ArrayErrorCode::kBackend);
#endif
      ArrayRequire(backend.concurrent_calls == BlasSupport::kSupported,
                   ArrayErrorCode::kBackend);
    }
  }

  constexpr ThreadingPlan ForCurrentTeam(const BlasCapabilities& backend,
                                         int budget) const {
    ArrayRequire(budget > 0 && outer_threads > 0 && blas_threads > 0 &&
                     outer_threads <= budget / blas_threads,
                 ArrayErrorCode::kThread);
    auto result = *this;
#ifdef _OPENMP
    // An existing team owns the budget, including serialized OMP regions.
    if !consteval {
      if (omp_get_level() != 0) {
        result = {};
        ArrayRequire(omp_get_num_threads() <= 1 ||
                         backend.concurrent_calls == BlasSupport::kSupported,
                     ArrayErrorCode::kBackend);
      }
    }
#endif
    result.Validate(backend, budget);
    return result;
  }
};

constexpr ThreadingPlan ThreadingFor(const ExecutionPolicy& policy) {
  ArrayRequire(
      policy.max_threads > 0 && policy.mode <= ExecutionMode::kInnerBlas,
      ArrayErrorCode::kThread);
  return {policy.mode == ExecutionMode::kOuterParallel ? policy.max_threads : 1,
          policy.mode == ExecutionMode::kInnerBlas ? policy.max_threads : 1};
}
// With outer parallelism available the contraction planner may still
// choose a single threaded GEMM team over several independent products.
constexpr EinsumExecutionPolicy EinsumPolicyFor(const ExecutionPolicy& policy) {
  (void)ThreadingFor(policy);
  return {policy.max_threads,
          policy.mode == ExecutionMode::kSerial      ? EinsumThreading::kSerial
          : policy.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                     : EinsumThreading::kAuto,
          policy.blas};
}
constexpr ThreadingPlan ThreadingFor(EinsumSchedule schedule) {
  ArrayRequire(schedule.threading >= EinsumThreading::kSerial &&
                   schedule.threading <= EinsumThreading::kGemm &&
                   schedule.threads > 0,
               ArrayErrorCode::kThread);
  return {schedule.threading == EinsumThreading::kBatch ? schedule.threads : 1,
          schedule.threading == EinsumThreading::kBatch ? 1 : schedule.threads};
}

}  // namespace autoqc

#endif  // AUTOQC_UTILS_THREADING_HPP
