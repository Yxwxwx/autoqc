#ifndef AUTOQC_UTILS_THREADING_HPP
#define AUTOQC_UTILS_THREADING_HPP

#include <cstddef>
#include <cstdint>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace autoqc {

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
};
struct EinsumSchedule {
  EinsumThreading threading = EinsumThreading::kSerial;
  int threads = 1;
};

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

  ThreadingPlan ForCurrentTeam(const BlasCapabilities& backend,
                               int budget) const {
    ArrayRequire(budget > 0 && outer_threads > 0 && blas_threads > 0 &&
                     outer_threads <= budget / blas_threads,
                 ArrayErrorCode::kThread);
    auto result = *this;
#ifdef _OPENMP
    // An existing team owns the budget, including serialized OMP regions.
    if (omp_get_level() != 0) {
      result = {};
      ArrayRequire(omp_get_num_threads() <= 1 ||
                       backend.concurrent_calls == BlasSupport::kSupported,
                   ArrayErrorCode::kBackend);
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
