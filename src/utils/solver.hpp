#ifndef AUTOQC_UTILS_SOLVER_HPP
#define AUTOQC_UTILS_SOLVER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/resources.hpp"
#include "utils/simd.hpp"
#include "utils/timer.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace autoqc {

enum class SolverStatus : std::uint8_t {
  kConverged,
  kPartial,
  kIterationLimit,
  kMatvecLimit,
  kStagnation,
  kBreakdown,
  kInvalidAssumption,
  kNonfinite,
  kOperatorFailure,
  kPreconditionerFailure,
  kBackendFailure,
  kUserStop,
  kRestartCapacity,
  kImageCapacity,
  kTrialCapacity
};
enum class SolverResidualKind : std::uint8_t {
  kEuclidean,
  kPreconditioned,
  kProjected
};

struct SolverWorkCounts {
  std::size_t a_calls = 0, a_vectors = 0, p_calls = 0, p_vectors = 0;
  std::size_t b_calls = 0, b_vectors = 0, adjoint_calls = 0;
  std::size_t reductions = 0, norms = 0, verification_vectors = 0;
  std::size_t denominator_corrections = 0;
};

template <class Space, class Vector>
double SolverNorm(const Space& space, Vector vector,
                  SolverWorkCounts* counts = nullptr) {
  if (counts) {
    ++counts->norms;
    ++counts->reductions;
  }
  return space.Norm(vector);
}

template <class Space, class Vector>
bool SolverFiniteNorm(const Space& space, const Vector& vector) {
  return std::isfinite(space.Norm(vector));
}

#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
template <class T, class C, class U, std::size_t rank>
  requires(std::same_as<T, double> || std::same_as<T, std::complex<double>>)
bool SolverFiniteNorm(const NDArraySpace<T, C>& space,
                      NDArray<U, rank> vector) {
  using V = SimdBatch<double>;
  if (vector.Size() >= V::size && vector.IsContiguous()) {
    space.Validate(vector);
    const auto n =
        ArrayMultiply(vector.Size(), std::same_as<T, double> ? 1UZ : 2UZ);
    // ||x||_2 <= n max |x_i|. Keep the scaled norm for possible overflow.
    const auto* x = reinterpret_cast<const double*>(vector.data());
    const auto limit = std::numeric_limits<double>::max() / as<double>(n);
    auto valid = xsimd::abs(V::load_unaligned(x)) <= V(limit);
    auto i = V::size;
    for (; i + V::size <= n; i += V::size) {
      valid &= xsimd::abs(V::load_unaligned(x + i)) <= V(limit);
    }
    if (xsimd::all(valid) && std::all_of(x + i, x + n, [&](double v) {
          return std::abs(v) <= limit;
        })) {
      return true;
    }
  }
  return std::isfinite(space.Norm(vector));
}
#endif

struct SolverExecutionPolicy {
  int max_threads = 1;
  BlasCapabilities blas = ConfiguredBlasCapabilities();
};
constexpr int SolverThreads(SolverExecutionPolicy policy) {
  ArrayRequire(policy.max_threads > 0, ArrayErrorCode::kThread);
  ArrayRequire(BlasCapabilitiesCompatible(policy.blas),
               ArrayErrorCode::kBackend);
  int threads = policy.max_threads;
#if defined(_OPENMP)
  if !consteval {
    if (omp_get_level() > 0) {
      threads = 1;
      ArrayRequire(omp_get_num_threads() == 1 ||
                       policy.blas.concurrent_calls == BlasSupport::kSupported,
                   ArrayErrorCode::kBackend);
    }
  }
#endif
  ArrayRequire(policy.blas.SupportsThreads(threads), ArrayErrorCode::kBackend);
  return threads;
}

struct SolverTolerance {
  double absolute = 1e-12, relative = 1e-10;
  constexpr void Validate() const {
    ArrayRequire(std::isfinite(absolute) && absolute >= 0 &&
                     std::isfinite(relative) && relative >= 0,
                 ArrayErrorCode::kNumeric);
  }
  double Threshold(double scale) const {
    return std::max(absolute, relative * scale);
  }
};

struct SolverTimings {
  double action = 0, preconditioner = 0, orthogonalization = 0;
  double projection = 0, small_matrix = 0, restart = 0, verification = 0;
};
// Optional instrumentation only; disabled solves do not read a clock.
class SolverTimingScope {
 public:
  explicit SolverTimingScope(double* accumulation)
      : accumulation_(accumulation) {
    if (accumulation_) {
      timer_.emplace();
    }
  }
  ~SolverTimingScope() {
    if (accumulation_) {
      *accumulation_ += timer_->Elapsed().wall;
    }
  }
  SolverTimingScope(const SolverTimingScope&) = delete;
  SolverTimingScope& operator=(const SolverTimingScope&) = delete;

 private:
  double* accumulation_;
  std::optional<Timer<>> timer_;
};

// Residuals refer to the returned iterate only when final_verified is true.
struct SolverReport {
  SolverStatus status = SolverStatus::kIterationLimit;
  SolverWorkCounts work;
  SolverTimings timings;
  bool profile = false;
  std::size_t iterations = 0, restarts = 0;
  std::size_t backing_bytes = 0, result_bytes = 0, metadata_bytes = 0,
              capacity = 0;
  std::size_t scratch_read_bytes = 0, scratch_written_bytes = 0;
  std::size_t scratch_external_bytes = 0;
  std::size_t scratch_rhs_read_bytes = 0, scratch_rhs_written_bytes = 0;
  std::size_t scratch_solution_read_bytes = 0,
              scratch_solution_written_bytes = 0;
  std::size_t last_verified_iteration = 0;
  double initial_residual = std::numeric_limits<double>::quiet_NaN();
  double true_residual = std::numeric_limits<double>::quiet_NaN();
  double estimated_residual = std::numeric_limits<double>::quiet_NaN();
  double last_verified_residual = std::numeric_limits<double>::quiet_NaN();
  double tolerance_scale = 0, threshold = 0;
  SolverResidualKind estimated_kind = SolverResidualKind::kProjected;
  bool final_verified = false, output_valid = true;
  void InvalidateResidual() {
    final_verified = false;
    true_residual = std::numeric_limits<double>::quiet_NaN();
  }
  void Verify(double residual) {
    final_verified = true;
    true_residual = last_verified_residual = residual;
    last_verified_iteration = iterations;
  }
};

struct SolverSnapshot {
  const SolverReport& report;
};
struct SolverContinue {
  bool operator()(SolverSnapshot) const {
    return true;
  }
};

template <class T>
bool SolverFinite(T value) {
  return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
}
template <class T>
T SolverConjugate(T value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return value;
  } else {
    return std::conj(value);
  }
}
// A finite probe can diagnose a violation, never prove global self-adjointness.
template <class T>
bool SolverReal(T value, double scale, double& real,
                double tolerance = 128 *
                                   std::numeric_limits<double>::epsilon()) {
  real = std::real(value);
  return SolverFinite(value) && std::abs(std::imag(value)) <=
                                    tolerance * std::max(scale, std::abs(real));
}

// void means success; bool permits failure without exceptions or allocations.
template <class F, class... Args>
bool SolverInvoke(F&& function, Args&&... args) {
  if constexpr (std::is_void_v<std::invoke_result_t<F, Args...>>) {
    std::invoke(std::forward<F>(function), std::forward<Args>(args)...);
    return true;
  } else {
    static_assert(std::same_as<std::invoke_result_t<F, Args...>, bool>);
    return std::invoke(std::forward<F>(function), std::forward<Args>(args)...);
  }
}

template <class Space, class F>
void SolverLocalPhase(const Space& space, F&& work) {
  if constexpr (requires { space.LocalPhase(std::forward<F>(work)); }) {
    space.LocalPhase(std::forward<F>(work));
  } else {
    work();
  }
}

// A collective callback must already coordinate its own internal stages.
// This check joins the return/exception paths before the next solver phase.
template <class Space, class F>
bool SolverCallback(const Space& space, F&& callback) {
  bool success = false;
  try {
    success = SolverInvoke(std::forward<F>(callback));
  } catch (...) {
    success = false;
  }
  if constexpr (requires { space.SolverAllTrue(success); }) {
    return space.SolverAllTrue(success);
  }
  return success;
}

struct SolverStep {
  std::size_t iteration = 0;
  double shift = 0;
  std::size_t* denominator_corrections = nullptr;
};
struct IdentityPreconditioner {
  template <class Space, class X, class Y>
  void operator()(const Space& space, X x, Y y, SolverStep) const {
    space.Copy(x, y);
  }
};

template <class Space, class Operator, class X, class Y>
bool SolverApply(const Space& space, Operator& op, X x, Y y,
                 SolverReport& report, std::size_t max_matvecs,
                 bool verification = false) {
  const SolverTimingScope timing(
      report.profile && !verification ? &report.timings.action : nullptr);
  if (report.work.a_vectors >= max_matvecs) {
    report.status = SolverStatus::kMatvecLimit;
    return false;
  }
  ++report.work.a_calls;
  ++report.work.a_vectors;
  report.work.verification_vectors += verification ? 1 : 0;
  if (!SolverCallback(space,
                      [&] { return SolverInvoke(op, space.ReadOnly(x), y); })) {
    report.status = SolverStatus::kOperatorFailure;
    return false;
  }
  return true;
}
template <class Space, class P, class X, class Y>
bool SolverPrecondition(const Space& space, P& preconditioner, X x, Y y,
                        SolverStep step, SolverReport& report) {
  const SolverTimingScope timing(report.profile ? &report.timings.preconditioner
                                                : nullptr);
  ++report.work.p_calls;
  ++report.work.p_vectors;
  step.denominator_corrections = &report.work.denominator_corrections;
  const auto success = SolverCallback(space, [&] {
    if constexpr (requires {
                    preconditioner(space, space.ReadOnly(x), y, step);
                  }) {
      return SolverInvoke(preconditioner, space, space.ReadOnly(x), y, step);
    } else {
      return SolverInvoke(preconditioner, space.ReadOnly(x), y, step);
    }
  });
  try {
    if (success) {
      if (!std::isfinite(SolverNorm(space, y, &report.work))) {
        report.status = SolverStatus::kNonfinite;
        return false;
      }
      return true;
    }
  } catch (...) {
    report.status = SolverStatus::kPreconditionerFailure;
    return false;
  }
  report.status = SolverStatus::kPreconditionerFailure;
  return false;
}

// Only explicitly named ApplyBlock is a block capability. Generic lambdas use
// the allocation-free column fallback and cannot accidentally claim batching.
template <class Space, class Operator, class X, class Y>
bool SolverApplyBlock(const Space& space, Operator& op, X x, Y y,
                      SolverReport& report, std::size_t max_matvecs,
                      bool verification = false) {
  const SolverTimingScope timing(
      report.profile && !verification ? &report.timings.action : nullptr);
  const auto columns = space.Columns(x);
  ArrayRequire(columns == space.Columns(y));
  if (!columns) {
    return true;
  }
  if (report.work.a_vectors > max_matvecs ||
      columns > max_matvecs - report.work.a_vectors) {
    report.status = SolverStatus::kMatvecLimit;
    return false;
  }
  if constexpr (requires { op.ApplyBlock(space.ReadOnly(x), y); }) {
    ++report.work.a_calls;
    report.work.a_vectors += columns;
    report.work.verification_vectors += verification ? columns : 0;
    if (!SolverCallback(space, [&] {
          if constexpr (requires {
                          op.ApplyVerificationBlock(space.ReadOnly(x), y);
                        }) {
            if (verification) {
              return SolverInvoke([&] {
                return op.ApplyVerificationBlock(space.ReadOnly(x), y);
              });
            }
          }
          return SolverInvoke(
              [&] { return op.ApplyBlock(space.ReadOnly(x), y); });
        })) {
      report.status = SolverStatus::kOperatorFailure;
      return false;
    }
  } else {
    for (std::size_t j = 0; j < columns; ++j) {
      ++report.work.a_calls;
      ++report.work.a_vectors;
      report.work.verification_vectors += verification ? 1 : 0;
      if (!SolverCallback(space, [&] {
            return SolverInvoke(op, space.ReadOnly(space.Column(x, j)),
                                space.Column(y, j));
          })) {
        report.status = SolverStatus::kOperatorFailure;
        return false;
      }
    }
  }
  return true;
}

// Seven typed slots, one solve phase. Counts include all simultaneously live
// vectors, small matrices, mappings and LAPACK work; no per-iteration growth.
template <class Space>
class SolverWorkspacePlan {
 public:
  using Storage = typename Space::StorageScalar;
  using Scalar = typename Space::Scalar;
  static constexpr SolverWorkspacePlan Prepare(
      const Space& space, std::size_t vectors, std::size_t coefficients,
      std::size_t real = 0, std::size_t integer = 0,
      LapackWorkspaceSize lapack = {}, std::size_t limit = kMaxAllocation) {
    ArrayRequire(lapack.info == 0, ArrayErrorCode::kBackend);
    const std::array requests{
        ModuleMemorySlot::For<Storage>(space.StorageElements(vectors), 0, 1,
                                       MemoryPurpose::kPhase),
        ModuleMemorySlot::For<Scalar>(coefficients, 0, 1,
                                      MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(real, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(integer, 0, 1, MemoryPurpose::kControl),
        ModuleMemorySlot::For<Scalar>(lapack.scalar, 0, 1,
                                      MemoryPurpose::kPhase),
        ModuleMemorySlot::For<double>(lapack.real, 0, 1, MemoryPurpose::kPhase),
        ModuleMemorySlot::For<int>(lapack.integer, 0, 1,
                                   MemoryPurpose::kPhase)};
    return {ModuleMemoryPlan<7>::Prepare(requests, false, limit), vectors};
  }
  constexpr const ModuleMemoryPlan<7>& Memory() const {
    return memory_;
  }
  constexpr std::size_t Bytes() const {
    return memory_.Bytes();
  }
  constexpr std::size_t Vectors() const {
    return vectors_;
  }
  MemoryResult<Buffer<std::byte>> Allocate(Allocator allocator) const {
    return memory_.Allocate(allocator);
  }

 private:
  constexpr SolverWorkspacePlan(ModuleMemoryPlan<7> memory, std::size_t vectors)
      : memory_(memory), vectors_(vectors) {}
  ModuleMemoryPlan<7> memory_;
  std::size_t vectors_;
};

template <class Space>
class SolverWorkspace {
 public:
  using Scalar = typename Space::Scalar;
  SolverWorkspace(const SolverWorkspacePlan<Space>& plan, const Space& space,
                  std::span<std::byte> storage)
      : plan_(plan),
        space_(space),
        resources_(plan.Memory(), storage),
        storage_(storage.first(plan.Bytes())) {
    ArrayRequire(plan.Memory().Slot(0).bytes ==
                     ArrayMultiply(space.StorageElements(plan.Vectors()),
                                   sizeof(typename Space::StorageScalar)),
                 ArrayErrorCode::kShape);
    for (const auto& region :
         {std::pair<const void*, std::size_t>{&plan, sizeof(plan)},
          {&space, sizeof(space)}}) {
      ArrayRequire(!ArrayRangesOverlap(storage_.data(), storage_.size(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
    resources_.BeginPhase(0);
  }
  SolverWorkspace(SolverWorkspacePlan<Space>&&, const Space&,
                  std::span<std::byte>) = delete;
  SolverWorkspace(const SolverWorkspacePlan<Space>&&, const Space&,
                  std::span<std::byte>) = delete;
  SolverWorkspace(const SolverWorkspacePlan<Space>&, const Space&&,
                  std::span<std::byte>) = delete;
  // Distributed preparation is separate so callers can coordinate backing
  // allocation and ModuleResources construction before any GA collective.
  void PrepareVectorBank(Allocator allocator, std::size_t metadata_limit)
    requires requires { typename Space::WorkspaceBank; }
  {
    std::span<typename Space::StorageScalar> storage;
    SolverLocalPhase(space_, [&] {
      ArrayRequire(!bank_, ArrayErrorCode::kLayout);
      storage = resources_.template Get<typename Space::StorageScalar>(0);
    });
    bank_.emplace(
        space_.BorrowBank(storage, plan_.Vectors(), allocator, metadata_limit));
  }
  auto Vectors() const {
    if constexpr (requires { typename Space::WorkspaceBank; }) {
      ArrayRequire(bank_.has_value(), ArrayErrorCode::kWorkspace);
      return space_.Bind(*bank_);
    } else {
      return space_.Bind(
          resources_.template Get<typename Space::StorageScalar>(0),
          plan_.Vectors());
    }
  }
  std::span<Scalar> Small() const {
    return resources_.template Get<Scalar>(1);
  }
  std::span<double> Real() const {
    return resources_.template Get<double>(2);
  }
  std::span<int> Integer() const {
    return resources_.template Get<int>(3);
  }
  LapackWorkspace<Scalar> Lapack() const {
    return {resources_.template Get<Scalar>(4),
            resources_.template Get<double>(5),
            resources_.template Get<int>(6)};
  }
  const SolverWorkspacePlan<Space>& Plan() const {
    return plan_;
  }
  std::span<const std::byte> Backing() const {
    return storage_;
  }
  template <class... Views>
  void CheckDisjoint(const Views&... views) const {
    (space_.CheckStorage(storage_, views), ...);
  }

 private:
  struct NoBank {};
  static auto BankStorage() {
    if constexpr (requires { typename Space::WorkspaceBank; }) {
      return std::optional<typename Space::WorkspaceBank>{};
    } else {
      return NoBank{};
    }
  }
  const SolverWorkspacePlan<Space>& plan_;
  const Space& space_;
  ModuleResources<7> resources_;
  std::span<std::byte> storage_;
  [[no_unique_address]] mutable decltype(BankStorage()) bank_{};
};

template <class P, class Space, class Output>
void ValidateSolverPreconditioner(const P& preconditioner, const Space& space,
                                  Output output,
                                  const SolverWorkspace<Space>& workspace) {
  if constexpr (requires {
                  preconditioner.Validate(space, output, workspace.Backing());
                }) {
    preconditioner.Validate(space, output, workspace.Backing());
  }
}

template <AllocatorElement T>
Buffer<T> AllocateSolverBuffer(Allocator allocator, std::size_t count) {
  auto memory = Buffer<T>::Create(allocator, count);
  if (!memory) {
    throw std::bad_alloc();
  }
  return std::move(memory.Value());
}

template <LapackScalar T>
class LinearSolverResult {
 public:
  LinearSolverResult(DefaultResourceLease lease, std::size_t n)
      : lease_(std::move(lease)),
        values_(AllocateSolverBuffer<T>(lease_->GetAllocator(), n)) {}
  ~LinearSolverResult() = default;
  LinearSolverResult(const LinearSolverResult&) = delete;
  LinearSolverResult& operator=(const LinearSolverResult&) = delete;
  LinearSolverResult(LinearSolverResult&&) noexcept = default;
  // Default memberwise assignment would release the old lease before buffers.
  LinearSolverResult& operator=(LinearSolverResult&&) = delete;
  NDArray<T, 1> Solution() {
    return {values_.Span(), {values_.Size()}};
  }
  NDArray<const T, 1> Solution() const {
    return {values_.Span(), {values_.Size()}};
  }
  const DefaultResourceLease& Resources() const {
    return lease_;
  }
  SolverReport report;

 private:
  DefaultResourceLease lease_;
  Buffer<T> values_;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_SOLVER_HPP
