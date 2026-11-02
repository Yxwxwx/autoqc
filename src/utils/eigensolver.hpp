#ifndef AUTOQC_UTILS_EIGENSOLVER_HPP
#define AUTOQC_UTILS_EIGENSOLVER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct EigenSolverOptions {
  std::size_t nroots = 1, block_size = 2, max_subspace = 32, restart_keep = 8;
  std::size_t max_iterations = 500, max_matvecs = 4000;
  SolverTolerance tolerance;
  OrthogonalizationOptions orthogonalization;
  SolverExecutionPolicy execution;
  bool profile = false;
  double hermitian_relative = 512 * std::numeric_limits<double>::epsilon();
  void Validate(std::size_t n) const {
    tolerance.Validate();
    orthogonalization.Validate();
    (void)SolverThreads(execution);
    ArrayRequire(nroots <= n && (max_subspace > 0 || nroots == 0) &&
                 block_size > 0);
    const auto capacity = std::min(n, max_subspace);
    ArrayRequire(nroots <= capacity && restart_keep >= nroots &&
                 (capacity == n || restart_keep < capacity));
    ArrayRequire(std::isfinite(hermitian_relative) && hermitian_relative >= 0,
                 ArrayErrorCode::kNumeric);
  }
};
// Trivial caller-owned metadata, so Buffer<EigenRootReport> has explicit
// origin.
struct EigenRootReport {
  double value, residual, scale, threshold;
  SolverStatus status;
  bool verified;
};
struct EigenSolverReport {
  SolverReport solve;
  SolverStatus termination = SolverStatus::kIterationLimit;
  std::size_t available_roots = 0, converged_roots = 0;
  double hermitian_defect = 0;
  int backend_info = 0;
  bool single_start_multiplicity_limited = false;
};

template <class Space>
auto EigenWorkspace(const Space& space, const EigenSolverOptions& options = {},
                    std::size_t limit = kMaxAllocation, bool optimal = true) {
  options.Validate(space.Dimension());
  const auto m = std::min(space.Dimension(), options.max_subspace);
  const auto keep = std::min(m, options.restart_keep);
  const auto vectors =
      ArraySizeAdd(ArraySizeAdd(ArrayMultiply(2, m), ArrayMultiply(2, keep)),
                   ArraySizeAdd(ArrayMultiply(3, options.nroots), 1));
  return SolverWorkspacePlan<Space>::Prepare(
      space, vectors,
      ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(m, m)), ArrayMultiply(5, m)),
      m, m, EighWorkspace<typename Space::Scalar>(m, optimal), limit);
}

// Shared Rayleigh-Ritz engine. Lanczos uses the OUTSIDE residual of the last
// Arnoldi column across restart; V and AV are both rotated, retaining the
// rank-1 residual coupling. It never restarts an unrelated three-term
// recurrence.
template <bool lanczos, class Space, class Operator, class P, class Initial,
          class Output, class Monitor = SolverContinue>
EigenSolverReport HermitianEigenInto(const Space& space, Operator&& op,
                                     P&& preconditioner, Initial initial,
                                     std::span<double> values, Output output,
                                     std::span<EigenRootReport> roots,
                                     const EigenSolverOptions& options,
                                     SolverWorkspace<Space>& workspace,
                                     Monitor monitor = {}) {
  using Scalar = typename Space::Scalar;
  options.Validate(space.Dimension());
  space.ValidateBlock(initial);
  space.ValidateBlock(output);
  const auto n = space.Dimension(), m = std::min(n, options.max_subspace);
  const auto keep_capacity = std::min(m, options.restart_keep),
             nr = options.nroots;
  const auto initial_columns = space.Columns(initial);
  ArrayRequire(initial_columns <= m && space.Columns(output) == nr &&
               values.size() >= nr && roots.size() >= nr);
  if constexpr (lanczos) {
    ArrayRequire(initial_columns == 1 || nr == 0);
  }
  ArrayRequire(!space.Overlaps(initial, output), ArrayErrorCode::kAliasing);
  const auto value_bytes = std::as_writable_bytes(values);
  const auto root_bytes = std::as_writable_bytes(roots);
  ArrayRequire(!ArrayRangesOverlap(value_bytes.data(), value_bytes.size(),
                                   root_bytes.data(), root_bytes.size()),
               ArrayErrorCode::kAliasing);
  for (auto bytes : {value_bytes, root_bytes}) {
    space.CheckStorage(bytes, initial);
    space.CheckStorage(bytes, output);
  }
  workspace.CheckDisjoint(initial, output);
  const auto needed = EigenWorkspace(space, options, kMaxAllocation, false);
  ArrayRequire(workspace.Plan().Vectors() >= needed.Vectors() &&
                   workspace.Small().size() >=
                       needed.Memory().Slot(1).bytes / sizeof(Scalar) &&
                   workspace.Real().size() >= m &&
                   workspace.Integer().size() >= m,
               ArrayErrorCode::kWorkspace);
  ArrayLapackSpace(workspace.Lapack(), EighWorkspace<Scalar>(m, false));
  // Small caller outputs cannot alias any workspace slot, including LAPACK.
  const auto check_small = [&](auto span) {
    const auto bytes = std::as_bytes(span);
    for (auto other :
         {std::as_bytes(workspace.Small()), std::as_bytes(workspace.Real()),
          std::as_bytes(workspace.Integer()),
          std::as_bytes(workspace.Lapack().scalar),
          std::as_bytes(workspace.Lapack().real),
          std::as_bytes(workspace.Lapack().integer)}) {
      ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size(), other.data(),
                                       other.size()),
                   ArrayErrorCode::kAliasing);
    }
    space.CheckStorage(std::span<std::byte>(
                           const_cast<std::byte*>(bytes.data()), bytes.size()),
                       workspace.Vectors());
  };
  check_small(values);
  check_small(roots);
  const BlasThreadScope threads(SolverThreads(options.execution));
  ValidateSolverPreconditioner(preconditioner, space, output, workspace);
  EigenSolverReport result;
  auto& report = result.solve;
  report.profile = options.profile;
  result.single_start_multiplicity_limited = lanczos;
  report.backing_bytes = workspace.Plan().Bytes();
  report.metadata_bytes = sizeof(workspace) + sizeof(workspace.Plan());
  report.capacity = m;
  report.output_valid = nr == 0;
  if (!nr) {
    report.initial_residual = 0;
    report.Verify(0);
    report.status = SolverStatus::kConverged;
    result.termination = report.status;
    return result;
  }
  for (auto& root : roots.first(nr)) {
    root = {std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN(),
            0,
            0,
            SolverStatus::kPartial,
            false};
  }
  const auto all = workspace.Vectors();
  auto v = space.Slice(all, 0, m), av = space.Slice(all, m, m);
  auto saved_v = space.Slice(all, 2 * m, keep_capacity);
  auto saved_av = space.Slice(all, 2 * m + keep_capacity, keep_capacity);
  const auto base = 2 * m + 2 * keep_capacity;
  auto x = space.Slice(all, base, nr), ax = space.Slice(all, base + nr, nr);
  auto residual = space.Slice(all, base + 2 * nr, nr);
  auto outside = space.Column(all, base + 3 * nr);
  auto small = workspace.Small();
  auto full_h = ArrayColumnMatrix(small.first(m * m), m, m);
  auto full_c = ArrayColumnMatrix(small.subspan(m * m, m * m), m, m);
  auto coefficients = small.subspan(2 * m * m, m),
       temporary = small.subspan(2 * m * m + m, m);
  auto init_scratch = small.subspan(2 * m * m, 3 * m);
  const auto small_view = [&](auto matrix, std::size_t rows,
                              std::size_t columns) {
    return NDArray<Scalar, 2>(matrix.Storage(), {rows, columns},
                              {1, std::ptrdiff_t(m)});
  };
  std::size_t active = 0;
  const auto finish = [&](SolverStatus reason) {
    result.termination = reason;
    result.converged_roots = 0;
    bool all_verified = result.available_roots == nr;
    const bool may_verify = reason == SolverStatus::kIterationLimit ||
                            reason == SolverStatus::kBreakdown ||
                            reason == SolverStatus::kStagnation;
    if (!may_verify) {
      for (const auto& root : roots.first(result.available_roots)) {
        result.converged_roots +=
            root.verified && root.status == SolverStatus::kConverged;
      }
      report.InvalidateResidual();
      report.status = result.converged_roots ? SolverStatus::kPartial : reason;
      return result;
    }
    double largest_residual = 0;
    {
      const SolverTimingScope timing(
          report.profile ? &report.timings.verification : nullptr);
      for (std::size_t i = 0; i < result.available_roots; ++i) {
        auto ri = space.Column(residual, i), axi = space.Column(ax, i);
        if (!SolverApply(space, op, space.Column(x, i), axi, report,
                         options.max_matvecs, true)) {
          all_verified = false;
          result.termination = report.status;
          break;
        }
        space.Copy(axi, ri);
        space.Axpy(Scalar(-values[i]), space.Column(x, i), ri);
        const auto rho = SolverNorm(space, ri, &report.work);
        const auto scale =
            std::max(SolverNorm(space, axi, &report.work),
                     std::abs(values[i]) *
                         SolverNorm(space, space.Column(x, i), &report.work));
        if (!std::isfinite(rho) || !std::isfinite(scale)) {
          all_verified = false;
          result.termination = SolverStatus::kNonfinite;
          break;
        }
        roots[i] = {values[i],
                    rho,
                    scale,
                    options.tolerance.Threshold(scale),
                    rho <= options.tolerance.Threshold(scale)
                        ? SolverStatus::kConverged
                        : reason,
                    true};
        result.converged_roots += roots[i].status == SolverStatus::kConverged;
        largest_residual = std::max(largest_residual, rho);
      }
    }
    if (all_verified) {
      report.Verify(largest_residual);
    } else {
      report.InvalidateResidual();
    }
    if (result.converged_roots == nr && all_verified) {
      report.status = SolverStatus::kConverged;
      result.termination = report.status;
    } else {
      report.status =
          result.converged_roots ? SolverStatus::kPartial : result.termination;
    }
    return result;
  };
  if (!initial_columns) {
    return finish(SolverStatus::kBreakdown);
  }
  space.Copy(initial, space.Slice(v, 0, initial_columns));
  NDArray<Scalar, 2> empty_projection({}, {0, initial_columns});
  const auto orth = [&] {
    const SolverTimingScope timing(
        report.profile ? &report.timings.orthogonalization : nullptr);
    return OrthogonalizeBlockInto(
        space, space.Slice(v, 0, 0), space.Slice(v, 0, initial_columns),
        empty_projection, small_view(full_h, initial_columns, initial_columns),
        workspace.Integer(), init_scratch, options.orthogonalization,
        &report.work);
  }();
  if (orth.status != SolverStatus::kConverged) {
    return finish(orth.status);
  }
  active = orth.rank;
  if (!active) {
    return finish(SolverStatus::kBreakdown);
  }
  if (!SolverApplyBlock(space, op, space.Slice(v, 0, active),
                        space.Slice(av, 0, active), report,
                        options.max_matvecs)) {
    return finish(report.status);
  }
  while (report.iterations < options.max_iterations) {
    if (!monitor(SolverSnapshot{report})) {
      return finish(SolverStatus::kUserStop);
    }
    auto h = small_view(full_h, active, active),
         c = small_view(full_c, active, active);
    {
      const SolverTimingScope timing(report.profile ? &report.timings.projection
                                                    : nullptr);
      space.GramInto(space.Slice(v, 0, active), space.Slice(av, 0, active), h);
    }
    ++report.work.reductions;
    const auto check = CheckSolverHermitian(h);
    result.hermitian_defect = std::max(result.hermitian_defect, check.defect);
    if (!check.finite) {
      return finish(SolverStatus::kNonfinite);
    }
    if (check.defect > options.hermitian_relative * check.scale) {
      return finish(SolverStatus::kInvalidAssumption);
    }
    // Only after the defect test, remove roundoff asymmetry explicitly.
    for (std::size_t i = 0; i < active; ++i) {
      h.At({i, i}) = Scalar(std::real(h.At({i, i})));
      for (std::size_t j = 0; j < i; ++j) {
        const auto average =
            Scalar(.5) * (h.At({i, j}) + SolverConjugate(h.At({j, i})));
        h.At({i, j}) = average;
        h.At({j, i}) = SolverConjugate(average);
      }
    }
    auto theta = NDArray<double, 1>(workspace.Real().first(active), {active});
    int info = 0;
    {
      const SolverTimingScope timing(
          report.profile ? &report.timings.small_matrix : nullptr);
      info = EighInto(h, theta, c, workspace.Lapack());
    }
    if (info) {
      result.backend_info = info;
      return finish(SolverStatus::kBackendFailure);
    }
    const auto wanted = std::min(nr, active);
    auto selected = small_view(full_c, active, wanted);
    // Candidate generation may fail before values/vectors form a consistent
    // returned pair. Such a failure explicitly invalidates the outputs.
    report.output_valid = false;
    result.available_roots = 0;
    {
      const SolverTimingScope timing(report.profile ? &report.timings.projection
                                                    : nullptr);
      space.CombineInto(space.Slice(v, 0, active), selected,
                        space.Slice(x, 0, wanted));
      space.CombineInto(space.Slice(av, 0, active), selected,
                        space.Slice(ax, 0, wanted));
    }
    report.InvalidateResidual();
    report.estimated_residual = 0;
    bool ready = wanted == nr;
    for (std::size_t i = 0; i < wanted; ++i) {
      auto ri = space.Column(residual, i);
      values[i] = theta.At({i});
      space.Copy(space.Column(ax, i), ri);
      space.Axpy(Scalar(-values[i]), space.Column(x, i), ri);
      const auto rho = SolverNorm(space, ri, &report.work),
                 scale = std::max(
                     SolverNorm(space, space.Column(ax, i), &report.work),
                     std::abs(values[i]) *
                         SolverNorm(space, space.Column(x, i), &report.work));
      if (!std::isfinite(rho) || !std::isfinite(scale)) {
        return finish(SolverStatus::kNonfinite);
      }
      roots[i] = {values[i],
                  std::numeric_limits<double>::quiet_NaN(),
                  scale,
                  options.tolerance.Threshold(scale),
                  SolverStatus::kPartial,
                  false};
      ready &= rho <= roots[i].threshold;
      report.estimated_residual = std::max(report.estimated_residual, rho);
    }
    space.Copy(space.Slice(x, 0, wanted), space.Slice(output, 0, wanted));
    result.available_roots = wanted;
    report.output_valid = true;
    ++report.iterations;
    if (!std::isfinite(report.initial_residual)) {
      report.initial_residual = report.estimated_residual;
    }
    if (ready) {
      const auto verified = finish(SolverStatus::kIterationLimit);
      if (verified.solve.status == SolverStatus::kConverged ||
          verified.termination == SolverStatus::kMatvecLimit ||
          verified.termination == SolverStatus::kOperatorFailure ||
          verified.termination == SolverStatus::kNonfinite) {
        return verified;
      }
      // A false cached-convergence candidate continues with fresh residuals.
    }
    if (active == n || report.iterations == options.max_iterations) {
      return finish(SolverStatus::kIterationLimit);
    }
    if constexpr (lanczos) {
      space.Copy(space.Column(av, active - 1), outside);
      const auto one = [&] {
        const SolverTimingScope timing(
            report.profile ? &report.timings.orthogonalization : nullptr);
        return OrthogonalizeVectorInto(space, space.Slice(v, 0, active),
                                       outside, coefficients, temporary,
                                       options.orthogonalization, &report.work);
      }();
      if (one.status != SolverStatus::kConverged) {
        return finish(one.status);
      }
      if (!one.rank) {
        return finish(SolverStatus::kBreakdown);
      }
    }
    if (active == m) {
      const SolverTimingScope timing(report.profile ? &report.timings.restart
                                                    : nullptr);
      const auto keep = std::min(active, keep_capacity);
      auto retained = small_view(full_c, active, keep);
      space.CombineInto(space.Slice(v, 0, active), retained,
                        space.Slice(saved_v, 0, keep));
      space.CombineInto(space.Slice(av, 0, active), retained,
                        space.Slice(saved_av, 0, keep));
      space.Copy(space.Slice(saved_v, 0, keep), space.Slice(v, 0, keep));
      space.Copy(space.Slice(saved_av, 0, keep), space.Slice(av, 0, keep));
      active = keep;
      ++report.restarts;
    }
    const auto old_active = active;
    if constexpr (lanczos) {
      space.Copy(outside, space.Column(v, active++));
    } else {
      for (std::size_t i = 0;
           i < wanted && active < m && active - old_active < options.block_size;
           ++i) {
        const auto rho =
            SolverNorm(space, space.Column(residual, i), &report.work);
        if (rho <= roots[i].threshold) {
          continue;
        }
        auto direction = space.Column(v, active);
        if (!SolverPrecondition(space, preconditioner,
                                space.Column(residual, i), direction,
                                {report.iterations, values[i]}, report)) {
          return finish(report.status);
        }
        space.Scale(Scalar{-1}, direction);
        const auto one = [&] {
          const SolverTimingScope timing(
              report.profile ? &report.timings.orthogonalization : nullptr);
          return OrthogonalizeVectorInto(
              space, space.Slice(v, 0, active), direction, coefficients,
              temporary, options.orthogonalization, &report.work);
        }();
        if (one.status != SolverStatus::kConverged) {
          return finish(one.status);
        }
        active += one.rank;
      }
    }
    if (active == old_active) {
      return finish(SolverStatus::kStagnation);
    }
    if (!SolverApplyBlock(space, op,
                          space.Slice(v, old_active, active - old_active),
                          space.Slice(av, old_active, active - old_active),
                          report, options.max_matvecs)) {
      return finish(report.status);
    }
  }
  return finish(SolverStatus::kIterationLimit);
}

template <class Space, class Operator, class P, class Initial, class Output,
          class Monitor = SolverContinue>
EigenSolverReport DavidsonInto(const Space& space, Operator&& op,
                               P&& preconditioner, Initial initial,
                               std::span<double> values, Output output,
                               std::span<EigenRootReport> roots,
                               const EigenSolverOptions& options,
                               SolverWorkspace<Space>& workspace,
                               Monitor monitor = {}) {
  return HermitianEigenInto<false>(
      space, std::forward<Operator>(op), std::forward<P>(preconditioner),
      initial, values, output, roots, options, workspace, std::move(monitor));
}
template <class Space, class Operator, class Initial, class Output,
          class Monitor = SolverContinue>
EigenSolverReport LanczosInto(const Space& space, Operator&& op,
                              Initial initial, std::span<double> values,
                              Output output, std::span<EigenRootReport> roots,
                              const EigenSolverOptions& options,
                              SolverWorkspace<Space>& workspace,
                              Monitor monitor = {}) {
  return HermitianEigenInto<true>(
      space, std::forward<Operator>(op), IdentityPreconditioner{}, initial,
      values, output, roots, options, workspace, std::move(monitor));
}

template <LapackScalar T>
class EigenSolverResult {
 public:
  EigenSolverResult(DefaultResourceLease lease, std::size_t n,
                    std::size_t roots)
      : lease_(std::move(lease)),
        dimension_(n),
        values_(AllocateSolverBuffer<double>(lease_->GetAllocator(), roots)),
        vectors_(AllocateSolverBuffer<T>(lease_->GetAllocator(),
                                         ArrayMultiply(n, roots))),
        roots_(AllocateSolverBuffer<EigenRootReport>(lease_->GetAllocator(),
                                                     roots)) {}
  ~EigenSolverResult() = default;
  EigenSolverResult(const EigenSolverResult&) = delete;
  EigenSolverResult& operator=(const EigenSolverResult&) = delete;
  EigenSolverResult(EigenSolverResult&&) noexcept = default;
  EigenSolverResult& operator=(EigenSolverResult&&) = delete;
  std::span<double> Values() {
    return values_.Span();
  }
  std::span<const double> Values() const {
    return values_.Span();
  }
  auto Vectors() {
    return NDArray<T, 2>(vectors_.Span(), {dimension_, values_.Size()},
                         ArrayOrder::kColumnMajor);
  }
  auto Vectors() const {
    return NDArray<const T, 2>(vectors_.Span(), {dimension_, values_.Size()},
                               ArrayOrder::kColumnMajor);
  }
  std::span<EigenRootReport> Roots() {
    return roots_.Span();
  }
  std::span<const EigenRootReport> Roots() const {
    return roots_.Span();
  }
  const DefaultResourceLease& Resources() const {
    return lease_;
  }
  EigenSolverReport report;

 private:
  DefaultResourceLease lease_;
  std::size_t dimension_;
  Buffer<double> values_;
  Buffer<T> vectors_;
  Buffer<EigenRootReport> roots_;
};
template <bool lanczos, class Operator, class Initial, class P, class Monitor>
auto SolveEigenAutomatically(Operator&& op, Initial initial,
                             const EigenSolverOptions& options,
                             P&& preconditioner, Monitor monitor) {
  using T = typename Initial::ValueType;
  ArrayRequire(initial.Rank() == 2);
  const NDArraySpace<T> space(initial.shape()[0]);
  const auto plan = EigenWorkspace(space, options);
  auto lease = AcquireDefaultResources();
  EigenSolverResult<T> result(lease, space.Dimension(), options.nroots);
  auto backing = plan.Allocate(lease->GetAllocator());
  if (!backing) {
    throw std::bad_alloc();
  }
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  result.report = HermitianEigenInto<lanczos>(
      space, std::forward<Operator>(op), std::forward<P>(preconditioner),
      space.ReadOnly(initial), result.Values(), result.Vectors(),
      result.Roots(), options, workspace, std::move(monitor));
  result.report.solve.result_bytes = ArraySizeAdd(
      ArrayMultiply(ArrayMultiply(space.Dimension(), options.nroots),
                    sizeof(T)),
      ArrayMultiply(options.nroots, sizeof(double) + sizeof(EigenRootReport)));
  return result;
}
template <class Operator, class Initial, class P = IdentityPreconditioner,
          class Monitor = SolverContinue>
auto Davidson(Operator&& op, Initial initial,
              const EigenSolverOptions& options = {}, P preconditioner = {},
              Monitor monitor = {}) {
  return SolveEigenAutomatically<false>(std::forward<Operator>(op), initial,
                                        options, std::move(preconditioner),
                                        std::move(monitor));
}
template <class Operator, class U, class Monitor = SolverContinue>
auto Lanczos(Operator&& op, NDArray<U, 1> initial,
             const EigenSolverOptions& options = {}, Monitor monitor = {}) {
  using T = typename NDArray<U, 1>::ValueType;
  const auto input = initial.AsConst();
  const auto block = NDArray<const T, 2>(input.Storage(), {input.Size(), 1},
                                         {input.strides()[0], 0},
                                         input.Origin(), input.IsConjugated());
  return SolveEigenAutomatically<true>(std::forward<Operator>(op), block,
                                       options, IdentityPreconditioner{},
                                       std::move(monitor));
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_EIGENSOLVER_HPP
