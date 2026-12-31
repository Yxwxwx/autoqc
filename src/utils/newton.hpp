#ifndef AUTOQC_UTILS_NEWTON_HPP
#define AUTOQC_UTILS_NEWTON_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/eigensolver.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct TrustRegionOptions {
  SolverTolerance tolerance;
  double radius_relative = 1e-10;
  std::size_t max_iterations = 128;
  constexpr void Validate() const {
    tolerance.Validate();
    ArrayRequire(std::isfinite(radius_relative) && radius_relative > 0 &&
                     radius_relative < 1,
                 ArrayErrorCode::kNumeric);
  }
};
struct TrustRegionStepReport {
  SolverStatus status = SolverStatus::kPartial;
  bool output_valid = false, boundary = false, hard_case = false;
  std::size_t iterations = 0;
  double shift = 0, norm = 0, predicted_reduction = 0;
  double stationarity_residual = 0, complementarity_residual = 0;
};

// Small projected problem in an orthonormal eigenbasis, d ascending. Reuse
// EighInto's spectrum across radius retries; no physical H callbacks here.
inline TrustRegionStepReport TrustRegionSpectralStepInto(
    std::span<const double> d, std::span<const double> gradient, double radius,
    std::span<double> output, std::span<double> scratch,
    const TrustRegionOptions& options = {}) {
  options.Validate();
  const auto n = d.size();
  ArrayRequire(gradient.size() == n && output.size() == n,
               ArrayErrorCode::kShape);
  ArrayRequire(scratch.size() >= n, ArrayErrorCode::kWorkspace);
  ArrayRequire(std::isfinite(radius) && radius > 0, ArrayErrorCode::kNumeric);
  const std::array<const void*, 4> pointers{d.data(), gradient.data(),
                                            output.data(), scratch.data()};
  const std::array sizes{ArrayMultiply(n, sizeof(double)),
                         ArrayMultiply(n, sizeof(double)),
                         ArrayMultiply(n, sizeof(double)),
                         ArrayMultiply(scratch.size(), sizeof(double))};
  for (std::size_t i = 2; i < pointers.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(
          !ArrayRangesOverlap(pointers[i], sizes[i], pointers[j], sizes[j]),
          ArrayErrorCode::kAliasing);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    ArrayRequire(std::isfinite(d[i]) && std::isfinite(gradient[i]) &&
                     (i == 0 || d[i - 1] <= d[i]),
                 ArrayErrorCode::kNumeric);
  }
  TrustRegionStepReport report;
  if (!n) {
    report.status = SolverStatus::kConverged;
    report.output_valid = true;
    return report;
  }
  scratch = scratch.first(n);
  const auto norm = [&] {
    return Norm(NDArray<const double, 1>(scratch, {n}));
  };
  const double gnorm = Norm(NDArray<const double, 1>(gradient, {n}));
  const double lower = std::max(0., -d[0]);
  const auto base = [&](std::size_t i) { return d[i] + lower; };
  double null_norm = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(base(i)) || !std::isfinite(gnorm)) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    scratch[i] = base(i) == 0 ? 0 : -gradient[i] / base(i);
    if (base(i) == 0) {
      null_norm = std::hypot(null_norm, gradient[i]);
    }
  }
  const double base_norm = norm();
  double offset = 0;
  const bool interior = lower == 0 && null_norm == 0 && base_norm <= radius;
  const bool hard = lower > 0 && base_norm <= radius &&
                    null_norm <= options.tolerance.Threshold(gnorm);
  if (hard) {
    // Near-hard completion retains the small linear term and must pass KKT.
    const double ratio = base_norm / radius;
    const double extra = radius * std::sqrt((1 - ratio) * (1 + ratio));
    for (std::size_t i = 0; i < n; ++i) {
      if (base(i) == 0) {
        scratch[i] = null_norm != 0 ? -extra * (gradient[i] / null_norm)
                                    : (i == 0 ? extra : 0);
      }
    }
    report.hard_case = true;
    report.boundary = true;
  } else if (!interior) {
    const auto evaluate = [&](double delta) {
      for (std::size_t i = 0; i < n; ++i) {
        const double denominator = base(i) + delta;
        if (!std::isfinite(denominator)) {
          return std::numeric_limits<double>::quiet_NaN();
        }
        scratch[i] = denominator == 0 && gradient[i] == 0
                         ? 0
                         : -gradient[i] / denominator;
      }
      return norm();
    };
    double lo = 0, hi = gnorm / radius;
    if (!std::isfinite(hi) || hi == 0) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    hi = std::nextafter(hi, std::numeric_limits<double>::infinity());
    offset = hi;
    bool ready = false;
    for (; report.iterations < options.max_iterations;) {
      ++report.iterations;
      const double length = evaluate(offset);
      if (std::isnan(length)) {
        report.status = SolverStatus::kNonfinite;
        return report;
      }
      const double shift = lower + offset;
      const double complement = shift * std::abs(radius - length);
      const double threshold =
          options.tolerance.Threshold(std::max(gnorm, shift * length));
      if (length <= radius && length / radius >= 1 - options.radius_relative &&
          std::isfinite(complement) && complement <= threshold) {
        ready = true;
        break;
      }
      if (length > radius) {
        lo = offset;
        if (offset == hi) {
          hi *= 2;
        }
      } else {
        hi = offset;
      }
      const double next = lo + .5 * (hi - lo);
      if (!std::isfinite(next) || next == lo || next == hi) {
        report.status = SolverStatus::kStagnation;
        return report;
      }
      offset = next;
    }
    if (!ready) {
      report.status = SolverStatus::kIterationLimit;
      return report;
    }
    report.boundary = true;
  }
  report.shift = lower + offset;
  report.norm = norm();
  if (report.norm > radius &&
      report.norm / radius <= 1 + options.radius_relative) {
    for (auto& value : scratch) {
      value *= radius / report.norm;
    }
    report.norm = norm();
  }
  double hnorm = 0, model = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double hp = d[i] * scratch[i];
    hnorm = std::hypot(hnorm, hp);
    report.stationarity_residual =
        std::hypot(report.stationarity_residual,
                   (base(i) + offset) * scratch[i] + gradient[i]);
    model += gradient[i] * scratch[i] + .5 * hp * scratch[i];
  }
  report.predicted_reduction = -model;
  report.complementarity_residual =
      report.shift * std::abs(radius - report.norm);
  const double scale = std::max({gnorm, hnorm, report.shift * report.norm});
  if (!std::isfinite(scale) || !std::isfinite(report.shift) ||
      !std::isfinite(report.norm) || !std::isfinite(model) ||
      !std::isfinite(report.stationarity_residual) ||
      !std::isfinite(report.complementarity_residual)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  const double tolerance = options.tolerance.Threshold(scale);
  if (report.norm / radius > 1 + options.radius_relative ||
      report.stationarity_residual > tolerance ||
      report.complementarity_residual > tolerance || model > 0) {
    report.status = SolverStatus::kIterationLimit;
    return report;
  }
  std::ranges::copy(scratch, output.begin());
  report.status = SolverStatus::kConverged;
  report.output_valid = true;
  return report;
}

struct TrustRegionDirectionOptions {
  TrustRegionOptions reduced;
  SolverTolerance tolerance;
  OrthogonalizationOptions orthogonalization;
  SolverExecutionPolicy execution;
  std::size_t max_subspace = 32, max_iterations = 128, max_matvecs = 512;
  double radius = 1;
  double hermitian_relative = 512 * std::numeric_limits<double>::epsilon();
  constexpr void Validate(std::size_t dimension) const {
    reduced.Validate();
    tolerance.Validate();
    orthogonalization.Validate();
    (void)SolverThreads(execution);
    const auto capacity = std::min(dimension, max_subspace);
    ArrayRequire(dimension == 0 ||
                     (capacity > 0 && (capacity == dimension || capacity >= 3)),
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(radius) && radius > 0 &&
                     std::isfinite(hermitian_relative) &&
                     hermitian_relative >= 0,
                 ArrayErrorCode::kNumeric);
  }
};
struct TrustRegionDirectionReport {
  SolverReport solve;
  TrustRegionStepReport reduced;
  double norm = 0, predicted_reduction = 0, lowest_ritz = 0;
  double hermitian_defect = 0;
  bool full_space = false;
  int backend_info = 0;
};

template <class Space>
constexpr auto TrustRegionWorkspace(
    const Space& space, const TrustRegionDirectionOptions& options = {},
    std::size_t limit = kMaxAllocation, bool optimal = true) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  options.Validate(space.Dimension());
  const auto m = std::min(space.Dimension(), options.max_subspace);
  return SolverWorkspacePlan<Space>::Prepare(
      space, ArraySizeAdd(ArrayMultiply(2, m), 6),
      ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(m, m)), ArrayMultiply(5, m)),
      m, 0, EighWorkspace<double>(m, optimal), limit);
}

// Fixed real-self-adjoint H; seeds may expose curvature outside the gradient's
// invariant subspace. A verified direction does not certify unsearched sectors.
template <class Space, class Operator, class P, class Gradient, class Initial,
          class Output>
TrustRegionDirectionReport TrustRegionDirectionInto(
    const Space& space, Operator&& hessian, P&& preconditioner,
    Gradient gradient, Initial initial, Output output,
    const TrustRegionDirectionOptions& options, SolverWorkspace<Space>& work) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  options.Validate(space.Dimension());
  space.ValidateVector(gradient);
  space.ValidateBlock(initial);
  space.ValidateVector(output);
  const auto n = space.Dimension(), m = std::min(n, options.max_subspace);
  ArrayRequire(space.Columns(initial) <= m, ArrayErrorCode::kShape);
  ArrayRequire(
      !space.Overlaps(gradient, output) && !space.Overlaps(initial, output),
      ArrayErrorCode::kAliasing);
  work.CheckDisjoint(gradient, initial, output);
  const auto needed =
      TrustRegionWorkspace(space, options, kMaxAllocation, false);
  ArrayRequire(work.Plan().Vectors() >= needed.Vectors() &&
                   work.Small().size() >=
                       needed.Memory().Slot(1).bytes / sizeof(double) &&
                   work.Real().size() >= m,
               ArrayErrorCode::kWorkspace);
  ArrayLapackSpace(work.Lapack(), EighWorkspace<double>(m, false));
  ValidateSolverPreconditioner(preconditioner, space, output, work);
  const BlasThreadScope threads(SolverThreads(options.execution));
  TrustRegionDirectionReport result;
  auto& report = result.solve;
  report.output_valid = false;
  report.estimated_kind = SolverResidualKind::kEuclidean;
  report.capacity = m;
  report.backing_bytes = work.Plan().Bytes();
  report.metadata_bytes = sizeof(work) + sizeof(work.Plan());
  const auto finish = [&](SolverStatus status) {
    report.status = status;
    return result;
  };
  const double gnorm = SolverNorm(space, gradient, &report.work);
  if (!std::isfinite(gnorm)) {
    return finish(SolverStatus::kNonfinite);
  }
  report.initial_residual = gnorm;
  if (!n) {
    space.Fill(output);
    report.output_valid = true;
    report.Verify(0);
    result.full_space = true;
    return finish(SolverStatus::kPartial);
  }
  if (!options.max_iterations) {
    return finish(SolverStatus::kIterationLimit);
  }
  const auto all = work.Vectors();
  auto v = space.Slice(all, 0, m), hv = space.Slice(all, m, m);
  auto p = space.Column(all, 2 * m), hp = space.Column(all, 2 * m + 1);
  auto residual = space.Column(all, 2 * m + 2),
       low = space.Column(all, 2 * m + 3);
  auto hlow = space.Column(all, 2 * m + 4),
       direction = space.Column(all, 2 * m + 5);
  auto small = work.Small();
  auto a = small.first(m * m), u = small.subspan(m * m, m * m);
  auto g = small.subspan(2 * m * m, m), gamma = small.subspan(2 * m * m + m, m);
  auto z = small.subspan(2 * m * m + 2 * m, m),
       coefficients = small.subspan(2 * m * m + 3 * m, m);
  auto scratch = small.subspan(2 * m * m + 4 * m, m);
  const auto matrix = [&](auto buffer, std::size_t rows, std::size_t cols) {
    return NDArray<double, 2>(buffer, {rows, cols}, {1, std::ptrdiff_t(m)});
  };
  std::size_t active = 0;
  const auto append = [&](auto x, auto hx, bool cached) {
    auto q = space.Column(v, active), hq = space.Column(hv, active);
    space.Copy(x, q);
    const auto orth = OrthogonalizeVectorInto(
        space, space.Slice(v, 0, active), q, coefficients, scratch,
        options.orthogonalization, &report.work);
    if (orth.status != SolverStatus::kConverged) {
      report.status = orth.status;
      return false;
    }
    if (!orth.rank) {
      return true;
    }
    if (cached) {
      space.Copy(hx, hq);
      for (std::size_t j = 0; j < active; ++j) {
        space.Axpy(-coefficients[j], space.Column(hv, j), hq);
      }
      SolverNormalize(space, hq, orth.remaining_norm);
    } else {
      space.Fill(hq, std::numeric_limits<double>::quiet_NaN());
      if (!SolverApply(space, hessian, q, hq, report, options.max_matvecs)) {
        return false;
      }
    }
    if (!std::isfinite(SolverNorm(space, hq, &report.work))) {
      report.status = SolverStatus::kNonfinite;
      return false;
    }
    ++active;
    return true;
  };
  for (std::size_t i = 0; i < space.Columns(initial); ++i) {
    if (!append(space.Column(initial, i), hp, false)) {
      return result;
    }
  }
  if (active < m && !append(gradient, hp, false)) {
    return result;
  }
  if (!active) {
    return finish(SolverStatus::kBreakdown);
  }
  while (report.iterations < options.max_iterations) {
    ++report.iterations;
    auto h = matrix(a, active, active), c = matrix(u, active, active);
    const auto basis = space.Slice(v, 0, active),
               images = space.Slice(hv, 0, active);
    space.GramInto(basis, images, h);
    ++report.work.reductions;
    const auto check = CheckSolverHermitian(h);
    result.hermitian_defect = std::max(result.hermitian_defect, check.defect);
    if (!check.finite) {
      return finish(SolverStatus::kNonfinite);
    }
    if (check.defect > options.hermitian_relative * check.scale) {
      return finish(SolverStatus::kInvalidAssumption);
    }
    for (std::size_t i = 0; i < active; ++i) {
      g[i] = space.Dotc(space.Column(v, i), gradient);
      for (std::size_t j = 0; j < i; ++j) {
        const double mean = .5 * h.At({i, j}) + .5 * h.At({j, i});
        h.At({i, j}) = h.At({j, i}) = mean;
      }
    }
    report.work.reductions += active;
    auto d = work.Real().first(active);
    result.backend_info =
        EighInto(h, NDArray<double, 1>(d, {active}), c, work.Lapack());
    if (result.backend_info) {
      return finish(SolverStatus::kBackendFailure);
    }
    result.lowest_ritz = d[0];
    result.full_space = active == n;
    for (std::size_t j = 0; j < active; ++j) {
      gamma[j] = 0;
      for (std::size_t i = 0; i < active; ++i) {
        gamma[j] += c.At({i, j}) * g[i];
      }
    }
    result.reduced = TrustRegionSpectralStepInto(
        d, gamma.first(active), options.radius, z.first(active),
        scratch.first(active), options.reduced);
    if (!result.reduced.output_valid) {
      return finish(result.reduced.status);
    }
    for (std::size_t i = 0; i < active; ++i) {
      coefficients[i] = 0;
      for (std::size_t j = 0; j < active; ++j) {
        coefficients[i] += c.At({i, j}) * z[j];
      }
    }
    const auto weights =
        ArrayColumnMatrix(coefficients.first(active), active, 1);
    space.CombineInto(basis, weights, space.Slice(all, 2 * m, 1));
    space.CombineInto(images, weights, space.Slice(all, 2 * m + 1, 1));
    const auto measure = [&] {
      result.norm = SolverNorm(space, p, &report.work);
      const double hnorm = SolverNorm(space, hp, &report.work);
      result.predicted_reduction =
          -space.Dotc(gradient, p) - .5 * space.Dotc(p, hp);
      report.work.reductions += 2;
      space.Copy(hp, residual);
      space.Axpy(1., gradient, residual);
      space.Axpy(result.reduced.shift, p, residual);
      report.estimated_residual = SolverNorm(space, residual, &report.work);
      report.tolerance_scale =
          std::max({gnorm, hnorm, result.reduced.shift * result.norm});
      report.threshold = options.tolerance.Threshold(report.tolerance_scale);
      return std::isfinite(result.norm) && std::isfinite(hnorm) &&
             std::isfinite(result.predicted_reduction) &&
             std::isfinite(report.estimated_residual) &&
             std::isfinite(report.tolerance_scale);
    };
    if (!measure()) {
      return finish(SolverStatus::kNonfinite);
    }
    if (report.estimated_residual <= report.threshold) {
      if (result.norm != 0) {
        space.Fill(hp, std::numeric_limits<double>::quiet_NaN());
        if (!SolverApply(space, hessian, p, hp, report, options.max_matvecs,
                         true)) {
          return result;
        }
      } else {
        space.Fill(hp);
      }
      if (!measure()) {
        return finish(SolverStatus::kNonfinite);
      }
      if (report.estimated_residual <= report.threshold &&
          result.norm / options.radius <= 1 + options.reduced.radius_relative &&
          result.reduced.shift * std::abs(options.radius - result.norm) <=
              report.threshold &&
          result.predicted_reduction >= 0) {
        space.Copy(p, output);
        report.output_valid = true;
        report.Verify(report.estimated_residual);
        return finish(SolverStatus::kPartial);
      }
    }
    if (active == n || report.iterations == options.max_iterations) {
      return finish(SolverStatus::kIterationLimit);
    }
    // Preserve both the current step and a curvature direction across restart,
    // transforming their H images without new physical callbacks.
    if (active == m) {
      space.CombineInto(basis, matrix(u, active, 1),
                        space.Slice(all, 2 * m + 3, 1));
      space.CombineInto(images, matrix(u, active, 1),
                        space.Slice(all, 2 * m + 4, 1));
      active = 0;
      if (!append(low, hlow, true) || !append(p, hp, true)) {
        return result;
      }
      ++report.restarts;
    }
    space.Fill(direction, std::numeric_limits<double>::quiet_NaN());
    if (!SolverPrecondition(space, preconditioner, residual, direction,
                            {report.iterations, -result.reduced.shift},
                            report)) {
      return result;
    }
    const auto old = active;
    if (!append(direction, hp, false)) {
      return result;
    }
    if (active == old) {
      return finish(SolverStatus::kStagnation);
    }
  }
  return finish(SolverStatus::kIterationLimit);
}
// Rank is the underlying vector/block rank; heads are real even when stored
// in complex slots. The unused imaginary head is never an extra coordinate.
template <class T, class View, std::size_t rank>
struct AugmentedHessianView {
  std::span<T> heads;
  View vectors;
};

template <class Space>
class AugmentedHessianSpace {
 public:
  using StorageScalar = typename Space::StorageScalar;
  using Scalar = double;
  explicit AugmentedHessianSpace(const Space& space) : space_(space) {
    static_assert(std::same_as<typename Space::Scalar, double>);
    (void)Dimension();
  }
  AugmentedHessianSpace(const Space&&) = delete;
  const Space& Base() const {
    return space_;
  }
  std::size_t Dimension() const {
    return ArraySizeAdd(space_.Dimension(), 1);
  }
  std::size_t StorageElements(std::size_t columns) const {
    return ArraySizeAdd(columns, space_.StorageElements(columns));
  }
  auto Bind(std::span<StorageScalar> storage, std::size_t columns) const {
    ArrayRequire(storage.size() >= StorageElements(columns),
                 ArrayErrorCode::kWorkspace);
    auto vectors = space_.Bind(
        storage.subspan(columns, space_.StorageElements(columns)), columns);
    return AugmentedHessianView<StorageScalar, decltype(vectors), 2>{
        storage.first(columns), vectors};
  }
  template <class T, class V>
  void ValidateVector(AugmentedHessianView<T, V, 1> x) const {
    ArrayRequire(x.heads.size() == 1, ArrayErrorCode::kShape);
    space_.ValidateVector(x.vectors);
    CheckHeadStorage(x.heads, x.vectors);
  }
  template <class T, class V>
  void ValidateBlock(AugmentedHessianView<T, V, 2> x) const {
    space_.ValidateBlock(x.vectors);
    ArrayRequire(x.heads.size() == space_.Columns(x.vectors),
                 ArrayErrorCode::kShape);
    CheckHeadStorage(x.heads, x.vectors);
  }
  template <class T, class V, std::size_t rank>
  auto ReadOnly(AugmentedHessianView<T, V, rank> x) const {
    auto vectors = space_.ReadOnly(x.vectors);
    return AugmentedHessianView<const StorageScalar, decltype(vectors), rank>{
        x.heads, vectors};
  }
  template <class T, class V>
  std::size_t Columns(AugmentedHessianView<T, V, 2> x) const {
    return x.heads.size();
  }
  template <class T, class V>
  auto Column(AugmentedHessianView<T, V, 2> x, std::size_t column) const {
    ValidateBlock(x);
    ArrayRequire(column < Columns(x), ArrayErrorCode::kBounds);
    auto vectors = space_.Column(x.vectors, column);
    return AugmentedHessianView<T, decltype(vectors), 1>{
        x.heads.subspan(column, 1), vectors};
  }
  template <class T, class V>
  auto Slice(AugmentedHessianView<T, V, 2> x, std::size_t first,
             std::size_t count) const {
    ValidateBlock(x);
    ArrayRequire(first <= Columns(x) && count <= Columns(x) - first,
                 ArrayErrorCode::kBounds);
    auto vectors = space_.Slice(x.vectors, first, count);
    return AugmentedHessianView<T, decltype(vectors), 2>{
        x.heads.subspan(first, count), vectors};
  }
  template <class X, class Y>
  bool Overlaps(X x, Y y) const {
    // Cross-field aliases are invalid views as well as overlapping storage.
    CheckHeadStorage(x.heads, y.vectors);
    CheckHeadStorage(y.heads, x.vectors);
    return space_.Overlaps(x.vectors, y.vectors) ||
           ArrayRangesOverlap(x.heads.data(), x.heads.size_bytes(),
                              y.heads.data(), y.heads.size_bytes());
  }
  template <class V>
  void CheckStorage(std::span<std::byte> storage, V x) const {
    space_.CheckStorage(storage, x.vectors);
    ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size(),
                                     x.heads.data(), x.heads.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  template <class T, class V>
  void CheckHeadStorage(std::span<T> heads, V x) const {
    const auto bytes = std::as_bytes(heads);
    space_.CheckStorage({const_cast<std::byte*>(bytes.data()), bytes.size()},
                        x);
  }
  template <class X, class Y>
  void Copy(X x, Y y) const {
    ArrayRequire(x.heads.size() == y.heads.size(), ArrayErrorCode::kShape);
    CheckHeadStorage(x.heads, y.vectors);
    CheckHeadStorage(y.heads, x.vectors);
    if (x.heads.data() != y.heads.data()) {
      ArrayRequire(!ArrayRangesOverlap(x.heads.data(), x.heads.size_bytes(),
                                       y.heads.data(), y.heads.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    space_.Copy(x.vectors, y.vectors);
    if (x.heads.data() != y.heads.data()) {
      std::ranges::copy(x.heads, y.heads.begin());
    }
  }
  template <class Y>
  void Fill(Y y, double value = 0) const {
    space_.Fill(y.vectors, value);
    std::ranges::fill(y.heads, StorageScalar(value));
  }
  template <class Y>
  void Scale(double alpha, Y y) const {
    space_.Scale(alpha, y.vectors);
    for (auto& value : y.heads) {
      value = alpha == 0 ? StorageScalar{} : alpha * value;
    }
  }
  template <class X, class Y>
  void Axpy(double alpha, X x, Y y) const {
    ArrayRequire(x.heads.size() == y.heads.size(), ArrayErrorCode::kShape);
    space_.Axpy(alpha, x.vectors, y.vectors);
    if (alpha != 0) {
      for (std::size_t i = 0; i < x.heads.size(); ++i) {
        y.heads[i] += alpha * x.heads[i];
      }
    }
  }
  template <class T, class V>
  double Norm(AugmentedHessianView<T, V, 1> x) const {
    ValidateVector(x);
    return std::hypot(Head(x.heads[0]), space_.Norm(x.vectors));
  }
  template <class X, class Y>
  double Dotc(X x, Y y) const {
    ValidateVector(x);
    ValidateVector(y);
    return Head(x.heads[0]) * Head(y.heads[0]) +
           space_.Dotc(x.vectors, y.vectors);
  }
  template <class Q, class W>
  void GramInto(Q q, W w, NDArray<double, 2> h) const {
    ValidateBlock(q);
    ValidateBlock(w);
    ArrayCheckScratch(q.heads, h);
    ArrayCheckScratch(w.heads, h);
    space_.GramInto(q.vectors, w.vectors, h);
    for (std::size_t j = 0; j < Columns(w); ++j) {
      for (std::size_t i = 0; i < Columns(q); ++i) {
        h.At({i, j}) += Head(q.heads[i]) * Head(w.heads[j]);
      }
    }
  }
  template <class Q, class C, class Y>
  void CombineInto(Q q, C c, Y y, double alpha = 1, double beta = 0) const {
    ValidateBlock(q);
    ValidateBlock(y);
    ArrayRequire(!Overlaps(q, y), ArrayErrorCode::kAliasing);
    ArrayCheckScratch(y.heads, c);
    space_.CombineInto(q.vectors, c, y.vectors, alpha, beta);
    for (std::size_t j = 0; j < Columns(y); ++j) {
      double value = 0;
      if (alpha != 0) {
        for (std::size_t i = 0; i < Columns(q); ++i) {
          value += Head(q.heads[i]) * c.At({i, j});
        }
      }
      y.heads[j] = alpha * value + (beta == 0 ? 0 : beta * Head(y.heads[j]));
    }
  }

 private:
  static double Head(StorageScalar value) {
    return std::imag(value) == 0 ? std::real(value)
                                 : std::numeric_limits<double>::quiet_NaN();
  }
  const Space& space_;
};

// Borrowed prepared storage for a fixed H and changing gradient. Only pure
// H-images survive gradient updates; cached full AH images would become stale.
template <class Space>
constexpr auto CoiterativeAHWorkspace(const Space& space, std::size_t capacity,
                                      std::size_t limit = kMaxAllocation,
                                      bool optimal = true,
                                      EighDriver driver = EighDriver::kQr) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  ArrayRequire(capacity > 0 && capacity <= space.Dimension(),
               ArrayErrorCode::kShape);
  const auto d = ArraySizeAdd(capacity, 1);
  return SolverWorkspacePlan<Space>::Prepare(
      space, ArraySizeAdd(ArrayMultiply(2, capacity), 3),
      ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(d, d)),
                   ArrayMultiply(2, capacity)),
      d, 0, EighWorkspace<double>(d, optimal, driver), limit);
}

struct CoiterativeAHReport {
  SolverStatus status = SolverStatus::kPartial;
  bool output_valid = false;
  std::size_t columns = 0;
  double eigenvalue = 0, reference = 0, norm = 0;
  double equation_residual = std::numeric_limits<double>::quiet_NaN();
};

template <class Space>
class CoiterativeAHSubspace {
 public:
  CoiterativeAHSubspace(const Space& space, SolverWorkspace<Space>& work,
                        std::size_t capacity,
                        EighDriver driver = EighDriver::kQr)
      : space_(space), work_(work), capacity_(capacity), driver_(driver) {
    const auto required =
        CoiterativeAHWorkspace(space, capacity, kMaxAllocation, false, driver);
    ArrayRequire(work.Plan().Vectors() >= required.Vectors() &&
                     work.Small().size() >=
                         required.Memory().Slot(1).bytes / sizeof(double) &&
                     work.Real().size() >= capacity + 1,
                 ArrayErrorCode::kWorkspace);
    ArrayLapackSpace(work.Lapack(),
                     EighWorkspace<double>(capacity + 1, false, driver));
  }
  CoiterativeAHSubspace(Space&&, SolverWorkspace<Space>&, std::size_t,
                        EighDriver = EighDriver::kQr) = delete;
  ~CoiterativeAHSubspace() = default;
  CoiterativeAHSubspace(const CoiterativeAHSubspace&) = delete;
  CoiterativeAHSubspace& operator=(const CoiterativeAHSubspace&) = delete;
  // Required whenever the physical Hessian or orbital coordinate frame changes.
  void Reset() {
    columns_ = projected_columns_ = 0;
    projection_ = {};
    coordinate_images_ = false;
  }
  std::size_t Columns() const {
    return columns_;
  }

  static constexpr bool kCoordinateImages =
      std::same_as<Space, NDArraySpace<std::complex<double>, double>>;

  // Borrow the implicit real axes e_j, i*e_j and retain only their images.
  template <class Operator>
  bool SetCoordinateImages(Operator&& image)
    requires kCoordinateImages
  {
    ArrayRequire(capacity_ == space_.Dimension() && columns_ == 0,
                 ArrayErrorCode::kShape);
    auto vectors = work_.Vectors();
    for (auto j = 0UZ; j < capacity_; ++j) {
      auto column = space_.Column(vectors, capacity_ + j);
      space_.Fill(column, std::numeric_limits<double>::quiet_NaN());
      if (!SolverInvoke(image, j, column)) {
        return false;
      }
    }
    columns_ = capacity_;
    coordinate_images_ = true;
    return true;
  }

  template <class Vector, class Operator>
  OrthogonalizationReport Expand(Vector candidate, Operator&& hessian,
                                 OrthogonalizationOptions options = {}) {
    space_.ValidateVector(candidate);
    work_.CheckDisjoint(candidate);
    space_.CheckStorage(std::as_writable_bytes(std::span(this, 1)), candidate);
    ArrayRequire(columns_ < capacity_, ArrayErrorCode::kWorkspace);
    auto all = work_.Vectors();
    auto q = space_.Column(all, columns_);
    auto hq = space_.Column(all, capacity_ + columns_);
    space_.Copy(candidate, q);
    const auto scratch = work_.Small().last(2 * capacity_);
    auto report = OrthogonalizeVectorInto(
        space_, space_.Slice(all, 0, columns_), q, scratch.first(capacity_),
        scratch.subspan(capacity_), options);
    if (report.status != SolverStatus::kConverged || report.rank == 0) {
      return report;
    }
    space_.Fill(hq, std::numeric_limits<double>::quiet_NaN());
    // A throwing/failed callback leaves all previously committed columns valid.
    if (!SolverInvoke(hessian, space_.ReadOnly(q), hq)) {
      report.status = SolverStatus::kOperatorFailure;
      report.rank = 0;
    } else if (!SolverFiniteNorm(space_, hq)) {
      report.status = SolverStatus::kNonfinite;
      report.rank = 0;
    } else {
      ++columns_;
    }
    return report;
  }

  // A finite radius scales the AH couplings to find a bounded projected step.
  // The caller checks the full residual and an exact physical keyframe.
  template <class Gradient, class Output>
  CoiterativeAHReport Step(
      Gradient gradient, Output step, Output hstep, Output residual,
      double minimum_reference = 1e-10,
      double radius = std::numeric_limits<double>::infinity()) {
    for (const auto output : {step, hstep, residual}) {
      space_.ValidateVector(output);
      space_.CheckStorage(std::as_writable_bytes(std::span(this, 1)), output);
      ArrayRequire(!space_.Overlaps(gradient, output),
                   ArrayErrorCode::kAliasing);
    }
    space_.ValidateVector(gradient);
    work_.CheckDisjoint(gradient, step, hstep, residual);
    ArrayRequire(!space_.Overlaps(step, hstep) &&
                     !space_.Overlaps(step, residual) &&
                     !space_.Overlaps(hstep, residual),
                 ArrayErrorCode::kAliasing);
    ArrayRequire(std::isfinite(minimum_reference) && minimum_reference > 0 &&
                     minimum_reference < 1 && radius > 0,
                 ArrayErrorCode::kNumeric);
    CoiterativeAHReport report;
    report.columns = columns_;
    if (!SolverFiniteNorm(space_, gradient)) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    if (!columns_) {
      return report;
    }
    const auto d = columns_ + 1,
               storage = ArrayMultiply(capacity_ + 1, capacity_ + 1);
    // The basis is append-only until Reset. A fixed leading dimension keeps
    // Q^T H Q in place across expansions, new gradients and radius retries.
    const NDArray<double, 2> matrix(work_.Small().first(storage), {d, d},
                                    {as<std::ptrdiff_t>(capacity_ + 1), 1});
    auto vectors =
        NDArray<double, 2>(work_.Small().subspan(storage, storage), {d, d});
    const auto all = work_.Vectors();
    const auto project = [&](std::size_t i, auto v) {
      if constexpr (kCoordinateImages) {
        if (coordinate_images_) {
          const auto half = v.Size();
          return i < half ? std::real(v.At({i})) : std::imag(v.At({i - half}));
        }
      }
      return space_.Dotc(space_.Column(all, i), v);
    };
    for (auto i = projected_columns_; i < columns_; ++i) {
      const auto hi = space_.Column(all, capacity_ + i);
      const auto diagonal = project(i, hi);
      projection_.ObservePair(diagonal, diagonal);
      matrix.At({i + 1, i + 1}) = diagonal;
      for (auto j = 0UZ; j < i; ++j) {
        const auto a = project(i, space_.Column(all, capacity_ + j)),
                   b = project(j, hi);
        // Retain the defect of the original columns, before symmetrizing.
        projection_.ObservePair(a, b);
        matrix.At({i + 1, j + 1}) = matrix.At({j + 1, i + 1}) = .5 * a + .5 * b;
      }
    }
    projected_columns_ = columns_;
    auto check = projection_;
    matrix.At({0, 0}) = 0.;
    for (auto i = 0UZ; i < columns_; ++i) {
      const auto g = project(i, gradient);
      check.ObservePair(g, g);
      matrix.At({0, i + 1}) = matrix.At({i + 1, 0}) = g;
    }
    if (!check.finite || check.defect > 1e-10 * check.scale) {
      report.status = check.finite ? SolverStatus::kInvalidAssumption
                                   : SolverStatus::kNonfinite;
      return report;
    }
    auto values = NDArray<double, 1>(work_.Real().first(d), {d});
    auto projected = work_.Small().last(capacity_).first(columns_);
    for (auto i = 0UZ; i < columns_; ++i) {
      projected[i] = matrix.At({0, i + 1});
    }
    const auto solve = [&](double lambda) {
      for (auto i = 0UZ; i < columns_; ++i) {
        matrix.At({0, i + 1}) = matrix.At({i + 1, 0}) = lambda * projected[i];
      }
      if (EighInto(matrix, values, vectors, work_.Lapack(), driver_) != 0 &&
          (driver_ == EighDriver::kQr ||
           EighInto(matrix, values, vectors, work_.Lapack()) != 0)) {
        report.status = SolverStatus::kBackendFailure;
        return std::numeric_limits<double>::infinity();
      }
      report.eigenvalue = values.At({0});
      report.reference = vectors.At({0, 0});
      const auto spectral_scale =
          std::max(std::abs(report.eigenvalue), std::abs(values.At({d - 1})));
      const auto gap =
          64 * std::numeric_limits<double>::epsilon() * spectral_scale;
      auto cluster = 1UZ;
      while (cluster < d && values.At({cluster}) - report.eigenvalue <= gap) {
        ++cluster;
      }
      if (cluster > 1) {
        // Project the reference into the lowest eigenspace to maximize its
        // overlap.
        report.reference = 0.;
        for (auto j = 0UZ; j < cluster; ++j) {
          report.reference = std::hypot(report.reference, vectors.At({0, j}));
        }
        if (report.reference >= minimum_reference) {
          for (auto i = 1UZ; i < d; ++i) {
            double value = 0.;
            for (auto j = 0UZ; j < cluster; ++j) {
              value += vectors.At({i, j}) * vectors.At({0, j});
            }
            vectors.At({i, 0}) = value / report.reference;
          }
        }
      }
      if (std::abs(report.reference) < minimum_reference) {
        report.status = SolverStatus::kBreakdown;
        return std::numeric_limits<double>::infinity();
      }
      report.status = SolverStatus::kPartial;
      double norm = 0.;
      for (auto i = 0UZ; i < columns_; ++i) {
        norm = std::hypot(norm, vectors.At({i + 1, 0}));
      }
      return norm / (lambda * std::abs(report.reference));
    };
    double lambda = 1.;
    auto length = solve(lambda);
    if (std::isfinite(radius) && length > radius &&
        report.status != SolverStatus::kBackendFailure) {
      // Eq. (33) in the symmetric scaled form. The orbital step is
      // z_tail / (lambda * z_0), and epsilon is the scaled eigenvalue.
      const bool interpolate = driver_ == EighDriver::kDivideConquer;
      double lower = 1., upper = 2.;
      double lower_error = (length - radius) / radius;
      length = solve(upper);
      for (auto i = 0UZ; i < 40 && length > radius &&
                         report.status != SolverStatus::kBackendFailure;
           ++i) {
        lower = upper;
        lower_error = (length - radius) / radius;
        upper *= 2.;
        length = solve(upper);
      }
      if (length <= radius) {
        auto upper_error = (radius - length) / radius;
        auto upper_length = length;
        const auto bracket_tolerance = std::ldexp(upper - lower, -20);
        bool previous_inside = false;
        for (auto i = 0UZ; i < (interpolate ? 32UZ : 20UZ); ++i) {
          if (interpolate && ((radius - upper_length) / radius <= 1e-7 ||
                              upper - lower <= bracket_tolerance)) {
            break;
          }
          // Safeguarded Illinois steps can narrow the bracket with fewer
          // diagonalizations. Finish with bisection if they stall.
          const auto fraction =
              interpolate && i < 12 && std::isfinite(lower_error)
                  ? std::clamp(lower_error / (lower_error + upper_error), .03,
                               .97)
                  : .5;
          const auto middle = interpolate ? lower + fraction * (upper - lower)
                                          : .5 * (lower + upper);
          const auto trial_length = solve(middle);
          const bool inside = trial_length <= radius;
          if (inside) {
            upper = middle;
            upper_length = trial_length;
            upper_error = (radius - trial_length) / radius;
            if (i && previous_inside) {
              lower_error *= .5;
            }
          } else {
            lower = middle;
            lower_error = (trial_length - radius) / radius;
            if (i && !previous_inside) {
              upper_error *= .5;
            }
          }
          previous_inside = inside;
          if (report.status == SolverStatus::kBackendFailure) {
            return report;
          }
        }
        lambda = upper;
        length = solve(lambda);
      }
    }
    if (!std::isfinite(length) || length > radius) {
      if (report.status == SolverStatus::kPartial) {
        report.status = SolverStatus::kBreakdown;
      }
      return report;
    }
    auto p = space_.Column(all, 2 * capacity_),
         hp = space_.Column(all, 2 * capacity_ + 1),
         r = space_.Column(all, 2 * capacity_ + 2);
    space_.Fill(p);
    space_.Fill(hp);
    const auto scale = lambda * report.reference;
    if constexpr (kCoordinateImages) {
      if (coordinate_images_) {
        for (auto i = 0UZ; i < p.Size(); ++i) {
          p.At({i}) = {vectors.At({i + 1, 0}) / scale,
                       vectors.At({p.Size() + i + 1, 0}) / scale};
        }
      }
    }
    for (std::size_t i = 0; i < columns_; ++i) {
      const auto coefficient = vectors.At({i + 1, 0}) / scale;
      if (!coordinate_images_) {
        space_.Axpy(coefficient, space_.Column(all, i), p);
      }
      space_.Axpy(coefficient, space_.Column(all, capacity_ + i), hp);
    }
    space_.Copy(gradient, r);
    space_.Axpy(1., hp, r);
    space_.Axpy(-report.eigenvalue, p, r);
    report.norm = space_.Norm(p);
    report.equation_residual =
        std::hypot(space_.Norm(r), lambda * lambda * space_.Dotc(gradient, p) -
                                       report.eigenvalue);
    if (!std::isfinite(report.norm) ||
        !std::isfinite(report.equation_residual)) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    space_.Copy(p, step);
    space_.Copy(hp, hstep);
    space_.Copy(r, residual);
    report.output_valid = true;
    return report;
  }

 private:
  const Space& space_;
  SolverWorkspace<Space>& work_;
  std::size_t capacity_, columns_ = 0, projected_columns_ = 0;
  HermitianCheck projection_;
  EighDriver driver_;
  bool coordinate_images_ = false;
};

struct AugmentedHessianOptions {
  EigenSolverOptions eigen;
  double max_step = 1, minimum_reference = 1e-10;
  double gradient_scale = 1;  // A(alpha) = [0, alpha*g^T; alpha*g, H].
  void Validate(std::size_t dimension) const {
    eigen.Validate(dimension);
    ArrayRequire(eigen.nroots == 1 && eigen.max_matvecs >= 2,
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(max_step) && max_step > 0 &&
                     std::isfinite(minimum_reference) &&
                     minimum_reference > 0 && minimum_reference < 1 &&
                     std::isfinite(gradient_scale) && gradient_scale > 0,
                 ArrayErrorCode::kNumeric);
  }
};
struct AugmentedHessianReport {
  EigenSolverReport eigen;
  SolverStatus status = SolverStatus::kPartial;
  bool output_valid = false, clipped = false, pure_curvature = false;
  std::size_t hessian_calls = 0;
  double eigenvalue = 0, reference = 0, norm = 0;
  double residual = std::numeric_limits<double>::quiet_NaN();
  double equation_residual = std::numeric_limits<double>::quiet_NaN();
  double directional_derivative = 0, curvature = 0, predicted_reduction = 0;
};

// initial contains caller-chosen AH seeds. trial (one AH vector) and hstep are
// explicit mutable scratch outside the Davidson workspace. Public step commits
// only after a true H*p check; acceptance against the actual energy is
// external.
template <class Space, class Operator, class P, class Gradient, class Initial,
          class Trial, class HStep, class Output>
AugmentedHessianReport AugmentedHessianDirectionInto(
    const AugmentedHessianSpace<Space>& augmented, Operator&& hessian,
    P&& preconditioner, Gradient gradient, Initial initial, Trial trial,
    HStep hstep, Output output, const AugmentedHessianOptions& options,
    SolverWorkspace<AugmentedHessianSpace<Space>>& workspace) {
  const auto& space = augmented.Base();
  options.Validate(augmented.Dimension());
  const BlasThreadScope threads(SolverThreads(options.eigen.execution));
  space.ValidateVector(gradient);
  space.ValidateVector(hstep);
  space.ValidateVector(output);
  augmented.ValidateBlock(initial);
  augmented.ValidateBlock(trial);
  ArrayRequire(augmented.Columns(trial) == 1, ArrayErrorCode::kShape);
  const auto backing = workspace.Backing();
  const std::span<std::byte> bytes(const_cast<std::byte*>(backing.data()),
                                   backing.size());
  const auto check = [&](auto v) {
    space.CheckStorage(bytes, v);
    augmented.CheckHeadStorage(initial.heads, v);
    augmented.CheckHeadStorage(trial.heads, v);
    ArrayRequire(!space.Overlaps(v, initial.vectors) &&
                     !space.Overlaps(v, trial.vectors),
                 ArrayErrorCode::kAliasing);
  };
  check(gradient);
  check(hstep);
  check(output);
  ArrayRequire(!space.Overlaps(gradient, output) &&
                   !space.Overlaps(gradient, hstep) &&
                   !space.Overlaps(output, hstep),
               ArrayErrorCode::kAliasing);
  AugmentedHessianReport report;
  const double gradient_norm = space.Norm(gradient);
  const double scaled_norm = options.gradient_scale * gradient_norm;
  if (!std::isfinite(scaled_norm) || (gradient_norm != 0 && scaled_norm == 0)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  auto apply = [&](auto x, auto y) {
    // Space::Norm must be stable: only an exact logical zero can skip H.
    if (space.Norm(x.vectors) != 0) {
      ++report.hessian_calls;
      if (!SolverInvoke(hessian, x.vectors, y.vectors)) {
        return false;
      }
    } else {
      space.Fill(y.vectors);
    }
    y.heads[0] = options.gradient_scale * space.Dotc(gradient, x.vectors);
    space.Axpy(options.gradient_scale * std::real(x.heads[0]), gradient,
               y.vectors);
    return true;
  };
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  auto eigen_options = options.eigen;
  const double tolerance_scale = std::min(1., options.gradient_scale);
  eigen_options.tolerance.absolute *= tolerance_scale;
  eigen_options.tolerance.relative *= tolerance_scale;
  --eigen_options.max_matvecs;  // Reserve a true H*p for model verification.
  report.eigen =
      DavidsonInto(augmented, apply, preconditioner, initial, std::span(values),
                   trial, std::span(roots), eigen_options, workspace);
  report.status = report.eigen.solve.status;
  if (report.status != SolverStatus::kConverged || !roots[0].verified) {
    return report;
  }
  report.eigenvalue = values[0];
  report.residual = roots[0].residual;
  report.reference = std::real(trial.heads[0]);
  if (std::abs(report.reference) < options.minimum_reference) {
    report.pure_curvature = report.eigenvalue < 0;
    report.status = SolverStatus::kBreakdown;
    return report;
  }
  auto candidate = space.Column(trial.vectors, 0);
  const auto tail_norm = space.Norm(candidate);
  const double denominator = options.gradient_scale * report.reference;
  if (!std::isfinite(denominator) || denominator == 0) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  report.clipped = tail_norm / std::abs(denominator) > options.max_step;
  const double scale =
      report.clipped
          ? std::copysign(options.max_step / tail_norm, report.reference)
          : (tail_norm == 0 ? 1 : 1 / denominator);
  space.Scale(scale, candidate);
  report.norm = space.Norm(candidate);
  space.Fill(hstep, std::numeric_limits<double>::quiet_NaN());
  if (report.norm != 0) {
    ++report.hessian_calls;
    try {
      if (!SolverInvoke(hessian, space.ReadOnly(candidate), hstep)) {
        report.status = SolverStatus::kOperatorFailure;
        return report;
      }
    } catch (...) {
      report.status = SolverStatus::kOperatorFailure;
      return report;
    }
  } else {
    space.Fill(hstep);
  }
  report.directional_derivative = space.Dotc(gradient, candidate);
  report.curvature = space.Dotc(candidate, hstep);
  report.predicted_reduction =
      -report.directional_derivative - .5 * report.curvature;
  if (!std::isfinite(report.norm) || !SolverFiniteNorm(space, hstep) ||
      !std::isfinite(report.directional_derivative) ||
      !std::isfinite(report.curvature) ||
      !std::isfinite(report.predicted_reduction)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (report.norm != 0 &&
      (report.directional_derivative >= 0 || report.predicted_reduction <= 0)) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  {
    const double factor = report.clipped ? scale * denominator : 1.;
    const double equation_scale =
        std::max({factor * gradient_norm, space.Norm(hstep),
                  std::abs(report.eigenvalue) * report.norm});
    space.Axpy(factor, gradient, hstep);
    space.Axpy(-report.eigenvalue, candidate, hstep);
    report.equation_residual = space.Norm(hstep);
    // Scaling can hide a large physical residual behind a tiny AH residual.
    if (options.gradient_scale != 1 &&
        (!std::isfinite(equation_scale) ||
         !std::isfinite(report.equation_residual) ||
         report.equation_residual >
             options.eigen.tolerance.Threshold(equation_scale))) {
      report.status = SolverStatus::kIterationLimit;
      return report;
    }
  }
  space.Copy(candidate, output);
  report.output_valid = true;
  report.status =
      SolverStatus::kPartial;  // A valid direction is not SCF convergence.
  return report;
}

// The cursor borrows numeric history; copying it does not snapshot the model.
struct BFGSHistory {
  std::size_t size = 0, first = 0;
};

struct BFGSUpdateReport {
  BFGSHistory history;
  bool accepted = false;
  double curvature = 0;
};

struct BFGSDirectionReport {
  SolverStatus status = SolverStatus::kPartial;
  bool output_valid = false;
  double norm = 0, directional_derivative = 0;
};

struct BFGSHessianScales {
  double gradient, image;
};

// Prepare the two denominators of a direct Hessian correction in a fixed
// real geometry. Indefinite Hessians are valid in an augmented problem.
template <class Space, class Step, class Difference, class Image>
std::optional<BFGSHessianScales> PrepareBFGSHessianUpdate(
    const Space& space, Step step, Difference y, Image bs,
    double tolerance = 1e-10) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  ArrayRequire(std::isfinite(tolerance) && tolerance >= 0 && tolerance < 1,
               ArrayErrorCode::kNumeric);
  const auto sn = space.Norm(step);
  const auto scale = [&](auto vector) {
    const auto length = space.Norm(vector);
    const auto dot = space.Dotc(step, vector);
    if (!(sn > 0. && length > 0. && std::isfinite(dot) &&
          (std::abs(dot) / sn) / length > tolerance &&
          std::isfinite(1. / dot))) {
      return 0.;
    }
    return 1. / dot;
  };
  const auto gradient = scale(y), image = scale(bs);
  if (!gradient || !image) {
    return std::nullopt;
  }
  return BFGSHessianScales{gradient, image};
}

// Add the rank-two correction to the caller's Bq. bs is the image under
// the Hessian before this correction, including earlier retained updates.
template <class Space, class Vector, class Difference, class Image,
          class Output>
void AddBFGSHessianUpdateInto(const Space& space, Vector q, Difference y,
                              Image bs, BFGSHessianScales scales, Output bq) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  ArrayRequire(!space.Overlaps(bq, q) && !space.Overlaps(bq, y) &&
                   !space.Overlaps(bq, bs),
               ArrayErrorCode::kAliasing);
  const auto a = scales.gradient * space.Dotc(y, q);
  const auto b = scales.image * space.Dotc(bs, q);
  ArrayRequire(std::isfinite(a) && std::isfinite(b), ArrayErrorCode::kNumeric);
  space.Axpy(a, y, bq);
  space.Axpy(-b, bs, bq);
}

template <class Space>
constexpr auto BFGSWorkspace(const Space& space, std::size_t capacity,
                             std::size_t limit = kMaxAllocation) {
  static_assert(std::same_as<typename Space::Scalar, double>,
                "BFGS needs real geometry, including for complex storage");
  ArrayRequire(capacity > 0, ArrayErrorCode::kShape);
  const auto twice = ArrayMultiply(2, capacity);
  return SolverWorkspacePlan<Space>::Prepare(space, ArraySizeAdd(twice, 2),
                                             twice, 0, 0, {}, limit);
}

template <class Space>
std::size_t ValidateBFGSHistory(const SolverWorkspace<Space>& workspace,
                                BFGSHistory history) {
  static_assert(std::same_as<typename Space::Scalar, double>);
  const auto count = workspace.Plan().Vectors();
  ArrayRequire(count >= 4 && count % 2 == 0, ArrayErrorCode::kWorkspace);
  const auto capacity = (count - 2) / 2;
  ArrayRequire(workspace.Small().size() >= 2 * capacity,
               ArrayErrorCode::kWorkspace);
  ArrayRequire(history.size <= capacity && history.first < capacity,
               ArrayErrorCode::kBounds);
  return capacity;
}

// s and y must be in the same fixed real coordinate frame as retained history.
// After a manifold rebase, transport every pair consistently or reset history.
template <class Space, class Step, class Difference>
BFGSUpdateReport PushBFGSHistoryInto(const Space& space,
                                     SolverWorkspace<Space>& workspace,
                                     BFGSHistory history, Step step,
                                     Difference gradient_difference,
                                     double curvature_tolerance = 1e-10) {
  const auto capacity = ValidateBFGSHistory(workspace, history);
  ArrayRequire(std::isfinite(curvature_tolerance) && curvature_tolerance >= 0 &&
                   curvature_tolerance < 1,
               ArrayErrorCode::kNumeric);
  space.ValidateVector(step);
  space.ValidateVector(gradient_difference);
  workspace.CheckDisjoint(step, gradient_difference);
  const double sn = space.Norm(step), yn = space.Norm(gradient_difference);
  const double sy = space.Dotc(step, gradient_difference);
  BFGSUpdateReport report{history, false, sy};
  if (!std::isfinite(sn) || !std::isfinite(yn) || !std::isfinite(sy) ||
      sn == 0 || yn == 0 || sy <= 0 || (sy / sn) / yn <= curvature_tolerance ||
      !std::isfinite(1 / sy)) {
    return report;
  }
  const auto position = (history.first + history.size) % capacity;
  auto block = workspace.Vectors();
  space.Copy(step, space.Column(block, position));
  space.Copy(gradient_difference, space.Column(block, capacity + position));
  workspace.Small()[position] = 1 / sy;
  if (history.size == capacity) {
    history.first = (history.first + 1) % capacity;
  } else {
    ++history.size;
  }
  report.history = history;
  report.accepted = true;
  return report;
}

// initial(q,r) applies a stable SPD inverse model in the same real geometry.
// This computes a direction, not a step acceptance or convergence decision.
template <class Space, class InitialInverse, class Gradient, class Output>
BFGSDirectionReport BFGSDirectionInto(const Space& space,
                                      SolverWorkspace<Space>& workspace,
                                      BFGSHistory history,
                                      InitialInverse&& initial,
                                      Gradient gradient, Output output) {
  const auto capacity = ValidateBFGSHistory(workspace, history);
  space.ValidateVector(gradient);
  space.ValidateVector(output);
  workspace.CheckDisjoint(gradient, output);
  ArrayRequire(!space.Overlaps(gradient, output), ArrayErrorCode::kAliasing);
  ValidateSolverPreconditioner(initial, space, output, workspace);
  auto block = workspace.Vectors();
  auto q = space.Column(block, 2 * capacity);
  auto r = space.Column(block, 2 * capacity + 1);
  const auto rho = workspace.Small().first(capacity);
  const auto alpha = workspace.Small().subspan(capacity, capacity);
  BFGSDirectionReport report;
  const double norm = space.Norm(gradient);
  if (!std::isfinite(norm)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (norm == 0) {
    space.Fill(output);
    report.output_valid = true;
    return report;
  }
  space.Copy(gradient, q);
  for (std::size_t i = history.size; i-- > 0;) {
    const auto p = (history.first + i) % capacity;
    alpha[p] = rho[p] * space.Dotc(space.Column(block, p), q);
    space.Axpy(-alpha[p], space.Column(block, capacity + p), q);
  }
  if (!SolverFiniteNorm(space, q)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  try {
    if (!SolverInvoke(initial, space.ReadOnly(q), r)) {
      report.status = SolverStatus::kPreconditionerFailure;
      return report;
    }
  } catch (...) {
    report.status = SolverStatus::kPreconditionerFailure;
    return report;
  }
  for (std::size_t i = 0; i < history.size; ++i) {
    const auto p = (history.first + i) % capacity;
    const auto beta = rho[p] * space.Dotc(space.Column(block, capacity + p), r);
    space.Axpy(alpha[p] - beta, space.Column(block, p), r);
  }
  report.norm = space.Norm(r);
  report.directional_derivative = -space.Dotc(gradient, r);
  if (!std::isfinite(report.norm) ||
      !std::isfinite(report.directional_derivative)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (report.directional_derivative >= 0) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  space.Scale(-1, r);
  space.Copy(r, output);
  report.output_valid = true;
  return report;
}

}  // namespace autoqc

#endif  // AUTOQC_UTILS_NEWTON_HPP
