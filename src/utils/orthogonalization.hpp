#ifndef AUTOQC_UTILS_ORTHOGONALIZATION_HPP
#define AUTOQC_UTILS_ORTHOGONALIZATION_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class GramSchmidt : std::uint8_t { kMgs2, kCgs2 };
struct OrthogonalizationOptions {
  GramSchmidt method = GramSchmidt::kMgs2;
  double absolute_cutoff = 0, relative_cutoff = 1e-12;
  void Validate() const {
    ArrayRequire(method <= GramSchmidt::kCgs2, ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(absolute_cutoff) && absolute_cutoff >= 0 &&
                     std::isfinite(relative_cutoff) && relative_cutoff >= 0 &&
                     relative_cutoff < 1,
                 ArrayErrorCode::kNumeric);
  }
};
struct OrthogonalizationReport {
  SolverStatus status = SolverStatus::kConverged;
  std::size_t rank = 0, dropped = 0;
  double original_norm = 0, remaining_norm = 0, threshold = 0;
  bool reorthogonalized = false;
};
constexpr std::size_t OrthogonalizeVectorWorkspace(std::size_t basis_columns) {
  return ArraySizeAdd(basis_columns, 0);
}
constexpr std::size_t OrthogonalizeBlockWorkspace(std::size_t old_columns,
                                                  std::size_t columns) {
  return ArraySizeAdd(ArrayMultiply(old_columns, columns),
                      ArrayMultiply(3, columns));
}
template <class Space, class Vector>
void SolverNormalize(const Space& space, Vector vector, double norm) {
  using Scalar = typename Space::Scalar;
  const double minimum = std::numeric_limits<double>::min();
  if (norm < minimum) {
    space.Scale(Scalar(1 / minimum), vector);
    space.Scale(Scalar(minimum / norm), vector);
  } else {
    space.Scale(Scalar(1 / norm), vector);
  }
}

// The projection callbacks can read a bounded segment of a stored Q column.
template <class Space, class W, class Project, class Dot, class Subtract,
          class SubtractSet = std::nullptr_t>
static OrthogonalizationReport OrthogonalizeProjectionsInto(
    const Space& space, W w, std::span<typename Space::Scalar> h,
    std::span<typename Space::Scalar> scratch, std::size_t n,
    const OrthogonalizationOptions& options, SolverWorkCounts* counts,
    Project&& project, Dot&& dot, Subtract&& subtract,
    SubtractSet&& subtract_set = nullptr) {
  using Scalar = typename Space::Scalar;
  OrthogonalizationReport report;
  report.original_norm = SolverNorm(space, w, counts);
  if (!std::isfinite(report.original_norm)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  report.threshold = std::max(options.absolute_cutoff,
                              options.relative_cutoff * report.original_norm);
  std::fill_n(h.begin(), n, Scalar{});
  for (int pass = 0; pass < 2; ++pass) {
    const bool projected =
        options.method == GramSchmidt::kCgs2 && n && project(scratch.first(n));
    if (projected && counts) {
      ++counts->reductions;
    }
    for (std::size_t j = 0; j < n; ++j) {
      if (!projected) {
        scratch[j] = dot(j);
        if (counts) {
          ++counts->reductions;
        }
      }
      if (!SolverFinite(scratch[j])) {
        report.status = SolverStatus::kNonfinite;
        return report;
      }
      h[j] += scratch[j];
      if (options.method == GramSchmidt::kMgs2) {
        subtract(j, scratch[j]);
      }
    }
    if (options.method == GramSchmidt::kCgs2) {
      if constexpr (std::is_same_v<SubtractSet, std::nullptr_t>) {
        for (std::size_t j = 0; j < n; ++j) {
          subtract(j, scratch[j]);
        }
      } else {
        subtract_set(scratch.first(n));
      }
    }
  }
  report.reorthogonalized = true;
  report.remaining_norm = SolverNorm(space, w, counts);
  if (!std::isfinite(report.remaining_norm)) {
    report.status = SolverStatus::kNonfinite;
  } else if (report.remaining_norm <= report.threshold) {
    report.dropped = 1;
  } else {
    SolverNormalize(space, w, report.remaining_norm);
    report.rank = 1;
  }
  return report;
}

// Q must already be orthonormal. h accumulates BOTH passes. A dropped vector
// remains the unnormalised residual; no random replacement is performed.
template <class Space, class Q, class W>
OrthogonalizationReport OrthogonalizeVectorInto(
    const Space& space, Q q, W w, std::span<typename Space::Scalar> h,
    std::span<typename Space::Scalar> scratch,
    OrthogonalizationOptions options = {}, SolverWorkCounts* counts = nullptr) {
  using Scalar = typename Space::Scalar;
  options.Validate();
  space.ValidateBlock(q);
  space.ValidateVector(w);
  const auto n = space.Columns(q);
  ArrayRequire(h.size() >= n && scratch.size() >= n,
               ArrayErrorCode::kWorkspace);
  ArrayRequire(!space.Overlaps(q, w), ArrayErrorCode::kAliasing);
  space.CheckStorage(std::as_writable_bytes(h), q);
  space.CheckStorage(std::as_writable_bytes(h), w);
  space.CheckStorage(std::as_writable_bytes(scratch), q);
  space.CheckStorage(std::as_writable_bytes(scratch), w);
  ArrayRequire(!ArrayRangesOverlap(h.data(), h.size_bytes(), scratch.data(),
                                   scratch.size_bytes()),
               ArrayErrorCode::kAliasing);
  return OrthogonalizeProjectionsInto(
      space, w, h, scratch, n, options, counts,
      [&](std::span<Scalar> out) {
        if constexpr (requires { space.ProjectVectorInto(q, w, out); }) {
          space.ProjectVectorInto(q, w, out);
          return true;
        }
        return false;
      },
      [&](std::size_t j) { return space.Dotc(space.Column(q, j), w); },
      [&](std::size_t j, Scalar value) {
        space.Axpy(-value, space.Column(q, j), w);
      });
}

// Q_old H + W_new R reconstructs the original W up to the explicitly dropped
// residuals. R retains coefficients of dependent input columns. accepted[k]
// identifies the original column of the k-th compacted W_new direction.
template <class Space, class Q, class W>
OrthogonalizationReport OrthogonalizeBlockInto(
    const Space& space, Q old, W w, NDArray<typename Space::Scalar, 2> h,
    NDArray<typename Space::Scalar, 2> r, std::span<int> accepted,
    std::span<typename Space::Scalar> scratch,
    OrthogonalizationOptions options = {}, SolverWorkCounts* counts = nullptr) {
  using Scalar = typename Space::Scalar;
  options.Validate();
  space.ValidateBlock(old);
  space.ValidateBlock(w);
  const auto previous = space.Columns(old), columns = space.Columns(w);
  const auto block_count = ArrayMultiply(previous, columns);
  const auto needed = OrthogonalizeBlockWorkspace(previous, columns);
  ArrayRequire(scratch.size() >= needed && accepted.size() >= columns,
               ArrayErrorCode::kWorkspace);
  ArrayRequire(columns <= as<std::size_t>(std::numeric_limits<int>::max()),
               ArrayErrorCode::kOverflow);
  ArrayRequire(h.shape()[0] == previous && h.shape()[1] == columns &&
               r.shape()[0] == columns && r.shape()[1] == columns);
  ArrayRequire(!space.Overlaps(old, w), ArrayErrorCode::kAliasing);
  ArrayCheckOutput(h, r);
  ArrayCheckOutput(r);
  for (const auto bytes :
       {std::as_writable_bytes(h.Storage()),
        std::as_writable_bytes(r.Storage()), std::as_writable_bytes(scratch),
        std::as_writable_bytes(accepted)}) {
    space.CheckStorage(bytes, old);
    space.CheckStorage(bytes, w);
  }
  ArrayCheckScratch(scratch, h, r);
  ArrayCheckScratch(accepted, h, r);
  ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                   accepted.data(), accepted.size_bytes()),
               ArrayErrorCode::kAliasing);
  auto projection =
      ArrayColumnMatrix(scratch.first(block_count), previous, columns);
  auto original_norms = scratch.subspan(block_count + 2 * columns, columns);
  for (std::size_t j = 0; j < columns; ++j) {
    const auto norm = SolverNorm(space, space.Column(w, j), counts);
    if (!std::isfinite(norm)) {
      return {SolverStatus::kNonfinite};
    }
    original_norms[j] = Scalar(norm);
  }
  FillInto(h, Scalar{});
  FillInto(r, Scalar{});
  // Block projection uses the adapter's fused Gram/Combine implementation.
  for (int pass = 0; pass < 2; ++pass) {
    space.GramInto(old, w, projection);
    if (counts) {
      ++counts->reductions;
    }
    space.CombineInto(old, projection, w, Scalar{-1}, Scalar{1});
    CopyInto(projection, h, Scalar{1}, Scalar{1});
  }
  OrthogonalizationReport report;
  auto coefficients = scratch.subspan(block_count, columns);
  auto temporary = scratch.subspan(block_count + columns, columns);
  for (std::size_t j = 0; j < columns; ++j) {
    auto vector = space.Column(w, j);
    auto column_options = options;
    column_options.absolute_cutoff =
        std::max(options.absolute_cutoff,
                 options.relative_cutoff * std::real(original_norms[j]));
    const auto one = OrthogonalizeVectorInto(
        space, space.Slice(w, 0, report.rank), vector, coefficients, temporary,
        column_options, counts);
    if (one.status != SolverStatus::kConverged) {
      report.status = one.status;
      return report;
    }
    for (std::size_t i = 0; i < report.rank; ++i) {
      r.At({i, j}) = coefficients[i];
    }
    report.remaining_norm =
        std::max(report.remaining_norm, one.rank ? 0 : one.remaining_norm);
    if (one.rank) {
      r.At({report.rank, j}) = Scalar(one.remaining_norm);
      if (report.rank != j) {
        space.Copy(vector, space.Column(w, report.rank));
      }
      accepted[report.rank++] = as<int>(j);
    } else {
      ++report.dropped;
    }
  }
  report.reorthogonalized = true;
  return report;
}

template <class Space, class Q, class W>
OrthogonalizationReport OrthogonalizeVectorInto(
    const Space& space, Q q, W w, std::span<typename Space::Scalar> projections,
    OrthogonalizationOptions options = {}) {
  const BlasThreadScope threads(SolverThreads({}));
  auto lease = AcquireDefaultResources();
  auto scratch = AllocateSolverBuffer<typename Space::Scalar>(
      lease->GetAllocator(), OrthogonalizeVectorWorkspace(space.Columns(q)));
  return OrthogonalizeVectorInto(space, q, w, projections, scratch.Span(),
                                 options);
}

template <class Space, class Q, class W>
OrthogonalizationReport OrthogonalizeBlockInto(
    const Space& space, Q q, W w,
    NDArray<typename Space::Scalar, 2> projections,
    NDArray<typename Space::Scalar, 2> triangular, std::span<int> accepted,
    OrthogonalizationOptions options = {}) {
  const BlasThreadScope threads(SolverThreads({}));
  auto lease = AcquireDefaultResources();
  auto scratch = AllocateSolverBuffer<typename Space::Scalar>(
      lease->GetAllocator(),
      OrthogonalizeBlockWorkspace(space.Columns(q), space.Columns(w)));
  return OrthogonalizeBlockInto(space, q, w, projections, triangular, accepted,
                                scratch.Span(), options);
}

template <LapackScalar T>
struct SolverRotation {
  double cosine = 1;
  T sine{}, result{};
};
// The LAPACK LARTG convention, evaluated with scaled components (no squares
// of unscaled magnitudes). c is real, G=[[c,s],[-conj(s),c]].
template <LapackScalar T>
SolverRotation<T> SolverGivens(T f, T g) {
  ArrayRequire(SolverFinite(f) && SolverFinite(g), ArrayErrorCode::kNumeric);
  if (g == T{}) {
    return {1, {}, f};
  }
  const double scale =
      std::max({std::abs(std::real(f)), std::abs(std::imag(f)),
                std::abs(std::real(g)), std::abs(std::imag(g))});
  const T fs = f / scale, gs = g / scale;
  const double af = std::abs(fs), ag = std::abs(gs), norm = std::hypot(af, ag);
  if (af == 0) {
    return {0, SolverConjugate(gs) / ag, T(ag * scale)};
  }
  const T phase = fs / af;
  return {af / norm, phase * (SolverConjugate(gs) / norm),
          (phase * norm) * scale};
}
template <class T>
void SolverRotate(const SolverRotation<T>& rotation, T& x, T& y) {
  const T first = rotation.cosine * x + rotation.sine * y;
  y = -SolverConjugate(rotation.sine) * x + rotation.cosine * y;
  x = first;
}

template <LapackScalar T = double>
LapackWorkspaceSize QrWorkspace(std::size_t m, std::size_t n,
                                bool optimal = true) {
  const auto rank = std::min(m, n);
  return ArrayLapackSize<T>(
      LapackQrWorkspace<T>(m, n, optimal),
      ArraySizeAdd(ArraySizeAdd(ArrayMultiply(m, n), ArrayMultiply(rank, n)),
                   rank));
}
// Economy Householder QR. No columns are dropped, even when A is rank
// deficient. The complete relation A=QR is preserved; rank decisions are a
// separate SVD.
template <class A, LapackScalar T>
int QrInto(const A& a, NDArray<T, 2> q, NDArray<T, 2> r,
           LapackWorkspace<T> workspace) {
  ArrayRequire(a.Rank() == 2);
  const auto m = a.shape()[0], n = a.shape()[1], rank = std::min(m, n);
  ArrayRequire(q.shape()[0] == m && q.shape()[1] == rank &&
               r.shape()[0] == rank && r.shape()[1] == n);
  ArrayCheckOutput(q, a, r);
  ArrayCheckOutput(r, a);
  ArrayLapackSpace(workspace, QrWorkspace<T>(m, n, false), a, q, r);
  if (!rank) {
    FillInto(q, T{});
    FillInto(r, T{});
    return 0;
  }
  auto matrix = ArrayColumnMatrix(workspace.scalar, m, n);
  auto triangular = ArrayColumnMatrix(workspace.scalar.subspan(m * n), rank, n);
  auto tau = workspace.scalar.subspan(m * n + rank * n, rank);
  auto work = workspace.scalar.subspan(m * n + rank * n + rank);
  ArrayPackFinite(a, matrix);
  int info =
      LapackQr(int(m), int(n), matrix.data(), tau.data(), work.data(),
               int(std::min(work.size(), BlasCapabilities::kIntegerLimit)));
  if (info) {
    return info;
  }
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < rank; ++i) {
      triangular.At({i, j}) = i <= j ? matrix.At({i, j}) : T{};
    }
  }
  info = LapackQr(int(m), int(n), matrix.data(), tau.data(), work.data(),
                  int(std::min(work.size(), BlasCapabilities::kIntegerLimit)),
                  true);
  if (!info) {
    auto economy =
        NDArray<T, 2>(matrix.Storage(), {m, rank}, {1, std::ptrdiff_t(m)});
    CopyInto(economy, q);
    CopyInto(triangular, r);
  }
  return info;
}
template <class A, LapackScalar T>
int QrInto(const A& a, NDArray<T, 2> q, NDArray<T, 2> r) {
  const BlasThreadScope threads(SolverThreads({}));
  ArrayRequire(a.Rank() == 2);
  const auto size = QrWorkspace<T>(a.shape()[0], a.shape()[1]);
  auto lease = AcquireDefaultResources();
  auto scalar = AllocateSolverBuffer<T>(lease->GetAllocator(), size.scalar);
  return QrInto(a, q, r, LapackWorkspace<T>{scalar.Span(), {}, {}});
}

struct HermitianCheck {
  double scale = 0, defect = 0;
  bool finite = true;

  template <class T>
  void ObservePair(T first, T second) {
    const auto a = std::abs(first), b = std::abs(second);
    const auto delta = std::abs(first - SolverConjugate(second));
    finite &= SolverFinite(first) && SolverFinite(second) && std::isfinite(a) &&
              std::isfinite(b) && std::isfinite(delta);
    scale = std::max({scale, a, b});
    defect = std::max(defect, delta);
  }
};
template <class A>
HermitianCheck CheckSolverHermitian(const A& a) {
  ArrayRequire(a.Rank() == 2 && a.shape()[0] == a.shape()[1]);
  HermitianCheck check;
  for (std::size_t i = 0; i < a.shape()[0]; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      check.ObservePair(a.At({i, j}), a.At({j, i}));
    }
  }
  return check;
}

enum class Whitening : std::uint8_t { kCanonical, kSymmetric, kCholesky };
struct WhiteningOptions {
  Whitening method = Whitening::kCanonical;
  double absolute_cutoff = 0, relative_cutoff = 1e-12;
  // Negative-spectrum tolerance is independent from rank truncation.
  double negative_absolute = 0;
  double negative_relative = 128 * std::numeric_limits<double>::epsilon();
  double hermitian_relative = 128 * std::numeric_limits<double>::epsilon();
  void Validate() const {
    ArrayRequire(method <= Whitening::kCholesky, ArrayErrorCode::kLayout);
    for (auto value : {absolute_cutoff, relative_cutoff, negative_absolute,
                       negative_relative, hermitian_relative}) {
      ArrayRequire(std::isfinite(value) && value >= 0,
                   ArrayErrorCode::kNumeric);
    }
    ArrayRequire(relative_cutoff < 1, ArrayErrorCode::kNumeric);
  }
};
struct WhiteningReport {
  SolverStatus status = SolverStatus::kConverged;
  std::size_t rank = 0;
  double threshold = 0, smallest = 0, largest = 0, hermitian_defect = 0;
  bool spectrum_available = false;
  int backend_info = 0;
};
template <LapackScalar T = double>
LapackWorkspaceSize WhiteningWorkspace(std::size_t n, bool optimal = true) {
  return ArrayLapackSize<T>(EighWorkspace<T>(n, optimal),
                            ArrayMultiply(2, ArrayMultiply(n, n)), n);
}

// Canonical output has logical shape n*rank in the first rank columns of the
// supplied capacity. Extra columns are zero. Symmetric requires full rank.
// No projection or diagonal shift is introduced on an indefinite metric.
template <class A, LapackScalar T>
WhiteningReport WhitenInto(const A& metric, NDArray<T, 2> transform,
                           NDArray<double, 1> spectrum,
                           LapackWorkspace<T> workspace,
                           WhiteningOptions options = {}) {
  options.Validate();
  ArrayRequire(metric.Rank() == 2 && metric.shape()[0] == metric.shape()[1]);
  const auto n = metric.shape()[0], capacity = transform.shape()[1];
  ArrayRequire(transform.shape()[0] == n && capacity <= n &&
               spectrum.Size() == n);
  ArrayCheckOutput(transform, metric, spectrum);
  ArrayCheckOutput(spectrum, metric);
  ArrayLapackSpace(workspace, WhiteningWorkspace<T>(n, false), metric,
                   transform, spectrum);
  const auto check = CheckSolverHermitian(metric);
  WhiteningReport report;
  report.hermitian_defect = check.defect;
  if (!check.finite) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (check.defect > options.hermitian_relative * check.scale) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  if (!n) {
    return report;
  }
  auto vectors = ArrayColumnMatrix(workspace.scalar, n, n);
  auto candidate = ArrayColumnMatrix(workspace.scalar.subspan(n * n), n, n);
  auto eigenvalues = NDArray<double, 1>(workspace.real.first(n), {n});
  auto backend =
      LapackWorkspace<T>{workspace.scalar.subspan(2 * n * n),
                         workspace.real.subspan(n), workspace.integer};
  if (options.method == Whitening::kCholesky) {
    ArrayRequire(capacity == n);
    ArrayPackFinite(metric, vectors);
    report.backend_info = LapackCholesky(int(n), vectors.data());
    if (report.backend_info) {
      report.status = report.backend_info > 0 ? SolverStatus::kInvalidAssumption
                                              : SolverStatus::kBackendFailure;
      return report;
    }
    FillInto(candidate, T{});
    for (std::size_t i = 0; i < n; ++i) {
      candidate.At({i, i}) = T{1};
    }
    report.backend_info = LapackTriangularSolve(int(n), int(n), vectors.data(),
                                                candidate.data(), true);
    if (report.backend_info) {
      report.status = SolverStatus::kBackendFailure;
      return report;
    }
    report.rank = n;
  } else {
    report.backend_info = EighInto(metric, eigenvalues, vectors, backend);
    if (report.backend_info) {
      report.status = SolverStatus::kBackendFailure;
      return report;
    }
    report.spectrum_available = true;
    report.smallest = eigenvalues.At({0});
    report.largest = eigenvalues.At({n - 1});
    const auto spectral_scale =
        std::max(std::abs(report.smallest), std::abs(report.largest));
    if (report.smallest <
        -std::max(options.negative_absolute,
                  options.negative_relative * spectral_scale)) {
      report.status = SolverStatus::kInvalidAssumption;
      return report;
    }
    report.threshold =
        std::max(options.absolute_cutoff,
                 options.relative_cutoff * std::max(0., report.largest));
    for (std::size_t j = 0; j < n; ++j) {
      report.rank += eigenvalues.At({j}) > report.threshold;
    }
    ArrayRequire(capacity >= report.rank, ArrayErrorCode::kWorkspace);
    if (options.method == Whitening::kSymmetric && report.rank != n) {
      report.status = SolverStatus::kInvalidAssumption;
      return report;
    }
    if (options.method == Whitening::kSymmetric) {
      ArrayRequire(capacity == n);
    }
    FillInto(candidate, T{});
    std::size_t kept = 0;
    for (std::size_t k = 0; k < n; ++k) {
      if (eigenvalues.At({k}) <= report.threshold) {
        continue;
      }
      const auto factor = 1 / std::sqrt(eigenvalues.At({k}));
      for (std::size_t i = 0; i < n; ++i) {
        candidate.At({i, kept}) = vectors.At({i, k}) * factor;
      }
      ++kept;
    }
    if (options.method == Whitening::kSymmetric) {
      // The Eigh packing slot is dead here and already included in the query.
      auto product = ArrayColumnMatrix(backend.scalar, n, n);
      MatmulInto(vectors.Conjugate(), candidate.TransposeView({1, 0}),
                 product.TransposeView({1, 0}));
      candidate = product;
    }
  }
  auto active =
      NDArray<T, 2>(candidate.Storage(), {n, capacity}, {1, std::ptrdiff_t(n)});
  CopyInto(active, transform);
  if (report.spectrum_available) {
    CopyInto(eigenvalues, spectrum);
  }
  return report;
}
template <class A, LapackScalar T>
WhiteningReport WhitenInto(const A& metric, NDArray<T, 2> transform,
                           NDArray<double, 1> spectrum,
                           WhiteningOptions options = {}) {
  const BlasThreadScope threads(SolverThreads({}));
  ArrayRequire(metric.Rank() == 2);
  const auto size = WhiteningWorkspace<T>(metric.shape()[0]);
  auto lease = AcquireDefaultResources();
  auto scalar = AllocateSolverBuffer<T>(lease->GetAllocator(), size.scalar);
  auto real = AllocateSolverBuffer<double>(lease->GetAllocator(), size.real);
  return WhitenInto(metric, transform, spectrum,
                    LapackWorkspace<T>{scalar.Span(), real.Span(), {}},
                    options);
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_ORTHOGONALIZATION_HPP
