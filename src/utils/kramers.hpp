#ifndef AUTOQC_UTILS_KRAMERS_HPP
#define AUTOQC_UTILS_KRAMERS_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

struct KramersSubspaceReport {
  double basis_defect = 0, dual_defect = 0, duality_defect = 0;
};
// Complex elements, including input packing and a reused permutation check.
inline std::size_t KramersSubspaceWorkspace(std::size_t n, std::size_t rank) {
  ArrayRequire(n % 2 == 0 && rank % 2 == 0 && rank <= n,
               ArrayErrorCode::kShape);
  ArrayRequire(n <= as<std::size_t>(std::numeric_limits<int>::max()),
               ArrayErrorCode::kOverflow);
  return std::max(n, ArraySizeAdd(ArrayMultiply(4, ArrayMultiply(n, rank)),
                                  ArrayMultiply(rank, rank)));
}

// Paired AO order [u,Theta u], Theta²=-1. For biorthogonal factors B†D=I,
// P=B D† commutes with Theta when both factor ranges are Theta-closed:
// Rb=D†Theta B, Rd=B†Theta D and Rb Rd†=I follows from biorthogonality.
// No particular gauge/pairing of the factor columns is required.
// Defects use coordinate max norms (not an invariant metric error bound).
// Inputs are unchanged; scratch is exclusive and may change on failure.
inline KramersSubspaceReport KramersSubspaceDefect(
    std::span<const std::size_t> order,
    NDArray<const std::complex<double>, 2> basis,
    NDArray<const std::complex<double>, 2> dual,
    std::span<std::complex<double>> scratch) {
  using C = std::complex<double>;
  const auto n = basis.shape()[0], rank = basis.shape()[1];
  ArrayRequire(
      dual.shape()[0] == n && dual.shape()[1] == rank && order.size() == n,
      ArrayErrorCode::kShape);
  const auto needed = KramersSubspaceWorkspace(n, rank);
  ArrayRequire(scratch.size() >= needed, ArrayErrorCode::kWorkspace);
  scratch = scratch.first(needed);
  ArrayCheckScratch(scratch, basis, dual);
  ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                   order.data(), order.size_bytes()),
               ArrayErrorCode::kAliasing);
  auto seen = scratch.first(n);
  std::ranges::fill(seen, C{});
  for (const auto i : order) {
    ArrayRequire(i < n, ArrayErrorCode::kBounds);
    ArrayRequire(seen[i] == C{}, ArrayErrorCode::kLayout);
    seen[i] = 1.;
  }
  if (!rank) {
    return {};
  }
  const auto count = ArrayMultiply(n, rank);
  const NDArray<C, 2> b(scratch.first(count), {n, rank}),
      d(scratch.subspan(count, count), {n, rank}),
      theta(scratch.subspan(2 * count, count), {n, rank}),
      product(scratch.subspan(3 * count, count), {n, rank}),
      rotation(scratch.subspan(4 * count), {rank, rank});
  CopyInto(basis, b);
  CopyInto(dual, d);
  const auto scale = [](const auto& input) {
    double value = 0;
    for (const auto x : input.Storage()) {
      const double magnitude = std::abs(x);
      ArrayRequire(std::isfinite(magnitude), ArrayErrorCode::kNumeric);
      value = std::max(value, magnitude);
    }
    ArrayRequire(value > 0, ArrayErrorCode::kNumeric);
    return value;
  };
  const double b_scale = scale(b), d_scale = scale(d);
  KramersSubspaceReport report;
  MatmulInto(b.Adjoint(), d, rotation);
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      const double error = std::abs(rotation.At({i, j}) - C(i == j));
      ArrayRequire(std::isfinite(error), ArrayErrorCode::kNumeric);
      report.duality_defect = std::max(report.duality_defect, error);
    }
  }
  const auto reverse = [&](const auto& input) {
    for (std::size_t i = 0; i < n / 2; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        theta.At({order[i], j}) = -std::conj(input.At({order[n / 2 + i], j}));
        theta.At({order[n / 2 + i], j}) = std::conj(input.At({order[i], j}));
      }
    }
  };
  const auto defect = [&](double magnitude) {
    double maximum = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const double error = std::abs(theta.Storage()[i] / magnitude -
                                    product.Storage()[i] / magnitude);
      ArrayRequire(std::isfinite(error), ArrayErrorCode::kNumeric);
      maximum = std::max(maximum, error);
    }
    return maximum;
  };
  reverse(b);
  MatmulInto(d.Adjoint(), theta, rotation);
  MatmulInto(b, rotation, product);
  report.basis_defect = defect(b_scale);
  reverse(d);
  MatmulInto(b.Adjoint(), theta, rotation);
  MatmulInto(d, rotation, product);
  report.dual_defect = defect(d_scale);
  return report;
}

#ifdef AUTOQC_USE_ZQUATEV
extern "C" int AutoqcZquatev(int dimension, std::complex<double>* matrix,
                             double* values);
#endif

struct KramersEigenWorkspaceSize {
  LapackWorkspaceSize controlled;
  std::size_t external_bytes = 0;
  std::size_t Bytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(
            ArrayMultiply(controlled.scalar, sizeof(std::complex<double>)),
            ArrayMultiply(controlled.real, sizeof(double))),
        external_bytes);
  }
};

// Upstream 1c9249f uses int matrix offsets and allocates its own temporary.
// Bytes includes that known allocation, but excludes BLAS and caller payloads.
inline KramersEigenWorkspaceSize KramersEighWorkspace(
    std::size_t dimension, std::size_t byte_limit = kMaxAllocation) {
  ArrayRequire(dimension % 2 == 0);
  const auto square = ArrayMultiply(dimension, dimension);
  ArrayRequire(square <= as<std::size_t>(std::numeric_limits<int>::max()),
               ArrayErrorCode::kOverflow);
  KramersEigenWorkspaceSize size{
      {square, dimension / 2, 0},
      dimension
          ? ArrayMultiply(ArraySizeAdd(6100, ArrayMultiply(223, dimension / 2)),
                          sizeof(std::complex<double>))
          : 0};
  ArrayRequire(size.Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
  return size;
}

// Validate the full paired representation, including the normally unused half.
inline void KramersCheckHermitian(NDArray<const std::complex<double>, 2> input,
                                  double relative_tolerance, int threads = 1) {
  ArrayRequire(threads > 0, ArrayErrorCode::kThread);
  const auto dimension = input.shape()[0], half = dimension / 2;
  ArrayRequire(input.shape()[1] == dimension && dimension % 2 == 0);
  ArrayRequire(std::isfinite(relative_tolerance) && relative_tolerance >= 0,
               ArrayErrorCode::kNumeric);
  // A cheap sufficient bound. Near the boundary use the full complex norm.
  const auto inside = [](std::complex<double> z, double limit) {
    return std::abs(z.real()) <= .5 * limit && std::abs(z.imag()) <= .5 * limit;
  };
  double scale = 0;
  bool valid = true;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1 &&            \
                                                      omp_get_level() == 0) \
    schedule(static) reduction(&& : valid) reduction(max : scale)
#endif
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = 0; j < dimension; ++j) {
      const auto z = input.At({i, j});
      if (inside(z, scale)) {
        continue;
      }
      const double magnitude = std::abs(z);
      valid = valid && std::isfinite(magnitude);
      scale = std::max(scale, magnitude);
    }
  }
  ArrayRequire(valid, ArrayErrorCode::kNumeric);
  // Scale before subtraction to avoid overflow for large finite inputs.
  if (scale > 0) {
    const auto scaled = [&](std::size_t i, std::size_t j) {
      return input.At({i, j}) / scale;
    };
    const auto within = [&](std::complex<double> z) {
      return inside(z, relative_tolerance) || std::abs(z) <= relative_tolerance;
    };
    // Swapping i/j only negates and conjugates the same Hermitian defect.
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1 &&            \
                                                      omp_get_level() == 0) \
    schedule(static, 8) reduction(&& : valid)
#endif
    for (auto i = 0UZ; i < dimension; ++i) {
      for (auto j = 0UZ; j <= i; ++j) {
        valid = valid && within(scaled(i, j) - std::conj(scaled(j, i)));
      }
      if (i < half) {
        for (auto j = 0UZ; j < half; ++j) {
          valid =
              valid &&
              within(scaled(i + half, j + half) - std::conj(scaled(i, j))) &&
              within(scaled(i, j + half) + std::conj(scaled(i + half, j)));
        }
      }
    }
    ArrayRequire(valid, ArrayErrorCode::kNumeric);
  }
}

// Standard Hermitian problem in explicit paired basis [u, Theta u]:
// H=[A,-conj(B); B,conj(A)], A=A^dagger, B=-B^T (not anti-Hermitian).
// Returns n independent ascending eigenvalues and 2n columns [U,Theta U].
// Full input is validated; arbitrary local strides are packed. No projection.
// Output remains unchanged on preflight/backend failure. Vendor allocation
// exceptions propagate. Workspace and outputs must be private to each call.
inline int KramersEighInto(
    NDArray<const std::complex<double>, 2> input, NDArray<double, 1> values,
    NDArray<std::complex<double>, 2> vectors,
    LapackWorkspace<std::complex<double>> workspace,
    std::size_t byte_limit = kMaxAllocation,
    double relative_tolerance = 512 * std::numeric_limits<double>::epsilon(),
    int threads = 1) {
  ArrayRequire(!vectors.IsConjugated(), ArrayErrorCode::kLayout);
  const auto dimension = input.shape()[0], half = dimension / 2;
  ArrayRequire(input.shape()[1] == dimension && values.Size() == half &&
               vectors.shape()[0] == dimension &&
               vectors.shape()[1] == dimension);
  const auto needed = KramersEighWorkspace(dimension, byte_limit);
  ArrayRequire(std::isfinite(relative_tolerance) && relative_tolerance >= 0,
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(values, input, vectors);
  ArrayCheckOutput(vectors, input);
  ArrayLapackSpace(workspace, needed.controlled, input, values, vectors);
  KramersCheckHermitian(input, relative_tolerance, threads);
  if (!dimension) {
    return 0;
  }
#ifdef AUTOQC_USE_ZQUATEV
  const auto packed = ArrayColumnMatrix(workspace.scalar, dimension, dimension);
  // KramersCheckHermitian already validated both halves for finiteness.
  using Complex = std::complex<double>;
  ArrayCopyWithThreads(input, packed, Complex{1}, Complex{}, threads);
#ifdef _OPENMP
  if (omp_get_level() != 0) {
    threads = 1;
  }
#endif
  BlasThreadScope scope(threads);
  const int info =
      AutoqcZquatev(as<int>(dimension), packed.data(), workspace.real.data());
  if (info) {
    return info;
  }
  for (auto value : workspace.real.first(half)) {
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
  }
  for (auto value : workspace.scalar.first(needed.controlled.scalar)) {
    ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                 ArrayErrorCode::kNumeric);
  }
  ArrayCopyWithThreads(packed, vectors, Complex{1}, Complex{}, threads);
  CopyInto(NDArray<const double, 1>(workspace.real.first(half), {half}),
           values);
  return 0;
#else
  return std::to_underlying(LapackError::kUnavailable);
#endif
}

inline KramersEigenWorkspaceSize KramersGeneralizedEighWorkspace(
    std::size_t dimension, std::size_t byte_limit = kMaxAllocation) {
  auto size = KramersEighWorkspace(dimension);
  size.controlled.scalar = ArrayMultiply(4, size.controlled.scalar);
  size.controlled.real = dimension;
  ArrayRequire(size.Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
  return size;
}

struct KramersEigenReport {
  std::size_t rank = 0;  // Retained complex dimension, always even.
  int info = 0;
};

// Prepare once for a fixed metric; the caller owns and retains the transform.
inline KramersEigenWorkspaceSize KramersMetricWorkspace(
    std::size_t dimension, std::size_t byte_limit = kMaxAllocation) {
  auto size = KramersEighWorkspace(dimension);
  size.controlled.scalar = ArrayMultiply(2, size.controlled.scalar);
  size.controlled.real = dimension;
  ArrayRequire(size.Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
  return size;
}

// First rank columns are X=[U,Theta U], X† S X=I; unused columns are zero.
// Drop complete pairs, and publish only after numerical validation succeeds.
inline KramersEigenReport KramersMetricInto(
    NDArray<const std::complex<double>, 2> overlap,
    NDArray<std::complex<double>, 2> transform,
    LapackWorkspace<std::complex<double>> workspace,
    double metric_cutoff = 1e-12, std::size_t byte_limit = kMaxAllocation,
    double relative_tolerance = 512 * std::numeric_limits<double>::epsilon()) {
  using Complex = std::complex<double>;
  const auto dimension = overlap.shape()[0], half = dimension / 2;
  ArrayRequire(!transform.IsConjugated(), ArrayErrorCode::kLayout);
  ArrayRequire(overlap.shape()[1] == dimension &&
               transform.shape()[0] == dimension &&
               transform.shape()[1] == dimension);
  ArrayRequire(
      std::isfinite(metric_cutoff) && metric_cutoff > 0 && metric_cutoff < 1,
      ArrayErrorCode::kNumeric);
  const auto needed = KramersMetricWorkspace(dimension, byte_limit);
  ArrayCheckOutput(transform, overlap);
  ArrayLapackSpace(workspace, needed.controlled, overlap, transform);
  const auto square = dimension * dimension;
  const NDArray<Complex, 2> staged(workspace.scalar.first(square),
                                   {dimension, dimension});
  const NDArray<double, 1> eigen(workspace.real.first(half), {half});
  const int info = KramersEighInto(overlap, eigen, staged,
                                   {workspace.scalar.subspan(square, square),
                                    workspace.real.subspan(half, half),
                                    {}},
                                   kMaxAllocation, relative_tolerance);
  if (info || !dimension) {
    return {0, info};
  }
  const double maximum = eigen.At({half - 1});
  ArrayRequire(maximum > 0 && eigen.At({0}) / maximum >= -relative_tolerance,
               ArrayErrorCode::kNumeric);
  std::size_t first = 0;
  while (eigen.At({first}) / maximum <= metric_cutoff) {
    ++first;
  }
  const auto pairs = half - first, rank = 2 * pairs;
  // Separate halves: compacting partners early can overwrite unread U columns.
  for (std::size_t block = 0; block < 2; ++block) {
    for (std::size_t j = 0; j < pairs; ++j) {
      const double norm = std::sqrt(eigen.At({first + j}));
      for (std::size_t i = 0; i < dimension; ++i) {
        const auto value = staged.At({i, block * half + first + j}) / norm;
        ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                     ArrayErrorCode::kNumeric);
        staged.At({i, block * pairs + j}) = value;
      }
    }
  }
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = rank; j < dimension; ++j) {
      staged.At({i, j}) = Complex{};
    }
  }
  CopyInto(staged, transform);
  return {rank, 0};
}

// Canonical metric whitening in complete pairs. For retained rank 2r, the
// first 2r output columns are [U,Theta U], and the first r values are valid.
// Other columns/values are zero. With rank loss the projected equation holds;
// the full AO residual need not vanish outside the retained metric subspace.
inline KramersEigenReport KramersGeneralizedEighInto(
    NDArray<const std::complex<double>, 2> h,
    NDArray<const std::complex<double>, 2> overlap, NDArray<double, 1> values,
    NDArray<std::complex<double>, 2> vectors,
    LapackWorkspace<std::complex<double>> workspace,
    double metric_cutoff = 1e-12, std::size_t byte_limit = kMaxAllocation,
    double relative_tolerance = 512 * std::numeric_limits<double>::epsilon()) {
  using Complex = std::complex<double>;
  const auto dimension = h.shape()[0], half = dimension / 2;
  ArrayRequire(!vectors.IsConjugated(), ArrayErrorCode::kLayout);
  ArrayRequire(h.shape()[1] == dimension && overlap.shape()[0] == dimension &&
               overlap.shape()[1] == dimension && values.Size() == half &&
               vectors.shape()[0] == dimension &&
               vectors.shape()[1] == dimension);
  ArrayRequire(
      std::isfinite(metric_cutoff) && metric_cutoff > 0 && metric_cutoff < 1,
      ArrayErrorCode::kNumeric);
  const auto needed = KramersGeneralizedEighWorkspace(dimension, byte_limit);
  ArrayCheckOutput(values, h, overlap, vectors);
  ArrayCheckOutput(vectors, h, overlap);
  ArrayLapackSpace(workspace, needed.controlled, h, overlap, values, vectors);
  KramersCheckHermitian(h, relative_tolerance);
  if (!dimension) {
    return {};
  }
  const auto square = dimension * dimension;
  const auto matrix = [&](std::size_t slot, std::size_t rows,
                          std::size_t cols) {
    return NDArray<Complex, 2>(
        workspace.scalar.subspan(slot * square, rows * cols), {rows, cols});
  };
  const LapackWorkspace<Complex> eig_work{
      workspace.scalar.subspan(3 * square, square),
      workspace.real.subspan(half, half),
      {}};
  const auto metric = KramersMetricInto(
      overlap, matrix(1, dimension, dimension),
      {workspace.scalar.subspan(2 * square, 2 * square), workspace.real, {}},
      metric_cutoff, kMaxAllocation, relative_tolerance);
  if (metric.info) {
    return metric;
  }
  const auto rank = metric.rank, pairs = rank / 2;
  // Compact the private transform for the existing contiguous GEMM path.
  auto full_x = matrix(1, dimension, dimension);
  auto x = matrix(1, dimension, rank);
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      x.At({i, j}) = full_x.At({i, j});
    }
  }
  BlasThreadScope scope(1);
  auto packed_h = matrix(2, dimension, dimension);
  CopyInto(h, packed_h);
  auto product = matrix(3, dimension, rank);
  MatmulInto(packed_h, x, product);
  auto reduced = matrix(0, rank, rank);
  MatmulInto(x.Adjoint(), product, reduced);
  auto eigenvectors = matrix(2, rank, rank);
  const NDArray<double, 1> retained_values(workspace.real.first(pairs),
                                           {pairs});
  const int info =
      KramersEighInto(reduced.AsConst(), retained_values, eigenvectors,
                      eig_work, kMaxAllocation, relative_tolerance);
  if (info) {
    return {0, info};
  }
  auto result = matrix(0, dimension, rank);
  MatmulInto(x, eigenvectors, result);
  for (auto value : result.Storage()) {
    ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                 ArrayErrorCode::kNumeric);
  }
  // Publish only after all computations and validation have succeeded.
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = 0; j < dimension; ++j) {
      vectors.At({i, j}) = j < rank ? result.At({i, j}) : Complex{};
    }
  }
  for (std::size_t i = 0; i < half; ++i) {
    values.At({i}) = i < pairs ? retained_values.At({i}) : 0;
  }
  return {rank, 0};
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_KRAMERS_HPP
