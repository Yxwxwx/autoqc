#ifndef AUTOQC_UTILS_SYMMETRY_BASIS_HPP
#define AUTOQC_UTILS_SYMMETRY_BASIS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/group_action.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Copy-major, then row-major within each irrep. Copy is not a CG channel or
// a Kramers partner; convention identifies the representation's row gauge.
struct SymmetryBasisLabel {
  std::uint64_t convention = 0;
  std::size_t copy = 0;
  std::uint16_t irrep = std::numeric_limits<std::uint16_t>::max(), row = 0;
  bool operator==(const SymmetryBasisLabel&) const = default;
};

struct MonomialSALCWorkspaceSize {
  std::size_t scalar = 0, index = 0;
  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(ArrayMultiply(scalar, sizeof(std::complex<double>)),
                        ArrayMultiply(index, sizeof(std::size_t)));
  }
};

template <class Group>
constexpr MonomialSALCWorkspaceSize MonomialSALCWorkspace(std::size_t n) {
  const auto orbit = std::min(n, Group::kOrder);
  MonomialSALCWorkspaceSize size{
      ArraySizeAdd(ArrayMultiply(orbit, orbit), ArrayMultiply(3, orbit)),
      orbit};
  (void)ArrayMultiply(n, ArrayMultiply(n, sizeof(std::complex<double>)));
  (void)ArrayMultiply(n, sizeof(SymmetryBasisLabel));
  (void)size.Bytes();
  return size;
}

// Shape/order checks do not certify the columns' numerical covariance.
template <class Group>
std::size_t CheckSymmetryBasisLabels(
    std::span<const SymmetryBasisLabel> labels) {
  static_assert(Group::kIrrepCount <=
                std::numeric_limits<std::uint16_t>::max());
  std::size_t maximum_copies = 0, column = 0;
  for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
    std::size_t copies = 0;
    const auto d = Group::Dimension(irrep);
    ArrayRequire(d > 0, ArrayErrorCode::kLayout);
    while (column < labels.size() && labels[column].irrep == irrep) {
      ArrayRequire(d <= labels.size() - column, ArrayErrorCode::kLayout);
      for (unsigned row = 0; row < d; ++row) {
        const auto& label = labels[column++];
        ArrayRequire(label.convention == Group::kConvention &&
                         label.irrep == irrep && label.row == row &&
                         label.copy == copies,
                     ArrayErrorCode::kLayout);
      }
      ++copies;
    }
    maximum_copies = std::max(maximum_copies, copies);
  }
  ArrayRequire(column == labels.size(), ArrayErrorCode::kLayout);
  return maximum_copies;
}

// Every writable buffer is disjoint from the maps and from every other buffer.
template <class Group, std::size_t count>
void SymmetryBasisCheckStorage(
    const MonomialGroupAction<Group>& action,
    NDArray<std::complex<double>, 2> output,
    const std::array<std::span<std::byte>, count>& buffers) {
  ArrayCheckOutput(output);
  ArrayRequire(!output.IsDistributed() && !output.IsConjugated(),
               ArrayErrorCode::kLayout);
  ArrayCheckScratch(std::span(&action, 1), output);
  for (std::size_t i = 0; i < count; ++i) {
    ArrayCheckScratch(buffers[i], output);
    ArrayRequire(!ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(),
                                     &action, sizeof(action)),
                 ArrayErrorCode::kAliasing);
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(
          !ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(),
                              buffers[j].data(), buffers[j].size_bytes()),
          ArrayErrorCode::kAliasing);
    }
  }
  for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
    for (auto map : {std::as_bytes(action.Destinations(g)),
                     std::as_bytes(action.Phases(g))}) {
      ArrayCheckScratch(map, output);
      for (auto buffer : buffers) {
        ArrayRequire(!ArrayRangesOverlap(buffer.data(), buffer.size_bytes(),
                                         map.data(), map.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
}

// Full Euclidean SALCs from P_mn=d/|G| sum_g conj(D_mn(g)) U(g).
// Only the current coordinate orbit is orthogonalized. P_r0 generates every
// row from the same normalized copy, fixing relative phases without sorting
// eigenvectors of accidentally degenerate operators. All storage is borrowed.
template <class Group>
void MonomialSALCInto(const MonomialGroupAction<Group>& action,
                      NDArray<std::complex<double>, 2> output,
                      std::span<SymmetryBasisLabel> labels,
                      std::span<std::complex<double>> scalar,
                      std::span<std::size_t> indices,
                      double tolerance = 1e-12) {
  using C = std::complex<double>;
  const auto n = action.Dimension();
  const auto size = MonomialSALCWorkspace<Group>(n);
  ArrayRequire(
      output.shape()[0] == n && output.shape()[1] == n && labels.size() == n,
      ArrayErrorCode::kShape);
  ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < 1,
               ArrayErrorCode::kNumeric);
  ArrayRequire(scalar.size() >= size.scalar && indices.size() >= size.index,
               ArrayErrorCode::kWorkspace);
  scalar = scalar.first(size.scalar);
  indices = indices.first(size.index);
  SymmetryBasisCheckStorage(
      action, output,
      std::array{std::as_writable_bytes(labels), std::as_writable_bytes(scalar),
                 std::as_writable_bytes(indices)});
  FillInto(output, C{});
  std::size_t column = 0;
  for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
    const auto d = Group::Dimension(irrep);
    std::size_t copies = 0;
    for (std::size_t seed = 0; seed < n; ++seed) {
      bool canonical = true;
      std::size_t orbit = 0;
      for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
        const auto dest = action.Destinations(g)[seed];
        if (dest < seed) {
          canonical = false;
          break;
        }
        if (std::find(indices.data(), indices.data() + orbit, dest) ==
            indices.data() + orbit) {
          indices[orbit++] = dest;
        }
      }
      if (!canonical) {
        continue;
      }
      std::sort(indices.data(), indices.data() + orbit);
      const NDArraySpace<C> space(orbit);
      auto q = space.Bind(scalar.first(orbit * orbit), orbit);
      auto candidate = scalar.subspan(orbit * orbit, orbit);
      auto h = scalar.subspan(orbit * orbit + orbit, orbit);
      auto work = scalar.subspan(orbit * orbit + 2 * orbit, orbit);
      std::size_t accepted = 0;
      for (std::size_t k = 0; k < orbit; ++k) {
        std::fill(candidate.begin(), candidate.end(), C{});
        for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
          const auto dest = action.Destinations(g)[indices[k]];
          const auto pos =
              std::lower_bound(indices.data(), indices.data() + orbit, dest) -
              indices.data();
          candidate[pos] += std::conj(C(Group::Representation(irrep, g)[0])) *
                            MonomialQuarterTurn(action.Phases(g)[indices[k]],
                                                C(double(d) / Group::kOrder));
        }
        const NDArray<C, 1> vector(candidate, {orbit});
        const auto report = OrthogonalizeVectorInto(
            space, space.Slice(q, 0, accepted), vector, h, work,
            OrthogonalizationOptions{GramSchmidt::kMgs2, tolerance, tolerance});
        ArrayRequire(report.status == SolverStatus::kConverged,
                     ArrayErrorCode::kNumeric);
        if (!report.rank) {
          continue;
        }
        ArrayRequire(d <= n - column, ArrayErrorCode::kLayout);
        CopyInto(vector, space.Column(q, accepted++));
        for (unsigned row = 0; row < d; ++row) {
          labels[column + row] = {Group::kConvention, copies, irrep,
                                  static_cast<std::uint16_t>(row)};
          for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
            const C weight =
                std::conj(C(Group::Representation(irrep, g)[row * d])) *
                (double(d) / Group::kOrder);
            for (std::size_t p = 0; p < orbit; ++p) {
              output.At({action.Destinations(g)[indices[p]], column + row}) +=
                  weight * MonomialQuarterTurn(action.Phases(g)[indices[p]],
                                               candidate[p]);
            }
          }
        }
        column += d;
        ++copies;
      }
    }
  }
  ArrayRequire(column == n, ArrayErrorCode::kLayout);
}

// Actual U(g)B=B D(g), including every row. Supports rectangular retained
// bases.
template <class Group>
double SymmetryBasisCovarianceError(
    const MonomialGroupAction<Group>& action,
    NDArray<const std::complex<double>, 2> basis,
    std::span<const SymmetryBasisLabel> labels) {
  CheckSymmetryBasisLabels<Group>(labels);
  MonomialCheckMatrix(basis, action.Dimension(), labels.size());
  double error = 0;
  for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
    for (std::size_t j = 0; j < labels.size(); ++j) {
      const auto& label = labels[j];
      const auto d = Group::Dimension(label.irrep);
      const auto matrix = Group::Representation(label.irrep, g);
      for (std::size_t p = 0; p < action.Dimension(); ++p) {
        const auto dest = action.Destinations(g)[p];
        std::complex<double> right{};
        for (unsigned row = 0; row < d; ++row) {
          right += basis.At({dest, j - label.row + row}) *
                   std::complex<double>(matrix[row * d + label.row]);
        }
        error =
            std::max(error, std::abs(MonomialQuarterTurn(action.Phases(g)[p],
                                                         basis.At({p, j})) -
                                     right));
      }
    }
  }
  return error;
}

struct SymmetryEighReport {
  SolverStatus status = SolverStatus::kConverged;
  double hermitian_defect = 0, schur_defect = 0;
  int backend_info = 0;
  double time_reversal_defect = 0;
};

template <class Group>
LapackWorkspaceSize SymmetryEighWorkspace(
    std::span<const SymmetryBasisLabel> labels) {
  const auto copies = CheckSymmetryBasisLabels<Group>(labels);
  return EighWorkspace<std::complex<double>>(copies, false);
}

template <class T>
NDArray<T, 2> SymmetryCopyBlock(NDArray<T, 2> matrix, std::size_t start,
                                std::size_t count, unsigned dimension) {
  const auto origin = ArrayAdd(static_cast<std::ptrdiff_t>(matrix.Origin()),
                               matrix.Offset(std::array{start, start}));
  return {matrix.Storage(),
          {count, count},
          {ArrayStrideProduct(dimension, matrix.strides()[0]),
           ArrayStrideProduct(dimension, matrix.strides()[1])},
          static_cast<std::size_t>(origin),
          matrix.IsConjugated()};
}

// Absolute scalar/Schur defect in an already verified adapted frame.
// This checks the operator,not whether the labels describe the physical basis.
template <class Group>
double SymmetrySchurDefect(NDArray<const std::complex<double>, 2> matrix,
                           std::span<const SymmetryBasisLabel> labels) {
  CheckSymmetryBasisLabels<Group>(labels);
  MonomialCheckMatrix(matrix, labels.size(), labels.size());
  double error = 0;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    for (std::size_t j = 0; j < labels.size(); ++j) {
      const auto expected =
          labels[i].irrep == labels[j].irrep && labels[i].row == labels[j].row
              ? matrix.At({i - labels[i].row, j - labels[j].row})
              : std::complex<double>{};
      const double value = std::abs(matrix.At({i, j}) - expected);
      if (!std::isfinite(value)) {
        return std::numeric_limits<double>::infinity();
      }
      error = std::max(error, value);
    }
  }
  return error;
}

// Internal numerical kernel: callers preflight storage and establish the
// Hermitian scalar domain. Metric congruence uses its existing source/Schur
// and final Gram checks; external scalar matrices use SymmetryEighInto.
// Metric whitening only consumes row-zero vectors and builds its own complete
// candidate; do not materialize rows that it would immediately replace.
template <class Group, bool replicate_rows = true>
int SymmetryEighCopiesInto(NDArray<const std::complex<double>, 2> matrix,
                           std::span<const SymmetryBasisLabel> labels,
                           NDArray<double, 1> values,
                           NDArray<std::complex<double>, 2> vectors,
                           LapackWorkspace<std::complex<double>> workspace) {
  using C = std::complex<double>;
  const auto n = labels.size();
  if constexpr (replicate_rows) {
    FillInto(vectors, C{});
  }
  for (std::size_t start = 0; start < n;) {
    const auto irrep = labels[start].irrep;
    const auto d = Group::Dimension(irrep);
    auto end = start;
    while (end < n && labels[end].irrep == irrep) {
      end += d;
    }
    const auto count = (end - start) / d;
    const auto block = SymmetryCopyBlock(matrix, start, count, d);
    const auto origin = ArrayAdd(static_cast<std::ptrdiff_t>(values.Origin()),
                                 values.Offset(std::array{start}));
    const NDArray<double, 1> block_values(
        values.Storage(), {count}, {ArrayStrideProduct(d, values.strides()[0])},
        static_cast<std::size_t>(origin));
    const auto block_vectors = SymmetryCopyBlock(vectors, start, count, d);
    const auto info = EighInto(block, block_values, block_vectors, workspace);
    if (info) {
      return info;
    }
    for (std::size_t i = start; i < end; i += d) {
      ArrayRequire(std::isfinite(values.At({i})), ArrayErrorCode::kNumeric);
      for (unsigned row = 1; row < d; ++row) {
        values.At({i + row}) = values.At({i});
        if constexpr (replicate_rows) {
          for (std::size_t j = start; j < end; j += d) {
            vectors.At({i + row, j + row}) = vectors.At({i, j});
          }
        }
      }
    }
    start = end;
  }
  return 0;
}

template <class Group>
struct SymmetrySchurEigensolver {
  static auto Workspace(std::span<const SymmetryBasisLabel> labels) {
    return SymmetryEighWorkspace<Group>(labels);
  }
  static double ReversalDefect(NDArray<const std::complex<double>, 2>,
                               std::span<const SymmetryBasisLabel>) {
    return 0;
  }
  template <bool replicate_rows>
  static int Execute(NDArray<const std::complex<double>, 2> matrix,
                     std::span<const SymmetryBasisLabel> labels,
                     NDArray<double, 1> values,
                     NDArray<std::complex<double>, 2> vectors,
                     LapackWorkspace<std::complex<double>> workspace, double) {
    return SymmetryEighCopiesInto<Group, replicate_rows>(matrix, labels, values,
                                                         vectors, workspace);
  }
};

// Scalar operator in an already validated adapted frame; labels alone cannot
// certify that physical frame. Each copy eigenvector is repeated on all rows.
// Values stay in irrep/copy order. Preflight/numeric input rejection preserves
// outputs; backend failure may leave partial results. No averaging/projection.
template <class Group, class Eigen = SymmetrySchurEigensolver<Group>>
SymmetryEighReport SymmetryEighInto(
    NDArray<const std::complex<double>, 2> matrix,
    std::span<const SymmetryBasisLabel> labels, NDArray<double, 1> values,
    NDArray<std::complex<double>, 2> vectors,
    LapackWorkspace<std::complex<double>> workspace, double tolerance = 1e-10) {
  const auto n = labels.size();
  CheckSymmetryBasisLabels<Group>(labels);
  const auto size = Eigen::Workspace(labels);
  ArrayRequire(!matrix.IsDistributed() && !vectors.IsDistributed() &&
                   !values.IsDistributed() && !vectors.IsConjugated(),
               ArrayErrorCode::kLayout);
  ArrayRequire(matrix.shape()[0] == n && matrix.shape()[1] == n &&
                   vectors.shape()[0] == n && vectors.shape()[1] == n &&
                   values.Size() == n,
               ArrayErrorCode::kShape);
  ArrayRequire(n <= BlasCapabilities::kIntegerLimit, ArrayErrorCode::kOverflow);
  ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < 1,
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(vectors, matrix, values);
  ArrayCheckOutput(values, matrix);
  ArrayLapackSpace(workspace, size, matrix, values, vectors);
  ArrayCheckScratch(labels, vectors, values);
  for (auto scratch :
       {std::as_bytes(workspace.scalar), std::as_bytes(workspace.real),
        std::as_bytes(workspace.integer)}) {
    ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                     labels.data(), labels.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  SymmetryEighReport report;
  const auto hermitian = CheckSolverHermitian(matrix);
  report.hermitian_defect = hermitian.defect;
  if (!hermitian.finite) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  report.schur_defect = SymmetrySchurDefect<Group>(matrix, labels);
  if (hermitian.defect > tolerance * hermitian.scale ||
      report.schur_defect > tolerance * hermitian.scale) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  report.time_reversal_defect = Eigen::ReversalDefect(matrix, labels);
  if (report.time_reversal_defect > tolerance) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  report.backend_info = Eigen::template Execute<true>(
      matrix, labels, values, vectors, workspace, tolerance);
  if (report.backend_info) {
    report.status = SolverStatus::kBackendFailure;
  }

  return report;
}

struct SymmetryMetricReport {
  WhiteningReport metric;
  double basis_covariance = 0, basis_gram = 0, metric_invariance = 0;
  double schur_defect = 0, final_gram = 0, final_covariance = 0;
  double basis_pairing_defect = 0, time_reversal_defect = 0;
  double final_pairing_defect = 0;
};

// Six n*n slots: product, Schur matrix, copy eigenvectors, candidate and two
// shared packing slots. Backend workspace is for the largest copy block only.
// This conservative layout also supports conjugate/negative-stride inputs.
template <class Group, class Eigen = SymmetrySchurEigensolver<Group>>
LapackWorkspaceSize SymmetryMetricWorkspace(
    std::span<const SymmetryBasisLabel> labels) {
  return ArrayLapackSize<std::complex<double>>(
      Eigen::Workspace(labels),
      ArrayMultiply(6, ArrayMultiply(labels.size(), labels.size())),
      labels.size());
}

// Canonical S-orthonormal basis. Only a scalar Schur metric is supported:
// the same copy-space eigenvectors and cutoff are applied to every irrep row.
// No averaging or symmetry projection is performed. On numeric/backend failure
// outputs are invalid; all predictable layout/alias/workspace errors precede
// writes. First report.metric.rank columns are active, remaining columns zero.
template <class Group, class Eigen = SymmetrySchurEigensolver<Group>>
SymmetryMetricReport SymmetryMetricInto(
    const MonomialGroupAction<Group>& action,
    NDArray<const std::complex<double>, 2> basis,
    std::span<const SymmetryBasisLabel> labels,
    NDArray<const std::complex<double>, 2> metric,
    NDArray<std::complex<double>, 2> output,
    std::span<SymmetryBasisLabel> output_labels, NDArray<double, 1> spectrum,
    LapackWorkspace<std::complex<double>> workspace,
    WhiteningOptions options = {}, double tolerance = 1e-10) {
  using C = std::complex<double>;
  const auto n = action.Dimension(), square = ArrayMultiply(n, n);
  options.Validate();
  ArrayRequire(options.method == Whitening::kCanonical,
               ArrayErrorCode::kLayout);
  ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < 1,
               ArrayErrorCode::kNumeric);
  ArrayRequire(basis.shape()[0] == n && basis.shape()[1] == n &&
                   metric.shape()[0] == n && metric.shape()[1] == n &&
                   output.shape()[0] == n && output.shape()[1] == n &&
                   labels.size() == n && output_labels.size() == n &&
                   spectrum.Size() == n,
               ArrayErrorCode::kShape);
  ArrayRequire(!basis.IsDistributed() && !metric.IsDistributed() &&
                   !spectrum.IsDistributed(),
               ArrayErrorCode::kLayout);
  const auto needed = SymmetryMetricWorkspace<Group, Eigen>(labels);
  ArrayCheckOutput(output, basis, metric, spectrum);
  ArrayCheckOutput(spectrum, basis, metric);
  ArrayLapackSpace(workspace, needed, basis, metric, output, spectrum);
  ArrayCheckScratch(output_labels, basis, metric, spectrum);
  ArrayCheckScratch(labels, output, spectrum);
  const std::array buffers{std::as_writable_bytes(output_labels),
                           std::as_writable_bytes(workspace.scalar),
                           std::as_writable_bytes(workspace.real),
                           std::as_writable_bytes(workspace.integer),
                           std::as_writable_bytes(spectrum.Storage())};
  SymmetryBasisCheckStorage(action, output, buffers);
  for (auto buffer : buffers) {
    ArrayRequire(!ArrayRangesOverlap(buffer.data(), buffer.size_bytes(),
                                     labels.data(), labels.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  // Preflight the backend integer range even for directly addressable inputs.
  ArrayRequire(n <= BlasCapabilities::kIntegerLimit, ArrayErrorCode::kOverflow);
  SymmetryMetricReport report;
  auto& result = report.metric;
  const auto reject = [&]() {
    result.status = SolverStatus::kInvalidAssumption;
    return report;
  };
  if (!n) {
    return report;
  }
  const auto hermitian = CheckSolverHermitian(metric);
  result.hermitian_defect = hermitian.defect;
  if (!hermitian.finite) {
    result.status = SolverStatus::kNonfinite;
    return report;
  }
  if (hermitian.defect > options.hermitian_relative * hermitian.scale) {
    return reject();
  }
  report.basis_covariance = SymmetryBasisCovarianceError(action, basis, labels);
  report.metric_invariance = action.InvarianceError(metric);
  if (report.basis_covariance > tolerance ||
      report.metric_invariance > tolerance * hermitian.scale) {
    return reject();
  }
  const auto matrix = [n, square](std::span<C> memory) {
    return NDArray<C, 2>(memory.first(square), {n, n});
  };
  auto product = matrix(workspace.scalar);
  auto schur = matrix(workspace.scalar.subspan(square));
  auto vectors = matrix(workspace.scalar.subspan(2 * square));
  auto candidate = matrix(workspace.scalar.subspan(3 * square));
  const auto pack = workspace.scalar.subspan(4 * square, 2 * square);
  const auto adjoint = basis.Conjugate().TransposeView({1, 0});
  MatmulInto(adjoint, basis, product, pack);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (!std::isfinite(std::abs(product.At({i, j})))) {
        result.status = SolverStatus::kNonfinite;
        return report;
      }
      report.basis_gram =
          std::max(report.basis_gram, std::abs(product.At({i, j}) - C(i == j)));
    }
  }
  if (report.basis_gram > tolerance) {
    return reject();
  }
  MatmulInto(metric, basis, product, pack);
  MatmulInto(adjoint, product, schur, pack);
  const auto eigenvalues = workspace.real.first(n);
  const LapackWorkspace<C> backend{workspace.scalar.subspan(6 * square),
                                   workspace.real.subspan(n),
                                   workspace.integer};
  double schur_scale = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const auto value = schur.At({i, j});
      if (!std::isfinite(std::abs(value))) {
        result.status = SolverStatus::kNonfinite;
        return report;
      }
      const C expected =
          labels[i].irrep == labels[j].irrep && labels[i].row == labels[j].row
              ? schur.At({i - labels[i].row, j - labels[j].row})
              : C{};
      schur_scale = std::max(schur_scale, std::abs(value));
      report.schur_defect =
          std::max(report.schur_defect, std::abs(value - expected));
    }
  }
  if (report.schur_defect > tolerance * schur_scale) {
    return reject();
  }
  report.time_reversal_defect = Eigen::ReversalDefect(schur.AsConst(), labels);
  if (report.time_reversal_defect > tolerance) {
    return reject();
  }
  result.backend_info = Eigen::template Execute<false>(
      schur.AsConst(), labels, NDArray<double, 1>(eigenvalues, {n}), vectors,
      backend, tolerance);
  if (result.backend_info) {
    result.status = SolverStatus::kBackendFailure;
    return report;
  }
  result.spectrum_available = true;
  result.smallest = *std::min_element(eigenvalues.begin(), eigenvalues.end());
  result.largest = *std::max_element(eigenvalues.begin(), eigenvalues.end());
  if (result.smallest < -std::max(options.negative_absolute,
                                  options.negative_relative *
                                      std::max(std::abs(result.smallest),
                                               std::abs(result.largest)))) {
    return reject();
  }
  result.threshold =
      std::max(options.absolute_cutoff,
               options.relative_cutoff * std::max(0., result.largest));
  FillInto(candidate, C{});
  std::fill(output_labels.begin(), output_labels.end(), SymmetryBasisLabel{});
  for (std::size_t start = 0; start < n;) {
    const auto irrep = labels[start].irrep;
    const auto d = Group::Dimension(irrep);
    auto end = start;
    while (end < n && labels[end].irrep == irrep) {
      end += d;
    }
    std::size_t kept = 0;
    for (std::size_t j = start; j < end; j += d) {
      if (eigenvalues[j] <= result.threshold) {
        continue;
      }
      const auto factor = 1 / std::sqrt(eigenvalues[j]);
      for (unsigned row = 0; row < d; ++row) {
        output_labels[result.rank + row] = {Group::kConvention, kept, irrep,
                                            static_cast<std::uint16_t>(row)};
        for (std::size_t i = start; i < end; i += d) {
          candidate.At({i + row, result.rank + row}) =
              vectors.At({i, j}) * factor;
        }
      }
      result.rank += d;
      ++kept;
    }
    start = end;
  }
  if (!result.rank) {
    return reject();
  }
  MatmulInto(basis, candidate, product, pack);
  auto active = NDArray<C, 2>(product.Storage(), {n, result.rank},
                              {std::ptrdiff_t(n), 1});
  auto applied =
      NDArray<C, 2>(schur.Storage(), {n, result.rank}, {std::ptrdiff_t(n), 1});
  auto gram = NDArray<C, 2>(candidate.Storage(), {result.rank, result.rank});
  MatmulInto(metric, active, applied, pack);
  MatmulInto(active.Conjugate().TransposeView({1, 0}), applied, gram, pack);
  for (std::size_t i = 0; i < result.rank; ++i) {
    for (std::size_t j = 0; j < result.rank; ++j) {
      if (!std::isfinite(std::abs(gram.At({i, j})))) {
        result.status = SolverStatus::kNonfinite;
        return report;
      }
      report.final_gram =
          std::max(report.final_gram, std::abs(gram.At({i, j}) - C(i == j)));
    }
  }
  report.final_covariance = SymmetryBasisCovarianceError(
      action, active.AsConst(), output_labels.first(result.rank));
  if (!std::isfinite(report.final_gram) || report.final_gram > tolerance ||
      report.final_covariance > tolerance) {
    return reject();
  }
  CopyInto(product, output);
  CopyInto(NDArray<const double, 1>(eigenvalues, {n}), spectrum);
  return report;
}

// Canonical pair layout for the first eight double groups. A real 1D irrep
// pairs copies, a complex 1D irrep pairs its dual sector, and a 2D irrep pairs
// rows. These counts alone do not certify a numerical time-reversal gauge.
template <class Group>
auto SymmetryKramersOffsets(std::span<const SymmetryBasisLabel> labels) {
  static_assert(Group::kDoubleGroup);
  CheckSymmetryBasisLabels<Group>(labels);
  std::array<std::size_t, Group::kIrrepCount + 1> offsets{};
  for (const auto& label : labels) {
    ArrayRequire(Group::CentralSign(label.irrep) == -1,
                 ArrayErrorCode::kLayout);
    ++offsets[label.irrep + 1];
  }
  for (std::size_t g = 0; g < Group::kIrrepCount; ++g) {
    offsets[g + 1] += offsets[g];
  }
  for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
    const auto count = offsets[g + 1] - offsets[g];
    const auto dual = Group::Dual(g);
    const auto d = Group::Dimension(g);
    ArrayRequire(dual < Group::kIrrepCount && Group::Dual(dual) == g &&
                     Group::Dimension(dual) == d &&
                     ((d == 1 && (dual != g || count % 2 == 0)) ||
                      (d == 2 && dual == g)),
                 ArrayErrorCode::kLayout);
    ArrayRequire(count == offsets[dual + 1] - offsets[dual],
                 ArrayErrorCode::kLayout);
  }
  return offsets;
}

template <class Group>
std::size_t SymmetryKramersBasisWorkspace(
    std::size_t rows, std::span<const SymmetryBasisLabel> labels) {
  (void)SymmetryKramersOffsets<Group>(labels);
  const auto rank = labels.size();
  ArrayRequire(rank <= rows, ArrayErrorCode::kShape);
  const auto count =
      ArraySizeAdd(ArrayMultiply(2, ArraySizeAdd(ArrayMultiply(rows, rank),
                                                 ArrayMultiply(rank, rank))),
                   ArrayMultiply(3, rank));
  (void)ArrayMultiply(count, sizeof(std::complex<double>));
  (void)ArrayMultiply(rank, sizeof(std::size_t));
  return count;
}

struct SymmetryKramersBasisReport {
  SolverStatus status = SolverStatus::kConverged;
  double source_gram = 0, source_covariance = 0, closure = 0;
  double final_gram = 0, final_covariance = 0, partner_defect = 0;
};

// Explicit unitary regauging of Euclidean-orthonormal adapted columns, not a
// projection of H or a certificate for a later metric/Fock/state. Output stays
// in canonical irrep/copy/row order; order=[A,Theta A] gives column indices.
// All rejection preserves output/order; scratch is exclusive and may change.
template <class Group>
SymmetryKramersBasisReport SymmetryKramersBasisInto(
    const MonomialGroupAction<Group>& action,
    const MonomialAntiunitaryAction& theta,
    NDArray<const std::complex<double>, 2> basis,
    std::span<const SymmetryBasisLabel> labels,
    NDArray<std::complex<double>, 2> output, std::span<std::size_t> order,
    std::span<std::complex<double>> scratch, double tolerance = 1e-10) {
  using C = std::complex<double>;
  const auto n = action.Dimension(), rank = labels.size();
  const auto offsets = SymmetryKramersOffsets<Group>(labels);
  const auto needed = SymmetryKramersBasisWorkspace<Group>(n, labels);
  ArrayRequire(theta.Dimension() == n && theta.SquareSign() == -1,
               ArrayErrorCode::kLayout);
  ArrayRequire(!basis.IsDistributed() && basis.shape()[0] == n &&
                   basis.shape()[1] == rank && output.shape()[0] == n &&
                   output.shape()[1] == rank && order.size() == rank,
               ArrayErrorCode::kShape);
  ArrayRequire(n <= BlasCapabilities::kIntegerLimit &&
                   rank <= BlasCapabilities::kIntegerLimit,
               ArrayErrorCode::kOverflow);
  ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < 1,
               ArrayErrorCode::kNumeric);
  ArrayRequire(scratch.size() >= needed, ArrayErrorCode::kWorkspace);
  const std::array buffers{std::as_writable_bytes(scratch),
                           std::as_writable_bytes(order)};
  SymmetryBasisCheckStorage(action, output, buffers);
  ArrayCheckOutput(output, basis);
  for (auto buffer : buffers) {
    ArrayCheckScratch(buffer, basis);
  }
  for (auto source :
       {std::as_bytes(labels), std::as_bytes(theta.Destinations()),
        std::as_bytes(theta.Phases()), std::as_bytes(std::span(&theta, 1))}) {
    ArrayCheckScratch(source, output);
    for (auto buffer : buffers) {
      ArrayRequire(!ArrayRangesOverlap(buffer.data(), buffer.size_bytes(),
                                       source.data(), source.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
  }
  ArrayRequire(theta.CommutationError(action) <= tolerance,
               ArrayErrorCode::kLayout);
  MonomialCheckMatrix(basis, n, rank);
  SymmetryKramersBasisReport report;
  if (!rank) {
    return report;
  }
  const auto nr = n * rank, square = rank * rank;
  const NDArray<C, 2> source(scratch.first(nr), {n, rank}),
      candidate(scratch.subspan(nr, nr), {n, rank}),
      reversal(scratch.subspan(2 * nr, square), {rank, rank}),
      q(scratch.subspan(2 * nr + square, square), {rank, rank});
  auto vector = scratch.subspan(2 * nr + 2 * square, rank);
  auto h = scratch.subspan(2 * nr + 2 * square + rank, rank);
  auto work = scratch.subspan(2 * nr + 2 * square + 2 * rank, rank);
  const auto reject = [&] {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  };
  const auto gram_error = [&](auto matrix) {
    double error = 0;
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        const auto value = matrix.At({i, j});
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        error = std::max(error, std::abs(value - C(i == j)));
      }
    }
    return error;
  };
  CopyInto(basis, source);
  MatmulInto(source.Adjoint(), source, q);
  report.source_gram = gram_error(q);
  report.source_covariance =
      SymmetryBasisCovarianceError(action, source.AsConst(), labels);
  if (report.source_gram > tolerance || report.source_covariance > tolerance) {
    return reject();
  }
  theta.ApplyInto(source.AsConst(), candidate);
  MatmulInto(source.Adjoint(), candidate, reversal);
  MatmulInto(source, reversal, candidate);
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t j = 0; j < rank; ++j) {
      const auto expected =
          MonomialQuarterTurn(theta.Phases()[p], std::conj(source.At({p, j})));
      report.closure = std::max(
          report.closure,
          std::abs(candidate.At({theta.Destinations()[p], j}) - expected));
    }
  }
  if (!std::isfinite(report.closure) || report.closure > tolerance) {
    return reject();
  }
  FillInto(q, C{});
  for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
    const auto start = offsets[g];
    const auto d = Group::Dimension(g);
    const auto count = (offsets[g + 1] - start) / d;
    const auto dual = Group::Dual(g);
    if (!count || dual < g) {
      continue;
    }
    if (dual != g) {
      for (std::size_t j = 0; j < count; ++j) {
        q.At({start + j, start + j}) = 1.;
        for (std::size_t i = offsets[dual]; i < offsets[dual + 1]; ++i) {
          q.At({i, offsets[dual] + j}) = reversal.At({i, start + j});
        }
      }
      continue;
    }
    const NDArraySpace<C> space(count);
    const auto block = SymmetryCopyBlock(q, start, count, d);
    std::size_t accepted = 0;
    for (std::size_t seed = 0; seed < count && accepted < count; ++seed) {
      for (unsigned part = 0; part < d && accepted < count; ++part) {
        auto v = vector.first(count);
        for (std::size_t i = 0; i < count; ++i) {
          const C e(i == seed);
          if (d == 1) {
            v[i] = e;
          } else {
            // R=P_01 Theta on row zero is a real structure (R^2=+1).
            const auto reversed =
                reversal.At({start + 2 * i + 1, start + 2 * seed});
            v[i] = part == 0 ? .5 * (e + reversed) : C(0, .5) * (e - reversed);
          }
        }
        const auto normalized = OrthogonalizeVectorInto(
            space, space.Slice(block, 0, accepted), NDArray<C, 1>(v, {count}),
            h.first(count), work.first(count),
            OrthogonalizationOptions{GramSchmidt::kMgs2, tolerance, tolerance});
        ArrayRequire(normalized.status == SolverStatus::kConverged,
                     ArrayErrorCode::kNumeric);
        if (!normalized.rank) {
          continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
          block.At({i, accepted}) = v[i];
          if (d == 2) {
            q.At({start + 2 * i + 1, start + 2 * accepted + 1}) = v[i];
          } else {
            C partner{};
            for (std::size_t j = 0; j < count; ++j) {
              partner += reversal.At({start + i, start + j}) * std::conj(v[j]);
            }
            block.At({i, accepted + 1}) = partner;
          }
        }
        accepted += d == 1 ? 2 : 1;
      }
    }
    if (accepted != count) {
      return reject();
    }
  }
  MatmulInto(source, q, candidate);
  MatmulInto(candidate.Adjoint(), candidate, reversal);
  report.final_gram = gram_error(reversal);
  report.final_covariance =
      SymmetryBasisCovarianceError(action, candidate.AsConst(), labels);
  const auto visit_pairs = [&](auto&& consume) {
    std::size_t pair = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const auto dual = Group::Dual(g);
      const auto start = offsets[g];
      if (dual < g) {
        continue;
      }
      for (std::size_t j = start; j < offsets[g + 1]; j += dual == g ? 2 : 1) {
        consume(j, dual == g ? j + 1 : offsets[dual] + j - start, pair++);
      }
    }
    ArrayRequire(2 * pair == rank, ArrayErrorCode::kLayout);
  };
  visit_pairs([&](std::size_t a, std::size_t b, std::size_t) {
    for (std::size_t p = 0; p < n; ++p) {
      const auto dest = theta.Destinations()[p];
      const auto phase = theta.Phases()[p];
      const auto ta =
          MonomialQuarterTurn(phase, std::conj(candidate.At({p, a})));
      const auto tb =
          MonomialQuarterTurn(phase, std::conj(candidate.At({p, b})));
      report.partner_defect = std::max(
          {report.partner_defect, std::abs(candidate.At({dest, b}) - ta),
           std::abs(candidate.At({dest, a}) + tb)});
    }
  });
  if (!std::isfinite(report.partner_defect) || report.final_gram > tolerance ||
      report.final_covariance > tolerance ||
      report.partner_defect > tolerance) {
    return reject();
  }
  CopyInto(candidate, output);
  visit_pairs([&](std::size_t a, std::size_t b, std::size_t pair) {
    order[pair] = a;
    order[rank / 2 + pair] = b;
  });
  return report;
}

// A matrix in the joint gauge has Theta e_j = sign(j) e_partner(j).
// This index rule is valid only after the actual basis/action was verified.
template <class Group>
struct SymmetryKramersEigensolver {
  using C = std::complex<double>;
  static auto Partner(const auto& offsets,
                      std::span<const SymmetryBasisLabel> labels,
                      std::size_t j) {
    const auto g = labels[j].irrep, dual = Group::Dual(g);
    const auto local = j - offsets[g];
    return std::pair{
        dual == g ? offsets[g] + (local ^ 1) : offsets[dual] + local,
        dual == g ? (local % 2 ? -1 : 1) : (g < dual ? 1 : -1)};
  }
  static KramersEigenWorkspaceSize Size(
      std::span<const SymmetryBasisLabel> labels) {
    const auto offsets = SymmetryKramersOffsets<Group>(labels);
    KramersEigenWorkspaceSize result;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const auto d = Group::Dimension(g);
      const auto m = (offsets[g + 1] - offsets[g]) / d;
      if (!m || Group::Dual(g) < g) {
        continue;
      }
      LapackWorkspaceSize size;
      if (d == 2) {
        const auto real = EighWorkspace<double>(m, false);
        size.real = ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(m, m)),
                                 ArraySizeAdd(real.scalar, real.real));
        size.integer = real.integer;
      } else if (Group::Dual(g) != g) {
        size = EighWorkspace<C>(m, false);
      } else {
        const auto paired = KramersEighWorkspace(m);
        size = ArrayLapackSize<C>(paired.controlled,
                                  ArrayMultiply(2, ArrayMultiply(m, m)), m / 2);
        result.external_bytes =
            std::max(result.external_bytes, paired.external_bytes);
      }
      result.controlled.scalar =
          std::max(result.controlled.scalar, size.scalar);
      result.controlled.real = std::max(result.controlled.real, size.real);
      result.controlled.integer =
          std::max(result.controlled.integer, size.integer);
    }
    (void)result.Bytes();
    return result;
  }
  static auto Workspace(std::span<const SymmetryBasisLabel> labels) {
    return Size(labels).controlled;
  }
  static double ReversalDefect(NDArray<const C, 2> matrix,
                               std::span<const SymmetryBasisLabel> labels) {
    const auto offsets = SymmetryKramersOffsets<Group>(labels);
    double scale = 0, error = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
      for (std::size_t j = 0; j < labels.size(); ++j) {
        scale = std::max(scale, std::abs(matrix.At({i, j})));
      }
    }
    if (scale == 0) {
      return 0;
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
      const auto [pi, si] = Partner(offsets, labels, i);
      for (std::size_t j = 0; j < labels.size(); ++j) {
        const auto [pj, sj] = Partner(offsets, labels, j);
        error = std::max(
            error,
            std::abs(matrix.At({pi, pj}) / scale -
                     double(si * sj) * std::conj(matrix.At({i, j}) / scale)));
      }
    }
    return error;
  }
  template <bool replicate_rows>
  static int Execute(NDArray<const C, 2> matrix,
                     std::span<const SymmetryBasisLabel> labels,
                     NDArray<double, 1> values, NDArray<C, 2> vectors,
                     LapackWorkspace<C> workspace, double tolerance) {
    const auto offsets = SymmetryKramersOffsets<Group>(labels);
    FillInto(vectors, C{});
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const auto start = offsets[g];
      const auto d = Group::Dimension(g);
      const auto m = (offsets[g + 1] - start) / d;
      const auto dual = Group::Dual(g);
      if (!m || dual < g) {
        continue;
      }
      const auto block = SymmetryCopyBlock(matrix, start, m, d);
      auto eigen =
          values.SliceAxis(0, NDArraySlice::Range(start, offsets[g + 1], d));
      int info = 0;
      if (d == 2) {
        const auto square = m * m;
        const NDArray<double, 2> real(workspace.real.first(square), {m, m}),
            rotation(workspace.real.subspan(square, square), {m, m});
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            real.At({i, j}) = block.At({i, j}).real();
          }
        }
        const auto needed = EighWorkspace<double>(m, false);
        info = EighInto(real.AsConst(), eigen, rotation,
                        LapackWorkspace<double>{
                            workspace.real.subspan(2 * square, needed.scalar),
                            workspace.real.subspan(2 * square + needed.scalar),
                            workspace.integer});
        if (!info) {
          for (std::size_t i = 0; i < m; ++i) {
            values.At({start + 2 * i + 1}) = eigen.At({i});
            for (std::size_t j = 0; j < m; ++j) {
              vectors.At({start + 2 * i, start + 2 * j}) = rotation.At({i, j});
              if constexpr (replicate_rows) {
                vectors.At({start + 2 * i + 1, start + 2 * j + 1}) =
                    rotation.At({i, j});
              }
            }
          }
        }
      } else if (dual != g) {
        const auto rotation = SymmetryCopyBlock(vectors, start, m, 1);
        info = EighInto(block, eigen, rotation, workspace);
        if (!info) {
          for (std::size_t i = 0; i < m; ++i) {
            values.At({offsets[dual] + i}) = eigen.At({i});
            for (std::size_t j = 0; j < m; ++j) {
              vectors.At({offsets[dual] + i, offsets[dual] + j}) =
                  std::conj(rotation.At({i, j}));
            }
          }
        }
      } else {
        const auto square = m * m, half = m / 2;
        const NDArray<C, 2> paired(workspace.scalar.first(square), {m, m}),
            rotation(workspace.scalar.subspan(square, square), {m, m});
        const auto adjacent = [half](std::size_t i) {
          return 2 * (i % half) + i / half;
        };
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            paired.At({i, j}) = block.At({adjacent(i), adjacent(j)});
          }
        }
        const NDArray<double, 1> pair_values(workspace.real.first(half),
                                             {half});
        info =
            KramersEighInto(paired.AsConst(), pair_values, rotation,
                            {workspace.scalar.subspan(2 * square),
                             workspace.real.subspan(half), workspace.integer},
                            kMaxAllocation, tolerance);
        if (!info) {
          for (std::size_t i = 0; i < m; ++i) {
            values.At({start + i}) = pair_values.At({i / 2});
            for (std::size_t j = 0; j < m; ++j) {
              vectors.At({start + adjacent(i), start + adjacent(j)}) =
                  rotation.At({i, j});
            }
          }
        }
      }
      if (info) {
        return info;
      }
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
      ArrayRequire(std::isfinite(values.At({i})), ArrayErrorCode::kNumeric);
    }
    return 0;
  }
};

template <class Group>
auto SymmetryKramersEighWorkspace(std::span<const SymmetryBasisLabel> labels) {
  return SymmetryKramersEigensolver<Group>::Size(labels);
}

// Input is already in the verified joint gauge. Matrix TR/Schur relations are
// checked before writes. Small imaginary roundoff in a real copy block is
// handled like Hermitian roundoff, never an implicit symmetry projection.
template <class Group>
SymmetryEighReport SymmetryKramersEighInto(
    NDArray<const std::complex<double>, 2> matrix,
    std::span<const SymmetryBasisLabel> labels, NDArray<double, 1> values,
    NDArray<std::complex<double>, 2> vectors,
    LapackWorkspace<std::complex<double>> workspace, double tolerance = 1e-10) {
  return SymmetryEighInto<Group, SymmetryKramersEigensolver<Group>>(
      matrix, labels, values, vectors, workspace, tolerance);
}

template <class Group>
double SymmetryKramersPairingDefect(
    const MonomialAntiunitaryAction& theta,
    NDArray<const std::complex<double>, 2> basis,
    std::span<const SymmetryBasisLabel> labels) {
  const auto offsets = SymmetryKramersOffsets<Group>(labels);
  const auto n = theta.Dimension();
  ArrayRequire(theta.SquareSign() == -1, ArrayErrorCode::kLayout);
  MonomialCheckMatrix(basis, n, labels.size());
  double scale = 0, error = 0;
  for (std::size_t j = 0; j < labels.size(); ++j) {
    for (std::size_t p = 0; p < n; ++p) {
      scale = std::max(scale, std::abs(basis.At({p, j})));
    }
  }
  if (scale == 0) {
    return 0;
  }
  for (std::size_t j = 0; j < labels.size(); ++j) {
    const auto [partner, sign] =
        SymmetryKramersEigensolver<Group>::Partner(offsets, labels, j);
    for (std::size_t p = 0; p < n; ++p) {
      error = std::max(
          error,
          std::abs(MonomialQuarterTurn(theta.Phases()[p],
                                       std::conj(basis.At({p, j}) / scale)) -
                   double(sign) * basis.At({theta.Destinations()[p], partner}) /
                       scale));
    }
  }
  return error;
}

template <class Group>
auto SymmetryKramersMetricWorkspace(
    std::span<const SymmetryBasisLabel> labels) {
  auto size = SymmetryKramersEighWorkspace<Group>(labels);
  size.controlled =
      SymmetryMetricWorkspace<Group, SymmetryKramersEigensolver<Group>>(labels);
  (void)size.Bytes();
  return size;
}

// Unlike unitary-only whitening, retain complete Kramers pairs and the same
// copy gauge on every row. Caller retains the action, basis and output labels.
template <class Group>
SymmetryMetricReport SymmetryKramersMetricInto(
    const MonomialGroupAction<Group>& action,
    const MonomialAntiunitaryAction& theta,
    NDArray<const std::complex<double>, 2> basis,
    std::span<const SymmetryBasisLabel> labels,
    NDArray<const std::complex<double>, 2> metric,
    NDArray<std::complex<double>, 2> output,
    std::span<SymmetryBasisLabel> output_labels, NDArray<double, 1> spectrum,
    LapackWorkspace<std::complex<double>> workspace,
    WhiteningOptions options = {}, double tolerance = 1e-10) {
  ArrayRequire(theta.Dimension() == action.Dimension() &&
                   theta.SquareSign() == -1 && std::isfinite(tolerance) &&
                   tolerance > 0 && tolerance < 1,
               ArrayErrorCode::kLayout);
  for (auto source :
       {std::as_bytes(theta.Destinations()), std::as_bytes(theta.Phases()),
        std::as_bytes(std::span(&theta, 1))}) {
    ArrayCheckScratch(source, output, spectrum);
    for (auto dest :
         {std::as_bytes(output_labels), std::as_bytes(workspace.scalar),
          std::as_bytes(workspace.real), std::as_bytes(workspace.integer)}) {
      ArrayRequire(!ArrayRangesOverlap(source.data(), source.size_bytes(),
                                       dest.data(), dest.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
  }
  SymmetryMetricReport report;
  report.basis_pairing_defect =
      SymmetryKramersPairingDefect<Group>(theta, basis, labels);
  if (report.basis_pairing_defect > tolerance ||
      theta.CommutationError(action) > tolerance) {
    report.metric.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  const auto pairing = report.basis_pairing_defect;
  report = SymmetryMetricInto<Group, SymmetryKramersEigensolver<Group>>(
      action, basis, labels, metric, output, output_labels, spectrum, workspace,
      options, tolerance);
  report.basis_pairing_defect = pairing;
  if (report.metric.status == SolverStatus::kConverged && report.metric.rank) {
    report.final_pairing_defect = SymmetryKramersPairingDefect<Group>(
        theta,
        output.AsConst().SliceAxis(1,
                                   NDArraySlice::Range(0, report.metric.rank)),
        output_labels.first(report.metric.rank));
    if (report.final_pairing_defect > tolerance) {
      report.metric.status = SolverStatus::kInvalidAssumption;
    }
  }
  return report;
}

}  // namespace autoqc

#endif  // AUTOQC_UTILS_SYMMETRY_BASIS_HPP
