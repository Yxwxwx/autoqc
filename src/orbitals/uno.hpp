#ifndef AUTOQC_ORBITALS_UNO_HPP
#define AUTOQC_ORBITALS_UNO_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

struct UNOOptions {
  double overlap_cutoff = 1e-10, occupation_tolerance = 1e-8;
  bool allow_unconverged = false;
  void Validate() const {
    ArrayRequire(std::isfinite(overlap_cutoff) && overlap_cutoff > 0 &&
                     overlap_cutoff < 1 &&
                     std::isfinite(occupation_tolerance) &&
                     occupation_tolerance > 0 && occupation_tolerance < 1,
                 ArrayErrorCode::kNumeric);
  }
};
struct UNOReport {
  std::size_t rank = 0;
  double metric_cutoff = 0, electrons = 0, retained_electrons = 0;
  double reconstruction_error = 0, orthogonality_error = 0;
  double spin_idempotency_error = 0;
  double spin_squared = std::numeric_limits<double>::quiet_NaN();
  BasisDigest density_identity{};
};

template <LapackScalar T>
BasisDigest UNODensityIdentity(
    const AOFrame& frame, const std::array<NDArray<const T, 2>, 3>& matrices) {
  BasisHash hash;
  hash.Text("autoqc-spin-summed-spatial-density-v1");
  for (auto byte : frame.identity) {
    hash.Byte(byte);
  }
  for (auto matrix : matrices) {
    for (std::size_t i = 0; i < matrix.Size(); ++i) {
      const auto value = matrix.Read(matrix.LinearOffset(i));
      for (double component : {std::real(value), std::imag(value)}) {
        hash.Word(
            std::bit_cast<std::uint64_t>(component == 0 ? 0. : component));
      }
    }
  }
  return hash.Finish();
}
template <class T>
struct UNOOutput {
  NDArray<T, 2> coefficients, spin_density;
  std::span<double> occupations;
};

// Reusable, explicit scratch; only matrix operations, no SCF or integral calls.
// Outputs have n-column capacity. Columns/occupations beyond report.rank are 0.
template <LapackScalar T>
class UNOWorkspace {
 public:
  UNOWorkspace(std::size_t n, Allocator allocator,
               std::size_t limit = kMaxAllocation)
      : n_(n) {
    ArrayRequire(n <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                 ArrayErrorCode::kOverflow);
    const auto size = EighWorkspace<T>(n);
    for (int i = 0; i < 6; ++i) {
      numeric_plan_.Add(std::array{n, n});
    }
    numeric_plan_.Add(std::array{size.scalar});
    real_plan_.Add(std::array{n});
    real_plan_.Add(std::array{size.real});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = GtoAllocate<T>(allocator, numeric_plan_.elements);
    real_ = GtoAllocate<double>(allocator, real_plan_.elements);
  }
  ~UNOWorkspace() = default;
  UNOWorkspace(const UNOWorkspace&) = delete;
  UNOWorkspace& operator=(const UNOWorkspace&) = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this), ArraySizeAdd(numeric_plan_.Bytes(), real_plan_.Bytes()));
  }
  // Raw borrowed inputs must stay alive. Different frame IDs are rejected even
  // at equal size. All checks and numerical work precede publication of output.
  UNOReport Compute(const AOFrame& frame, NDArray<const T, 2> overlap,
                    const std::array<DensityView<T>, 2>& densities,
                    UNOOutput<T> output, UNOOptions options = {}) {
    options.Validate();
    Validate(frame, overlap, densities, output);
    UNOReport report;
    report.density_identity = UNODensityIdentity<T>(
        frame, {overlap, densities[0].matrix, densities[1].matrix});
    if (!n_) {
      return report;
    }
    CopyInto(overlap, Matrix(0));
    CopyInto(densities[0].matrix, Matrix(3));
    CopyInto(densities[1].matrix, Matrix(5));
    // <S^2> is a Slater-determinant diagnostic, not a correlated-RDM formula.
    MatmulInto(Matrix(3), Matrix(0), Matrix(1));
    MatmulInto(Matrix(5), Matrix(0), Matrix(2));
    double alpha = 0, beta = 0, cross = 0;
    for (std::size_t i = 0; i < n_; ++i) {
      alpha += std::real(Matrix(1).At({i, i}));
      beta += std::real(Matrix(2).At({i, i}));
      for (std::size_t j = 0; j < n_; ++j) {
        cross += std::real(Matrix(1).At({i, j}) * Matrix(2).At({j, i}));
      }
    }
    for (std::size_t slot : {1U, 2U}) {
      MatmulInto(Matrix(slot), Matrix(slot), Matrix(4));
      report.spin_idempotency_error =
          std::max(report.spin_idempotency_error,
                   RelativeDifference(Matrix(4), Matrix(slot)));
    }
    report.electrons = alpha + beta;
    if (report.spin_idempotency_error <= options.occupation_tolerance &&
        std::abs(alpha - std::round(alpha)) <= options.occupation_tolerance &&
        std::abs(beta - std::round(beta)) <= options.occupation_tolerance) {
      report.spin_squared =
          .25 * (alpha - beta) * (alpha - beta) + .5 * (alpha + beta) - cross;
      ArrayRequire(std::isfinite(report.spin_squared),
                   ArrayErrorCode::kNumeric);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        const auto a = Matrix(3).At({i, j}), b = Matrix(5).At({i, j});
        Matrix(3).At({i, j}) = a + b;
        Matrix(5).At({i, j}) = a - b;
      }
    }

    auto values = real_plan_.Bind(real_.Span(), 0);
    const LapackWorkspace<T> lapack{
        Part(6), real_plan_.Bind(real_.Span(), 1), {}};
    ArrayRequire(EighInto(Matrix(0), NDArray<double, 1>(values, {n_}),
                          Matrix(1), lapack) == 0,
                 ArrayErrorCode::kBackend);
    report.metric_cutoff = options.overlap_cutoff * values.back();
    ArrayRequire(values.back() > 0 && values.front() >= -report.metric_cutoff,
                 ArrayErrorCode::kNumeric);
    const auto first = static_cast<std::size_t>(
        std::upper_bound(values.begin(), values.end(), report.metric_cutoff) -
        values.begin());
    const auto rank = report.rank = n_ - first;
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        Matrix(0).At({i, j}) =
            Matrix(1).At({i, first + j}) / std::sqrt(values[first + j]);
        Matrix(2).At({i, j}) =
            Matrix(1).At({i, first + j}) * std::sqrt(values[first + j]);
      }
    }
    const auto x = Matrix(0, n_, rank), sx = Matrix(2, n_, rank);
    MatmulInto(Matrix(3), sx, Matrix(4, n_, rank));
    MatmulInto(sx.Adjoint(), Matrix(4, n_, rank), Matrix(1, rank, rank));
    auto occupations = values.first(rank);
    ArrayRequire(
        EighInto(Matrix(1, rank, rank), NDArray<double, 1>(occupations, {rank}),
                 Matrix(4, rank, rank), lapack) == 0,
        ArrayErrorCode::kBackend);
    for (double occupation : occupations) {
      ArrayRequire(std::isfinite(occupation) &&
                       occupation >= -options.occupation_tolerance &&
                       occupation <= 2 + options.occupation_tolerance,
                   ArrayErrorCode::kNumeric);
      report.retained_electrons += occupation;
    }
    const auto coefficients = Matrix(2, n_, rank);
    MatmulInto(x, Matrix(4, rank, rank), coefficients);
    std::ranges::reverse(occupations);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < rank / 2; ++j) {
        std::swap(coefficients.At({i, j}), coefficients.At({i, rank - 1 - j}));
      }
    }
    // Fix individual phases; degenerate subspaces are compared as projectors.
    for (std::size_t j = 0; j < rank; ++j) {
      T pivot{};
      for (std::size_t i = 0; i < n_; ++i) {
        if (std::abs(coefficients.At({i, j})) > std::abs(pivot)) {
          pivot = coefficients.At({i, j});
        }
      }
      ArrayRequire(std::isfinite(std::abs(pivot)) && std::abs(pivot) > 0,
                   ArrayErrorCode::kNumeric);
      const auto phase = ArrayConjugate(pivot) / std::abs(pivot);
      for (std::size_t i = 0; i < n_; ++i) {
        coefficients.At({i, j}) *= phase;
        Matrix(0).At({i, j}) = coefficients.At({i, j}) * occupations[j];
      }
    }
    MatmulInto(Matrix(0, n_, rank), coefficients.Adjoint(), Matrix(4));
    report.reconstruction_error = RelativeDifference(Matrix(4), Matrix(3));
    CopyInto(overlap, Matrix(1));
    MatmulInto(Matrix(1), coefficients, Matrix(0, n_, rank));
    MatmulInto(coefficients.Adjoint(), Matrix(0, n_, rank),
               Matrix(4, rank, rank));
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        report.orthogonality_error =
            std::max(report.orthogonality_error,
                     std::abs(Matrix(4).At({i, j}) - T(i == j)));
      }
    }
    ArrayRequire(std::isfinite(report.electrons) &&
                     std::isfinite(report.spin_idempotency_error) &&
                     std::isfinite(report.reconstruction_error) &&
                     std::isfinite(report.orthogonality_error),
                 ArrayErrorCode::kNumeric);
    for (const auto value : Part(5)) {
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        output.coefficients.At({i, j}) =
            j < rank ? coefficients.At({i, j}) : T{};
      }
    }
    std::ranges::fill(output.occupations, 0.);
    std::ranges::copy(occupations, output.occupations.begin());
    CopyInto(Matrix(5), output.spin_density);
    return report;
  }

 private:
  std::span<T> Part(std::size_t slot) {
    return numeric_plan_.Bind(numeric_.Span(), slot);
  }
  NDArray<T, 2> Matrix(std::size_t slot) {
    return Matrix(slot, n_, n_);
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows,
                       std::size_t columns) {
    return {Part(slot), {rows, columns}, {static_cast<std::ptrdiff_t>(n_), 1}};
  }
  static double RelativeDifference(NDArray<T, 2> a, NDArray<T, 2> b) {
    double error = 0, scale = 0;
    for (std::size_t i = 0; i < a.Size(); ++i) {
      error = std::hypot(error, std::abs(a.Read(a.LinearOffset(i)) -
                                         b.Read(b.LinearOffset(i))));
      scale = std::hypot(scale, std::abs(b.Read(b.LinearOffset(i))));
    }
    ArrayRequire(std::isfinite(error) && std::isfinite(scale),
                 ArrayErrorCode::kNumeric);
    return error / std::max(1., scale);
  }
  void Validate(const AOFrame& frame, NDArray<const T, 2> overlap,
                const std::array<DensityView<T>, 2>& densities,
                UNOOutput<T> output) {
    ArrayRequire(frame.dimension == n_ &&
                     frame.layout == AOFrameLayout::kNative &&
                     frame.representation <= AoRepresentation::kSpherical &&
                     frame.small_component_scale == 1 &&
                     densities[0].frame == frame && densities[1].frame == frame,
                 ArrayErrorCode::kLayout);
    const std::array shape{n_, n_};
    const std::array inputs{overlap, densities[0].matrix, densities[1].matrix};
    for (auto input : inputs) {
      ArrayRequire(std::ranges::equal(input.shape(), shape),
                   ArrayErrorCode::kShape);
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
          const auto a = input.At({i, j}), b = input.At({j, i});
          ArrayRequire(std::isfinite(std::abs(a)) && std::isfinite(std::abs(b)),
                       ArrayErrorCode::kNumeric);
          ArrayRequire(std::abs(a - ArrayConjugate(b)) <=
                           1e-11 * std::max({1., std::abs(a), std::abs(b)}),
                       ArrayErrorCode::kNumeric);
        }
      }
      ArrayCheckScratch(numeric_.Span(), input);
      ArrayCheckScratch(real_.Span(), input);
    }
    ArrayRequire(output.occupations.size() == n_, ArrayErrorCode::kShape);
    const NDArray<double, 1> occupations(output.occupations, {n_});
    for (auto dest : {output.coefficients, output.spin_density}) {
      ArrayRequire(
          !dest.IsConjugated() && std::ranges::equal(dest.shape(), shape),
          ArrayErrorCode::kLayout);
      ArrayCheckOutput(dest, overlap, densities[0].matrix, densities[1].matrix,
                       occupations);
      ArrayCheckScratch(numeric_.Span(), dest);
      ArrayCheckScratch(real_.Span(), dest);
      ArrayCheckScratch(std::span(this, 1), dest);
      ArrayCheckScratch(std::span(densities.data(), densities.size()), dest);
      ArrayCheckScratch(std::span(&frame, 1), dest);
    }
    ArrayCheckOutput(output.coefficients, output.spin_density);
    ArrayCheckOutput(occupations, overlap, densities[0].matrix,
                     densities[1].matrix);
    ArrayCheckScratch(numeric_.Span(), occupations);
    ArrayCheckScratch(real_.Span(), occupations);
    ArrayCheckScratch(std::span(this, 1), occupations);
    ArrayCheckScratch(std::span(densities.data(), densities.size()),
                      occupations);
    ArrayCheckScratch(std::span(&frame, 1), occupations);
  }
  std::size_t n_;
  TensorMemoryPlan<T, 7> numeric_plan_;
  TensorMemoryPlan<double, 2> real_plan_;
  Buffer<T> numeric_;
  Buffer<double> real_;
};

struct FractionalOccupations {
  std::size_t doubly = 0, singly = 0, empty = 0, fractional = 0;
  double electrons = 0;
};
inline FractionalOccupations AnalyzeFractionalOccupations(
    std::span<const double> occupations, double tolerance = 1e-4) {
  ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < .5,
               ArrayErrorCode::kNumeric);
  FractionalOccupations result;
  for (double n : occupations) {
    ArrayRequire(std::isfinite(n) && n >= -1e-8 && n <= 2 + 1e-8,
                 ArrayErrorCode::kNumeric);
    result.electrons += n;
    if (std::abs(n - 2) <= tolerance) {
      ++result.doubly;
    } else if (std::abs(n - 1) <= tolerance) {
      ++result.singly;
    } else if (std::abs(n) <= tolerance) {
      ++result.empty;
    } else {
      ++result.fractional;
    }
  }
  return result;
}
struct ActiveWindow {
  std::size_t first = 0, count = 0;
  double electrons = 0;
};
// A diagnostic suggestion, not integer CAS electron assignment. Expand both
// boundaries to avoid splitting a near-degenerate occupation group.
inline ActiveWindow SuggestActiveWindow(std::span<const double> occupations,
                                        double cutoff = .02,
                                        double degeneracy_tolerance = 1e-8) {
  (void)AnalyzeFractionalOccupations(occupations);
  ArrayRequire(std::isfinite(cutoff) && cutoff > 0 && cutoff < 1 &&
                   std::isfinite(degeneracy_tolerance) &&
                   degeneracy_tolerance >= 0,
               ArrayErrorCode::kNumeric);
  ArrayRequire(std::is_sorted(occupations.rbegin(), occupations.rend()),
               ArrayErrorCode::kNumeric);
  std::size_t first = 0, last = occupations.size();
  while (first < last && occupations[first] >= 2 - cutoff) {
    ++first;
  }
  while (last > first && occupations[last - 1] <= cutoff) {
    --last;
  }
  if (first < last) {
    while (first > 0 && occupations[first - 1] - occupations[first] <=
                            degeneracy_tolerance) {
      --first;
    }
    while (last < occupations.size() &&
           occupations[last - 1] - occupations[last] <= degeneracy_tolerance) {
      ++last;
    }
  }
  ActiveWindow result{first, last - first};
  for (std::size_t i = first; i < last; ++i) {
    result.electrons += occupations[i];
  }
  return result;
}

// Owns its metric, coefficients and spin density independently of the SCF
// result.
template <LapackScalar T>
class NaturalOrbitals {
 public:
  NaturalOrbitals(const Mole& molecule, AOFrame frame, BasisDigest source,
                  bool converged, NDArray<const T, 2> overlap,
                  const std::array<DensityView<T>, 2>& densities,
                  UNOOptions options)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        frame_(frame),
        source_(source),
        converged_(converged),
        options_(options) {
    options.Validate();
    ArrayRequire(converged || options.allow_unconverged,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(frame == MakeAOFrame(molecule_.View(), frame.representation),
                 ArrayErrorCode::kLayout);
    const auto n = frame.dimension;
    for (int i = 0; i < 3; ++i) {
      memory_.Add(std::array{n, n});
    }
    const auto bytes =
        ArraySizeAdd(memory_.Bytes(), ArrayMultiply(n, sizeof(double)));
    ArrayRequire(bytes <= molecule_.MaxMemoryBytes(),
                 ArrayErrorCode::kWorkspace);
    const auto allocator = molecule_.GetAllocator();
    UNOWorkspace<T> workspace(n, allocator, molecule_.MaxMemoryBytes() - bytes);
    values_ = GtoAllocate<T>(allocator, memory_.elements);
    occupations_ = GtoAllocate<double>(allocator, n);
    CopyInto(overlap, Matrix(0));
    report_ =
        workspace.Compute(frame, Matrix(0).AsConst(), densities,
                          {Matrix(1), Matrix(2), occupations_.Span()}, options);
    ArrayRequire(
        std::abs(report_.electrons -
                 static_cast<double>(molecule_.View().electrons)) <=
            options.occupation_tolerance * std::max(1., report_.electrons),
        ArrayErrorCode::kNumeric);
  }
  ~NaturalOrbitals() = default;
  NaturalOrbitals(const NaturalOrbitals&) = delete;
  NaturalOrbitals& operator=(const NaturalOrbitals&) = delete;
  const AOFrame& Frame() const {
    return frame_;
  }
  const BasisDigest& SourceIdentity() const {
    return source_;
  }
  const UNOReport& Report() const {
    return report_;
  }
  const UNOOptions& Options() const {
    return options_;
  }
  bool SourceConverged() const {
    return converged_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(values_.Bytes(), occupations_.Bytes());
  }
  NDArray<const T, 2> Overlap() const& {
    return Read(0);
  }
  NDArray<const T, 2> SpinDensity() const& {
    return Read(2);
  }
  NDArray<const T, 2> Coefficients() const& {
    return {Read(1).Storage(),
            {frame_.dimension, report_.rank},
            {static_cast<std::ptrdiff_t>(frame_.dimension), 1}};
  }
  std::span<const double> Occupations() const& {
    return occupations_.Span().first(report_.rank);
  }
  NDArray<const T, 2> Overlap() const&& = delete;
  NDArray<const T, 2> SpinDensity() const&& = delete;
  NDArray<const T, 2> Coefficients() const&& = delete;
  std::span<const double> Occupations() const&& = delete;

 private:
  NDArray<T, 2> Matrix(std::size_t slot) {
    return {memory_.Bind(values_.Span(), slot),
            {frame_.dimension, frame_.dimension}};
  }
  NDArray<const T, 2> Read(std::size_t slot) const {
    return {values_.Span().subspan(memory_.offsets[slot], memory_.counts[slot]),
            {frame_.dimension, frame_.dimension}};
  }
  Mole molecule_;
  AOFrame frame_;
  BasisDigest source_;
  bool converged_;
  UNOOptions options_;
  TensorMemoryPlan<T, 3> memory_;
  Buffer<T> values_;
  Buffer<double> occupations_;
  UNOReport report_;
};

template <LapackScalar T>
class SCFResult;
// Two spatial spin channels, including the ROHF limit. No UHF solver state is
// retained, and no integral/Fock calculation is triggered by this postprocess.
template <LapackScalar T>
NaturalOrbitals<T> MakeUNOs(const SCFResult<T>& result,
                            UNOOptions options = {}) {
  ArrayRequire(result.Channels() == 2, ArrayErrorCode::kShape);
  const std::array densities{DensityView<T>{result.Frame(), result.Density(0),
                                            DensitySymmetry::kHermitian},
                             DensityView<T>{result.Frame(), result.Density(1),
                                            DensitySymmetry::kHermitian}};
  return NaturalOrbitals<T>(result.Molecule(), result.Frame(),
                            result.Identity(), result.Report().converged,
                            result.Overlap(), densities, options);
}

}  // namespace autoqc
#endif  // AUTOQC_ORBITALS_UNO_HPP
