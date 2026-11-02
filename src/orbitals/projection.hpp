#ifndef AUTOQC_ORBITALS_PROJECTION_HPP
#define AUTOQC_ORBITALS_PROJECTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>

#include "mol/mole.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// P = S_target^+ S_target,source in the retained metric subspace. This is a
// basis projection, not an orthogonalization of the projected MO columns.
template <LapackScalar T>
class OrbitalProjectionWorkspace {
 public:
  OrbitalProjectionWorkspace(std::size_t target, std::size_t source,
                             std::size_t columns, Allocator allocator,
                             std::size_t limit = kMaxAllocation)
      : n_(target), m_(source), capacity_(columns) {
    const auto size = WhiteningWorkspace<T>(n_);
    numeric_plan_.Add(std::array{n_, n_});
    numeric_plan_.Add(std::array{n_, m_});
    numeric_plan_.Add(std::array{n_, std::max(m_, capacity_)});
    numeric_plan_.Add(std::array{n_, capacity_});
    numeric_plan_.Add(std::array{size.scalar});
    numeric_plan_.Add(std::array{m_, capacity_});
    real_plan_.Add(std::array{n_});
    real_plan_.Add(std::array{size.real});
    ArrayRequire(size.integer == 0, ArrayErrorCode::kBackend);
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = AllocateSolverBuffer<T>(allocator, numeric_plan_.elements);
    real_ = AllocateSolverBuffer<double>(allocator, real_plan_.elements);
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this), ArraySizeAdd(numeric_plan_.Bytes(), real_plan_.Bytes()));
  }
  // Normalize each supplied column only when explicitly requested (checkpoint
  // convention). MINAO uses the raw projected orbitals. No execution
  // allocation.
  WhiteningReport Compute(NDArray<const T, 2> metric, NDArray<const T, 2> cross,
                          NDArray<const T, 2> source, NDArray<T, 2> output,
                          bool normalize = false, double cutoff = 1e-10) {
    const auto columns = source.shape()[1];
    ArrayRequire(!metric.IsDistributed() && !cross.IsDistributed() &&
                     !source.IsDistributed() && !output.IsDistributed() &&
                     !output.IsConjugated() && metric.shape()[0] == n_ &&
                     metric.shape()[1] == n_ && cross.shape()[0] == n_ &&
                     cross.shape()[1] == m_ && source.shape()[0] == m_ &&
                     columns <= capacity_ && output.shape()[0] == n_ &&
                     output.shape()[1] == columns,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, metric, cross, source);
    ArrayCheckScratch(numeric_.Span(), metric, cross, source, output);
    ArrayCheckScratch(real_.Span(), metric, cross, source, output);
    ArrayCheckScratch(std::span(this, 1), metric, cross, source, output);
    for (const auto input : {cross, source}) {
      for (std::size_t i = 0; i < input.Size(); ++i) {
        ArrayRequire(SolverFinite(input.Read(input.LinearOffset(i))),
                     ArrayErrorCode::kNumeric);
      }
    }
    WhiteningOptions options;
    options.relative_cutoff = cutoff;
    const auto x = Matrix(0, n_, n_);
    const auto report = WhitenInto(
        metric, x, NDArray<double, 1>(real_plan_.Bind(real_.Span(), 0), {n_}),
        LapackWorkspace<T>{Part(4), real_plan_.Bind(real_.Span(), 1), {}},
        options);
    ArrayRequire(report.status == SolverStatus::kConverged &&
                     (columns == 0 || report.rank != 0),
                 ArrayErrorCode::kNumeric);
    const auto retained = x.SliceAxis(1, NDArraySlice::Range(0, report.rank));
    const auto map = Matrix(1, n_, m_);
    CopyInto(cross, map);
    const auto product = Matrix(2, report.rank, m_);
    MatmulInto(retained.Adjoint(), map, product);
    MatmulInto(retained, product, map);
    const auto packed = Matrix(5, m_, columns);
    CopyInto(source, packed);
    const auto projected = Matrix(3, n_, columns);
    MatmulInto(map, packed, projected);
    if (normalize) {
      const auto weighted = Matrix(2, n_, columns);
      CopyInto(metric, x);
      MatmulInto(x, projected, weighted);
      for (std::size_t j = 0; j < columns; ++j) {
        double norm = 0;
        for (std::size_t i = 0; i < n_; ++i) {
          norm += std::real(ArrayConjugate(projected.At({i, j})) *
                            weighted.At({i, j}));
        }
        ArrayRequire(std::isfinite(norm) && norm > cutoff,
                     ArrayErrorCode::kNumeric);
        for (std::size_t i = 0; i < n_; ++i) {
          projected.At({i, j}) /= std::sqrt(norm);
        }
      }
    }
    for (const auto value : projected.Storage()) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    CopyInto(projected, output);
    return report;
  }

 private:
  std::span<T> Part(std::size_t slot) {
    return numeric_plan_.Bind(numeric_.Span(), slot);
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows, std::size_t cols) {
    return {Part(slot).first(ArrayMultiply(rows, cols)), {rows, cols}};
  }
  std::size_t n_, m_, capacity_;
  TensorMemoryPlan<T, 6> numeric_plan_;
  TensorMemoryPlan<double, 2> real_plan_;
  Buffer<T> numeric_;
  Buffer<double> real_;
};

struct MetricProjectorReport {
  std::size_t metric_rank = 0, target_rank = 0;
};

struct NoPairSpaceIdentity {
  BasisDigest hamiltonian, projector;
  bool operator==(const NoPairSpaceIdentity&) const = default;
};
// Borrowed physical electronic branch. The supplier establishes its spectral
// meaning; preparation checks the RKB frame and E^dagger S E=I. No AO-index
// selection or orthogonality test alone establishes a positive-energy branch.
template <LapackScalar T>
struct NoPairSpaceView {
  AOFrame frame;
  NoPairSpaceIdentity identity;
  NDArray<const T, 2> coefficients;
};

// S P is Hermitian; P itself need not be. Rank loss first projects targets
// into the canonical retained metric space. Factor outputs have min(n,m)
// columns of capacity; unused columns are zero.
template <LapackScalar T>
class MetricProjectorWorkspace {
 public:
  MetricProjectorWorkspace(AOFrame frame, std::size_t targets,
                           Allocator allocator,
                           std::size_t limit = kMaxAllocation)
      : MetricProjectorWorkspace(frame, targets, allocator, limit, true) {}

  static MetricProjectorWorkspace ForFactors(
      AOFrame frame, std::size_t targets, Allocator allocator,
      std::size_t limit = kMaxAllocation) {
    return MetricProjectorWorkspace(frame, targets, allocator, limit, false);
  }

  static MetricProjectorWorkspace ForNoPairFactors(
      AOFrame frame, std::size_t targets, Allocator allocator,
      std::size_t limit = kMaxAllocation)
    requires std::same_as<T, std::complex<double>>
  {
    return MetricProjectorWorkspace(frame, targets, allocator, limit, false,
                                    true);
  }

  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this), ArraySizeAdd(numeric_plan_.Bytes(), real_plan_.Bytes()));
  }

  MetricProjectorReport Compute(const AOFrame& frame,
                                NDArray<const T, 2> metric,
                                NDArray<const T, 2> targets,
                                NDArray<T, 2> output,
                                double metric_cutoff = 1e-12,
                                double target_cutoff = 1e-10) {
    ArrayRequire(matrix_, ArrayErrorCode::kWorkspace);
    ValidateOutput(output, n_, metric, targets);
    const auto report =
        Factor(frame, metric, targets, metric_cutoff, target_cutoff);
    const auto result = Matrix(8, n_, n_);
    MatmulInto(Matrix(7, n_, report.target_rank),
               Matrix(3, n_, report.target_rank).Adjoint(), result);
    CheckFinite(result);
    CopyInto(result, output);
    return report;
  }

  // basis=B, dual=S B, P=B dual^dagger. Publication follows all checks.
  MetricProjectorReport ComputeFactors(const AOFrame& frame,
                                       NDArray<const T, 2> metric,
                                       NDArray<const T, 2> targets,
                                       NDArray<T, 2> basis, NDArray<T, 2> dual,
                                       double metric_cutoff = 1e-12,
                                       double target_cutoff = 1e-10) {
    ValidateOutput(basis, r_, metric, targets);
    ValidateOutput(dual, r_, metric, targets);
    ArrayCheckOutput(basis, dual);
    const auto report =
        Factor(frame, metric, targets, metric_cutoff, target_cutoff);
    const auto b = Matrix(7, n_, report.target_rank);
    const auto d = Matrix(3, n_, report.target_rank);
    CheckFinite(b);
    CheckFinite(d);
    FillInto(basis, T{});
    FillInto(dual, T{});
    CopyInto(b, basis.SliceAxis(1, NDArraySlice::Range(0, report.target_rank)));
    CopyInto(d, dual.SliceAxis(1, NDArraySlice::Range(0, report.target_rank)));
    return report;
  }

  // RKB: B spans the declared electronic projection of A. target_cutoff is
  // relative to max(sigma_max(E^dagger S A), ||A||_S,F); metric_rank counts E.
  MetricProjectorReport ComputeFactors(NoPairSpaceView<T> space,
                                       NDArray<const T, 2> metric,
                                       NDArray<const T, 2> targets,
                                       NDArray<T, 2> basis, NDArray<T, 2> dual,
                                       double metric_cutoff = 1e-12,
                                       double target_cutoff = 1e-10)
    requires std::same_as<T, std::complex<double>>
  {
    ValidateOutput(basis, r_, metric, targets);
    ValidateOutput(dual, r_, metric, targets);
    ArrayCheckOutput(basis, dual, space.coefficients);
    ArrayCheckOutput(dual, space.coefficients);
    ArrayCheckScratch(numeric_.Span(), space.coefficients);
    ArrayCheckScratch(real_.Span(), space.coefficients);
    ArrayCheckScratch(std::span(this, 1), space.coefficients);
    const auto report = Factor<true>(space.frame, metric, targets,
                                     metric_cutoff, target_cutoff, &space);
    const auto b = Matrix(7, n_, report.target_rank);
    const auto d = Matrix(3, n_, report.target_rank);
    CheckFinite(b);
    CheckFinite(d);
    FillInto(basis, T{});
    FillInto(dual, T{});
    CopyInto(b, basis.SliceAxis(1, NDArraySlice::Range(0, report.target_rank)));
    CopyInto(d, dual.SliceAxis(1, NDArraySlice::Range(0, report.target_rank)));
    return report;
  }

 private:
  MetricProjectorWorkspace(AOFrame frame, std::size_t targets,
                           Allocator allocator, std::size_t limit, bool matrix,
                           bool no_pair = false)
      : frame_(frame),
        n_(frame.dimension),
        m_(targets),
        r_(std::min(n_, m_)),
        matrix_(matrix),
        no_pair_(no_pair) {
    ArrayRequire(
        frame.representation <= AoRepresentation::kSpinor &&
            (no_pair
                 ? frame.layout == AOFrameLayout::kRkb &&
                       frame.representation == AoRepresentation::kSpinor &&
                       n_ > 0 && n_ % 2 == 0 &&
                       std::isfinite(frame.small_component_scale) &&
                       frame.small_component_scale > 0
                 : (frame.layout == AOFrameLayout::kNative ||
                    (frame.layout == AOFrameLayout::kSpinStacked &&
                     frame.representation == AoRepresentation::kSpherical)) &&
                       frame.small_component_scale == 1),
        ArrayErrorCode::kLayout);
    const auto white = WhiteningWorkspace<T>(n_);
    const auto svd = SvdWorkspace<T>(n_, m_);
    ArrayRequire(white.integer == 0 && svd.integer == 0,
                 ArrayErrorCode::kBackend);
    for (const auto shape :
         {std::array{n_, n_}, std::array{n_, n_}, std::array{n_, m_},
          std::array{n_, m_}, std::array{n_, m_}, std::array{n_, r_},
          std::array{r_, m_}, std::array{n_, r_},
          std::array{matrix ? n_ : 0, matrix ? n_ : 0}}) {
      numeric_plan_.Add(shape);
    }
    numeric_plan_.Add(std::array{std::max(white.scalar, svd.scalar)});
    real_plan_.Add(std::array{std::max(n_, r_)});
    real_plan_.Add(std::array{std::max(white.real, svd.real)});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = AllocateSolverBuffer<T>(allocator, numeric_plan_.elements);
    real_ = AllocateSolverBuffer<double>(allocator, real_plan_.elements);
  }

  void ValidateOutput(NDArray<T, 2> output, std::size_t columns,
                      NDArray<const T, 2> metric, NDArray<const T, 2> targets) {
    ArrayRequire(!metric.IsDistributed() && !targets.IsDistributed() &&
                     !output.IsDistributed() && !output.IsConjugated() &&
                     output.shape()[0] == n_ && output.shape()[1] == columns,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, metric, targets);
    ArrayCheckScratch(numeric_.Span(), metric, targets, output);
    ArrayCheckScratch(real_.Span(), metric, targets, output);
    ArrayCheckScratch(std::span(this, 1), metric, targets, output);
  }

  template <bool scoped = false>
  MetricProjectorReport Factor(const AOFrame& frame, NDArray<const T, 2> metric,
                               NDArray<const T, 2> targets,
                               double metric_cutoff, double target_cutoff,
                               const NoPairSpaceView<T>* space = nullptr) {
    ArrayRequire(
        frame == frame_ && no_pair_ == scoped && (!scoped || space != nullptr),
        ArrayErrorCode::kLayout);
    ArrayRequire(metric.shape()[0] == n_ && metric.shape()[1] == n_ &&
                     targets.shape()[0] == n_ && targets.shape()[1] == m_,
                 ArrayErrorCode::kShape);
    ArrayRequire(
        std::isfinite(target_cutoff) && target_cutoff >= 0 && target_cutoff < 1,
        ArrayErrorCode::kNumeric);
    CheckFinite(targets);
    const auto s = Matrix(0, n_, n_), x = Matrix(1, n_, n_);
    CopyInto(metric, s);
    WhiteningOptions options;
    options.relative_cutoff = metric_cutoff;
    const auto spectrum = real_plan_.Bind(real_.Span(), 0);
    const LapackWorkspace<T> backend{numeric_plan_.Bind(numeric_.Span(), 9),
                                     real_plan_.Bind(real_.Span(), 1),
                                     {}};
    const auto white = WhitenInto(
        s, x, NDArray<double, 1>(spectrum.first(n_), {n_}), backend, options);
    ArrayRequire(white.status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    MetricProjectorReport report{white.rank, 0};
    double target_scale = 0;
    if constexpr (scoped) {
      const auto electronic = space->coefficients;
      const auto k = electronic.shape()[1];
      ArrayRequire(!electronic.IsDistributed() && electronic.shape()[0] == n_ &&
                       k > 0 && k <= n_ / 2,
                   ArrayErrorCode::kShape);
      CheckFinite(electronic);
      // Whitening is complete; its scalar scratch can pack any affine E.
      // The packed columns are copied into x before SVD reuses this region.
      const NDArray<T, 2> packed(backend.scalar.first(ArrayMultiply(n_, k)),
                                 {n_, k});
      CopyInto(electronic, packed);
      // Reuse n^2 slots for S E and its Gram matrix, then restore S. This
      // validates the supplied subspace without storing a dense Qplus.
      const auto weighted = Matrix(1, n_, k), gram = Matrix(0, k, k);
      MatmulInto(s, packed, weighted);
      MatmulInto(packed.Adjoint(), weighted, gram);
      for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
          ArrayRequire(SolverFinite(gram.At({i, j})) &&
                           std::abs(gram.At({i, j}) - T(i == j)) <= 1e-9,
                       ArrayErrorCode::kNumeric);
        }
      }
      CopyInto(metric, s);
      FillInto(x, T{});
      CopyInto(packed, x.SliceAxis(1, NDArraySlice::Range(0, k)));
      report.metric_rank = k;
    }
    if (r_ != 0 && white.rank != 0) {
      const auto a = Matrix(2, n_, m_), sa = Matrix(3, n_, m_);
      const auto z = Matrix(4, n_, m_), u = Matrix(5, n_, r_);
      CopyInto(targets, a);
      MatmulInto(s, a, sa);
      if constexpr (scoped) {
        double norm = 0;
        for (std::size_t i = 0; i < n_; ++i) {
          for (std::size_t j = 0; j < m_; ++j) {
            norm += std::real(ArrayConjugate(a.At({i, j})) * sa.At({i, j}));
          }
        }
        ArrayRequire(std::isfinite(norm) && norm >= 0,
                     ArrayErrorCode::kNumeric);
        // Compare to the original metric Frobenius norm as well: projecting a
        // pure sea target must not normalize roundoff into a spurious target.
        target_scale = std::sqrt(norm);
      }
      MatmulInto(x.Adjoint(), sa, z);
      ArrayRequire(SvdInto(z, NDArray<double, 1>(spectrum.first(r_), {r_}), u,
                           Matrix(6, r_, m_), backend) == 0,
                   ArrayErrorCode::kBackend);
      for (std::size_t i = 0; i < r_; ++i) {
        ArrayRequire(std::isfinite(spectrum[i]) && spectrum[i] >= 0,
                     ArrayErrorCode::kNumeric);
        report.target_rank +=
            (!scoped || i < report.metric_rank) &&
            spectrum[i] >
                target_cutoff * (scoped ? std::max(spectrum[0], target_scale)
                                        : spectrum[0]);
      }
      const auto b = Matrix(7, n_, report.target_rank);
      MatmulInto(x, u.SliceAxis(1, NDArraySlice::Range(0, report.target_rank)),
                 b);
      MatmulInto(s, b, Matrix(3, n_, report.target_rank));
    }
    return report;
  }

  template <class View>
  static void CheckFinite(const View& view) {
    bool finite = true;
    for (std::size_t i = 0; i < view.shape()[0]; ++i) {
      for (std::size_t j = 0; j < view.shape()[1]; ++j) {
        finite &= SolverFinite(
            view.Read(static_cast<std::ptrdiff_t>(i) * view.strides()[0] +
                      static_cast<std::ptrdiff_t>(j) * view.strides()[1]));
      }
    }
    ArrayRequire(finite, ArrayErrorCode::kNumeric);
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows,
                       std::size_t columns) {
    return {numeric_plan_.Bind(numeric_.Span(), slot)
                .first(ArrayMultiply(rows, columns)),
            {rows, columns}};
  }
  AOFrame frame_;
  std::size_t n_, m_, r_;
  bool matrix_, no_pair_;
  TensorMemoryPlan<T, 10> numeric_plan_;
  TensorMemoryPlan<double, 2> real_plan_;
  Buffer<T> numeric_;
  Buffer<double> real_;
};

// Owns only the two low-rank factors, never a dense AO projector or overlap.
// Explicit-allocator results borrow the resource lifetime. A built Mole's
// resource owner is retained; a low-level borrowed Mole must outlive the
// result.
template <LapackScalar T, bool no_pair = false>
class MetricProjector {
 public:
  MetricProjector(AOFrame frame, NDArray<const T, 2> metric,
                  NDArray<const T, 2> targets, Allocator allocator,
                  std::size_t limit = kMaxAllocation,
                  double metric_cutoff = 1e-12, double target_cutoff = 1e-10)
    requires(!no_pair)
      : frame_(frame),
        capacity_(std::min(frame.dimension, targets.shape()[1])) {
    for (int i = 0; i < 2; ++i) {
      plan_.Add(std::array{frame.dimension, capacity_});
    }
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto work = MetricProjectorWorkspace<T>::ForFactors(
        frame, targets.shape()[1], allocator, limit - Bytes());
    payload_ = AllocateSolverBuffer<T>(allocator, plan_.elements);
    report_ =
        work.ComputeFactors(frame, metric, targets, MutableFactor(0),
                            MutableFactor(1), metric_cutoff, target_cutoff);
  }
  MetricProjector(const Mole& molecule, AOFrame frame,
                  NDArray<const T, 2> metric, NDArray<const T, 2> targets,
                  double metric_cutoff = 1e-12, double target_cutoff = 1e-10)
    requires(!no_pair)
      : MetricProjector(CheckedFrame(molecule, frame), metric, targets,
                        molecule.GetAllocator(), molecule.MaxMemoryBytes(),
                        metric_cutoff, target_cutoff) {
    owner_ = molecule.ResourceOwner();
  }
  // Explicitly restricts A to span(E), then builds its metric projector.
  // E is consumed during preparation; neither E nor the metric is retained.
  MetricProjector(NoPairSpaceView<T> space, NDArray<const T, 2> metric,
                  NDArray<const T, 2> targets, Allocator allocator,
                  std::size_t limit = kMaxAllocation,
                  double metric_cutoff = 1e-12, double target_cutoff = 1e-10)
    requires(no_pair && std::same_as<T, std::complex<double>>)
      : frame_(space.frame),
        capacity_(std::min(frame_.dimension, targets.shape()[1])),
        no_pair_(space.identity) {
    for (int i = 0; i < 2; ++i) {
      plan_.Add(std::array{frame_.dimension, capacity_});
    }
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto work = MetricProjectorWorkspace<T>::ForNoPairFactors(
        frame_, targets.shape()[1], allocator, limit - Bytes());
    payload_ = AllocateSolverBuffer<T>(allocator, plan_.elements);
    report_ =
        work.ComputeFactors(space, metric, targets, MutableFactor(0),
                            MutableFactor(1), metric_cutoff, target_cutoff);
  }
  MetricProjector(const Mole& molecule, NoPairSpaceView<T> space,
                  NDArray<const T, 2> metric, NDArray<const T, 2> targets,
                  double metric_cutoff = 1e-12, double target_cutoff = 1e-10)
    requires(no_pair && std::same_as<T, std::complex<double>>)
      : MetricProjector(CheckedSpace(molecule, space), metric, targets,
                        molecule.GetAllocator(), molecule.MaxMemoryBytes(),
                        metric_cutoff, target_cutoff) {
    owner_ = molecule.ResourceOwner();
  }
  ~MetricProjector() = default;
  MetricProjector(const MetricProjector&) = delete;
  MetricProjector& operator=(const MetricProjector&) = delete;
  MetricProjector(MetricProjector&&) = default;
  MetricProjector& operator=(MetricProjector&&) = delete;

  AOFrame Frame() const {
    return frame_;
  }
  MetricProjectorReport Report() const {
    return report_;
  }
  std::optional<NoPairSpaceIdentity> NoPairIdentity() const {
    if constexpr (no_pair) {
      return no_pair_;
    } else {
      return std::nullopt;
    }
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), plan_.Bytes());
  }
  NDArray<const T, 2> Basis() const& {
    return Factor(0);
  }
  NDArray<const T, 2> Basis() const&& = delete;
  NDArray<const T, 2> Dual() const& {
    return Factor(1);
  }
  NDArray<const T, 2> Dual() const&& = delete;

  // Scratch counts are elements of T, including input packing and publication
  // staging. Independent calls require independent outputs and scratch.
  std::size_t ApplyWorkspace(std::size_t columns) const {
    return ExecutionPlan(columns, false).elements;
  }
  std::size_t WeightsWorkspace(std::size_t columns) const {
    return ExecutionPlan(columns, true).elements;
  }
  void ApplyInto(AOFrame frame, NDArray<const T, 2> coefficients,
                 NDArray<T, 2> output, std::span<T> scratch) const {
    Execute<false>(frame, coefficients, output, scratch);
  }
  // W=C^dagger S P C. Its spectrum is in [0,1] only for S-orthonormal C.
  // Call separately on occupied and virtual blocks; no occupation is inferred.
  void WeightsInto(AOFrame frame, NDArray<const T, 2> coefficients,
                   NDArray<T, 2> output, std::span<T> scratch) const {
    Execute<true>(frame, coefficients, output, scratch);
  }

 private:
  static NoPairSpaceView<T> CheckedSpace(const Mole& molecule,
                                         NoPairSpaceView<T> space) {
    (void)CheckedFrame(molecule, space.frame);
    return space;
  }
  static AOFrame CheckedFrame(const Mole& molecule, AOFrame frame) {
    ArrayRequire(
        frame == MakeAOFrame(molecule.View(), frame.representation,
                             frame.layout, frame.small_component_scale),
        ArrayErrorCode::kLayout);
    return frame;
  }
  NDArray<T, 2> MutableFactor(std::size_t slot) {
    return {plan_.Bind(payload_.Span(), slot), {frame_.dimension, capacity_}};
  }
  NDArray<const T, 2> Factor(std::size_t slot) const {
    return NDArray<const T, 2>(
               payload_.Span().subspan(plan_.offsets[slot], plan_.counts[slot]),
               {frame_.dimension, capacity_})
        .SliceAxis(1, NDArraySlice::Range(0, report_.target_rank));
  }
  TensorMemoryPlan<T, 3> ExecutionPlan(std::size_t columns,
                                       bool weights) const {
    for (auto n : {frame_.dimension, report_.target_rank, columns}) {
      ArrayRequire(
          n <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
          ArrayErrorCode::kOverflow);
    }
    TensorMemoryPlan<T, 3> plan;
    plan.Add(std::array{frame_.dimension, columns}, alignof(T));
    plan.Add(std::array{report_.target_rank, columns}, alignof(T));
    plan.Add(std::array{weights ? columns : frame_.dimension, columns},
             alignof(T));
    return plan;
  }
  template <bool weights>
  void Execute(AOFrame frame, NDArray<const T, 2> coefficients,
               NDArray<T, 2> output, std::span<T> scratch) const {
    const auto n = frame_.dimension, columns = coefficients.shape()[1];
    ArrayRequire(frame == frame_, ArrayErrorCode::kLayout);
    ArrayRequire(!coefficients.IsDistributed() && !output.IsDistributed() &&
                     !output.IsConjugated() && coefficients.shape()[0] == n &&
                     output.shape()[0] == (weights ? columns : n) &&
                     output.shape()[1] == columns,
                 ArrayErrorCode::kShape);
    const auto plan = ExecutionPlan(columns, weights);
    ArrayRequire(scratch.size() >= plan.elements, ArrayErrorCode::kWorkspace);
    scratch = scratch.first(plan.elements);
    const auto b = Basis(), d = Dual();
    ArrayCheckOutput(output, coefficients, b, d);
    ArrayCheckScratch(scratch, coefficients, output, b, d);
    ArrayCheckScratch(payload_.Span(), output,
                      NDArray<T, 1>(scratch, {scratch.size()}));
    ArrayCheckScratch(std::span(this, 1), coefficients, output,
                      NDArray<T, 1>(scratch, {scratch.size()}));
    const NDArray<T, 2> c(plan.Bind(scratch, 0), {n, columns});
    const NDArray<T, 2> z(plan.Bind(scratch, 1),
                          {report_.target_rank, columns});
    const NDArray<T, 2> result(plan.Bind(scratch, 2),
                               {weights ? columns : n, columns});
    bool finite = true;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < columns; ++j) {
        finite &= SolverFinite(coefficients.Read(
            static_cast<std::ptrdiff_t>(i) * coefficients.strides()[0] +
            static_cast<std::ptrdiff_t>(j) * coefficients.strides()[1]));
      }
    }
    ArrayRequire(finite, ArrayErrorCode::kNumeric);
    CopyInto(coefficients, c);
    MatmulInto(d.Adjoint(), c, z);
    if constexpr (weights) {
      MatmulInto(z.Adjoint(), z, result);
    } else {
      MatmulInto(b, z, result);
    }
    for (const auto value : result.Storage()) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    CopyInto(result, output);
  }
  std::shared_ptr<const MoleOwner> owner_;
  AOFrame frame_;
  std::size_t capacity_;
  MetricProjectorReport report_;
  TensorMemoryPlan<T, 2> plan_;
  Buffer<T> payload_;
  [[no_unique_address]]
  std::conditional_t<no_pair, NoPairSpaceIdentity, std::tuple<>> no_pair_;
};
using NoPairMetricProjector = MetricProjector<std::complex<double>, true>;

}  // namespace autoqc
#endif
