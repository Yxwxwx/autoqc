#ifndef AUTOQC_AO2MO_FACTORS_HPP
#define AUTOQC_AO2MO_FACTORS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// Version identifies the immutable decomposition, including auxiliary order,
// approximation and metric convention. Payload and resource lifetime are
// borrowed.
template <AO2MOScalar T>
struct AO2MOFactorMatrix {
  NDArray<const T, 2> values;  // [auxiliary, ordered orbital pair]
  AO2MODataVersion decomposition;
};

// dense: [Q, mu*nao_right+nu]; packed: [Q, pair(mu,nu)], raw real
// representatives.
template <AO2MOScalar A, bool packed = false>
class AO2MOFactorSource {
 public:
  static AO2MOFactorSource Trusted(AO2MOFactorMatrix<A> data,
                                   std::array<AOFrame, 2> frames) {
    ArrayRequire(data.decomposition.revision != 0, ArrayErrorCode::kLayout);
    auto pairs = ArrayMultiply(frames[0].dimension, frames[1].dimension);
    if constexpr (packed) {
      ArrayRequire(
          std::same_as<A, double> && frames[0] == frames[1] &&
              frames[0].layout == AOFrameLayout::kNative &&
              frames[0].representation <= AoRepresentation::kSpherical &&
              frames[0].small_component_scale == 1,
          ArrayErrorCode::kLayout);
      pairs = PairCount(frames[0].dimension, PairKind::kSymmetric);
    }
    ArrayRequire(data.values.shape()[1] == pairs, ArrayErrorCode::kShape);
    return AO2MOFactorSource(data, frames);
  }
  const auto& Data() const {
    return data_;
  }
  const auto& Frames() const {
    return frames_;
  }
  template <AO2MOScalar T>
  void ReadPanelInto(std::size_t q, std::size_t mu, std::size_t nu,
                     NDArray<T, 2> output) const {
    static_assert(std::is_convertible_v<A, T>);
    ArrayRequire(q < data_.values.shape()[0] && mu <= frames_[0].dimension &&
                     nu <= frames_[1].dimension &&
                     output.shape()[0] <= frames_[0].dimension - mu &&
                     output.shape()[1] <= frames_[1].dimension - nu,
                 ArrayErrorCode::kBounds);
    ArrayCheckOutput(output, data_.values);
    if constexpr (packed) {
      if (output.Size() == 0) {
        return;
      }
      // NDArray validated the complete affine bounds; the panel preflight
      // proves these indices stay inside them. One checked pair start per row
      // suffices; moving across the diagonal changes only the index increment.
      const auto* source = data_.values.data() +
                           as<std::ptrdiff_t>(q) * data_.values.strides()[0];
      const auto stride = data_.values.strides()[1];
      for (std::size_t i = 0; i < output.shape()[0]; ++i) {
        const auto row = mu + i;
        auto pair = PairIndex(std::max(row, nu), std::min(row, nu),
                              PairKind::kSymmetric);
        auto* target =
            output.data() + as<std::ptrdiff_t>(i) * output.strides()[0];
        for (std::size_t j = 0; j < output.shape()[1]; ++j) {
          target[as<std::ptrdiff_t>(j) * output.strides()[1]] =
              autoqc::as<T>(source[as<std::ptrdiff_t>(pair) * stride]);
          pair += nu + j < row ? 1 : nu + j + 1;
        }
      }
    } else {
      for (std::size_t i = 0; i < output.shape()[0]; ++i) {
        for (std::size_t j = 0; j < output.shape()[1]; ++j) {
          const auto pair = (mu + i) * frames_[1].dimension + nu + j;
          output.At({i, j}) = autoqc::as<T>(
              data_.values.Read(data_.values.Offset(std::array{q, pair})));
        }
      }
    }
  }

 private:
  AO2MOFactorSource(AO2MOFactorMatrix<A> data, std::array<AOFrame, 2> frames)
      : data_(data), frames_(frames) {}
  AO2MOFactorMatrix<A> data_;
  std::array<AOFrame, 2> frames_;
};

// B[Q,p,q] = sum_mu,nu conj(Cleft[mu,p]) L[Q,mu,nu] Cright[nu,q].
// This is a transformation of supplied factors, not DF whitening or AO ERI CD.
template <AO2MOScalar T>
class AO2MOFactorWorkspace {
 public:
  template <AO2MOScalar A, bool packed, AO2MOScalar L, AO2MOScalar R>
  AO2MOFactorWorkspace(const AO2MOFactorSource<A, packed>& source,
                       const AO2MOSelection<L>& left,
                       const AO2MOSelection<R>& right, Allocator allocator,
                       std::size_t byte_limit, std::size_t tile = 32,
                       std::size_t auxiliary_batch = 1)
      : decomposition_(source.Data().decomposition),
        frames_(source.Frames()),
        shape_{source.Data().values.shape()[0], left.columns.size(),
               right.columns.size()} {
    static_assert(std::is_convertible_v<A, T>);
    left.Validate(frames_[0]);
    right.Validate(frames_[1]);
    const auto memory =
        AO2MOPairWorkspace<T>::Query(left, right, tile, auxiliary_batch);
    ArrayRequire(ArraySizeAdd(sizeof(*this), memory.Bytes()) <= byte_limit,
                 ArrayErrorCode::kWorkspace);
    (void)ArrayMultiply(ArrayProduct(shape_), sizeof(T));
    pair_.emplace(left, right, allocator, byte_limit, tile, auxiliary_batch);
  }
  const auto& Shape() const {
    return shape_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), pair_->Bytes() - sizeof(*pair_));
  }
  // Synchronous sink on the calling thread; each logical factor is emitted
  // once. Panels may be strided and expire when the callback returns. The
  // caller admits sink resources and prevents overlap with the AO source.
  // Sink/backend failure invalidates any partially published output.
  template <AO2MOScalar A, bool packed, class Write>
  std::size_t Execute(const AO2MOFactorSource<A, packed>& source, Write&& write,
                      const EinsumExecutionPolicy& execution = {}) {
    static_assert(std::is_convertible_v<A, T>);
    ArrayRequire(source.Data().decomposition == decomposition_ &&
                     source.Frames() == frames_,
                 ArrayErrorCode::kLayout);
    ArrayRequire(source.Data().values.shape()[0] == shape_[0],
                 ArrayErrorCode::kShape);
    return pair_->Execute(
        shape_[0],
        [&](std::size_t q, std::size_t mu, std::size_t nu,
            NDArray<T, 2> panel) { source.ReadPanelInto(q, mu, nu, panel); },
        std::forward<Write>(write), execution);
  }
  template <AO2MOScalar A, bool packed>
  std::size_t ExecuteInto(const AO2MOFactorSource<A, packed>& source,
                          NDArray<T, 3> output,
                          const EinsumExecutionPolicy& execution = {}) {
    ArrayRequire(std::ranges::equal(output.shape(), shape_),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, source.Data().values);
    return Execute(
        source,
        [&](std::size_t q, std::size_t p, std::size_t r,
            NDArray<const T, 2> panel) {
          for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
            for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
              output.At({q, p + i, r + j}) = panel.At({i, j});
            }
          }
        },
        execution);
  }

 private:
  AO2MODataVersion decomposition_;
  std::array<AOFrame, 2> frames_;
  std::array<std::size_t, 3> shape_;
  std::optional<AO2MOPairWorkspace<T>> pair_;
};

// Real auxiliary Coulomb metric V: canonical whitening prepares X with X^T V
// X=I. Apply B=X^T I to raw three-center AO or MO pair columns. Rank truncation
// is explicit in options; this is not pivoted Cholesky of the AO ERI matrix.
template <AO2MOScalar T>
class AO2MOMetricWorkspace {
 public:
  AO2MOMetricWorkspace(NDArray<const double, 2> metric,
                       AO2MODataVersion version, Allocator allocator,
                       std::size_t byte_limit, WhiteningOptions options,
                       std::size_t pair_tile = 32)
      : version_(version), auxiliary_(metric.shape()[0]), tile_(pair_tile) {
    options.Validate();
    ArrayRequire(version.revision != 0, ArrayErrorCode::kLayout);
    ArrayRequire(metric.shape()[1] == auxiliary_, ArrayErrorCode::kShape);
    Allocate(allocator, byte_limit, ScratchBytes(auxiliary_, options.method));
    report_ = TransformInto(metric, memory_.Bind(values_.Span(), 0), allocator,
                            byte_limit - Bytes(), options);
  }

  static constexpr std::size_t ScratchBytes(
      std::size_t n, Whitening method = Whitening::kCanonical) {
    const auto lapack = WhiteningWorkspace<double>(n, false, method);
    ArrayRequire(lapack.integer == 0, ArrayErrorCode::kBackend);
    return ArrayMultiply(ArraySizeAdd(lapack.scalar, lapack.real),
                         sizeof(double));
  }

  // The leading rank rows of packed hold X^T. A real contiguous metric can
  // be reused as the destination since it is read only before publication.
  static WhiteningReport TransformInto(NDArray<const double, 2> metric,
                                       std::span<T> packed, Allocator allocator,
                                       std::size_t byte_limit,
                                       WhiteningOptions options) {
    options.Validate();
    const auto n = metric.shape()[0];
    ArrayRequire(metric.shape()[1] == n &&
                 packed.size() == ArrayMultiply(n, n));
    if (!std::is_same_v<T, double> || !metric.IsContiguous() ||
        static_cast<const void*>(packed.data()) != metric.data()) {
      ArrayCheckScratch(packed, metric);
    }
    const auto bytes = ScratchBytes(n, options.method);
    ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage =
        Buffer<double>::CreateForOverwrite(allocator, bytes / sizeof(double));
    ArrayRequire(static_cast<bool>(storage), ArrayErrorCode::kWorkspace);
    auto buffer = std::move(storage).Value();
    const auto lapack = WhiteningWorkspace<double>(n, false, options.method);
    const LapackWorkspace<double> scratch{buffer.Span().first(lapack.scalar),
                                          buffer.Span().subspan(lapack.scalar),
                                          {}};
    NDArray<double, 2> transform;
    const BlasThreadScope threads(1);
    const auto report =
        ArrayWhitenPacked(metric, n, scratch, options, transform);
    ArrayRequire(report.status != SolverStatus::kBackendFailure,
                 ArrayErrorCode::kBackend);
    ArrayRequire(report.status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    if (report.rank) {
      std::copy_n(transform.data(), ArrayMultiply(report.rank, n),
                  packed.data());
    }
    return report;
  }
  // Snapshot an already established X^T. The provider attests its metric and
  // gauge via version; no second factorization or implicit normalization.
  template <AO2MOScalar U>
  AO2MOMetricWorkspace(NDArray<const U, 2> transform, WhiteningReport report,
                       AO2MODataVersion version, Allocator allocator,
                       std::size_t byte_limit, std::size_t pair_tile = 32)
      : version_(version),
        auxiliary_(transform.shape()[1]),
        tile_(pair_tile),
        report_(report) {
    static_assert(std::is_convertible_v<U, T>);
    ArrayRequire(
        version.revision != 0 && report.status == SolverStatus::kConverged &&
            report.rank == transform.shape()[0] && report.rank <= auxiliary_,
        ArrayErrorCode::kLayout);
    Allocate(allocator, byte_limit, 0);
    auto packed = memory_.Bind(values_.Span(), 0);
    for (std::size_t q = 0; q < report.rank; ++q) {
      for (std::size_t p = 0; p < auxiliary_; ++p) {
        const auto value = transform.At({q, p});
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
        packed[q * auxiliary_ + p] = T(value);
      }
    }
  }
  NDArray<const T, 2> Transform() const {
    return {values_.Span().subspan(memory_.offsets[0], memory_.counts[0]),
            {report_.rank, auxiliary_}};
  }
  std::size_t AuxiliarySize() const {
    return auxiliary_;
  }
  const WhiteningReport& Report() const {
    return report_;
  }
  AO2MODataVersion Version() const {
    return version_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  std::size_t PreparationBytes() const {
    return preparation_bytes_;
  }
  // Reader fills all auxiliary rows of a bounded pair-column panel. Sink
  // receives its whitened columns synchronously; neither may retain the views.
  // Caller owns callback resource admission, alias checks and failure cleanup.
  template <class Read, class Write>
  void Execute(std::size_t columns, Read&& read, Write&& write,
               const EinsumExecutionPolicy& execution = {}) {
    const auto rank = report_.rank;
    (void)ArrayMultiply(ArrayMultiply(auxiliary_, columns), sizeof(T));
    (void)ArrayMultiply(ArrayMultiply(rank, columns), sizeof(T));
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    if (rank == 0 || columns == 0) {
      return;
    }
    const NDArray<const T, 2> transform(memory_.Bind(values_.Span(), 0),
                                        {rank, auxiliary_});
    for (std::size_t first = 0; first < columns;) {
      const auto count = std::min(tile_, columns - first);
      const NDArray<T, 2> input(memory_.Bind(values_.Span(), 1),
                                {auxiliary_, count});
      const NDArray<T, 2> result(memory_.Bind(values_.Span(), 2),
                                 {rank, count});
      read(first, input);
      MatmulInto(execution, transform, input, result);
      write(first, NDArray<const T, 2>(result));
      first += count;
    }
  }
  template <AO2MOScalar A>
  void ExecuteInto(NDArray<const A, 2> integrals, NDArray<T, 2> output,
                   const EinsumExecutionPolicy& execution = {}) {
    static_assert(std::is_convertible_v<A, T>);
    const auto columns = integrals.shape()[1];
    ArrayRequire(integrals.shape()[0] == auxiliary_ &&
                     output.shape()[0] == report_.rank &&
                     output.shape()[1] == columns,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, integrals);
    Execute(
        columns,
        [&](std::size_t first, NDArray<T, 2> input) {
          for (std::size_t q = 0; q < auxiliary_; ++q) {
            for (std::size_t j = 0; j < input.shape()[1]; ++j) {
              input.At({q, j}) = autoqc::as<T>(
                  integrals.Read(integrals.Offset(std::array{q, first + j})));
            }
          }
        },
        [&](std::size_t first, NDArray<const T, 2> result) {
          for (std::size_t q = 0; q < report_.rank; ++q) {
            for (std::size_t j = 0; j < result.shape()[1]; ++j) {
              output.At({q, first + j}) = result.At({q, j});
            }
          }
        },
        execution);
  }

 private:
  void Allocate(Allocator allocator, std::size_t byte_limit,
                std::size_t scratch) {
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(tile_ > 0, ArrayErrorCode::kBounds);
    ArrayRequire(auxiliary_ <= limit && tile_ <= limit,
                 ArrayErrorCode::kOverflow);
    memory_.Add(std::array{auxiliary_, auxiliary_});
    memory_.Add(std::array{auxiliary_, tile_});
    memory_.Add(std::array{auxiliary_, tile_});
    preparation_bytes_ = ArraySizeAdd(Bytes(), scratch);
    ArrayRequire(preparation_bytes_ <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage = memory_.Allocate(allocator);
    ArrayRequire(static_cast<bool>(storage), ArrayErrorCode::kWorkspace);
    values_ = std::move(storage).Value();
  }
  AO2MODataVersion version_;
  std::size_t auxiliary_, tile_, preparation_bytes_ = 0;
  WhiteningReport report_;
  TensorMemoryPlan<T, 3> memory_;
  Buffer<T> values_;
};

enum class AO2MOFactorProduct : std::uint8_t { kBilinear, kConjugateRight };

// Selected pair-matrix block from already transformed factors. Bilinear is
// the chemists' real-AO convention even when MO factors are complex. The
// explicit alternative contracts conjugated supplied right factors; callers
// must supply the correspondingly oriented factors, not reinterpret ERI.
template <AO2MOScalar T>
class AO2MOFactorReconstruction {
 public:
  AO2MOFactorReconstruction(
      AO2MODataVersion decomposition, std::size_t auxiliary,
      std::size_t left_pairs, std::size_t right_pairs, Allocator allocator,
      std::size_t byte_limit, std::size_t pair_tile = 32,
      std::size_t auxiliary_tile = 64,
      AO2MOFactorProduct product = AO2MOFactorProduct::kBilinear)
      : decomposition_(decomposition),
        shape_{auxiliary, left_pairs, right_pairs},
        tile_(pair_tile),
        aux_tile_(auxiliary_tile),
        product_(product) {
    ArrayRequire(decomposition.revision != 0 &&
                     product <= AO2MOFactorProduct::kConjugateRight,
                 ArrayErrorCode::kLayout);
    ArrayRequire(tile_ > 0 && aux_tile_ > 0, ArrayErrorCode::kBounds);
    const auto m = std::min(tile_, left_pairs),
               n = std::min(tile_, right_pairs);
    const auto k = std::min(aux_tile_, auxiliary);
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(m <= limit && n <= limit && k <= limit,
                 ArrayErrorCode::kOverflow);
    (void)ArrayMultiply(ArrayMultiply(left_pairs, right_pairs), sizeof(T));
    memory_.Add(std::array{m, k});
    memory_.Add(std::array{k, n});
    memory_.Add(std::array{m, n});
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage = memory_.Allocate(allocator);
    ArrayRequire(static_cast<bool>(storage), ArrayErrorCode::kWorkspace);
    values_ = std::move(storage).Value();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  template <AO2MOScalar A, AO2MOScalar B>
  void ExecuteInto(AO2MOFactorMatrix<A> left, AO2MOFactorMatrix<B> right,
                   NDArray<T, 2> output, std::span<const double> weights = {},
                   const EinsumExecutionPolicy& execution = {}, T alpha = T{1},
                   T beta = T{}) {
    static_assert(std::is_convertible_v<A, T> && std::is_convertible_v<B, T>);
    const auto [aux, m, n] = shape_;
    ArrayRequire(left.decomposition == decomposition_ &&
                     right.decomposition == decomposition_,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        left.values.shape()[0] == aux && right.values.shape()[0] == aux &&
            left.values.shape()[1] == m && right.values.shape()[1] == n &&
            output.shape()[0] == m && output.shape()[1] == n &&
            (weights.empty() || weights.size() == aux),
        ArrayErrorCode::kShape);
    ArrayCheckOutput(output, left.values, right.values);
    ArrayCheckScratch(weights, output);
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    for (double weight : weights) {
      ArrayRequire(std::isfinite(weight), ArrayErrorCode::kNumeric);
    }
    for (std::size_t i = 0; i < m; i += tile_) {
      const auto mi = std::min(tile_, m - i);
      for (std::size_t j = 0; j < n; j += tile_) {
        const auto nj = std::min(tile_, n - j);
        const NDArray<T, 2> result(memory_.Bind(values_.Span(), 2), {mi, nj});
        if (aux == 0 || alpha == T{}) {
          FillInto(result, T{});
        } else {
          for (std::size_t q = 0; q < aux; q += aux_tile_) {
            const auto count = std::min(aux_tile_, aux - q);
            const NDArray<T, 2> a(memory_.Bind(values_.Span(), 0), {mi, count});
            const NDArray<T, 2> b(memory_.Bind(values_.Span(), 1), {count, nj});
            for (std::size_t k = 0; k < count; ++k) {
              const double weight = weights.empty() ? 1 : weights[q + k];
              for (std::size_t r = 0; r < mi; ++r) {
                a.At({r, k}) =
                    autoqc::as<T>(left.values.Read(
                        left.values.Offset(std::array{q + k, i + r}))) *
                    weight;
              }
              for (std::size_t s = 0; s < nj; ++s) {
                const auto value = right.values.Read(
                    right.values.Offset(std::array{q + k, j + s}));
                b.At({k, s}) = autoqc::as<T>(
                    product_ == AO2MOFactorProduct::kConjugateRight
                        ? ArrayConjugate(value)
                        : value);
              }
            }
            MatmulInto(execution, a, b, result, {}, alpha, q == 0 ? T{} : T{1});
          }
        }
        for (std::size_t r = 0; r < mi; ++r) {
          for (std::size_t s = 0; s < nj; ++s) {
            const auto value = result.At({r, s});
            output.At({i + r, j + s}) =
                beta == T{} ? value : value + beta * output.At({i + r, j + s});
          }
        }
      }
    }
  }

 private:
  AO2MODataVersion decomposition_;
  std::array<std::size_t, 3> shape_;
  std::size_t tile_, aux_tile_;
  AO2MOFactorProduct product_;
  TensorMemoryPlan<T, 3> memory_;
  Buffer<T> values_;
};

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_FACTORS_HPP
