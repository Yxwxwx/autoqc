#ifndef AUTOQC_AO2MO_RELATIVISTIC_HPP
#define AUTOQC_AO2MO_RELATIVISTIC_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include "ao2mo/distributed.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// Incore scalar-real AO -> complex two-component MO transform. Alpha/beta
// requests use the same scalar spherical AO frame and identical MO extents;
// split GHF or convert j-spinor coefficients explicitly before preparation.
// Two bra channels accumulate into one half; two ket channels into the result.
// No real-MO pair symmetry is inferred. Coefficients are frozen snapshots.
// Source/output must be contiguous and admitted separately. Bytes() covers
// the selected coefficient packs, resident quarter/half and workspace object.
class AO2MOSpinorWorkspace {
 public:
  using Scalar = std::complex<double>;
  using Request = AO2MORequest<Scalar, Scalar, Scalar, Scalar>;
  static TensorMemoryPlan<Scalar, 10> Query(
      const AOFrame& scalar, const Request& alpha, const Request& beta,
      AO2MOPacking packing = AO2MOPacking::kS1, std::size_t workers = 1) {
    ArrayRequire(
        scalar.layout == AOFrameLayout::kNative &&
            scalar.representation == AoRepresentation::kSpherical &&
            (packing == AO2MOPacking::kS1 || packing == AO2MOPacking::kS4),
        ArrayErrorCode::kLayout);
    ArrayRequire(workers > 0 && (packing == AO2MOPacking::kS4 || workers == 1),
                 ArrayErrorCode::kThread);
    alpha.Validate({scalar, scalar, scalar, scalar});
    beta.Validate({scalar, scalar, scalar, scalar});
    ArrayRequire(alpha.Shape() == beta.Shape(), ArrayErrorCode::kShape);
    const auto n = scalar.dimension;
    const auto shape = alpha.Shape();
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    for (const auto extent : {n, shape[0], shape[1], shape[2], shape[3]}) {
      ArrayRequire(extent <= limit, ArrayErrorCode::kOverflow);
    }
    (void)ArrayMultiply(ArrayProduct(shape), sizeof(Scalar));
    const bool empty = n == 0 || ArrayProduct(shape) == 0;
    if (packing == AO2MOPacking::kS4) {
      // The mixed GEMM exposes both complex components as real columns.
      ArrayRequire(shape[0] <= limit / 4, ArrayErrorCode::kOverflow);
      for (const auto extent : {n, shape[0], shape[2]}) {
        ArrayRequire(extent <= limit / 2, ArrayErrorCode::kOverflow);
      }
      TensorMemoryPlan<Scalar, 10> memory;
      memory.Add(std::array{n, 2 * shape[0]});
      memory.Add(std::array{2 * n, shape[1]});
      memory.Add(std::array{n, 2 * shape[2]});
      memory.Add(std::array{2 * n, shape[3]});
      memory.Add(std::array{workers, empty ? 0UZ : n, 2 * shape[0]});
      memory.Add(std::array{workers, empty ? 0UZ : shape[0], 2 * n});
      memory.Add(std::array{empty ? 0UZ : PairCount(n, PairKind::kSymmetric),
                            shape[0], shape[1]});
      memory.Add(std::array{workers, empty ? 0UZ : n, n});
      memory.Add(std::array{workers, empty ? 0UZ : n, 2 * shape[2]});
      memory.Add(std::array{workers, empty ? 0UZ : shape[2], 2 * n});
      return memory;
    }
    if (!empty) {
      for (const auto rows :
           {ArrayProduct(std::array{n, n, n}),
            ArrayProduct(std::array{n, n, shape[0]}),
            ArrayProduct(std::array{n, shape[0], shape[1]}),
            ArrayProduct(std::array{shape[0], shape[1], shape[2]})}) {
        ArrayRequire(rows <= limit, ArrayErrorCode::kOverflow);
      }
    }
    TensorMemoryPlan<Scalar, 10> memory;
    for (std::size_t slot = 0; slot < 4; ++slot) {
      memory.Add(std::array{n, shape[slot]});
      memory.Add(std::array{n, shape[slot]});
    }
    memory.Add(
        std::array{empty ? 0UZ
                         : std::max(ArrayProduct(std::array{n, n, n, shape[0]}),
                                    ArrayProduct(std::array{
                                        n, shape[0], shape[1], shape[2]}))});
    memory.Add(std::array{
        empty ? 0UZ : ArrayProduct(std::array{n, n, shape[0], shape[1]})});
    return memory;
  }
  static std::size_t CoulombRowsBytes(const AOFrame& scalar,
                                      const Request& alpha, const Request& beta,
                                      std::size_t workers) {
    const auto shape = alpha.Shape();
    return ArraySizeAdd(
        sizeof(AO2MOSpinorWorkspace),
        ArraySizeAdd(
            Query(scalar, alpha, beta, AO2MOPacking::kS4, workers).Bytes(),
            ArrayProduct(
                std::array{workers, shape[2], shape[3], sizeof(Scalar)})));
  }
  AO2MOSpinorWorkspace(const AOFrame& scalar, const Request& alpha,
                       const Request& beta, Allocator allocator,
                       std::size_t byte_limit,
                       AO2MOPacking packing = AO2MOPacking::kS1,
                       std::size_t workers = 1)
      : n_(scalar.dimension),
        shape_(alpha.Shape()),
        packing_(packing),
        workers_(workers),
        memory_(Query(scalar, alpha, beta, packing, workers)) {
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage = Buffer<Scalar>::CreateForOverwrite(
        allocator, memory_.elements,
        *std::max_element(memory_.alignments.begin(),
                          memory_.alignments.end()));
    if (!storage) {
      throw std::bad_alloc();
    }
    values_ = std::move(storage).Value();
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (Pack(i, 0, std::get<i>(alpha.coefficients)), ...);
      (Pack(i, 1, std::get<i>(beta.coefficients)), ...);
    }(std::make_index_sequence<4>{});
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  const std::array<std::size_t, 4>& Shape() const {
    return shape_;
  }
  void ExecuteInto(NDArray<const double, 4> source, NDArray<Scalar, 4> output,
                   const EinsumExecutionPolicy& execution = {}) {
    ArrayRequire(
        packing_ == AO2MOPacking::kS1 &&
            std::ranges::equal(source.shape(), std::array{n_, n_, n_, n_}) &&
            std::ranges::equal(output.shape(), shape_),
        ArrayErrorCode::kShape);
    Validate(source, output, execution);
    if (output.Size() == 0) {
      return;
    }
    if (n_ == 0) {
      FillInto(output, Scalar{});
      return;
    }
    const auto p = shape_[0], q = shape_[1], r = shape_[2], s = shape_[3];
    const auto quarter = memory_.Bind(values_.Span(), 8);
    const auto half = memory_.Bind(values_.Span(), 9);
    const auto matrix = [&](auto storage, std::size_t rows) {
      using Element = typename decltype(storage)::element_type;
      return NDArray<Element, 2>(storage, {rows, n_},
                                 {1, as<std::ptrdiff_t>(rows)});
    };
    const auto coefficient = [&](std::size_t slot, std::size_t spin) {
      return NDArray<const Scalar, 2>(
          memory_.Bind(values_.Span(), 2 * slot + spin), {n_, shape_[slot]});
    };
    for (std::size_t spin = 0; spin < 2; ++spin) {
      const auto rows = n_ * n_ * n_;
      MatmulInto(
          execution,
          matrix(source.Storage().subspan(source.Origin(), source.Size()),
                 rows),
          coefficient(0, spin), NDArray<Scalar, 2>(quarter, {rows, p}));
      MatmulInto(
          execution, matrix(std::span<const Scalar>(quarter), n_ * n_ * p),
          coefficient(1, spin), NDArray<Scalar, 2>(half, {n_ * n_ * p, q}), {},
          Scalar{1}, spin == 0 ? Scalar{} : Scalar{1});
    }
    for (std::size_t spin = 0; spin < 2; ++spin) {
      MatmulInto(execution, matrix(std::span<const Scalar>(half), n_ * p * q),
                 coefficient(2, spin),
                 NDArray<Scalar, 2>(quarter, {n_ * p * q, r}));
      MatmulInto(execution, matrix(std::span<const Scalar>(quarter), p * q * r),
                 coefficient(3, spin), output.Reshape<2>({p * q * r, s}), {},
                 Scalar{1}, spin == 0 ? Scalar{} : Scalar{1});
    }
  }

  // Trusted real s4 source: both AO pairs are symmetric, without weights or
  // conjugation on their mirrors. The pair matrix need not be symmetric under
  // pair exchange. Pair order is i*(i+1)/2+j, i>=j, as in GtoSymmetry::kS4.
  void ExecuteInto(NDArray<const double, 2> source, NDArray<Scalar, 4> output,
                   const EinsumExecutionPolicy& execution = {}) {
    const auto pairs = PairCount(n_, PairKind::kSymmetric);
    ArrayRequire(packing_ == AO2MOPacking::kS4 && source.shape()[0] == pairs &&
                     source.shape()[1] == pairs,
                 ArrayErrorCode::kShape);
    Validate(source, output, execution);
    if (output.Size() == 0) {
      return;
    }
    if (n_ == 0) {
      FillInto(output, Scalar{});
      return;
    }
    auto target = output.Storage().subspan(output.Origin());
    const auto width = shape_[2] * shape_[3];
    TransformS4(
        source, execution, nullptr, false,
        [&](auto row, auto) {
          return NDArray<Scalar, 2>(target.subspan(row * width, width),
                                    {shape_[2], shape_[3]});
        },
        [](auto, auto, auto) {});
  }

  // Physical Coulomb adds AO pair exchange to s4. Emit each MO bra row
  // directly, optionally followed by its reversed ket (in the same ket order).
  template <class Emit>
  void CoulombRowsInto(NDArray<const double, 2> source, std::span<Scalar> rows,
                       bool reversed_ket, ExecutionContext& context,
                       Emit&& emit) {
    const auto pairs = PairCount(n_, PairKind::kSymmetric);
    const auto width = ArrayMultiply(shape_[2], shape_[3]);
    ArrayRequire(packing_ == AO2MOPacking::kS4 && source.IsContiguous() &&
                     source.shape()[0] == pairs && source.shape()[1] == pairs,
                 ArrayErrorCode::kShape);
    ArrayRequire(rows.size() >= ArrayMultiply(workers_, width),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckScratch(rows, source);
    ArrayCheckScratch(values_.Span(), source);
    ArrayRequire(
        !ArrayRangesOverlap(rows.data(), rows.size_bytes(),
                            values_.Span().data(), values_.Span().size_bytes()),
        ArrayErrorCode::kAliasing);
    if (!ArrayProduct(shape_)) {
      return;
    }
    if (!n_) {
      const NDArray<Scalar, 2> zero(rows.first(width), {shape_[2], shape_[3]});
      FillInto(zero, Scalar{});
      for (auto i = 0UZ; i < shape_[0] * shape_[1]; ++i) {
        emit(i, false, zero.AsConst());
        if (reversed_ket) {
          emit(i, true, zero.AsConst());
        }
      }
      return;
    }
    const auto& policy = context.Policy();
    const EinsumExecutionPolicy inner{ThreadingFor(policy).blas_threads,
                                      EinsumThreading::kAuto, policy.blas};
    TransformS4(
        source, inner, &context, reversed_ket,
        [&](auto, auto lane) {
          return NDArray<Scalar, 2>(rows.subspan(lane * width, width),
                                    {shape_[2], shape_[3]});
        },
        std::forward<Emit>(emit));
  }

 private:
  template <class Target, class Emit>
  void TransformS4(NDArray<const double, 2> source,
                   const EinsumExecutionPolicy& execution,
                   ExecutionContext* context, bool reversed_ket,
                   Target&& target, Emit&& emit) {
    const auto [p, q, r, s] = shape_;
    const auto pairs = source.shape()[0], bra = p * q;
    const auto c1 = Matrix(0, n_, 2 * p), c2 = Matrix(1, 2 * n_, q);
    const auto c3 = Matrix(2, n_, 2 * r), c4 = Matrix(3, 2 * n_, s);
    auto half = memory_.Bind(values_.Span(), 6);
    const auto run = [&](std::size_t count, auto&& task) {
      const auto lanes = context ? std::min(workers_, count) : 1UZ;
      const auto work = [&](std::size_t lane) {
        const auto begin =
            (count / lanes) * lane + std::min(count % lanes, lane);
        const auto end = begin + count / lanes + (lane < count % lanes);
        for (auto index = begin; index < end; ++index) {
          task(index, lane);
        }
      };
      if (context && lanes > 1) {
        context->ForEach(lanes, [&](auto lane, WorkerContext) { work(lane); });
      } else {
        work(0);
      }
    };
    run(pairs, [&](auto pair, auto lane) {
      const auto panel = Matrix(7, n_, n_, lane);
      const auto first = Matrix(4, n_, 2 * p, lane),
                 packed = Matrix(5, p, 2 * n_, lane);
      // std::complex permits array access to its real/imaginary components.
      const std::span<double> raw(reinterpret_cast<double*>(panel.data()),
                                  n_ * n_);
      const auto* ao = source.data();
      std::size_t ij = 0;
      for (auto i = 0UZ; i < n_; ++i) {
        for (auto j = 0UZ; j <= i; ++j, ++ij) {
          raw[i * n_ + j] = raw[j * n_ + i] =
              context ? ao[pair * pairs + ij] : ao[ij * pairs + pair];
        }
      }
      MatmulInto(execution, NDArray<const double, 2>(raw, {n_, n_}), c1, first);
      PackQuarter(first.AsConst(), packed, p);
      MatmulInto(execution, packed, c2,
                 NDArray<Scalar, 2>(half.subspan(pair * bra, bra), {p, q}));
    });
    run(bra, [&](auto row, auto lane) {
      const auto panel = Matrix(7, n_, n_, lane),
                 second = Matrix(8, n_, 2 * r, lane),
                 packed = Matrix(9, r, 2 * n_, lane);
      auto kl = 0UZ;
      for (auto k = 0UZ; k < n_; ++k) {
        for (auto l = 0UZ; l <= k; ++l, ++kl) {
          panel.data()[k * n_ + l] = panel.data()[l * n_ + k] =
              half[kl * bra + row];
        }
      }
      const auto result = target(row, lane);
      const auto finish = [&](bool reverse) {
        MatmulInto(execution, panel, c3, second);
        PackQuarter(second.AsConst(), packed, r);
        MatmulInto(execution, packed, c4, result);
        if (reverse) {
          for (auto& value : std::span(result.data(), result.Size())) {
            value = std::conj(value);
          }
        }
        emit(row, reverse, result.AsConst());
      };
      finish(false);
      if (reversed_ket) {
        // Conjugating both the half and result reverses just the ket spinors.
        for (auto& value : std::span(panel.data(), panel.Size())) {
          value = std::conj(value);
        }
        finish(true);
      }
    });
  }
  template <std::size_t rank>
  void Validate(NDArray<const double, rank> source, NDArray<Scalar, 4> output,
                const EinsumExecutionPolicy& execution) const {
    ArrayRequire(source.IsContiguous() && output.IsContiguous() &&
                     !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), shape_),
                 ArrayErrorCode::kShape);
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    ArrayCheckOutput(output, source);
    ArrayCheckScratch(values_.Span(), source, output);
    ArrayCheckScratch(std::span(this, 1), source, output);
  }
  NDArray<Scalar, 2> Matrix(std::size_t slot, std::size_t rows,
                            std::size_t columns, std::size_t lane = 0) {
    const auto count = rows * columns;
    return {memory_.Bind(values_.Span(), slot).subspan(lane * count, count),
            {rows, columns}};
  }
  void PackQuarter(NDArray<const Scalar, 2> quarter, NDArray<Scalar, 2> packed,
                   std::size_t width) const {
    for (std::size_t i = 0; i < width; ++i) {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        for (std::size_t k = 0; k < n_; ++k) {
          packed.data()[i * (2 * n_) + spin * n_ + k] =
              quarter.data()[k * (2 * width) + spin * width + i];
        }
      }
    }
  }
  void Pack(std::size_t slot, std::size_t spin,
            const AO2MOSelection<Scalar>& selection) {
    auto target = memory_.Bind(
        values_.Span(), packing_ == AO2MOPacking::kS4 ? slot : 2 * slot + spin);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < shape_[slot]; ++j) {
        auto value = selection.coefficients.Read(
            selection.coefficients.Offset(std::array{i, selection.columns[j]}));
        ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                     ArrayErrorCode::kNumeric);
        const auto width = shape_[slot];
        const auto index = packing_ != AO2MOPacking::kS4 ? i * width + j
                           : slot % 2 == 0 ? i * (2 * width) + spin * width + j
                                           : (spin * n_ + i) * width + j;
        target[index] = slot % 2 == 0 ? std::conj(value) : value;
      }
    }
  }
  std::size_t n_;
  std::array<std::size_t, 4> shape_;
  AO2MOPacking packing_;
  std::size_t workers_;
  TensorMemoryPlan<Scalar, 10> memory_;
  Buffer<Scalar> values_;
};

// RKB computes the physical terms, including small-component scales, exactly
// once. Selecting no-pair MO columns remains the caller's explicit decision.
inline JKReport ExecuteAO2MODirectInto(
    ExecutionContext& context, const RkbJKPlan& plan, RkbJKWorkspace& work,
    AO2MODirectBuffers<std::complex<double>>& buffers,
    GlobalArrayView<std::complex<double>, 2> output,
    DiracCoulombLevel level = DiracCoulombLevel::kSSSS) {
  std::size_t tasks = 0;
  context.Validate([&] {
    ArrayRequire(level <= DiracCoulombLevel::kSSSS, ArrayErrorCode::kLayout);
    tasks = work.TaskCount(level);
  });
  context.MatchWords(std::array<std::uint64_t, 5>{
      as<std::uint64_t>(level),
      std::bit_cast<std::uint64_t>(plan.Options().light_speed),
      as<std::uint64_t>(plan.Options().interaction), plan.Options().with_ssss,
      as<std::uint64_t>(plan.Coulomb())});
  return ExecuteAO2MODirectBindingInto(
      context, plan, work, buffers, output, tasks,
      [&](const auto& densities, const auto& outputs, JKTaskRange range) {
        return work.Compute(densities, outputs, true, false, GtoWrite::kAssign,
                            level, range);
      });
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_RELATIVISTIC_HPP
