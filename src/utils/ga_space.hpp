#ifndef AUTOQC_UTILS_GA_SPACE_HPP
#define AUTOQC_UTILS_GA_SPACE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

// One contiguous basis interval per rank. GA's row-major [vectors, basis]
// tiles are column-major [local basis, vectors] to the local solver kernels.
// A bank and its space must outlive all of their borrowed views.
template <LapackScalar T>
class GlobalArraySpace {
 public:
  using Scalar = T;
  using StorageScalar = T;

  template <class U, std::size_t rank>
  class View {
   public:
    GlobalArrayView<U, 2> Array() const {
      return array_;
    }
    std::size_t FirstColumn() const {
      return first_;
    }

   private:
    friend class GlobalArraySpace;
    View(const GlobalArraySpace* space, GlobalArrayView<U, 2> array,
         std::size_t first, std::size_t columns)
        : space_(space), array_(array), first_(first), columns_(columns) {}
    const GlobalArraySpace* space_;
    GlobalArrayView<U, 2> array_;
    std::size_t first_, columns_;
  };

  class Bank {
   public:
    ~Bank() = default;
    Bank(const Bank&) = delete;
    Bank& operator=(const Bank&) = delete;
    Bank(Bank&&) = default;
    Bank& operator=(Bank&&) = delete;

   private:
    friend class GlobalArraySpace;
    Bank(const GlobalArraySpace& space, GlobalArray<T, 2> array)
        : space_(&space), array_(std::move(array)) {}
    const GlobalArraySpace* space_;
    GlobalArray<T, 2> array_;
  };
  using WorkspaceBank = Bank;
  using Block = View<T, 2>;
  using ConstBlock = View<const T, 2>;
  using Vector = View<T, 1>;
  using ConstVector = View<const T, 1>;

  static std::size_t LayoutBytes(const ExecutionContext& context,
                                 std::size_t dimension) {
    return ArrayMultiply(
        ArraySizeAdd(std::min(dimension, as<std::size_t>(context.Size())), 1),
        sizeof(std::size_t));
  }

  GlobalArraySpace(ExecutionContext& context, std::size_t dimension,
                   std::span<const std::uint64_t> basis_identity,
                   Allocator allocator, std::size_t limit = kMaxAllocation)
      : context_(context),
        dimension_(dimension),
        local_(PrepareLayout(allocator, basis_identity, limit)) {}
  GlobalArraySpace(const GlobalArraySpace&) = delete;
  GlobalArraySpace& operator=(const GlobalArraySpace&) = delete;
  ~GlobalArraySpace() {
    context_.ReleaseResource();
  }

  std::size_t Dimension() const {
    return dimension_;
  }
  std::size_t LocalRows() const {
    return local_.Dimension();
  }
  std::size_t LocalBegin() const {
    const auto rank = as<std::size_t>(context_.Rank());
    return boundaries_.Span()[std::min(rank, boundaries_.Size() - 1)];
  }
  std::size_t StorageElements(std::size_t columns) const {
    return local_.StorageElements(columns);
  }
  ExecutionContext& Context() const {
    return context_;
  }

  GlobalArrayRequirements BankRequirements(std::size_t columns) const {
    (void)StorageElements(columns);
    return GlobalArray<T, 2>::Query(context_, Spec(columns));
  }
  Bank MakeBank(std::size_t columns, Allocator allocator,
                std::size_t limit = kMaxAllocation) const {
    LocalPhase([&] { (void)StorageElements(columns); });
    return Bank(*this,
                GlobalArray<T, 2>(context_, allocator, Spec(columns), limit));
  }
  // The payload must contain live T objects and outlive the returned bank.
  // limit covers metadata; the caller already admitted the payload.
  Bank BorrowBank(std::span<T> payload, std::size_t columns,
                  Allocator allocator, std::size_t limit) const {
    std::size_t total = 0;
    LocalPhase([&] {
      const auto required = BankRequirements(columns);
      ArrayRequire(payload.size() == required.elements &&
                       required.metadata_bytes <= limit,
                   ArrayErrorCode::kWorkspace);
      total = required.TotalBytes();
    });
    return Bank(*this, GlobalArray<T, 2>(context_, allocator, Spec(columns),
                                         payload, total));
  }

  Block Bind(Bank& bank) const {
    ArrayRequire(bank.space_ == this, ArrayErrorCode::kLayout);
    auto array = bank.array_.Handle();
    return {this, array, 0, array.shape()[0]};
  }
  View<const T, 2> Bind(const Bank& bank) const {
    ArrayRequire(bank.space_ == this, ArrayErrorCode::kLayout);
    auto array = bank.array_.Handle();
    return {this, array, 0, array.shape()[0]};
  }

  template <class U>
  void ValidateVector(View<U, 1> vector) const {
    Validate(vector);
  }
  template <class U>
  void ValidateBlock(View<U, 2> block) const {
    Validate(block);
  }
  template <class U>
  std::size_t Columns(View<U, 2> block) const {
    Validate(block);
    return block.columns_;
  }
  template <class U, std::size_t rank>
  View<const T, rank> ReadOnly(View<U, rank> view) const {
    Validate(view);
    return {this, view.array_.AsConst(), view.first_, view.columns_};
  }
  template <class U>
  View<U, 1> Column(View<U, 2> block, std::size_t j) const {
    ArrayRequire(j < Columns(block), ArrayErrorCode::kBounds);
    return {this, block.array_, block.first_ + j, 1};
  }
  template <class U>
  View<U, 2> Slice(View<U, 2> block, std::size_t first,
                   std::size_t count) const {
    const auto columns = Columns(block);
    ArrayRequire(first <= columns && count <= columns - first,
                 ArrayErrorCode::kBounds);
    return {this, block.array_, block.first_ + first, count};
  }
  template <class U, std::size_t rank>
  void MatchBank(View<U, rank> view) const {
    // The caller has already collectively checked the view's local binding.
    MatchSolver(std::array<std::uint64_t, 4>{
        identity_, view.array_.Descriptor().Identity(), view.first_,
        view.columns_});
  }

  // Synchronous local access. Keep all use of the NDArray inside the callback.
  template <class U, std::size_t rank, class F>
  decltype(auto) WithLocal(View<U, rank> view, F&& function) const {
    Validate(view);
    const auto use = [&](NDArray<U, 2> block) -> decltype(auto) {
      if constexpr (rank == 1) {
        return function(local_.Column(block, 0));
      } else {
        return function(block);
      }
    };
    if (!LocalRows() || !view.columns_) {
      return use(NDArray<U, 2>({}, {LocalRows(), view.columns_}));
    }
    const auto tile = view.array_.Descriptor().LocalTileId(0);
    if constexpr (std::is_const_v<U>) {
      const auto lease = view.array_.LocalTile(tile);
      return use(local_.Slice(lease.View().TransposeView({1, 0}), view.first_,
                              view.columns_));
    } else {
      const auto lease = view.array_.WriteLocalTile(tile);
      return use(local_.Slice(lease.View().TransposeView({1, 0}), view.first_,
                              view.columns_));
    }
  }

  template <class X, class Y>
  bool Overlaps(X x, Y y) const {
    return WithLocal(x, [&](auto a) {
      return WithLocal(y, [&](auto b) { return local_.Overlaps(a, b); });
    });
  }
  template <class X>
  void CheckStorage(std::span<std::byte> scratch, X x) const {
    WithLocal(x, [&](auto a) { local_.CheckStorage(scratch, a); });
  }
  template <class X, class Y>
  void Copy(X x, Y y) const {
    WithLocal(
        x, [&](auto a) { WithLocal(y, [&](auto b) { local_.Copy(a, b); }); });
  }
  template <class Y>
  void Fill(Y y, T value = {}) const {
    WithLocal(y, [&](auto b) { local_.Fill(b, value); });
  }
  template <class Y>
  void Scale(T alpha, Y y) const {
    WithLocal(y, [&](auto b) { local_.Scale(alpha, b); });
  }
  template <class X, class Y>
  void Axpy(T alpha, X x, Y y) const {
    WithLocal(x, [&](auto a) {
      WithLocal(y, [&](auto b) { local_.Axpy(alpha, a, b); });
    });
  }

  template <class U>
  double Norm(View<U, 1> x) const {
    if (context_.Size() == 1) {
      return WithLocal(x, [&](auto a) { return local_.Norm(a); });
    }
    const auto visit = [&](auto&& take) {
      WithLocal(x, [&](auto a) { ForNormComponents(a.AsConst(), take); });
    };
    bool nan = false;
    const auto scale = context_.Max<double>([&] {
      double peak = 0.;
      visit([&](double value) {
        nan |= std::isnan(value);
        peak = std::max(peak, value);
      });
      return peak;
    });
    if (!std::isfinite(scale) || scale == 0) {
      return context_.MaxCount(nan) ? std::numeric_limits<double>::quiet_NaN()
                                    : scale;
    }
    double squared = nan ? std::numeric_limits<double>::quiet_NaN() : 0.;
    visit([&](double value) {
      const auto relative = value / scale;
      squared += relative * relative;
    });
    return scale * std::sqrt(context_.Sum(squared));
  }
  bool BatchesNorms() const {
    return context_.Size() > 1;
  }
  // Blocks are read in order, with one result and scratch element per column.
  // All ranks use the same block order and column counts.
  void NormsInto(std::span<const ConstBlock> blocks, std::span<double> norms,
                 std::span<double> scratch) const {
    const auto validate = [&] {
      std::size_t columns = 0;
      for (auto block : blocks) {
        columns = ArraySizeAdd(columns, Columns(block));
        CheckStorage(std::as_writable_bytes(norms), block);
        CheckStorage(std::as_writable_bytes(scratch), block);
      }
      ArrayRequire(norms.size() == columns && scratch.size() == columns,
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(!ArrayRangesOverlap(norms.data(), norms.size_bytes(),
                                       scratch.data(), scratch.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    const auto visit_columns = [&](auto&& take) {
      std::size_t i = 0;
      for (auto block : blocks) {
        WithLocal(block, [&](auto tile) {
          for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
            take(i++, local_.Column(tile, j));
          }
        });
      }
    };
    if (!BatchesNorms()) {
      validate();
      visit_columns(
          [&](auto i, auto column) { norms[i] = local_.Norm(column); });
      return;
    }
    context_.Max(norms, [&] {
      validate();
      visit_columns([&](auto i, auto column) {
        double peak = 0.;
        bool nan = false;
        ForNormComponents(column, [&](double value) {
          nan |= std::isnan(value);
          peak = std::max(peak, value);
        });
        // Carry NaNs as finite markers in the sum for nonfinite columns.
        scratch[i] = nan ? 1. : 0.;
        norms[i] = nan ? std::numeric_limits<double>::infinity() : peak;
      });
    });
    context_.Sum(scratch, [&] {
      visit_columns([&](auto i, auto column) {
        const auto scale = norms[i];
        if (scale > 0. && std::isfinite(scale)) {
          // Accumulate components before taking a square root so that rounding
          // local subnormal norms cannot lose part of the global norm.
          double squared = 0.;
          ForNormComponents(column, [&](double value) {
            const auto ratio = value / scale;
            squared += ratio * ratio;
          });
          scratch[i] = squared;
        }
      });
    });
    for (std::size_t i = 0; i < norms.size(); ++i) {
      if (std::isinf(norms[i])) {
        if (scratch[i] != 0.) {
          norms[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        norms[i] *= std::sqrt(scratch[i]);
      }
    }
  }
  template <class X, class Y>
  T Dotc(X x, Y y) const {
    const auto dot = [&] {
      return WithLocal(x, [&](auto a) {
        return WithLocal(y, [&](auto b) { return local_.Dotc(a, b); });
      });
    };
    return context_.Size() == 1 ? dot() : context_.Sum<T>(dot);
  }
  template <class Q, class W>
  void GramInto(Q q, W w, NDArray<T, 2> h) const {
    LocalPhase([&] {
      ArrayRequire(h.IsContiguous(ArrayOrder::kColumnMajor),
                   ArrayErrorCode::kLayout);
      WithLocal(q, [&](auto a) {
        WithLocal(w, [&](auto b) { local_.GramInto(a, b, h); });
      });
    });
    if (context_.Size() > 1) {
      context_.Sum(std::span(h.data(), h.Size()));
    }
  }
  template <class Q, class W>
  void GramBorderInto(Q q, W w, std::size_t previous,
                      std::span<T> storage) const {
    const auto project = [&] {
      WithLocal(q, [&](auto a) {
        WithLocal(
            w, [&](auto b) { local_.GramBorderInto(a, b, previous, storage); });
      });
    };
    if (context_.Size() > 1) {
      context_.Sum(storage, project);
    } else {
      project();
    }
  }
  template <class Q, class U>
  void ProjectVectorInto(View<Q, 2> q, View<U, 1> w,
                         std::span<T> result) const {
    if (context_.Size() == 1) {
      WithLocal(q, [&](auto a) {
        WithLocal(w, [&](auto b) { local_.ProjectVectorInto(a, b, result); });
      });
      return;
    }
    const View<U, 2> column(w.space_, w.array_, w.first_, 1);
    LocalPhase([&] {
      const auto columns = Columns(q);
      ArrayRequire(result.size() >= columns, ArrayErrorCode::kWorkspace);
      const auto output = ArrayColumnMatrix(result, columns, 1);
      WithLocal(q, [&](auto a) {
        WithLocal(column, [&](auto b) { local_.GramInto(a, b, output); });
      });
    });
    context_.Sum(result.first(q.columns_));
  }
  template <class Q, class C, class Y>
  void CombineInto(Q q, C c, Y y, T alpha = T{1}, T beta = {}) const {
    LocalPhase([&] {
      WithLocal(q, [&](auto a) {
        WithLocal(y, [&](auto b) { local_.CombineInto(a, c, b, alpha, beta); });
      });
    });
  }
  void CombinePrefixInPlace(Block basis, NDArray<const T, 2> coefficients,
                            std::span<T> scratch) const {
    LocalPhase([&] {
      WithLocal(basis, [&](auto tile) {
        local_.CombinePrefixInPlace(tile, coefficients, scratch);
      });
    });
  }
  // All participating ranks call these stages in the same order.
  template <class F>
  void LocalPhase(F&& work) const {
    if (context_.Size() > 1) {
      context_.Validate(std::forward<F>(work));
    } else {
      work();
    }
  }
  bool SolverAllTrue(bool status) const {
    return context_.Size() == 1 ? status : context_.MaxCount(!status) == 0;
  }
  void MatchSolver(std::span<const std::uint64_t> options) const {
    if (context_.Size() > 1) {
      context_.MatchWords(options);
    }
  }
  int ProjectedEigh(NDArray<T, 2> h, NDArray<double, 1> values,
                    NDArray<T, 2> vectors, LapackWorkspace<T> workspace) const {
    std::int32_t info = 0;
    LocalPhase([&] {
      ArrayRequire(vectors.IsContiguous(ArrayOrder::kColumnMajor) &&
                       values.IsContiguous(),
                   ArrayErrorCode::kLayout);
      if (context_.Rank() == 0) {
        info = EighInto(h, values, vectors, workspace);
      }
    });
    if (context_.Size() > 1) {
      context_.Broadcast(std::span(&info, 1), 0);
      if (!info) {
        context_.Broadcast(std::span(values.data(), values.Size()), 0);
        context_.Broadcast(std::span(vectors.data(), vectors.Size()), 0);
      }
    }
    return info;
  }

 private:
  template <class F>
  static void ForNormComponents(NDArray<const T, 1> column, F&& take) {
    for (std::size_t i = 0; i < column.Size(); ++i) {
      const auto value = column.Read(as<std::ptrdiff_t>(i));
      take(std::abs(std::real(value)));
      if constexpr (!std::is_same_v<T, double>) {
        take(std::abs(std::imag(value)));
      }
    }
  }

  template <class U, std::size_t rank>
  void Validate(View<U, rank> view) const {
    // Bound views are constructed solely from a bank's exact row mapping.
    ArrayRequire(view.space_ == this, ArrayErrorCode::kLayout);
  }

  std::size_t PrepareLayout(Allocator allocator,
                            std::span<const std::uint64_t> basis_identity,
                            std::size_t limit) {
    MatchSolver(std::array<std::uint64_t, 2>{dimension_, ArrayMpiTypeTag<T>()});
    MatchSolver(basis_identity);
    const auto ranks = as<std::size_t>(context_.Size());
    const auto rank = as<std::size_t>(context_.Rank());
    const auto quotient = dimension_ / ranks, remainder = dimension_ % ranks;
    LocalPhase([&] {
      const auto bytes = LayoutBytes(context_, dimension_);
      ArrayRequire(!basis_identity.empty(), ArrayErrorCode::kLayout);
      ArrayRequire(
          quotient + (remainder != 0) <= BlasCapabilities::kIntegerLimit,
          ArrayErrorCode::kOverflow);
      ArrayRequire(bytes <= std::min(limit, context_.MemoryLimit()),
                   ArrayErrorCode::kWorkspace);
      auto buffer = Buffer<std::size_t>::CreateForOverwrite(
          allocator, bytes / sizeof(std::size_t));
      ArrayRequire(static_cast<bool>(buffer), ArrayErrorCode::kWorkspace);
      boundaries_ = std::move(buffer).Value();
    });
    for (std::size_t i = 0; i < boundaries_.Size(); ++i) {
      boundaries_.Span()[i] = i * quotient + std::min(i, remainder);
    }
    identity_ = context_.NewIdentity();
    context_.RetainResource();
    return quotient + (rank < remainder);
  }

  GlobalArraySpec<2> Spec(std::size_t columns) const {
    return {.shape = {columns, dimension_},
            .tile_shape = {std::max(columns, std::size_t{1}), 1},
            .boundaries = {std::span<const std::size_t>{}, boundaries_.Span()},
            .distribution = GlobalArrayDistribution::kBlock};
  }

  ExecutionContext& context_;
  std::size_t dimension_;
  Buffer<std::size_t> boundaries_;
  std::uint64_t identity_ = 0;
  NDArraySpace<T> local_;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_GA_SPACE_HPP
