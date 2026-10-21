// Adapted from wick_qc/src/backend/ndarray.hpp (Apache-2.0).
// Changes: borrowed data/metadata, checked arithmetic, explicit
// outputs/resources. Original license: docs/wick_qc.LICENSE; migration
// snapshot: tmp/ndarray-migration.
#ifndef AUTOQC_NDARRAY_HPP
#define AUTOQC_NDARRAY_HPP

#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/parallel.hpp"
#include "utils/simd.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace autoqc {

constexpr std::size_t ArrayProduct(std::span<const std::size_t> shape) {
  bool empty = false;
  for (auto n : shape) {
    ArrayRequire(n <= kMaxAllocation, ArrayErrorCode::kOverflow);
    empty |= n == 0;
  }
  std::size_t size = empty ? 0 : 1;
  for (auto n : shape) {
    size = ArrayMultiply(size, n);
  }
  return size;
}
constexpr std::ptrdiff_t ArrayAdd(std::ptrdiff_t a, std::ptrdiff_t b) {
  constexpr auto hi = std::numeric_limits<std::ptrdiff_t>::max();
  constexpr auto lo = std::numeric_limits<std::ptrdiff_t>::min();
  ArrayRequire((b <= 0 || a <= hi - b) && (b >= 0 || a >= lo - b),
               ArrayErrorCode::kOverflow);
  return a + b;
}
constexpr std::size_t ArrayMagnitude(std::ptrdiff_t value) {
  return value < 0 ? static_cast<std::size_t>(-(value + 1)) + 1
                   : static_cast<std::size_t>(value);
}
constexpr std::ptrdiff_t ArrayStrideProduct(std::ptrdiff_t a,
                                            std::ptrdiff_t b) {
  if (a == 0 || b == 0) {
    return 0;
  }
  const bool negative = (a < 0) != (b < 0);
  const auto limit = kMaxAllocation + static_cast<std::size_t>(negative);
  ArrayRequire(ArrayMagnitude(a) <= limit / ArrayMagnitude(b),
               ArrayErrorCode::kOverflow);
  const auto value = ArrayMagnitude(a) * ArrayMagnitude(b);
  if (negative && value == limit) {
    return std::numeric_limits<std::ptrdiff_t>::min();
  }
  return negative ? -static_cast<std::ptrdiff_t>(value)
                  : static_cast<std::ptrdiff_t>(value);
}
// Sufficient injectivity test for validated descriptors; interleaved outputs
// may be rejected even when every logical element has a distinct address.
constexpr bool ArrayIsNonOverlapping(std::span<const std::size_t> shape,
                                     std::span<const std::ptrdiff_t> strides,
                                     std::size_t size,
                                     std::size_t element_size = 1) {
  ArrayRequire(shape.size() == strides.size());
  if (size == 0) {
    return true;
  }
  using AxisStride = std::pair<std::size_t, std::size_t>;
  AxisStride previous{};
  std::size_t covered = 1;
  for (std::size_t pass = 0; pass < shape.size(); ++pass) {
    AxisStride selected{std::numeric_limits<std::size_t>::max(), shape.size()};
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      if (shape[axis] <= 1) {
        continue;
      }
      const AxisStride candidate{ArrayMagnitude(strides[axis]), axis};
      if (!pass || candidate > previous) {
        selected = std::min(selected, candidate);
      }
    }
    if (selected.second == shape.size()) {
      break;
    }
    if (selected.first < covered) {
      return false;
    }
    covered = ArraySizeAdd(
        covered, ArrayMultiply(shape[selected.second] - 1, selected.first));
    previous = selected;
  }
  (void)ArrayMultiply(covered, element_size);
  return true;
}

enum class ArrayOrder : std::uint8_t { kRowMajor, kColumnMajor };
constexpr void ContiguousStrides(std::span<const std::size_t> shape,
                                 std::span<std::ptrdiff_t> strides,
                                 ArrayOrder order = ArrayOrder::kRowMajor) {
  ArrayRequire(shape.size() == strides.size());
  (void)ArrayProduct(shape);
  std::size_t current = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    const auto axis = order == ArrayOrder::kRowMajor ? shape.size() - 1 - i : i;
    strides[axis] = static_cast<std::ptrdiff_t>(current);
    current = ArrayMultiply(current, shape[axis]);
  }
}
template <class T>
using ArrayReal = decltype(std::real(std::declval<std::remove_const_t<T>>()));
template <class T>
constexpr auto ArrayConjugate(T value) {
  if constexpr (std::is_arithmetic_v<T> || std::is_same_v<T, std::byte>) {
    return value;
  } else {
    return std::conj(value);
  }
}

struct NDArraySlice {
  enum class Kind : std::uint8_t { kAll, kRange, kIndex, kNewAxis };
  Kind kind = Kind::kAll;
  std::optional<std::ptrdiff_t> start, stop;
  std::ptrdiff_t step = 1;
  static constexpr NDArraySlice All() {
    return {};
  }
  static constexpr NDArraySlice Range(std::optional<std::ptrdiff_t> start,
                                      std::optional<std::ptrdiff_t> stop,
                                      std::ptrdiff_t step = 1) {
    ArrayRequire(
        step != 0 && step != std::numeric_limits<std::ptrdiff_t>::min(),
        ArrayErrorCode::kBounds);
    return {Kind::kRange, start, stop, step};
  }
  static constexpr NDArraySlice Index(std::ptrdiff_t index) {
    return {Kind::kIndex, index, index, 0};
  }
  static constexpr NDArraySlice NewAxis() {
    return {Kind::kNewAxis, {}, {}, 0};
  }
  struct Normalized {
    std::ptrdiff_t start, step;
    std::size_t length;
  };
  // Normalization retained from wick_qc, including omitted negative-step stop.
  constexpr Normalized Normalize(std::ptrdiff_t extent) const {
    ArrayRequire(extent >= 0, ArrayErrorCode::kBounds);
    if (kind == Kind::kAll) {
      return {0, 1, static_cast<std::size_t>(extent)};
    }
    ArrayRequire(kind == Kind::kRange && step != 0 &&
                     step != std::numeric_limits<std::ptrdiff_t>::min(),
                 ArrayErrorCode::kBounds);
    auto first = start.value_or(step > 0 ? 0 : extent - 1);
    auto last = stop.value_or(step > 0 ? extent : -1);
    if (start && first < 0) {
      first += extent;
    }
    if (stop && last < 0) {
      last += extent;
    }
    const auto low = step > 0 ? 0 : -1;
    const auto high = step > 0 ? extent : extent - 1;
    first = std::clamp(first, static_cast<std::ptrdiff_t>(low), high);
    last = std::clamp(last, static_cast<std::ptrdiff_t>(low), high);
    const auto length =
        step > 0 ? (first < last ? (last - first - 1) / step + 1 : 0)
                 : (first > last ? (first - last - 1) / -step + 1 : 0);
    return {first, step, static_cast<std::size_t>(length)};
  }
  static std::size_t Parse(std::string_view text,
                           std::span<NDArraySlice> output) {
    const auto trim = [](std::string_view s) {
      const auto a = s.find_first_not_of(" \t\n\r");
      return a == s.npos ? std::string_view{}
                         : s.substr(a, s.find_last_not_of(" \t\n\r") - a + 1);
    };
    const auto number =
        [&](std::string_view s) -> std::optional<std::ptrdiff_t> {
      s = trim(s);
      if (s.empty()) {
        return {};
      }
      std::ptrdiff_t value{};
      const auto parsed = std::from_chars(s.data(), s.data() + s.size(), value);
      ArrayRequire(
          parsed.ec == std::errc{} && parsed.ptr == s.data() + s.size(),
          ArrayErrorCode::kExpression);
      return value;
    };
    std::size_t count = 0;
    do {
      ArrayRequire(count < output.size(), ArrayErrorCode::kWorkspace);
      const auto comma = text.find(',');
      const auto token = trim(text.substr(0, comma));
      auto slice = All();
      if (token == "None" || token == "newaxis") {
        slice = NewAxis();
      } else if (!token.empty() && token != ":") {
        const auto colon = token.find(':');
        if (colon == token.npos) {
          slice = Index(number(token).value());
        } else {
          const auto tail = token.substr(colon + 1);
          const auto next = tail.find(':');
          slice = Range(
              number(token.substr(0, colon)), number(tail.substr(0, next)),
              next == tail.npos ? 1
                                : number(tail.substr(next + 1)).value_or(1));
        }
      }
      output[count++] = slice;
      if (comma == text.npos) {
        break;
      }
      text.remove_prefix(comma + 1);
    } while (true);
    return count;
  }
};

template <class T, std::size_t rank>
class NDArrayStorage;
template <class T, std::size_t rank>
class TileLease;

// A borrowed local view or distributed descriptor. Neither owns payload.
// Dynamic local rank borrows immutable shape/stride metadata as well.
template <class T = double, std::size_t r = std::dynamic_extent>
class NDArray {
 public:
  using ValueType = std::remove_const_t<T>;
  using Shape =
      std::conditional_t<r == std::dynamic_extent, std::span<const std::size_t>,
                         std::array<std::size_t, r>>;
  using Strides = std::conditional_t<r == std::dynamic_extent,
                                     std::span<const std::ptrdiff_t>,
                                     std::array<std::ptrdiff_t, r>>;
  constexpr NDArray()
    requires(r != 0 && r != std::dynamic_extent)
  = default;
  constexpr NDArray(std::span<T> storage, Shape shape, Strides strides,
                    std::size_t origin = 0, bool conjugated = false)
      : storage_(storage),
        shape_(shape),
        strides_(strides),
        origin_(origin),
        size_(ArrayProduct(shape_)),
        conjugated_(conjugated) {
    ArrayRequire(!conjugated || std::is_const_v<T>, ArrayErrorCode::kLayout);
    ArrayRequire(shape_.size() == strides_.size());
    (void)ArrayMultiply(size_, sizeof(T));
    (void)ArrayMultiply(storage.size(), sizeof(T));
    ArrayRequire(origin <= storage.size(), ArrayErrorCode::kBounds);
    if (size_) {
      for (std::size_t axis = 0; axis < Rank(); ++axis) {
        const auto delta = ArrayStrideProduct(
            strides_[axis], static_cast<std::ptrdiff_t>(shape_[axis] - 1));
        min_ = ArrayAdd(min_, std::min<std::ptrdiff_t>(0, delta));
        max_ = ArrayAdd(max_, std::max<std::ptrdiff_t>(0, delta));
      }
      ArrayRequire(min_ >= -static_cast<std::ptrdiff_t>(origin) &&
                       static_cast<std::size_t>(max_) < storage.size() - origin,
                   ArrayErrorCode::kBounds);
    }
  }
  constexpr NDArray(std::span<T> storage, Shape shape,
                    ArrayOrder order = ArrayOrder::kRowMajor)
    requires(r != std::dynamic_extent)
      : NDArray(storage, shape, DenseStrides(shape, order)) {}
  template <class U>
    requires std::is_convertible_v<U*, T*>
  constexpr explicit NDArray(const NDArray<U, r>& other)
      : storage_(other.storage_),
        shape_(other.shape_),
        strides_(other.strides_),
        origin_(other.origin_),
        size_(other.size_),
        min_(other.min_),
        max_(other.max_),
        conjugated_(other.conjugated_),
        distributed_(other.distributed_) {}
  constexpr bool IsDistributed() const noexcept {
    return distributed_ != nullptr;
  }
  const NDArrayStorage<ValueType, r>& Descriptor() const;
  TileLease<T, r> LocalTile(std::size_t tile) const;
  constexpr std::size_t Rank() const {
    return shape_.size();
  }
  constexpr std::size_t Size() const {
    return size_;
  }
  constexpr std::size_t Bytes() const {
    return size_ * sizeof(T);
  }
  constexpr std::span<const std::size_t> shape() const {
    return shape_;
  }
  constexpr std::span<const std::ptrdiff_t> strides() const {
    RequireLocal();
    return strides_;
  }
  constexpr std::span<T> Storage() const {
    RequireLocal();
    return storage_;
  }
  constexpr std::size_t Origin() const {
    RequireLocal();
    return origin_;
  }
  constexpr T* data() const {
    RequireLocal();
    return origin_ ? storage_.data() + origin_ : storage_.data();
  }
  constexpr std::size_t MaxStorageSpan() const {
    RequireLocal();
    return size_ ? static_cast<std::size_t>(max_ - min_) + 1 : 0;
  }
  constexpr T* StorageBegin() const {
    return size_ ? data() + min_ : data();
  }
  constexpr ValueType Read(std::ptrdiff_t offset) const {
    return conjugated_ ? ArrayConjugate(data()[offset]) : data()[offset];
  }
  constexpr bool IsConjugated() const {
    return conjugated_;
  }
  constexpr NDArray<const ValueType, r> AsConst() const {
    return NDArray<const ValueType, r>(*this);
  }
  constexpr NDArray<T> AsDynamic() const& {
    RequireLocal();
    return {storage_, shape(), strides(), origin_, conjugated_};
  }
  NDArray<T> AsDynamic() const&& = delete;
  constexpr std::ptrdiff_t LinearOffset(std::size_t linear) const {
    RequireLocal();
    ArrayRequire(linear < Size(), ArrayErrorCode::kBounds);
    std::ptrdiff_t offset = 0;
    for (auto axis = Rank(); axis-- > 0;) {
      offset +=
          strides_[axis] * static_cast<std::ptrdiff_t>(linear % shape_[axis]);
      linear /= shape_[axis];
    }
    return offset;
  }
  constexpr std::ptrdiff_t Offset(std::span<const std::size_t> indices) const {
    RequireLocal();
    ArrayRequire(indices.size() == Rank());
    std::ptrdiff_t offset = 0;
    for (std::size_t axis = 0; axis < Rank(); ++axis) {
      ArrayRequire(indices[axis] < shape_[axis], ArrayErrorCode::kBounds);
      offset += strides_[axis] * static_cast<std::ptrdiff_t>(indices[axis]);
    }
    return offset;
  }
  constexpr decltype(auto) At(
      std::initializer_list<std::size_t> indices) const {
    const auto offset = Offset({indices.begin(), indices.size()});
    if constexpr (std::is_const_v<T>) {
      return Read(offset);
    } else {
      return (data()[offset]);
    }
  }
  constexpr bool IsContiguous(ArrayOrder order = ArrayOrder::kRowMajor) const {
    if (IsDistributed()) {
      return false;
    }
    if (Size() == 0) {
      return true;
    }
    std::size_t expected = 1;
    for (std::size_t i = 0; i < Rank(); ++i) {
      const auto axis = order == ArrayOrder::kRowMajor ? Rank() - 1 - i : i;
      if (shape_[axis] > 1 &&
          strides_[axis] != static_cast<std::ptrdiff_t>(expected)) {
        return false;
      }
      expected *= shape_[axis];
    }
    return true;
  }
  constexpr bool IsNonOverlapping() const {
    return ArrayIsNonOverlapping(shape(), strides(), Size());
  }
  template <class Other>
  bool Overlaps(const Other& other) const {
    return ArrayRangesOverlap(
        StorageBegin(), MaxStorageSpan() * sizeof(T), other.StorageBegin(),
        other.MaxStorageSpan() * sizeof(typename Other::ValueType));
  }
  NDArray<T> TransposeView(std::span<const int> permutation,
                           std::span<std::size_t> shape_out,
                           std::span<std::ptrdiff_t> strides_out) const {
    MetadataOutput(shape_out, strides_out, Rank());
    ArrayRequire(permutation.size() == Rank());
    for (std::size_t i = 0; i < Rank(); ++i) {
      ArrayRequire(permutation[i] >= 0 &&
                       static_cast<std::size_t>(permutation[i]) < Rank(),
                   ArrayErrorCode::kBounds);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(permutation[i] != permutation[j]);
      }
    }
    for (std::size_t i = 0; i < Rank(); ++i) {
      shape_out[i] = shape_[permutation[i]];
      strides_out[i] = strides_[permutation[i]];
    }
    return {storage_, shape_out.first(Rank()), strides_out.first(Rank()),
            origin_, conjugated_};
  }
  NDArray TransposeView(std::array<int, r> permutation) const
    requires(r != std::dynamic_extent)
  {
    Shape shape{};
    Strides strides{};
    const auto view = TransposeView(permutation, shape, strides);
    return {storage_, shape, strides, view.Origin(), conjugated_};
  }
  NDArray<T> Slice(std::span<const NDArraySlice> slices,
                   std::span<std::size_t> shape_out,
                   std::span<std::ptrdiff_t> strides_out) const {
    std::size_t consumed = 0, rank = Rank();
    for (const auto& slice : slices) {
      if (slice.kind == NDArraySlice::Kind::kNewAxis) {
        ++rank;
      } else {
        ++consumed;
        if (slice.kind == NDArraySlice::Kind::kIndex) {
          --rank;
        }
      }
    }
    ArrayRequire(consumed <= Rank());
    MetadataOutput(shape_out, strides_out, rank);
    std::size_t source = 0, output = 0;
    std::ptrdiff_t offset = 0;
    for (std::size_t i = 0; i < slices.size() + Rank() - consumed; ++i) {
      const auto slice = i < slices.size() ? slices[i] : NDArraySlice::All();
      if (slice.kind == NDArraySlice::Kind::kNewAxis) {
        shape_out[output] = 1;
        strides_out[output++] = 0;
        continue;
      }
      const auto extent = static_cast<std::ptrdiff_t>(shape_[source]);
      if (slice.kind == NDArraySlice::Kind::kIndex) {
        ArrayRequire(slice.start.has_value(), ArrayErrorCode::kBounds);
        auto index = *slice.start;
        if (index < 0) {
          index += extent;
        }
        ArrayRequire(index >= 0 && index < extent, ArrayErrorCode::kBounds);
        offset = ArrayAdd(offset, ArrayStrideProduct(index, strides_[source]));
      } else {
        const auto normalized = slice.Normalize(extent);
        if (normalized.length) {
          offset = ArrayAdd(
              offset, ArrayStrideProduct(normalized.start, strides_[source]));
        }
        shape_out[output] = normalized.length;
        // An empty/singleton axis never advances, even for extreme strides.
        strides_out[output++] =
            normalized.length <= 1
                ? 0
                : ArrayStrideProduct(strides_[source], normalized.step);
      }
      ++source;
    }
    // Empty views keep the original valid origin (even for empty/reversed
    // axes).
    const auto origin =
        ArrayProduct(shape_out.first(rank))
            ? ArrayAdd(static_cast<std::ptrdiff_t>(origin_), offset)
            : static_cast<std::ptrdiff_t>(origin_);
    return {storage_, shape_out.first(rank), strides_out.first(rank),
            static_cast<std::size_t>(origin), conjugated_};
  }
  NDArray SliceAxis(std::size_t axis, NDArraySlice slice) const
    requires(r != std::dynamic_extent)
  {
    ArrayRequire(axis < Rank() && (slice.kind == NDArraySlice::Kind::kAll ||
                                   slice.kind == NDArraySlice::Kind::kRange),
                 ArrayErrorCode::kBounds);
    std::array<NDArraySlice, r> slices{};
    slices[axis] = slice;
    Shape shape{};
    Strides strides{};
    const auto view = Slice(slices, shape, strides);
    return {storage_, shape, strides, view.Origin(), conjugated_};
  }
  NDArray<T> DiagView(std::span<const int> groups,
                      std::span<std::size_t> shape_out,
                      std::span<std::ptrdiff_t> strides_out) const {
    ArrayRequire(groups.size() == Rank());
    MetadataOutput(shape_out, strides_out, Rank());
    std::size_t rank = 0;
    for (std::size_t axis = 0; axis < Rank(); ++axis) {
      std::size_t match = axis, target = 0;
      for (std::size_t j = 0; j < axis; ++j) {
        if (groups[j] == groups[axis]) {
          match = j;
          break;
        }
      }
      for (std::size_t j = 0; j < match; ++j) {
        target += std::find(groups.begin(),
                            groups.begin() + static_cast<std::ptrdiff_t>(j),
                            groups[j]) ==
                  groups.begin() + static_cast<std::ptrdiff_t>(j);
      }
      if (match == axis) {
        shape_out[rank] = shape_[axis];
        strides_out[rank++] = strides_[axis];
      } else {
        ArrayRequire(shape_out[target] == shape_[axis]);
        strides_out[target] = ArrayAdd(strides_out[target], strides_[axis]);
      }
    }
    return {storage_, shape_out.first(rank), strides_out.first(rank), origin_,
            conjugated_};
  }
  NDArray<const ValueType> BroadcastTo(
      std::span<const std::size_t> shape,
      std::span<std::ptrdiff_t> strides) const {
    ArrayRequire(shape.size() >= Rank() && strides.size() >= shape.size());
    MetadataOutput({}, strides, 0);
    ArrayRequire(!ArrayRangesOverlap(shape.data(), shape.size_bytes(),
                                     strides.data(), strides.size_bytes()),
                 ArrayErrorCode::kAliasing);
    const auto leading = shape.size() - Rank();
    for (std::size_t i = 0; i < shape.size(); ++i) {
      ArrayRequire(i < leading || shape_[i - leading] == shape[i] ||
                   shape_[i - leading] == 1);
      strides[i] =
          i < leading || shape_[i - leading] == 1 ? 0 : strides_[i - leading];
    }
    return {storage_, shape, strides.first(shape.size()), origin_, conjugated_};
  }
  template <std::size_t new_rank>
  NDArray<T, new_rank> Reshape(std::array<std::size_t, new_rank> shape,
                               ArrayOrder order = ArrayOrder::kRowMajor) const {
    ArrayRequire(IsContiguous(order), ArrayErrorCode::kLayout);
    ArrayRequire(ArrayProduct(shape) == Size());
    NDArray<T, new_rank> result{storage_.subspan(origin_, Size()), shape,
                                order};
    result.conjugated_ = conjugated_;
    return result;
  }
  auto Conjugate() const {
    auto result = AsConst();
    result.conjugated_ = !conjugated_;
    return result;
  }
  auto Adjoint() const
    requires(r == 2)
  {
    return TransposeView({1, 0}).Conjugate();
  }

  // Window setup/teardown and Sync are explicit collective phase boundaries.
  // Transfers are synchronous, one-sided, and require only the calling rank.
  void OpenRemoteAccess() const;
  void CloseRemoteAccess() const;
  void Sync() const;
  template <std::size_t output_rank>
  void GetInto(std::span<const std::size_t> origin,
               NDArray<ValueType, output_rank> output,
               std::span<ValueType> workspace) const;
  template <class U, std::size_t input_rank>
  void PutFrom(std::span<const std::size_t> origin,
               NDArray<U, input_rank> input,
               std::span<ValueType> workspace) const
    requires(!std::is_const_v<T>);

 private:
  using StoragePointer = std::conditional_t<std::is_const_v<T>,
                                            const NDArrayStorage<ValueType, r>*,
                                            NDArrayStorage<ValueType, r>*>;
  explicit NDArray(StoragePointer storage);
  constexpr void RequireLocal() const {
    ArrayRequire(!IsDistributed(), ArrayErrorCode::kLayout);
  }
  static constexpr Strides DenseStrides(const Shape& shape, ArrayOrder order)
    requires(r != std::dynamic_extent)
  {
    Strides strides{};
    ContiguousStrides(shape, strides, order);
    return strides;
  }
  void MetadataOutput(std::span<std::size_t> shape,
                      std::span<std::ptrdiff_t> strides,
                      std::size_t rank) const {
    RequireLocal();
    ArrayRequire(shape.size() >= rank && strides.size() >= rank,
                 ArrayErrorCode::kWorkspace);
    const std::array regions{std::as_bytes(this->shape()),
                             std::as_bytes(this->strides()),
                             std::as_bytes(storage_)};
    for (auto region : regions) {
      ArrayRequire(!ArrayRangesOverlap(shape.data(), shape.size_bytes(),
                                       region.data(), region.size()) &&
                       !ArrayRangesOverlap(strides.data(), strides.size_bytes(),
                                           region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
    ArrayRequire(!ArrayRangesOverlap(shape.data(), shape.size_bytes(),
                                     strides.data(), strides.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  template <class, std::size_t>
  friend class NDArray;
  template <class, std::size_t>
  friend class NDArrayStorage;
  template <class, std::size_t>
  friend class TileLease;
  std::span<T> storage_;
  Shape shape_{};
  Strides strides_{};
  std::size_t origin_ = 0, size_ = 0;
  std::ptrdiff_t min_ = 0, max_ = 0;
  bool conjugated_ = false;
  StoragePointer distributed_ = nullptr;
};

// A single aliasing contract for caller-owned outputs and scratch spans.
template <class View, class... Inputs>
void ArrayCheckOutput(const View& output, const Inputs&... inputs) {
  ArrayRequire(output.IsNonOverlapping() && (!output.Overlaps(inputs) && ...),
               ArrayErrorCode::kAliasing);
}
template <class T, class... Views>
void ArrayCheckScratch(std::span<T> scratch, const Views&... views) {
  const auto overlaps = [&](const auto& view) {
    return ArrayRangesOverlap(
        scratch.data(), scratch.size_bytes(), view.StorageBegin(),
        view.MaxStorageSpan() *
            sizeof(typename std::remove_cvref_t<decltype(view)>::ValueType));
  };
  ArrayRequire((!overlaps(views) && ...), ArrayErrorCode::kAliasing);
}

template <class T, std::size_t r>
void FillInto(NDArray<T, r> output, T value)
  requires(!std::is_const_v<T>)
{
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  if (output.IsContiguous()) {
    std::fill_n(output.data(), output.Size(), value);
    return;
  }
  for (std::size_t i = 0; i < output.Size(); ++i) {
    output.data()[output.LinearOffset(i)] = value;
  }
}

template <class T>
static std::size_t ArraySimdUnitCopy([[maybe_unused]] const T* source,
                                     [[maybe_unused]] T* output,
                                     [[maybe_unused]] std::size_t count,
                                     [[maybe_unused]] bool conjugated) {
  std::size_t j = 0;
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
  if constexpr (std::is_same_v<T, std::complex<float>> ||
                std::is_same_v<T, std::complex<double>>) {
    using Real = ArrayReal<T>;
    using Vector = SimdBatch<Real>;
    constexpr auto kCount = Vector::size / 2;
    const auto sign = SimdGenerate<Vector>(
        [](auto lane) { return lane % 2 ? Real(-1) : Real(1); });
    const auto* input = reinterpret_cast<const Real*>(source);
    auto* dest = reinterpret_cast<Real*>(output);
    const auto copy = [&]<std::size_t unroll>() {
      std::array<Vector, unroll> values;
      bool normal = true;
      for (std::size_t i = 0; i < unroll; ++i) {
        values[i] = Vector::load_unaligned(input + 2 * j + i * Vector::size);
        const auto magnitude = xsimd::abs(values[i]);
        normal &=
            xsimd::all((magnitude >= Vector(std::numeric_limits<Real>::min())) &
                       (magnitude <= Vector(std::numeric_limits<Real>::max())));
      }
      // For normal nonzero components, complex multiplication by one is exact.
      // Zeros/subnormals/Inf/NaN retain scalar complex arithmetic semantics.
      if (!normal) {
        return false;
      }
      for (std::size_t i = 0; i < unroll; ++i) {
        if (conjugated) {
          values[i] *= sign;
        }
        values[i].store_unaligned(dest + 2 * j + i * Vector::size);
      }
      return true;
    };
    for (; 4 * kCount <= count - j; j += 4 * kCount) {
      if (!copy.template operator()<4>()) {
        break;
      }
    }
    for (; kCount <= count - j; j += kCount) {
      if (!copy.template operator()<1>()) {
        for (std::size_t lane = 0; lane < kCount; ++lane) {
          const T value = source[j + lane];
          output[j + lane] =
              T{1} * (conjugated ? ArrayConjugate(value) : value);
        }
      }
    }
  }
#endif
  return j;
}

template <class Source, class T, std::size_t r>
static void ArrayCopyRange(const Source& source, NDArray<T, r> output, T alpha,
                           T beta, std::size_t first, std::size_t last) {
  if (first == last) {
    return;
  }
  const bool dense = source.IsContiguous() && output.IsContiguous();
  auto run =
      dense ? last - first
            : (output.shape().empty() ? std::size_t{1} : output.shape().back());
  const auto in_step =
      dense || source.shape().empty() ? 1 : source.strides().back();
  const auto out_step =
      dense || output.shape().empty() ? 1 : output.strides().back();
  if (!dense) {
    const auto inner = run;
    const auto folds = [&](std::ptrdiff_t outer, std::ptrdiff_t step) {
      const auto width = std::ptrdiff_t(run);
      return outer % width == 0 && outer / width == step;
    };
    for (auto axis = output.shape().size(); axis > 1; --axis) {
      if (output.shape()[axis - 2] == 1) {
        continue;
      }
      if (!folds(source.strides()[axis - 2], in_step) ||
          !folds(output.strides()[axis - 2], out_step)) {
        break;
      }
      run *= output.shape()[axis - 2];
    }
    // Parallel ranges may split a larger contiguous suffix.
    if (first % run || last % run) {
      run = inner;
    }
  }
  // Decode only the outer coordinates; the inner affine loop can vectorize.
  for (std::size_t base = first; base < last; base += run) {
    const std::ptrdiff_t in = alpha == T{}
                                  ? 0
                                  : (dense ? static_cast<std::ptrdiff_t>(base)
                                           : source.LinearOffset(base));
    const std::ptrdiff_t out =
        dense ? static_cast<std::ptrdiff_t>(base) : output.LinearOffset(base);
    std::size_t j = 0;
    if constexpr (requires {
                    source.IsConjugated();
                    static_cast<const T*>(source.data());
                  }) {
      if (alpha == T{1} && beta == T{} && in_step == 1 && out_step == 1) {
        j = ArraySimdUnitCopy(source.data() + in, output.data() + out, run,
                              source.IsConjugated());
      }
    }
    for (; j < run; ++j) {
      auto& y = output.data()[out + static_cast<std::ptrdiff_t>(j) * out_step];
      const T value =
          alpha == T{}
              ? T{}
              : alpha *
                    source.Read(in + static_cast<std::ptrdiff_t>(j) * in_step);
      y = beta == T{} ? value : (alpha == T{} ? beta * y : value + beta * y);
    }
  }
}

template <class Source, class T, std::size_t r>
void CopyInto(const Source& source, NDArray<T, r> output, T alpha = T{1},
              T beta = T{})
  requires(!std::is_const_v<T>)
{
  ArrayRequire(std::equal(source.shape().begin(), source.shape().end(),
                          output.shape().begin(), output.shape().end()));
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  const bool same =
      source.data() == output.data() &&
      std::equal(source.strides().begin(), source.strides().end(),
                 output.strides().begin(), output.strides().end());
  ArrayRequire(same || !output.Overlaps(source), ArrayErrorCode::kAliasing);
  if (output.Size() == 0) {
    return;
  }
  ArrayCopyRange(source, output, alpha, beta, 0, output.Size());
}

template <bool unpack, class View, class T>
static void ArrayTransferRange(const View& view, std::size_t first,
                               std::span<T> packed) {
  if (packed.empty()) {
    return;
  }
  const bool dense = view.IsContiguous();
  if constexpr (unpack) {
    if (dense) {
      std::copy_n(packed.data(), packed.size(), view.data() + first);
      return;
    }
  }
  auto run = dense || view.Rank() == 0 ? packed.size() : view.shape().back();
  const auto step = dense || view.Rank() == 0 ? 1 : view.strides().back();
  if (!dense) {
    for (auto axis = view.Rank(); axis > 1; --axis) {
      if (view.shape()[axis - 2] == 1) {
        continue;
      }
      const auto width = static_cast<std::ptrdiff_t>(run);
      const auto outer = view.strides()[axis - 2];
      if (outer % width || outer / width != step) {
        break;
      }
      run *= view.shape()[axis - 2];
    }
  }
  // Decode each affine suffix once, including partial bounded-buffer windows.
  auto count =
      std::min(dense ? packed.size() : run - first % run, packed.size());
  for (std::size_t base = 0; base < packed.size();) {
    const auto logical = first + base;
    const auto offset = dense ? static_cast<std::ptrdiff_t>(logical)
                              : view.LinearOffset(logical);
    for (std::size_t j = 0; j < count; ++j) {
      const auto position = offset + static_cast<std::ptrdiff_t>(j) * step;
      if constexpr (unpack) {
        view.data()[position] = packed[base + j];
      } else {
        packed[base + j] = view.Read(position);
      }
    }
    base += count;
    count = std::min(run, packed.size() - base);
  }
}

// Logical row-major ranges, independent of physical layout. Pure value copies;
// buffer/view overlap is rejected. Every range/layout check precedes writes.
template <class Source>
void PackRangeInto(const Source& source, std::size_t first,
                   std::span<typename Source::ValueType> packed) {
  ArrayRequire(first <= source.Size() && packed.size() <= source.Size() - first,
               ArrayErrorCode::kBounds);
  ArrayCheckScratch(packed, source);
  ArrayTransferRange<false>(source, first, packed);
}
template <class T, std::size_t r>
void UnpackRangeInto(std::span<const std::type_identity_t<T>> packed,
                     std::size_t first, NDArray<T, r> output)
  requires(!std::is_const_v<T>)
{
  ArrayRequire(first <= output.Size() && packed.size() <= output.Size() - first,
               ArrayErrorCode::kBounds);
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  ArrayCheckScratch(packed, output);
  ArrayTransferRange<true>(output, first, packed);
}

// Two passes keep scaling safe without lane-wise rescaling in the sum.
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
template <class Real>
static Real ArrayContiguousNorm(const Real* data, std::size_t count) {
  using Batch = autoqc::SimdBatch<Real>;
  Batch maximum(0);
  std::size_t i = 0;
  for (; i + Batch::size <= count; i += Batch::size) {
    const auto value = xsimd::abs(Batch::load_unaligned(data + i));
    if (xsimd::any(xsimd::isnan(value))) {
      return std::numeric_limits<Real>::quiet_NaN();
    }
    maximum = xsimd::max(maximum, value);
  }
  Real scale = xsimd::reduce_max(maximum);
  for (; i < count; ++i) {
    if (std::isnan(data[i])) {
      return std::numeric_limits<Real>::quiet_NaN();
    }
    scale = std::max(scale, std::abs(data[i]));
  }
  if (scale == 0 || std::isinf(scale)) {
    return scale;
  }
  Batch sum0(0), sum1(0), sum2(0), sum3(0);
  i = 0;
  for (; i + 4 * Batch::size <= count; i += 4 * Batch::size) {
    const auto x0 = Batch::load_unaligned(data + i) / Batch(scale);
    const auto x1 =
        Batch::load_unaligned(data + i + Batch::size) / Batch(scale);
    const auto x2 =
        Batch::load_unaligned(data + i + 2 * Batch::size) / Batch(scale);
    const auto x3 =
        Batch::load_unaligned(data + i + 3 * Batch::size) / Batch(scale);
    sum0 += x0 * x0;
    sum1 += x1 * x1;
    sum2 += x2 * x2;
    sum3 += x3 * x3;
  }
  for (; i + Batch::size <= count; i += Batch::size) {
    const auto value = Batch::load_unaligned(data + i) / Batch(scale);
    sum0 += value * value;
  }
  Real sum = xsimd::reduce_add((sum0 + sum1) + (sum2 + sum3));
  for (; i < count; ++i) {
    const Real value = data[i] / scale;
    sum += value * value;
  }
  return scale * std::sqrt(sum);
}
#endif

template <class Source>
auto Norm(const Source& source) {
  using T = typename Source::ValueType;
  using Real = ArrayReal<T>;
  if (source.Size() == 1) {
    return std::abs(source.Read(source.LinearOffset(0)));
  }
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    if constexpr (requires {
                    source.IsContiguous();
                    static_cast<const T*>(source.data());
                  }) {
      if (source.Size() >= 2 * SimdBatch<T>::size && source.IsContiguous()) {
        return ArrayContiguousNorm(source.data(), source.Size());
      }
    }
  }
#endif
  Real scale = 0, sum = 1;
  bool infinite = false;
  for (std::size_t i = 0; i < source.Size(); ++i) {
    const Real x = std::abs(source.Read(source.LinearOffset(i)));
    if (std::isnan(x)) {
      return x;
    }
    if (std::isinf(x)) {
      infinite = true;
      continue;
    }
    if (x != 0) {
      if (scale < x) {
        const Real ratio = scale / x;
        sum = 1 + sum * ratio * ratio;
        scale = x;
      } else {
        const Real ratio = x / scale;
        sum += ratio * ratio;
      }
    }
  }
  return infinite ? std::numeric_limits<Real>::infinity()
                  : scale * std::sqrt(sum);
}

struct MatrixLayout {
  BlasOperation operation = BlasOperation::kNone;
  std::size_t leading = 0;  // Zero requests explicit packing.
};
template <class View>
MatrixLayout DescribeMatrix(const View& view) {
  ArrayRequire(view.Rank() == 2);
  const auto m = view.shape()[0], n = view.shape()[1];
  const bool conjugated =
      view.IsConjugated() && !std::is_arithmetic_v<typename View::ValueType>;
  if (!conjugated && (n <= 1 || view.strides()[1] == 1) &&
      (m <= 1 || view.strides()[0] >= static_cast<std::ptrdiff_t>(n))) {
    return {BlasOperation::kNone,
            m <= 1 ? std::max(n, std::size_t{1})
                   : static_cast<std::size_t>(view.strides()[0])};
  }
  if ((m <= 1 || view.strides()[0] == 1) &&
      (n <= 1 || view.strides()[1] >= static_cast<std::ptrdiff_t>(m))) {
    return {conjugated ? BlasOperation::kAdjoint : BlasOperation::kTranspose,
            n <= 1 ? std::max(m, std::size_t{1})
                   : static_cast<std::size_t>(view.strides()[1])};
  }
  return {};
}
template <class A, class B, class T, std::size_t r>
std::size_t MatmulWorkspace(const A& a, const B& b, const NDArray<T, r>& c) {
  ArrayRequire(a.Rank() == 2 && b.Rank() == 2 && c.Rank() == 2);
  ArrayRequire(a.shape()[1] == b.shape()[0] && c.shape()[0] == a.shape()[0] &&
               c.shape()[1] == b.shape()[1]);
  for (auto extent : {a.shape()[0], a.shape()[1], b.shape()[1]}) {
    ArrayRequire(
        extent <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        ArrayErrorCode::kOverflow);
  }
  ArrayCheckOutput(c, a, b);
  const auto la = DescribeMatrix(a), lb = DescribeMatrix(b),
             lc = DescribeMatrix(c);
  constexpr auto limit =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  ArrayRequire(
      la.leading <= limit && lb.leading <= limit &&
          (lc.operation != BlasOperation::kNone || lc.leading <= limit),
      ArrayErrorCode::kOverflow);
  std::size_t count = la.leading ? 0 : a.Size();
  count = ArraySizeAdd(count, lb.leading ? 0 : b.Size());
  count = ArraySizeAdd(
      count, lc.leading && lc.operation == BlasOperation::kNone ? 0 : c.Size());
  (void)ArrayMultiply(count, sizeof(T));
  return count;  // Elements of T; all packing and output conversion included.
}
template <class A, class B, class T, std::size_t r>
void MatmulInto(const A& a, const B& b, NDArray<T, r> c,
                std::span<T> workspace = {}, T alpha = T{1}, T beta = T{})
  requires(!std::is_const_v<T>)
{
  const auto required = MatmulWorkspace(a, b, c);
  if (c.Size() == 0) {
    return;
  }
  if (alpha == T{} || a.shape()[1] == 0) {
    CopyInto(c, c, T{}, beta);
    return;
  }
  ArrayRequire(workspace.size() >= required, ArrayErrorCode::kWorkspace);
  const auto scratch = workspace.first(required);
  ArrayCheckScratch(scratch, a, b, c);
  auto la = DescribeMatrix(a), lb = DescribeMatrix(b), lc = DescribeMatrix(c);
  const auto m = c.shape()[0], n = c.shape()[1], k = a.shape()[1];
  const T* pa = a.data();
  const T* pb = b.data();
  T* pc = c.data();
  auto remaining = scratch;
  const auto pack = [&](const auto& source, MatrixLayout& layout) -> const T* {
    if (layout.leading) {
      return source.data();
    }
    auto buffer = remaining.first(source.Size());
    remaining = remaining.subspan(source.Size());
    PackRangeInto(source, 0, buffer);
    layout = {BlasOperation::kNone,
              std::max(source.shape()[1], std::size_t{1})};
    return buffer.data();
  };
  pa = pack(a, la);
  pb = pack(b, lb);
  const bool pack_output =
      lc.leading == 0 || lc.operation != BlasOperation::kNone;
  if (pack_output) {
    pc = remaining.data();
    lc = {BlasOperation::kNone, n};
    if (beta != T{}) {
      PackRangeInto(c, 0, remaining.first(c.Size()));
    }
  }
  ArrayRequire(BlasGemm(la.operation, lb.operation, m, n, k, alpha, pa,
                        la.leading, pb, lb.leading, beta, pc, lc.leading),
               ArrayErrorCode::kOverflow);
  if (pack_output) {
    UnpackRangeInto(remaining.first(c.Size()), 0, c);
  }
}

// capacity and offsets are constexpr when dimensions are known; the same plan
// accepts runtime basis dimensions. Payload allocation stays explicit/runtime.
template <AllocatorElement T, std::size_t slots>
struct TensorMemoryPlan {
  std::array<std::size_t, slots> offsets{}, counts{}, alignments{};
  std::size_t used = 0, elements = 0;
  constexpr std::size_t Add(std::span<const std::size_t> shape,
                            std::size_t alignment = kDefaultAlignment) {
    ArrayRequire(used < slots, ArrayErrorCode::kWorkspace);
    ArrayRequire(ValidAlignment(alignment), ArrayErrorCode::kLayout);
    alignment = std::max(alignment, alignof(T));
    const auto count = ArrayProduct(shape);
    const auto bytes = ArrayMultiply(elements, sizeof(T));
    const auto padding = (alignment - bytes % alignment) % alignment;
    ArrayRequire(padding % sizeof(T) == 0, ArrayErrorCode::kLayout);
    const auto offset = ArraySizeAdd(bytes, padding) / sizeof(T);
    const auto end = ArraySizeAdd(offset, count);
    (void)ArrayMultiply(end, sizeof(T));
    offsets[used] = offset;
    counts[used] = count;
    alignments[used] = alignment;
    elements = end;
    return used++;
  }
  constexpr std::size_t Bytes() const {
    return elements * sizeof(T);
  }
  MemoryResult<Buffer<T>> Allocate(Allocator allocator) const {
    std::size_t alignment = alignof(T);
    for (std::size_t slot = 0; slot < used; ++slot) {
      alignment = std::max(alignment, alignments[slot]);
    }
    return Buffer<T>::Create(allocator, elements, alignment);
  }
  std::span<T> Bind(std::span<T> storage, std::size_t slot) const {
    ArrayRequire(used <= slots && slot < used && storage.size() >= elements &&
                     offsets[slot] <= elements &&
                     counts[slot] <= elements - offsets[slot],
                 ArrayErrorCode::kBounds);
    const auto alignment = alignments[slot];
    ArrayRequire(ValidAlignment(alignment) && alignment >= alignof(T),
                 ArrayErrorCode::kLayout);
    ArrayRequire(counts[slot] == 0 || reinterpret_cast<std::uintptr_t>(
                                          storage.data() + offsets[slot]) %
                                              alignment ==
                                          0,
                 ArrayErrorCode::kWorkspace);
    return storage.subspan(offsets[slot], counts[slot]);
  }
};

// Counts include explicit column-major packing. Queries may call the backend;
// execution uses documented minimum workspace bounds and never
// queries/allocates.
template <LapackScalar T>
LapackWorkspaceSize ArrayLapackSize(LapackWorkspaceSize size,
                                    std::size_t packing,
                                    std::size_t values = 0) {
  ArrayRequire(size.info != kLapackInvalidWorkspace, ArrayErrorCode::kOverflow);
  ArrayRequire(size.info == 0, ArrayErrorCode::kBackend);
  size.scalar = ArraySizeAdd(size.scalar, packing);
  size.real = ArraySizeAdd(size.real, values);
  (void)ArrayMultiply(size.scalar, sizeof(T));
  (void)ArrayMultiply(size.real, sizeof(double));
  (void)ArrayMultiply(size.integer, sizeof(int));
  return size;
}
template <LapackScalar T = double>
LapackWorkspaceSize EighWorkspace(std::size_t n, bool optimal = true) {
  return ArrayLapackSize<T>(LapackEighWorkspace<T>(n, optimal),
                            ArrayMultiply(n, n), n);
}
template <LapackScalar T = double>
LapackWorkspaceSize SvdWorkspace(std::size_t m, std::size_t n,
                                 bool optimal = true) {
  const auto r = std::min(m, n);
  const auto packed =
      ArraySizeAdd(ArrayMultiply(m, n),
                   ArraySizeAdd(ArrayMultiply(m, r), ArrayMultiply(r, n)));
  return ArrayLapackSize<T>(LapackSvdWorkspace<T>(m, n, optimal), packed, r);
}
template <LapackScalar T = double>
LapackWorkspaceSize SolveWorkspace(std::size_t n, std::size_t nrhs) {
  ArrayRequire(
      n <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
          nrhs <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
      ArrayErrorCode::kOverflow);
  return ArrayLapackSize<T>(
      {0, 0, n}, ArraySizeAdd(ArrayMultiply(n, n), ArrayMultiply(n, nrhs)));
}
template <LapackScalar T = double>
LapackWorkspaceSize LeastSquaresWorkspace(std::size_t m, std::size_t n,
                                          std::size_t nrhs,
                                          bool optimal = true) {
  ArrayRequire(
      nrhs <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
      ArrayErrorCode::kOverflow);
  return ArrayLapackSize<T>(
      SvdWorkspace<T>(m, n, optimal),
      ArrayMultiply(ArraySizeAdd(ArraySizeAdd(m, n), std::min(m, n)), nrhs));
}
template <LapackScalar T, class... Views>
void ArrayLapackSpace(LapackWorkspace<T> space, LapackWorkspaceSize needed,
                      const Views&... views) {
  ArrayRequire(space.scalar.size() >= needed.scalar &&
                   space.real.size() >= needed.real &&
                   space.integer.size() >= needed.integer,
               ArrayErrorCode::kWorkspace);
  const std::array<const void*, 3> pointers{
      space.scalar.data(), space.real.data(), space.integer.data()};
  const std::array sizes{ArrayMultiply(space.scalar.size(), sizeof(T)),
                         ArrayMultiply(space.real.size(), sizeof(double)),
                         ArrayMultiply(space.integer.size(), sizeof(int))};
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(
          !ArrayRangesOverlap(pointers[i], sizes[i], pointers[j], sizes[j]),
          ArrayErrorCode::kAliasing);
    }
    ArrayCheckScratch(
        std::span(static_cast<const std::byte*>(pointers[i]), sizes[i]),
        views...);
  }
}
template <class T>
NDArray<T, 2> ArrayColumnMatrix(std::span<T> memory, std::size_t m,
                                std::size_t n) {
  return {memory.first(ArrayMultiply(m, n)),
          {m, n},
          {1, static_cast<std::ptrdiff_t>(m)}};
}
template <class Source, class T>
void ArrayPackFinite(const Source& source, NDArray<T, 2> output,
                     bool lower = false) {
  ArrayRequire(source.Rank() == 2);
  for (std::size_t j = 0; j < source.shape()[1]; ++j) {
    for (std::size_t i = lower ? j : 0; i < source.shape()[0]; ++i) {
      T value =
          source.Read(static_cast<std::ptrdiff_t>(i) * source.strides()[0] +
                      static_cast<std::ptrdiff_t>(j) * source.strides()[1]);
      if (lower && i == j) {
        value = T(std::real(value));
      }
      ArrayRequire(
          std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
          ArrayErrorCode::kNumeric);
      output.data()[i + j * source.shape()[0]] = value;
    }
  }
}

// Lower triangle defines the Hermitian matrix (imaginary diagonal is ignored).
// Eigenvalues ascend; columns of vectors are eigenvectors. Inputs are
// preserved. Zero means success; a nonzero LAPACK info preserves all caller
// outputs.
template <class A, std::size_t rv, LapackScalar T, std::size_t rq>
int EighInto(const A& a, NDArray<double, rv> values, NDArray<T, rq> vectors,
             LapackWorkspace<T> workspace) {
  ArrayRequire(a.Rank() == 2 && values.Rank() == 1 && vectors.Rank() == 2);
  const auto n = a.shape()[0];
  ArrayRequire(a.shape()[1] == n && values.Size() == n &&
               vectors.shape()[0] == n && vectors.shape()[1] == n);
  ArrayCheckOutput(values, a, vectors);
  ArrayCheckOutput(vectors, a);
  ArrayLapackSpace(workspace, EighWorkspace<T>(n, false), a, values, vectors);
  if (!n) {
    return 0;
  }
  auto matrix = ArrayColumnMatrix(workspace.scalar, n, n);
  ArrayPackFinite(a, matrix, true);
  auto work = workspace.scalar.subspan(n * n);
  const int info = LapackEigh(
      int(n), matrix.data(), workspace.real.data(), work.data(),
      int(std::min(work.size(),
                   static_cast<std::size_t>(std::numeric_limits<int>::max()))),
      workspace.real.data() + n);
  if (!info) {
    CopyInto(matrix, vectors);
    CopyInto(NDArray<const double, 1>(workspace.real.first(n), {n}), values);
  }
  return info;
}
// Internal packed economy SVD: A, U, V^H, then WORK; real S then RWORK.
template <class A, LapackScalar T>
int ArraySvdPacked(const A& a, LapackWorkspace<T> workspace) {
  const auto m = a.shape()[0], n = a.shape()[1], r = std::min(m, n);
  if (!r) {
    return 0;
  }
  ArrayPackFinite(a, ArrayColumnMatrix(workspace.scalar, m, n));
  auto* u = workspace.scalar.data() + m * n;
  auto* vh = u + m * r;
  auto work = workspace.scalar.subspan(m * n + m * r + r * n);
  return LapackSvd(
      int(m), int(n), workspace.scalar.data(), workspace.real.data(), u, vh,
      work.data(),
      int(std::min(work.size(),
                   static_cast<std::size_t>(std::numeric_limits<int>::max()))),
      workspace.real.data() + r);
}
// Economy factors: A = U diag(S) V^H, r=min(m,n); S descends, U=m*r, V^H=r*n.
template <class A, std::size_t rs, LapackScalar T, std::size_t ru,
          std::size_t rv>
int SvdInto(const A& a, NDArray<double, rs> values, NDArray<T, ru> u,
            NDArray<T, rv> vh, LapackWorkspace<T> workspace) {
  ArrayRequire(a.Rank() == 2 && values.Rank() == 1 && u.Rank() == 2 &&
               vh.Rank() == 2);
  const auto m = a.shape()[0], n = a.shape()[1], r = std::min(m, n);
  ArrayRequire(values.Size() == r && u.shape()[0] == m && u.shape()[1] == r &&
               vh.shape()[0] == r && vh.shape()[1] == n);
  ArrayCheckOutput(values, a, u, vh);
  ArrayCheckOutput(u, a, vh);
  ArrayCheckOutput(vh, a);
  ArrayLapackSpace(workspace, SvdWorkspace<T>(m, n, false), a, values, u, vh);
  const int info = ArraySvdPacked(a, workspace);
  if (!info && r) {
    CopyInto(ArrayColumnMatrix(workspace.scalar.subspan(m * n), m, r), u);
    CopyInto(ArrayColumnMatrix(workspace.scalar.subspan(m * n + m * r), r, n),
             vh);
    CopyInto(NDArray<const double, 1>(workspace.real.first(r), {r}), values);
  }
  return info;
}
// A*X=B, square nonsingular A; multiple RHS columns. Singular info>0 leaves X
// unchanged.
template <class A, class B, LapackScalar T, std::size_t rx>
int SolveInto(const A& a, const B& b, NDArray<T, rx> x,
              LapackWorkspace<T> workspace) {
  ArrayRequire(a.Rank() == 2 && b.Rank() == 2 && x.Rank() == 2);
  const auto n = a.shape()[0], nrhs = b.shape()[1];
  ArrayRequire(a.shape()[1] == n && b.shape()[0] == n && x.shape()[0] == n &&
               x.shape()[1] == nrhs);
  ArrayCheckOutput(x, a, b);
  ArrayLapackSpace(workspace, SolveWorkspace<T>(n, nrhs), a, b, x);
  if (!n) {
    return 0;
  }
  auto matrix = ArrayColumnMatrix(workspace.scalar, n, n);
  auto rhs = ArrayColumnMatrix(workspace.scalar.subspan(n * n), n, nrhs);
  ArrayPackFinite(a, matrix);
  ArrayPackFinite(b, rhs);
  const int info = LapackSolve(int(n), int(nrhs), matrix.data(), rhs.data(),
                               workspace.integer.data());
  if (!info) {
    CopyInto(rhs, x);
  }
  return info;
}
struct LeastSquaresResult {
  int info = 0;
  std::size_t rank = 0;
};
// Minimum-norm SVD solution; cutoff defaults to epsilon*max(m,n). As in wick_qc
// DGELSD, cutoff 0 or >=1 selects half epsilon; values at the threshold are
// dropped.
template <class A, class B, LapackScalar T, std::size_t rx, std::size_t rs>
LeastSquaresResult LeastSquaresInto(
    const A& a, const B& b, NDArray<T, rx> x, NDArray<double, rs> values,
    LapackWorkspace<T> workspace, std::optional<double> relative_cutoff = {}) {
  ArrayRequire(a.Rank() == 2 && b.Rank() == 2 && x.Rank() == 2 &&
               values.Rank() == 1);
  const auto m = a.shape()[0], n = a.shape()[1], r = std::min(m, n),
             nrhs = b.shape()[1];
  ArrayRequire(b.shape()[0] == m && x.shape()[0] == n && x.shape()[1] == nrhs &&
               values.Size() == r);
  ArrayCheckOutput(x, a, b, values);
  ArrayCheckOutput(values, a, b);
  const double cutoff = relative_cutoff.value_or(
      std::numeric_limits<double>::epsilon() * std::max(m, n));
  ArrayRequire(std::isfinite(cutoff) && cutoff >= 0, ArrayErrorCode::kNumeric);
  ArrayLapackSpace(workspace, LeastSquaresWorkspace<T>(m, n, nrhs, false), a, b,
                   x, values);
  if (!r) {
    FillInto(x, T{});
    return {};
  }
  const auto tail = (m + n + r) * nrhs;
  auto svd_space = workspace;
  svd_space.scalar = workspace.scalar.first(workspace.scalar.size() - tail);
  auto buffers = workspace.scalar.last(tail);
  auto rhs = ArrayColumnMatrix(buffers, m, nrhs);
  ArrayPackFinite(b, rhs);
  const int info = ArraySvdPacked(a, svd_space);
  if (info) {
    return {info, 0};
  }
  auto* u = workspace.scalar.data() + m * n;
  auto* vh = u + m * r;
  auto* projected = buffers.data() + m * nrhs;
  auto* result = projected + r * nrhs;
  const double threshold =
      (cutoff == 0 || cutoff >= 1 ? std::numeric_limits<double>::epsilon() * .5
                                  : cutoff) *
      workspace.real[0];
  std::size_t rank = 0;
  for (std::size_t i = 0; i < r; ++i) {
    rank += workspace.real[i] > threshold;
  }
  if (nrhs) {
    ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kAdjoint, nrhs,
                          r, m, T{1}, rhs.data(), m, u, m, T{}, projected, r),
                 ArrayErrorCode::kBackend);
    for (std::size_t j = 0; j < nrhs; ++j) {
      for (std::size_t i = 0; i < r; ++i) {
        projected[j * r + i] = workspace.real[i] > threshold
                                   ? projected[j * r + i] / workspace.real[i]
                                   : T{};
      }
    }
    ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kAdjoint, nrhs,
                          n, r, T{1}, projected, r, vh, r, T{}, result, n),
                 ArrayErrorCode::kBackend);
    CopyInto(ArrayColumnMatrix(std::span<T>(result, n * nrhs), n, nrhs), x);
  }
  CopyInto(NDArray<const double, 1>(workspace.real.first(r), {r}), values);
  return {0, rank};
}

enum class EinsumThreading : std::uint8_t { kAuto, kSerial, kBatch, kGemm };
struct EinsumExecutionPolicy {
  int max_threads = 1;
  EinsumThreading threading = EinsumThreading::kAuto;
  BlasCapabilities blas = ConfiguredBlasCapabilities();
};
struct EinsumSchedule {
  EinsumThreading threading = EinsumThreading::kSerial;
  int threads = 1;
};

enum class EinsumOptimize : std::uint8_t {
  kAuto,
  kGreedy,
  kDynamicProgramming
};

struct ArrayEinsumPathState {
  long double cost = std::numeric_limits<long double>::infinity();
  long double size = 0, peak = 0;
  std::size_t split = 0;
  bool reverse = false;
};
template <class Product>
constexpr void ArrayOptimizeEinsumPath(std::span<ArrayEinsumPathState> states,
                                       std::size_t limit, Product product) {
  for (std::size_t mask = 1; mask < states.size(); ++mask) {
    if ((mask & (mask - 1)) == 0) {
      continue;
    }
    auto& state = states[mask];
    state.size = product(mask, 0);
    if (state.size > limit) {
      continue;
    }
    for (std::size_t a = (mask - 1) & mask; a; a = (a - 1) & mask) {
      const auto b = mask ^ a;
      if (a > b) {
        continue;
      }
      const auto& left = states[a];
      const auto& right = states[b];
      const auto cost = left.cost + right.cost + 2 * product(a, b);
      const auto held = left.size + right.size + state.size;
      const auto first_left =
          std::max({left.peak, left.size + right.peak, held});
      const auto first_right =
          std::max({right.peak, right.size + left.peak, held});
      const auto peak = std::min(first_left, first_right);
      if (cost < state.cost || (cost == state.cost && peak < state.peak)) {
        state = {cost, state.size, peak, a, first_right < first_left};
      }
    }
  }
  ArrayRequire(
      states.back().cost < std::numeric_limits<long double>::infinity(),
      ArrayErrorCode::kOverflow);
}
constexpr void ArrayEmitEinsumPath(
    std::span<const ArrayEinsumPathState> states, std::size_t mask,
    std::span<std::pair<std::size_t, std::size_t>> order, std::size_t& step) {
  if ((mask & (mask - 1)) == 0) {
    return;
  }
  auto a = states[mask].split, b = mask ^ a;
  if (states[mask].reverse) {
    std::swap(a, b);
  }
  ArrayEmitEinsumPath(states, a, order, step);
  ArrayEmitEinsumPath(states, b, order, step);
  ArrayRequire(step < order.size(), ArrayErrorCode::kExpression);
  order[step++] = {a, b};
}

template <class T, std::size_t n, std::size_t axes>
struct StaticEinsumPath {
  static_assert(n > 0 && n <= 12);
  std::array<std::size_t, n> ranks{};
  std::array<std::size_t, axes> shapes{};
  std::array<int, axes> labels{}, output{};
  std::array<std::pair<std::size_t, std::size_t>, n - 1> order{};
  std::size_t output_rank = 0;
  long double operations = 0;
};

template <class T, std::size_t... ranks>
consteval auto MakeEinsumPath(std::string_view equation,
                              const std::array<std::size_t, ranks>&... shapes);

// Bounded metadata storage for constant evaluation; never allocates.
template <class T, std::size_t capacity>
// STL names are required by the shared PMR/bounded container implementation.
class ArrayEinsumVector : public std::array<T, capacity == 0 ? 1 : capacity> {
  // A zero-capacity range still has a valid address for library comparisons.
  using Storage = std::array<T, capacity == 0 ? 1 : capacity>;

 public:
  constexpr ArrayEinsumVector() : Storage{} {}
  template <class Resource>
  constexpr explicit ArrayEinsumVector(Resource*) : ArrayEinsumVector() {}
  template <class Resource>
  constexpr ArrayEinsumVector(std::size_t count, T value, Resource*)
      : ArrayEinsumVector() {
    resize(count);
    std::fill(begin(), end(), value);
  }
  using Storage::begin;
  using Storage::data;
  using Storage::front;
  using Storage::operator[];
  constexpr auto end() {
    return data() + size_;
  }
  constexpr auto end() const {
    return data() + size_;
  }
  constexpr std::size_t size() const {
    return size_;
  }
  constexpr bool empty() const {
    return size_ == 0;
  }
  constexpr T& back() {
    return (*this)[size_ - 1];
  }
  constexpr const T& back() const {
    return (*this)[size_ - 1];
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void reserve(std::size_t n) const {
    ArrayRequire(n <= capacity, ArrayErrorCode::kWorkspace);
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void resize(std::size_t n) {
    reserve(n);
    while (size_ < n) {
      (*this)[size_++] = T{};
    }
    size_ = n;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void clear() {
    size_ = 0;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void pop_back() {
    --size_;
  }
  template <class... Args>
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T& emplace_back(Args&&... args) {
    reserve(size_ + 1);
    return (*this)[size_++] = T(std::forward<Args>(args)...);
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void push_back(T value) {
    emplace_back(std::move(value));
  }
  template <class Iterator>
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void assign(Iterator first, Iterator last) {
    clear();
    for (; first != last; ++first) {
      push_back(*first);
    }
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* insert(T* pos, T value) {
    reserve(size_ + 1);
    std::move_backward(pos, end(), end() + 1);
    *pos = std::move(value);
    ++size_;
    return pos;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* erase(T* first, T* last) {
    std::move(last, end(), first);
    size_ -= last - first;
    return first;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* erase(T* pos) {
    return erase(pos, pos + 1);
  }

 private:
  std::size_t size_ = 0;
};
struct ArrayEinsumStaticResource {
  constexpr explicit ArrayEinsumStaticResource(std::nullptr_t) {}
};

// Immutable after construction; runtime metadata uses the supplied allocator,
// constant plans own bounded metadata. Both borrow data and scratch at
// execution. Backend allocations remain external; this executor requests no
// upstream memory.
template <class T, std::size_t n_inputs = 0, std::size_t n_axes = 0>
class EinsumPlan {
  static_assert(n_inputs <= 12);
  using Resource =
      std::conditional_t<n_inputs == 0, PmrResource, ArrayEinsumStaticResource>;
  template <class U, std::size_t capacity = n_axes>
  using Vector = std::conditional_t<n_inputs == 0, std::pmr::vector<U>,
                                    ArrayEinsumVector<U, capacity>>;

 public:
  using Input = NDArray<const T>;
  EinsumPlan(Allocator allocator, std::string_view expression,
             std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumOptimize optimize = EinsumOptimize::kAuto,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    Parse(expression);
    BindOutput(output_strides);
    Build(workspace_limit, optimize);
  }
  EinsumPlan(Allocator allocator, std::span<const std::span<const int>> labels,
             std::span<const int> output, std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumOptimize optimize = EinsumOptimize::kAuto,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    ArrayRequire(labels.size() == inputs.size(), ArrayErrorCode::kExpression);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      nodes_[i].input_labels.assign(labels[i].begin(), labels[i].end());
    }
    output_.assign(output.begin(), output.end());
    BindOutput(output_strides);
    Build(workspace_limit, optimize);
  }
  template <std::size_t n, std::size_t axes>
  EinsumPlan(Allocator allocator, const StaticEinsumPath<T, n, axes>& path,
             std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    ImportPath(path);
    BindOutput(output_strides);
    // A compiled path is frozen: insufficient physical workspace is rejected.
    Build(workspace_limit, EinsumOptimize::kGreedy, path.order);
  }
  template <std::size_t n, std::size_t axes>
  explicit consteval EinsumPlan(
      const StaticEinsumPath<T, n, axes>& path,
      EinsumExecutionPolicy execution = {},
      std::size_t workspace_limit = kMaxAllocation,
      std::optional<std::array<std::ptrdiff_t, axes>> strides = {},
      std::array<bool, n> conjugated = {},
      std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == n && n_axes == axes && n > 0)
      : EinsumPlan(nullptr, execution) {
    Init(n);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto rank = path.ranks[i];
      ArrayRequire(rank <= axes - offset);
      auto& node = nodes_[i];
      const auto shape = std::span(path.shapes).subspan(offset, rank);
      node.input_shape.assign(shape.begin(), shape.end());
      node.input_strides.resize(rank);
      if (strides) {
        std::copy_n(strides->begin() + offset, rank,
                    node.input_strides.begin());
      } else {
        ContiguousStrides(shape, node.input_strides);
      }
      node.conjugated = conjugated[i];
      offset += rank;
    }
    ImportPath(path);
    BindOutput(output_strides);
    Build(workspace_limit, EinsumOptimize::kGreedy, path.order);
  }
  constexpr ~EinsumPlan() = default;
  EinsumPlan(const EinsumPlan&) = delete;
  EinsumPlan& operator=(const EinsumPlan&) = delete;
  constexpr std::size_t WorkspaceElements() const {
    return capacity_ + packing_;
  }
  constexpr std::size_t WorkspaceBytes() const {
    return WorkspaceElements() * sizeof(T);
  }
  constexpr std::size_t PackingBytes() const {
    return packing_ * sizeof(T);
  }
  constexpr bool IsOutputBound() const {
    return output_bound_;
  }
  constexpr BlasCapabilities BackendCapabilities() const {
    return BlasCapabilitiesFor<T>(execution_.blas);
  }
  constexpr std::span<const std::size_t> OutputShape() const {
    return output_shape_;
  }
  constexpr long double Operations() const {
    return operations_;
  }
  constexpr std::size_t Steps() const {
    return nodes_.size() - inputs_;
  }

  constexpr EinsumSchedule Schedule(std::size_t step) const {
    ArrayRequire(step < Steps(), ArrayErrorCode::kBounds);
    return nodes_[inputs_ + step].schedule;
  }

  template <std::size_t r>
  void Execute(std::span<const Input> inputs, NDArray<T, r> output,
               std::span<T> workspace, T alpha = T{1}, T beta = T{}) const {
    ArrayRequire(inputs.size() == inputs_);
    ArrayRequire(std::ranges::equal(output.shape(), output_shape_));
    ArrayRequire(!output_bound_ || std::ranges::equal(output.strides(),
                                                      bound_output_strides_),
                 ArrayErrorCode::kLayout);
    ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    ArrayRequire(workspace.size() >= WorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    workspace = workspace.first(WorkspaceElements());
    ArrayCheckScratch(workspace, output);
    for (std::size_t i = 0; i < inputs_; ++i) {
      const auto& spec = nodes_[i];
      ArrayRequire(
          std::ranges::equal(inputs[i].shape(), spec.input_shape) &&
              std::ranges::equal(inputs[i].strides(), spec.input_strides) &&
              inputs[i].IsConjugated() == spec.conjugated,
          ArrayErrorCode::kLayout);
      ArrayRequire(!output.Overlaps(inputs[i]), ArrayErrorCode::kAliasing);
      ArrayCheckScratch(workspace, inputs[i]);
    }
    if (output.Size() == 0) {
      return;
    }
    if (alpha == T{}) {
      CopyInto(output, output, T{}, beta);
      return;
    }
    const auto backend = BackendCapabilities();
    bool nested = false, concurrent = false;
#ifdef _OPENMP
    nested = omp_get_level() != 0;
    concurrent = omp_get_num_threads() > 1;
#endif
    for (std::size_t s = inputs_; s < nodes_.size(); ++s) {
      const auto& node = nodes_[s];
      if (node.b == kNone || !node.size || !node.k) {
        continue;
      }
      const int threads =
          nested || node.schedule.threading == EinsumThreading::kBatch
              ? 1
              : node.schedule.threads;
      ArrayRequire(backend.SupportsThreads(threads) &&
                       (!concurrent ||
                        backend.concurrent_calls == BlasSupport::kSupported),
                   ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_OPENBLAS)
      ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                       openblas_get_num_threads() == backend.fixed_threads,
                   ArrayErrorCode::kBackend);
#endif
    }
    const bool direct = root_ >= inputs_ &&
                        std::ranges::equal(output.strides(), output_strides_);
    const auto workspace_at = [&](std::size_t offset) {
      return offset ? workspace.data() + offset : workspace.data();
    };
    const auto data = [&](std::size_t node) -> const T* {
      return node < inputs_ ? inputs[node].data()
                            : workspace_at(nodes_[node].offset);
    };
    for (std::size_t s = inputs_; s < nodes_.size(); ++s) {
      const auto& node = nodes_[s];
      const bool final = direct && s == root_;
      T* result = final ? output.data() : workspace_at(node.offset);
      const T scale = final ? alpha : T{1}, accumulate = final ? beta : T{};
      if (!node.size) {
        continue;
      }
      const T* a = data(node.a);
      if (node.b == kNone) {
        for (std::size_t i = 0; i < node.m; ++i) {
          T sum{};
          const auto base = Offset(node, 0, node.m_end, i, false);
          for (std::size_t k = 0; k < node.k; ++k) {
            const T value =
                a[base + Offset(node, node.m_end, node.axes.size(), k, false)];
            sum += nodes_[node.a].conjugated ? ArrayConjugate(value) : value;
          }
          result[i] = !final ? sum
                             : (accumulate == T{}
                                    ? scale * sum
                                    : scale * sum + accumulate * result[i]);
        }
        continue;
      }
      const T* b = data(node.b);
      if (node.k == 0) {
        for (std::size_t i = 0; i < node.size; ++i) {
          result[i] = accumulate == T{} ? scale * T{}
                                        : scale * T{} + accumulate * result[i];
        }
        continue;
      }
      const auto execute_kernel = [&](auto gemm) {
        const auto run_batch = [&](std::size_t batch, T* scratch,
                                   int pack_threads) {
          const T* pa = a + Offset(node, 0, node.batch_end, batch, false);
          const T* pb = b + Offset(node, 0, node.batch_end, batch, true);
          auto la = node.la, lb = node.lb;
          if (!la.leading) {
            Pack(node, pa, scratch, false, nodes_[node.a].conjugated,
                 pack_threads);
            pa = scratch;
            la = {BlasOperation::kNone, node.k};
          }
          if (!lb.leading) {
            T* packed = scratch + (node.la.leading ? 0 : node.m * node.k);
            Pack(node, pb, packed, true, nodes_[node.b].conjugated,
                 pack_threads);
            pb = packed;
            lb = {BlasOperation::kTranspose, node.k};
          }
          return gemm(la.operation, lb.operation, node.m, node.n, node.k, scale,
                      pa, la.leading, pb, lb.leading, accumulate,
                      result + batch * node.m * node.n, node.n);
        };
        bool ok = true;
        auto schedule = node.schedule;
#ifdef _OPENMP
        // A caller's existing team owns the budget; do not create nested teams.
        if (nested) {
          schedule = {};
        }
        if (schedule.threading == EinsumThreading::kBatch &&
            schedule.threads > 1) {
#pragma omp parallel num_threads(schedule.threads) reduction(&& : ok)
          {
            BlasThreadScope serial_blas(backend.local_thread_override ? 1 : 0);
            T* scratch = workspace_at(
                capacity_ +
                static_cast<std::size_t>(omp_get_thread_num()) * node.packing);
#pragma omp for schedule(static)
            for (std::size_t batch = 0; batch < node.batches; ++batch) {
              ok &= run_batch(batch, scratch, 1);
            }
          }
        } else
#endif
        {
          BlasThreadScope blas_threads(
              backend.local_thread_override ? schedule.threads : 0);
          for (std::size_t batch = 0; batch < node.batches; ++batch) {
            ok &= run_batch(batch, workspace_at(capacity_), schedule.threads);
          }
        }
        ArrayRequire(ok, ArrayErrorCode::kBackend);
      };
#if defined(AUTOQC_RUNTIME_SIMD)
      if constexpr (SimdCompiledIsa() != SimdIsa::kAvx512 &&
                    BlasCapabilitiesFor<T>().backend == BlasBackend::kNative &&
                    (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                     std::is_same_v<T, std::complex<float>> ||
                     std::is_same_v<T, std::complex<double>>)) {
        if (node.m >= 16 && node.n >= 32 && node.k >= 32 &&
            SimdRuntimeIsa() > SimdCompiledIsa()) {
          execute_kernel(BlasRuntimeGemm<T>());
          continue;
        }
      }
#endif
      execute_kernel([](auto... args) { return BlasGemm(args...); });
    }
    if (direct) {
      return;
    }
    const auto& root = nodes_[root_];
    const auto storage =
        root_ < inputs_
            ? inputs[root_].Storage()
            : std::span<const T>(workspace.subspan(root.offset, root.size));
    const auto origin = root_ < inputs_ ? inputs[root_].Origin() : 0;
    const Input source(storage, output_shape_, output_strides_, origin,
                       root.conjugated);
#ifdef _OPENMP
    const int threads = execution_.threading == EinsumThreading::kSerial
                            ? 1
                            : execution_.max_threads;
    if (threads > 1 && !nested && output.Size() >= 262144 / sizeof(T)) {
      const auto run = source.IsContiguous() && output.IsContiguous()
                           ? std::size_t{1}
                           : output.shape().back();
      const auto rows = output.Size() / run;
      const auto chunk = rows / threads + (rows % threads != 0);
#pragma omp parallel for num_threads(threads) schedule(static)
      for (std::size_t i = 0; i < rows; i += chunk) {
        ArrayCopyRange(source, output, alpha, beta, i * run,
                       std::min(rows, i + chunk) * run);
      }
      return;
    }
#endif
    CopyInto(source, output, alpha, beta);
  }

 private:
  EinsumPlan(Allocator allocator, std::span<const Input> inputs,
             EinsumExecutionPolicy execution)
      : EinsumPlan(allocator, execution) {
    Init(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& node = nodes_[i];
      node.input_shape.assign(inputs[i].shape().begin(),
                              inputs[i].shape().end());
      node.input_strides.assign(inputs[i].strides().begin(),
                                inputs[i].strides().end());
      node.conjugated = inputs[i].IsConjugated();
    }
  }
  template <class Origin>
  constexpr EinsumPlan(Origin origin, EinsumExecutionPolicy execution)
      : resource_(origin),
        nodes_(&resource_),
        ids_(&resource_),
        extents_(&resource_),
        output_(&resource_),
        output_shape_(&resource_),
        output_strides_(&resource_),
        bound_output_strides_(&resource_),
        execution_(execution) {}
  constexpr void BindOutput(
      std::optional<std::span<const std::ptrdiff_t>> strides) {
    output_bound_ = strides.has_value();
    if (strides) {
      bound_output_strides_.assign(strides->begin(), strides->end());
    }
  }
  constexpr bool CanWriteOutput(std::size_t root) const {
    if (!output_bound_ || root == kNone || root < inputs_) {
      return false;
    }
    for (std::size_t axis = 0; axis < output_.size(); ++axis) {
      if (Stride(nodes_[root], output_[axis]) != bound_output_strides_[axis]) {
        return false;
      }
    }
    return true;
  }
  template <std::size_t n, std::size_t axes>
  constexpr void ImportPath(const StaticEinsumPath<T, n, axes>& path) {
    ArrayRequire(inputs_ == n && path.output_rank <= axes);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto rank = path.ranks[i];
      ArrayRequire(rank == nodes_[i].input_shape.size() &&
                   rank <= axes - offset);
      ArrayRequire(std::ranges::equal(
          nodes_[i].input_shape, std::span(path.shapes).subspan(offset, rank)));
      const auto labels = std::span(path.labels).subspan(offset, rank);
      nodes_[i].input_labels.assign(labels.begin(), labels.end());
      offset += rank;
    }
    ArrayRequire(offset == axes);
    output_.assign(path.output.begin(), path.output.begin() + path.output_rank);
  }
  static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
  struct Axis {
    std::size_t extent;
    std::ptrdiff_t a, b;
  };
  struct Node {
    constexpr Node()
      requires(n_inputs > 0)
        : Node(nullptr) {}
    constexpr explicit Node(Resource* resource)
        : input_labels(resource),
          labels(resource),
          input_shape(resource),
          shape(resource),
          input_strides(resource),
          strides(resource),
          axes(resource) {}
    Vector<int> input_labels, labels;
    Vector<std::size_t> input_shape, shape;
    Vector<std::ptrdiff_t> input_strides, strides;
    Vector<Axis> axes;
    std::size_t a = kNone, b = kNone, offset = 0, size = 0;
    std::size_t batch_end = 0, m_end = 0, n_end = 0;
    std::size_t batches = 1, m = 1, n = 1, k = 1;
    MatrixLayout la{}, lb{};
    std::size_t packing = 0;
    EinsumSchedule schedule{};
    bool conjugated = false;
  };
  static constexpr bool Has(std::span<const int> labels, int label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
  }
  static constexpr std::ptrdiff_t Stride(const Node& node, int label) {
    const auto it = std::find(node.labels.begin(), node.labels.end(), label);
    return it == node.labels.end() ? 0 : node.strides[it - node.labels.begin()];
  }
  static std::ptrdiff_t Offset(const Node& node, std::size_t begin,
                               std::size_t end, std::size_t index, bool right) {
    std::ptrdiff_t offset = 0;
    while (end > begin) {
      const auto& axis = node.axes[--end];
      offset += (right ? axis.b : axis.a) *
                static_cast<std::ptrdiff_t>(index % axis.extent);
      index /= axis.extent;
    }
    return offset;
  }
  static constexpr std::size_t Count(const Node& node, std::size_t begin,
                                     std::size_t end) {
    for (auto i = begin; i < end; ++i) {
      if (!node.axes[i].extent) {
        return 0;
      }
    }
    std::size_t count = 1;
    for (; begin < end; ++begin) {
      count = ArrayMultiply(count, node.axes[begin].extent);
    }
    return count;
  }
  template <bool conjugated>
  static void PackRows(const Node& node, const T* source, T* dest, bool right,
                       std::size_t first, std::size_t last) {
    const auto begin = right ? node.m_end : node.batch_end;
    const auto end = right ? node.n_end : node.m_end;
    const bool reduction = node.n_end != node.axes.size();
    const auto run = reduction ? node.axes.back().extent : std::size_t{1};
    const auto step =
        reduction ? (right ? node.axes.back().b : node.axes.back().a) : 0;
    for (std::size_t i = first; i < last; ++i) {
      const auto base = Offset(node, begin, end, i, right);
      for (std::size_t k = 0; k < node.k; k += run) {
        const auto offset =
            base + Offset(node, node.n_end, node.axes.size(), k, right);
        T* output = dest + i * node.k + k;
        for (std::size_t j = 0; j < run; ++j) {
          const T value =
              source[offset + static_cast<std::ptrdiff_t>(j) * step];
          output[j] = conjugated ? ArrayConjugate(value) : value;
        }
      }
    }
  }
  static void Pack(const Node& node, const T* source, T* dest, bool right,
                   bool conjugated, [[maybe_unused]] int threads) {
    const auto rows = right ? node.n : node.m;
    const auto pack = [&](std::size_t first, std::size_t last) {
      if (conjugated) {
        PackRows<true>(node, source, dest, right, first, last);
      } else {
        PackRows<false>(node, source, dest, right, first, last);
      }
    };
#ifdef _OPENMP
    // Batch workers pass one and never create an inner team, even an
    // inactive one.
    if (threads > 1 && rows * node.k >= 262144 / sizeof(T)) {
      const auto chunk = rows / threads + (rows % threads != 0);
#pragma omp parallel for num_threads(threads) schedule(static)
      for (std::size_t i = 0; i < rows; i += chunk) {
        pack(i, std::min(rows, i + chunk));
      }
      return;
    }
#endif
    pack(0, rows);
  }
  static constexpr std::ptrdiff_t Fold(const Node& node, std::size_t begin,
                                       std::size_t end, bool right) {
    std::ptrdiff_t stride = 1, expected = 1;
    bool found = false;
    while (end > begin) {
      const auto& axis = node.axes[--end];
      if (axis.extent <= 1) {
        continue;
      }
      const auto actual = right ? axis.b : axis.a;
      if (!found) {
        stride = expected = actual;
        found = true;
      }
      if (actual != expected) {
        return -1;
      }
      expected = ArrayStrideProduct(expected, axis.extent);
    }
    return stride;
  }
  static constexpr MatrixLayout Layout(const Node& node, bool right,
                                       bool conjugated) {
    const auto outer = Fold(node, right ? node.m_end : node.batch_end,
                            right ? node.n_end : node.m_end, right);
    const auto inner = Fold(node, node.n_end, node.axes.size(), right);
    const auto rows = right ? node.n : node.m;
    const bool conj = conjugated && !std::is_arithmetic_v<T>;
    if (!conj && (node.k <= 1 || inner == 1) &&
        (rows <= 1 || outer >= static_cast<std::ptrdiff_t>(node.k))) {
      return {
          right ? BlasOperation::kTranspose : BlasOperation::kNone,
          rows <= 1 ? std::max(node.k, std::size_t{1}) : std::size_t(outer)};
    }
    if ((rows <= 1 || outer == 1) &&
        (node.k <= 1 || inner >= static_cast<std::ptrdiff_t>(rows))) {
      if (right && conj) {
        return {};
      }
      return {
          right  ? BlasOperation::kNone
          : conj ? BlasOperation::kAdjoint
                 : BlasOperation::kTranspose,
          node.k <= 1 ? std::max(rows, std::size_t{1}) : std::size_t(inner)};
    }
    // A conjugated row-major right operand is directly a BLAS adjoint.
    if (right && conj && (node.k <= 1 || inner == 1) &&
        (rows <= 1 || outer >= static_cast<std::ptrdiff_t>(node.k))) {
      return {BlasOperation::kAdjoint, rows <= 1
                                           ? std::max(node.k, std::size_t{1})
                                           : std::size_t(outer)};
    }
    return {};
  }
  constexpr EinsumSchedule SelectSchedule(const Node& node,
                                          std::size_t available) const {
    EinsumSchedule best{};
    if (node.b == kNone || !node.size || !node.k) {
      return best;
    }
    const auto mode = execution_.threading;
    const auto backend = BackendCapabilities();
    const long double work = 2.L * node.m * node.n * node.k;
    const long double pack = 4.L * node.packing;
    bool supported = backend.SupportsThreads(1);
    long double cost = supported ? node.batches * (work + pack)
                                 : std::numeric_limits<long double>::infinity();
    // shortcut: fixed startup estimate; calibrate per machine before wider
    // use.
    [[maybe_unused]] constexpr long double overhead = 65536;
    [[maybe_unused]] const auto consider =
        [&](EinsumThreading kind, int threads, long double predicted) {
          if (mode != EinsumThreading::kAuto && mode != kind) {
            return;
          }
          if (kind == EinsumThreading::kBatch &&
              node.packing > available / threads) {
            return;
          }
          if (predicted < cost || (mode == kind && threads > best.threads)) {
            best = {kind, threads};
            cost = predicted;
            supported = true;
          }
        };
    for (int p = 2; p <= execution_.max_threads;) {
#ifdef _OPENMP
      const int workers =
          int(std::min(static_cast<std::size_t>(p), node.batches));
      if (workers > 1 && backend.SupportsThreads(1) &&
          backend.concurrent_calls == BlasSupport::kSupported) {
        const auto batches_per_worker = (node.batches + workers - 1) / workers;
        consider(EinsumThreading::kBatch, workers,
                 batches_per_worker * (work + pack) + overhead);
      }
#endif
      if (backend.local_thread_override) {
        consider(EinsumThreading::kGemm, p,
                 node.batches * (work / p + pack + overhead * (1 + .1L * p)));
      }
      if (p == execution_.max_threads) {
        break;
      }
      p = p > execution_.max_threads / 2 ? execution_.max_threads : p * 2;
    }
    const int fixed = backend.fixed_threads;
    if (!backend.local_thread_override && fixed > 1 &&
        fixed <= execution_.max_threads) {
      consider(
          EinsumThreading::kGemm, fixed,
          node.batches * (work / fixed + pack + overhead * (1 + .1L * fixed)));
    }
    ArrayRequire(supported, ArrayErrorCode::kBackend);
    return best;
  }
  constexpr void Init(std::size_t count) {
    ArrayRequire(execution_.max_threads > 0);
    ArrayRequire(BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
    ArrayRequire(execution_.threading == EinsumThreading::kAuto ||
                     execution_.threading == EinsumThreading::kSerial ||
                     execution_.threading == EinsumThreading::kBatch ||
                     execution_.threading == EinsumThreading::kGemm,
                 ArrayErrorCode::kBackend);
    ArrayRequire(count > 0 && (n_inputs == 0 || count == n_inputs),
                 ArrayErrorCode::kExpression);
    inputs_ = count;
    nodes_.reserve(ArrayMultiply(inputs_, 3));
    for (std::size_t i = 0; i < count; ++i) {
      nodes_.emplace_back(&resource_);
    }
  }
  constexpr void Parse(std::string_view expression) {
    std::size_t operand = 0;
    bool explicit_output = false;
    for (std::size_t i = 0; i < expression.size();) {
      char c = expression[i++];
      if (c == ' ' || c == '\t' || c == '\n') {
        continue;
      }
      if (c == '-' && i < expression.size() && expression[i] == '>') {
        ArrayRequire(!explicit_output && operand + 1 == inputs_,
                     ArrayErrorCode::kExpression);
        explicit_output = true;
        ++i;
        continue;
      }
      if (c == ',') {
        ArrayRequire(!explicit_output && ++operand < inputs_,
                     ArrayErrorCode::kExpression);
        continue;
      }
      auto& labels = explicit_output ? output_ : nodes_[operand].input_labels;
      if (c == '.' && i + 1 < expression.size() &&
          expression.substr(i, 2) == "..") {
        ArrayRequire(!Has(labels, -1), ArrayErrorCode::kExpression);
        labels.push_back(-1);
        i += 2;
      } else {
        ArrayRequire((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'),
                     ArrayErrorCode::kExpression);
        labels.push_back(c);
      }
    }
    ArrayRequire(operand + 1 == inputs_, ArrayErrorCode::kExpression);
    std::size_t ellipsis = 0;
    for (std::size_t i = 0; i < inputs_; ++i) {
      const auto& labels = nodes_[i].input_labels;
      const bool ell = Has(labels, -1);
      ArrayRequire(!ell || !nodes_[i].input_shape.empty(),
                   ArrayErrorCode::kExpression);
      const auto named = labels.size() - ell;
      ArrayRequire(ell ? nodes_[i].input_shape.size() >= named
                       : nodes_[i].input_shape.size() == named);
      ellipsis = std::max(ellipsis, nodes_[i].input_shape.size() - named);
    }
    ArrayRequire(ellipsis <= static_cast<std::size_t>(
                                 std::numeric_limits<int>::max() - 128),
                 ArrayErrorCode::kOverflow);
    const auto expand = [&](Vector<int>& labels, std::size_t rank) {
      const auto it = std::find(labels.begin(), labels.end(), -1);
      if (it == labels.end()) {
        return;
      }
      const auto pos = std::size_t(it - labels.begin()),
                 count = rank - (labels.size() - 1);
      labels.erase(it);
      for (std::size_t j = 0; j < count; ++j) {
        labels.insert(labels.begin() + pos + j,
                      int(128 + ellipsis - count + j));
      }
    };
    for (std::size_t i = 0; i < inputs_; ++i) {
      expand(nodes_[i].input_labels, nodes_[i].input_shape.size());
    }
    if (explicit_output) {
      ArrayRequire(output_.size() != 1 || output_[0] != -1 || ellipsis != 0,
                   ArrayErrorCode::kExpression);
      expand(output_, output_.size() - Has(output_, -1) + ellipsis);
    } else {
      for (std::size_t j = 0; j < ellipsis; ++j) {
        output_.push_back(static_cast<int>(128 + j));
      }
      for (int label = 'A'; label <= 'z'; ++label) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < inputs_; ++i) {
          count += std::count(nodes_[i].input_labels.begin(),
                              nodes_[i].input_labels.end(), label);
        }
        if (count == 1) {
          output_.push_back(label);
        }
      }
    }
  }
  constexpr Vector<std::size_t, n_inputs> Prepare() {
    for (std::size_t i = 0; i < inputs_; ++i) {
      auto& leaf = nodes_[i];
      ArrayRequire(leaf.input_labels.size() == leaf.input_shape.size());
      for (std::size_t axis = 0; axis < leaf.input_shape.size(); ++axis) {
        const int label = leaf.input_labels[axis];
        const auto dim = leaf.input_shape[axis];
        auto it = std::find(ids_.begin(), ids_.end(), label);
        if (it == ids_.end()) {
          ids_.push_back(label);
          extents_.push_back(dim);
        } else {
          auto& extent = extents_[it - ids_.begin()];
          ArrayRequire(dim == extent || dim == 1 || extent == 1);
          if (extent == 1) {
            extent = dim;
          }
        }
        for (std::size_t previous = 0; previous < axis; ++previous) {
          if (leaf.input_labels[previous] == label) {
            ArrayRequire(leaf.input_shape[previous] == dim);
          }
        }
      }
    }
    for (std::size_t i = 0; i < output_.size(); ++i) {
      ArrayRequire(Has(ids_, output_[i]) &&
                       !Has(std::span(output_).first(i), output_[i]),
                   ArrayErrorCode::kExpression);
      output_shape_.push_back(Extent(output_[i]));
    }
    for (std::size_t i = 0; i < inputs_; ++i) {
      auto& leaf = nodes_[i];
      for (std::size_t axis = 0; axis < leaf.input_labels.size(); ++axis) {
        const auto label = leaf.input_labels[axis];
        const auto it =
            std::find(leaf.labels.begin(), leaf.labels.end(), label);
        const auto stride =
            leaf.input_shape[axis] == 1 ? 0 : leaf.input_strides[axis];
        if (it == leaf.labels.end()) {
          leaf.labels.push_back(label);
          leaf.strides.push_back(stride);
          leaf.shape.push_back(Extent(label));
        } else {
          leaf.strides[it - leaf.labels.begin()] =
              ArrayAdd(leaf.strides[it - leaf.labels.begin()], stride);
        }
      }
      leaf.size = ArrayProduct(leaf.shape);
      (void)ArrayMultiply(leaf.size, sizeof(T));
    }
    (void)ArrayMultiply(ArrayProduct(output_shape_), sizeof(T));
    Vector<std::size_t, n_inputs> active(&resource_);
    for (std::size_t i = 0; i < inputs_; ++i) {
      Vector<int> keep(&resource_);
      for (auto label : nodes_[i].labels) {
        bool needed = Has(output_, label);
        for (std::size_t j = 0; j < inputs_; ++j) {
          if (i != j) {
            needed |= Has(nodes_[j].labels, label);
          }
        }
        if (needed) {
          keep.push_back(label);
        }
      }
      if (keep.size() == nodes_[i].labels.size()) {
        active.push_back(i);
        continue;
      }
      const auto index = nodes_.size();
      auto& node = nodes_.emplace_back(&resource_);
      node.a = i;
      node.labels = std::move(keep);
      for (auto label : node.labels) {
        node.axes.push_back({Extent(label), Stride(nodes_[i], label), 0});
      }
      node.m_end = node.axes.size();
      for (auto label : nodes_[i].labels) {
        if (!Has(node.labels, label)) {
          node.axes.push_back({Extent(label), Stride(nodes_[i], label), 0});
        }
      }
      node.m = Count(node, 0, node.m_end);
      node.k = Count(node, node.m_end, node.axes.size());
      Dense(node);
      active.push_back(index);
      operations_ += static_cast<long double>(node.m) * node.k;
    }
    return active;
  }
  constexpr void Build(std::size_t workspace_limit, EinsumOptimize optimize,
                       std::span<const std::pair<std::size_t, std::size_t>>
                           supplied_order = {}) {
    auto active = Prepare();
    if (output_bound_) {
      ArrayRequire(bound_output_strides_.size() == output_shape_.size(),
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          ArrayIsNonOverlapping(output_shape_, bound_output_strides_,
                                ArrayProduct(output_shape_), sizeof(T)),
          ArrayErrorCode::kAliasing);
    }
    const auto binary_begin = nodes_.size();
    const auto unary_cost = operations_;
    const auto computed =
        supplied_order.empty()
            ? OptimalOrder(active, optimize)
            : Vector<std::pair<std::size_t, std::size_t>, n_inputs>(&resource_);
    const auto order =
        supplied_order.empty()
            ? std::span<const std::pair<std::size_t, std::size_t>>(computed)
            : supplied_order;
    ArrayRequire(order.empty() || order.size() == active.size() - 1,
                 ArrayErrorCode::kExpression);
    Vector<std::size_t, n_inputs> masks(&resource_);
    if (!order.empty()) {
      for (std::size_t i = 0; i < active.size(); ++i) {
        masks.push_back(std::size_t{1} << i);
      }
    }
    std::size_t step = 0;
    while (active.size() > 1) {
      std::size_t best_i = 0, best_j = 1;
      long double best = std::numeric_limits<long double>::infinity();
      bool connected = false;
      if (order.empty()) {
        for (std::size_t i = 0; i < active.size(); ++i) {
          for (std::size_t j = i + 1; j < active.size(); ++j) {
            const auto& a = nodes_[active[i]];
            const auto& b = nodes_[active[j]];
            bool shared = false;
            long double cost = 1;
            for (auto label : a.labels) {
              cost *= Extent(label);
              shared |= Has(b.labels, label);
            }
            for (auto label : b.labels) {
              if (!Has(a.labels, label)) {
                cost *= Extent(label);
              }
            }
            if ((shared && !connected) ||
                (shared == connected && cost < best)) {
              best = cost;
              best_i = i;
              best_j = j;
              connected = shared;
            }
          }
        }
      }
      if (!order.empty()) {
        best_i = std::find(masks.begin(), masks.end(), order[step].first) -
                 masks.begin();
        best_j = std::find(masks.begin(), masks.end(), order[step].second) -
                 masks.begin();
        ArrayRequire(
            best_i < masks.size() && best_j < masks.size() && best_i != best_j,
            ArrayErrorCode::kExpression);
        masks[best_i] |= masks[best_j];
        masks.erase(masks.begin() + best_j);
        ++step;
      }
      Contract(active, best_i, best_j);
    }
    AssignWorkspace(active.front());
    if (WorkspaceElements() > workspace_limit / sizeof(T) && inputs_ > 1 &&
        optimize != EinsumOptimize::kGreedy) {
      nodes_.erase(nodes_.begin() + binary_begin, nodes_.end());
      active.clear();
      for (std::size_t i = 0; i < inputs_; ++i) {
        active.push_back(i);
      }
      for (std::size_t i = inputs_; i < binary_begin; ++i) {
        active[nodes_[i].a] = i;
      }
      operations_ = unary_cost;
      packing_ = 0;
      BudgetOrder(active, workspace_limit / sizeof(T));
    }
    root_ = active.front();
    for (auto label : output_) {
      output_strides_.push_back(Stride(nodes_[root_], label));
    }
    if (output_bound_ && ArrayProduct(output_shape_) == 0) {
      operations_ = 0;
      return;
    }
    ArrayRequire(capacity_ <= workspace_limit / sizeof(T),
                 ArrayErrorCode::kWorkspace);
    packing_ = 0;
    for (std::size_t i = inputs_; i < nodes_.size(); ++i) {
      auto& node = nodes_[i];
      node.schedule =
          SelectSchedule(node, workspace_limit / sizeof(T) - capacity_);
      const auto copies = node.schedule.threading == EinsumThreading::kBatch
                              ? node.schedule.threads
                              : 1;
      packing_ = std::max(packing_, ArrayMultiply(node.packing, copies));
    }
    ArrayRequire(WorkspaceBytes() <= workspace_limit,
                 ArrayErrorCode::kWorkspace);
  }
  constexpr void Contract(Vector<std::size_t, n_inputs>& active, std::size_t i,
                          std::size_t j) {
    const auto ai = active[i], bi = active[j], index = nodes_.size();
    auto& node = nodes_.emplace_back(&resource_);
    node.a = ai;
    node.b = bi;
    const auto needed = [&](int label) {
      if (Has(output_, label)) {
        return true;
      }
      for (auto other : active) {
        if (other != ai && other != bi && Has(nodes_[other].labels, label)) {
          return true;
        }
      }
      return false;
    };
    const auto add = [&](int label, bool output_label) {
      node.axes.push_back({Extent(label), Stride(nodes_[ai], label),
                           Stride(nodes_[bi], label)});
      if (output_label) {
        node.labels.push_back(label);
      }
    };
    for (auto label : nodes_[ai].labels) {
      if (Has(nodes_[bi].labels, label) && needed(label)) {
        add(label, true);
      }
    }
    node.batch_end = node.axes.size();
    for (auto label : nodes_[ai].labels) {
      if (!Has(nodes_[bi].labels, label)) {
        add(label, true);
      }
    }
    node.m_end = node.axes.size();
    for (auto label : nodes_[bi].labels) {
      if (!Has(nodes_[ai].labels, label)) {
        add(label, true);
      }
    }
    node.n_end = node.axes.size();
    for (auto label : nodes_[ai].labels) {
      if (Has(nodes_[bi].labels, label) && !needed(label)) {
        add(label, false);
      }
    }
    node.batches = Count(node, 0, node.batch_end);
    node.m = Count(node, node.batch_end, node.m_end);
    node.n = Count(node, node.m_end, node.n_end);
    node.k = Count(node, node.n_end, node.axes.size());
    for (auto size : {node.m, node.n, node.k}) {
      ArrayRequire(
          size <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
          ArrayErrorCode::kOverflow);
    }
    node.la = Layout(node, false, nodes_[ai].conjugated);
    node.lb = Layout(node, true, nodes_[bi].conjugated);
    // Already-packed operands can adopt the final axis order without extra
    // packing, often removing the entire output permutation.
    if (active.size() == 2 && !node.la.leading && !node.lb.leading) {
      bool grouped = true;
      std::size_t begin = 0;
      for (auto end : {node.batch_end, node.m_end, node.n_end}) {
        for (auto i = begin; i < end; ++i) {
          const auto pos = std::size_t(
              std::find(node.labels.begin(), node.labels.end(), output_[i]) -
              node.labels.begin());
          grouped &= pos >= begin && pos < end;
        }
        begin = end;
      }
      if (grouped) {
        for (std::size_t i = 0; i < node.labels.size(); ++i) {
          const auto pos =
              std::size_t(std::find(node.labels.begin() + i, node.labels.end(),
                                    output_[i]) -
                          node.labels.begin());
          std::rotate(node.labels.begin() + i, node.labels.begin() + pos,
                      node.labels.begin() + pos + 1);
          std::rotate(node.axes.begin() + i, node.axes.begin() + pos,
                      node.axes.begin() + pos + 1);
        }
      }
    }
    for (auto leading : {node.la.leading, node.lb.leading}) {
      ArrayRequire(
          leading <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
          ArrayErrorCode::kOverflow);
    }
    Dense(node);
    const auto pack_a = node.la.leading ? 0 : ArrayMultiply(node.m, node.k);
    const auto pack_b = node.lb.leading ? 0 : ArrayMultiply(node.n, node.k);
    node.packing = ArraySizeAdd(pack_a, pack_b);
    packing_ = std::max(packing_, node.packing);
    operations_ += 2.L * node.batches * node.m * node.n * node.k;
    active[i] = index;
    active.erase(active.begin() + j);
  }
  // Only invoked when the ordinary path exceeds the byte budget. Test real
  // layouts and workspace placement, including packing, not just tensor sizes.
  constexpr void BudgetOrder(Vector<std::size_t, n_inputs>& active,
                             std::size_t limit) {
    using Pair = std::pair<std::size_t, std::size_t>;
    Vector<Pair, n_inputs> path(&resource_), best(&resource_);
    path.reserve(active.size() - 1);
    best.reserve(active.size() - 1);
    long double best_cost = std::numeric_limits<long double>::infinity();
    // shortcut: bounded recovery search; use Pareto/layout DP if larger
    // memory-constrained networks need a globally optimal feasibility search.
    std::size_t remaining = active.size() <= 12 ? 8192 : 0;
    const auto search = [&](auto&& self) -> void {
      if (operations_ >= best_cost) {
        return;
      }
      if (active.size() == 1) {
        best = path;
        best_cost = operations_;
        return;
      }
      for (std::size_t i = 0; i < active.size(); ++i) {
        for (std::size_t j = 0; j < active.size(); ++j) {
          if (i == j) {
            continue;
          }
          if (!remaining) {
            return;
          }
          --remaining;
          const auto ai = active[i], bi = active[j], count = nodes_.size();
          const auto previous_cost = operations_;
          const auto previous_packing = packing_;
          bool contracted = false;
          try {
            Contract(active, i, j);
            contracted = true;
            AssignWorkspace(active.size() == 1 ? active.front() : kNone);
            if (WorkspaceElements() <= limit) {
              path.emplace_back(i, j);
              self(self);
              path.pop_back();
            }
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kOverflow) {
              throw;
            }
          }
          if (contracted) {
            active.insert(active.begin() + j, bi);
            active[i] = ai;
          }
          nodes_.erase(nodes_.begin() + count, nodes_.end());
          operations_ = previous_cost;
          packing_ = previous_packing;
        }
      }
    };
    search(search);
    ArrayRequire(!best.empty(), ArrayErrorCode::kWorkspace);
    for (auto [i, j] : best) {
      Contract(active, i, j);
    }
    AssignWorkspace(active.front());
  }
  // Exhaustive subset DP minimizes FLOPs; intermediate liveness breaks ties.
  // Auto bounds planning cost at ten operands; larger networks use greedy.
  constexpr Vector<std::pair<std::size_t, std::size_t>, n_inputs> OptimalOrder(
      std::span<const std::size_t> active, EinsumOptimize optimize,
      long double* cost = nullptr) {
    using Pair = std::pair<std::size_t, std::size_t>;
    Vector<Pair, n_inputs> order(&resource_);
    ArrayRequire(optimize == EinsumOptimize::kAuto ||
                     optimize == EinsumOptimize::kGreedy ||
                     optimize == EinsumOptimize::kDynamicProgramming,
                 ArrayErrorCode::kExpression);
    if (active.size() < 2 || optimize == EinsumOptimize::kGreedy ||
        (optimize == EinsumOptimize::kAuto && active.size() > 10)) {
      return order;
    }
    ArrayRequire(active.size() <= 12, ArrayErrorCode::kWorkspace);
    const std::size_t count = std::size_t{1} << active.size();
    Vector<ArrayEinsumPathState, std::size_t{1} << n_inputs> states(
        count, ArrayEinsumPathState{}, &resource_);
    Vector<std::size_t> occurrence(ids_.size(), 0, &resource_);
    Vector<bool> output_label(ids_.size(), false, &resource_);
    for (std::size_t label = 0; label < ids_.size(); ++label) {
      output_label[label] = Has(output_, ids_[label]);
      for (std::size_t i = 0; i < active.size(); ++i) {
        if (Has(nodes_[active[i]].labels, ids_[label])) {
          occurrence[label] |= std::size_t{1} << i;
        }
      }
    }
    const auto live = [&](std::size_t mask, std::size_t label) {
      return (occurrence[label] & mask) &&
             (output_label[label] || (occurrence[label] & ~mask));
    };
    const auto product = [&](std::size_t a, std::size_t b) {
      long double size = 1;
      for (std::size_t label = 0; label < ids_.size(); ++label) {
        if (live(a, label) || live(b, label)) {
          size *= extents_[label];
        }
      }
      return size;
    };
    for (std::size_t i = 0; i < active.size(); ++i) {
      auto& state = states[std::size_t{1} << i];
      state.cost = 0;
      state.size = active[i] < inputs_ ? 0 : nodes_[active[i]].size;
      state.peak = state.size;
    }
    ArrayOptimizeEinsumPath(states, kMaxAllocation / sizeof(T), product);
    order.resize(active.size() - 1);
    std::size_t step = 0;
    ArrayEmitEinsumPath(states, count - 1, order, step);
    if (cost) {
      *cost += states.back().cost;
    }
    return order;
  }
  constexpr std::size_t Extent(int label) const {
    return extents_[std::find(ids_.begin(), ids_.end(), label) - ids_.begin()];
  }
  constexpr void Dense(Node& node) {
    for (auto label : node.labels) {
      node.shape.push_back(Extent(label));
    }
    node.strides.resize(node.shape.size());
    ContiguousStrides(node.shape, node.strides);
    node.size = ArrayProduct(node.shape);
    (void)ArrayMultiply(node.size, sizeof(T));
  }
  constexpr void AssignWorkspace(std::size_t root) {
    capacity_ = 0;
    if (output_bound_ && ArrayProduct(output_shape_) == 0) {
      packing_ = 0;
      return;
    }
    struct Block {
      std::size_t offset, size;
    };
    Vector<Block, 3 * n_inputs> free(&resource_);
    const auto release = [&](std::size_t index) {
      if (index < inputs_ || index == kNone || !nodes_[index].size) {
        return;
      }
      free.push_back({nodes_[index].offset, nodes_[index].size});
      std::sort(free.begin(), free.end(),
                [](auto a, auto b) { return a.offset < b.offset; });
      for (std::size_t i = 1; i < free.size();) {
        if (free[i - 1].offset + free[i - 1].size == free[i].offset) {
          free[i - 1].size += free[i].size;
          free.erase(free.begin() + i);
        } else {
          ++i;
        }
      }
    };
    for (std::size_t i = inputs_; i < nodes_.size(); ++i) {
      auto& node = nodes_[i];
      if (i == root && CanWriteOutput(root)) {
        node.offset = 0;
        release(node.a);
        release(node.b);
        continue;
      }
      auto block = std::find_if(free.begin(), free.end(),
                                [&](auto b) { return b.size >= node.size; });
      if (block == free.end()) {
        node.offset = capacity_;
        capacity_ = ArraySizeAdd(capacity_, node.size);
      } else {
        node.offset = block->offset;
        block->offset += node.size;
        block->size -= node.size;
      }
      release(node.a);
      release(node.b);
    }
    (void)ArrayMultiply(ArraySizeAdd(capacity_, packing_), sizeof(T));
  }
  template <class U, std::size_t... ranks>
  friend consteval auto MakeEinsumPath(
      std::string_view equation,
      const std::array<std::size_t, ranks>&... shapes);
  Resource resource_;
  Vector<Node, 3 * n_inputs> nodes_;
  Vector<int> ids_;
  Vector<std::size_t> extents_;
  Vector<int> output_;
  Vector<std::size_t> output_shape_;
  Vector<std::ptrdiff_t> output_strides_;
  Vector<std::ptrdiff_t> bound_output_strides_;
  bool output_bound_ = false;
  std::size_t inputs_ = 0, root_ = 0, capacity_ = 0, packing_ = 0;
  EinsumExecutionPolicy execution_;
  long double operations_ = 0;
};

// Compile-time and runtime paths share parsing, validation and logical DP.
template <class T, std::size_t... ranks>
consteval auto MakeEinsumPath(std::string_view equation,
                              const std::array<std::size_t, ranks>&... shapes) {
  constexpr auto n = sizeof...(ranks), axes = (ranks + ... + 0);
  StaticEinsumPath<T, n, axes> path;
  path.ranks = {ranks...};
  // Parsing temporarily needs one extra slot for a zero-width ellipsis.
  EinsumPlan<T, n, axes + 1> plan(nullptr, {});
  plan.Init(n);
  const std::array<std::span<const std::size_t>, n> dims{shapes...};
  for (std::size_t i = 0; i < n; ++i) {
    (void)ArrayMultiply(ArrayProduct(dims[i]), sizeof(T));
    auto& node = plan.nodes_[i];
    node.input_shape.assign(dims[i].begin(), dims[i].end());
    node.input_strides.resize(dims[i].size());
  }
  plan.Parse(equation);
  const auto active = plan.Prepare();
  path.operations = plan.operations_;
  const auto order = plan.OptimalOrder(
      active, EinsumOptimize::kDynamicProgramming, &path.operations);
  std::copy(order.begin(), order.end(), path.order.begin());
  std::size_t offset = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& node = plan.nodes_[i];
    std::copy(node.input_shape.begin(), node.input_shape.end(),
              path.shapes.begin() + offset);
    std::copy(node.input_labels.begin(), node.input_labels.end(),
              path.labels.begin() + offset);
    offset += path.ranks[i];
  }
  path.output_rank = plan.output_.size();
  std::copy(plan.output_.begin(), plan.output_.end(), path.output.begin());
  return path;
}

template <class T, std::size_t n, std::size_t axes>
consteval auto MakeEinsumPlan(
    const StaticEinsumPath<T, n, axes>& path,
    EinsumExecutionPolicy execution = {},
    std::size_t workspace_limit = kMaxAllocation,
    std::type_identity_t<std::optional<std::array<std::ptrdiff_t, axes>>>
        strides = {},
    std::array<bool, n> conjugated = {},
    std::optional<std::span<const std::ptrdiff_t>> output_strides = {}) {
  return EinsumPlan<T, n, axes>(path, execution, workspace_limit, strides,
                                conjugated, output_strides);
}

#if defined(AUTOQC_USE_MPI)
template <class A, MpiArrayScalar T, std::size_t r>
void ArrayMpiInto(const MpiArrayContext& context, const A& input,
                  NDArray<T, r> output, std::span<T> workspace, int root,
                  bool broadcast) {
  static_assert(std::is_same_v<typename A::ValueType, T>);
  context.Validate([&] {
    ArrayRequire(context.Communicator() != MPI_COMM_NULL,
                 ArrayErrorCode::kCommunication);
    ArrayRequire(!broadcast || (root >= 0 && root < context.Size()),
                 ArrayErrorCode::kBounds);
    ArrayRequire(std::ranges::equal(input.shape(), output.shape()));
    ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    ArrayRequire(workspace.size() >= output.Size(), ArrayErrorCode::kWorkspace);
    const auto bytes = ArrayMultiply(workspace.size(), sizeof(T));
    const auto disjoint = [&](const auto& view) {
      return !ArrayRangesOverlap(workspace.data(), bytes, view.StorageBegin(),
                                 view.MaxStorageSpan() * sizeof(T)) &&
             !ArrayRangesOverlap(workspace.data(), bytes, view.shape().data(),
                                 view.shape().size_bytes()) &&
             !ArrayRangesOverlap(workspace.data(), bytes, view.strides().data(),
                                 view.strides().size_bytes());
    };
    ArrayRequire(disjoint(input) && disjoint(output),
                 ArrayErrorCode::kAliasing);
  });
  constexpr int type = std::is_same_v<T, float>                 ? 1
                       : std::is_same_v<T, double>              ? 2
                       : std::is_same_v<T, std::complex<float>> ? 3
                                                                : 4;
  context.Match(output.shape(), type, root);
  const auto count = output.Size();
  // Compatibility entry: full caller-provided scratch, synchronous completion.
  if (root == -1 || context.Rank() == root) {
    PackRangeInto(input, 0, workspace.first(count));
  }
  for (std::size_t base = 0; base < count;) {
    const int chunk = ArrayMpiCount(count - base);
    const int status =
        root == -1
            // MPI_IN_PLACE is supplied by the C API.
            // NOLINTNEXTLINE(google-readability-casting)
            ? MPI_Allreduce(MPI_IN_PLACE, workspace.data() + base, chunk,
                            ArrayMpiType<T>(), MPI_SUM, context.Communicator())
            : MPI_Bcast(workspace.data() + base, chunk, ArrayMpiType<T>(), root,
                        context.Communicator());
    context.CheckTransport(status);
    base += static_cast<std::size_t>(chunk);
  }
  UnpackRangeInto(workspace.first(count), 0, output);
}

// Workspace: output.Size() elements of T; no autoqc allocations or MPI requests
// survive a call. MPI's own buffers are external memory. Validation failure on
// any rank preserves all outputs. MPI transport failures follow the
// communicator's error handler; recovery from rank failure is not provided.
template <MpiArrayScalar T, std::size_t r>
void MpiBroadcastInto(const MpiArrayContext& context, NDArray<T, r> values,
                      std::span<std::type_identity_t<T>> workspace, int root) {
  ArrayMpiInto(context, values, values, workspace, root, true);
}
template <class A, MpiArrayScalar T, std::size_t r>
void MpiAllreduceSumInto(const MpiArrayContext& context, const A& input,
                         NDArray<T, r> output,
                         std::span<std::type_identity_t<T>> workspace) {
  ArrayMpiInto(context, input, output, workspace, -1, false);
}
#endif

// Distributed descriptors and synchronous operations share the array interface.
enum class NDArrayDistribution : std::uint8_t { kBlock, kCyclic, kReplicated };
template <std::size_t rank>
struct NDArraySpec {
  std::array<std::size_t, rank> shape{}, tile_shape{};
  // Nonempty boundaries override tile_shape for that axis; Prepare copies them.
  std::array<std::span<const std::size_t>, rank> boundaries{};
  NDArrayDistribution distribution = NDArrayDistribution::kCyclic;
};
enum class NDArrayOperation : std::uint8_t {
  kCreate,
  kMap,
  kFill,
  kCopy,
  kAxpy,
  kSum,
  kNorm,
  kPrepareGemm,
  kGemm,
  kPhases,
  kOpenRemote,
  kCloseRemote,
  kSync
};
template <class T>
static std::array<std::uint64_t, 2> NDArrayScalarWords(T value) {
  const auto bits = [](auto component) -> std::uint64_t {
    if constexpr (sizeof(component) == sizeof(std::uint32_t)) {
      return std::bit_cast<std::uint32_t>(component);
    } else {
      return std::bit_cast<std::uint64_t>(component);
    }
  };
  if constexpr (std::is_arithmetic_v<T>) {
    return {bits(value), 0};
  } else {
    return {bits(value.real()), bits(value.imag())};
  }
}
struct NDArrayStorageRequirements {
  std::size_t elements = 0, bytes = 0;
  std::size_t boundary_entries = 0, offset_entries = 0;
  std::size_t alignment = kDefaultAlignment;
};
template <class T, std::size_t rank>
class NDArrayStorage {
  static_assert(MpiArrayScalar<T>);
  static_assert(rank > 0 && rank <= 32);

 public:
  // Local, allocation-free; numerical values need not exist yet. Metadata
  // entries are allocated separately through the explicit PMR resource.
  static NDArrayStorageRequirements Query(const ExecutionContext& context,
                                          const NDArraySpec<rank>& spec) {
    ArrayRequire(spec.distribution <= NDArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayProduct(spec.shape), sizeof(T));
    std::array<std::size_t, rank> counts{};
    NDArrayStorageRequirements required;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto boundaries = spec.boundaries[axis];
      if (!boundaries.empty()) {
        ArrayRequire(boundaries.front() == 0 &&
                     boundaries.back() == spec.shape[axis]);
        for (std::size_t i = 1; i < boundaries.size(); ++i) {
          ArrayRequire(boundaries[i] > boundaries[i - 1]);
        }
        counts[axis] = boundaries.size() - 1;
      } else {
        ArrayRequire(spec.tile_shape[axis] != 0, ArrayErrorCode::kShape);
        counts[axis] = spec.shape[axis] / spec.tile_shape[axis] +
                       (spec.shape[axis] % spec.tile_shape[axis] != 0);
      }
      required.boundary_entries = ArraySizeAdd(required.boundary_entries,
                                               ArraySizeAdd(counts[axis], 1));
    }
    const auto tiles = ArrayProduct(counts);
    const auto ranks = static_cast<std::size_t>(context.Size());
    const auto process = static_cast<std::size_t>(context.Rank());
    const auto local = spec.distribution == NDArrayDistribution::kReplicated
                           ? tiles
                           : tiles / ranks + (process < tiles % ranks);
    required.offset_entries = ArraySizeAdd(local, 1);
    const auto begin =
        tiles / ranks * process + std::min(process, tiles % ranks);
    for (std::size_t i = 0; i < local; ++i) {
      auto tile = spec.distribution == NDArrayDistribution::kCyclic
                      ? i * ranks + process
                  : spec.distribution == NDArrayDistribution::kBlock ? begin + i
                                                                     : i;
      std::size_t elements = 1;
      for (std::size_t axis = rank; axis-- > 0;) {
        const auto coordinate = tile % counts[axis];
        tile /= counts[axis];
        const auto boundaries = spec.boundaries[axis];
        const auto extent =
            boundaries.empty()
                ? std::min(
                      spec.tile_shape[axis],
                      spec.shape[axis] - coordinate * spec.tile_shape[axis])
                : boundaries[coordinate + 1] - boundaries[coordinate];
        elements = ArrayMultiply(elements, extent);
      }
      required.elements = ArraySizeAdd(required.elements, elements);
    }
    required.bytes = ArrayMultiply(required.elements, sizeof(T));
    (void)ArrayMultiply(
        ArraySizeAdd(required.boundary_entries, required.offset_entries),
        sizeof(std::size_t));
    return required;
  }
  // Collective. Only local tile payload and local offset metadata are
  // allocated.
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec,
                 std::size_t local_byte_limit = kMaxAllocation)
      : NDArrayStorage(context, allocator, spec, {}, false, local_byte_limit) {}
  // Borrow existing live T objects. Caller storage must outlive this owner,
  // every lease/plan, and any open MPI window.
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec, std::span<T> payload,
                 std::size_t local_byte_limit = kMaxAllocation)
      : NDArrayStorage(context, allocator, spec, payload, true,
                       local_byte_limit) {}

 private:
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec, std::span<T> payload,
                 bool borrowed, std::size_t local_byte_limit)
      : context_(context),
        resource_(allocator),
        boundaries_(&resource_),
        offsets_(&resource_),
        shape_(spec.shape),
        distribution_(spec.distribution) {
    context.MatchWords(std::array<std::uint64_t, 4>{
        static_cast<std::uint64_t>(NDArrayOperation::kCreate), rank,
        ArrayMpiTypeTag<T>(), static_cast<std::uint64_t>(distribution_)});
    NDArrayStorageRequirements required;
    context.Validate([&] {
      required = Query(context, spec);
      ArrayRequire(required.bytes <= local_byte_limit,
                   ArrayErrorCode::kWorkspace);
      boundaries_.reserve(required.boundary_entries);
      PrepareBoundaries(spec);
    });
    context.Match(shape_, static_cast<int>(ArrayMpiTypeTag<T>()), 0);
    context.Match(tile_counts_, 0, 0);
    context.Match(boundaries_, 0, 0);
    context.Validate([&] {
      const auto processes = static_cast<std::size_t>(context.Size());
      const auto process = static_cast<std::size_t>(context.Rank());
      const auto quotient = tiles_ / processes, remainder = tiles_ % processes;
      local_begin_ = quotient * process + std::min(process, remainder);
      local_tiles_ = distribution_ == NDArrayDistribution::kReplicated
                         ? tiles_
                         : quotient + (process < remainder);
      offsets_.reserve(ArraySizeAdd(local_tiles_, 1));
      offsets_.push_back(0);
      for (std::size_t i = 0; i < local_tiles_; ++i) {
        offsets_.push_back(ArraySizeAdd(
            offsets_.back(), ArrayProduct(TileShape(LocalTileId(i)))));
      }
      ArrayRequire(
          ArrayMultiply(offsets_.back(), sizeof(T)) <= local_byte_limit,
          ArrayErrorCode::kWorkspace);
      if (borrowed) {
        ArrayRequire(payload.size() >= required.elements &&
                         (!required.elements ||
                          reinterpret_cast<std::uintptr_t>(payload.data()) %
                                  required.alignment ==
                              0),
                     ArrayErrorCode::kWorkspace);
        data_ = payload.first(required.elements);
        ArrayRequire(
            !ArrayRangesOverlap(data_.data(), data_.size_bytes(), this,
                                sizeof(*this)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(), &context_,
                                    sizeof(context_)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(),
                                    boundaries_.data(),
                                    boundaries_.size() * sizeof(std::size_t)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(),
                                    offsets_.data(),
                                    offsets_.size() * sizeof(std::size_t)),
            ArrayErrorCode::kAliasing);
      } else {
        auto memory = Buffer<T>::CreateForOverwrite(allocator, offsets_.back());
        ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
        owner_ = std::move(memory).Value();
        data_ = owner_.Span();
      }
    });
    identity_ = context.NewIdentity();
    context.RetainResource();
  }

 public:
  NDArrayStorage(const NDArrayStorage&) = delete;
  NDArrayStorage& operator=(const NDArrayStorage&) = delete;
  ~NDArrayStorage() {
    if (remote_open_ || borrows_.load(std::memory_order_relaxed)) {
      std::terminate();
    }
    context_.ReleaseResource();
  }
  NDArray<T, rank> Handle() {
    return NDArray<T, rank>(this);
  }
  NDArray<const T, rank> Handle() const {
    return NDArray<const T, rank>(this);
  }
  ExecutionContext& Context() const noexcept {
    return context_;
  }
  std::uint64_t Identity() const noexcept {
    return identity_;
  }
  const std::array<std::size_t, rank>& Shape() const noexcept {
    return shape_;
  }
  const std::array<std::size_t, rank>& TileCounts() const noexcept {
    return tile_counts_;
  }
  NDArrayDistribution Distribution() const noexcept {
    return distribution_;
  }
  std::span<const std::size_t> Boundaries(std::size_t axis) const {
    ArrayRequire(axis < rank, ArrayErrorCode::kBounds);
    return std::span(boundaries_)
        .subspan(axis_offsets_[axis],
                 axis_offsets_[axis + 1] - axis_offsets_[axis]);
  }
  std::size_t TileCount() const noexcept {
    return tiles_;
  }
  std::size_t LocalTileCount() const noexcept {
    return local_tiles_;
  }
  std::size_t TileCountForRank(int process) const {
    ArrayRequire(process >= 0 && process < context_.Size(),
                 ArrayErrorCode::kBounds);
    const auto ranks = static_cast<std::size_t>(context_.Size());
    return distribution_ == NDArrayDistribution::kReplicated
               ? tiles_
               : tiles_ / ranks +
                     (static_cast<std::size_t>(process) < tiles_ % ranks);
  }
  std::size_t TileIdForRank(std::size_t local, int process) const {
    ArrayRequire(local < TileCountForRank(process), ArrayErrorCode::kBounds);
    const auto ranks = static_cast<std::size_t>(context_.Size());
    const auto owner = static_cast<std::size_t>(process);
    return distribution_ == NDArrayDistribution::kCyclic ? local * ranks + owner
           : distribution_ == NDArrayDistribution::kBlock
               ? (tiles_ / ranks) * owner + std::min(owner, tiles_ % ranks) +
                     local
               : local;
  }
  std::size_t LocalBytes() const noexcept {
    return data_.size_bytes();
  }
  std::span<const T> LocalStorage() const noexcept {
    return data_;
  }
  void OpenRemoteAccess() const {
    RemoteEntry(NDArrayOperation::kOpenRemote);
    context_.Require(!remote_open_, ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    if (context_.Size() > 1) {
      context_.Validate([&] {
        ArrayRequire(
            data_.size_bytes() <=
                static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max()),
            ArrayErrorCode::kOverflow);
      });
      context_.CheckTransport(MPI_Win_create(
          data_.data(), static_cast<MPI_Aint>(data_.size_bytes()), sizeof(T),
          MPI_INFO_NULL, context_.Communicator(), &window_));
      context_.CheckTransport(
          MPI_Win_set_errhandler(window_, MPI_ERRORS_RETURN));
      context_.CheckTransport(MPI_Win_lock_all(0, window_));
    }
#endif
    remote_open_ = true;
    Sync();
  }
  void CloseRemoteAccess() const {
    RemoteEntry(NDArrayOperation::kCloseRemote);
    context_.Require(remote_open_, ArrayErrorCode::kBackend);
    Sync();
#if defined(AUTOQC_USE_MPI)
    if (window_ != MPI_WIN_NULL) {
      context_.CheckTransport(MPI_Win_unlock_all(window_));
      context_.CheckTransport(MPI_Win_free(&window_));
    }
#endif
    remote_open_ = false;
  }
  // Publish local writes, join completed origin transfers, then acquire remote
  // writes. Call between local kernels and remote access, never concurrently.
  void Sync() const {
    RemoteEntry(NDArrayOperation::kSync);
    context_.Require(remote_open_, ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    if (window_ != MPI_WIN_NULL) {
      context_.CheckTransport(MPI_Win_flush_all(window_));
      context_.CheckTransport(MPI_Win_sync(window_));
      context_.CheckTransport(MPI_Barrier(context_.Communicator()));
      context_.CheckTransport(MPI_Win_sync(window_));
    }
#endif
  }

  template <bool read, class U, std::size_t local_rank>
  void Transfer(std::span<const std::size_t> origin,
                NDArray<U, local_rank> local, std::span<T> workspace,
                bool conjugated) const {
    static_assert(std::is_same_v<std::remove_const_t<U>, T>);
    context_.CheckThread();
    ArrayRequire(remote_open_ && !local.IsDistributed(),
                 ArrayErrorCode::kBackend);
    ArrayRequire(origin.size() == rank && local.Rank() == rank);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      ArrayRequire(origin[axis] <= shape_[axis] &&
                       local.shape()[axis] <= shape_[axis] - origin[axis],
                   ArrayErrorCode::kBounds);
    }
    if constexpr (read) {
      ArrayRequire(local.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    }
    ArrayCheckScratch(workspace, local);
    const std::array control{
        std::as_bytes(origin), std::as_bytes(std::span(boundaries_)),
        std::as_bytes(std::span(offsets_)), std::as_bytes(std::span(this, 1)),
        std::as_bytes(std::span(&context_, 1))};
    for (const auto region : control) {
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                       region.data(), region.size()) &&
                       !ArrayRangesOverlap(local.StorageBegin(),
                                           local.MaxStorageSpan() * sizeof(T),
                                           region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
    ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                     data_.data(), data_.size_bytes()) &&
                     !ArrayRangesOverlap(local.StorageBegin(),
                                         local.MaxStorageSpan() * sizeof(T),
                                         data_.data(), data_.size_bytes()),
                 ArrayErrorCode::kAliasing);
    if (!local.Size()) {
      return;
    }
    ArrayRequire(
        !workspace.empty() && context_.Policy().transfer_bytes >= sizeof(T),
        ArrayErrorCode::kWorkspace);
    for (int process = 0; process < context_.Size(); ++process) {
      if constexpr (read) {
        if (distribution_ == NDArrayDistribution::kReplicated && process != 0) {
          continue;
        }
      }
      std::size_t offset = 0;
      for (std::size_t i = 0; i < TileCountForRank(process); ++i) {
        const auto tile = TileIdForRank(i, process);
        const auto tile_origin = TileOrigin(tile), tile_shape = TileShape(tile);
        std::array<std::size_t, rank> begin{}, extent{}, index{};
        for (std::size_t axis = 0; axis < rank; ++axis) {
          begin[axis] = std::max(origin[axis], tile_origin[axis]);
          const auto end = std::min(origin[axis] + local.shape()[axis],
                                    tile_origin[axis] + tile_shape[axis]);
          extent[axis] = end > begin[axis] ? end - begin[axis] : 0;
        }
        const auto elements = ArrayProduct(extent);
        for (std::size_t first = 0; first < elements;) {
          auto linear = first;
          std::size_t remote = 0;
          for (std::size_t axis = rank; axis-- > 0;) {
            index[axis] = begin[axis] + linear % extent[axis];
            linear /= extent[axis];
          }
          for (std::size_t axis = 0; axis < rank; ++axis) {
            remote =
                remote * tile_shape[axis] + index[axis] - tile_origin[axis];
            index[axis] -= origin[axis];
          }
          const auto width = std::min(
              {workspace.size(), context_.Policy().transfer_bytes / sizeof(T),
               extent.back() - first % extent.back(),
               static_cast<std::size_t>(std::numeric_limits<int>::max())});
          const auto position = local.Offset(index);
          if constexpr (!read) {
            for (std::size_t j = 0; j < width; ++j) {
              workspace[j] =
                  local.Read(position + static_cast<std::ptrdiff_t>(j) *
                                            local.strides().back());
            }
          }
#if defined(AUTOQC_USE_MPI)
          if (window_ != MPI_WIN_NULL) {
            const auto displacement = static_cast<MPI_Aint>(offset + remote);
            const int count = static_cast<int>(width);
            if constexpr (read) {
              context_.CheckTransport(
                  MPI_Get(workspace.data(), count, ArrayMpiType<T>(), process,
                          displacement, count, ArrayMpiType<T>(), window_));
            } else {
              context_.CheckTransport(
                  MPI_Put(workspace.data(), count, ArrayMpiType<T>(), process,
                          displacement, count, ArrayMpiType<T>(), window_));
            }
            context_.CheckTransport(MPI_Win_flush(process, window_));
          } else
#endif
          {
            if constexpr (read) {
              std::copy_n(data_.data() + offset + remote, width,
                          workspace.data());
            } else {
              std::copy_n(workspace.data(), width,
                          data_.data() + offset + remote);
            }
          }
          if constexpr (read) {
            for (std::size_t j = 0; j < width; ++j) {
              local.data()[position + static_cast<std::ptrdiff_t>(j) *
                                          local.strides().back()] =
                  conjugated ? ArrayConjugate(workspace[j]) : workspace[j];
            }
          }
          first += width;
        }
        offset += ArrayProduct(tile_shape);
      }
    }
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArrayMultiply(ArraySizeAdd(boundaries_.capacity(), offsets_.capacity()),
                      sizeof(std::size_t)));
  }
  std::size_t LocalTileId(std::size_t local) const {
    ArrayRequire(local < local_tiles_, ArrayErrorCode::kBounds);
    return distribution_ == NDArrayDistribution::kCyclic
               ? local * static_cast<std::size_t>(context_.Size()) +
                     static_cast<std::size_t>(context_.Rank())
           : distribution_ == NDArrayDistribution::kBlock ? local_begin_ + local
                                                          : local;
  }
  int Owner(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    if (distribution_ == NDArrayDistribution::kReplicated) {
      return 0;
    }
    if (distribution_ == NDArrayDistribution::kCyclic) {
      return static_cast<int>(tile % static_cast<std::size_t>(context_.Size()));
    }
    const auto processes = static_cast<std::size_t>(context_.Size());
    const auto quotient = tiles_ / processes, remainder = tiles_ % processes;
    if (quotient == 0) {
      return static_cast<int>(tile);
    }
    const auto high = quotient * remainder + remainder;
    return static_cast<int>(tile < high ? tile / (quotient + 1)
                                        : remainder + (tile - high) / quotient);
  }
  bool IsLocal(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    return distribution_ == NDArrayDistribution::kReplicated ||
           Owner(tile) == context_.Rank();
  }
  std::array<std::size_t, rank> Coordinates(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    std::array<std::size_t, rank> result{};
    for (std::size_t axis = rank; axis > 0; --axis) {
      result[axis - 1] = tile % tile_counts_[axis - 1];
      tile /= tile_counts_[axis - 1];
    }
    return result;
  }
  std::size_t TileId(const std::array<std::size_t, rank>& coordinates) const {
    std::size_t tile = 0;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      ArrayRequire(coordinates[axis] < tile_counts_[axis],
                   ArrayErrorCode::kBounds);
      tile = tile * tile_counts_[axis] + coordinates[axis];
    }
    return tile;
  }
  std::array<std::size_t, rank> TileOrigin(std::size_t tile) const {
    auto coordinates = Coordinates(tile);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      coordinates[axis] = Boundaries(axis)[coordinates[axis]];
    }
    return coordinates;
  }
  std::array<std::size_t, rank> TileShape(std::size_t tile) const {
    auto coordinates = Coordinates(tile);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto boundaries = Boundaries(axis);
      const auto index = coordinates[axis];
      coordinates[axis] = boundaries[index + 1] - boundaries[index];
    }
    return coordinates;
  }
  void RetainBorrow() const noexcept {
    if (borrows_.fetch_add(1, std::memory_order_relaxed) ==
        std::numeric_limits<std::size_t>::max()) {
      std::terminate();
    }
  }
  void ReleaseBorrow() const noexcept {
    if (!borrows_.fetch_sub(1, std::memory_order_relaxed)) {
      std::terminate();
    }
  }

 private:
  template <class, std::size_t>
  friend class TileLease;
  void RemoteEntry(NDArrayOperation operation) const {
    context_.MatchWords(
        std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(operation),
                                     identity_, rank, ArrayMpiTypeTag<T>()});
  }
  std::pair<std::size_t, std::size_t> LocalRange(std::size_t tile) const {
    ArrayRequire(tile < tiles_ && IsLocal(tile), ArrayErrorCode::kBounds);
    const auto local = distribution_ == NDArrayDistribution::kCyclic
                           ? tile / static_cast<std::size_t>(context_.Size())
                       : distribution_ == NDArrayDistribution::kBlock
                           ? tile - local_begin_
                           : tile;
    return {offsets_[local], offsets_[local + 1] - offsets_[local]};
  }
  NDArray<const T, rank> ReadView(std::size_t tile, bool conjugated) const {
    const auto [start, count] = LocalRange(tile);
    const auto shape = TileShape(tile);
    const NDArray<const T, rank> view(data_.subspan(start, count), shape);
    return conjugated ? view.Conjugate() : view;
  }
  NDArray<T, rank> WriteView(std::size_t tile) {
    const auto [start, count] = LocalRange(tile);
    return NDArray<T, rank>(data_.subspan(start, count), TileShape(tile));
  }
  void PrepareBoundaries(const NDArraySpec<rank>& spec) {
    ArrayRequire(distribution_ <= NDArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    (void)ArrayProduct(shape_);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      axis_offsets_[axis] = boundaries_.size();
      auto supplied = spec.boundaries[axis];
      if (!supplied.empty()) {
        ArrayRequire(supplied.front() == 0 && supplied.back() == shape_[axis]);
        for (std::size_t i = 1; i < supplied.size(); ++i) {
          ArrayRequire(supplied[i] > supplied[i - 1]);
        }
        boundaries_.insert(boundaries_.end(), supplied.begin(), supplied.end());
      } else {
        ArrayRequire(spec.tile_shape[axis] != 0, ArrayErrorCode::kShape);
        boundaries_.push_back(0);
        for (std::size_t base = 0; base < shape_[axis];) {
          base += std::min(spec.tile_shape[axis], shape_[axis] - base);
          boundaries_.push_back(base);
        }
      }
      tile_counts_[axis] = boundaries_.size() - axis_offsets_[axis] - 1;
    }
    axis_offsets_[rank] = boundaries_.size();
    tiles_ = ArrayProduct(tile_counts_);
  }
  ExecutionContext& context_;
  PmrResource resource_;
  std::pmr::vector<std::size_t> boundaries_, offsets_;
  Buffer<T> owner_;
  std::span<T> data_;
  std::array<std::size_t, rank> shape_, tile_counts_{};
  std::array<std::size_t, rank + 1> axis_offsets_{};
  NDArrayDistribution distribution_;
  std::size_t tiles_ = 0, local_tiles_ = 0, local_begin_ = 0;
  std::uint64_t identity_ = 0;
  mutable std::atomic<std::size_t> borrows_{0};
  mutable bool remote_open_ = false;
#if defined(AUTOQC_USE_MPI)
  mutable MPI_Win window_ = MPI_WIN_NULL;
#endif
};

template <class T, std::size_t r>
NDArray<T, r>::NDArray(StoragePointer storage)
    : shape_(storage->Shape()),
      size_(ArrayProduct(shape_)),
      distributed_(storage) {
  (void)ArrayMultiply(size_, sizeof(T));
}
template <class T, std::size_t r>
const NDArrayStorage<typename NDArray<T, r>::ValueType, r>&
NDArray<T, r>::Descriptor() const {
  ArrayRequire(IsDistributed(), ArrayErrorCode::kLayout);
  return *distributed_;
}

template <class T, std::size_t rank>
class TileLease {
 public:
  TileLease(const TileLease&) = delete;
  TileLease& operator=(const TileLease&) = delete;
  ~TileLease() {
    storage_->ReleaseBorrow();
  }
  const NDArray<T, rank>& View() const noexcept {
    return view_;
  }

 private:
  friend class NDArray<T, rank>;
  TileLease(const NDArray<T, rank>& tensor, std::size_t tile)
      : storage_(tensor.distributed_), view_([&] {
          if constexpr (std::is_const_v<T>) {
            return storage_->ReadView(tile, tensor.conjugated_);
          } else {
            return storage_->WriteView(tile);
          }
        }()) {
    storage_->RetainBorrow();
  }
  typename NDArray<T, rank>::StoragePointer storage_;
  NDArray<T, rank> view_;
};

template <class T, std::size_t r>
TileLease<T, r> NDArray<T, r>::LocalTile(std::size_t tile) const {
  (void)Descriptor();
  return TileLease<T, r>(*this, tile);
}
template <class T, std::size_t r>
void NDArray<T, r>::OpenRemoteAccess() const {
  Descriptor().OpenRemoteAccess();
}
template <class T, std::size_t r>
void NDArray<T, r>::CloseRemoteAccess() const {
  Descriptor().CloseRemoteAccess();
}
template <class T, std::size_t r>
void NDArray<T, r>::Sync() const {
  Descriptor().Sync();
}
template <class T, std::size_t r>
template <std::size_t output_rank>
void NDArray<T, r>::GetInto(std::span<const std::size_t> origin,
                            NDArray<ValueType, output_rank> output,
                            std::span<ValueType> workspace) const {
  Descriptor().template Transfer<true>(origin, output, workspace, conjugated_);
}
template <class T, std::size_t r>
template <class U, std::size_t input_rank>
void NDArray<T, r>::PutFrom(std::span<const std::size_t> origin,
                            NDArray<U, input_rank> input,
                            std::span<ValueType> workspace) const
  requires(!std::is_const_v<T>)
{
  Descriptor().template Transfer<false>(origin, input, workspace, false);
}

template <class T, std::size_t rank>
static void NDArrayBegin(ExecutionContext& context, NDArrayOperation operation,
                         NDArray<T, rank> tensor) {
  context.MatchWords(
      std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(operation), rank,
                                   ArrayMpiTypeTag<std::remove_const_t<T>>()});
  context.Validate([&] {
    ArrayRequire(
        tensor.IsDistributed() && &tensor.Descriptor().Context() == &context,
        ArrayErrorCode::kBackend);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      tensor.Descriptor().Identity(), tensor.IsConjugated()});
}
template <class T, std::size_t rank>
static void NDArrayMatchLayout(
    NDArray<T, rank> input, NDArray<const std::remove_const_t<T>, rank> other) {
  ArrayRequire(std::ranges::equal(input.Descriptor().Shape(),
                                  other.Descriptor().Shape()));
  ArrayRequire(input.Descriptor().Distribution() ==
               other.Descriptor().Distribution());
  for (std::size_t axis = 0; axis < rank; ++axis) {
    ArrayRequire(std::ranges::equal(input.Descriptor().Boundaries(axis),
                                    other.Descriptor().Boundaries(axis)));
  }
}
template <class T, std::size_t rank, class F>
void MapTiles(ExecutionContext& context, NDArray<T, rank> tensor,
              F&& function) {
  NDArrayBegin(context, NDArrayOperation::kMap, tensor);
  context.Execute(tensor.Descriptor().LocalTileCount(),
                  [&](std::size_t local, WorkerContext& worker) {
                    const auto tile = tensor.Descriptor().LocalTileId(local);
                    auto lease = tensor.LocalTile(tile);
                    function(tensor.Descriptor().TileOrigin(tile), lease.View(),
                             worker);
                  });
}
template <class T, std::size_t rank>
void Fill(ExecutionContext& context, NDArray<T, rank> output, T value)
  requires(!std::is_const_v<T>)
{
  NDArrayBegin(context, NDArrayOperation::kFill, output);
  context.MatchWords(NDArrayScalarWords(value));
  context.Execute(output.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                            WorkerContext&) {
    auto lease = output.LocalTile(output.Descriptor().LocalTileId(local));
    FillInto(lease.View(), value);
  });
}
template <class A, class T, std::size_t rank>
static void NDArrayCopyAxpy(ExecutionContext& context, NDArray<A, rank> source,
                            NDArray<T, rank> output, T alpha, bool copy) {
  static_assert(std::is_same_v<std::remove_const_t<A>, T>);
  NDArrayBegin(context,
               copy ? NDArrayOperation::kCopy : NDArrayOperation::kAxpy,
               output);
  context.Validate([&] {
    ArrayRequire(
        source.IsDistributed() && &source.Descriptor().Context() == &context,
        ArrayErrorCode::kBackend);
    NDArrayMatchLayout(output, source.AsConst());
    const auto from = source.Descriptor().LocalStorage();
    const auto to = output.Descriptor().LocalStorage();
    ArrayRequire(
        source.Descriptor().Identity() == output.Descriptor().Identity() ||
            !ArrayRangesOverlap(from.data(), from.size_bytes(), to.data(),
                                to.size_bytes()),
        ArrayErrorCode::kAliasing);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      source.Descriptor().Identity(), source.IsConjugated()});
  context.MatchWords(NDArrayScalarWords(alpha));
  context.Execute(output.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                            WorkerContext&) {
    const auto tile = output.Descriptor().LocalTileId(local);
    auto from = source.AsConst().LocalTile(tile);
    auto to = output.LocalTile(tile);
    for (std::size_t i = 0; i < to.View().Size(); ++i) {
      const auto value = from.View().Read(static_cast<std::ptrdiff_t>(i));
      auto& dest = to.View().data()[i];
      dest = copy ? value : dest + alpha * value;
    }
  });
}
template <class A, class T, std::size_t rank>
void Copy(ExecutionContext& context, NDArray<A, rank> source,
          NDArray<T, rank> output)
  requires(!std::is_const_v<T>)
{
  NDArrayCopyAxpy(context, source, output, T{1}, true);
}
template <class A, class T, std::size_t rank>
void Axpy(ExecutionContext& context, NDArray<A, rank> source,
          NDArray<T, rank> output, T alpha)
  requires(!std::is_const_v<T>)
{
  NDArrayCopyAxpy(context, source, output, alpha, false);
}
template <class T, std::size_t rank>
std::remove_const_t<T> Sum(ExecutionContext& context, NDArray<T, rank> tensor) {
  NDArrayBegin(context, NDArrayOperation::kSum, tensor);
  std::remove_const_t<T> result{};
  if (tensor.Descriptor().Distribution() != NDArrayDistribution::kReplicated ||
      context.Rank() == 0) {
    for (std::size_t tile = 0; tile < tensor.Descriptor().LocalTileCount();
         ++tile) {
      auto lease = tensor.LocalTile(tensor.Descriptor().LocalTileId(tile));
      for (std::size_t i = 0; i < lease.View().Size(); ++i) {
        result += lease.View().Read(static_cast<std::ptrdiff_t>(i));
      }
    }
  }
  return context.Sum(result);
}
template <class T, std::size_t rank>
ArrayReal<T> Norm(ExecutionContext& context, NDArray<T, rank> tensor) {
  NDArrayBegin(context, NDArrayOperation::kNorm, tensor);
  using Real = ArrayReal<T>;
  Real scale = 0;
  bool nan = false, infinite = false;
  const bool contributes =
      tensor.Descriptor().Distribution() != NDArrayDistribution::kReplicated ||
      context.Rank() == 0;
  const auto visit = [&](auto&& function) {
    if (contributes) {
      for (std::size_t tile = 0; tile < tensor.Descriptor().LocalTileCount();
           ++tile) {
        auto lease = tensor.LocalTile(tensor.Descriptor().LocalTileId(tile));
        for (std::size_t i = 0; i < lease.View().Size(); ++i) {
          function(std::abs(lease.View().Read(static_cast<std::ptrdiff_t>(i))));
        }
      }
    }
  };
  visit([&](Real value) {
    nan = nan || std::isnan(value);
    infinite = infinite || std::isinf(value);
    scale = std::max(scale, value);
  });
  if (context.Sum(static_cast<double>(nan)) != 0) {
    return std::numeric_limits<Real>::quiet_NaN();
  }
  if (context.Sum(static_cast<double>(infinite)) != 0) {
    return std::numeric_limits<Real>::infinity();
  }
  scale = context.Max(scale);
  if (scale == 0) {
    return 0;
  }
  Real squared = 0;
  visit([&](Real value) {
    const Real x = value / scale;
    squared += x * x;
  });
  return scale * std::sqrt(context.Sum(squared));
}

struct NDArrayGemmStats {
  std::size_t workspace_bytes = 0;
  std::uint64_t panels = 0, packed_bytes = 0;
  std::uint64_t compute_rounds = 0, local_panels = 0, local_gemm_calls = 0;
  std::size_t max_active_owners = 0;
  double packing_seconds = 0;
};
enum class NDArrayGemmSchedule : std::uint8_t {
  kAuto,
  kStreaming,
  kConcurrentOwners
};

template <class T>
struct NDArrayGemmWorkspace {
  std::span<T> left, right, staging_left, staging_right;
};
struct NDArrayGemmRequirements {
  std::array<std::size_t, 3> block{};
  std::size_t left = 0, right = 0, pairs = 1;
  std::size_t alignment = kDefaultAlignment;
  std::size_t Bytes() const {
    return ArrayMultiply(ArrayMultiply(ArraySizeAdd(left, right), pairs),
                         element_bytes);
  }
  std::size_t element_bytes = 0;
};

// Rank 2: ik,kj->ij. Rank 4: abij,ijcd->abcd. Physical tiles remain row-major;
// axis boundaries must match exactly. Inputs can be read-only/conjugated.
template <MpiArrayScalar T, std::size_t rank>
class NDArrayGemmPlan {
  static_assert(rank == 2 || rank == 4);
  static constexpr std::size_t kHalf = rank / 2;

 public:
  // Local query; Auto reports the two-pair upper bound on multiple ranks.
  template <class A, class B>
  static NDArrayGemmRequirements Query(
      ExecutionContext& context, NDArray<A, rank> a, NDArray<B, rank> b,
      NDArray<T, rank> c, std::array<std::size_t, 3> block = {64, 64, 64},
      NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    ArrayRequire(c.IsDistributed() && &c.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);

    ArrayRequire(schedule <= NDArrayGemmSchedule::kConcurrentOwners,
                 ArrayErrorCode::kLayout);
    ArrayRequire(context.Policy().transfer_bytes >= sizeof(T),
                 ArrayErrorCode::kWorkspace);
    ArrayRequire(a.IsDistributed() && b.IsDistributed() &&
                     &a.Descriptor().Context() == &context &&
                     &b.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);
    ArrayRequire(c.Descriptor().Identity() != a.Descriptor().Identity() &&
                     c.Descriptor().Identity() != b.Descriptor().Identity(),
                 ArrayErrorCode::kAliasing);
    const auto output = c.Descriptor().LocalStorage();
    for (const auto input :
         {a.Descriptor().LocalStorage(), b.Descriptor().LocalStorage()}) {
      ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                       input.data(), input.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    ArrayRequire(
        c.Descriptor().Distribution() != NDArrayDistribution::kReplicated,
        ArrayErrorCode::kLayout);
    for (std::size_t axis = 0; axis < kHalf; ++axis) {
      ArrayRequire(
          std::ranges::equal(a.Descriptor().Boundaries(axis),
                             c.Descriptor().Boundaries(axis)) &&
          std::ranges::equal(b.Descriptor().Boundaries(axis + kHalf),
                             c.Descriptor().Boundaries(axis + kHalf)) &&
          std::ranges::equal(a.Descriptor().Boundaries(axis + kHalf),
                             b.Descriptor().Boundaries(axis)));
    }
    for (auto extent : block) {
      ArrayRequire(extent > 0, ArrayErrorCode::kWorkspace);
    }
    block[0] = std::min(block[0], MaxExtent(c.Descriptor(), 0));
    block[1] = std::min(block[1], MaxExtent(c.Descriptor(), kHalf));
    block[2] = std::min(block[2], MaxExtent(a.Descriptor(), kHalf));
    ArrayRequire(
        MaxExtent(c.Descriptor(), kHalf) <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kOverflow);
    for (auto extent : block) {
      ArrayRequire(extent <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
    }
    const NDArrayGemmRequirements required{
        block,
        ArrayMultiply(block[0], block[2]),
        ArrayMultiply(block[2], block[1]),
        context.Size() > 1 && schedule != NDArrayGemmSchedule::kStreaming
            ? std::size_t{2}
            : std::size_t{1},
        kDefaultAlignment,
        sizeof(T)};
    (void)required.Bytes();
    return required;
  }
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  std::array<std::size_t, 3> block = {64, 64, 64},
                  std::size_t workspace_limit = kMaxAllocation,
                  NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto)
      : NDArrayGemmPlan(context, allocator, a, b, c, {}, false, block,
                        workspace_limit, schedule) {}
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  NDArrayGemmWorkspace<T> workspace,
                  std::array<std::size_t, 3> block = {64, 64, 64},
                  std::size_t workspace_limit = kMaxAllocation,
                  NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto)
      : NDArrayGemmPlan(context, allocator, a, b, c, workspace, true, block,
                        workspace_limit, schedule) {}

 private:
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  NDArrayGemmWorkspace<T> workspace, bool borrowed,
                  std::array<std::size_t, 3> block, std::size_t workspace_limit,
                  NDArrayGemmSchedule schedule)
      : context_(context),
        a_(a.AsConst()),
        b_(b.AsConst()),
        c_(c),
        block_(block) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    NDArrayBegin(context, NDArrayOperation::kPrepareGemm, c);
    context.Match(block, 0, 0);
    context.MatchWords(
        std::array<std::uint64_t, 1>{context.Policy().transfer_bytes});
    context.MatchWords(
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(schedule)});
    NDArrayGemmRequirements required;
    context.Validate([&] {
      required =
          Query(context, a_, b_, c_, block_, NDArrayGemmSchedule::kStreaming);
      ArrayRequire(schedule <= NDArrayGemmSchedule::kConcurrentOwners,
                   ArrayErrorCode::kLayout);
      block_ = required.block;
      stats_.workspace_bytes = required.Bytes();
      ArrayRequire(stats_.workspace_bytes <= workspace_limit,
                   ArrayErrorCode::kWorkspace);
    });
    const bool extra = context.Size() > 1;
    const bool fits =
        !extra ||
        (stats_.workspace_bytes <= workspace_limit / 2 &&
         (!borrowed || (workspace.staging_left.size() >= required.left &&
                        workspace.staging_right.size() >= required.right)));
    schedule_ = schedule == NDArrayGemmSchedule::kAuto
                    ? (extra && context.MaxCount(!fits) == 0
                           ? NDArrayGemmSchedule::kConcurrentOwners
                           : NDArrayGemmSchedule::kStreaming)
                    : schedule;
    context.Validate([&] {
      required.pairs =
          schedule_ == NDArrayGemmSchedule::kConcurrentOwners && extra ? 2 : 1;
      ArrayRequire(required.pairs == 1 || fits, ArrayErrorCode::kWorkspace);
      stats_.workspace_bytes = required.Bytes();
      std::array<std::span<T>, 4> spans{workspace.left, workspace.right,
                                        workspace.staging_left,
                                        workspace.staging_right};
      const std::array counts{required.left, required.right,
                              required.pairs == 2 ? required.left : 0,
                              required.pairs == 2 ? required.right : 0};
      for (std::size_t i = 0; i < spans.size(); ++i) {
        if (borrowed) {
          ArrayRequire(spans[i].size() >= counts[i],
                       ArrayErrorCode::kWorkspace);
          spans[i] = spans[i].first(counts[i]);
        } else {
          auto buffer = Buffer<T>::CreateForOverwrite(allocator, counts[i]);
          ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
          backing_[i] = std::move(buffer).Value();
          spans[i] = backing_[i].Span();
        }
        ArrayRequire(spans[i].empty() ||
                         reinterpret_cast<std::uintptr_t>(spans[i].data()) %
                                 required.alignment ==
                             0,
                     ArrayErrorCode::kWorkspace);
        for (std::size_t j = 0; j < i; ++j) {
          ArrayRequire(
              !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                  spans[j].data(), spans[j].size_bytes()),
              ArrayErrorCode::kAliasing);
        }
        for (const auto* owner :
             {&a_.Descriptor(), &b_.Descriptor(), &c_.Descriptor()}) {
          const auto payload = owner->LocalStorage();
          ArrayRequire(
              !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                  payload.data(), payload.size_bytes()),
              ArrayErrorCode::kAliasing);
        }
        ArrayRequire(
            !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(), this,
                                sizeof(*this)) &&
                !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                    &context_, sizeof(context_)),
            ArrayErrorCode::kAliasing);
      }
      workspace_ = {spans[0], spans[1], spans[2], spans[3]};
    });
    context.MatchWords(OperandWords());
    identity_ = context.NewIdentity();
    owners_ = {&a_.Descriptor(), &b_.Descriptor(), &c_.Descriptor()};
    for (const auto* owner : owners_) {
      owner->RetainBorrow();
    }
    context.RetainResource();
  }

 public:
  NDArrayGemmPlan(const NDArrayGemmPlan&) = delete;
  NDArrayGemmPlan& operator=(const NDArrayGemmPlan&) = delete;
  ~NDArrayGemmPlan() {
    for (const auto* owner : owners_) {
      owner->ReleaseBorrow();
    }
    context_.ReleaseResource();
  }
  const NDArrayGemmStats& Stats() const noexcept {
    return stats_;
  }
  NDArrayGemmSchedule Schedule() const noexcept {
    return schedule_;
  }
  NDArray<T, rank> Output() const noexcept {
    return c_;
  }
  std::array<std::uint64_t, 5> OperandWords() const {
    return {a_.Descriptor().Identity(), b_.Descriptor().Identity(),
            c_.Descriptor().Identity(), a_.IsConjugated(), b_.IsConjugated()};
  }
  std::uint64_t Identity() const noexcept {
    return identity_;
  }
  void Execute(T alpha = T{1}, T beta = T{}) {
    // Preparation freezes layouts and retains all owners; execution still
    // matches the exact plan, operands, conjugations and scalar bit patterns.
    const auto operands = OperandWords();
    const auto aw = NDArrayScalarWords(alpha), bw = NDArrayScalarWords(beta);
    context_.MatchWords(std::array<std::uint64_t, 13>{
        static_cast<std::uint64_t>(NDArrayOperation::kGemm), rank,
        ArrayMpiTypeTag<T>(), identity_, operands[0], operands[1], operands[2],
        operands[3], operands[4], aw[0], aw[1], bw[0], bw[1]});
    context_.Execute(c_.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                           WorkerContext&) {
      auto tile = c_.LocalTile(c_.Descriptor().LocalTileId(local));
      for (std::size_t i = 0; i < tile.View().Size(); ++i) {
        auto& value = tile.View().data()[i];
        if (beta == T{}) {
          value = T{};
        } else if (beta != T{1}) {
          value *= beta;
        }
      }
    });
    if (alpha == T{} || !block_[2]) {
      return;
    }
    std::size_t reductions = 1;
    for (std::size_t axis = kHalf; axis < rank; ++axis) {
      reductions =
          ArrayMultiply(reductions, a_.Descriptor().TileCounts()[axis]);
    }
    if (schedule_ == NDArrayGemmSchedule::kConcurrentOwners) {
      ExecuteConcurrent(alpha, reductions);
    } else {
      ExecuteStreaming(alpha, reductions);
    }
  }

 private:
  void ExecuteStreaming(T alpha, std::size_t reductions) {
    for (std::size_t output = 0; output < c_.Descriptor().TileCount();
         ++output) {
      const auto out_shape = c_.Descriptor().TileShape(output);
      const auto coords = c_.Descriptor().Coordinates(output);
      const auto m = GroupExtent(out_shape, 0),
                 n = GroupExtent(out_shape, kHalf);
      for (std::size_t first_m = 0; first_m < m; first_m += block_[0]) {
        const auto rows = std::min(block_[0], m - first_m);
        for (std::size_t first_n = 0; first_n < n; first_n += block_[1]) {
          const auto columns = std::min(block_[1], n - first_n);
          for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
            auto ai = coords, bi = coords;
            auto linear = reduction;
            for (std::size_t axis = rank; axis > kHalf; --axis) {
              ai[axis - 1] = linear % a_.Descriptor().TileCounts()[axis - 1];
              bi[axis - 1 - kHalf] = ai[axis - 1];
              linear /= a_.Descriptor().TileCounts()[axis - 1];
            }
            const auto at = a_.Descriptor().TileId(ai),
                       bt = b_.Descriptor().TileId(bi);
            const auto k = GroupExtent(a_.Descriptor().TileShape(at), kHalf);
            for (std::size_t first_k = 0; first_k < k; first_k += block_[2]) {
              const auto inner = std::min(block_[2], k - first_k);
              auto pa = workspace_.left.first(rows * inner);
              auto pb = workspace_.right.first(inner * columns);
              context_.Validate([&] {
                PackPanel(a_, at, first_m, rows, first_k, inner, pa);
                PackPanel(b_, bt, first_k, inner, first_n, columns, pb);
              });
              context_.Broadcast(pa, a_.Descriptor().Owner(at));
              context_.Broadcast(pb, b_.Descriptor().Owner(bt));
              const bool owner =
                  c_.Descriptor().Owner(output) == context_.Rank();
              ComputePanel(output, first_m, rows, first_n, columns, inner,
                           alpha, pa, pb, owner);
              stats_.max_active_owners = 1;
              ++stats_.panels;
            }
          }
        }
      }
    }
  }

  std::pair<std::size_t, std::size_t> InputTiles(std::size_t output,
                                                 std::size_t reduction) const {
    auto ai = c_.Descriptor().Coordinates(output), bi = ai;
    for (std::size_t axis = rank; axis > kHalf; --axis) {
      ai[axis - 1] = reduction % a_.Descriptor().TileCounts()[axis - 1];
      bi[axis - 1 - kHalf] = ai[axis - 1];
      reduction /= a_.Descriptor().TileCounts()[axis - 1];
    }
    return {a_.Descriptor().TileId(ai), b_.Descriptor().TileId(bi)};
  }
  // Keep this rank's panels while other owners reuse a single staging pair.
  // All ranks traverse the same owner/fragment order before concurrent compute.
  void ExecuteConcurrent(T alpha, std::size_t reductions) {
    const auto& output = c_.Descriptor();
    const auto rounds = output.TileCountForRank(0);
    const auto max_m = MaxExtent(output, 0), max_n = MaxExtent(output, kHalf);
    for (std::size_t round = 0; round < rounds; ++round) {
      for (std::size_t first_m = 0; first_m < max_m; first_m += block_[0]) {
        for (std::size_t first_n = 0; first_n < max_n; first_n += block_[1]) {
          for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
            const auto at = InputTiles(0, reduction).first;
            const auto k = GroupExtent(a_.Descriptor().TileShape(at), kHalf);
            for (std::size_t first_k = 0; first_k < k; first_k += block_[2]) {
              const auto inner = std::min(block_[2], k - first_k);
              std::size_t local_tile = 0, local_rows = 0, local_columns = 0;
              std::size_t active = 0;
              for (int process = 0; process < context_.Size(); ++process) {
                if (round >= output.TileCountForRank(process)) {
                  continue;
                }
                const auto tile = output.TileIdForRank(round, process);
                const auto shape = output.TileShape(tile);
                const auto m = GroupExtent(shape, 0),
                           n = GroupExtent(shape, kHalf);
                if (first_m >= m || first_n >= n) {
                  continue;
                }
                const auto rows = std::min(block_[0], m - first_m);
                const auto columns = std::min(block_[1], n - first_n);
                const bool owner = process == context_.Rank();
                auto pa = (owner ? workspace_.left : workspace_.staging_left)
                              .first(rows * inner);
                auto pb = (owner ? workspace_.right : workspace_.staging_right)
                              .first(inner * columns);
                const auto [left, right] = InputTiles(tile, reduction);
                context_.Validate([&] {
                  PackPanel(a_, left, first_m, rows, first_k, inner, pa);
                  PackPanel(b_, right, first_k, inner, first_n, columns, pb);
                });
                context_.Broadcast(pa, a_.Descriptor().Owner(left));
                context_.Broadcast(pb, b_.Descriptor().Owner(right));
                ++stats_.panels;
                ++active;
                if (owner) {
                  local_tile = tile;
                  local_rows = rows;
                  local_columns = columns;
                }
              }
              if (active) {
                stats_.max_active_owners =
                    std::max(stats_.max_active_owners, active);
                ComputePanel(local_tile, first_m, local_rows, first_n,
                             local_columns, inner, alpha,
                             workspace_.left.first(local_rows * inner),
                             workspace_.right.first(inner * local_columns),
                             local_rows != 0 && local_columns != 0);
              }
            }
          }
        }
      }
    }
  }
  void ComputePanel(std::size_t output, std::size_t first_m, std::size_t rows,
                    std::size_t first_n, std::size_t columns, std::size_t inner,
                    T alpha, std::span<T> pa, std::span<T> pb, bool owner) {
    const bool outer = context_.Policy().mode == ExecutionMode::kOuterParallel;
    const auto tasks =
        outer
            ? std::min(rows,
                       static_cast<std::size_t>(context_.Policy().max_threads))
            : std::size_t{1};
    context_.Execute(owner ? tasks : 0, [&](std::size_t task, WorkerContext&) {
      auto tile = c_.LocalTile(output);
      const auto shape = c_.Descriptor().TileShape(output);
      const auto n = GroupExtent(shape, kHalf);
      const auto row = (rows / tasks) * task + std::min(task, rows % tasks);
      const auto count = rows / tasks + (task < rows % tasks);
      auto* dest = tile.View().data() + (first_m + row) * n + first_n;
      ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, count,
                            columns, inner, alpha, pa.data() + row * inner,
                            inner, pb.data(), columns, T{1}, dest, n),
                   ArrayErrorCode::kOverflow);
    });
    ++stats_.compute_rounds;
    stats_.local_panels += owner;
    stats_.local_gemm_calls += owner ? tasks : 0;
  }
  static std::size_t GroupExtent(const std::array<std::size_t, rank>& shape,
                                 std::size_t first) {
    return ArrayProduct(std::span(shape).subspan(first, kHalf));
  }
  static std::size_t MaxExtent(const NDArrayStorage<T, rank>& tensor,
                               std::size_t first) {
    std::size_t result = 1;
    for (std::size_t axis = first; axis < first + kHalf; ++axis) {
      const auto boundaries = tensor.Boundaries(axis);
      std::size_t extent = 0;
      for (std::size_t i = 1; i < boundaries.size(); ++i) {
        extent = std::max(extent, boundaries[i] - boundaries[i - 1]);
      }
      result = ArrayMultiply(result, extent);
    }
    return result;
  }
  void PackPanel(NDArray<const T, rank> source, std::size_t tile,
                 std::size_t row, std::size_t rows, std::size_t column,
                 std::size_t columns, std::span<T> buffer) {
    if (source.Descriptor().Owner(tile) == context_.Rank()) {
      const auto start = std::chrono::steady_clock::now();
      auto lease = source.LocalTile(tile);
      const auto shape = source.Descriptor().TileShape(tile);
      // Prepared panels are disjoint; each physical tile is row-major even
      // for rank4. Copy contiguous rows without rebuilding sliced descriptors.
      const auto stride = GroupExtent(shape, kHalf);
      const auto* data = lease.View().data();
      const bool dense = columns == stride;
      const auto count = dense ? rows * columns : columns;
      for (std::size_t i = 0; i < (dense ? 1 : rows); ++i) {
        const auto* from = data + (row + i) * stride + column;
        auto* to = buffer.data() + i * columns;
        if (source.IsConjugated() && !std::is_arithmetic_v<T>) {
          std::transform(from, from + count, to,
                         [](T value) { return ArrayConjugate(value); });
        } else {
          std::copy_n(from, count, to);
        }
      }
      stats_.packed_bytes += buffer.size_bytes();
      stats_.packing_seconds += std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
    }
  }
  ExecutionContext& context_;
  NDArray<const T, rank> a_, b_;
  NDArray<T, rank> c_;
  std::array<std::size_t, 3> block_;
  std::array<Buffer<T>, 4> backing_;
  NDArrayGemmWorkspace<T> workspace_;
  NDArrayGemmSchedule schedule_ = NDArrayGemmSchedule::kStreaming;
  std::uint64_t identity_ = 0;
  NDArrayGemmStats stats_;
  std::array<const NDArrayStorage<T, rank>*, 3> owners_{};
};

template <MpiArrayScalar T, std::size_t rank>
struct NDArrayPhase {
  enum class Kind : std::uint8_t { kFill, kCopy, kAxpy, kGemm };
  Kind kind;
  NDArray<T, rank> output;
  NDArray<const T, rank> input;
  NDArrayGemmPlan<T, rank>* gemm = nullptr;
  T alpha{}, beta{};
  static NDArrayPhase Fill(NDArray<T, rank> output, T value) {
    return {Kind::kFill, output, {}, nullptr, value, T{}};
  }
  template <class A>
  static NDArrayPhase Copy(NDArray<A, rank> source, NDArray<T, rank> output) {
    return {Kind::kCopy, output, source.AsConst(), nullptr, T{1}, T{}};
  }
  template <class A>
  static NDArrayPhase Axpy(NDArray<A, rank> source, NDArray<T, rank> output,
                           T alpha) {
    return {Kind::kAxpy, output, source.AsConst(), nullptr, alpha, T{1}};
  }
  static NDArrayPhase Gemm(NDArrayGemmPlan<T, rank>& plan, T alpha = T{1},
                           T beta = T{}) {
    return {Kind::kGemm, plan.Output(), {}, &plan, alpha, beta};
  }
};

// Finite synchronous builtin operations; no closure serialization or task DAG.
// Tensor owners and referenced GEMM plans must outlive this borrowed plan.
template <MpiArrayScalar T, std::size_t rank, std::size_t phases>
class PhasePlan {
 public:
  PhasePlan(ExecutionContext& context,
            const std::array<NDArrayPhase<T, rank>, phases>& operations)
      : context_(context), operations_(operations) {
    Match();
    context_.RetainResource();
    for (const auto& owners : owners_) {
      for (const auto* owner : owners) {
        if (owner) {
          owner->RetainBorrow();
        }
      }
    }
  }
  PhasePlan(const PhasePlan&) = delete;
  PhasePlan& operator=(const PhasePlan&) = delete;
  ~PhasePlan() {
    // Match validated these descriptors; accessing unchecked cached pointers
    // keeps destruction local and non-throwing.
    for (const auto& owners : owners_) {
      for (const auto* owner : owners) {
        if (owner) {
          owner->ReleaseBorrow();
        }
      }
    }
    context_.ReleaseResource();
  }
  void Execute() {
    Match();
    for (const auto& operation : operations_) {
      using Kind = typename NDArrayPhase<T, rank>::Kind;
      switch (operation.kind) {
        case Kind::kFill:
          autoqc::Fill(context_, operation.output, operation.alpha);
          break;
        case Kind::kCopy:
          autoqc::Copy(context_, operation.input, operation.output);
          break;
        case Kind::kAxpy:
          autoqc::Axpy(context_, operation.input, operation.output,
                       operation.alpha);
          break;
        case Kind::kGemm:
          operation.gemm->Execute(operation.alpha, operation.beta);
          break;
      }
    }
  }

 private:
  void Match() {
    context_.MatchWords(std::array<std::uint64_t, 4>{
        static_cast<std::uint64_t>(NDArrayOperation::kPhases), phases, rank,
        ArrayMpiTypeTag<T>()});
    context_.Validate([&] {
      using Kind = typename NDArrayPhase<T, rank>::Kind;
      for (std::size_t i = 0; i < phases; ++i) {
        const auto& op = operations_[i];
        ArrayRequire(op.kind <= Kind::kGemm && op.output.IsDistributed() &&
                         &op.output.Descriptor().Context() == &context_,
                     ArrayErrorCode::kBackend);
        owners_[i][0] = &op.output.Descriptor();
        ArrayRequire(op.kind == Kind::kGemm || !op.gemm,
                     ArrayErrorCode::kBackend);
        ArrayRequire(op.kind == Kind::kCopy || op.kind == Kind::kAxpy ||
                         !op.input.IsDistributed(),
                     ArrayErrorCode::kBackend);
        if (op.kind == Kind::kCopy || op.kind == Kind::kAxpy) {
          ArrayRequire(op.input.IsDistributed() &&
                           &op.input.Descriptor().Context() == &context_,
                       ArrayErrorCode::kBackend);
          NDArrayMatchLayout(op.output, op.input);
          owners_[i][1] = &op.input.Descriptor();
        } else if (op.kind == Kind::kGemm) {
          ArrayRequire(
              op.gemm &&
                  &op.gemm->Output().Descriptor().Context() == &context_ &&
                  op.gemm->Output().Descriptor().Identity() ==
                      op.output.Descriptor().Identity(),
              ArrayErrorCode::kBackend);
        }
      }
    });
    for (const auto& op : operations_) {
      context_.MatchWords(std::array<std::uint64_t, 5>{
          static_cast<std::uint64_t>(op.kind),
          op.output.Descriptor().Identity(),
          op.input.IsDistributed() ? op.input.Descriptor().Identity() : 0,
          op.gemm ? op.gemm->Identity() : 0, op.input.IsConjugated()});
      context_.MatchWords(NDArrayScalarWords(op.alpha));
      context_.MatchWords(NDArrayScalarWords(op.beta));
    }
  }
  ExecutionContext& context_;
  std::array<NDArrayPhase<T, rank>, phases> operations_;
  std::array<std::array<const NDArrayStorage<T, rank>*, 2>, phases> owners_{};
};

}  // namespace autoqc
#endif  // AUTOQC_NDARRAY_HPP
