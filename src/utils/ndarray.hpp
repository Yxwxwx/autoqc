// Adapted from wick_qc/src/backend/ndarray.hpp (Apache-2.0).
// Changes: borrowed data/metadata, checked arithmetic, explicit
// outputs/resources. Original license: docs/wick_qc.LICENSE; migration
// snapshot: tmp/ndarray-migration.
#ifndef AUTOQC_NDARRAY_HPP
#define AUTOQC_NDARRAY_HPP

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/simd.hpp"
#include "utils/threading.hpp"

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
  return value < 0 ? as<std::size_t>(-(value + 1)) + 1 : as<std::size_t>(value);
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
    strides[axis] = as<std::ptrdiff_t>(current);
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

// std::complex guarantees interleaved real/imaginary storage, also for arrays.
template <class T>
  requires(std::same_as<T, double> || std::same_as<T, std::complex<double>>)
inline std::span<double> ArrayRealStorage(std::span<T> values) {
  if constexpr (std::same_as<T, double>) {
    return values;
  } else {
    return {reinterpret_cast<double*>(values.data()),
            ArrayMultiply(values.size(), 2)};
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
      return {0, 1, as<std::size_t>(extent)};
    }
    if (kind != Kind::kRange || step == 0 ||
        step == std::numeric_limits<std::ptrdiff_t>::min()) {
      throw ArrayError(ArrayErrorCode::kBounds);
    }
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
    first = std::clamp(first, as<std::ptrdiff_t>(low), high);
    last = std::clamp(last, as<std::ptrdiff_t>(low), high);
    const auto length =
        step > 0 ? (first < last ? (last - first - 1) / step + 1 : 0)
                 : (first > last ? (first - last - 1) / -step + 1 : 0);
    return {first, step, as<std::size_t>(length)};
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

// A borrowed local view; it never owns payload or performs communication.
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
        conjugated_(other.conjugated_) {}
  constexpr NDArray Rebind(std::span<T> storage, std::size_t origin = 0) const {
    (void)ArrayMultiply(storage.size(), sizeof(T));
    ArrayRequire(origin <= storage.size(), ArrayErrorCode::kBounds);
    ArrayRequire(
        !size_ || (min_ >= -static_cast<std::ptrdiff_t>(origin) &&
                   static_cast<std::size_t>(max_) < storage.size() - origin),
        ArrayErrorCode::kBounds);
    auto result = *this;
    result.storage_ = storage;
    result.origin_ = origin;
    return result;
  }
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
    return strides_;
  }
  constexpr std::span<T> Storage() const {
    return storage_;
  }
  constexpr std::size_t Origin() const {
    return origin_;
  }
  constexpr T* data() const {
    return origin_ ? storage_.data() + origin_ : storage_.data();
  }
  constexpr std::size_t MaxStorageSpan() const {
    return size_ ? as<std::size_t>(max_ - min_) + 1 : 0;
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
    return {storage_, shape(), strides(), origin_, conjugated_};
  }
  NDArray<T> AsDynamic() const&& = delete;
  constexpr std::ptrdiff_t LinearOffset(std::size_t linear) const {
    ArrayRequire(linear < Size(), ArrayErrorCode::kBounds);
    std::ptrdiff_t offset = 0;
    for (auto axis = Rank(); axis-- > 0;) {
      offset += strides_[axis] * as<std::ptrdiff_t>(linear % shape_[axis]);
      linear /= shape_[axis];
    }
    return offset;
  }
  constexpr std::ptrdiff_t Offset(std::span<const std::size_t> indices) const {
    ArrayRequire(indices.size() == Rank());
    std::ptrdiff_t offset = 0;
    for (std::size_t axis = 0; axis < Rank(); ++axis) {
      ArrayRequire(indices[axis] < shape_[axis], ArrayErrorCode::kBounds);
      offset += strides_[axis] * as<std::ptrdiff_t>(indices[axis]);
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
    if (Size() == 0) {
      return true;
    }
    std::size_t expected = 1;
    for (std::size_t i = 0; i < Rank(); ++i) {
      const auto axis = order == ArrayOrder::kRowMajor ? Rank() - 1 - i : i;
      if (shape_[axis] > 1 && strides_[axis] != as<std::ptrdiff_t>(expected)) {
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
      ArrayRequire(
          permutation[i] >= 0 && as<std::size_t>(permutation[i]) < Rank(),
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
      const auto extent = as<std::ptrdiff_t>(shape_[source]);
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
    const auto origin = ArrayProduct(shape_out.first(rank))
                            ? ArrayAdd(as<std::ptrdiff_t>(origin_), offset)
                            : as<std::ptrdiff_t>(origin_);
    return {storage_, shape_out.first(rank), strides_out.first(rank),
            as<std::size_t>(origin), conjugated_};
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
        target +=
            std::find(groups.begin(), groups.begin() + as<std::ptrdiff_t>(j),
                      groups[j]) == groups.begin() + as<std::ptrdiff_t>(j);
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

 private:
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
  std::span<T> storage_;
  Shape shape_{};
  Strides strides_{};
  std::size_t origin_ = 0, size_ = 0;
  std::ptrdiff_t min_ = 0, max_ = 0;
  bool conjugated_ = false;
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
  if (output.IsContiguous() ||
      (std::is_trivially_copy_assignable_v<T> &&
       output.IsContiguous(ArrayOrder::kColumnMajor))) {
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

template <class Source, class T, std::size_t r, class Scale>
static void ArrayCopyRange(const Source& source, NDArray<T, r> output,
                           Scale alpha, Scale beta, std::size_t first,
                           std::size_t last) {
  if (first == last) {
    return;
  }
  const bool source_dense = source.IsContiguous();
  const bool output_dense = output.IsContiguous();
  const bool dense = source_dense && output_dense;
  auto outer_axes = output.shape().empty() ? 0 : output.shape().size() - 1;
  auto run =
      dense ? last - first
            : (output.shape().empty() ? std::size_t{1} : output.shape().back());
  const auto in_step =
      source_dense || source.shape().empty() ? 1 : source.strides().back();
  const auto out_step =
      output_dense || output.shape().empty() ? 1 : output.strides().back();
  if (!dense) {
    const auto inner = run;
    ArrayRequire(first % inner == 0 && last % inner == 0,
                 ArrayErrorCode::kLayout);
    const auto folds = [&](std::ptrdiff_t outer, std::ptrdiff_t step) {
      const auto width = std::ptrdiff_t(run);
      return outer % width == 0 && outer / width == step;
    };
    for (auto axis = output.shape().size(); axis > 1; --axis) {
      if (output.shape()[axis - 2] == 1) {
        --outer_axes;
        continue;
      }
      if (!folds(source.strides()[axis - 2], in_step) ||
          !folds(output.strides()[axis - 2], out_step)) {
        break;
      }
      run *= output.shape()[axis - 2];
      --outer_axes;
    }
    // Parallel ranges may split a larger contiguous suffix.
    if (first % run || last % run) {
      run = inner;
      outer_axes = output.shape().size() - 1;
    }
  }
  std::ptrdiff_t in = alpha == Scale{}
                          ? 0
                          : (source_dense ? as<std::ptrdiff_t>(first)
                                          : source.LinearOffset(first));
  std::ptrdiff_t out =
      output_dense ? as<std::ptrdiff_t>(first) : output.LinearOffset(first);
  auto row = first / run;
  // Decode once, then advance the outer coordinates without a rank-sized map.
  for (std::size_t base = first; base < last; base += run) {
    std::size_t j = 0;
    if constexpr (!std::same_as<T, Scale>) {
      if (alpha != Scale{} && !source.IsConjugated() && out_step == 1) {
        const auto* x = source.data() + in;
        auto* y = output.data() + out;
        if (beta == Scale{1}) {
          for (; j < run; ++j) {
            y[j] += alpha * x[as<std::ptrdiff_t>(j) * in_step];
          }
        } else if (beta == Scale{}) {
          for (; j < run; ++j) {
            y[j] = alpha * x[as<std::ptrdiff_t>(j) * in_step];
          }
        }
      }
    } else if constexpr (requires {
                           source.IsConjugated();
                           static_cast<const T*>(source.data());
                         }) {
      if (alpha == Scale{1} && beta == Scale{} && in_step == 1 &&
          out_step == 1) {
        j = ArraySimdUnitCopy(source.data() + in, output.data() + out, run,
                              source.IsConjugated());
      }
    }
    for (; j < run; ++j) {
      auto& y = output.data()[out + as<std::ptrdiff_t>(j) * out_step];
      const T value =
          alpha == Scale{}
              ? T{}
              : alpha * source.Read(in + as<std::ptrdiff_t>(j) * in_step);
      y = beta == Scale{} ? value
                          : (alpha == Scale{} ? beta * y : value + beta * y);
    }
    if (base + run == last) {
      break;
    }
    if (source_dense && alpha != Scale{}) {
      in += as<std::ptrdiff_t>(run);
    }
    if (output_dense) {
      out += as<std::ptrdiff_t>(run);
    }
    auto next = ++row;
    for (auto axis = outer_axes; axis-- > 0;) {
      const auto extent = output.shape()[axis];
      const bool carry = next % extent == 0;
      const auto delta =
          carry ? -as<std::ptrdiff_t>(extent - 1) : std::ptrdiff_t{1};
      if (!source_dense && alpha != Scale{}) {
        in += delta * source.strides()[axis];
      }
      if (!output_dense) {
        out += delta * output.strides()[axis];
      }
      if (!carry) {
        break;
      }
      next /= extent;
    }
  }
}

// Share whole-row partitioning with einsum. Strided copies must never
// start or end in the middle of the innermost axis.
template <class Source, class T, std::size_t r, class Scale>
static void ArrayCopyWithThreads(const Source& source, NDArray<T, r> output,
                                 Scale alpha, Scale beta,
                                 [[maybe_unused]] int threads) {
#ifdef _OPENMP
  if (threads > 1 && omp_get_level() == 0 &&
      output.Size() >= 262144 / sizeof(T)) {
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
  ArrayCopyRange(source, output, alpha, beta, 0, output.Size());
}

template <class Source, class T, std::size_t r>
void CopyInto(const Source& source, NDArray<T, r> output, T alpha = T{1},
              T beta = T{})
  requires(!std::is_const_v<T>)
{
  ArrayRequire(std::equal(source.shape().begin(), source.shape().end(),
                          output.shape().begin(), output.shape().end()));
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  const bool same = [&] {
    if constexpr (std::is_convertible_v<decltype(source.data()), const T*>) {
      return source.data() == output.data() &&
             std::equal(source.strides().begin(), source.strides().end(),
                        output.strides().begin(), output.strides().end());
    } else {
      return false;
    }
  }();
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
      const auto width = as<std::ptrdiff_t>(run);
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
    const auto offset =
        dense ? as<std::ptrdiff_t>(logical) : view.LinearOffset(logical);
    for (std::size_t j = 0; j < count; ++j) {
      const auto position = offset + as<std::ptrdiff_t>(j) * step;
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
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                std::is_same_v<T, std::complex<float>> ||
                std::is_same_v<T, std::complex<double>>) {
    if constexpr (requires {
                    source.IsContiguous();
                    static_cast<const T*>(source.data());
                  }) {
      constexpr std::size_t kComponents = std::is_same_v<T, Real> ? 1 : 2;
      if (source.Size() >= 2 * SimdBatch<Real>::size / kComponents &&
          source.IsContiguous()) {
        // std::complex arrays expose interleaved real/imaginary components.
        const auto value = ArrayContiguousNorm(
            reinterpret_cast<const Real*>(static_cast<const T*>(source.data())),
            ArrayMultiply(kComponents, source.Size()));
        if (std::is_same_v<T, Real> || std::isfinite(value)) {
          return value;
        }
        // Preserve scalar hypot's non-finite component conventions.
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
      (m <= 1 || view.strides()[0] >= as<std::ptrdiff_t>(n))) {
    return {BlasOperation::kNone, m <= 1 ? std::max(n, std::size_t{1})
                                         : as<std::size_t>(view.strides()[0])};
  }
  if ((m <= 1 || view.strides()[0] == 1) &&
      (n <= 1 || view.strides()[1] >= as<std::ptrdiff_t>(m))) {
    return {conjugated ? BlasOperation::kAdjoint : BlasOperation::kTranspose,
            n <= 1 ? std::max(m, std::size_t{1})
                   : as<std::size_t>(view.strides()[1])};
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
  if constexpr (!std::is_same_v<typename A::ValueType, T>) {
    static_assert(std::is_same_v<T, std::complex<typename A::ValueType>> &&
                  std::is_same_v<typename B::ValueType, T>);
    // Mixed multiplication has no implicit conversion or packing allocation.
    ArrayRequire(la.leading && lb.leading && lc.leading &&
                     lb.operation == BlasOperation::kNone &&
                     lc.operation == BlasOperation::kNone &&
                     b.shape()[1] <= limit / 2 && lb.leading <= limit / 2 &&
                     lc.leading <= limit / 2,
                 ArrayErrorCode::kLayout);
    return 0;
  }
  std::size_t count = la.leading ? 0 : a.Size();
  count = ArraySizeAdd(count, lb.leading ? 0 : b.Size());
  count = ArraySizeAdd(
      count, lc.leading && lc.operation == BlasOperation::kNone ? 0 : c.Size());
  (void)ArrayMultiply(count, sizeof(T));
  return count;  // Elements of T; all packing and output conversion included.
}
template <class A, class B, class T, std::size_t r, class Gemm>
void ArrayMatmulInto(const A& a, const B& b, NDArray<T, r> c,
                     std::span<T> workspace, T alpha, T beta, Gemm&& gemm)
  requires(!std::is_const_v<T>)
{
  const auto required = MatmulWorkspace(a, b, c);
  if constexpr (!std::is_same_v<typename A::ValueType, T>) {
    ArrayRequire(alpha.imag() == 0 && beta.imag() == 0,
                 ArrayErrorCode::kLayout);
    const auto la = DescribeMatrix(a), lb = DescribeMatrix(b),
               lc = DescribeMatrix(c);
    ArrayRequire(gemm(la.operation, lb.operation, c.shape()[0], c.shape()[1],
                      a.shape()[1], alpha, a.data(), la.leading, b.data(),
                      lb.leading, beta, c.data(), lc.leading),
                 ArrayErrorCode::kBackend);
  } else {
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
    const auto pack = [&](const auto& source,
                          MatrixLayout& layout) -> const T* {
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
    ArrayRequire(gemm(la.operation, lb.operation, m, n, k, alpha, pa,
                      la.leading, pb, lb.leading, beta, pc, lc.leading),
                 ArrayErrorCode::kOverflow);
    if (pack_output) {
      UnpackRangeInto(remaining.first(c.Size()), 0, c);
    }
  }
}

template <class A, class B, class T, std::size_t r>
void MatmulInto(const A& a, const B& b, NDArray<T, r> c,
                std::span<T> workspace = {}, T alpha = T{1}, T beta = T{})
  requires(!std::is_const_v<T>)
{
  ArrayMatmulInto(a, b, c, workspace, alpha, beta,
                  [](auto... args) { return BlasGemm(args...); });
}

// Explicit policy; the overload above retains the caller's BLAS thread scope.
// Packing is shared across disjoint row owners, including strided inputs.
template <class A, class B, class T, std::size_t r>
void MatmulInto(const EinsumExecutionPolicy& execution, const A& a, const B& b,
                NDArray<T, r> c, std::span<T> workspace = {}, T alpha = T{1},
                T beta = T{})
  requires(!std::is_const_v<T>)
{
  ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
  ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                   BlasCapabilitiesCompatible(execution.blas),
               ArrayErrorCode::kBackend);
  const auto backend =
      BlasCapabilitiesFor<typename A::ValueType>(execution.blas);
  ArrayMatmulInto(
      a, b, c, workspace, alpha, beta,
      [&](BlasOperation op_a, BlasOperation op_b, std::size_t m, std::size_t n,
          std::size_t k, T scale, const auto* pa, std::size_t lda, const T* pb,
          std::size_t ldb, T accumulate, T* pc, std::size_t ldc) {
        ThreadingPlan threading;
        if (execution.threading != EinsumThreading::kSerial) {
          if (execution.threading != EinsumThreading::kBatch &&
              (backend.local_thread_override || backend.fixed_threads > 1)) {
            threading.blas_threads = backend.local_thread_override
                                         ? execution.max_threads
                                         : backend.fixed_threads;
          }
#ifdef _OPENMP
          else if (execution.threading != EinsumThreading::kGemm &&
                   backend.concurrent_calls == BlasSupport::kSupported) {
            // shortcut: startup estimate shared with einsum; calibrate on new
            // CPUs.
            const long double work =
                2.L * m * n * k * (std::is_arithmetic_v<T> ? 1 : 4);
            threading.outer_threads = as<int>(
                std::max(1.L, std::min({as<long double>(execution.max_threads),
                                        as<long double>(m), work / 65536})));
          }
#endif
        }
        threading = threading.ForCurrentTeam(backend, execution.max_threads);
        if (threading.outer_threads == 1) {
          const BlasThreadScope scope(
              backend.local_thread_override ? threading.blas_threads : 0);
          return BlasGemm(op_a, op_b, m, n, k, scale, pa, lda, pb, ldb,
                          accumulate, pc, ldc);
        }
        const auto tasks = as<std::size_t>(threading.outer_threads);
        const auto stride = op_a == BlasOperation::kNone ? lda : 1;
        bool ok = true;
#ifdef _OPENMP
#pragma omp parallel num_threads(threading.outer_threads) reduction(&& : ok)
#endif
        {
          const BlasThreadScope scope(backend.local_thread_override ? 1 : 0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
          for (std::size_t tile = 0; tile < tasks; ++tile) {
            const auto first = tile * (m / tasks) + std::min(tile, m % tasks);
            const auto rows = m / tasks + (tile < m % tasks ? 1 : 0);
            ok &= BlasGemm(op_a, op_b, rows, n, k, scale, pa + first * stride,
                           lda, pb, ldb, accumulate, pc + first * ldc, ldc);
          }
        }
        return ok;
      });
}

// Counts include explicit column-major packing. Queries may call the backend;
// execution uses documented minimum workspace bounds and never
// queries/allocates.
template <LapackScalar T>
constexpr LapackWorkspaceSize ArrayLapackSize(LapackWorkspaceSize size,
                                              std::size_t packing,
                                              std::size_t values = 0) {
  ArrayRequire(size.info != std::to_underlying(LapackError::kInvalidWorkspace),
               ArrayErrorCode::kOverflow);
  ArrayRequire(size.info == 0, ArrayErrorCode::kBackend);
  size.scalar = ArraySizeAdd(size.scalar, packing);
  size.real = ArraySizeAdd(size.real, values);
  (void)ArrayMultiply(size.scalar, sizeof(T));
  (void)ArrayMultiply(size.real, sizeof(double));
  (void)ArrayMultiply(size.integer, sizeof(int));
  return size;
}
template <LapackScalar T = double>
constexpr LapackWorkspaceSize EighWorkspace(
    std::size_t n, bool optimal = true, EighDriver driver = EighDriver::kQr) {
  ArrayRequire(driver <= EighDriver::kDivideConquer, ArrayErrorCode::kLayout);
  return ArrayLapackSize<T>(LapackEighWorkspace<T>(n, optimal, driver),
                            ArrayMultiply(n, n), n);
}
template <LapackScalar T = double>
constexpr LapackWorkspaceSize SvdWorkspace(std::size_t m, std::size_t n,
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
constexpr LapackWorkspaceSize LeastSquaresWorkspace(std::size_t m,
                                                    std::size_t n,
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
// Pack the new columns and the remaining new rows of a square Gram matrix.
template <class T>
auto ArrayGramBorder(std::span<T> storage, std::size_t columns,
                     std::size_t previous) {
  ArrayRequire(previous <= columns, ArrayErrorCode::kShape);
  const auto added = columns - previous;
  const auto right = ArrayMultiply(columns, added);
  ArrayRequire(
      storage.size() == ArraySizeAdd(right, ArrayMultiply(added, previous)),
      ArrayErrorCode::kWorkspace);
  return std::array{ArrayColumnMatrix(storage.first(right), columns, added),
                    ArrayColumnMatrix(storage.subspan(right), added, previous)};
}
template <class Source, class T>
void ArrayPackFinite(const Source& source, NDArray<T, 2> output,
                     bool lower = false) {
  ArrayRequire(source.Rank() == 2);
  for (std::size_t j = 0; j < source.shape()[1]; ++j) {
    for (std::size_t i = lower ? j : 0; i < source.shape()[0]; ++i) {
      T value = source.Read(as<std::ptrdiff_t>(i) * source.strides()[0] +
                            as<std::ptrdiff_t>(j) * source.strides()[1]);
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

// As with ArraySvdPacked, callers validate the workspace and shapes first.
// The leading n*n scalars and n reals hold eigenvectors and eigenvalues.
template <class A, LapackScalar T>
int ArrayEighPacked(const A& a, LapackWorkspace<T> workspace,
                    EighDriver driver = EighDriver::kQr) {
  const auto n = a.shape()[0];
  if (!n) {
    return 0;
  }
  auto matrix = ArrayColumnMatrix(workspace.scalar, n, n);
  ArrayPackFinite(a, matrix, true);
  auto work = workspace.scalar.subspan(n * n);
  const auto length = [](std::size_t size) {
    return static_cast<int>(std::min(
        size, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  };
  return driver == EighDriver::kQr
             ? LapackEigh(int(n), matrix.data(), workspace.real.data(),
                          work.data(), length(work.size()),
                          workspace.real.data() + n)
             : LapackEighDivideConquer(
                   int(n), matrix.data(), workspace.real.data(), work.data(),
                   length(work.size()), workspace.real.data() + n,
                   length(workspace.real.size() - n), workspace.integer.data(),
                   length(workspace.integer.size()));
}

// Lower triangle defines the Hermitian matrix (imaginary diagonal is ignored).
// Eigenvalues ascend; columns of vectors are eigenvectors. Inputs are
// preserved. Zero means success; a nonzero LAPACK info preserves all caller
// outputs.
template <class A, std::size_t rv, LapackScalar T, std::size_t rq>
int EighInto(const A& a, NDArray<double, rv> values, NDArray<T, rq> vectors,
             LapackWorkspace<T> workspace,
             EighDriver driver = EighDriver::kQr) {
  ArrayRequire(a.Rank() == 2 && values.Rank() == 1 && vectors.Rank() == 2);
  const auto n = a.shape()[0];
  ArrayRequire(a.shape()[1] == n && values.Size() == n &&
               vectors.shape()[0] == n && vectors.shape()[1] == n);
  ArrayCheckOutput(values, a, vectors);
  ArrayCheckOutput(vectors, a);
  ArrayLapackSpace(workspace, EighWorkspace<T>(n, false, driver), a, values,
                   vectors);
  if (!n) {
    return 0;
  }
  const int info = ArrayEighPacked(a, workspace, driver);
  if (!info) {
    CopyInto(ArrayColumnMatrix(workspace.scalar, n, n), vectors);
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

// Coefficient=double on complex storage selects the realified inner product.
// All handles borrow storage; this adapter never owns, gathers or communicates.
template <LapackScalar T, class Coefficient = T>
  requires(std::same_as<Coefficient, T> || std::same_as<Coefficient, double>)
class NDArraySpace {
 public:
  using StorageScalar = T;
  using Scalar = Coefficient;
  using Vector = NDArray<T, 1>;
  using ConstVector = NDArray<const T, 1>;
  using Block = NDArray<T, 2>;
  constexpr explicit NDArraySpace(std::size_t dimension)
      : dimension_(dimension) {
    ArrayRequire(dimension <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
  }
  constexpr std::size_t Dimension() const {
    if constexpr (!std::same_as<T, double> && std::same_as<Scalar, double>) {
      return ArrayMultiply(2, dimension_);
    } else {
      return dimension_;
    }
  }
  constexpr std::size_t StorageElements(std::size_t columns) const {
    ArrayRequire(columns <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    return ArrayMultiply(dimension_, columns);
  }
  Block Bind(std::span<T> storage, std::size_t columns) const {
    ArrayRequire(storage.size() >= StorageElements(columns),
                 ArrayErrorCode::kWorkspace);
    return {storage.first(StorageElements(columns)),
            {dimension_, columns},
            ArrayOrder::kColumnMajor};
  }
  template <class U, std::size_t rank>
  void Validate(NDArray<U, rank> vector) const {
    static_assert(rank == 1 || rank == 2);
    static_assert(std::same_as<std::remove_const_t<U>, T>);
    ArrayRequire(vector.shape()[0] == dimension_);
    if constexpr (!std::is_const_v<U>) {
      ArrayRequire(vector.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    }
  }
  template <class U, std::size_t rank>
  auto ReadOnly(NDArray<U, rank> vector) const {
    return vector.AsConst();
  }
  template <class U, std::size_t rank>
  void ValidateVector(NDArray<U, rank> vector) const {
    Validate(vector);
    ArrayRequire(vector.Rank() == 1);
  }
  template <class U, std::size_t rank>
  void ValidateBlock(NDArray<U, rank> block) const {
    Validate(block);
    ArrayRequire(block.Rank() == 2);
  }
  template <class U>
  std::size_t Columns(NDArray<U, 2> block) const {
    return block.shape()[1];
  }
  template <class U>
  auto Column(NDArray<U, 2> block, std::size_t column) const {
    Validate(block);
    ArrayRequire(column < Columns(block), ArrayErrorCode::kBounds);
    const auto origin =
        block.Size() ? ArrayAdd(as<std::ptrdiff_t>(block.Origin()),
                                ArrayStrideProduct(as<std::ptrdiff_t>(column),
                                                   block.strides()[1]))
                     : as<std::ptrdiff_t>(block.Origin());
    return NDArray<U, 1>(block.Storage(), {dimension_}, {block.strides()[0]},
                         as<std::size_t>(origin), block.IsConjugated());
  }
  template <class U>
  auto Slice(NDArray<U, 2> block, std::size_t first, std::size_t count) const {
    Validate(block);
    ArrayRequire(first <= Columns(block) && count <= Columns(block) - first,
                 ArrayErrorCode::kBounds);
    const auto origin =
        count && dimension_
            ? ArrayAdd(as<std::ptrdiff_t>(block.Origin()),
                       ArrayStrideProduct(as<std::ptrdiff_t>(first),
                                          block.strides()[1]))
            : as<std::ptrdiff_t>(block.Origin());
    return NDArray<U, 2>(block.Storage(), {dimension_, count},
                         {block.strides()[0], block.strides()[1]},
                         as<std::size_t>(origin), block.IsConjugated());
  }
  template <class A, class B>
  bool Overlaps(A a, B b) const {
    return a.Overlaps(b);
  }
  template <class V>
  void CheckStorage(std::span<std::byte> scratch, V vector) const {
    Validate(vector);
    ArrayCheckScratch(scratch, vector);
  }
  template <class A, class B>
  void Copy(A x, B y) const {
    Validate(x);
    Validate(y);
    CopyInto(x, y);
  }
  template <class Y>
  void Fill(Y y, Scalar value = {}) const {
    Validate(y);
    FillInto(y, T(value));
  }
  template <class Y>
  void Scale(Scalar alpha, Y y) const {
    Validate(y);
    CopyInto(y, y, T(alpha), T{});
  }
  template <class X, class Y>
  void Axpy(Scalar alpha, X x, Y y) const {
    Validate(x);
    Validate(y);
    if (x.Rank() == 1 && y.Rank() == 1 && x.IsContiguous() &&
        y.IsContiguous() && !x.IsConjugated() && !y.IsConjugated() &&
        !x.Overlaps(y) && BlasTryAxpy(x.Size(), T(alpha), x.data(), y.data())) {
      return;
    }
    CopyInto(x, y, T(alpha), T{1});
  }
  template <class X>
  double Norm(X x) const {
    Validate(x);
    return autoqc::Norm(x);
  }
  template <class A, class B>
  Scalar Dotc(NDArray<A, 1> x, NDArray<B, 1> y) const {
    Validate(x);
    Validate(y);
    ArrayRequire(x.Size() == y.Size());
    T sum{}, correction{};
    const bool conjugate_first = x.IsConjugated() == y.IsConjugated();
    if (BlasDotc<T>(x.Size(), x.data(), x.strides()[0], y.data(),
                    y.strides()[0], sum, conjugate_first)) {
      if (y.IsConjugated()) {
        sum = ArrayConjugate(sum);
      }
      if constexpr (std::same_as<Scalar, T>) {
        return sum;
      } else {
        return std::real(sum);
      }
    }
    // Compensated accumulation helps cancellation without squaring a norm.
    for (std::size_t i = 0; i < x.Size(); ++i) {
      const auto product =
          ArrayConjugate(x.Read(as<std::ptrdiff_t>(i) * x.strides()[0])) *
          y.Read(as<std::ptrdiff_t>(i) * y.strides()[0]);
      const auto value = product - correction;
      const auto next = sum + value;
      correction = (next - sum) - value;
      sum = next;
    }
    if constexpr (std::same_as<Scalar, T>) {
      return sum;
    } else {
      return std::real(sum);
    }
  }
  template <class Q, class W>
  void GramInto(Q q, W w, NDArray<Scalar, 2> h) const {
    Validate(q);
    Validate(w);
    ArrayRequire(h.shape()[0] == Columns(q) && h.shape()[1] == Columns(w));
    ArrayCheckOutput(h, q, w);
    if constexpr (std::same_as<Scalar, T>) {
      const auto a = w.TransposeView({1, 0});
      const auto b = q.Conjugate();
      auto output = h.TransposeView({1, 0});
      if (MatmulWorkspace(a, b, output) == 0) {
        if constexpr (std::same_as<T, std::complex<double>>) {
          // Shorter inner sums limit cancellation error in complex Gram
          // matrices.
          constexpr auto kRows = 32768UZ;
          const auto rows = q.shape()[0];
          if (rows > kRows && output.Size()) {
            for (auto first = 0UZ; first < rows;) {
              const auto end = first + std::min(kRows, rows - first);
              const auto range = NDArraySlice::Range(first, end);
              MatmulInto(a.SliceAxis(1, range), b.SliceAxis(0, range), output,
                         {}, T{1}, T(first != 0));
              first = end;
            }
            return;
          }
        }
        MatmulInto(a, b, output);
        return;
      }
    }
    for (std::size_t j = 0; j < Columns(w); ++j) {
      for (std::size_t i = 0; i < Columns(q); ++i) {
        h.At({i, j}) = Dotc(Column(q, i), Column(w, j));
      }
    }
  }
  template <class Q, class W>
  void GramBorderInto(Q q, W w, std::size_t previous,
                      std::span<Scalar> storage) const {
    const auto columns = Columns(q);
    ArrayRequire(Columns(w) == columns, ArrayErrorCode::kShape);
    // The new columns must not overwrite images needed for the lower block.
    ArrayCheckScratch(storage, q, w);
    const auto [right, lower] = ArrayGramBorder(storage, columns, previous);
    const auto added = columns - previous;
    GramInto(q, Slice(w, previous, added), right);
    if (previous) {
      GramInto(Slice(q, previous, added), Slice(w, 0, previous), lower);
    }
  }
  template <class Q, class W>
  void ProjectVectorInto(NDArray<Q, 2> q, NDArray<W, 1> w,
                         std::span<Scalar> coefficients) const {
    const auto columns = Columns(q);
    ArrayRequire(coefficients.size() >= columns, ArrayErrorCode::kWorkspace);
    const auto output = ArrayColumnMatrix(coefficients, columns, 1);
    if constexpr (std::same_as<T, double>) {
      const NDArray<W, 2> column(w.Storage(), {w.Size(), 1},
                                 {w.strides()[0], 0}, w.Origin());
      GramInto(q, column, output);
    } else {
      Validate(q);
      Validate(w);
      ArrayCheckOutput(output, q, w);
      // Use the complex dot kernel directly for the single right-hand side.
      for (std::size_t j = 0; j < columns; ++j) {
        coefficients[j] = Dotc(Column(q, j), w);
      }
    }
  }
  template <class Q, class C, class Y>
  void CombineInto(Q q, C c, Y y, Scalar alpha = Scalar{1},
                   Scalar beta = {}) const {
    Validate(q);
    Validate(y);
    ArrayRequire(c.shape()[0] == Columns(q) && c.shape()[1] == Columns(y));
    ArrayCheckOutput(y, q, c);
    if constexpr (std::same_as<Scalar, T>) {
      const auto a = c.TransposeView({1, 0});
      const auto b = q.TransposeView({1, 0});
      auto output = y.TransposeView({1, 0});
      if (MatmulWorkspace(a, b, output) == 0) {
        MatmulInto(a, b, output, {}, alpha, beta);
        return;
      }
    }
    for (std::size_t j = 0; j < Columns(y); ++j) {
      auto column = Column(y, j);
      Scale(beta, column);
      if (alpha != Scalar{}) {
        for (std::size_t i = 0; i < Columns(q); ++i) {
          Axpy(alpha * c.At({i, j}), Column(q, i), column);
        }
      }
    }
  }

  // Multiply a column-major basis on the right and write the result to its
  // first columns. One tile of output rows suffices because rows are
  // independent.
  void CombinePrefixInPlace(Block basis, NDArray<const Scalar, 2> coefficients,
                            std::span<Scalar> scratch) const
    requires std::same_as<T, Scalar>
  {
    ValidateBlock(basis);
    const auto columns = coefficients.shape()[1];
    ArrayRequire(coefficients.shape()[0] == Columns(basis) &&
                 columns <= Columns(basis));
    if (!dimension_ || !columns) {
      return;
    }
    ArrayRequire(
        basis.IsContiguous(ArrayOrder::kColumnMajor) && !basis.IsConjugated(),
        ArrayErrorCode::kLayout);
    ArrayCheckOutput(basis, coefficients);
    ArrayCheckScratch(scratch, basis, coefficients);
    const auto capacity = scratch.size() / columns;
    ArrayRequire(capacity != 0, ArrayErrorCode::kWorkspace);
    const auto transform = coefficients.TransposeView({1, 0});
    for (auto first = 0UZ; first < dimension_;) {
      const auto rows = std::min(dimension_ - first, capacity);
      const auto source =
          basis.SliceAxis(0, NDArraySlice::Range(first, first + rows));
      const auto result = ArrayColumnMatrix(scratch, rows, columns);
      MatmulInto(transform, source.AsConst().TransposeView({1, 0}),
                 result.TransposeView({1, 0}));
      for (auto j = 0UZ; j < columns; ++j) {
        std::copy_n(result.data() + j * rows, rows,
                    basis.data() + j * dimension_ + first);
      }
      first += rows;
    }
  }

 private:
  std::size_t dimension_;
};

enum class DiagonalShiftMode : std::uint8_t { kSigned, kPositive };

// P(shift) r approximates (diag(d)-shift I)^-1 r. Davidson applies its own
// minus sign. Signed regularisation preserves the denominator's sign.
class DiagonalPreconditioner {
 public:
  explicit DiagonalPreconditioner(
      std::span<const double> diagonal, double absolute_cutoff = 1e-12,
      double relative_cutoff = 1e-8,
      DiagonalShiftMode mode = DiagonalShiftMode::kSigned)
      : diagonal_(diagonal),
        absolute_(absolute_cutoff),
        relative_(relative_cutoff),
        mode_(mode) {
    ArrayRequire(std::isfinite(absolute_) && absolute_ > 0 &&
                     std::isfinite(relative_) && relative_ >= 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(mode_ <= DiagonalShiftMode::kPositive,
                 ArrayErrorCode::kLayout);
    for (double value : diagonal_) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
      scale_ = std::max(scale_, std::abs(value));
    }
  }
  template <class Space, class T, std::size_t rank>
  void Validate(const Space&, NDArray<T, rank> output,
                std::span<const std::byte> workspace) const {
    ArrayRequire(diagonal_.size() == output.shape()[0]);
    ArrayCheckScratch(diagonal_, output);
    ArrayRequire(!ArrayRangesOverlap(diagonal_.data(), diagonal_.size_bytes(),
                                     workspace.data(), workspace.size()),
                 ArrayErrorCode::kAliasing);
  }
  template <class U, class T, class Step>
  void operator()(NDArray<U, 1> r, NDArray<T, 1> z, Step step) const {
    ArrayRequire(r.Size() == diagonal_.size() && z.Size() == diagonal_.size());
    ArrayCheckOutput(z, r);
    ArrayCheckScratch(diagonal_, z);
    const auto cutoff =
        std::max(absolute_, relative_ * std::max(scale_, std::abs(step.shift)));
    const bool positive = mode_ == DiagonalShiftMode::kPositive;
    for (std::size_t i = 0; i < diagonal_.size(); ++i) {
      double denominator = diagonal_[i] - step.shift;
      if ((positive ? denominator : std::abs(denominator)) < cutoff) {
        denominator = positive ? cutoff : std::copysign(cutoff, denominator);
        if (step.denominator_corrections) {
          ++*step.denominator_corrections;
        }
      }
      z.At({i}) = r.At({i}) / denominator;
    }
  }

 private:
  std::span<const double> diagonal_;
  double absolute_, relative_, scale_ = 0;
  DiagonalShiftMode mode_;
};

}  // namespace autoqc
#endif  // AUTOQC_NDARRAY_HPP
