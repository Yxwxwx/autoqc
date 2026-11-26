#ifndef AUTOQC_UTILS_SYMMETRY_HPP
#define AUTOQC_UTILS_SYMMETRY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/einsum.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/threading.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace autoqc {

enum class PairKind : std::uint8_t { kSymmetric, kAntisymmetric };

constexpr std::size_t PairCount(std::size_t n, PairKind kind) {
  ArrayRequire(kind <= PairKind::kAntisymmetric, ArrayErrorCode::kLayout);
  ArrayRequire(n <= kMaxAllocation, ArrayErrorCode::kOverflow);
  if (n == 0) {
    return 0;
  }
  auto other = kind == PairKind::kSymmetric ? ArraySizeAdd(n, 1) : n - 1;
  if (n % 2 == 0) {
    n /= 2;
  } else {
    other /= 2;
  }
  return ArrayMultiply(n, other);
}
constexpr std::size_t PairIndex(std::size_t i, std::size_t j, PairKind kind) {
  ArrayRequire(kind == PairKind::kSymmetric ? i >= j : i > j,
               ArrayErrorCode::kBounds);
  return ArraySizeAdd(PairCount(i, kind), j);
}
constexpr std::array<std::size_t, 2> PairCoordinates(std::size_t index,
                                                     std::size_t n,
                                                     PairKind kind) {
  ArrayRequire(index < PairCount(n, kind), ArrayErrorCode::kBounds);
  std::size_t low = kind == PairKind::kSymmetric ? 0 : 1, high = n;
  while (low + 1 < high) {
    const auto mid = low + (high - low) / 2;
    if (PairCount(mid, kind) <= index) {
      low = mid;
    } else {
      high = mid;
    }
  }
  return {low, index - PairCount(low, kind)};
}

// identity denotes the scientific space (AO/MO, spin, occupation, basis or
// coefficient set and ordering), never a data pointer or just its extent.
struct IndexSpace {
  std::uint64_t identity = 0, version = 0;
  std::size_t extent = 0, first = 0;
  std::ptrdiff_t step = 1;
  constexpr bool operator==(const IndexSpace&) const = default;
};
enum class ArraySymmetry : std::uint8_t {
  kNone,
  kSymmetricPair,
  kAntisymmetricPair,
  kSymmetricPairs,
  kAntisymmetricPairs,
  kCoulomb,
  kJointExchange
};
enum class SymmetryLayout : std::uint8_t {
  kDense,
  kPairs,
  kPairTriangle,
  kCompositeTriangle
};
struct ArrayPermutation {
  std::array<std::size_t, 4> axes{0, 1, 2, 3};
  int sign = 1;
  bool conjugate = false;
  constexpr bool operator==(const ArrayPermutation&) const = default;
};
constexpr auto ArraySymmetryPermutations(ArraySymmetry symmetry) {
  ArrayRequire(symmetry <= ArraySymmetry::kJointExchange,
               ArrayErrorCode::kLayout);
  ArrayEinsumVector<ArrayPermutation, 8> result;
  result.push_back({});
  const auto extend = [&](std::array<std::size_t, 4> axes, int sign) {
    const auto size = result.size();
    for (std::size_t i = 0; i < size; ++i) {
      auto permutation = result[i];
      for (std::size_t axis = 0; axis < 4; ++axis) {
        permutation.axes[axis] = result[i].axes[axes[axis]];
      }
      permutation.sign *= sign;
      result.push_back(permutation);
    }
  };
  if (symmetry == ArraySymmetry::kJointExchange) {
    extend({1, 0, 3, 2}, 1);
  } else if (symmetry != ArraySymmetry::kNone) {
    const int sign = symmetry == ArraySymmetry::kAntisymmetricPair ||
                             symmetry == ArraySymmetry::kAntisymmetricPairs
                         ? -1
                         : 1;
    extend({1, 0, 2, 3}, sign);
    if (symmetry >= ArraySymmetry::kSymmetricPairs) {
      extend({0, 1, 3, 2}, sign);
    }
    if (symmetry == ArraySymmetry::kCoulomb) {
      extend({2, 3, 0, 1}, 1);
    }
  }
  return result;
}

enum class SymmetryConversion : std::uint8_t {
  kCopy,
  kProject,
  kPermutationSum
};

// Value metadata over borrowed NDArray storage. Ordinary dense NDArray access
// has no symmetry branch; raw views and tile leases retain their usual
// lifetime.
template <class T>
class SymmetryView {
 public:
  using ValueType = std::remove_const_t<T>;
  template <std::size_t r>
  constexpr SymmetryView(NDArray<T, r> payload,
                         std::span<const IndexSpace> spaces)
      : SymmetryView(payload, spaces, ArraySymmetry::kNone,
                     SymmetryLayout::kDense) {}
  template <std::size_t r>
  static constexpr SymmetryView Trusted(
      NDArray<T, r> payload, std::span<const IndexSpace> spaces,
      ArraySymmetry symmetry, SymmetryLayout layout = SymmetryLayout::kDense) {
    return SymmetryView(payload, spaces, symmetry, layout);
  }
  constexpr std::size_t Rank() const {
    return rank_;
  }
  constexpr std::span<const IndexSpace> Spaces() const {
    return std::span(spaces_).first(rank_);
  }
  constexpr std::size_t Extent(std::size_t axis) const {
    ArrayRequire(axis < rank_, ArrayErrorCode::kBounds);
    return spaces_[axis].extent;
  }
  constexpr ArraySymmetry Symmetry() const {
    return symmetry_;
  }
  constexpr SymmetryLayout Layout() const {
    return layout_;
  }
  constexpr NDArray<T> Payload() const& {
    return {payload_.Storage(), payload_.shape().first(physical_rank_),
            payload_.strides().first(physical_rank_), payload_.Origin(),
            payload_.IsConjugated()};
  }
  NDArray<T> Payload() const&& = delete;
  constexpr auto AsConst() const {
    return SymmetryView<const ValueType>::Trusted(Payload().AsConst(), Spaces(),
                                                  symmetry_, layout_);
  }
  constexpr std::size_t LogicalSize() const {
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    for (std::size_t axis = 0; axis < rank_; ++axis) {
      shape[axis] = spaces_[axis].extent;
    }
    return ArrayProduct(shape);
  }
  constexpr PairKind Kind() const {
    return symmetry_ == ArraySymmetry::kAntisymmetricPair ||
                   symmetry_ == ArraySymmetry::kAntisymmetricPairs
               ? PairKind::kAntisymmetric
               : PairKind::kSymmetric;
  }
  constexpr ValueType Read(std::span<const std::size_t> indices) const {
    CheckIndices(indices);
    std::array<std::size_t, 4> coordinate{};
    std::copy(indices.begin(), indices.end(), coordinate.begin());
    return ReadUnchecked(coordinate);
  }
  constexpr T& Canonical(std::span<const std::size_t> indices) const
    requires(!std::is_const_v<T>)
  {
    CheckIndices(indices);
    ArrayRequire(payload_.IsNonOverlapping(), ArrayErrorCode::kLayout);
    ArrayRequire(
        layout_ != SymmetryLayout::kDense || symmetry_ == ArraySymmetry::kNone,
        ArrayErrorCode::kLayout);
    ArrayRequire(layout_ != SymmetryLayout::kPairs ||
                     symmetry_ != ArraySymmetry::kCoulomb,
                 ArrayErrorCode::kLayout);
    std::array<std::size_t, 4> coordinate{};
    std::copy(indices.begin(), indices.end(), coordinate.begin());
    const auto mapped = Map(coordinate);
    ArrayRequire(mapped.canonical && mapped.sign == 1, ArrayErrorCode::kLayout);
    return payload_.data()[mapped.offset];
  }
  // Explicit one-time validation of a trusted declaration, not an Execute cost.
  void Validate(ArrayReal<T> absolute, ArrayReal<T> relative) const {
    ArrayRequire(std::isfinite(absolute) && std::isfinite(relative) &&
                     absolute >= 0 && relative >= 0,
                 ArrayErrorCode::kNumeric);
    const auto permutations = ArraySymmetryPermutations(symmetry_);
    for (std::size_t linear = 0; linear < LogicalSize(); ++linear) {
      const auto coordinate = DenseCoordinates(linear);
      const auto expected = ReadUnchecked(coordinate);
      for (const auto& permutation : permutations) {
        auto transformed = coordinate;
        for (std::size_t axis = 0; axis < rank_; ++axis) {
          transformed[axis] = coordinate[permutation.axes[axis]];
        }
        const auto value = static_cast<ValueType>(permutation.sign) *
                           ReadUnchecked(transformed);
        ArrayRequire(std::isfinite(std::abs(expected)) &&
                         std::isfinite(std::abs(value)) &&
                         std::abs(value - expected) <=
                             absolute + relative * std::abs(expected),
                     ArrayErrorCode::kNumeric);
      }
    }
  }
  // Decode a physical representative without a global address table.
  constexpr std::array<std::size_t, 4> Coordinates(std::size_t linear) const {
    ArrayRequire(linear < payload_.Size(), ArrayErrorCode::kBounds);
    if (layout_ == SymmetryLayout::kDense) {
      return DenseCoordinates(linear);
    }
    if (layout_ == SymmetryLayout::kCompositeTriangle) {
      const auto pair = PairCoordinates(
          linear, ArrayMultiply(Extent(0), Extent(2)), PairKind::kSymmetric);
      return {pair[0] / Extent(2), pair[1] / Extent(2), pair[0] % Extent(2),
              pair[1] % Extent(2)};
    }
    std::size_t first = linear, second = 0;
    if (layout_ == SymmetryLayout::kPairTriangle) {
      const auto pairs = PairCoordinates(linear, PairCount(Extent(0), Kind()),
                                         PairKind::kSymmetric);
      first = pairs[0];
      second = pairs[1];
    } else if (rank_ > 2) {
      first = linear / payload_.shape()[1];
      second = linear % payload_.shape()[1];
    }
    const auto ij = PairCoordinates(first, Extent(0), Kind());
    const auto kl = rank_ == 4 ? PairCoordinates(second, Extent(2), Kind())
                               : std::array<std::size_t, 2>{second, 0};
    return {ij[0], ij[1], kl[0], kl[1]};
  }

 private:
  template <class, class, class>
  friend class SymmetryEinsumPlan;
  template <class V>
  friend void ConvertSymmetryVjpInto(
      const SymmetryView<const V>& input, const SymmetryView<const V>& output,
      std::span<const std::type_identity_t<V>> seed,
      std::span<std::type_identity_t<V>> adjoint, SymmetryConversion mode);
  template <std::size_t r>
  constexpr SymmetryView(NDArray<T, r> payload,
                         std::span<const IndexSpace> spaces,
                         ArraySymmetry symmetry, SymmetryLayout layout)
      : rank_(spaces.size()),
        physical_rank_(payload.Rank()),
        symmetry_(symmetry),
        layout_(layout) {
    ArrayRequire(rank_ <= 4 && physical_rank_ <= 4 &&
                     symmetry <= ArraySymmetry::kJointExchange &&
                     layout <= SymmetryLayout::kCompositeTriangle,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::is_arithmetic_v<ValueType> ||
                     ((std::is_same_v<ValueType, std::complex<float>> ||
                       std::is_same_v<ValueType, std::complex<double>>) &&
                      symmetry != ArraySymmetry::kCoulomb) ||
                     (symmetry == ArraySymmetry::kNone &&
                      layout == SymmetryLayout::kDense),
                 ArrayErrorCode::kLayout);
    std::copy(spaces.begin(), spaces.end(), spaces_.begin());
    for (auto space : spaces) {
      ArrayRequire(space.identity != 0 && space.step != 0,
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          space.extent <= kMaxAllocation && space.first <= kMaxAllocation,
          ArrayErrorCode::kOverflow);
      if (space.extent > 1) {
        ArrayRequire(ArrayAdd(static_cast<std::ptrdiff_t>(space.first),
                              ArrayStrideProduct(space.step,
                                                 static_cast<std::ptrdiff_t>(
                                                     space.extent - 1))) >= 0,
                     ArrayErrorCode::kBounds);
      }
    }
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    std::array<std::ptrdiff_t, 4> strides{};
    std::copy(payload.shape().begin(), payload.shape().end(), shape.begin());
    std::copy(payload.strides().begin(), payload.strides().end(),
              strides.begin());
    payload_ = NDArray<T, 4>(payload.Storage(), shape, strides,
                             payload.Origin(), payload.IsConjugated());
    if (symmetry != ArraySymmetry::kNone) {
      ArrayRequire(rank_ >= 2 && spaces_[0] == spaces_[1],
                   ArrayErrorCode::kLayout);
      if (symmetry >= ArraySymmetry::kSymmetricPairs) {
        ArrayRequire(rank_ == 4 && spaces_[2] == spaces_[3],
                     ArrayErrorCode::kLayout);
      }
      if (symmetry == ArraySymmetry::kCoulomb) {
        ArrayRequire(spaces_[0] == spaces_[2], ArrayErrorCode::kLayout);
      }
    }
    std::array<std::size_t, 4> expected{};
    std::size_t expected_rank = 0;
    if (layout == SymmetryLayout::kDense) {
      expected_rank = rank_;
      for (std::size_t axis = 0; axis < rank_; ++axis) {
        expected[axis] = spaces_[axis].extent;
      }
    } else {
      ArrayRequire(symmetry != ArraySymmetry::kNone, ArrayErrorCode::kLayout);
      if (layout == SymmetryLayout::kCompositeTriangle) {
        ArrayRequire(symmetry == ArraySymmetry::kJointExchange,
                     ArrayErrorCode::kLayout);
        expected[expected_rank++] = PairCount(
            ArrayMultiply(Extent(0), Extent(2)), PairKind::kSymmetric);
      } else if (layout == SymmetryLayout::kPairTriangle) {
        ArrayRequire(symmetry == ArraySymmetry::kCoulomb,
                     ArrayErrorCode::kLayout);
        expected[expected_rank++] =
            PairCount(PairCount(Extent(0), Kind()), PairKind::kSymmetric);
      } else {
        ArrayRequire(
            symmetry != ArraySymmetry::kJointExchange &&
                ((rank_ == 4) == (symmetry >= ArraySymmetry::kSymmetricPairs)),
            ArrayErrorCode::kLayout);
        expected[expected_rank++] = PairCount(Extent(0), Kind());
        if (rank_ > 2) {
          expected[expected_rank++] =
              rank_ == 3 ? Extent(2) : PairCount(Extent(2), Kind());
        }
      }
    }
    ArrayRequire(
        physical_rank_ == expected_rank &&
            std::ranges::equal(payload.shape(),
                               std::span(expected).first(expected_rank)),
        ArrayErrorCode::kShape);
    (void)ArrayMultiply(LogicalSize(), sizeof(ValueType));
  }
  constexpr void CheckIndices(std::span<const std::size_t> indices) const {
    ArrayRequire(indices.size() == rank_, ArrayErrorCode::kShape);
    for (std::size_t axis = 0; axis < rank_; ++axis) {
      ArrayRequire(indices[axis] < spaces_[axis].extent,
                   ArrayErrorCode::kBounds);
    }
  }
  constexpr std::array<std::size_t, 4> DenseCoordinates(
      std::size_t index) const {
    std::array<std::size_t, 4> coordinate{};
    for (auto axis = rank_; axis-- > 0;) {
      coordinate[axis] = index % spaces_[axis].extent;
      index /= spaces_[axis].extent;
    }
    return coordinate;
  }
  struct Mapping {
    std::ptrdiff_t offset;
    int sign;
    bool canonical;
  };
  constexpr Mapping Map(std::array<std::size_t, 4> index) const {
    if (layout_ == SymmetryLayout::kDense) {
      std::ptrdiff_t offset = 0;
      for (std::size_t axis = 0; axis < rank_; ++axis) {
        offset +=
            static_cast<std::ptrdiff_t>(index[axis]) * payload_.strides()[axis];
      }
      return {offset, 1, true};
    }
    int sign = 1;
    bool canonical = true;
    const auto pair = [&](std::size_t i, std::size_t j, PairKind kind) {
      if (i < j) {
        std::swap(i, j);
        canonical = false;
        if (kind == PairKind::kAntisymmetric) {
          sign = -sign;
        }
      }
      if (kind == PairKind::kAntisymmetric && i == j) {
        sign = 0;
        canonical = false;
        return std::size_t{0};
      }
      // Capacity and index bounds were checked before entering this mapping.
      return i * (kind == PairKind::kSymmetric ? i + 1 : i - 1) / 2 + j;
    };
    std::size_t row = 0, column = 0;
    if (layout_ == SymmetryLayout::kCompositeTriangle) {
      row = pair(index[0] * Extent(2) + index[2],
                 index[1] * Extent(2) + index[3], PairKind::kSymmetric);
    } else {
      row = pair(index[0], index[1], Kind());
      column = rank_ == 4 ? pair(index[2], index[3], Kind()) : index[2];
      if (layout_ == SymmetryLayout::kPairTriangle) {
        row = pair(row, column, PairKind::kSymmetric);
        column = 0;
      }
    }
    return {static_cast<std::ptrdiff_t>(row) * payload_.strides()[0] +
                static_cast<std::ptrdiff_t>(column) * payload_.strides()[1],
            sign, canonical};
  }
  constexpr ValueType ReadUnchecked(std::array<std::size_t, 4> index) const {
    const auto mapped = Map(index);
    if (mapped.sign == 0) {
      return {};
    }
    const auto value = payload_.Read(mapped.offset);
    return mapped.sign == 1 ? value : -value;
  }
  NDArray<T, 4> payload_;
  std::array<IndexSpace, 4> spaces_{};
  std::size_t rank_, physical_rank_;
  ArraySymmetry symmetry_;
  SymmetryLayout layout_;
};

template <class A, class T>
void ConvertSymmetryInto(const SymmetryView<A>& input,
                         const SymmetryView<T>& output,
                         SymmetryConversion mode = SymmetryConversion::kCopy)
  requires(!std::is_const_v<T>)
{
  ArrayRequire(std::ranges::equal(input.Spaces(), output.Spaces()),
               ArrayErrorCode::kLayout);
  ArrayRequire(mode <= SymmetryConversion::kPermutationSum,
               ArrayErrorCode::kLayout);
  const auto source = input.Payload();
  const auto destination = output.Payload();
  ArrayCheckOutput(destination, source);
  ArrayCheckScratch(std::span(&input, 1), destination);
  ArrayCheckScratch(std::span(&output, 1), destination);
  const auto permutations = ArraySymmetryPermutations(output.Symmetry());
  if (mode == SymmetryConversion::kCopy) {
    const auto available = ArraySymmetryPermutations(input.Symmetry());
    for (const auto& permutation : permutations) {
      ArrayRequire(std::find(available.begin(), available.end(), permutation) !=
                       available.end(),
                   ArrayErrorCode::kLayout);
    }
    if (input.Layout() == SymmetryLayout::kPairTriangle &&
        output.Layout() == SymmetryLayout::kPairs) {
      std::size_t packed = 0;
      for (std::size_t i = 0; i < destination.shape()[0]; ++i) {
        const auto row = static_cast<std::ptrdiff_t>(i);
        for (std::size_t j = 0; j <= i; ++j, ++packed) {
          const auto column = static_cast<std::ptrdiff_t>(j);
          const T value = static_cast<T>(source.Read(
              static_cast<std::ptrdiff_t>(packed) * source.strides()[0]));
          destination.data()[row * destination.strides()[0] +
                             column * destination.strides()[1]] = value;
          if (i != j) {
            destination.data()[column * destination.strides()[0] +
                               row * destination.strides()[1]] = value;
          }
        }
      }
      return;
    }
  }
  for (std::size_t linear = 0; linear < destination.Size(); ++linear) {
    const auto index = output.Coordinates(linear);
    T value{};
    if (mode == SymmetryConversion::kCopy) {
      value = static_cast<T>(input.Read(std::span(index).first(input.Rank())));
    } else {
      for (const auto& permutation : permutations) {
        auto transformed = index;
        for (std::size_t axis = 0; axis < input.Rank(); ++axis) {
          transformed[axis] = index[permutation.axes[axis]];
        }
        const T term = static_cast<T>(
            input.Read(std::span(transformed).first(input.Rank())));
        value += permutation.sign == 1 ? term : -term;
      }
      if (mode == SymmetryConversion::kProject) {
        if constexpr (std::is_arithmetic_v<T>) {
          value /= static_cast<T>(permutations.size());
        } else {
          value /= static_cast<ArrayReal<T>>(permutations.size());
        }
      }
    }
    destination.data()[destination.LinearOffset(linear)] = value;
  }
}

template <class T>
static void CheckSymmetryDerivativeBuffers(const SymmetryView<const T>& input,
                                           const SymmetryView<const T>& output,
                                           std::span<const T> read,
                                           std::span<T> write) {
  static_assert(std::is_floating_point_v<T> ||
                std::is_same_v<T, std::complex<float>> ||
                std::is_same_v<T, std::complex<double>>);
  const auto source = input.Payload(), destination = output.Payload();
  ArrayRequire(!destination.IsConjugated(), ArrayErrorCode::kLayout);
  ArrayCheckOutput(destination, source);
  const auto check = [&](const void* p, std::size_t n) {
    ArrayRequire(
        !ArrayRangesOverlap(write.data(),
                            ArrayMultiply(write.size(), sizeof(T)), p, n),
        ArrayErrorCode::kAliasing);
  };
  check(&input, sizeof(input));
  check(&output, sizeof(output));
  check(source.Storage().data(),
        ArrayMultiply(source.Storage().size(), sizeof(T)));
  check(destination.Storage().data(),
        ArrayMultiply(destination.Storage().size(), sizeof(T)));
  check(read.data(), ArrayMultiply(read.size(), sizeof(T)));
}

// Linear coordinate transport: direction/adjoint address full input Storage;
// tangent/seed use row-major logical output-payload order, not its backing.
// Raw input derivatives follow the numeric sampling/projection map; a trusted
// symmetry declaration does not silently project its dense raw directions.
template <class T>
void ConvertSymmetryJvpInto(
    const SymmetryView<const T>& input, const SymmetryView<const T>& output,
    std::span<const std::type_identity_t<T>> direction,
    std::span<std::type_identity_t<T>> tangent,
    SymmetryConversion mode = SymmetryConversion::kCopy) {
  const auto source = input.Payload(), destination = output.Payload();
  ArrayRequire(direction.size() == source.Storage().size() &&
                   tangent.size() == destination.Size(),
               ArrayErrorCode::kShape);
  CheckSymmetryDerivativeBuffers<T>(input, output, direction, tangent);
  const auto dx = SymmetryView<const T>::Trusted(
      source.Rebind(direction, source.Origin()), input.Spaces(),
      input.Symmetry(), input.Layout());
  std::array<std::ptrdiff_t, 4> strides{};
  auto layout = std::span(strides).first(destination.Rank());
  ContiguousStrides(destination.shape(), layout);
  const auto dy = SymmetryView<T>::Trusted(
      NDArray<T>(tangent, destination.shape(), layout), output.Spaces(),
      output.Symmetry(), output.Layout());
  ConvertSymmetryInto(dx, dy, mode);
}

// True real-inner-product transpose, add-to and seed-preserving. Canonical
// sampling, normalized projection and expansion have different adjoints.
// No numeric/metadata allocation, map growth or implicit dense restore.
template <class T>
void ConvertSymmetryVjpInto(
    const SymmetryView<const T>& input, const SymmetryView<const T>& output,
    std::span<const std::type_identity_t<T>> seed,
    std::span<std::type_identity_t<T>> adjoint,
    SymmetryConversion mode = SymmetryConversion::kCopy) {
  const auto source = input.Payload(), destination = output.Payload();
  ArrayRequire(std::ranges::equal(input.Spaces(), output.Spaces()),
               ArrayErrorCode::kLayout);
  ArrayRequire(mode <= SymmetryConversion::kPermutationSum,
               ArrayErrorCode::kLayout);
  ArrayRequire(seed.size() == destination.Size() &&
                   adjoint.size() == source.Storage().size(),
               ArrayErrorCode::kShape);
  CheckSymmetryDerivativeBuffers<T>(input, output, seed, adjoint);
  const auto permutations = ArraySymmetryPermutations(output.Symmetry());
  if (mode == SymmetryConversion::kCopy) {
    const auto available = ArraySymmetryPermutations(input.Symmetry());
    for (const auto& permutation : permutations) {
      ArrayRequire(std::find(available.begin(), available.end(), permutation) !=
                       available.end(),
                   ArrayErrorCode::kLayout);
    }
  }
  const auto add = [&](const auto& index, T value) {
    const auto mapped = input.Map(index);
    if (mapped.sign) {
      const auto offset =
          ArrayAdd(static_cast<std::ptrdiff_t>(source.Origin()), mapped.offset);
      if (mapped.sign < 0) {
        value = -value;
      }
      adjoint[static_cast<std::size_t>(offset)] +=
          source.IsConjugated() ? ArrayConjugate(value) : value;
    }
  };
  for (std::size_t linear = 0; linear < destination.Size(); ++linear) {
    const auto index = output.Coordinates(linear);
    if (mode == SymmetryConversion::kCopy) {
      add(index, seed[linear]);
    } else {
      const T value =
          mode == SymmetryConversion::kProject
              ? seed[linear] / static_cast<ArrayReal<T>>(permutations.size())
              : seed[linear];
      for (const auto& permutation : permutations) {
        auto transformed = index;
        for (std::size_t axis = 0; axis < input.Rank(); ++axis) {
          transformed[axis] = index[permutation.axes[axis]];
        }
        add(transformed, permutation.sign == 1 ? value : -value);
      }
    }
  }
}

// Binary, explicit-label contractions. Planning proves output symmetry and
// fixes summation representatives; Execute only fills bounded BLAS panels.
template <class T, class A = T, class B = T>
class SymmetryEinsumPlan {
  using Labels = ArrayEinsumVector<int, 4>;
  using Coordinates = std::array<std::size_t, 8>;
  struct Binding {
    std::array<IndexSpace, 4> spaces{};
    std::array<std::ptrdiff_t, 4> strides{};
    std::size_t rank = 0, physical_rank = 0;
    ArraySymmetry symmetry{};
    SymmetryLayout layout{};
    bool conjugated = false;
    constexpr bool operator==(const Binding&) const = default;
  };
  template <class V>
  static constexpr Binding Bind(const V& view) {
    Binding binding;
    binding.rank = view.Rank();
    binding.physical_rank = view.Payload().Rank();
    binding.symmetry = view.Symmetry();
    binding.layout = view.Layout();
    binding.conjugated = view.Payload().IsConjugated();
    std::copy(view.Spaces().begin(), view.Spaces().end(),
              binding.spaces.begin());
    const auto payload = view.Payload();
    std::copy(payload.strides().begin(), payload.strides().end(),
              binding.strides.begin());
    return binding;
  }
  struct Group {
    Labels labels;
    std::array<std::size_t, 4> extents{};
    std::size_t count = 1;
    bool pair = false;
    PairKind kind = PairKind::kSymmetric;
    constexpr void Decode(std::size_t index, Coordinates& indices) const {
      if (pair) {
        const auto ij = PairCoordinates(index, extents[0], kind);
        indices[labels[0]] = ij[0];
        indices[labels[1]] = ij[1];
      } else {
        for (auto axis = labels.size(); axis-- > 0;) {
          indices[labels[axis]] = index % extents[axis];
          index /= extents[axis];
        }
      }
    }
    constexpr void Advance(Coordinates& indices) const {
      if (pair) {
        auto& i = indices[labels[0]];
        auto& j = indices[labels[1]];
        if (++j == i + (kind == PairKind::kSymmetric)) {
          ++i;
          j = 0;
        }
      } else {
        for (auto axis = labels.size(); axis-- > 0;) {
          auto& value = indices[labels[axis]];
          if (++value != extents[axis]) {
            break;
          }
          value = 0;
        }
      }
    }
  };
  struct Matrix {
    MatrixLayout layout;
    std::ptrdiff_t row = 0, column = 0;
  };

 public:
  constexpr SymmetryEinsumPlan(std::string_view equation,
                               const SymmetryView<const A>& a,
                               const SymmetryView<const B>& b,
                               const SymmetryView<T>& output,
                               EinsumExecutionPolicy execution = {},
                               std::size_t workspace_limit = kMaxAllocation)
      : bindings_{Bind(a), Bind(b), Bind(output)}, execution_(execution) {
    if (!std::is_constant_evaluated()) {
      ArrayCheckOutput(output.Payload(), a.Payload(), b.Payload());
    }
    payload_bytes_ =
        ArraySizeAdd(ArraySizeAdd(ArrayMultiply(a.Payload().Size(), sizeof(A)),
                                  ArrayMultiply(b.Payload().Size(), sizeof(B))),
                     ArrayMultiply(output.Payload().Size(), sizeof(T)));
    ArrayRequire(execution.max_threads > 0 &&
                     execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    Parse(equation);
    ProveOutput();
    const int sign_a = PairSign(0, k_.labels), sign_b = PairSign(1, k_.labels);
    if (k_.labels.size() == 2 && (sign_a || sign_b) &&
        (!sign_a || !sign_b || sign_a == sign_b)) {
      k_.pair = true;
      pair_sign_ = sign_a ? sign_a : sign_b;
      k_.kind =
          pair_sign_ < 0 ? PairKind::kAntisymmetric : PairKind::kSymmetric;
      if (sign_a == -1 && sign_b == -1) {
        multiplicity_ = 2;
      } else {
        fold_ = sign_a ? 1 : 0;
      }
    }
    for (Group* group : {&m_, &n_}) {
      const int sign = PairSign(2, group->labels);
      if (output.Layout() != SymmetryLayout::kDense && sign) {
        group->pair = true;
        group->kind =
            sign < 0 ? PairKind::kAntisymmetric : PairKind::kSymmetric;
      }
    }
    for (Group* group : {&batch_, &m_, &n_, &k_}) {
      for (std::size_t axis = 0; axis < group->labels.size(); ++axis) {
        group->extents[axis] = domains_[group->labels[axis]].extent;
      }
      group->count =
          group->pair
              ? PairCount(group->extents[0], group->kind)
              : ArrayProduct(
                    std::span(group->extents).first(group->labels.size()));
    }
    ma_ = Describe(0, m_, k_);
    mb_ = Describe(1, k_, n_);
    mc_ = Describe(2, m_, n_);
    triangle_a_ = TriangleMatrix(0, m_, k_);
    triangle_b_ = TriangleMatrix(1, k_, n_);
    if constexpr (!std::is_same_v<T, A>) {
      ma_ = {};
    }
    if constexpr (!std::is_same_v<T, B>) {
      mb_ = {};
    }
    if (fold_ == 0) {
      ma_ = {};
      triangle_a_ = false;
    } else if (fold_ == 1) {
      mb_ = {};
      triangle_b_ = false;
    }
    direct_ = ma_.layout.leading && mb_.layout.leading && mc_.layout.leading &&
              mc_.layout.operation == BlasOperation::kNone &&
              execution.threading != EinsumThreading::kBatch;
    for (auto dimension : {m_.count, n_.count, k_.count, ma_.layout.leading,
                           mb_.layout.leading, mc_.layout.leading}) {
      ArrayRequire(dimension <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
    }
    operations_ = 2.L * batch_.count * m_.count * n_.count * k_.count;
    if (batch_.count == 0 || m_.count == 0 || n_.count == 0 || k_.count == 0) {
      return;
    }
    output_direct_ =
        mc_.layout.leading && mc_.layout.operation == BlasOperation::kNone;
    const bool tiled = execution.threading == EinsumThreading::kBatch;
    tile_ = {
        output_direct_ && ma_.layout.leading && !tiled
            ? m_.count
            : std::min(m_.count, tiled ? std::size_t{64} : std::size_t{512}),
        output_direct_ && mb_.layout.leading && !tiled
            ? n_.count
            : std::min(n_.count, tiled ? std::size_t{64} : std::size_t{512}),
        std::min(k_.count, std::size_t{128})};
    SelectSchedule();
    if (direct_) {
      return;
    }
    for (;;) {
      memory_ = {};
      (void)memory_.Add(
          std::array{ma_.layout.leading ? 0 : tile_[0], tile_[2]});
      (void)memory_.Add(
          std::array{mb_.layout.leading ? 0 : tile_[2], tile_[1]});
      (void)memory_.Add(std::array{output_direct_ ? 0 : tile_[0], tile_[1]});
      (void)memory_.Add(std::array<std::size_t, 1>{0});
      if (ArrayMultiply(memory_.Bytes(), Workers()) <= workspace_limit) {
        break;
      }
      const auto a_size = ma_.layout.leading ? 0 : tile_[0] * tile_[2];
      const auto b_size = mb_.layout.leading ? 0 : tile_[1] * tile_[2];
      const auto c_size = output_direct_ ? 0 : tile_[0] * tile_[1];
      const std::array saving{tile_[0] > 1 ? a_size + c_size : 0,
                              tile_[1] > 1 ? b_size + c_size : 0,
                              tile_[2] > 1 ? a_size + b_size : 0};
      const auto largest = std::max_element(saving.begin(), saving.end());
      if (*largest) {
        auto& extent = tile_[largest - saving.begin()];
        extent = (extent + 1) / 2;
      } else if (execution.threading == EinsumThreading::kAuto &&
                 schedule_.threading == EinsumThreading::kBatch &&
                 schedule_.threads > 1) {
        schedule_.threads = (schedule_.threads + 1) / 2;
      } else {
        ArrayRequire(false, ArrayErrorCode::kWorkspace);
      }
    }
    (void)ArrayMultiply(ArrayMultiply(batch_.count, Tiles(m_.count, tile_[0])),
                        Tiles(n_.count, tile_[1]));
  }
  constexpr std::size_t WorkspaceElements() const {
    return memory_.elements * Workers();
  }
  constexpr std::size_t WorkspaceBytes() const {
    return memory_.Bytes() * Workers();
  }
  constexpr std::size_t PackingBytes() const {
    return (memory_.counts[0] + memory_.counts[1]) * sizeof(T) * Workers();
  }
  constexpr long double Operations() const {
    return operations_;
  }
  constexpr std::size_t PayloadBytes() const {
    return payload_bytes_;
  }
  constexpr std::size_t MetadataBytes() const {
    return sizeof(*this);
  }
  // Traffic estimates include repeated panels; peak packing is a subset of
  // WorkspaceBytes. No persistent numerical cache is included or allocated.
  constexpr long double PackingTraffic() const {
    if (direct_ || !operations_) {
      return 0;
    }
    return 2.L * sizeof(T) * batch_.count * k_.count *
           ((ma_.layout.leading ? 0.L
                                : m_.count * static_cast<long double>(
                                                 Tiles(n_.count, tile_[1]))) +
            (mb_.layout.leading ? 0.L
                                : n_.count * static_cast<long double>(
                                                 Tiles(m_.count, tile_[0]))));
  }
  constexpr long double MergeTraffic() const {
    return output_direct_ || direct_
               ? 0.L
               : 3.L * sizeof(T) * batch_.count * m_.count * n_.count;
  }
  constexpr long double MappingOperations() const {
    return PackingTraffic() / (2 * sizeof(T)) * 4;
  }
  constexpr bool Direct() const {
    return direct_;
  }
  constexpr EinsumSchedule Schedule() const {
    return schedule_;
  }
  constexpr std::array<std::size_t, 3> PanelShape() const {
    return direct_ ? std::array{m_.count, n_.count, k_.count} : tile_;
  }
  struct ReductionRange {
    std::size_t begin = 0, end = 0, step = 1;
  };
  constexpr std::size_t ReductionPanels() const {
    return tile_[2] ? Tiles(k_.count, tile_[2]) : 0;
  }
  // Bindings include scientific versions and strides, not numerical pointers:
  // changing t2 values never reuses a stale value cache.
  void Execute(const SymmetryView<const A>& a, const SymmetryView<const B>& b,
               const SymmetryView<T>& output, std::span<T> workspace = {},
               T alpha = T{1}, T beta = T{}) const {
    ExecuteImpl<false>(a, b, output, workspace, {0, ReductionPanels(), 1},
                       alpha, beta);
  }
  // Canonical payload contribution; only the sum of a complete, disjoint
  // panel cover represents the full tensor. beta is applied once per call.
  void ExecutePartial(const SymmetryView<const A>& a,
                      const SymmetryView<const B>& b,
                      const SymmetryView<T>& output, ReductionRange range,
                      std::span<T> workspace = {}, T alpha = T{1},
                      T beta = T{}) const {
    ExecuteImpl<true>(a, b, output, workspace, range, alpha, beta);
  }

 private:
  template <bool partial>
  void ExecuteImpl(const SymmetryView<const A>& a,
                   const SymmetryView<const B>& b,
                   const SymmetryView<T>& output, std::span<T> workspace,
                   ReductionRange range, T alpha, T beta) const {
    if constexpr (partial) {
      ArrayRequire(range.begin <= range.end && range.step > 0 &&
                       range.end <= ReductionPanels(),
                   ArrayErrorCode::kShape);
    }
    ArrayRequire(Bind(a) == bindings_[0] && Bind(b) == bindings_[1] &&
                     Bind(output) == bindings_[2],
                 ArrayErrorCode::kLayout);
    const auto pa = a.Payload();
    const auto pb = b.Payload();
    const auto pc = output.Payload();
    ArrayCheckOutput(pc, pa, pb);
    ArrayRequire(workspace.size() >= WorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    workspace = workspace.first(WorkspaceElements());
    ArrayCheckScratch(workspace, pa, pb, pc);
    const auto metadata = [&](const auto& object) {
      const auto bytes = std::as_bytes(std::span(&object, 1));
      ArrayCheckScratch(bytes, pc);
      ArrayRequire(
          !ArrayRangesOverlap(bytes.data(), bytes.size(), workspace.data(),
                              workspace.size_bytes()),
          ArrayErrorCode::kAliasing);
    };
    metadata(*this);
    metadata(a);
    metadata(b);
    metadata(output);
    if (pc.Size() == 0) {
      return;
    }
    if (alpha == T{} || k_.count == 0 ||
        (partial && range.begin == range.end)) {
      CopyInto(pc, pc, T{}, beta);
      return;
    }
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    bool nested = false, concurrent = false;
#ifdef _OPENMP
    nested = omp_get_level() != 0;
    concurrent = omp_get_num_threads() > 1;
#endif
    auto schedule = nested ? EinsumSchedule{} : schedule_;
    const int threads =
        schedule.threading == EinsumThreading::kBatch ? 1 : schedule.threads;
    const bool parallel =
        concurrent ||
        (schedule.threading == EinsumThreading::kBatch && schedule.threads > 1);
    ArrayRequire(
        backend.SupportsThreads(threads) &&
            (!parallel || backend.concurrent_calls == BlasSupport::kSupported),
        ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_OPENBLAS)
    ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                     openblas_get_num_threads() == backend.fixed_threads,
                 ArrayErrorCode::kBackend);
#endif
    if (!direct_) {
      for (std::size_t slot = 0; slot < memory_.used; ++slot) {
        (void)memory_.Bind(workspace.first(memory_.elements), slot);
      }
    }
    const auto execute = [&](auto gemm) {
      if (direct_) {
        if constexpr (std::is_same_v<A, T> && std::is_same_v<B, T>) {
          BlasThreadScope scope(backend.local_thread_override ? threads : 0);
          if constexpr (partial) {
            const auto panels = (range.end - range.begin) / range.step +
                                ((range.end - range.begin) % range.step != 0);
            for (std::size_t i = 0; i < panels; ++i) {
              const auto k0 = (range.begin + i * range.step) * tile_[2];
              const auto depth = std::min(tile_[2], k_.count - k0);
              ArrayRequire(
                  gemm(ma_.layout.operation, mb_.layout.operation, m_.count,
                       n_.count, depth, alpha * static_cast<T>(multiplicity_),
                       pa.data() + k0 * ma_.column, ma_.layout.leading,
                       pb.data() + k0 * mb_.row, mb_.layout.leading,
                       i ? T{1} : beta, pc.data(), mc_.layout.leading),
                  ArrayErrorCode::kBackend);
            }
          } else {
            ArrayRequire(
                gemm(ma_.layout.operation, mb_.layout.operation, m_.count,
                     n_.count, k_.count, alpha * static_cast<T>(multiplicity_),
                     pa.data(), ma_.layout.leading, pb.data(),
                     mb_.layout.leading, beta, pc.data(), mc_.layout.leading),
                ArrayErrorCode::kBackend);
          }
        }
        return;
      }
      const auto nm = Tiles(m_.count, tile_[0]);
      const auto nn = Tiles(n_.count, tile_[1]);
      const auto tasks = batch_.count * nm * nn;
      const auto run = [&](std::size_t task, std::span<T> scratch) {
        const auto m0 = task / nn % nm * tile_[0], n0 = task % nn * tile_[1];
        const auto rows = std::min(tile_[0], m_.count - m0);
        const auto columns = std::min(tile_[1], n_.count - n0);
        Coordinates base{};
        batch_.Decode(task / (nm * nn), base);
        T* result = output_direct_ ? pc.data() + m0 * mc_.row + n0 * mc_.column
                                   : scratch.data() + memory_.offsets[2];
        const auto leading = output_direct_ ? mc_.layout.leading : columns;
        const auto panels = (range.end - range.begin) / range.step +
                            ((range.end - range.begin) % range.step != 0);
        for (std::size_t i = 0; i < panels; ++i) {
          const auto k0 = (range.begin + i * range.step) * tile_[2];
          const auto depth = std::min(tile_[2], k_.count - k0);
          const T* left = nullptr;
          const T* right = nullptr;
          auto la = ma_.layout, lb = mb_.layout;
          if constexpr (std::is_same_v<A, T>) {
            if (la.leading) {
              left = pa.data() + m0 * ma_.row + k0 * ma_.column;
            }
          }
          if constexpr (std::is_same_v<B, T>) {
            if (lb.leading) {
              right = pb.data() + k0 * mb_.row + n0 * mb_.column;
            }
          }
          if (!la.leading) {
            T* panel = scratch.data() + memory_.offsets[0];
            if (triangle_a_) {
              PackTriangle(a, m0, k0, rows, depth, panel);
            } else {
              Pack(a, 0, m_, k_, m0, k0, rows, depth, base, panel);
            }
            left = panel;
            la = {BlasOperation::kNone, depth};
          }
          if (!lb.leading) {
            T* panel = scratch.data() + memory_.offsets[1];
            if (triangle_b_) {
              PackTriangle(b, k0, n0, depth, columns, panel);
            } else {
              Pack(b, 1, k_, n_, k0, n0, depth, columns, base, panel);
            }
            right = panel;
            lb = {BlasOperation::kNone, columns};
          }
          if (!gemm(la.operation, lb.operation, rows, columns, depth,
                    alpha * static_cast<T>(multiplicity_), left, la.leading,
                    right, lb.leading,
                    i                ? T{1}
                    : output_direct_ ? beta
                                     : T{},
                    result, leading)) {
            return false;
          }
        }
        if (output_direct_) {
          return true;
        }
        auto index = base;
        m_.Decode(m0, index);
        for (std::size_t row = 0; row < rows; ++row, m_.Advance(index)) {
          n_.Decode(n0, index);
          for (std::size_t col = 0; col < columns; ++col, n_.Advance(index)) {
            const auto mapped = output.Map(OperandIndices(2, index));
            if (mapped.canonical && mapped.sign == 1) {
              auto& value = pc.data()[mapped.offset];
              value = beta == T{} ? result[row * columns + col]
                                  : result[row * columns + col] + beta * value;
            }
          }
        }
        return true;
      };
      bool ok = true;
#ifdef _OPENMP
      if (schedule.threading == EinsumThreading::kBatch &&
          schedule.threads > 1) {
#pragma omp parallel num_threads(schedule.threads) reduction(&& : ok)
        {
          BlasThreadScope scope(backend.local_thread_override ? 1 : 0);
          const auto scratch = workspace.subspan(
              static_cast<std::size_t>(omp_get_thread_num()) * memory_.elements,
              memory_.elements);
#pragma omp for schedule(static)
          for (std::size_t task = 0; task < tasks; ++task) {
            ok &= run(task, scratch);
          }
        }
      } else
#endif
      {
        BlasThreadScope scope(backend.local_thread_override ? threads : 0);
        for (std::size_t task = 0; task < tasks; ++task) {
          ok &= run(task, workspace.first(memory_.elements));
        }
      }
      ArrayRequire(ok, ArrayErrorCode::kBackend);
    };
#if defined(AUTOQC_RUNTIME_SIMD)
    if constexpr (BlasCapabilitiesFor<T>().backend == BlasBackend::kNative &&
                  (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                   std::is_same_v<T, std::complex<float>> ||
                   std::is_same_v<T, std::complex<double>>)) {
      execute(BlasRuntimeGemm<T>());
      return;
    }
#endif
    execute([](auto... args) { return BlasGemm(args...); });
  }

  static constexpr bool Has(const Labels& labels, int label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
  }
  static constexpr std::size_t Tiles(std::size_t n, std::size_t tile) {
    return n / tile + (n % tile != 0);
  }
  constexpr std::size_t Workers() const {
    return schedule_.threading == EinsumThreading::kBatch ? schedule_.threads
                                                          : 1;
  }
  constexpr int PairSign(std::size_t operand, const Labels& labels) const {
    if (labels.size() != 2) {
      return 0;
    }
    const auto permutations =
        ArraySymmetryPermutations(bindings_[operand].symmetry);
    for (const auto& permutation : permutations) {
      bool matches = true;
      for (std::size_t axis = 0; axis < labels_[operand].size(); ++axis) {
        const int id = labels_[operand][axis];
        const int other = id == labels[0]   ? labels[1]
                          : id == labels[1] ? labels[0]
                                            : id;
        matches &= labels_[operand][permutation.axes[axis]] == other;
      }
      if (matches) {
        return permutation.sign;
      }
    }
    return 0;
  }
  constexpr void Parse(std::string_view equation) {
    ArrayEinsumVector<char, 8> names;
    std::size_t operand = 0;
    for (std::size_t pos = 0; pos < equation.size(); ++pos) {
      const char c = equation[pos];
      if (c == ' ' || c == '\t' || c == '\n') {
        continue;
      }
      if (c == ',' || c == '-') {
        if (c == ',') {
          ArrayRequire(operand == 0, ArrayErrorCode::kExpression);
        } else {
          ArrayRequire(operand == 1 && pos + 1 < equation.size() &&
                           equation[pos + 1] == '>',
                       ArrayErrorCode::kExpression);
          ++pos;
        }
        ++operand;
        continue;
      }
      ArrayRequire((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'),
                   ArrayErrorCode::kExpression);
      const auto found = std::find(names.begin(), names.end(), c);
      const auto id = static_cast<int>(found - names.begin());
      if (found == names.end()) {
        ArrayRequire(operand != 2, ArrayErrorCode::kExpression);
        names.push_back(c);
      }
      auto& labels = labels_[operand];
      ArrayRequire(!Has(labels, id) && labels.size() < bindings_[operand].rank,
                   ArrayErrorCode::kExpression);
      const auto space = bindings_[operand].spaces[labels.size()];
      if (domains_[id].identity) {
        ArrayRequire(domains_[id] == space, ArrayErrorCode::kLayout);
      } else {
        domains_[id] = space;
      }
      labels.push_back(id);
    }
    ArrayRequire(operand == 2, ArrayErrorCode::kExpression);
    for (std::size_t i = 0; i < 3; ++i) {
      ArrayRequire(labels_[i].size() == bindings_[i].rank,
                   ArrayErrorCode::kExpression);
    }
    for (int id : labels_[2]) {
      const bool a = Has(labels_[0], id), b = Has(labels_[1], id);
      (a && b ? batch_ : a ? m_ : n_).labels.push_back(id);
    }
    for (int id : labels_[0]) {
      if (!Has(labels_[2], id)) {
        ArrayRequire(Has(labels_[1], id), ArrayErrorCode::kExpression);
        k_.labels.push_back(id);
      }
    }
    for (int id : labels_[1]) {
      ArrayRequire(Has(labels_[0], id) || Has(labels_[2], id),
                   ArrayErrorCode::kExpression);
    }
  }
  constexpr void ProveOutput() const {
    const auto sign = [&](std::size_t operand, const std::array<int, 8>& map) {
      for (const auto& permutation :
           ArraySymmetryPermutations(bindings_[operand].symmetry)) {
        bool equal = true;
        for (std::size_t axis = 0; axis < labels_[operand].size(); ++axis) {
          equal &= map[labels_[operand][axis]] ==
                   labels_[operand][permutation.axes[axis]];
        }
        if (equal) {
          return permutation.sign;
        }
      }
      return 0;
    };
    for (const auto& permutation :
         ArraySymmetryPermutations(bindings_[2].symmetry)) {
      std::array<int, 8> map{0, 1, 2, 3, 4, 5, 6, 7};
      for (std::size_t axis = 0; axis < labels_[2].size(); ++axis) {
        map[labels_[2][axis]] = labels_[2][permutation.axes[axis]];
      }
      auto contracted = k_.labels;
      std::sort(contracted.begin(), contracted.end());
      bool proved = false;
      do {
        bool same_domains = true;
        for (std::size_t axis = 0; axis < k_.labels.size(); ++axis) {
          const auto id = k_.labels[axis];
          map[id] = contracted[axis];
          same_domains &= domains_[id] == domains_[contracted[axis]];
        }
        proved |=
            same_domains && sign(0, map) * sign(1, map) == permutation.sign;
      } while (!proved &&
               std::next_permutation(contracted.begin(), contracted.end()));
      ArrayRequire(proved, ArrayErrorCode::kLayout);
    }
  }
  constexpr Matrix Describe(std::size_t operand, const Group& rows,
                            const Group& columns) const {
    if (!batch_.labels.empty()) {
      return {};
    }
    const auto& spec = bindings_[operand];
    const auto stride =
        [&](const Group& group) -> std::optional<std::ptrdiff_t> {
      if (group.labels.empty()) {
        return 0;
      }
      if (spec.layout == SymmetryLayout::kPairs) {
        if (group.pair) {
          for (std::size_t axis : {std::size_t{0}, std::size_t{2}}) {
            if (axis + 1 < spec.rank &&
                group.labels[0] == labels_[operand][axis] &&
                group.labels[1] == labels_[operand][axis + 1]) {
              return spec.strides[axis / 2];
            }
          }
        } else if (spec.rank == 3 && group.labels.size() == 1 &&
                   group.labels[0] == labels_[operand][2]) {
          return spec.strides[1];
        }
        return {};
      }
      if (spec.layout != SymmetryLayout::kDense || group.pair) {
        return {};
      }
      std::ptrdiff_t step = 0;
      std::size_t run = 1;
      for (auto i = group.labels.size(); i-- > 0;) {
        const auto axis = std::find(labels_[operand].begin(),
                                    labels_[operand].end(), group.labels[i]) -
                          labels_[operand].begin();
        if (group.extents[i] <= 1) {
          continue;
        }
        if (run == 1) {
          step = spec.strides[axis];
        } else if (run > static_cast<std::size_t>(
                             std::numeric_limits<std::ptrdiff_t>::max()) ||
                   spec.strides[axis] !=
                       ArrayStrideProduct(step,
                                          static_cast<std::ptrdiff_t>(run))) {
          return {};
        }
        run = ArrayMultiply(run, group.extents[i]);
      }
      return step;
    };
    const auto sr = stride(rows), sc = stride(columns);
    if (!sr || !sc) {
      return {};
    }
    Matrix matrix{{}, *sr, *sc};
    const bool conjugated = spec.conjugated && !std::is_arithmetic_v<T>;
    if (!conjugated && (columns.count <= 1 || *sc == 1) &&
        (rows.count <= 1 ||
         *sr >= static_cast<std::ptrdiff_t>(columns.count))) {
      matrix.layout = {BlasOperation::kNone,
                       rows.count <= 1 ? std::max(columns.count, std::size_t{1})
                                       : static_cast<std::size_t>(*sr)};
    } else if ((rows.count <= 1 || *sr == 1) &&
               (columns.count <= 1 ||
                *sc >= static_cast<std::ptrdiff_t>(rows.count))) {
      matrix.layout = {
          conjugated ? BlasOperation::kAdjoint : BlasOperation::kTranspose,
          columns.count <= 1 ? std::max(rows.count, std::size_t{1})
                             : static_cast<std::size_t>(*sc)};
    }
    return matrix;
  }
  constexpr bool TriangleMatrix(std::size_t operand, const Group& rows,
                                const Group& columns) const {
    if (bindings_[operand].layout != SymmetryLayout::kPairTriangle ||
        !rows.pair || !columns.pair || !batch_.labels.empty()) {
      return false;
    }
    const auto& labels = labels_[operand];
    return (rows.labels[0] == labels[0] && rows.labels[1] == labels[1] &&
            columns.labels[0] == labels[2] && columns.labels[1] == labels[3]) ||
           (rows.labels[0] == labels[2] && rows.labels[1] == labels[3] &&
            columns.labels[0] == labels[0] && columns.labels[1] == labels[1]);
  }
  template <class V>
  static void PackTriangle(const V& view, std::size_t row0, std::size_t column0,
                           std::size_t rows, std::size_t columns, T* panel) {
    const auto payload = view.Payload();
    const auto stride = payload.strides()[0];
    const auto* source = payload.data();
    for (std::size_t i = 0; i < rows; ++i) {
      const auto row = row0 + i;
      const auto lower =
          std::min(columns, row >= column0 ? row - column0 + 1 : 0);
      const auto base = PairCount(row, PairKind::kSymmetric) + column0;
      std::size_t copied = 0;
      if constexpr (std::is_same_v<T, typename V::ValueType>) {
        if (stride == 1) {
          std::copy_n(source + base, lower, panel + i * columns);
          copied = lower;
        }
      }
      for (std::size_t j = copied; j < lower; ++j) {
        panel[i * columns + j] = static_cast<T>(
            payload.Read(static_cast<std::ptrdiff_t>(base + j) * stride));
      }
      auto address = PairCount(column0 + lower, PairKind::kSymmetric) + row;
      for (std::size_t j = lower; j < columns; ++j) {
        panel[i * columns + j] = static_cast<T>(
            payload.Read(static_cast<std::ptrdiff_t>(address) * stride));
        address += column0 + j + 1;
      }
    }
  }
  constexpr void SelectSchedule() {
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    const int inner = backend.local_thread_override ? execution_.max_threads
                                                    : backend.fixed_threads;
    const auto tiles =
        direct_ ? std::size_t{1}
                : ArrayMultiply(
                      ArrayMultiply(batch_.count, Tiles(m_.count, tile_[0])),
                      Tiles(n_.count, tile_[1]));
#ifdef _OPENMP
    const int outer = static_cast<int>(
        std::min(tiles, static_cast<std::size_t>(execution_.max_threads)));
#else
    const int outer = 1;
#endif
    const bool can_outer =
        backend.SupportsThreads(1) &&
        (outer == 1 || backend.concurrent_calls == BlasSupport::kSupported);
    const bool can_inner =
        inner <= execution_.max_threads && backend.SupportsThreads(inner);
    // Nominal operations/byte costs choose scheduling, never mathematical
    // reductions. Panel mapping/merge remains serial inside a BLAS call.
    const auto mapping = PackingTraffic() * 2 + MergeTraffic();
    const auto outer_cost =
        (operations_ + mapping) / std::max(outer, 1) + 32768.L * outer;
    const auto inner_cost =
        operations_ / std::max(inner, 1) + mapping + 16384.L * inner * tiles;
    if (execution_.threading == EinsumThreading::kSerial) {
      ArrayRequire(backend.SupportsThreads(1), ArrayErrorCode::kBackend);
    } else if (execution_.threading == EinsumThreading::kBatch ||
               (execution_.threading == EinsumThreading::kAuto && !direct_ &&
                can_outer && outer > 1 &&
                (!can_inner || outer_cost < inner_cost))) {
      ArrayRequire(can_outer, ArrayErrorCode::kBackend);
#ifdef _OPENMP
      schedule_ = {EinsumThreading::kBatch, outer};
#else
      ArrayRequire(outer == 1, ArrayErrorCode::kBackend);
#endif
    } else {
      ArrayRequire(can_inner, ArrayErrorCode::kBackend);
      schedule_ = {
          inner == 1 ? EinsumThreading::kSerial : EinsumThreading::kGemm,
          inner};
    }
  }
  constexpr std::array<std::size_t, 4> OperandIndices(
      std::size_t operand, const Coordinates& indices) const {
    std::array<std::size_t, 4> result{};
    for (std::size_t axis = 0; axis < labels_[operand].size(); ++axis) {
      result[axis] = indices[labels_[operand][axis]];
    }
    return result;
  }
  template <class V>
  void Pack(const V& view, int operand, const Group& rows, const Group& columns,
            std::size_t row0, std::size_t column0, std::size_t nr,
            std::size_t nc, Coordinates base, T* panel) const {
    // Fold all RHS values for one density pair using two affine rows.
    if (fold_ == operand && view.Layout() == SymmetryLayout::kDense &&
        view.Rank() == 3 && rows.pair && columns.labels.size() == 1 &&
        rows.labels[0] == labels_[operand][0] &&
        rows.labels[1] == labels_[operand][1] &&
        rows.labels[0] == k_.labels[0] && rows.labels[1] == k_.labels[1] &&
        columns.labels[0] == labels_[operand][2]) {
      const auto payload = view.Payload();
      rows.Decode(row0, base);
      const auto strides = payload.strides();
      for (std::size_t row = 0; row < nr; ++row, rows.Advance(base)) {
        const auto i = static_cast<std::ptrdiff_t>(base[rows.labels[0]]);
        const auto j = static_cast<std::ptrdiff_t>(base[rows.labels[1]]);
        const auto offset = i * strides[0] + j * strides[1];
        const auto swapped = j * strides[0] + i * strides[1];
        for (std::size_t col = 0; col < nc; ++col) {
          const auto position =
              static_cast<std::ptrdiff_t>(column0 + col) * strides[2];
          T value = static_cast<T>(payload.Read(offset + position));
          if (i != j) {
            value += static_cast<T>(pair_sign_) *
                     static_cast<T>(payload.Read(swapped + position));
          }
          panel[row * nc + col] = value;
        }
      }
      return;
    }
    const auto fill = [&](auto read) {
      rows.Decode(row0, base);
      for (std::size_t row = 0; row < nr; ++row, rows.Advance(base)) {
        columns.Decode(column0, base);
        for (std::size_t col = 0; col < nc; ++col, columns.Advance(base)) {
          T value = read(base);
          if (fold_ == operand && base[k_.labels[0]] != base[k_.labels[1]]) {
            auto swapped = base;
            std::swap(swapped[k_.labels[0]], swapped[k_.labels[1]]);
            value += static_cast<T>(pair_sign_) * read(swapped);
          }
          panel[row * nc + col] = value;
        }
      }
    };
    // Dispatch once per panel. Hot pair reads need neither a group interpreter
    // nor repeated checked triangular arithmetic after descriptor validation.
    if ((view.Layout() == SymmetryLayout::kPairs ||
         view.Layout() == SymmetryLayout::kPairTriangle) &&
        view.Rank() == 4) {
      const auto payload = view.Payload();
      const auto& axes = labels_[operand];
      const auto pairs = [&]<bool antisymmetric, bool triangle>() {
        fill([&](const Coordinates& indices) {
          auto i = indices[axes[0]], j = indices[axes[1]], a = indices[axes[2]],
               b = indices[axes[3]];
          const bool negative = (i < j) != (a < b);
          if constexpr (antisymmetric) {
            if (i == j || a == b) {
              return T{};
            }
          }
          if (i < j) {
            std::swap(i, j);
          }
          if (a < b) {
            std::swap(a, b);
          }
          const auto p = i * (antisymmetric ? i - 1 : i + 1) / 2 + j;
          const auto q = a * (antisymmetric ? a - 1 : a + 1) / 2 + b;
          std::ptrdiff_t offset;
          if constexpr (triangle) {
            const auto row = std::max(p, q), column = std::min(p, q);
            const auto base =
                row % 2 ? row * ((row + 1) / 2) : (row / 2) * (row + 1);
            offset = static_cast<std::ptrdiff_t>(base + column) *
                     payload.strides()[0];
          } else {
            offset = static_cast<std::ptrdiff_t>(p) * payload.strides()[0] +
                     static_cast<std::ptrdiff_t>(q) * payload.strides()[1];
          }
          T value = static_cast<T>(payload.Read(offset));
          return antisymmetric && negative ? -value : value;
        });
      };
      if (view.Layout() == SymmetryLayout::kPairTriangle) {
        pairs.template operator()<false, true>();
      } else if (view.Kind() == PairKind::kAntisymmetric) {
        pairs.template operator()<true, false>();
      } else {
        pairs.template operator()<false, false>();
      }
    } else {
      fill([&](const Coordinates& indices) {
        return static_cast<T>(
            view.ReadUnchecked(OperandIndices(operand, indices)));
      });
    }
  }
  std::array<Binding, 3> bindings_;
  std::array<Labels, 3> labels_;
  std::array<IndexSpace, 8> domains_{};
  Group batch_, m_, n_, k_;
  Matrix ma_, mb_, mc_;
  EinsumExecutionPolicy execution_;
  EinsumSchedule schedule_{};
  TensorMemoryPlan<T, 4> memory_;
  std::array<std::size_t, 3> tile_{1, 1, 1};
  int fold_ = -1, pair_sign_ = 1, multiplicity_ = 1;
  bool direct_ = false, output_direct_ = false, triangle_a_ = false,
       triangle_b_ = false;
  std::size_t payload_bytes_ = 0;
  long double operations_ = 0;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_SYMMETRY_HPP
