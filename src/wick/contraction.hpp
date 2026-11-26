#ifndef AUTOQC_WICK_CONTRACTION_HPP
#define AUTOQC_WICK_CONTRACTION_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/ndarray.hpp"

namespace autoqc {

constexpr std::size_t WickCombinationCount(std::size_t n, std::size_t k) {
  static constexpr auto kSmall = [] {
    constexpr std::size_t kRows = 17;
    std::array<std::array<std::size_t, kRows>, kRows> values{};
    values[0][0] = 1;
    for (std::size_t row = 1; row < values.size(); ++row) {
      values[row][0] = 1;
      for (std::size_t column = 1; column <= row; ++column) {
        values[row][column] =
            values[row - 1][column - 1] + values[row - 1][column];
      }
    }
    return values;
  }();
  if (n < kSmall.size()) {
    return k <= n ? kSmall[n][k] : 0;
  }
  ArrayRequire(n <= kMaxAllocation, ArrayErrorCode::kOverflow);
  if (k > n) {
    return 0;
  }
  k = std::min(k, n - k);
  std::size_t result = 1;
  for (std::size_t i = 1; i <= k; ++i) {
    auto numerator = n - k + i, denominator = i;
    const auto a = std::gcd(numerator, denominator);
    numerator /= a;
    denominator /= a;
    const auto b = std::gcd(result, denominator);
    result /= b;
    denominator /= b;
    ArrayRequire(denominator == 1, ArrayErrorCode::kOverflow);
    result = ArrayMultiply(result, numerator);
  }
  return result;
}

// General fermionic T_rank, not spatial RCC or PSA coordinates. Increasing
// hole/particle tuples use colex order sum_j C(index[j],j+1); payloads are raw
// representatives, without factorial weights. No group/permutation table.
template <std::size_t rank>
class WickExcitationLayout {
  static_assert(rank > 0 && rank <= kMaxAllocation / 2);

 public:
  constexpr WickExcitationLayout(std::size_t occupied, std::size_t virtuals)
      : packed_{WickCombinationCount(occupied, rank),
                WickCombinationCount(virtuals, rank)} {
    std::fill_n(shape_.begin(), rank, occupied);
    std::fill(shape_.begin() + rank, shape_.end(), virtuals);
    (void)Elements();
  }
  constexpr const std::array<std::size_t, 2 * rank>& Shape() const& {
    return shape_;
  }
  const std::array<std::size_t, 2 * rank>& Shape() const&& = delete;
  constexpr const std::array<std::size_t, 2>& PackedShape() const& {
    return packed_;
  }
  const std::array<std::size_t, 2>& PackedShape() const&& = delete;
  constexpr std::size_t Elements() const {
    return ArrayMultiply(packed_[0], packed_[1]);
  }
  constexpr std::size_t FullElements() const {
    return ArrayProduct(shape_);
  }
  constexpr std::array<std::size_t, 2 * rank> Coordinates(
      std::size_t linear) const {
    ArrayRequire(linear < Elements(), ArrayErrorCode::kBounds);
    std::array<std::size_t, 2 * rank> at{};
    for (std::size_t group = 0; group < 2; ++group) {
      auto code = group ? linear % packed_[1] : linear / packed_[1];
      auto high = shape_[group * rank];
      for (auto k = rank; k > 0; --k) {
        auto low = k - 1;
        while (low + 1 < high) {
          const auto mid = low + (high - low) / 2;
          if (WickCombinationCount(mid, k) <= code) {
            low = mid;
          } else {
            high = mid;
          }
        }
        at[group * rank + k - 1] = low;
        code -= WickCombinationCount(low, k);
        high = low;
      }
    }
    return at;
  }
  constexpr std::pair<std::size_t, int> Map(
      std::array<std::size_t, 2 * rank> at) const {
    for (std::size_t a = 0; a < at.size(); ++a) {
      ArrayRequire(at[a] < shape_[a], ArrayErrorCode::kBounds);
    }
    std::array<std::size_t, 2> pair{};
    int sign = 1;
    for (std::size_t group = 0; group < 2; ++group) {
      const auto begin = group * rank;
      for (std::size_t a = 1; a < rank; ++a) {
        for (auto b = a; b > 0 && at[begin + b] < at[begin + b - 1]; --b) {
          std::swap(at[begin + b], at[begin + b - 1]);
          sign = -sign;
        }
      }
      for (std::size_t a = 0; a < rank; ++a) {
        if (a && at[begin + a] == at[begin + a - 1]) {
          return {0, 0};
        }
        pair[group] = ArraySizeAdd(pair[group],
                                   WickCombinationCount(at[begin + a], a + 1));
      }
    }
    return {ArraySizeAdd(ArrayMultiply(pair[0], packed_[1]), pair[1]), sign};
  }

  // Explicit full output only: no hidden restore or numerical allocation.
  // Select samples canonical components; it does not project arbitrary data.
  template <class T>
  void ExpandInto(const NDArray<const T, 2>& source,
                  const NDArray<T, 2 * rank>& output) const {
    CheckShapes(source, output);
    ArrayRequire(!output.IsConjugated(), ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, source);
    CheckMetadata(output.Storage(), source, output);
    if constexpr (rank >= 3) {
      if (output.Size() == 0) {
        return;
      }
      if (Elements() == 0) {
        FillInto(output, T{});
        return;
      }
      double density = 1;
      for (std::size_t i = 1; i < rank; ++i) {
        density *= (1. - static_cast<double>(i) / double(shape_[0])) *
                   (1. - static_cast<double>(i) / double(shape_[rank]));
      }
      // Avoid mapping Pauli zeros; enumerate only signed valid permutations.
      if (density < .25) {
        FillInto(output, T{});
        const auto parity = [](std::span<const std::size_t> indices) {
          int sign = 1;
          for (std::size_t i = 0; i < indices.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
              if (indices[j] > indices[i]) {
                sign = -sign;
              }
            }
          }
          return sign;
        };
        for (std::size_t p = 0; p < Elements(); ++p) {
          auto at = Coordinates(p);
          const auto holes = std::span(at).first(rank);
          const auto particles = std::span(at).last(rank);
          const auto value = source.Read(
              source.Offset(std::array{p / packed_[1], p % packed_[1]}));
          do {
            const auto sign = parity(holes);
            do {
              output.data()[output.Offset(at)] =
                  T(sign * parity(particles)) * value;
            } while (std::next_permutation(particles.begin(), particles.end()));
          } while (std::next_permutation(holes.begin(), holes.end()));
        }
        return;
      }
    }
    for (std::size_t p = 0; p < output.Size(); ++p) {
      const auto [index, sign] = Map(FullCoordinates(p));
      output.data()[output.LinearOffset(p)] =
          sign ? T(sign) * source.Read(source.Offset(std::array{
                               index / packed_[1], index % packed_[1]}))
               : T{};
    }
  }
  template <class T>
  void SelectInto(const NDArray<const T, 2 * rank>& source,
                  const NDArray<T, 2>& output) const {
    CheckShapes(output, source);
    ArrayRequire(!output.IsConjugated(), ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, source);
    CheckMetadata(output.Storage(), source, output);
    for (std::size_t p = 0; p < output.Size(); ++p) {
      output.data()[output.LinearOffset(p)] =
          source.Read(source.Offset(Coordinates(p)));
    }
  }

  // True storage adjoints for Re<bar,y>: add-to, seed-preserving, no scratch.
  // Seeds are row-major logical output; adjoints span original input Storage.
  // JVPs use the primal linear map with direction-rebound input views.
  template <class T>
  void ExpandVjpInto(const NDArray<const T, 2>& source,
                     std::span<const std::type_identity_t<T>> seed,
                     std::span<std::type_identity_t<T>> adjoint) const {
    ArrayRequire(std::ranges::equal(source.shape(), packed_) &&
                     seed.size() == FullElements(),
                 ArrayErrorCode::kShape);
    CheckPullback(source, seed, adjoint);
    for (std::size_t p = 0; p < seed.size(); ++p) {
      const auto [index, sign] = Map(FullCoordinates(p));
      if (sign) {
        Add(source, adjoint, std::array{index / packed_[1], index % packed_[1]},
            T(sign) * seed[p]);
      }
    }
  }
  template <class T>
  void SelectVjpInto(const NDArray<const T, 2 * rank>& source,
                     std::span<const std::type_identity_t<T>> seed,
                     std::span<std::type_identity_t<T>> adjoint) const {
    ArrayRequire(
        std::ranges::equal(source.shape(), shape_) && seed.size() == Elements(),
        ArrayErrorCode::kShape);
    CheckPullback(source, seed, adjoint);
    for (std::size_t p = 0; p < seed.size(); ++p) {
      Add(source, adjoint, Coordinates(p), seed[p]);
    }
  }

 private:
  constexpr std::array<std::size_t, 2 * rank> FullCoordinates(
      std::size_t code) const {
    std::array<std::size_t, 2 * rank> at{};
    for (auto a = at.size(); a-- > 0;) {
      at[a] = code % shape_[a];
      code /= shape_[a];
    }
    return at;
  }
  template <class Q, class F>
  void CheckShapes(const Q& packed, const F& full) const {
    ArrayRequire(std::ranges::equal(packed.shape(), packed_) &&
                     std::ranges::equal(full.shape(), shape_),
                 ArrayErrorCode::kShape);
  }
  template <class T, class... Views>
  void CheckMetadata(std::span<T> write, const Views&... views) const {
    const auto check = [&](const void* pointer, std::size_t bytes) {
      ArrayRequire(
          !ArrayRangesOverlap(write.data(), write.size_bytes(), pointer, bytes),
          ArrayErrorCode::kAliasing);
    };
    check(this, sizeof(*this));
    ((check(&views, sizeof(views)),
      check(views.shape().data(), views.shape().size_bytes()),
      check(views.strides().data(), views.strides().size_bytes())),
     ...);
  }
  template <class T, std::size_t axes>
  void CheckPullback(const NDArray<const T, axes>& source,
                     std::span<const T> seed, std::span<T> adjoint) const {
    ArrayRequire(adjoint.size() == source.Storage().size(),
                 ArrayErrorCode::kShape);
    (void)ArrayMultiply(seed.size(), sizeof(T));
    (void)ArrayMultiply(adjoint.size(), sizeof(T));
    CheckMetadata(adjoint, source);
    ArrayRequire(!ArrayRangesOverlap(adjoint.data(), adjoint.size_bytes(),
                                     source.Storage().data(),
                                     source.Storage().size_bytes()) &&
                     !ArrayRangesOverlap(adjoint.data(), adjoint.size_bytes(),
                                         seed.data(), seed.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  template <class T, std::size_t axes>
  static void Add(const NDArray<const T, axes>& source, std::span<T> adjoint,
                  const std::array<std::size_t, axes>& at, T value) {
    const auto offset = ArrayAdd(static_cast<std::ptrdiff_t>(source.Origin()),
                                 source.Offset(at));
    adjoint[static_cast<std::size_t>(offset)] +=
        source.IsConjugated() ? ArrayConjugate(value) : value;
  }
  std::array<std::size_t, 2 * rank> shape_{};
  std::array<std::size_t, 2> packed_{};
};

// Inline metadata for one AOT contraction's affine input slices. Numerical
// storage and strides remain borrowed; views cannot outlive this immovable
// owner. Only free axes are clipped; all reduction domains remain complete.
template <class T, std::size_t inputs, std::size_t axes>
class WickInputTile {
 public:
  using Input = NDArray<const T>;
  WickInputTile(const std::array<Input, inputs>& sources,
                const std::array<int, axes>& free_axes,
                std::span<const std::size_t> origin,
                std::span<const std::size_t> shape)
      : WickInputTile(sources, std::span<const int>(free_axes), origin, shape,
                      inputs) {}
  // The recipe may use a prefix of the fixed-capacity arrays. Views outside
  // that prefix are not selected; all selected shape metadata lives here.
  WickInputTile(const std::array<Input, inputs>& sources,
                std::span<const int> free_axes,
                std::span<const std::size_t> origin,
                std::span<const std::size_t> shape, std::size_t count)
      : values_(sources) {
    ArrayRequire(origin.size() == shape.size(), ArrayErrorCode::kShape);
    ArrayRequire(count <= inputs && free_axes.size() <= axes,
                 ArrayErrorCode::kShape);
    std::size_t flat = 0;
    for (std::size_t input = 0; input < count; ++input) {
      const auto source = sources[input];
      ArrayRequire(
          flat <= free_axes.size() && source.Rank() <= free_axes.size() - flat,
          ArrayErrorCode::kShape);
      const auto begin = flat;
      for (std::size_t axis = 0; axis < source.Rank(); ++axis, ++flat) {
        const auto free = free_axes[flat];
        ArrayRequire(free >= -1 && (free < 0 || static_cast<std::size_t>(free) <
                                                    shape.size()),
                     ArrayErrorCode::kBounds);
        shape_[flat] = source.shape()[axis];
        if (free >= 0) {
          ArrayRequire(origin[free] <= source.shape()[axis] &&
                           shape[free] <= source.shape()[axis] - origin[free],
                       ArrayErrorCode::kBounds);
          shape_[flat] = shape[free];
        }
      }
      const auto selected = std::span(shape_).subspan(begin, source.Rank());
      auto at = static_cast<std::ptrdiff_t>(source.Origin());
      if (ArrayProduct(selected)) {
        for (std::size_t axis = 0; axis < source.Rank(); ++axis) {
          const auto free = free_axes[begin + axis];
          if (free >= 0) {
            at = ArrayAdd(at, ArrayStrideProduct(
                                  source.strides()[axis],
                                  static_cast<std::ptrdiff_t>(origin[free])));
          }
        }
      }
      ArrayRequire(at >= 0, ArrayErrorCode::kBounds);
      values_[input] =
          Input(source.Storage(), selected, source.strides(),
                static_cast<std::size_t>(at), source.IsConjugated());
    }
    ArrayRequire(flat == free_axes.size(), ArrayErrorCode::kShape);
  }
  WickInputTile(const WickInputTile&) = delete;
  WickInputTile(WickInputTile&&) = delete;
  WickInputTile& operator=(const WickInputTile&) = delete;
  WickInputTile& operator=(WickInputTile&&) = delete;
  ~WickInputTile() = default;
  std::span<const Input> Views() const& {
    return values_;
  }
  std::span<const Input> Views() const&& = delete;

 private:
  std::array<std::size_t, axes> shape_{};
  std::array<Input, inputs> values_;
};

}  // namespace autoqc
#endif  // AUTOQC_WICK_CONTRACTION_HPP
