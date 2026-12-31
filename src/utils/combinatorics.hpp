#ifndef AUTOQC_UTILS_COMBINATORICS_HPP
#define AUTOQC_UTILS_COMBINATORICS_HPP
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include "utils/allocator.hpp"

namespace autoqc {

// Colex addressing and compressed tensor capacities share this checked C(n,k).
// Pascal addition also avoids the 32-bit overflow in 259*258*257*256.
inline constexpr auto kSmallBinomials = [] {
  std::array<std::array<std::size_t, 3>, 260> table{};
  for (auto i = 1UZ; i < table.size(); ++i) {
    const auto& last = table[i - 1];
    table[i] = {last[0] + i - 1, last[1] + last[0], last[2] + last[1]};
  }
  return table;
}();

constexpr std::size_t CombinationCount(std::size_t n, std::size_t k) {
  if (k >= 2 && k <= 4 && n < kSmallBinomials.size()) {
    return kSmallBinomials[n][k - 2];
  }
  ArrayRequire(n <= kMaxAllocation, ArrayErrorCode::kOverflow);
  if (k > n) {
    return 0;
  }
  if (k <= 1) {
    return k ? n : 1;
  }
  k = std::min(k, n - k);
  if (k <= 1) {
    return k ? n : 1;
  }
  // Beyond the table, these bounds keep the unsigned numerator representable.
  constexpr bool kWide = std::numeric_limits<std::size_t>::digits >= 64;
  if (k == 2 && n <= (kWide ? 4294967296ULL : 65536ULL)) {
    return (n * (n - 1)) / 2;
  }
  if (k == 3 && n <= (kWide ? 2000000UZ : 1625UZ)) {
    return (n * (n - 1) * (n - 2)) / 6;
  }
  if (k == 4 && n <= (kWide ? 10000UZ : 256UZ)) {
    return (n * (n - 1) * (n - 2) * (n - 3)) / 24;
  }

  std::size_t result = 1;
  for (auto i = 1UZ; i <= k; ++i) {
    const auto numerator = n - k + i;
    const auto divisor = std::gcd(numerator, i);
    // The remaining denominator is coprime to the numerator and divides
    // C(n-k+i-1,i-1).
    result = ArrayMultiply(result / (i / divisor), numerator / divisor);
  }
  return result;
}

constexpr std::size_t MultisetCombinationCount(std::size_t n, std::size_t k) {
  if (!k) {
    return 1;
  }
  return n ? CombinationCount(ArraySizeAdd(n, k - 1), k) : 0;
}

// Canonicalize a local copy of the tuple. Repeated fermionic indices vanish.
constexpr std::pair<std::size_t, int> AntisymmetricColexIndex(
    std::span<std::size_t> tuple) {
  int sign = 1;
  for (auto i = 1UZ; i < tuple.size(); ++i) {
    for (auto j = i; j && tuple[j] < tuple[j - 1]; --j) {
      std::swap(tuple[j], tuple[j - 1]);
      sign = -sign;
    }
  }
  std::size_t code = 0;
  for (auto i = 0UZ; i < tuple.size(); ++i) {
    if (i && tuple[i] == tuple[i - 1]) {
      return {0, 0};
    }
    code = ArraySizeAdd(code, CombinationCount(tuple[i], i + 1));
  }
  return {code, sign};
}

constexpr std::size_t MultisetColex4(std::size_t a, std::size_t b,
                                     std::size_t c, std::size_t d) {
  if (a > b) {
    std::swap(a, b);
  }
  if (c > d) {
    std::swap(c, d);
  }
  if (a > c) {
    std::swap(a, c);
  }
  if (b > d) {
    std::swap(b, d);
  }
  if (b > c) {
    std::swap(b, c);
  }
  // The largest index bounds all four lookups and the colex rank.
  if (d < kSmallBinomials.size() - 3) {
    return a + kSmallBinomials[b + 1][0] + kSmallBinomials[c + 2][1] +
           kSmallBinomials[d + 3][2];
  }
  return ArraySizeAdd(ArraySizeAdd(a, CombinationCount(ArraySizeAdd(b, 1), 2)),
                      ArraySizeAdd(CombinationCount(ArraySizeAdd(c, 2), 3),
                                   CombinationCount(ArraySizeAdd(d, 3), 4)));
}

// Joint pair exchange permits equal coordinates. Adding i turns a sorted
// multiset into a strictly increasing tuple.
constexpr std::size_t MultisetColexIndex(std::span<std::size_t> values) {
  if (values.size() == 4) {
    return MultisetColex4(values[0], values[1], values[2], values[3]);
  }
  if (values.size() == 2) {
    auto a = values[0], b = values[1];
    if (a > b) {
      std::swap(a, b);
    }
    return ArraySizeAdd(a, CombinationCount(ArraySizeAdd(b, 1), 2));
  }
  std::ranges::sort(values);
  std::size_t code = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    code =
        ArraySizeAdd(code, CombinationCount(ArraySizeAdd(values[i], i), i + 1));
  }
  return code;
}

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

}  // namespace autoqc
#endif  // AUTOQC_UTILS_COMBINATORICS_HPP
