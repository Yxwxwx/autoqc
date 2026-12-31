#ifndef AUTOQC_CI_STP_SPACE_HPP
#define AUTOQC_CI_STP_SPACE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Compact full-CI catalog for a contiguous orbital partition. Categories are
// lexicographic in global minority occupancies; the last string index varies
// fastest. Fermi operators still act in the original ascending mode order.
class CIStringProductSpace {
 public:
  using Word = CIDeterminantSpace::Word;

  CIStringProductSpace(std::span<const std::size_t> widths,
                       std::size_t electrons, Allocator allocator,
                       std::size_t memory_limit)
      : modes_(ValidateWidths(widths)),
        dimension_(CIDeterminantSpace::Dimension(modes_, electrons)),
        minority_(std::min(electrons, modes_ - electrons)),
        holes_(electrons > minority_) {
    const auto partitions = widths.size();
    const auto maximum = widths.empty() ? 0 : *std::ranges::max_element(widths);
    const auto order = std::min(maximum / 2, minority_);
    const auto pascal_bytes = CIDeterminantSpace::TableBytes(maximum, order);
    const auto prefix_count = ArraySizeAdd(partitions, 1);
    const auto scratch_count =
        std::max(partitions, ArrayMultiply(2, ArraySizeAdd(minority_, 1)));
    const auto prefix_bytes = ArrayMultiply(prefix_count, sizeof(std::size_t));
    const auto scratch_bytes =
        ArrayMultiply(scratch_count, sizeof(std::size_t));
    auto planned = ArraySizeAdd(prefix_bytes, scratch_bytes);
    ArrayRequire(planned <= memory_limit, ArrayErrorCode::kWorkspace);
    auto scratch = AllocateSolverBuffer<std::size_t>(allocator, scratch_count);
    const auto categories = CountCategories(widths, scratch.Span());
    const auto occupations = ArrayMultiply(categories, partitions);
    const auto offsets = ArraySizeAdd(categories, 1);
    planned = ArraySizeAdd(
        ArraySizeAdd(planned, pascal_bytes),
        ArrayMultiply(ArraySizeAdd(occupations, offsets), sizeof(std::size_t)));
    ArrayRequire(planned <= memory_limit, ArrayErrorCode::kWorkspace);

    modes_prefix_ = AllocateSolverBuffer<std::size_t>(allocator, prefix_count);
    offsets_ = AllocateSolverBuffer<std::size_t>(allocator, offsets);
    occupations_ = AllocateSolverBuffer<std::size_t>(allocator, occupations);
    combinations_.emplace(maximum, order, allocator, pascal_bytes);
    for (std::size_t a = 0; a < partitions; ++a) {
      modes_prefix_.Data()[a + 1] = modes_prefix_.Data()[a] + widths[a];
    }

    auto counts = scratch.Span().first(partitions);
    MinimumSuffix(counts, 0, minority_);
    for (std::size_t category = 0; category < categories; ++category) {
      std::ranges::copy(counts, occupations_.Span()
                                    .subspan(category * partitions, partitions)
                                    .begin());
      std::size_t dimension = 1;
      for (std::size_t a = 0; a < partitions; ++a) {
        dimension = ArrayMultiply(dimension, Binomial(Width(a), counts[a]));
      }
      offsets_.Data()[category + 1] =
          ArraySizeAdd(offsets_.Data()[category], dimension);
      ArrayRequire(NextCategory(counts) == (category + 1 < categories),
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(offsets_.Span().back() == dimension_, ArrayErrorCode::kLayout);
  }

  std::size_t Dimension() const {
    return dimension_;
  }
  std::size_t Modes() const {
    return modes_;
  }
  std::size_t Partitions() const {
    return modes_prefix_.Size() - 1;
  }
  bool SamePartition(const CIStringProductSpace& other) const {
    return std::ranges::equal(modes_prefix_.Span(), other.modes_prefix_.Span());
  }
  std::size_t Categories() const {
    return offsets_.Size() - 1;
  }
  std::span<const std::size_t> CategoryOffsets() const {
    return offsets_.Span();
  }
  std::size_t ElectronCount(std::size_t category, std::size_t partition) const {
    ArrayRequire(partition < Partitions(), ArrayErrorCode::kBounds);
    const auto count = Counts(category)[partition];
    return holes_ ? Width(partition) - count : count;
  }

  std::size_t Category(std::size_t address) const {
    ArrayRequire(address < dimension_, ArrayErrorCode::kBounds);
    const auto offsets = offsets_.Span();
    return std::ranges::upper_bound(offsets, address) - offsets.begin() - 1;
  }

  void UnrankInto(std::size_t address, std::span<Word> bits) const {
    ArrayRequire(bits.size() == CIDeterminantSpace::Words(modes_));
    const auto category = Category(address);
    const auto counts = Counts(category);
    address -= offsets_.Data()[category];
    std::ranges::fill(bits, Word{});
    for (auto a = Partitions(); a-- > 0;) {
      const auto m = Width(a);
      const auto n = holes_ ? m - counts[a] : counts[a];
      const auto radix = Binomial(m, n);
      auto index = address % radix;
      address /= radix;
      const auto first = modes_prefix_.Data()[a];
      if (n > m - n) {
        ForPartitionWords(a, [&](auto word, Word mask) { bits[word] |= mask; });
      }
      std::size_t p = m;
      for (auto i = std::min(n, m - n); i > 0; --i) {
        do {
          --p;
        } while (Binomial(p, i) > index);
        index -= Binomial(p, i);
        CIDeterminantSpace::Toggle(bits, first + p);
      }
    }
  }

  // Caller scratch holds one count per partition and is separate from bits.
  std::size_t Rank(std::span<const Word> bits,
                   std::span<std::size_t> scratch) const {
    const auto partitions = Partitions();
    ArrayRequire(bits.size() == CIDeterminantSpace::Words(modes_) &&
                     scratch.size() >= partitions,
                 ArrayErrorCode::kShape);
    const auto counts = scratch.first(partitions);
    ArrayRequire(!ArrayRangesOverlap(counts.data(), counts.size_bytes(),
                                     bits.data(), bits.size_bytes()),
                 ArrayErrorCode::kAliasing);
    const auto tail = modes_ % CIDeterminantSpace::kWordBits;
    ArrayRequire(!tail || (bits.back() >> tail) == 0, ArrayErrorCode::kBounds);
    if (partitions == 2 && Width(0) <= 8 && Width(1) <= 8) {
      // Byte values with the same population are already in colex order.
      static constexpr auto kRanks = [] {
        std::array<std::uint8_t, 256> rank{};
        std::array<std::uint8_t, 9> next{};
        for (auto x = 0U; x < rank.size(); ++x) {
          rank[x] = next[as<std::size_t>(std::popcount(x))]++;
        }
        return rank;
      }();
      const auto local = [&](std::size_t a) {
        const auto m = Width(a);
        const auto mask = (Word{1} << m) - 1;
        const auto u = (bits.front() >> modes_prefix_.Data()[a]) & mask;
        const auto n = as<std::size_t>(std::popcount(u));
        counts[a] = holes_ ? m - n : n;
        return kRanks[n <= m - n ? u : mask ^ u];
      };
      const auto left = local(0), right = local(1);
      ArrayRequire(counts[0] + counts[1] == minority_, ArrayErrorCode::kLayout);
      // With a fixed total the first count labels consecutive categories.
      const auto bin = counts[0] - occupations_.Data()[0];
      return offsets_.Data()[bin] + left * Binomial(Width(1), counts[1]) +
             right;
    }
    for (std::size_t a = 0; a < partitions; ++a) {
      counts[a] = 0;
      ForPartitionWords(a, [&](auto word, Word mask) {
        counts[a] += std::popcount((holes_ ? ~bits[word] : bits[word]) & mask);
      });
    }
    std::size_t first = 0, last = Categories();
    while (first < last) {
      const auto middle = first + (last - first) / 2;
      if (std::ranges::lexicographical_compare(Counts(middle), counts)) {
        first = middle + 1;
      } else {
        last = middle;
      }
    }
    ArrayRequire(
        first < Categories() && std::ranges::equal(Counts(first), counts),
        ArrayErrorCode::kLayout);
    std::size_t index = 0;
    for (std::size_t a = 0; a < partitions; ++a) {
      const auto m = Width(a);
      const auto n = holes_ ? m - counts[a] : counts[a];
      const bool occupied = n <= m - n;
      std::size_t local = 0, order = 0;
      ForPartitionWords(a, [&](std::size_t word, Word mask) {
        auto positions = (occupied ? bits[word] : ~bits[word]) & mask;
        while (positions) {
          const auto mode = word * CIDeterminantSpace::kWordBits +
                            std::countr_zero(positions);
          local += Binomial(mode - modes_prefix_.Data()[a], ++order);
          positions &= positions - 1;
        }
      });
      index = index * Binomial(m, n) + local;
    }
    return offsets_.Data()[first] + index;
  }

  static std::size_t ValidateWidths(std::span<const std::size_t> widths) {
    std::size_t modes = 0;
    for (auto width : widths) {
      ArrayRequire(width > 0, ArrayErrorCode::kLayout);
      modes = ArraySizeAdd(modes, width);
    }
    return modes;
  }

 private:
  std::size_t CountCategories(std::span<const std::size_t> widths,
                              std::span<std::size_t> scratch) const {
    const auto n = minority_ + 1;
    auto old = scratch.first(n);
    auto next = scratch.subspan(n, n);
    old.front() = 1;
    for (auto width : widths) {
      std::size_t window = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (i > width) {
          window -= old[i - width - 1];
        }
        window = ArraySizeAdd(window, old[i]);
        next[i] = window;
      }
      std::swap(old, next);
    }
    return old.back();
  }
  void MinimumSuffix(std::span<std::size_t> counts, std::size_t first,
                     std::size_t remaining) const {
    for (std::size_t a = first; a < Partitions(); ++a) {
      const auto after = modes_ - modes_prefix_.Data()[a + 1];
      counts[a] = remaining > after ? remaining - after : 0;
      remaining -= counts[a];
    }
  }
  bool NextCategory(std::span<std::size_t> counts) const {
    std::size_t suffix = 0;
    for (auto a = Partitions(); a-- > 0;) {
      if (suffix && counts[a] < Width(a)) {
        ++counts[a];
        MinimumSuffix(counts, a + 1, suffix - 1);
        return true;
      }
      suffix += counts[a];
    }
    return false;
  }
  std::size_t Width(std::size_t partition) const {
    return modes_prefix_.Data()[partition + 1] -
           modes_prefix_.Data()[partition];
  }
  std::span<const std::size_t> Counts(std::size_t category) const {
    ArrayRequire(category < Categories(), ArrayErrorCode::kBounds);
    return occupations_.Span().subspan(category * Partitions(), Partitions());
  }
  std::size_t Binomial(std::size_t modes, std::size_t n) const {
    return combinations_->Binomial(modes, n);
  }
  template <class F>
  void ForPartitionWords(std::size_t partition, F&& use) const {
    constexpr auto width = CIDeterminantSpace::kWordBits;
    const auto first = modes_prefix_.Data()[partition];
    const auto end = modes_prefix_.Data()[partition + 1];
    for (auto word = first / width; word <= (end - 1) / width; ++word) {
      const auto base = word * width;
      const auto lower = std::max(first, base) - base;
      const auto upper = std::min(end - base, width);
      use(word, (~Word{0} << lower) & (~Word{0} >> (width - upper)));
    }
  }

  std::size_t modes_, dimension_, minority_;
  bool holes_;
  Buffer<std::size_t> modes_prefix_, offsets_, occupations_;
  std::optional<CIDeterminantSpace> combinations_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_STP_SPACE_HPP
