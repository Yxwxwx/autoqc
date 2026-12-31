#ifndef AUTOQC_CI_ABELIAN_SPACE_HPP
#define AUTOQC_CI_ABELIAN_SPACE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct CISTPSectorSelection {
  // Each label describes one mode in the supplied orbital frame.
  std::span<const std::uint16_t> active_labels;
  std::uint16_t total_irrep;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::uint16_t> frozen_labels{};
};

// Each orbital is a full one-dimensional representation. The prefix counts
// give compact colex addresses for every sector without listing determinants.
// The caller retains the immutable orbital irrep labels.
template <class Group>
  requires(CIHasAbelianIrreps<Group>())
class CIAbelianDeterminantSpace {
 public:
  using Word = CIDeterminantSpace::Word;

  static std::size_t Bytes(std::size_t modes, std::size_t electrons) {
    ArrayRequire(electrons <= modes);
    return ArrayMultiply(
        ArrayMultiply(ArraySizeAdd(modes, 1),
                      ArraySizeAdd(std::min(electrons, modes - electrons), 1)),
        Group::kIrrepCount * sizeof(std::size_t));
  }

  CIAbelianDeterminantSpace(std::span<const std::uint16_t> labels,
                            std::size_t electrons, Allocator allocator,
                            std::size_t memory_limit)
      : labels_(labels),
        electrons_(electrons),
        full_dimension_(
            CIDeterminantSpace::Dimension(labels.size(), electrons)),
        minority_(std::min(electrons, labels.size() - electrons)),
        counts_(AllocateCounts(labels, electrons, allocator, memory_limit)) {
    Count(0, 0, Group::kIdentity) = 1;
    auto full = Group::kIdentity;
    for (std::size_t p = 0; p < labels_.size(); ++p) {
      const auto label = labels_[p];
      full = Product(full, label);
      const auto inverse = Group::Dual(label);
      for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
        Count(p + 1, 0, g) = Count(p, 0, g);
        const auto needed = Product(g, inverse);
        for (std::size_t n = 1; n <= std::min(p + 1, minority_); ++n) {
          Count(p + 1, n, g) = Count(p, n, g) + Count(p, n - 1, needed);
        }
      }
    }
    full_irrep_ = full;
    std::size_t total = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      total = ArraySizeAdd(total, Dimension(g));
    }
    ArrayRequire(total == full_dimension_, ArrayErrorCode::kLayout);
  }

  std::size_t Dimension(std::uint16_t irrep) const {
    return Count(labels_.size(), minority_, MinorityIrrep(irrep));
  }

  std::size_t Rank(std::uint16_t irrep, std::span<const Word> bits) const {
    CheckBits(bits);
    auto needed = MinorityIrrep(irrep);
    auto remaining = minority_;
    std::size_t address = 0;
    constexpr auto kWidth = CIDeterminantSpace::kWordBits;
    const bool holes = Holes();
    for (auto w = bits.size(); w-- > 0;) {
      const auto begin = w * kWidth;
      auto word = bits[w];
      if (holes) {
        const auto width = std::min(kWidth, labels_.size() - begin);
        word = ~word & (~Word{0} >> (kWidth - width));
      }
      // The prefix counts consume only selected orbitals, in descending order.
      while (word) {
        ArrayRequire(remaining > 0, ArrayErrorCode::kLayout);
        const auto orbital = std::bit_width(word) - 1;
        word ^= Word{1} << orbital;
        const auto p = begin + orbital;
        address += Count(p, remaining, needed);
        needed = Product(needed, Group::Dual(labels_[p]));
        --remaining;
      }
    }
    ArrayRequire(remaining == 0 && needed == Group::kIdentity,
                 ArrayErrorCode::kLayout);
    return address;
  }

  void UnrankInto(std::uint16_t irrep, std::size_t address,
                  std::span<Word> bits) const {
    ArrayRequire(address < Dimension(irrep) &&
                     bits.size() == CIDeterminantSpace::Words(labels_.size()),
                 ArrayErrorCode::kBounds);
    std::ranges::fill(bits, Holes() ? ~Word{0} : Word{0});
    const auto tail = labels_.size() % CIDeterminantSpace::kWordBits;
    if (Holes() && tail != 0) {
      bits.back() = (Word{1} << tail) - 1;
    }
    auto needed = MinorityIrrep(irrep);
    auto remaining = minority_;
    for (auto p = labels_.size(); remaining != 0 && p-- > 0;) {
      const auto lower = Count(p, remaining, needed);
      if (address >= lower) {
        address -= lower;
        CIDeterminantSpace::Toggle(bits, p);
        needed = Product(needed, Group::Dual(labels_[p]));
        --remaining;
      }
    }
  }

  static constexpr std::uint16_t Product(std::uint16_t a, std::uint16_t b) {
    ArrayRequire(a < Group::kIrrepCount && b < Group::kIrrepCount,
                 ArrayErrorCode::kBounds);
    return kProducts[a][b];
  }

 private:
  static Buffer<std::size_t> AllocateCounts(
      std::span<const std::uint16_t> labels, std::size_t electrons,
      Allocator allocator, std::size_t memory_limit) {
    ArrayRequire(std::ranges::all_of(
                     labels, [](auto g) { return g < Group::kIrrepCount; }),
                 ArrayErrorCode::kLayout);
    const auto bytes = Bytes(labels.size(), electrons);
    ArrayRequire(bytes <= memory_limit, ArrayErrorCode::kWorkspace);
    return AllocateSolverBuffer<std::size_t>(allocator,
                                             bytes / sizeof(std::size_t));
  }
  // Evaluating each row separately keeps larger Abelian tables within the
  // constexpr step budget of the supported Clang toolchain.
  template <std::size_t a>
  static constexpr auto kProductRow = [] {
    std::array<std::uint16_t, Group::kIrrepCount> products{};
    for (std::uint16_t b = 0; b < Group::kIrrepCount; ++b) {
      products[b] = Group::Fuse(a, b)[0].irrep;
    }
    return products;
  }();
  template <std::size_t... a>
  static consteval auto ProductTable(std::index_sequence<a...>) {
    return std::array<std::array<std::uint16_t, Group::kIrrepCount>,
                      sizeof...(a)>{kProductRow<a>...};
  }
  static constexpr auto kProducts =
      ProductTable(std::make_index_sequence<Group::kIrrepCount>{});
  bool Holes() const {
    return electrons_ != minority_;
  }
  std::uint16_t MinorityIrrep(std::uint16_t irrep) const {
    ArrayRequire(irrep < Group::kIrrepCount, ArrayErrorCode::kBounds);
    return Holes() ? Product(full_irrep_, Group::Dual(irrep)) : irrep;
  }
  std::size_t Offset(std::size_t modes, std::size_t n, std::uint16_t g) const {
    return (modes * (minority_ + 1) + n) * Group::kIrrepCount + g;
  }
  std::size_t Count(std::size_t modes, std::size_t n, std::uint16_t g) const {
    return counts_.Data()[Offset(modes, n, g)];
  }
  std::size_t& Count(std::size_t modes, std::size_t n, std::uint16_t g) {
    return counts_.Data()[Offset(modes, n, g)];
  }
  void CheckBits(std::span<const Word> bits) const {
    ArrayRequire(bits.size() == CIDeterminantSpace::Words(labels_.size()),
                 ArrayErrorCode::kShape);
    const auto tail = labels_.size() % CIDeterminantSpace::kWordBits;
    ArrayRequire(tail == 0 || (bits.back() >> tail) == 0,
                 ArrayErrorCode::kBounds);
  }

  std::span<const std::uint16_t> labels_;
  std::size_t electrons_, full_dimension_, minority_;
  std::uint16_t full_irrep_ = Group::kIdentity;
  Buffer<std::size_t> counts_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_ABELIAN_SPACE_HPP
