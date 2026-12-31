#ifndef AUTOQC_CI_SPATIAL_SPACE_HPP
#define AUTOQC_CI_SPATIAL_SPACE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

#include "ci/abelian_space.hpp"
#include "ci/space.hpp"
#include "utils/allocator.hpp"

namespace autoqc {

struct CISpatialSectorSelection {
  std::size_t alpha_electrons;
  CISTPSectorSelection symmetry{};
};

// Alpha irrep blocks, with beta colex addresses contiguous in each product.
// Occupation bits have alpha modes first, followed immediately by beta modes.
template <class Group>
  requires(CIHasAbelianIrreps<Group>())
class CISpatialDeterminantSpace {
  using Word = CIDeterminantSpace::Word;
  using Removal = std::array<std::size_t, 2>;
  using Abelian = CIAbelianDeterminantSpace<Group>;
  static constexpr bool kTrivial = Group::kIrrepCount == 1;
  using Strings = std::conditional_t<kTrivial, CIDeterminantSpace, Abelian>;
  static constexpr auto kWordBits = CIDeterminantSpace::kWordBits;

 public:
  CISpatialDeterminantSpace(std::array<std::size_t, 2> modes,
                            std::array<std::size_t, 2> electrons,
                            std::span<const std::uint16_t> labels,
                            BudgetAllocator<true>& budget)
      : modes_(modes), labels_(labels) {
    ArrayRequire(electrons[0] <= modes[0] && electrons[1] <= modes[1],
                 ArrayErrorCode::kLayout);
    const auto mode_count = ArraySizeAdd(modes[0], modes[1]);
    ArrayRequire(kTrivial || labels.size() == mode_count,
                 ArrayErrorCode::kShape);
    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (std::size_t r = 0; r <= std::min(electrons[spin], 2UZ); ++r) {
        auto& strings = strings_[spin][r];
        const auto n = electrons[spin] - r;
        if constexpr (kTrivial) {
          strings.emplace(modes[spin], n, budget.GetAllocator(),
                          budget.AvailableBytes());
        } else {
          const auto offset = spin == 0 ? 0 : modes[0];
          strings.emplace(labels.subspan(offset, modes[spin]), n,
                          budget.GetAllocator(), budget.AvailableBytes());
        }
      }
    }
    std::size_t dimension = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      dimension = ArraySizeAdd(dimension, Dimension(g));
    }
    ArrayRequire(
        dimension == ArrayMultiply(
                         CIDeterminantSpace::Dimension(modes[0], electrons[0]),
                         CIDeterminantSpace::Dimension(modes[1], electrons[1])),
        ArrayErrorCode::kLayout);
  }

  std::size_t Dimension(std::uint16_t irrep, Removal removed = {}) const {
    ArrayRequire(irrep < Group::kIrrepCount && removed[0] < 3 && removed[1] < 3,
                 ArrayErrorCode::kBounds);
    const auto& a = strings_[0][removed[0]];
    const auto& b = strings_[1][removed[1]];
    if (!a || !b) {
      return 0;
    }
    std::size_t total = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      total = ArraySizeAdd(
          total, ArrayMultiply(Count(*a, g), Count(*b, Partner(irrep, g))));
    }
    return total;
  }
  std::size_t ScratchWords() const {
    return CIDeterminantSpace::Words(modes_[0]) +
           CIDeterminantSpace::Words(modes_[1]);
  }
  std::size_t Rank(std::uint16_t irrep, std::span<const Word> bits,
                   std::span<Word> scratch, Removal removed) const {
    CheckOccupation(irrep, bits, scratch, removed);
    const auto tail = (modes_[0] + modes_[1]) % kWordBits;
    ArrayRequire(tail == 0 || (bits.back() >> tail) == 0,
                 ArrayErrorCode::kBounds);
    auto a_bits = scratch.first(CIDeterminantSpace::Words(modes_[0]));
    auto b_bits = scratch.subspan(a_bits.size());
    CIDeterminantSpace::Extract(bits, 0, modes_[0], a_bits);
    CIDeterminantSpace::Extract(bits, modes_[0], modes_[1], b_bits);
    const auto& a = *strings_[0][removed[0]];
    const auto& b = *strings_[1][removed[1]];
    auto alpha_irrep = Group::kIdentity;
    if constexpr (!kTrivial) {
      for (auto p = CIDeterminantSpace::NextMode(a_bits, modes_[0], 0, true);
           p < modes_[0];
           p = CIDeterminantSpace::NextMode(a_bits, modes_[0], p + 1, true)) {
        alpha_irrep = Abelian::Product(alpha_irrep, labels_[p]);
      }
    }
    std::size_t offset = 0;
    for (std::uint16_t g = 0; g < alpha_irrep; ++g) {
      offset += Count(a, g) * Count(b, Partner(irrep, g));
    }
    const auto beta_irrep = Partner(irrep, alpha_irrep);
    return offset + StringRank(a, alpha_irrep, a_bits) * Count(b, beta_irrep) +
           StringRank(b, beta_irrep, b_bits);
  }
  void UnrankInto(std::uint16_t irrep, std::size_t row, std::span<Word> bits,
                  std::span<Word> scratch, Removal removed) const {
    CheckOccupation(irrep, bits, scratch, removed);
    const auto& a = *strings_[0][removed[0]];
    const auto& b = *strings_[1][removed[1]];
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const auto beta_irrep = Partner(irrep, g);
      const auto n_beta = Count(b, beta_irrep);
      const auto count = Count(a, g) * n_beta;
      if (row < count) {
        auto a_bits = scratch.first(CIDeterminantSpace::Words(modes_[0]));
        auto b_bits = scratch.subspan(a_bits.size());
        StringUnrank(a, g, row / n_beta, a_bits);
        StringUnrank(b, beta_irrep, row % n_beta, b_bits);
        std::ranges::fill(bits, Word{0});
        Insert(a_bits, 0, bits);
        Insert(b_bits, modes_[0], bits);
        return;
      }
      row -= count;
    }
    ArrayRequire(false, ArrayErrorCode::kBounds);
  }

  // Single-spin operators use precisely the same colex addresses as the
  // corresponding rows and columns of the determinant product.
  std::size_t StringCount(std::size_t spin, std::uint16_t g) const {
    return Count(StringsFor(spin, g), g);
  }
  std::size_t RankString(std::size_t spin, std::uint16_t g,
                         std::span<const Word> bits) const {
    return StringRank(StringsFor(spin, g), g, bits);
  }
  void UnrankStringInto(std::size_t spin, std::uint16_t g, std::size_t row,
                        std::span<Word> bits) const {
    StringUnrank(StringsFor(spin, g), g, row, bits);
  }
  static std::uint16_t Partner(std::uint16_t total, std::uint16_t alpha) {
    return Abelian::Product(total, Group::Dual(alpha));
  }

 private:
  const Strings& StringsFor(std::size_t spin, std::uint16_t g) const {
    ArrayRequire(spin < 2 && g < Group::kIrrepCount, ArrayErrorCode::kBounds);
    return *strings_[spin][0];
  }
  void CheckOccupation(std::uint16_t irrep, std::span<const Word> bits,
                       std::span<Word> scratch, Removal removed) const {
    ArrayRequire(
        bits.size() == CIDeterminantSpace::Words(modes_[0] + modes_[1]) &&
            scratch.size() == ScratchWords(),
        ArrayErrorCode::kShape);
    ArrayRequire(!ArrayRangesOverlap(bits.data(), bits.size_bytes(),
                                     scratch.data(), scratch.size_bytes()),
                 ArrayErrorCode::kAliasing);
    ArrayRequire(irrep < Group::kIrrepCount && removed[0] < 3 &&
                     removed[1] < 3 && strings_[0][removed[0]] &&
                     strings_[1][removed[1]],
                 ArrayErrorCode::kBounds);
  }
  static std::size_t Count(const Strings& strings, std::uint16_t irrep) {
    if constexpr (kTrivial) {
      return strings.Dimension();
    } else {
      return strings.Dimension(irrep);
    }
  }
  static std::size_t StringRank(const Strings& strings, std::uint16_t irrep,
                                std::span<const Word> bits) {
    if constexpr (kTrivial) {
      return strings.Rank(bits);
    } else {
      return strings.Rank(irrep, bits);
    }
  }
  static void StringUnrank(const Strings& strings, std::uint16_t irrep,
                           std::size_t row, std::span<Word> bits) {
    if constexpr (kTrivial) {
      strings.UnrankInto(row, bits);
    } else {
      strings.UnrankInto(irrep, row, bits);
    }
  }
  static void Insert(std::span<const Word> source, std::size_t first,
                     std::span<Word> bits) {
    const auto base = first / kWordBits, shift = first % kWordBits;
    for (std::size_t i = 0; i < source.size(); ++i) {
      bits[base + i] |= source[i] << shift;
      if (shift && base + i + 1 < bits.size()) {
        bits[base + i + 1] |= source[i] >> (kWordBits - shift);
      }
    }
  }

  std::array<std::size_t, 2> modes_;
  std::span<const std::uint16_t> labels_;
  std::array<std::array<std::optional<Strings>, 3>, 2> strings_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_SPATIAL_SPACE_HPP
