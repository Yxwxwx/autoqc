#ifndef AUTOQC_CI_SPACE_HPP
#define AUTOQC_CI_SPACE_HPP

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "method.hpp"
#include "utils/allocator.hpp"
#include "utils/combinatorics.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class Group>
consteval bool CIHasAbelianIrreps() {
  for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
    if (Group::Dimension(g) != 1) {
      return false;
    }
  }
  return true;
}

template <class Group>
concept CIQuaternionGroup =
    requires { Group::kDoubleGroup; } && !CIHasAbelianIrreps<Group>();

template <class Group>
consteval bool CIHasComplexIrreps() {
  for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
    if (Group::Dual(g) != g) {
      return true;
    }
  }
  return false;
}

template <class Group>
concept CIComplexAbelianDoubleGroup = requires {
  Group::kDoubleGroup;
} && CIHasAbelianIrreps<Group>() && CIHasComplexIrreps<Group>();

template <class W, class S>
struct CIBasisTraits {
  static constexpr bool kValid = false;
};

template <>
struct CIBasisTraits<SpinOrbitalFCI, NoSymmetry> {
  static constexpr bool kValid = true;
  using BasisType = SpinOrbitalDeterminantBasis;
};
template <>
struct CIBasisTraits<SpinorFCI, NoSymmetry> {
  static constexpr bool kValid = true;
  using BasisType = SpinorDeterminantBasis;
};
template <class Group>
  requires requires { Group::kDoubleGroup; }
struct CIBasisTraits<SpinorFCI, SymmetrySpec<Group>>
    : CIBasisTraits<SpinorFCI, NoSymmetry> {};

template <class Group>
  requires(CIQuaternionGroup<Group> || CIComplexAbelianDoubleGroup<Group>)
struct CIBasisTraits<
    SpinorFCI, SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>>
    : CIBasisTraits<SpinorFCI, NoSymmetry> {};

template <class Group>
  requires(CIHasAbelianIrreps<Group>() && !requires { Group::kDoubleGroup; })
struct CIBasisTraits<SpatialFCI, SymmetrySpec<Group, FixedSz>> {
  static constexpr bool kValid = true;
  using BasisType = SpatialDeterminantBasis;
};

template <class Group>
  requires(CIHasAbelianIrreps<Group>() && !requires { Group::kDoubleGroup; })
struct CIBasisTraits<SpinCSFFCI, SymmetrySpec<Group, FixedTotalSpin>> {
  static constexpr bool kValid = true;
  using BasisType = SpinAdaptedCSFBasis;
};

template <class W, class Group>
  requires(!std::is_same_v<Group, NoSymmetry::GroupType> &&
           CIHasAbelianIrreps<Group>() &&
           CIBasisTraits<W, NoSymmetry>::kValid &&
           (!std::is_same_v<W, SpinorFCI> || requires { Group::kDoubleGroup; }))
struct CIBasisTraits<W, SymmetrySpec<Group>> : CIBasisTraits<W, NoSymmetry> {};

// Full total-N space, ordered by the colex rank of the minority occupation.
// For N > K/2 the address is the colex rank of the holes. Bit 0 is mode 0
// in the fermionic creation order, independently of the addressing choice.
class CIDeterminantSpace {
 public:
  using Word = std::uint64_t;
  static constexpr std::size_t kWordBits = 64;

  static constexpr std::size_t Dimension(std::size_t modes,
                                         std::size_t electrons) {
    ArrayRequire(electrons <= modes);
    return CombinationCount(modes, electrons);
  }

  static constexpr std::size_t TableBytes(std::size_t modes,
                                          std::size_t electrons) {
    ArrayRequire(electrons <= modes);
    return ArrayMultiply(
        ArrayMultiply(modes, std::min(electrons, modes - electrons)),
        sizeof(std::size_t));
  }
  static constexpr std::size_t Words(std::size_t modes) {
    return modes / kWordBits + (modes % kWordBits != 0);
  }

  CIDeterminantSpace(std::size_t modes, std::size_t electrons,
                     Allocator allocator, std::size_t memory_limit)
      : modes_(modes),
        electrons_(electrons),
        dimension_(Dimension(modes, electrons)),
        minority_(std::min(electrons, modes - electrons)),
        table_(AllocateTable(modes, electrons, allocator, memory_limit)) {
    for (std::size_t p = 0; p < modes_; ++p) {
      for (std::size_t i = 1; i <= minority_; ++i) {
        table_.Data()[Index(p, i)] =
            p == 0 ? 0 : Choose(p - 1, i - 1) + Choose(p - 1, i);
      }
    }
  }
  std::size_t Dimension() const {
    return dimension_;
  }
  std::size_t Modes() const {
    return modes_;
  }
  std::size_t Electrons() const {
    return electrons_;
  }
  // Reuse the prepared Pascal table for local strings with smaller widths
  // and at most the prepared number of minority occupations.
  std::size_t Binomial(std::size_t modes, std::size_t electrons) const {
    if (electrons > modes) {
      return 0;
    }
    const auto order = std::min(electrons, modes - electrons);
    ArrayRequire(modes <= modes_ && order <= minority_,
                 ArrayErrorCode::kBounds);
    if (order == 0) {
      return 1;
    }
    return modes < modes_
               ? Choose(modes, order)
               : Choose(modes - 1, order - 1) + Choose(modes - 1, order);
  }

  void UnrankInto(std::size_t address, std::span<Word> bits) const {
    ArrayRequire(address < dimension_ && bits.size() == Words(modes_),
                 ArrayErrorCode::kBounds);
    const bool holes = electrons_ != minority_;
    std::fill(bits.begin(), bits.end(), holes ? ~Word{0} : Word{0});
    if (holes && modes_ % kWordBits != 0) {
      bits.back() = (Word{1} << (modes_ % kWordBits)) - 1;
    }
    std::size_t mode = modes_;
    for (std::size_t i = minority_; i > 0; --i) {
      do {
        --mode;
      } while (Choose(mode, i) > address);
      address -= Choose(mode, i);
      Toggle(bits, mode);
    }
  }

  std::size_t Rank(std::span<const Word> bits) const {
    ArrayRequire(bits.size() == Words(modes_), ArrayErrorCode::kShape);
    if (modes_ % kWordBits != 0) {
      ArrayRequire((bits.back() >> (modes_ % kWordBits)) == 0,
                   ArrayErrorCode::kBounds);
    }
    std::size_t population = 0;
    for (const auto word : bits) {
      population += std::popcount(word);
    }
    ArrayRequire(population == electrons_);
    return RankOccupation(bits);
  }

  // Kernel path, for a validated N-electron occupation.
  std::size_t RankOccupation(std::span<const Word> bits) const {
    if (minority_ == 0) {
      return 0;
    }
    const bool occupied = electrons_ == minority_;
    std::size_t rank = 0;
    std::size_t i = 0;
    if (bits.size() == 1) {
      // Padding above the orbital range does not represent holes.
      const auto mask = ~Word{0} >> (kWordBits - modes_);
      auto word = occupied ? bits.front() : (~bits.front() & mask);
      while (word) {
        rank += Choose(std::countr_zero(word), ++i);
        word &= word - 1;
      }
      return rank;
    }
    for (auto mode = Next(bits, 0, occupied); mode < modes_;
         mode = Next(bits, mode + 1, occupied)) {
      rank += Choose(mode, ++i);
    }
    return rank;
  }

  // Next set (or clear) orbital, or Modes() on exhaustion.
  std::size_t Next(std::span<const Word> bits, std::size_t start,
                   bool occupied) const {
    return NextMode(bits, modes_, start, occupied);
  }
  static std::size_t NextMode(std::span<const Word> bits, std::size_t modes,
                              std::size_t start, bool occupied) {
    if (start >= modes) {
      return modes;
    }
    std::size_t w = start / kWordBits;
    const auto candidates = [&](std::size_t word) {
      return occupied ? bits[word] : ~bits[word];
    };
    auto word = candidates(w) & (~Word{0} << (start % kWordBits));
    while (word == 0 && ++w < bits.size()) {
      word = candidates(w);
    }
    return word == 0 ? modes
                     : std::min(modes, w * kWordBits + std::countr_zero(word));
  }

  static void Toggle(std::span<Word> bits, std::size_t mode) {
    bits[mode / kWordBits] ^= Word{1} << (mode % kWordBits);
  }
  // Extract a validated spin block into disjoint scratch. The beta block
  // can start in the middle of the last alpha word.
  static void Extract(std::span<const Word> bits, std::size_t first,
                      std::size_t modes, std::span<Word> out) {
    ArrayRequire(out.size() == Words(modes) &&
                     bits.size() >= Words(ArraySizeAdd(first, modes)),
                 ArrayErrorCode::kBounds);
    const auto base = first / kWordBits, shift = first % kWordBits;
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = bits[base + i] >> shift;
      if (shift && base + i + 1 < bits.size()) {
        out[i] |= bits[base + i + 1] << (kWordBits - shift);
      }
    }
    if (const auto tail = modes % kWordBits; tail) {
      out.back() &= (Word{1} << tail) - 1;
    }
  }
  // The two actions use the same phase: the current occupation below mode.
  static int Phase(std::span<const Word> bits, std::size_t mode) {
    const auto word = mode / kWordBits;
    unsigned parity =
        std::popcount(bits[word] & ((Word{1} << (mode % kWordBits)) - 1));
    for (std::size_t w = 0; w < word; ++w) {
      parity ^= std::popcount(bits[w]);
    }
    return (parity & 1) ? -1 : 1;
  }

  // Exterior action of a validated monomial map, including fermion parity.
  // Phases are quarter turns. Input and output are distinct occupation buffers.
  static unsigned TransformOccupationInto(
      std::span<const Word> input, std::span<Word> output,
      std::span<const std::size_t> destinations,
      std::span<const std::uint8_t> phases, unsigned phase = 0) {
    std::ranges::fill(output, Word{0});
    int order = 1;
    for (std::size_t word = 0; word < input.size(); ++word) {
      for (auto bits = input[word]; bits; bits &= bits - 1) {
        const auto p = word * kWordBits + std::countr_zero(bits);
        const auto q = destinations[p];
        phase += phases[p];
        if (order * Phase(output, q) < 0) {
          phase += 2;
        }
        order = -order;
        Toggle(output, q);
      }
    }
    return phase & 3U;
  }

 private:
  static Buffer<std::size_t> AllocateTable(std::size_t modes,
                                           std::size_t electrons,
                                           Allocator allocator,
                                           std::size_t memory_limit) {
    const auto bytes = TableBytes(modes, electrons);
    ArrayRequire(bytes <= memory_limit, ArrayErrorCode::kWorkspace);
    return AllocateSolverBuffer<std::size_t>(allocator,
                                             bytes / sizeof(std::size_t));
  }
  std::size_t Index(std::size_t p, std::size_t i) const {
    return p * minority_ + i - 1;
  }
  std::size_t Choose(std::size_t p, std::size_t i) const {
    return i == 0 ? 1 : table_.Data()[Index(p, i)];
  }

  std::size_t modes_, electrons_, dimension_, minority_;
  Buffer<std::size_t> table_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_SPACE_HPP
