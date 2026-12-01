#ifndef AUTOQC_UTILS_POINT_GROUP_HPP
#define AUTOQC_UTILS_POINT_GROUP_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "utils/cast.hpp"

namespace autoqc {

enum class PointGroup : std::uint8_t {
  kC1,
  kCi,
  kC2,
  kCs,
  kC2h,
  kC2v,
  kD2,
  kD2h
};

struct IrrepFusionChannel {
  std::uint16_t irrep;
  std::uint16_t multiplicity;
};

// Ordinary sign-flip groups in fixed Cartesian axes. Element/irrep labels
// encode the listed generators, not external PySCF or Molpro numbering.
// These tables describe algebra, not a certificate of molecular symmetry.
template <PointGroup group>
class PointGroupTable {
  static_assert(group >= PointGroup::kC1 && group <= PointGroup::kD2h);

 public:
  static constexpr std::size_t kRank = [] {
    if constexpr (group == PointGroup::kC1) {
      return 0;
    }
    if constexpr (group == PointGroup::kD2h) {
      return 3;
    }
    if constexpr (group == PointGroup::kC2h || group == PointGroup::kC2v ||
                  group == PointGroup::kD2) {
      return 2;
    }
    return 1;
  }();
  static constexpr std::size_t kOrder = std::size_t{1} << kRank;
  static constexpr std::size_t kIrrepCount = kOrder;
  static constexpr std::uint16_t kIdentity = 0;
  // Versioned convention: generator order and Cartesian axes are part of it.
  static constexpr std::uint64_t kConvention =
      0x4151435047000100ULL + as<unsigned>(group);
  // Each bit denotes a reversed Cartesian coordinate: x=1, y=2, z=4.
  static constexpr std::array<unsigned, kRank> kGeneratorMasks = [] {
    if constexpr (group == PointGroup::kC1) {
      return std::array<unsigned, 0>{};
    }
    if constexpr (group == PointGroup::kCi) {
      return std::array{7U};
    }
    if constexpr (group == PointGroup::kC2) {
      return std::array{3U};
    }
    if constexpr (group == PointGroup::kCs) {
      return std::array{4U};
    }
    if constexpr (group == PointGroup::kC2h) {
      return std::array{3U, 4U};
    }
    if constexpr (group == PointGroup::kC2v) {
      return std::array{1U, 2U};
    }
    if constexpr (group == PointGroup::kD2) {
      return std::array{3U, 5U};
    }
    if constexpr (group == PointGroup::kD2h) {
      return std::array{1U, 2U, 4U};
    }
  }();

  static constexpr std::uint16_t Multiply(std::uint16_t a, std::uint16_t b) {
    Check(a);
    Check(b);
    return a ^ b;
  }
  static constexpr std::uint16_t Inverse(std::uint16_t element) {
    Check(element);
    return element;
  }
  static constexpr unsigned CoordinateMask(std::uint16_t element) {
    Check(element);
    unsigned mask = 0;
    for (std::size_t i = 0; i < kRank; ++i) {
      if ((element & (1U << i)) != 0) {
        mask ^= kGeneratorMasks[i];
      }
    }
    return mask;
  }
  static constexpr std::array<int, 9> CartesianMatrix(std::uint16_t element) {
    const unsigned mask = CoordinateMask(element);
    return {(mask & 1U) ? -1 : 1, 0, 0, 0, (mask & 2U) ? -1 : 1, 0, 0, 0,
            (mask & 4U) ? -1 : 1};
  }
  static constexpr unsigned Dimension(std::uint16_t irrep) {
    Check(irrep);
    return 1;
  }
  static constexpr std::uint16_t Dual(std::uint16_t irrep) {
    Check(irrep);
    return irrep;
  }
  static constexpr int Character(std::uint16_t irrep, std::uint16_t element) {
    Check(irrep);
    Check(element);
    return (std::popcount(as<unsigned>(irrep & element)) % 2) ? -1 : 1;
  }
  static constexpr std::array<int, 1> Representation(std::uint16_t irrep,
                                                     std::uint16_t element) {
    return {Character(irrep, element)};
  }
  static constexpr std::array<IrrepFusionChannel, 1> Fuse(std::uint16_t a,
                                                          std::uint16_t b) {
    return {{{Multiply(a, b), 1}}};
  }
  // All rows and multiplicities are one; the real CG gauge is +1.
  static constexpr int ClebschGordan(std::uint16_t a, std::uint16_t b,
                                     std::uint16_t c) {
    Check(c);
    return Multiply(a, b) == c ? 1 : 0;
  }
  // Only ordinary single-valued representations are provided here.
  static constexpr int CentralSign(std::uint16_t irrep) {
    Check(irrep);
    return 1;
  }

 private:
  static constexpr void Check(std::uint16_t label) {
    if (label >= kOrder) {
      throw std::out_of_range("Point group label");
    }
  }
};

// Restriction uses the actual Cartesian operation embedding. The result is
// in the subgroup's convention; equal-size or isomorphic groups need not embed.
template <PointGroup parent, PointGroup subgroup>
constexpr std::uint16_t RestrictPointGroupIrrep(std::uint16_t irrep) {
  using Parent = PointGroupTable<parent>;
  using Subgroup = PointGroupTable<subgroup>;
  (void)Parent::Dimension(irrep);
  std::uint16_t result = 0;
  for (std::size_t i = 0; i < Subgroup::kRank; ++i) {
    bool found = false;
    for (std::uint16_t g = 0; g < Parent::kOrder; ++g) {
      if (Parent::CoordinateMask(g) == Subgroup::kGeneratorMasks[i]) {
        if (Parent::Character(irrep, g) == -1) {
          result |= 1U << i;
        }
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::invalid_argument("Point group is not a subgroup");
    }
  }
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_POINT_GROUP_HPP
