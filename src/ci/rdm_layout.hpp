#ifndef AUTOQC_CI_RDM_LAYOUT_HPP
#define AUTOQC_CI_RDM_LAYOUT_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"

namespace autoqc {

// Single (bra, ket) pair of active-space 0..4 RDMs/TRDMs in exact canonical
// convention:
//   - Spinor (T = std::complex<double>):
//       rdm0 = <bra | ket>
//       rdm1[p, q] = <bra | a†_p a_q | ket>
//       packed_k[P, Q] = <bra | a†_{p_1}..a†_{p_k} a_{q_k}..a_{q_1} | ket>
//       in strict colexicographic order [C(n_A, k), C(n_A, k)], ZERO dense
//       n_A^8!
//   - Scalar (T = double):
//       rdm0 = <bra | ket>
//       rdm_k[p_1..p_k, q_1..q_k] = <bra | e_{p_1 q_1, ..., p_k q_k} | ket>
//       normal-ordered unitary-group generators.
enum class ICRDMStorageLayout : std::uint8_t {
  kDense,
  kPartialPacked,
  kFullPacked
};

enum class RDMLayoutPolicy : std::uint8_t {
  kAuto,
  kDense,
  kPartialPacked,
  kPacked
};

template <LapackScalar T>
constexpr ICRDMStorageLayout ICResolveRDMLayout(RDMLayoutPolicy policy,
                                                std::size_t n_active) {
  switch (policy) {
    case RDMLayoutPolicy::kDense:
      return ICRDMStorageLayout::kDense;
    case RDMLayoutPolicy::kPartialPacked:
      return ICRDMStorageLayout::kPartialPacked;
    case RDMLayoutPolicy::kPacked:
      return ICRDMStorageLayout::kFullPacked;
    case RDMLayoutPolicy::kAuto:
      // Scalar joint-pair packing pays off from six active orbitals.
      return std::same_as<T, double> && n_active < 6
                 ? ICRDMStorageLayout::kDense
                 : ICRDMStorageLayout::kFullPacked;
  }
  throw ArrayError(ArrayErrorCode::kLayout);
}

template <LapackScalar T>
constexpr std::array<std::size_t, 5> ICRDMElements(std::size_t active,
                                                   std::size_t max_rank,
                                                   ICRDMStorageLayout layout) {
  ArrayRequire(max_rank <= 4 && layout <= ICRDMStorageLayout::kFullPacked);
  std::array<std::size_t, 5> counts{1};
  std::size_t power = 1;
  for (std::size_t k = 1; k <= max_rank; ++k) {
    if constexpr (!std::same_as<T, double>) {
      const auto c = CombinationCount(active, k);
      if (layout == ICRDMStorageLayout::kFullPacked) {
        counts[k] = ArrayMultiply(c, c);
        continue;
      }
      power = ArrayMultiply(power, active);
      counts[k] = ArrayMultiply(
          layout == ICRDMStorageLayout::kPartialPacked ? c : power, power);
    } else if (k == 4 && layout != ICRDMStorageLayout::kDense) {
      const auto pairs = ArrayMultiply(active, active);
      const auto half = MultisetCombinationCount(pairs, 2);
      counts[k] = layout == ICRDMStorageLayout::kFullPacked
                      ? MultisetCombinationCount(pairs, 4)
                      : ArrayMultiply(half, half);
    } else {
      power = ArrayMultiply(power, active);
      counts[k] = ArrayMultiply(power, power);
    }
  }
  return counts;
}

template <LapackScalar T>
constexpr std::size_t ICRDMPairBytes(std::size_t active, std::size_t max_rank,
                                     ICRDMStorageLayout layout) {
  std::size_t elements = 0;
  for (const auto count : ICRDMElements<T>(active, max_rank, layout)) {
    elements = ArraySizeAdd(elements, count);
  }
  return ArrayMultiply(elements, sizeof(T));
}

constexpr std::size_t CISpinFreeJointPackedCount(std::size_t orbitals,
                                                 std::size_t degree) {
  return degree ? MultisetCombinationCount(ArrayMultiply(orbitals, orbitals),
                                           degree)
                : 1;
}

// Each determinant has N diagonal links and N*(K-N) single excitations.
// Fill the reverse links in source order to preserve the summation order.
struct CISpinLinks {
  struct Link {
    std::uint32_t pq, from;
    int sign;
  };
  static constexpr std::size_t Width(std::size_t n, std::size_t e) {
    ArrayRequire(e <= n);
    return e ? ArrayMultiply(e, ArraySizeAdd(n - e, 1)) : 0;
  }
  std::size_t width = 0;
  Buffer<Link> links;
  std::span<const Link> Row(std::size_t i) const {
    return links.Span().subspan(i * width, width);
  }
};

// Peak logical scratch excludes the input/output views. The Pascal tables
// and insertion cursors die before the numeric arena is allocated.
struct CISpinFreeRDMPlan {
  struct Column {
    std::uint32_t bra, ket;
    std::size_t first, offset;
  };
  enum class Slot : std::uint8_t {
    kM2,
    kG2,
    kM3,
    kKet,
    kBra,
    kG1,
    kPage,
    kHalf,
    kTile,
    kLocal,
    kG3,
    kCount
  };
  using Layout = ModuleMemoryPlan<as<std::size_t>(Slot::kCount)>;
  std::size_t determinants, degree, page_rows, columns, tile_rows, peak_bytes;
  Layout memory;

  template <LapackScalar T>
  static constexpr CISpinFreeRDMPlan Prepare(std::size_t n, std::size_t alpha,
                                             std::size_t beta, std::size_t rank,
                                             bool transition, bool packed,
                                             bool owner = true) {
    ArrayRequire(rank <= 4 && alpha <= n && beta <= n, ArrayErrorCode::kShape);
    const auto degree = std::min(rank, ArraySizeAdd(alpha, beta));
    const auto da = CIDeterminantSpace::Dimension(n, alpha);
    const auto db = CIDeterminantSpace::Dimension(n, beta);
    const auto dim = ArrayMultiply(da, db);
    const auto pairs = degree ? ArrayMultiply(n, n) : 0UZ;
    const auto n4 = degree >= 2 ? ArrayMultiply(pairs, pairs) : 0UZ;
    const auto n6 = degree >= 3 ? ArrayMultiply(n4, pairs) : 0UZ;
    const auto rows = degree >= 3 ? std::min(dim, packed ? 128UZ : 64UZ) : 0UZ;
    const auto cols =
        degree == 4 ? (packed ? MultisetCombinationCount(pairs, 2) : n4) : 0UZ;
    if (packed && cols) {
      (void)CISpinFreeJointPackedCount(n, 4);
      ArrayRequire(n4 - 1 <= std::numeric_limits<std::uint32_t>::max(),
                   ArrayErrorCode::kOverflow);
    }
    const auto tile = std::min(256UZ, cols);
    const auto v = ArrayMultiply(dim, pairs);
    const auto local =
        packed && cols && !owner ? CISpinFreeJointPackedCount(n, 4) : 0UZ;
    // 0: first and second moments, 1: paged Gram products, 2: normal ordering.
    std::array<ModuleMemorySlot, as<std::size_t>(Slot::kCount)> slots{};
    const auto add = [&](Slot slot, std::size_t count, std::size_t first,
                         std::size_t last) {
      slots[as<std::size_t>(slot)] =
          ModuleMemorySlot::For<T>(count, first, last, MemoryPurpose::kPhase);
    };
    add(Slot::kM2, n4, 0, 3);
    add(Slot::kG2, owner ? n4 : 0, 0, 3);
    add(Slot::kM3, n6, 1, 3);
    add(Slot::kKet, v, 0, 2);
    add(Slot::kBra, degree >= 2 && transition ? v : 0, 0, 2);
    add(Slot::kG1, pairs, 0, 1);
    add(Slot::kPage,
        ArrayMultiply(ArrayMultiply(rows, n4), cols && transition ? 2UZ : 1UZ),
        1, 2);
    add(Slot::kHalf, packed ? ArrayMultiply(ArrayMultiply(rows, cols), 2) : 0,
        1, 2);
    add(Slot::kTile, ArrayMultiply(tile, cols), 1, 2);
    add(Slot::kLocal, local, 1, 2);
    add(Slot::kG3, owner ? n6 : 0, 2, 3);
    const auto layout = Layout::Prepare(slots);
    std::size_t links = 0, peak = 0;
    const auto account = [&](std::size_t e, std::size_t d) {
      if (!degree || !e) {
        return;
      }
      ArrayRequire(d - 1 <= std::numeric_limits<std::uint32_t>::max() &&
                       pairs - 1 <= std::numeric_limits<std::uint32_t>::max(),
                   ArrayErrorCode::kOverflow);
      const auto entries = ArrayMultiply(d, CISpinLinks::Width(n, e));
      links = ArraySizeAdd(links,
                           ArrayMultiply(entries, sizeof(CISpinLinks::Link)));
      const auto cursor = ArrayMultiply(d, sizeof(std::size_t));
      const auto words = ArrayMultiply(CIDeterminantSpace::Words(n),
                                       sizeof(CIDeterminantSpace::Word));
      const auto scratch = ArraySizeAdd(CIDeterminantSpace::TableBytes(n, e),
                                        ArraySizeAdd(cursor, words));
      peak = std::max(peak, ArraySizeAdd(links, scratch));
    };
    account(alpha, da);
    if (beta != alpha) {
      account(beta, db);
    }
    const auto map = packed ? ArrayMultiply(cols, sizeof(Column)) : 0UZ;
    peak =
        std::max(peak, ArraySizeAdd(links, ArraySizeAdd(map, layout.Bytes())));
    return {dim, degree, rows, cols, tile, peak, layout};
  }
};

}  // namespace autoqc
#endif  // AUTOQC_CI_RDM_LAYOUT_HPP
