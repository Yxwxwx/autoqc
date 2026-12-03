#ifndef AUTOQC_CI_RDM_LAYOUT_HPP
#define AUTOQC_CI_RDM_LAYOUT_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "wick/packed.hpp"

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

template <LapackScalar T>
constexpr std::array<std::size_t, 5> ICRDMElements(std::size_t active,
                                                   std::size_t max_rank,
                                                   ICRDMStorageLayout layout) {
  ArrayRequire(max_rank <= 4 && layout <= ICRDMStorageLayout::kFullPacked);
  std::array<std::size_t, 5> counts{1};
  std::size_t power = 1;
  for (std::size_t k = 1; k <= max_rank; ++k) {
    if constexpr (!std::same_as<T, double>) {
      const auto c = WickCombinationCount(active, k);
      if (layout == ICRDMStorageLayout::kFullPacked) {
        counts[k] = ArrayMultiply(c, c);
        continue;
      }
      power = ArrayMultiply(power, active);
      counts[k] = ArrayMultiply(
          layout == ICRDMStorageLayout::kPartialPacked ? c : power, power);
    } else if (k == 4 && layout != ICRDMStorageLayout::kDense) {
      const auto pairs = ArrayMultiply(active, active);
      const auto half = WickMultisetCombinationCount(pairs, 2);
      counts[k] = layout == ICRDMStorageLayout::kFullPacked
                      ? WickMultisetCombinationCount(pairs, 4)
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

}  // namespace autoqc
#endif  // AUTOQC_CI_RDM_LAYOUT_HPP
