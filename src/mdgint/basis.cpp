#include <array>
#include <cstddef>
#include <span>
#include <utility>

#include "gto.hpp"
#include "mdgint.hpp"

namespace mdgint {

// Based on LibintX ao/md/basis.cc, commit dd5bb8b9536c913a.
// Copyright (C) 2020-2023 Andrey Asadchev and Edward F. Valeev.
// LGPL-3.0; see LibintX-LICENSE and LibintX-COPYING.
template <typename T, bool kPure>
NativePairBatch<T> NativePreparePairDispatch(std::span<const Shell> a,
                                             std::span<const Shell> b,
                                             int phase) {
  using Prepare = NativePairBatch<T> (*)(std::span<const Shell>,
                                         std::span<const Shell>, int);
  static constexpr auto kTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        return std::array<Prepare, sizeof...(kI)>{
            &NativePreparePairs<kI % 7, kI / 7, T, kPure>...};
      }(std::make_index_sequence<49>{});
  return kTable[a[0].angular + b[0].angular * 7](a, b, phase);
}

template NativePairBatch<double> NativePreparePairDispatch<double, true>(
    std::span<const Shell>, std::span<const Shell>, int);
template NativePairBatch<double> NativePreparePairDispatch<double, false>(
    std::span<const Shell>, std::span<const Shell>, int);
#if MDGINT_SIMD_WIDTH > 1
template NativePairBatch<NativeMD4Vector>
NativePreparePairDispatch<NativeMD4Vector, true>(std::span<const Shell>,
                                                 std::span<const Shell>, int);
template NativePairBatch<NativeMD4Vector>
NativePreparePairDispatch<NativeMD4Vector, false>(std::span<const Shell>,
                                                  std::span<const Shell>, int);
#endif

#if MDGINT_SIMD_WIDTH == 8 && defined(MDGINT_PROJECTION_AVX512VL)
template NativePairBatch<NativeMD4HalfVector>
NativePreparePairDispatch<NativeMD4HalfVector, true>(std::span<const Shell>,
                                                     std::span<const Shell>,
                                                     int);
#endif

}  // namespace mdgint
