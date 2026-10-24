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
NativePairBatch<T> NativePreparePairDispatch(ShellRange a, ShellRange b,
                                             int phase, bool fold_pairs) {
  using Prepare = NativePairBatch<T> (*)(ShellRange, ShellRange, int, bool);
  static constexpr auto kTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        return std::array<Prepare, sizeof...(kI)>{
            &NativePreparePairs<kI % 7, kI / 7, T, kPure>...};
      }(std::make_index_sequence<49>{});
  return kTable[a[0].angular + b[0].angular * 7](a, b, phase, fold_pairs);
}

template NativePairBatch<double> NativePreparePairDispatch<double, true>(
    ShellRange, ShellRange, int, bool);
template NativePairBatch<double> NativePreparePairDispatch<double, false>(
    ShellRange, ShellRange, int, bool);
#if MDGINT_SIMD_WIDTH > 1
template NativePairBatch<NativeMD4Vector>
NativePreparePairDispatch<NativeMD4Vector, true>(ShellRange, ShellRange, int,
                                                 bool);
template NativePairBatch<NativeMD4Vector>
NativePreparePairDispatch<NativeMD4Vector, false>(ShellRange, ShellRange, int,
                                                  bool);
#endif

#if MDGINT_SIMD_WIDTH == 8 && defined(MDGINT_PROJECTION_AVX512VL)
template NativePairBatch<NativeMD4HalfVector>
NativePreparePairDispatch<NativeMD4HalfVector, true>(ShellRange, ShellRange,
                                                     int, bool);
#endif

}  // namespace mdgint
