#include "gto.hpp"

namespace mdgint {

#if defined(MDGINT_MD4_LOW_HALF)
template std::vector<double> NativeLowHalfQuartets<MDGINT_MD4_BRA>(
    const ShellBatchView&);
#elif defined(MDGINT_MD4_HALF)
template std::vector<double> NativeDispatchHighQuartets<MDGINT_MD4_BRA>(
    const NativePairBatch<NativeMD4HalfVector>&, const NativePairBatch<double>&,
    const std::array<int, 4>&, const std::array<int, 4>&);
#else
template std::vector<double>
NativeDispatchQuartets<MDGINT_MD4_BRA, NativeMD4Vector>(
    const NativePairBatch<NativeMD4Vector>&, const NativePairBatch<double>&,
    const std::array<int, 4>&, const std::array<int, 4>&, bool);
#if MDGINT_SIMD_WIDTH == 8 && MDGINT_MD4_BRA <= 2
template std::vector<double>
NativeDispatchQuartets<MDGINT_MD4_BRA, NativeMD4HalfVector>(
    const NativePairBatch<NativeMD4HalfVector>&, const NativePairBatch<double>&,
    const std::array<int, 4>&, const std::array<int, 4>&, bool);
#endif
#if MDGINT_MD4_BRA == 0 || MDGINT_MD4_BRA == 2 || MDGINT_MD4_BRA == 4 || \
    MDGINT_MD4_BRA == 5
template std::vector<double> NativeDispatchHotQuartets<MDGINT_MD4_BRA>(
    const ShellBatchView&, Representation);
#endif
#endif

}  // namespace mdgint
