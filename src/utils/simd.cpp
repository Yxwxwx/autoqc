#include "utils/simd.hpp"

#include "utils/blas.hpp"

namespace autoqc {

extern "C" const BlasGemmKernels* AutoqcBlasBaseline();
extern "C" const BlasGemmKernels* AutoqcBlasAvx2();
extern "C" const BlasGemmKernels* AutoqcBlasAvx512();

SimdIsa SimdRuntimeIsa() noexcept {
  static const SimdIsa kIsa = [] {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
      if (__builtin_cpu_supports("avx512f") &&
          __builtin_cpu_supports("avx512cd") &&
          __builtin_cpu_supports("avx512dq") &&
          __builtin_cpu_supports("avx512vl")) {
        return SimdIsa::kAvx512;
      }
      return SimdIsa::kAvx2;
    }
    return SimdIsa::kBaseline;
  }();
  return kIsa;
}
const BlasGemmKernels& SelectedBlasGemmKernels() noexcept {
  static const BlasGemmKernels* const kKernels = [] {
    switch (SimdRuntimeIsa()) {
      case SimdIsa::kBaseline:
        return AutoqcBlasBaseline();
      case SimdIsa::kAvx2:
        return AutoqcBlasAvx2();
      case SimdIsa::kAvx512:
        return AutoqcBlasAvx512();
    }
    return AutoqcBlasBaseline();
  }();
  return *kKernels;
}

}  // namespace autoqc
