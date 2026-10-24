#ifndef AUTOQC_UTILS_SIMD_HPP
#define AUTOQC_UTILS_SIMD_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

// The umbrella also provides the unsupported-architecture batch fallback.
#include <xsimd/config/xsimd_arch.hpp>               // IWYU pragma: export
#include <xsimd/types/xsimd_avx2_register.hpp>       // IWYU pragma: export
#include <xsimd/types/xsimd_avx512dq_register.hpp>   // IWYU pragma: export
#include <xsimd/types/xsimd_avx512f_register.hpp>    // IWYU pragma: export
#include <xsimd/types/xsimd_avx_register.hpp>        // IWYU pragma: export
#include <xsimd/types/xsimd_fma3_avx2_register.hpp>  // IWYU pragma: export
#include <xsimd/types/xsimd_fma3_avx_register.hpp>   // IWYU pragma: export
#include <xsimd/types/xsimd_fma3_sse_register.hpp>   // IWYU pragma: export
#include <xsimd/types/xsimd_neon64_register.hpp>     // IWYU pragma: export
#include <xsimd/types/xsimd_sse4_2_register.hpp>     // IWYU pragma: export
#include <xsimd/xsimd.hpp>                           // IWYU pragma: keep
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
#include <xsimd/types/xsimd_api.hpp>    // IWYU pragma: export
#include <xsimd/types/xsimd_batch.hpp>  // IWYU pragma: export
#endif

namespace autoqc {

enum class SimdIsa : std::uint8_t { kBaseline, kAvx2, kAvx512 };
// Target flags belong to this translation unit, not a coalesced weak helper.
[[maybe_unused]] static constexpr SimdIsa SimdCompiledIsa() noexcept {
#if defined(__AVX512F__) && defined(__AVX512CD__) && defined(__AVX512DQ__) && \
    defined(__AVX512VL__) && defined(__AVX2__) && defined(__FMA__)
  return SimdIsa::kAvx512;
#elif defined(__AVX2__) && defined(__FMA__)
  return SimdIsa::kAvx2;
#else
  return SimdIsa::kBaseline;
#endif
}
#if defined(AUTOQC_RUNTIME_SIMD)
SimdIsa SimdRuntimeIsa() noexcept;
#endif

// ISA types stay in inline numerical helpers, never in exported library ABIs.
// Pass Arch explicitly when a kernel is instantiated for multiple targets.
template <class T, class Arch = xsimd::default_arch>
using SimdBatch = xsimd::batch<T, Arch>;

template <class Batch, class Function>
Batch SimdGenerate(Function&& value) {
  return [&]<std::size_t... indices>(std::index_sequence<indices...>) {
    return Batch{value(std::integral_constant<std::size_t, indices>{})...};
  }(std::make_index_sequence<Batch::size>{});
}

// count <= Batch::size; inactive lanes receive a domain-safe caller value.
// Staging avoids relying on an ISA's masked-load fault suppression.
template <class Batch>
Batch SimdLoadPartial(const typename Batch::value_type* source,
                      std::size_t count,
                      typename Batch::value_type padding = {}) {
  assert(count <= Batch::size);
  std::array<typename Batch::value_type, Batch::size> values;
  values.fill(padding);
  if (count != 0) {
    std::copy_n(source, count, values.data());
  }
  return Batch::load_unaligned(values.data());
}

template <class Batch>
void SimdStorePartial(Batch value, typename Batch::value_type* output,
                      std::size_t count) {
  assert(count <= Batch::size);
  std::array<typename Batch::value_type, Batch::size> values;
  value.store_unaligned(values.data());
  if (count != 0) {
    std::copy_n(values.data(), count, output);
  }
}

// Scalar FMA also depends on ISA flags; do not coalesce it across target TUs.
template <std::floating_point T>
static T SimdFma(T x, T y, T z) {
  return std::fma(x, y, z);
}

// Compensated MD arithmetic needs a genuinely fused result on every target.
// xsimd::fma alone is not fused for architectures without an FMA instruction.
template <std::floating_point T, class Arch>
SimdBatch<T, Arch> SimdFma(SimdBatch<T, Arch> x, SimdBatch<T, Arch> y,
                           SimdBatch<T, Arch> z) {
  if constexpr (std::is_base_of_v<xsimd::fma3<xsimd::sse4_2>, Arch> ||
                std::is_base_of_v<xsimd::fma3<xsimd::avx>, Arch> ||
                std::is_base_of_v<xsimd::fma3<xsimd::avx2>, Arch> ||
                std::is_base_of_v<xsimd::avx512f, Arch> ||
                std::is_base_of_v<xsimd::neon64, Arch>) {
    return xsimd::fma(x, y, z);
  } else {
    std::array<T, SimdBatch<T, Arch>::size> a, b, c;
    x.store_unaligned(a.data());
    y.store_unaligned(b.data());
    z.store_unaligned(c.data());
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] = std::fma(a[i], b[i], c[i]);
    }
    return SimdBatch<T, Arch>::load_unaligned(a.data());
  }
}

}  // namespace autoqc

#if defined(AUTOQC_SIMD_COMPILE)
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
#endif

#endif  // AUTOQC_UTILS_SIMD_HPP
