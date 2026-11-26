#ifndef AUTOQC_MP_RESPONSE_HPP
#define AUTOQC_MP_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// Slots: Eref, F_1..F_m, W_1..W_floor((n-1)/2), then row-major S_ab.
// The overlap width is m for odd n and m-1 for even n. Unused slots stay
// inactive; S_ab and S_ba are independent values, including complex inputs.
template <std::size_t order>
constexpr std::size_t MPSeriesMomentElements() {
  static_assert(order >= 2);
  constexpr auto m = order / 2, odd = (order - 1) / 2,
                 width = order % 2 ? m : m - 1;
  return ArraySizeAdd(ArraySizeAdd(1, ArraySizeAdd(m, odd)),
                      ArrayMultiply(width, width));
}

// Static parameters avoid captured index addresses in Enzyme's activity
// analysis. The same finite realified arithmetic serves primal and AD.
template <std::size_t order, std::size_t e, std::size_t k, class Real,
          bool complex>
inline void MPSeriesCorrectionTerm(const Real* moments, Real* output) {
  constexpr auto m = order / 2, odd = (order - 1) / 2,
                 width = order % 2 ? m : m - 1;
  constexpr auto a = k / width + 1, b = k % width + 1, grade = e / 2;
  if constexpr (e % 2 ? a <= grade && b <= grade && a + b <= e - 2
                      : a < grade && b < grade) {
    constexpr auto c = complex ? 2UZ : 1UZ, previous = e - a - b,
                   moment = 1 + m + odd + k;
    const auto er = output[c * previous], sr = moments[c * moment];
    if constexpr (complex) {
      const auto ei = output[c * previous + 1], si = moments[c * moment + 1];
      output[c * e] -= er * sr - ei * si;
      output[c * e + 1] -= er * si + ei * sr;
    } else {
      output[e] -= er * sr;
    }
  }
}
template <std::size_t order, std::size_t e, class Real, bool complex,
          std::size_t... k>
inline void MPSeriesCorrectionGrade(const Real* moments, Real* output,
                                    std::index_sequence<k...>) {
  constexpr auto c = complex ? 2UZ : 1UZ,
                 slot = e % 2 ? order / 2 + e / 2 : e / 2;
  for (auto component = 0UZ; component < c; ++component) {
    output[c * e + component] =
        (e % 2 ? Real{1} : Real{-1}) * moments[c * slot + component];
  }
  (MPSeriesCorrectionTerm<order, e, k, Real, complex>(moments, output), ...);
}
template <std::size_t order, class Real, bool complex, std::size_t... g>
inline void MPSeriesCorrectionSequence(const Real* moments, Real* output,
                                       std::index_sequence<g...>) {
  constexpr auto m = order / 2, width = order % 2 ? m : m - 1,
                 c = complex ? 2UZ : 1UZ;
  constexpr auto count = ArrayMultiply(c, ArraySizeAdd(order, 1));
  constexpr auto overlaps = ArrayMultiply(width, width);
  std::fill_n(output, count, Real{});
  for (auto component = 0UZ; component < c; ++component) {
    output[component] = moments[component];
  }
  (MPSeriesCorrectionGrade<order, g + 2, Real, complex>(
       moments, output, std::make_index_sequence<overlaps>{}),
   ...);
}
template <std::size_t order, class Real, bool complex>
inline void MPSeriesCorrectionFinite(const Real* moments, Real* output) {
  static_assert(order >= 2);
  (void)MPSeriesMomentElements<order>();
  MPSeriesCorrectionSequence<order, Real, complex>(
      moments, output, std::make_index_sequence<order - 1>{});
}

// Overwrite all E_0..E_n (including shifted E_1=0). This finite-domain scalar
// recurrence does not generate moments or solve amplitudes. No allocation.
template <std::size_t order, LapackScalar T>
void MPSeriesCorrectionsInto(std::span<const std::type_identity_t<T>> moments,
                             std::span<std::type_identity_t<T>> output) {
  ArrayRequire(moments.size() == MPSeriesMomentElements<order>() &&
                   output.size() == ArraySizeAdd(order, 1),
               ArrayErrorCode::kShape);
  const auto input_bytes = ArrayMultiply(moments.size(), sizeof(T));
  const auto output_bytes = ArrayMultiply(output.size(), sizeof(T));
  ArrayRequire(!ArrayRangesOverlap(moments.data(), input_bytes, output.data(),
                                   output_bytes),
               ArrayErrorCode::kAliasing);
  MPSeriesCorrectionFinite<order, ArrayReal<T>, !std::is_arithmetic_v<T>>(
      reinterpret_cast<const ArrayReal<T>*>(moments.data()),
      reinterpret_cast<ArrayReal<T>*>(output.data()));
}

// Capacity of this precompiled FP64 derivative profile, not a bound on the
// generic scalar recurrence or host MP rules. New orders need a provider.
inline constexpr std::size_t kMPSeriesAutodiffOrder = 6;
// A generated provider specializes this before first use and links all three
// derivatives for both FP64 types; availability alone supplies no definitions.
template <std::size_t order>
inline constexpr bool kMPSeriesAutodiffAvailable =
    order >= 2 && order <= kMPSeriesAutodiffOrder;
template <std::size_t order, class T>
concept MPSeriesDerivativeProfile =
    order >= 2 && kMPSeriesAutodiffAvailable<order> &&
    (std::same_as<T, double> || std::same_as<T, std::complex<double>>);

template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
constexpr std::size_t MPSeriesJvpWorkspaceElements() {
  const auto count = ArraySizeAdd(order, 1);
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
constexpr std::size_t MPSeriesVjpWorkspaceElements() {
  const auto count = ArraySizeAdd(MPSeriesMomentElements<order>(),
                                  ArrayMultiply(2, ArraySizeAdd(order, 1)));
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
constexpr std::size_t MPSeriesVjpJvpWorkspaceElements() {
  const auto count = ArrayMultiply(2, MPSeriesVjpWorkspaceElements<order, T>());
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}

// JVP overwrites; VJP and directional VJP add to both caller adjoints and
// preserve seeds. All spans are disjoint from writable spans and workspace.
// Workspace holds numeric arrays; no tape survives a call.
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesJvpInto(std::span<const T> moments, std::span<const T> direction,
                     std::span<T> tangent, std::span<T> workspace);
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesVjpInto(std::span<const T> moments, std::span<const T> seed,
                     std::span<T> adjoint, std::span<T> workspace);
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesVjpJvpInto(std::span<const T> moments,
                        std::span<const T> direction, std::span<const T> seed,
                        std::span<const T> seed_direction, std::span<T> adjoint,
                        std::span<T> adjoint_direction, std::span<T> workspace);

enum class MP2Kernel : std::uint8_t {
  kCanonicalEnergy,
  kCanonicalResidual,
  kRestrictedEnergy,
  kRestrictedResidual,
  kOppositeSpinEnergy,
  kOppositeSpinResidual,
  kSinglesEnergy,
  kSinglesResidual,
  kRestrictedOwnerEnergy,
  kRestrictedOwnerResidual
};
template <MP2Kernel kernel>
inline constexpr std::size_t kMP2KernelInputs =
    std::to_underlying(kernel) % 2 == 0             ? 2
    : kernel == MP2Kernel::kOppositeSpinResidual    ? 6
    : kernel == MP2Kernel::kRestrictedOwnerResidual ? 5
                                                    : 4;
template <MP2Kernel kernel, LapackScalar T>
using MP2KernelInputs = std::array<NDArray<const T>, kMP2KernelInputs<kernel>>;

constexpr std::size_t MP2JvpPackedElements(std::size_t input,
                                           std::size_t output) {
  return output ? ArraySizeAdd(ArrayMultiply(input, 2), output) : 0;
}
constexpr std::size_t MP2VjpPackedElements(std::size_t input,
                                           std::size_t output,
                                           std::size_t largest_input) {
  return output
             ? ArrayMultiply(
                   ArraySizeAdd(ArraySizeAdd(input, output), largest_input), 2)
             : 0;
}

// Derivatives of generated finite-domain E/R kernels, not SCF iterations or
// orbital preparation. Directions/adjoints address each full input Storage().
// Tangent/seed are logical row-major outputs (one element for energy).
// JVP overwrites; VJP adds and preserves seed. All writable spans are disjoint
// from inputs, metadata and one another. No numerical allocation or tape
// survives a call; the caller owns scratch and every borrowed view's lifetime.
template <MP2Kernel kernel, LapackScalar T>
std::size_t MP2JvpWorkspaceElements(const MP2KernelInputs<kernel, T>& inputs);
template <MP2Kernel kernel, LapackScalar T>
std::size_t MP2VjpWorkspaceElements(const MP2KernelInputs<kernel, T>& inputs);
template <MP2Kernel kernel, LapackScalar T>
void MP2JvpInto(
    const MP2KernelInputs<kernel, T>& inputs,
    const std::array<std::span<const T>, kMP2KernelInputs<kernel>>& directions,
    std::span<T> tangent, std::span<T> workspace);
template <MP2Kernel kernel, LapackScalar T>
void MP2VjpInto(
    const MP2KernelInputs<kernel, T>& inputs, std::span<const T> seed,
    const std::array<std::span<T>, kMP2KernelInputs<kernel>>& adjoints,
    std::span<T> workspace);

}  // namespace autoqc

#if defined(AUTOQC_MP_AUTODIFF_COMPILE) || \
    defined(AUTOQC_MP_SERIES_AUTODIFF_COMPILE)
#include <algorithm>
#include <type_traits>

#if defined(AUTOQC_MP_AUTODIFF_COMPILE)
#include "mp/kernels.hpp"
#endif
#include "utils/autodiff.hpp"

namespace autoqc {

template <std::size_t order, class T>
[[gnu::noinline]] static void MPSeriesEnergyFinite(const ArrayReal<T>* moments,
                                                   ArrayReal<T>* output) {
  MPSeriesCorrectionFinite<order, ArrayReal<T>, !std::is_arithmetic_v<T>>(
      moments, output);
}
template <std::size_t order, class T>
[[gnu::noinline]] static void MPSeriesReverseFinite(const ArrayReal<T>* moments,
                                                    const ArrayReal<T>* seed,
                                                    ArrayReal<T>* adjoint,
                                                    ArrayReal<T>* workspace) {
  constexpr auto c = std::is_arithmetic_v<T> ? 1UZ : 2UZ;
  std::fill_n(adjoint, c * MPSeriesMomentElements<order>(), ArrayReal<T>{});
  std::copy_n(seed, c * (order + 1), workspace + c * (order + 1));
  EnzymeReverse(reinterpret_cast<void*>(MPSeriesEnergyFinite<order, T>),
                enzyme_dup, moments, adjoint, enzyme_dup, workspace,
                workspace + c * (order + 1));
}

template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesJvpInto(std::span<const T> moments, std::span<const T> direction,
                     std::span<T> tangent, std::span<T> workspace) {
  constexpr auto count = MPSeriesMomentElements<order>();
  ArrayRequire(moments.size() == count && direction.size() == count &&
                   tangent.size() == order + 1,
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= MPSeriesJvpWorkspaceElements<order, T>(),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{moments, direction},
                            std::array{tangent, workspace});
  EnzymeForward(reinterpret_cast<void*>(MPSeriesEnergyFinite<order, T>),
                enzyme_dup,
                reinterpret_cast<const ArrayReal<T>*>(moments.data()),
                reinterpret_cast<const ArrayReal<T>*>(direction.data()),
                enzyme_dup, reinterpret_cast<ArrayReal<T>*>(workspace.data()),
                reinterpret_cast<ArrayReal<T>*>(tangent.data()));
}
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesVjpInto(std::span<const T> moments, std::span<const T> seed,
                     std::span<T> adjoint, std::span<T> workspace) {
  constexpr auto count = MPSeriesMomentElements<order>();
  ArrayRequire(moments.size() == count && seed.size() == order + 1 &&
                   adjoint.size() == count,
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= MPSeriesVjpWorkspaceElements<order, T>(),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{moments, seed},
                            std::array{adjoint, workspace});
  MPSeriesReverseFinite<order, T>(
      reinterpret_cast<const ArrayReal<T>*>(moments.data()),
      reinterpret_cast<const ArrayReal<T>*>(seed.data()),
      reinterpret_cast<ArrayReal<T>*>(workspace.data()),
      reinterpret_cast<ArrayReal<T>*>(workspace.data() + count));
  for (std::size_t i = 0; i < count; ++i) {
    adjoint[i] += workspace[i];
  }
}
template <std::size_t order, class T>
  requires MPSeriesDerivativeProfile<order, T>
void MPSeriesVjpJvpInto(std::span<const T> moments,
                        std::span<const T> direction, std::span<const T> seed,
                        std::span<const T> seed_direction, std::span<T> adjoint,
                        std::span<T> adjoint_direction,
                        std::span<T> workspace) {
  constexpr auto count = MPSeriesMomentElements<order>(), outputs = order + 1;
  ArrayRequire(moments.size() == count && direction.size() == count &&
                   seed.size() == outputs && seed_direction.size() == outputs &&
                   adjoint.size() == count && adjoint_direction.size() == count,
               ArrayErrorCode::kShape);
  constexpr auto required = MPSeriesVjpJvpWorkspaceElements<order, T>();
  ArrayRequire(workspace.size() >= required, ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(
      std::array{moments, direction, seed, seed_direction},
      std::array{adjoint, adjoint_direction, workspace});
  std::fill_n(workspace.data(), required, T{});
  EnzymeForward(
      reinterpret_cast<void*>(MPSeriesReverseFinite<order, T>), enzyme_dup,
      reinterpret_cast<const ArrayReal<T>*>(moments.data()),
      reinterpret_cast<const ArrayReal<T>*>(direction.data()), enzyme_dup,
      reinterpret_cast<const ArrayReal<T>*>(seed.data()),
      reinterpret_cast<const ArrayReal<T>*>(seed_direction.data()), enzyme_dup,
      reinterpret_cast<ArrayReal<T>*>(workspace.data()),
      reinterpret_cast<ArrayReal<T>*>(workspace.data() + count), enzyme_dup,
      reinterpret_cast<ArrayReal<T>*>(workspace.data() + 2 * count),
      reinterpret_cast<ArrayReal<T>*>(workspace.data() + 2 * count +
                                      2 * outputs));
  for (std::size_t i = 0; i < count; ++i) {
    adjoint[i] += workspace[i];
    adjoint_direction[i] += workspace[count + i];
  }
}

#if defined(AUTOQC_MP_AUTODIFF_COMPILE)
// Selection is resolved while compiling each provider, never by tensor name.
#define AUTOQC_MP2_PROFILES(F)                             \
  F(kCanonicalEnergy, CanonicalMP2EnergyInto)              \
  F(kCanonicalResidual, CanonicalMP2ResidualInto)          \
  F(kRestrictedEnergy, RestrictedMP2EnergyInto)            \
  F(kRestrictedResidual, RestrictedMP2ResidualInto)        \
  F(kOppositeSpinEnergy, OppositeSpinMP2EnergyInto)        \
  F(kOppositeSpinResidual, OppositeSpinMP2ResidualInto)    \
  F(kSinglesEnergy, SemiCanonicalMP2SinglesEnergyInto)     \
  F(kSinglesResidual, SemiCanonicalMP2SinglesResidualInto) \
  F(kRestrictedOwnerEnergy, RestrictedMP2OwnerEnergyInto)  \
  F(kRestrictedOwnerResidual, RestrictedMP2OwnerResidualInto)

template <MP2Kernel kernel, LapackScalar T>
static auto PrepareMP2Derivative(const MP2KernelInputs<kernel, T>& inputs) {
  static_assert(kernel <= MP2Kernel::kRestrictedOwnerResidual);
  for (const auto source : inputs) {
    const NDArray<const T> checked(source.Storage(), source.shape(),
                                   source.strides(), source.Origin(),
                                   source.IsConjugated());
    ArrayRequire(checked.Size() == source.Size(), ArrayErrorCode::kLayout);
  }
#define AUTOQC_MP2_BIND(K, SYMBOL)                         \
  if constexpr (kernel == MP2Kernel::K) {                  \
    const auto dims = SYMBOL##Dimensions(inputs);          \
    return std::pair{dims, SYMBOL##Elements(dims.data())}; \
  }
  AUTOQC_MP2_PROFILES(AUTOQC_MP2_BIND)
#undef AUTOQC_MP2_BIND
}

template <MP2Kernel kernel, LapackScalar T>
[[gnu::noinline]] static void MP2FiniteKernel(const ArrayReal<T>* const* inputs,
                                              ArrayReal<T>* __restrict output,
                                              const std::size_t* dims) {
#define AUTOQC_MP2_EXECUTE(K, SYMBOL)                                      \
  if constexpr (kernel == MP2Kernel::K) {                                  \
    SYMBOL##Finite<ArrayReal<T>, !std::is_arithmetic_v<T>>(inputs, output, \
                                                           dims);          \
  }
  AUTOQC_MP2_PROFILES(AUTOQC_MP2_EXECUTE)
#undef AUTOQC_MP2_EXECUTE
}

template <MP2Kernel kernel, LapackScalar T>
static std::array<std::size_t, 2> MP2DerivativePacking(
    const MP2KernelInputs<kernel, T>& inputs) {
  std::size_t sum = 0, maximum = 0;
  for (const auto input : inputs) {
    sum = ArraySizeAdd(sum, input.Size());
    maximum = std::max(maximum, input.Size());
  }
  return {sum, maximum};
}

template <MP2Kernel kernel, LapackScalar T, std::size_t writes>
static void CheckMP2DerivativeMetadata(
    const MP2KernelInputs<kernel, T>& inputs,
    const std::array<std::span<T>, writes>& outputs,
    std::span<const std::byte> control) {
  for (const auto output : outputs) {
    ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                     &inputs, sizeof(inputs)) &&
                     !ArrayRangesOverlap(output.data(), output.size_bytes(),
                                         control.data(), control.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  for (const auto input : inputs)
    for (const auto output : outputs) {
      ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                       input.shape().data(),
                                       input.shape().size_bytes()) &&
                       !ArrayRangesOverlap(output.data(), output.size_bytes(),
                                           input.strides().data(),
                                           input.strides().size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
}

template <MP2Kernel kernel, LapackScalar T>
std::size_t MP2JvpWorkspaceElements(const MP2KernelInputs<kernel, T>& inputs) {
  const auto binding = PrepareMP2Derivative<kernel, T>(inputs);
  const auto [sum, maximum] = MP2DerivativePacking<kernel, T>(inputs);
  (void)maximum;
  const auto count = MP2JvpPackedElements(sum, binding.second);
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <MP2Kernel kernel, LapackScalar T>
std::size_t MP2VjpWorkspaceElements(const MP2KernelInputs<kernel, T>& inputs) {
  const auto binding = PrepareMP2Derivative<kernel, T>(inputs);
  const auto [sum, maximum] = MP2DerivativePacking<kernel, T>(inputs);
  const auto count = MP2VjpPackedElements(sum, binding.second, maximum);
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}

template <MP2Kernel kernel, LapackScalar T>
void MP2JvpInto(
    const MP2KernelInputs<kernel, T>& inputs,
    const std::array<std::span<const T>, kMP2KernelInputs<kernel>>& directions,
    std::span<T> tangent, std::span<T> workspace) {
  const auto binding = PrepareMP2Derivative<kernel, T>(inputs);
  const auto [sum, maximum] = MP2DerivativePacking<kernel, T>(inputs);
  (void)maximum;
  const auto required = MP2JvpPackedElements(sum, binding.second);
  ArrayRequire(tangent.size() == binding.second, ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= required, ArrayErrorCode::kWorkspace);
  std::array<std::span<const T>, 2 * kMP2KernelInputs<kernel>> reads;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    ArrayRequire(directions[i].size() == inputs[i].Storage().size(),
                 ArrayErrorCode::kShape);
    reads[i] = inputs[i].Storage();
    reads[i + inputs.size()] = directions[i];
  }
  CheckDerivativeBuffers<T>(reads, std::array{tangent, workspace});
  CheckMP2DerivativeMetadata<kernel, T>(
      inputs, std::array{tangent, workspace},
      std::as_bytes(std::span(&directions, 1)));
  if (!binding.second) {
    return;
  }
  std::array<const ArrayReal<T>*, kMP2KernelInputs<kernel>> values{}, shadow{};
  std::size_t offset = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto count = inputs[i].Size();
    auto primal = workspace.subspan(offset, count);
    auto direction = workspace.subspan(sum + offset, count);
    PackRangeInto(inputs[i], 0, primal);
    PackRangeInto(inputs[i].Rebind(directions[i], inputs[i].Origin()), 0,
                  direction);
    values[i] = reinterpret_cast<const ArrayReal<T>*>(primal.data());
    shadow[i] = reinterpret_cast<const ArrayReal<T>*>(direction.data());
    offset += count;
  }
  EnzymeForward(reinterpret_cast<void*>(MP2FiniteKernel<kernel, T>), enzyme_dup,
                values.data(), shadow.data(), enzyme_dup,
                reinterpret_cast<ArrayReal<T>*>(workspace.data() + 2 * sum),
                reinterpret_cast<ArrayReal<T>*>(tangent.data()), enzyme_const,
                binding.first.data());
}

template <MP2Kernel kernel, LapackScalar T>
void MP2VjpInto(
    const MP2KernelInputs<kernel, T>& inputs, std::span<const T> seed,
    const std::array<std::span<T>, kMP2KernelInputs<kernel>>& adjoints,
    std::span<T> workspace) {
  const auto binding = PrepareMP2Derivative<kernel, T>(inputs);
  const auto [sum, maximum] = MP2DerivativePacking<kernel, T>(inputs);
  const auto required = MP2VjpPackedElements(sum, binding.second, maximum);
  ArrayRequire(seed.size() == binding.second, ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= required, ArrayErrorCode::kWorkspace);
  std::array<std::span<const T>, kMP2KernelInputs<kernel> + 1> reads;
  std::array<std::span<T>, kMP2KernelInputs<kernel> + 1> writes;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    ArrayRequire(adjoints[i].size() == inputs[i].Storage().size(),
                 ArrayErrorCode::kShape);
    reads[i] = inputs[i].Storage();
    writes[i] = adjoints[i];
  }
  reads.back() = seed;
  writes.back() = workspace;
  CheckDerivativeBuffers<T>(reads, writes);
  CheckMP2DerivativeMetadata<kernel, T>(inputs, writes,
                                        std::as_bytes(std::span(&adjoints, 1)));
  if (!binding.second) {
    return;
  }
  std::array<const ArrayReal<T>*, kMP2KernelInputs<kernel>> values{};
  std::array<ArrayReal<T>*, kMP2KernelInputs<kernel>> shadows{};
  std::fill_n(workspace.data() + sum, sum, T{});
  std::size_t offset = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto primal = workspace.subspan(offset, inputs[i].Size());
    PackRangeInto(inputs[i], 0, primal);
    values[i] = reinterpret_cast<const ArrayReal<T>*>(primal.data());
    shadows[i] =
        reinterpret_cast<ArrayReal<T>*>(workspace.data() + sum + offset);
    offset += inputs[i].Size();
  }
  auto seed_copy = workspace.subspan(2 * sum + binding.second, binding.second);
  std::copy(seed.begin(), seed.end(), seed_copy.begin());
  EnzymeReverse(reinterpret_cast<void*>(MP2FiniteKernel<kernel, T>), enzyme_dup,
                values.data(), shadows.data(), enzyme_dup,
                reinterpret_cast<ArrayReal<T>*>(workspace.data() + 2 * sum),
                reinterpret_cast<ArrayReal<T>*>(seed_copy.data()), enzyme_const,
                binding.first.data());
  offset = 0;
  const auto scratch =
      workspace.subspan(2 * (sum + binding.second), 2 * maximum);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    PackRangeVjpInto<T>(
        inputs[i], 0,
        std::span<const T>(workspace).subspan(sum + offset, inputs[i].Size()),
        adjoints[i], scratch);
    offset += inputs[i].Size();
  }
}

#define AUTOQC_INSTANTIATE_MP_SERIES_AD(N, T)                                 \
  template void MPSeriesJvpInto<N, T>(std::span<const T>, std::span<const T>, \
                                      std::span<T>, std::span<T>);            \
  template void MPSeriesVjpInto<N, T>(std::span<const T>, std::span<const T>, \
                                      std::span<T>, std::span<T>);            \
  template void MPSeriesVjpJvpInto<N, T>(                                     \
      std::span<const T>, std::span<const T>, std::span<const T>,             \
      std::span<const T>, std::span<T>, std::span<T>, std::span<T>);
#define AUTOQC_INSTANTIATE_MP_SERIES_PAIR(N) \
  AUTOQC_INSTANTIATE_MP_SERIES_AD(N, double) \
  AUTOQC_INSTANTIATE_MP_SERIES_AD(N, std::complex<double>)
AUTOQC_INSTANTIATE_MP_SERIES_PAIR(2)
AUTOQC_INSTANTIATE_MP_SERIES_PAIR(3)
AUTOQC_INSTANTIATE_MP_SERIES_PAIR(4)
AUTOQC_INSTANTIATE_MP_SERIES_PAIR(5)
AUTOQC_INSTANTIATE_MP_SERIES_PAIR(6)
#undef AUTOQC_INSTANTIATE_MP_SERIES_PAIR
#undef AUTOQC_INSTANTIATE_MP_SERIES_AD

#define AUTOQC_INSTANTIATE_MP2_AD(K, T)                                      \
  template std::size_t MP2JvpWorkspaceElements<MP2Kernel::K, T>(             \
      const MP2KernelInputs<MP2Kernel::K, T>&);                              \
  template std::size_t MP2VjpWorkspaceElements<MP2Kernel::K, T>(             \
      const MP2KernelInputs<MP2Kernel::K, T>&);                              \
  template void MP2JvpInto<MP2Kernel::K, T>(                                 \
      const MP2KernelInputs<MP2Kernel::K, T>&,                               \
      const std::array<std::span<const T>, kMP2KernelInputs<MP2Kernel::K>>&, \
      std::span<T>, std::span<T>);                                           \
  template void MP2VjpInto<MP2Kernel::K, T>(                                 \
      const MP2KernelInputs<MP2Kernel::K, T>&, std::span<const T>,           \
      const std::array<std::span<T>, kMP2KernelInputs<MP2Kernel::K>>&,       \
      std::span<T>)
#define AUTOQC_INSTANTIATE_MP2_PAIR(K, SYMBOL) \
  AUTOQC_INSTANTIATE_MP2_AD(K, double);        \
  AUTOQC_INSTANTIATE_MP2_AD(K, std::complex<double>);
AUTOQC_MP2_PROFILES(AUTOQC_INSTANTIATE_MP2_PAIR)
#undef AUTOQC_MP2_PROFILES
#undef AUTOQC_INSTANTIATE_MP2_PAIR
#undef AUTOQC_INSTANTIATE_MP2_AD
#endif
}  // namespace autoqc
#endif
#endif  // AUTOQC_MP_RESPONSE_HPP
