#ifndef AUTOQC_UTILS_AUTODIFF_HPP
#define AUTOQC_UTILS_AUTODIFF_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"

namespace autoqc {

template <class T>
concept DerivativeScalar =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, std::complex<float>> ||
    std::is_same_v<T, std::complex<double>>;

template <DerivativeScalar T>
constexpr std::size_t AffineJvpWorkspaceElements(std::size_t count) {
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <DerivativeScalar T>
constexpr std::size_t AffineVjpWorkspaceElements(std::size_t count) {
  const auto elements = ArrayMultiply(count, 2);
  (void)ArrayMultiply(elements, sizeof(T));
  return elements;
}

// Derivatives of alpha * (conjugate_x ? conj(x) : x) + beta * y.
// x, y, alpha and beta are active; the size and conjugation flag are constant.
// The differentiation domain is finite inputs with finite intermediates.
// All spans have the same element count except workspace and scale_adjoint.
// Writable spans must be mutually disjoint and disjoint from all inputs.
// JVP overwrites tangent; VJP adds to x/y/scale adjoints and preserves seed.
// Complex VJP uses Re(sum(conj(adjoint) * tangent)), not a holomorphic
// derivative. Workspace is caller-owned, overwritten, and reusable after the
// call returns. No tape survives the call; VJP recomputes the primal.
// Valid calls do not allocate upstream; failures follow the ArrayError
// contract. Link autoqc::autodiff; ordinary callers do not load the Enzyme
// compiler plugin.
template <DerivativeScalar T>
void AffineJvpInto(std::span<const T> x, std::span<const T> dx,
                   std::span<const T> y, std::span<const T> dy,
                   std::array<T, 2> scale, std::array<T, 2> dscale,
                   std::span<T> tangent, std::span<T> workspace,
                   bool conjugate_x = false);

template <DerivativeScalar T>
void AffineVjpInto(std::span<const T> x, std::span<const T> y,
                   std::array<T, 2> scale, std::span<const T> seed,
                   std::span<T> x_adjoint, std::span<T> y_adjoint,
                   std::span<T, 2> scale_adjoint, std::span<T> workspace,
                   bool conjugate_x = false);

}  // namespace autoqc

#if defined(AUTOQC_AUTODIFF_COMPILE)

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

extern int enzyme_const, enzyme_dup;
extern "C" void EnzymeForward(void*, ...) asm("__enzyme_fwddiff");
extern "C" void EnzymeReverse(void*, ...) asm("__enzyme_autodiff");

namespace autoqc {

template <class T, bool conjugated>
[[gnu::noinline]] static void AffineKernel(const T* __restrict x,
                                           const T* __restrict y,
                                           const T* __restrict scale,
                                           T* __restrict output,
                                           std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if constexpr (std::is_arithmetic_v<T>) {
      output[i] = scale[0] * x[i] + scale[1] * y[i];
    } else {
      // Standard complex array access avoids Enzyme's Debug constructor caches.
      using Real = typename T::value_type;
      const auto* a = reinterpret_cast<const Real*>(scale);
      const auto* u = reinterpret_cast<const Real*>(x);
      const auto* v = reinterpret_cast<const Real*>(y);
      auto* result = reinterpret_cast<Real*>(output);
      const Real imaginary = conjugated ? -u[2 * i + 1] : u[2 * i + 1];
      result[2 * i] = (a[0] * u[2 * i] - a[1] * imaginary) +
                      (a[2] * v[2 * i] - a[3] * v[2 * i + 1]);
      result[2 * i + 1] = (a[0] * imaginary + a[1] * u[2 * i]) +
                          (a[2] * v[2 * i + 1] + a[3] * v[2 * i]);
    }
  }
}

template <class T, std::size_t reads, std::size_t writes>
static void CheckAffineBuffers(
    const std::array<std::span<const T>, reads>& inputs,
    const std::array<std::span<T>, writes>& outputs) {
  for (std::size_t i = 0; i < writes; ++i) {
    const auto bytes = ArrayMultiply(outputs[i].size(), sizeof(T));
    for (const auto input : inputs) {
      ArrayRequire(!ArrayRangesOverlap(outputs[i].data(), bytes, input.data(),
                                       ArrayMultiply(input.size(), sizeof(T))),
                   ArrayErrorCode::kAliasing);
    }
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(
          !ArrayRangesOverlap(outputs[i].data(), bytes, outputs[j].data(),
                              ArrayMultiply(outputs[j].size(), sizeof(T))),
          ArrayErrorCode::kAliasing);
    }
  }
}

template <class T, bool conjugated>
static void AffineForward(std::span<const T> x, std::span<const T> dx,
                          std::span<const T> y, std::span<const T> dy,
                          std::array<T, 2> scale, std::array<T, 2> dscale,
                          std::span<T> tangent, std::span<T> workspace) {
  EnzymeForward(reinterpret_cast<void*>(AffineKernel<T, conjugated>),
                enzyme_dup, x.data(), dx.data(), enzyme_dup, y.data(),
                dy.data(), enzyme_dup, scale.data(), dscale.data(), enzyme_dup,
                workspace.data(), tangent.data(), enzyme_const, x.size());
}

template <class T, bool conjugated>
static void AffineReverse(std::span<const T> x, std::span<const T> y,
                          std::array<T, 2> scale, std::span<T> x_adjoint,
                          std::span<T> y_adjoint, std::span<T, 2> scale_adjoint,
                          std::span<T> workspace) {
  EnzymeReverse(reinterpret_cast<void*>(AffineKernel<T, conjugated>),
                enzyme_dup, x.data(), x_adjoint.data(), enzyme_dup, y.data(),
                y_adjoint.data(), enzyme_dup, scale.data(),
                scale_adjoint.data(), enzyme_dup, workspace.data(),
                workspace.data() + x.size(), enzyme_const, x.size());
}

template <DerivativeScalar T>
void AffineJvpInto(std::span<const T> x, std::span<const T> dx,
                   std::span<const T> y, std::span<const T> dy,
                   std::array<T, 2> scale, std::array<T, 2> dscale,
                   std::span<T> tangent, std::span<T> workspace,
                   bool conjugate_x) {
  const auto count = x.size();
  ArrayRequire(dx.size() == count && y.size() == count && dy.size() == count &&
               tangent.size() == count);
  ArrayRequire(workspace.size() >= AffineJvpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckAffineBuffers<T>(std::array{x, dx, y, dy},
                        std::array{tangent, workspace});
  if (count == 0) {
    return;
  }
  if (conjugate_x) {
    AffineForward<T, true>(x, dx, y, dy, scale, dscale, tangent, workspace);
  } else {
    AffineForward<T, false>(x, dx, y, dy, scale, dscale, tangent, workspace);
  }
}

template <DerivativeScalar T>
void AffineVjpInto(std::span<const T> x, std::span<const T> y,
                   std::array<T, 2> scale, std::span<const T> seed,
                   std::span<T> x_adjoint, std::span<T> y_adjoint,
                   std::span<T, 2> scale_adjoint, std::span<T> workspace,
                   bool conjugate_x) {
  const auto count = x.size();
  ArrayRequire(y.size() == count && seed.size() == count &&
               x_adjoint.size() == count && y_adjoint.size() == count);
  ArrayRequire(workspace.size() >= AffineVjpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckAffineBuffers<T>(
      std::array{x, y, seed},
      std::array{x_adjoint, y_adjoint, std::span<T>(scale_adjoint), workspace});
  if (count == 0) {
    return;
  }
  std::copy(seed.begin(), seed.end(), workspace.begin() + count);
  if (conjugate_x) {
    AffineReverse<T, true>(x, y, scale, x_adjoint, y_adjoint, scale_adjoint,
                           workspace);
  } else {
    AffineReverse<T, false>(x, y, scale, x_adjoint, y_adjoint, scale_adjoint,
                            workspace);
  }
}

#define AUTOQC_INSTANTIATE_AFFINE(T)                                          \
  template void AffineJvpInto<T>(std::span<const T>, std::span<const T>,      \
                                 std::span<const T>, std::span<const T>,      \
                                 std::array<T, 2>, std::array<T, 2>,          \
                                 std::span<T>, std::span<T>, bool);           \
  template void AffineVjpInto<T>(std::span<const T>, std::span<const T>,      \
                                 std::array<T, 2>, std::span<const T>,        \
                                 std::span<T>, std::span<T>, std::span<T, 2>, \
                                 std::span<T>, bool)
AUTOQC_INSTANTIATE_AFFINE(float);
AUTOQC_INSTANTIATE_AFFINE(double);
AUTOQC_INSTANTIATE_AFFINE(std::complex<float>);
AUTOQC_INSTANTIATE_AFFINE(std::complex<double>);
#undef AUTOQC_INSTANTIATE_AFFINE

}  // namespace autoqc

#endif

#endif  // AUTOQC_UTILS_AUTODIFF_HPP
