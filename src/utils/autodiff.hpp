#ifndef AUTOQC_UTILS_AUTODIFF_HPP
#define AUTOQC_UTILS_AUTODIFF_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"

namespace autoqc {

template <class T, std::size_t reads, std::size_t writes>
static void CheckDerivativeBuffers(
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

template <class T, std::size_t rank>
class NDArray;

template <class T, std::size_t n_inputs, std::size_t axes>
struct EinsumDerivative;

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

// NN, contiguous row-major C=alpha*A*B+beta*C_old, constant alpha/beta.
// dimensions={M,N,K}; all values/intermediates lie in the finite AD domain.
// Read-only spans may overlap; every writable span must be disjoint from all
// inputs and other outputs. JVP overwrites, VJP adds and preserves seed.
// The caller's existing GEMM backend and thread scope are retained; the
// function pointer selects a backend, never changes the mathematical activity
// of data.
template <DerivativeScalar T>
using DerivativeGemm = decltype(&BlasGemm<T>);

// Private bridge from the checked, owned Wick arithmetic to the same
// registered Enzyme product rule. All other callers keep the checked API.
template <DerivativeScalar T>
class FrozenMatmulVjp {
  template <class U, std::size_t n_inputs, std::size_t axes>
  friend struct EinsumDerivative;

  static void ProductInto(NDArray<const T, 2> a, NDArray<const T, 2> b,
                          std::array<bool, 2> active, std::span<const T> seed,
                          std::span<T> a_adjoint, std::span<T> b_adjoint,
                          std::span<T> workspace, DerivativeGemm<T> gemm);
};

template <DerivativeScalar T, bool active_scalars = false>
constexpr std::size_t GemmJvpWorkspaceElements(
    std::array<std::size_t, 3> dimensions) {
  for (auto dimension : dimensions) {
    ArrayRequire(dimension <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
  }
  const auto [m, n, k] = dimensions;
  (void)ArrayMultiply(ArrayMultiply(m, k), sizeof(T));
  (void)ArrayMultiply(ArrayMultiply(k, n), sizeof(T));
  const auto count = ArrayMultiply(ArrayMultiply(m, n), active_scalars ? 3 : 1);
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <DerivativeScalar T, bool active_scalars = false>
constexpr std::size_t GemmVjpWorkspaceElements(
    std::array<std::size_t, 3> dimensions) {
  const auto count = ArrayMultiply(active_scalars ? 4 : 2,
                                   GemmJvpWorkspaceElements<T>(dimensions));
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}

template <DerivativeScalar T>
void GemmJvpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> da, std::span<const T> b,
                 std::span<const T> db, std::span<const T> c_old,
                 std::span<const T> dc_old, std::span<T> tangent,
                 std::span<T> workspace, T alpha = T{1}, T beta = T{},
                 DerivativeGemm<T> gemm = &BlasGemm<T>);

template <DerivativeScalar T>
void GemmVjpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> b, std::span<const T> c_old,
                 std::span<const T> seed, std::span<T> a_adjoint,
                 std::span<T> b_adjoint, std::span<T> c_adjoint,
                 std::span<T> workspace, T alpha = T{1}, T beta = T{},
                 DerivativeGemm<T> gemm = &BlasGemm<T>);

// Active alpha/beta overloads: scale={alpha,beta}; JVP also receives dscale,
// VJP adds to both scale adjoints. Query workspace with active_scalars=true.
template <DerivativeScalar T>
void GemmJvpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> da, std::span<const T> b,
                 std::span<const T> db, std::span<const T> c_old,
                 std::span<const T> dc_old, std::array<T, 2> scale,
                 std::array<T, 2> dscale, std::span<T> tangent,
                 std::span<T> workspace, DerivativeGemm<T> gemm = &BlasGemm<T>);

template <DerivativeScalar T>
void GemmVjpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> b, std::span<const T> c_old,
                 std::array<T, 2> scale, std::span<const T> seed,
                 std::span<T> a_adjoint, std::span<T> b_adjoint,
                 std::span<T> c_adjoint, std::span<T, 2> scale_adjoint,
                 std::span<T> workspace, DerivativeGemm<T> gemm = &BlasGemm<T>);

// Affine NDArray transfers. Include utils/ndarray.hpp at the call site.
// Cotangents address the full underlying Storage(), including Origin/strides.
// Pack supports overlapping reads and sums their multiplicities serially.
// Unpack is a functional partial overwrite of the old full storage; its layout
// must be unconjugated and nonoverlapping. All writable buffers are disjoint.
template <DerivativeScalar T>
constexpr std::size_t RangeJvpWorkspaceElements(std::size_t output_elements) {
  return AffineJvpWorkspaceElements<T>(output_elements);
}
template <DerivativeScalar T>
constexpr std::size_t RangeVjpWorkspaceElements(std::size_t output_elements) {
  return AffineVjpWorkspaceElements<T>(output_elements);
}

template <DerivativeScalar T>
void PackRangeJvpInto(NDArray<const T, std::dynamic_extent> source,
                      std::span<const T> storage_direction, std::size_t first,
                      std::span<T> tangent, std::span<T> workspace);
template <DerivativeScalar T>
void PackRangeVjpInto(NDArray<const T, std::dynamic_extent> source,
                      std::size_t first, std::span<const T> seed,
                      std::span<T> storage_adjoint, std::span<T> workspace);
template <DerivativeScalar T>
void UnpackRangeJvpInto(
    NDArray<const T, std::dynamic_extent> old_storage_layout, std::size_t first,
    std::span<const T> packed, std::span<const T> packed_direction,
    std::span<const T> old_storage_direction, std::span<T> storage_tangent,
    std::span<T> workspace);
template <DerivativeScalar T>
void UnpackRangeVjpInto(
    NDArray<const T, std::dynamic_extent> old_storage_layout, std::size_t first,
    std::span<const T> packed, std::span<const T> storage_seed,
    std::span<T> packed_adjoint, std::span<T> old_storage_adjoint,
    std::span<T> workspace);

// Rank-two affine views, constant alpha/beta, dense row-major logical output.
// Directions/adjoints cover each full input Storage(); VJP adds through the
// affine map, including conjugation and repeated reads. Queries include all
// primal/seed/packing/merge slots; each concurrent call owns separate scratch.
template <DerivativeScalar T>
std::size_t MatmulJvpWorkspaceElements(
    NDArray<const T, std::dynamic_extent> a,
    NDArray<const T, std::dynamic_extent> b,
    NDArray<const T, std::dynamic_extent> c_old);
template <DerivativeScalar T>
std::size_t MatmulVjpWorkspaceElements(
    NDArray<const T, std::dynamic_extent> a,
    NDArray<const T, std::dynamic_extent> b,
    NDArray<const T, std::dynamic_extent> c_old);
template <DerivativeScalar T>
void MatmulJvpInto(NDArray<const T, std::dynamic_extent> a,
                   std::span<const T> da,
                   NDArray<const T, std::dynamic_extent> b,
                   std::span<const T> db,
                   NDArray<const T, std::dynamic_extent> c_old,
                   std::span<const T> dc_old, std::span<T> tangent,
                   std::span<T> workspace, T alpha = T{1}, T beta = T{},
                   DerivativeGemm<T> gemm = &BlasGemm<T>);
template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T, std::dynamic_extent> a,
                   NDArray<const T, std::dynamic_extent> b,
                   NDArray<const T, std::dynamic_extent> c_old,
                   std::span<const T> seed, std::span<T> a_adjoint,
                   std::span<T> b_adjoint, std::span<T> c_adjoint,
                   std::span<T> workspace, T alpha = T{1}, T beta = T{},
                   DerivativeGemm<T> gemm = &BlasGemm<T>);

// Constant input activity; every adjoint retains its full checked extent.
// Inactive adjoints are unchanged. The ordinary workspace query still applies.
template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T, std::dynamic_extent> a,
                   NDArray<const T, std::dynamic_extent> b,
                   NDArray<const T, std::dynamic_extent> c_old,
                   std::array<bool, 3> active, std::span<const T> seed,
                   std::span<T> a_adjoint, std::span<T> b_adjoint,
                   std::span<T> c_adjoint, std::span<T> workspace,
                   T alpha = T{1}, T beta = T{},
                   DerivativeGemm<T> gemm = &BlasGemm<T>);

// Explicit boolean queries preserve the original constant-scale query ABI.
// active_scalars=true selects the same-name scale/dscale overloads below.
template <DerivativeScalar T, bool active_scalars>
std::size_t MatmulJvpWorkspaceElements(
    NDArray<const T, std::dynamic_extent> a,
    NDArray<const T, std::dynamic_extent> b,
    NDArray<const T, std::dynamic_extent> c_old);
template <DerivativeScalar T, bool active_scalars>
std::size_t MatmulVjpWorkspaceElements(
    NDArray<const T, std::dynamic_extent> a,
    NDArray<const T, std::dynamic_extent> b,
    NDArray<const T, std::dynamic_extent> c_old);
template <DerivativeScalar T>
void MatmulJvpInto(
    NDArray<const T, std::dynamic_extent> a, std::span<const T> da,
    NDArray<const T, std::dynamic_extent> b, std::span<const T> db,
    NDArray<const T, std::dynamic_extent> c_old, std::span<const T> dc_old,
    std::array<T, 2> scale, std::array<T, 2> dscale, std::span<T> tangent,
    std::span<T> workspace, DerivativeGemm<T> gemm = &BlasGemm<T>);
template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T, std::dynamic_extent> a,
                   NDArray<const T, std::dynamic_extent> b,
                   NDArray<const T, std::dynamic_extent> c_old,
                   std::array<T, 2> scale, std::span<const T> seed,
                   std::span<T> a_adjoint, std::span<T> b_adjoint,
                   std::span<T> c_adjoint, std::span<T, 2> scale_adjoint,
                   std::span<T> workspace,
                   DerivativeGemm<T> gemm = &BlasGemm<T>);

}  // namespace autoqc

#if defined(AUTOQC_ENZYME_COMPILE)
extern int enzyme_const, enzyme_dup;
extern "C" void EnzymeForward(void*, ...) asm("__enzyme_fwddiff");
extern "C" void EnzymeReverse(void*, ...) asm("__enzyme_autodiff");
#endif

#if defined(AUTOQC_AUTODIFF_COMPILE)

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "utils/ndarray.hpp"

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
  CheckDerivativeBuffers<T>(std::array{x, dx, y, dy},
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
  CheckDerivativeBuffers<T>(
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

template <class T>
static void GemmDerivativeAxpy(T factor, const T* input, T* output,
                               std::size_t count) {
  if constexpr (std::is_arithmetic_v<T>) {
    for (std::size_t p = 0; p < count; ++p) {
      output[p] += factor * input[p];
    }
  } else {
    using Real = typename T::value_type;
    const auto* x = reinterpret_cast<const Real*>(input);
    auto* y = reinterpret_cast<Real*>(output);
    const Real ar = factor.real(), ai = factor.imag();
    for (std::size_t p = 0; p < count; ++p) {
      y[2 * p] += ar * x[2 * p] - ai * x[2 * p + 1];
      y[2 * p + 1] += ar * x[2 * p + 1] + ai * x[2 * p];
    }
  }
}

// One duplicated boundary object avoids Enzyme's custom-augment constant-arg
// adaptation. Only a/b/c/output have shadows; shape/scales/backend are fixed.
template <class T>
struct GemmDerivativeCall {
  using Value = std::remove_const_t<T>;
  T* a;
  T* b;
  T* c;
  Value* output;
  std::array<std::size_t, 3> shape;
  std::array<Value, 2> scale;
  DerivativeGemm<Value> gemm;
};

template <class T>
[[gnu::noinline]] static void GemmDerivativePrimal(
    const GemmDerivativeCall<const T>* call) {
  const auto [m, n, k] = call->shape;
  ArrayRequire(
      call->gemm(BlasOperation::kNone, BlasOperation::kNone, m, n, k,
                 call->scale[0], call->a, k, call->b, n, T{}, call->output, n),
      ArrayErrorCode::kBackend);
  if (call->scale[1] != T{}) {
    GemmDerivativeAxpy(call->scale[1], call->c, call->output, m * n);
  }
}

template <class T>
static void GemmDerivativeForward(const GemmDerivativeCall<const T>* call,
                                  const GemmDerivativeCall<const T>* shadow) {
  const auto [m, n, k] = call->shape;
  GemmDerivativePrimal(call);
  ArrayRequire(call->gemm(BlasOperation::kNone, BlasOperation::kNone, m, n, k,
                          call->scale[0], shadow->a, k, call->b, n, T{},
                          shadow->output, n),
               ArrayErrorCode::kBackend);
  ArrayRequire(call->gemm(BlasOperation::kNone, BlasOperation::kNone, m, n, k,
                          call->scale[0], call->a, k, shadow->b, n, T{1},
                          shadow->output, n),
               ArrayErrorCode::kBackend);
  if (call->scale[1] != T{}) {
    GemmDerivativeAxpy(call->scale[1], shadow->c, shadow->output, m * n);
  }
}

template <class T>
static void* GemmDerivativeAugment(const GemmDerivativeCall<const T>* call,
                                   const GemmDerivativeCall<T>*) {
  GemmDerivativePrimal(call);
  return nullptr;  // Read-only operands survive until reverse; no tape needed.
}

template <class T>
static void GemmDerivativeReverse(const GemmDerivativeCall<const T>* call,
                                  const GemmDerivativeCall<T>* shadow, void*) {
  const auto [m, n, k] = call->shape;
  const auto conjugate = [](T value) -> T {
    if constexpr (std::is_arithmetic_v<T>) {
      return value;
    } else {
      return std::conj(value);
    }
  };
  if (call->scale[0] != T{} && k != 0) {
    ArrayRequire(call->gemm(BlasOperation::kNone, BlasOperation::kAdjoint, m, k,
                            n, conjugate(call->scale[0]), shadow->output, n,
                            call->b, n, T{1}, shadow->a, k),
                 ArrayErrorCode::kBackend);
    ArrayRequire(call->gemm(BlasOperation::kAdjoint, BlasOperation::kNone, k, n,
                            m, conjugate(call->scale[0]), call->a, k,
                            shadow->output, n, T{1}, shadow->b, n),
                 ArrayErrorCode::kBackend);
  }
  if (call->scale[1] != T{}) {
    GemmDerivativeAxpy(conjugate(call->scale[1]), shadow->output, shadow->c,
                       m * n);
  }
  // Consume only the private copy of the output seed.
  std::fill_n(shadow->output, m * n, T{});
}

// Required Enzyme registration symbols exist only in this isolated compiler TU.
// See the installed Enzyme custom-rule ABI; no upstream numerical code copied.
template <class T>
[[gnu::used]] static void* __enzyme_register_derivative_gemm[] = {
    reinterpret_cast<void*>(GemmDerivativePrimal<T>),
    reinterpret_cast<void*>(GemmDerivativeForward<T>)};
template <class T>
[[gnu::used]] static void* __enzyme_register_gradient_gemm[] = {
    reinterpret_cast<void*>(GemmDerivativePrimal<T>),
    reinterpret_cast<void*>(GemmDerivativeAugment<T>),
    reinterpret_cast<void*>(GemmDerivativeReverse<T>)};

template <class T>
[[gnu::noinline]] static void GemmDerivativeEntry(
    const GemmDerivativeCall<const T>* call) {
  (void)__enzyme_register_derivative_gemm<T>;
  (void)__enzyme_register_gradient_gemm<T>;
  GemmDerivativePrimal(call);
}

template <class T>
static void CheckDerivativeGemmShape(std::array<std::size_t, 3> dimensions,
                                     std::span<const T> a, std::span<const T> b,
                                     std::span<const T> c,
                                     DerivativeGemm<T> gemm) {
  (void)GemmJvpWorkspaceElements<T>(dimensions);
  const auto [m, n, k] = dimensions;
  ArrayRequire(a.size() == ArrayMultiply(m, k) &&
                   b.size() == ArrayMultiply(k, n) &&
                   c.size() == ArrayMultiply(m, n),
               ArrayErrorCode::kShape);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
}

template <DerivativeScalar T>
void GemmJvpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> da, std::span<const T> b,
                 std::span<const T> db, std::span<const T> c_old,
                 std::span<const T> dc_old, std::span<T> tangent,
                 std::span<T> workspace, T alpha, T beta,
                 DerivativeGemm<T> gemm) {
  CheckDerivativeGemmShape(dimensions, a, b, c_old, gemm);
  ArrayRequire(da.size() == a.size() && db.size() == b.size() &&
                   dc_old.size() == c_old.size() &&
                   tangent.size() == c_old.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= GemmJvpWorkspaceElements<T>(dimensions),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{a, da, b, db, c_old, dc_old},
                            std::array{tangent, workspace});
  if (tangent.empty()) {
    return;
  }
  const GemmDerivativeCall<const T> call{
      a.data(),   b.data(),      c_old.data(), workspace.data(),
      dimensions, {alpha, beta}, gemm};
  const GemmDerivativeCall<const T> shadow{
      da.data(),  db.data(), dc_old.data(), tangent.data(),
      dimensions, {},        gemm};
  EnzymeForward(reinterpret_cast<void*>(GemmDerivativeEntry<T>), enzyme_dup,
                &call, &shadow);
}

template <DerivativeScalar T>
void GemmVjpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> b, std::span<const T> c_old,
                 std::span<const T> seed, std::span<T> a_adjoint,
                 std::span<T> b_adjoint, std::span<T> c_adjoint,
                 std::span<T> workspace, T alpha, T beta,
                 DerivativeGemm<T> gemm) {
  CheckDerivativeGemmShape(dimensions, a, b, c_old, gemm);
  ArrayRequire(a_adjoint.size() == a.size() && b_adjoint.size() == b.size() &&
                   c_adjoint.size() == c_old.size() &&
                   seed.size() == c_old.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= GemmVjpWorkspaceElements<T>(dimensions),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(
      std::array{a, b, c_old, seed},
      std::array{a_adjoint, b_adjoint, c_adjoint, workspace});
  if (seed.empty()) {
    return;
  }
  std::copy(seed.begin(), seed.end(), workspace.begin() + seed.size());
  const GemmDerivativeCall<const T> call{
      a.data(),   b.data(),      c_old.data(), workspace.data(),
      dimensions, {alpha, beta}, gemm};
  const GemmDerivativeCall<T> shadow{a_adjoint.data(),
                                     b_adjoint.data(),
                                     c_adjoint.data(),
                                     workspace.data() + seed.size(),
                                     dimensions,
                                     {},
                                     gemm};
  EnzymeReverse(reinterpret_cast<void*>(GemmDerivativeEntry<T>), enzyme_dup,
                &call, &shadow);
}

// Enzyme differentiates this composition, including both scalar coefficients.
// The product and its shadow are caller-owned active numerical workspace.
template <class T>
[[gnu::noinline]] static void ActiveGemmDerivativeKernel(
    const GemmDerivativeCall<const T>* call, const T* __restrict scale,
    T* __restrict output) {
  GemmDerivativeEntry(call);
  AffineKernel<T, false>(call->output, call->c, scale, output,
                         call->shape[0] * call->shape[1]);
}

template <DerivativeScalar T>
void GemmJvpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> da, std::span<const T> b,
                 std::span<const T> db, std::span<const T> c_old,
                 std::span<const T> dc_old, std::array<T, 2> scale,
                 std::array<T, 2> dscale, std::span<T> tangent,
                 std::span<T> workspace, DerivativeGemm<T> gemm) {
  CheckDerivativeGemmShape(dimensions, a, b, c_old, gemm);
  ArrayRequire(da.size() == a.size() && db.size() == b.size() &&
                   dc_old.size() == c_old.size() &&
                   tangent.size() == c_old.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      workspace.size() >= GemmJvpWorkspaceElements<T, true>(dimensions),
      ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{a, da, b, db, c_old, dc_old},
                            std::array{tangent, workspace});
  const auto count = c_old.size();
  if (!count) {
    return;
  }
  const GemmDerivativeCall<const T> call{
      a.data(),   b.data(),    c_old.data(), workspace.data(),
      dimensions, {T{1}, T{}}, gemm};
  const GemmDerivativeCall<const T> shadow{
      da.data(),  db.data(), dc_old.data(), workspace.data() + count,
      dimensions, {},        gemm};
  EnzymeForward(reinterpret_cast<void*>(ActiveGemmDerivativeKernel<T>),
                enzyme_dup, &call, &shadow, enzyme_dup, scale.data(),
                dscale.data(), enzyme_dup, workspace.data() + 2 * count,
                tangent.data());
}

template <DerivativeScalar T>
void GemmVjpInto(std::array<std::size_t, 3> dimensions, std::span<const T> a,
                 std::span<const T> b, std::span<const T> c_old,
                 std::array<T, 2> scale, std::span<const T> seed,
                 std::span<T> a_adjoint, std::span<T> b_adjoint,
                 std::span<T> c_adjoint, std::span<T, 2> scale_adjoint,
                 std::span<T> workspace, DerivativeGemm<T> gemm) {
  CheckDerivativeGemmShape(dimensions, a, b, c_old, gemm);
  ArrayRequire(a_adjoint.size() == a.size() && b_adjoint.size() == b.size() &&
                   c_adjoint.size() == c_old.size() &&
                   seed.size() == c_old.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      workspace.size() >= GemmVjpWorkspaceElements<T, true>(dimensions),
      ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{a, b, c_old, seed},
                            std::array{a_adjoint, b_adjoint, c_adjoint,
                                       std::span<T>(scale_adjoint), workspace});
  const auto count = c_old.size();
  if (!count) {
    return;
  }
  std::fill_n(workspace.data() + count, count, T{});
  std::copy(seed.begin(), seed.end(), workspace.begin() + 3 * count);
  const GemmDerivativeCall<const T> call{
      a.data(),   b.data(),    c_old.data(), workspace.data(),
      dimensions, {T{1}, T{}}, gemm};
  const GemmDerivativeCall<T> shadow{a_adjoint.data(),
                                     b_adjoint.data(),
                                     c_adjoint.data(),
                                     workspace.data() + count,
                                     dimensions,
                                     {},
                                     gemm};
  EnzymeReverse(reinterpret_cast<void*>(ActiveGemmDerivativeKernel<T>),
                enzyme_dup, &call, &shadow, enzyme_dup, scale.data(),
                scale_adjoint.data(), enzyme_dup, workspace.data() + 2 * count,
                workspace.data() + 3 * count);
}

template <class T>
struct RangeDerivativeCall {
  using Value = std::remove_const_t<T>;
  T* input;
  T* old_storage;
  Value* output;
  std::span<const std::size_t> shape;
  std::span<const std::ptrdiff_t> strides;
  std::size_t storage_size, origin, first, count;
  bool conjugated;
};

template <class T, bool unpack>
[[gnu::noinline]] static void RangeDerivativePrimal(
    const RangeDerivativeCall<const T>* call) {
  if constexpr (unpack) {
    std::copy_n(call->old_storage, call->storage_size, call->output);
    const NDArray<T> view(std::span(call->output, call->storage_size),
                          call->shape, call->strides, call->origin);
    UnpackRangeInto(std::span(call->input, call->count), call->first, view);
  } else {
    const NDArray<const T> view(std::span(call->input, call->storage_size),
                                call->shape, call->strides, call->origin,
                                call->conjugated);
    PackRangeInto(view, call->first, std::span(call->output, call->count));
  }
}

template <class T, bool unpack>
static void RangeDerivativeForward(const RangeDerivativeCall<const T>* call,
                                   const RangeDerivativeCall<const T>* shadow) {
  RangeDerivativePrimal<T, unpack>(call);
  const RangeDerivativeCall<const T> direction{
      shadow->input, shadow->old_storage, shadow->output, call->shape,
      call->strides, call->storage_size,  call->origin,   call->first,
      call->count,   call->conjugated};
  RangeDerivativePrimal<T, unpack>(&direction);
}

template <class T, bool unpack>
static void* RangeDerivativeAugment(const RangeDerivativeCall<const T>* call,
                                    const RangeDerivativeCall<T>*) {
  RangeDerivativePrimal<T, unpack>(call);
  return nullptr;
}

template <class T, bool unpack>
static void RangeDerivativeReverse(const RangeDerivativeCall<const T>* call,
                                   const RangeDerivativeCall<T>* shadow,
                                   void*) {
  const NDArray<const T> view(
      std::span(unpack ? call->old_storage : call->input, call->storage_size),
      call->shape, call->strides, call->origin, call->conjugated);
  // Repeated affine addresses are deliberately accumulated by this one owner.
  for (std::size_t p = 0; p < call->count; ++p) {
    const auto offset = ArrayAdd(static_cast<std::ptrdiff_t>(call->origin),
                                 view.LinearOffset(call->first + p));
    const auto at = static_cast<std::size_t>(offset);
    if constexpr (unpack) {
      shadow->input[p] += shadow->output[at];
      shadow->output[at] = T{};
    } else {
      const auto seed = shadow->output[p];
      shadow->input[at] += call->conjugated ? ArrayConjugate(seed) : seed;
      shadow->output[p] = T{};
    }
  }
  if constexpr (unpack) {
    for (std::size_t p = 0; p < call->storage_size; ++p) {
      shadow->old_storage[p] += shadow->output[p];
      shadow->output[p] = T{};
    }
  }
}

template <class T, bool unpack>
[[gnu::used]] static void* __enzyme_register_derivative_range[] = {
    reinterpret_cast<void*>(RangeDerivativePrimal<T, unpack>),
    reinterpret_cast<void*>(RangeDerivativeForward<T, unpack>)};
template <class T, bool unpack>
[[gnu::used]] static void* __enzyme_register_gradient_range[] = {
    reinterpret_cast<void*>(RangeDerivativePrimal<T, unpack>),
    reinterpret_cast<void*>(RangeDerivativeAugment<T, unpack>),
    reinterpret_cast<void*>(RangeDerivativeReverse<T, unpack>)};

template <class T, bool unpack>
[[gnu::noinline]] static void RangeDerivativeEntry(
    const RangeDerivativeCall<const T>* call) {
  (void)__enzyme_register_derivative_range<T, unpack>;
  (void)__enzyme_register_gradient_range<T, unpack>;
  RangeDerivativePrimal<T, unpack>(call);
}

template <class T, std::size_t outputs>
static NDArray<const T> CheckDerivativeRange(
    NDArray<const T> source, std::size_t first, std::size_t count, bool unpack,
    const std::array<std::span<T>, outputs>& writes) {
  // Revalidate borrowed metadata before constructing any writable descriptor.
  const NDArray<const T> view(source.Storage(), source.shape(),
                              source.strides(), source.Origin(),
                              source.IsConjugated());
  ArrayRequire(view.Size() == source.Size(), ArrayErrorCode::kLayout);
  ArrayRequire(first <= view.Size() && count <= view.Size() - first,
               ArrayErrorCode::kBounds);
  if (unpack) {
    ArrayRequire(!view.IsConjugated() && view.IsNonOverlapping(),
                 ArrayErrorCode::kLayout);
  }
  for (const auto out : writes) {
    ArrayRequire(
        !ArrayRangesOverlap(out.data(), out.size_bytes(), view.shape().data(),
                            view.shape().size_bytes()) &&
            !ArrayRangesOverlap(out.data(), out.size_bytes(),
                                view.strides().data(),
                                view.strides().size_bytes()),
        ArrayErrorCode::kAliasing);
  }
  return view;
}

template <class T>
static RangeDerivativeCall<const T> MakeRangeDerivativeCall(
    NDArray<const T> view, std::size_t first, std::size_t count, const T* input,
    const T* old_storage, T* output) {
  return {input,          old_storage,           output,        view.shape(),
          view.strides(), view.Storage().size(), view.Origin(), first,
          count,          view.IsConjugated()};
}

template <DerivativeScalar T>
void PackRangeJvpInto(NDArray<const T> source,
                      std::span<const T> storage_direction, std::size_t first,
                      std::span<T> tangent, std::span<T> workspace) {
  const auto count = tangent.size();
  const auto view = CheckDerivativeRange(source, first, count, false,
                                         std::array{tangent, workspace});
  ArrayRequire(storage_direction.size() == view.Storage().size(),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= RangeJvpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{view.Storage(), storage_direction},
                            std::array{tangent, workspace});
  if (!count) {
    return;
  }
  const auto call = MakeRangeDerivativeCall<T>(
      view, first, count, view.Storage().data(), nullptr, workspace.data());
  const auto shadow = MakeRangeDerivativeCall<T>(
      view, first, count, storage_direction.data(), nullptr, tangent.data());
  EnzymeForward(reinterpret_cast<void*>(RangeDerivativeEntry<T, false>),
                enzyme_dup, &call, &shadow);
}

template <DerivativeScalar T>
void PackRangeVjpInto(NDArray<const T> source, std::size_t first,
                      std::span<const T> seed, std::span<T> storage_adjoint,
                      std::span<T> workspace) {
  const auto count = seed.size();
  const auto view = CheckDerivativeRange(
      source, first, count, false, std::array{storage_adjoint, workspace});
  ArrayRequire(storage_adjoint.size() == view.Storage().size(),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= RangeVjpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{view.Storage(), seed},
                            std::array{storage_adjoint, workspace});
  if (!count) {
    return;
  }
  std::copy(seed.begin(), seed.end(), workspace.begin() + count);
  const auto call = MakeRangeDerivativeCall<T>(
      view, first, count, view.Storage().data(), nullptr, workspace.data());
  const RangeDerivativeCall<T> shadow{
      storage_adjoint.data(), nullptr,        workspace.data() + count,
      view.shape(),           view.strides(), view.Storage().size(),
      view.Origin(),          first,          count,
      view.IsConjugated()};
  EnzymeReverse(reinterpret_cast<void*>(RangeDerivativeEntry<T, false>),
                enzyme_dup, &call, &shadow);
}

template <DerivativeScalar T>
void UnpackRangeJvpInto(NDArray<const T> old_storage_layout, std::size_t first,
                        std::span<const T> packed,
                        std::span<const T> packed_direction,
                        std::span<const T> old_storage_direction,
                        std::span<T> storage_tangent, std::span<T> workspace) {
  const auto view =
      CheckDerivativeRange(old_storage_layout, first, packed.size(), true,
                           std::array{storage_tangent, workspace});
  const auto count = view.Storage().size();
  ArrayRequire(packed_direction.size() == packed.size() &&
                   old_storage_direction.size() == count &&
                   storage_tangent.size() == count,
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= RangeJvpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(std::array{view.Storage(), packed, packed_direction,
                                       old_storage_direction},
                            std::array{storage_tangent, workspace});
  if (!count) {
    return;
  }
  const auto call =
      MakeRangeDerivativeCall<T>(view, first, packed.size(), packed.data(),
                                 view.Storage().data(), workspace.data());
  const auto shadow = MakeRangeDerivativeCall<T>(
      view, first, packed.size(), packed_direction.data(),
      old_storage_direction.data(), storage_tangent.data());
  EnzymeForward(reinterpret_cast<void*>(RangeDerivativeEntry<T, true>),
                enzyme_dup, &call, &shadow);
}

template <DerivativeScalar T>
void UnpackRangeVjpInto(NDArray<const T> old_storage_layout, std::size_t first,
                        std::span<const T> packed,
                        std::span<const T> storage_seed,
                        std::span<T> packed_adjoint,
                        std::span<T> old_storage_adjoint,
                        std::span<T> workspace) {
  const auto view = CheckDerivativeRange(
      old_storage_layout, first, packed.size(), true,
      std::array{packed_adjoint, old_storage_adjoint, workspace});
  const auto count = view.Storage().size();
  ArrayRequire(packed_adjoint.size() == packed.size() &&
                   storage_seed.size() == count &&
                   old_storage_adjoint.size() == count,
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= RangeVjpWorkspaceElements<T>(count),
               ArrayErrorCode::kWorkspace);
  CheckDerivativeBuffers<T>(
      std::array{view.Storage(), packed, storage_seed},
      std::array{packed_adjoint, old_storage_adjoint, workspace});
  if (!count) {
    return;
  }
  std::copy(storage_seed.begin(), storage_seed.end(),
            workspace.begin() + count);
  const auto call =
      MakeRangeDerivativeCall<T>(view, first, packed.size(), packed.data(),
                                 view.Storage().data(), workspace.data());
  const RangeDerivativeCall<T> shadow{packed_adjoint.data(),
                                      old_storage_adjoint.data(),
                                      workspace.data() + count,
                                      view.shape(),
                                      view.strides(),
                                      view.Storage().size(),
                                      view.Origin(),
                                      first,
                                      packed.size(),
                                      false};
  EnzymeReverse(reinterpret_cast<void*>(RangeDerivativeEntry<T, true>),
                enzyme_dup, &call, &shadow);
}

template <class T>
static std::array<NDArray<const T, 2>, 3> MatmulDerivativeViews(
    NDArray<const T> a, NDArray<const T> b, NDArray<const T> c) {
  std::array<NDArray<const T, 2>, 3> views;
  std::size_t i = 0;
  for (const auto source : {a, b, c}) {
    ArrayRequire(source.Rank() == 2, ArrayErrorCode::kShape);
    views[i] = NDArray<const T, 2>(source.Storage(),
                                   {source.shape()[0], source.shape()[1]},
                                   {source.strides()[0], source.strides()[1]},
                                   source.Origin(), source.IsConjugated());
    ArrayRequire(views[i].Size() == source.Size(), ArrayErrorCode::kLayout);
    ++i;
  }
  ArrayRequire(a.shape()[1] == b.shape()[0] && c.shape()[0] == a.shape()[0] &&
                   c.shape()[1] == b.shape()[1],
               ArrayErrorCode::kShape);
  (void)GemmJvpWorkspaceElements<T>({a.shape()[0], b.shape()[1], a.shape()[1]});
  return views;
}

template <class T>
static std::size_t MatmulDerivativeReadPacking(NDArray<const T, 2> view) {
  const auto layout = DescribeMatrix(view);
  ArrayRequire(layout.leading <= BlasCapabilities::kIntegerLimit,
               ArrayErrorCode::kOverflow);
  return layout.leading ? 0 : view.Size();
}

template <class T>
static std::size_t MatmulDerivativeScratch(
    const std::array<NDArray<const T, 2>, 3>& views, bool reverse) {
  const auto& [a, b, c] = views;
  auto count = ArraySizeAdd(MatmulDerivativeReadPacking(a),
                            MatmulDerivativeReadPacking(b));
  if (reverse) {
    for (std::size_t i = 0; i < 2; ++i) {
      const auto target = views[i];
      const auto other = i == 0 ? b : a;
      const bool conjugated = target.IsConjugated();
      const auto operand =
          conjugated ? other.TransposeView({1, 0}) : other.Adjoint();
      auto required = MatmulDerivativeReadPacking(operand);
      // Conjugate-only dense seeds need packing except for vectors/scalars.
      if (conjugated && !std::is_arithmetic_v<T> && c.shape()[0] > 1 &&
          c.shape()[1] > 1) {
        required = ArraySizeAdd(required, c.Size());
      }
      const auto physical = conjugated ? target.Conjugate() : target;
      const auto layout = DescribeMatrix(physical);
      ArrayRequire(layout.leading <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
      if (!physical.IsNonOverlapping() || !layout.leading ||
          layout.operation != BlasOperation::kNone) {
        required = ArraySizeAdd(required, target.Size());
      }
      count = std::max(count, required);
    }
  }
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}

template <DerivativeScalar T>
std::size_t MatmulJvpWorkspaceElements(NDArray<const T> a, NDArray<const T> b,
                                       NDArray<const T> c_old) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  const auto count =
      ArraySizeAdd(c_old.Size(), MatmulDerivativeScratch(views, false));
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <DerivativeScalar T>
std::size_t MatmulVjpWorkspaceElements(NDArray<const T> a, NDArray<const T> b,
                                       NDArray<const T> c_old) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  const auto count = ArraySizeAdd(ArrayMultiply(c_old.Size(), 2),
                                  MatmulDerivativeScratch(views, true));
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}

template <class T>
struct MatmulDerivativeCall {
  using Value = std::remove_const_t<T>;
  std::array<T*, 3> input;
  Value* output;
  std::span<Value> scratch;
  const std::array<NDArray<const Value, 2>, 3>* layouts;
  std::array<Value, 2> scale;
  DerivativeGemm<Value> gemm;
  std::array<bool, 3> active{true, true, true};
};

template <class T>
static NDArray<const std::remove_const_t<T>, 2> MatmulDerivativeView(
    const MatmulDerivativeCall<T>* call, std::size_t i) {
  const auto& view = (*call->layouts)[i];
  return view.Rebind({call->input[i], view.Storage().size()}, view.Origin());
}

template <class T, bool primal_result = true>
[[gnu::noinline]] static void MatmulDerivativePrimal(
    const MatmulDerivativeCall<const T>* call) {
  const auto c = MatmulDerivativeView(call, 2);
  const NDArray<T, 2> output({call->output, c.Size()},
                             {c.shape()[0], c.shape()[1]});
  if (call->scale[1] != T{}) {
    PackRangeInto(c, 0, std::span(call->output, c.Size()));
  }
  ArrayMatmulInto(MatmulDerivativeView(call, 0), MatmulDerivativeView(call, 1),
                  output, call->scratch, call->scale[0], call->scale[1],
                  call->gemm);
}

template <class T, bool primal_result>
static void MatmulDerivativeForward(
    const MatmulDerivativeCall<const T>* call,
    const MatmulDerivativeCall<const T>* shadow) {
  if constexpr (primal_result) {
    MatmulDerivativePrimal<T, primal_result>(call);
  }
  const auto c = MatmulDerivativeView(shadow, 2);
  const NDArray<T, 2> output({shadow->output, c.Size()},
                             {c.shape()[0], c.shape()[1]});
  if (call->scale[1] != T{}) {
    PackRangeInto(c, 0, std::span(shadow->output, c.Size()));
  }
  ArrayMatmulInto(MatmulDerivativeView(shadow, 0),
                  MatmulDerivativeView(call, 1), output, call->scratch,
                  call->scale[0], call->scale[1], call->gemm);
  ArrayMatmulInto(MatmulDerivativeView(call, 0),
                  MatmulDerivativeView(shadow, 1), output, call->scratch,
                  call->scale[0], T{1}, call->gemm);
}

template <class T, bool primal_result>
static void* MatmulDerivativeAugment(const MatmulDerivativeCall<const T>* call,
                                     const MatmulDerivativeCall<T>*) {
  if constexpr (primal_result) {
    MatmulDerivativePrimal<T, primal_result>(call);
  }
  return nullptr;
}

template <class T>
static void MatmulDerivativeAccumulate(NDArray<const T, 2> left,
                                       NDArray<const T, 2> right,
                                       NDArray<const T, 2> target, T* adjoint,
                                       T alpha, std::span<T> scratch,
                                       DerivativeGemm<T> gemm) {
  if (!target.Size()) {
    return;
  }
  const std::array shape{target.shape()[0], target.shape()[1]};
  if (target.IsNonOverlapping()) {
    const NDArray<T, 2> output({adjoint, target.Storage().size()}, shape,
                               {target.strides()[0], target.strides()[1]},
                               target.Origin());
    ArrayMatmulInto(left, right, output, scratch, alpha, T{1}, gemm);
  } else {
    // Only noninjective reads require a logical gradient before owner scatter.
    const auto values = scratch.first(target.Size());
    const NDArray<T, 2> output(values, shape);
    ArrayMatmulInto(left, right, output, scratch.subspan(target.Size()), alpha,
                    T{}, gemm);
    for (std::size_t p = 0; p < values.size(); ++p) {
      const auto offset = target.LinearOffset(p);
      adjoint[static_cast<std::ptrdiff_t>(target.Origin()) + offset] +=
          values[p];
    }
  }
}

template <class T>
static void MatmulDerivativeReverse(const MatmulDerivativeCall<const T>* call,
                                    const MatmulDerivativeCall<T>* shadow,
                                    void*) {
  const auto a = MatmulDerivativeView(call, 0),
             b = MatmulDerivativeView(call, 1),
             c = MatmulDerivativeView(call, 2);
  const NDArray<const T, 2> seed({shadow->output, c.Size()},
                                 {c.shape()[0], c.shape()[1]});
  if (call->scale[0] != T{} && a.shape()[1]) {
    const auto alpha = call->scale[0];
    if (call->active[0]) {
      MatmulDerivativeAccumulate(
          a.IsConjugated() ? seed.Conjugate() : seed,
          a.IsConjugated() ? b.TransposeView({1, 0}) : b.Adjoint(), a,
          shadow->input[0], a.IsConjugated() ? alpha : ArrayConjugate(alpha),
          call->scratch, call->gemm);
    }
    if (call->active[1]) {
      MatmulDerivativeAccumulate(
          b.IsConjugated() ? a.TransposeView({1, 0}) : a.Adjoint(),
          b.IsConjugated() ? seed.Conjugate() : seed, b, shadow->input[1],
          b.IsConjugated() ? alpha : ArrayConjugate(alpha), call->scratch,
          call->gemm);
    }
  }
  if (call->active[2] && call->scale[1] != T{}) {
    if (c.IsNonOverlapping()) {
      const NDArray<T, 2> output({shadow->input[2], c.Storage().size()},
                                 {c.shape()[0], c.shape()[1]},
                                 {c.strides()[0], c.strides()[1]}, c.Origin());
      CopyInto(
          c.IsConjugated() ? seed.Conjugate() : seed, output,
          c.IsConjugated() ? call->scale[1] : ArrayConjugate(call->scale[1]),
          T{1});
    } else {
      for (std::size_t p = 0; p < c.Size(); ++p) {
        auto value = ArrayConjugate(call->scale[1]) * shadow->output[p];
        if (c.IsConjugated()) {
          value = ArrayConjugate(value);
        }
        const auto offset = c.LinearOffset(p);
        shadow->input[2][static_cast<std::ptrdiff_t>(c.Origin()) + offset] +=
            value;
      }
    }
  }
  std::fill_n(shadow->output, c.Size(), T{});
}

template <class T, bool primal_result>
[[gnu::used]] static void* __enzyme_register_derivative_matmul[] = {
    reinterpret_cast<void*>(MatmulDerivativePrimal<T, primal_result>),
    reinterpret_cast<void*>(MatmulDerivativeForward<T, primal_result>)};
template <class T, bool primal_result>
[[gnu::used]] static void* __enzyme_register_gradient_matmul[] = {
    reinterpret_cast<void*>(MatmulDerivativePrimal<T, primal_result>),
    reinterpret_cast<void*>(MatmulDerivativeAugment<T, primal_result>),
    reinterpret_cast<void*>(MatmulDerivativeReverse<T>)};

template <class T, bool primal_result = true>
[[gnu::noinline]] static void MatmulDerivativeEntry(
    const MatmulDerivativeCall<const T>* call) {
  (void)__enzyme_register_derivative_matmul<T, primal_result>;
  (void)__enzyme_register_gradient_matmul<T, primal_result>;
  MatmulDerivativePrimal<T, primal_result>(call);
}

template <class T, std::size_t writes>
static void CheckMatmulDerivativeMetadata(
    const std::array<NDArray<const T>, 3>& inputs,
    const std::array<std::span<T>, writes>& outputs) {
  for (const auto input : inputs) {
    (void)CheckDerivativeRange(input, 0, input.Size(), false, outputs);
  }
}

template <DerivativeScalar T>
void MatmulJvpInto(NDArray<const T> a, std::span<const T> da,
                   NDArray<const T> b, std::span<const T> db,
                   NDArray<const T> c_old, std::span<const T> dc_old,
                   std::span<T> tangent, std::span<T> workspace, T alpha,
                   T beta, DerivativeGemm<T> gemm) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  ArrayRequire(da.size() == a.Storage().size() &&
                   db.size() == b.Storage().size() &&
                   dc_old.size() == c_old.Storage().size() &&
                   tangent.size() == c_old.Size(),
               ArrayErrorCode::kShape);
  const auto packing = MatmulDerivativeScratch(views, false);
  ArrayRequire(workspace.size() >= ArraySizeAdd(c_old.Size(), packing),
               ArrayErrorCode::kWorkspace);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  CheckMatmulDerivativeMetadata(std::array{a, b, c_old},
                                std::array{tangent, workspace});
  CheckDerivativeBuffers<T>(
      std::array{a.Storage(), b.Storage(), c_old.Storage(), da, db, dc_old},
      std::array{tangent, workspace});
  if (!tangent.size()) {
    return;
  }
  const auto scratch = workspace.subspan(c_old.Size(), packing);
  const MatmulDerivativeCall<const T> call{
      {a.Storage().data(), b.Storage().data(), c_old.Storage().data()},
      workspace.data(),
      scratch,
      &views,
      {alpha, beta},
      gemm};
  const MatmulDerivativeCall<const T> shadow{
      {da.data(), db.data(), dc_old.data()},
      tangent.data(),
      scratch,
      &views,
      {alpha, beta},
      gemm};
  EnzymeForward(reinterpret_cast<void*>(MatmulDerivativeEntry<T, false>),
                enzyme_dup, &call, &shadow);
}

template <DerivativeScalar T>
static void RunMatmulVjp(const std::array<NDArray<const T, 2>, 3>& views,
                         std::array<bool, 3> active, std::span<const T> seed,
                         std::span<T> a_adjoint, std::span<T> b_adjoint,
                         std::span<T> c_adjoint, std::span<T> workspace,
                         std::span<T> scratch, T alpha, T beta,
                         DerivativeGemm<T> gemm) {
  const auto count = views[2].Size();
  if (!count)
    return;
  std::copy(seed.begin(), seed.end(), workspace.begin() + count);
  const MatmulDerivativeCall<const T> call{
      {views[0].Storage().data(), views[1].Storage().data(),
       views[2].Storage().data()},
      workspace.data(),
      scratch,
      &views,
      {alpha, beta},
      gemm,
      active};
  const MatmulDerivativeCall<T> shadow{
      {a_adjoint.data(), b_adjoint.data(), c_adjoint.data()},
      workspace.data() + count,
      scratch,
      &views,
      {alpha, beta},
      gemm};
  EnzymeReverse(reinterpret_cast<void*>(MatmulDerivativeEntry<T, false>),
                enzyme_dup, &call, &shadow);
}

template <DerivativeScalar T>
void FrozenMatmulVjp<T>::ProductInto(
    NDArray<const T, 2> a, NDArray<const T, 2> b, std::array<bool, 2> active,
    std::span<const T> seed, std::span<T> a_adjoint, std::span<T> b_adjoint,
    std::span<T> workspace, DerivativeGemm<T> gemm) {
  // The pure product has no dependence on the old destination. The immutable
  // seed provides a shape-bearing view for the existing registered rule.
  const std::array views{
      a, b, NDArray<const T, 2>(seed, {a.shape()[0], b.shape()[1]})};
  RunMatmulVjp<T>(views, {active[0], active[1], false}, seed, a_adjoint,
                  b_adjoint, {}, workspace, workspace.subspan(2 * seed.size()),
                  T{1}, T{}, gemm);
}

template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T> a, NDArray<const T> b,
                   NDArray<const T> c_old, std::span<const T> seed,
                   std::span<T> a_adjoint, std::span<T> b_adjoint,
                   std::span<T> c_adjoint, std::span<T> workspace, T alpha,
                   T beta, DerivativeGemm<T> gemm) {
  MatmulVjpInto<T>(a, b, c_old, std::array{true, true, true}, seed, a_adjoint,
                   b_adjoint, c_adjoint, workspace, alpha, beta, gemm);
}

template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T> a, NDArray<const T> b,
                   NDArray<const T> c_old, std::array<bool, 3> active,
                   std::span<const T> seed, std::span<T> a_adjoint,
                   std::span<T> b_adjoint, std::span<T> c_adjoint,
                   std::span<T> workspace, T alpha, T beta,
                   DerivativeGemm<T> gemm) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  ArrayRequire(a_adjoint.size() == a.Storage().size() &&
                   b_adjoint.size() == b.Storage().size() &&
                   c_adjoint.size() == c_old.Storage().size() &&
                   seed.size() == c_old.Size(),
               ArrayErrorCode::kShape);
  const auto packing = MatmulDerivativeScratch(views, true);
  const auto count = c_old.Size();
  ArrayRequire(
      workspace.size() >= ArraySizeAdd(ArrayMultiply(count, 2), packing),
      ArrayErrorCode::kWorkspace);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  CheckMatmulDerivativeMetadata(
      std::array{a, b, c_old},
      std::array{a_adjoint, b_adjoint, c_adjoint, workspace});
  CheckDerivativeBuffers<T>(
      std::array{a.Storage(), b.Storage(), c_old.Storage(), seed},
      std::array{a_adjoint, b_adjoint, c_adjoint, workspace});
  RunMatmulVjp<T>(views, active, seed, a_adjoint, b_adjoint, c_adjoint,
                  workspace, workspace.subspan(2 * count, packing), alpha, beta,
                  gemm);
}

template <class T>
static bool MatmulDerivativeNn(
    const std::array<NDArray<const T, 2>, 3>& views) {
  return std::ranges::all_of(views, [](const auto& view) {
    return view.IsContiguous() &&
           (std::is_arithmetic_v<T> || !view.IsConjugated());
  });
}

template <DerivativeScalar T, bool active_scalars>
std::size_t MatmulJvpWorkspaceElements(NDArray<const T> a, NDArray<const T> b,
                                       NDArray<const T> c_old) {
  if constexpr (!active_scalars) {
    return MatmulJvpWorkspaceElements<T>(a, b, c_old);
  } else {
    const auto views = MatmulDerivativeViews(a, b, c_old);
    const auto count = ArraySizeAdd(
        ArrayMultiply(c_old.Size(), MatmulDerivativeNn(views) ? 3 : 5),
        MatmulDerivativeScratch(views, false));
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
}
template <DerivativeScalar T, bool active_scalars>
std::size_t MatmulVjpWorkspaceElements(NDArray<const T> a, NDArray<const T> b,
                                       NDArray<const T> c_old) {
  if constexpr (!active_scalars) {
    return MatmulVjpWorkspaceElements<T>(a, b, c_old);
  } else {
    const auto views = MatmulDerivativeViews(a, b, c_old);
    const auto count = ArraySizeAdd(
        ArrayMultiply(c_old.Size(), MatmulDerivativeNn(views) ? 4 : 6),
        MatmulDerivativeScratch(views, true));
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
}

// The active composition reuses product/transfer custom rules. All numerical
// intermediate values and shadows have explicit, independently owned slots.
template <class T>
[[gnu::noinline]] static void ActiveMatmulDerivativeKernel(
    const MatmulDerivativeCall<const T>* product,
    const RangeDerivativeCall<const T>* c_pack, const T* __restrict scale,
    T* __restrict output) {
  MatmulDerivativeEntry(product);
  RangeDerivativeEntry<T, false>(c_pack);
  AffineKernel<T, false>(product->output, c_pack->output, scale, output,
                         c_pack->count);
}

template <DerivativeScalar T>
void MatmulJvpInto(NDArray<const T> a, std::span<const T> da,
                   NDArray<const T> b, std::span<const T> db,
                   NDArray<const T> c_old, std::span<const T> dc_old,
                   std::array<T, 2> scale, std::array<T, 2> dscale,
                   std::span<T> tangent, std::span<T> workspace,
                   DerivativeGemm<T> gemm) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  ArrayRequire(da.size() == a.Storage().size() &&
                   db.size() == b.Storage().size() &&
                   dc_old.size() == c_old.Storage().size() &&
                   tangent.size() == c_old.Size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      workspace.size() >= MatmulJvpWorkspaceElements<T, true>(a, b, c_old),
      ArrayErrorCode::kWorkspace);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  CheckMatmulDerivativeMetadata(std::array{a, b, c_old},
                                std::array{tangent, workspace});
  CheckDerivativeBuffers<T>(
      std::array{a.Storage(), b.Storage(), c_old.Storage(), da, db, dc_old},
      std::array{tangent, workspace});
  const auto count = c_old.Size();
  if (!count)
    return;
  if (MatmulDerivativeNn(views)) {
    GemmJvpInto<T>({a.shape()[0], b.shape()[1], a.shape()[1]},
                   a.Storage().subspan(a.Origin(), a.Size()),
                   da.subspan(a.Origin(), a.Size()),
                   b.Storage().subspan(b.Origin(), b.Size()),
                   db.subspan(b.Origin(), b.Size()),
                   c_old.Storage().subspan(c_old.Origin(), count),
                   dc_old.subspan(c_old.Origin(), count), scale, dscale,
                   tangent, workspace, gemm);
    return;
  }
  const auto scratch =
      workspace.subspan(5 * count, MatmulDerivativeScratch(views, false));
  const MatmulDerivativeCall<const T> product{
      {a.Storage().data(), b.Storage().data(), c_old.Storage().data()},
      workspace.data(),
      scratch,
      &views,
      {T{1}, T{}},
      gemm};
  const MatmulDerivativeCall<const T> product_shadow{
      {da.data(), db.data(), dc_old.data()},
      workspace.data() + count,
      scratch,
      &views,
      {T{1}, T{}},
      gemm};
  const auto layout = views[2].AsDynamic();
  const auto packed =
      MakeRangeDerivativeCall<T>(layout, 0, count, c_old.Storage().data(),
                                 nullptr, workspace.data() + 2 * count);
  const auto packed_shadow = MakeRangeDerivativeCall<T>(
      layout, 0, count, dc_old.data(), nullptr, workspace.data() + 3 * count);
  EnzymeForward(reinterpret_cast<void*>(ActiveMatmulDerivativeKernel<T>),
                enzyme_dup, &product, &product_shadow, enzyme_dup, &packed,
                &packed_shadow, enzyme_dup, scale.data(), dscale.data(),
                enzyme_dup, workspace.data() + 4 * count, tangent.data());
}

template <DerivativeScalar T>
void MatmulVjpInto(NDArray<const T> a, NDArray<const T> b,
                   NDArray<const T> c_old, std::array<T, 2> scale,
                   std::span<const T> seed, std::span<T> a_adjoint,
                   std::span<T> b_adjoint, std::span<T> c_adjoint,
                   std::span<T, 2> scale_adjoint, std::span<T> workspace,
                   DerivativeGemm<T> gemm) {
  const auto views = MatmulDerivativeViews(a, b, c_old);
  ArrayRequire(a_adjoint.size() == a.Storage().size() &&
                   b_adjoint.size() == b.Storage().size() &&
                   c_adjoint.size() == c_old.Storage().size() &&
                   seed.size() == c_old.Size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      workspace.size() >= MatmulVjpWorkspaceElements<T, true>(a, b, c_old),
      ArrayErrorCode::kWorkspace);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  CheckMatmulDerivativeMetadata(
      std::array{a, b, c_old},
      std::array{a_adjoint, b_adjoint, c_adjoint, std::span<T>(scale_adjoint),
                 workspace});
  CheckDerivativeBuffers<T>(
      std::array{a.Storage(), b.Storage(), c_old.Storage(), seed},
      std::array{a_adjoint, b_adjoint, c_adjoint, std::span<T>(scale_adjoint),
                 workspace});
  const auto count = c_old.Size();
  if (!count)
    return;
  if (MatmulDerivativeNn(views)) {
    GemmVjpInto<T>({a.shape()[0], b.shape()[1], a.shape()[1]},
                   a.Storage().subspan(a.Origin(), a.Size()),
                   b.Storage().subspan(b.Origin(), b.Size()),
                   c_old.Storage().subspan(c_old.Origin(), count), scale, seed,
                   a_adjoint.subspan(a.Origin(), a.Size()),
                   b_adjoint.subspan(b.Origin(), b.Size()),
                   c_adjoint.subspan(c_old.Origin(), count), scale_adjoint,
                   workspace, gemm);
    return;
  }
  std::fill_n(workspace.data() + count, count, T{});
  std::fill_n(workspace.data() + 3 * count, count, T{});
  std::copy(seed.begin(), seed.end(), workspace.begin() + 5 * count);
  const auto scratch =
      workspace.subspan(6 * count, MatmulDerivativeScratch(views, true));
  const MatmulDerivativeCall<const T> product{
      {a.Storage().data(), b.Storage().data(), c_old.Storage().data()},
      workspace.data(),
      scratch,
      &views,
      {T{1}, T{}},
      gemm};
  const MatmulDerivativeCall<T> product_shadow{
      {a_adjoint.data(), b_adjoint.data(), c_adjoint.data()},
      workspace.data() + count,
      scratch,
      &views,
      {T{1}, T{}},
      gemm};
  const auto layout = views[2].AsDynamic();
  const auto packed =
      MakeRangeDerivativeCall<T>(layout, 0, count, c_old.Storage().data(),
                                 nullptr, workspace.data() + 2 * count);
  const RangeDerivativeCall<T> packed_shadow{c_adjoint.data(),
                                             nullptr,
                                             workspace.data() + 3 * count,
                                             layout.shape(),
                                             layout.strides(),
                                             layout.Storage().size(),
                                             layout.Origin(),
                                             0,
                                             count,
                                             layout.IsConjugated()};
  EnzymeReverse(reinterpret_cast<void*>(ActiveMatmulDerivativeKernel<T>),
                enzyme_dup, &product, &product_shadow, enzyme_dup, &packed,
                &packed_shadow, enzyme_dup, scale.data(), scale_adjoint.data(),
                enzyme_dup, workspace.data() + 4 * count,
                workspace.data() + 5 * count);
}

#define AUTOQC_INSTANTIATE_ACTIVE_MATMUL(T)                                   \
  template std::size_t MatmulJvpWorkspaceElements<T, true>(                   \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template std::size_t MatmulVjpWorkspaceElements<T, true>(                   \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template std::size_t MatmulJvpWorkspaceElements<T, false>(                  \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template std::size_t MatmulVjpWorkspaceElements<T, false>(                  \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template void MatmulJvpInto<T>(                                             \
      NDArray<const T>, std::span<const T>, NDArray<const T>,                 \
      std::span<const T>, NDArray<const T>, std::span<const T>,               \
      std::array<T, 2>, std::array<T, 2>, std::span<T>, std::span<T>,         \
      DerivativeGemm<T>);                                                     \
  template void MatmulVjpInto<T>(                                             \
      NDArray<const T>, NDArray<const T>, NDArray<const T>, std::array<T, 2>, \
      std::span<const T>, std::span<T>, std::span<T>, std::span<T>,           \
      std::span<T, 2>, std::span<T>, DerivativeGemm<T>)
AUTOQC_INSTANTIATE_ACTIVE_MATMUL(float);
AUTOQC_INSTANTIATE_ACTIVE_MATMUL(double);
AUTOQC_INSTANTIATE_ACTIVE_MATMUL(std::complex<float>);
AUTOQC_INSTANTIATE_ACTIVE_MATMUL(std::complex<double>);
#undef AUTOQC_INSTANTIATE_ACTIVE_MATMUL

#define AUTOQC_INSTANTIATE_MATMUL(T)                                          \
  template std::size_t MatmulJvpWorkspaceElements<T>(                         \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template std::size_t MatmulVjpWorkspaceElements<T>(                         \
      NDArray<const T>, NDArray<const T>, NDArray<const T>);                  \
  template void MatmulJvpInto<T>(                                             \
      NDArray<const T>, std::span<const T>, NDArray<const T>,                 \
      std::span<const T>, NDArray<const T>, std::span<const T>, std::span<T>, \
      std::span<T>, T, T, DerivativeGemm<T>);                                 \
  template void MatmulVjpInto<T>(NDArray<const T>, NDArray<const T>,          \
                                 NDArray<const T>, std::span<const T>,        \
                                 std::span<T>, std::span<T>, std::span<T>,    \
                                 std::span<T>, T, T, DerivativeGemm<T>);      \
  template void MatmulVjpInto<T>(                                             \
      NDArray<const T>, NDArray<const T>, NDArray<const T>,                   \
      std::array<bool, 3>, std::span<const T>, std::span<T>, std::span<T>,    \
      std::span<T>, std::span<T>, T, T, DerivativeGemm<T>)
AUTOQC_INSTANTIATE_MATMUL(float);
AUTOQC_INSTANTIATE_MATMUL(double);
AUTOQC_INSTANTIATE_MATMUL(std::complex<float>);
AUTOQC_INSTANTIATE_MATMUL(std::complex<double>);
#undef AUTOQC_INSTANTIATE_MATMUL

template class FrozenMatmulVjp<float>;
template class FrozenMatmulVjp<double>;
template class FrozenMatmulVjp<std::complex<float>>;
template class FrozenMatmulVjp<std::complex<double>>;

#define AUTOQC_INSTANTIATE_RANGE(T)                                           \
  template void PackRangeJvpInto<T>(NDArray<const T>, std::span<const T>,     \
                                    std::size_t, std::span<T>, std::span<T>); \
  template void PackRangeVjpInto<T>(NDArray<const T>, std::size_t,            \
                                    std::span<const T>, std::span<T>,         \
                                    std::span<T>);                            \
  template void UnpackRangeJvpInto<T>(                                        \
      NDArray<const T>, std::size_t, std::span<const T>, std::span<const T>,  \
      std::span<const T>, std::span<T>, std::span<T>);                        \
  template void UnpackRangeVjpInto<T>(                                        \
      NDArray<const T>, std::size_t, std::span<const T>, std::span<const T>,  \
      std::span<T>, std::span<T>, std::span<T>)
AUTOQC_INSTANTIATE_RANGE(float);
AUTOQC_INSTANTIATE_RANGE(double);
AUTOQC_INSTANTIATE_RANGE(std::complex<float>);
AUTOQC_INSTANTIATE_RANGE(std::complex<double>);
#undef AUTOQC_INSTANTIATE_RANGE

#define AUTOQC_INSTANTIATE_ACTIVE_GEMM(T)                                     \
  template void GemmJvpInto<T>(                                               \
      std::array<std::size_t, 3>, std::span<const T>, std::span<const T>,     \
      std::span<const T>, std::span<const T>, std::span<const T>,             \
      std::span<const T>, std::array<T, 2>, std::array<T, 2>, std::span<T>,   \
      std::span<T>, DerivativeGemm<T>);                                       \
  template void GemmVjpInto<T>(                                               \
      std::array<std::size_t, 3>, std::span<const T>, std::span<const T>,     \
      std::span<const T>, std::array<T, 2>, std::span<const T>, std::span<T>, \
      std::span<T>, std::span<T>, std::span<T, 2>, std::span<T>,              \
      DerivativeGemm<T>)
AUTOQC_INSTANTIATE_ACTIVE_GEMM(float);
AUTOQC_INSTANTIATE_ACTIVE_GEMM(double);
AUTOQC_INSTANTIATE_ACTIVE_GEMM(std::complex<float>);
AUTOQC_INSTANTIATE_ACTIVE_GEMM(std::complex<double>);
#undef AUTOQC_INSTANTIATE_ACTIVE_GEMM

#define AUTOQC_INSTANTIATE_GEMM(T)                                             \
  template void GemmJvpInto<T>(std::array<std::size_t, 3>, std::span<const T>, \
                               std::span<const T>, std::span<const T>,         \
                               std::span<const T>, std::span<const T>,         \
                               std::span<const T>, std::span<T>, std::span<T>, \
                               T, T, DerivativeGemm<T>);                       \
  template void GemmVjpInto<T>(                                                \
      std::array<std::size_t, 3>, std::span<const T>, std::span<const T>,      \
      std::span<const T>, std::span<const T>, std::span<T>, std::span<T>,      \
      std::span<T>, std::span<T>, T, T, DerivativeGemm<T>)
AUTOQC_INSTANTIATE_GEMM(float);
AUTOQC_INSTANTIATE_GEMM(double);
AUTOQC_INSTANTIATE_GEMM(std::complex<float>);
AUTOQC_INSTANTIATE_GEMM(std::complex<double>);
#undef AUTOQC_INSTANTIATE_GEMM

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
