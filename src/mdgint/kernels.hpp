#ifndef MDGINT_KERNELS_HPP
#define MDGINT_KERNELS_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <xsimd/xsimd.hpp>

namespace mdgint {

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

enum class BlasOperation : std::uint8_t { kNone, kTranspose, kAdjoint };

// Optional fixed-shape real GEMM code. Preparation may allocate inside MKL;
// ComputeInto never creates code and leaves C unchanged when unavailable.
// Inputs use the prepared row-major strides; C must not alias A or B. Destroy
// only after all calls finish. Other backends keep their existing GEMM path.
class BlasGemmKernel {
 public:
  static constexpr std::size_t kWorkLimit =
      128 * 1024;  // Scalar multiply-adds.
  static constexpr std::size_t kKernelLimit = 128;
  BlasGemmKernel(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                 std::size_t n, std::size_t k, double alpha, std::size_t lda,
                 std::size_t ldb, double beta, std::size_t ldc) noexcept;
  BlasGemmKernel(const BlasGemmKernel&) = delete;
  BlasGemmKernel& operator=(const BlasGemmKernel&) = delete;
  ~BlasGemmKernel();
  bool Ready() const noexcept {
    return compute_ != nullptr;
  }
  static bool Enabled() noexcept;
  static std::size_t ActiveKernels() noexcept;
  bool ComputeInto(const double* a, const double* b, double* c) const noexcept {
    if (!compute_ || !a || !b || !c) {
      return false;
    }
    compute_(handle_, const_cast<double*>(a), const_cast<double*>(b), c);
    return true;
  }

 private:
  void* handle_ = nullptr;
  void (*compute_)(void*, double*, double*, double*) = nullptr;
};

#if !defined(MDGINT_NATIVE_BLAS)
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, float alpha, const float* a,
                std::size_t lda, const float* b, std::size_t ldb, float beta,
                float* c, std::size_t ldc);
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, double alpha, const double* a,
                std::size_t lda, const double* b, std::size_t ldb, double beta,
                double* c, std::size_t ldc);
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, std::complex<float> alpha,
                const std::complex<float>* a, std::size_t lda,
                const std::complex<float>* b, std::size_t ldb,
                std::complex<float> beta, std::complex<float>* c,
                std::size_t ldc);
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, std::complex<double> alpha,
                const std::complex<double>* a, std::size_t lda,
                const std::complex<double>* b, std::size_t ldb,
                std::complex<double> beta, std::complex<double>* c,
                std::size_t ldc);
#endif

#if defined(__clang__)
#if __has_feature(address_sanitizer) || \
    __has_feature(undefined_behavior_sanitizer)
// Instrumentation prevents the forced full-unroll transformation.
#define MDGINT_BLAS_UNROLL
#else
#define MDGINT_BLAS_UNROLL _Pragma("clang loop unroll(full)")
#endif
#elif defined(__GNUC__)
#define MDGINT_BLAS_UNROLL _Pragma("GCC unroll 4")
#else
#define MDGINT_BLAS_UNROLL
#endif
#if defined(_MSC_VER)
#define MDGINT_BLAS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define MDGINT_BLAS_RESTRICT __restrict__
#else
#define MDGINT_BLAS_RESTRICT
#endif

template <class T>
inline constexpr bool kBlasPacketReal = requires {
  typename T::arch_type;
  typename T::value_type;
  requires std::is_floating_point_v<typename T::value_type>;
};
template <class T>
inline bool BlasTileZero(T value) {
  if constexpr (kBlasPacketReal<T>)
    return xsimd::all(value == T(0));
  else
    return value == T{};
}
// Independent output lanes preserve each dot product's reduction order.
template <class T, BlasOperation op_a, BlasOperation op_b, std::size_t rows,
          std::size_t cols>
inline void BlasNativeGemmTile(std::size_t k, T alpha,
                               const T* MDGINT_BLAS_RESTRICT a, std::size_t lda,
                               const T* MDGINT_BLAS_RESTRICT b, std::size_t ldb,
                               T beta, T* MDGINT_BLAS_RESTRICT c,
                               std::size_t ldc) {
  using Real = decltype([] {
    if constexpr (std::is_arithmetic_v<T> || kBlasPacketReal<T>)
      return T{};
    else
      return std::real(T{});
  }());
  Real real[rows * cols]{}, imag[rows * cols]{};
  if constexpr (kBlasPacketReal<T>)
    for (auto& value : real)
      value = T(0);
  for (std::size_t q = 0; q < k; ++q) {
    MDGINT_BLAS_UNROLL
    for (std::size_t j = 0; j < cols; ++j) {
      T right = b[op_b == BlasOperation::kNone ? q * ldb + j : j * ldb + q];
      if constexpr (!(std::is_arithmetic_v<T> || kBlasPacketReal<T>) &&
                    op_b == BlasOperation::kAdjoint) {
        right = std::conj(right);
      }
      MDGINT_BLAS_UNROLL
      for (std::size_t i = 0; i < rows; ++i) {
        T left = a[op_a == BlasOperation::kNone ? i * lda + q : q * lda + i];
        if constexpr (!(std::is_arithmetic_v<T> || kBlasPacketReal<T>) &&
                      op_a == BlasOperation::kAdjoint) {
          left = std::conj(left);
        }
        if constexpr ((std::is_arithmetic_v<T> || kBlasPacketReal<T>)) {
          real[j * rows + i] += left * right;
        } else {
          Real re = left.real() * right.real() - left.imag() * right.imag();
          Real im = left.real() * right.imag() + left.imag() * right.real();
          real[j * rows + i] += re;
          imag[j * rows + i] += im;
        }
      }
    }
  }
  MDGINT_BLAS_UNROLL
  for (std::size_t i = 0; i < rows; ++i) {
    MDGINT_BLAS_UNROLL
    for (std::size_t j = 0; j < cols; ++j) {
      const T sum = [&] {
        if constexpr ((std::is_arithmetic_v<T> || kBlasPacketReal<T>)) {
          return T(real[j * rows + i]);
        } else {
          // A product needing complex infinity recovery makes both sums NaN.
          // Recompute only that dot product; ordinary lanes stay vectorizable.
          if (std::isnan(real[j * rows + i]) &&
              std::isnan(imag[j * rows + i])) {
            T value{};
            for (std::size_t q = 0; q < k; ++q) {
              T left =
                  a[op_a == BlasOperation::kNone ? i * lda + q : q * lda + i];
              T right =
                  b[op_b == BlasOperation::kNone ? q * ldb + j : j * ldb + q];
              if constexpr (op_a == BlasOperation::kAdjoint) {
                left = std::conj(left);
              }
              if constexpr (op_b == BlasOperation::kAdjoint) {
                right = std::conj(right);
              }
              value += left * right;
            }
            return value;
          }
          return T(real[j * rows + i], imag[j * rows + i]);
        }
      }();
      c[i * ldc + j] = BlasTileZero(beta) ? alpha * sum
                                          : alpha * sum + beta * c[i * ldc + j];
    }
  }
}

template <class T, BlasOperation operation, std::size_t rows>
static void BlasVectorRows(std::size_t k, T alpha, const T* a, std::size_t lda,
                           const T* b, std::size_t ldb, T beta, T* c,
                           std::size_t ldc) {
  using Batch = SimdBatch<T>;
  std::array<Batch, rows> sum;
  for (auto& value : sum) {
    value = Batch(0);
  }
  for (std::size_t q = 0; q < k; ++q) {
    const auto right = Batch::load_unaligned(b + q * ldb);
    MDGINT_BLAS_UNROLL
    for (std::size_t i = 0; i < rows; ++i) {
      const auto left = Batch(
          a[operation == BlasOperation::kNone ? i * lda + q : q * lda + i]);
      sum[i] += left * right;
    }
  }
  MDGINT_BLAS_UNROLL
  for (std::size_t i = 0; i < rows; ++i) {
    auto value = Batch(alpha) * sum[i];
    if (beta != T{}) {
      value += Batch(beta) * Batch::load_unaligned(c + i * ldc);
    }
    value.store_unaligned(c + i * ldc);
  }
}

template <class T, BlasOperation op_a, BlasOperation op_b>
inline void BlasNativeGemm(std::size_t m, std::size_t n, std::size_t k, T alpha,
                           const T* a, std::size_t lda, const T* b,
                           std::size_t ldb, T beta, T* c, std::size_t ldc) {
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
  if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                op_b == BlasOperation::kNone) {
    constexpr auto width = SimdBatch<T>::size;
    if constexpr (width >= 4) {
      if (m == 1 && n == 1 && k == 1) {
        BlasNativeGemmTile<T, op_a, op_b, 1, 1>(1, alpha, a, lda, b, ldb, beta,
                                                c, ldc);
        return;
      }
      if (m == 4 && n == 4) {
        BlasNativeGemmTile<T, op_a, op_b, 4, 4>(k, alpha, a, lda, b, ldb, beta,
                                                c, ldc);
        return;
      }
      // The measured short-K and incomplete-vector cases favor the old tile.
      if (k >= 5 && n >= width) {
        std::size_t j = 0;
        for (; j + width <= n; j += width) {
          const auto tile = [&]<std::size_t rows>(std::size_t i) {
            BlasVectorRows<T, op_a, rows>(
                k, alpha, a + (op_a == BlasOperation::kNone ? i * lda : i), lda,
                b + j, ldb, beta, c + i * ldc + j, ldc);
          };
          std::size_t i = 0;
          for (; i + 4 <= m; i += 4) {
            tile.template operator()<4>(i);
          }
          if (i + 2 <= m) {
            tile.template operator()<2>(i);
            i += 2;
          }
          if (i < m) {
            tile.template operator()<1>(i);
          }
        }
        if (j == n) {
          return;
        }
        b += j;
        c += j;
        n -= j;
      }
    }
  }
#endif
  const auto columns = [&]<std::size_t cols>(std::size_t j) {
    const auto tile = [&]<std::size_t rows>(std::size_t i) {
      BlasNativeGemmTile<T, op_a, op_b, rows, cols>(
          k, alpha, a + (op_a == BlasOperation::kNone ? i * lda : i), lda,
          b + (op_b == BlasOperation::kNone ? j : j * ldb), ldb, beta,
          c + i * ldc + j, ldc);
    };
    std::size_t i = 0;
    for (; i + 4 <= m; i += 4) {
      tile.template operator()<4>(i);
    }
    if (i + 2 <= m) {
      tile.template operator()<2>(i);
      i += 2;
    }
    if (i < m) {
      tile.template operator()<1>(i);
    }
  };
  std::size_t j = 0;
  for (; j + 4 <= n; j += 4) {
    columns.template operator()<4>(j);
  }
  if (j + 2 <= n) {
    columns.template operator()<2>(j);
    j += 2;
  }
  if (j < n) {
    columns.template operator()<1>(j);
  }
}
#undef MDGINT_BLAS_UNROLL
#undef MDGINT_BLAS_RESTRICT

// Row-major C = alpha op(A) op(B) + beta C. C must not overlap A or B;
// the read-only inputs may alias. No physical transpose or heap workspace.
// False rejects dimensions before writing; no allocation or thread-policy
// changes.
template <class T>
bool BlasGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
              std::size_t n, std::size_t k, T alpha, const T* a,
              std::size_t lda, const T* b, std::size_t ldb, T beta, T* c,
              std::size_t ldc) {
  const auto valid = [](BlasOperation op) {
    return op == BlasOperation::kNone || op == BlasOperation::kTranspose ||
           op == BlasOperation::kAdjoint;
  };
  if (!valid(op_a) || !valid(op_b)) {
    return false;
  }
  if (m == 0 || n == 0) {
    return true;
  }
  constexpr auto limit =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit || k > limit || lda > limit || ldb > limit ||
      ldc > limit || ldc < n || !c) {
    return false;
  }
  if (alpha == T{} || k == 0) {
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        c[i * ldc + j] = beta == T{} ? T{} : beta * c[i * ldc + j];
      }
    }
    return true;
  }
  if (!a || !b || lda < (op_a == BlasOperation::kNone ? k : m) ||
      ldb < (op_b == BlasOperation::kNone ? n : k)) {
    return false;
  }
#if !defined(MDGINT_NATIVE_BLAS)
  if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float> ||
                std::is_same_v<T, std::complex<double>> ||
                std::is_same_v<T, std::complex<float>>) {
    VendorGemm(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return true;
  }
#endif
  const auto dispatch = [&]<BlasOperation operation_a>() {
    switch (op_b) {
      case BlasOperation::kNone:
        BlasNativeGemm<T, operation_a, BlasOperation::kNone>(
            m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        break;
      case BlasOperation::kTranspose:
        BlasNativeGemm<T, operation_a, BlasOperation::kTranspose>(
            m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        break;
      case BlasOperation::kAdjoint:
        BlasNativeGemm<T, operation_a, BlasOperation::kAdjoint>(
            m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        break;
    }
  };
  switch (op_a) {
    case BlasOperation::kNone:
      dispatch.template operator()<BlasOperation::kNone>();
      break;
    case BlasOperation::kTranspose:
      dispatch.template operator()<BlasOperation::kTranspose>();
      break;
    case BlasOperation::kAdjoint:
      dispatch.template operator()<BlasOperation::kAdjoint>();
      break;
  }
  return true;
}

// Logical-first vector pointers, including negative increments. Caller owns
// accessible storage. Invalid LP64 increments return false without writing.
// Real A times interleaved complex B: real/imaginary columns share one real
// GEMM. B/C are row-major, B is not transposed/conjugated, scalars are real.
// Unsupported layouts/scalars and doubled BLAS dimensions fail before writes.
template <class Real, class Complex>
  requires((std::is_same_v<Real, float> || std::is_same_v<Real, double>) &&
           std::is_same_v<Complex, std::complex<Real>>)
bool BlasGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
              std::size_t n, std::size_t k, Complex alpha, const Real* a,
              std::size_t lda, const Complex* b, std::size_t ldb, Complex beta,
              Complex* c, std::size_t ldc) {
  constexpr auto half_limit =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2;
  if (op_b != BlasOperation::kNone || alpha.imag() != Real{} ||
      beta.imag() != Real{} || n > half_limit || ldb > half_limit ||
      ldc > half_limit) {
    return false;
  }
  return BlasGemm(op_a, op_b, m, 2 * n, k, alpha.real(), a, lda,
                  reinterpret_cast<const Real*>(b), 2 * ldb, beta.real(),
                  reinterpret_cast<Real*>(c), 2 * ldc);
}

}  // namespace mdgint
#endif  // MDGINT_KERNELS_HPP
