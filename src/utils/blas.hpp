// Native microkernels adapted from the user's tmp_backend/blas.hpp and
// wick_qc (Apache-2.0; docs/wick_qc.LICENSE). Extended to N/T/C and beta.
#ifndef AUTOQC_BLAS_HPP
#define AUTOQC_BLAS_HPP
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

#include "utils/cast.hpp"
#include "utils/simd.hpp"
#if defined(AUTOQC_USE_OPENBLAS) &&               \
    (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>
#endif
#if defined(AUTOQC_USE_MKL)
#include <mkl_cblas.h>
#include <mkl_service.h>
#include <mkl_types.h>
static_assert(sizeof(MKL_INT) == 4, "autoqc requires LP64 MKL");
#elif defined(AUTOQC_USE_CBLAS)
#include <cblas.h>
#endif
namespace autoqc {
enum class BlasBackend : std::uint8_t { kNative, kMkl, kOpenBlas, kCblas };
enum class BlasThreadBackend : std::uint8_t {
  kUnknown,
  kSerial,
  kPthreads,
  kOpenMp
};
enum class BlasSupport : std::uint8_t { kUnknown, kSupported, kUnsupported };
struct BlasCapabilities {
  BlasBackend backend = BlasBackend::kCblas;
  BlasThreadBackend threading = BlasThreadBackend::kUnknown;
  bool local_thread_override = false;
  BlasSupport concurrent_calls = BlasSupport::kUnknown;
  int fixed_threads = 0;  // Zero means unknown or a thread-local override.
  static constexpr std::size_t kIntegerLimit =
      as<std::size_t>(std::numeric_limits<int>::max());
  constexpr bool SupportsThreads(int threads) const {
    return threads > 0 && (local_thread_override || threads == fixed_threads);
  }
  constexpr std::string_view Name() const {
    switch (backend) {
      case BlasBackend::kNative:
        return "native";
      case BlasBackend::kMkl:
        return "MKL";
      case BlasBackend::kOpenBlas:
        return "OpenBLAS";
      case BlasBackend::kCblas:
        return "unknown CBLAS";
    }
    return "unknown";
  }
};
// Describes the linked SDK contract without querying mutable vendor state.
constexpr BlasCapabilities ConfiguredBlasCapabilities() {
#if defined(AUTOQC_USE_MKL)
#if defined(AUTOQC_BLAS_THREADED)
  return {BlasBackend::kMkl, BlasThreadBackend::kOpenMp, true,
          BlasSupport::kSupported, 0};
#else
  return {BlasBackend::kMkl, BlasThreadBackend::kSerial, false,
          BlasSupport::kSupported, 1};
#endif
#elif defined(AUTOQC_USE_OPENBLAS)
  BlasCapabilities result{BlasBackend::kOpenBlas, BlasThreadBackend::kUnknown,
                          false, BlasSupport::kUnknown, 0};
#if defined(AUTOQC_OPENBLAS_SERIAL)
  result.threading = BlasThreadBackend::kSerial;
  result.fixed_threads = 1;
#endif
#if defined(AUTOQC_OPENBLAS_CONCURRENT)
  result.concurrent_calls = BlasSupport::kSupported;
#endif
  return result;
#elif defined(AUTOQC_USE_CBLAS)
  return {BlasBackend::kCblas, BlasThreadBackend::kUnknown, false,
          BlasSupport::kUnknown, 0};
#else
  return {BlasBackend::kNative, BlasThreadBackend::kSerial, false,
          BlasSupport::kSupported, 1};
#endif
}
// Call during serialized host initialization: OpenBLAS's config query uses a
// shared vendor buffer. Snapshot once; never query this from numerical workers.
inline BlasCapabilities GetBlasCapabilities() {
  auto result = ConfiguredBlasCapabilities();
#if defined(AUTOQC_USE_OPENBLAS)
  const int parallel = openblas_get_parallel();
  result.threading = parallel == 0   ? BlasThreadBackend::kSerial
                     : parallel == 1 ? BlasThreadBackend::kPthreads
                     : parallel == 2 ? BlasThreadBackend::kOpenMp
                                     : BlasThreadBackend::kUnknown;
  result.fixed_threads = openblas_get_num_threads();
  const char* config = openblas_get_config();
  result.concurrent_calls =
      config && std::string_view(config).find("USE_LOCKING") !=
                    std::string_view::npos
          ? BlasSupport::kSupported
          : BlasSupport::kUnknown;
#endif
  return result;
}
constexpr bool BlasCapabilitiesCompatible(const BlasCapabilities& requested) {
  const auto known = ConfiguredBlasCapabilities();
  return requested.backend == known.backend &&
         requested.threading <= BlasThreadBackend::kOpenMp &&
         requested.concurrent_calls <= BlasSupport::kUnsupported &&
         requested.local_thread_override == known.local_thread_override &&
         requested.fixed_threads >= 0 &&
         (!requested.local_thread_override || requested.fixed_threads == 0) &&
         (requested.threading != BlasThreadBackend::kSerial ||
          requested.fixed_threads == 1) &&
         (known.threading == BlasThreadBackend::kUnknown ||
          requested.threading == known.threading) &&
         (!known.fixed_threads ||
          requested.fixed_threads == known.fixed_threads);
}
template <class T>
constexpr BlasCapabilities BlasCapabilitiesFor(
    BlasCapabilities configured = ConfiguredBlasCapabilities()) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                std::is_same_v<T, std::complex<float>> ||
                std::is_same_v<T, std::complex<double>>) {
    return configured;
  } else {
    // BlasGemm uses the serial native fallback for these types.
    return {BlasBackend::kNative, BlasThreadBackend::kSerial, false,
            BlasSupport::kSupported, 1};
  }
}
// MKL's override is thread-local and restored; no process-wide thread mutation.
class BlasThreadScope {
 public:
  explicit BlasThreadScope(int threads) noexcept {
#if defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
    if (threads > 0) {
      previous_ = mkl_set_num_threads_local(threads);
      applied_ = true;
    }
#else
    (void)threads;
#endif
  }
  ~BlasThreadScope() {
#if defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
    if (applied_) {
      mkl_set_num_threads_local(previous_);
    }
#endif
  }
  BlasThreadScope(const BlasThreadScope&) = delete;
  BlasThreadScope& operator=(const BlasThreadScope&) = delete;
  bool IsApplied() const noexcept {
    return applied_;
  }

 private:
  bool applied_ = false;
#if defined(AUTOQC_BLAS_THREADED) && defined(AUTOQC_USE_MKL)
  int previous_ = 0;
#endif
};
enum class BlasOperation : std::uint8_t { kNone, kTranspose, kAdjoint };
#if defined(AUTOQC_USE_OPENBLAS) &&               \
    (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__clang__) || defined(__GNUC__))
// A separate ABI call prevents clearing any caller-live AVX values.
__attribute__((target("avx"), noinline)) inline void BlasClearUpperRegisters() {
  _mm256_zeroupper();
}
#endif
inline void BlasFinishVendorGemm() noexcept {
#if defined(AUTOQC_USE_OPENBLAS) &&               \
    (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__clang__) || defined(__GNUC__))
  // Some OpenBLAS kernels leave upper registers dirty, slowing later SSE code.
  // This reads cached CPU/OS support; it does not execute CPUID per product.
  if (__builtin_cpu_supports("avx")) {
    BlasClearUpperRegisters();
  }
#endif
}
#if defined(__clang__)
#if __has_feature(address_sanitizer) || \
    __has_feature(undefined_behavior_sanitizer)
// Instrumentation prevents the forced full-unroll transformation.
#define AUTOQC_BLAS_UNROLL
#else
#define AUTOQC_BLAS_UNROLL _Pragma("clang loop unroll(full)")
#endif
#elif defined(__GNUC__)
#define AUTOQC_BLAS_UNROLL _Pragma("GCC unroll 4")
#else
#define AUTOQC_BLAS_UNROLL
#endif
#if defined(_MSC_VER)
#define AUTOQC_BLAS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define AUTOQC_BLAS_RESTRICT __restrict__
#else
#define AUTOQC_BLAS_RESTRICT
#endif

// Independent output lanes preserve each dot product's reduction order.
template <class T, BlasOperation op_a, BlasOperation op_b, std::size_t rows,
          std::size_t cols>
inline void BlasNativeGemmTile(std::size_t k, T alpha,
                               const T* AUTOQC_BLAS_RESTRICT a, std::size_t lda,
                               const T* AUTOQC_BLAS_RESTRICT b, std::size_t ldb,
                               T beta, T* AUTOQC_BLAS_RESTRICT c,
                               std::size_t ldc) {
  using Real =
      std::conditional_t<std::is_arithmetic_v<T>, T, decltype(std::real(T{}))>;
  Real real[rows * cols]{}, imag[rows * cols]{};
  for (std::size_t q = 0; q < k; ++q) {
    AUTOQC_BLAS_UNROLL
    for (std::size_t j = 0; j < cols; ++j) {
      T right = b[op_b == BlasOperation::kNone ? q * ldb + j : j * ldb + q];
      if constexpr (!std::is_arithmetic_v<T> &&
                    op_b == BlasOperation::kAdjoint) {
        right = std::conj(right);
      }
      AUTOQC_BLAS_UNROLL
      for (std::size_t i = 0; i < rows; ++i) {
        T left = a[op_a == BlasOperation::kNone ? i * lda + q : q * lda + i];
        if constexpr (!std::is_arithmetic_v<T> &&
                      op_a == BlasOperation::kAdjoint) {
          left = std::conj(left);
        }
        if constexpr (std::is_arithmetic_v<T>) {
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
  AUTOQC_BLAS_UNROLL
  for (std::size_t i = 0; i < rows; ++i) {
    AUTOQC_BLAS_UNROLL
    for (std::size_t j = 0; j < cols; ++j) {
      const T sum = [&] {
        if constexpr (std::is_arithmetic_v<T>) {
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
      c[i * ldc + j] =
          beta == T{} ? alpha * sum : alpha * sum + beta * c[i * ldc + j];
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
    AUTOQC_BLAS_UNROLL
    for (std::size_t i = 0; i < rows; ++i) {
      const auto left = Batch(
          a[operation == BlasOperation::kNone ? i * lda + q : q * lda + i]);
      sum[i] += left * right;
    }
  }
  AUTOQC_BLAS_UNROLL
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
#undef AUTOQC_BLAS_UNROLL
#undef AUTOQC_BLAS_RESTRICT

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
  constexpr auto limit = as<std::size_t>(std::numeric_limits<int>::max());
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
#if defined(AUTOQC_USE_CBLAS) || defined(AUTOQC_USE_MKL)
  const auto operation = [](BlasOperation op) {
    return op == BlasOperation::kNone        ? CblasNoTrans
           : op == BlasOperation::kTranspose ? CblasTrans
                                             : CblasConjTrans;
  };
  if constexpr (std::is_same_v<T, double>) {
    cblas_dgemm(CblasRowMajor, operation(op_a), operation(op_b), m, n, k, alpha,
                a, lda, b, ldb, beta, c, ldc);
    BlasFinishVendorGemm();
    return true;
  } else if constexpr (std::is_same_v<T, float>) {
    cblas_sgemm(CblasRowMajor, operation(op_a), operation(op_b), m, n, k, alpha,
                a, lda, b, ldb, beta, c, ldc);
    BlasFinishVendorGemm();
    return true;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    // HERK touches a single triangle. A nonzero beta also requires the
    // caller's previous output to be exactly Hermitian.
    if (m == n && m >= 48 && k >= 48 && a == b && lda == ldb &&
        op_a == BlasOperation::kNone && op_b == BlasOperation::kAdjoint &&
        alpha.imag() == 0 && beta.imag() == 0) {
      const auto hermitian = [&] {
        if (beta == T{}) {
          return true;
        }
        for (auto i = 0UZ; i < m; ++i) {
          if (c[i * ldc + i].imag() != 0) {
            return false;
          }
          for (auto j = 0UZ; j < i; ++j) {
            if (c[i * ldc + j] != std::conj(c[j * ldc + i])) {
              return false;
            }
          }
        }
        return true;
      };
      if (hermitian()) {
        cblas_zherk(CblasRowMajor, CblasLower, CblasNoTrans, m, k, alpha.real(),
                    a, lda, beta.real(), c, ldc);
        BlasFinishVendorGemm();
        for (auto i = 0UZ; i < m; ++i) {
          for (auto j = 0UZ; j < i; ++j) {
            c[j * ldc + i] = std::conj(c[i * ldc + j]);
          }
        }
        return true;
      }
    }
    cblas_zgemm(CblasRowMajor, operation(op_a), operation(op_b), m, n, k,
                &alpha, a, lda, b, ldb, &beta, c, ldc);
    BlasFinishVendorGemm();
    return true;
  } else if constexpr (std::is_same_v<T, std::complex<float>>) {
    cblas_cgemm(CblasRowMajor, operation(op_a), operation(op_b), m, n, k,
                &alpha, a, lda, b, ldb, &beta, c, ldc);
    BlasFinishVendorGemm();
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
      as<std::size_t>(std::numeric_limits<int>::max()) / 2;
  if (op_b != BlasOperation::kNone || alpha.imag() != Real{} ||
      beta.imag() != Real{} || n > half_limit || ldb > half_limit ||
      ldc > half_limit) {
    return false;
  }
  return BlasGemm(op_a, op_b, m, 2 * n, k, alpha.real(), a, lda,
                  reinterpret_cast<const Real*>(b), 2 * ldb, beta.real(),
                  reinterpret_cast<Real*>(c), 2 * ldc);
}

// Disjoint contiguous solver vectors. Use the portable loop for small
// vectors, a zero coefficient or dimensions unsupported by the vendor.
template <class T>
  requires(std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>)
bool BlasTryAxpy(std::size_t n, T alpha, const T* x, T* y) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  // Complex AXPY amortizes the call even on short Davidson columns.
  constexpr auto kMinimum = std::is_same_v<T, double> ? 4096UZ : 128UZ;
  if (n >= kMinimum && n <= BlasCapabilities::kIntegerLimit && alpha != T{}) {
    if constexpr (std::is_same_v<T, double>) {
      cblas_daxpy(as<int>(n), alpha, x, 1, y, 1);
    } else {
      cblas_zaxpy(as<int>(n), &alpha, x, 1, y, 1);
    }
    return true;
  }
#else
  (void)n;
  (void)alpha;
  (void)x;
  (void)y;
#endif
  return false;
}

template <class T>
  requires(std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>)
bool BlasDotc(std::size_t n, const T* x, std::ptrdiff_t incx, const T* y,
              std::ptrdiff_t incy, T& result, bool conjugate_first = true) {
  if (!n) {
    result = T{};
    return true;
  }
  if (n == 1) {
    incx = incy = 1;
  }
  constexpr auto kLimit = std::numeric_limits<int>::max();
  if (n > as<std::size_t>(kLimit) || !incx || !incy || incx < -kLimit ||
      incx > kLimit || incy < -kLimit || incy > kLimit) {
    return false;
  }
  for (auto step : {incx, incy}) {
    const auto magnitude = as<std::size_t>(step < 0 ? -step : step);
    if (n - 1 > as<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                    magnitude) {
      return false;
    }
  }
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const auto* px = incx < 0 ? x + as<std::ptrdiff_t>(n - 1) * incx : x;
  const auto* py = incy < 0 ? y + as<std::ptrdiff_t>(n - 1) * incy : y;
  if constexpr (std::is_same_v<T, double>) {
    (void)conjugate_first;
    result = cblas_ddot(static_cast<int>(n), px, static_cast<int>(incx), py,
                        static_cast<int>(incy));
  } else {
    if (conjugate_first) {
      cblas_zdotc_sub(static_cast<int>(n), px, static_cast<int>(incx), py,
                      static_cast<int>(incy), &result);
    } else {
      cblas_zdotu_sub(static_cast<int>(n), px, static_cast<int>(incx), py,
                      static_cast<int>(incy), &result);
    }
  }
#else
  T sum{}, correction{};
  for (std::size_t i = 0; i < n; ++i) {
    T first = x[as<std::ptrdiff_t>(i) * incx];
    if constexpr (!std::is_same_v<T, double>) {
      if (conjugate_first) {
        first = std::conj(first);
      }
    }
    const T value = first * y[as<std::ptrdiff_t>(i) * incy] - correction;
    const T next = sum + value;
    correction = (next - sum) - value;
    sum = next;
  }
  result = sum;
#endif
  return true;
}

// Plan-level selection keeps CPU checks out of individual BlasGemm calls.
#if defined(AUTOQC_RUNTIME_SIMD) || defined(AUTOQC_SIMD_ENTRY)
struct BlasGemmKernels {
  decltype(&BlasGemm<float>) real_float;
  decltype(&BlasGemm<double>) real_double;
  decltype(&BlasGemm<std::complex<float>>) complex_float;
  decltype(&BlasGemm<std::complex<double>>) complex_double;
};
static_assert(std::is_standard_layout_v<BlasGemmKernels> &&
              std::is_trivially_copyable_v<BlasGemmKernels>);
#endif
#if defined(AUTOQC_RUNTIME_SIMD)
const BlasGemmKernels& SelectedBlasGemmKernels() noexcept;
template <class T>
auto BlasRuntimeGemm() {
  if constexpr (std::is_same_v<T, float>) {
    return SelectedBlasGemmKernels().real_float;
  } else if constexpr (std::is_same_v<T, double>) {
    return SelectedBlasGemmKernels().real_double;
  } else if constexpr (std::is_same_v<T, std::complex<float>>) {
    return SelectedBlasGemmKernels().complex_float;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    return SelectedBlasGemmKernels().complex_double;
  } else {
    return &BlasGemm<T>;
  }
}
#endif
#if defined(AUTOQC_SIMD_ENTRY)
extern "C" const BlasGemmKernels* AUTOQC_SIMD_ENTRY() {
  static constexpr BlasGemmKernels kKernels{&BlasGemm<float>, &BlasGemm<double>,
                                            &BlasGemm<std::complex<float>>,
                                            &BlasGemm<std::complex<double>>};
  return &kKernels;
}
#endif

}  // namespace autoqc
#endif  // AUTOQC_BLAS_HPP
