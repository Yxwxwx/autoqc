#include "kernels.hpp"

#if defined(MDGINT_MKL_JIT)
#include <atomic>
#endif
#if defined(MDGINT_USE_MKL)
#include <mkl_cblas.h>
#include <mkl_types.h>
static_assert(sizeof(MKL_INT) == sizeof(int), "mdgint requires LP64 MKL");
#elif defined(MDGINT_USE_OPENBLAS)
#include <cblas.h>
static_assert(sizeof(blasint) == sizeof(int), "mdgint requires LP64 OpenBLAS");
#endif
#if defined(MDGINT_USE_OPENBLAS) && (defined(__i386__) || defined(__x86_64__))
#include <immintrin.h>
#endif

namespace mdgint {
#if defined(MDGINT_USE_MKL) && defined(MDGINT_MKL_JIT)
static std::atomic<std::size_t> jit_kernels{0};
#endif

BlasGemmKernel::BlasGemmKernel(BlasOperation op_a, BlasOperation op_b,
                               std::size_t m, std::size_t n, std::size_t k,
                               double alpha, std::size_t lda, std::size_t ldb,
                               double beta, std::size_t ldc) noexcept {
  if (!Enabled()) {
    return;
  }
  const auto valid = [](BlasOperation op) {
    return op == BlasOperation::kNone || op == BlasOperation::kTranspose ||
           op == BlasOperation::kAdjoint;
  };
  constexpr auto limit =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!valid(op_a) || !valid(op_b) || !m || !n || !k || m > kWorkLimit ||
      n > kWorkLimit / m || k > kWorkLimit / (m * n) || lda > limit ||
      ldb > limit || ldc > limit ||
      lda < (op_a == BlasOperation::kNone ? k : m) ||
      ldb < (op_b == BlasOperation::kNone ? n : k) || ldc < n ||
      !std::isfinite(alpha) || !std::isfinite(beta)) {
    return;
  }
  const auto fits = [](std::size_t rows, std::size_t cols, std::size_t stride) {
    return rows - 1 <=
           (std::numeric_limits<std::size_t>::max() / sizeof(double) - cols) /
               stride;
  };
  if (!fits(op_a == BlasOperation::kNone ? m : k,
            op_a == BlasOperation::kNone ? k : m, lda) ||
      !fits(op_b == BlasOperation::kNone ? k : n,
            op_b == BlasOperation::kNone ? n : k, ldb) ||
      !fits(m, n, ldc)) {
    return;
  }
#if defined(MDGINT_USE_MKL) && defined(MDGINT_MKL_JIT)
  auto count = jit_kernels.load(std::memory_order_relaxed);
  do {
    if (count >= kKernelLimit) {
      return;
    }
  } while (!jit_kernels.compare_exchange_weak(count, count + 1,
                                              std::memory_order_relaxed));
  void* handle = nullptr;
  // Real adjoint equals transpose; MKL2025 JIT rejects MKL_CONJTRANS.
  const auto status = mkl_jit_create_dgemm(
      &handle, MKL_ROW_MAJOR,
      op_a == BlasOperation::kNone ? MKL_NOTRANS : MKL_TRANS,
      op_b == BlasOperation::kNone ? MKL_NOTRANS : MKL_TRANS,
      static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), alpha,
      static_cast<int>(lda), static_cast<int>(ldb), beta,
      static_cast<int>(ldc));
  if (status == MKL_JIT_SUCCESS) {
    compute_ = mkl_jit_get_dgemm_ptr(handle);
    if (compute_) {
      handle_ = handle;
      return;
    }
  }
  // NO_JIT still owns a valid handle; the ordinary adapter is our fallback.
  if (status != MKL_JIT_ERROR && handle) {
    (void)mkl_jit_destroy(handle);
  }
  jit_kernels.fetch_sub(1, std::memory_order_relaxed);
#endif
}

BlasGemmKernel::~BlasGemmKernel() {
#if defined(MDGINT_USE_MKL) && defined(MDGINT_MKL_JIT)
  if (handle_) {
    (void)mkl_jit_destroy(handle_);
    jit_kernels.fetch_sub(1, std::memory_order_relaxed);
  }
#endif
}
bool BlasGemmKernel::Enabled() noexcept {
#if defined(MDGINT_USE_MKL) && defined(MDGINT_MKL_JIT)
  return true;
#else
  return false;
#endif
}
std::size_t BlasGemmKernel::ActiveKernels() noexcept {
#if defined(MDGINT_USE_MKL) && defined(MDGINT_MKL_JIT)
  return jit_kernels.load(std::memory_order_relaxed);
#else
  return 0;
#endif
}

#if !defined(MDGINT_NATIVE_BLAS)
#if defined(MDGINT_USE_OPENBLAS) &&               \
    (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__clang__) || defined(__GNUC__))
// A separate ABI call prevents clearing any caller-live AVX values.
__attribute__((target("avx"), noinline)) inline void BlasClearUpperRegisters() {
  _mm256_zeroupper();
}
#endif
inline void BlasFinishVendorGemm() noexcept {
#if defined(MDGINT_USE_OPENBLAS) &&               \
    (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__clang__) || defined(__GNUC__))
  // Some OpenBLAS kernels leave upper registers dirty, slowing later SSE code.
  // This reads cached CPU/OS support; it does not execute CPUID per product.
  if (__builtin_cpu_supports("avx")) {
    BlasClearUpperRegisters();
  }
#endif
}

static CBLAS_TRANSPOSE VendorOperation(BlasOperation op) {
  return op == BlasOperation::kNone
             ? CblasNoTrans
             : (op == BlasOperation::kTranspose ? CblasTrans : CblasConjTrans);
}
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, float alpha, const float* a,
                std::size_t lda, const float* b, std::size_t ldb, float beta,
                float* c, std::size_t ldc) {
  cblas_sgemm(CblasRowMajor, VendorOperation(op_a), VendorOperation(op_b),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              alpha, a, static_cast<int>(lda), b, static_cast<int>(ldb), beta,
              c, static_cast<int>(ldc));
  BlasFinishVendorGemm();
}
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, double alpha, const double* a,
                std::size_t lda, const double* b, std::size_t ldb, double beta,
                double* c, std::size_t ldc) {
  cblas_dgemm(CblasRowMajor, VendorOperation(op_a), VendorOperation(op_b),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              alpha, a, static_cast<int>(lda), b, static_cast<int>(ldb), beta,
              c, static_cast<int>(ldc));
  BlasFinishVendorGemm();
}
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, std::complex<float> alpha,
                const std::complex<float>* a, std::size_t lda,
                const std::complex<float>* b, std::size_t ldb,
                std::complex<float> beta, std::complex<float>* c,
                std::size_t ldc) {
  cblas_cgemm(CblasRowMajor, VendorOperation(op_a), VendorOperation(op_b),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              &alpha, a, static_cast<int>(lda), b, static_cast<int>(ldb), &beta,
              c, static_cast<int>(ldc));
  BlasFinishVendorGemm();
}
void VendorGemm(BlasOperation op_a, BlasOperation op_b, std::size_t m,
                std::size_t n, std::size_t k, std::complex<double> alpha,
                const std::complex<double>* a, std::size_t lda,
                const std::complex<double>* b, std::size_t ldb,
                std::complex<double> beta, std::complex<double>* c,
                std::size_t ldc) {
  cblas_zgemm(CblasRowMajor, VendorOperation(op_a), VendorOperation(op_b),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              &alpha, a, static_cast<int>(lda), b, static_cast<int>(ldb), &beta,
              c, static_cast<int>(ldc));
  BlasFinishVendorGemm();
}
#endif
}  // namespace mdgint
