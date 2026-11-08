#include "kernels.hpp"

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

#if !defined(MDGINT_NATIVE_BLAS)
namespace mdgint {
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
}  // namespace mdgint
#endif
