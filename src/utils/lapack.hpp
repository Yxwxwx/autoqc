// LAPACKE provider boundary; least-squares conventions follow wick_qc
// (Apache-2.0; docs/wick_qc.LICENSE). All matrices here are column-major.
#ifndef AUTOQC_LAPACK_HPP
#define AUTOQC_LAPACK_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#if defined(AUTOQC_USE_MKL)
#include <mkl_lapacke.h>
#elif defined(AUTOQC_USE_CBLAS)
#include <lapacke.h>
#endif

namespace autoqc {
template <class T>
concept LapackScalar =
    std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>;
enum class EighDriver : std::uint8_t { kQr, kDivideConquer };
// Provider info remains int; these two values belong to the adapter.
enum class LapackError : std::int16_t {
  kUnavailable = -10000,
  kInvalidWorkspace = -10001
};
struct LapackWorkspaceSize {
  std::size_t scalar = 0, real = 0, integer = 0;
  int info = 0;
};
template <LapackScalar T>
struct LapackWorkspace {
  std::span<T> scalar;
  std::span<double> real;
  std::span<int> integer;
};

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
static_assert(std::is_same_v<lapack_int, int> && sizeof(lapack_int) == 4,
              "autoqc requires LP64 LAPACKE");
// Provider complex types have the documented interleaved double ABI. Keep the
// cast at this C boundary; do not dereference the foreign type in C++ code.
#if defined(AUTOQC_USE_MKL)
using LapackComplex = lapack_complex_double;
#else
using LapackComplex = decltype(lapack_make_complex_double(0., 0.));
#endif
inline LapackComplex* LapackPointer(std::complex<double>* pointer) {
  static_assert(sizeof(LapackComplex) == sizeof(std::complex<double>));
  static_assert(alignof(LapackComplex) <= alignof(std::complex<double>));
  return reinterpret_cast<LapackComplex*>(pointer);
}
#endif

// Raw _work entry points: caller validates dimensions, buffer capacities and
// disjointness. Query mode (-1) only needs one scalar per pointer. No
// high-level LAPACKE allocation or row-major conversion; vendor internal memory
// is external.
template <LapackScalar T>
int LapackEigh(int n, T* a, double* values, T* work, int lwork, double* real) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int lda = std::max(1, n);
  if constexpr (std::is_same_v<T, double>) {
    (void)real;
    return LAPACKE_dsyev_work(LAPACK_COL_MAJOR, 'V', 'L', n, a, lda, values,
                              work, lwork);
  } else {
    return LAPACKE_zheev_work(LAPACK_COL_MAJOR, 'V', 'L', n, LapackPointer(a),
                              lda, values, LapackPointer(work), lwork, real);
  }
#else
  (void)n;
  (void)a;
  (void)values;
  (void)work;
  (void)lwork;
  (void)real;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
template <LapackScalar T>
int LapackEighDivideConquer(int n, T* a, double* values, T* work, int lwork,
                            double* real, int lreal, int* integer,
                            int linteger) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int lda = std::max(1, n);
  if constexpr (std::is_same_v<T, double>) {
    (void)real;
    (void)lreal;
    return LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, 'V', 'L', n, a, lda, values,
                               work, lwork, integer, linteger);
  } else {
    return LAPACKE_zheevd_work(LAPACK_COL_MAJOR, 'V', 'L', n, LapackPointer(a),
                               lda, values, LapackPointer(work), lwork, real,
                               lreal, integer, linteger);
  }
#else
  (void)n;
  (void)a;
  (void)values;
  (void)work;
  (void)lwork;
  (void)real;
  (void)lreal;
  (void)integer;
  (void)linteger;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
template <LapackScalar T>
int LapackSvd(int m, int n, T* a, double* values, T* u, T* vh, T* work,
              int lwork, double* real) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int lda = std::max(1, m), ldvh = std::max(1, std::min(m, n));
  if constexpr (std::is_same_v<T, double>) {
    (void)real;
    return LAPACKE_dgesvd_work(LAPACK_COL_MAJOR, 'S', 'S', m, n, a, lda, values,
                               u, lda, vh, ldvh, work, lwork);
  } else {
    return LAPACKE_zgesvd_work(LAPACK_COL_MAJOR, 'S', 'S', m, n,
                               LapackPointer(a), lda, values, LapackPointer(u),
                               lda, LapackPointer(vh), ldvh,
                               LapackPointer(work), lwork, real);
  }
#else
  (void)m;
  (void)n;
  (void)a;
  (void)values;
  (void)u;
  (void)vh;
  (void)work;
  (void)lwork;
  (void)real;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
template <LapackScalar T>
int LapackSolve(int n, int nrhs, T* a, T* b, int* pivots) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int lda = std::max(1, n);
  int info;
  if constexpr (std::is_same_v<T, double>) {
    info = LAPACKE_dgetrf_work(LAPACK_COL_MAJOR, n, n, a, lda, pivots);
    return info ? info
                : LAPACKE_dgetrs_work(LAPACK_COL_MAJOR, 'N', n, nrhs, a, lda,
                                      pivots, b, lda);
  } else {
    info = LAPACKE_zgetrf_work(LAPACK_COL_MAJOR, n, n, LapackPointer(a), lda,
                               pivots);
    return info ? info
                : LAPACKE_zgetrs_work(LAPACK_COL_MAJOR, 'N', n, nrhs,
                                      LapackPointer(a), lda, pivots,
                                      LapackPointer(b), lda);
  }
#else
  (void)n;
  (void)nrhs;
  (void)a;
  (void)b;
  (void)pivots;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}

inline bool LapackWorkLength(double value) {
  return std::isfinite(value) && value >= 1 &&
         value <= std::numeric_limits<int>::max();
}
template <LapackScalar T>
int LapackQr(int m, int n, T* a, T* tau, T* work, int lwork,
             bool generate_q = false) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int lda = std::max(1, m), k = std::min(m, n);
  if constexpr (std::is_same_v<T, double>) {
    return generate_q ? LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, k, k, a, lda,
                                            tau, work, lwork)
                      : LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, m, n, a, lda, tau,
                                            work, lwork);
  } else {
    return generate_q
               ? LAPACKE_zungqr_work(LAPACK_COL_MAJOR, m, k, k,
                                     LapackPointer(a), lda, LapackPointer(tau),
                                     LapackPointer(work), lwork)
               : LAPACKE_zgeqrf_work(LAPACK_COL_MAJOR, m, n, LapackPointer(a),
                                     lda, LapackPointer(tau),
                                     LapackPointer(work), lwork);
  }
#else
  (void)m;
  (void)n;
  (void)a;
  (void)tau;
  (void)work;
  (void)lwork;
  (void)generate_q;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
template <LapackScalar T>
LapackWorkspaceSize LapackQrWorkspace(std::size_t m, std::size_t n,
                                      bool optimal = true) {
  if (m > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
  }
  if (!m || !n) {
    return {};
  }
  LapackWorkspaceSize size{std::max(std::size_t{1}, n)};
  if (optimal) {
    for (bool generate : {false, true}) {
      T a{}, tau{}, work{};
      size.info = LapackQr(static_cast<int>(m), static_cast<int>(n), &a, &tau,
                           &work, -1, generate);
      if (size.info) {
        return size;
      }
      if (!LapackWorkLength(std::real(work))) {
        return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
      }
      size.scalar = std::max(
          size.scalar, static_cast<std::size_t>(std::ceil(std::real(work))));
    }
  }
  return size;
}
template <LapackScalar T>
int LapackCholesky(int n, T* a) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  if constexpr (std::is_same_v<T, double>) {
    return LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'L', n, a, std::max(1, n));
  } else {
    return LAPACKE_zpotrf_work(LAPACK_COL_MAJOR, 'L', n, LapackPointer(a),
                               std::max(1, n));
  }
#else
  (void)n;
  (void)a;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
// A is lower triangular; adjoint=true solves L^H X=B, otherwise L X=B.
template <LapackScalar T>
int LapackTriangularSolve(int n, int nrhs, T* a, T* b, bool adjoint = false) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  if constexpr (std::is_same_v<T, double>) {
    return LAPACKE_dtrtrs_work(LAPACK_COL_MAJOR, 'L', adjoint ? 'T' : 'N', 'N',
                               n, nrhs, a, std::max(1, n), b, std::max(1, n));
  } else {
    return LAPACKE_ztrtrs_work(LAPACK_COL_MAJOR, 'L', adjoint ? 'C' : 'N', 'N',
                               n, nrhs, LapackPointer(a), std::max(1, n),
                               LapackPointer(b), std::max(1, n));
  }
#else
  (void)n;
  (void)nrhs;
  (void)a;
  (void)b;
  (void)adjoint;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}
template <LapackScalar T>
LapackWorkspaceSize LapackEighWorkspace(std::size_t n, bool optimal = true,
                                        EighDriver driver = EighDriver::kQr) {
  if (driver > EighDriver::kDivideConquer ||
      n > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3) {
    return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
  }
  if (!n) {
    return {};
  }
  LapackWorkspaceSize size{
      std::is_same_v<T, double> ? std::max(std::size_t{1}, 3 * n - 1)
                                : std::max(std::size_t{1}, 2 * n - 1),
      std::is_same_v<T, double> ? 0 : std::max(std::size_t{1}, 3 * n - 2)};
  if (driver == EighDriver::kDivideConquer) {
    const double order = static_cast<double>(n);
    const double scalar = n == 1 ? 1
                          : std::is_same_v<T, double>
                              ? 1 + 6 * order + 2 * order * order
                              : 2 * order + order * order;
    const double real = n == 1 ? 1 : 1 + 5 * order + 2 * order * order;
    const double integer = n == 1 ? 1 : 3 + 5 * order;
    if (!LapackWorkLength(scalar) || !LapackWorkLength(integer) ||
        (!std::is_same_v<T, double> && !LapackWorkLength(real))) {
      return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
    }
    size = {static_cast<std::size_t>(scalar),
            std::is_same_v<T, double> ? 0 : static_cast<std::size_t>(real),
            static_cast<std::size_t>(integer)};
  }
  if (optimal) {
    T a{}, work{};
    double values{}, real{};
    int integer{};
    size.info =
        driver == EighDriver::kQr
            ? LapackEigh(static_cast<int>(n), &a, &values, &work, -1, &real)
            : LapackEighDivideConquer(static_cast<int>(n), &a, &values, &work,
                                      -1, &real, -1, &integer, -1);
    if (size.info) {
      return size;
    }
    if (!LapackWorkLength(std::real(work)) ||
        (driver == EighDriver::kDivideConquer &&
         (integer < 1 ||
          (!std::is_same_v<T, double> && !LapackWorkLength(real))))) {
      return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
    }
    size.scalar =
        std::max(size.scalar, std::size_t(std::ceil(std::real(work))));
    if (driver == EighDriver::kDivideConquer) {
      size.integer = std::max(size.integer, static_cast<std::size_t>(integer));
      if constexpr (!std::is_same_v<T, double>) {
        size.real =
            std::max(size.real, static_cast<std::size_t>(std::ceil(real)));
      }
    }
  }
  return size;
}
template <LapackScalar T>
LapackWorkspaceSize LapackSvdWorkspace(std::size_t m, std::size_t n,
                                       bool optimal = true) {
  if (m > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
  }
  const auto r = std::min(m, n);
  if (!r) {
    return {};
  }
  const double rank = static_cast<double>(r);
  const double longest = static_cast<double>(std::max(m, n));
  const double minimum = std::is_same_v<T, double>
                             ? std::max(3. * rank + longest, 5. * rank)
                             : 2. * rank + longest;
  if (!LapackWorkLength(minimum) ||
      5. * rank > std::numeric_limits<int>::max()) {
    return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
  }
  LapackWorkspaceSize size{static_cast<std::size_t>(minimum),
                           std::is_same_v<T, double> ? 0 : 5 * r};
  if (optimal) {
    T a{}, u{}, vh{}, work{};
    double values{}, real{};
    size.info = LapackSvd(static_cast<int>(m), static_cast<int>(n), &a, &values,
                          &u, &vh, &work, -1, &real);
    if (!size.info && !LapackWorkLength(std::real(work))) {
      size.info = std::to_underlying(LapackError::kInvalidWorkspace);
    }
    if (!size.info) {
      size.scalar =
          std::max(size.scalar, std::size_t(std::ceil(std::real(work))));
    }
  }
  return size;
}

// General complex non-Hermitian eigensystem A * vr = vr * diag(w) and
// vl^H * A = diag(w) * vl^H (used for small Bloch effective Hamiltonians).
inline int LapackZgeev(int n, std::complex<double>* a, std::complex<double>* w,
                       std::complex<double>* vl, std::complex<double>* vr,
                       std::complex<double>* work, int lwork, double* rwork) {
#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  const int ld = std::max(1, n);
  return LAPACKE_zgeev_work(
      LAPACK_COL_MAJOR, vl ? 'V' : 'N', vr ? 'V' : 'N', n, LapackPointer(a), ld,
      LapackPointer(w), vl ? LapackPointer(vl) : nullptr, ld,
      vr ? LapackPointer(vr) : nullptr, ld, LapackPointer(work), lwork, rwork);
#else
  (void)n;
  (void)a;
  (void)w;
  (void)vl;
  (void)vr;
  (void)work;
  (void)lwork;
  (void)rwork;
  return std::to_underlying(LapackError::kUnavailable);
#endif
}

inline LapackWorkspaceSize LapackZgeevWorkspace(std::size_t n,
                                                bool left_vectors = true,
                                                bool right_vectors = true,
                                                bool optimal = true) {
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2) {
    return {0, 0, 0, std::to_underlying(LapackError::kInvalidWorkspace)};
  }
  if (!n) {
    return {};
  }
  LapackWorkspaceSize size{std::max(std::size_t{1}, 2 * n), 2 * n, 0, 0};
  if (optimal) {
    std::complex<double> a{}, w{}, vl{}, vr{}, work{};
    double rwork{};
    size.info = LapackZgeev(static_cast<int>(n), &a, &w,
                            left_vectors ? &vl : nullptr,
                            right_vectors ? &vr : nullptr, &work, -1, &rwork);
    if (!size.info && !LapackWorkLength(std::real(work))) {
      size.info = std::to_underlying(LapackError::kInvalidWorkspace);
    }
    if (!size.info) {
      size.scalar =
          std::max(size.scalar, std::size_t(std::ceil(std::real(work))));
    }
  }
  return size;
}
}  // namespace autoqc
#endif  // AUTOQC_LAPACK_HPP
