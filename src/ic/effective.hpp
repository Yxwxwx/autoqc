#ifndef AUTOQC_IC_EFFECTIVE_HPP
#define AUTOQC_IC_EFFECTIVE_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class ICEffectiveMode : std::uint8_t {
  kHermitian = 0,     // Van Vleck / symmetric 1/2 (H_eff + H_eff†)
  kNonHermitian = 1,  // Bloch raw H_eff with left/right eigensystem
};

struct ICEffectiveOptions {
  ICEffectiveMode mode = ICEffectiveMode::kHermitian;
  double imaginary_warning_tolerance = 1e-10;
  double imaginary_failure_tolerance = 1e-6;
  // Absolute overlap defect and relative eigenpair residual limit.
  double biorthogonality_tolerance = 1e-8;

  void Validate() const {
    ArrayRequire(mode <= ICEffectiveMode::kNonHermitian,
                 ArrayErrorCode::kLayout);
    for (double v : {imaginary_warning_tolerance, imaginary_failure_tolerance,
                     biorthogonality_tolerance}) {
      ArrayRequire(std::isfinite(v) && v >= 0., ArrayErrorCode::kNumeric);
    }
  }
};

struct ICEffectiveReport {
  std::size_t dimension = 0;
  double non_hermiticity_norm = 0.;
  double max_imaginary_eigenvalue = 0.;
  double biorthogonality_defect = 0.;
  double right_residual = 0.;
  double left_residual = 0.;
  bool imaginary_warning = false;
};

// Solve an N_model x N_model effective Hamiltonian in either Hermitian
// (1/2 (H + H†)) or general non-Hermitian Bloch form.
// In Hermitian mode, eigenvalues are exact real ascending values and
// left_vectors == right_vectors == unitary eigenvectors U.
// In NonHermitian mode, complex eigenvalues are sorted by real part ascending,
// energies = Re(eigenvalues), and (left_vectors, right_vectors) are scaled to
// satisfy L† R = I. An invalid eigensystem is rejected before writing outputs.
template <LapackScalar T>
ICEffectiveReport SolveEffectiveHamiltonianInto(
    NDArray<const T, 2> heff_raw, NDArray<double, 1> energies,
    NDArray<std::complex<double>, 1> complex_eigenvalues,
    NDArray<T, 2> hermitian_vectors,
    NDArray<std::complex<double>, 2> left_vectors,
    NDArray<std::complex<double>, 2> right_vectors, Allocator allocator,
    const ICEffectiveOptions& options = {}) {
  options.Validate();
  const auto n = heff_raw.shape()[0];
  ArrayRequire(heff_raw.shape()[1] == n && energies.Size() == n,
               ArrayErrorCode::kShape);
  ICEffectiveReport report{};
  report.dimension = n;
  if (n == 0) {
    return report;
  }

  ArrayRequire(
      complex_eigenvalues.Size() == 0 || complex_eigenvalues.Size() == n,
      ArrayErrorCode::kShape);
  for (const auto shape : {hermitian_vectors.shape(), left_vectors.shape(),
                           right_vectors.shape()}) {
    ArrayRequire(
        shape[0] == 0 || shape[1] == 0 || (shape[0] == n && shape[1] == n),
        ArrayErrorCode::kShape);
  }
  ArrayCheckOutput(energies, heff_raw);
  ArrayCheckOutput(complex_eigenvalues, heff_raw, energies);
  ArrayCheckOutput(hermitian_vectors, heff_raw, energies, complex_eigenvalues);
  ArrayCheckOutput(left_vectors, heff_raw, energies, complex_eigenvalues,
                   hermitian_vectors);
  ArrayCheckOutput(right_vectors, heff_raw, energies, complex_eigenvalues,
                   hermitian_vectors, left_vectors);
  // Measure Frobenius norm of anti-Hermitian part ||H - H†||_F.
  double anti_sq = 0.;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const T a = heff_raw.At({i, j});
      const T b = heff_raw.At({j, i});
      ArrayRequire(SolverFinite(a) && SolverFinite(b),
                   ArrayErrorCode::kNumeric);
      const T diff = a - ArrayConjugate(b);
      anti_sq += std::norm(diff);
    }
  }
  report.non_hermiticity_norm = std::sqrt(anti_sq);

  if (options.mode == ICEffectiveMode::kHermitian) {
    auto [values, vectors] =
        HermitianPartEigenpairs(heff_raw, allocator, allocator);
    const NDArray<const T, 2> vecs(vectors.Span(), {n, n});
    // Residual ||sym * vecs - vecs * diag(E)||_F.
    double res_sq = 0.;
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t i = 0; i < n; ++i) {
        T hv{};
        for (std::size_t k = 0; k < n; ++k) {
          hv += T{.5} *
                (heff_raw.At({i, k}) + ArrayConjugate(heff_raw.At({k, i}))) *
                vecs.At({k, j});
        }
        res_sq += std::norm(hv - T(values.Data()[j]) * vecs.At({i, j}));
      }
    }
    report.right_residual = report.left_residual = std::sqrt(res_sq);
    CopyInto(NDArray<const double, 1>(values.Span(), {n}), energies);
    if (hermitian_vectors.Size()) {
      CopyInto(vecs, hermitian_vectors);
    }
    if (complex_eigenvalues.Size()) {
      for (std::size_t i = 0; i < n; ++i) {
        complex_eigenvalues.At({i}) = {energies.At({i}), 0.};
      }
    }
    for (auto out : {left_vectors, right_vectors}) {
      if (out.Size()) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            out.At({i, j}) = std::complex<double>(vecs.At({i, j}));
          }
        }
      }
    }
    return report;
  }

  // Non-Hermitian Bloch mode via LapackZgeev.
  using Z = std::complex<double>;
  const auto nn = ArrayMultiply(n, n);
  const auto ws = LapackZgeevWorkspace(n, true, true, true);
  ArrayRequire(ws.info == 0, ArrayErrorCode::kBackend);
  auto a_buf = AllocateSolverBuffer<Z>(allocator, nn);
  auto vl_buf = AllocateSolverBuffer<Z>(allocator, nn);
  auto vr_buf = AllocateSolverBuffer<Z>(allocator, nn);
  auto w_buf = AllocateSolverBuffer<Z>(allocator, n);
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      a_buf.Data()[i + j * n] = Z(heff_raw.At({i, j}));
    }
  }
  auto work = AllocateSolverBuffer<Z>(allocator, ws.scalar);
  auto rwork = AllocateSolverBuffer<double>(allocator, ws.real);
  const int info = LapackZgeev(static_cast<int>(n), a_buf.Data(), w_buf.Data(),
                               vl_buf.Data(), vr_buf.Data(), work.Data(),
                               static_cast<int>(work.Size()), rwork.Data());
  ArrayRequire(info == 0, ArrayErrorCode::kBackend);

  // Sort eigenvalues by ascending real part (tie-break by imaginary part).
  auto order = AllocateSolverBuffer<std::size_t>(allocator, n);
  for (std::size_t i = 0; i < n; ++i) {
    ArrayRequire(SolverFinite(w_buf.Data()[i]), ArrayErrorCode::kNumeric);
    order.Data()[i] = i;
  }
  std::ranges::sort(order.Span(), [&](std::size_t a, std::size_t b) {
    const auto wa = w_buf.Data()[a], wb = w_buf.Data()[b];
    return wa.real() != wb.real() ? wa.real() < wb.real()
                                  : wa.imag() < wb.imag();
  });

  auto vl_sorted = AllocateSolverBuffer<Z>(allocator, nn);
  auto vr_sorted = AllocateSolverBuffer<Z>(allocator, nn);
  const NDArray<Z, 2> vl(vl_sorted.Span(), {n, n});
  const NDArray<Z, 2> vr(vr_sorted.Span(), {n, n});
  for (std::size_t k = 0; k < n; ++k) {
    const auto src = order.Data()[k];
    const Z eig = w_buf.Data()[src];
    report.max_imaginary_eigenvalue =
        std::max(report.max_imaginary_eigenvalue, std::abs(eig.imag()));
    for (std::size_t i = 0; i < n; ++i) {
      vl.At({i, k}) = vl_buf.Data()[i + src * n];
      vr.At({i, k}) = vr_buf.Data()[i + src * n];
    }
  }
  report.imaginary_warning =
      report.max_imaginary_eigenvalue > options.imaginary_warning_tolerance;
  ArrayRequire(
      report.max_imaginary_eigenvalue <= options.imaginary_failure_tolerance,
      ArrayErrorCode::kNumeric);

  // G X = L† gives X R = I. Reuse the raw LAPACK outputs for the
  // column-major solve after sorting, then publish X† as the left vectors.
  const NDArray<Z, 2> gram(a_buf.Span(), {n, n});
  MatmulInto(vl.Adjoint(), vr.AsConst(), gram);
  const auto g = ArrayColumnMatrix(vr_buf.Span(), n, n);
  const auto x = ArrayColumnMatrix(vl_buf.Span(), n, n);
  CopyInto(gram.AsConst(), g);
  CopyInto(vl.Adjoint(), x);
  auto pivots = AllocateSolverBuffer<int>(allocator, n);
  ArrayRequire(LapackSolve(as<int>(n), as<int>(n), g.data(), x.data(),
                           pivots.Data()) == 0,
               ArrayErrorCode::kNumeric);
  CopyInto(x.Adjoint(), vl);

  // Measure biorthogonality defect ||vl† * vr - I||_max and left/right
  // residuals.
  MatmulInto(vl.Adjoint(), vr.AsConst(), gram);
  double bio_defect = 0.;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double defect = std::abs(gram.At({i, j}) - (i == j ? Z{1.} : Z{}));
      ArrayRequire(defect <= options.biorthogonality_tolerance,
                   ArrayErrorCode::kNumeric);
      bio_defect = std::max(bio_defect, defect);
    }
  }
  report.biorthogonality_defect = bio_defect;

  double r_res_sq = 0., l_res_sq = 0.;
  for (std::size_t k = 0; k < n; ++k) {
    const Z eig = w_buf.Data()[order.Data()[k]];
    for (std::size_t i = 0; i < n; ++i) {
      Z hv{}, vha{};
      for (std::size_t j = 0; j < n; ++j) {
        hv += Z(heff_raw.At({i, j})) * vr.At({j, k});
        vha += std::conj(vl.At({j, k})) * Z(heff_raw.At({j, i}));
      }
      r_res_sq += std::norm(hv - eig * vr.At({i, k}));
      l_res_sq += std::norm(vha - eig * std::conj(vl.At({i, k})));
    }
  }
  report.right_residual = std::sqrt(r_res_sq);
  report.left_residual = std::sqrt(l_res_sq);
  const double residual_limit =
      options.biorthogonality_tolerance * Norm(heff_raw);
  ArrayRequire(std::isfinite(residual_limit) &&
                   report.right_residual <= residual_limit &&
                   report.left_residual <= residual_limit,
               ArrayErrorCode::kNumeric);

  for (std::size_t k = 0; k < n; ++k) {
    const Z eig = w_buf.Data()[order.Data()[k]];
    energies.At({k}) = eig.real();
    if (complex_eigenvalues.Size()) {
      complex_eigenvalues.At({k}) = eig;
    }
  }
  if (left_vectors.Size()) {
    CopyInto(vl.AsConst(), left_vectors);
  }
  if (right_vectors.Size()) {
    CopyInto(vr.AsConst(), right_vectors);
  }
  if (hermitian_vectors.Size()) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if constexpr (std::is_same_v<T, double>) {
          hermitian_vectors.At({i, j}) = vr.At({i, j}).real();
        } else {
          hermitian_vectors.At({i, j}) = vr.At({i, j});
        }
      }
    }
  }
  return report;
}

// Both perturbation theories keep mixed and reference-state energies in the
// same root order. The caller chooses Hermitian or Bloch diagonalization.
template <LapackScalar T, class Result>
void ICFinalizePT2(Result& res, ICEffectiveOptions options, Allocator allocator,
                   double* solve_seconds = nullptr) {
  using Z = std::complex<double>;
  const auto n = res.n_states, nn = ArrayMultiply(n, n);
  ArrayRequire(n && res.ref_energies.Size() == n && res.h_eff.Size() == nn,
               ArrayErrorCode::kShape);
  options.Validate();
  res.total_energies = AllocateSolverBuffer<double>(allocator, n);
  res.corr_energies = AllocateSolverBuffer<double>(allocator, n);
  res.complex_eigenvalues = AllocateSolverBuffer<Z>(allocator, n);
  res.mixing_vectors = AllocateSolverBuffer<T>(allocator, nn);
  res.left_vectors = AllocateSolverBuffer<Z>(allocator, nn);
  res.right_vectors = AllocateSolverBuffer<Z>(allocator, nn);
  {
    const SolverTimingScope timing(solve_seconds);
    res.effective_report = SolveEffectiveHamiltonianInto<T>(
        NDArray<const T, 2>(res.h_eff.Span(), {n, n}),
        NDArray<double, 1>(res.total_energies.Span(), {n}),
        NDArray<Z, 1>(res.complex_eigenvalues.Span(), {n}),
        NDArray<T, 2>(res.mixing_vectors.Span(), {n, n}),
        NDArray<Z, 2>(res.left_vectors.Span(), {n, n}),
        NDArray<Z, 2>(res.right_vectors.Span(), {n, n}), allocator, options);
  }
  for (auto i = 0UZ; i < n; ++i) {
    res.corr_energies.Data()[i] =
        res.total_energies.Data()[i] - res.ref_energies.Data()[i];
  }
  res.e_ref = res.ref_energies.Data()[0];
  res.e_total = res.total_energies.Data()[0];
  res.e_corr = res.corr_energies.Data()[0];
}

}  // namespace autoqc
#endif  // AUTOQC_IC_EFFECTIVE_HPP
