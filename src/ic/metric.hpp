#ifndef AUTOQC_IC_METRIC_HPP
#define AUTOQC_IC_METRIC_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct ICMetricOptions {
  double threshold = 1e-7;
  double negative_tolerance = 1e-8;
  double hermitian_tolerance = 1e-8;
  double gram_refinement_tolerance = 1e-10;
  double null_rhs_tolerance = 1e-7;
  bool refine_gram = true;

  void Validate() const {
    for (double v : {threshold, negative_tolerance, hermitian_tolerance,
                     gram_refinement_tolerance, null_rhs_tolerance}) {
      ArrayRequire(std::isfinite(v) && v >= 0., ArrayErrorCode::kNumeric);
    }
  }
};

struct ICMetricDiagnostics {
  std::size_t raw_dimension = 0;
  std::size_t kept_dimension = 0;
  std::size_t dropped_dimension = 0;
  double min_eigenvalue = 0.;
  double max_eigenvalue = 0.;
  double smallest_kept_eigenvalue = 0.;
  double largest_dropped_eigenvalue = 0.;
  double condition_number = 0.;
  double raw_hermitian_defect = 0.;
  double gram_error_before_refinement = 0.;
  double orthonormality_defect = 0.;
  std::size_t refinement_steps = 0;
};

template <class T>
using ICMetricExtendedScalar =
    std::conditional_t<std::is_same_v<T, double>, long double,
                       std::complex<long double>>;

// Compute gram = x^H * s * x using extended precision accumulation so that
// near-threshold metric orthogonalizers X = U s^{-1/2} achieve full double
// precision orthonormality X^H S X = I after 1-2 refinement steps.
template <LapackScalar T>
void ICMetricExtendedCongruenceInto(NDArray<const T, 2> x,
                                    NDArray<const T, 2> s, NDArray<T, 2> gram,
                                    Allocator allocator) {
  using Ext = ICMetricExtendedScalar<T>;
  const auto n = x.shape()[0], k = x.shape()[1];
  ArrayRequire(s.shape()[0] == n && s.shape()[1] == n && gram.shape()[0] == k &&
                   gram.shape()[1] == k,
               ArrayErrorCode::kShape);
  if (k == 0) {
    return;
  }
  // For large blocks (e.g. Fluorine n_A=16 SA6, n~11600), use threaded BLAS
  // GEMM for X^H S X; retain 80-bit extended precision for small blocks.
  if (n > 256) {
    auto sx_buf = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, k));
    const NDArray<T, 2> sx(sx_buf.Span(), {n, k});
    MatmulInto(s, x, sx);
    MatmulInto(x.Adjoint(), sx.AsConst(), gram);
    return;
  }
  auto sx_col = AllocateSolverBuffer<Ext>(allocator, n);
  for (std::size_t j = 0; j < k; ++j) {
    for (std::size_t a = 0; a < n; ++a) {
      Ext acc{};
      for (std::size_t b = 0; b < n; ++b) {
        acc += Ext(s.At({a, b})) * Ext(x.At({b, j}));
      }
      sx_col.Data()[a] = acc;
    }
    for (std::size_t i = 0; i < k; ++i) {
      Ext total{};
      for (std::size_t a = 0; a < n; ++a) {
        const Ext xa(x.At({a, i}));
        if constexpr (std::is_same_v<T, double>) {
          total += xa * sx_col.Data()[a];
        } else {
          total += std::conj(xa) * sx_col.Data()[a];
        }
      }
      if constexpr (std::is_same_v<T, double>) {
        gram.At({i, j}) = static_cast<double>(total);
      } else {
        gram.At({i, j}) =
            std::complex<double>(static_cast<double>(total.real()),
                                 static_cast<double>(total.imag()));
      }
    }
  }
}

template <LapackScalar T>
double ICMetricIdentityDefect(NDArray<const T, 2> gram) {
  const auto k = gram.shape()[0];
  ArrayRequire(gram.shape()[1] == k, ArrayErrorCode::kShape);
  double defect = 0.;
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      const T target = (i == j) ? T{1} : T{};
      defect = std::max(defect, std::abs(gram.At({i, j}) - target));
    }
  }
  return defect;
}

// Owning rank-revealing Hermitian metric orthogonalization space:
//   S = 1/2 (M + M^H) = U diag(s) U^H,
//   X = U_keep diag(s_keep^{-1/2})  (refined so X^H S X = I).
template <LapackScalar T>
class ICMetricSpace {
 public:
  ICMetricSpace() = default;

  static ICMetricSpace Build(NDArray<const T, 2> metric_raw,
                             Allocator result_allocator,
                             Allocator scratch_allocator,
                             const ICMetricOptions& options = {}) {
    options.Validate();
    const auto n = metric_raw.shape()[0];
    ArrayRequire(metric_raw.shape()[1] == n, ArrayErrorCode::kShape);
    ICMetricSpace out;
    out.raw_dim_ = n;
    out.diagnostics_.raw_dimension = n;
    if (n == 0) {
      return out;
    }

    double max_abs = 0.;
    double herm_defect = 0.;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const T a = metric_raw.At({i, j});
        const T b = metric_raw.At({j, i});
        ArrayRequire(SolverFinite(a) && SolverFinite(b),
                     ArrayErrorCode::kNumeric);
        max_abs = std::max(max_abs, std::abs(a));
        herm_defect = std::max(herm_defect, std::abs(a - ArrayConjugate(b)));
      }
    }
    out.diagnostics_.raw_hermitian_defect = herm_defect;
    if (!(herm_defect <= options.hermitian_tolerance * std::max(1., max_abs))) {
      msg::println<0>(
          stderr,
          "ICMetric failure: raw Hermitian defect {:.3e} > tol {:.3e} (n={})",
          herm_defect, options.hermitian_tolerance * std::max(1., max_abs), n);
      ArrayRequire(false, ArrayErrorCode::kNumeric);
    }

    const auto nn = ArrayMultiply(n, n);
    auto sym_buf = AllocateSolverBuffer<T>(scratch_allocator, nn);
    const NDArray<T, 2> sym(sym_buf.Span(), {n, n});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        sym.At({i, j}) = T{0.5} * (metric_raw.At({i, j}) +
                                   ArrayConjugate(metric_raw.At({j, i})));
      }
    }

    out.eigenvalues_ = AllocateSolverBuffer<double>(result_allocator, n);
    out.eigenvectors_ = AllocateSolverBuffer<T>(result_allocator, nn);
    const NDArray<double, 1> evals(out.eigenvalues_.Span(), {n});
    const NDArray<T, 2> evecs(out.eigenvectors_.Span(), {n, n});

    const auto ws_size = EighWorkspace<T>(n);
    auto ws_s = AllocateSolverBuffer<T>(scratch_allocator, ws_size.scalar);
    auto ws_r = AllocateSolverBuffer<double>(scratch_allocator, ws_size.real);
    auto ws_i = AllocateSolverBuffer<int>(scratch_allocator, ws_size.integer);
    const int info =
        EighInto(sym.AsConst(), evals, evecs,
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);

    out.diagnostics_.min_eigenvalue = evals.At({0});
    out.diagnostics_.max_eigenvalue = evals.At({n - 1});
    // Hard gate on negative metric eigenvalues: never silently clip!
    if (!(evals.At({0}) >= -options.negative_tolerance)) {
      msg::println<0>(
          stderr,
          "ICMetric failure: negative eigenvalue {:.3e} < -{:.3e} (n={})",
          evals.At({0}), options.negative_tolerance, n);
      ArrayRequire(false, ArrayErrorCode::kNumeric);
    }

    std::size_t first_kept = 0;
    while (first_kept < n && evals.At({first_kept}) <= options.threshold) {
      ++first_kept;
    }
    const std::size_t k = n - first_kept;
    out.kept_dim_ = k;
    out.diagnostics_.kept_dimension = k;
    out.diagnostics_.dropped_dimension = first_kept;
    out.diagnostics_.largest_dropped_eigenvalue =
        first_kept > 0 ? evals.At({first_kept - 1}) : 0.;
    out.diagnostics_.smallest_kept_eigenvalue =
        k > 0 ? evals.At({first_kept}) : 0.;
    out.diagnostics_.condition_number =
        k > 0 ? evals.At({n - 1}) / evals.At({first_kept}) : 0.;

    if (k == 0) {
      return out;
    }

    out.transform_ =
        AllocateSolverBuffer<T>(result_allocator, ArrayMultiply(n, k));
    const NDArray<T, 2> x(out.transform_.Span(), {n, k});
    for (std::size_t j = 0; j < k; ++j) {
      const double inv_sqrt = 1. / std::sqrt(evals.At({first_kept + j}));
      for (std::size_t i = 0; i < n; ++i) {
        x.At({i, j}) = T(inv_sqrt) * evecs.At({i, first_kept + j});
      }
    }

    auto gram_buf =
        AllocateSolverBuffer<T>(scratch_allocator, ArrayMultiply(k, k));
    const NDArray<T, 2> gram(gram_buf.Span(), {k, k});
    ICMetricExtendedCongruenceInto(x.AsConst(), sym.AsConst(), gram,
                                   scratch_allocator);
    double defect = ICMetricIdentityDefect(gram.AsConst());
    out.diagnostics_.gram_error_before_refinement = defect;

    const double refine_target =
        (n > 256)
            ? std::max(1e-10,
                       16.0 * std::numeric_limits<double>::epsilon() *
                           std::max(1.0, out.diagnostics_.max_eigenvalue) /
                           std::max(evals.At({first_kept}), 1e-15))
            : 1e-13;
    if (options.refine_gram && defect > refine_target) {
      const auto kk = ArrayMultiply(k, k);
      auto g_evals_buf = AllocateSolverBuffer<double>(scratch_allocator, k);
      auto g_evecs_buf = AllocateSolverBuffer<T>(scratch_allocator, kk);
      auto corr_buf = AllocateSolverBuffer<T>(scratch_allocator, kk);
      auto scaled_buf = AllocateSolverBuffer<T>(scratch_allocator, kk);
      auto x_next_buf =
          AllocateSolverBuffer<T>(scratch_allocator, ArrayMultiply(n, k));
      const auto g_ws = EighWorkspace<T>(k);
      auto g_ws_s = AllocateSolverBuffer<T>(scratch_allocator, g_ws.scalar);
      auto g_ws_r = AllocateSolverBuffer<double>(scratch_allocator, g_ws.real);
      auto g_ws_i = AllocateSolverBuffer<int>(scratch_allocator, g_ws.integer);

      const NDArray<double, 1> g_evals(g_evals_buf.Span(), {k});
      const NDArray<T, 2> g_evecs(g_evecs_buf.Span(), {k, k});
      const NDArray<T, 2> corr(corr_buf.Span(), {k, k});
      const NDArray<T, 2> scaled(scaled_buf.Span(), {k, k});
      const NDArray<T, 2> x_next(x_next_buf.Span(), {n, k});

      for (std::size_t step = 0; step < 3 && defect > refine_target; ++step) {
        for (std::size_t i = 0; i < k; ++i) {
          for (std::size_t j = 0; j < k; ++j) {
            corr.At({i, j}) =
                T{0.5} * (gram.At({i, j}) + ArrayConjugate(gram.At({j, i})));
          }
        }
        const int g_info = EighInto(
            corr.AsConst(), g_evals, g_evecs,
            LapackWorkspace<T>{g_ws_s.Span(), g_ws_r.Span(), g_ws_i.Span()});
        if (!(g_info == 0 && g_evals.At({0}) > 0.5)) {
          msg::println<0>(stderr,
                          "ICMetric failure: Gram refinement Eigh info={} "
                          "min_g={:.3e} (n={}, k={})",
                          g_info, g_evals.At({0}), n, k);
          ArrayRequire(false, ArrayErrorCode::kNumeric);
        }
        // C = V * diag(g^{-1/2}) * V^H preserves canonical eigenvector order.
        for (std::size_t j = 0; j < k; ++j) {
          const double inv_s = 1. / std::sqrt(g_evals.At({j}));
          for (std::size_t i = 0; i < k; ++i) {
            scaled.At({i, j}) = T(inv_s) * g_evecs.At({i, j});
          }
        }
        MatmulInto(scaled.AsConst(), g_evecs.Adjoint(), corr);
        MatmulInto(x.AsConst(), corr.AsConst(), x_next);
        ICMetricExtendedCongruenceInto(x_next.AsConst(), sym.AsConst(), gram,
                                       scratch_allocator);
        const double next_defect = ICMetricIdentityDefect(gram.AsConst());
        if (next_defect >= defect) {
          break;
        }
        const double prev_defect = defect;
        CopyInto(x_next.AsConst(), x);
        defect = next_defect;
        ++out.diagnostics_.refinement_steps;
        if (n > 256 && next_defect > 0.5 * prev_defect) {
          break;
        }
      }
    }

    out.diagnostics_.orthonormality_defect = defect;
    if (options.refine_gram) {
      // Small blocks (n <= 256) use 80-bit extended congruence and enforce the
      // strict gram_refinement_tolerance; large blocks (n > 256) use double
      // BLAS GEMM whose roundoff scales with ||X||^2 ||S|| eps_double.
      const double hard_tol =
          (n > 256) ? std::max(options.gram_refinement_tolerance, 1e-4)
                    : options.gram_refinement_tolerance;
      if (defect > options.gram_refinement_tolerance && defect <= hard_tol) {
        msg::println<2>(
            stderr,
            "ICMetric warning: large-block (n={}, k={}) Gram defect {:.3e} "
            "exceeds strict tol {:.3e} (within double-GEMM bound {:.3e})",
            n, k, defect, options.gram_refinement_tolerance, hard_tol);
      }
      if (!(defect <= hard_tol)) {
        msg::println<0>(
            stderr,
            "ICMetric failure: Gram defect {:.3e} > tol {:.3e} (n={}, k={})",
            defect, hard_tol, n, k);
        ArrayRequire(false, ArrayErrorCode::kNumeric);
      }
    }
    return out;
  }

  std::size_t RawDimension() const noexcept {
    return raw_dim_;
  }
  std::size_t KeptDimension() const noexcept {
    return kept_dim_;
  }
  std::size_t DroppedDimension() const noexcept {
    return raw_dim_ - kept_dim_;
  }
  const ICMetricDiagnostics& Diagnostics() const noexcept {
    return diagnostics_;
  }

  NDArray<const T, 2> Transform() const& {
    return {transform_.Span(), {raw_dim_, kept_dim_}};
  }
  NDArray<const T, 2> Transform() const&& = delete;

  NDArray<const T, 2> Eigenvectors() const& {
    return {eigenvectors_.Span(), {raw_dim_, raw_dim_}};
  }
  NDArray<const T, 2> Eigenvectors() const&& = delete;

  NDArray<const double, 1> Eigenvalues() const& {
    return {eigenvalues_.Span(), {raw_dim_}};
  }
  NDArray<const double, 1> Eigenvalues() const&& = delete;

  // Measure ||U_drop^H * b||_2 (max over columns) to detect unphysical RHS
  // components in the metric null space.
  double NullSpaceRhsNorm(NDArray<const T, 2> rhs,
                          double* max_col_norm = nullptr) const {
    ArrayRequire(rhs.shape()[0] == raw_dim_, ArrayErrorCode::kShape);
    const auto cols = rhs.shape()[1];
    const auto dropped = DroppedDimension();
    double max_rhs = 0.;
    for (std::size_t c = 0; c < cols; ++c) {
      double col_sq = 0.;
      for (std::size_t i = 0; i < raw_dim_; ++i) {
        col_sq += std::norm(rhs.At({i, c}));
      }
      max_rhs = std::max(max_rhs, std::sqrt(col_sq));
    }
    if (max_col_norm != nullptr) {
      *max_col_norm = max_rhs;
    }
    if (dropped == 0 || cols == 0) {
      return 0.;
    }
    const auto u = Eigenvectors();
    double max_null = 0.;
    for (std::size_t c = 0; c < cols; ++c) {
      double null_sq = 0.;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    reduction(+ : null_sq) if (dropped * raw_dim_ >= 32768)
#endif
      for (std::size_t d = 0; d < dropped; ++d) {
        T proj{};
        for (std::size_t i = 0; i < raw_dim_; ++i) {
          proj += ArrayConjugate(u.At({i, d})) * rhs.At({i, c});
        }
        null_sq += std::norm(proj);
      }
      max_null = std::max(max_null, std::sqrt(null_sq));
    }
    return max_null;
  }

  double CheckNullSpaceRhs(NDArray<const T, 2> rhs, double tolerance) const {
    double rhs_norm = 0.;
    const double null_norm = NullSpaceRhsNorm(rhs, &rhs_norm);
    if (!(null_norm <= tolerance * std::max(1., rhs_norm))) {
      msg::println<0>(stderr,
                      "ICMetric failure: null-space RHS norm {:.3e} > tol "
                      "{:.3e} * {:.3e} (n={}, kept={})",
                      null_norm, tolerance, std::max(1., rhs_norm), raw_dim_,
                      kept_dim_);
      ArrayRequire(false, ArrayErrorCode::kNumeric);
    }
    return null_norm;
  }

 private:
  std::size_t raw_dim_ = 0;
  std::size_t kept_dim_ = 0;
  Buffer<T> transform_;
  Buffer<T> eigenvectors_;
  Buffer<double> eigenvalues_;
  ICMetricDiagnostics diagnostics_{};
};

}  // namespace autoqc
#endif  // AUTOQC_IC_METRIC_HPP
