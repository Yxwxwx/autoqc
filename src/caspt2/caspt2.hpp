#ifndef AUTOQC_CASPT2_CASPT2_HPP
#define AUTOQC_CASPT2_CASPT2_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ic/caspt2_kernels.hpp"
#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class CASPT2Variant : std::uint8_t {
  kSS = 0,   // Single-state CASPT2
  kMS = 1,   // Multistate CASPT2
  kXMS = 2,  // Extended multistate CASPT2 (SA Fock model-space rotated)
};

enum class CASPT2Contraction : std::uint8_t {
  kSSSR = 0,  // State-specific contraction per reference state
  kMSMR = 1,  // Common multistate-multireference contracted basis
};

enum class CASPT2ShiftKind : std::uint8_t {
  kNone = 0,       // Unshifted CASPT2 (default)
  kReal = 1,       // Real level shift (eta > 0) with Hylleraas correction
  kImaginary = 2,  // Imaginary shift (sigma > 0) with Hylleraas correction
};

enum class CASPT2IPEAKind : std::uint8_t {
  kNone = 0,              // IPEA = 0 (default)
  kSpinorDiagonal = 1,    // Native spinor capacity-1 diagonal IPEA (socutils)
  kScalarOpenMolcas = 2,  // Scalar spin-free capacity-2 diagonal IPEA
};

struct CASPT2Options {
  CASPT2Variant variant = CASPT2Variant::kSS;
  CASPT2Contraction contraction = CASPT2Contraction::kMSMR;
  bool full_fock = true;  // Default: full Fock coupling (false = CASPT2-D)
  CASPT2ShiftKind shift_kind = CASPT2ShiftKind::kNone;
  double shift = 0.0;
  CASPT2IPEAKind ipea_kind = CASPT2IPEAKind::kNone;
  double ipea_shift = 0.0;
  ICMetricOptions metric{
      .threshold = 1e-8,
      .negative_tolerance = 1e-8,
      .hermitian_tolerance = 1e-8,
      .gram_refinement_tolerance = 1e-10,
      .null_rhs_tolerance = 1e-4,
      .refine_gram = true,
  };
  ICEffectiveOptions effective{};
  double singular_denominator_tolerance = 1e-12;
  double intruder_warning_tolerance = 1e-2;
  double residual_tolerance = 1e-9;
  std::size_t max_iterations = 200;
  std::size_t gmres_restart = 40;
  std::size_t state_index = 0;  // Target state for kSS
  bool semicanonicalize = true;
  std::size_t extra_frozen = 0;
  GtoBackend integral_backend = kGtoBackend;
  std::size_t workspace_limit = 512UZ * 1024 * 1024;

  void Validate(bool is_spinor) const {
    ArrayRequire(variant <= CASPT2Variant::kXMS, ArrayErrorCode::kLayout);
    ArrayRequire(contraction <= CASPT2Contraction::kMSMR,
                 ArrayErrorCode::kLayout);
    ArrayRequire(shift_kind <= CASPT2ShiftKind::kImaginary,
                 ArrayErrorCode::kLayout);
    ArrayRequire(ipea_kind <= CASPT2IPEAKind::kScalarOpenMolcas,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(shift) && shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(std::isfinite(ipea_shift) && ipea_shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    if (shift_kind == CASPT2ShiftKind::kNone) {
      ArrayRequire(shift == 0.0, ArrayErrorCode::kNumeric);
    }
    if (ipea_kind == CASPT2IPEAKind::kNone) {
      ArrayRequire(ipea_shift == 0.0, ArrayErrorCode::kNumeric);
    } else if (ipea_kind == CASPT2IPEAKind::kSpinorDiagonal) {
      ArrayRequire(is_spinor, ArrayErrorCode::kLayout);
    } else if (ipea_kind == CASPT2IPEAKind::kScalarOpenMolcas) {
      ArrayRequire(!is_spinor, ArrayErrorCode::kLayout);
    }
    ArrayRequire(std::isfinite(singular_denominator_tolerance) &&
                     singular_denominator_tolerance > 0.0 &&
                     std::isfinite(residual_tolerance) &&
                     residual_tolerance > 0.0 && max_iterations > 0 &&
                     gmres_restart > 0,
                 ArrayErrorCode::kNumeric);
    metric.Validate();
    effective.Validate();
  }
};

struct CASPT2ClassReport {
  ICSector sector = ICSector::kCCVV;
  std::string_view name{};
  double energy = 0.0;
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  double min_denominator = 0.0;
  double min_abs_denominator = 0.0;
  double max_null_rhs = 0.0;
  double metric_herm_defect = 0.0;
  double active_fock_herm_defect = 0.0;
};

template <LapackScalar T>
struct CASPT2Result {
  CASPT2Variant variant = CASPT2Variant::kSS;
  CASPT2Contraction contraction = CASPT2Contraction::kMSMR;
  bool full_fock = true;
  std::size_t n_states = 0;
  Buffer<double> ref_energies;
  Buffer<double> fock_e0;  // E^(0) = <Psi | F_NO | Psi> per state
  Buffer<double> total_energies;
  Buffer<double> corr_energies;
  Buffer<std::complex<double>> complex_eigenvalues;
  Buffer<T> h_ref;           // [n_states, n_states]
  Buffer<T> f_model;         // [n_states, n_states]
  Buffer<T> h_eff;           // [n_states, n_states]
  Buffer<T> mixing_vectors;  // [n_states, n_states]
  Buffer<std::complex<double>> left_vectors;
  Buffer<std::complex<double>> right_vectors;
  ICEffectiveReport effective_report{};
  std::array<double, kICExternalSectorCount> sector_energies{};
  std::array<CASPT2ClassReport, kICScalarFamilyCount> class_reports{};
  std::size_t class_report_count = 0;
  double e_ref = 0.0;
  double e_corr = 0.0;
  double e_projected = 0.0;
  double e_shift_correction = 0.0;
  double e_total = 0.0;
  double max_solver_residual = 0.0;
  double min_abs_denominator = 0.0;
  bool intruder_warning = false;
  std::size_t total_iterations = 0;
  double wall_seconds = 0.0;
};

// ============================================================================
// Internal Helpers: IPEA Diagonal Weights & Right-Preconditioned GMRES
// ============================================================================

// Compute primitive active IPEA occupation weight w_mu for each active basis
// index mu in class `cls`, given diagonal active occupations n_occ[0..n_a-1].
// Spinor capacity = 1.0: active creator p -> n_p, active annihilator q ->
// 1-n_q. Scalar capacity = 2.0: active creator p -> n_p/2, active annihilator q
// -> 1-n_q/2.
template <LapackScalar T>
void CASPT2FillIPEAWeights(std::size_t cls, std::span<const double> n_occ,
                           std::span<double> weights) {
  const auto na = n_occ.size();
  ArrayRequire(weights.size() == ICClassActiveDim<T>(cls, na),
               ArrayErrorCode::kShape);
  const double inv_cap = std::same_as<T, double> ? 0.5 : 1.0;
  const auto cre = [&](std::size_t p) {
    return std::clamp(n_occ[p] * inv_cap, 0.0, 1.0);
  };
  const auto ann = [&](std::size_t q) {
    return std::clamp(1.0 - n_occ[q] * inv_cap, 0.0, 1.0);
  };

  std::size_t mu = 0;
  if constexpr (!std::same_as<T, double>) {
    switch (static_cast<ICSector>(cls)) {
      case ICSector::kCCVV:
        weights[0] = 0.0;
        break;
      case ICSector::kCAVV:  // a†_r a†_s a_a a_i: ann a
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = ann(a);
        break;
      case ICSector::kCCAV:  // a†_r a†_a a_j a_i: cre a
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = cre(a);
        break;
      case ICSector::kAAVV:  // a†_r a†_s a_b a_a: ann a, b
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a + 1; b < na; ++b)
            weights[mu++] = ann(a) + ann(b);
        break;
      case ICSector::kCCAA:  // a†_a a†_b a_j a_i: cre a, b
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a + 1; b < na; ++b)
            weights[mu++] = cre(a) + cre(b);
        break;
      case ICSector::kCAAV:  // comp0: 0; comp1: a†_r a†_a a_b a_i (cre a, ann
                             // b)
        weights[mu++] = 0.0;
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            weights[mu++] = cre(a) + ann(b);
        break;
      case ICSector::kAAAV:  // comp0: ann a; comp1: a†_r a†_a a_c a_b (cre a,
                             // ann b, c)
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = ann(a);
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            for (std::size_t c = b + 1; c < na; ++c)
              weights[mu++] = cre(a) + ann(b) + ann(c);
        break;
      case ICSector::kCAAA:  // comp0: cre a; comp1: a†_a a†_b a_c a_i (cre a,
                             // b, ann c)
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = cre(a);
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a + 1; b < na; ++b)
            for (std::size_t c = 0; c < na; ++c)
              weights[mu++] = cre(a) + cre(b) + ann(c);
        break;
      default:
        break;
    }
  } else {
    switch (static_cast<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
      case ICScalarFamily::kCCVVMinus:
        weights[0] = 0.0;
        break;
      case ICScalarFamily::kCAVVPlus:
      case ICScalarFamily::kCAVVMinus:
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = ann(a);
        break;
      case ICScalarFamily::kCCAVPlus:
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = cre(a);
        break;
      case ICScalarFamily::kAAVVPlus:
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a; b < na; ++b)
            weights[mu++] = ann(a) + ann(b);
        break;
      case ICScalarFamily::kAAVVMinus:
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a + 1; b < na; ++b)
            weights[mu++] = ann(a) + ann(b);
        break;
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a; b < na; ++b)
            weights[mu++] = cre(a) + cre(b);
        break;
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = a + 1; b < na; ++b)
            weights[mu++] = cre(a) + cre(b);
        break;
      case ICScalarFamily::kCAAV:
        weights[mu++] = 0.0;
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            weights[mu++] = cre(a) + ann(b);
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            weights[mu++] = cre(a) + ann(b);
        break;
      case ICScalarFamily::kAAAV:
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = ann(a);
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            for (std::size_t c = 0; c < na; ++c)
              weights[mu++] = cre(a) + ann(b) + ann(c);
        break;
      case ICScalarFamily::kCAAA:
        for (std::size_t a = 0; a < na; ++a)
          weights[mu++] = cre(a);
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t b = 0; b < na; ++b)
            for (std::size_t c = 0; c < na; ++c)
              weights[mu++] = cre(a) + cre(b) + ann(c);
        break;
    }
  }
}

template <LapackScalar T>
T CASPT2Dot(std::span<const T> x, std::span<const T> y) {
  T acc{};
  for (std::size_t i = 0; i < x.size(); ++i) {
    acc += ArrayConjugate(x[i]) * y[i];
  }
  return acc;
}

template <LapackScalar T>
double CASPT2Norm(std::span<const T> x) {
  double s = 0.0;
  for (const auto& v : x)
    s += std::norm(v);
  return std::sqrt(s);
}

// Right-preconditioned restarted GMRES(m) for real/complex linear system A x =
// rhs. Monitors exact unpreconditioned residual ||A x - rhs|| / ||rhs||.
template <LapackScalar T, class ApplyOp, class ApplyPrecond>
std::pair<std::size_t, double> CASPT2SolveGMRES(
    std::size_t n, ApplyOp&& apply_op, ApplyPrecond&& apply_precond,
    std::span<const T> rhs, std::span<T> x, double tol, std::size_t max_iter,
    std::size_t restart, Allocator allocator) {
  ArrayRequire(rhs.size() == n && x.size() == n, ArrayErrorCode::kShape);
  std::ranges::fill(x, T{});
  const double rhs_norm = CASPT2Norm<T>(rhs);
  if (n == 0 || rhs_norm == 0.0)
    return {0UZ, 0.0};

  const std::size_t m = std::min(restart, n);
  auto r = AllocateSolverBuffer<T>(allocator, n);
  auto ax = AllocateSolverBuffer<T>(allocator, n);
  auto z = AllocateSolverBuffer<T>(allocator, n);
  auto w = AllocateSolverBuffer<T>(allocator, n);
  auto v_basis = AllocateSolverBuffer<T>(allocator, (m + 1) * n);
  auto z_basis = AllocateSolverBuffer<T>(allocator, m * n);
  auto h = AllocateSolverBuffer<T>(allocator, (m + 1) * m);
  auto cs = AllocateSolverBuffer<T>(allocator, m);
  auto sn = AllocateSolverBuffer<T>(allocator, m);
  auto g = AllocateSolverBuffer<T>(allocator, m + 1);
  auto y = AllocateSolverBuffer<T>(allocator, m);

  std::size_t total_iters = 0;
  double rel_res = 1.0;

  while (total_iters < max_iter) {
    // r = rhs - A x
    if (total_iters == 0) {
      std::ranges::copy(rhs, r.Span().begin());
    } else {
      apply_op(std::span<const T>(x), ax.Span());
      for (std::size_t i = 0; i < n; ++i)
        r.Span()[i] = rhs[i] - ax.Span()[i];
    }
    const double beta = CASPT2Norm<T>(r.Span());
    rel_res = beta / rhs_norm;
    if (rel_res <= tol)
      break;

    for (std::size_t i = 0; i < n; ++i) {
      v_basis.Span()[i] = r.Span()[i] / T(beta);
    }
    std::ranges::fill(g.Span(), T{});
    g.Span()[0] = T(beta);
    std::ranges::fill(h.Span(), T{});

    std::size_t k = 0;
    for (; k < m && total_iters < max_iter; ++k, ++total_iters) {
      const auto vk = std::span<const T>(v_basis.Span().subspan(k * n, n));
      auto zk = z_basis.Span().subspan(k * n, n);
      apply_precond(vk, zk);
      apply_op(std::span<const T>(zk), w.Span());

      // Two-pass Modified Gram-Schmidt for numerical orthogonality
      for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t j = 0; j <= k; ++j) {
          const auto vj = std::span<const T>(v_basis.Span().subspan(j * n, n));
          const T hij = CASPT2Dot<T>(vj, w.Span());
          h.Span()[j * m + k] += hij;
          for (std::size_t i = 0; i < n; ++i) {
            w.Span()[i] -= hij * vj[i];
          }
        }
      }
      const double h_next = CASPT2Norm<T>(w.Span());
      h.Span()[(k + 1) * m + k] = T(h_next);
      if (h_next > 1e-15 * rhs_norm) {
        auto v_next = v_basis.Span().subspan((k + 1) * n, n);
        for (std::size_t i = 0; i < n; ++i)
          v_next[i] = w.Span()[i] / T(h_next);
      }

      // Apply previous Givens rotations to column k of H
      for (std::size_t j = 0; j < k; ++j) {
        const T a = h.Span()[j * m + k];
        const T b = h.Span()[(j + 1) * m + k];
        h.Span()[j * m + k] =
            ArrayConjugate(cs.Span()[j]) * a + ArrayConjugate(sn.Span()[j]) * b;
        h.Span()[(j + 1) * m + k] = -sn.Span()[j] * a + cs.Span()[j] * b;
      }

      // Compute new Givens rotation eliminating H[k+1, k]
      const T a = h.Span()[k * m + k];
      const T b = h.Span()[(k + 1) * m + k];
      const double denom = std::hypot(std::abs(a), std::abs(b));
      if (denom == 0.0) {
        cs.Span()[k] = T{1};
        sn.Span()[k] = T{};
      } else {
        cs.Span()[k] = a / T(denom);
        sn.Span()[k] = b / T(denom);
      }
      h.Span()[k * m + k] =
          ArrayConjugate(cs.Span()[k]) * a + ArrayConjugate(sn.Span()[k]) * b;
      h.Span()[(k + 1) * m + k] = T{};

      const T gk = g.Span()[k];
      g.Span()[k] = ArrayConjugate(cs.Span()[k]) * gk;
      g.Span()[k + 1] = -sn.Span()[k] * gk;

      rel_res = std::abs(g.Span()[k + 1]) / rhs_norm;
      if (rel_res <= tol) {
        ++k;
        ++total_iters;
        break;
      }
    }

    // Back-substitution for upper-triangular R * y = g[0..k-1]
    for (std::size_t i = k; i-- > 0;) {
      T sum = g.Span()[i];
      for (std::size_t j = i + 1; j < k; ++j) {
        sum -= h.Span()[i * m + j] * y.Span()[j];
      }
      const T diag = h.Span()[i * m + i];
      ArrayRequire(std::abs(diag) > 1e-15, ArrayErrorCode::kNumeric);
      y.Span()[i] = sum / diag;
    }
    for (std::size_t j = 0; j < k; ++j) {
      const auto zj = z_basis.Span().subspan(j * n, n);
      const T yj = y.Span()[j];
      for (std::size_t i = 0; i < n; ++i)
        x[i] += yj * zj[i];
    }
    if (rel_res <= tol)
      break;
  }

  // Final exact residual verification
  apply_op(std::span<const T>(x), ax.Span());
  double err_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    err_sq += std::norm(rhs[i] - ax.Span()[i]);
  rel_res = std::sqrt(err_sq) / rhs_norm;
  return {total_iters, rel_res};
}

// Helper: clone integrals for CASPT2 without mutating caller's integrals.
template <LapackScalar T>
ICMOIntegrals<T> CASPT2CloneIntegrals(const ICMOIntegrals<T>& src,
                                      Allocator allocator) {
  ICMOIntegrals<T> dst;
  dst.dims = src.dims;
  dst.demand = src.demand;
  dst.e_closed = src.e_closed;
  auto copy_buf = [&](const Buffer<T>& b) {
    auto out = AllocateSolverBuffer<T>(allocator, b.Size());
    if (b.Size() > 0)
      std::ranges::copy(b.Span(), out.Span().begin());
    return out;
  };
  dst.f_core = copy_buf(src.f_core);
  dst.fock = copy_buf(src.fock);
  for (std::size_t i = 0; i < 9; ++i) {
    dst.f_core_blocks[i] = copy_buf(src.f_core_blocks[i]);
    dst.fock_blocks[i] = copy_buf(src.fock_blocks[i]);
  }
  for (std::size_t i = 0; i < 81; ++i) {
    dst.has_eri[i] = src.has_eri[i];
    if (src.has_eri[i])
      dst.eri_blocks[i] = copy_buf(src.eri_blocks[i]);
  }
  dst.InitDeltas(allocator);
  return dst;
}

template <LapackScalar T>
void CASPT2PrepareFockAndOrbitals(ICMOIntegrals<T>& ints,
                                  NDArray<const T, 2> rdm1,
                                  bool semicanonicalize, Allocator allocator,
                                  Buffer<double>& eps_i, Buffer<double>& eps_e,
                                  ExecutionContext* context = nullptr) {
  ints.UpdateFock(rdm1, allocator);
  if (semicanonicalize) {
    auto tr = ints.Semicanonicalize(allocator);
    eps_i = std::move(tr.eps_i);
    eps_e = std::move(tr.eps_e);
    if (context && context->Size() > 1) {
      ints.BroadcastFromRoot(*context, allocator);
      if (eps_i.Size() > 0)
        context->Broadcast(eps_i.Span(), 0);
      if (eps_e.Size() > 0)
        context->Broadcast(eps_e.Span(), 0);
    }
  } else {
    const auto ni = ints.dims.n_inactive;
    const auto ne = ints.dims.n_external;
    eps_i = AllocateSolverBuffer<double>(allocator, ni);
    eps_e = AllocateSolverBuffer<double>(allocator, ne);
    const auto f_ii =
        ints.FockBlock(MROrbitalDomain::kInactive, MROrbitalDomain::kInactive);
    const auto f_ee =
        ints.FockBlock(MROrbitalDomain::kExternal, MROrbitalDomain::kExternal);
    for (std::size_t i = 0; i < ni; ++i)
      eps_i.Span()[i] = std::real(f_ii.At({i, i}));
    for (std::size_t r = 0; r < ne; ++r)
      eps_e.Span()[r] = std::real(f_ee.At({r, r}));
  }
}

// ============================================================================
// Core CASPT2 Solver (Single-State, MS-CASPT2, XMS-CASPT2; SS-SR & MS-MR)
// ============================================================================

template <LapackScalar T>
CASPT2Result<T> RunCASPT2(
    const ICMOIntegrals<T>& ints_in, const ICReference<T>& ref_in,
    const CASPT2Options& options, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  const Timer<> timer;
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>();
  constexpr std::size_t kChannels = ICChannelCount<T>();
  options.Validate(kSpinor);

  if (options.ipea_kind != CASPT2IPEAKind::kNone && options.ipea_shift > 0.0) {
    msg::println<2>(
        "CASPT2 warning: nonzero IPEA shift ({:.4f} Eh, kind={}) modifies H0.",
        options.ipea_shift, static_cast<int>(options.ipea_kind));
  }

  const bool is_ss = (options.variant == CASPT2Variant::kSS);
  std::optional<ICReference<T>> ss_ref_opt;
  if (is_ss) {
    ArrayRequire(options.state_index < ref_in.n_states,
                 ArrayErrorCode::kBounds);
    const std::array sel{options.state_index};
    ss_ref_opt.emplace(ref_in.Subset(sel, ints_in, allocator, context));
  }
  const ICReference<T>& base_ref = is_ss ? *ss_ref_opt : ref_in;
  const auto n_m = base_ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == base_ref.n_active, ArrayErrorCode::kShape);

  const bool use_msmr =
      is_ss || (options.contraction == CASPT2Contraction::kMSMR);
  const bool do_xms_rotate =
      (n_m > 1) && (options.variant == CASPT2Variant::kXMS || use_msmr);
  const bool use_state_specific_fock =
      (n_m > 1) && (options.variant == CASPT2Variant::kMS) &&
      (options.contraction == CASPT2Contraction::kSSSR) &&
      !external_sa_rdm1.has_value();

  // Build common (SA or SS) Fock for XMS / MS-MR / SS.
  auto ints = CASPT2CloneIntegrals(ints_in, allocator);
  const NDArray<const T, 2> fock_rdm1 =
      external_sa_rdm1.has_value()
          ? *external_sa_rdm1
          : NDArray<const T, 2>(base_ref.sa_rdm1.Span(), {na, na});
  Buffer<double> eps_i, eps_e;
  CASPT2PrepareFockAndOrbitals(ints, fock_rdm1, options.semicanonicalize,
                               allocator, eps_i, eps_e, context);

  // Compute model-space Fock matrix F_model[I, J] = sum_{u,v in A} F_AA[u,v]
  // RDM1^{IJ}[u,v].
  auto f_model_raw = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  const auto f_aa =
      ints.FockBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive);
  for (std::size_t b = 0; b < n_m; ++b) {
    for (std::size_t k = b; k < n_m; ++k) {
      const auto r1 = base_ref.ComputeRDM(b, k, 1, allocator, context);
      T acc{};
      for (std::size_t u = 0; u < na; ++u) {
        for (std::size_t v = 0; v < na; ++v) {
          acc += f_aa.At({u, v}) * r1.rdm1.Span()[u * na + v];
        }
      }
      f_model_raw.Span()[b * n_m + k] = acc;
      if (b != k)
        f_model_raw.Span()[k * n_m + b] = ArrayConjugate(acc);
    }
  }

  // Optional XMS rotation: diagonalize F_model = U diag(e0) U^H.
  std::optional<ICReference<T>> rot_ref_opt;
  auto e0_vals = AllocateSolverBuffer<double>(allocator, n_m);
  auto f_model_rot = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(f_model_raw.Span(), f_model_rot.Span().begin());
  if (do_xms_rotate) {
    auto f_sym = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    for (std::size_t i = 0; i < n_m; ++i)
      for (std::size_t j = 0; j < n_m; ++j)
        f_sym.Span()[i * n_m + j] =
            T{0.5} * (f_model_raw.Span()[i * n_m + j] +
                      ArrayConjugate(f_model_raw.Span()[j * n_m + i]));
    auto u_xms = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    const auto ws = EighWorkspace<T>(n_m);
    auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
    const int info =
        EighInto(NDArray<const T, 2>(f_sym.Span(), {n_m, n_m}),
                 NDArray<double, 1>(e0_vals.Span(), {n_m}),
                 NDArray<T, 2>(u_xms.Span(), {n_m, n_m}),
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    rot_ref_opt.emplace(
        base_ref.RotateStates(NDArray<const T, 2>(u_xms.Span(), {n_m, n_m}),
                              ints, allocator, context));
    std::ranges::fill(f_model_rot.Span(), T{});
    for (std::size_t i = 0; i < n_m; ++i) {
      f_model_rot.Span()[i * n_m + i] = T(e0_vals.Span()[i]);
    }
  } else {
    for (std::size_t i = 0; i < n_m; ++i) {
      e0_vals.Span()[i] = std::real(f_model_raw.Span()[i * n_m + i]);
    }
  }
  const ICReference<T>& ref = rot_ref_opt.has_value() ? *rot_ref_opt : base_ref;

  // Prepare active S, ActiveFock, and RHS across all states in `ref`.
  ICPrepareFlags prep_flags;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = false;
  prep_flags.need_active_fock = true;
  prep_flags.need_rhs = true;
  prep_flags.max_rdm_rank = 4;

  // For standard MS-CASPT2 (SS-SR with state-specific Fock per state), each
  // state K has its own F^(K) and semicanonical I/E orbitals! Handle cleanly:
  // we solve state K via single-state solver on its own ints^(K), and compute
  // cross-state H_eff couplings in the common base_ref basis!
  // Wait: if we transform back or keep state-specific F^(K) without rotating
  // I/E (or rotate B^(I,K) to state K's frame), cross-state couplings
  // <Psi_I | H | Psi_K^(1)> and <Psi_I^(1) | Psi_K^(1)> MUST be evaluated in a
  // consistent orbital frame! Semicanonicalizing ONLY with the common SA Fock
  // keeps ALL orbitals identical across states, while F^(K) retains its exact
  // state-specific entries (with off-diagonal F^(K)_{II}/F^(K)_{EE} handled if
  // needed, or state-specific Fock solved in state K's own semicanonical basis
  // with B^{(I,K)} evaluated in state K's semicanonical basis!).
  // Even better: evaluating B^{(K,I)} in state K's semicanonical basis gives
  // exact <Psi_I | H | Psi_K^(1)> because |Psi_I> is invariant under I/E
  // orbital rotations! Let's verify: I/E rotations do NOT mix I, A, E spaces,
  // so every CAS state |Psi_I> is strictly invariant (up to global phase 1)
  // under any unitary transformation of I and E!
  // Therefore <Psi_I | H | Psi_K^(1)> evaluated in state K's semicanonical
  // frame is 100% EXACT!

  const std::size_t n_ranks = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Size())
                                  : 1UZ;
  const std::size_t my_rank = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Rank())
                                  : 0UZ;

  PmrResource pmr(allocator);
  CASPT2Result<T> res;
  res.variant = options.variant;
  res.contraction = options.contraction;
  res.full_fock = options.full_fock;
  res.n_states = n_m;
  res.class_report_count = kClasses;
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), res.h_ref.Span().begin());
  res.f_model = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(f_model_rot.Span(), res.f_model.Span().begin());
  res.fock_e0 = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(e0_vals.Span(), res.fock_e0.Span().begin());

  // Channel metadata for full-Fock matvec
  auto channel_size = [&](std::size_t ch) -> std::size_t {
    const auto& desc = kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
    std::size_t sz = 1;
    for (std::size_t k = 0; k < desc.arity; ++k) {
      sz *= ints.DomainExtent(desc.domains[k]);
    }
    return sz;
  };
  auto channel_shape = [&](std::size_t ch) -> std::array<std::size_t, 4> {
    const auto& desc = kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
    std::array<std::size_t, 4> sh{1, 1, 1, 1};
    for (std::size_t k = 0; k < desc.arity; ++k) {
      sh[k] = ints.DomainExtent(desc.domains[k]);
    }
    return sh;
  };

  // Helper: solve a single linear system (A - e0 I) y = -b (or shifted) in a
  // prepared bundle (either MS-MR with m_sub = n_m, or SS/SS-SR with m_sub =
  // 1). Returns {y_sol [n_orth], ay_unshifted [n_orth], iters, max_rel_res,
  //          min_abs_den, per_class_diag_e}.
  struct OrthClassData {
    std::size_t cls = 0;
    std::size_t d_raw = 0;  // m_sub * d_act
    std::size_t r = 0;      // kept active dim
    std::size_t n_tuples = 0;
    std::size_t offset = 0;  // flat offset in global orth vector
    std::pmr::vector<ICExternalTuple> tuples;
    ICMetricSpace<T> metric;
    Buffer<T> f_orth;     // [r, r]
    Buffer<double> spec;  // [r]
    Buffer<T> z_eig;      // [r, r]
    explicit OrthClassData(std::pmr::memory_resource* rsc) : tuples(rsc) {}
  };

  auto build_orth_classes = [&](const ICMOIntegrals<T>& ints_loc,
                                const ICPreparedBundle<T>& bdl,
                                std::span<const double> ei_loc,
                                std::span<const double> ee_loc,
                                std::span<const double> n_occ_ipea,
                                std::pmr::vector<OrthClassData>& oclasses,
                                std::size_t& total_orth_dim) {
    oclasses.clear();
    oclasses.reserve(kClasses);
    total_orth_dim = 0;
    for (std::size_t c = 0; c < kClasses; ++c) {
      auto& oc = oclasses.emplace_back(&pmr);
      const auto& blk = bdl.classes[c];
      oc.cls = c;
      oc.d_raw = blk.TotalActDim();
      oc.n_tuples = blk.n_tuples;
      oc.offset = total_orth_dim;
      oc.tuples =
          ICEnumerateExternalTuples<T>(c, ints_loc.dims, ei_loc, ee_loc, &pmr);
      if (oc.d_raw == 0 || oc.n_tuples == 0)
        continue;

      const NDArray<const T, 2> s_mat(blk.metric.Span(), {oc.d_raw, oc.d_raw});
      oc.metric =
          ICMetricSpace<T>::Build(s_mat, allocator, allocator, options.metric);
      oc.r = oc.metric.KeptDimension();
      if (oc.r == 0)
        continue;

      // Assemble primitive ActiveFock + optional IPEA diagonal shift
      auto f_prim = AllocateSolverBuffer<T>(allocator, oc.d_raw * oc.d_raw);
      std::ranges::copy(blk.active_fock.Span(), f_prim.Span().begin());
      if (options.ipea_kind != CASPT2IPEAKind::kNone &&
          options.ipea_shift > 0.0) {
        auto w_ipea = AllocateSolverBuffer<double>(allocator, blk.d_act);
        CASPT2FillIPEAWeights<T>(c, n_occ_ipea, w_ipea.Span());
        for (std::size_t st = 0; st < blk.n_model; ++st) {
          for (std::size_t mu = 0; mu < blk.d_act; ++mu) {
            const auto row = st * blk.d_act + mu;
            const double s_diag = std::max(
                0.0, std::real(blk.metric.Span()[row * oc.d_raw + row]));
            f_prim.Span()[row * oc.d_raw + row] +=
                T(options.ipea_shift * w_ipea.Span()[mu] * s_diag);
          }
        }
      }

      // F_orth = X^H * F_prim * X
      const auto x_view = oc.metric.Transform();
      oc.f_orth = AllocateSolverBuffer<T>(allocator, oc.r * oc.r);
      auto fx = AllocateSolverBuffer<T>(allocator, oc.d_raw * oc.r);
      MatmulInto(NDArray<const T, 2>(f_prim.Span(), {oc.d_raw, oc.d_raw}),
                 x_view, NDArray<T, 2>(fx.Span(), {oc.d_raw, oc.r}));
      MatmulInto(x_view.Adjoint(),
                 NDArray<const T, 2>(fx.Span(), {oc.d_raw, oc.r}),
                 NDArray<T, 2>(oc.f_orth.Span(), {oc.r, oc.r}));
      // Hermitianize F_orth
      for (std::size_t i = 0; i < oc.r; ++i)
        for (std::size_t j = i; j < oc.r; ++j) {
          const T v = T{0.5} * (oc.f_orth.Span()[i * oc.r + j] +
                                ArrayConjugate(oc.f_orth.Span()[j * oc.r + i]));
          oc.f_orth.Span()[i * oc.r + j] = v;
          oc.f_orth.Span()[j * oc.r + i] = ArrayConjugate(v);
        }

      // Eigendecompose F_orth = Z diag(spec) Z^H for exact intra-class inverse
      oc.spec = AllocateSolverBuffer<double>(allocator, oc.r);
      oc.z_eig = AllocateSolverBuffer<T>(allocator, oc.r * oc.r);
      const auto ws = EighWorkspace<T>(oc.r);
      auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
      auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
      auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
      const int info =
          EighInto(NDArray<const T, 2>(oc.f_orth.Span(), {oc.r, oc.r}),
                   NDArray<double, 1>(oc.spec.Span(), {oc.r}),
                   NDArray<T, 2>(oc.z_eig.Span(), {oc.r, oc.r}),
                   LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
      ArrayRequire(info == 0, ArrayErrorCode::kBackend);

      total_orth_dim += oc.n_tuples * oc.r;
    }
  };

  // Precompute 1..3-TRDMs for full-Fock off-diagonal matvec (max rank 3!).
  // Only built when full_fock == true.
  auto apply_full_fock_orth = [&](const ICMOIntegrals<T>& ints_loc,
                                  const ICReference<T>& ref_loc,
                                  std::span<const ICReferenceRDM<T>> rdm3_pairs,
                                  std::span<const OrthClassData> oclasses,
                                  double e0_shift, std::span<const T> y_in,
                                  std::span<T> ay_out, bool include_offdiag) {
    const auto m_loc = ref_loc.n_states;
    std::ranges::fill(ay_out, T{});

    // 1. Diagonal-class part: (F_orth + (delta_orb - e0_shift) I) y
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;
      const NDArray<const T, 2> f_mat(oc.f_orth.Span(), {oc.r, oc.r});
      auto y_mat = NDArray<const T, 2>(
          y_in.subspan(oc.offset, oc.n_tuples * oc.r), {oc.n_tuples, oc.r});
      auto ay_mat = NDArray<T, 2>(ay_out.subspan(oc.offset, oc.n_tuples * oc.r),
                                  {oc.n_tuples, oc.r});
      // ay_mat = y_mat * F_orth^T = (F_orth * y_mat^T)^T; since F_orth is
      // Hermitian, F_orth^T = conj(F_orth)! Even simpler: row t: ay[t,:] =
      // F_orth * y[t,:] which is ay^T = F_orth * y^T -> MatmulInto(y_mat,
      // f_mat.Transpose(), ay_mat)
      MatmulInto(y_mat, f_mat.TransposeView({1, 0}), ay_mat);
      for (std::size_t t = 0; t < oc.n_tuples; ++t) {
        const T d_shift = T(oc.tuples[t].delta_orb - e0_shift);
        for (std::size_t p = 0; p < oc.r; ++p) {
          ay_mat.At({t, p}) += d_shift * y_mat.At({t, p});
        }
      }
    }

    if (!include_offdiag)
      return;

    // 2. Off-diagonal Fock part via generated CASPT2OffDiag program:
    //    Lift y -> T_prim [m_loc, n_tuples, d_act] -> scatter to channels per
    //    ket state.
    std::pmr::vector<std::array<Buffer<T>, kChannels>> amp_per_state(&pmr);
    amp_per_state.reserve(m_loc);
    for (std::size_t st = 0; st < m_loc; ++st) {
      auto& arr = amp_per_state.emplace_back();
      for (std::size_t ch = 0; ch < kChannels; ++ch) {
        arr[ch] = AllocateSolverBuffer<T>(allocator, channel_size(ch));
        std::ranges::fill(arr[ch].Span(), T{});
      }
    }
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;
      const auto d_act = oc.d_raw / m_loc;
      // Lift: t_prim [n_tuples, d_raw] = y_mat [n_tuples, r] * X^T [r, d_raw]
      auto t_prim = AllocateSolverBuffer<T>(allocator, oc.n_tuples * oc.d_raw);
      const NDArray<const T, 2> y_mat(
          y_in.subspan(oc.offset, oc.n_tuples * oc.r), {oc.n_tuples, oc.r});
      MatmulInto(y_mat, oc.metric.Transform().TransposeView({1, 0}),
                 NDArray<T, 2>(t_prim.Span(), {oc.n_tuples, oc.d_raw}));

      auto t_st = AllocateSolverBuffer<T>(allocator, oc.n_tuples * d_act);
      for (std::size_t st = 0; st < m_loc; ++st) {
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          const auto* src = t_prim.Span().data() + t * oc.d_raw + st * d_act;
          std::copy_n(src, d_act, t_st.Span().data() + t * d_act);
        }
        std::array<std::span<T>, kChannels> ch_spans{};
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
          ch_spans[ch] = amp_per_state[st][ch].Span();
        }
        ICScatterClassToChannels<T>(
            c, oc.tuples, ints_loc.dims,
            NDArray<const T, 2>(t_st.Span(), {oc.n_tuples, d_act}), ch_spans);
      }
    }

    // Accumulate sigma_prim per class [n_tuples, d_raw] across (bra, ket) pairs
    std::array<Buffer<T>, kClasses> sigma_prim;
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;
      sigma_prim[c] =
          AllocateSolverBuffer<T>(allocator, oc.n_tuples * oc.d_raw);
      std::ranges::fill(sigma_prim[c].Span(), T{});
    }

    const std::size_t n_pairs = m_loc * m_loc;
    std::array<std::array<std::size_t, 4>, kChannels> ch_shapes{};
    std::array<std::array<std::ptrdiff_t, 4>, kChannels> ch_strides{};
    for (std::size_t ch = 0; ch < kChannels; ++ch) {
      const auto& desc =
          kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
      ch_shapes[ch] = channel_shape(ch);
      std::ptrdiff_t st = 1;
      for (std::size_t k = desc.arity; k-- > 0;) {
        ch_strides[ch][k] = st;
        st *= static_cast<std::ptrdiff_t>(ch_shapes[ch][k]);
      }
    }
    for (std::size_t pair_id = my_rank; pair_id < n_pairs; pair_id += n_ranks) {
      const std::size_t bra_st = pair_id / m_loc;
      const std::size_t ket_st = pair_id % m_loc;
      std::pmr::vector<NDArray<const T>> amp_views(&pmr);
      amp_views.reserve(kChannels);
      for (std::size_t ch = 0; ch < kChannels; ++ch) {
        const auto& desc =
            kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
        amp_views.emplace_back(
            amp_per_state[ket_st][ch].Span(),
            std::span<const std::size_t>(ch_shapes[ch]).first(desc.arity),
            std::span<const std::ptrdiff_t>(ch_strides[ch]).first(desc.arity));
      }

      auto run_off = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints_loc, rdm3_pairs[pair_id], amp_views, allocator,
            options.workspace_limit, [&](const auto& ws) {
              std::array<std::optional<NDArray<const T>>, kChannels>
                  out_views{};
              for (std::size_t ch = 0; ch < kChannels; ++ch) {
                const auto slot = Meta::kOutputIndex[ch];
                if (slot != Meta::kEmptyOutput) {
                  out_views[ch] = ws.Output(slot);
                }
              }
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto& oc = oclasses[c];
                if (oc.r == 0 || oc.n_tuples == 0)
                  continue;
                const auto d_act = oc.d_raw / m_loc;
                auto g_tmp =
                    AllocateSolverBuffer<T>(allocator, oc.n_tuples * d_act);
                std::ranges::fill(g_tmp.Span(), T{});
                ICGatherChannelsToClass<T>(
                    c, oc.tuples, ints_loc.dims, out_views,
                    NDArray<T, 2>(g_tmp.Span(), {oc.n_tuples, d_act}));
                for (std::size_t t = 0; t < oc.n_tuples; ++t) {
                  auto* dst = sigma_prim[c].Span().data() + t * oc.d_raw +
                              bra_st * d_act;
                  const auto* src = g_tmp.Span().data() + t * d_act;
                  for (std::size_t mu = 0; mu < d_act; ++mu) {
                    dst[mu] += src[mu];
                  }
                }
              }
            });
      };
      if constexpr (kSpinor) {
        run_off.template
        operator()<ICSpinorCASPT2OffDiagData, ICSpinorCASPT2OffDiagMeta>();
      } else {
        run_off.template
        operator()<ICScalarCASPT2OffDiagData, ICScalarCASPT2OffDiagMeta>();
      }
    }

    // Reduce across MPI ranks and project back into orth basis:
    //   ay_c[t, :] += X_c^H * sigma_prim[c][t, :]
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;
      if (n_ranks > 1)
        context->Sum(sigma_prim[c].Span());
      // ay[n_tuples, r] += sigma_prim[n_tuples, d_raw] * conj(X)[d_raw, r]
      // Note: (X^H * v)^T = v^T * conj(X)!
      auto x_conj = AllocateSolverBuffer<T>(allocator, oc.d_raw * oc.r);
      const auto x_v = oc.metric.Transform();
      for (std::size_t a = 0; a < oc.d_raw; ++a)
        for (std::size_t p = 0; p < oc.r; ++p)
          x_conj.Span()[a * oc.r + p] = ArrayConjugate(x_v.At({a, p}));
      MatmulInto(
          NDArray<const T, 2>(sigma_prim[c].Span(), {oc.n_tuples, oc.d_raw}),
          NDArray<const T, 2>(x_conj.Span(), {oc.d_raw, oc.r}),
          NDArray<T, 2>(ay_out.subspan(oc.offset, oc.n_tuples * oc.r),
                        {oc.n_tuples, oc.r}),
          {}, T{1}, T{1});
    }
  };

  // Diagonal-block exact inverse preconditioner:
  //   mode 0 (none/real): (F_orth + (delta_orb - e0 + eta) I)^{-1}
  //   mode 1 (imaginary): ((F_orth + (delta_orb - e0) I)^2 + sigma^2 I)^{-1}
  auto apply_diag_precond =
      [&](std::span<const OrthClassData> oclasses, double e0_shift,
          bool imag_sq_mode, double shift_val, std::span<const T> r_in,
          std::span<T> z_out, double& min_den_out, double& min_abs_den_out) {
        std::ranges::fill(z_out, T{});
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto& oc = oclasses[c];
          if (oc.r == 0 || oc.n_tuples == 0)
            continue;
          const NDArray<const T, 2> z_mat(oc.z_eig.Span(), {oc.r, oc.r});
          // z_conj = conj(Z) so row-batched r * conj(Z) = (Z^H * r^T)^T!
          auto z_conj = AllocateSolverBuffer<T>(allocator, oc.r * oc.r);
          for (std::size_t a = 0; a < oc.r; ++a)
            for (std::size_t p = 0; p < oc.r; ++p)
              z_conj.Span()[a * oc.r + p] = ArrayConjugate(z_mat.At({a, p}));
          auto tmp = AllocateSolverBuffer<T>(allocator, oc.n_tuples * oc.r);
          MatmulInto(
              NDArray<const T, 2>(r_in.subspan(oc.offset, oc.n_tuples * oc.r),
                                  {oc.n_tuples, oc.r}),
              NDArray<const T, 2>(z_conj.Span(), {oc.r, oc.r}),
              NDArray<T, 2>(tmp.Span(), {oc.n_tuples, oc.r}));
          for (std::size_t t = 0; t < oc.n_tuples; ++t) {
            const double d_orb = oc.tuples[t].delta_orb - e0_shift;
            for (std::size_t p = 0; p < oc.r; ++p) {
              const double d0 = oc.spec.Span()[p] + d_orb;
              min_den_out = std::min(min_den_out, d0);
              min_abs_den_out = std::min(min_abs_den_out, std::abs(d0));
              double eff_den = 0.0;
              if (imag_sq_mode) {
                eff_den = d0 * d0 + shift_val * shift_val;
              } else {
                eff_den = d0 + shift_val;
              }
              ArrayRequire(std::isfinite(eff_den) &&
                               std::abs(eff_den) >
                                   options.singular_denominator_tolerance,
                           ArrayErrorCode::kNumeric);
              tmp.Span()[t * oc.r + p] /= T(eff_den);
            }
          }
          // Back-transform: z_out = tmp * Z^T = (Z * tmp^T)^T
          MatmulInto(NDArray<const T, 2>(tmp.Span(), {oc.n_tuples, oc.r}),
                     z_mat.TransposeView({1, 0}),
                     NDArray<T, 2>(z_out.subspan(oc.offset, oc.n_tuples * oc.r),
                                   {oc.n_tuples, oc.r}));
        }
      };

  // Solve one column K for given oclasses, b_orth, e0_shift, rdm3_pairs!
  auto solve_one_column = [&](const ICMOIntegrals<T>& ints_loc,
                              const ICReference<T>& ref_loc,
                              std::span<const ICReferenceRDM<T>> rdm3_pairs,
                              std::span<const OrthClassData> oclasses,
                              std::size_t n_orth, double e0_shift,
                              std::span<const T> b_orth, std::span<T> y_sol,
                              std::span<T> ay_unshifted, std::size_t& iters_acc,
                              double& max_res_acc, double& min_den_acc,
                              double& min_abs_den_acc) {
    std::ranges::fill(y_sol, T{});
    std::ranges::fill(ay_unshifted, T{});
    if (n_orth == 0)
      return;

    auto neg_b = AllocateSolverBuffer<T>(allocator, n_orth);
    for (std::size_t i = 0; i < n_orth; ++i)
      neg_b.Span()[i] = -b_orth[i];

    const bool is_imag = (options.shift_kind == CASPT2ShiftKind::kImaginary) &&
                         (options.shift > 0.0);
    const double real_shift =
        (options.shift_kind == CASPT2ShiftKind::kReal) ? options.shift : 0.0;

    if (!options.full_fock) {
      // CASPT2-D: exact single-shot direct solve via intra-class eigensystem!
      if (is_imag) {
        // y = -(A_D^2 + sigma^2 I)^{-1} A_D b
        auto ab = AllocateSolverBuffer<T>(allocator, n_orth);
        apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                             neg_b.Span(), ab.Span(), false);
        apply_diag_precond(oclasses, e0_shift, true, options.shift, ab.Span(),
                           y_sol, min_den_acc, min_abs_den_acc);
      } else {
        apply_diag_precond(oclasses, e0_shift, false, real_shift, neg_b.Span(),
                           y_sol, min_den_acc, min_abs_den_acc);
      }
      apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                           y_sol, ay_unshifted, false);
      return;
    }

    // Full Fock: matrix-free right-preconditioned GMRES!
    if (!is_imag) {
      auto apply_op = [&](std::span<const T> x, std::span<T> out) {
        apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                             x, out, true);
        if (real_shift != 0.0) {
          for (std::size_t i = 0; i < n_orth; ++i) {
            out[i] += T(real_shift) * x[i];
          }
        }
      };
      auto apply_pre = [&](std::span<const T> r, std::span<T> z) {
        apply_diag_precond(oclasses, e0_shift, false, real_shift, r, z,
                           min_den_acc, min_abs_den_acc);
      };
      const auto [iters, rel] = CASPT2SolveGMRES<T>(
          n_orth, apply_op, apply_pre, neg_b.Span(), y_sol,
          options.residual_tolerance, options.max_iterations,
          options.gmres_restart, allocator);
      iters_acc += iters;
      max_res_acc = std::max(max_res_acc, rel);
      ArrayRequire(rel <= std::max(10.0 * options.residual_tolerance, 1e-6),
                   ArrayErrorCode::kNumeric);
      apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                           y_sol, ay_unshifted, true);
    } else {
      // Imaginary shift (Forsberg-Malmqvist):
      //   Solve strictly HPD (A^2 + sigma^2 I) y = -A b!
      auto rhs_im = AllocateSolverBuffer<T>(allocator, n_orth);
      apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                           neg_b.Span(), rhs_im.Span(), true);
      auto tmp_a = AllocateSolverBuffer<T>(allocator, n_orth);
      const double sig2 = options.shift * options.shift;
      auto apply_op = [&](std::span<const T> x, std::span<T> out) {
        apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                             x, tmp_a.Span(), true);
        apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                             tmp_a.Span(), out, true);
        for (std::size_t i = 0; i < n_orth; ++i) {
          out[i] += T(sig2) * x[i];
        }
      };
      auto apply_pre = [&](std::span<const T> r, std::span<T> z) {
        apply_diag_precond(oclasses, e0_shift, true, options.shift, r, z,
                           min_den_acc, min_abs_den_acc);
      };
      const auto [iters, rel] = CASPT2SolveGMRES<T>(
          n_orth, apply_op, apply_pre, rhs_im.Span(), y_sol,
          options.residual_tolerance, options.max_iterations,
          options.gmres_restart, allocator);
      iters_acc += iters;
      max_res_acc = std::max(max_res_acc, rel);
      ArrayRequire(rel <= std::max(10.0 * options.residual_tolerance, 1e-6),
                   ArrayErrorCode::kNumeric);
      apply_full_fock_orth(ints_loc, ref_loc, rdm3_pairs, oclasses, e0_shift,
                           y_sol, ay_unshifted, true);
    }
  };

  // Diagonal active occupations for optional IPEA
  auto fill_occ = [&](NDArray<const T, 2> r1, Buffer<double>& occ) {
    occ = AllocateSolverBuffer<double>(allocator, na);
    for (std::size_t a = 0; a < na; ++a)
      occ.Span()[a] = std::real(r1.At({a, a}));
  };

  auto heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), heff.Span().begin());
  double min_den_global = std::numeric_limits<double>::infinity();
  double min_abs_den_global = std::numeric_limits<double>::infinity();

  if (use_msmr) {
    // ========================================================================
    // Path A: SS-CASPT2 (M=1), XMS-CASPT2 (MS-MR), or MS-CASPT2 (MS-MR)
    // ========================================================================
    const auto bundle =
        ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(), eps_e.Span(),
                           allocator, context, options.workspace_limit);
    Buffer<double> n_occ;
    fill_occ(fock_rdm1, n_occ);

    std::pmr::vector<OrthClassData> oclasses(&pmr);
    std::size_t n_orth = 0;
    build_orth_classes(ints, bundle, eps_i.Span(), eps_e.Span(), n_occ.Span(),
                       oclasses, n_orth);

    // Precompute 1..3-TRDMs for full_fock matvec
    std::pmr::vector<ICReferenceRDM<T>> rdm3_pairs(&pmr);
    if (options.full_fock) {
      rdm3_pairs.resize(n_m * n_m);
      for (std::size_t b = 0; b < n_m; ++b) {
        for (std::size_t k = b; k < n_m; ++k) {
          rdm3_pairs[b * n_m + k] = ref.ComputeRDM(b, k, 3, allocator, context);
          if (b != k) {
            rdm3_pairs[k * n_m + b] =
                rdm3_pairs[b * n_m + k].MakeAdjoint(allocator);
          }
        }
      }
    }

    // Build orthonormalized RHS matrix B_orth [n_orth, n_m] (column-major per
    // state)
    std::pmr::vector<Buffer<T>> b_cols(&pmr), y_cols(&pmr), ay_cols(&pmr);
    b_cols.reserve(n_m);
    y_cols.reserve(n_m);
    ay_cols.reserve(n_m);
    for (std::size_t k = 0; k < n_m; ++k) {
      b_cols.push_back(AllocateSolverBuffer<T>(allocator, n_orth));
      y_cols.push_back(AllocateSolverBuffer<T>(allocator, n_orth));
      ay_cols.push_back(AllocateSolverBuffer<T>(allocator, n_orth));
      std::ranges::fill(b_cols.back().Span(), T{});
    }

    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      const auto& blk = bundle.classes[c];
      auto& rep = res.class_reports[c];
      rep.sector = ICClassSector<T>(c);
      rep.name = ICClassName<T>(c);
      rep.raw_active_dim = oc.d_raw;
      rep.kept_active_dim = oc.r;
      rep.n_tuples = oc.n_tuples;
      rep.metric_herm_defect = blk.metric_herm_defect;
      rep.active_fock_herm_defect = blk.active_fock_herm_defect;
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;

      auto xtb = AllocateSolverBuffer<T>(allocator, oc.r * n_m);
      for (std::size_t t = 0; t < oc.n_tuples; ++t) {
        const NDArray<const T, 2> v_src(
            blk.source.Span().subspan(t * oc.d_raw * n_m, oc.d_raw * n_m),
            {oc.d_raw, n_m});
        rep.max_null_rhs = std::max(
            rep.max_null_rhs, oc.metric.CheckNullSpaceRhs(
                                  v_src, options.metric.null_rhs_tolerance));
        MatmulInto(oc.metric.Transform().Adjoint(), v_src,
                   NDArray<T, 2>(xtb.Span(), {oc.r, n_m}));
        for (std::size_t k = 0; k < n_m; ++k) {
          for (std::size_t p = 0; p < oc.r; ++p) {
            b_cols[k].Span()[oc.offset + t * oc.r + p] =
                xtb.Span()[p * n_m + k];
          }
        }
      }
    }

    for (std::size_t k = 0; k < n_m; ++k) {
      solve_one_column(ints, ref, rdm3_pairs, oclasses, n_orth,
                       e0_vals.Span()[k], b_cols[k].Span(), y_cols[k].Span(),
                       ay_cols[k].Span(), res.total_iterations,
                       res.max_solver_residual, min_den_global,
                       min_abs_den_global);
    }

    // Assemble exact Hermitian multistate Hylleraas H_eff:
    //   H_eff[I, J] = H_ref[I, J]
    //                 + 1/2 (b_I^H y_J + y_I^H b_J)
    //                 + 1/2 (y_I^H (A_J y_J + b_J) + (A_I y_I + b_I)^H y_J)
    // Wait: check consistency!
    //   For A_J y_J = (F_orth - e0_J I) y_J:
    //   - unshifted (A_J y_J + b_J = 0): reduces identically to H_ref + 1/2
    //   (B^H Y + Y^H B).
    //   - real shift (A_J y_J + b_J = -eta y_J): reduces to H_ref + 1/2 (B^H Y
    //   + Y^H B) - eta Y^H Y.
    //   - imag shift (M=1): reduces to H_ref + y^H A y + 2 Re(b^H y) (exact
    //   Forsberg-Malmqvist Hylleraas!).
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        const T bi_yj = CASPT2Dot<T>(b_cols[i].Span(), y_cols[j].Span());
        const T yi_bj = CASPT2Dot<T>(y_cols[i].Span(), b_cols[j].Span());
        T shift_ij{};
        for (std::size_t q = 0; q < n_orth; ++q) {
          const T rj = ay_cols[j].Span()[q] + b_cols[j].Span()[q];
          const T ri = ay_cols[i].Span()[q] + b_cols[i].Span()[q];
          shift_ij += ArrayConjugate(y_cols[i].Span()[q]) * rj +
                      ArrayConjugate(ri) * y_cols[j].Span()[q];
        }
        heff.Span()[i * n_m + j] += T{0.5} * (bi_yj + yi_bj + shift_ij);
      }
    }

    // Per-class diagonal energy decomposition & diagnostics
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      auto& rep = res.class_reports[c];
      if (oc.r == 0 || oc.n_tuples == 0)
        continue;
      double cls_e = 0.0;
      double c_min_d = std::numeric_limits<double>::infinity();
      double c_min_abs_d = std::numeric_limits<double>::infinity();
      for (std::size_t k = 0; k < n_m; ++k) {
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          const double d_orb = oc.tuples[t].delta_orb - e0_vals.Span()[k];
          for (std::size_t p = 0; p < oc.r; ++p) {
            const double d0 = oc.spec.Span()[p] + d_orb;
            c_min_d = std::min(c_min_d, d0);
            c_min_abs_d = std::min(c_min_abs_d, std::abs(d0));
          }
          const auto off = oc.offset + t * oc.r;
          for (std::size_t p = 0; p < oc.r; ++p) {
            const T bv = b_cols[k].Span()[off + p];
            const T yv = y_cols[k].Span()[off + p];
            const T ayv = ay_cols[k].Span()[off + p];
            cls_e += std::real(ArrayConjugate(yv) * ayv) +
                     2.0 * std::real(ArrayConjugate(bv) * yv);
          }
        }
      }
      rep.energy = cls_e / static_cast<double>(n_m);
      rep.min_denominator = std::isfinite(c_min_d) ? c_min_d : 0.0;
      rep.min_abs_denominator = std::isfinite(c_min_abs_d) ? c_min_abs_d : 0.0;
      res.sector_energies[static_cast<std::size_t>(rep.sector)] += rep.energy;
    }

    if (n_m == 1) {
      res.e_projected =
          std::real(CASPT2Dot<T>(b_cols[0].Span(), y_cols[0].Span()));
      const double e_hyll = std::real(heff.Span()[0] - ref.h_ref.Span()[0]);
      res.e_shift_correction = e_hyll - res.e_projected;
    }
  } else {
    // ========================================================================
    // Path B: Multistate SS-SR (MS-CASPT2 or XMS-CASPT2 with SS-SR contraction)
    // ========================================================================
    // Solve each state K independently in its own SS contracted space (using
    // state-specific Fock F^(K) for MS-CASPT2, or common SA Fock for
    // XMS-CASPT2), then assemble cross-state H_eff couplings:
    //   Y[I, K] = <Psi_I | (H - E_closed) | Psi_K^(1)> = (B^(K,I))^H T_K
    //   N[I, K] = <Psi_I^(1) | Psi_K^(1)> = T_I^H S^(I,K) T_K.
    const auto full_bundle = ICPrepareBundle<T>(
        ints, ref,
        ICPrepareFlags{.need_metric = true,
                       .need_dyall = false,
                       .need_active_fock = !use_state_specific_fock,
                       .need_rhs = true,
                       .max_rdm_rank = 4},
        eps_i.Span(), eps_e.Span(), allocator, context,
        options.workspace_limit);

    // Store lifted primitive amplitudes T_K[c] [n_tuples_c, d_act_c] in common
    // (SA-semicanonical) orbital frame when !use_state_specific_fock, or
    // compute cross-state couplings directly inside state K's frame when
    // use_state_specific_fock!
    auto y_mat = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    auto n_mat = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(y_mat.Span(), T{});
    std::ranges::fill(n_mat.Span(), T{});

    // For common-frame XMS-SS-SR, keep T_prim per state for exact T_I^H S^{IK}
    // T_K.
    std::pmr::vector<std::array<Buffer<T>, kClasses>> t_prim_all(&pmr);
    t_prim_all.resize(n_m);
    // Also track each state's own Hylleraas shift correction on diagonal (I ==
    // K)
    auto diag_shift_corr = AllocateSolverBuffer<double>(allocator, n_m);
    std::ranges::fill(diag_shift_corr.Span(), 0.0);

    for (std::size_t k = 0; k < n_m; ++k) {
      const std::array sel_k{k};
      const auto ref_k = ref.Subset(sel_k, ints, allocator, context);
      auto ints_k = CASPT2CloneIntegrals(ints_in, allocator);
      Buffer<double> ei_k, ee_k;
      Buffer<double> n_occ_k;
      double e0_k = e0_vals.Span()[k];
      if (use_state_specific_fock) {
        const auto r1_k = ref_k.ComputeRDM(0, 0, 1, allocator, context);
        const NDArray<const T, 2> r1_view(r1_k.rdm1.Span(), {na, na});
        CASPT2PrepareFockAndOrbitals(ints_k, r1_view, options.semicanonicalize,
                                     allocator, ei_k, ee_k, context);
        fill_occ(r1_view, n_occ_k);
        const auto f_aa_k = ints_k.FockBlock(MROrbitalDomain::kActive,
                                             MROrbitalDomain::kActive);
        T acc{};
        for (std::size_t u = 0; u < na; ++u)
          for (std::size_t v = 0; v < na; ++v)
            acc += f_aa_k.At({u, v}) * r1_view.At({u, v});
        e0_k = std::real(acc);
        res.fock_e0.Span()[k] = e0_k;
      } else {
        ints_k = CASPT2CloneIntegrals(ints, allocator);
        ei_k = AllocateSolverBuffer<double>(allocator, eps_i.Size());
        ee_k = AllocateSolverBuffer<double>(allocator, eps_e.Size());
        std::ranges::copy(eps_i.Span(), ei_k.Span().begin());
        std::ranges::copy(eps_e.Span(), ee_k.Span().begin());
        fill_occ(fock_rdm1, n_occ_k);
      }

      const auto bdl_k = ICPrepareBundle<T>(ints_k, ref_k, prep_flags,
                                            ei_k.Span(), ee_k.Span(), allocator,
                                            context, options.workspace_limit);
      std::pmr::vector<OrthClassData> oclasses_k(&pmr);
      std::size_t n_orth_k = 0;
      build_orth_classes(ints_k, bdl_k, ei_k.Span(), ee_k.Span(),
                         n_occ_k.Span(), oclasses_k, n_orth_k);

      std::pmr::vector<ICReferenceRDM<T>> rdm3_k(&pmr);
      if (options.full_fock) {
        rdm3_k.push_back(ref_k.ComputeRDM(0, 0, 3, allocator, context));
      }

      auto b_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      auto y_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      auto ay_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      std::ranges::fill(b_k.Span(), T{});
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& oc = oclasses_k[c];
        const auto& blk = bdl_k.classes[c];
        if (k == 0) {
          res.class_reports[c].sector = ICClassSector<T>(c);
          res.class_reports[c].name = ICClassName<T>(c);
          res.class_reports[c].raw_active_dim = oc.d_raw;
          res.class_reports[c].kept_active_dim = oc.r;
          res.class_reports[c].n_tuples = oc.n_tuples;
          res.class_reports[c].metric_herm_defect = blk.metric_herm_defect;
          res.class_reports[c].active_fock_herm_defect =
              blk.active_fock_herm_defect;
        }
        if (oc.r == 0 || oc.n_tuples == 0)
          continue;
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          const NDArray<const T, 2> v_src(
              blk.source.Span().subspan(t * oc.d_raw, oc.d_raw), {oc.d_raw, 1});
          res.class_reports[c].max_null_rhs =
              std::max(res.class_reports[c].max_null_rhs,
                       oc.metric.CheckNullSpaceRhs(
                           v_src, options.metric.null_rhs_tolerance));
          MatmulInto(
              oc.metric.Transform().Adjoint(), v_src,
              NDArray<T, 2>(b_k.Span().subspan(oc.offset + t * oc.r, oc.r),
                            {oc.r, 1}));
        }
      }

      solve_one_column(ints_k, ref_k, rdm3_k, oclasses_k, n_orth_k, e0_k,
                       b_k.Span(), y_k.Span(), ay_k.Span(),
                       res.total_iterations, res.max_solver_residual,
                       min_den_global, min_abs_den_global);

      // Diagonal Hylleraas shift correction for state k
      const double e_proj_k = std::real(CASPT2Dot<T>(b_k.Span(), y_k.Span()));
      const double e_hyll_k =
          std::real(CASPT2Dot<T>(y_k.Span(), ay_k.Span())) + 2.0 * e_proj_k;
      diag_shift_corr.Span()[k] = e_hyll_k - e_proj_k;

      // Lift y_k -> T_prim_k [n_tuples, d_act] per class
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& oc = oclasses_k[c];
        if (oc.r == 0 || oc.n_tuples == 0)
          continue;
        t_prim_all[k][c] =
            AllocateSolverBuffer<T>(allocator, oc.n_tuples * oc.d_raw);
        MatmulInto(
            NDArray<const T, 2>(
                y_k.Span().subspan(oc.offset, oc.n_tuples * oc.r),
                {oc.n_tuples, oc.r}),
            oc.metric.Transform().TransposeView({1, 0}),
            NDArray<T, 2>(t_prim_all[k][c].Span(), {oc.n_tuples, oc.d_raw}));
      }

      // Compute Y[i, k] = <Psi_i | (H - E_closed) | Psi_k^(1)> = (B_k^(k, i))^H
      // T_k
      if (!use_state_specific_fock) {
        // Common orbital frame: full_bundle already has B^(k, i) for all i!
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto& oc = oclasses_k[c];
          if (oc.r == 0 || oc.n_tuples == 0)
            continue;
          const auto& fblk = full_bundle.classes[c];
          const auto d = fblk.d_act;
          const auto md = n_m * d;
          for (std::size_t t = 0; t < oc.n_tuples; ++t) {
            const auto* tk = t_prim_all[k][c].Span().data() + t * d;
            for (std::size_t i = 0; i < n_m; ++i) {
              T acc{};
              for (std::size_t mu = 0; mu < d; ++mu) {
                const T b_ki =
                    fblk.source.Span()[(t * md + (k * d + mu)) * n_m + i];
                acc += ArrayConjugate(b_ki) * tk[mu];
              }
              y_mat.Span()[i * n_m + k] += acc;
              if (i == k) {
                res.class_reports[c].energy +=
                    std::real(acc) / static_cast<double>(n_m);
              }
            }
          }
        }
      } else {
        // State-specific Fock frame ints_k: evaluate RHS for pairs (k, i) in
        // ints_k!
        for (std::size_t i = 0; i < n_m; ++i) {
          if (i == k) {
            y_mat.Span()[k * n_m + k] = T(e_proj_k);
            continue;
          }
          const auto rdm_ki = ref.ComputeRDM(k, i, 3, allocator, context);
          auto eval_rhs = [&]<class Data, class Meta>() {
            ICMRExecuteProgram<T, Data>(
                ints_k, rdm_ki, {}, allocator, options.workspace_limit,
                [&](const auto& ws) {
                  std::array<std::optional<NDArray<const T>>, kChannels>
                      ch_views{};
                  for (std::size_t ch = 0; ch < kChannels; ++ch) {
                    const auto slot = Meta::kOutputIndex[ch];
                    if (slot != Meta::kEmptyOutput)
                      ch_views[ch] = ws.Output(slot);
                  }
                  for (std::size_t c = 0; c < kClasses; ++c) {
                    const auto& oc = oclasses_k[c];
                    if (oc.r == 0 || oc.n_tuples == 0)
                      continue;
                    auto b_ki_buf = AllocateSolverBuffer<T>(
                        allocator, oc.n_tuples * oc.d_raw);
                    std::ranges::fill(b_ki_buf.Span(), T{});
                    ICGatherChannelsToClass<T>(
                        c, oc.tuples, ints_k.dims, ch_views,
                        NDArray<T, 2>(b_ki_buf.Span(),
                                      {oc.n_tuples, oc.d_raw}));
                    y_mat.Span()[i * n_m + k] +=
                        CASPT2Dot<T>(b_ki_buf.Span(), t_prim_all[k][c].Span());
                  }
                });
          };
          if constexpr (kSpinor) {
            eval_rhs.template operator()<ICSpinorRHSData, ICSpinorRHSMeta>();
          } else {
            eval_rhs.template operator()<ICScalarRHSData, ICScalarRHSMeta>();
          }
        }
      }
    }

    // For common-frame real shift in SS-SR, also compute exact cross-state N[i,
    // k] = T_i^H S^{ik} T_k
    const bool apply_real_shift_n =
        (options.shift_kind == CASPT2ShiftKind::kReal) &&
        (options.shift > 0.0) && !use_state_specific_fock;
    if (apply_real_shift_n) {
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& fblk = full_bundle.classes[c];
        const auto d = fblk.d_act;
        const auto md = n_m * d;
        if (d == 0 || fblk.n_tuples == 0)
          continue;
        for (std::size_t i = 0; i < n_m; ++i) {
          if (t_prim_all[i][c].Size() == 0)
            continue;
          for (std::size_t k = 0; k < n_m; ++k) {
            if (t_prim_all[k][c].Size() == 0)
              continue;
            auto s_ik = AllocateSolverBuffer<T>(allocator, d * d);
            for (std::size_t a = 0; a < d; ++a)
              for (std::size_t b = 0; b < d; ++b)
                s_ik.Span()[a * d + b] =
                    fblk.metric.Span()[(i * d + a) * md + (k * d + b)];
            auto stk = AllocateSolverBuffer<T>(allocator, fblk.n_tuples * d);
            MatmulInto(
                NDArray<const T, 2>(t_prim_all[k][c].Span(),
                                    {fblk.n_tuples, d}),
                NDArray<const T, 2>(s_ik.Span(), {d, d}).TransposeView({1, 0}),
                NDArray<T, 2>(stk.Span(), {fblk.n_tuples, d}));
            n_mat.Span()[i * n_m + k] +=
                CASPT2Dot<T>(t_prim_all[i][c].Span(), stk.Span());
          }
        }
      }
    }

    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t k = 0; k < n_m; ++k) {
        heff.Span()[i * n_m + k] +=
            T{0.5} * (y_mat.Span()[i * n_m + k] +
                      ArrayConjugate(y_mat.Span()[k * n_m + i]));
        if (apply_real_shift_n) {
          heff.Span()[i * n_m + k] -=
              T(options.shift) * n_mat.Span()[i * n_m + k];
        } else if (i == k) {
          heff.Span()[i * n_m + k] += T(diag_shift_corr.Span()[i]);
        }
      }
    }
    for (std::size_t c = 0; c < kClasses; ++c) {
      res.sector_energies[static_cast<std::size_t>(
          res.class_reports[c].sector)] += res.class_reports[c].energy;
    }
  }

  // Finalize H_eff eigensolve
  res.h_eff = std::move(heff);
  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(ref.cas_energies.Span(), res.ref_energies.Span().begin());
  res.total_energies = AllocateSolverBuffer<double>(allocator, n_m);
  res.corr_energies = AllocateSolverBuffer<double>(allocator, n_m);
  res.complex_eigenvalues =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m);
  res.mixing_vectors = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  res.left_vectors =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m * n_m);
  res.right_vectors =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m * n_m);

  ICEffectiveOptions eff_opts = options.effective;
  eff_opts.mode = ICEffectiveMode::kHermitian;
  res.effective_report = SolveEffectiveHamiltonianInto<T>(
      NDArray<const T, 2>(res.h_eff.Span(), {n_m, n_m}),
      NDArray<double, 1>(res.total_energies.Span(), {n_m}),
      NDArray<std::complex<double>, 1>(res.complex_eigenvalues.Span(), {n_m}),
      NDArray<T, 2>(res.mixing_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.left_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.right_vectors.Span(), {n_m, n_m}),
      allocator, eff_opts);

  for (std::size_t i = 0; i < n_m; ++i) {
    res.corr_energies.Span()[i] =
        res.total_energies.Span()[i] - res.ref_energies.Span()[i];
  }
  res.min_abs_denominator =
      std::isfinite(min_abs_den_global) ? min_abs_den_global : 0.0;
  res.intruder_warning =
      std::isfinite(min_abs_den_global) &&
      (min_abs_den_global < options.intruder_warning_tolerance);
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// High-level molecular CASPT2 facade composable directly from HF + MCSCFResult.
template <class HF, std::size_t targets, LapackScalar T>
class CASPT2 {
  static constexpr bool kSpinor = !std::same_as<T, double>;

 public:
  CASPT2(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : hf_(hf), mcscf_(mcscf) {}

  CASPT2Result<T> Run(const CASPT2Options& options = {}) const {
    Runtime runtime;
    ExecutionContext context(runtime);
    auto res = Run(context, options);
    context.Close();
    runtime.Shutdown();
    return res;
  }

  CASPT2Result<T> Run(ExecutionContext& context,
                      const CASPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    options.Validate(kSpinor);
    const auto allocator = mcscf_.reference.Molecule().GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    const CITrialOrbitals<T>* trial =
        mcscf_.frame.has_value() ? &(*mcscf_.frame) : nullptr;
    ICMOIntegrals<T> ints;
    if constexpr (!kSpinor) {
      ints = ICMOIntegrals<double>::FromMolecularSpatialHF(
          context, hf_, mcscf_.reference, partition, ICIntegralDemand::kCASPT2,
          allocator, trial, options.integral_backend);
    } else {
      ints = ICMOIntegrals<std::complex<double>>::FromMolecularSpinor2CHF(
          context, hf_, mcscf_.reference, partition, ICIntegralDemand::kCASPT2,
          allocator, trial, options.integral_backend);
    }
    const auto full_ref =
        ICReference<T>::FromMCSCF(mcscf_, ints, allocator, &context);
    if (model_subset.empty()) {
      return RunCASPT2<T>(ints, full_ref, options, allocator, &context);
    }
    const auto sub_ref =
        full_ref.Subset(model_subset, ints, allocator, &context);
    const NDArray<const T, 2> sa_rdm1(full_ref.sa_rdm1.Span(),
                                      {full_ref.n_active, full_ref.n_active});
    return RunCASPT2<T>(ints, sub_ref, options, allocator, &context, sa_rdm1);
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
};

template <class HF, std::size_t targets, LapackScalar T>
CASPT2(const HF&, const MCSCFResult<targets, T>&) -> CASPT2<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_CASPT2_CASPT2_HPP
