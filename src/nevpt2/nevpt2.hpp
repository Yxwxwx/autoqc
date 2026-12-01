#ifndef AUTOQC_NEVPT2_NEVPT2_HPP
#define AUTOQC_NEVPT2_NEVPT2_HPP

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

#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class NEVPT2Variant : std::uint8_t {
  kSC = 0,   // Single-state strongly contracted NEVPT2
  kFIC = 1,  // Single-state fully/partially internally contracted NEVPT2
  kQDSCVanVleck = 2,  // Quasi-degenerate SC-NEVPT2, Hermitian Van Vleck H_eff
  kQDSCBloch = 3,     // Quasi-degenerate SC-NEVPT2, non-Hermitian Bloch H_eff
  kMSFIC_SSSR = 4,    // Multistate FIC-NEVPT2, SS-SR contraction
  kMSFIC_MSMR = 5,    // Multistate FIC-NEVPT2, MS-MR contraction
};

struct NEVPT2Options {
  NEVPT2Variant variant = NEVPT2Variant::kFIC;
  // Standard NEVPT2 uses shift = 0.0. Nonzero real shift applies the audited
  // shift correction H_eff = H_ref + 1/2 (B† T + T† B) - eta * T† S T in
  // FIC / MS-FIC variants (never silently applied by default).
  double shift = 0.0;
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
  double sc_norm_tolerance = 1e-14;
  double residual_tolerance = 1e-8;
  std::size_t state_index = 0;  // Target state for single-state SC/FIC
  bool semicanonicalize = true;
  std::size_t extra_frozen = 0;
  GtoBackend integral_backend = kGtoBackend;
  std::size_t workspace_limit = 512UZ * 1024 * 1024;

  void Validate() const {
    ArrayRequire(variant <= NEVPT2Variant::kMSFIC_MSMR,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(shift) && shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(
        std::isfinite(singular_denominator_tolerance) &&
            singular_denominator_tolerance > 0.0 &&
            std::isfinite(sc_norm_tolerance) && sc_norm_tolerance >= 0.0 &&
            std::isfinite(residual_tolerance) && residual_tolerance >= 0.0,
        ArrayErrorCode::kNumeric);
    metric.Validate();
    effective.Validate();
  }
};

struct NEVPT2ClassReport {
  ICSector sector = ICSector::kCCVV;
  std::string_view name{};
  double energy =
      0.0;  // SS class energy (or average diagonal correction for MS)
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  double min_denominator = 0.0;
  double min_abs_denominator = 0.0;
  double max_residual = 0.0;
  double max_null_rhs = 0.0;
  double metric_herm_defect = 0.0;
  double dyall_restoration_defect = 0.0;
};

template <LapackScalar T>
struct NEVPT2Result {
  NEVPT2Variant variant = NEVPT2Variant::kFIC;
  std::size_t n_states = 0;
  Buffer<double> ref_energies;
  Buffer<double> total_energies;
  Buffer<double> corr_energies;
  Buffer<std::complex<double>> complex_eigenvalues;
  Buffer<T> h_ref;           // [n_states, n_states]
  Buffer<T> h_eff;           // [n_states, n_states]
  Buffer<T> mixing_vectors;  // [n_states, n_states]
  Buffer<std::complex<double>> left_vectors;
  Buffer<std::complex<double>> right_vectors;
  ICEffectiveReport effective_report{};
  std::array<double, kICExternalSectorCount> sector_energies{};
  std::array<NEVPT2ClassReport, kICScalarFamilyCount> class_reports{};
  std::size_t class_report_count = 0;
  double e_ref = 0.0;
  double e_corr = 0.0;
  double e_total = 0.0;
  double wall_seconds = 0.0;
};

// Extended-precision rectangular congruence out = x^H * op * y.
template <LapackScalar T>
void NEVPT2ExtendedCongruenceRectInto(NDArray<const T, 2> x,
                                      NDArray<const T, 2> op,
                                      NDArray<const T, 2> y, NDArray<T, 2> out,
                                      Allocator allocator) {
  using Ext = ICMetricExtendedScalar<T>;
  const auto m = x.shape()[0], rx = x.shape()[1];
  const auto n = y.shape()[0], ry = y.shape()[1];
  ArrayRequire(op.shape()[0] == m && op.shape()[1] == n &&
                   out.shape()[0] == rx && out.shape()[1] == ry,
               ArrayErrorCode::kShape);
  if (rx == 0 || ry == 0)
    return;
  if (m > 256 || n > 256) {
    auto oy_buf = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, ry));
    const NDArray<T, 2> oy(oy_buf.Span(), {m, ry});
    MatmulInto(op, y, oy);
    MatmulInto(x.Adjoint(), oy.AsConst(), out);
    return;
  }
  auto oy_col = AllocateSolverBuffer<Ext>(allocator, m);
  for (std::size_t j = 0; j < ry; ++j) {
    for (std::size_t a = 0; a < m; ++a) {
      Ext acc{};
      for (std::size_t b = 0; b < n; ++b) {
        acc += Ext(op.At({a, b})) * Ext(y.At({b, j}));
      }
      oy_col.Data()[a] = acc;
    }
    for (std::size_t i = 0; i < rx; ++i) {
      Ext total{};
      for (std::size_t a = 0; a < m; ++a) {
        const Ext xa(x.At({a, i}));
        if constexpr (std::is_same_v<T, double>) {
          total += xa * oy_col.Data()[a];
        } else {
          total += std::conj(xa) * oy_col.Data()[a];
        }
      }
      if constexpr (std::is_same_v<T, double>) {
        out.At({i, j}) = static_cast<double>(total);
      } else {
        out.At({i, j}) =
            std::complex<double>(static_cast<double>(total.real()),
                                 static_cast<double>(total.imag()));
      }
    }
  }
}

// Helper: copy an ICMOIntegrals instance so per-row semicanonicalization in
// QD-SC-NEVPT2 or single-state solves never mutates the caller's integrals.
template <LapackScalar T>
ICMOIntegrals<T> NEVPT2CloneIntegrals(const ICMOIntegrals<T>& src,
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

// Helper: build quadratic form v^H * M * v for a square [d, d] matrix M.
template <LapackScalar T>
T NEVPT2QuadForm(std::span<const T> v, std::span<const T> m, std::size_t d) {
  T total{};
  for (std::size_t a = 0; a < d; ++a) {
    const T va = ArrayConjugate(v[a]);
    if (va == T{})
      continue;
    T row{};
    const auto* mp = m.data() + a * d;
    for (std::size_t b = 0; b < d; ++b) {
      row += mp[b] * v[b];
    }
    total += va * row;
  }
  return total;
}

// Helper: extract (eps_i, eps_e) diagonal Fock entries (or semicanonicalize).
template <LapackScalar T>
void NEVPT2PrepareFockAndOrbitals(ICMOIntegrals<T>& ints,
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

// Evaluate SC-NEVPT2 or QD-SC-NEVPT2 (Van Vleck or Bloch) for both scalar and
// spinor representations using the exact projected perturber representation
//   |chi_eta^I> = sum_mu h_mu^I(eta) O_{eta, mu} |Psi_I>,
//   N_eta^I = h^H S^{II} h,   D_eta^I = h^H K^{II} h + delta_orb^I * N_eta^I,
//   C_eta^{IJ} = h^H S^{IJ} h.
template <LapackScalar T>
NEVPT2Result<T> RunSCOrQDSCNEVPT2(const ICMOIntegrals<T>& ints_in,
                                  const ICReference<T>& ref_in,
                                  const NEVPT2Options& options,
                                  Allocator allocator,
                                  ExecutionContext* context) {
  const Timer<> timer;
  constexpr bool kSpinor = !std::same_as<T, double>;
  const bool is_ss = (options.variant == NEVPT2Variant::kSC);

  // Select single state for kSC or all states in ref_in for QD-SC.
  std::optional<ICReference<T>> ss_ref_opt;
  if (is_ss) {
    ArrayRequire(options.state_index < ref_in.n_states,
                 ArrayErrorCode::kBounds);
    const std::array sel{options.state_index};
    ss_ref_opt.emplace(ref_in.Subset(sel, ints_in, allocator, context));
  }
  const ICReference<T>& ref = is_ss ? *ss_ref_opt : ref_in;
  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  // Active S^{IJ} and K^{II} depend ONLY on active integrals (f_core_AA,
  // ERI_AAAA) and active CI states -> strictly invariant under I/E
  // semicanonicalization! Compute ONCE for all states!
  const std::array<double, 0> no_eps{};
  ICPrepareFlags prep_flags;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = true;
  prep_flags.dyall_diagonal_only = true;
  prep_flags.need_active_fock = false;
  prep_flags.need_rhs = false;
  prep_flags.max_rdm_rank = 4;
  const auto bundle =
      ICPrepareBundle<T>(ints_in, ref, prep_flags, no_eps, no_eps, allocator,
                         context, options.workspace_limit);

  // Extract diagonal-block S^{IJ} [d, d] and K^{II} [d, d] slices cleanly.
  auto get_tile = [&](const Buffer<T>& big, std::size_t d, std::size_t b,
                      std::size_t k, std::span<T> dst) {
    const auto md = n_m * d;
    for (std::size_t mu = 0; mu < d; ++mu) {
      const auto* src = big.Span().data() + (b * d + mu) * md + k * d;
      std::copy_n(src, d, dst.data() + mu * d);
    }
  };

  auto heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), heff.Span().begin());
  std::array<double, kICExternalSectorCount> sector_e{};
  std::array<double, kICExternalSectorCount> sector_min_den{};
  std::array<bool, kICExternalSectorCount> sector_has_den{};
  sector_min_den.fill(std::numeric_limits<double>::infinity());

  const std::size_t n_ranks = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Size())
                                  : 1UZ;
  const std::size_t my_rank = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Rank())
                                  : 0UZ;

  auto delta_heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::fill(delta_heff.Span(), T{});

  PmrResource pmr(allocator);
  // Pre-extract S^{IJ} and K^{II} tiles per class.
  for (std::size_t row = 0; row < n_m; ++row) {
    // Build state-specific semicanonical I/E integrals for row state `row`.
    auto rdm1_row = ref.ComputeRDM(row, row, 1, allocator, context);
    auto ints_row = NEVPT2CloneIntegrals(ints_in, allocator);
    Buffer<double> eps_i, eps_e;
    NEVPT2PrepareFockAndOrbitals(
        ints_row, NDArray<const T, 2>(rdm1_row.rdm1.Span(), {na, na}),
        options.semicanonicalize, allocator, eps_i, eps_e, context);

    if constexpr (kSpinor) {
      for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
        const auto& blk = bundle.classes[sec];
        const auto d = blk.d_act;
        if (d == 0)
          continue;
        const auto tuples = ICEnumerateExternalTuples<T>(
            sec, ints_row.dims, eps_i.Span(), eps_e.Span(), &pmr);
        if (tuples.empty())
          continue;

        auto k_ii = AllocateSolverBuffer<T>(allocator, d * d);
        // Use Hermitianized active commutator K_eff = F_D^{row,row} - E_act *
        // S^{row,row} (for exact eigenstates equals 1/2 (K_right + K_right†)).
        std::ranges::copy(blk.dyall_diag.Span().subspan(row * d * d, d * d),
                          k_ii.Span().begin());
        for (std::size_t a = 0; a < d; ++a) {
          for (std::size_t b = a; b < d; ++b) {
            const T v = T{0.5} * (k_ii.Span()[a * d + b] +
                                  ArrayConjugate(k_ii.Span()[b * d + a]));
            k_ii.Span()[a * d + b] = v;
            k_ii.Span()[b * d + a] = ArrayConjugate(v);
          }
        }
        auto s_tiles = AllocateSolverBuffer<T>(allocator, n_m * d * d);
        for (std::size_t col = 0; col < n_m; ++col) {
          get_tile(blk.metric, d, row, col,
                   s_tiles.Span().subspan(col * d * d, d * d));
        }

        auto h_vec = AllocateSolverBuffer<T>(allocator, d);
        for (std::size_t t = my_rank; t < tuples.size(); t += n_ranks) {
          ICFillSCPerturberCoeffInto<T>(sec, tuples[t], ints_row, h_vec.Span());
          const auto s_ii = s_tiles.Span().subspan(row * d * d, d * d);
          const double norm_sq =
              std::real(NEVPT2QuadForm<T>(h_vec.Span(), s_ii, d));
          if (norm_sq <= options.sc_norm_tolerance)
            continue;
          const double k_val =
              std::real(NEVPT2QuadForm<T>(h_vec.Span(), k_ii.Span(), d));
          const double denom = k_val / norm_sq + tuples[t].delta_orb;
          ArrayRequire(
              std::isfinite(denom) &&
                  std::abs(denom) > options.singular_denominator_tolerance,
              ArrayErrorCode::kNumeric);
          sector_has_den[sec] = true;
          sector_min_den[sec] = std::min(sector_min_den[sec], denom);
          for (std::size_t col = 0; col < n_m; ++col) {
            const T c_ij =
                (col == row)
                    ? T(norm_sq)
                    : NEVPT2QuadForm<T>(
                          h_vec.Span(),
                          s_tiles.Span().subspan(col * d * d, d * d), d);
            const T contrib = -c_ij / T(denom);
            delta_heff.Span()[row * n_m + col] += contrib;
            if (col == row) {
              sector_e[sec] += std::real(contrib) / static_cast<double>(n_m);
            }
          }
        }
      }
    } else {
      // Scalar spin-free SC-NEVPT2: pair (+) and (-) families on identical
      // external occupancies (i<=j, r<=s) into ONE perturber |chi_eta^I> so
      // N = N^+ + N^-, D = D^+ + D^-, matching Angeli (2002, 2004) / PySCF /
      // Block2!
      auto run_paired = [&](ICSector sec, ICScalarFamily f_plus,
                            std::optional<ICScalarFamily> f_minus) {
        const auto cp = static_cast<std::size_t>(f_plus);
        const auto dp = bundle.classes[cp].d_act;
        if (dp == 0)
          return;
        const auto tuples_p = ICEnumerateExternalTuples<double>(
            cp, ints_row.dims, eps_i.Span(), eps_e.Span(), &pmr);
        if (tuples_p.empty())
          return;

        auto kp = AllocateSolverBuffer<double>(allocator, dp * dp);
        std::ranges::copy(bundle.classes[cp].dyall_diag.Span().subspan(
                              row * dp * dp, dp * dp),
                          kp.Span().begin());
        for (std::size_t a = 0; a < dp; ++a)
          for (std::size_t b = a; b < dp; ++b) {
            const double v =
                0.5 * (kp.Span()[a * dp + b] + kp.Span()[b * dp + a]);
            kp.Span()[a * dp + b] = kp.Span()[b * dp + a] = v;
          }
        auto sp_tiles = AllocateSolverBuffer<double>(allocator, n_m * dp * dp);
        for (std::size_t col = 0; col < n_m; ++col)
          get_tile(bundle.classes[cp].metric, dp, row, col,
                   sp_tiles.Span().subspan(col * dp * dp, dp * dp));
        auto hp_vec = AllocateSolverBuffer<double>(allocator, dp);

        // Optional (-) partner
        std::size_t dm = 0;
        Buffer<double> km, sm_tiles, hm_vec;
        if (f_minus.has_value()) {
          const auto cm = static_cast<std::size_t>(*f_minus);
          dm = bundle.classes[cm].d_act;
          if (dm > 0) {
            km = AllocateSolverBuffer<double>(allocator, dm * dm);
            std::ranges::copy(bundle.classes[cm].dyall_diag.Span().subspan(
                                  row * dm * dm, dm * dm),
                              km.Span().begin());
            for (std::size_t a = 0; a < dm; ++a)
              for (std::size_t b = a; b < dm; ++b) {
                const double v =
                    0.5 * (km.Span()[a * dm + b] + km.Span()[b * dm + a]);
                km.Span()[a * dm + b] = km.Span()[b * dm + a] = v;
              }
            sm_tiles = AllocateSolverBuffer<double>(allocator, n_m * dm * dm);
            for (std::size_t col = 0; col < n_m; ++col)
              get_tile(bundle.classes[cm].metric, dm, row, col,
                       sm_tiles.Span().subspan(col * dm * dm, dm * dm));
            hm_vec = AllocateSolverBuffer<double>(allocator, dm);
          }
        }

        auto has_minus_for = [&](const ICExternalTuple& tup) -> bool {
          if (!f_minus.has_value() || dm == 0)
            return false;
          switch (*f_minus) {
            case ICScalarFamily::kCCVVMinus:
              return tup.idx[0] < tup.idx[1] && tup.idx[2] < tup.idx[3];
            case ICScalarFamily::kCAVVMinus:
              return tup.idx[1] < tup.idx[2];
            case ICScalarFamily::kCCAVMinus:
              return tup.idx[0] < tup.idx[1];
            case ICScalarFamily::kAAVVMinus:
            case ICScalarFamily::kCCAAMinus:
              return tup.idx[0] < tup.idx[1];
            default:
              return false;
          }
        };

        const auto sec_id = static_cast<std::size_t>(sec);
        for (std::size_t t = my_rank; t < tuples_p.size(); t += n_ranks) {
          const auto& tup = tuples_p[t];
          ICFillSCPerturberCoeffInto<double>(cp, tup, ints_row, hp_vec.Span());
          const auto sp_ii = sp_tiles.Span().subspan(row * dp * dp, dp * dp);
          double norm_sq = NEVPT2QuadForm<double>(hp_vec.Span(), sp_ii, dp);
          double k_val = NEVPT2QuadForm<double>(hp_vec.Span(), kp.Span(), dp);

          const bool use_m = has_minus_for(tup);
          if (use_m) {
            ICExternalTuple tup_m = tup;
            tup_m.pair_scale = 0.5;
            ICFillSCPerturberCoeffInto<double>(
                static_cast<std::size_t>(*f_minus), tup_m, ints_row,
                hm_vec.Span());
            const auto sm_ii = sm_tiles.Span().subspan(row * dm * dm, dm * dm);
            norm_sq += NEVPT2QuadForm<double>(hm_vec.Span(), sm_ii, dm);
            k_val += NEVPT2QuadForm<double>(hm_vec.Span(), km.Span(), dm);
          }
          if (norm_sq <= options.sc_norm_tolerance)
            continue;
          const double denom = k_val / norm_sq + tup.delta_orb;
          ArrayRequire(
              std::isfinite(denom) &&
                  std::abs(denom) > options.singular_denominator_tolerance,
              ArrayErrorCode::kNumeric);
          sector_has_den[sec_id] = true;
          sector_min_den[sec_id] = std::min(sector_min_den[sec_id], denom);
          for (std::size_t col = 0; col < n_m; ++col) {
            double c_ij = norm_sq;
            if (col != row) {
              c_ij = NEVPT2QuadForm<double>(
                  hp_vec.Span(),
                  sp_tiles.Span().subspan(col * dp * dp, dp * dp), dp);
              if (use_m) {
                c_ij += NEVPT2QuadForm<double>(
                    hm_vec.Span(),
                    sm_tiles.Span().subspan(col * dm * dm, dm * dm), dm);
              }
            }
            const double contrib = -c_ij / denom;
            delta_heff.Span()[row * n_m + col] += contrib;
            if (col == row) {
              sector_e[sec_id] += contrib / static_cast<double>(n_m);
            }
          }
        }
      };
      run_paired(ICSector::kCCVV, ICScalarFamily::kCCVVPlus,
                 ICScalarFamily::kCCVVMinus);
      run_paired(ICSector::kCAVV, ICScalarFamily::kCAVVPlus,
                 ICScalarFamily::kCAVVMinus);
      run_paired(ICSector::kCCAV, ICScalarFamily::kCCAVPlus,
                 ICScalarFamily::kCCAVMinus);
      run_paired(ICSector::kAAVV, ICScalarFamily::kAAVVPlus,
                 ICScalarFamily::kAAVVMinus);
      run_paired(ICSector::kCCAA, ICScalarFamily::kCCAAPlus,
                 ICScalarFamily::kCCAAMinus);
      run_paired(ICSector::kCAAV, ICScalarFamily::kCAAV, std::nullopt);
      run_paired(ICSector::kAAAV, ICScalarFamily::kAAAV, std::nullopt);
      run_paired(ICSector::kCAAA, ICScalarFamily::kCAAA, std::nullopt);
    }
  }

  if (n_ranks > 1) {
    context->Sum(delta_heff.Span());
    context->Sum(std::span<double>(sector_e));
  }
  for (std::size_t i = 0; i < n_m * n_m; ++i) {
    heff.Span()[i] += delta_heff.Span()[i];
  }

  // Finalize effective Hamiltonian & solve eigensystem.
  NEVPT2Result<T> res;
  res.variant = options.variant;
  res.n_states = n_m;
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), res.h_ref.Span().begin());
  res.h_eff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  if (options.variant == NEVPT2Variant::kQDSCVanVleck) {
    for (std::size_t i = 0; i < n_m; ++i)
      for (std::size_t j = 0; j < n_m; ++j)
        res.h_eff.Span()[i * n_m + j] =
            T{0.5} * (heff.Span()[i * n_m + j] +
                      ArrayConjugate(heff.Span()[j * n_m + i]));
  } else {
    std::ranges::copy(heff.Span(), res.h_eff.Span().begin());
  }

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
  eff_opts.mode = (options.variant == NEVPT2Variant::kQDSCBloch)
                      ? ICEffectiveMode::kNonHermitian
                      : ICEffectiveMode::kHermitian;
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
  res.sector_energies = sector_e;
  res.class_report_count = kICExternalSectorCount;
  for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
    auto& cr = res.class_reports[s];
    cr.sector = static_cast<ICSector>(s);
    cr.name = ICSectorName(cr.sector);
    cr.energy = sector_e[s];
    cr.min_denominator = sector_has_den[s] ? sector_min_den[s] : 0.0;
    cr.min_abs_denominator =
        sector_has_den[s] ? std::abs(sector_min_den[s]) : 0.0;
  }
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// Solve FIC-NEVPT2 or MS-FIC-NEVPT2 (SS-SR or MS-MR) directly from a prepared
// active-space bundle (allowing joint 6-root, true 4+2 grouped models, SS-SR vs
// MS-MR, and eta=0 vs eta=0.2 sweeps to share a single 1..4-RDM preparation!).
template <LapackScalar T>
NEVPT2Result<T> SolveFICOrMSFICFromPrepared(const ICMOIntegrals<T>& ints,
                                            const ICPreparedBundle<T>& bundle,
                                            std::span<const double> eps_i,
                                            std::span<const double> eps_e,
                                            const NEVPT2Options& options,
                                            Allocator allocator,
                                            ExecutionContext* context) {
  const Timer<> timer;
  constexpr std::size_t kClasses = ICClassCount<T>();
  const bool is_ss = (options.variant == NEVPT2Variant::kFIC);
  const bool is_msmr = (options.variant == NEVPT2Variant::kMSFIC_MSMR) || is_ss;
  const auto n_m = bundle.n_model;
  ArrayRequire(n_m > 0, ArrayErrorCode::kShape);

  // Diagonalize active_h_ref (M x M): H_act_ref * R = R * diag(e).
  auto e_act = AllocateSolverBuffer<double>(allocator, n_m);
  auto r_rot = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  {
    auto h_sym = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    for (std::size_t i = 0; i < n_m; ++i)
      for (std::size_t j = 0; j < n_m; ++j)
        h_sym.Span()[i * n_m + j] =
            T{0.5} * (bundle.active_h_ref.Span()[i * n_m + j] +
                      ArrayConjugate(bundle.active_h_ref.Span()[j * n_m + i]));
    const auto ws = EighWorkspace<T>(n_m);
    auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
    const int info =
        EighInto(NDArray<const T, 2>(h_sym.Span(), {n_m, n_m}),
                 NDArray<double, 1>(e_act.Span(), {n_m}),
                 NDArray<T, 2>(r_rot.Span(), {n_m, n_m}),
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
  }
  double e_origin = 0.0;
  if (is_msmr && options.metric.refine_gram) {
    for (std::size_t i = 0; i < n_m; ++i)
      e_origin += e_act.Span()[i];
    e_origin /= static_cast<double>(n_m);
  }
  auto e_shifted = AllocateSolverBuffer<double>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    e_shifted.Span()[i] = e_act.Span()[i] - e_origin;
  }

  const std::size_t n_ranks = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Size())
                                  : 1UZ;
  const std::size_t my_rank = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Rank())
                                  : 0UZ;

  auto y_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  auto n_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::fill(y_total.Span(), T{});
  std::ranges::fill(n_total.Span(), T{});

  NEVPT2Result<T> res;
  res.variant = options.variant;
  res.n_states = n_m;
  res.class_report_count = kClasses;
  PmrResource pmr(allocator);

  const NDArray<const T, 2> r_view(r_rot.Span(), {n_m, n_m});

  for (std::size_t c = 0; c < kClasses; ++c) {
    const auto& blk = bundle.classes[c];
    const auto d = blk.d_act;
    const auto md = blk.TotalActDim();
    auto& rep = res.class_reports[c];
    rep.sector = ICClassSector<T>(c);
    rep.name = ICClassName<T>(c);
    rep.raw_active_dim = md;
    rep.n_tuples = blk.n_tuples;
    rep.metric_herm_defect = blk.metric_herm_defect;
    rep.dyall_restoration_defect = blk.dyall_restoration_defect;

    if (md == 0 || blk.n_tuples == 0)
      continue;

    const auto tuples =
        ICEnumerateExternalTuples<T>(c, ints.dims, eps_i, eps_e, &pmr);

    auto y_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    auto n_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(y_cls.Span(), T{});
    std::ranges::fill(n_cls.Span(), T{});

    const NDArray<const T, 2> s_full(blk.metric.Span(), {md, md});
    const NDArray<const T, 2> f_full(blk.dyall_active.Span(), {md, md});

    double min_den = std::numeric_limits<double>::infinity();
    double min_abs_den = std::numeric_limits<double>::infinity();
    double max_res = 0.0;
    double max_null = 0.0;

    if (is_msmr) {
      // MS-MR (and 1-root SS FIC): single common metric orthogonalizer on [Md,
      // Md].
      const auto metric_sp =
          ICMetricSpace<T>::Build(s_full, allocator, allocator, options.metric);
      const auto r = metric_sp.KeptDimension();
      rep.kept_active_dim = r;
      if (r == 0)
        continue;

      const auto x_view = metric_sp.Transform();  // [md, r]
      auto f_conn = AllocateSolverBuffer<T>(allocator, md * md);
      for (std::size_t i = 0; i < md * md; ++i) {
        f_conn.Span()[i] =
            blk.dyall_active.Span()[i] - T(e_origin) * blk.metric.Span()[i];
      }
      auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r * r);
      NDArray<T, 2> f_orth(f_orth_buf.Span(), {r, r});
      if (metric_sp.Diagnostics().refinement_steps > 0) {
        NEVPT2ExtendedCongruenceRectInto<T>(
            x_view, NDArray<const T, 2>(f_conn.Span(), {md, md}), x_view,
            f_orth, allocator);
      } else {
        auto fx = AllocateSolverBuffer<T>(allocator, md * r);
        MatmulInto(NDArray<const T, 2>(f_conn.Span(), {md, md}), x_view,
                   NDArray<T, 2>(fx.Span(), {md, r}));
        MatmulInto(x_view.Adjoint(), NDArray<const T, 2>(fx.Span(), {md, r}),
                   f_orth);
      }
      // Symmetrize after auditing Hermiticity.
      auto f_sym = AllocateSolverBuffer<T>(allocator, r * r);
      for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < r; ++j)
          f_sym.Span()[i * r + j] =
              T{0.5} * (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));

      auto spec = AllocateSolverBuffer<double>(allocator, r);
      auto z_buf = AllocateSolverBuffer<T>(allocator, r * r);
      {
        const auto ws = EighWorkspace<T>(r);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        const int info =
            EighInto(NDArray<const T, 2>(f_sym.Span(), {r, r}),
                     NDArray<double, 1>(spec.Span(), {r}),
                     NDArray<T, 2>(z_buf.Span(), {r, r}),
                     LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
        ArrayRequire(info == 0, ArrayErrorCode::kBackend);
      }
      const NDArray<const T, 2> z_view(z_buf.Span(), {r, r});

      // Work buffers reused across external tuples.
      auto xtb = AllocateSolverBuffer<T>(allocator, r * n_m);
      auto rhs_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
      auto ztrhs = AllocateSolverBuffer<T>(allocator, r * n_m);
      auto resp_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
      auto y_orth = AllocateSolverBuffer<T>(allocator, r * n_m);
      auto resid = AllocateSolverBuffer<T>(allocator, r * n_m);

      for (std::size_t t = my_rank; t < tuples.size(); t += n_ranks) {
        const NDArray<const T, 2> v_src(
            blk.source.Span().subspan(t * md * n_m, md * n_m), {md, n_m});
        const double null_n = metric_sp.CheckNullSpaceRhs(
            v_src, options.metric.null_rhs_tolerance);
        max_null = std::max(max_null, null_n);

        // xtb = X^H * V_src [r, n_m], rhs_rot = xtb * R [r, n_m]
        MatmulInto(x_view.Adjoint(), v_src,
                   NDArray<T, 2>(xtb.Span(), {r, n_m}));
        MatmulInto(NDArray<const T, 2>(xtb.Span(), {r, n_m}), r_view,
                   NDArray<T, 2>(rhs_rot.Span(), {r, n_m}));
        MatmulInto(z_view.Adjoint(),
                   NDArray<const T, 2>(rhs_rot.Span(), {r, n_m}),
                   NDArray<T, 2>(ztrhs.Span(), {r, n_m}));

        const double gap = tuples[t].delta_orb + options.shift;
        for (std::size_t p = 0; p < r; ++p) {
          for (std::size_t k = 0; k < n_m; ++k) {
            const double den = spec.Span()[p] + gap - e_shifted.Span()[k];
            ArrayRequire(
                std::isfinite(den) &&
                    std::abs(den) > options.singular_denominator_tolerance,
                ArrayErrorCode::kNumeric);
            min_den = std::min(min_den, den);
            min_abs_den = std::min(min_abs_den, std::abs(den));
            ztrhs.Span()[p * n_m + k] = -ztrhs.Span()[p * n_m + k] / T(den);
          }
        }
        // resp_rot = Z * ztrhs, y_orth = resp_rot * R^H
        MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r, n_m}),
                   NDArray<T, 2>(resp_rot.Span(), {r, n_m}));
        MatmulInto(NDArray<const T, 2>(resp_rot.Span(), {r, n_m}),
                   r_view.Adjoint(), NDArray<T, 2>(y_orth.Span(), {r, n_m}));

        // Residual in retained orthogonal basis:
        //   F_orth * resp_rot + gap * resp_rot - resp_rot * diag(e_shifted) +
        //   rhs_rot
        MatmulInto(f_orth.AsConst(),
                   NDArray<const T, 2>(resp_rot.Span(), {r, n_m}),
                   NDArray<T, 2>(resid.Span(), {r, n_m}));
        double res_sq = 0.0, rhs_sq = 0.0;
        for (std::size_t p = 0; p < r; ++p) {
          for (std::size_t k = 0; k < n_m; ++k) {
            const auto idx = p * n_m + k;
            const T rv = resid.Span()[idx] +
                         T(gap - e_shifted.Span()[k]) * resp_rot.Span()[idx] +
                         rhs_rot.Span()[idx];
            res_sq += std::norm(rv);
            rhs_sq += std::norm(rhs_rot.Span()[idx]);
          }
        }
        const double rel_res =
            rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq) : std::sqrt(res_sq);
        max_res = std::max(max_res, rel_res);

        // Accumulate B^H * T = xtb^H * y_orth and T^H * S * T = y_orth^H *
        // y_orth! (Since X^H S X = I, T = X * y_orth -> T^H S T = y_orth^H
        // y_orth!)
        MatmulInto(NDArray<const T, 2>(xtb.Span(), {r, n_m}).Adjoint(),
                   NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                   NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
        MatmulInto(NDArray<const T, 2>(y_orth.Span(), {r, n_m}).Adjoint(),
                   NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                   NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
      }
    } else {
      // SS-SR: each reference column k uses its own state-specific metric X_k
      // on S^{(k,k)} [d, d]; coupled block F_orth has size R_tot x R_tot.
      std::pmr::vector<ICMetricSpace<T>> spaces(&pmr);
      spaces.reserve(n_m);
      std::pmr::vector<std::size_t> offsets(n_m + 1, 0UZ, &pmr);
      auto s_sub = AllocateSolverBuffer<T>(allocator, d * d);
      for (std::size_t k = 0; k < n_m; ++k) {
        for (std::size_t a = 0; a < d; ++a)
          for (std::size_t b = 0; b < d; ++b)
            s_sub.Span()[a * d + b] = s_full.At({k * d + a, k * d + b});
        spaces.push_back(
            ICMetricSpace<T>::Build(NDArray<const T, 2>(s_sub.Span(), {d, d}),
                                    allocator, allocator, options.metric));
        offsets[k + 1] = offsets[k] + spaces.back().KeptDimension();
      }
      const auto r_tot = offsets[n_m];
      rep.kept_active_dim = r_tot;
      if (r_tot == 0)
        continue;

      auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
      std::ranges::fill(f_orth_buf.Span(), T{});
      NDArray<T, 2> f_orth(f_orth_buf.Span(), {r_tot, r_tot});
      auto block_tmp = AllocateSolverBuffer<T>(allocator, d * d);

      for (std::size_t k = 0; k < n_m; ++k) {
        const auto rk = spaces[k].KeptDimension();
        if (rk == 0)
          continue;
        const auto xk = spaces[k].Transform();
        const bool ref_k = spaces[k].Diagnostics().refinement_steps > 0;
        // Diagonal block (k, k): X_k^H (F^{(k,k)} - H_act[k,k] S^{(k,k)}) X_k
        const T h_kk = bundle.active_h_ref.Span()[k * n_m + k];
        for (std::size_t a = 0; a < d; ++a)
          for (std::size_t b = 0; b < d; ++b)
            block_tmp.Span()[a * d + b] =
                f_full.At({k * d + a, k * d + b}) -
                h_kk * s_full.At({k * d + a, k * d + b});
        auto f_kk = AllocateSolverBuffer<T>(allocator, rk * rk);
        if (ref_k) {
          NEVPT2ExtendedCongruenceRectInto<T>(
              xk, NDArray<const T, 2>(block_tmp.Span(), {d, d}), xk,
              NDArray<T, 2>(f_kk.Span(), {rk, rk}), allocator);
        } else {
          auto fx = AllocateSolverBuffer<T>(allocator, d * rk);
          MatmulInto(NDArray<const T, 2>(block_tmp.Span(), {d, d}), xk,
                     NDArray<T, 2>(fx.Span(), {d, rk}));
          MatmulInto(xk.Adjoint(), NDArray<const T, 2>(fx.Span(), {d, rk}),
                     NDArray<T, 2>(f_kk.Span(), {rk, rk}));
        }
        for (std::size_t a = 0; a < rk; ++a)
          for (std::size_t b = 0; b < rk; ++b)
            f_orth.At({offsets[k] + a, offsets[k] + b}) =
                f_kk.Span()[a * rk + b];

        // Off-diagonal coupling (k, j): - H_act[j, k] * X_k^H S^{(k, j)} X_j
        for (std::size_t j = 0; j < n_m; ++j) {
          if (j == k)
            continue;
          const auto rj = spaces[j].KeptDimension();
          if (rj == 0)
            continue;
          const T h_jk = bundle.active_h_ref.Span()[j * n_m + k];
          if (std::abs(h_jk) == 0.0)
            continue;
          const auto xj = spaces[j].Transform();
          for (std::size_t a = 0; a < d; ++a)
            for (std::size_t b = 0; b < d; ++b)
              block_tmp.Span()[a * d + b] = s_full.At({k * d + a, j * d + b});
          auto c_kj = AllocateSolverBuffer<T>(allocator, rk * rj);
          const bool ref_j = spaces[j].Diagnostics().refinement_steps > 0;
          if (ref_k || ref_j) {
            NEVPT2ExtendedCongruenceRectInto<T>(
                xk, NDArray<const T, 2>(block_tmp.Span(), {d, d}), xj,
                NDArray<T, 2>(c_kj.Span(), {rk, rj}), allocator);
          } else {
            auto sx = AllocateSolverBuffer<T>(allocator, d * rj);
            MatmulInto(NDArray<const T, 2>(block_tmp.Span(), {d, d}), xj,
                       NDArray<T, 2>(sx.Span(), {d, rj}));
            MatmulInto(xk.Adjoint(), NDArray<const T, 2>(sx.Span(), {d, rj}),
                       NDArray<T, 2>(c_kj.Span(), {rk, rj}));
          }
          for (std::size_t a = 0; a < rk; ++a)
            for (std::size_t b = 0; b < rj; ++b)
              f_orth.At({offsets[k] + a, offsets[j] + b}) -=
                  h_jk * c_kj.Span()[a * rj + b];
        }
      }

      auto f_sym = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
      for (std::size_t i = 0; i < r_tot; ++i)
        for (std::size_t j = 0; j < r_tot; ++j)
          f_sym.Span()[i * r_tot + j] =
              T{0.5} * (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));

      auto spec = AllocateSolverBuffer<double>(allocator, r_tot);
      auto z_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
      {
        const auto ws = EighWorkspace<T>(r_tot);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        const int info =
            EighInto(NDArray<const T, 2>(f_sym.Span(), {r_tot, r_tot}),
                     NDArray<double, 1>(spec.Span(), {r_tot}),
                     NDArray<T, 2>(z_buf.Span(), {r_tot, r_tot}),
                     LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
        ArrayRequire(info == 0, ArrayErrorCode::kBackend);
      }
      const NDArray<const T, 2> z_view(z_buf.Span(), {r_tot, r_tot});

      auto rhs_vec = AllocateSolverBuffer<T>(allocator, r_tot);
      auto ztrhs = AllocateSolverBuffer<T>(allocator, r_tot);
      auto resp = AllocateSolverBuffer<T>(allocator, r_tot);
      auto t_full = AllocateSolverBuffer<T>(allocator, md * n_m);
      auto st_full = AllocateSolverBuffer<T>(allocator, md * n_m);
      auto v_col = AllocateSolverBuffer<T>(allocator, d);

      for (std::size_t t = my_rank; t < tuples.size(); t += n_ranks) {
        const NDArray<const T, 2> v_src(
            blk.source.Span().subspan(t * md * n_m, md * n_m), {md, n_m});
        double null_sq = 0.0;
        for (std::size_t k = 0; k < n_m; ++k) {
          for (std::size_t a = 0; a < d; ++a) {
            v_col.Span()[a] = v_src.At({k * d + a, k});
          }
          const double nk = spaces[k].CheckNullSpaceRhs(
              NDArray<const T, 2>(v_col.Span(), {d, 1}),
              options.metric.null_rhs_tolerance);
          null_sq += nk * nk;
          const auto rk = spaces[k].KeptDimension();
          if (rk > 0) {
            MatmulInto(
                spaces[k].Transform().Adjoint(),
                NDArray<const T, 2>(v_col.Span(), {d, 1}),
                NDArray<T, 2>(rhs_vec.Span().subspan(offsets[k], rk), {rk, 1}));
          }
        }
        max_null = std::max(max_null, std::sqrt(null_sq));

        MatmulInto(z_view.Adjoint(),
                   NDArray<const T, 2>(rhs_vec.Span(), {r_tot, 1}),
                   NDArray<T, 2>(ztrhs.Span(), {r_tot, 1}));
        const double gap = tuples[t].delta_orb + options.shift;
        for (std::size_t p = 0; p < r_tot; ++p) {
          const double den = spec.Span()[p] + gap;
          ArrayRequire(
              std::isfinite(den) &&
                  std::abs(den) > options.singular_denominator_tolerance,
              ArrayErrorCode::kNumeric);
          min_den = std::min(min_den, den);
          min_abs_den = std::min(min_abs_den, std::abs(den));
          ztrhs.Span()[p] = -ztrhs.Span()[p] / T(den);
        }
        MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r_tot, 1}),
                   NDArray<T, 2>(resp.Span(), {r_tot, 1}));

        // Residual ||F_orth * resp + gap * resp + rhs_vec|| / ||rhs_vec||
        double res_sq = 0.0, rhs_sq = 0.0;
        for (std::size_t i = 0; i < r_tot; ++i) {
          T acc = T(gap) * resp.Span()[i] + rhs_vec.Span()[i];
          for (std::size_t j = 0; j < r_tot; ++j) {
            acc += f_orth.At({i, j}) * resp.Span()[j];
          }
          res_sq += std::norm(acc);
          rhs_sq += std::norm(rhs_vec.Span()[i]);
        }
        max_res = std::max(max_res, rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq)
                                                 : std::sqrt(res_sq));

        // Embed t_full[k*d : (k+1)*d, k] = X_k * resp[offsets[k] :
        // offsets[k+1]]
        std::ranges::fill(t_full.Span(), T{});
        for (std::size_t k = 0; k < n_m; ++k) {
          const auto rk = spaces[k].KeptDimension();
          if (rk == 0)
            continue;
          auto col_out = AllocateSolverBuffer<T>(allocator, d);
          MatmulInto(
              spaces[k].Transform(),
              NDArray<const T, 2>(resp.Span().subspan(offsets[k], rk), {rk, 1}),
              NDArray<T, 2>(col_out.Span(), {d, 1}));
          for (std::size_t a = 0; a < d; ++a) {
            t_full.Span()[(k * d + a) * n_m + k] = col_out.Span()[a];
          }
        }
        // Full cross-state contractions: V^H * T and T^H * S * T!
        const NDArray<const T, 2> t_view(t_full.Span(), {md, n_m});
        MatmulInto(v_src.Adjoint(), t_view,
                   NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
        MatmulInto(s_full, t_view, NDArray<T, 2>(st_full.Span(), {md, n_m}));
        MatmulInto(t_view.Adjoint(),
                   NDArray<const T, 2>(st_full.Span(), {md, n_m}),
                   NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
      }
    }

    if (n_ranks > 1) {
      context->Sum(y_cls.Span());
      context->Sum(n_cls.Span());
    }
    double cls_diag_sum = 0.0;
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        const auto idx = i * n_m + j;
        y_total.Span()[idx] += y_cls.Span()[idx];
        n_total.Span()[idx] += n_cls.Span()[idx];
        if (i == j) {
          cls_diag_sum += std::real(y_cls.Span()[idx]) -
                          options.shift * std::real(n_cls.Span()[idx]);
        }
      }
    }
    const double cls_e = cls_diag_sum / static_cast<double>(n_m);
    rep.energy = cls_e;
    rep.min_denominator = std::isfinite(min_den) ? min_den : 0.0;
    rep.min_abs_denominator = std::isfinite(min_abs_den) ? min_abs_den : 0.0;
    rep.max_residual = max_res;
    rep.max_null_rhs = max_null;
    res.sector_energies[static_cast<std::size_t>(rep.sector)] += cls_e;
  }

  // Assemble H_eff = H_ref + 1/2 (Y + Y^H) - eta * N
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(bundle.h_ref.Span(), res.h_ref.Span().begin());
  res.h_eff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      res.h_eff.Span()[i * n_m + j] =
          bundle.h_ref.Span()[i * n_m + j] +
          T{0.5} * (y_total.Span()[i * n_m + j] +
                    ArrayConjugate(y_total.Span()[j * n_m + i])) -
          T(options.shift) * n_total.Span()[i * n_m + j];
    }
  }

  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    res.ref_energies.Span()[i] = std::real(bundle.h_ref.Span()[i * n_m + i]);
  }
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
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// Evaluate SS FIC-NEVPT2 or MS-FIC-NEVPT2 (SS-SR or MS-MR) for both scalar and
// complex spinor representations.
// `external_sa_rdm1` (optional): if provided, builds the common SA Dyall Fock
// from that ensemble density rather than `ref_in.sa_rdm1` (essential for
// Fluorine 4+2 grouped models keeping the unchanged 6-state SA Fock!).
template <LapackScalar T>
NEVPT2Result<T> RunFICOrMSFICNEVPT2(
    const ICMOIntegrals<T>& ints_in, const ICReference<T>& ref_in,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  const Timer<> timer;
  const bool is_ss = (options.variant == NEVPT2Variant::kFIC);

  std::optional<ICReference<T>> ss_ref_opt;
  if (is_ss) {
    ArrayRequire(options.state_index < ref_in.n_states,
                 ArrayErrorCode::kBounds);
    const std::array sel{options.state_index};
    ss_ref_opt.emplace(ref_in.Subset(sel, ints_in, allocator, context));
  }
  const ICReference<T>& ref = is_ss ? *ss_ref_opt : ref_in;
  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  auto ints = NEVPT2CloneIntegrals(ints_in, allocator);
  const NDArray<const T, 2> fock_rdm1 =
      external_sa_rdm1.has_value()
          ? *external_sa_rdm1
          : NDArray<const T, 2>(ref.sa_rdm1.Span(), {na, na});
  Buffer<double> eps_i, eps_e;
  NEVPT2PrepareFockAndOrbitals(ints, fock_rdm1, options.semicanonicalize,
                               allocator, eps_i, eps_e, context);

  ICPrepareFlags prep_flags;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = true;
  prep_flags.need_active_fock = false;
  prep_flags.need_rhs = true;
  prep_flags.max_rdm_rank = 4;
  const auto bundle =
      ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(), eps_e.Span(),
                         allocator, context, options.workspace_limit);
  auto res = SolveFICOrMSFICFromPrepared<T>(
      ints, bundle, eps_i.Span(), eps_e.Span(), options, allocator, context);
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// Unified integral-level NEVPT2 entry point (scalar & spinor, all 6 variants).
template <LapackScalar T>
NEVPT2Result<T> RunNEVPT2(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  options.Validate();
  switch (options.variant) {
    case NEVPT2Variant::kSC:
    case NEVPT2Variant::kQDSCVanVleck:
    case NEVPT2Variant::kQDSCBloch:
      return RunSCOrQDSCNEVPT2<T>(ints, ref, options, allocator, context);
    case NEVPT2Variant::kFIC:
    case NEVPT2Variant::kMSFIC_SSSR:
    case NEVPT2Variant::kMSFIC_MSMR:
      return RunFICOrMSFICNEVPT2<T>(ints, ref, options, allocator, context,
                                    external_sa_rdm1);
  }
  ArrayRequire(false, ArrayErrorCode::kLayout);
  return {};
}

// High-level molecular NEVPT2 facade composable directly from an accepted
// AutoQC HF + MCSCFResult (no manual allocator or RDM creation required).
template <class HF, std::size_t targets, LapackScalar T>
class NEVPT2 {
  static constexpr bool kSpinor = !std::same_as<T, double>;

 public:
  NEVPT2(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : hf_(hf), mcscf_(mcscf) {}

  NEVPT2Result<T> Run(const NEVPT2Options& options = {}) const {
    Runtime runtime;
    ExecutionContext context(runtime);
    auto res = Run(context, options);
    context.Close();
    runtime.Shutdown();
    return res;
  }

  NEVPT2Result<T> Run(ExecutionContext& context,
                      const NEVPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    options.Validate();
    const auto allocator = mcscf_.reference.Molecule().GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    const CITrialOrbitals<T>* trial =
        mcscf_.frame.has_value() ? &(*mcscf_.frame) : nullptr;
    ICMOIntegrals<T> ints;
    if constexpr (!kSpinor) {
      ints = ICMOIntegrals<double>::FromMolecularSpatialHF(
          context, hf_, mcscf_.reference, partition, ICIntegralDemand::kNEVPT2,
          allocator, trial, options.integral_backend);
    } else {
      ints = ICMOIntegrals<std::complex<double>>::FromMolecularSpinor2CHF(
          context, hf_, mcscf_.reference, partition, ICIntegralDemand::kNEVPT2,
          allocator, trial, options.integral_backend);
    }
    const auto full_ref =
        ICReference<T>::FromMCSCF(mcscf_, ints, allocator, &context);
    if (model_subset.empty()) {
      return RunNEVPT2<T>(ints, full_ref, options, allocator, &context);
    }
    const auto sub_ref =
        full_ref.Subset(model_subset, ints, allocator, &context);
    const NDArray<const T, 2> sa_rdm1(full_ref.sa_rdm1.Span(),
                                      {full_ref.n_active, full_ref.n_active});
    return RunNEVPT2<T>(ints, sub_ref, options, allocator, &context, sa_rdm1);
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
};

template <class HF, std::size_t targets, LapackScalar T>
NEVPT2(const HF&, const MCSCFResult<targets, T>&) -> NEVPT2<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_NEVPT2_NEVPT2_HPP
