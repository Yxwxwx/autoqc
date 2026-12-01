#ifndef AUTOQC_MRCI_MRCI_HPP
#define AUTOQC_MRCI_MRCI_HPP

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

#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/mrcisd_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "utils/allocator.hpp"
#include "utils/eigensolver.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"

namespace autoqc {

struct MRCIOptions {
  std::size_t nroots = 0;  // 0 => default to ref.n_states
  bool davidson_correction = true;
  bool semicanonicalize = true;
  ICMetricOptions metric{
      .threshold = 1e-8,
      .negative_tolerance = 1e-8,
      .hermitian_tolerance = 1e-8,
      .gram_refinement_tolerance = 1e-10,
      .null_rhs_tolerance = 1e-7,
      .refine_gram = true,
  };
  double residual_tolerance = 1e-8;
  std::size_t max_iterations = 200;
  std::size_t max_subspace = 0;  // 0 => auto max(32, 8 * nroots)
  std::size_t restart_keep = 0;  // 0 => auto max(2 * nroots, nroots + 4)
  std::size_t block_size = 0;    // 0 => nroots
  double diagonal_floor = 1e-4;
  double hermitian_relative = 1e-8;  // Accounts for X^H H X conditioning
  std::optional<double> restart_cluster_gap = 1e-4;
  std::size_t extra_frozen = 0;
  GtoBackend integral_backend = kGtoBackend;
  std::size_t workspace_limit = 512UZ * 1024 * 1024;
  std::size_t eeee_memory_budget = 2UZ * 1024 * 1024 * 1024;  // 2 GiB default

  void Validate() const {
    ArrayRequire(std::isfinite(residual_tolerance) &&
                     residual_tolerance > 0.0 &&
                     std::isfinite(diagonal_floor) && diagonal_floor > 0.0 &&
                     max_iterations > 0,
                 ArrayErrorCode::kNumeric);
    metric.Validate();
  }
};

struct MRCIClassReport {
  ICSector sector = ICSector::kCCVV;
  std::string_view name{};
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  double metric_herm_defect = 0.0;
  double dyall_restoration_defect = 0.0;
};

template <LapackScalar T>
struct MRCIResult {
  std::size_t n_model = 0;
  std::size_t n_roots = 0;
  std::size_t total_dimension = 0;
  std::size_t external_dimension = 0;
  Buffer<double> ref_energies;            // Input CAS reference energies
  Buffer<double> relaxed_ref_energies;    // <c_ref | H_ref | c_ref> / c0^2
  Buffer<double> variational_energies;    // Raw variational FIC-MRCISD energies
  Buffer<double> corr_energies;           // variational - relaxed_ref
  Buffer<double> ref_weights;             // Physical reference weight c0^2
  Buffer<double> davidson_q_corrections;  // (1 - c0^2) * dE
  Buffer<double> davidson_q_energies;     // E_var + (1 - c0^2) * dE
  Buffer<double> renormalized_q_corrections;  // ((1 - c0^2) / c0^2) * dE
  Buffer<double> renormalized_q_energies;     // E_var + ((1-c0^2)/c0^2)*dE
  Buffer<double> residuals;
  Buffer<T> ref_coefficients;  // [n_model, n_roots] (col-major)
  EigenSolverReport solver_report{};
  std::array<MRCIClassReport, kICScalarFamilyCount> class_reports{};
  std::size_t class_report_count = 0;
  double e_ref = 0.0;
  double e_variational = 0.0;
  double e_corr = 0.0;
  double e_plus_q = 0.0;
  double e_plus_qr = 0.0;
  double ref_weight = 1.0;
  double wall_seconds = 0.0;
};

// Clone integrals helper for MRCI.
template <LapackScalar T>
ICMOIntegrals<T> MRCICloneIntegrals(const ICMOIntegrals<T>& src,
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

// ============================================================================
// Matrix-Free Multiroot FIC-MRCISD (+Q) Solver (Scalar & Complex Spinor)
// ============================================================================
// Solves the variational eigenvalue problem in the exact orthonormalized space
//   V = span{|Psi_0>, ..., |Psi_{M-1}>} (+) span{O_mu |Psi_I>}_orth
// without ever assembling a global N_IC x N_IC Hamiltonian matrix!
//
// Each class's active basis is transformed by X_eff = X * Z where
//   X^H S X = I   and   X_eff^H H_act X_eff = diag(spec_c),
// so BOTH the H_act external contribution and the Dyall Davidson preconditioner
// are exact O(N_ext) diagonal operations!

template <LapackScalar T>
MRCIResult<T> RunMRCI(const ICMOIntegrals<T>& ints_in,
                      const ICReference<T>& ref, const MRCIOptions& options,
                      Allocator allocator,
                      ExecutionContext* context = nullptr) {
  const Timer<> timer;
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>();
  constexpr std::size_t kChannels = ICChannelCount<T>();
  options.Validate();

  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  const auto ne = ints_in.dims.n_external;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);
  const std::size_t n_roots = (options.nroots == 0) ? n_m : options.nroots;

  // Verify EEEE block availability or budget
  const auto eeee_slot = ICMOIntegrals<T>::Block2Index(
      MROrbitalDomain::kExternal, MROrbitalDomain::kExternal,
      MROrbitalDomain::kExternal, MROrbitalDomain::kExternal);
  const bool need_eeee = (ne >= (kSpinor ? 2UZ : 1UZ));
  if (need_eeee) {
    ArrayRequire(ints_in.has_eri[eeee_slot], ArrayErrorCode::kLayout);
    const std::size_t eeee_bytes =
        ints_in.eri_blocks[eeee_slot].Size() * sizeof(T);
    ArrayRequire(eeee_bytes <= options.eeee_memory_budget,
                 ArrayErrorCode::kWorkspace);
  }

  // Semicanonicalize I/E wrt SA Fock for a clean diagonal Dyall preconditioner
  // (note: the exact MRCI Hamiltonian spectrum is strictly invariant under
  //  arbitrary I/E unitary rotations!).
  auto ints = MRCICloneIntegrals(ints_in, allocator);
  const NDArray<const T, 2> sa_rdm1(ref.sa_rdm1.Span(), {na, na});
  ints.UpdateFock(sa_rdm1, allocator);
  Buffer<double> eps_i, eps_e;
  if (options.semicanonicalize) {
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

  // Prepare active S, Dyall H_act, and RHS source B across all model states.
  ICPrepareFlags prep_flags;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = true;
  prep_flags.need_active_fock = false;
  prep_flags.need_rhs = true;
  prep_flags.max_rdm_rank = 4;
  const auto bundle =
      ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(), eps_e.Span(),
                         allocator, context, options.workspace_limit);

  // Build orthonormalized, H_act-diagonalized active basis X_eff = X * Z per
  // class.
  PmrResource pmr(allocator);
  struct MRCIClassBasis {
    std::size_t cls = 0;
    std::size_t d_raw = 0;  // n_m * d_act
    std::size_t r = 0;
    std::size_t n_tuples = 0;
    std::size_t offset = 0;  // offset inside external part [0 .. n_ext)
    std::pmr::vector<ICExternalTuple> tuples;
    Buffer<T> x_eff;       // [d_raw, r]
    Buffer<T> x_eff_conj;  // [d_raw, r] = conj(x_eff)
    Buffer<double> spec;   // [r], eigenvalues of X^H H_act X
    explicit MRCIClassBasis(std::pmr::memory_resource* rsc) : tuples(rsc) {}
  };

  std::pmr::vector<MRCIClassBasis> bases(&pmr);
  bases.reserve(kClasses);
  std::size_t n_ext = 0;
  MRCIResult<T> res;
  res.n_model = n_m;
  res.n_roots = n_roots;
  res.class_report_count = kClasses;

  for (std::size_t c = 0; c < kClasses; ++c) {
    auto& b = bases.emplace_back(&pmr);
    const auto& blk = bundle.classes[c];
    auto& rep = res.class_reports[c];
    rep.sector = ICClassSector<T>(c);
    rep.name = ICClassName<T>(c);
    rep.raw_active_dim = blk.TotalActDim();
    rep.n_tuples = blk.n_tuples;
    rep.metric_herm_defect = blk.metric_herm_defect;
    rep.dyall_restoration_defect = blk.dyall_restoration_defect;

    b.cls = c;
    b.d_raw = blk.TotalActDim();
    b.n_tuples = blk.n_tuples;
    b.offset = n_ext;
    b.tuples = ICEnumerateExternalTuples<T>(c, ints.dims, eps_i.Span(),
                                            eps_e.Span(), &pmr);
    if (b.d_raw == 0 || b.n_tuples == 0)
      continue;

    const auto metric = ICMetricSpace<T>::Build(
        NDArray<const T, 2>(blk.metric.Span(), {b.d_raw, b.d_raw}), allocator,
        allocator, options.metric);
    b.r = metric.KeptDimension();
    rep.kept_active_dim = b.r;
    if (b.r == 0)
      continue;

    // Diagonalize H_act_orth = X^H * dyall_active * X = Z diag(spec) Z^H
    const auto x_v = metric.Transform();
    auto hx = AllocateSolverBuffer<T>(allocator, b.d_raw * b.r);
    auto h_orth = AllocateSolverBuffer<T>(allocator, b.r * b.r);
    MatmulInto(NDArray<const T, 2>(blk.dyall_active.Span(), {b.d_raw, b.d_raw}),
               x_v, NDArray<T, 2>(hx.Span(), {b.d_raw, b.r}));
    MatmulInto(x_v.Adjoint(), NDArray<const T, 2>(hx.Span(), {b.d_raw, b.r}),
               NDArray<T, 2>(h_orth.Span(), {b.r, b.r}));
    for (std::size_t i = 0; i < b.r; ++i)
      for (std::size_t j = i; j < b.r; ++j) {
        const T v = T{0.5} * (h_orth.Span()[i * b.r + j] +
                              ArrayConjugate(h_orth.Span()[j * b.r + i]));
        h_orth.Span()[i * b.r + j] = v;
        h_orth.Span()[j * b.r + i] = ArrayConjugate(v);
      }

    b.spec = AllocateSolverBuffer<double>(allocator, b.r);
    auto z_buf = AllocateSolverBuffer<T>(allocator, b.r * b.r);
    {
      const auto ws = EighWorkspace<T>(b.r);
      auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
      auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
      auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
      const int info =
          EighInto(NDArray<const T, 2>(h_orth.Span(), {b.r, b.r}),
                   NDArray<double, 1>(b.spec.Span(), {b.r}),
                   NDArray<T, 2>(z_buf.Span(), {b.r, b.r}),
                   LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
      ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    }

    b.x_eff = AllocateSolverBuffer<T>(allocator, b.d_raw * b.r);
    MatmulInto(x_v, NDArray<const T, 2>(z_buf.Span(), {b.r, b.r}),
               NDArray<T, 2>(b.x_eff.Span(), {b.d_raw, b.r}));
    b.x_eff_conj = AllocateSolverBuffer<T>(allocator, b.d_raw * b.r);
    for (std::size_t k = 0; k < b.d_raw * b.r; ++k) {
      b.x_eff_conj.Span()[k] = ArrayConjugate(b.x_eff.Span()[k]);
    }

    n_ext += b.n_tuples * b.r;
  }

  const std::size_t n_total = n_m + n_ext;
  res.external_dimension = n_ext;
  res.total_dimension = n_total;
  ArrayRequire(n_roots <= n_total, ArrayErrorCode::kShape);

  // Project source B_orth [n_ext, n_m] (row-major) ONCE
  auto b_orth = AllocateSolverBuffer<T>(allocator, n_ext * n_m);
  std::ranges::fill(b_orth.Span(), T{});
  for (std::size_t c = 0; c < kClasses; ++c) {
    const auto& b = bases[c];
    if (b.r == 0 || b.n_tuples == 0)
      continue;
    const auto& blk = bundle.classes[c];
    const NDArray<const T, 2> xe_v(b.x_eff.Span(), {b.d_raw, b.r});
    auto xtb = AllocateSolverBuffer<T>(allocator, b.r * n_m);
    for (std::size_t t = 0; t < b.n_tuples; ++t) {
      const NDArray<const T, 2> v_src(
          blk.source.Span().subspan(t * b.d_raw * n_m, b.d_raw * n_m),
          {b.d_raw, n_m});
      MatmulInto(xe_v.Adjoint(), v_src, NDArray<T, 2>(xtb.Span(), {b.r, n_m}));
      for (std::size_t p = 0; p < b.r; ++p) {
        const auto row = b.offset + t * b.r + p;
        for (std::size_t k = 0; k < n_m; ++k) {
          b_orth.Span()[row * n_m + k] = xtb.Span()[p * n_m + k];
        }
      }
    }
  }

  // Exact Dyall diagonal approximation of (H - E_closed) for Davidson
  // preconditioner
  auto diag_h = AllocateSolverBuffer<double>(allocator, n_total);
  for (std::size_t i = 0; i < n_m; ++i) {
    diag_h.Span()[i] = std::real(bundle.active_h_ref.Span()[i * n_m + i]);
  }
  for (std::size_t c = 0; c < kClasses; ++c) {
    const auto& b = bases[c];
    if (b.r == 0 || b.n_tuples == 0)
      continue;
    for (std::size_t t = 0; t < b.n_tuples; ++t) {
      for (std::size_t p = 0; p < b.r; ++p) {
        diag_h.Span()[n_m + b.offset + t * b.r + p] =
            b.spec.Span()[p] + b.tuples[t].delta_orb;
      }
    }
  }

  // Channel shape/stride metadata for generated MRCISD sigma kernels
  std::array<std::size_t, kChannels> ch_sizes{};
  std::array<std::array<std::size_t, 4>, kChannels> ch_shapes{};
  std::array<std::array<std::ptrdiff_t, 4>, kChannels> ch_strides{};
  for (std::size_t ch = 0; ch < kChannels; ++ch) {
    const auto& desc = kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
    ch_shapes[ch] = {1, 1, 1, 1};
    std::size_t sz = 1;
    for (std::size_t k = 0; k < desc.arity; ++k) {
      ch_shapes[ch][k] = ints.DomainExtent(desc.domains[k]);
      sz *= ch_shapes[ch][k];
    }
    ch_sizes[ch] = sz;
    std::ptrdiff_t st = 1;
    for (std::size_t k = desc.arity; k-- > 0;) {
      ch_strides[ch][k] = st;
      st *= static_cast<std::ptrdiff_t>(ch_shapes[ch][k]);
    }
  }

  // Precompute rank 1..4 RDMs for each unique pair (b <= k) if within budget,
  // otherwise stream per matvec (keeping packed spinor 4-RDM compact!).
  const std::size_t n_ranks = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Size())
                                  : 1UZ;
  const std::size_t my_rank = (context && context->Size() > 1)
                                  ? static_cast<std::size_t>(context->Rank())
                                  : 0UZ;
  const std::size_t n_pairs = n_m * n_m;

  // Estimate per-pair 1..4 RDM bytes
  const std::size_t rdm4_side =
      kSpinor ? WickCombinationCount(na, 4) : na * na * na * na;
  const std::size_t est_pair_bytes =
      (rdm4_side * rdm4_side + na * na) * sizeof(T);
  const bool cache_rdms = (n_pairs * est_pair_bytes <= options.workspace_limit);
  std::pmr::vector<ICReferenceRDM<T>> rdm_cache(&pmr);
  if (cache_rdms) {
    rdm_cache.resize(n_pairs);
    for (std::size_t b = 0; b < n_m; ++b) {
      for (std::size_t k = b; k < n_m; ++k) {
        rdm_cache[b * n_m + k] = ref.ComputeRDM(b, k, 4, allocator, context);
        if (b != k) {
          rdm_cache[k * n_m + b] =
              rdm_cache[b * n_m + k].MakeAdjoint(allocator);
        }
      }
    }
  }

  // Matrix-free single-column sigma action: out = (H - E_closed I) * in
  auto apply_one = [&](std::span<const T> v_in, std::span<T> sig_out) {
    std::ranges::fill(sig_out, T{});

    // 1. Reference-Reference: sig_ref = active_h_ref * c_ref
    for (std::size_t i = 0; i < n_m; ++i) {
      T acc{};
      for (std::size_t j = 0; j < n_m; ++j) {
        acc += bundle.active_h_ref.Span()[i * n_m + j] * v_in[j];
      }
      sig_out[i] = acc;
    }

    if (n_ext == 0)
      return;

    // 2. Reference <-> External coupling via pre-projected B_orth
    for (std::size_t e = 0; e < n_ext; ++e) {
      T ext_acc{};
      const T ye = v_in[n_m + e];
      const auto* brow = b_orth.Span().data() + e * n_m;
      for (std::size_t k = 0; k < n_m; ++k) {
        ext_acc += brow[k] * v_in[k];
        sig_out[k] += ArrayConjugate(brow[k]) * ye;
      }
      sig_out[n_m + e] += ext_acc;
    }

    // 3. External H_act (strictly diagonal in X_eff basis!)
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& b = bases[c];
      if (b.r == 0 || b.n_tuples == 0)
        continue;
      for (std::size_t t = 0; t < b.n_tuples; ++t) {
        const auto off = n_m + b.offset + t * b.r;
        for (std::size_t p = 0; p < b.r; ++p) {
          sig_out[off + p] += T(b.spec.Span()[p]) * v_in[off + p];
        }
      }
    }

    // 4. Lift external y_ext -> primitive channel amplitudes per ket state
    std::pmr::vector<std::array<Buffer<T>, kChannels>> amp_per_state(&pmr);
    amp_per_state.reserve(n_m);
    for (std::size_t st = 0; st < n_m; ++st) {
      auto& arr = amp_per_state.emplace_back();
      for (std::size_t ch = 0; ch < kChannels; ++ch) {
        arr[ch] = AllocateSolverBuffer<T>(allocator, ch_sizes[ch]);
        std::ranges::fill(arr[ch].Span(), T{});
      }
    }

    bool any_ext_nonzero = false;
    for (std::size_t e = 0; e < n_ext; ++e) {
      if (v_in[n_m + e] != T{}) {
        any_ext_nonzero = true;
        break;
      }
    }
    if (!any_ext_nonzero)
      return;

    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& b = bases[c];
      if (b.r == 0 || b.n_tuples == 0)
        continue;
      const auto d_act = b.d_raw / n_m;
      auto t_prim = AllocateSolverBuffer<T>(allocator, b.n_tuples * b.d_raw);
      const NDArray<const T, 2> y_mat(
          v_in.subspan(n_m + b.offset, b.n_tuples * b.r), {b.n_tuples, b.r});
      const NDArray<const T, 2> xe_v(b.x_eff.Span(), {b.d_raw, b.r});
      MatmulInto(y_mat, xe_v.TransposeView({1, 0}),
                 NDArray<T, 2>(t_prim.Span(), {b.n_tuples, b.d_raw}));

      auto t_st = AllocateSolverBuffer<T>(allocator, b.n_tuples * d_act);
      for (std::size_t st = 0; st < n_m; ++st) {
        for (std::size_t t = 0; t < b.n_tuples; ++t) {
          std::copy_n(t_prim.Span().data() + t * b.d_raw + st * d_act, d_act,
                      t_st.Span().data() + t * d_act);
        }
        std::array<std::span<T>, kChannels> ch_spans{};
        for (std::size_t ch = 0; ch < kChannels; ++ch) {
          ch_spans[ch] = amp_per_state[st][ch].Span();
        }
        ICScatterClassToChannels<T>(
            c, b.tuples, ints.dims,
            NDArray<const T, 2>(t_st.Span(), {b.n_tuples, d_act}), ch_spans);
      }
    }

    // 5. Execute CoreNoEEEE + EEEE generated kernels over (bra, ket) pairs
    std::array<Buffer<T>, kClasses> sigma_prim;
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& b = bases[c];
      if (b.r == 0 || b.n_tuples == 0)
        continue;
      sigma_prim[c] = AllocateSolverBuffer<T>(allocator, b.n_tuples * b.d_raw);
      std::ranges::fill(sigma_prim[c].Span(), T{});
    }

    auto accumulate_ws = [&](std::size_t bra_st, const auto& out_views) {
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& b = bases[c];
        if (b.r == 0 || b.n_tuples == 0)
          continue;
        const auto d_act = b.d_raw / n_m;
        auto g_tmp = AllocateSolverBuffer<T>(allocator, b.n_tuples * d_act);
        std::ranges::fill(g_tmp.Span(), T{});
        ICGatherChannelsToClass<T>(
            c, b.tuples, ints.dims, out_views,
            NDArray<T, 2>(g_tmp.Span(), {b.n_tuples, d_act}));
        for (std::size_t t = 0; t < b.n_tuples; ++t) {
          auto* dst =
              sigma_prim[c].Span().data() + t * b.d_raw + bra_st * d_act;
          const auto* src = g_tmp.Span().data() + t * d_act;
          for (std::size_t mu = 0; mu < d_act; ++mu)
            dst[mu] += src[mu];
        }
      }
    };

    for (std::size_t pair_id = my_rank; pair_id < n_pairs; pair_id += n_ranks) {
      const std::size_t bra_st = pair_id / n_m;
      const std::size_t ket_st = pair_id % n_m;
      std::optional<ICReferenceRDM<T>> streamed_rdm;
      const ICReferenceRDM<T>* rdm_ptr = nullptr;
      if (cache_rdms) {
        rdm_ptr = &rdm_cache[pair_id];
      } else {
        streamed_rdm.emplace(ref.ComputeRDM(bra_st, ket_st, 4, allocator));
        rdm_ptr = &(*streamed_rdm);
      }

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

      // CoreNoEEEE (all 11 spinor / 12 scalar channels)
      auto run_core = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints, *rdm_ptr, amp_views, allocator, options.workspace_limit,
            [&](const auto& ws) {
              std::array<std::optional<NDArray<const T>>, kChannels> out_v{};
              for (std::size_t ch = 0; ch < kChannels; ++ch) {
                const auto slot = Meta::kOutputIndex[ch];
                if (slot != Meta::kEmptyOutput)
                  out_v[ch] = ws.Output(slot);
              }
              accumulate_ws(bra_st, out_v);
            });
      };
      if constexpr (kSpinor) {
        run_core.template
        operator()<ICSpinorMRCISDSigmaData, ICSpinorMRCISDSigmaMeta>();
      } else {
        run_core.template
        operator()<ICScalarMRCISDSigmaData, ICScalarMRCISDSigmaMeta>();
      }

      // EEEE particle-particle ladder (channels 0, 1, 3)
      if (need_eeee) {
        auto run_eeee = [&]<class Data, class Meta>() {
          ICMRExecuteProgram<T, Data>(
              ints, *rdm_ptr, amp_views, allocator, options.workspace_limit,
              [&](const auto& ws) {
                std::array<std::optional<NDArray<const T>>, kChannels> out_v{};
                for (std::size_t ch = 0; ch < 4; ++ch) {
                  const auto slot = Meta::kOutputIndex[ch];
                  if (slot != Meta::kEmptyOutput)
                    out_v[ch] = ws.Output(slot);
                }
                accumulate_ws(bra_st, out_v);
              });
        };
        if constexpr (kSpinor) {
          run_eeee.template
          operator()<ICSpinorMRCISDEEEEData, ICSpinorMRCISDEEEEMeta>();
        } else {
          run_eeee.template
          operator()<ICScalarMRCISDEEEEData, ICScalarMRCISDEEEEMeta>();
        }
      }
    }

    // Reduce across MPI ranks and project back into X_eff orthonormal basis
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& b = bases[c];
      if (b.r == 0 || b.n_tuples == 0)
        continue;
      if (n_ranks > 1)
        context->Sum(sigma_prim[c].Span());
      MatmulInto(
          NDArray<const T, 2>(sigma_prim[c].Span(), {b.n_tuples, b.d_raw}),
          NDArray<const T, 2>(b.x_eff_conj.Span(), {b.d_raw, b.r}),
          NDArray<T, 2>(sig_out.subspan(n_m + b.offset, b.n_tuples * b.r),
                        {b.n_tuples, b.r}),
          {}, T{1}, T{1});
    }
  };

  // Single-vector operator wrapper for AutoQC's DavidsonInto
  auto vec_op = [&](NDArray<const T, 1> x_vec, NDArray<T, 1> y_vec) {
    auto v_col = AllocateSolverBuffer<T>(allocator, n_total);
    auto s_col = AllocateSolverBuffer<T>(allocator, n_total);
    for (std::size_t i = 0; i < n_total; ++i)
      v_col.Span()[i] = x_vec.At({i});
    apply_one(v_col.Span(), s_col.Span());
    for (std::size_t i = 0; i < n_total; ++i)
      y_vec.At({i}) = s_col.Span()[i];
  };

  // Exact Dyall diagonal preconditioner for DavidsonInto
  auto diag_precond = [&](NDArray<const T, 1> r_vec, NDArray<T, 1> t_vec,
                          SolverStep step) {
    for (std::size_t i = 0; i < n_total; ++i) {
      double d = diag_h.Span()[i] - step.shift;
      if (std::abs(d) < options.diagonal_floor) {
        d = (d >= 0.0) ? options.diagonal_floor : -options.diagonal_floor;
      }
      t_vec.At({i}) = r_vec.At({i}) / T(d);
    }
  };

  // Initial guess: exact reference model states (identity on [0..n_m-1], plus
  // lowest diagonal external basis vectors if n_roots > n_m).
  const std::size_t init_cols = std::max(n_roots, n_m);
  auto init_buf = AllocateSolverBuffer<T>(allocator, n_total * init_cols);
  std::ranges::fill(init_buf.Span(), T{});
  NDArray<T, 2> init_mat(init_buf.Span(), {n_total, init_cols},
                         ArrayOrder::kColumnMajor);
  for (std::size_t k = 0; k < std::min(init_cols, n_m); ++k) {
    init_mat.At({k, k}) = T{1};
  }
  if (init_cols > n_m) {
    std::pmr::vector<std::pair<double, std::size_t>> ext_order(&pmr);
    ext_order.reserve(n_ext);
    for (std::size_t e = 0; e < n_ext; ++e) {
      ext_order.emplace_back(diag_h.Span()[n_m + e], n_m + e);
    }
    std::ranges::sort(ext_order);
    for (std::size_t k = n_m; k < init_cols; ++k) {
      init_mat.At({ext_order[k - n_m].second, k}) = T{1};
    }
  }

  // Configure and invoke AutoQC's native multiroot DavidsonInto!
  EigenSolverOptions d_opts;
  d_opts.nroots = n_roots;
  d_opts.block_size = (options.block_size == 0) ? n_roots : options.block_size;
  const std::size_t auto_sub =
      std::min(n_total, std::max<std::size_t>(32, 8 * n_roots));
  d_opts.max_subspace = (options.max_subspace == 0)
                            ? auto_sub
                            : std::min(n_total, options.max_subspace);
  d_opts.max_subspace = std::max(d_opts.max_subspace, init_cols);
  const std::size_t auto_keep = std::min(
      d_opts.max_subspace > n_roots ? d_opts.max_subspace - 1 : n_roots,
      std::max(2 * n_roots, n_roots + 4));
  d_opts.restart_keep = (options.restart_keep == 0)
                            ? std::max(n_roots, auto_keep)
                            : options.restart_keep;
  if (d_opts.max_subspace == n_total) {
    d_opts.restart_keep = n_roots;
  } else {
    d_opts.restart_keep =
        std::clamp(d_opts.restart_keep, n_roots, d_opts.max_subspace - 1);
  }
  d_opts.max_iterations = options.max_iterations;
  d_opts.max_matvecs =
      std::max<std::size_t>(options.max_iterations * n_roots * 2, 4000UZ);
  d_opts.tolerance.absolute = options.residual_tolerance;
  d_opts.tolerance.relative = options.residual_tolerance;
  d_opts.hermitian_relative = options.hermitian_relative;
  d_opts.restart_cluster_gap = options.restart_cluster_gap;

  const NDArraySpace<T> space(n_total);
  const auto plan = EigenWorkspace(space, d_opts);
  auto backing = plan.Allocate(allocator);
  ArrayRequire(bool(backing), ArrayErrorCode::kWorkspace);
  SolverWorkspace workspace(plan, space, backing.Value().Span());

  auto eig_vals = AllocateSolverBuffer<double>(allocator, n_roots);
  auto eig_vecs_buf = AllocateSolverBuffer<T>(allocator, n_total * n_roots);
  NDArray<T, 2> eig_vecs(eig_vecs_buf.Span(), {n_total, n_roots},
                         ArrayOrder::kColumnMajor);
  auto root_reps = AllocateSolverBuffer<EigenRootReport>(allocator, n_roots);

  res.solver_report = DavidsonInto(
      space, vec_op, diag_precond, space.ReadOnly(init_mat.AsConst()),
      eig_vals.Span(), eig_vecs, root_reps.Span(), d_opts, workspace);
  ArrayRequire(res.solver_report.converged_roots == n_roots,
               ArrayErrorCode::kNumeric);

  // Extract variational energies, reference weights, and separate +Q
  // corrections!
  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(ref.cas_energies.Span(), res.ref_energies.Span().begin());
  res.relaxed_ref_energies = AllocateSolverBuffer<double>(allocator, n_roots);
  res.variational_energies = AllocateSolverBuffer<double>(allocator, n_roots);
  res.corr_energies = AllocateSolverBuffer<double>(allocator, n_roots);
  res.ref_weights = AllocateSolverBuffer<double>(allocator, n_roots);
  res.davidson_q_corrections = AllocateSolverBuffer<double>(allocator, n_roots);
  res.davidson_q_energies = AllocateSolverBuffer<double>(allocator, n_roots);
  res.renormalized_q_corrections =
      AllocateSolverBuffer<double>(allocator, n_roots);
  res.renormalized_q_energies =
      AllocateSolverBuffer<double>(allocator, n_roots);
  res.residuals = AllocateSolverBuffer<double>(allocator, n_roots);
  res.ref_coefficients = AllocateSolverBuffer<T>(allocator, n_m * n_roots);

  for (std::size_t r = 0; r < n_roots; ++r) {
    const double e_var = eig_vals.Span()[r] + ints.e_closed;
    res.variational_energies.Span()[r] = e_var;
    res.residuals.Span()[r] = root_reps.Span()[r].residual;

    // Physical reference projector weight c0^2 = sum_{I=0}^{M-1} |c_ref[I]|^2
    double c0_sq = 0.0;
    for (std::size_t i = 0; i < n_m; ++i) {
      const T ci = eig_vecs.At({i, r});
      res.ref_coefficients.Span()[r * n_m + i] = ci;
      c0_sq += std::norm(ci);
    }
    res.ref_weights.Span()[r] = c0_sq;

    // Relaxed reference energy <c_ref | H_ref | c_ref> / c0^2
    double e_ref_r = (r < n_m) ? ref.cas_energies.Span()[r]
                               : ref.cas_energies.Span()[n_m - 1];
    if (c0_sq > 1e-12) {
      T h_exp{};
      for (std::size_t i = 0; i < n_m; ++i) {
        for (std::size_t j = 0; j < n_m; ++j) {
          h_exp += ArrayConjugate(eig_vecs.At({i, r})) *
                   ref.h_ref.Span()[i * n_m + j] * eig_vecs.At({j, r});
        }
      }
      e_ref_r = std::real(h_exp) / c0_sq;
    }
    res.relaxed_ref_energies.Span()[r] = e_ref_r;
    const double dE = e_var - e_ref_r;
    res.corr_energies.Span()[r] = dE;

    if (options.davidson_correction) {
      const double dq = (1.0 - c0_sq) * dE;
      const double dqr = (c0_sq > 1e-12) ? ((1.0 - c0_sq) / c0_sq) * dE : 0.0;
      res.davidson_q_corrections.Span()[r] = dq;
      res.davidson_q_energies.Span()[r] = e_var + dq;
      res.renormalized_q_corrections.Span()[r] = dqr;
      res.renormalized_q_energies.Span()[r] = e_var + dqr;
    } else {
      res.davidson_q_corrections.Span()[r] = 0.0;
      res.davidson_q_energies.Span()[r] = e_var;
      res.renormalized_q_corrections.Span()[r] = 0.0;
      res.renormalized_q_energies.Span()[r] = e_var;
    }
  }

  res.e_ref = res.relaxed_ref_energies.Span()[0];
  res.e_variational = res.variational_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.e_plus_q = res.davidson_q_energies.Span()[0];
  res.e_plus_qr = res.renormalized_q_energies.Span()[0];
  res.ref_weight = res.ref_weights.Span()[0];
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// High-level molecular FIC-MRCISD facade composable directly from HF +
// MCSCFResult.
template <class HF, std::size_t targets, LapackScalar T>
class MRCI {
  static constexpr bool kSpinor = !std::same_as<T, double>;

 public:
  MRCI(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : hf_(hf), mcscf_(mcscf) {}

  MRCIResult<T> Run(const MRCIOptions& options = {}) const {
    Runtime runtime;
    ExecutionContext context(runtime);
    auto res = Run(context, options);
    context.Close();
    runtime.Shutdown();
    return res;
  }

  MRCIResult<T> Run(ExecutionContext& context, const MRCIOptions& options = {},
                    std::span<const std::size_t> model_subset = {}) const {
    options.Validate();
    const auto allocator = mcscf_.reference.Molecule().GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    const CITrialOrbitals<T>* trial =
        mcscf_.frame.has_value() ? &(*mcscf_.frame) : nullptr;

    // Preflight EEEE memory budget before running full AO2MO!
    const auto ne = partition.n_external;
    const std::size_t eeee_bytes =
        (ne > 0 &&
         ne * ne <= std::numeric_limits<std::size_t>::max() / (ne * ne))
            ? (ne * ne * ne * ne * sizeof(T))
            : std::numeric_limits<std::size_t>::max();
    ArrayRequire(eeee_bytes <= options.eeee_memory_budget,
                 ArrayErrorCode::kWorkspace);

    ICMOIntegrals<T> ints;
    if constexpr (!kSpinor) {
      ints = ICMOIntegrals<double>::FromMolecularSpatialHF(
          context, hf_, mcscf_.reference, partition,
          ICIntegralDemand::kMRCISDFull, allocator, trial,
          options.integral_backend);
    } else {
      ints = ICMOIntegrals<std::complex<double>>::FromMolecularSpinor2CHF(
          context, hf_, mcscf_.reference, partition,
          ICIntegralDemand::kMRCISDFull, allocator, trial,
          options.integral_backend);
    }
    const auto full_ref =
        ICReference<T>::FromMCSCF(mcscf_, ints, allocator, &context);
    if (model_subset.empty()) {
      return RunMRCI<T>(ints, full_ref, options, allocator, &context);
    }
    const auto sub_ref =
        full_ref.Subset(model_subset, ints, allocator, &context);
    return RunMRCI<T>(ints, sub_ref, options, allocator, &context);
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
};

template <class HF, std::size_t targets, LapackScalar T>
MRCI(const HF&, const MCSCFResult<targets, T>&) -> MRCI<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_MRCI_MRCI_HPP
