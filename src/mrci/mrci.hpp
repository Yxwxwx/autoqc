#ifndef AUTOQC_MRCI_MRCI_HPP
#define AUTOQC_MRCI_MRCI_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "ic/active_space.hpp"
#include "ic/driver.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/metric.hpp"
#include "ic/mrcisd_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/reference.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mrci/external_integrals.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/eigensolver.hpp"
#include "utils/eigensolver_storage.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/integrals.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"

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

  ICIterationOptions execution{};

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
  ICActiveSpaceReport active_space;
  ICSector sector = ICSector::kCCVV;
  std::string_view name;
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  double metric_herm_defect = 0.0;
  double dyall_restoration_defect = 0.0;
};

template <LapackScalar T>
struct MRCIResult {
  MRCIResult() = default;
  MRCIResult(const MRCIResult&) = delete;
  MRCIResult& operator=(const MRCIResult&) = delete;
  MRCIResult(MRCIResult&&) = default;
  MRCIResult& operator=(MRCIResult&&) = delete;
  ~MRCIResult() = default;

  // Molecular entry points retain the allocator until all buffers are freed.
  std::shared_ptr<const MoleOwner> resource_owner;
  std::shared_ptr<BudgetAllocator<true>> iteration_owner;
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
  ICIterationProfile profile{};
  double wall_seconds = 0.0;

  bool HasReferenceProjection(std::size_t root) const {
    ArrayRequire(root < n_roots, ArrayErrorCode::kShape);
    return ref_weights.Data()[root] > 1e-12;
  }
};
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
bool MRCIStreamExternal(std::size_t ne, const MRCIOptions& options,
                        std::size_t limit) {
  const auto n2 = ArrayMultiply(ne, ne);
  const auto bytes = ArrayMultiply(ArrayMultiply(n2, n2), sizeof(T));
  return options.execution.storage == ICStorage::kOutOfCore ||
         bytes > options.eeee_memory_budget || bytes > limit / 3;
}

template <LapackScalar T, class ExternalSource>
MRCIResult<T> RunMRCIWithFrame(ICMOIntegrals<T>&& molecular,
                               const ICMOIntegrals<T>* borrowed,
                               const ICReference<T>& ref,
                               const MRCIOptions& options, Allocator allocator,
                               ExecutionContext* context,
                               ExternalSource&& publish) {
  const auto& ints_in = borrowed ? *borrowed : molecular;
  const Timer<> timer;
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>();
  options.Validate();
  ref.Validate(ints_in);
  const auto limit =
      ICCommonCapacity(context, ICIterationLimit(options.execution, context));
  constexpr auto ext = MROrbitalDomain::kExternal;
  constexpr auto eeee_slot = ICMOIntegrals<T>::Block2Index(ext, ext, ext, ext);
  const auto ne = ints_in.dims.n_external;
  const bool need_eeee = ne >= (kSpinor ? 2UZ : 1UZ);
  const bool tiled = need_eeee && (MRCIStreamExternal<T>(ne, options, limit) ||
                                   !ints_in.has_eri[eeee_slot]);
  const auto demand =
      tiled ? ICIntegralDemand::kMRCISDNoEEEE : ICIntegralDemand::kMRCISDFull;
  // A tiled ladder may still need the unrotated four-external block.
  const bool reuse = !borrowed && !(tiled && ints_in.has_eri[eeee_slot]);
  MRCIResult<T> res;
  CollectivePhase(context, [&] {
    ICCheckIterationInputs<T>(ints_in.dims, ref.n_states, demand,
                              options.execution, limit, reuse);
    res.iteration_owner = std::allocate_shared<BudgetAllocator<true>>(
        ResourceAllocator<BudgetAllocator<true>>(allocator), allocator, limit);
  });
  allocator = res.iteration_owner->GetAllocator();

  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);
  const std::size_t n_roots = (options.nroots == 0) ? n_m : options.nroots;

  if constexpr (std::same_as<std::remove_cvref_t<ExternalSource>,
                             std::nullptr_t>) {
    ArrayRequire(!need_eeee || ints_in.has_eri[eeee_slot],
                 ArrayErrorCode::kLayout);
  }
  // Semicanonicalize I/E wrt SA Fock for a clean diagonal Dyall preconditioner
  // (note: the exact MRCI Hamiltonian spectrum is strictly invariant under
  //  arbitrary I/E unitary rotations!).
  const Timer<> orbital_timer;
  auto ints = reuse ? std::move(molecular) : ints_in.Clone(allocator, !tiled);
  const NDArray<const T, 2> sa_rdm1(ref.sa_rdm1.Span(), {na, na});
  Buffer<double> eps_i, eps_e;
  Buffer<T> external_rotation;
  ICPrepareFockAndOrbitals(ints, sa_rdm1, options.semicanonicalize, allocator,
                           eps_i, eps_e, context,
                           tiled ? &external_rotation : nullptr);
  res.profile.orbital_seconds = orbital_timer.Elapsed().wall;
  // Prepare active S, Dyall H_act, and RHS source B across all model states.
  CollectivePhase(context, [&] {
    res.profile.memory = ICPlanActiveIteration(
        ints, ref, demand, options.execution, limit, allocator, false, reuse);
  });
  auto prep_flags = options.execution.Preparation<T>(na);
  prep_flags.stream_active_matrices = res.profile.memory.stream_active_matrices;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = true;
  prep_flags.need_active_fock = false;
  prep_flags.need_rhs = true;
  prep_flags.max_rdm_rank = 4;
  ICTransitionStore<T> transitions(
      ref, na, 4, *prep_flags.rdm_layout, options.execution,
      ICRDMCacheBudget(res.profile.memory, options.execution.storage,
                       res.iteration_owner->AvailableBytes()),
      allocator, context);
  auto bundle = ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(),
                                   eps_e.Span(), allocator, context,
                                   options.workspace_limit, &transitions);

  // Build orthonormalized, H_act-diagonalized active basis X_eff = X * Z per
  // class.
  PmrResource pmr(allocator);
  const Timer<> basis_timer;
  std::pmr::vector<ICActiveBasis<T>> bases(&pmr);
  bases.reserve(kClasses);
  std::size_t n_ext = 0;
  res.n_model = n_m;
  res.n_roots = n_roots;
  res.class_report_count = kClasses;

  for (std::size_t c = 0; c < kClasses; ++c) {
    auto& b = bases.emplace_back(&pmr);
    CollectivePhase(context, [&] {
      b.offset = n_ext;
      b.tuples = ICEnumerateExternalTuples<T>(c, ints.dims, eps_i.Span(),
                                              eps_e.Span(), &pmr);
    });
    ICBuildActiveBasis<T>(b, bundle, c, ints.dims, transitions, prep_flags,
                          options.metric, allocator, context);
    const auto& blk = bundle.classes[c];
    auto& rep = res.class_reports[c];
    res.profile.memory.retained_basis_bytes = ArraySizeAdd(
        res.profile.memory.retained_basis_bytes,
        ArraySizeAdd(
            ArrayMultiply(ArraySizeAdd(b.transform.Size(), b.source.Size()),
                          sizeof(T)),
            ArrayMultiply(b.spec.Size(), sizeof(double))));
    rep.active_space = b.report;
    rep.sector = ICClassSector<T>(c);
    rep.name = ICClassName<T>(c);
    rep.raw_active_dim = b.d_raw;
    rep.kept_active_dim = b.r;
    rep.n_tuples = b.n_tuples;
    rep.metric_herm_defect = blk.metric_herm_defect;
    rep.dyall_restoration_defect = blk.dyall_restoration_defect;
    n_ext = ArraySizeAdd(n_ext, ArrayMultiply(b.n_tuples, b.r));
  }

  CollectivePhase(context, [&] { transitions.FinishClasses(res.profile); });
  res.profile.basis_seconds = basis_timer.Elapsed().wall;
  std::optional<ICExternalLadder<T>> ladder;
  if (tiled) {
    CollectivePhase(context, [&] {
      ladder.emplace(ne, allocator, context, options.execution,
                     std::min(options.eeee_memory_budget,
                              res.iteration_owner->AvailableBytes()),
                     transitions.HasLocalPairs());
    });
    if (!reuse && ints_in.has_eri[eeee_slot]) {
      CollectivePhase(context, [&] {
        if (transitions.HasLocalPairs()) {
          ladder->FromDense(ints_in.ERIBlock(ext, ext, ext, ext),
                            external_rotation.Span(), allocator);
        }
      });
    } else if constexpr (!std::same_as<std::remove_cvref_t<ExternalSource>,
                                       std::nullptr_t>) {
      publish(*ladder, external_rotation.Span(), allocator);
    }
    external_rotation = {};
    if constexpr (!kSpinor) {
      const auto width = std::max(na, ints.dims.n_inactive);
      CollectivePhase(context, [&] {
        ladder->PrepareScalarLadder(
            allocator, context,
            std::min(options.eeee_memory_budget,
                     res.iteration_owner->AvailableBytes()),
            ArrayMultiply(width, width));
      });
    }
  }
  const std::size_t n_total = ArraySizeAdd(n_m, n_ext);
  res.profile.preparation = bundle.profile;
  res.external_dimension = n_ext;
  res.total_dimension = n_total;
  ArrayRequire(n_roots <= n_total, ArrayErrorCode::kShape);
  const std::size_t init_cols = std::max(n_roots, n_m);
  const std::size_t subspace = options.max_subspace == 0
                                   ? std::max(32UZ, 8 * n_roots)
                                   : options.max_subspace;
  const std::size_t max_subspace = std::clamp(subspace, init_cols, n_total);
  ArrayRequire(max_subspace == n_total || max_subspace > n_roots,
               ArrayErrorCode::kShape);

  // Project source B_orth [n_ext, n_m] (row-major) ONCE
  auto b_orth = AllocateSolverBuffer<T>(allocator, n_ext * n_m);
  for (auto& b : bases) {
    if (b.source.Size()) {
      std::ranges::copy(b.source.Span(), b_orth.Data() + b.offset * n_m);
      b.source = {};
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
    if (b.r == 0 || b.n_tuples == 0) {
      continue;
    }
    for (std::size_t t = 0; t < b.n_tuples; ++t) {
      for (std::size_t p = 0; p < b.r; ++p) {
        diag_h.Span()[n_m + b.offset + t * b.r + p] =
            b.spec.Span()[p] + b.tuples[t].delta_orb;
      }
    }
  }

  using CoreData = std::conditional_t<kSpinor, ICSpinorMRCISDSigmaData,
                                      ICScalarMRCISDSigmaData>;
  using CoreMeta = std::conditional_t<kSpinor, ICSpinorMRCISDSigmaMeta,
                                      ICScalarMRCISDSigmaMeta>;
  using EeeeData = std::conditional_t<kSpinor, ICSpinorMRCISDEEEEData,
                                      ICScalarMRCISDEEEEData>;
  using EeeeMeta = std::conditional_t<kSpinor, ICSpinorMRCISDEEEEMeta,
                                      ICScalarMRCISDEEEEMeta>;
  ICMRProgramRunner<T, CoreData> core_runner;
  using TiledEEEE = ICTiledExternalProgram<EeeeData, kSpinor>;
  std::variant<ICMRProgramRunner<T, EeeeData>, ICMRProgramRunner<T, TiledEEEE>>
      eeee_runner;
  std::optional<ICIterationChannels<T>> channels;

  const WickExecutionPolicy wick_policy{
      .einsum = context ? EinsumPolicyFor(context->Policy())
                        : EinsumExecutionPolicy{DefaultThreadLimit()},
      .operand_cache_bytes = options.execution.operand_cache_bytes / 2};
  bool paired = tiled;
  std::span<double> recoupled;
  if constexpr (!kSpinor) {
    if (!tiled && reuse && ints.symmetric_blocks &&
        ne >= WickRealPairLadder::kMinOrbitals) {
      const auto width = std::max(na, ints.dims.n_inactive);
      const auto plan = WickRealPairLadder(ne, wick_policy.einsum);
      const auto columns = ArrayMultiply(width, width);
      paired = plan.FitsDense(columns);
      // All ranks select the same generated program. Only owners need the
      // pair values, even when idle ranks later share the core contraction.
      if (paired && transitions.HasLocalPairs()) {
        recoupled =
            plan.RecoupleInPlace(ints.eri_blocks[eeee_slot].Span(), columns);
        ints.has_eri[eeee_slot] = false;
        res.profile.eri_packed_bytes = ArrayMultiply(
            ArraySizeAdd(plan.Representatives(), plan.Elements(0)), sizeof(T));
      }
    }
  }
  if (paired) {
    eeee_runner.template emplace<1>();
  }
  const bool distribute = n_ext && paired && transitions.ShareSingle();
  if (distribute) {
    // Charge the ladder owner for three pair-matrix reads and their
    // GEMMs. The throughput estimate affects placement only.
    const auto i = as<double>(ints.dims.n_inactive), a = as<double>(na);
    const auto pairs = as<double>(PairCount(ne, ICExternalLadder<T>::kKind));
    core_runner.Partition(*context,
                          pairs * pairs * (3. + (i * i + i * a + a * a) / 32.));
  }
  auto run_terms = [&]<bool prepare_only>() {
    transitions.template ForEach<prepare_only>(
        [&](std::size_t b, std::size_t k, const auto& rdm, bool adjoint,
            std::uint64_t epoch) {
          const auto amplitudes = channels->Amplitudes(k);
          const auto sector = transitions.Sector(ints.symmetry, b, k);
          core_runner.template Run<prepare_only>(
              ints, rdm, amplitudes, allocator, options.workspace_limit,
              [&](const auto& ws) {
                channels->template Gather<CoreMeta>(b, ws);
              },
              adjoint, &res.profile.wick_binding_seconds,
              &res.profile.wick_action_seconds, wick_policy, epoch, {},
              options.execution.use_symmetry, transitions.HasStateSymmetry(),
              sector);
          if (need_eeee && (!distribute || context->Rank() == 0)) {
            const auto gather = [&](const auto& ws) {
              channels->template Gather<EeeeMeta>(b, ws);
            };
            if (paired) {
              std::get<1>(eeee_runner)
                  .template Run<prepare_only>(
                      ints, rdm, amplitudes, allocator, options.workspace_limit,
                      gather, adjoint, &res.profile.wick_binding_seconds,
                      &res.profile.wick_action_seconds, wick_policy, epoch, {},
                      options.execution.use_symmetry,
                      transitions.HasStateSymmetry(), sector,
                      [&](auto in, auto out, T alpha, T beta, bool odd_rhs) {
                        if constexpr (!kSpinor) {
                          if (!tiled) {
                            WickRealPairLadder(ne, wick_policy.einsum)
                                .Apply(in, out, alpha, beta, recoupled);
                            return;
                          }
                        }
                        ladder->Apply(in, out, alpha, beta, kSpinor && odd_rhs);
                      });
            } else {
              std::get<0>(eeee_runner)
                  .template Run<prepare_only>(
                      ints, rdm, amplitudes, allocator, options.workspace_limit,
                      gather, adjoint, &res.profile.wick_binding_seconds,
                      &res.profile.wick_action_seconds, wick_policy, epoch, {},
                      options.execution.use_symmetry,
                      transitions.HasStateSymmetry(), sector);
            }
          }
        },
        core_runner.KetBatch());
  };
  CollectivePhase(context, [&] {
    if (n_ext && transitions.HasLocalPairs()) {
      channels.emplace(ints, bases, n_m, allocator, context);
      run_terms.template operator()<true>();
    }
  });
  // Matrix-free single-column sigma action: out = (H - E_closed I) * in
  auto apply_one = [&](std::span<const T> v_in, std::span<T> sig_out) {
    const Timer<> action_timer;
    std::ranges::fill(sig_out, T{});

    // 1. Reference-Reference: sig_ref = active_h_ref * c_ref
    const auto [ref_begin, ref_end] = ICOwnedRange(n_m, context);
    for (std::size_t i = ref_begin; i < ref_end; ++i) {
      T acc{};
      for (std::size_t j = 0; j < n_m; ++j) {
        acc += bundle.active_h_ref.Span()[i * n_m + j] * v_in[j];
      }
      sig_out[i] = acc;
    }

    // 2. Reference <-> External coupling via pre-projected B_orth
    const auto [ext_begin, ext_end] = ICOwnedRange(n_ext, context);
    for (std::size_t e = ext_begin; e < ext_end; ++e) {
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
      if (b.r == 0 || b.n_tuples == 0) {
        continue;
      }
      const auto [first, last] = ICOwnedRange(b.n_tuples, context);
      for (std::size_t t = first; t < last; ++t) {
        const auto off = n_m + b.offset + t * b.r;
        for (std::size_t p = 0; p < b.r; ++p) {
          sig_out[off + p] += T(b.spec.Span()[p]) * v_in[off + p];
        }
      }
    }

    const auto external = v_in.subspan(n_m);
    if (std::ranges::any_of(external, [](T value) { return value != T{}; })) {
      ++res.profile.operator_applications;
      CollectivePhase(context, [&] {
        if (!transitions.HasLocalPairs()) {
          return;
        }
        channels->Lift(external);
        run_terms.template operator()<false>();
        channels->ProjectAdd(sig_out.subspan(n_m));
      });
    }
    res.profile.operator_seconds += action_timer.Elapsed().wall;
  };

  // Configure and invoke AutoQC's native multiroot DavidsonInto!
  EigenSolverOptions d_opts;
  if (context) {
    d_opts.execution = ICSolverPolicy(context, n_total);
  }
  d_opts.nroots = n_roots;
  d_opts.block_size = (options.block_size == 0) ? n_roots : options.block_size;
  d_opts.max_subspace = max_subspace;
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

  auto eig_vals = AllocateSolverBuffer<double>(allocator, n_roots);
  auto root_reps = AllocateSolverBuffer<EigenRootReport>(allocator, n_roots);
  res.ref_coefficients =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(n_m, n_roots));
  const Timer<> solver_timer;
  ICWithSolverSpace<T>(
      context, allocator, n_total,
      [&](const auto& space, ICDistributedCoordinates<T>* coordinates) {
        const auto local = space.StorageElements(1);
        const auto offset = coordinates ? coordinates->Offset() : 0UZ;
        res.profile.local_solver_elements = local;
        res.profile.global_solver_elements = n_total;
        // NDArraySpace binds each Davidson column contiguously.
        auto vec_op = [&](NDArray<const T, 1> x, NDArray<T, 1> y) {
          ArrayRequire(
              x.IsContiguous() && !x.IsConjugated() && y.IsContiguous(),
              ArrayErrorCode::kLayout);
          const std::span<const T> in(x.data(), x.Size());
          const std::span<T> out(y.data(), y.Size());
          if (coordinates) {
            coordinates->ApplyAdditive(apply_one, in, out);
          } else {
            apply_one(in, out);
          }
        };

        // Exact Dyall diagonal preconditioner for DavidsonInto
        auto diag_precond = [&](NDArray<const T, 1> r_vec, NDArray<T, 1> t_vec,
                                SolverStep step) {
          for (std::size_t i = 0; i < local; ++i) {
            double d = diag_h.Span()[offset + i] - step.shift;
            if (std::abs(d) < options.diagonal_floor) {
              d = (d >= 0.0) ? options.diagonal_floor : -options.diagonal_floor;
            }
            t_vec.At({i}) = r_vec.At({i}) / T(d);
          }
        };

        // Initial guess: exact reference model states (identity on [0..n_m-1],
        // plus lowest diagonal external basis vectors if n_roots > n_m).
        auto init_buf =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(local, init_cols));
        std::ranges::fill(init_buf.Span(), T{});
        auto init_mat = space.Bind(init_buf.Span(), init_cols);
        const auto seed = [&](std::size_t global, std::size_t col) {
          if (global >= offset && global - offset < local) {
            init_mat.At({global - offset, col}) = T{1};
          }
        };
        for (std::size_t k = 0; k < std::min(init_cols, n_m); ++k) {
          seed(k, k);
        }
        if (init_cols > n_m) {
          std::pmr::vector<std::pair<double, std::size_t>> ext_order(&pmr);
          ext_order.reserve(n_ext);
          for (std::size_t e = 0; e < n_ext; ++e) {
            ext_order.emplace_back(diag_h.Span()[n_m + e], n_m + e);
          }
          std::ranges::sort(ext_order);
          for (std::size_t k = n_m; k < init_cols; ++k) {
            seed(ext_order[k - n_m].second, k);
          }
        }

        auto eig_vecs_buf =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(local, n_roots));
        auto eig_vecs = space.Bind(eig_vecs_buf.Span(), n_roots);
        res.profile.memory.solver_live_bytes =
            res.iteration_owner->Stats().live_bytes;
        const auto solver_limit =
            ICCommonCapacity(context, res.iteration_owner->AvailableBytes());
        const auto resident = EigenWorkspace(space, d_opts);
        const bool disk =
            options.execution.storage == ICStorage::kOutOfCore ||
            (context && context->Size() > 1
                 ? context->MaxCount(resident.Bytes() > solver_limit) != 0
                 : resident.Bytes() > solver_limit);
        ArrayRequire(!disk || options.execution.storage != ICStorage::kInCore,
                     ArrayErrorCode::kWorkspace);
        const auto staging = std::min(
            max_subspace,
            std::max({init_cols, d_opts.block_size, d_opts.restart_keep}));
        const auto plan = disk ? EigenWorkspace(space, d_opts, solver_limit,
                                                true, staging, staging)
                               : resident;
        res.profile.history_workspace_bytes = plan.Bytes();
        Buffer<std::byte> backing;
        CollectivePhase(context, [&] {
          auto memory = plan.Allocate(allocator);
          ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
          backing = std::move(memory.Value());
        });
        SolverWorkspace workspace(plan, space, backing.Span());
        auto solve = [&](auto& action) {
          return DavidsonInto(
              space, action, diag_precond, space.ReadOnly(init_mat.AsConst()),
              eig_vals.Span(), eig_vecs, root_reps.Span(), d_opts, workspace);
        };
        if (disk) {
#if defined(AUTOQC_USE_HDF5)
          std::optional<ICIterationRows<T>> history;
          Buffer<T> slabs;
          CollectivePhase(context, [&] {
            const auto wire = sizeof(T) * (kStorageComplex<T> ? 2UZ : 1UZ);
            const auto available = solver_limit - plan.Bytes();
            ArrayRequire(available >= 2 * sizeof(T) + wire,
                         ArrayErrorCode::kWorkspace);
            const auto slab_count =
                std::min({local, 4096UZ, (available - wire) / (2 * sizeof(T))});
            slabs = AllocateSolverBuffer<T>(allocator, 2 * slab_count);
            const auto io_bytes =
                std::min(64UZ << 10, available - slabs.Span().size_bytes());
            history.emplace(context, allocator, options.execution.scratch_dir,
                            ArrayMultiply(2, max_subspace),
                            std::max(1UZ, local), io_bytes);
            res.profile.history_workspace_bytes =
                ArraySizeAdd(plan.Bytes(),
                             ArraySizeAdd(slabs.Span().size_bytes(), io_bytes));
          });
          StoredDavidsonAction stored(space, vec_op, *history, max_subspace,
                                      slabs.Span());
          res.solver_report = solve(stored);
          res.profile.history_read_bytes = history->Stats().read_bytes;
          res.profile.history_written_bytes = history->Stats().written_bytes;
          CollectivePhase(context, [&] { history->Finish(); });
#else
          throw ArrayError(ArrayErrorCode::kBackend);
#endif
        } else {
          if (transitions.CanGroupKets()) {
            core_runner.PrepareKet(
                allocator, std::min(options.workspace_limit,
                                    res.iteration_owner->AvailableBytes()));
          } else if constexpr (!kSpinor) {
            if (n_m == 1 && !transitions.OnDisk()) {
              core_runner.PrepareSigma(
                  allocator, std::min(options.workspace_limit,
                                      res.iteration_owner->AvailableBytes()));
            }
          }
          res.solver_report = solve(vec_op);
          core_runner.KetBatch() = {};
        }
        ArrayRequire(res.solver_report.converged_roots == n_roots,
                     ArrayErrorCode::kNumeric);

        std::ranges::fill(res.ref_coefficients.Span(), T{});
        for (std::size_t r = 0; r < n_roots; ++r) {
          for (std::size_t i = 0; i < local && i + offset < n_m; ++i) {
            res.ref_coefficients.Data()[r * n_m + i + offset] =
                eig_vecs.At({i, r});
          }
        }
        if (coordinates) {
          context->Sum(res.ref_coefficients.Span());
        }
      });

  res.profile.solver_seconds = solver_timer.Elapsed().wall;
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

  for (std::size_t r = 0; r < n_roots; ++r) {
    const double e_var = eig_vals.Span()[r] + ints.e_closed;
    res.variational_energies.Span()[r] = e_var;
    res.residuals.Span()[r] = root_reps.Span()[r].residual;

    // Physical reference projector weight c0^2 = sum_{I=0}^{M-1} |c_ref[I]|^2
    double c0_sq = 0.0;
    for (std::size_t i = 0; i < n_m; ++i) {
      const T ci = res.ref_coefficients.Data()[r * n_m + i];
      c0_sq += std::norm(ci);
    }
    res.ref_weights.Span()[r] = c0_sq;

    // Relaxed reference energy <c_ref | H_ref | c_ref> / c0^2
    double e_ref_r = std::numeric_limits<double>::quiet_NaN();
    if (res.HasReferenceProjection(r)) {
      T h_exp{};
      for (std::size_t i = 0; i < n_m; ++i) {
        for (std::size_t j = 0; j < n_m; ++j) {
          h_exp += ArrayConjugate(res.ref_coefficients.Data()[r * n_m + i]) *
                   ref.h_ref.Span()[i * n_m + j] *
                   res.ref_coefficients.Data()[r * n_m + j];
        }
      }
      e_ref_r = std::real(h_exp) / c0_sq;
    }
    res.relaxed_ref_energies.Span()[r] = e_ref_r;
    const double d_e = e_var - e_ref_r;
    res.corr_energies.Span()[r] = d_e;

    if (options.davidson_correction) {
      const double dq = (1.0 - c0_sq) * d_e;
      const double dqr = res.HasReferenceProjection(r)
                             ? dq / c0_sq
                             : std::numeric_limits<double>::quiet_NaN();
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
  CollectivePhase(context, [&] { transitions.Finish(res.profile); });
  res.profile.wick_plan_builds =
      core_runner.PlanBuilds() +
      std::visit([](const auto& runner) { return runner.PlanBuilds(); },
                 eeee_runner);
  if (ladder) {
    CollectivePhase(context, [&] { ladder->Finish(res.profile); });
  }
  res.profile.memory.peak_bytes = res.iteration_owner->Stats().peak_bytes;
  if (ref.source) {
    res.profile.native_rdm = ref.source->Profile();
  }
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

template <LapackScalar T, class ExternalSource>
MRCIResult<T> RunMRCIWithSource(const ICMOIntegrals<T>& ints_in,
                                const ICReference<T>& ref,
                                const MRCIOptions& options, Allocator allocator,
                                ExecutionContext* context,
                                ExternalSource&& publish) {
  return RunMRCIWithFrame<T>({}, &ints_in, ref, options, allocator, context,
                             std::forward<ExternalSource>(publish));
}

template <LapackScalar T>
MRCIResult<T> RunMRCI(const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
                      const MRCIOptions& options, Allocator allocator,
                      ExecutionContext* context = nullptr) {
  return RunMRCIWithSource(ints, ref, options, allocator, context, nullptr);
}

// High-level molecular FIC-MRCISD facade composable directly from HF +
// MCSCFResult.
template <class HF, std::size_t targets, LapackScalar T>
class MRCI {
 public:
  MRCI(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : MRCI(hf, ICMCSCFReference<targets, T>{mcscf}) {}

  MRCI(const HF& hf, ICMCSCFReference<targets, T> input)
      : hf_(hf), mcscf_(input.result), reference_(std::move(input)) {}

  MRCIResult<T> Run(const MRCIOptions& options = {}) const {
    if (reference_.bound_context) {
      ArrayRequire(!reference_.lifetime.expired(), ArrayErrorCode::kLayout);
      return Run(*reference_.bound_context, options);
    }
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
    const auto native_reservation = reference_.ReserveNative(context);
    const auto& mol = mcscf_.reference.Molecule();
    const auto limit = reference_.AvailableBytes(
        context, options.execution.memory_budget_bytes);
    BudgetAllocator<true> input_memory(mol.GetAllocator(), limit);
    const auto allocator = input_memory.GetAllocator();
    const auto partition =
        reference_.Partition(context, input_memory, options.extra_frozen);
    // In the fitted spinor path rotate the factors, never the full
    // four-index tensor, when a pair panel fits the external space.
    const bool fitted_panels =
        mol.View().coulomb &&
        (ICExternalLadder<T>::kSpinor
             ? PairCount(partition.n_external, ICExternalLadder<T>::kKind) >=
                   ICExternalLadder<T>::kPanelThreshold
             : partition.n_external >= WickRealPairLadder::kMinOrbitals);
    const auto demand =
        fitted_panels ||
                MRCIStreamExternal<T>(partition.n_external, options, limit)
            ? ICIntegralDemand::kMRCISDNoEEEE
            : ICIntegralDemand::kMRCISDFull;
    const auto selected = reference_.ModelSize(model_subset);
    ICCheckIterationInputs<T>(partition.Dims(), selected, demand,
                              options.execution, limit);
    const Timer<> input_timer;
    auto ints =
        ICMOIntegrals<T>::FromMCSCF(context, hf_, mcscf_, partition, demand,
                                    allocator, options.integral_backend);
    const double ao2mo = input_timer.Elapsed().wall;
    const auto cache = std::min(limit / 32, 32UZ << 20);
    const auto full_ref = reference_.Prepare(
        ints, allocator, context,
        {cache, options.execution.storage == ICStorage::kOutOfCore,
         options.execution.scratch_dir});
    std::optional<ICReference<T>> subset;
    if (!model_subset.empty()) {
      subset.emplace(full_ref.Subset(model_subset, ints, allocator, &context));
    }
    const double reference_time = input_timer.Elapsed().wall - ao2mo;
    auto controls = options;
    controls.execution.memory_budget_bytes =
        full_ref.SolverLimit(context, input_memory.AvailableBytes());
    const auto publish = [&](ICExternalLadder<T>& out,
                             std::span<const T> rotation, Allocator resource) {
      const auto& reference = mcscf_.reference;
      const auto mo = mcscf_.frame ? mcscf_.frame->Coefficients(reference)
                                   : reference.Coefficients();
      MRCIPublishMolecularExternal<T>(
          out, reference, mo, partition.External(), rotation,
          options.integral_backend, resource, context,
          controls.execution.memory_budget_bytes, ICMolecularCoulombScale(hf_));
    };
    const auto live = input_memory.Stats().live_bytes;
    auto result = RunMRCIWithFrame<T>(std::move(ints), nullptr,
                                      subset ? *subset : full_ref, controls,
                                      mol.GetAllocator(), &context, publish);
    result.profile.ao2mo_seconds = ao2mo;
    result.profile.reference_seconds = reference_time;
    result.profile.memory.input_live_bytes = live;
    result.profile.memory.input_peak_bytes = input_memory.Stats().peak_bytes;
    result.resource_owner = mol.ResourceOwner();
    return result;
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
  ICMCSCFReference<targets, T> reference_;
};

template <class HF, std::size_t targets, LapackScalar T>
MRCI(const HF&, const MCSCFResult<targets, T>&) -> MRCI<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_MRCI_MRCI_HPP
