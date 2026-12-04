#ifndef AUTOQC_NEVPT2_NEVPT2_HPP
#define AUTOQC_NEVPT2_NEVPT2_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#endif

#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/nevpt2_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "nevpt2/mps_response.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/packed.hpp"

#if defined(AUTOQC_USE_HDF5)
#include "ic/iteration.hpp"
#endif

namespace autoqc {

enum class NEVPT2Variant : std::uint8_t {
  kSC = 0,   // Single-state strongly contracted NEVPT2
  kFIC = 1,  // Single-state fully/partially internally contracted NEVPT2
  kQDSCVanVleck = 2,  // Quasi-degenerate SC-NEVPT2, Hermitian Van Vleck H_eff
  kQDSCBloch = 3,     // Quasi-degenerate SC-NEVPT2, non-Hermitian Bloch H_eff
  kMSFICSSSR = 4,     // Multistate FIC-NEVPT2, SS-SR contraction
  kMSFICMSMR = 5,     // Multistate FIC-NEVPT2, MS-MR contraction
};

enum class NEVPT2Method : std::uint8_t { kSS = 0, kQD = 1, kMS = 2 };
enum class NEVPT2Contraction : std::uint8_t { kAuto = 0, kSC = 1, kFIC = 2 };
enum class MSContraction : std::uint8_t { kSSSR = 0, kMSMR = 1 };
enum class QDType : std::uint8_t { kVanVleck = 0, kBloch = 1 };
enum class SCContractionBasis : std::uint8_t {
  kNative = 0,
  kSpatialGrouped = 1
};
enum class NEVPT2Storage : std::uint8_t {
  kAuto = 0,
  kInCore = 1,
  kOutOfCore = 2
};
struct NEVPT2ResolvedMode {
  NEVPT2Variant variant = NEVPT2Variant::kFIC;
  NEVPT2Method method = NEVPT2Method::kSS;
  NEVPT2Contraction contraction = NEVPT2Contraction::kFIC;
  MSContraction ms_contraction = MSContraction::kMSMR;
  QDType qd_type = QDType::kVanVleck;
};

struct NEVPT2Options {
  // Orthogonal method/contraction API (preferred):
  //   method=kSS, contraction=kAuto -> SS-FIC
  //   method=kSS, contraction=kSC   -> SS-SC
  //   method=kQD, contraction=kAuto -> QD-SC (Van Vleck default, Bloch opt-in)
  //   method=kMS, contraction=kAuto -> MS-FIC (MS-MR default, SS-SR opt-in)
  NEVPT2Method method = NEVPT2Method::kSS;
  NEVPT2Contraction contraction = NEVPT2Contraction::kAuto;
  MSContraction ms_contraction = MSContraction::kMSMR;
  QDType qd_type = QDType::kVanVleck;
  SCContractionBasis sc_basis = SCContractionBasis::kNative;
  // Non-owning spatial parent labels [n_corr] = [I | A | E], required only
  // when sc_basis == kSpatialGrouped on spinor Hamiltonians.
  // Retain the default for partial designated initialization.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::size_t> sc_spatial_groups{};
  RDMLayoutPolicy rdm_layout = RDMLayoutPolicy::kAuto;
  NEVPT2Storage storage = NEVPT2Storage::kAuto;
  // Legacy combined enum retained for compatibility; conflicts with the
  // orthogonal fields above are rejected during Resolve()/Validate().
  std::optional<NEVPT2Variant> variant = std::nullopt;
  // Standard NEVPT2 uses shift = 0.0. Nonzero real shift applies the audited
  // shift correction H_eff = H_ref + 1/2 (B† T + T† B) - eta * T† S T in
  // FIC / MS-FIC variants only (rejected for SC and QD-SC).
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
  double sc_negative_norm_tolerance = 1e-10;
  double residual_tolerance = 1e-8;
  std::size_t state_index = 0;  // Target state for single-state SC/FIC
  bool semicanonicalize = true;
  bool use_symmetry = true;
  ICTimeReversalPolicy time_reversal = ICTimeReversalPolicy::kAuto;
  std::size_t extra_frozen = 0;
  GtoBackend integral_backend = kGtoBackend;
  std::size_t workspace_limit = 512UZ * 1024 * 1024;
  // Explicit memory budget override in bytes (0 = inherit from context / Mole).
  std::size_t memory_budget_bytes = 0;
  // Maximum concurrent outer (bra, ket) pair workers (0 = auto budget-admitted,
  // 1 = single outer worker with full inner threading).
  std::size_t max_pair_workers = 0;
  // Bounded cross-step packed-operand cache per runner in bytes (0 = auto).
  std::size_t operand_cache_bytes = 0;
  // Optional scratch root directory for HDF5 out-of-core spilling (empty =
  // TMPDIR or /tmp).
  // The default member initializer permits partial designated initialization.
  std::string_view scratch_dir{};  // NOLINT(readability-redundant-member-init)
  NEVPT2SemiInternalSolver semi_internal_solver =
      NEVPT2SemiInternalSolver::kInternalContraction;
  NEVPT2MPSResponseOptions mps_response{};

  ICClassSelection ClassSelection() const noexcept {
    return semi_internal_solver ==
                   NEVPT2SemiInternalSolver::kInternalContraction
               ? ICClassSelection::kAll
               : ICClassSelection::kWithoutSemiInternal;
  }

  NEVPT2ResolvedMode Resolve() const {
    ArrayRequire(method <= NEVPT2Method::kMS &&
                     contraction <= NEVPT2Contraction::kFIC &&
                     ms_contraction <= MSContraction::kMSMR &&
                     qd_type <= QDType::kBloch &&
                     sc_basis <= SCContractionBasis::kSpatialGrouped &&
                     rdm_layout <= RDMLayoutPolicy::kPacked &&
                     storage <= NEVPT2Storage::kOutOfCore &&
                     time_reversal <= ICTimeReversalPolicy::kForce,
                 ArrayErrorCode::kLayout);
    NEVPT2ResolvedMode res{};
    if (variant.has_value()) {
      ArrayRequire(*variant <= NEVPT2Variant::kMSFICMSMR,
                   ArrayErrorCode::kLayout);
      res.variant = *variant;
      switch (*variant) {
        case NEVPT2Variant::kSC:
          res.method = NEVPT2Method::kSS;
          res.contraction = NEVPT2Contraction::kSC;
          break;
        case NEVPT2Variant::kFIC:
          res.method = NEVPT2Method::kSS;
          res.contraction = NEVPT2Contraction::kFIC;
          break;
        case NEVPT2Variant::kQDSCVanVleck:
          res.method = NEVPT2Method::kQD;
          res.contraction = NEVPT2Contraction::kSC;
          res.qd_type = QDType::kVanVleck;
          break;
        case NEVPT2Variant::kQDSCBloch:
          res.method = NEVPT2Method::kQD;
          res.contraction = NEVPT2Contraction::kSC;
          res.qd_type = QDType::kBloch;
          break;
        case NEVPT2Variant::kMSFICSSSR:
          res.method = NEVPT2Method::kMS;
          res.contraction = NEVPT2Contraction::kFIC;
          res.ms_contraction = MSContraction::kSSSR;
          break;
        case NEVPT2Variant::kMSFICMSMR:
          res.method = NEVPT2Method::kMS;
          res.contraction = NEVPT2Contraction::kFIC;
          res.ms_contraction = MSContraction::kMSMR;
          break;
      }
      // Reject conflicting legacy + orthogonal settings.
      ArrayRequire(method == NEVPT2Method::kSS || method == res.method,
                   ArrayErrorCode::kLayout);
      ArrayRequire(contraction == NEVPT2Contraction::kAuto ||
                       contraction == res.contraction,
                   ArrayErrorCode::kLayout);
      ArrayRequire(ms_contraction == MSContraction::kMSMR ||
                       (res.method == NEVPT2Method::kMS &&
                        ms_contraction == res.ms_contraction),
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          qd_type == QDType::kVanVleck ||
              (res.method == NEVPT2Method::kQD && qd_type == res.qd_type),
          ArrayErrorCode::kLayout);
    } else {
      res.method = method;
      res.ms_contraction = ms_contraction;
      res.qd_type = qd_type;
      switch (method) {
        case NEVPT2Method::kSS:
          ArrayRequire(ms_contraction == MSContraction::kMSMR &&
                           qd_type == QDType::kVanVleck,
                       ArrayErrorCode::kLayout);
          res.contraction = (contraction == NEVPT2Contraction::kAuto)
                                ? NEVPT2Contraction::kFIC
                                : contraction;
          res.variant = (res.contraction == NEVPT2Contraction::kSC)
                            ? NEVPT2Variant::kSC
                            : NEVPT2Variant::kFIC;
          break;
        case NEVPT2Method::kQD:
          ArrayRequire(ms_contraction == MSContraction::kMSMR &&
                           contraction != NEVPT2Contraction::kFIC,
                       ArrayErrorCode::kLayout);
          res.contraction = NEVPT2Contraction::kSC;
          res.variant = (qd_type == QDType::kBloch)
                            ? NEVPT2Variant::kQDSCBloch
                            : NEVPT2Variant::kQDSCVanVleck;
          break;
        case NEVPT2Method::kMS:
          ArrayRequire(qd_type == QDType::kVanVleck &&
                           contraction != NEVPT2Contraction::kSC,
                       ArrayErrorCode::kLayout);
          res.contraction = NEVPT2Contraction::kFIC;
          res.variant = (ms_contraction == MSContraction::kSSSR)
                            ? NEVPT2Variant::kMSFICSSSR
                            : NEVPT2Variant::kMSFICMSMR;
          break;
      }
    }
    return res;
  }

  void Validate() const {
    const auto resolved = Resolve();
    ArrayRequire(std::isfinite(shift) && shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    // SC and QD-SC reject nonzero real shift rather than silently ignoring it.
    ArrayRequire(
        resolved.contraction == NEVPT2Contraction::kFIC || shift == 0.0,
        ArrayErrorCode::kLayout);
    // Spatial-grouped SC basis is valid only for SC/QD-SC.
    ArrayRequire(resolved.contraction == NEVPT2Contraction::kSC ||
                     (sc_basis == SCContractionBasis::kNative &&
                      sc_spatial_groups.empty()),
                 ArrayErrorCode::kLayout);
    ArrayRequire(sc_basis == SCContractionBasis::kSpatialGrouped ||
                     sc_spatial_groups.empty(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        std::isfinite(singular_denominator_tolerance) &&
            singular_denominator_tolerance > 0.0 &&
            std::isfinite(sc_norm_tolerance) && sc_norm_tolerance >= 0.0 &&
            std::isfinite(sc_negative_norm_tolerance) &&
            sc_negative_norm_tolerance >= 0.0 &&
            std::isfinite(residual_tolerance) && residual_tolerance >= 0.0,
        ArrayErrorCode::kNumeric);
    metric.Validate();
    effective.Validate();
    ArrayRequire(semi_internal_solver <= NEVPT2SemiInternalSolver::kBigSiteMPS,
                 ArrayErrorCode::kLayout);
    if (ClassSelection() != ICClassSelection::kAll) {
      mps_response.Validate();
    }
  }
};

struct NEVPT2ClassReport {
  ICSector sector = ICSector::kCCVV;
  NEVPT2SemiInternalSolver solver =
      NEVPT2SemiInternalSolver::kInternalContraction;
  std::string_view name;
  double energy =
      0.0;  // SS class energy (or average diagonal correction for MS)
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  std::size_t n_blocks = 1;
  double min_denominator = 0.0;
  double min_abs_denominator = 0.0;
  double max_residual = 0.0;
  double max_null_rhs = 0.0;
  double metric_herm_defect = 0.0;
  double dyall_restoration_defect = 0.0;
  double min_retained_eigenvalue = 0.0;
  double max_eigenvalue = 0.0;
  double condition_number = 0.0;
  double gram_error_before = 0.0;
  double gram_error_after = 0.0;
  double estimated_precision_floor = 0.0;
  double discarded_norm_sum = 0.0;
  double sc_cauchy_max_excess = 0.0;
};

struct NEVPT2ProfileReport {
  ICNativeRDMProfile native_rdm{};
  double ao2mo_seconds = 0.0;
  double semicanonical_seconds = 0.0;
  double rdm_seconds = 0.0;
  double rdm_adjoint_seconds = 0.0;
  double wick_plan_seconds = 0.0;
  double wick_exec_seconds = 0.0;
  double wick_metric_seconds = 0.0;
  double wick_dyall_seconds = 0.0;
  double wick_rhs_seconds = 0.0;
  double assemble_seconds = 0.0;
  double restore_seconds = 0.0;
  double metric_eigh_seconds = 0.0;
  double dyall_eigh_seconds = 0.0;
  double solve_seconds = 0.0;
  double heff_seconds = 0.0;
  double io_seconds = 0.0;
  std::size_t rdm_generation_count = 0;
  std::size_t rdm_peak_bytes = 0;
  std::size_t spill_bytes_written = 0;
  std::size_t spill_bytes_read = 0;
  std::size_t peak_rss_bytes = 0;
  ICRDMStorageLayout rdm_layout_used = ICRDMStorageLayout::kDense;
  NEVPT2Storage storage_used = NEVPT2Storage::kInCore;
  bool tr_rdm_dedup_used = false;
  bool tr_operator_reuse_used = false;

  void AccumulatePrepare(const ICPrepareProfile& p) noexcept {
    rdm_seconds += p.rdm_seconds;
    rdm_adjoint_seconds += p.rdm_adjoint_seconds;
    wick_plan_seconds += p.wick_plan_seconds;
    wick_exec_seconds += p.wick_exec_seconds;
    wick_metric_seconds += p.wick_metric_seconds;
    wick_dyall_seconds += p.wick_dyall_seconds;
    wick_rhs_seconds += p.wick_rhs_seconds;
    assemble_seconds += p.assemble_seconds;
    restore_seconds += p.restore_seconds;
    rdm_generation_count += p.rdm_calls;
    rdm_peak_bytes = std::max(rdm_peak_bytes, p.rdm_peak_bytes);
    tr_rdm_dedup_used |= p.tr_rdm_dedup_used;
    tr_operator_reuse_used |= p.tr_operator_reuse_used;
  }
};

inline std::size_t NEVPT2PeakRssBytes() noexcept {
#if defined(__linux__)
  struct rusage usage{};
  if (::getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0) {
    return as<std::size_t>(usage.ru_maxrss) * 1024UZ;
  }
#endif
  return 0UZ;
}

template <LapackScalar T>
constexpr ICRDMStorageLayout NEVPT2ResolveRDMLayout(RDMLayoutPolicy policy,
                                                    std::size_t n_active) {
  return ICResolveRDMLayout<T>(policy, n_active);
}

// Preflight memory plan for NEVPT2 admission (using build-time manifest
// metadata and exact active/symmetry dimensions).
struct NEVPT2MemoryPlan {
  ICClassSelection class_selection = ICClassSelection::kAll;
  ICRDMStorageLayout rdm_layout = ICRDMStorageLayout::kDense;
  NEVPT2Storage selected_storage = NEVPT2Storage::kInCore;
  std::size_t max_rdm_rank = 4;
  std::size_t rdm_pair_bytes = 0;
  std::size_t resident_bundle_bytes = 0;
  std::size_t outcore_resident_bytes = 0;
  std::size_t irreducible_eigh_bytes = 0;
  std::size_t response_workspace_floor_bytes = 0;
  std::size_t effective_budget_bytes = kMaxAllocation;
  std::size_t spill_threshold_bytes = 64UZ * 1024 * 1024;
  bool fits_in_core = true;
  bool fits_out_of_core = true;
};

template <LapackScalar T>
NEVPT2MemoryPlan NEVPT2EstimatePlan(
    const ICSpaceDimensions& dims, std::size_t n_model,
    std::size_t n_sym_blocks, const NEVPT2Options& options,
    ExecutionContext* context = nullptr,
    ICClassSelection selection = ICClassSelection::kAll) {
  using Full = typename ICActivePrograms<T, ICClassSelection::kAll>::DyallMeta;
  using Partial = typename ICActivePrograms<
      T, ICClassSelection::kWithoutSemiInternal>::DyallMeta;
  NEVPT2MemoryPlan plan{};
  plan.class_selection = selection;
  plan.max_rdm_rank = selection == ICClassSelection::kAll
                          ? Full::kMaxRDMRank
                          : Partial::kMaxRDMRank;
  plan.rdm_layout =
      NEVPT2ResolveRDMLayout<T>(options.rdm_layout, dims.n_active);
  const auto na = dims.n_active;
  const std::size_t sym_div = std::max<std::size_t>(1, n_sym_blocks);

  plan.rdm_pair_bytes =
      ICRDMPairBytes<T>(na, plan.max_rdm_rank, plan.rdm_layout);
  if (selection == ICClassSelection::kWithoutSemiInternal) {
    plan.response_workspace_floor_bytes = NEVPT2ResponseReservation<T>(
        na, std::max(dims.n_inactive, dims.n_external),
        options.mps_response.bond_dimension,
        options.semi_internal_solver == NEVPT2SemiInternalSolver::kBigSiteMPS);
  }

  std::size_t max_md = 0;
  std::size_t max_d = 0;
  std::size_t total_mat_bytes = 0;
  std::size_t total_src_bytes = 0;
  for (std::size_t c = 0; c < ICClassCount<T>(selection); ++c) {
    const auto d = ICClassActiveDim<T>(c, na);
    const auto md = n_model * d;
    max_d = std::max(max_d, d);
    max_md = std::max(max_md, md);
    total_mat_bytes += 2 * md * md * sizeof(T);  // metric + dyall_active
    // Upper bound on tuple count for RHS source tensor [n_tuples, md, n_model].
    const auto sec = ICClassSector<T>(c);
    std::size_t nt = 1;
    switch (sec) {
      case ICSector::kCCVV:
        nt = dims.n_inactive * dims.n_inactive * dims.n_external *
                 dims.n_external / 4 +
             1;
        break;
      case ICSector::kCAVV:
        nt = dims.n_inactive * dims.n_external * dims.n_external / 2 + 1;
        break;
      case ICSector::kCCAV:
        nt = dims.n_inactive * dims.n_inactive * dims.n_external / 2 + 1;
        break;
      case ICSector::kAAVV:
        nt = dims.n_external * dims.n_external / 2 + 1;
        break;
      case ICSector::kCCAA:
        nt = dims.n_inactive * dims.n_inactive / 2 + 1;
        break;
      case ICSector::kCAAV:
        nt = dims.n_inactive * dims.n_external;
        break;
      case ICSector::kAAAV:
        nt = dims.n_external;
        break;
      case ICSector::kCAAA:
        nt = dims.n_inactive;
        break;
      default:
        break;
    }
    total_src_bytes += nt * md * n_model * sizeof(T);
  }
  plan.resident_bundle_bytes = total_mat_bytes + total_src_bytes;

  // Irreducible single symmetry-block Eigh working set (~4 * mb^2 * sizeof(T)
  // for S_b, F_b, X_b, Z_b/F_orth_b).
  const auto mb = (max_md + sym_div - 1) / sym_div;
  plan.irreducible_eigh_bytes = 4 * mb * mb * sizeof(T);

  // Out-of-core working set: 1 RDM pair + restore tiles (min(n_m+2, 8)*d^2) +
  // small resident classes + source + irreducible single-block Eigh.
  const std::size_t restore_tile_bytes =
      std::min<std::size_t>(n_model + 2, 8) * max_d * max_d * sizeof(T);
  plan.outcore_resident_bytes =
      plan.rdm_pair_bytes + total_src_bytes +
      std::max(restore_tile_bytes, plan.irreducible_eigh_bytes);

  std::size_t budget = kMaxAllocation;
  if (context && context->MemoryLimit() > 0) {
    budget = std::min(budget, context->MemoryLimit());
  }
  if (options.memory_budget_bytes > 0) {
    budget = std::min(budget, options.memory_budget_bytes);
  }
  plan.effective_budget_bytes = budget;

  // Reserve a modest 15% headroom for Wick workspace / integrals / OS pages.
  const std::size_t usable =
      (budget == kMaxAllocation) ? kMaxAllocation : (budget * 85) / 100;
  plan.fits_in_core =
      std::max(plan.resident_bundle_bytes + plan.irreducible_eigh_bytes,
               plan.response_workspace_floor_bytes) <= usable;
  plan.fits_out_of_core =
      std::max(plan.outcore_resident_bytes,
               plan.response_workspace_floor_bytes) <= usable;

  if (options.storage == NEVPT2Storage::kInCore) {
    plan.selected_storage = NEVPT2Storage::kInCore;
  } else if (options.storage == NEVPT2Storage::kOutOfCore) {
    plan.selected_storage = NEVPT2Storage::kOutOfCore;
    plan.spill_threshold_bytes = 0UZ;
  } else {
    plan.selected_storage =
        plan.fits_in_core ? NEVPT2Storage::kInCore : NEVPT2Storage::kOutOfCore;
    plan.spill_threshold_bytes = 64UZ * 1024 * 1024;
  }
  return plan;
}

template <LapackScalar T>
struct NEVPT2Result {
  NEVPT2Result() = default;
  NEVPT2Result(const NEVPT2Result&) = delete;
  NEVPT2Result& operator=(const NEVPT2Result&) = delete;
  NEVPT2Result(NEVPT2Result&&) = default;
  NEVPT2Result& operator=(NEVPT2Result&&) = delete;
  ~NEVPT2Result() = default;

  // Molecular entry points retain the allocator until all buffers are freed.
  std::shared_ptr<const MoleOwner> resource_owner;
  NEVPT2Variant variant = NEVPT2Variant::kFIC;
  NEVPT2Method method = NEVPT2Method::kSS;
  NEVPT2Contraction contraction = NEVPT2Contraction::kFIC;
  MSContraction ms_contraction = MSContraction::kMSMR;
  QDType qd_type = QDType::kVanVleck;
  SCContractionBasis sc_basis = SCContractionBasis::kNative;
  std::size_t n_states = 0;
  std::size_t ensemble_size = 0;
  Buffer<std::size_t> model_root_ids;
  Buffer<double> ref_energies;
  Buffer<double> unmixed_corr_energies;  // Re(H_eff[I,I] - H_ref[I,I])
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
  std::array<Buffer<T>, kICExternalSectorCount> sector_heff{};
  NEVPT2MPSResults<T> semi_internal;
  std::size_t native_rank4_requests = 0;
  std::array<NEVPT2ClassReport, kICScalarFamilyCount> class_reports{};
  std::size_t class_report_count = 0;
  double e_ref = 0.0;
  double e_corr = 0.0;
  double e_total = 0.0;
  double wall_seconds = 0.0;
  NEVPT2ProfileReport profile{};
};

template <LapackScalar T>
std::pair<double, double> NEVPT2DiagonalizeActiveReference(
    std::span<const T> active_h_ref, std::span<T> rotation,
    std::span<double> eigenvalues, bool center, Allocator allocator);

template <LapackScalar T>
void NEVPT2RequireMPS(const ICReference<T>& ref, const NEVPT2Options& options,
                      ExecutionContext* context) {
  if (options.ClassSelection() != ICClassSelection::kAll) {
    ArrayRequire(NEVPT2HasMPSBackend(options.semi_internal_solver) && context &&
                     ref.source && ref.source->NativeMPS() &&
                     &ref.source->Context() == context,
                 ArrayErrorCode::kBackend);
    ref.source->Check();
  }
}

template <LapackScalar T>
std::size_t NEVPT2NativeWorkspace(std::size_t limit,
                                  const ICPreparedBundle<T>& bundle) {
  auto used = 0UZ;
  const auto add = [&](const auto& buffer) {
    used = ArraySizeAdd(used, buffer.Span().size_bytes());
  };
  add(bundle.model_root_ids);
  add(bundle.state_irreps);
  add(bundle.active_h_ref);
  add(bundle.h_ref);
  for (const auto& c : bundle.classes) {
    add(c.metric);
    add(c.dyall_diag);
    add(c.dyall_active);
    add(c.active_fock);
    add(c.source);
  }
  ArrayRequire(used < limit, ArrayErrorCode::kWorkspace);
  return limit - used;
}

template <LapackScalar T>
auto NEVPT2ReferenceSubset(const ICMOIntegrals<T>& ints,
                           const ICReference<T>& ref,
                           const NEVPT2Options& options, bool single_state,
                           Allocator allocator, ExecutionContext* context) {
  std::optional<ICReference<T>> out;
  if (single_state) {
    const std::array sel{options.state_index};
    out.emplace(ref.Subset(sel, ints, allocator, context));
  } else if (options.ClassSelection() != ICClassSelection::kAll &&
             ref.rdm_rank_limit > 3) {
    auto all = AllocateSolverBuffer<std::size_t>(allocator, ref.n_states);
    for (auto j = 0UZ; j < ref.n_states; ++j) {
      all.Data()[j] = j;
    }
    out.emplace(ref.Subset(all.Span(), ints, allocator, context));
  }
  if (out && options.ClassSelection() != ICClassSelection::kAll) {
    out->rdm_rank_limit = std::min(out->rdm_rank_limit, 3UZ);
  }
  return out;
}

template <LapackScalar T, std::size_t classes = kNEVPT2MPSClasses.size()>
std::array<NEVPT2MPSClassResult<T>, classes> NEVPT2SolveNativeClasses(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, ExecutionContext* context,
    Allocator allocator, std::size_t workspace_limit,
    std::optional<std::size_t> qd_row = {},
    double reference_absolute_tolerance = 1e-10,
    double reference_relative_tolerance = 1e-9) {
  static_assert(classes == kNEVPT2MPSClasses.size() ||
                classes == kICExternalSectors.size());
  constexpr bool kUncontracted = classes == kICExternalSectors.size();
  std::array<NEVPT2MPSClassResult<T>, classes> out{};
  if constexpr (kUncontracted) {
    ArrayRequire(context && ref.source && ref.rdm_rank_limit <= 2 &&
                     &ref.source->Context() == context,
                 ArrayErrorCode::kBackend);
    ref.source->Check();
    ref.Validate(ints, qd_row.has_value());
  } else {
    if (options.ClassSelection() == ICClassSelection::kAll) {
      return out;
    }
    NEVPT2RequireMPS(ref, options, context);
  }
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  ArrayRequire(ref.source->NativeMPS() != nullptr, ArrayErrorCode::kBackend);
  const auto initial_rdm = [&] {
    if constexpr (kUncontracted) {
      return ref.source->Profile();
    } else {
      return ICNativeRDMProfile{};
    }
  }();
  const auto n = ref.n_states;
  const auto nr = ref.CoordinateCount();
  const auto method = options.Resolve().method;
  ArrayRequire(n > 0 && ref.rdm_rank_limit <= 3 &&
                   (qd_row.has_value() == (method == NEVPT2Method::kQD)) &&
                   (!qd_row || *qd_row < n),
               ArrayErrorCode::kLayout);
  BudgetAllocator budget(allocator, workspace_limit);
  const auto work = budget.GetAllocator();
  PmrResource pmr(work);
  const auto frozen = [&] {
    if constexpr (kUncontracted) {
      return ICMPSUnfoldInactive(ints, work);
    } else {
      return ICMPSFrozenCore<T>{};
    }
  }();
  std::pmr::map<std::uint8_t, std::pmr::vector<std::size_t>> groups(&pmr);
  const std::uint8_t no_irrep = std::numeric_limits<std::uint8_t>::max();
  auto labels = AllocateSolverBuffer<std::uint8_t>(work, n);
  for (auto i = 0UZ; i < n; ++i) {
    auto label = no_irrep;
    const auto coefficients = ref.Coordinates(i);
    if (ref.native_irreps.Size() == nr) {
      for (auto k = 0UZ; k < nr; ++k) {
        if (coefficients[k] != T{}) {
          const auto native = ref.native_irreps.Data()[k];
          ArrayRequire(label == no_irrep || label == native,
                       ArrayErrorCode::kLayout);
          label = native;
        }
      }
    } else if (ref.has_state_symmetry) {
      label = ref.state_irreps.Data()[i];
    }
    labels.Data()[i] = label;
    groups.try_emplace(label).first->second.push_back(i);
  }
  const auto href = NDArray<const T, 2>(ref.h_ref.Span(), {n, n});
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < i; ++j) {
      if (labels.Data()[i] != labels.Data()[j]) {
        ArrayRequire(CINativeWithinRoundoff(href.At({i, j}), T{}),
                     ArrayErrorCode::kLayout);
      }
    }
  }
  const auto size = ArrayMultiply(n, n);
  const auto bytes = ArraySizeAdd(
      ArrayMultiply(size, 3 * sizeof(T)),
      ArrayMultiply(n, sizeof(NEVPT2MPSColumnReport) + sizeof(double)));
  auto matrices = budget.ReserveBytes(ArrayMultiply(out.size(), bytes));
  context->Require(bool(matrices), ArrayErrorCode::kWorkspace);
  for (auto& c : out) {
    c.coupling = AllocateSolverBuffer<T>(allocator, size);
    c.overlap = AllocateSolverBuffer<T>(allocator, size);
    c.functional_defect = AllocateSolverBuffer<T>(allocator, size);
    c.columns = AllocateSolverBuffer<NEVPT2MPSColumnReport>(allocator, n);
    c.column_active_energies = AllocateSolverBuffer<double>(allocator, n);
  }
  for (const auto& [label, indices] : groups) {
    if (qd_row && label != labels.Data()[*qd_row]) {
      continue;
    }
    const auto d = indices.size();
    const auto square = ArrayMultiply(d, d);
    auto hs = AllocateSolverBuffer<T>(work, square);
    auto bs = AllocateSolverBuffer<T>(work, ArrayMultiply(d, nr));
    auto eigenvalues = AllocateSolverBuffer<double>(work, d);
    auto columns = AllocateSolverBuffer<std::size_t>(work, qd_row ? 1UZ : d);
    for (auto i = 0UZ; i < d; ++i) {
      std::ranges::copy(ref.Coordinates(indices[i]), bs.Data() + i * nr);
      for (auto j = 0UZ; j < d; ++j) {
        hs.Data()[i * d + j] = href.At({indices[i], indices[j]});
        if constexpr (!kUncontracted) {
          if (i == j) {
            hs.Data()[i * d + j] -= ints.e_closed;
          }
        }
      }
      if (qd_row) {
        eigenvalues.Data()[i] = std::real(hs.Data()[i * d + i]);
        if (indices[i] == *qd_row) {
          columns.Data()[0] = i;
        }
      } else {
        columns.Data()[i] = i;
      }
    }
    Buffer<T> rb, rotated;
    NDArray<const T, 2> coords(bs.Span(), {d, nr});
    NDArray<const T, 2> rotation;
    if (!qd_row && d > 1) {
      rb = AllocateSolverBuffer<T>(work, square);
      rotated = AllocateSolverBuffer<T>(work, ArrayMultiply(d, nr));
      // Diagonalize the entire projected active Hamiltonian in this block.
      // Broadcasting also fixes the common eigenvector gauge on all ranks.
      context->Validate([&] {
        if (context->Rank() == 0) {
          (void)NEVPT2DiagonalizeActiveReference<T>(
              hs.Span(), rb.Span(), eigenvalues.Span(), false, work);
          rotation = NDArray<const T, 2>(rb.Span(), {d, d});
          MatmulInto(rotation.TransposeView({1, 0}), coords,
                     NDArray<T, 2>(rotated.Span(), {d, nr}));
        }
      });
      context->Broadcast(rb.Span(), 0);
      context->Broadcast(rotated.Span(), 0);
      context->Broadcast(eigenvalues.Span(), 0);
      rotation = NDArray<const T, 2>(rb.Span(), {d, d});
      coords = NDArray<const T, 2>(rotated.Span(), {d, nr});
    } else if (!qd_row) {
      eigenvalues.Data()[0] = std::real(hs.Data()[0]);
    }
    for (auto c = 0UZ; c < out.size(); ++c) {
      auto response = [&] {
        const auto solve = [&](const auto& problem) {
          return NEVPT2NativeMPSClass<T>(
              problem, *ref.source->NativeMPS(), coords, eigenvalues.Span(),
              columns.Span(), options.shift, options.mps_response, *context,
              work, budget.AvailableBytes(), options.semi_internal_solver);
        };
        if constexpr (kUncontracted) {
          return solve(NEVPT2UncontractedProblem<T>{
              ints, frozen, kICExternalSectors[c], eps_i, eps_e,
              reference_absolute_tolerance, reference_relative_tolerance});
        } else {
          return solve(NEVPT2SemiInternalProblem<T>{ints, kNEVPT2MPSClasses[c],
                                                    c == 0 ? eps_e : eps_i});
        }
      }();
      if (qd_row) {
        const auto i = columns.Data()[0];
        out[c].columns.Data()[*qd_row] = response.columns.Data()[i];
        out[c].column_active_energies.Data()[*qd_row] =
            eigenvalues.Data()[i] - (kUncontracted ? ints.e_closed : 0.);
        for (auto j = 0UZ; j < d; ++j) {
          out[c].coupling.Data()[*qd_row * n + indices[j]] =
              ArrayConjugate(response.coupling.Data()[j * d + i]);
        }
        out[c].overlap.Data()[*qd_row * (n + 1)] =
            response.overlap.Data()[i * (d + 1)];
        out[c].functional_defect.Data()[*qd_row * (n + 1)] =
            response.functional_defect.Data()[i * (d + 1)];
        continue;
      }
      auto distribute = [&](Buffer<T>& local, Buffer<T>& full) {
        if (d > 1) {
          const NDArray<T, 2> tmp(hs.Span(), {d, d}), m(local.Span(), {d, d});
          MatmulInto(rotation, m.AsConst(), tmp);
          MatmulInto(tmp.AsConst(), rotation.Adjoint(), m);
        }
        for (auto i = 0UZ; i < d; ++i) {
          for (auto j = 0UZ; j < d; ++j) {
            full.Data()[indices[i] * n + indices[j]] = local.Data()[i * d + j];
          }
        }
      };
      distribute(response.coupling, out[c].coupling);
      distribute(response.overlap, out[c].overlap);
      distribute(response.functional_defect, out[c].functional_defect);
      for (auto j = 0UZ; j < d; ++j) {
        out[c].columns.Data()[indices[j]] = response.columns.Data()[j];
        out[c].column_active_energies.Data()[indices[j]] =
            eigenvalues.Data()[j] - (kUncontracted ? ints.e_closed : 0.);
      }
    }
  }
  if constexpr (kUncontracted) {
    const auto final_rdm = ref.source->Profile();
    context->Require(
        final_rdm.sweeps == initial_rdm.sweeps &&
            final_rdm.cache_hits == initial_rdm.cache_hits &&
            final_rdm.native_rank_requests == initial_rdm.native_rank_requests,
        ArrayErrorCode::kBackend);
  }
#else
  (void)ints;
  (void)eps_i;
  (void)eps_e;
  (void)allocator;
  (void)workspace_limit;
  (void)qd_row;
  (void)reference_absolute_tolerance;
  (void)reference_relative_tolerance;
  throw ArrayError(ArrayErrorCode::kBackend);
#endif
  return out;
}

template <LapackScalar T>
NEVPT2MPSResults<T> NEVPT2SolveSemiInternal(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, ExecutionContext* context,
    Allocator allocator, std::size_t workspace_limit,
    std::optional<std::size_t> qd_row = {}) {
  return NEVPT2SolveNativeClasses(ints, ref, eps_i, eps_e, options, context,
                                  allocator, workspace_limit, qd_row);
}

template <LapackScalar T>
void NEVPT2AccumulateSemiInternal(NEVPT2Result<T>& result,
                                  NEVPT2MPSResults<T> contribution,
                                  const NEVPT2Options& options,
                                  std::span<T> coupling, std::span<T> overlap) {
  const auto n = result.n_states;
  for (auto c = 0UZ; c < contribution.size(); ++c) {
    if (!contribution[c].coupling.Size()) {
      continue;
    }
    const auto sector = kNEVPT2MPSClasses[c];
    const auto sec = as<std::size_t>(sector);
    auto& report = result.class_reports[result.class_report_count++];
    report.sector = sector;
    report.name = ICSectorName(sector);
    report.solver = options.semi_internal_solver;
    const auto w = contribution[c].coupling.Span();
    const auto norms = contribution[c].overlap.Span();
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        const auto ij = i * n + j;
        const auto correction =
            T{0.5} * (w[ij] + ArrayConjugate(w[j * n + i])) -
            options.shift * norms[ij];
        result.sector_heff[sec].Data()[ij] = correction;
        coupling[ij] += w[ij];
        overlap[ij] += norms[ij];
        if (i == j) {
          report.energy += std::real(correction) / as<double>(n);
        }
      }
    }
    result.sector_energies[sec] = report.energy;
    result.semi_internal[c] = std::move(contribution[c]);
  }
}

// Helper: build quadratic form v^H * M * v for a square [d, d] matrix M.
template <LapackScalar T>
T NEVPT2QuadForm(std::span<const T> v, std::span<const T> m, std::size_t d) {
  T total{};
  for (std::size_t a = 0; a < d; ++a) {
    const T va = ArrayConjugate(v[a]);
    if (va == T{}) {
      continue;
    }
    T row{};
    const auto* mp = m.data() + a * d;
    for (std::size_t b = 0; b < d; ++b) {
      row += mp[b] * v[b];
    }
    total += va * row;
  }
  return total;
}

// Batched BLAS quadratic forms: out[b] = H[:, b]^H * M * H[:, b] for B column
// vectors stored in [d, B] row-major H. Uses MKL/OpenBLAS GEMM when d >= 16.
template <LapackScalar T>
void NEVPT2BatchQuadFormsInto(std::span<const T> h_mat, std::span<const T> m,
                              std::size_t d, std::size_t batch,
                              std::span<T> out, std::span<T> mh_scratch) {
  std::ranges::fill(out.first(batch), T{});
  if (d == 0 || batch == 0) {
    return;
  }
  if (d == 1) {
    const T m0 = m[0];
    for (std::size_t b = 0; b < batch; ++b) {
      out[b] = ArrayConjugate(h_mat[b]) * m0 * h_mat[b];
    }
    return;
  }
  if (d < 16) {
    for (std::size_t a = 0; a < d; ++a) {
      const auto* mp = m.data() + a * d;
      const auto* ha = h_mat.data() + a * batch;
      for (std::size_t c = 0; c < d; ++c) {
        const T mac = mp[c];
        if (mac == T{}) {
          continue;
        }
        const auto* hc = h_mat.data() + c * batch;
        for (std::size_t b = 0; b < batch; ++b) {
          out[b] += ArrayConjugate(ha[b]) * mac * hc[b];
        }
      }
    }
    return;
  }
  MatmulInto(NDArray<const T, 2>(m.first(d * d), {d, d}),
             NDArray<const T, 2>(h_mat.first(d * batch), {d, batch}),
             NDArray<T, 2>(mh_scratch.first(d * batch), {d, batch}));
  for (std::size_t a = 0; a < d; ++a) {
    const auto* ha = h_mat.data() + a * batch;
    const auto* ma = mh_scratch.data() + a * batch;
    for (std::size_t b = 0; b < batch; ++b) {
      out[b] += ArrayConjugate(ha[b]) * ma[b];
    }
  }
}

#if defined(AUTOQC_USE_HDF5)
inline std::array<char, 32> NEVPT2BlockDatasetName(std::string_view prefix,
                                                   std::size_t cls);

template <LapackScalar T, ICClassSelection selection>
void NEVPT2StreamActiveBlocks(
    ScratchFile& file, IOPlan<T, 2>& io, Allocator allocator,
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
    const std::array<std::pmr::vector<ICExternalTuple>, ICClassCount<T>()>&
        all_tuples,
    std::span<const std::size_t> d_act, std::span<const bool> spilled,
    std::span<Buffer<T>> res_metric, std::span<Buffer<T>> res_dyall,
    std::span<Buffer<T>> res_source, NEVPT2ProfileReport& profile,
    ExecutionContext* native_context, bool diagonal_only = false);

// Local class matrices for SC/QD. The streamed Dyall data are diagonal
// commutators; the row solve uses them directly with its own orbital gaps.
template <LapackScalar T>
class NEVPT2SCSpill {
 public:
  NEVPT2SCSpill(ExecutionContext& context, Allocator allocator,
                std::string_view directory)
      : scratch_(&context, allocator, directory),
        io_(allocator, 64UZ << 10),
        file_(
            scratch_.Session().Open(scratch_.Session().Register("class_blocks"),
                                    HdfFileMode::kCreateExclusive, 1,
                                    {.chunk_bytes = 4096,
                                     .metadata_bytes = 64UZ << 10,
                                     .sieve_bytes = 4096})) {}

  void Prepare(const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
               const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
               ExecutionContext& context, Allocator allocator) {
    constexpr auto kTotal = ICClassCount<T>();
    constexpr auto kSelected = ICClassSelection::kWithoutSemiInternal;
    constexpr auto kClasses = ICClassCount<T>(kSelected);
    std::array<std::size_t, kTotal> dims{};
    std::array<bool, kTotal> spilled{};
    std::array<Buffer<T>, kTotal> metric, dyall, source;
    PmrResource pmr(allocator);
    const auto no_tuples = [&]<std::size_t... i>(std::index_sequence<i...>) {
      return std::array{((void)i, std::pmr::vector<ICExternalTuple>(&pmr))...};
    }(std::make_index_sequence<kTotal>{});
    CollectivePhase(context, [&] {
      for (auto c = 0UZ; c < kClasses; ++c) {
        const auto d = ICClassActiveDim<T>(c, ref.n_active);
        dims[c] = d;
        if (d == 0) {
          continue;
        }
        spilled[c] = true;
        const auto md = ArrayMultiply(ref.n_states, d);
        for (const bool op : {false, true}) {
          const auto name = NEVPT2BlockDatasetName(op ? "dyall" : "metric", c);
          const HdfDatasetSpec<2> spec{.shape = {md, op ? d : md},
                                       .layout = HdfLayout::kContiguous};
          (void)file_.Create<T, 2>(name.data(), spec);
        }
      }
    });
    NEVPT2StreamActiveBlocks<T, kSelected>(
        file_, io_, allocator, ints, ref, options, plan, no_tuples, dims,
        spilled, metric, dyall, source, profile_, &context, true);
  }

  void Read(bool dyall, std::size_t c, std::size_t d, std::size_t b,
            std::size_t k, std::span<T> out) {
    const auto name = NEVPT2BlockDatasetName(dyall ? "dyall" : "metric", c);
    auto dataset = file_.Open<T, 2>(name.data());
    dataset.ReadBlockInto({b * d, dyall ? 0UZ : k * d},
                          NDArray<T, 2>(out, {d, d}), io_);
  }

  NEVPT2ProfileReport Finish() {
    const auto stats = io_.Stats();
    profile_.spill_bytes_read = as<std::size_t>(stats.read_bytes);
    profile_.spill_bytes_written = as<std::size_t>(stats.written_bytes);
    profile_.io_seconds = stats.io_seconds;
    profile_.storage_used = NEVPT2Storage::kOutOfCore;
    file_.Close();
    scratch_.Session().Finish(true);
    return profile_;
  }

 private:
  ICIterationScratch scratch_;
  IOPlan<T, 2> io_;
  ScratchFile file_;
  NEVPT2ProfileReport profile_{};
};
#endif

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
  const auto resolved = options.Resolve();
  const bool is_ss = (resolved.variant == NEVPT2Variant::kSC);
  NEVPT2RequireMPS(ref_in, options, context);
  const bool spatial_grouped =
      (options.sc_basis == SCContractionBasis::kSpatialGrouped);
  if constexpr (!kSpinor) {
    ArrayRequire(!spatial_grouped, ArrayErrorCode::kLayout);
  } else if (spatial_grouped) {
    ArrayRequire(options.sc_spatial_groups.size() == ints_in.dims.Total(),
                 ArrayErrorCode::kShape);
  }

  // Select single state for kSC or all states in ref_in for QD-SC.
  const auto subset = NEVPT2ReferenceSubset(ints_in, ref_in, options, is_ss,
                                            allocator, context);
  const auto& ref = subset ? *subset : ref_in;
  ref.Validate(ints_in, /*require_eigenstates=*/true);
  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  // Active S^{IJ} and K^{II} depend ONLY on active integrals (f_core_AA,
  // ERI_AAAA) and active CI states -> strictly invariant under I/E
  // semicanonicalization! Compute ONCE for all states!
  const std::array<double, 0> no_eps{};
  const auto rdm_layout = NEVPT2ResolveRDMLayout<T>(options.rdm_layout, na);
  const auto prepare = [&]<ICClassSelection selection> {
    ICPrepareFlags<selection> prep_flags;
    prep_flags.need_dyall = true;
    prep_flags.dyall_diagonal_only = true;
    prep_flags.need_rhs = false;
    prep_flags.rdm_layout = rdm_layout;
    prep_flags.use_symmetry_blocking = options.use_symmetry;
    prep_flags.time_reversal = options.time_reversal;
    return ICPrepareBundle<T>(ints_in, ref, prep_flags, no_eps, no_eps,
                              allocator, context, options.workspace_limit);
  };
  std::optional<ICPreparedBundle<T>> bundle;
  auto response_workspace = options.workspace_limit;
#if defined(AUTOQC_USE_HDF5)
  std::optional<NEVPT2SCSpill<T>> disk;
#endif
  if (options.ClassSelection() == ICClassSelection::kAll) {
    bundle.emplace(prepare.template operator()<ICClassSelection::kAll>());
  } else {
    constexpr auto selection = ICClassSelection::kWithoutSemiInternal;
    response_workspace = std::min(response_workspace, context->MemoryLimit());
    if (options.memory_budget_bytes) {
      response_workspace =
          std::min(response_workspace, options.memory_budget_bytes);
    }
    auto effective = options;
    effective.memory_budget_bytes = response_workspace;
    const auto plan = NEVPT2EstimatePlan<T>(ints_in.dims, n_m, 1, effective,
                                            context, selection);
    if (plan.selected_storage == NEVPT2Storage::kOutOfCore) {
#if defined(AUTOQC_USE_HDF5)
      context->Require(plan.fits_out_of_core && ScratchFilesystemAvailable(),
                       ArrayErrorCode::kWorkspace);
      CollectivePhase(context, [&] {
        disk.emplace(*context, allocator, options.scratch_dir);
      });
      disk->Prepare(ints_in, ref, options, plan, *context, allocator);
#else
      throw ArrayError(ArrayErrorCode::kWorkspace);
#endif
    } else {
      context->Require(plan.fits_in_core, ArrayErrorCode::kWorkspace);
      bundle.emplace(prepare.template operator()<selection>());
      response_workspace = NEVPT2NativeWorkspace(response_workspace, *bundle);
    }
  }
  double sc_semi_sec = 0.0;
  double sc_solve_sec = 0.0;

  // Extract diagonal-block S^{IJ} [d, d] and K^{II} [d, d] slices cleanly.
  const auto dimension = [&](std::size_t c) {
    return c < ICClassCount<T>(options.ClassSelection())
               ? ICClassActiveDim<T>(c, na)
               : 0UZ;
  };
  auto get_tile = [&](std::size_t c, bool dyall, std::size_t d, std::size_t b,
                      std::size_t k, std::span<T> dst) {
#if defined(AUTOQC_USE_HDF5)
    if (disk) {
      CollectivePhase(context, [&] { disk->Read(dyall, c, d, b, k, dst); });
      return;
    }
#endif
    const auto& block = bundle->classes[c];
    if (dyall) {
      std::ranges::copy(block.dyall_diag.Span().subspan(b * d * d, d * d),
                        dst.begin());
      return;
    }
    const auto& big = block.metric;
    const auto md = n_m * d;
    for (std::size_t mu = 0; mu < d; ++mu) {
      const auto* src = big.Span().data() + (b * d + mu) * md + k * d;
      std::copy_n(src, d, dst.data() + mu * d);
    }
  };

  auto heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), heff.Span().begin());
  std::array<double, kICExternalSectorCount> sector_e{};
  std::array<Buffer<T>, kICExternalSectorCount> sector_delta_heff{};
  for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
    sector_delta_heff[s] = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(sector_delta_heff[s].Span(), T{});
  }
  std::array<double, kICExternalSectorCount> sector_min_den{};
  std::array<double, kICExternalSectorCount> sector_min_abs_den{};
  std::array<bool, kICExternalSectorCount> sector_has_den{};
  std::array<double, kICExternalSectorCount> sector_discarded_norm{};
  std::array<double, kICExternalSectorCount> sector_cauchy_excess{};
  std::array<std::size_t, kICExternalSectorCount> sector_tuples{};
  sector_min_den.fill(std::numeric_limits<double>::infinity());
  sector_min_abs_den.fill(std::numeric_limits<double>::infinity());

  const std::size_t n_ranks =
      (context && context->Size() > 1) ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      (context && context->Size() > 1) ? as<std::size_t>(context->Rank()) : 0UZ;

  auto delta_heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::fill(delta_heff.Span(), T{});

  PmrResource pmr(allocator);
  NEVPT2MPSResults<T> semi_internal{};
  // Row-response / row-denominator convention (ORCA & socutils):
  //   W_{IJ} = <Psi_I^(1) | H | Psi_J> = -sum_eta C_eta^{IJ} / Delta_eta^I
  // where row I uses its own state-specific semicanonical I/E frame.
  for (std::size_t row = 0; row < n_m; ++row) {
    const Timer<> t_row_semi;
    auto rdm1_row = ref.ComputeRDM(row, row, 1, allocator, context);
    auto ints_row = ints_in.Clone(allocator);
    Buffer<double> eps_i, eps_e;
    ICPrepareFockAndOrbitals(
        ints_row, NDArray<const T, 2>(rdm1_row.rdm1.Span(), {na, na}),
        options.semicanonicalize, allocator, eps_i, eps_e, context);
    if (options.ClassSelection() != ICClassSelection::kAll) {
      auto response = NEVPT2SolveSemiInternal(
          ints_row, ref, eps_i.Span(), eps_e.Span(), options, context,
          allocator, response_workspace,
          is_ss ? std::nullopt : std::optional(row));
      if (row == 0) {
        semi_internal = std::move(response);
      } else {
        for (auto c = 0UZ; c < response.size(); ++c) {
          const auto copy_row = [&](auto& target, const auto& values) {
            std::copy_n(values.Data() + row * n_m, n_m,
                        target.Data() + row * n_m);
          };
          copy_row(semi_internal[c].coupling, response[c].coupling);
          copy_row(semi_internal[c].overlap, response[c].overlap);
          copy_row(semi_internal[c].functional_defect,
                   response[c].functional_defect);
          semi_internal[c].columns.Data()[row] =
              response[c].columns.Data()[row];
          semi_internal[c].column_active_energies.Data()[row] =
              response[c].column_active_energies.Data()[row];
        }
      }
    }
    sc_semi_sec += t_row_semi.Elapsed().wall;
    const Timer<> t_row_solve;

    if constexpr (kSpinor) {
      // Validate spatial-partner group degeneracy if kSpatialGrouped is active.
      if (spatial_grouped) {
        const auto ni = ints_row.dims.n_inactive;
        const auto ne = ints_row.dims.n_external;
        const auto g_i = options.sc_spatial_groups.subspan(0, ni);
        const auto g_e = options.sc_spatial_groups.subspan(ni + na, ne);
        auto check_degen = [](std::span<const std::size_t> g,
                              std::span<const double> eps) {
          for (std::size_t p = 0; p < g.size(); ++p) {
            for (std::size_t q = p + 1; q < g.size(); ++q) {
              if (g[p] == g[q]) {
                const double scale =
                    std::max({1.0, std::abs(eps[p]), std::abs(eps[q])});
                ArrayRequire(std::abs(eps[p] - eps[q]) <= 1e-9 * scale,
                             ArrayErrorCode::kNumeric);
              }
            }
          }
        };
        check_degen(g_i, eps_i.Span());
        check_degen(g_e, eps_e.Span());
      }

      for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
        const auto d = dimension(sec);
        if (d == 0) {
          continue;
        }
        const auto tuples = ICEnumerateExternalTuples<T>(
            sec, ints_row.dims, eps_i.Span(), eps_e.Span(), &pmr);
        if (tuples.empty()) {
          continue;
        }
        if (row == 0) {
          sector_tuples[sec] = tuples.size();
        }

        auto k_ii = AllocateSolverBuffer<T>(allocator, d * d);
        get_tile(sec, true, d, row, row, k_ii.Span());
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
          get_tile(sec, false, d, row, col,
                   s_tiles.Span().subspan(col * d * d, d * d));
        }
        auto s_diag_tiles = AllocateSolverBuffer<T>(allocator, n_m * d * d);
        for (std::size_t col = 0; col < n_m; ++col) {
          get_tile(sec, false, d, col, col,
                   s_diag_tiles.Span().subspan(col * d * d, d * d));
        }

        auto h_vec = AllocateSolverBuffer<T>(allocator, d);

        auto commit_channel = [&](double norm_sq, double k_val,
                                  double delta_orb, std::span<const T> c_row,
                                  std::span<const double> partner_norms) {
          ArrayRequire(std::isfinite(norm_sq) && std::isfinite(k_val),
                       ArrayErrorCode::kNumeric);
          ArrayRequire(norm_sq >= -options.sc_negative_norm_tolerance,
                       ArrayErrorCode::kNumeric);
          if (norm_sq <= options.sc_norm_tolerance) {
            sector_discarded_norm[sec] += std::max(0.0, norm_sq);
            if (n_m > 1) {
              for (std::size_t col = 0; col < n_m; ++col) {
                if (col == row) {
                  continue;
                }
                const double bound = std::sqrt(
                    std::max(0.0, norm_sq) * std::max(0.0, partner_norms[col]));
                const double mag = std::abs(c_row[col]);
                const double limit =
                    bound + 1e-10 + 1e-9 * std::max({1.0, mag, bound});
                sector_cauchy_excess[sec] =
                    std::max(sector_cauchy_excess[sec], mag - limit);
              }
            }
            return;
          }
          const double denom = k_val / norm_sq + delta_orb;
          ArrayRequire(
              std::isfinite(denom) &&
                  std::abs(denom) > options.singular_denominator_tolerance,
              ArrayErrorCode::kNumeric);
          sector_has_den[sec] = true;
          sector_min_den[sec] = std::min(sector_min_den[sec], denom);
          sector_min_abs_den[sec] =
              std::min(sector_min_abs_den[sec], std::abs(denom));
          for (std::size_t col = 0; col < n_m; ++col) {
            const T contrib = -c_row[col] / T(denom);
            delta_heff.Span()[row * n_m + col] += contrib;
            sector_delta_heff[sec].Span()[row * n_m + col] += contrib;
            if (col == row) {
              sector_e[sec] += std::real(contrib) / as<double>(n_m);
            }
          }
        };

        auto c_row = AllocateSolverBuffer<T>(allocator, n_m);
        auto p_norms = AllocateSolverBuffer<double>(allocator, n_m);

        if (!spatial_grouped) {
          constexpr std::size_t kBatch = 64;
          const std::size_t n_owned =
              (tuples.size() > my_rank)
                  ? ((tuples.size() - 1 - my_rank) / n_ranks + 1)
                  : 0UZ;
          const std::size_t max_b =
              std::min(kBatch, std::max<std::size_t>(1, n_owned));
          auto h_batch = AllocateSolverBuffer<T>(allocator, d * max_b);
          auto mh_scr = AllocateSolverBuffer<T>(allocator, d * max_b);
          auto norm_raw_b = AllocateSolverBuffer<T>(allocator, max_b);
          auto k_raw_b = AllocateSolverBuffer<T>(allocator, max_b);
          auto c_batch = AllocateSolverBuffer<T>(allocator, n_m * max_b);
          auto batch_idx = AllocateSolverBuffer<std::size_t>(allocator, max_b);

          for (std::size_t base = 0; base < n_owned; base += kBatch) {
            const std::size_t nb = std::min(kBatch, n_owned - base);
            for (std::size_t b = 0; b < nb; ++b) {
              const std::size_t t = my_rank + (base + b) * n_ranks;
              batch_idx.Span()[b] = t;
              ICFillSCPerturberCoeffInto<T>(sec, tuples[t], ints_row,
                                            h_vec.Span());
              for (std::size_t a = 0; a < d; ++a) {
                h_batch.Span()[a * nb + b] = h_vec.Span()[a];
              }
            }
            const auto s_ii = s_tiles.Span().subspan(row * d * d, d * d);
            NEVPT2BatchQuadFormsInto<T>(h_batch.Span(), s_ii, d, nb,
                                        norm_raw_b.Span(), mh_scr.Span());
            NEVPT2BatchQuadFormsInto<T>(h_batch.Span(), k_ii.Span(), d, nb,
                                        k_raw_b.Span(), mh_scr.Span());
            for (std::size_t col = 0; col < n_m; ++col) {
              auto dst_c = c_batch.Span().subspan(col * nb, nb);
              if (col == row) {
                for (std::size_t b = 0; b < nb; ++b) {
                  dst_c[b] = T(std::real(norm_raw_b.Span()[b]));
                }
              } else {
                NEVPT2BatchQuadFormsInto<T>(
                    h_batch.Span(), s_tiles.Span().subspan(col * d * d, d * d),
                    d, nb, dst_c, mh_scr.Span());
              }
            }
            for (std::size_t b = 0; b < nb; ++b) {
              const T norm_raw = norm_raw_b.Span()[b];
              ArrayRequire(SolverFinite(norm_raw) &&
                               std::abs(std::imag(norm_raw)) <=
                                   1e-8 * std::max(1.0, std::abs(norm_raw)),
                           ArrayErrorCode::kNumeric);
              const double norm_sq = std::real(norm_raw);
              const T k_raw = k_raw_b.Span()[b];
              ArrayRequire(SolverFinite(k_raw) &&
                               std::abs(std::imag(k_raw)) <=
                                   1e-8 * std::max(1.0, std::abs(k_raw)),
                           ArrayErrorCode::kNumeric);
              const double k_val = std::real(k_raw);
              for (std::size_t col = 0; col < n_m; ++col) {
                c_row.Span()[col] = c_batch.Span()[col * nb + b];
                p_norms.Span()[col] = (col == row) ? norm_sq : 0.0;
              }
              // Lazy partner norms: only needed for Cauchy audit on discarded
              // tiny-norm channels.
              if (norm_sq <= options.sc_norm_tolerance && n_m > 1) {
                for (std::size_t a = 0; a < d; ++a) {
                  h_vec.Span()[a] = h_batch.Span()[a * nb + b];
                }
                for (std::size_t col = 0; col < n_m; ++col) {
                  if (col != row) {
                    p_norms.Span()[col] = std::real(NEVPT2QuadForm<T>(
                        h_vec.Span(),
                        s_diag_tiles.Span().subspan(col * d * d, d * d), d));
                  }
                }
              }
              commit_channel(norm_sq, k_val,
                             tuples[batch_idx.Span()[b]].delta_orb,
                             c_row.Span(), p_norms.Span());
            }
          }
        } else {
          // Spatial-partner grouped spinor SC: sum orthogonal spinor tuples
          // sharing the same canonical spatial parent tuple before forming
          // the SC denominator (recovers spin-free SC in the scalar limit).
          const auto ni = ints_row.dims.n_inactive;
          const auto ne = ints_row.dims.n_external;
          const auto g_i = options.sc_spatial_groups.subspan(0, ni);
          const auto g_e = options.sc_spatial_groups.subspan(ni + na, ne);
          using Key = std::array<std::size_t, 4>;
          std::pmr::vector<std::pair<Key, std::size_t>> keyed(&pmr);
          keyed.reserve(tuples.size());
          for (std::size_t t = 0; t < tuples.size(); ++t) {
            const auto& ix = tuples[t].idx;
            Key key{};
            switch (as<ICSector>(sec)) {
              case ICSector::kCCVV: {
                const auto [ia, ib] = std::minmax(g_i[ix[0]], g_i[ix[1]]);
                const auto [ra, rb] = std::minmax(g_e[ix[2]], g_e[ix[3]]);
                key = {ia, ib, ra, rb};
                break;
              }
              case ICSector::kCAVV: {
                const auto [ra, rb] = std::minmax(g_e[ix[1]], g_e[ix[2]]);
                key = {g_i[ix[0]], ra, rb, 0};
                break;
              }
              case ICSector::kCCAV: {
                const auto [ia, ib] = std::minmax(g_i[ix[0]], g_i[ix[1]]);
                key = {ia, ib, g_e[ix[2]], 0};
                break;
              }
              case ICSector::kAAVV: {
                const auto [ra, rb] = std::minmax(g_e[ix[0]], g_e[ix[1]]);
                key = {ra, rb, 0, 0};
                break;
              }
              case ICSector::kCCAA: {
                const auto [ia, ib] = std::minmax(g_i[ix[0]], g_i[ix[1]]);
                key = {ia, ib, 0, 0};
                break;
              }
              case ICSector::kCAAV:
                key = {g_i[ix[0]], g_e[ix[1]], 0, 0};
                break;
              case ICSector::kAAAV:
                key = {g_e[ix[0]], 0, 0, 0};
                break;
              case ICSector::kCAAA:
                key = {g_i[ix[0]], 0, 0, 0};
                break;
              default:
                break;
            }
            keyed.emplace_back(key, t);
          }
          std::ranges::sort(keyed);
          std::pmr::vector<std::pair<std::size_t, std::size_t>> runs(&pmr);
          for (std::size_t b = 0; b < keyed.size();) {
            std::size_t e = b + 1;
            while (e < keyed.size() && keyed[e].first == keyed[b].first) {
              ++e;
            }
            runs.emplace_back(b, e);
            b = e;
          }
          if (row == 0) {
            sector_tuples[sec] = runs.size();
          }
          for (std::size_t g = my_rank; g < runs.size(); g += n_ranks) {
            const auto [rb, re] = runs[g];
            double norm_sum = 0.0;
            double k_sum = 0.0;
            std::ranges::fill(c_row.Span(), T{});
            std::ranges::fill(p_norms.Span(), 0.0);
            const double gap_ref = tuples[keyed[rb].second].delta_orb;
            for (std::size_t pos = rb; pos < re; ++pos) {
              const auto t = keyed[pos].second;
              const double gap_scale = std::max(
                  {1.0, std::abs(gap_ref), std::abs(tuples[t].delta_orb)});
              ArrayRequire(
                  std::abs(tuples[t].delta_orb - gap_ref) <= 1e-9 * gap_scale,
                  ArrayErrorCode::kNumeric);
              ICFillSCPerturberCoeffInto<T>(sec, tuples[t], ints_row,
                                            h_vec.Span());
              const auto s_ii = s_tiles.Span().subspan(row * d * d, d * d);
              const T n_raw = NEVPT2QuadForm<T>(h_vec.Span(), s_ii, d);
              const T k_raw = NEVPT2QuadForm<T>(h_vec.Span(), k_ii.Span(), d);
              ArrayRequire(SolverFinite(n_raw) && SolverFinite(k_raw),
                           ArrayErrorCode::kNumeric);
              const double n_t = std::real(n_raw);
              norm_sum += n_t;
              k_sum += std::real(k_raw);
              for (std::size_t col = 0; col < n_m; ++col) {
                c_row.Span()[col] +=
                    (col == row)
                        ? T(n_t)
                        : NEVPT2QuadForm<T>(
                              h_vec.Span(),
                              s_tiles.Span().subspan(col * d * d, d * d), d);
                p_norms.Span()[col] +=
                    (col == row)
                        ? n_t
                        : std::real(NEVPT2QuadForm<T>(
                              h_vec.Span(),
                              s_diag_tiles.Span().subspan(col * d * d, d * d),
                              d));
              }
            }
            commit_channel(norm_sum, k_sum, gap_ref, c_row.Span(),
                           p_norms.Span());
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
        const auto cp = as<std::size_t>(f_plus);
        const auto dp = dimension(cp);
        if (dp == 0) {
          return;
        }
        const auto tuples_p = ICEnumerateExternalTuples<double>(
            cp, ints_row.dims, eps_i.Span(), eps_e.Span(), &pmr);
        if (tuples_p.empty()) {
          return;
        }
        const auto sec_id = as<std::size_t>(sec);
        if (row == 0) {
          sector_tuples[sec_id] = tuples_p.size();
        }

        auto kp = AllocateSolverBuffer<double>(allocator, dp * dp);
        get_tile(cp, true, dp, row, row, kp.Span());
        for (std::size_t a = 0; a < dp; ++a) {
          for (std::size_t b = a; b < dp; ++b) {
            const double v =
                0.5 * (kp.Span()[a * dp + b] + kp.Span()[b * dp + a]);
            kp.Span()[a * dp + b] = kp.Span()[b * dp + a] = v;
          }
        }
        auto sp_tiles = AllocateSolverBuffer<double>(allocator, n_m * dp * dp);
        auto sp_diag_tiles =
            AllocateSolverBuffer<double>(allocator, n_m * dp * dp);
        for (std::size_t col = 0; col < n_m; ++col) {
          get_tile(cp, false, dp, row, col,
                   sp_tiles.Span().subspan(col * dp * dp, dp * dp));
          get_tile(cp, false, dp, col, col,
                   sp_diag_tiles.Span().subspan(col * dp * dp, dp * dp));
        }
        auto hp_vec = AllocateSolverBuffer<double>(allocator, dp);

        // Optional (-) partner
        std::size_t dm = 0;
        Buffer<double> km, sm_tiles, sm_diag_tiles, hm_vec;
        if (f_minus.has_value()) {
          const auto cm = as<std::size_t>(*f_minus);
          dm = dimension(cm);
          if (dm > 0) {
            km = AllocateSolverBuffer<double>(allocator, dm * dm);
            get_tile(cm, true, dm, row, row, km.Span());
            for (std::size_t a = 0; a < dm; ++a) {
              for (std::size_t b = a; b < dm; ++b) {
                const double v =
                    0.5 * (km.Span()[a * dm + b] + km.Span()[b * dm + a]);
                km.Span()[a * dm + b] = km.Span()[b * dm + a] = v;
              }
            }
            sm_tiles = AllocateSolverBuffer<double>(allocator, n_m * dm * dm);
            sm_diag_tiles =
                AllocateSolverBuffer<double>(allocator, n_m * dm * dm);
            for (std::size_t col = 0; col < n_m; ++col) {
              get_tile(cm, false, dm, row, col,
                       sm_tiles.Span().subspan(col * dm * dm, dm * dm));
              get_tile(cm, false, dm, col, col,
                       sm_diag_tiles.Span().subspan(col * dm * dm, dm * dm));
            }
            hm_vec = AllocateSolverBuffer<double>(allocator, dm);
          }
        }

        auto has_minus_for = [&](const ICExternalTuple& tup) -> bool {
          if (!f_minus.has_value() || dm == 0) {
            return false;
          }
          switch (*f_minus) {
            case ICScalarFamily::kCCVVMinus:
              return tup.idx[0] < tup.idx[1] && tup.idx[2] < tup.idx[3];
            case ICScalarFamily::kCAVVMinus:
              return tup.idx[1] < tup.idx[2];
            case ICScalarFamily::kCCAVMinus:
            case ICScalarFamily::kAAVVMinus:
            case ICScalarFamily::kCCAAMinus:
              return tup.idx[0] < tup.idx[1];
            default:
              return false;
          }
        };

        constexpr std::size_t kBatch = 64;
        const std::size_t n_owned =
            (tuples_p.size() > my_rank)
                ? ((tuples_p.size() - 1 - my_rank) / n_ranks + 1)
                : 0UZ;
        const std::size_t max_b =
            std::min(kBatch, std::max<std::size_t>(1, n_owned));
        auto hp_batch = AllocateSolverBuffer<double>(allocator, dp * max_b);
        auto mp_scr = AllocateSolverBuffer<double>(allocator, dp * max_b);
        auto np_b = AllocateSolverBuffer<double>(allocator, max_b);
        auto kp_b = AllocateSolverBuffer<double>(allocator, max_b);
        auto cp_b = AllocateSolverBuffer<double>(allocator, n_m * max_b);
        auto batch_t = AllocateSolverBuffer<std::size_t>(allocator, max_b);
        auto m_slot = AllocateSolverBuffer<std::size_t>(allocator, max_b);
        Buffer<double> hm_batch, mm_scr, nm_b, km_b, cm_b;
        if (dm > 0) {
          hm_batch = AllocateSolverBuffer<double>(allocator, dm * max_b);
          mm_scr = AllocateSolverBuffer<double>(allocator, dm * max_b);
          nm_b = AllocateSolverBuffer<double>(allocator, max_b);
          km_b = AllocateSolverBuffer<double>(allocator, max_b);
          cm_b = AllocateSolverBuffer<double>(allocator, n_m * max_b);
        }

        for (std::size_t base = 0; base < n_owned; base += kBatch) {
          const std::size_t nb = std::min(kBatch, n_owned - base);
          std::size_t nbm = 0;
          for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t t = my_rank + (base + b) * n_ranks;
            batch_t.Span()[b] = t;
            const auto& tup = tuples_p[t];
            ICFillSCPerturberCoeffInto<double>(cp, tup, ints_row,
                                               hp_vec.Span());
            for (std::size_t a = 0; a < dp; ++a) {
              hp_batch.Span()[a * nb + b] = hp_vec.Span()[a];
            }
            if (has_minus_for(tup)) {
              m_slot.Span()[b] = nbm++;
            } else {
              m_slot.Span()[b] = kBatch;
            }
          }
          if (nbm > 0) {
            for (std::size_t b = 0; b < nb; ++b) {
              const auto ms = m_slot.Span()[b];
              if (ms >= kBatch) {
                continue;
              }
              ICExternalTuple tup_m = tuples_p[batch_t.Span()[b]];
              tup_m.pair_scale = 0.5;
              ICFillSCPerturberCoeffInto<double>(
                  as<std::size_t>(*f_minus), tup_m, ints_row, hm_vec.Span());
              for (std::size_t a = 0; a < dm; ++a) {
                hm_batch.Span()[a * nbm + ms] = hm_vec.Span()[a];
              }
            }
          }
          const auto sp_ii = sp_tiles.Span().subspan(row * dp * dp, dp * dp);
          NEVPT2BatchQuadFormsInto<double>(hp_batch.Span(), sp_ii, dp, nb,
                                           np_b.Span(), mp_scr.Span());
          NEVPT2BatchQuadFormsInto<double>(hp_batch.Span(), kp.Span(), dp, nb,
                                           kp_b.Span(), mp_scr.Span());
          for (std::size_t col = 0; col < n_m; ++col) {
            if (col != row) {
              NEVPT2BatchQuadFormsInto<double>(
                  hp_batch.Span(),
                  sp_tiles.Span().subspan(col * dp * dp, dp * dp), dp, nb,
                  cp_b.Span().subspan(col * nb, nb), mp_scr.Span());
            }
          }
          if (nbm > 0) {
            const auto sm_ii = sm_tiles.Span().subspan(row * dm * dm, dm * dm);
            NEVPT2BatchQuadFormsInto<double>(hm_batch.Span(), sm_ii, dm, nbm,
                                             nm_b.Span(), mm_scr.Span());
            NEVPT2BatchQuadFormsInto<double>(hm_batch.Span(), km.Span(), dm,
                                             nbm, km_b.Span(), mm_scr.Span());
            for (std::size_t col = 0; col < n_m; ++col) {
              if (col != row) {
                NEVPT2BatchQuadFormsInto<double>(
                    hm_batch.Span(),
                    sm_tiles.Span().subspan(col * dm * dm, dm * dm), dm, nbm,
                    cm_b.Span().subspan(col * nbm, nbm), mm_scr.Span());
              }
            }
          }
          for (std::size_t b = 0; b < nb; ++b) {
            const auto& tup = tuples_p[batch_t.Span()[b]];
            const auto ms = m_slot.Span()[b];
            const bool use_m = ms < kBatch;
            double norm_sq = np_b.Span()[b] + (use_m ? nm_b.Span()[ms] : 0.0);
            double k_val = kp_b.Span()[b] + (use_m ? km_b.Span()[ms] : 0.0);
            ArrayRequire(std::isfinite(norm_sq) && std::isfinite(k_val),
                         ArrayErrorCode::kNumeric);
            ArrayRequire(norm_sq >= -options.sc_negative_norm_tolerance,
                         ArrayErrorCode::kNumeric);
            if (norm_sq <= options.sc_norm_tolerance) {
              sector_discarded_norm[sec_id] += std::max(0.0, norm_sq);
              if (n_m > 1) {
                for (std::size_t a = 0; a < dp; ++a) {
                  hp_vec.Span()[a] = hp_batch.Span()[a * nb + b];
                }
                if (use_m) {
                  for (std::size_t a = 0; a < dm; ++a) {
                    hm_vec.Span()[a] = hm_batch.Span()[a * nbm + ms];
                  }
                }
                for (std::size_t col = 0; col < n_m; ++col) {
                  if (col == row) {
                    continue;
                  }
                  const double c_ij =
                      cp_b.Span()[col * nb + b] +
                      (use_m ? cm_b.Span()[col * nbm + ms] : 0.0);
                  double p_n = NEVPT2QuadForm<double>(
                      hp_vec.Span(),
                      sp_diag_tiles.Span().subspan(col * dp * dp, dp * dp), dp);
                  if (use_m) {
                    p_n += NEVPT2QuadForm<double>(
                        hm_vec.Span(),
                        sm_diag_tiles.Span().subspan(col * dm * dm, dm * dm),
                        dm);
                  }
                  const double bound =
                      std::sqrt(std::max(0.0, norm_sq) * std::max(0.0, p_n));
                  const double mag = std::abs(c_ij);
                  const double limit =
                      bound + 1e-10 + 1e-9 * std::max({1.0, mag, bound});
                  sector_cauchy_excess[sec_id] =
                      std::max(sector_cauchy_excess[sec_id], mag - limit);
                }
              }
              continue;
            }
            const double denom = k_val / norm_sq + tup.delta_orb;
            ArrayRequire(
                std::isfinite(denom) &&
                    std::abs(denom) > options.singular_denominator_tolerance,
                ArrayErrorCode::kNumeric);
            sector_has_den[sec_id] = true;
            sector_min_den[sec_id] = std::min(sector_min_den[sec_id], denom);
            sector_min_abs_den[sec_id] =
                std::min(sector_min_abs_den[sec_id], std::abs(denom));
            for (std::size_t col = 0; col < n_m; ++col) {
              const double c_ij =
                  (col == row) ? norm_sq
                               : (cp_b.Span()[col * nb + b] +
                                  (use_m ? cm_b.Span()[col * nbm + ms] : 0.0));
              const double contrib = -c_ij / denom;
              delta_heff.Span()[row * n_m + col] += contrib;
              sector_delta_heff[sec_id].Span()[row * n_m + col] += contrib;
              if (col == row) {
                sector_e[sec_id] += contrib / as<double>(n_m);
              }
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
    sc_solve_sec += t_row_solve.Elapsed().wall;
  }

  if (n_ranks > 1) {
    context->Sum(delta_heff.Span());
    context->Sum(std::span<double>(sector_e));
    context->Sum(std::span<double>(sector_discarded_norm));
    for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
      context->Sum(sector_delta_heff[s].Span());
      const bool any_den = context->MaxCount(sector_has_den[s] ? 1UZ : 0UZ) > 0;
      const double neg_min = sector_has_den[s] ? -sector_min_den[s] : -1e300;
      const double neg_abs =
          sector_has_den[s] ? -sector_min_abs_den[s] : -1e300;
      const double g_min = -context->Max(neg_min);
      const double g_abs = -context->Max(neg_abs);
      sector_has_den[s] = any_den;
      if (any_den) {
        sector_min_den[s] = g_min;
        sector_min_abs_den[s] = g_abs;
      }
      sector_cauchy_excess[s] = context->Max(sector_cauchy_excess[s]);
    }
  }
  if (options.ClassSelection() != ICClassSelection::kAll) {
    for (auto c = 0UZ; c < semi_internal.size(); ++c) {
      const auto s = as<std::size_t>(kNEVPT2MPSClasses[c]);
      const auto correction = semi_internal[c].coupling.Span();
      for (auto i = 0UZ; i < n_m; ++i) {
        sector_e[s] += std::real(correction[i * (n_m + 1)]) / as<double>(n_m);
      }
      std::ranges::copy(correction, sector_delta_heff[s].Span().begin());
      for (auto k = 0UZ; k < correction.size(); ++k) {
        delta_heff.Data()[k] += correction[k];
      }
    }
  }
  for (std::size_t i = 0; i < n_m * n_m; ++i) {
    heff.Span()[i] += delta_heff.Span()[i];
  }

  // Finalize effective Hamiltonian & solve eigensystem.
  NEVPT2Result<T> res;
  res.variant = resolved.variant;
  res.method = resolved.method;
  res.contraction = resolved.contraction;
  res.ms_contraction = resolved.ms_contraction;
  res.qd_type = resolved.qd_type;
  res.sc_basis = options.sc_basis;
  res.n_states = n_m;
  res.ensemble_size = ref.ensemble_size > 0 ? ref.ensemble_size : n_m;
  res.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    res.model_root_ids.Span()[i] =
        (ref.model_root_ids.Size() == n_m) ? ref.model_root_ids.Span()[i] : i;
  }
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), res.h_ref.Span().begin());
  res.h_eff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  if (resolved.variant == NEVPT2Variant::kQDSCVanVleck) {
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        res.h_eff.Span()[i * n_m + j] =
            T{0.5} * (heff.Span()[i * n_m + j] +
                      ArrayConjugate(heff.Span()[j * n_m + i]));
      }
    }
    for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
      res.sector_heff[s] = AllocateSolverBuffer<T>(allocator, n_m * n_m);
      for (std::size_t i = 0; i < n_m; ++i) {
        for (std::size_t j = 0; j < n_m; ++j) {
          res.sector_heff[s].Span()[i * n_m + j] =
              T{0.5} *
              (sector_delta_heff[s].Span()[i * n_m + j] +
               ArrayConjugate(sector_delta_heff[s].Span()[j * n_m + i]));
        }
      }
    }
  } else {
    std::ranges::copy(heff.Span(), res.h_eff.Span().begin());
    res.sector_heff = std::move(sector_delta_heff);
  }

  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(ref.cas_energies.Span(), res.ref_energies.Span().begin());
  res.unmixed_corr_energies = AllocateSolverBuffer<double>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    res.unmixed_corr_energies.Span()[i] = std::real(
        res.h_eff.Span()[i * n_m + i] - res.h_ref.Span()[i * n_m + i]);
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
  eff_opts.mode = (resolved.variant == NEVPT2Variant::kQDSCBloch)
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
  res.semi_internal = std::move(semi_internal);
  res.class_report_count = kICExternalSectorCount;
  for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
    auto& cr = res.class_reports[s];
    cr.sector = as<ICSector>(s);
    cr.name = ICSectorName(cr.sector);
    if (!ICIncludesSector(options.ClassSelection(), cr.sector)) {
      cr.solver = options.semi_internal_solver;
    }
    cr.energy = sector_e[s];
    cr.n_tuples = sector_tuples[s];
    cr.min_denominator = sector_has_den[s] ? sector_min_den[s] : 0.0;
    cr.min_abs_denominator = sector_has_den[s] ? sector_min_abs_den[s] : 0.0;
    cr.discarded_norm_sum = sector_discarded_norm[s];
    cr.sc_cauchy_max_excess = sector_cauchy_excess[s];
  }
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.wall_seconds = timer.Elapsed().wall;
#if defined(AUTOQC_USE_HDF5)
  if (disk) {
    CollectivePhase(context, [&] { res.profile = disk->Finish(); });
  }
#endif
  if (bundle) {
    res.profile.AccumulatePrepare(bundle->profile);
  }
  res.profile.semicanonical_seconds = sc_semi_sec;
  res.profile.solve_seconds = sc_solve_sec;
  res.profile.rdm_layout_used = rdm_layout;
  res.profile.peak_rss_bytes = NEVPT2PeakRssBytes();
  return res;
}

template <LapackScalar T>
void NEVPT2FinalizeFIC(NEVPT2Result<T>& res, std::span<const T> h_ref,
                       std::span<const T> y_total, std::span<const T> n_total,
                       const NEVPT2Options& options, Allocator allocator) {
  const auto n_m = res.n_states;
  // Assemble H_eff = H_ref + 1/2 (Y + Y^H) - eta * N
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(h_ref, res.h_ref.Span().begin());
  res.h_eff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      res.h_eff.Span()[i * n_m + j] =
          h_ref[i * n_m + j] +
          T{0.5} *
              (y_total[i * n_m + j] + ArrayConjugate(y_total[j * n_m + i])) -
          T(options.shift) * n_total[i * n_m + j];
    }
  }

  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  res.unmixed_corr_energies = AllocateSolverBuffer<double>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    res.ref_energies.Span()[i] = std::real(h_ref[i * n_m + i]);
    res.unmixed_corr_energies.Span()[i] = std::real(
        res.h_eff.Span()[i * n_m + i] - res.h_ref.Span()[i * n_m + i]);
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
  const Timer<> t_heff;
  res.effective_report = SolveEffectiveHamiltonianInto<T>(
      NDArray<const T, 2>(res.h_eff.Span(), {n_m, n_m}),
      NDArray<double, 1>(res.total_energies.Span(), {n_m}),
      NDArray<std::complex<double>, 1>(res.complex_eigenvalues.Span(), {n_m}),
      NDArray<T, 2>(res.mixing_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.left_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.right_vectors.Span(), {n_m, n_m}),
      allocator, eff_opts);
  res.profile.heff_seconds = t_heff.Elapsed().wall;

  for (std::size_t i = 0; i < n_m; ++i) {
    res.corr_energies.Span()[i] =
        res.total_energies.Span()[i] - res.ref_energies.Span()[i];
  }
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
}

// Diagonalize H_act_ref and optionally center the denominator spectrum.
template <LapackScalar T>
std::pair<double, double> NEVPT2DiagonalizeActiveReference(
    std::span<const T> active_h_ref, std::span<T> rotation,
    std::span<double> eigenvalues, bool center, Allocator allocator) {
  const auto n_m = eigenvalues.size();
  double href_scale = 1.0;
  {
    auto h_sym = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        const auto el = active_h_ref[i * n_m + j];
        href_scale = std::max(href_scale, std::abs(el));
        h_sym.Span()[i * n_m + j] =
            T{0.5} * (el + ArrayConjugate(active_h_ref[j * n_m + i]));
      }
    }
    const auto ws = EighWorkspace<T>(n_m);
    auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
    const int info =
        EighInto(NDArray<const T, 2>(h_sym.Span(), {n_m, n_m}),
                 NDArray<double, 1>(eigenvalues, {n_m}),
                 NDArray<T, 2>(rotation, {n_m, n_m}),
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
  }
  double origin = 0.0;
  if (center) {
    for (const auto energy : eigenvalues) {
      origin += energy;
    }
    origin /= as<double>(n_m);
  }
  for (auto& energy : eigenvalues) {
    energy -= origin;
  }
  return {href_scale, origin};
}

// Solve FIC-NEVPT2 or MS-FIC-NEVPT2 (SS-SR or MS-MR) directly from a prepared
// active-space bundle (allowing joint 6-root, true 4+2 grouped models, SS-SR vs
// MS-MR, and eta=0 vs eta=0.2 sweeps to share a single 1..4-RDM preparation!).
template <LapackScalar T>
NEVPT2Result<T> SolveFICOrMSFICFromPrepared(
    const ICMOIntegrals<T>& ints, const ICPreparedBundle<T>& bundle,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context, NEVPT2MPSResults<T> semi_internal = {}) {
  const Timer<> timer;
  options.Validate();
  const auto resolved = options.Resolve();
  ArrayRequire(resolved.contraction == NEVPT2Contraction::kFIC,
               ArrayErrorCode::kLayout);
  const auto n_classes = ICClassCount<T>(bundle.class_selection);
  const bool is_ss = (resolved.variant == NEVPT2Variant::kFIC);
  const bool is_msmr = (resolved.variant == NEVPT2Variant::kMSFICMSMR) || is_ss;
  const auto n_m = bundle.n_model;
  ArrayRequire(n_m > 0, ArrayErrorCode::kShape);

  auto r_rot = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  auto e_shifted = AllocateSolverBuffer<double>(allocator, n_m);
  const auto spectrum = NEVPT2DiagonalizeActiveReference<T>(
      bundle.active_h_ref.Span(), r_rot.Span(), e_shifted.Span(),
      is_msmr && options.metric.refine_gram, allocator);
  const auto href_scale = spectrum.first;
  const auto e_origin = spectrum.second;

  const std::size_t n_ranks =
      (context && context->Size() > 1) ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      (context && context->Size() > 1) ? as<std::size_t>(context->Rank()) : 0UZ;

  auto y_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  auto n_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::fill(y_total.Span(), T{});
  std::ranges::fill(n_total.Span(), T{});

  NEVPT2Result<T> res;
  res.variant = resolved.variant;
  res.method = resolved.method;
  res.contraction = resolved.contraction;
  res.ms_contraction = resolved.ms_contraction;
  res.qd_type = resolved.qd_type;
  res.sc_basis = options.sc_basis;
  res.n_states = n_m;
  res.ensemble_size = bundle.ensemble_size > 0 ? bundle.ensemble_size : n_m;
  res.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    res.model_root_ids.Span()[i] = (bundle.model_root_ids.Size() == n_m)
                                       ? bundle.model_root_ids.Span()[i]
                                       : i;
  }
  for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
    res.sector_heff[s] = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(res.sector_heff[s].Span(), T{});
  }
  res.class_report_count = n_classes;
  PmrResource pmr(allocator);

  const NDArray<const T, 2> r_view(r_rot.Span(), {n_m, n_m});

  for (std::size_t c = 0; c < n_classes; ++c) {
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

    if (md == 0 || blk.n_tuples == 0) {
      continue;
    }

    // Audit Dyall commutator restoration ||(R + S H_ref) - (R† + H_ref S)||:
    ArrayRequire(std::isfinite(blk.dyall_restoration_defect),
                 ArrayErrorCode::kNumeric);
    const double rest_limit = 1e-6 * std::max(1.0, href_scale);
    if (blk.dyall_restoration_defect > 1e-9 * std::max(1.0, href_scale) &&
        blk.dyall_restoration_defect <= rest_limit && my_rank == 0) {
      msg::println<2>(
          stderr,
          "NEVPT2 warning: class {} Dyall restoration defect {:.3e} > 1e-9",
          rep.name, blk.dyall_restoration_defect);
    }
    ArrayRequire(blk.dyall_restoration_defect <= rest_limit,
                 ArrayErrorCode::kNumeric);

    const auto tuples =
        ICEnumerateExternalTuples<T>(c, ints.dims, eps_i, eps_e, &pmr);

    auto y_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    auto n_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(y_cls.Span(), T{});
    std::ranges::fill(n_cls.Span(), T{});

    const NDArray<const T, 2> s_full(blk.metric.Span(), {md, md});
    const NDArray<const T, 2> f_full(blk.dyall_active.Span(), {md, md});

    bool has_den = false;
    double min_den = std::numeric_limits<double>::infinity();
    double min_abs_den = std::numeric_limits<double>::infinity();
    double max_res = 0.0;
    double max_null = 0.0;

    // Partition the active basis [0, md) into exact Abelian symmetry blocks
    // when symmetry metadata is active and verified against S and F_D.
    std::array<std::pmr::vector<std::size_t>, 8> blk_rows{
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr),
        std::pmr::vector<std::size_t>(&pmr)};
    std::array<std::uint8_t, 8> blk_irrep{};
    std::size_t n_blocks = 1;
    bool use_sym_blocks = false;
    std::pmr::vector<std::uint8_t> tuple_ext_ir(&pmr);

    if (options.use_symmetry && bundle.has_state_symmetry &&
        bundle.symmetry.IsNontrivial() &&
        bundle.symmetry.mo_irreps.Size() == ints.dims.Total() && md > 1) {
      const auto& sym = bundle.symmetry;
      auto act_ir = AllocateSolverBuffer<std::uint8_t>(allocator, d);
      ICActiveOperatorIrrepsInto<T>(c, sym.ActiveIrreps(ints.dims), sym,
                                    act_ir.Span());
      auto row_ir = AllocateSolverBuffer<std::uint8_t>(allocator, md);
      for (std::size_t k = 0; k < n_m; ++k) {
        const auto sk = bundle.state_irreps.Span()[k];
        for (std::size_t mu = 0; mu < d; ++mu) {
          row_ir.Span()[k * d + mu] = sym.Multiply(act_ir.Span()[mu], sk);
        }
      }
      // Audit off-block norms of S and F_D before enabling block-diagonal Eigh.
      double s_scale = 0.0, s_off = 0.0, f_scale = 0.0, f_off = 0.0;
      const auto* s_ptr = blk.metric.Span().data();
      const auto* f_ptr = blk.dyall_active.Span().data();
      const auto* r_ptr = row_ir.Span().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    reduction(max : s_scale, s_off, f_scale, f_off) if (md >= 128)
#endif
      for (std::size_t i = 0; i < md; ++i) {
        const auto gi = r_ptr[i];
        for (std::size_t j = i; j < md; ++j) {
          const double sm = std::abs(s_ptr[i * md + j]);
          const double fm = std::abs(f_ptr[i * md + j]);
          s_scale = std::max(s_scale, sm);
          f_scale = std::max(f_scale, fm);
          if (gi != r_ptr[j]) {
            s_off = std::max(s_off, sm);
            f_off = std::max(f_off, fm);
          }
        }
      }
      const bool clean_s = s_off <= 1e-8 * std::max(1.0, s_scale);
      const bool clean_f = f_off <= 1e-8 * std::max(1.0, f_scale);
      if (clean_s && clean_f) {
        std::array<std::size_t, 8> counts{};
        for (std::size_t i = 0; i < md; ++i) {
          ++counts[r_ptr[i]];
        }
        std::size_t nb = 0;
        std::array<std::size_t, 8> ir_to_blk{};
        ir_to_blk.fill(8UZ);
        for (std::uint8_t g = 0; g < sym.irrep_count; ++g) {
          if (counts[g] > 0) {
            ir_to_blk[g] = nb;
            blk_irrep[nb] = g;
            blk_rows[nb].reserve(counts[g]);
            ++nb;
          }
        }
        if (nb > 1) {
          for (std::size_t i = 0; i < md; ++i) {
            blk_rows[ir_to_blk[r_ptr[i]]].push_back(i);
          }
          n_blocks = nb;
          use_sym_blocks = true;
          tuple_ext_ir.resize(tuples.size());
          const auto inact_ir = sym.InactiveIrreps(ints.dims);
          const auto ext_ir = sym.ExternalIrreps(ints.dims);
          for (std::size_t t = 0; t < tuples.size(); ++t) {
            tuple_ext_ir[t] =
                ICExternalTupleIrrep<T>(c, tuples[t], inact_ir, ext_ir, sym);
          }
        }
      }
    }
    if (!use_sym_blocks) {
      n_blocks = 1;
      blk_irrep[0] = 0;
      blk_rows[0].resize(md);
      for (std::size_t i = 0; i < md; ++i) {
        blk_rows[0][i] = i;
      }
    }
    rep.n_blocks = n_blocks;
    const bool block_dist = (n_ranks > 1 && n_blocks >= n_ranks);
    const std::size_t t_start = block_dist ? 0UZ : my_rank;
    const std::size_t t_step = block_dist ? 1UZ : n_ranks;
    double min_ret_all = std::numeric_limits<double>::infinity();

    if (is_msmr) {
      // MS-MR (and 1-root SS FIC): solve one symmetry block at a time so peak
      // Eigh memory shrinks by n_blocks^2 and Eigh flops shrink by n_blocks^2.
      rep.kept_active_dim = 0;

      for (std::size_t b = 0; b < n_blocks; ++b) {
        if (block_dist && (b % n_ranks) != my_rank) {
          continue;
        }
        const auto& rows = blk_rows[b];
        const auto mb = rows.size();
        if (mb == 0) {
          continue;
        }
        const auto ir_b = blk_irrep[b];

        Buffer<T> s_sub_buf;
        Buffer<T> f_conn_buf;
        NDArray<const T, 2> s_blk = s_full;
        if (use_sym_blocks) {
          s_sub_buf = AllocateSolverBuffer<T>(allocator, mb * mb);
          f_conn_buf = AllocateSolverBuffer<T>(allocator, mb * mb);
          const auto* s_src = blk.metric.Span().data();
          const auto* f_src = blk.dyall_active.Span().data();
          auto* s_dst = s_sub_buf.Span().data();
          auto* f_dst = f_conn_buf.Span().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (mb >= 128)
#endif
          for (std::size_t i = 0; i < mb; ++i) {
            const auto ri = rows[i];
            for (std::size_t j = 0; j < mb; ++j) {
              const auto rj = rows[j];
              const T sv = s_src[ri * md + rj];
              s_dst[i * mb + j] = sv;
              f_dst[i * mb + j] = f_src[ri * md + rj] - T(e_origin) * sv;
            }
          }
          s_blk = NDArray<const T, 2>(s_sub_buf.Span(), {mb, mb});
        } else {
          f_conn_buf = AllocateSolverBuffer<T>(allocator, md * md);
          const auto* s_src = blk.metric.Span().data();
          const auto* f_src = blk.dyall_active.Span().data();
          auto* f_dst = f_conn_buf.Span().data();
          for (std::size_t i = 0; i < md * md; ++i) {
            f_dst[i] = f_src[i] - T(e_origin) * s_src[i];
          }
        }

        const Timer<> t_met;
        const auto metric_sp = ICMetricSpace<T>::Build(
            s_blk, allocator, allocator, options.metric);
        res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
        const auto& mdg = metric_sp.Diagnostics();
        const auto r = metric_sp.KeptDimension();
        rep.kept_active_dim += r;
        if (r > 0) {
          min_ret_all = std::min(min_ret_all, mdg.smallest_kept_eigenvalue);
        }
        rep.max_eigenvalue = std::max(rep.max_eigenvalue, mdg.max_eigenvalue);
        rep.condition_number =
            std::max(rep.condition_number, mdg.condition_number);
        rep.gram_error_before =
            std::max(rep.gram_error_before, mdg.gram_error_before_refinement);
        rep.gram_error_after =
            std::max(rep.gram_error_after, mdg.orthonormality_defect);
        rep.estimated_precision_floor = std::max(rep.estimated_precision_floor,
                                                 mdg.estimated_precision_floor);
        if (r == 0) {
          continue;
        }

        const auto x_view = metric_sp.Transform();  // [mb, r]
        auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r * r);
        NDArray<T, 2> f_orth(f_orth_buf.Span(), {r, r});
        if (metric_sp.Diagnostics().refinement_steps > 0) {
          ICMetricExtendedCongruenceInto<T>(
              x_view, NDArray<const T, 2>(f_conn_buf.Span(), {mb, mb}), x_view,
              f_orth, allocator);
        } else {
          auto fx = AllocateSolverBuffer<T>(allocator, mb * r);
          MatmulInto(NDArray<const T, 2>(f_conn_buf.Span(), {mb, mb}), x_view,
                     NDArray<T, 2>(fx.Span(), {mb, r}));
          MatmulInto(x_view.Adjoint(), NDArray<const T, 2>(fx.Span(), {mb, r}),
                     f_orth);
        }
        // Release f_conn_buf and s_sub_buf before Dyall Eigh.
        f_conn_buf = {};
        s_sub_buf = {};

        auto f_sym = AllocateSolverBuffer<T>(allocator, r * r);
        for (std::size_t i = 0; i < r; ++i) {
          for (std::size_t j = 0; j < r; ++j) {
            f_sym.Span()[i * r + j] =
                T{0.5} *
                (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));
          }
        }

        auto spec = AllocateSolverBuffer<double>(allocator, r);
        auto z_buf = AllocateSolverBuffer<T>(allocator, r * r);
        {
          const Timer<> t_deigh;
          const auto ws = EighWorkspace<T>(r);
          auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
          auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
          auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
          const int info = EighInto(
              NDArray<const T, 2>(f_sym.Span(), {r, r}),
              NDArray<double, 1>(spec.Span(), {r}),
              NDArray<T, 2>(z_buf.Span(), {r, r}),
              LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
          ArrayRequire(info == 0, ArrayErrorCode::kBackend);
          res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
        }
        f_sym = {};
        const NDArray<const T, 2> z_view(z_buf.Span(), {r, r});
        const Timer<> t_slv;

        // Work buffers reused across external tuples.
        Buffer<T> v_sub_buf;
        if (use_sym_blocks) {
          v_sub_buf = AllocateSolverBuffer<T>(allocator, mb * n_m);
        }
        auto xtb = AllocateSolverBuffer<T>(allocator, r * n_m);
        auto rhs_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
        auto ztrhs = AllocateSolverBuffer<T>(allocator, r * n_m);
        auto resp_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
        auto y_orth = AllocateSolverBuffer<T>(allocator, r * n_m);
        auto resid = AllocateSolverBuffer<T>(allocator, r * n_m);

        for (std::size_t t = t_start; t < tuples.size(); t += t_step) {
          if (use_sym_blocks) {
            const auto dual_ext = bundle.symmetry.Dual(tuple_ext_ir[t]);
            bool any_col_matches = false;
            for (std::size_t k = 0; k < n_m; ++k) {
              if (bundle.symmetry.Multiply(
                      dual_ext, bundle.state_irreps.Span()[k]) == ir_b) {
                any_col_matches = true;
                break;
              }
            }
            if (!any_col_matches) {
              continue;
            }
          }
          const NDArray<const T, 2> v_src_full(
              blk.source.Span().subspan(t * md * n_m, md * n_m), {md, n_m});
          NDArray<const T, 2> v_src = v_src_full;
          if (use_sym_blocks) {
            auto* vd = v_sub_buf.Span().data();
            const auto* vs = v_src_full.Storage().data();
            for (std::size_t i = 0; i < mb; ++i) {
              std::copy_n(vs + rows[i] * n_m, n_m, vd + i * n_m);
            }
            v_src = NDArray<const T, 2>(v_sub_buf.Span(), {mb, n_m});
          }

          const double null_n = metric_sp.CheckNullSpaceRhs(
              v_src, options.metric.null_rhs_tolerance);
          max_null = std::max(max_null, null_n);

          // xtb = X_b^H * V_b [r, n_m], rhs_rot = xtb * R [r, n_m]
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
              has_den = true;
              min_den = std::min(min_den, den);
              min_abs_den = std::min(min_abs_den, std::abs(den));
              ztrhs.Span()[p * n_m + k] = -ztrhs.Span()[p * n_m + k] / T(den);
            }
          }
          // resp_rot = Z_b * ztrhs, y_orth = resp_rot * R^H
          MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r, n_m}),
                     NDArray<T, 2>(resp_rot.Span(), {r, n_m}));
          MatmulInto(NDArray<const T, 2>(resp_rot.Span(), {r, n_m}),
                     r_view.Adjoint(), NDArray<T, 2>(y_orth.Span(), {r, n_m}));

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

          // Accumulate B^H * T = sum_b xtb_b^H * y_orth_b and
          // T^H * S * T = sum_b y_orth_b^H * y_orth_b.
          MatmulInto(NDArray<const T, 2>(xtb.Span(), {r, n_m}).Adjoint(),
                     NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                     NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
          MatmulInto(NDArray<const T, 2>(y_orth.Span(), {r, n_m}).Adjoint(),
                     NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                     NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
        }
        res.profile.solve_seconds += t_slv.Elapsed().wall;
      }
      rep.min_retained_eigenvalue =
          std::isfinite(min_ret_all) ? min_ret_all : 0.0;
      if (!block_dist && rep.kept_active_dim == 0) {
        continue;
      }
    } else {
      // SS-SR: solve one symmetry block at a time! Each state k has its own
      // state-specific metric X_{k,b} on S^{(k,k)} restricted to rows in block
      // b, and coupled F_orth_b is strictly block-diagonal across blocks b.
      rep.kept_active_dim = 0;

      for (std::size_t b = 0; b < n_blocks; ++b) {
        if (block_dist && (b % n_ranks) != my_rank) {
          continue;
        }
        const auto& rows = blk_rows[b];
        const auto mb = rows.size();
        if (mb == 0) {
          continue;
        }
        const auto ir_b = blk_irrep[b];

        // Partition blk_rows[b] by state k (blk_rows[b] is already sorted in
        // increasing global row = k * d + mu order!).
        std::pmr::vector<std::size_t> state_beg(n_m + 1, 0UZ, &pmr);
        for (std::size_t pos = 0; pos < mb; ++pos) {
          const auto k = rows[pos] / d;
          ++state_beg[k + 1];
        }
        for (std::size_t k = 0; k < n_m; ++k) {
          state_beg[k + 1] += state_beg[k];
        }

        std::pmr::vector<ICMetricSpace<T>> spaces(&pmr);
        spaces.reserve(n_m);
        std::pmr::vector<std::size_t> offsets(n_m + 1, 0UZ, &pmr);
        for (std::size_t k = 0; k < n_m; ++k) {
          const auto kb = state_beg[k];
          const auto dk = state_beg[k + 1] - kb;
          const Timer<> t_met;
          if (dk == 0) {
            spaces.emplace_back();
          } else {
            auto s_sub = AllocateSolverBuffer<T>(allocator, dk * dk);
            for (std::size_t a = 0; a < dk; ++a) {
              const auto ra = rows[kb + a];
              for (std::size_t q = 0; q < dk; ++q) {
                s_sub.Span()[a * dk + q] = s_full.At({ra, rows[kb + q]});
              }
            }
            spaces.push_back(ICMetricSpace<T>::Build(
                NDArray<const T, 2>(s_sub.Span(), {dk, dk}), allocator,
                allocator, options.metric));
          }
          res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
          const auto& mdg = spaces.back().Diagnostics();
          if (spaces.back().KeptDimension() > 0) {
            min_ret_all = std::min(min_ret_all, mdg.smallest_kept_eigenvalue);
          }
          rep.max_eigenvalue = std::max(rep.max_eigenvalue, mdg.max_eigenvalue);
          rep.condition_number =
              std::max(rep.condition_number, mdg.condition_number);
          rep.gram_error_before =
              std::max(rep.gram_error_before, mdg.gram_error_before_refinement);
          rep.gram_error_after =
              std::max(rep.gram_error_after, mdg.orthonormality_defect);
          rep.estimated_precision_floor = std::max(
              rep.estimated_precision_floor, mdg.estimated_precision_floor);
          offsets[k + 1] = offsets[k] + spaces.back().KeptDimension();
        }
        const auto r_tot = offsets[n_m];
        rep.kept_active_dim += r_tot;
        if (r_tot == 0) {
          continue;
        }

        auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
        std::ranges::fill(f_orth_buf.Span(), T{});
        NDArray<T, 2> f_orth(f_orth_buf.Span(), {r_tot, r_tot});

        for (std::size_t k = 0; k < n_m; ++k) {
          const auto rk = spaces[k].KeptDimension();
          if (rk == 0) {
            continue;
          }
          const auto kb = state_beg[k];
          const auto dk = state_beg[k + 1] - kb;
          const auto xk = spaces[k].Transform();
          const bool ref_k = spaces[k].Diagnostics().refinement_steps > 0;
          const T h_kk = bundle.active_h_ref.Span()[k * n_m + k];
          auto block_tmp = AllocateSolverBuffer<T>(allocator, dk * dk);
          for (std::size_t a = 0; a < dk; ++a) {
            const auto ra = rows[kb + a];
            for (std::size_t q = 0; q < dk; ++q) {
              const auto rq = rows[kb + q];
              block_tmp.Span()[a * dk + q] =
                  f_full.At({ra, rq}) - h_kk * s_full.At({ra, rq});
            }
          }
          auto f_kk = AllocateSolverBuffer<T>(allocator, rk * rk);
          if (ref_k) {
            ICMetricExtendedCongruenceInto<T>(
                xk, NDArray<const T, 2>(block_tmp.Span(), {dk, dk}), xk,
                NDArray<T, 2>(f_kk.Span(), {rk, rk}), allocator);
          } else {
            auto fx = AllocateSolverBuffer<T>(allocator, dk * rk);
            MatmulInto(NDArray<const T, 2>(block_tmp.Span(), {dk, dk}), xk,
                       NDArray<T, 2>(fx.Span(), {dk, rk}));
            MatmulInto(xk.Adjoint(), NDArray<const T, 2>(fx.Span(), {dk, rk}),
                       NDArray<T, 2>(f_kk.Span(), {rk, rk}));
          }
          for (std::size_t a = 0; a < rk; ++a) {
            for (std::size_t q = 0; q < rk; ++q) {
              f_orth.At({offsets[k] + a, offsets[k] + q}) =
                  f_kk.Span()[a * rk + q];
            }
          }

          for (std::size_t j = 0; j < n_m; ++j) {
            if (j == k) {
              continue;
            }
            const auto rj = spaces[j].KeptDimension();
            if (rj == 0) {
              continue;
            }
            const T h_jk = bundle.active_h_ref.Span()[j * n_m + k];
            if (std::abs(h_jk) == 0.0) {
              continue;
            }
            const auto jb = state_beg[j];
            const auto dj = state_beg[j + 1] - jb;
            const auto xj = spaces[j].Transform();
            auto s_kj = AllocateSolverBuffer<T>(allocator, dk * dj);
            for (std::size_t a = 0; a < dk; ++a) {
              const auto ra = rows[kb + a];
              for (std::size_t q = 0; q < dj; ++q) {
                s_kj.Span()[a * dj + q] = s_full.At({ra, rows[jb + q]});
              }
            }
            auto c_kj = AllocateSolverBuffer<T>(allocator, rk * rj);
            const bool ref_j = spaces[j].Diagnostics().refinement_steps > 0;
            if (ref_k || ref_j) {
              ICMetricExtendedCongruenceInto<T>(
                  xk, NDArray<const T, 2>(s_kj.Span(), {dk, dj}), xj,
                  NDArray<T, 2>(c_kj.Span(), {rk, rj}), allocator);
            } else {
              auto sx = AllocateSolverBuffer<T>(allocator, dk * rj);
              MatmulInto(NDArray<const T, 2>(s_kj.Span(), {dk, dj}), xj,
                         NDArray<T, 2>(sx.Span(), {dk, rj}));
              MatmulInto(xk.Adjoint(), NDArray<const T, 2>(sx.Span(), {dk, rj}),
                         NDArray<T, 2>(c_kj.Span(), {rk, rj}));
            }
            for (std::size_t a = 0; a < rk; ++a) {
              for (std::size_t q = 0; q < rj; ++q) {
                f_orth.At({offsets[k] + a, offsets[j] + q}) -=
                    h_jk * c_kj.Span()[a * rj + q];
              }
            }
          }
        }

        auto f_sym = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
        for (std::size_t i = 0; i < r_tot; ++i) {
          for (std::size_t j = 0; j < r_tot; ++j) {
            f_sym.Span()[i * r_tot + j] =
                T{0.5} *
                (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));
          }
        }

        auto spec = AllocateSolverBuffer<double>(allocator, r_tot);
        auto z_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
        {
          const Timer<> t_deigh;
          const auto ws = EighWorkspace<T>(r_tot);
          auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
          auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
          auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
          const int info = EighInto(
              NDArray<const T, 2>(f_sym.Span(), {r_tot, r_tot}),
              NDArray<double, 1>(spec.Span(), {r_tot}),
              NDArray<T, 2>(z_buf.Span(), {r_tot, r_tot}),
              LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
          ArrayRequire(info == 0, ArrayErrorCode::kBackend);
          res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
        }
        f_sym = {};
        const NDArray<const T, 2> z_view(z_buf.Span(), {r_tot, r_tot});

        // Gather S_b [mb, mb] once per block if using symmetry blocks.
        Buffer<T> s_sub_buf;
        NDArray<const T, 2> s_blk = s_full;
        if (use_sym_blocks) {
          s_sub_buf = AllocateSolverBuffer<T>(allocator, mb * mb);
          const auto* s_src = blk.metric.Span().data();
          auto* s_dst = s_sub_buf.Span().data();
          for (std::size_t i = 0; i < mb; ++i) {
            const auto ri = rows[i];
            for (std::size_t j = 0; j < mb; ++j) {
              s_dst[i * mb + j] = s_src[ri * md + rows[j]];
            }
          }
          s_blk = NDArray<const T, 2>(s_sub_buf.Span(), {mb, mb});
        }

        const Timer<> t_slv;
        auto rhs_vec = AllocateSolverBuffer<T>(allocator, r_tot);
        auto ztrhs = AllocateSolverBuffer<T>(allocator, r_tot);
        auto resp = AllocateSolverBuffer<T>(allocator, r_tot);
        auto fres = AllocateSolverBuffer<T>(allocator, r_tot);
        auto t_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
        auto st_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
        Buffer<T> v_sub_buf;
        if (use_sym_blocks) {
          v_sub_buf = AllocateSolverBuffer<T>(allocator, mb * n_m);
        }

        for (std::size_t t = t_start; t < tuples.size(); t += t_step) {
          if (use_sym_blocks) {
            const auto dual_ext = bundle.symmetry.Dual(tuple_ext_ir[t]);
            bool any_col_matches = false;
            for (std::size_t k = 0; k < n_m; ++k) {
              if (bundle.symmetry.Multiply(
                      dual_ext, bundle.state_irreps.Span()[k]) == ir_b) {
                any_col_matches = true;
                break;
              }
            }
            if (!any_col_matches) {
              continue;
            }
          }
          const NDArray<const T, 2> v_src_full(
              blk.source.Span().subspan(t * md * n_m, md * n_m), {md, n_m});
          NDArray<const T, 2> v_src = v_src_full;
          if (use_sym_blocks) {
            auto* vd = v_sub_buf.Span().data();
            const auto* vs = v_src_full.Storage().data();
            for (std::size_t i = 0; i < mb; ++i) {
              std::copy_n(vs + rows[i] * n_m, n_m, vd + i * n_m);
            }
            v_src = NDArray<const T, 2>(v_sub_buf.Span(), {mb, n_m});
          }

          double null_sq = 0.0;
          for (std::size_t k = 0; k < n_m; ++k) {
            const auto kb = state_beg[k];
            const auto dk = state_beg[k + 1] - kb;
            if (dk == 0) {
              continue;
            }
            auto v_col = AllocateSolverBuffer<T>(allocator, dk);
            for (std::size_t a = 0; a < dk; ++a) {
              v_col.Span()[a] = v_src.At({kb + a, k});
            }
            const double nk = spaces[k].CheckNullSpaceRhs(
                NDArray<const T, 2>(v_col.Span(), {dk, 1}),
                options.metric.null_rhs_tolerance);
            null_sq += nk * nk;
            const auto rk = spaces[k].KeptDimension();
            if (rk > 0) {
              MatmulInto(spaces[k].Transform().Adjoint(),
                         NDArray<const T, 2>(v_col.Span(), {dk, 1}),
                         NDArray<T, 2>(rhs_vec.Span().subspan(offsets[k], rk),
                                       {rk, 1}));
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
            has_den = true;
            min_den = std::min(min_den, den);
            min_abs_den = std::min(min_abs_den, std::abs(den));
            ztrhs.Span()[p] = -ztrhs.Span()[p] / T(den);
          }
          MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r_tot, 1}),
                     NDArray<T, 2>(resp.Span(), {r_tot, 1}));

          // Residual ||F_orth_b * resp + gap * resp + rhs_vec|| / ||rhs_vec||
          MatmulInto(f_orth.AsConst(),
                     NDArray<const T, 2>(resp.Span(), {r_tot, 1}),
                     NDArray<T, 2>(fres.Span(), {r_tot, 1}));
          double res_sq = 0.0, rhs_sq = 0.0;
          for (std::size_t i = 0; i < r_tot; ++i) {
            const T acc =
                fres.Span()[i] + T(gap) * resp.Span()[i] + rhs_vec.Span()[i];
            res_sq += std::norm(acc);
            rhs_sq += std::norm(rhs_vec.Span()[i]);
          }
          max_res = std::max(max_res, rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq)
                                                   : std::sqrt(res_sq));

          // Embed t_blk[state_beg[k] : state_beg[k+1], k] = X_{k,b} * resp_k
          std::ranges::fill(t_blk.Span(), T{});
          for (std::size_t k = 0; k < n_m; ++k) {
            const auto rk = spaces[k].KeptDimension();
            if (rk == 0) {
              continue;
            }
            const auto kb = state_beg[k];
            const auto dk = state_beg[k + 1] - kb;
            auto col_out = AllocateSolverBuffer<T>(allocator, dk);
            MatmulInto(spaces[k].Transform(),
                       NDArray<const T, 2>(resp.Span().subspan(offsets[k], rk),
                                           {rk, 1}),
                       NDArray<T, 2>(col_out.Span(), {dk, 1}));
            for (std::size_t a = 0; a < dk; ++a) {
              t_blk.Span()[(kb + a) * n_m + k] = col_out.Span()[a];
            }
          }
          const NDArray<const T, 2> t_view(t_blk.Span(), {mb, n_m});
          MatmulInto(v_src.Adjoint(), t_view,
                     NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
          MatmulInto(s_blk, t_view, NDArray<T, 2>(st_blk.Span(), {mb, n_m}));
          MatmulInto(t_view.Adjoint(),
                     NDArray<const T, 2>(st_blk.Span(), {mb, n_m}),
                     NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
        }
        res.profile.solve_seconds += t_slv.Elapsed().wall;
      }
      rep.min_retained_eigenvalue =
          std::isfinite(min_ret_all) ? min_ret_all : 0.0;
      if (!block_dist && rep.kept_active_dim == 0) {
        continue;
      }
    }

    if (n_ranks > 1) {
      if (block_dist) {
        rep.kept_active_dim = as<std::size_t>(
            std::llround(context->Sum(as<double>(rep.kept_active_dim))));
        const bool any_ret =
            context->MaxCount(std::isfinite(min_ret_all) ? 1UZ : 0UZ) > 0;
        const double g_min_ret =
            -context->Max(std::isfinite(min_ret_all) ? -min_ret_all : -1e300);
        rep.min_retained_eigenvalue = any_ret ? g_min_ret : 0.0;
        rep.max_eigenvalue = context->Max(rep.max_eigenvalue);
        rep.condition_number = context->Max(rep.condition_number);
        rep.gram_error_before = context->Max(rep.gram_error_before);
        rep.gram_error_after = context->Max(rep.gram_error_after);
        rep.estimated_precision_floor =
            context->Max(rep.estimated_precision_floor);
      }
      context->Sum(y_cls.Span());
      context->Sum(n_cls.Span());
      const bool any_den = context->MaxCount(has_den ? 1UZ : 0UZ) > 0;
      const double neg_min = has_den ? -min_den : -1e300;
      const double neg_abs = has_den ? -min_abs_den : -1e300;
      const double g_min = -context->Max(neg_min);
      const double g_abs = -context->Max(neg_abs);
      has_den = any_den;
      if (any_den) {
        min_den = g_min;
        min_abs_den = g_abs;
      }
      max_res = context->Max(max_res);
      max_null = context->Max(max_null);
      if (block_dist && rep.kept_active_dim == 0) {
        continue;
      }
    }
    const auto sec_id = as<std::size_t>(rep.sector);
    double cls_diag_sum = 0.0;
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        const auto idx = i * n_m + j;
        y_total.Span()[idx] += y_cls.Span()[idx];
        n_total.Span()[idx] += n_cls.Span()[idx];
        const T d_ij = T{0.5} * (y_cls.Span()[idx] +
                                 ArrayConjugate(y_cls.Span()[j * n_m + i])) -
                       T(options.shift) * n_cls.Span()[idx];
        res.sector_heff[sec_id].Span()[idx] += d_ij;
        if (i == j) {
          cls_diag_sum += std::real(d_ij);
        }
      }
    }
    const double cls_e = cls_diag_sum / as<double>(n_m);
    rep.energy = cls_e;
    rep.min_denominator = has_den ? min_den : 0.0;
    rep.min_abs_denominator = has_den ? min_abs_den : 0.0;
    rep.max_residual = max_res;
    rep.max_null_rhs = max_null;
    res.sector_energies[sec_id] += cls_e;
  }

  NEVPT2AccumulateSemiInternal<T>(res, std::move(semi_internal), options,
                                  y_total.Span(), n_total.Span());
  NEVPT2FinalizeFIC<T>(res, bundle.h_ref.Span(), y_total.Span(), n_total.Span(),
                       options, allocator);
  res.wall_seconds = timer.Elapsed().wall;
  res.profile.peak_rss_bytes = NEVPT2PeakRssBytes();
  return res;
}

#if defined(AUTOQC_USE_HDF5)
inline std::array<char, 32> NEVPT2BlockDatasetName(std::string_view prefix,
                                                   std::size_t cls) {
  std::array<char, 32> name{};
  const auto result =
      msg::format_to_n(name.data(), name.size() - 1, "{}_{}", prefix, cls);
  *result.out = '\0';
  return name;
}

// Restore F_D in place, keeping spilled classes tile-bounded.
template <LapackScalar T>
void NEVPT2RestoreActiveBlocks(
    ScratchFile& file, IOPlan<T, 2>& io, Allocator allocator, std::size_t n_m,
    std::span<const T> active_h_ref, std::span<const std::size_t> active_dims,
    std::span<const bool> spilled, std::span<const Buffer<T>> res_metric,
    std::span<Buffer<T>> res_dyall, std::span<double> cls_metric_herm,
    std::span<double> cls_rest_defect, NEVPT2ProfileReport& profile) {
  constexpr auto kClasses = ICClassCount<T>();
  const Timer<> t_restore;
  for (std::size_t c = 0; c < kClasses; ++c) {
    const auto d = active_dims[c];
    const auto md = n_m * d;
    if (md == 0) {
      continue;
    }
    if (!spilled[c]) {
      double mh = 0.0, re = 0.0;
      const auto* sp = res_metric[c].Span().data();
      auto* fp = res_dyall[c].Span().data();
      const auto* hp = active_h_ref.data();
      for (std::size_t i = 0; i < md; ++i) {
        for (std::size_t j = i; j < md; ++j) {
          mh = std::max(
              mh, std::abs(sp[i * md + j] - ArrayConjugate(sp[j * md + i])));
        }
      }
      for (std::size_t bi = 0; bi < n_m; ++bi) {
        for (std::size_t kj = bi; kj < n_m; ++kj) {
          for (std::size_t mu = 0; mu < d; ++mu) {
            const auto row = bi * d + mu;
            const auto nu0 = (bi == kj) ? mu : 0UZ;
            for (std::size_t nu = nu0; nu < d; ++nu) {
              const auto col = kj * d + nu;
              const T r_val = fp[row * md + col];
              const T l_val = ArrayConjugate(fp[col * md + row]);
              T se{}, es{};
              for (std::size_t l = 0; l < n_m; ++l) {
                se += sp[row * md + (l * d + nu)] * hp[l * n_m + kj];
                es += hp[bi * n_m + l] * sp[(l * d + mu) * md + col];
              }
              const T fr = r_val + se;
              const T fl = l_val + es;
              re = std::max(re, std::abs(fr - fl));
              const T fd = T{0.5} * (fr + fl);
              fp[row * md + col] = fd;
              if (row != col) {
                fp[col * md + row] = ArrayConjugate(fd);
              }
            }
          }
        }
      }
      cls_metric_herm[c] = mh;
      cls_rest_defect[c] = re;
      continue;
    }

    // Spilled class: tile-by-tile restore in bounded O(n_m * d^2) RAM.
    const auto mn = NEVPT2BlockDatasetName("metric", c);
    const auto dn = NEVPT2BlockDatasetName("dyall", c);
    auto m_ds = file.Open<T, 2>(mn.data());
    auto d_ds = file.Open<T, 2>(dn.data());
    auto r_bk = AllocateSolverBuffer<T>(allocator, d * d);
    auto r_kb = AllocateSolverBuffer<T>(allocator, d * d);
    auto fd_bk = AllocateSolverBuffer<T>(allocator, d * d);
    auto fd_kb = AllocateSolverBuffer<T>(allocator, d * d);
    auto s_tile = AllocateSolverBuffer<T>(allocator, d * d);
    auto se_buf = AllocateSolverBuffer<T>(allocator, d * d);
    auto es_buf = AllocateSolverBuffer<T>(allocator, d * d);
    double mh = 0.0, re = 0.0;
    const auto* hp = active_h_ref.data();

    for (std::size_t bi = 0; bi < n_m; ++bi) {
      for (std::size_t kj = bi; kj < n_m; ++kj) {
        d_ds.ReadBlockInto({bi * d, kj * d}, NDArray<T, 2>(r_bk.Span(), {d, d}),
                           io);
        if (bi != kj) {
          d_ds.ReadBlockInto({kj * d, bi * d},
                             NDArray<T, 2>(r_kb.Span(), {d, d}), io);
        } else {
          std::ranges::copy(r_bk.Span(), r_kb.Span().begin());
        }
        // Accumulate se[mu, nu] = sum_l S[bi, l][mu, nu] * H[l, kj]
        // and es[mu, nu] = sum_l H[bi, l] * S[l, kj][mu, nu].
        std::ranges::fill(se_buf.Span(), T{});
        std::ranges::fill(es_buf.Span(), T{});
        for (std::size_t l = 0; l < n_m; ++l) {
          const T h_lk = hp[l * n_m + kj];
          if (h_lk != T{}) {
            m_ds.ReadBlockInto({bi * d, l * d},
                               NDArray<T, 2>(s_tile.Span(), {d, d}), io);
            if (l == kj && bi == kj) {
              for (std::size_t a = 0; a < d; ++a) {
                for (std::size_t b = a; b < d; ++b) {
                  mh = std::max(
                      mh, std::abs(s_tile.Span()[a * d + b] -
                                   ArrayConjugate(s_tile.Span()[b * d + a])));
                }
              }
            }
            for (std::size_t idx = 0; idx < d * d; ++idx) {
              se_buf.Span()[idx] += s_tile.Span()[idx] * h_lk;
            }
          }
          const T h_bl = hp[bi * n_m + l];
          if (h_bl != T{}) {
            m_ds.ReadBlockInto({l * d, kj * d},
                               NDArray<T, 2>(s_tile.Span(), {d, d}), io);
            for (std::size_t idx = 0; idx < d * d; ++idx) {
              es_buf.Span()[idx] += h_bl * s_tile.Span()[idx];
            }
          }
        }
        for (std::size_t mu = 0; mu < d; ++mu) {
          for (std::size_t nu = 0; nu < d; ++nu) {
            const T fr = r_bk.Span()[mu * d + nu] + se_buf.Span()[mu * d + nu];
            const T fl = ArrayConjugate(r_kb.Span()[nu * d + mu]) +
                         es_buf.Span()[mu * d + nu];
            re = std::max(re, std::abs(fr - fl));
            const T fd = T{0.5} * (fr + fl);
            fd_bk.Span()[mu * d + nu] = fd;
            fd_kb.Span()[nu * d + mu] = ArrayConjugate(fd);
          }
        }
        d_ds.WriteBlock({bi * d, kj * d},
                        NDArray<const T, 2>(fd_bk.Span(), {d, d}), io);
        if (bi != kj) {
          d_ds.WriteBlock({kj * d, bi * d},
                          NDArray<const T, 2>(fd_kb.Span(), {d, d}), io);
        }
      }
    }
    cls_metric_herm[c] = mh;
    cls_rest_defect[c] = re;
  }
  profile.restore_seconds += t_restore.Elapsed().wall;
}

// Stream one RDM pair and its Wick outputs at a time.
template <LapackScalar T, ICClassSelection selection>
void NEVPT2StreamActiveBlocks(
    ScratchFile& file, IOPlan<T, 2>& io, Allocator allocator,
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
    const std::array<std::pmr::vector<ICExternalTuple>, ICClassCount<T>()>&
        all_tuples,
    std::span<const std::size_t> d_act, std::span<const bool> spilled,
    std::span<Buffer<T>> res_metric, std::span<Buffer<T>> res_dyall,
    std::span<Buffer<T>> res_source, NEVPT2ProfileReport& profile,
    ExecutionContext* native_context, bool diagonal_only) {
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr auto kClasses = ICClassCount<T>(selection);
  constexpr auto kChannels = ICChannelCount<T>();
  const auto n_m = ref.n_states;
  const auto na = ints.dims.n_active;
  PmrResource pmr(allocator);
  using Programs = ICActivePrograms<T, selection>;
  using MetricData = typename Programs::MetricData;
  using MetricMeta = typename Programs::MetricMeta;
  using DyallData = typename Programs::DyallData;
  using DyallMeta = typename Programs::DyallMeta;
  using RHSData = typename Programs::RHSData;
  using RHSMeta = typename Programs::RHSMeta;
  constexpr auto kRank = DyallMeta::kMaxRDMRank;
  static_assert(kRank >= MetricMeta::kMaxRDMRank &&
                kRank >= RHSMeta::kMaxRDMRank);
  ArrayRequire(plan.class_selection == selection &&
                   plan.max_rdm_rank == kRank && kRank <= ref.rdm_rank_limit,
               ArrayErrorCode::kLayout);

  auto write_tile = [&](std::size_t c, bool is_dyall, std::size_t bi,
                        std::size_t kj, NDArray<const T, 2> tile,
                        bool write_adj) {
    const auto d = d_act[c];
    const auto md = n_m * d;
    if (!spilled[c]) {
      auto& dst = is_dyall ? res_dyall[c] : res_metric[c];
      for (std::size_t mu = 0; mu < d; ++mu) {
        for (std::size_t nu = 0; nu < d; ++nu) {
          const T v = tile.At({mu, nu});
          dst.Span()[(bi * d + mu) * md + (kj * d + nu)] = v;
          if (write_adj && bi != kj) {
            dst.Span()[(kj * d + nu) * md + (bi * d + mu)] = ArrayConjugate(v);
          }
        }
      }
      return;
    }
    const auto nm = NEVPT2BlockDatasetName(is_dyall ? "dyall" : "metric", c);
    auto ds = file.Open<T, 2>(nm.data());
    ds.WriteBlock({bi * d, diagonal_only && is_dyall ? 0UZ : kj * d}, tile, io);
    if (write_adj && bi != kj) {
      auto adj = AllocateSolverBuffer<T>(allocator, d * d);
      for (std::size_t mu = 0; mu < d; ++mu) {
        for (std::size_t nu = 0; nu < d; ++nu) {
          adj.Span()[nu * d + mu] = ArrayConjugate(tile.At({mu, nu}));
        }
      }
      ds.WriteBlock({kj * d, bi * d}, NDArray<const T, 2>(adj.Span(), {d, d}),
                    io);
    }
  };

  // Cap Wick workspace limit to fit comfortably inside the memory budget.
  const std::size_t ooc_ws_limit =
      std::min(options.workspace_limit, plan.effective_budget_bytes / 4);

  const bool ooc_use_sym = options.use_symmetry && ref.has_state_symmetry &&
                           ref.state_irreps.Size() == n_m &&
                           ints.symmetry.IsNontrivial() &&
                           ints.symmetry.mo_irreps.Size() == ints.dims.Total();
  const ICSymmetryInfo* ooc_sym_ptr = ooc_use_sym ? &ints.symmetry : nullptr;
  const auto ooc_active_ir = ooc_use_sym ? ints.symmetry.ActiveIrreps(ints.dims)
                                         : std::span<const std::uint8_t>{};
  std::array<Buffer<std::uint8_t>, kClasses> ooc_op_ir{};
  bool ooc_tr_rdm = false;
  bool ooc_tr_ops = false;
  ICTimeReversalAudit<T> ooc_tr_audit;
  std::array<Buffer<std::size_t>, kClasses> ooc_op_partner{};
  std::array<Buffer<T>, kClasses> ooc_op_phase{};
  std::pmr::vector<std::pair<std::size_t, std::size_t>> ooc_pairs(&pmr);
  const auto prepare = [&] {
    if (ooc_use_sym) {
      for (std::size_t c = 0; c < kClasses; ++c) {
        ooc_op_ir[c] = AllocateSolverBuffer<std::uint8_t>(allocator, d_act[c]);
        ICActiveOperatorIrrepsInto<T>(c, ooc_active_ir, ints.symmetry,
                                      ooc_op_ir[c].Span());
      }
    }

    if constexpr (kSpinor) {
      if (options.time_reversal != ICTimeReversalPolicy::kOff) {
        ooc_tr_audit = ICAuditTimeReversal<T>(ints, ref, allocator);
        const bool layout_ok =
            (plan.rdm_layout == ICRDMStorageLayout::kFullPacked);
        const bool ops_ok = ooc_tr_audit.derived_operator_valid && layout_ok;
        const bool rdm_ok = ooc_tr_audit.rdm_pairing_valid && layout_ok;
        if (options.time_reversal == ICTimeReversalPolicy::kForce) {
          ArrayRequire(ops_ok, ArrayErrorCode::kLayout);
          ooc_tr_rdm = true;
          ooc_tr_ops = true;
        } else if (options.time_reversal == ICTimeReversalPolicy::kRdmOnly) {
          ooc_tr_rdm = rdm_ok;
          ooc_tr_ops = false;
        } else if (ops_ok) {
          ooc_tr_rdm = true;
          ooc_tr_ops = true;
        } else if (rdm_ok && ooc_tr_audit.hamiltonian_tr_valid) {
          ooc_tr_rdm = true;
          ooc_tr_ops = false;
        }
      }
    }
    if constexpr (kSpinor) {
      if (ooc_tr_ops) {
        for (std::size_t c = 0; c < kClasses; ++c) {
          ooc_op_partner[c] =
              AllocateSolverBuffer<std::size_t>(allocator, d_act[c]);
          ooc_op_phase[c] = AllocateSolverBuffer<T>(allocator, d_act[c]);
          ICActiveOperatorKramersMapInto<T>(
              c, na, ref.active_kramers_partners.Span(),
              ref.active_kramers_phases.Span(), ooc_op_partner[c].Span(),
              ooc_op_phase[c].Span());
        }
      }
    }

    if (ooc_tr_rdm) {
      ooc_pairs = ICEnumerateKramersPairOrbits(
          n_m, ooc_tr_audit.state_partner.Span(), &pmr);
    } else {
      for (std::size_t b = 0; b < n_m; ++b) {
        for (std::size_t k = b; k < n_m; ++k) {
          ooc_pairs.emplace_back(b, k);
        }
      }
    }
  };
  CollectivePhase(native_context, prepare);
  profile.tr_rdm_dedup_used = ooc_tr_rdm;
  profile.tr_operator_reuse_used = ooc_tr_ops;

  {
    ICMRProgramRunner<T, MetricData> metric_runner;
    ICMRProgramRunner<T, DyallData> dyall_runner;
    ICMRProgramRunner<T, RHSData> rhs_runner;
    constexpr auto kMetricCanon =
        ICActiveCanonicalOutputSpecs<T, MetricData, MetricMeta>();
    constexpr auto kDyallCanon =
        ICActiveCanonicalOutputSpecs<T, DyallData, DyallMeta>();
    const WickExecutionPolicy ooc_wpol{
        .einsum = {DefaultThreadLimit(), EinsumThreading::kAuto}};

    auto write_tr_tile = [&](std::size_t c, bool is_dyall, std::size_t sb,
                             std::size_t sk, std::size_t db, std::size_t dk,
                             NDArray<const T, 2> src_tile, bool write_adj) {
      const auto d = d_act[c];
      if (d == 0) {
        return;
      }
      auto tr_buf = AllocateSolverBuffer<T>(allocator, d * d);
      std::ranges::fill(tr_buf.Span(), T{});
      const T eta_bk = ooc_tr_audit.state_phase.Data()[sb] *
                       ArrayConjugate(ooc_tr_audit.state_phase.Data()[sk]);
      const auto* op_p = ooc_op_partner[c].Data();
      const auto* op_ph = ooc_op_phase[c].Data();
      const auto* sdata = src_tile.Storage().data() + src_tile.Origin();
      auto* ddata = tr_buf.Data();
      for (std::size_t mu = 0; mu < d; ++mu) {
        const auto bmu = op_p[mu];
        const T w_mu = eta_bk * op_ph[mu];
        const auto* srow = sdata + mu * d;
        auto* drow = ddata + bmu * d;
        for (std::size_t nu = 0; nu < d; ++nu) {
          drow[op_p[nu]] =
              w_mu * ArrayConjugate(op_ph[nu]) * ArrayConjugate(srow[nu]);
        }
      }
      write_tile(c, is_dyall, db, dk,
                 NDArray<const T, 2>(tr_buf.Span(), {d, d}), write_adj);
    };

    auto run_pair = [&](std::size_t b, std::size_t k,
                        const ICReferenceRDM<T>& rdm, bool rdm_adj,
                        bool do_metric, bool do_dyall, bool do_rhs,
                        bool emit_tr_metric = false, bool emit_tr_dyall = false,
                        std::size_t pb = 0, std::size_t pk = 0) {
      const std::uint8_t bra_ir =
          ooc_use_sym ? ref.state_irreps.Data()[b] : std::uint8_t{0};
      const std::uint8_t ket_ir =
          ooc_use_sym ? ref.state_irreps.Data()[k] : std::uint8_t{0};
      const std::uint8_t rdm_sec =
          ooc_use_sym
              ? ints.symmetry.Multiply(bra_ir, ints.symmetry.Dual(ket_ir))
              : std::uint8_t{0};
      auto assemble_matrices = [&]<bool dyall, class Meta>(
                                   auto& runner, const auto& canonical,
                                   bool emit_tr, double& elapsed) {
        const Timer<> t_prog;
        runner.Run(
            ints, rdm, {}, allocator, ooc_ws_limit,
            [&](const auto& ws) {
              const Timer<> t_asm;
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto d = d_act[c];
                if (d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, d * d);
                NDArray<T, 2> mat(tmp.Span(), {d, d});
                ICAssembleActiveMatrixBlock<T, Meta>(
                    c, na, ws, mat, ooc_sym_ptr,
                    ooc_use_sym ? ooc_op_ir[c].Span()
                                : std::span<const std::uint8_t>{},
                    bra_ir, ket_ir);
                write_tile(c, dyall, b, k, mat.AsConst(), !dyall);
                if (emit_tr) {
                  write_tr_tile(c, dyall, b, k, pb, pk, mat.AsConst(), !dyall);
                }
              }
              profile.assemble_seconds += t_asm.Elapsed().wall;
            },
            rdm_adj, &profile.wick_plan_seconds, &profile.wick_exec_seconds,
            ooc_wpol, 0, canonical, ooc_use_sym, ooc_use_sym, rdm_sec);
        elapsed += t_prog.Elapsed().wall;
      };
      if (do_metric) {
        assemble_matrices.template operator()<false, MetricMeta>(
            metric_runner, kMetricCanon, emit_tr_metric,
            profile.wick_metric_seconds);
      }
      if (do_dyall && (!diagonal_only || b == k)) {
        assemble_matrices.template operator()<true, DyallMeta>(
            dyall_runner, kDyallCanon, emit_tr_dyall,
            profile.wick_dyall_seconds);
      }
      if (do_rhs && !diagonal_only) {
        const Timer<> t_prog;
        rhs_runner.Run(
            ints, rdm, {}, allocator, ooc_ws_limit,
            [&](const auto& ws) {
              const Timer<> t_asm;
              std::array<std::optional<NDArray<const T>>, kChannels> ch_views{};
              for (std::size_t ch = 0; ch < kChannels; ++ch) {
                const auto slot = RHSMeta::kOutputIndex[ch];
                if (slot != RHSMeta::kEmptyOutput) {
                  ch_views[ch] = ws.Output(slot);
                }
              }
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto d = d_act[c];
                const auto nt = all_tuples[c].size();
                if (nt == 0 || d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, nt * d);
                std::ranges::fill(tmp.Span(), T{});
                NDArray<T, 2> gathered(tmp.Span(), {nt, d});
                ICGatherChannelsToClass<T>(c, all_tuples[c], ints.dims,
                                           ch_views, gathered);
                const auto md = n_m * d;
                for (std::size_t t = 0; t < nt; ++t) {
                  for (std::size_t mu = 0; mu < d; ++mu) {
                    res_source[c].Span()[(t * md + (b * d + mu)) * n_m + k] =
                        gathered.At({t, mu});
                  }
                }
              }
              profile.assemble_seconds += t_asm.Elapsed().wall;
            },
            rdm_adj, &profile.wick_plan_seconds, &profile.wick_exec_seconds,
            ooc_wpol, 0, {}, ooc_use_sym, ooc_use_sym, rdm_sec);
        profile.wick_rhs_seconds += t_prog.Elapsed().wall;
      }
    };

    for (std::size_t i = 0; i < ooc_pairs.size(); ++i) {
      const auto [b, k] = ooc_pairs[i];
      const Timer<> t_rdm;
      const int owner =
          native_context ? as<int>(i % as<std::size_t>(native_context->Size()))
                         : 0;
      const auto rdm =
          native_context
              ? ref.CollectRDM(b, k, kRank, allocator, *native_context,
                               plan.rdm_layout, owner)
              : ref.ComputeRDM(b, k, kRank, allocator, nullptr, plan.rdm_layout,
                               ooc_sym_ptr, ooc_active_ir);
      CollectivePhase(native_context, [&] {
        if (native_context && native_context->Rank() != owner) {
          return;
        }
        profile.rdm_seconds += t_rdm.Elapsed().wall;
        ++profile.rdm_generation_count;
        profile.rdm_peak_bytes =
            std::max(profile.rdm_peak_bytes, rdm.PayloadBytes());
        if (!ooc_tr_rdm) {
          run_pair(b, k, rdm, false, true, true, true);
          if (b != k) {
            if (rdm.SupportsZeroCopyAdjoint()) {
              run_pair(k, b, rdm, true, false, true, true);
            } else {
              const Timer<> t_adj;
              const auto rdm_adj = rdm.MakeAdjoint(allocator);
              profile.rdm_adjoint_seconds += t_adj.Elapsed().wall;
              run_pair(k, b, rdm_adj, false, false, true, true);
            }
          }
          return;
        }
        if constexpr (kSpinor) {
          const auto pb = ooc_tr_audit.state_partner.Data()[b];
          const auto pk = ooc_tr_audit.state_partner.Data()[k];
          const bool same_as_fwd = (pb == b && pk == k);
          const bool same_as_rev = (b != k && pb == k && pk == b);
          if (ooc_tr_ops) {
            run_pair(b, k, rdm, false, true, true, true,
                     !same_as_fwd && !same_as_rev, !same_as_fwd, pb, pk);
            if (same_as_rev) {
              run_pair(k, b, rdm, true, false, false, true);
            } else {
              if (b != k) {
                run_pair(k, b, rdm, true, false, true, true, false,
                         !same_as_fwd, pk, pb);
              }
              if (!same_as_fwd) {
                const Timer<> t_tr;
                const auto rdm_tr = ICTransformRDMTimeReversal<T>(
                    rdm, ref.active_kramers_partners.Span(),
                    ref.active_kramers_phases.Span(),
                    ooc_tr_audit.state_phase.Data()[b],
                    ooc_tr_audit.state_phase.Data()[k], 3, allocator);
                profile.rdm_adjoint_seconds += t_tr.Elapsed().wall;
                run_pair(pb, pk, rdm_tr, false, false, false, true);
                if (pb != pk) {
                  run_pair(pk, pb, rdm_tr, true, false, false, true);
                }
              }
            }
          } else {
            run_pair(b, k, rdm, false, true, true, true);
            if (b != k) {
              run_pair(k, b, rdm, true, false, true, true);
            }
            if (!same_as_fwd && !same_as_rev) {
              const Timer<> t_tr;
              const auto rdm_tr = ICTransformRDMTimeReversal<T>(
                  rdm, ref.active_kramers_partners.Span(),
                  ref.active_kramers_phases.Span(),
                  ooc_tr_audit.state_phase.Data()[b],
                  ooc_tr_audit.state_phase.Data()[k], kRank, allocator);
              profile.rdm_adjoint_seconds += t_tr.Elapsed().wall;
              run_pair(pb, pk, rdm_tr, false, true, true, true);
              if (pb != pk) {
                run_pair(pk, pb, rdm_tr, true, false, true, true);
              }
            }
          }
        }
      });
    }
  }

  // The existing block solvers need complete class matrices on their local
  // rank. Exchange derived data in place, keeping spilled classes tiled.
  if (native_context && native_context->Size() > 1) {
    for (std::size_t c = 0; c < kClasses; ++c) {
      native_context->Sum(res_source[c].Span());
      if (!spilled[c]) {
        native_context->Sum(res_metric[c].Span());
        native_context->Sum(res_dyall[c].Span());
        continue;
      }
      const auto d = d_act[c];
      Buffer<T> slab;
      native_context->Validate([&] {
        slab = AllocateSolverBuffer<T>(allocator, ArrayMultiply(d, d));
      });
      const NDArray<T, 2> tile(slab.Span(), {d, d});
      for (const auto section : {"metric", "dyall"}) {
        const auto name = NEVPT2BlockDatasetName(section, c);
        for (std::size_t b = 0; b < n_m; ++b) {
          for (std::size_t k = 0; k < n_m; ++k) {
            const bool diagonal =
                diagonal_only && std::string_view(section) == "dyall";
            if (diagonal && b != k) {
              continue;
            }
            const std::array offset{b * d, diagonal ? 0UZ : k * d};
            native_context->Sum(slab.Span(), [&] {
              auto data = file.Open<T, 2>(name.data());
              data.ReadBlockInto(offset, tile, io);
            });
            CollectivePhase(native_context, [&] {
              auto data = file.Open<T, 2>(name.data());
              data.WriteBlock(offset, tile.AsConst(), io);
            });
          }
        }
      }
    }
  }
}

// Budgeted HDF5 out-of-core FIC / MS-FIC NEVPT2 driver:
//   - Streams ONE (b, k) RDM pair at a time, writing large class [d, d] metric
//     & Dyall tiles directly to rank-local HDF5 via ScratchSession + IOPlan
//     (never materializing full [Md, Md] matrices in RAM for spilled classes!).
//   - Restores F_D tile-by-tile in bounded O(n_m * d^2) RAM.
//   - Solves ONE symmetry block b at a time by reading only block b's submatrix
//     [mb, mb] from HDF5 row slabs, with full off-block symmetry audit.
//   - Deletes all temporary scratch HDF5 files on exit via ScratchSession RAII.
template <LapackScalar T>
NEVPT2Result<T> RunFICOrMSFICNEVPT2OutOfCore(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
    Allocator allocator, ExecutionContext* context,
    NEVPT2MPSResults<T> semi_internal = {}) {
  const Timer<> timer;
  constexpr std::size_t kClasses = ICClassCount<T>();
  const auto n_classes = ICClassCount<T>(plan.class_selection);
  const auto resolved = options.Resolve();
  const bool is_ss = (resolved.variant == NEVPT2Variant::kFIC);
  const bool is_msmr = (resolved.variant == NEVPT2Variant::kMSFICMSMR) || is_ss;
  const auto n_m = ref.n_states;
  const auto na = ints.dims.n_active;
  const std::size_t n_ranks =
      (context && context->Size() > 1) ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      (context && context->Size() > 1) ? as<std::size_t>(context->Rank()) : 0UZ;

  std::string_view scratch_root = options.scratch_dir;
  if (scratch_root.empty()) {
    if (const char* env_tmp = std::getenv("TMPDIR");
        env_tmp != nullptr && env_tmp[0] != '\0') {
      scratch_root = env_tmp;
    } else {
      scratch_root = "/tmp";
    }
  }

  NEVPT2Result<T> res;
  auto* native_context = ref.source ? context : nullptr;
  bool scratch_prepared = false;
  auto run_ooc_body = [&](ExecutionContext& local_ctx) {
    PmrResource pmr(allocator);
    const auto tuples_for = [&](std::size_t c) {
      return c < n_classes ? ICEnumerateExternalTuples<T>(c, ints.dims, eps_i,
                                                          eps_e, &pmr)
                           : std::pmr::vector<ICExternalTuple>(&pmr);
    };
    const auto all_tuples =
        [&]<std::size_t... classes>(std::index_sequence<classes...>) {
          return std::array{tuples_for(classes)...};
        }(std::make_index_sequence<kClasses>{});

    auto active_h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        T v = ref.h_ref.Span()[i * n_m + j];
        if (i == j) {
          v -= ints.e_closed;
        }
        active_h_ref.Span()[i * n_m + j] = v;
      }
    }

    // Decide which classes spill to HDF5 vs stay resident.
    std::array<std::size_t, kClasses> d_act{};
    std::array<std::size_t, kClasses> n_tuples{};
    std::array<bool, kClasses> spilled{};
    std::array<Buffer<T>, kClasses> res_metric;
    std::array<Buffer<T>, kClasses> res_dyall;
    std::array<Buffer<T>, kClasses> res_source;
    std::size_t max_d = 1;
    std::size_t max_md = 1;
    for (std::size_t c = 0; c < n_classes; ++c) {
      d_act[c] = ICClassActiveDim<T>(c, na);
      n_tuples[c] = all_tuples[c].size();
      const auto md = n_m * d_act[c];
      max_d = std::max(max_d, d_act[c]);
      max_md = std::max(max_md, md);
      const std::size_t mat_bytes = md * md * sizeof(T);
      spilled[c] = (md > 0) && (mat_bytes > plan.spill_threshold_bytes);
      if (md > 0 && !spilled[c]) {
        res_metric[c] = AllocateSolverBuffer<T>(allocator, md * md);
        res_dyall[c] = AllocateSolverBuffer<T>(allocator, md * md);
        std::ranges::fill(res_metric[c].Span(), T{});
        std::ranges::fill(res_dyall[c].Span(), T{});
      }
      if (md > 0 && n_tuples[c] > 0) {
        res_source[c] =
            AllocateSolverBuffer<T>(allocator, n_tuples[c] * md * n_m);
        std::ranges::fill(res_source[c].Span(), T{});
      }
    }

    const std::size_t tile_wire_bytes =
        std::max<std::size_t>(4UZ << 20, 4 * max_d * max_d * sizeof(T));
    const std::size_t slab_wire_bytes =
        std::max<std::size_t>(tile_wire_bytes, 256UZ * max_md * sizeof(T));
    IOPlan<T, 2> io(allocator, slab_wire_bytes);

    std::array<char, 32> run_key_buf{};
    const auto rk_res = msg::format_to_n(
        run_key_buf.data(), run_key_buf.size() - 1, "nevpt2_ooc_r{}", my_rank);
    *rk_res.out = '\0';
    const auto rk_len = as<std::size_t>(rk_res.out - run_key_buf.data());
    ScratchSession scratch(local_ctx, allocator, scratch_root,
                           std::string_view(run_key_buf.data(), rk_len),
                           "blocks",
                           ScratchPolicy{.scope = StorageScope::kRankLocal,
                                         .retention = ScratchRetention::kDelete,
                                         .max_files = 4});
    const auto fid = scratch.Register("active_blocks");
    const HdfCacheLimits h5_limits{.chunk_bytes = 4UZ << 20,
                                   .metadata_bytes = 2UZ << 20,
                                   .sieve_bytes = 2UZ << 20};

    std::array<double, kClasses> cls_metric_herm{};
    std::array<double, kClasses> cls_rest_defect{};

    {
      auto file =
          scratch.Open(fid, HdfFileMode::kCreateExclusive, 1, h5_limits);
      for (std::size_t c = 0; c < n_classes; ++c) {
        if (!spilled[c]) {
          continue;
        }
        const auto md = n_m * d_act[c];
        const HdfDatasetSpec<2> spec{.shape = {md, md},
                                     .layout = HdfLayout::kContiguous};
        const auto mn = NEVPT2BlockDatasetName("metric", c);
        const auto dn = NEVPT2BlockDatasetName("dyall", c);
        (void)file.Create<T, 2>(mn.data(), spec);
        (void)file.Create<T, 2>(dn.data(), spec);
      }

      // Match the same preflight on a rank that could not create its scratch.
      if (native_context) {
        scratch_prepared = true;
        native_context->Require(true);
      }
      const auto stream = [&]<ICClassSelection selection> {
        NEVPT2StreamActiveBlocks<T, selection>(
            file, io, allocator, ints, ref, options, plan, all_tuples, d_act,
            spilled, res_metric, res_dyall, res_source, res.profile,
            native_context);
      };
      if (plan.class_selection == ICClassSelection::kAll) {
        stream.template operator()<ICClassSelection::kAll>();
      } else {
        stream.template operator()<ICClassSelection::kWithoutSemiInternal>();
      }

      NEVPT2RestoreActiveBlocks<T>(
          file, io, allocator, n_m, active_h_ref.Span(), d_act, spilled,
          res_metric, res_dyall, cls_metric_herm, cls_rest_defect, res.profile);

      // 3. Solve each class one symmetry block at a time (reading only [mb, mb]
      // from HDF5 row slabs for spilled classes — never allocating [Md, Md]!).
      auto r_rot = AllocateSolverBuffer<T>(allocator, n_m * n_m);
      auto e_shifted = AllocateSolverBuffer<double>(allocator, n_m);
      const auto [href_scale, e_origin] = NEVPT2DiagonalizeActiveReference<T>(
          active_h_ref.Span(), r_rot.Span(), e_shifted.Span(),
          is_msmr && options.metric.refine_gram, allocator);

      auto y_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
      auto n_total = AllocateSolverBuffer<T>(allocator, n_m * n_m);
      std::ranges::fill(y_total.Span(), T{});
      std::ranges::fill(n_total.Span(), T{});

      res.variant = resolved.variant;
      res.method = resolved.method;
      res.contraction = resolved.contraction;
      res.ms_contraction = resolved.ms_contraction;
      res.qd_type = resolved.qd_type;
      res.sc_basis = options.sc_basis;
      res.n_states = n_m;
      res.ensemble_size = ref.ensemble_size > 0 ? ref.ensemble_size : n_m;
      res.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_m);
      for (std::size_t i = 0; i < n_m; ++i) {
        res.model_root_ids.Span()[i] = (ref.model_root_ids.Size() == n_m)
                                           ? ref.model_root_ids.Span()[i]
                                           : i;
      }
      for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
        res.sector_heff[s] = AllocateSolverBuffer<T>(allocator, n_m * n_m);
        std::ranges::fill(res.sector_heff[s].Span(), T{});
      }
      res.class_report_count = n_classes;
      const NDArray<const T, 2> r_view(r_rot.Span(), {n_m, n_m});
      const bool sym_ready =
          options.use_symmetry && ref.has_state_symmetry &&
          ref.state_irreps.Size() == n_m && ints.symmetry.IsNontrivial() &&
          ints.symmetry.mo_irreps.Size() == ints.dims.Total();

      for (std::size_t c = 0; c < n_classes; ++c) {
        const auto d = d_act[c];
        const auto md = n_m * d;
        const auto& tuples = all_tuples[c];
        auto& rep = res.class_reports[c];
        rep.sector = ICClassSector<T>(c);
        rep.name = ICClassName<T>(c);
        rep.raw_active_dim = md;
        rep.n_tuples = tuples.size();
        rep.metric_herm_defect = cls_metric_herm[c];
        rep.dyall_restoration_defect = cls_rest_defect[c];
        if (md == 0 || tuples.empty()) {
          res_metric[c] = {};
          res_dyall[c] = {};
          res_source[c] = {};
          continue;
        }
        const double rest_limit = 1e-6 * std::max(1.0, href_scale);
        ArrayRequire(std::isfinite(rep.dyall_restoration_defect) &&
                         rep.dyall_restoration_defect <= rest_limit,
                     ArrayErrorCode::kNumeric);

        // Partition basis into exact symmetry blocks (zero [Md, Md] RAM!).
        std::array<std::pmr::vector<std::size_t>, 8> blk_rows{
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr),
            std::pmr::vector<std::size_t>(&pmr)};
        std::array<std::uint8_t, 8> blk_irrep{};
        std::size_t n_blocks = 1;
        bool use_sym_blocks = false;
        std::pmr::vector<std::uint8_t> tuple_ext_ir(&pmr);
        Buffer<std::uint8_t> row_ir;
        if (sym_ready && md > 1) {
          const auto& sym = ints.symmetry;
          auto act_ir = AllocateSolverBuffer<std::uint8_t>(allocator, d);
          ICActiveOperatorIrrepsInto<T>(c, sym.ActiveIrreps(ints.dims), sym,
                                        act_ir.Span());
          row_ir = AllocateSolverBuffer<std::uint8_t>(allocator, md);
          std::array<std::size_t, 8> counts{};
          for (std::size_t k = 0; k < n_m; ++k) {
            const auto sk = ref.state_irreps.Span()[k];
            for (std::size_t mu = 0; mu < d; ++mu) {
              const auto g = sym.Multiply(act_ir.Span()[mu], sk);
              row_ir.Span()[k * d + mu] = g;
              ++counts[g];
            }
          }
          std::size_t nb = 0;
          std::array<std::size_t, 8> ir_to_blk{};
          ir_to_blk.fill(8UZ);
          for (std::uint8_t g = 0; g < sym.irrep_count; ++g) {
            if (counts[g] > 0) {
              ir_to_blk[g] = nb;
              blk_irrep[nb] = g;
              blk_rows[nb].reserve(counts[g]);
              ++nb;
            }
          }
          if (nb > 1) {
            for (std::size_t i = 0; i < md; ++i) {
              blk_rows[ir_to_blk[row_ir.Span()[i]]].push_back(i);
            }
            n_blocks = nb;
            use_sym_blocks = true;
            tuple_ext_ir.resize(tuples.size());
            const auto inact_ir = sym.InactiveIrreps(ints.dims);
            const auto ext_ir = sym.ExternalIrreps(ints.dims);
            for (std::size_t t = 0; t < tuples.size(); ++t) {
              tuple_ext_ir[t] =
                  ICExternalTupleIrrep<T>(c, tuples[t], inact_ir, ext_ir, sym);
            }
          }
        }
        if (!use_sym_blocks) {
          n_blocks = 1;
          blk_irrep[0] = 0;
          blk_rows[0].resize(md);
          for (std::size_t i = 0; i < md; ++i) {
            blk_rows[0][i] = i;
          }
        }
        rep.n_blocks = n_blocks;
        const bool block_dist = (n_ranks > 1 && n_blocks >= n_ranks);
        const std::size_t t_start = block_dist ? 0UZ : my_rank;
        const std::size_t t_step = block_dist ? 1UZ : n_ranks;

        // Helper: gather [mb, mb] submatrix of metric & dyall for block b
        // from either HDF5 (spilled) or resident buffer (in-core), auditing
        // off-block norms on spilled reads when symmetry blocking is active.
        auto load_block_sf = [&](std::span<const std::size_t> rows,
                                 std::uint8_t ir_b, Buffer<T>& s_b,
                                 Buffer<T>& f_b) {
          const auto mb = rows.size();
          s_b = AllocateSolverBuffer<T>(allocator, mb * mb);
          f_b = AllocateSolverBuffer<T>(allocator, mb * mb);
          if (!spilled[c]) {
            const auto* ss = res_metric[c].Span().data();
            const auto* fs = res_dyall[c].Span().data();
            for (std::size_t i = 0; i < mb; ++i) {
              const auto ri = rows[i];
              for (std::size_t j = 0; j < mb; ++j) {
                const auto rj = rows[j];
                s_b.Span()[i * mb + j] = ss[ri * md + rj];
                f_b.Span()[i * mb + j] = fs[ri * md + rj];
              }
            }
            return;
          }
          const auto mn = NEVPT2BlockDatasetName("metric", c);
          const auto dn = NEVPT2BlockDatasetName("dyall", c);
          auto m_ds = file.Open<T, 2>(mn.data());
          auto d_ds = file.Open<T, 2>(dn.data());
          constexpr std::size_t kSlabRows = 64;
          auto m_slab = AllocateSolverBuffer<T>(allocator, kSlabRows * md);
          auto d_slab = AllocateSolverBuffer<T>(allocator, kSlabRows * md);
          double s_scale = 0.0, s_off = 0.0, f_scale = 0.0, f_off = 0.0;
          std::size_t row_pos = 0;
          for (std::size_t r0 = 0; r0 < md && row_pos < mb; r0 += kSlabRows) {
            const auto nr = std::min(kSlabRows, md - r0);
            if (rows[row_pos] >= r0 + nr) {
              continue;
            }
            m_ds.ReadBlockInto({r0, 0}, NDArray<T, 2>(m_slab.Span(), {nr, md}),
                               io);
            d_ds.ReadBlockInto({r0, 0}, NDArray<T, 2>(d_slab.Span(), {nr, md}),
                               io);
            while (row_pos < mb && rows[row_pos] < r0 + nr) {
              const auto local_r = rows[row_pos] - r0;
              const auto* mr = m_slab.Span().data() + local_r * md;
              const auto* dr = d_slab.Span().data() + local_r * md;
              if (use_sym_blocks) {
                for (std::size_t j = 0; j < md; ++j) {
                  const double sm = std::abs(mr[j]);
                  const double fm = std::abs(dr[j]);
                  s_scale = std::max(s_scale, sm);
                  f_scale = std::max(f_scale, fm);
                  if (row_ir.Span()[j] != ir_b) {
                    s_off = std::max(s_off, sm);
                    f_off = std::max(f_off, fm);
                  }
                }
              }
              for (std::size_t j = 0; j < mb; ++j) {
                const auto cj = rows[j];
                s_b.Span()[row_pos * mb + j] = mr[cj];
                f_b.Span()[row_pos * mb + j] = dr[cj];
              }
              ++row_pos;
            }
          }
          if (use_sym_blocks) {
            ArrayRequire(s_off <= 1e-8 * std::max(1.0, s_scale) &&
                             f_off <= 1e-8 * std::max(1.0, f_scale),
                         ArrayErrorCode::kNumeric);
          }
        };

        auto y_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
        auto n_cls = AllocateSolverBuffer<T>(allocator, n_m * n_m);
        std::ranges::fill(y_cls.Span(), T{});
        std::ranges::fill(n_cls.Span(), T{});
        bool has_den = false;
        double min_den = std::numeric_limits<double>::infinity();
        double min_abs_den = std::numeric_limits<double>::infinity();
        double max_res = 0.0, max_null = 0.0;
        double min_ret_all = std::numeric_limits<double>::infinity();
        rep.kept_active_dim = 0;

        for (std::size_t b = 0; b < n_blocks; ++b) {
          if (block_dist && (b % n_ranks) != my_rank) {
            continue;
          }
          const auto& rows = blk_rows[b];
          const auto mb = rows.size();
          if (mb == 0) {
            continue;
          }
          const auto ir_b = blk_irrep[b];

          Buffer<T> s_b_buf, f_b_buf;
          load_block_sf(rows, ir_b, s_b_buf, f_b_buf);

          if (is_msmr) {
            for (std::size_t i = 0; i < mb * mb; ++i) {
              f_b_buf.Span()[i] -= T(e_origin) * s_b_buf.Span()[i];
            }
            const Timer<> t_met;
            const auto metric_sp = ICMetricSpace<T>::Build(
                NDArray<const T, 2>(s_b_buf.Span(), {mb, mb}), allocator,
                allocator, options.metric);
            res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
            s_b_buf = {};
            const auto& mdg = metric_sp.Diagnostics();
            const auto r = metric_sp.KeptDimension();
            rep.kept_active_dim += r;
            if (r > 0) {
              min_ret_all = std::min(min_ret_all, mdg.smallest_kept_eigenvalue);
            }
            rep.max_eigenvalue =
                std::max(rep.max_eigenvalue, mdg.max_eigenvalue);
            rep.condition_number =
                std::max(rep.condition_number, mdg.condition_number);
            rep.gram_error_before = std::max(rep.gram_error_before,
                                             mdg.gram_error_before_refinement);
            rep.gram_error_after =
                std::max(rep.gram_error_after, mdg.orthonormality_defect);
            rep.estimated_precision_floor = std::max(
                rep.estimated_precision_floor, mdg.estimated_precision_floor);
            if (r == 0) {
              continue;
            }
            const auto x_view = metric_sp.Transform();
            auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r * r);
            NDArray<T, 2> f_orth(f_orth_buf.Span(), {r, r});
            if (mdg.refinement_steps > 0) {
              ICMetricExtendedCongruenceInto<T>(
                  x_view, NDArray<const T, 2>(f_b_buf.Span(), {mb, mb}), x_view,
                  f_orth, allocator);
            } else {
              auto fx = AllocateSolverBuffer<T>(allocator, mb * r);
              MatmulInto(NDArray<const T, 2>(f_b_buf.Span(), {mb, mb}), x_view,
                         NDArray<T, 2>(fx.Span(), {mb, r}));
              MatmulInto(x_view.Adjoint(),
                         NDArray<const T, 2>(fx.Span(), {mb, r}), f_orth);
            }
            f_b_buf = {};
            auto f_sym = AllocateSolverBuffer<T>(allocator, r * r);
            for (std::size_t i = 0; i < r; ++i) {
              for (std::size_t j = 0; j < r; ++j) {
                f_sym.Span()[i * r + j] =
                    T{0.5} *
                    (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));
              }
            }
            auto spec = AllocateSolverBuffer<double>(allocator, r);
            auto z_buf = AllocateSolverBuffer<T>(allocator, r * r);
            {
              const Timer<> t_deigh;
              const auto ws = EighWorkspace<T>(r);
              auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
              auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
              auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
              const int info = EighInto(
                  NDArray<const T, 2>(f_sym.Span(), {r, r}),
                  NDArray<double, 1>(spec.Span(), {r}),
                  NDArray<T, 2>(z_buf.Span(), {r, r}),
                  LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
              ArrayRequire(info == 0, ArrayErrorCode::kBackend);
              res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
            }
            f_sym = {};
            const NDArray<const T, 2> z_view(z_buf.Span(), {r, r});
            const Timer<> t_slv;
            auto v_sub = AllocateSolverBuffer<T>(allocator, mb * n_m);
            auto xtb = AllocateSolverBuffer<T>(allocator, r * n_m);
            auto rhs_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
            auto ztrhs = AllocateSolverBuffer<T>(allocator, r * n_m);
            auto resp_rot = AllocateSolverBuffer<T>(allocator, r * n_m);
            auto y_orth = AllocateSolverBuffer<T>(allocator, r * n_m);
            auto resid = AllocateSolverBuffer<T>(allocator, r * n_m);
            for (std::size_t t = t_start; t < tuples.size(); t += t_step) {
              if (use_sym_blocks) {
                const auto dual_ext = ints.symmetry.Dual(tuple_ext_ir[t]);
                bool any_col = false;
                for (std::size_t k = 0; k < n_m; ++k) {
                  if (ints.symmetry.Multiply(
                          dual_ext, ref.state_irreps.Span()[k]) == ir_b) {
                    any_col = true;
                    break;
                  }
                }
                if (!any_col) {
                  continue;
                }
              }
              const auto* vs = res_source[c].Span().data() + t * md * n_m;
              for (std::size_t i = 0; i < mb; ++i) {
                std::copy_n(vs + rows[i] * n_m, n_m,
                            v_sub.Span().data() + i * n_m);
              }
              const NDArray<const T, 2> v_src(v_sub.Span(), {mb, n_m});
              max_null = std::max(
                  max_null, metric_sp.CheckNullSpaceRhs(
                                v_src, options.metric.null_rhs_tolerance));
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
                  ArrayRequire(std::isfinite(den) &&
                                   std::abs(den) >
                                       options.singular_denominator_tolerance,
                               ArrayErrorCode::kNumeric);
                  has_den = true;
                  min_den = std::min(min_den, den);
                  min_abs_den = std::min(min_abs_den, std::abs(den));
                  ztrhs.Span()[p * n_m + k] =
                      -ztrhs.Span()[p * n_m + k] / T(den);
                }
              }
              MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r, n_m}),
                         NDArray<T, 2>(resp_rot.Span(), {r, n_m}));
              MatmulInto(NDArray<const T, 2>(resp_rot.Span(), {r, n_m}),
                         r_view.Adjoint(),
                         NDArray<T, 2>(y_orth.Span(), {r, n_m}));
              MatmulInto(f_orth.AsConst(),
                         NDArray<const T, 2>(resp_rot.Span(), {r, n_m}),
                         NDArray<T, 2>(resid.Span(), {r, n_m}));
              double res_sq = 0.0, rhs_sq = 0.0;
              for (std::size_t p = 0; p < r; ++p) {
                for (std::size_t k = 0; k < n_m; ++k) {
                  const auto idx = p * n_m + k;
                  const T rv =
                      resid.Span()[idx] +
                      T(gap - e_shifted.Span()[k]) * resp_rot.Span()[idx] +
                      rhs_rot.Span()[idx];
                  res_sq += std::norm(rv);
                  rhs_sq += std::norm(rhs_rot.Span()[idx]);
                }
              }
              max_res =
                  std::max(max_res, rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq)
                                                 : std::sqrt(res_sq));
              MatmulInto(NDArray<const T, 2>(xtb.Span(), {r, n_m}).Adjoint(),
                         NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                         NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1},
                         T{1});
              MatmulInto(NDArray<const T, 2>(y_orth.Span(), {r, n_m}).Adjoint(),
                         NDArray<const T, 2>(y_orth.Span(), {r, n_m}),
                         NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1},
                         T{1});
            }
            res.profile.solve_seconds += t_slv.Elapsed().wall;
          } else {
            // SS-SR on block b using already-loaded s_b_buf & f_b_buf.
            std::pmr::vector<std::size_t> state_beg(n_m + 1, 0UZ, &pmr);
            for (std::size_t pos = 0; pos < mb; ++pos) {
              ++state_beg[rows[pos] / d + 1];
            }
            for (std::size_t k = 0; k < n_m; ++k) {
              state_beg[k + 1] += state_beg[k];
            }
            const NDArray<const T, 2> s_blk(s_b_buf.Span(), {mb, mb});
            const NDArray<const T, 2> f_blk(f_b_buf.Span(), {mb, mb});
            std::pmr::vector<ICMetricSpace<T>> spaces(&pmr);
            spaces.reserve(n_m);
            std::pmr::vector<std::size_t> offsets(n_m + 1, 0UZ, &pmr);
            for (std::size_t k = 0; k < n_m; ++k) {
              const auto kb = state_beg[k];
              const auto dk = state_beg[k + 1] - kb;
              const Timer<> t_met;
              if (dk == 0) {
                spaces.emplace_back();
              } else {
                auto s_kk = AllocateSolverBuffer<T>(allocator, dk * dk);
                for (std::size_t a = 0; a < dk; ++a) {
                  for (std::size_t q = 0; q < dk; ++q) {
                    s_kk.Span()[a * dk + q] = s_blk.At({kb + a, kb + q});
                  }
                }
                spaces.push_back(ICMetricSpace<T>::Build(
                    NDArray<const T, 2>(s_kk.Span(), {dk, dk}), allocator,
                    allocator, options.metric));
              }
              res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
              const auto& mdg = spaces.back().Diagnostics();
              if (spaces.back().KeptDimension() > 0) {
                min_ret_all =
                    std::min(min_ret_all, mdg.smallest_kept_eigenvalue);
              }
              rep.max_eigenvalue =
                  std::max(rep.max_eigenvalue, mdg.max_eigenvalue);
              rep.condition_number =
                  std::max(rep.condition_number, mdg.condition_number);
              rep.gram_error_before = std::max(
                  rep.gram_error_before, mdg.gram_error_before_refinement);
              rep.gram_error_after =
                  std::max(rep.gram_error_after, mdg.orthonormality_defect);
              rep.estimated_precision_floor = std::max(
                  rep.estimated_precision_floor, mdg.estimated_precision_floor);
              offsets[k + 1] = offsets[k] + spaces.back().KeptDimension();
            }
            const auto r_tot = offsets[n_m];
            rep.kept_active_dim += r_tot;
            if (r_tot == 0) {
              continue;
            }
            auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
            std::ranges::fill(f_orth_buf.Span(), T{});
            NDArray<T, 2> f_orth(f_orth_buf.Span(), {r_tot, r_tot});
            for (std::size_t k = 0; k < n_m; ++k) {
              const auto rk = spaces[k].KeptDimension();
              if (rk == 0) {
                continue;
              }
              const auto kb = state_beg[k];
              const auto dk = state_beg[k + 1] - kb;
              const auto xk = spaces[k].Transform();
              const T h_kk = active_h_ref.Span()[k * n_m + k];
              auto blk_tmp = AllocateSolverBuffer<T>(allocator, dk * dk);
              for (std::size_t a = 0; a < dk; ++a) {
                for (std::size_t q = 0; q < dk; ++q) {
                  blk_tmp.Span()[a * dk + q] =
                      f_blk.At({kb + a, kb + q}) -
                      h_kk * s_blk.At({kb + a, kb + q});
                }
              }
              auto f_kk = AllocateSolverBuffer<T>(allocator, rk * rk);
              if (spaces[k].Diagnostics().refinement_steps > 0) {
                ICMetricExtendedCongruenceInto<T>(
                    xk, NDArray<const T, 2>(blk_tmp.Span(), {dk, dk}), xk,
                    NDArray<T, 2>(f_kk.Span(), {rk, rk}), allocator);
              } else {
                auto fx = AllocateSolverBuffer<T>(allocator, dk * rk);
                MatmulInto(NDArray<const T, 2>(blk_tmp.Span(), {dk, dk}), xk,
                           NDArray<T, 2>(fx.Span(), {dk, rk}));
                MatmulInto(xk.Adjoint(),
                           NDArray<const T, 2>(fx.Span(), {dk, rk}),
                           NDArray<T, 2>(f_kk.Span(), {rk, rk}));
              }
              for (std::size_t a = 0; a < rk; ++a) {
                for (std::size_t q = 0; q < rk; ++q) {
                  f_orth.At({offsets[k] + a, offsets[k] + q}) =
                      f_kk.Span()[a * rk + q];
                }
              }
              for (std::size_t j = 0; j < n_m; ++j) {
                if (j == k) {
                  continue;
                }
                const auto rj = spaces[j].KeptDimension();
                const T h_jk = active_h_ref.Span()[j * n_m + k];
                if (rj == 0 || std::abs(h_jk) == 0.0) {
                  continue;
                }
                const auto jb = state_beg[j];
                const auto dj = state_beg[j + 1] - jb;
                const auto xj = spaces[j].Transform();
                auto s_kj = AllocateSolverBuffer<T>(allocator, dk * dj);
                for (std::size_t a = 0; a < dk; ++a) {
                  for (std::size_t q = 0; q < dj; ++q) {
                    s_kj.Span()[a * dj + q] = s_blk.At({kb + a, jb + q});
                  }
                }
                auto c_kj = AllocateSolverBuffer<T>(allocator, rk * rj);
                if (spaces[k].Diagnostics().refinement_steps > 0 ||
                    spaces[j].Diagnostics().refinement_steps > 0) {
                  ICMetricExtendedCongruenceInto<T>(
                      xk, NDArray<const T, 2>(s_kj.Span(), {dk, dj}), xj,
                      NDArray<T, 2>(c_kj.Span(), {rk, rj}), allocator);
                } else {
                  auto sx = AllocateSolverBuffer<T>(allocator, dk * rj);
                  MatmulInto(NDArray<const T, 2>(s_kj.Span(), {dk, dj}), xj,
                             NDArray<T, 2>(sx.Span(), {dk, rj}));
                  MatmulInto(xk.Adjoint(),
                             NDArray<const T, 2>(sx.Span(), {dk, rj}),
                             NDArray<T, 2>(c_kj.Span(), {rk, rj}));
                }
                for (std::size_t a = 0; a < rk; ++a) {
                  for (std::size_t q = 0; q < rj; ++q) {
                    f_orth.At({offsets[k] + a, offsets[j] + q}) -=
                        h_jk * c_kj.Span()[a * rj + q];
                  }
                }
              }
            }
            f_b_buf = {};
            auto f_sym = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
            for (std::size_t i = 0; i < r_tot; ++i) {
              for (std::size_t j = 0; j < r_tot; ++j) {
                f_sym.Span()[i * r_tot + j] =
                    T{0.5} *
                    (f_orth.At({i, j}) + ArrayConjugate(f_orth.At({j, i})));
              }
            }
            auto spec = AllocateSolverBuffer<double>(allocator, r_tot);
            auto z_buf = AllocateSolverBuffer<T>(allocator, r_tot * r_tot);
            {
              const Timer<> t_deigh;
              const auto ws = EighWorkspace<T>(r_tot);
              auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
              auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
              auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
              const int info = EighInto(
                  NDArray<const T, 2>(f_sym.Span(), {r_tot, r_tot}),
                  NDArray<double, 1>(spec.Span(), {r_tot}),
                  NDArray<T, 2>(z_buf.Span(), {r_tot, r_tot}),
                  LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
              ArrayRequire(info == 0, ArrayErrorCode::kBackend);
              res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
            }
            f_sym = {};
            const NDArray<const T, 2> z_view(z_buf.Span(), {r_tot, r_tot});
            const Timer<> t_slv;
            auto v_sub = AllocateSolverBuffer<T>(allocator, mb * n_m);
            auto rhs_vec = AllocateSolverBuffer<T>(allocator, r_tot);
            auto ztrhs = AllocateSolverBuffer<T>(allocator, r_tot);
            auto resp = AllocateSolverBuffer<T>(allocator, r_tot);
            auto fres = AllocateSolverBuffer<T>(allocator, r_tot);
            auto t_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
            auto st_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
            for (std::size_t t = t_start; t < tuples.size(); t += t_step) {
              if (use_sym_blocks) {
                const auto dual_ext = ints.symmetry.Dual(tuple_ext_ir[t]);
                bool any_col = false;
                for (std::size_t k = 0; k < n_m; ++k) {
                  if (ints.symmetry.Multiply(
                          dual_ext, ref.state_irreps.Span()[k]) == ir_b) {
                    any_col = true;
                    break;
                  }
                }
                if (!any_col) {
                  continue;
                }
              }
              const auto* vs = res_source[c].Span().data() + t * md * n_m;
              for (std::size_t i = 0; i < mb; ++i) {
                std::copy_n(vs + rows[i] * n_m, n_m,
                            v_sub.Span().data() + i * n_m);
              }
              const NDArray<const T, 2> v_src(v_sub.Span(), {mb, n_m});
              double null_sq = 0.0;
              for (std::size_t k = 0; k < n_m; ++k) {
                const auto kb = state_beg[k];
                const auto dk = state_beg[k + 1] - kb;
                if (dk == 0) {
                  continue;
                }
                auto v_col = AllocateSolverBuffer<T>(allocator, dk);
                for (std::size_t a = 0; a < dk; ++a) {
                  v_col.Span()[a] = v_src.At({kb + a, k});
                }
                const double nk = spaces[k].CheckNullSpaceRhs(
                    NDArray<const T, 2>(v_col.Span(), {dk, 1}),
                    options.metric.null_rhs_tolerance);
                null_sq += nk * nk;
                const auto rk = spaces[k].KeptDimension();
                if (rk > 0) {
                  MatmulInto(
                      spaces[k].Transform().Adjoint(),
                      NDArray<const T, 2>(v_col.Span(), {dk, 1}),
                      NDArray<T, 2>(rhs_vec.Span().subspan(offsets[k], rk),
                                    {rk, 1}));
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
                has_den = true;
                min_den = std::min(min_den, den);
                min_abs_den = std::min(min_abs_den, std::abs(den));
                ztrhs.Span()[p] = -ztrhs.Span()[p] / T(den);
              }
              MatmulInto(z_view, NDArray<const T, 2>(ztrhs.Span(), {r_tot, 1}),
                         NDArray<T, 2>(resp.Span(), {r_tot, 1}));
              MatmulInto(f_orth.AsConst(),
                         NDArray<const T, 2>(resp.Span(), {r_tot, 1}),
                         NDArray<T, 2>(fres.Span(), {r_tot, 1}));
              double res_sq = 0.0, rhs_sq = 0.0;
              for (std::size_t i = 0; i < r_tot; ++i) {
                const T acc = fres.Span()[i] + T(gap) * resp.Span()[i] +
                              rhs_vec.Span()[i];
                res_sq += std::norm(acc);
                rhs_sq += std::norm(rhs_vec.Span()[i]);
              }
              max_res =
                  std::max(max_res, rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq)
                                                 : std::sqrt(res_sq));
              std::ranges::fill(t_blk.Span(), T{});
              for (std::size_t k = 0; k < n_m; ++k) {
                const auto rk = spaces[k].KeptDimension();
                if (rk == 0) {
                  continue;
                }
                const auto kb = state_beg[k];
                const auto dk = state_beg[k + 1] - kb;
                auto col_out = AllocateSolverBuffer<T>(allocator, dk);
                MatmulInto(spaces[k].Transform(),
                           NDArray<const T, 2>(
                               resp.Span().subspan(offsets[k], rk), {rk, 1}),
                           NDArray<T, 2>(col_out.Span(), {dk, 1}));
                for (std::size_t a = 0; a < dk; ++a) {
                  t_blk.Span()[(kb + a) * n_m + k] = col_out.Span()[a];
                }
              }
              const NDArray<const T, 2> t_view(t_blk.Span(), {mb, n_m});
              MatmulInto(v_src.Adjoint(), t_view,
                         NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1},
                         T{1});
              MatmulInto(s_blk, t_view,
                         NDArray<T, 2>(st_blk.Span(), {mb, n_m}));
              MatmulInto(t_view.Adjoint(),
                         NDArray<const T, 2>(st_blk.Span(), {mb, n_m}),
                         NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1},
                         T{1});
            }
            res.profile.solve_seconds += t_slv.Elapsed().wall;
          }
        }
        // Release class resident buffers immediately after solving class c!
        res_metric[c] = {};
        res_dyall[c] = {};
        res_source[c] = {};

        rep.min_retained_eigenvalue =
            std::isfinite(min_ret_all) ? min_ret_all : 0.0;
        if (n_ranks > 1) {
          if (block_dist) {
            rep.kept_active_dim = as<std::size_t>(
                std::llround(context->Sum(as<double>(rep.kept_active_dim))));
            const bool any_ret =
                context->MaxCount(std::isfinite(min_ret_all) ? 1UZ : 0UZ) > 0;
            const double g_min_ret = -context->Max(
                std::isfinite(min_ret_all) ? -min_ret_all : -1e300);
            rep.min_retained_eigenvalue = any_ret ? g_min_ret : 0.0;
            rep.max_eigenvalue = context->Max(rep.max_eigenvalue);
            rep.condition_number = context->Max(rep.condition_number);
            rep.gram_error_before = context->Max(rep.gram_error_before);
            rep.gram_error_after = context->Max(rep.gram_error_after);
            rep.estimated_precision_floor =
                context->Max(rep.estimated_precision_floor);
          }
          context->Sum(y_cls.Span());
          context->Sum(n_cls.Span());
          const bool any_den = context->MaxCount(has_den ? 1UZ : 0UZ) > 0;
          const double g_min = -context->Max(has_den ? -min_den : -1e300);
          const double g_abs = -context->Max(has_den ? -min_abs_den : -1e300);
          has_den = any_den;
          if (any_den) {
            min_den = g_min;
            min_abs_den = g_abs;
          }
          max_res = context->Max(max_res);
          max_null = context->Max(max_null);
        }
        const auto sec_id = as<std::size_t>(rep.sector);
        double cls_diag_sum = 0.0;
        for (std::size_t i = 0; i < n_m; ++i) {
          for (std::size_t j = 0; j < n_m; ++j) {
            const auto idx = i * n_m + j;
            y_total.Span()[idx] += y_cls.Span()[idx];
            n_total.Span()[idx] += n_cls.Span()[idx];
            const T d_ij =
                T{0.5} * (y_cls.Span()[idx] +
                          ArrayConjugate(y_cls.Span()[j * n_m + i])) -
                T(options.shift) * n_cls.Span()[idx];
            res.sector_heff[sec_id].Span()[idx] += d_ij;
            if (i == j) {
              cls_diag_sum += std::real(d_ij);
            }
          }
        }
        const double cls_e = cls_diag_sum / as<double>(n_m);
        rep.energy = cls_e;
        rep.min_denominator = has_den ? min_den : 0.0;
        rep.min_abs_denominator = has_den ? min_abs_den : 0.0;
        rep.max_residual = max_res;
        rep.max_null_rhs = max_null;
        res.sector_energies[sec_id] += cls_e;
      }

      NEVPT2AccumulateSemiInternal<T>(res, std::move(semi_internal), options,
                                      y_total.Span(), n_total.Span());
      NEVPT2FinalizeFIC<T>(res, ref.h_ref.Span(), y_total.Span(),
                           n_total.Span(), options, allocator);
    }  // ScratchFile closes cleanly before scratch.Finish(true)!

    const auto io_stats = io.Stats();
    res.profile.spill_bytes_written = as<std::size_t>(io_stats.written_bytes);
    res.profile.spill_bytes_read = as<std::size_t>(io_stats.read_bytes);
    res.profile.io_seconds = io_stats.io_seconds;
    res.profile.rdm_layout_used = plan.rdm_layout;
    res.profile.storage_used = NEVPT2Storage::kOutOfCore;
    scratch.Finish(true);
  };

  if (context != nullptr) {
    auto local_ctx = context->Local();
    try {
      CollectivePhase(native_context, [&] {
        try {
          run_ooc_body(local_ctx);
        } catch (const ArrayError& error) {
          if (native_context && !scratch_prepared) {
            native_context->Require(false, error.Code());
          }
          throw;
        } catch (...) {
          if (native_context && !scratch_prepared) {
            native_context->Require(false, ArrayErrorCode::kBackend);
          }
          throw;
        }
      });
    } catch (...) {
      local_ctx.Close();
      throw;
    }
    local_ctx.Close();
  } else {
    Runtime owned_rt(RuntimeOptions{.use_mpi = false});
    ExecutionContext local_ctx(owned_rt);
    try {
      run_ooc_body(local_ctx);
    } catch (...) {
      local_ctx.Close();
      owned_rt.Shutdown();
      throw;
    }
    local_ctx.Close();
    owned_rt.Shutdown();
  }
  res.wall_seconds = timer.Elapsed().wall;
  res.profile.peak_rss_bytes = NEVPT2PeakRssBytes();
  return res;
}
#endif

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
  const auto resolved = options.Resolve();
  const bool is_ss = (resolved.variant == NEVPT2Variant::kFIC);
  NEVPT2RequireMPS(ref_in, options, context);

  const auto subset = NEVPT2ReferenceSubset(ints_in, ref_in, options, is_ss,
                                            allocator, context);
  const auto& ref = subset ? *subset : ref_in;
  ref.Validate(ints_in, /*require_eigenstates=*/false);
  const auto n_m = ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  const Timer<> t_semi;
  auto ints = ints_in.Clone(allocator);
  const auto state_density =
      is_ss && !external_sa_rdm1 && ref.has_immutable_sa_rdm1
          ? ref.ComputeRDM(0, 0, 1, allocator, context)
          : ICReferenceRDM<T>{};
  const auto fock_rdm1 = external_sa_rdm1.value_or(
      NDArray<const T, 2>(state_density.rdm1.Size() ? state_density.rdm1.Span()
                                                    : ref.sa_rdm1.Span(),
                          {na, na}));
  Buffer<double> eps_i, eps_e;
  ICPrepareFockAndOrbitals(ints, fock_rdm1, options.semicanonicalize, allocator,
                           eps_i, eps_e, context);
  const double semi_sec = t_semi.Elapsed().wall;

  std::size_t n_sym_blocks = 1;
  if (options.use_symmetry && ref.has_state_symmetry &&
      ints.symmetry.IsNontrivial()) {
    n_sym_blocks = ints.symmetry.is_double_group
                       ? std::max<std::size_t>(1, ints.symmetry.irrep_count / 2)
                       : as<std::size_t>(ints.symmetry.irrep_count);
  }
  const auto plan = NEVPT2EstimatePlan<T>(ints.dims, n_m, n_sym_blocks, options,
                                          context, options.ClassSelection());
  if (plan.selected_storage == NEVPT2Storage::kInCore) {
    ArrayRequire(plan.fits_in_core, ArrayErrorCode::kWorkspace);
  } else {
    ArrayRequire(HdfStorageAvailable() && ScratchFilesystemAvailable() &&
                     plan.fits_out_of_core,
                 ArrayErrorCode::kWorkspace);
  }
  auto semi_internal = NEVPT2SolveSemiInternal(
      ints, ref, eps_i.Span(), eps_e.Span(), options, context, allocator,
      std::min(options.workspace_limit, plan.effective_budget_bytes));
#if defined(AUTOQC_USE_HDF5)
  if (plan.selected_storage == NEVPT2Storage::kOutOfCore) {
    auto res = RunFICOrMSFICNEVPT2OutOfCore<T>(
        ints, ref, eps_i.Span(), eps_e.Span(), options, plan, allocator,
        context, std::move(semi_internal));
    res.profile.semicanonical_seconds = semi_sec;
    res.wall_seconds = timer.Elapsed().wall;
    return res;
  }
#endif

  const auto prepare = [&]<ICClassSelection selection> {
    ICPrepareFlags<selection> prep_flags;
    prep_flags.need_metric = true;
    prep_flags.need_dyall = true;
    prep_flags.need_active_fock = false;
    prep_flags.need_rhs = true;
    prep_flags.max_rdm_rank = plan.max_rdm_rank;
    prep_flags.rdm_layout = plan.rdm_layout;
    prep_flags.max_pair_workers = options.max_pair_workers;
    prep_flags.use_symmetry_blocking = options.use_symmetry;
    prep_flags.time_reversal = options.time_reversal;
    if (plan.effective_budget_bytes < (1UZ << 40)) {
      const std::size_t usable = (plan.effective_budget_bytes * 85) / 100;
      const std::size_t avail = (usable > plan.resident_bundle_bytes)
                                    ? (usable - plan.resident_bundle_bytes)
                                    : 0UZ;
      prep_flags.pair_parallel_budget_bytes = avail;
      prep_flags.operand_cache_bytes =
          options.operand_cache_bytes > 0
              ? options.operand_cache_bytes
              : std::min<std::size_t>(256UZ * 1024 * 1024, avail / 4);
    } else {
      prep_flags.operand_cache_bytes = options.operand_cache_bytes;
    }
    return ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(), eps_e.Span(),
                              allocator, context, options.workspace_limit);
  };
  const auto bundle =
      plan.class_selection == ICClassSelection::kAll
          ? prepare.template operator()<ICClassSelection::kAll>()
          : prepare
                .template operator()<ICClassSelection::kWithoutSemiInternal>();
  auto res = SolveFICOrMSFICFromPrepared<T>(ints, bundle, eps_i.Span(),
                                            eps_e.Span(), options, allocator,
                                            context, std::move(semi_internal));
  res.profile.AccumulatePrepare(bundle.profile);
  res.profile.semicanonical_seconds = semi_sec;
  res.profile.rdm_layout_used = plan.rdm_layout;
  res.profile.storage_used = NEVPT2Storage::kInCore;
  res.profile.peak_rss_bytes = NEVPT2PeakRssBytes();
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// Unified integral-level NEVPT2 entry point (scalar & spinor, all 6 modes).
template <LapackScalar T>
NEVPT2Result<T> RunNEVPT2(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  options.Validate();
  const auto resolved = options.Resolve();
  NEVPT2RequireMPS(ref, options, context);
  const auto requests_before =
      options.ClassSelection() == ICClassSelection::kAll
          ? 0UZ
          : ref.source->Profile().native_rank_requests[4];
  auto result = [&]() -> NEVPT2Result<T> {
    switch (resolved.variant) {
      case NEVPT2Variant::kSC:
      case NEVPT2Variant::kQDSCVanVleck:
      case NEVPT2Variant::kQDSCBloch:
        return RunSCOrQDSCNEVPT2<T>(ints, ref, options, allocator, context);
      case NEVPT2Variant::kFIC:
      case NEVPT2Variant::kMSFICSSSR:
      case NEVPT2Variant::kMSFICMSMR:
        return RunFICOrMSFICNEVPT2<T>(ints, ref, options, allocator, context,
                                      external_sa_rdm1);
    }
    throw ArrayError(ArrayErrorCode::kLayout);
  }();
  if (ref.source) {
    result.profile.native_rdm = ref.source->Profile();
    if (options.ClassSelection() != ICClassSelection::kAll) {
      result.native_rank4_requests =
          result.profile.native_rdm.native_rank_requests[4] - requests_before;
      ArrayRequire(result.native_rank4_requests == 0, ArrayErrorCode::kBackend);
    }
  }
  return result;
}

// Prepared SA-Fock MS-FIC / FIC handle retaining the accepted molecular frame,
// semicanonicalized integrals, and active metric/Dyall/source bundle so joint
// models, grouped subsets (keeping unchanged SA Fock), SS-SR/MS-MR, and level
// shifts share a single 1..4-RDM preparation.
template <LapackScalar T>
class NEVPT2Prepared {
 public:
  NEVPT2Prepared() = default;
  NEVPT2Prepared(const NEVPT2Prepared&) = delete;
  NEVPT2Prepared& operator=(const NEVPT2Prepared&) = delete;
  NEVPT2Prepared(NEVPT2Prepared&&) = default;
  NEVPT2Prepared& operator=(NEVPT2Prepared&&) = delete;
  ~NEVPT2Prepared() = default;

  NEVPT2Result<T> Run(ExecutionContext& context,
                      const NEVPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    const Timer<> timer;
    options.Validate();
    const auto resolved = options.Resolve();
    ArrayRequire(
        (mps_reference_ ? resolved.method == prepared_method_ &&
                              resolved.contraction == prepared_contraction_
                        : resolved.contraction == NEVPT2Contraction::kFIC) &&
            options.extra_frozen == extra_frozen_ &&
            options.semicanonicalize == semicanonicalize_ &&
            options.semi_internal_solver == semi_internal_solver_,
        ArrayErrorCode::kLayout);
    if (mps_reference_) {
      ArrayRequire(
          resolved.method != NEVPT2Method::kSS ||
              (model_subset.empty() && options.state_index == state_index_),
          ArrayErrorCode::kLayout);
      const auto& full_ref = *mps_reference_;
      NEVPT2RequireMPS(full_ref, options, &context);
      using Reservation = decltype(resource_owner_->ReserveExternalBytes(0));
      std::optional<Reservation> reservation;
      context.Validate([&] {
        reservation.emplace(
            resource_owner_->ReserveExternalBytes(native_reservation_bytes_));
      });
      const auto before = full_ref.source->Profile().native_rank_requests[4];
      auto usable = std::min(workspace_limit_, options.workspace_limit);
      if (options.memory_budget_bytes > 0) {
        usable = std::min(usable, options.memory_budget_bytes);
      }
      std::optional<ICReference<T>> sub_ref;
      if (!model_subset.empty()) {
        sub_ref.emplace(
            full_ref.Subset(model_subset, ints_, allocator_, &context));
      }
      const auto& ref = sub_ref ? *sub_ref : full_ref;
      if (resolved.contraction == NEVPT2Contraction::kSC) {
        auto effective = options;
        effective.workspace_limit = usable;
        effective.memory_budget_bytes = usable;
        auto result = RunNEVPT2<T>(ints_, ref, effective, allocator_, &context);
        result.resource_owner = resource_owner_;
        result.wall_seconds = timer.Elapsed().wall;
        return result;
      }
      auto effective = options;
      effective.memory_budget_bytes = usable;
      effective.workspace_limit = usable;
      auto plan = NEVPT2EstimatePlan<T>(ints_.dims, ref.n_states, 1, effective,
                                        &context, options.ClassSelection());
      const bool use_disk = !bundle_.n_model ||
                            plan.selected_storage == NEVPT2Storage::kOutOfCore;
      const auto response_workspace =
          bundle_.n_model ? NEVPT2NativeWorkspace(usable, bundle_) : usable;
      if (use_disk && bundle_.n_model) {
        // A Run that switches storage still owns the prepared resident bundle.
        effective.memory_budget_bytes = response_workspace;
        effective.workspace_limit = response_workspace;
        plan = NEVPT2EstimatePlan<T>(ints_.dims, ref.n_states, 1, effective,
                                     &context, options.ClassSelection());
      }
      context.Require(use_disk ? options.storage != NEVPT2Storage::kInCore &&
                                     plan.fits_out_of_core &&
                                     HdfStorageAvailable() &&
                                     ScratchFilesystemAvailable()
                               : plan.fits_in_core,
                      ArrayErrorCode::kWorkspace);
      auto correction = NEVPT2SolveSemiInternal(
          ints_, ref, eps_i_.Span(), eps_e_.Span(), effective, &context,
          allocator_, response_workspace);
      auto result = [&] {
#if defined(AUTOQC_USE_HDF5)
        if (use_disk) {
          auto disk_plan = plan;
          disk_plan.spill_threshold_bytes = 0;
          return RunFICOrMSFICNEVPT2OutOfCore<T>(
              ints_, ref, eps_i_.Span(), eps_e_.Span(), effective, disk_plan,
              allocator_, &context, std::move(correction));
        }
#endif
        std::optional<ICPreparedBundle<T>> subset;
        if (!model_subset.empty()) {
          subset.emplace(
              ICSubsetPreparedBundle<T>(bundle_, model_subset, allocator_));
        }
        auto resident = SolveFICOrMSFICFromPrepared<T>(
            ints_, subset ? *subset : bundle_, eps_i_.Span(), eps_e_.Span(),
            effective, allocator_, &context, std::move(correction));
        resident.profile.AccumulatePrepare(bundle_.profile);
        return resident;
      }();
      result.profile.native_rdm = ref.source->Profile();
      result.native_rank4_requests =
          result.profile.native_rdm.native_rank_requests[4] - before;
      ArrayRequire(result.native_rank4_requests == 0, ArrayErrorCode::kBackend);
      result.resource_owner = resource_owner_;
      result.wall_seconds = timer.Elapsed().wall;
      return result;
    }
    // For single-state FIC, reusing a multi-state SA bundle is valid only if
    // the ensemble has 1 state (otherwise SS-FIC requires its state-specific
    // 1-RDM Fock, not the SA Fock!).
    ArrayRequire(resolved.method == NEVPT2Method::kMS || bundle_.n_model == 1,
                 ArrayErrorCode::kLayout);
    auto result = [&] {
      if (model_subset.empty()) {
        return SolveFICOrMSFICFromPrepared<T>(ints_, bundle_, eps_i_.Span(),
                                              eps_e_.Span(), options,
                                              allocator_, &context);
      }
      const auto sub =
          ICSubsetPreparedBundle<T>(bundle_, model_subset, allocator_);
      return SolveFICOrMSFICFromPrepared<T>(ints_, sub, eps_i_.Span(),
                                            eps_e_.Span(), options, allocator_,
                                            &context);
    }();
    result.profile.AccumulatePrepare(bundle_.profile);
    result.profile.native_rdm = native_rdm_;
    result.resource_owner = resource_owner_;
    return result;
  }

  std::size_t ModelCount() const noexcept {
    return mps_reference_ ? mps_reference_->n_states : bundle_.n_model;
  }
  double PreparationSeconds() const noexcept {
    return prep_seconds_;
  }

 private:
  template <class HF, std::size_t targets, LapackScalar U>
  friend class NEVPT2;

  explicit NEVPT2Prepared(Allocator allocator) noexcept
      : allocator_(allocator) {}

  std::shared_ptr<const MoleOwner> resource_owner_;
  Allocator allocator_;
  ICMOIntegrals<T> ints_{};
  Buffer<double> eps_i_;
  Buffer<double> eps_e_;
  ICPreparedBundle<T> bundle_{};
  std::optional<ICReference<T>> mps_reference_;
  ICNativeRDMProfile native_rdm_{};
  NEVPT2SemiInternalSolver semi_internal_solver_ =
      NEVPT2SemiInternalSolver::kInternalContraction;
  NEVPT2Method prepared_method_ = NEVPT2Method::kSS;
  NEVPT2Contraction prepared_contraction_ = NEVPT2Contraction::kFIC;
  std::size_t state_index_ = 0;
  std::size_t native_reservation_bytes_ = 0;
  std::size_t workspace_limit_ = 0;
  std::size_t extra_frozen_ = 0;
  bool semicanonicalize_ = true;
  double prep_seconds_ = 0.0;
};

// High-level molecular NEVPT2 facade composable directly from an accepted
// AutoQC HF + MCSCFResult (no manual allocator or RDM creation required).
template <class HF, std::size_t targets, LapackScalar T>
class NEVPT2 {
 public:
  NEVPT2(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : NEVPT2(hf, ICMCSCFReference<targets, T>{mcscf}) {}

  NEVPT2(const HF& hf, ICMCSCFReference<targets, T> input)
      : hf_(hf), mcscf_(input.result), reference_(std::move(input)) {}

  NEVPT2Prepared<T> Prepare(ExecutionContext& context,
                            const NEVPT2Options& options = {}) const {
    const Timer<> timer;
    options.Validate();
    const auto resolved = options.Resolve();
    const bool hybrid = options.ClassSelection() != ICClassSelection::kAll;
    ArrayRequire(hybrid || resolved.contraction == NEVPT2Contraction::kFIC,
                 ArrayErrorCode::kLayout);
    ArrayRequire(!hybrid || (reference_.factory &&
                             NEVPT2HasMPSBackend(options.semi_internal_solver)),
                 ArrayErrorCode::kBackend);
    const auto native_reservation = reference_.ReserveNative(context);
    const auto allocator = mcscf_.reference.Molecule().GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    auto ints = ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf_, partition, ICIntegralDemand::kNEVPT2, allocator,
        options.integral_backend);
    const auto& mol = mcscf_.reference.Molecule();
    auto available = std::min(
        {mol.MaxMemoryBytes(), context.MemoryLimit(), options.workspace_limit});
    if (hybrid) {
      if (options.memory_budget_bytes) {
        available = std::min(available, options.memory_budget_bytes);
      }
      context.Require(mcscf_.native_reservation_bytes < available,
                      ArrayErrorCode::kWorkspace);
      available -= mcscf_.native_reservation_bytes;
    }
    const auto cache =
        reference_.factory ? std::min(available / 32, 32UZ << 20) : 0UZ;
    auto full_ref =
        reference_.Prepare(ints, allocator, context,
                           {cache, options.storage == NEVPT2Storage::kOutOfCore,
                            options.scratch_dir, hybrid ? 3UZ : 4UZ});
    NEVPT2RequireMPS(full_ref, options, &context);
    const bool fic = resolved.contraction == NEVPT2Contraction::kFIC;
    const bool ss_fic = hybrid && fic && resolved.method == NEVPT2Method::kSS;
    if (ss_fic) {
      const std::array sel{options.state_index};
      full_ref = full_ref.Subset(sel, ints, allocator, &context);
    }
    full_ref.Validate(ints, resolved.method == NEVPT2Method::kQD);
    const auto rdm = ss_fic ? full_ref.ComputeRDM(0, 0, 1, allocator, &context)
                            : ICReferenceRDM<T>{};
    const NDArray<const T, 2> sa_rdm1(
        ss_fic ? rdm.rdm1.Span() : full_ref.sa_rdm1.Span(),
        {full_ref.n_active, full_ref.n_active});
    Buffer<double> eps_i, eps_e;
    if (fic) {
      ICPrepareFockAndOrbitals(ints, sa_rdm1, options.semicanonicalize,
                               allocator, eps_i, eps_e, &context);
    }
    NEVPT2Prepared<T> out(allocator);
    const auto prepare = [&]<ICClassSelection selection> {
      ICPrepareFlags<selection> flags;
      flags.need_dyall = true;
      flags.use_symmetry_blocking = options.use_symmetry;
      flags.time_reversal = options.time_reversal;
      if (hybrid) {
        flags.rdm_layout =
            NEVPT2ResolveRDMLayout<T>(options.rdm_layout, full_ref.n_active);
      }
      return ICPrepareBundle<T>(
          ints, full_ref, flags, eps_i.Span(), eps_e.Span(), allocator,
          &context,
          hybrid ? available - cache : options.workspace_limit - cache);
    };
    if (hybrid) {
      auto effective = options;
      effective.memory_budget_bytes = available - cache;
      const auto plan =
          NEVPT2EstimatePlan<T>(ints.dims, full_ref.n_states, 1, effective,
                                &context, options.ClassSelection());
      if (fic && plan.selected_storage == NEVPT2Storage::kOutOfCore) {
        ArrayRequire(HdfStorageAvailable() && ScratchFilesystemAvailable() &&
                         plan.fits_out_of_core,
                     ArrayErrorCode::kWorkspace);
      } else if (fic) {
        ArrayRequire(plan.fits_in_core, ArrayErrorCode::kWorkspace);
        out.bundle_ =
            prepare
                .template operator()<ICClassSelection::kWithoutSemiInternal>();
      }
      out.native_rdm_ = full_ref.source->Profile();
      out.mps_reference_.emplace(std::move(full_ref));
    } else {
      out.bundle_ = prepare.template operator()<ICClassSelection::kAll>();
    }
    out.resource_owner_ = mcscf_.reference.Molecule().ResourceOwner();
    out.ints_ = std::move(ints);
    out.eps_i_ = std::move(eps_i);
    out.eps_e_ = std::move(eps_e);
    if (full_ref.source) {
      out.native_rdm_ = full_ref.source->Profile();
    }
    out.extra_frozen_ = options.extra_frozen;
    out.semi_internal_solver_ = options.semi_internal_solver;
    out.prepared_method_ = resolved.method;
    out.prepared_contraction_ = resolved.contraction;
    out.state_index_ = options.state_index;
    out.native_reservation_bytes_ = mcscf_.native_reservation_bytes;
    out.workspace_limit_ = available - cache;
    out.semicanonicalize_ = options.semicanonicalize;
    out.prep_seconds_ = timer.Elapsed().wall;
    return out;
  }

  NEVPT2Result<T> Run(const NEVPT2Options& options = {}) const {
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

  NEVPT2Result<T> Run(ExecutionContext& context,
                      const NEVPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    options.Validate();
    const bool hybrid = options.ClassSelection() != ICClassSelection::kAll;
    ArrayRequire(!hybrid || (reference_.factory &&
                             NEVPT2HasMPSBackend(options.semi_internal_solver)),
                 ArrayErrorCode::kBackend);
    const auto native_reservation = reference_.ReserveNative(context);
    const auto allocator = mcscf_.reference.Molecule().GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    const Timer<> t_ao2mo;
    const auto ints = ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf_, partition, ICIntegralDemand::kNEVPT2, allocator,
        options.integral_backend);
    const double ao2mo_sec = t_ao2mo.Elapsed().wall;
    const auto resolved = options.Resolve();
    NEVPT2Options eff_opts = options;
    const std::size_t mol_mem = mcscf_.reference.Molecule().MaxMemoryBytes();
    if (mol_mem > 0) {
      eff_opts.memory_budget_bytes =
          (eff_opts.memory_budget_bytes == 0)
              ? mol_mem
              : std::min(eff_opts.memory_budget_bytes, mol_mem);
    }
    std::size_t cache = 0;
    if (reference_.factory) {
      const auto budget =
          eff_opts.memory_budget_bytes
              ? std::min(eff_opts.memory_budget_bytes, context.MemoryLimit())
              : context.MemoryLimit();
      context.Require(mcscf_.native_reservation_bytes < budget,
                      ArrayErrorCode::kWorkspace);
      const auto available = budget - mcscf_.native_reservation_bytes;
      cache = std::min(available / 32, 32UZ << 20);
      eff_opts.memory_budget_bytes = available - cache;
    }
    const auto full_ref =
        reference_.Prepare(ints, allocator, context,
                           {cache, options.storage == NEVPT2Storage::kOutOfCore,
                            options.scratch_dir, hybrid ? 3UZ : 4UZ});
    auto result = [&] {
      if (model_subset.empty()) {
        return RunNEVPT2<T>(ints, full_ref, eff_opts, allocator, &context);
      }
      if (resolved.method == NEVPT2Method::kSS) {
        ArrayRequire(model_subset.size() == 1 && eff_opts.state_index == 0,
                     ArrayErrorCode::kLayout);
      }
      const auto sub_ref =
          full_ref.Subset(model_subset, ints, allocator, &context);
      if (resolved.method == NEVPT2Method::kMS) {
        const NDArray<const T, 2> sa_rdm1(
            full_ref.sa_rdm1.Span(), {full_ref.n_active, full_ref.n_active});
        return RunNEVPT2<T>(ints, sub_ref, eff_opts, allocator, &context,
                            sa_rdm1);
      }
      return RunNEVPT2<T>(ints, sub_ref, eff_opts, allocator, &context);
    }();
    result.profile.ao2mo_seconds = ao2mo_sec;
    result.resource_owner = mcscf_.reference.Molecule().ResourceOwner();
    return result;
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
  ICMCSCFReference<targets, T> reference_;
};

template <class HF, std::size_t targets, LapackScalar T>
NEVPT2(const HF&, const MCSCFResult<targets, T>&) -> NEVPT2<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_NEVPT2_NEVPT2_HPP
