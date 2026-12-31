#ifndef AUTOQC_NEVPT2_PLAN_HPP
#define AUTOQC_NEVPT2_PLAN_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "ci/rdm_layout.hpp"
#include "ic/effective.hpp"
#include "ic/metric.hpp"
#include "ic/spaces.hpp"
#include "mol/gto_types.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

enum class NEVPT2SemiInternalSolver : std::uint8_t {
  kInternalContraction,
  kMPS,
  kBigSiteMPS,
};

struct NEVPT2MPSResponseOptions {
  std::size_t bond_dimension = 0;  // Use the accepted solver's cap.
  int sweeps = 12;
  int local_iterations = 400;
  double cutoff = 0.;
  double local_relative_tolerance = 2e-13;
  double residual_absolute_tolerance = 5e-13;
  double residual_relative_tolerance = 1e-8;
  int two_site_sweeps = 0;  // Zero keeps all sweeps two-site.

  void Validate() const {
    ArrayRequire(sweeps > 0 && two_site_sweeps >= 0 &&
                     two_site_sweeps < sweeps && local_iterations > 0 &&
                     local_iterations < std::numeric_limits<int>::max() &&
                     std::isfinite(cutoff) && cutoff >= 0. &&
                     std::isfinite(local_relative_tolerance) &&
                     local_relative_tolerance > 0. &&
                     std::isfinite(residual_absolute_tolerance) &&
                     residual_absolute_tolerance >= 0. &&
                     std::isfinite(residual_relative_tolerance) &&
                     residual_relative_tolerance > 0.,
                 ArrayErrorCode::kNumeric);
  }
};

template <LapackScalar T>
constexpr std::size_t NEVPT2ResponseReservation(std::size_t active,
                                                std::size_t spectators,
                                                std::size_t bond, bool fused) {
  if (!spectators) {
    return 0;
  }
  const auto square = ArrayMultiply(active, active);
  const auto terms = ArraySizeAdd(
      ArrayMultiply(square, square),
      ArrayMultiply(spectators,
                    ArraySizeAdd(active, ArrayMultiply(square, active))));
  const auto ordinary =
      ArraySizeAdd(ArrayMultiply(terms, 256UZ),
                   ArrayMultiply(32 * sizeof(T), ArrayMultiply(bond, bond)));
  if (!fused) {
    return ordinary;
  }
  // Endpoint identity/Dyall blocks are square in the local basis. The
  // source channels change the endpoint charge and have a product-state
  // bra or ket. Reserve both successive fusion buffers and the audit MPO.
  const auto width = ArraySizeAdd(spectators, 1UZ);
  const auto channels = ArraySizeAdd(active, ArrayMultiply(square, active));
  return ArraySizeAdd(
      ordinary,
      ArrayMultiply(16 * sizeof(T),
                    ArrayMultiply(width, ArraySizeAdd(width, channels))));
}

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

  constexpr ICClassSelection ClassSelection() const noexcept {
    return semi_internal_solver ==
                   NEVPT2SemiInternalSolver::kInternalContraction
               ? ICClassSelection::kAll
               : ICClassSelection::kWithoutSemiInternal;
  }

  constexpr NEVPT2ResolvedMode Resolve() const {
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
  std::size_t spill_threshold_bytes = 0;
  bool fits_in_core = true;
  bool fits_out_of_core = true;
  std::size_t tuple_bytes = 0, incore_resident_bytes = 0, io_bytes = 0;
  std::size_t sc_row_bytes = 0;
  static constexpr std::size_t kBatch = 64;

  // The MO frame stays live while at least one RDM pair is consumed, even
  // when the class matrices are spilled. Symmetry block sizes come later.
  template <LapackScalar T>
  static constexpr MemoryFootprint MinimumMemory(
      ICSpaceDimensions dims,
      ICClassSelection selection = ICClassSelection::kAll,
      RDMLayoutPolicy policy = RDMLayoutPolicy::kAuto) {
    const auto frame =
        ICPlanIntegrals<T>(dims, ICIntegralDemand::kNEVPT2).Bytes();
    const auto pair =
        ICRDMPairBytes<T>(dims.n_active, ICDyallRDMRank(selection),
                          NEVPT2ResolveRDMLayout<T>(policy, dims.n_active));
    return {frame, ArraySizeAdd(frame, pair)};
  }

  template <LapackScalar T>
  static constexpr std::size_t FICPanelElements(std::size_t width,
                                                std::size_t tuples) {
    if (!width || !tuples) {
      return 0;
    }
    constexpr auto elements = (16UZ << 10) / sizeof(T);
    return width >= elements
               ? width
               : std::min(width * std::min(kBatch, tuples), elements);
  }

  template <LapackScalar T>
  static constexpr std::size_t FICBlockBytes(std::size_t n, std::size_t n_model,
                                             std::size_t tuples, bool refine,
                                             bool extract = true) {
    const auto square = ArrayMultiply(n, n);
    const auto bytes = [](auto count) {
      return ArrayMultiply(sizeof(T), count);
    };
    const auto rhs = ArrayMultiply(n, n_model);
    // The class submatrices and extracted source outlive the metric build.
    // At full rank, U, X, F_orth and Z stay live during the response solve.
    const auto lapack = EighWorkspace<T>(n, false);
    const auto panels =
        ArrayMultiply(4, NEVPT2MemoryPlan::FICPanelElements<T>(rhs, tuples));
    const auto solve = ArraySizeAdd(
        bytes(ArraySizeAdd(
            ArrayMultiply(4, square),
            std::max({lapack.scalar, ArrayMultiply(6, rhs), panels}))),
        ArrayMultiply(ArraySizeAdd(lapack.real, n), sizeof(double)));
    const auto blocks =
        bytes(extract ? ArraySizeAdd(ArrayMultiply(2, square), rhs) : square);
    return ArraySizeAdd(
        blocks, std::max(solve, ICMetricSpace<T>::PeakBytes(n, refine)));
  }

  // Leave 15% for generated intermediates, backend work and OS pages.
  constexpr std::size_t UsableBytes() const noexcept {
    const auto n = effective_budget_bytes;
    return n == kMaxAllocation ? n : (n / 20) * 17 + (n % 20) * 17 / 20;
  }
};

template <LapackScalar T>
constexpr NEVPT2MemoryPlan NEVPT2EstimatePlan(
    const ICSpaceDimensions& dims, std::size_t n_model,
    std::size_t /*n_sym_blocks*/, const NEVPT2Options& options,
    ExecutionContext* context, ICClassSelection selection,
    std::span<const std::size_t> largest_blocks = {}) {
  NEVPT2MemoryPlan plan{};
  plan.class_selection = selection;
  plan.max_rdm_rank = ICDyallRDMRank(selection);
  plan.rdm_layout =
      NEVPT2ResolveRDMLayout<T>(options.rdm_layout, dims.n_active);
  const auto na = dims.n_active;

  plan.rdm_pair_bytes =
      ICRDMPairBytes<T>(na, plan.max_rdm_rank, plan.rdm_layout);
  if (selection == ICClassSelection::kWithoutSemiInternal) {
    plan.response_workspace_floor_bytes = NEVPT2ResponseReservation<T>(
        na, std::max(dims.n_inactive, dims.n_external),
        options.mps_response.bond_dimension,
        options.semi_internal_solver == NEVPT2SemiInternalSolver::kBigSiteMPS);
  }

  // A count of irreps never bounds the size of a populated irrep. Reserve
  // the unsplit matrix unless the actual row counts have been established.
  const bool sc = options.Resolve().contraction == NEVPT2Contraction::kSC;
  const auto cls =
      ICPlanClasses<T>(dims, n_model, selection, largest_blocks, sc);
  const auto bytes = [](auto n) { return ArrayMultiply(sizeof(T), n); };
  plan.resident_bundle_bytes = bytes(ArraySizeAdd(cls.matrices, cls.sources));
  plan.tuple_bytes = ArrayMultiply(cls.tuples, sizeof(ICExternalTuple));
  const auto n = cls.largest;
  const auto square = ArrayMultiply(n, n);
  if (sc) {
    // Each channel keeps K_ii and two rows of S, plus two batched actions.
    const auto batch = std::min(plan.kBatch, cls.tuples);
    const auto tiles =
        ArrayMultiply(ArraySizeAdd(1, ArrayMultiply(2, n_model)), square);
    const auto action =
        ArraySizeAdd(ArrayMultiply(2, n), ArraySizeAdd(n_model, 2));
    const auto channel =
        ArraySizeAdd(tiles, ArraySizeAdd(n, ArrayMultiply(batch, action)));
    const auto scalars = ArraySizeAdd(
        ArrayMultiply(std::same_as<T, double> ? 2UZ : 1UZ, channel),
        ArrayMultiply(2, n_model));
    plan.sc_row_bytes = ArraySizeAdd(
        bytes(scalars), ArrayMultiply(batch, 2 * sizeof(std::size_t)));
    if (options.sc_basis == SCContractionBasis::kSpatialGrouped) {
      using Key = std::array<std::size_t, 4>;
      constexpr auto width = sizeof(std::pair<Key, std::size_t>) +
                             sizeof(std::pair<std::size_t, std::size_t>);
      plan.tuple_bytes =
          ArraySizeAdd(plan.tuple_bytes, ArrayMultiply(cls.tuples, width));
    }
  } else {
    plan.irreducible_eigh_bytes = NEVPT2MemoryPlan::FICBlockBytes<T>(
        n, n_model, cls.tuples, options.metric.refine_gram);
  }
  const auto work =
      std::max(plan.rdm_pair_bytes,
               sc ? plan.sc_row_bytes : plan.irreducible_eigh_bytes);
  plan.incore_resident_bytes = ArraySizeAdd(
      plan.resident_bundle_bytes, ArraySizeAdd(plan.tuple_bytes, work));
  // IOPlan fragments larger transfers. Never stage a whole large d x d
  // matrix just to read one block.
  const auto wire =
      ArrayMultiply(bytes(cls.tile), std::same_as<T, double> ? 1UZ : 2UZ);
  plan.io_bytes = std::clamp(wire, 64UZ << 10, 4UZ << 20);
  const auto restore = bytes(ArrayMultiply(sc ? 1UZ : 3UZ, cls.tile));
  plan.outcore_resident_bytes =
      ArraySizeAdd(ArraySizeAdd(plan.tuple_bytes, bytes(cls.sources)),
                   ArraySizeAdd(plan.io_bytes, std::max(work, restore)));

  auto& budget = plan.effective_budget_bytes;
  if (context && context->MemoryLimit()) {
    budget = std::min(budget, context->MemoryLimit());
  }
  if (options.memory_budget_bytes) {
    budget = std::min(budget, options.memory_budget_bytes);
  }
  const auto usable = plan.UsableBytes();
  plan.fits_in_core = std::max(plan.incore_resident_bytes,
                               plan.response_workspace_floor_bytes) <= usable;
  plan.fits_out_of_core =
      std::max(plan.outcore_resident_bytes,
               plan.response_workspace_floor_bytes) <= usable;
  plan.selected_storage = options.storage == NEVPT2Storage::kAuto
                              ? (plan.fits_in_core ? NEVPT2Storage::kInCore
                                                   : NEVPT2Storage::kOutOfCore)
                              : options.storage;
  if (options.storage == NEVPT2Storage::kAuto && !plan.fits_in_core &&
      plan.fits_out_of_core) {
    // Admit whole equal-size classes together. Execution uses a single
    // per-matrix threshold and needs both metric and Dyall.
    auto sizes = cls.matrix;
    std::ranges::sort(sizes);
    auto remaining = usable - plan.outcore_resident_bytes;
    for (auto i = 0UZ; i < sizes.size();) {
      const auto matrix = sizes[i], first = i;
      while (i < sizes.size() && sizes[i] == matrix) {
        ++i;
      }
      const auto charge = ArrayMultiply(
          i - first,
          ArraySizeAdd(bytes(matrix), bytes(sc ? matrix / n_model : matrix)));
      if (charge > remaining) {
        break;
      }
      remaining -= charge;
      plan.spill_threshold_bytes = bytes(matrix);
      plan.outcore_resident_bytes += charge;
    }
  }
  return plan;
}

template <LapackScalar T>
constexpr NEVPT2MemoryPlan NEVPT2EstimatePlan(
    const ICSpaceDimensions& dims, std::size_t n_model,
    std::size_t n_sym_blocks, const NEVPT2Options& options,
    ExecutionContext* context = nullptr) {
  return NEVPT2EstimatePlan<T>(dims, n_model, n_sym_blocks, options, context,
                               options.ClassSelection());
}

}  // namespace autoqc
#endif  // AUTOQC_NEVPT2_PLAN_HPP
