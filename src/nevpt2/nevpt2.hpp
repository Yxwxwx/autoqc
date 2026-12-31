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
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sys/resource.h>
#if defined(__GLIBC__) && __has_include(<bits/types/struct_rusage.h>)
#include <bits/types/struct_rusage.h>
#endif
#endif

#include "ci/rdm_layout.hpp"
#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/nevpt2_kernels.hpp"  // IWYU pragma: export
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/reference.hpp"
#include "mcscf/states.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "nevpt2/mps_response.hpp"
#include "nevpt2/plan.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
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
struct NEVPT2Result {
  NEVPT2Result() = default;
  NEVPT2Result(const NEVPT2Result&) = delete;
  NEVPT2Result& operator=(const NEVPT2Result&) = delete;
  NEVPT2Result(NEVPT2Result&&) = default;
  NEVPT2Result& operator=(NEVPT2Result&&) = delete;
  ~NEVPT2Result() = default;

  // Molecular entry points retain the allocator until all buffers are freed.
  std::shared_ptr<const MoleOwner> resource_owner;
  std::shared_ptr<BudgetAllocator<true>> iteration_owner;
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

// The rotated FIC model uses its reference diagonal. SC supplies the original
// CAS energies, including in the non-Hermitian Bloch convention.
template <LapackScalar T>
void NEVPT2SolveEffective(NEVPT2Result<T>& res, ICEffectiveOptions options,
                          Allocator allocator,
                          std::span<const double> energies = {}) {
  const auto n = res.n_states, nn = ArrayMultiply(n, n);
  ArrayRequire(n && res.h_ref.Size() == nn && res.h_eff.Size() == nn &&
                   (energies.empty() || energies.size() == n),
               ArrayErrorCode::kShape);
  res.ref_energies = AllocateSolverBuffer<double>(allocator, n);
  res.unmixed_corr_energies = AllocateSolverBuffer<double>(allocator, n);
  for (auto i = 0UZ; i < n; ++i) {
    const auto index = i * n + i;
    res.ref_energies.Data()[i] =
        energies.empty() ? std::real(res.h_ref.Data()[index]) : energies[i];
    res.unmixed_corr_energies.Data()[i] =
        std::real(res.h_eff.Data()[index] - res.h_ref.Data()[index]);
  }
  ICFinalizePT2<T>(res, options, allocator, &res.profile.heff_seconds);
}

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

#endif

// One file per rank. Both solvers consume the same state-pair tiles. SC
// stores only the diagonal Dyall commutators and builds no source tensor.
template <LapackScalar T>
struct NEVPT2ClassStore {
  bool diagonal;
  PmrResource resource;
  std::span<ICPreparedClass<T>> classes;
  std::array<std::pmr::vector<ICExternalTuple>, ICClassCount<T>()> tuples;
#if defined(AUTOQC_USE_HDF5)
  ICIterationScratch scratch;
  IOPlan<T, 2> io;
  ScratchFile file;

  NEVPT2ClassStore(ExecutionContext* context, Allocator allocator,
                   const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
                   ICPreparedBundle<T>& bundle, const ICSpaceDimensions& dims,
                   std::size_t states, std::span<const double> eps_i = {},
                   std::span<const double> eps_e = {})
      : diagonal(options.Resolve().contraction == NEVPT2Contraction::kSC),
        resource(allocator),
        classes(bundle.classes),
        tuples(ICClassTuples<T>(
            diagonal ? 0UZ : ICClassCount<T>(plan.class_selection), dims, eps_i,
            eps_e, &resource)),
        scratch(context, allocator, options.scratch_dir),
        io(allocator, plan.io_bytes),
        file(scratch.Session().Open(scratch.Session().Register("class_blocks"),
                                    HdfFileMode::kCreateExclusive, 1,
                                    {.chunk_bytes = 4096,
                                     .metadata_bytes = 64UZ << 10,
                                     .sieve_bytes = 4096})) {
    for (auto c = 0UZ; c < ICClassCount<T>(plan.class_selection); ++c) {
      auto& blk = classes[c];
      blk.cls = c;
      blk.n_model = states;
      blk.d_act = ICClassActiveDim<T>(c, dims.n_active);
      blk.n_tuples = tuples[c].size();
      const auto md = blk.TotalActDim();
      if (!md) {
        continue;
      }
      const auto square = ArrayMultiply(md, md);
      const auto columns = diagonal ? blk.d_act : md;
      if (ArrayMultiply(square, sizeof(T)) <= plan.spill_threshold_bytes) {
        blk.metric = AllocateSolverBuffer<T>(allocator, square);
        auto& dyall = diagonal ? blk.dyall_diag : blk.dyall_active;
        dyall = AllocateSolverBuffer<T>(allocator, ArrayMultiply(md, columns));
        std::ranges::fill(blk.metric.Span(), T{});
        std::ranges::fill(dyall.Span(), T{});
      } else {
        for (bool op : {false, true}) {
          const auto name = NEVPT2BlockDatasetName(op ? "dyall" : "metric", c);
          const HdfDatasetSpec<2> spec{.shape = {md, op ? columns : md},
                                       .layout = HdfLayout::kContiguous};
          (void)file.Create<T, 2>(name.data(), spec);
        }
      }
      if (blk.n_tuples) {
        blk.source = AllocateSolverBuffer<T>(
            allocator, ArrayMultiply(blk.n_tuples, ArrayMultiply(md, states)));
        std::ranges::fill(blk.source.Span(), T{});
      }
    }
  }

  template <ICClassSelection selection>
  void StreamPairs(Allocator allocator, const ICMOIntegrals<T>& ints,
                   const ICReference<T>& ref, const NEVPT2Options& options,
                   const NEVPT2MemoryPlan& plan, NEVPT2ProfileReport& profile,
                   ExecutionContext* context);

  void Prepare(Allocator allocator, const ICMOIntegrals<T>& ints,
               const ICReference<T>& ref, const NEVPT2Options& options,
               const NEVPT2MemoryPlan& plan, NEVPT2ProfileReport& profile,
               ExecutionContext* context) {
    if (plan.class_selection == ICClassSelection::kAll) {
      StreamPairs<ICClassSelection::kAll>(allocator, ints, ref, options, plan,
                                          profile, context);
    } else {
      StreamPairs<ICClassSelection::kWithoutSemiInternal>(
          allocator, ints, ref, options, plan, profile, context);
    }
  }

  void Read(bool dyall, std::size_t c, std::size_t d, std::size_t b,
            std::size_t k, std::span<T> out) {
    const auto name = NEVPT2BlockDatasetName(dyall ? "dyall" : "metric", c);
    auto dataset = file.Open<T, 2>(name.data());
    dataset.ReadBlockInto({b * d, dyall ? 0UZ : k * d},
                          NDArray<T, 2>(out, {d, d}), io);
  }

  void Read(std::size_t c, std::span<const std::size_t> rows,
            std::span<const std::uint8_t> groups, NDArray<T, 2> metric,
            NDArray<T, 2> dyall, Allocator allocator) {
    const auto md = classes[c].TotalActDim();
    const auto height =
        rows.empty()
            ? 0UZ
            : std::min(md, std::max(1UZ, std::min(64UZ, io.Capacity() / md)));
    auto slab = AllocateSolverBuffer<T>(allocator, ArrayMultiply(height, md));
    const auto gather = [&](std::string_view name, NDArray<T, 2> out) {
      const auto key = NEVPT2BlockDatasetName(name, c);
      auto ds = file.Open<T, 2>(key.data());
      if (rows.empty()) {
        ds.ReadBlockInto({0, 0}, out, io);
        return;
      }
      const auto ir = groups[rows.front()];
      auto pos = 0UZ;
      double scale = 1., off = 0.;
      while (pos < rows.size()) {
        const auto start = rows[pos], count = std::min(height, md - start);
        ds.ReadBlockInto({start, 0}, NDArray<T, 2>(slab.Span(), {count, md}),
                         io);
        while (pos < rows.size() && rows[pos] < start + count) {
          const auto* src = slab.Data() + (rows[pos] - start) * md;
          for (auto j = 0UZ; j < md; ++j) {
            const auto value = std::abs(src[j]);
            ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
            scale = std::max(scale, value);
            if (groups[j] != ir) {
              off = std::max(off, value);
            }
          }
          for (auto j = 0UZ; j < rows.size(); ++j) {
            out.At({pos, j}) = src[rows[j]];
          }
          ++pos;
        }
      }
      ArrayRequire(off <= 1e-8 * scale, ArrayErrorCode::kNumeric);
    };
    gather("metric", metric);
    gather("dyall", dyall);
  }

  void Finish(NEVPT2ProfileReport& profile) {
    const auto& stats = io.Stats();
    profile.spill_bytes_read = as<std::size_t>(stats.read_bytes);
    profile.spill_bytes_written = as<std::size_t>(stats.written_bytes);
    profile.io_seconds = stats.io_seconds;
    profile.storage_used = NEVPT2Storage::kOutOfCore;
    file.Close();
    scratch.Session().Finish(true);
  }
#endif
};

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
                                  ExecutionContext* context,
                                  ICMOIntegrals<T>* owned = nullptr) {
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
  NEVPT2Result<T> res;
  ICPreparedBundle<T> bundle;
  auto budget_options = options;
  if (options.ClassSelection() != ICClassSelection::kAll) {
    budget_options.memory_budget_bytes =
        std::min(options.workspace_limit, options.memory_budget_bytes
                                              ? options.memory_budget_bytes
                                              : kMaxAllocation);
  }
  const auto plan = NEVPT2EstimatePlan<T>(ints_in.dims, n_m, 1, budget_options,
                                          context, options.ClassSelection());
  auto response_workspace =
      std::min(options.workspace_limit, plan.effective_budget_bytes);
  const std::array<double, 0> no_eps{};
  const auto rdm_layout = plan.rdm_layout;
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
#if defined(AUTOQC_USE_HDF5)
  std::optional<NEVPT2ClassStore<T>> disk;
#endif
  if (plan.selected_storage == NEVPT2Storage::kOutOfCore) {
#if defined(AUTOQC_USE_HDF5)
    CollectivePhase(context, [&] {
      ArrayRequire(plan.fits_out_of_core && ScratchFilesystemAvailable(),
                   ArrayErrorCode::kWorkspace);
      disk.emplace(context, allocator, options, plan, bundle, ints_in.dims,
                   n_m);
    });
    disk->Prepare(allocator, ints_in, ref, options, plan, res.profile, context);
#else
    throw ArrayError(ArrayErrorCode::kWorkspace);
#endif
  } else {
    ArrayRequire(plan.fits_in_core, ArrayErrorCode::kWorkspace);
    bundle = plan.class_selection == ICClassSelection::kAll
                 ? prepare.template operator()<ICClassSelection::kAll>()
                 : prepare.template
                   operator()<ICClassSelection::kWithoutSemiInternal>();
  }
  if (plan.class_selection != ICClassSelection::kAll) {
    response_workspace = NEVPT2NativeWorkspace(response_workspace, bundle);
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
    const auto& block = bundle.classes[c];
#if defined(AUTOQC_USE_HDF5)
    if (disk && !block.metric.Size()) {
      CollectivePhase(context, [&] { disk->Read(dyall, c, d, b, k, dst); });
      return;
    }
#endif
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

  const auto model_size = ArrayMultiply(n_m, n_m);
  ArrayRequire(ref.h_ref.Size() == model_size && ref.cas_energies.Size() == n_m,
               ArrayErrorCode::kShape);
  std::array<double, kICExternalSectorCount> sector_e{};
  std::array<Buffer<T>, kICExternalSectorCount> sector_delta_heff{};
  for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
    sector_delta_heff[s] = AllocateSolverBuffer<T>(allocator, model_size);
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

  auto delta_heff = AllocateSolverBuffer<T>(allocator, model_size);
  std::ranges::fill(delta_heff.Span(), T{});

  PmrResource pmr(allocator);
  NEVPT2MPSResults<T> semi_internal{};
  // Row-response / row-denominator convention (ORCA & socutils):
  //   W_{IJ} = <Psi_I^(1) | H | Psi_J> = -sum_eta C_eta^{IJ} / Delta_eta^I
  // where row I uses its own state-specific semicanonical I/E frame.
  for (std::size_t row = 0; row < n_m; ++row) {
    const Timer<> t_row_semi;
    auto rdm1_row = ref.ComputeRDM(row, row, 1, allocator, context);
    // QD rows use distinct semicanonical frames. The last row may take
    // the original molecular buffers, while borrowed frames stay reusable.
    ICMOIntegrals<T> ints_row;
    CollectivePhase(context, [&] {
      ArrayRequire(!owned || owned == &ints_in, ArrayErrorCode::kLayout);
      ints_row = owned && row + 1 == n_m ? std::move(*owned)
                                         : ints_in.Clone(allocator);
    });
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
          constexpr auto kBatch = NEVPT2MemoryPlan::kBatch;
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
          runs.reserve(keyed.size());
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

        constexpr auto kBatch = NEVPT2MemoryPlan::kBatch;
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
  for (std::size_t i = 0; i < model_size; ++i) {
    delta_heff.Data()[i] = ref.h_ref.Data()[i] + delta_heff.Data()[i];
  }

  // Finalize effective Hamiltonian & solve eigensystem.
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
  res.h_ref = AllocateSolverBuffer<T>(allocator, model_size);
  std::ranges::copy(ref.h_ref.Span(), res.h_ref.Data());
  res.h_eff = std::move(delta_heff);
  res.sector_heff = std::move(sector_delta_heff);
  if (resolved.variant == NEVPT2Variant::kQDSCVanVleck) {
    const auto hermitize = [&](std::span<T> matrix) {
      for (auto i = 0UZ; i < n_m; ++i) {
        for (auto j = 0UZ; j <= i; ++j) {
          const auto value = T{.5} * (matrix[i * n_m + j] +
                                      ArrayConjugate(matrix[j * n_m + i]));
          matrix[i * n_m + j] = value;
          matrix[j * n_m + i] = ArrayConjugate(value);
        }
      }
    };
    hermitize(res.h_eff.Span());
    for (auto& sector : res.sector_heff) {
      hermitize(sector.Span());
    }
  }
  auto effective = options.effective;
  effective.mode = (resolved.variant == NEVPT2Variant::kQDSCBloch)
                       ? ICEffectiveMode::kNonHermitian
                       : ICEffectiveMode::kHermitian;
  NEVPT2SolveEffective(res, effective, allocator, ref.cas_energies.Span());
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
  res.wall_seconds = timer.Elapsed().wall;
#if defined(AUTOQC_USE_HDF5)
  if (disk) {
    CollectivePhase(context, [&] { disk->Finish(res.profile); });
  } else
#endif
  {
    res.profile.AccumulatePrepare(bundle.profile);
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
  const auto model_size = ArrayMultiply(n_m, n_m);
  ArrayRequire(n_m && h_ref.size() == model_size &&
                   y_total.size() == model_size && n_total.size() == model_size,
               ArrayErrorCode::kShape);
  // Assemble H_eff = H_ref + 1/2 (Y + Y^H) - eta * N
  res.h_ref = AllocateSolverBuffer<T>(allocator, model_size);
  std::ranges::copy(h_ref, res.h_ref.Span().begin());
  res.h_eff = AllocateSolverBuffer<T>(allocator, model_size);
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      res.h_eff.Span()[i * n_m + j] =
          h_ref[i * n_m + j] +
          T{0.5} *
              (y_total[i * n_m + j] + ArrayConjugate(y_total[j * n_m + i])) -
          T(options.shift) * n_total[i * n_m + j];
    }
  }

  auto effective = options.effective;
  effective.mode = ICEffectiveMode::kHermitian;
  NEVPT2SolveEffective(res, effective, allocator);
}

// Diagonalize H_act_ref and optionally center the denominator spectrum.
template <LapackScalar T>
std::pair<double, double> NEVPT2DiagonalizeActiveReference(
    std::span<const T> active_h_ref, std::span<T> rotation,
    std::span<double> eigenvalues, bool center, Allocator allocator) {
  const auto n_m = eigenvalues.size();
  const auto nn = ArrayMultiply(n_m, n_m);
  ArrayRequire(n_m && active_h_ref.size() == nn && rotation.size() == nn,
               ArrayErrorCode::kShape);
  const NDArray<const T, 2> h(active_h_ref, {n_m, n_m});
  const NDArray<T, 2> vectors(rotation, {n_m, n_m});
  const NDArray<double, 1> values(eigenvalues, {n_m});
  ArrayCheckOutput(vectors, h);
  ArrayCheckOutput(values, h, vectors);
  double href_scale = 1.;
  for (const auto& el : active_h_ref) {
    href_scale = std::max(href_scale, std::abs(el));
  }
  auto [energies, eigenvectors] =
      HermitianPartEigenpairs(h, allocator, allocator);
  std::ranges::copy(energies.Span(), eigenvalues.begin());
  std::ranges::copy(eigenvectors.Span(), rotation.begin());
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

template <LapackScalar T>
void NEVPT2SolveFICInto(NEVPT2Result<T>& res, NEVPT2ClassStore<T>* disk,
                        const ICMOIntegrals<T>& ints,
                        const ICPreparedBundle<T>& bundle,
                        std::span<const double> eps_i,
                        std::span<const double> eps_e,
                        const NEVPT2Options& options, Allocator allocator,
                        ExecutionContext* context,
                        NEVPT2MPSResults<T> semi_internal) {
  const auto metric_threads =
      context ? ThreadingFor(context->Policy()).outer_threads : 1;
  options.Validate();
  const auto resolved = options.Resolve();
  ArrayRequire(resolved.contraction == NEVPT2Contraction::kFIC,
               ArrayErrorCode::kLayout);
  const auto n_classes = ICClassCount<T>(bundle.class_selection);
  const bool is_ss = (resolved.variant == NEVPT2Variant::kFIC);
  const bool is_msmr = (resolved.variant == NEVPT2Variant::kMSFICMSMR) || is_ss;
  const auto n_m = bundle.n_model, model_size = ArrayMultiply(n_m, n_m);
  ArrayRequire(n_m > 0, ArrayErrorCode::kShape);

  auto r_rot = AllocateSolverBuffer<T>(allocator, model_size);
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

  auto y_total = AllocateSolverBuffer<T>(allocator, model_size);
  auto n_total = AllocateSolverBuffer<T>(allocator, model_size);
  std::ranges::fill(y_total.Span(), T{});
  std::ranges::fill(n_total.Span(), T{});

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
    res.sector_heff[s] = AllocateSolverBuffer<T>(allocator, model_size);
    std::ranges::fill(res.sector_heff[s].Span(), T{});
  }
  res.class_report_count = n_classes;
  PmrResource pmr(allocator);

  // AAAV and CAAA have equal-sized metrics and independent output sectors.
  // On two ranks, solve one each instead of diagonalizing both twice.
  constexpr auto kFirst = ICClassCount<T>() - 2;
  static_assert(ICClassSector<T>(kFirst) == ICSector::kAAAV &&
                ICClassSector<T>(kFirst + 1) == ICSector::kCAAA);
  const auto can_pair = [&] {
    if (disk || !is_msmr || bundle.class_selection != ICClassSelection::kAll ||
        (options.use_symmetry && bundle.has_state_symmetry &&
         bundle.symmetry.IsNontrivial())) {
      return false;
    }
    for (auto c = kFirst; c < n_classes; ++c) {
      const auto& block = bundle.classes[c];
      if (block.TotalActDim() < 512 || !block.n_tuples) {
        return false;
      }
    }
    return true;
  };
  const bool together = n_ranks == 2 && !context->MaxCount(!can_pair());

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

    // Each owner enters exactly one CollectivePhase for the pair.
    const bool paired = together && c >= kFirst;
    if (md == 0 || blk.n_tuples == 0 || (paired && c != kFirst + my_rank)) {
      continue;
    }

    Buffer<T> y_cls, n_cls;
    bool block_dist = false;
    double min_ret_all = std::numeric_limits<double>::infinity();

    bool has_den = false;
    double min_den = std::numeric_limits<double>::infinity();
    double min_abs_den = std::numeric_limits<double>::infinity();
    double max_res = 0.0;
    double max_null = 0.0;
    // A rank-local slab read, allocation or numerical failure must precede
    // the class reductions on every rank.
    CollectivePhase(context, [&] {
      // Audit Dyall commutator restoration ||(R + S H_ref) - (R† + H_ref S)||:
      ArrayRequire(std::isfinite(blk.dyall_restoration_defect),
                   ArrayErrorCode::kNumeric);
      const double rest_limit = 1e-6 * std::max(1.0, href_scale);
      if (blk.dyall_restoration_defect > 1e-9 * std::max(1.0, href_scale) &&
          blk.dyall_restoration_defect <= rest_limit &&
          (paired || my_rank == 0)) {
        msg::println<2>(
            stderr,
            "NEVPT2 warning: class {} Dyall restoration defect {:.3e} > 1e-9",
            rep.name, blk.dyall_restoration_defect);
      }
      ArrayRequire(blk.dyall_restoration_defect <= rest_limit,
                   ArrayErrorCode::kNumeric);

      const auto tuples =
          disk ? std::move(disk->tuples[c])
               : ICEnumerateExternalTuples<T>(c, ints.dims, eps_i, eps_e, &pmr);
      y_cls = AllocateSolverBuffer<T>(allocator, model_size);
      n_cls = AllocateSolverBuffer<T>(allocator, model_size);
      std::ranges::fill(y_cls.Span(), T{});
      std::ranges::fill(n_cls.Span(), T{});

      const auto& sym = bundle.symmetry;
      const bool spilled = disk && !blk.metric.Size();
      const auto matrix = ArrayMultiply(md, md);
      ArrayRequire(
          tuples.size() == blk.n_tuples &&
              blk.source.Size() ==
                  ArrayMultiply(tuples.size(), ArrayMultiply(md, n_m)) &&
              (spilled || (blk.metric.Size() == matrix &&
                           blk.dyall_active.Size() == matrix)),
          ArrayErrorCode::kShape);
      Buffer<std::uint8_t> groups, allowed;
      Buffer<std::size_t> order;
      std::array<std::size_t, 9> starts{};
      if (options.use_symmetry && bundle.has_state_symmetry &&
          sym.IsNontrivial() && md > 1) {
        groups = AllocateSolverBuffer<std::uint8_t>(allocator, md);
        const auto labels = bundle.state_irreps.Span();
        ArrayRequire(labels.size() == n_m, ArrayErrorCode::kShape);
        const auto counts = ICActiveSectorCounts<T>(c, ints.dims, sym, labels,
                                                    groups.Span(), allocator);
        const bool multiple =
            std::ranges::count_if(counts, [](auto n) { return n > 0; }) > 1;
        const auto respects = [&](const Buffer<T>& data) {
          return ICRespectsSectors<T>({data.Span(), {md, md}}, groups.Span(),
                                      groups.Span(), 1e-16);
        };
        // Disk blocks are checked as they are read. For a broken resident
        // symmetry keep the full matrix, including its off-block elements.
        if (multiple &&
            (spilled || (respects(blk.metric) && respects(blk.dyall_active)))) {
          order = AllocateSolverBuffer<std::size_t>(allocator, md);
          starts = ICOrderActiveRows(counts, groups.Span(), order.Span());
          std::array<unsigned, 8> mask{};
          for (auto g = std::uint8_t{}; g < sym.irrep_count; ++g) {
            for (const auto state : labels) {
              mask[g] |= 1U << sym.Multiply(sym.Dual(g), state);
            }
          }
          allowed =
              AllocateSolverBuffer<std::uint8_t>(allocator, tuples.size());
          const auto inact = sym.InactiveIrreps(ints.dims),
                     ext = sym.ExternalIrreps(ints.dims);
          for (auto t = 0UZ; t < tuples.size(); ++t) {
            const auto g =
                ICExternalTupleIrrep<T>(c, tuples[t], inact, ext, sym);
            allowed.Data()[t] = as<std::uint8_t>(mask[g]);
          }
        } else if (multiple) {
          // The sector plan no longer bounds the dense connected solve.
          const auto bytes = NEVPT2MemoryPlan::FICBlockBytes<T>(
              md, n_m, tuples.size(), options.metric.refine_gram, false);
          ArrayRequire(bytes <= allocator.AvailableBytes(),
                       ArrayErrorCode::kWorkspace);
        }
      }
      const bool split = order.Size() != 0;
      if (!split) {
        starts[1] = md;
      }
      const auto sectors = split ? as<std::size_t>(sym.irrep_count) : 1UZ;
      rep.n_blocks = 0;
      for (auto g = 0UZ; g < sectors; ++g) {
        if (starts[g + 1] > starts[g]) {
          ++rep.n_blocks;
        }
      }
      block_dist = n_ranks > 1 && rep.n_blocks >= n_ranks;
      const auto t_start = block_dist || paired ? 0UZ : my_rank,
                 t_step = block_dist || paired ? 1UZ : n_ranks;
      const auto record = [&](const ICMetricSpace<T>& space) {
        const auto& diag = space.Diagnostics();
        rep.kept_active_dim += space.KeptDimension();
        if (space.KeptDimension()) {
          min_ret_all = std::min(min_ret_all, diag.smallest_kept_eigenvalue);
        }
        rep.max_eigenvalue = std::max(rep.max_eigenvalue, diag.max_eigenvalue);
        rep.condition_number =
            std::max(rep.condition_number, diag.condition_number);
        rep.gram_error_before =
            std::max(rep.gram_error_before, diag.gram_error_before_refinement);
        rep.gram_error_after =
            std::max(rep.gram_error_after, diag.orthonormality_defect);
        rep.estimated_precision_floor = std::max(
            rep.estimated_precision_floor, diag.estimated_precision_floor);
      };
      for (auto g = 0UZ, block = 0UZ; g < sectors; ++g) {
        const auto mb = starts[g + 1] - starts[g];
        if (!mb || (block_dist && block++ % n_ranks != my_rank)) {
          continue;
        }
        const auto rows = split ? order.Span().subspan(starts[g], mb)
                                : std::span<std::size_t>{};
        const auto square = ArrayMultiply(mb, mb),
                   rhs_size = ArrayMultiply(mb, n_m);
        Buffer<T> s_sub_buf, f_conn_buf, v_sub_buf;
        if (spilled || split) {
          s_sub_buf = AllocateSolverBuffer<T>(allocator, square);
          f_conn_buf = AllocateSolverBuffer<T>(allocator, square);
          if (spilled) {
#if defined(AUTOQC_USE_HDF5)
            disk->Read(c, rows, groups.Span(), {s_sub_buf.Span(), {mb, mb}},
                       {f_conn_buf.Span(), {mb, mb}}, allocator);
#else
          throw ArrayError(ArrayErrorCode::kBackend);
#endif
          } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (mb >= 128 && omp_get_level() == 0)
#endif
            for (auto i = 0UZ; i < mb; ++i) {
              const auto row = rows[i] * md;
              for (auto j = 0UZ; j < mb; ++j) {
                s_sub_buf.Data()[i * mb + j] = blk.metric.Data()[row + rows[j]];
                f_conn_buf.Data()[i * mb + j] =
                    blk.dyall_active.Data()[row + rows[j]];
              }
            }
          }
        }
        const NDArray<const T, 2> s_blk(
            (s_sub_buf.Size() ? s_sub_buf.Span() : blk.metric.Span()),
            {mb, mb});
        if (split) {
          v_sub_buf = AllocateSolverBuffer<T>(allocator, rhs_size);
        }
        const auto source = [&](auto t) {
          const auto input = blk.source.Span().subspan(t * md * n_m, md * n_m);
          if (!split) {
            return NDArray<const T, 2>(input, {md, n_m});
          }
          for (auto i = 0UZ; i < mb; ++i) {
            std::copy_n(input.data() + rows[i] * n_m, n_m,
                        v_sub_buf.Data() + i * n_m);
          }
          return NDArray<const T, 2>(v_sub_buf.Span(), {mb, n_m});
        };
        const BlasThreadScope threads(ICMetricBlasThreads(context, mb));
        if (is_msmr) {
          const auto* f =
              f_conn_buf.Size() ? f_conn_buf.Data() : blk.dyall_active.Data();
          if (!f_conn_buf.Size()) {
            f_conn_buf = AllocateSolverBuffer<T>(allocator, square);
          }
          for (auto i = 0UZ; i < square; ++i) {
            f_conn_buf.Data()[i] = f[i] - T(e_origin) * s_blk.data()[i];
          }
          const Timer<> t_met;
          const auto metric_sp = ICMetricSpace<T>::Build(
              s_blk, allocator, allocator, options.metric, metric_threads);
          res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
          s_sub_buf = {};
          record(metric_sp);
          const auto r = metric_sp.KeptDimension();
          if (!r) {
            continue;
          }
          const auto x_view = metric_sp.Transform();  // [mb, r]
          auto f_orth_buf = AllocateSolverBuffer<T>(allocator, r * r);
          NDArray<T, 2> f_orth(f_orth_buf.Span(), {r, r});
          if (metric_sp.Diagnostics().refinement_steps > 0) {
            ICMetricExtendedCongruenceInto<T>(
                x_view, NDArray<const T, 2>(f_conn_buf.Span(), {mb, mb}),
                x_view, f_orth, allocator, metric_threads);
          } else {
            auto fx = AllocateSolverBuffer<T>(allocator, mb * r);
            MatmulInto(NDArray<const T, 2>(f_conn_buf.Span(), {mb, mb}), x_view,
                       NDArray<T, 2>(fx.Span(), {mb, r}));
            MatmulInto(x_view.Adjoint(),
                       NDArray<const T, 2>(fx.Span(), {mb, r}), f_orth);
          }
          f_conn_buf = {};
          const Timer<> t_deigh;
          auto [spec, z_buf] =
              HermitianPartEigenpairs(f_orth.AsConst(), allocator, allocator);
          res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
          const NDArray<const T, 2> z_view(z_buf.Span(), {r, r});
          const Timer<> t_slv;

          // [active, tuple, state] admits one GEMM per common rotation.
          // Keep the null-space and relative residual tests local to each
          // tuple.
          const auto elements =
              NEVPT2MemoryPlan::FICPanelElements<T>(rhs_size, tuples.size());
          const auto capacity = elements / rhs_size;
          const auto projected = ArrayMultiply(ArrayMultiply(r, n_m), capacity);
          auto input = AllocateSolverBuffer<T>(allocator, elements);
          auto x = AllocateSolverBuffer<T>(allocator, projected);
          auto y = AllocateSolverBuffer<T>(allocator, projected);
          auto z = AllocateSolverBuffer<T>(allocator, projected);
          std::array<std::size_t, NEVPT2MemoryPlan::kBatch> indices;
          for (auto t = t_start; t < tuples.size();) {
            auto batch = 0UZ;
            for (; t < tuples.size() && batch < capacity; t += t_step) {
              if (!split || (allowed.Data()[t] & (1U << g))) {
                indices[batch++] = t;
              }
            }
            if (!batch) {
              break;
            }
            const auto cols = batch * n_m, rows_all = r * batch;
            for (auto b = 0UZ; b < batch; ++b) {
              const auto v = source(indices[b]);
              max_null =
                  std::max(max_null, metric_sp.CheckNullSpaceRhs(
                                         v, options.metric.null_rhs_tolerance));
              for (auto i = 0UZ; i < mb; ++i) {
                std::copy_n(v.data() + i * n_m, n_m,
                            input.Data() + i * cols + b * n_m);
              }
            }
            const auto by_state = [&](auto& buffer) {
              return NDArray<T, 2>(buffer.Span().first(r * cols),
                                   {rows_all, n_m});
            };
            const auto by_tuple = [&](auto& buffer) {
              return NDArray<T, 2>(buffer.Span().first(r * cols), {r, cols});
            };
            MatmulInto(
                x_view.Adjoint(),
                NDArray<const T, 2>(input.Span().first(mb * cols), {mb, cols}),
                by_tuple(x));
            MatmulInto(by_state(x).AsConst(), r_view, by_state(input));
            MatmulInto(z_view.Adjoint(), by_tuple(input).AsConst(),
                       by_tuple(z));
            for (auto p = 0UZ; p < r; ++p) {
              for (auto b = 0UZ; b < batch; ++b) {
                const auto gap = tuples[indices[b]].delta_orb + options.shift;
                for (auto k = 0UZ; k < n_m; ++k) {
                  const auto den = spec.Data()[p] + gap - e_shifted.Data()[k];
                  ArrayRequire(std::isfinite(den) &&
                                   std::abs(den) >
                                       options.singular_denominator_tolerance,
                               ArrayErrorCode::kNumeric);
                  has_den = true;
                  min_den = std::min(min_den, den);
                  min_abs_den = std::min(min_abs_den, std::abs(den));
                  auto& h = z.Data()[p * cols + b * n_m + k];
                  h = -h / T(den);
                }
              }
            }
            MatmulInto(z_view, by_tuple(z).AsConst(), by_tuple(y));
            MatmulInto(f_orth.AsConst(), by_tuple(y).AsConst(), by_tuple(z));
            for (auto b = 0UZ; b < batch; ++b) {
              const auto gap = tuples[indices[b]].delta_orb + options.shift;
              double res_sq = 0, rhs_sq = 0;
              for (auto p = 0UZ; p < r; ++p) {
                for (auto k = 0UZ; k < n_m; ++k) {
                  const auto idx = p * cols + b * n_m + k;
                  const auto rv = z.Data()[idx] +
                                  T(gap - e_shifted.Data()[k]) * y.Data()[idx] +
                                  input.Data()[idx];
                  res_sq += std::norm(rv);
                  rhs_sq += std::norm(input.Data()[idx]);
                }
              }
              max_res = std::max(
                  max_res, std::sqrt(rhs_sq > 0 ? res_sq / rhs_sq : res_sq));
            }
            MatmulInto(by_state(y).AsConst(), r_view.Adjoint(), by_state(z));
            MatmulInto(by_state(x).AsConst().Adjoint(), by_state(z).AsConst(),
                       NDArray<T, 2>(y_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
            MatmulInto(by_state(z).AsConst().Adjoint(), by_state(z).AsConst(),
                       NDArray<T, 2>(n_cls.Span(), {n_m, n_m}), {}, T{1}, T{1});
          }
          res.profile.solve_seconds += t_slv.Elapsed().wall;
        } else {
          // SS-SR uses one metric per model state in the stable row order.
          const NDArray<const T, 2> f_blk(
              f_conn_buf.Size() ? f_conn_buf.Span() : blk.dyall_active.Span(),
              {mb, mb});
          std::pmr::vector<std::size_t> state_beg(n_m + 1, 0UZ, &pmr);
          for (std::size_t pos = 0; pos < mb; ++pos) {
            const auto k = (split ? rows[pos] : pos) / d;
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
              const auto range = NDArraySlice::Range(kb, kb + dk);
              spaces.push_back(ICMetricSpace<T>::Build(
                  s_blk.SliceAxis(0, range).SliceAxis(1, range), allocator,
                  allocator, options.metric, metric_threads));
            }
            res.profile.metric_eigh_seconds += t_met.Elapsed().wall;
            record(spaces.back());
            offsets[k + 1] = offsets[k] + spaces.back().KeptDimension();
          }
          const auto r_tot = offsets[n_m];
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
              for (auto q = 0UZ; q < dk; ++q) {
                block_tmp.Span()[a * dk + q] =
                    f_blk.At({kb + a, kb + q}) -
                    h_kk * s_blk.At({kb + a, kb + q});
              }
            }
            auto f_kk = AllocateSolverBuffer<T>(allocator, rk * rk);
            if (ref_k) {
              ICMetricExtendedCongruenceInto<T>(
                  xk, NDArray<const T, 2>(block_tmp.Span(), {dk, dk}), xk,
                  NDArray<T, 2>(f_kk.Span(), {rk, rk}), allocator,
                  metric_threads);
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
              const auto s_kj =
                  s_blk.SliceAxis(0, NDArraySlice::Range(kb, kb + dk))
                      .SliceAxis(1, NDArraySlice::Range(jb, jb + dj));
              auto c_kj = AllocateSolverBuffer<T>(allocator, rk * rj);
              const bool ref_j = spaces[j].Diagnostics().refinement_steps > 0;
              if (ref_k || ref_j) {
                ICMetricExtendedCongruenceInto<T>(
                    xk, s_kj, xj, NDArray<T, 2>(c_kj.Span(), {rk, rj}),
                    allocator, metric_threads);
              } else {
                auto sx = AllocateSolverBuffer<T>(allocator, dk * rj);
                MatmulInto(s_kj, xj, NDArray<T, 2>(sx.Span(), {dk, rj}));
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
          f_conn_buf = {};
          const Timer<> t_deigh;
          auto [spec, z_buf] =
              HermitianPartEigenpairs(f_orth.AsConst(), allocator, allocator);
          res.profile.dyall_eigh_seconds += t_deigh.Elapsed().wall;
          const NDArray<const T, 2> z_view(z_buf.Span(), {r_tot, r_tot});

          const Timer<> t_slv;
          auto rhs_vec = AllocateSolverBuffer<T>(allocator, r_tot);
          auto ztrhs = AllocateSolverBuffer<T>(allocator, r_tot);
          auto resp = AllocateSolverBuffer<T>(allocator, r_tot);
          auto fres = AllocateSolverBuffer<T>(allocator, r_tot);
          auto t_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
          auto st_blk = AllocateSolverBuffer<T>(allocator, mb * n_m);
          // st_blk is not live until all state columns have been embedded.
          const auto column = st_blk.Span().first(std::min(mb, d));
          for (auto t = t_start; t < tuples.size(); t += t_step) {
            if (split && !(allowed.Data()[t] & (1U << g))) {
              continue;
            }
            const auto v_src = source(t);
            double null_sq = 0.0;
            for (std::size_t k = 0; k < n_m; ++k) {
              const auto kb = state_beg[k];
              const auto dk = state_beg[k + 1] - kb;
              if (dk == 0) {
                continue;
              }
              const auto v_col = column.first(dk);
              for (std::size_t a = 0; a < dk; ++a) {
                v_col[a] = v_src.At({kb + a, k});
              }
              const double nk = spaces[k].CheckNullSpaceRhs(
                  NDArray<const T, 2>(v_col, {dk, 1}),
                  options.metric.null_rhs_tolerance);
              null_sq += nk * nk;
              const auto rk = spaces[k].KeptDimension();
              if (rk > 0) {
                MatmulInto(spaces[k].Transform().Adjoint(),
                           NDArray<const T, 2>(v_col, {dk, 1}),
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
            max_res =
                std::max(max_res, rhs_sq > 0.0 ? std::sqrt(res_sq / rhs_sq)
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
              const auto col_out = column.first(dk);
              MatmulInto(spaces[k].Transform(),
                         NDArray<const T, 2>(
                             resp.Span().subspan(offsets[k], rk), {rk, 1}),
                         NDArray<T, 2>(col_out, {dk, 1}));
              for (std::size_t a = 0; a < dk; ++a) {
                t_blk.Span()[(kb + a) * n_m + k] = col_out[a];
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
      }
    });
    if (disk) {
      disk->classes[c] = {};
    }
    rep.min_retained_eigenvalue = std::isfinite(min_ret_all) ? min_ret_all : 0.;
    // The choice of sector or tuple distribution also selects the collectives.
    if (n_ranks > 1 && !paired) {
      context->MatchWords(std::array<std::uint64_t, 3>{
          c, rep.n_blocks, block_dist ? 0UZ : rep.kept_active_dim});
    }
    if (!paired && !block_dist && !rep.kept_active_dim) {
      continue;
    }

    if (n_ranks > 1 && !paired) {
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
    if (paired) {
      context->Sum(y_cls.Span());
      context->Sum(n_cls.Span());
    }
    for (auto i = 0UZ; i < model_size; ++i) {
      y_total.Span()[i] += y_cls.Span()[i];
      n_total.Span()[i] += n_cls.Span()[i];
    }
  }
  if (together) {
    for (auto owner = 0; owner < 2; ++owner) {
      auto& item = res.class_reports[kFirst + as<std::size_t>(owner)];
      const auto sec = as<std::size_t>(item.sector);
      context->Broadcast(res.sector_heff[sec].Span(), owner);
      context->Broadcast(std::span(&item.kept_active_dim, 1), owner);
      // Only numeric fields computed by the owner cross the wire.
      const auto share = [&](auto&... fields) {
        std::array values{fields...};
        context->Broadcast(std::span(values), owner);
        auto i = 0UZ;
        ((fields = values[i++]), ...);
      };
      share(item.energy, item.min_denominator, item.min_abs_denominator,
            item.max_residual, item.max_null_rhs, item.min_retained_eigenvalue,
            item.max_eigenvalue, item.condition_number, item.gram_error_before,
            item.gram_error_after, item.estimated_precision_floor);
      res.sector_energies[sec] = item.energy;
    }
  }

  NEVPT2AccumulateSemiInternal<T>(res, std::move(semi_internal), options,
                                  y_total.Span(), n_total.Span());
  NEVPT2FinalizeFIC<T>(res, bundle.h_ref.Span(), y_total.Span(), n_total.Span(),
                       options, allocator);
}

// Reuse the active bundle across model subsets, contractions and shifts.
template <LapackScalar T>
NEVPT2Result<T> SolveFICOrMSFICFromPrepared(
    const ICMOIntegrals<T>& ints, const ICPreparedBundle<T>& bundle,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context, NEVPT2MPSResults<T> semi_internal = {}) {
  const Timer<> timer;
  NEVPT2Result<T> res;
  NEVPT2SolveFICInto<T>(res, nullptr, ints, bundle, eps_i, eps_e, options,
                        allocator, context, std::move(semi_internal));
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
void NEVPT2RestoreActiveBlocks(ScratchFile& file, IOPlan<T, 2>& io,
                               Allocator allocator, ICPreparedBundle<T>& bundle,
                               NEVPT2ProfileReport& profile) {
  const auto n_m = bundle.n_model;
  const auto active_h_ref = bundle.active_h_ref.Span();
  const Timer<> t_restore;
  for (auto c = 0UZ; c < ICClassCount<T>(bundle.class_selection); ++c) {
    auto& blk = bundle.classes[c];
    const auto d = blk.d_act;
    if (!d) {
      continue;
    }
    if (blk.metric.Size()) {
      ICRestoreActiveClass(
          bundle, c, ICPrepareFlags<>{.need_metric = true, .need_dyall = true});
      continue;
    }
    // Two accumulators and one reusable I/O tile suffice. Finish S H and
    // H S before reusing the tile for the two raw commutator blocks.
    const auto mn = NEVPT2BlockDatasetName("metric", c);
    const auto dn = NEVPT2BlockDatasetName("dyall", c);
    auto m_ds = file.Open<T, 2>(mn.data());
    auto d_ds = file.Open<T, 2>(dn.data());
    const auto size = ArrayMultiply(d, d);
    auto buffers = AllocateSolverBuffer<T>(allocator, ArrayMultiply(3, size));
    const NDArray<T, 2> tile(buffers.Span().first(size), {d, d});
    const NDArray<T, 2> se(buffers.Span().subspan(size, size), {d, d});
    const NDArray<T, 2> es(buffers.Span().last(size), {d, d});
    double mh = 0., re = 0.;
    for (auto bi = 0UZ; bi < n_m; ++bi) {
      for (auto kj = bi; kj < n_m; ++kj) {
        FillInto(se, T{});
        FillInto(es, T{});
        for (auto l = 0UZ; l < n_m; ++l) {
          const auto h_lk = active_h_ref[l * n_m + kj],
                     h_bl = active_h_ref[bi * n_m + l];
          const bool diagonal = bi == l && l == kj;
          if (h_lk != T{} || diagonal) {
            m_ds.ReadBlockInto({bi * d, l * d}, tile, io);
            if (diagonal) {
              for (auto a = 0UZ; a < d; ++a) {
                for (auto b = a; b < d; ++b) {
                  mh = std::max(mh, std::abs(tile.At({a, b}) -
                                             ArrayConjugate(tile.At({b, a}))));
                }
              }
            }
            for (auto idx = 0UZ; idx < size; ++idx) {
              se.data()[idx] += tile.data()[idx] * h_lk;
            }
          }
          if (h_bl != T{}) {
            if (!diagonal) {
              m_ds.ReadBlockInto({l * d, kj * d}, tile, io);
            }
            for (auto idx = 0UZ; idx < size; ++idx) {
              es.data()[idx] += h_bl * tile.data()[idx];
            }
          }
        }
        d_ds.ReadBlockInto({bi * d, kj * d}, tile, io);
        for (auto idx = 0UZ; idx < size; ++idx) {
          se.data()[idx] += tile.data()[idx];
        }
        if (bi != kj) {
          d_ds.ReadBlockInto({kj * d, bi * d}, tile, io);
        }
        for (auto mu = 0UZ; mu < d; ++mu) {
          for (auto nu = bi == kj ? mu : 0UZ; nu < d; ++nu) {
            const auto fr = se.At({mu, nu});
            const auto fl = ArrayConjugate(tile.At({nu, mu})) + es.At({mu, nu});
            re = std::max(re, std::abs(fr - fl));
            const auto fd = T{0.5} * (fr + fl);
            se.At({mu, nu}) = fd;
            if (bi == kj && mu != nu) {
              se.At({nu, mu}) = ArrayConjugate(fd);
            }
          }
        }
        d_ds.WriteBlock({bi * d, kj * d}, se.AsConst(), io);
        if (bi != kj) {
          d_ds.WriteBlock({kj * d, bi * d}, se.AsConst().Adjoint(), io);
        }
      }
    }
    blk.metric_herm_defect = mh;
    blk.dyall_restoration_defect = re;
  }
  profile.restore_seconds += t_restore.Elapsed().wall;
}

// Stream one RDM pair and its Wick outputs at a time.
template <LapackScalar T>
template <ICClassSelection selection>
void NEVPT2ClassStore<T>::StreamPairs(Allocator allocator,
                                      const ICMOIntegrals<T>& ints,
                                      const ICReference<T>& ref,
                                      const NEVPT2Options& options,
                                      const NEVPT2MemoryPlan& plan,
                                      NEVPT2ProfileReport& profile,
                                      ExecutionContext* context) {
  const bool diagonal_only = diagonal;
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
    const auto d = classes[c].d_act;
    auto& blk = classes[c];
    if (blk.metric.Size()) {
      const auto md = blk.TotalActDim();
      auto& dst = is_dyall ? (diagonal_only ? blk.dyall_diag : blk.dyall_active)
                           : blk.metric;
      const auto stride = is_dyall && diagonal_only ? d : md;
      const auto offset = is_dyall && diagonal_only ? 0UZ : kj * d;
      for (auto mu = 0UZ; mu < d; ++mu) {
        for (auto nu = 0UZ; nu < d; ++nu) {
          const T value = tile.At({mu, nu});
          dst.Data()[(bi * d + mu) * stride + offset + nu] = value;
          if (write_adj && bi != kj) {
            dst.Data()[(kj * d + nu) * md + bi * d + mu] =
                ArrayConjugate(value);
          }
        }
      }
      return;
    }
    const auto nm = NEVPT2BlockDatasetName(is_dyall ? "dyall" : "metric", c);
    auto ds = file.Open<T, 2>(nm.data());
    ds.WriteBlock({bi * d, diagonal_only && is_dyall ? 0UZ : kj * d}, tile, io);
    if (write_adj && bi != kj) {
      ds.WriteBlock({kj * d, bi * d}, tile.Adjoint(), io);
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
        ooc_op_ir[c] =
            AllocateSolverBuffer<std::uint8_t>(allocator, classes[c].d_act);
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
              AllocateSolverBuffer<std::size_t>(allocator, classes[c].d_act);
          ooc_op_phase[c] =
              AllocateSolverBuffer<T>(allocator, classes[c].d_act);
          ICActiveOperatorKramersMapInto<T>(
              c, na, ref.active_kramers_partners.Span(),
              ref.active_kramers_phases.Span(), ooc_op_partner[c].Span(),
              ooc_op_phase[c].Span());
        }
      }
    }

    ooc_pairs = ooc_tr_rdm ? ICEnumerateKramersPairOrbits(
                                 n_m, ooc_tr_audit.state_partner.Span(), &pmr)
                           : ICEnumerateStatePairs(n_m, &pmr);
  };
  CollectivePhase(context, prepare);
  profile.tr_rdm_dedup_used = ooc_tr_rdm;
  profile.tr_operator_reuse_used = ooc_tr_ops;
  const auto ranks = context ? as<std::size_t>(context->Size()) : 1UZ;
  const auto owner = [&](std::size_t i) { return as<int>(i % ranks); };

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
      const auto d = classes[c].d_act;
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
                const auto d = classes[c].d_act;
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
                const auto d = classes[c].d_act;
                const auto nt = tuples[c].size();
                if (nt == 0 || d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, nt * d);
                std::ranges::fill(tmp.Span(), T{});
                NDArray<T, 2> gathered(tmp.Span(), {nt, d});
                ICGatherChannelsToClass<T>(c, tuples[c], ints.dims, ch_views,
                                           gathered);
                const auto md = n_m * d;
                for (std::size_t t = 0; t < nt; ++t) {
                  for (std::size_t mu = 0; mu < d; ++mu) {
                    classes[c]
                        .source.Span()[(t * md + (b * d + mu)) * n_m + k] =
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

    const auto apply = [&](std::size_t b, std::size_t k,
                           const ICReferenceRDM<T>& rdm, const Timer<>& t_rdm) {
      profile.rdm_seconds += t_rdm.Elapsed().wall;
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
              run_pair(k, b, rdm, true, false, true, true, false, !same_as_fwd,
                       pk, pb);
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
    };
    // Native MPS collection is collective. Independent CI pairs need only
    // their owner's wavefunction and a single final exchange.
    if (ref.source) {
      ArrayRequire(context, ArrayErrorCode::kThread);
      for (auto i = 0UZ; i < ooc_pairs.size(); ++i) {
        const auto [b, k] = ooc_pairs[i];
        const Timer<> t_rdm;
        const auto rdm = ref.CollectRDM(b, k, kRank, allocator, *context,
                                        plan.rdm_layout, owner(i));
        CollectivePhase(context, [&] {
          if (context->Rank() == owner(i)) {
            apply(b, k, rdm, t_rdm);
          }
        });
      }
    } else {
      CollectivePhase(context, [&] {
        for (auto i = context ? as<std::size_t>(context->Rank()) : 0UZ;
             i < ooc_pairs.size(); i += ranks) {
          const auto [b, k] = ooc_pairs[i];
          const Timer<> t_rdm;
          const auto rdm =
              ref.ComputeRDM(b, k, kRank, allocator, nullptr, plan.rdm_layout,
                             ooc_sym_ptr, ooc_active_ir);
          apply(b, k, rdm, t_rdm);
        }
      });
    }
    profile.rdm_generation_count += ooc_pairs.size();
  }

  // The existing block solvers need complete class matrices on their local
  // rank. Exchange derived data in place, keeping spilled classes tiled.
  if (ranks > 1) {
    profile.rdm_peak_bytes = context->MaxCount(profile.rdm_peak_bytes);
    for (std::size_t c = 0; c < kClasses; ++c) {
      auto& blk = classes[c];
      if (!blk.d_act) {
        continue;
      }
      context->Sum(blk.source.Span());
      if (blk.metric.Size()) {
        context->Sum(blk.metric.Span());
        context->Sum(
            (diagonal_only ? blk.dyall_diag : blk.dyall_active).Span());
        continue;
      }
      const auto d = classes[c].d_act;
      Buffer<T> slab;
      context->Validate([&] {
        slab = AllocateSolverBuffer<T>(allocator, ArrayMultiply(d, d));
      });
      const NDArray<T, 2> tile(slab.Span(), {d, d});
      for (const auto section : {"metric", "dyall"}) {
        const auto name = NEVPT2BlockDatasetName(section, c);
        const bool diagonal_tile =
            diagonal_only && std::string_view(section) == "dyall";
        // Only the writer reads the file. All partners of an orbit share it.
        for (auto i = 0UZ; i < ooc_pairs.size(); ++i) {
          const auto [b, k] = ooc_pairs[i];
          if (diagonal_tile && b != k) {
            continue;
          }
          const auto copy = [&](std::size_t row, std::size_t col) {
            const std::array offset{row * d, diagonal_tile ? 0UZ : col * d};
            CollectivePhase(context, [&] {
              if (context->Rank() == owner(i)) {
                file.Open<T, 2>(name.data()).ReadBlockInto(offset, tile, io);
              }
            });
            context->Broadcast(slab.Span(), owner(i));
            CollectivePhase(context, [&] {
              if (context->Rank() != owner(i)) {
                file.Open<T, 2>(name.data())
                    .WriteBlock(offset, tile.AsConst(), io);
              }
            });
          };
          const auto send_pair = [&](std::size_t a, std::size_t z) {
            copy(a, z);
            if (z != a) {
              copy(z, a);
            }
          };
          send_pair(b, k);
          if (ooc_tr_rdm) {
            const auto pb = ooc_tr_audit.state_partner.Data()[b];
            const auto pk = ooc_tr_audit.state_partner.Data()[k];
            if (!((pb == b && pk == k) || (pb == k && pk == b))) {
              send_pair(pb, pk);
            }
          }
        }
      }
    }
  }
}

// Each rank restores its active matrices in bounded tiles. The solver
// consumes each disk class once and releases it before reading the next.
template <LapackScalar T>
NEVPT2Result<T> RunFICOrMSFICNEVPT2OutOfCore(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    std::span<const double> eps_i, std::span<const double> eps_e,
    const NEVPT2Options& options, const NEVPT2MemoryPlan& plan,
    Allocator allocator, ExecutionContext* context,
    NEVPT2MPSResults<T> semi_internal = {}) {
  const Timer<> timer;
  ArrayRequire(plan.fits_out_of_core && plan.io_bytes,
               ArrayErrorCode::kWorkspace);
  NEVPT2Result<T> res;
  ICPreparedBundle<T> bundle;
  std::optional<NEVPT2ClassStore<T>> disk;
  CollectivePhase(context, [&] {
    bundle = ICModelBundle(ints, ref, plan.class_selection, allocator);
    disk.emplace(context, allocator, options, plan, bundle, ints.dims,
                 ref.n_states, eps_i, eps_e);
  });
  disk->Prepare(allocator, ints, ref, options, plan, res.profile, context);
  CollectivePhase(context, [&] {
    NEVPT2RestoreActiveBlocks<T>(disk->file, disk->io, allocator, bundle,
                                 res.profile);
  });
  NEVPT2SolveFICInto<T>(res, &*disk, ints, bundle, eps_i, eps_e, options,
                        allocator, context, std::move(semi_internal));
  CollectivePhase(context, [&] { disk->Finish(res.profile); });
  res.profile.rdm_layout_used = plan.rdm_layout;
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
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt,
    ICMOIntegrals<T>* owned = nullptr) {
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
  ICMOIntegrals<T> ints;
  CollectivePhase(context, [&] {
    ArrayRequire(!owned || owned == &ints_in, ArrayErrorCode::kLayout);
    ints = owned ? std::move(*owned) : ints_in.Clone(allocator);
  });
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

  const auto selection = options.ClassSelection();
  const auto largest = ICLargestActiveBlocks(ints, ref, options.use_symmetry,
                                             allocator, selection);
  const auto plan = NEVPT2EstimatePlan<T>(
      ints.dims, n_m, 1, options, context, selection,
      std::span(largest).first(ICClassCount<T>(selection)));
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
    prep_flags.operand_cache_bytes = options.operand_cache_bytes;
    if (plan.effective_budget_bytes < (1UZ << 40)) {
      const auto avail =
          plan.UsableBytes() - plan.resident_bundle_bytes - plan.tuple_bytes;
      prep_flags.pair_parallel_budget_bytes = avail;
      prep_flags.operand_cache_bytes =
          options.operand_cache_bytes
              ? std::min(avail - plan.rdm_pair_bytes,
                         options.operand_cache_bytes)
              : std::min({256UZ << 20, avail / 4, avail - plan.rdm_pair_bytes});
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

template <LapackScalar T, NEVPT2Contraction fixed = NEVPT2Contraction::kAuto>
NEVPT2Result<T> RunNEVPT2WithFrame(
    ICMOIntegrals<T>&& molecular, const ICMOIntegrals<T>* borrowed,
    const ICReference<T>& ref, const NEVPT2Options& options,
    Allocator allocator, ExecutionContext* context,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  const auto& ints = borrowed ? *borrowed : molecular;
  auto* owned = borrowed ? nullptr : &molecular;
  options.Validate();
  const auto resolved = options.Resolve();
  NEVPT2RequireMPS(ref, options, context);
  const auto requests_before =
      options.ClassSelection() == ICClassSelection::kAll
          ? 0UZ
          : ref.source->Profile().native_rank_requests[4];
  auto result = [&]() -> NEVPT2Result<T> {
    if constexpr (fixed != NEVPT2Contraction::kAuto) {
      ArrayRequire(resolved.contraction == fixed, ArrayErrorCode::kLayout);
    }
    if constexpr (fixed != NEVPT2Contraction::kFIC) {
      if (fixed == NEVPT2Contraction::kSC ||
          resolved.contraction == NEVPT2Contraction::kSC) {
        return RunSCOrQDSCNEVPT2<T>(ints, ref, options, allocator, context,
                                    owned);
      }
    }
    if constexpr (fixed != NEVPT2Contraction::kSC) {
      return RunFICOrMSFICNEVPT2<T>(ints, ref, options, allocator, context,
                                    external_sa_rdm1, owned);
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

// Unified integral-level NEVPT2 entry point (scalar & spinor, all 6 modes).
template <LapackScalar T>
NEVPT2Result<T> RunNEVPT2(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const NEVPT2Options& options, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  return RunNEVPT2WithFrame<T>({}, &ints, ref, options, allocator, context,
                               external_sa_rdm1);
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
    ArrayRequire(preparation_budget_ != nullptr, ArrayErrorCode::kLayout);
    const auto used = preparation_budget_->Stats().live_bytes;
    const auto native = mps_reference_ ? native_reservation_bytes_ : 0UZ;
    auto cap = std::min(preparation_budget_->Limit(),
                        options.memory_budget_bytes
                            ? options.memory_budget_bytes -
                                  std::min(native, options.memory_budget_bytes)
                            : kMaxAllocation);
    if (context.MemoryLimit()) {
      cap = std::min(
          cap, context.MemoryLimit() - std::min(native, context.MemoryLimit()));
    }
    auto remaining = cap - std::min(used, cap);
    if (resource_owner_) {
      const auto free = resource_owner_->AvailableBytes();
      remaining = std::min(remaining, free - std::min(native, free));
    }
    const auto limit = mps_reference_
                           ? mps_reference_->SolverLimit(context, remaining)
                           : ICCommonCapacity(&context, remaining);
    const auto memory =
        ICMakeBudget(context, allocator_, limit, resource_owner_);
    const auto allocator = memory->GetAllocator();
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
      const auto usable =
          std::min({workspace_limit_, options.workspace_limit, limit});
      std::optional<ICReference<T>> sub_ref;
      if (!model_subset.empty()) {
        sub_ref.emplace(
            full_ref.Subset(model_subset, ints_, allocator, &context));
      }
      const auto& ref = sub_ref ? *sub_ref : full_ref;
      if (resolved.contraction == NEVPT2Contraction::kSC) {
        auto effective = options;
        effective.workspace_limit = usable;
        effective.memory_budget_bytes = usable;
        auto result = RunNEVPT2<T>(ints_, ref, effective, allocator, &context);
        result.resource_owner = resource_owner_;
        result.iteration_owner = memory;
        result.wall_seconds = timer.Elapsed().wall;
        return result;
      }
      auto effective = options;
      effective.memory_budget_bytes = usable;
      effective.workspace_limit = usable;
      const auto plan =
          NEVPT2EstimatePlan<T>(ints_.dims, ref.n_states, 1, effective,
                                &context, options.ClassSelection());
      // Reusing the whole bundle has already paid for the tuple and class
      // buffers.
      const bool resident =
          bundle_.n_model &&
          (model_subset.empty()
               ? std::max(plan.irreducible_eigh_bytes,
                          plan.response_workspace_floor_bytes) <=
                     plan.UsableBytes()
               : plan.fits_in_core);
      const bool use_disk =
          !resident || options.storage == NEVPT2Storage::kOutOfCore;
      context.Require(use_disk ? options.storage != NEVPT2Storage::kInCore &&
                                     plan.fits_out_of_core &&
                                     HdfStorageAvailable() &&
                                     ScratchFilesystemAvailable()
                               : resident,
                      ArrayErrorCode::kWorkspace);
      auto correction =
          NEVPT2SolveSemiInternal(ints_, ref, eps_i_.Span(), eps_e_.Span(),
                                  effective, &context, allocator, usable);
      auto result = [&] {
#if defined(AUTOQC_USE_HDF5)
        if (use_disk) {
          auto disk_plan = plan;
          disk_plan.spill_threshold_bytes = 0;
          return RunFICOrMSFICNEVPT2OutOfCore<T>(
              ints_, ref, eps_i_.Span(), eps_e_.Span(), effective, disk_plan,
              allocator, &context, std::move(correction));
        }
#endif
        std::optional<ICPreparedBundle<T>> subset;
        if (!model_subset.empty()) {
          subset.emplace(
              ICSubsetPreparedBundle<T>(bundle_, model_subset, allocator));
        }
        auto resident = SolveFICOrMSFICFromPrepared<T>(
            ints_, subset ? *subset : bundle_, eps_i_.Span(), eps_e_.Span(),
            effective, allocator, &context, std::move(correction));
        resident.profile.AccumulatePrepare(bundle_.profile);
        return resident;
      }();
      result.profile.native_rdm = ref.source->Profile();
      result.native_rank4_requests =
          result.profile.native_rdm.native_rank_requests[4] - before;
      ArrayRequire(result.native_rank4_requests == 0, ArrayErrorCode::kBackend);
      result.resource_owner = resource_owner_;
      result.iteration_owner = memory;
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
                                              eps_e_.Span(), options, allocator,
                                              &context);
      }
      const auto sub =
          ICSubsetPreparedBundle<T>(bundle_, model_subset, allocator);
      return SolveFICOrMSFICFromPrepared<T>(ints_, sub, eps_i_.Span(),
                                            eps_e_.Span(), options, allocator,
                                            &context);
    }();
    result.profile.AccumulatePrepare(bundle_.profile);
    result.profile.native_rdm = native_rdm_;
    result.resource_owner = resource_owner_;
    result.iteration_owner = memory;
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
  std::shared_ptr<BudgetAllocator<true>> preparation_budget_;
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

template <class HF, class Spin, MCSCFActiveBackend backend, class Solver>
class CASSCF;

using FIC = std::integral_constant<NEVPT2Contraction, NEVPT2Contraction::kFIC>;

// High-level molecular NEVPT2 facade composable directly from an accepted
// AutoQC HF + MCSCFResult (no manual allocator or RDM creation required).
template <class HF, std::size_t targets, LapackScalar T>
class NEVPT2 {
 public:
  template <class Spin, MCSCFActiveBackend backend, class Solver>
  explicit NEVPT2(const CASSCF<HF, Spin, backend, Solver>& mc)
    requires(targets == 1 && backend != MCSCFActiveBackend::kDMRG)
      : NEVPT2(mc.MeanField(), mc.LatestResult()) {}
  template <class Spin, MCSCFActiveBackend backend, class Solver>
  NEVPT2(const CASSCF<HF, Spin, backend, Solver>&&) = delete;

  NEVPT2(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : NEVPT2(hf, ICMCSCFReference<targets, T>{mcscf}) {}

  NEVPT2(const HF& hf, ICMCSCFReference<targets, T> input)
      : hf_(hf), mcscf_(input.result), reference_(std::move(input)) {}

  NEVPT2Prepared<T> Prepare(ExecutionContext& context,
                            const NEVPT2Options& options = {}) const {
    const Timer<> timer;
    options.Validate();
    const auto resolved = options.Resolve();
    const auto classes = options.ClassSelection();
    const bool hybrid = classes != ICClassSelection::kAll;
    ArrayRequire(hybrid || resolved.contraction == NEVPT2Contraction::kFIC,
                 ArrayErrorCode::kLayout);
    ArrayRequire(!hybrid || (reference_.factory &&
                             NEVPT2HasMPSBackend(options.semi_internal_solver)),
                 ArrayErrorCode::kBackend);
    const auto native_reservation = reference_.ReserveNative(context);
    const auto memory =
        reference_.CreateBudget(context, options.memory_budget_bytes);
    const auto allocator = memory->GetAllocator();
    auto ints = BuildIntegrals(context, options, classes, *memory);
    const auto cache =
        reference_.factory ? std::min(memory->Limit() / 32, 32UZ << 20) : 0UZ;
    auto full_ref =
        reference_.Prepare(ints, allocator, context,
                           {cache, options.storage == NEVPT2Storage::kOutOfCore,
                            options.scratch_dir, ICDyallRDMRank(classes)});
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
    const auto available =
        full_ref.SolverLimit(context, memory->AvailableBytes());
    const auto workspace = std::min(options.workspace_limit, available);
    NEVPT2Prepared<T> out(mcscf_.reference.Molecule().GetAllocator());
    out.preparation_budget_ = memory;
    const auto prepare = [&]<ICClassSelection selection> {
      ICPrepareFlags<selection> flags;
      flags.need_dyall = true;
      flags.use_symmetry_blocking = options.use_symmetry;
      flags.time_reversal = options.time_reversal;
      if (hybrid) {
        flags.rdm_layout =
            NEVPT2ResolveRDMLayout<T>(options.rdm_layout, full_ref.n_active);
      }
      return ICPrepareBundle<T>(ints, full_ref, flags, eps_i.Span(),
                                eps_e.Span(), allocator, &context, workspace);
    };
    if (hybrid) {
      auto effective = options;
      effective.memory_budget_bytes = workspace;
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
    if (hybrid) {
      out.mps_reference_.emplace(std::move(full_ref));
    }
    out.extra_frozen_ = options.extra_frozen;
    out.semi_internal_solver_ = options.semi_internal_solver;
    out.prepared_method_ = resolved.method;
    out.prepared_contraction_ = resolved.contraction;
    out.state_index_ = options.state_index;
    out.native_reservation_bytes_ = mcscf_.native_reservation_bytes;
    out.workspace_limit_ = workspace;
    out.semicanonicalize_ = options.semicanonicalize;
    out.prep_seconds_ = timer.Elapsed().wall;
    return out;
  }

  template <NEVPT2Contraction contraction>
  NEVPT2Result<T> Run(
      std::integral_constant<NEVPT2Contraction, contraction>) const {
    return RunLocal<contraction>({.contraction = contraction});
  }
  template <NEVPT2Contraction contraction>
  NEVPT2Result<T> Run(
      ExecutionContext& context,
      std::integral_constant<NEVPT2Contraction, contraction>) const {
    return RunBound<contraction>(context, {.contraction = contraction}, {});
  }

  NEVPT2Result<T> Run(const NEVPT2Options& options = {}) const {
    return RunLocal<NEVPT2Contraction::kAuto>(options);
  }

  NEVPT2Result<T> Run(ExecutionContext& context,
                      const NEVPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    return RunBound<NEVPT2Contraction::kAuto>(context, options, model_subset);
  }

 private:
  template <NEVPT2Contraction fixed>
  NEVPT2Result<T> RunLocal(const NEVPT2Options& options) const {
    if (reference_.bound_context) {
      ArrayRequire(!reference_.lifetime.expired(), ArrayErrorCode::kLayout);
      return RunBound<fixed>(*reference_.bound_context, options, {});
    }
    Runtime runtime;
    ExecutionContext context(runtime, SCFLocalExecution(hf_));
    auto res = RunBound<fixed>(context, options, {});
    context.Close();
    runtime.Shutdown();
    return res;
  }

  template <NEVPT2Contraction fixed>
  NEVPT2Result<T> RunBound(ExecutionContext& context,
                           const NEVPT2Options& options,
                           std::span<const std::size_t> model_subset) const {
    options.Validate();
    const auto selection = fixed == NEVPT2Contraction::kAuto
                               ? options.ClassSelection()
                               : ICClassSelection::kAll;
    const bool hybrid = selection != ICClassSelection::kAll;
    ArrayRequire(!hybrid || (reference_.factory &&
                             NEVPT2HasMPSBackend(options.semi_internal_solver)),
                 ArrayErrorCode::kBackend);
    const auto native_reservation = reference_.ReserveNative(context);
    const auto memory =
        reference_.CreateBudget(context, options.memory_budget_bytes);
    const auto allocator = memory->GetAllocator();
    const Timer<> t_ao2mo;
    auto ints = BuildIntegrals(context, options, selection, *memory);
    const double ao2mo_sec = t_ao2mo.Elapsed().wall;
    const auto cache =
        reference_.factory ? std::min(memory->Limit() / 32, 32UZ << 20) : 0UZ;
    const auto full_ref =
        reference_.Prepare(ints, allocator, context,
                           {cache, options.storage == NEVPT2Storage::kOutOfCore,
                            options.scratch_dir, ICDyallRDMRank(selection)});
    std::optional<ICReference<T>> subset;
    std::optional<NDArray<const T, 2>> ensemble;
    if (!model_subset.empty()) {
      const auto method = options.Resolve().method;
      ArrayRequire(method != NEVPT2Method::kSS ||
                       (model_subset.size() == 1 && options.state_index == 0),
                   ArrayErrorCode::kLayout);
      subset.emplace(full_ref.Subset(model_subset, ints, allocator, &context));
      if (method == NEVPT2Method::kMS) {
        ensemble = NDArray<const T, 2>(full_ref.sa_rdm1.Span(),
                                       {full_ref.n_active, full_ref.n_active});
      }
    }
    auto effective = options;
    effective.memory_budget_bytes =
        full_ref.SolverLimit(context, memory->AvailableBytes());
    auto result = RunNEVPT2WithFrame<T, fixed>(
        std::move(ints), nullptr, subset ? *subset : full_ref, effective,
        allocator, &context, ensemble);
    result.iteration_owner = memory;
    result.profile.ao2mo_seconds = ao2mo_sec;
    result.resource_owner = mcscf_.reference.Molecule().ResourceOwner();
    return result;
  }

  ICMOIntegrals<T> BuildIntegrals(ExecutionContext& context,
                                  const NEVPT2Options& options,
                                  ICClassSelection selection,
                                  BudgetAllocator<true>& memory) const {
    const auto partition =
        reference_.Partition(context, memory, options.extra_frozen);
    context.Validate([&] {
      NEVPT2MemoryPlan::MinimumMemory<T>(partition.Dims(), selection,
                                         options.rdm_layout)
          .Require(memory.AvailableBytes());
    });
    return ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf_, partition, ICIntegralDemand::kNEVPT2,
        memory.GetAllocator(), options.integral_backend);
  }

  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
  ICMCSCFReference<targets, T> reference_;
};

template <class HF, std::size_t targets, LapackScalar T>
NEVPT2(const HF&, const MCSCFResult<targets, T>&) -> NEVPT2<HF, targets, T>;

template <class HF, class Spin, MCSCFActiveBackend backend, class Solver>
NEVPT2(const CASSCF<HF, Spin, backend, Solver>&)
    -> NEVPT2<HF, 1, typename HF::Scalar>;

}  // namespace autoqc
#endif  // AUTOQC_NEVPT2_NEVPT2_HPP
