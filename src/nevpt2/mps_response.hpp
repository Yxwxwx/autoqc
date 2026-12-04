#ifndef AUTOQC_NEVPT2_MPS_RESPONSE_HPP
#define AUTOQC_NEVPT2_MPS_RESPONSE_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "ic/integrals.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <algorithm>
#include <block2.hpp>
#include <complex>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ci/dmrg_big_site.hpp"
#include "ci/dmrg_mps_norm.hpp"
#include "ci/dmrg_response.hpp"
#include "ic/reference.hpp"
#include "utils/cast.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"
#endif

namespace autoqc {

enum class NEVPT2SemiInternalSolver : std::uint8_t {
  kInternalContraction,
  kMPS,
  kBigSiteMPS,
};

constexpr bool NEVPT2HasMPSBackend(NEVPT2SemiInternalSolver solver) noexcept {
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#ifdef _USE_BIG_SITE
  if (solver == NEVPT2SemiInternalSolver::kBigSiteMPS) {
    return true;
  }
#endif
  return solver == NEVPT2SemiInternalSolver::kMPS;
#else
  (void)solver;
  return false;
#endif
}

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

struct NEVPT2MPSColumnReport {
  std::size_t bond_dimension, sweeps;
  double discarded_weight, source_norm, global_residual;
  double reference_norm_defect, reference_residual, functional_difference;
  double normalized_reference_residual, source_reference_seconds;
  double mpo_seconds, sweep_seconds, residual_seconds, expectation_seconds;
  double last_sweep_partition_io_seconds, last_sweep_native_mpi_seconds;
  std::size_t stack_reserved_bytes, environment_stack_estimate_bytes;
  std::size_t last_sweep_stack_peak_bytes;
  std::size_t workspace_peak_bytes, external_workspace_reserved_bytes;
  double occupation_leakage;
  std::size_t one_site_sweeps;
};

template <LapackScalar T>
struct NEVPT2MPSClassResult {
  Buffer<T> coupling;
  Buffer<T> overlap;
  Buffer<T> functional_defect;
  // Diagnostics are indexed by the actual solved columns: MS energy
  // eigenvectors within each compatible block, or the physical SS/QD rows.
  Buffer<NEVPT2MPSColumnReport> columns;
  Buffer<double> column_active_energies;
};

template <LapackScalar T>
using NEVPT2MPSResults = std::array<NEVPT2MPSClassResult<T>, 2>;

inline constexpr std::array kNEVPT2MPSClasses{ICSector::kAAAV, ICSector::kCAAA};

template <LapackScalar T>
std::size_t NEVPT2ResponseReservation(std::size_t active,
                                      std::size_t spectators, std::size_t bond,
                                      bool fused) {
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

// Operators in the [I,A] or [A,E] chain, with g in the existing ICMO
// convention. Four indices are in creation, creation, annihilation,
// annihilation order. Spin-free terms are spin summed by the native adapter.
template <LapackScalar T>
struct NEVPT2SemiInternalProblem {
  const ICMOIntegrals<T>& integrals;
  ICSector sector;
  std::span<const double> spectator_energies;

  bool HasCore() const noexcept {
    return sector == ICSector::kCAAA;
  }

  std::size_t ActiveSites() const noexcept {
    return integrals.dims.n_active;
  }

  std::size_t SpectatorSites() const noexcept {
    return spectator_energies.size();
  }

  std::size_t CoreSites() const noexcept {
    return HasCore() ? SpectatorSites() : 0;
  }

  std::size_t LabelOffset() const noexcept {
    return HasCore() ? 0 : integrals.dims.n_inactive;
  }

  std::size_t Sites() const {
    return ArraySizeAdd(ActiveSites(), SpectatorSites());
  }

  void Validate() const {
    ArrayRequire(sector == ICSector::kAAAV || HasCore(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        ActiveSites() != 0 &&
            SpectatorSites() == (HasCore() ? integrals.dims.n_inactive
                                           : integrals.dims.n_external),
        ArrayErrorCode::kShape);
    for (auto value : spectator_energies) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    }
  }

  // The closed-shell energy is removed from K and H_P together. In CAAA
  // the occupied spectator sum must still be subtracted from K.
  double DyallConstant() const {
    double constant = 0.;
    if (HasCore()) {
      constexpr double occupation = ICMOIntegrals<T>::kSpinor ? 1. : 2.;
      for (const auto energy : spectator_energies) {
        constant -= occupation * energy;
      }
    }
    return constant;
  }

  template <class Add>
  void ForEachDyallTerm(Add&& add) const {
    constexpr auto a = MROrbitalDomain::kActive;
    const auto h = integrals.OneBodyBlock(a, a);
    const auto g = integrals.ERIBlock(a, a, a, a);
    const auto n = ActiveSites();
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        add(std::array{Active(p), Active(q)}, h.At({p, q}));
        for (auto r = 0UZ; r < n; ++r) {
          for (auto s = 0UZ; s < n; ++s) {
            if constexpr (ICMOIntegrals<T>::kSpinor) {
              add(std::array{Active(p), Active(q), Active(s), Active(r)},
                  T{0.25} * g.At({p, q, r, s}));
            } else {
              add(std::array{Active(p), Active(r), Active(s), Active(q)},
                  g.At({p, q, r, s}));
            }
          }
        }
      }
    }
    for (auto i = 0UZ; i < SpectatorSites(); ++i) {
      add(std::array{Spectator(i), Spectator(i)}, T{spectator_energies[i]});
    }
  }

  template <class Add>
  void ForEachSourceTerm(Add&& add) const {
    constexpr auto a = MROrbitalDomain::kActive;
    constexpr auto i = MROrbitalDomain::kInactive;
    constexpr auto e = MROrbitalDomain::kExternal;
    const auto core = HasCore();
    const auto h =
        core ? integrals.OneBodyBlock(a, i) : integrals.OneBodyBlock(e, a);
    const auto g = [&] {
      if constexpr (ICMOIntegrals<T>::kSpinor) {
        return core ? integrals.ERIBlock(a, a, i, a)
                    : integrals.ERIBlock(e, a, a, a);
      } else {
        return core ? integrals.ERIBlock(a, i, a, a)
                    : integrals.ERIBlock(e, a, a, a);
      }
    }();
    const auto n = ActiveSites();
    for (auto x = 0UZ; x < SpectatorSites(); ++x) {
      const auto u = Spectator(x);
      for (auto p = 0UZ; p < n; ++p) {
        const auto v = Active(p);
        if (core) {
          add(std::array{v, u}, h.At({p, x}));
        } else {
          add(std::array{u, v}, h.At({x, p}));
        }
        for (auto q = 0UZ; q < n; ++q) {
          const auto w = Active(q);
          for (auto r = 0UZ; r < n; ++r) {
            const auto z = Active(r);
            if constexpr (ICMOIntegrals<T>::kSpinor) {
              // The other ordering of the spectator in its fermion pair
              // contributes identically, reducing 1/4 to 1/2.
              if (core) {
                add(std::array{v, w, z, u}, T{0.5} * g.At({p, q, x, r}));
              } else {
                add(std::array{u, v, z, w}, T{0.5} * g.At({x, p, q, r}));
              }
            } else if (core) {
              const auto value = g.At({p, x, q, r});
              add(std::array{v, w, z, u}, value);
              add(std::array{w, v, u, z}, value);
            } else {
              const auto value = g.At({x, p, q, r});
              add(std::array{u, w, z, v}, value);
              add(std::array{w, u, v, z}, value);
            }
          }
        }
      }
    }
  }

 private:
  std::size_t Active(std::size_t a) const noexcept {
    return a + (HasCore() ? SpectatorSites() : 0);
  }

  std::size_t Spectator(std::size_t p) const noexcept {
    return p + (HasCore() ? 0 : ActiveSites());
  }
};

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

template <LapackScalar T>
struct NEVPT2UncontractedProblem {
  const ICMOIntegrals<T>& integrals;
  const ICMPSFrozenCore<T>& frozen;
  ICSector sector;
  std::span<const double> eps_i;
  std::span<const double> eps_e;
  double reference_absolute_tolerance;
  double reference_relative_tolerance;

  std::size_t Sites() const {
    return integrals.dims.Total();
  }
  std::size_t ActiveSites() const noexcept {
    return integrals.dims.n_active;
  }
  std::size_t SpectatorSites() const {
    return ArraySizeAdd(integrals.dims.n_inactive, integrals.dims.n_external);
  }
  std::size_t CoreSites() const noexcept {
    return integrals.dims.n_inactive;
  }
  std::size_t LabelOffset() const noexcept {
    return 0;
  }
  void Validate() const {
    ICMPSOccupation(integrals).Validate();
    ArrayRequire(sector != ICSector::kReference && ActiveSites() != 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(reference_absolute_tolerance) &&
                     reference_absolute_tolerance >= 0. &&
                     std::isfinite(reference_relative_tolerance) &&
                     reference_relative_tolerance > 0.,
                 ArrayErrorCode::kNumeric);
    (void)DyallConstant();
  }
  double DyallConstant() const {
    return ICMPSDyallOperator<T>{integrals, eps_i, eps_e}.Constant();
  }
  template <class Add>
  void ForEachSourceTerm(Add&& add) const {
    ICMPSForEachSourceWord(integrals, frozen, sector, std::forward<Add>(add));
  }
  template <class Add>
  void ForEachDyallTerm(Add&& add) const {
    ICMPSDyallOperator<T>{integrals, eps_i, eps_e}.ForEachWord(
        std::forward<Add>(add));
  }
};

// All supplied model columns belong to one compatible native charge sector.
// Common-space MS supplies every column. A QD row supplies one response and
// can still contract every allowed bra in its own semicanonical frame.
template <LapackScalar T, class Problem = NEVPT2SemiInternalProblem<T>>
NEVPT2MPSClassResult<T> NEVPT2NativeMPSClass(
    const Problem& problem, const ICNativeMPSView<T>& native,
    NDArray<const T, 2> coordinates, std::span<const double> energies,
    std::span<const std::size_t> columns, double shift,
    const NEVPT2MPSResponseOptions& options, ExecutionContext& context,
    Allocator allocator, std::size_t workspace_limit,
    NEVPT2SemiInternalSolver solver = NEVPT2SemiInternalSolver::kMPS) {
  using Session = DMRGResponseSession<T>;
  using S = typename Session::S;
  using A = DMRGResidualSymmetry<S>;
  using MPS = typename Session::MPS;
  using MPO = typename Session::MPO;
  using Env = typename Session::Environment;
  using Info = block2::MPSInfo<S>;
  using OrdinaryInfo = block2::NEVPTMPSInfo<S>;
  using Linear = block2::Linear<S, T, T>;
  constexpr bool kFull = std::same_as<Problem, NEVPT2UncontractedProblem<T>>;
  NEVPT2MPSClassResult<T> result;
  const auto n_model = coordinates.shape()[0];
  const auto nr = coordinates.shape()[1];
  const auto square = ArrayMultiply(n_model, n_model);
  BudgetAllocator budget(allocator, workspace_limit);
  const auto work = budget.GetAllocator();
  PmrResource pmr(work);
  std::pmr::vector<std::size_t> selected(&pmr);
  context.Validate([&] {
    problem.Validate();
    options.Validate();
    ArrayRequire(NEVPT2HasMPSBackend(solver), ArrayErrorCode::kBackend);
    ArrayRequire(kFull || options.two_site_sweeps == 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(n_model && nr == native.rows.size() &&
                     energies.size() == n_model && !columns.empty() &&
                     std::isfinite(shift),
                 ArrayErrorCode::kShape);
    for (auto i = 0UZ; i < columns.size(); ++i) {
      const auto j = columns[i];
      const auto earlier = columns.first(i);
      ArrayRequire(j < n_model && std::isfinite(energies[j]) &&
                       std::ranges::find(earlier, j) == earlier.end(),
                   ArrayErrorCode::kLayout);
    }
    for (auto r = 0UZ; r < nr; ++r) {
      for (auto j = 0UZ; j < n_model; ++j) {
        const auto value = coordinates.At({j, r});
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        if (value != T{}) {
          selected.push_back(r);
          break;
        }
      }
    }
    ArrayRequire(!selected.empty(), ArrayErrorCode::kShape);
    result.coupling = AllocateSolverBuffer<T>(allocator, square);
    result.overlap = AllocateSolverBuffer<T>(allocator, square);
    result.functional_defect = AllocateSolverBuffer<T>(allocator, square);
    result.columns =
        AllocateSolverBuffer<NEVPT2MPSColumnReport>(allocator, n_model);
  });
  if (!problem.SpectatorSites()) {
    return result;
  }
  if constexpr (kFull) {
    if (!ICMPSOccupation(problem.integrals)
             .Allows(ICMPSChargeDefects(problem.sector))) {
      return result;
    }
  }
  if (context.Size() > 1) {
    context.MatchWords(columns);
  }
  Session session(native, context, work, selected);
  // A same-node pair reuses the private MPS directory and its local thread
  // budgets. Each native sweep then operates on a complete MPO.
  const bool independent_columns =
      context.Size() == 2 && context.NodeSize() == 2 && columns.size() > 1;
  const auto inactive = problem.CoreSites();
  const bool core = inactive != 0;
  const bool fused = solver == NEVPT2SemiInternalSolver::kBigSiteMPS;
  auto inactive_sites = inactive;
  auto external_sites = problem.SpectatorSites() - inactive;
  const auto bond = options.bond_dimension ? options.bond_dimension
                                           : session.ReferenceBondLimit();
  const auto active_bond = session.ReferenceBondLimit();
  const auto n = problem.Sites();
  const auto na = problem.ActiveSites();
  const auto ns = problem.SpectatorSites();
  const auto old_target = session.Target(selected.front());
  const auto active_hamiltonian = session.ActiveHamiltonian();
  const Timer<> mpo_timer;
  context.Validate([&] {
    ArrayRequire(n >= 2 && n <= DMRGOperatorSiteLimit() && bond > 0 &&
                     bond <= std::numeric_limits<block2::ubond_t>::max(),
                 ArrayErrorCode::kWorkspace);
  });
  const auto max_bond =
      std::max(bond, ArrayMultiply(active_bond, selected.size()));
  // Includes the original and sorted word tables in both spin
  // representations and the largest unfused site tensors used by the audit.
  const auto native_workspace_estimate = [&] {
    if constexpr (kFull) {
      const auto occupied = ArraySizeAdd(na, inactive);
      const auto width = ArrayMultiply(occupied, n);
      const auto terms =
          ArraySizeAdd(ArrayMultiply(width, width), ArrayMultiply(n, n));
      return ArraySizeAdd(
          ArrayMultiply(terms, 256UZ),
          ArrayMultiply(32 * sizeof(T), ArrayMultiply(max_bond, max_bond)));
    } else {
      return NEVPT2ResponseReservation<T>(
          na, ns, max_bond, solver == NEVPT2SemiInternalSolver::kBigSiteMPS);
    }
  }();
  auto external = budget.ReserveBytes(native_workspace_estimate);
  context.Require(bool(external), ArrayErrorCode::kWorkspace);
  const auto endpoint_bytes =
      kFull && fused && (inactive_sites > 1 || external_sites > 1)
          ? workspace_limit / 4
          : 0UZ;
  auto endpoint = budget.ReserveBytes(endpoint_bytes);
  context.Require(bool(endpoint), ArrayErrorCode::kWorkspace);

  std::shared_ptr<block2::GeneralHamiltonian<S, T>> hamiltonian;
  std::shared_ptr<block2::GeneralHamiltonian<A, T>> audit_hamiltonian;
  std::vector<typename S::pg_t> labels;
  std::vector<typename A::pg_t> audit_labels;
  context.Validate([&] {
    labels = ICMPSLabels<S>(problem.integrals, n, problem.LabelOffset());
    const auto offset = inactive;
    ArrayRequire(na == active_hamiltonian->orb_sym.size() &&
                     std::ranges::equal(active_hamiltonian->orb_sym,
                                        std::span(labels).subspan(offset, na)),
                 ArrayErrorCode::kLayout);
    hamiltonian = session.template Make<block2::GeneralHamiltonian<S, T>>(
        active_hamiltonian->vacuum, as<int>(n), labels);
    if (session.Root() || independent_columns) {
      audit_labels.assign(labels.begin(), labels.end());
      audit_hamiltonian =
          session.template Make<block2::GeneralHamiltonian<A, T>>(
              A{}, as<int>(n), audit_labels);
    }
  });

  const auto* basis = &std::as_const(hamiltonian->basis);
  const auto* audit_basis = (session.Root() || independent_columns)
                                ? &std::as_const(audit_hamiltonian->basis)
                                : nullptr;
  const auto& cg = hamiltonian->opf->cg;
#ifdef _USE_BIG_SITE
  std::optional<DMRGResponseBigSite<S, T>> big_site;
  std::optional<DMRGResponseBigSite<A, T>> audit_site;
  std::optional<DMRGTwoEndpointBigSite<S, T>> full_site;
  std::optional<DMRGTwoEndpointBigSite<A, T>> full_audit;
  DMRGSU2EndpointRows spin_rows(session.Resource());
  if (fused) {
    context.Validate([&] {
      if constexpr (kFull) {
        full_site.emplace(*basis, inactive_sites, external_sites,
                          session.Resource());
        if (audit_basis) {
          full_audit.emplace(*audit_basis, inactive_sites, external_sites,
                             session.Resource());
          if constexpr (std::same_as<T, double>) {
            spin_rows.Build(*full_site, *full_audit, *basis, *audit_basis, *cg,
                            session.Resource());
          }
          audit_basis = &full_audit->BasisStates();
        }
        basis = &full_site->BasisStates();
        inactive_sites = full_site->InactiveSites();
        external_sites = full_site->ExternalSites();
      } else {
        big_site.emplace(*basis, ns, core, session.Resource());
        basis = &big_site->BasisStates();
        if (audit_basis) {
          audit_site.emplace(*audit_basis, ns, core, session.Resource());
          audit_basis = &audit_site->BasisStates();
        }
        inactive_sites = core ? basis->size() - na : 0UZ;
        external_sites = core ? 0UZ : basis->size() - na;
      }
    });
  }
#endif
  const auto sites = as<int>(basis->size());
  if (options.two_site_sweeps) {
    context.Require(sites > 2, ArrayErrorCode::kShape);
  }
  const int core_sites = as<int>(inactive_sites);
  std::pmr::vector<std::shared_ptr<MPS>> active(&pmr), references(&pmr),
      solutions(&pmr);
  std::pmr::vector<T> weights(&pmr);
  context.Validate([&] {
    active.reserve(selected.size());
    references.reserve(n_model);
    solutions.resize(n_model);
    weights.reserve(selected.size());
    for (const auto r : selected) {
      ArrayRequire(session.Target(r) == old_target, ArrayErrorCode::kLayout);
    }
  });
  for (const auto r : selected) {
    auto state = session.Copy(r, "native-" + std::to_string(r));
    context.Validate([&] {
      if (session.Root()) {
        Session::AuditGauge(state, active_hamiltonian->opf->cg);
      }
    });
    active.push_back(std::move(state));
  }
  const auto site_limit =
      ArrayMultiply(32 * sizeof(T), ArrayMultiply(max_bond, max_bond));
  for (auto j = 0UZ; j < n_model; ++j) {
    const auto tag = "embedded-" + std::to_string(j);
    const auto path = block2::frame_<double>()->mps_dir + "/" + tag + "-info";
    std::shared_ptr<MPS> reference;
    context.Validate([&] {
      if (session.Root()) {
        std::size_t only = selected.size(), nonzero = 0;
        weights.clear();
        for (auto k = 0UZ; k < selected.size(); ++k) {
          const auto value = coordinates.At({j, selected[k]});
          weights.push_back(value);
          if (value != T{}) {
            only = k;
            ++nonzero;
          }
        }
        ArrayRequire(nonzero > 0, ArrayErrorCode::kLayout);
        const auto model =
            nonzero == 1 ? active[only]
                         : DMRGCombineResponseMPS<S, T>(
                               active, weights, "model-" + std::to_string(j),
                               site_limit, session.Resource());
        reference = DMRGEmbedProductSpectators(model, *basis, core_sites, tag,
                                               session.Resource());
        if (nonzero == 1 && weights[only] != T{1}) {
          reference->iscale(weights[only]);
        }
        reference->info->save_data(path);
      }
    });
    context.Validate([&] {
      if (!session.Root()) {
        auto info = session.template Make<block2::MPSInfo<S>>(0);
        info->load_data(path);
        reference = session.template Make<MPS>(info);
        reference->load_data();
      }
    });
    // A two-site Expect may fuse its input pair even without a sweep.
    // Keep reusable reference and response kets in the one-site gauge.
    Session::Align(context, reference, cg, false);
    references.push_back(std::move(reference));
  }

  const auto target = references.front()->info->target;
  const auto expected =
      old_target.n() + as<int>(inactive) * (ICMOIntegrals<T>::kSpinor ? 1 : 2);
  context.Require(target.n() == expected && target.twos() == old_target.twos(),
                  ArrayErrorCode::kLayout);
  const auto make_source = [&](auto add) { problem.ForEachSourceTerm(add); };
  const auto make_dyall = [&](auto add) { problem.ForEachDyallTerm(add); };
  const auto raw_operator =
      [&]<class Q>(const std::shared_ptr<block2::GeneralHamiltonian<Q, T>>& h,
                   const std::shared_ptr<block2::GeneralFCIDUMP<T>>& expression,
                   const char* tag) {
        auto op = session.template Make<block2::GeneralMPO<Q, T>>(
            h, expression->adjust_order(),
            block2::MPOAlgorithmTypes::FastBipartite, 0., -1, 0, tag);
        op->build();
        return op;
      };
  const auto is_empty = [](const auto& expression) {
    return std::ranges::all_of(expression->data,
                               [](const auto& data) { return data.empty(); });
  };
  const auto normalize = [](const auto& expression, double scale) {
    for (auto& group : expression->data) {
      for (auto& value : group) {
        value /= scale;
      }
    }
  };
  const auto native_operator = [&](double c, auto terms, const char* tag,
                                   double scale = 1.) {
    std::shared_ptr<block2::GeneralFCIDUMP<T>> expression;
    const auto prepare = [&](bool partition) {
      return DMRGResponseExpression<S, T>(
          c, labels,
          [&](auto emit) {
            auto i = 0UZ;
            terms([&](const auto& word, T value) {
              if (value != T{} &&
                  (!partition || i++ % as<std::size_t>(context.Size()) ==
                                     as<std::size_t>(context.Rank()))) {
                emit(word, value);
              }
            });
          },
          session.Resource());
    };
    context.Validate([&] {
      expression = prepare(!independent_columns && context.Size() > 1);
    });
    if (!independent_columns &&
        context.MaxCount(as<std::size_t>(is_empty(expression)))) {
      context.Validate([&] {
        expression = prepare(false);
        normalize(expression, as<double>(context.Size()));
      });
    }
    std::shared_ptr<MPO> result;
    context.Validate([&] {
      if (is_empty(expression)) {
        // A scalar operator is identity with the scalar stored separately
        // by Block2 Linear. Install it as cI without constructing a zero MPO.
        auto ident = session.template Make<block2::IdentityMPO<S, T>>(
            *basis, *basis, hamiltonian->vacuum, hamiltonian->opf, tag);
        result = std::move(ident);
        result->const_e = c - 1.;
      } else {
        if (scale != 1.) {
          normalize(expression, scale);
        }
        std::shared_ptr<MPO> raw = raw_operator(hamiltonian, expression, tag);
#ifdef _USE_BIG_SITE
        if (full_site) {
          raw = full_site->Fuse(std::move(raw), tag, session.Resource(),
                                endpoint_bytes, true);
        } else if (big_site) {
          raw = big_site->Fuse(std::move(raw), hamiltonian->basis, tag,
                               session.Resource(), true);
        }
#endif
        auto simplified = session.template Make<block2::SimplifiedMPO<S, T>>(
            raw, session.template Make<block2::Rule<S, T>>(), false, false);
#ifdef _USE_BIG_SITE
        if (fused) {
          result = std::move(simplified);
        } else
#endif
        {
          result =
              session.template Make<block2::IdentityAddedMPO<S, T>>(simplified);
        }
      }
    });
    if (!independent_columns && session.Rule()) {
      result = session.template Make<block2::ParallelMPO<S, T>>(result,
                                                                session.Rule());
    }
    return result;
  };

  std::shared_ptr<block2::MPO<A, T>> audit_source, audit_dyall;
  double source_scale = 0.;
  context.Validate([&] {
    if (session.Root() || independent_columns) {
      const auto expression = DMRGResponseExpression<A, T>(
          0., audit_labels, make_source, session.Resource());
      if (!is_empty(expression)) {
        // Keep weak sources above the native MPO's absolute thresholds.
        for (const auto& group : expression->data) {
          for (const auto& value : group) {
            source_scale = std::max(source_scale, std::abs(value));
          }
        }
        ArrayRequire(source_scale > 0. && std::isfinite(source_scale),
                     ArrayErrorCode::kNumeric);
        normalize(expression, source_scale);
        audit_source =
            raw_operator(audit_hamiltonian, expression, "audit-source");
      }
      const auto k = DMRGResponseExpression<A, T>(0., audit_labels, make_dyall,
                                                  session.Resource());
      if (!is_empty(k)) {
        audit_dyall = raw_operator(audit_hamiltonian, k, "audit-dyall");
      }
#ifdef _USE_BIG_SITE
      if (full_audit) {
        if (audit_source) {
          audit_source =
              full_audit->Fuse(std::move(audit_source), "audit-source",
                               session.Resource(), endpoint_bytes, false);
        }
        if (audit_dyall) {
          audit_dyall =
              full_audit->Fuse(std::move(audit_dyall), "audit-dyall",
                               session.Resource(), endpoint_bytes, false);
        }
      } else if (audit_site) {
        if (audit_source) {
          audit_source = audit_site->Fuse(std::move(audit_source),
                                          audit_hamiltonian->basis,
                                          "audit-source", session.Resource());
        }
        if (audit_dyall) {
          audit_dyall =
              audit_site->Fuse(std::move(audit_dyall), audit_hamiltonian->basis,
                               "audit-dyall", session.Resource());
        }
      }
#endif
    }
  });
  context.Broadcast(std::span(&source_scale, 1), 0);
  if constexpr (!kFull) {
    if (source_scale == 0.) {
      return result;
    }
  }
  const double core_constant = problem.DyallConstant();
  const auto source = native_operator(0., make_source, "source", source_scale);
  const auto dyall = native_operator(core_constant, make_dyall, "dyall");
  const auto dyall_constant = dyall->const_e;
  std::shared_ptr<MPO> identity;
  context.Validate([&] {
    if (session.Root()) {
      identity = session.template Make<block2::IdentityMPO<S, T>>(
          *basis, *basis, hamiltonian->vacuum, hamiltonian->opf, "overlap");
    }
  });
  const auto mpo_seconds = mpo_timer.Elapsed().wall;
  const auto m = as<block2::ubond_t>(bond);
  std::optional<DMRGNormProjection> charge_projection;
  if constexpr (kFull) {
    charge_projection.emplace(ICMPSOccupation(problem.integrals),
                              inactive_sites, external_sites,
                              ICMPSChargeDefects(problem.sector));
  }
  const auto audit_norm = [&]<bool projected>(
                              std::span<const DMRGNormTerm<S, T>> terms,
                              const DMRGNormProjection* projection = nullptr) {
#ifdef _USE_BIG_SITE
    if constexpr (kFull && std::same_as<T, double>) {
      if (full_audit) {
        return DMRGProductNormInto<S, T, projected>(terms, *audit_basis, cg,
                                                    work, projection, {},
                                                    std::cref(spin_rows));
      }
    }
#endif
    return DMRGProductNormInto<S, T, projected>(terms, *audit_basis, cg, work,
                                                projection);
  };
  const auto response_norm = [&](std::span<const DMRGNormTerm<S, T>> terms) {
    return audit_norm.template operator()<kFull>(
        terms, charge_projection ? &*charge_projection : nullptr);
  };
  auto projected_residual = AllocateSolverBuffer<T>(work, square);
  const auto response_info = [](std::size_t stage) {
    return block2::frame_<double>()->mps_dir + "/response-info-" +
           std::to_string(stage);
  };
  const auto solve_column = [&](std::size_t stage, ExecutionContext& group) {
    const auto suffix = std::to_string(stage);
    auto& report = result.columns.Data()[stage];
    report.mpo_seconds = mpo_seconds / as<double>(columns.size());
    report.stack_reserved_bytes = session.ReservedStackBytes();
    report.external_workspace_reserved_bytes = native_workspace_estimate;
    const auto& reference = references[stage];
    const double constant = core_constant - energies[stage] + shift;
    std::shared_ptr<MPS> audit_reference, scaled;
    double unit_source_norm = 0.;
    const Timer<> source_timer;
    group.Validate([&] {
      if (group.Rank() == 0) {
        audit_reference = reference->deep_copy("audit-reference-" + suffix);
        Session::AuditGauge(audit_reference, cg);
        if (audit_source) {
          const std::array<DMRGNormTerm<S, T>, 1> source_terms{
              {{audit_source.get(), audit_reference, T{1}}}};
          unit_source_norm = response_norm(source_terms);
        }
        report.source_norm = source_scale * unit_source_norm;
        const std::array<DMRGNormTerm<S, T>, 1> id{
            {{nullptr, audit_reference, T{1}}}};
        report.reference_norm_defect =
            std::abs(audit_norm.template operator()<false>(id) - 1.);
        const std::array<DMRGNormTerm<S, T>, 2> reference_residual{
            {{audit_dyall.get(), audit_reference, audit_dyall ? T{1} : T{}},
             {nullptr, audit_reference, T{core_constant - energies[stage]}}}};
        report.reference_residual =
            audit_norm.template operator()<false>(reference_residual);
        ArrayRequire(std::isfinite(report.source_norm) &&
                         std::isfinite(report.reference_residual) &&
                         report.reference_norm_defect <= 1e-10,
                     ArrayErrorCode::kNumeric);
        if constexpr (kFull) {
          const auto active_energy =
              std::abs(energies[stage] - problem.integrals.e_closed);
          const auto limit =
              problem.reference_absolute_tolerance +
              problem.reference_relative_tolerance * active_energy;
          if (report.reference_residual > limit) {
            msg::println<0>(
                stderr,
                "UC-NEVPT2 reference column {} residual {:.3e} exceeds {:.3e}",
                stage, report.reference_residual, limit);
            throw ArrayError(ArrayErrorCode::kNumeric);
          }
        }
      }
    });
    std::array norms{unit_source_norm, report.reference_norm_defect,
                     report.reference_residual};
    group.Broadcast(std::span(norms), 0);
    report.source_norm = source_scale * norms[0];
    report.reference_norm_defect = norms[1];
    report.reference_residual = norms[2];
    if constexpr (kFull) {
      const auto active_energy =
          std::abs(energies[stage] - problem.integrals.e_closed);
      report.normalized_reference_residual =
          report.reference_residual / std::max(1., active_energy);
    }
    report.source_reference_seconds = source_timer.Elapsed().wall;
    if (report.source_norm == 0.) {
      return;
    }
    const T scale{1. / norms[0]};
    group.Require(SolverFinite(scale), ArrayErrorCode::kNumeric);
    group.Validate([&] { scaled = reference->deep_copy("scaled-" + suffix); });
    Session::Align(group, scaled, cg, true);
    Session::Scale(group, scaled, scale);
    dyall->const_e = dyall_constant + as<long double>(shift - energies[stage]);
    std::shared_ptr<Info> q;
    std::shared_ptr<MPS> response;
    group.Validate([&] {
#ifdef _USE_BIG_SITE
      if (big_site) {
        q = big_site->ResponseInfo(hamiltonian->vacuum, target,
                                   "response-" + suffix, session.Resource());
      } else
#endif
      {
        if constexpr (kFull) {
          q = session.template Make<DMRGOccupationMPSInfo<S>>(
              ICMPSOccupation(problem.integrals),
              ICMPSChargeDefects(problem.sector), hamiltonian->vacuum, target,
              *basis, inactive_sites, external_sites, session.Resource());
        } else {
          q = session.template Make<OrdinaryInfo>(
              sites, core ? as<int>(ns) : 0, core ? 0 : as<int>(ns),
              core ? 1 : 0, core ? 0 : 1, hamiltonian->vacuum, target, *basis);
        }
      }
      q->tag = "response-" + suffix;
      for (int i = 0; i <= q->n_sites; ++i) {
        ArrayRequire(q->left_dims_fci[i]->n > 0 && q->right_dims_fci[i]->n > 0,
                     ArrayErrorCode::kLayout);
      }
      q->set_bond_dimension(m);
      q->bond_dim = m;
      report.environment_stack_estimate_bytes = session.CheckEnvironmentStack(
          *dyall, *source, *q, scaled->info->bond_dim);
      response = session.template Make<MPS>(sites, 0, 2);
      if (group.Rank() == 0) {
        struct RandomRestore {
          std::mt19937 saved = block2::Random::rng();
          ~RandomRestore() {
            block2::Random::rng() = saved;
          }
        } restore;
        block2::Random::rand_seed(1234);
        response->initialize(q);
        response->random_canonicalize();
        response->tensors.front()->normalize();
        response->save_mutable();
        q->save_mutable();
        response->save_data();
        response->deallocate();
        q->deallocate_mutable();
      } else {
        response->info = q;
      }
    });
    report.environment_stack_estimate_bytes =
        group.MaxCount(report.environment_stack_estimate_bytes);
    group.Validate([&] {
      if (group.Rank() != 0) {
        response->load_data();
      }
    });
    std::shared_ptr<Env> lhs, rhs;
    group.Validate([&] {
      lhs = session.template Make<Env>(dyall, response, response,
                                       "lhs-" + suffix);
      rhs =
          session.template Make<Env>(source, response, scaled, "rhs-" + suffix);
      lhs->cached_contraction = rhs->cached_contraction = true;
    });
    const Timer<> sweep_timer;
    group.Validate([&] { lhs->init_environments(false); });
    group.Validate([&] { rhs->init_environments(false); });
    const auto make_linear = [&]<class Sweep> {
      return session.template Make<Sweep>(
          lhs, rhs, nullptr, std::vector<block2::ubond_t>{m},
          std::vector<block2::ubond_t>{scaled->info->bond_dim});
    };
    std::shared_ptr<Linear> solve;
    group.Validate([&] {
#ifdef _USE_BIG_SITE
      if (fused) {
        solve =
            make_linear.template operator()<block2::LinearBigSite<S, T, T>>();
      } else
#endif
      {
        solve = make_linear.template operator()<Linear>();
      }
    });
    auto& linear = *solve;
    linear.iprint = 0;
    linear.eq_type = block2::EquationTypes::Normal;
    linear.solver_type = block2::LinearSolverTypes::GCROT;
    linear.linear_use_precondition = false;
    // Block2 treats these thresholds as squared residuals and fills an
    // underspecified schedule from its separate sweep-target tolerance.
    linear.linear_conv_thrds.assign(
        as<std::size_t>(options.sweeps),
        options.local_relative_tolerance * options.local_relative_tolerance);
    linear.linear_soft_max_iter = options.local_iterations;
    linear.linear_max_iter = options.local_iterations + 1;
    linear.cutoff = options.cutoff;
    const int warmup = options.two_site_sweeps;
    group.Validate([&] {
      if (warmup) {
        (void)linear.solve(warmup, true, 0.);
        ArrayRequire(linear.targets.size() == as<std::size_t>(warmup),
                     ArrayErrorCode::kBackend);
        lhs->dot = rhs->dot = 1;
      }
      (void)linear.solve(options.sweeps - warmup,
                         !warmup || response->center == 0,
                         options.local_relative_tolerance);
      if (warmup) {
        response->dot = scaled->dot = 1;
        if (group.Rank() == 0) {
          response->save_data();
          scaled->save_data();
        }
      }
    });
    report.sweep_seconds = sweep_timer.Elapsed().wall;
    const auto& frame = *block2::frame_<double>();
    // Block2 resets these rank-local counters at the start of each sweep.
    report.last_sweep_partition_io_seconds = frame.tread + frame.twrite;
    if (const auto& rule = lhs->para_rule) {
      const auto& comm = *rule->comm;
      report.last_sweep_native_mpi_seconds =
          comm.tcomm + comm.tidle + comm.twait;
    }
    const auto& stack_usage = frame.peak_used_memory;
    report.last_sweep_stack_peak_bytes = group.MaxCount(
        std::accumulate(stack_usage.begin(), stack_usage.end(), 0UZ));
    report.sweeps = as<std::size_t>(warmup) + linear.targets.size();
    report.one_site_sweeps = warmup ? linear.targets.size() : 0;
    report.bond_dimension = response->info->bond_dim;
    if (!linear.discarded_weights.empty()) {
      report.discarded_weight = linear.discarded_weights.back();
    }
    group.Validate([&] {
      lhs->remove_partition_files();
      rhs->remove_partition_files();
    });
    lhs.reset();
    rhs.reset();
    linear.lme.reset();
    linear.rme.reset();

    // The solution now stores the physical first order state, t = -x ||B||.
    Session::Scale(group, response, T{-report.source_norm});
    const Timer<> residual_timer;
    group.Validate([&] {
      if (group.Rank() != 0) {
        return;
      }
      auto audit_response = response->deep_copy("audit-response-" + suffix);
      Session::AuditGauge(audit_response, cg);
      const std::array<DMRGNormTerm<S, T>, 3> terms{
          {{audit_source.get(), audit_reference, T{source_scale}},
           {audit_dyall.get(), audit_response, audit_dyall ? T{1} : T{}},
           {nullptr, audit_response, T{constant}}}};
      report.global_residual = response_norm(terms);
      if constexpr (kFull) {
        using Part = DMRGNormProjection::Part;
        const std::array<DMRGNormTerm<S, T>, 1> identity{
            {{nullptr, audit_response, T{1}}}};
        for (auto part : {Part::kRejectedInactive, Part::kRejectedExternal}) {
          const DMRGNormProjection outside(
              ICMPSOccupation(problem.integrals), inactive_sites,
              external_sites, ICMPSChargeDefects(problem.sector), part);
          report.occupation_leakage = std::hypot(
              report.occupation_leakage,
              audit_norm.template operator()<true>(identity, &outside));
        }
        if (report.occupation_leakage > options.residual_absolute_tolerance) {
          const auto response_length =
              audit_norm.template operator()<false>(identity);
          const auto limit =
              options.residual_absolute_tolerance +
              options.residual_relative_tolerance * response_length;
          if (report.occupation_leakage > limit) {
            msg::println<0>(
                stderr, "UC-NEVPT2 {} column {} occupation leakage {:.3e}",
                ICSectorName(problem.sector), stage, report.occupation_leakage);
            throw ArrayError(ArrayErrorCode::kNumeric);
          }
        }
        ArrayRequire(std::isfinite(report.occupation_leakage),
                     ArrayErrorCode::kNumeric);
      }
      const auto residual_limit =
          options.residual_absolute_tolerance +
          options.residual_relative_tolerance * report.source_norm;
      if (!std::isfinite(report.global_residual) ||
          report.global_residual > residual_limit) {
        msg::println<0>(
            stderr,
            "NEVPT2 {} column {} response residual {:.3e} exceeds {:.3e}; "
            "source norm {:.3e}, reference residual {:.3e}, bond {}",
            ICSectorName(problem.sector), stage, report.global_residual,
            residual_limit, report.source_norm, report.reference_residual,
            report.bond_dimension);
      }
      ArrayRequire(std::isfinite(report.global_residual) &&
                       report.global_residual <= residual_limit,
                   ArrayErrorCode::kNumeric);
    });
    group.Broadcast(std::span(&report.global_residual, 1), 0);
    if constexpr (kFull) {
      group.Broadcast(std::span(&report.occupation_leakage, 1), 0);
    }
    report.residual_seconds = residual_timer.Elapsed().wall;
    Session::Align(group, response, cg, false);
    solutions[stage] = response;
    if (independent_columns) {
      response->info->save_data(response_info(stage));
    }
  };
  if (independent_columns) {
    const auto rank = as<std::size_t>(context.Rank());
    const auto ranks = as<std::size_t>(context.Size());
    std::exception_ptr failure;
    try {
      auto local = context.Local(context.Policy());
      struct RestoreWrites {
        bool& flag;
        bool saved;
        ~RestoreWrites() {
          flag = saved;
        }
      };
      auto& flag = block2::frame_<double>()->prefix_can_write;
      const RestoreWrites restore{flag, flag};
      flag = true;
      for (auto i = rank; i < columns.size(); i += ranks) {
        solve_column(columns[i], local);
      }
    } catch (...) {
      failure = std::current_exception();
    }
    context.Validate([&] {
      if (failure) {
        std::rethrow_exception(failure);
      }
    });
    static_assert(std::is_trivially_copyable_v<NEVPT2MPSColumnReport>);
    for (auto i = 0UZ; i < columns.size(); ++i) {
      const auto stage = columns[i];
      const auto owner = i % ranks;
      auto& report = result.columns.Data()[stage];
      context.Broadcast(std::as_writable_bytes(std::span(&report, 1)),
                        as<int>(owner));
      context.Validate([&] {
        if (rank != owner && report.source_norm != 0.) {
          auto info = session.template Make<Info>(0);
          info->load_data(response_info(stage));
          solutions[stage] = session.template Make<MPS>(info);
          solutions[stage]->load_data();
        }
      });
    }
  }
  for (auto i = 0UZ; i < columns.size(); ++i) {
    const auto stage = columns[i];
    if (!independent_columns) {
      solve_column(stage, context);
    }
    const auto& response = solutions[stage];
    if (!response) {
      continue;
    }
    const auto suffix = std::to_string(stage);
    auto& report = result.columns.Data()[stage];
    const Timer<> expect_timer;
    dyall->const_e = dyall_constant + as<long double>(shift - energies[stage]);
    const T expectation_constant = as<T>(dyall->const_e);
    // Include the scalar shift through the independently contracted overlap.
    // The fused Dyall MPO need not carry a virtual identity channel.
    dyall->const_e = {};
    for (auto bra = 0UZ; bra < n_model; ++bra) {
      result.coupling.Data()[bra * n_model + stage] =
          source_scale * ArrayConjugate(session.Expect(
                             source, response, references[bra],
                             "cross-" + suffix, independent_columns));
    }
    for (const auto bra : columns.first(i + 1)) {
      if (solutions[bra]) {
        const auto n_bj = session.Expect(identity, solutions[bra], response,
                                         "overlap-" + suffix, true);
        result.overlap.Data()[bra * n_model + stage] = n_bj;
        result.overlap.Data()[stage * n_model + bra] = ArrayConjugate(n_bj);
        const auto shifted =
            session.Expect(dyall, solutions[bra], response,
                           "quadratic-" + suffix, independent_columns) +
            expectation_constant * n_bj;
        projected_residual.Data()[bra * n_model + stage] = shifted;
        if (bra != stage) {
          projected_residual.Data()[stage * n_model + bra] = ArrayConjugate(
              shifted + (energies[stage] - energies[bra]) * n_bj);
        }
      }
    }
    report.expectation_seconds = expect_timer.Elapsed().wall;
    report.workspace_peak_bytes = budget.Stats().peak_bytes;
  }
  for (const auto i : columns) {
    for (const auto j : columns) {
      const auto ij = i * n_model + j, ji = j * n_model + i;
      const auto defect =
          T{0.5} * (projected_residual.Data()[ij] +
                    ArrayConjugate(projected_residual.Data()[ji]) +
                    result.coupling.Data()[ij] +
                    ArrayConjugate(result.coupling.Data()[ji]));
      result.functional_defect.Data()[ij] = defect;
      result.columns.Data()[j].functional_difference = std::max(
          result.columns.Data()[j].functional_difference, std::abs(defect));
    }
  }
  return result;
}

#endif

}  // namespace autoqc
#endif  // AUTOQC_NEVPT2_MPS_RESPONSE_HPP
