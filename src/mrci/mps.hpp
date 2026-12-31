#ifndef AUTOQC_MRCI_MPS_HPP
#define AUTOQC_MRCI_MPS_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <bit>
#include <block2.hpp>
#include <cmath>
#include <complex>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <core/allocator.hpp>
#include <core/expr.hpp>
#include <core/operator_functions.hpp>
#include <core/rule.hpp>
#include <core/sparse_matrix.hpp>
#include <core/state_info.hpp>
#include <core/threading.hpp>
#include <dmrg/effective_hamiltonian.hpp>
#include <dmrg/mpo.hpp>
#include <dmrg/mpo_simplification.hpp>
#include <dmrg/parallel_mpo.hpp>
#include <dmrg/qc_hamiltonian.hpp>
#include <dmrg/qc_mpo.hpp>
#include <dmrg/qc_parallel_rule.hpp>
#include <dmrg/qc_rule.hpp>
#include <dmrg/state_averaged.hpp>
#include <dmrg/sweep_algorithm.hpp>

#include "ci/dmrg_big_site.hpp"
#include "ci/dmrg_mps_norm.hpp"
#include "ci/dmrg_occupation.hpp"
#include "ci/dmrg_response.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/external_integrals.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class MRCIMPSLayout : std::uint8_t { kOrdinary, kBigSite };

struct MRCIMPSOptions {
  std::size_t bond_dimension = 500;
  int sweeps = 30;
  double sweep_tolerance = 1e-11;
  double residual_tolerance = 1e-8;
  double overlap_tolerance = 1e-10;
  double cas_weight_floor = 1e-10;
  double initial_noise = 1e-5;
  int two_site_sweeps = 0;  // Zero keeps the initial sweep layout.
};

struct MRCIMPSRoot {
  double energy;
  double projected_residual;
  double occupation_leakage;
  double cas_weight;
  double selected_weight;
  double relaxed_cas_energy;
  double davidson;
  double renormalized_davidson;
  double energy_q;
  double energy_qr;
  std::size_t retained_bond_dimension;
};

struct MRCIMPSCluster {
  std::size_t first_root;
  std::size_t root_count;
  double residual_norm;
  double selected_weight;
};

struct MRCIMPSResult {
  std::shared_ptr<const MoleOwner> resource_owner;
  Buffer<MRCIMPSRoot> roots;
  Buffer<double> overlap_spectrum;
  // Row-major <model_j|CI_i>, with standard arbitrary CI root phases.
  Buffer<std::complex<double>> reference_overlaps;
  Buffer<MRCIMPSCluster> cluster_buffer;
  std::size_t cluster_count = 0;
  DMRGRetainedMPSFiles states;
  double orthogonality_defect = 0.;
  double discarded_weight = 0.;
  std::size_t sweeps = 0;
  std::size_t one_site_sweeps = 0;
  std::size_t projected_seeds = 0;
  std::size_t reserved_native_bytes = 0;
  std::size_t controlled_peak_bytes = 0;
  std::size_t input_peak_bytes = 0;
  std::size_t last_sweep_stack_peak_bytes = 0;
  std::size_t eri_packed_bytes = 0;
  std::uint64_t eri_read_bytes = 0, eri_written_bytes = 0;
  double ao2mo_seconds = 0., reference_seconds = 0.;
  double solve_seconds = 0., mpo_seconds = 0., seed_seconds = 0.;
  double sweep_seconds = 0., audit_seconds = 0., retain_seconds = 0.;
  double last_sweep_partition_io_seconds = 0., native_sweep_mpi_seconds = 0.;
  ICNativeRDMProfile preparation_rdm{};
  std::array<std::size_t, 5> iteration_rdm_requests{};
  std::size_t iteration_npdm_sweeps = 0;
  bool big_site = false;

  auto Clusters() const noexcept {
    return cluster_buffer.Span().first(cluster_count);
  }

  std::string_view MethodLabel() const noexcept {
    return big_site ? "UC-BigSite-MRCISD" : "UC-MPS-MRCISD";
  }
};

// MPOQC enters an OpenMP region even at one thread. For spilled integrals its
// rank-local construction runs on a helper, and the context-owning thread
// services one synchronous request at a time using the existing HDF5 adapter.
template <LapackScalar T>
class MRCIExternalAccess {
 public:
  explicit MRCIExternalAccess(ICExternalLadder<T>& eri) : eri_(eri) {}

  T Read(std::size_t p, std::size_t q, std::size_t r, std::size_t s) noexcept {
    const std::array indices{p, q, r, s};
    if (!eri_.Spilled()) {
      return ReadOnOwner(indices);
    }
    std::unique_lock lock(mutex_);
    if (!building_) {
      lock.unlock();
      return ReadOnOwner(indices);
    }
    ready_.wait(lock, [&] { return !busy_; });
    busy_ = true;
    request_ = indices;
    ready_.notify_all();
    ready_.wait(lock, [&] { return !request_; });
    const auto value = value_;
    busy_ = false;
    ready_.notify_all();
    return value;
  }

  template <class Build>
  auto BuildLocalMPO(Build build) {
    std::invoke_result_t<Build> result;
    std::exception_ptr failure;
    finished_ = false;
    building_ = true;
    {
      const std::jthread task([&] {
        try {
          result = build();
        } catch (...) {
          failure = std::current_exception();
        }
        const std::lock_guard lock(mutex_);
        finished_ = true;
        ready_.notify_all();
      });
      std::unique_lock lock(mutex_);
      while (!finished_) {
        ready_.wait(lock, [&] { return request_ || finished_; });
        if (request_) {
          value_ = ReadOnOwner(*request_);
          request_.reset();
          ready_.notify_all();
        }
      }
    }
    building_ = false;
    if (failure) {
      std::rethrow_exception(failure);
    }
    Check();
    return result;
  }

  void Check() const {
    if (read_failure_) {
      std::rethrow_exception(read_failure_);
    }
  }

 private:
  T ReadOnOwner(const std::array<std::size_t, 4>& indices) noexcept {
    try {
      const auto [p, q, r, s] = indices;
      return eri_.ReadValue(p, q, r, s);
    } catch (...) {
      const std::lock_guard lock(failure_mutex_);
      if (!read_failure_) {
        read_failure_ = std::current_exception();
      }
      return {};
    }
  }

  ICExternalLadder<T>& eri_;
  std::mutex mutex_, failure_mutex_;
  std::condition_variable ready_;
  std::optional<std::array<std::size_t, 4>> request_;
  std::exception_ptr read_failure_;
  T value_{};
  bool building_ = false;
  bool busy_ = false;
  bool finished_ = false;
};

template <LapackScalar T>
std::size_t MRCIMPSNativeBytes(std::size_t sites, std::size_t bond,
                               std::size_t roots) {
  return ArraySizeAdd(
      ArrayMultiply(ArrayMultiply(sites, ArrayMultiply(sites, sites)), 1024UZ),
      ArrayMultiply(ArrayMultiply(bond, bond),
                    ArrayMultiply(32 * sizeof(T), roots)));
}

template <LapackScalar T>
double MRCIMPSBilinear(NDArray<const T, 2> matrix, bool identity) {
  double defect = 0.;
  const auto n = matrix.shape()[0];
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      const T expected =
          identity ? T(i == j) : ArrayConjugate(matrix.At({j, i}));
      defect = std::hypot(defect, std::abs(matrix.At({i, j}) - expected));
    }
  }
  return defect;
}

// MultiMPS uses J/T centers. DMRGBigSite's single-root K shortcut and
// decomp_last_site flag do not cover update_multi_one_dot. At a turning
// point there is no outgoing bond. Keep the optimized center unchanged
// instead of diagonalizing a (physical dimension * bond)^2 density matrix.
template <class S, class T>
struct MRCIMultiSweep final : block2::DMRG<S, T, T> {
  using Base = block2::DMRG<S, T, T>;
  using Base::Base;
  using typename Base::Iteration;

  Iteration blocking(int site, bool right, block2::ubond_t bond, double noise,
                     double threshold) override {
    auto& env = *this->me;
    if (this->decomp_last_site || env.dot != 1 ||
        site != (right ? env.n_sites - 1 : 0)) {
      return Base::blocking(site, right, bond, noise, threshold);
    }
    env.move_to(site);
    auto& ket = static_cast<block2::MultiMPS<S, T>&>(*env.ket);
    ArrayRequire(ket.canonical_form[site] == (right ? 'T' : 'J') &&
                     !ket.tensors[site] && (site <= env.fuse_center) == !right,
                 ArrayErrorCode::kLayout);
    block2::frame_<double>()->activate(0);
    ket.load_wavefunction(site);
    Iteration result({}, 0., ket.nroots, 0);
    result.quanta.resize(ket.nroots);
    std::shared_ptr<block2::SparseMatrixGroup<S, T>> perturbation;
    std::tie(result.energies, result.ndav, result.nflop, result.tdav) =
        this->multi_one_dot_eigs_and_perturb(right, !right, site, threshold, 0.,
                                             perturbation, result.quanta);
    if (!env.para_rule || env.para_rule->is_root()) {
      ket.save_wavefunction(site);
      ket.save_data();
    }
    ket.unload_wavefunction(site);
    for (auto& energy : result.energies) {
      energy += std::real(env.mpo->const_e);
    }
    if (env.para_rule) {
      auto& comm = env.para_rule->comm;
      comm->broadcast(result.energies.data(), as<int>(result.energies.size()),
                      comm->root);
    }
    return result;
  }
};

// Internal ordinary-site counterpart of the coupled two-endpoint method.
// native_rows names accepted native vectors within one compatible target.
template <LapackScalar T, class External>
MRCIMPSResult MRCISolveProjectedMPS(
    const ICMOIntegrals<T>& integrals, const ICNativeMPSView<T>& native,
    std::span<const std::size_t> native_rows, std::size_t roots,
    External external, ExecutionContext& context, Allocator allocator,
    std::size_t workspace_limit, const MRCIMPSOptions& options = {},
    MRCIMPSLayout layout = MRCIMPSLayout::kOrdinary,
    NDArray<const T, 2> model_coefficients = {},
    std::type_identity_t<MRCIExternalAccess<T>*> spilled_external = nullptr,
    BasisHash binding = {}, const DMRGRetainedMPSFiles* restart = nullptr) {
  const Timer<> solve_timer;
  using Session = DMRGResponseSession<T>;
  using S = typename Session::S;
  using A = DMRGResidualSymmetry<S>;
  using MPS = typename Session::MPS;
  using MPO = typename Session::MPO;
  using Environment = typename Session::Environment;
  using SingleInfo = DMRGOccupationMPSInfo<S>;
  using MultiInfo = DMRGOccupationMPSInfo<S, block2::MultiMPSInfo<S>>;
  using MultiMPS = block2::MultiMPS<S, T>;
  using Operator = block2::HamiltonianQC<S, T>;
  using Audit = block2::HamiltonianQC<A, T>;
  using Term = DMRGNormTerm<S, T>;
  const auto occupation = ICMPSOccupation(integrals);
  const auto n = occupation.SiteCount();
  const auto bond = options.bond_dimension;
  const bool fused = layout == MRCIMPSLayout::kBigSite;
  const auto model_size = model_coefficients.Size()
                              ? model_coefficients.shape()[0]
                              : native_rows.size();
  auto inactive_sites = occupation.inactive;
  auto external_sites = occupation.external;
  context.Validate([&] {
    occupation.Validate();
#ifndef _USE_BIG_SITE
    ArrayRequire(!fused, ArrayErrorCode::kBackend);
#endif
    ArrayRequire(layout <= MRCIMPSLayout::kBigSite, ArrayErrorCode::kLayout);
    ArrayRequire(
        n >= 2 && n <= DMRGOperatorSiteLimit() &&
            std::in_range<int>(occupation.TotalElectrons()) && roots &&
            std::in_range<int>(roots) && model_size && model_size <= roots &&
            (!model_coefficients.Size() ||
             model_coefficients.shape()[1] == native_rows.size()) &&
            std::in_range<block2::ubond_t>(bond) && bond > 0 &&
            options.sweeps >= 2 && options.two_site_sweeps >= 0 &&
            options.two_site_sweeps < options.sweeps &&
            options.sweep_tolerance > 0. &&
            std::isfinite(options.sweep_tolerance) &&
            options.residual_tolerance > 0. &&
            std::isfinite(options.residual_tolerance) &&
            options.overlap_tolerance > 0. &&
            std::isfinite(options.overlap_tolerance) &&
            options.cas_weight_floor > 0. && options.cas_weight_floor < 1. &&
            options.initial_noise >= 0. && std::isfinite(options.initial_noise),
        ArrayErrorCode::kShape);
    ArrayRequire(integrals.demand == ICIntegralDemand::kMRCISDNoEEEE ||
                     integrals.demand == ICIntegralDemand::kMRCISDFull,
                 ArrayErrorCode::kLayout);
    for (auto k = 0UZ; k < native_rows.size(); ++k) {
      ArrayRequire(std::ranges::find(native_rows.first(k), native_rows[k]) ==
                       native_rows.first(k).end(),
                   ArrayErrorCode::kLayout);
    }
    if (model_coefficients.Size()) {
      for (auto i = 0UZ; i < model_size; ++i) {
        for (auto j = 0UZ; j <= i; ++j) {
          T dot{};
          for (auto k = 0UZ; k < native_rows.size(); ++k) {
            dot += ArrayConjugate(model_coefficients.At({i, k})) *
                   model_coefficients.At({j, k});
          }
          ArrayRequire(std::abs(dot - T(i == j)) <= options.overlap_tolerance,
                       ArrayErrorCode::kLayout);
        }
      }
    }
  });
  context.MatchWords(std::array<std::uint64_t, 13>{
      roots, bond, as<std::size_t>(options.sweeps), as<std::size_t>(layout),
      model_size, std::bit_cast<std::uint64_t>(options.sweep_tolerance),
      std::bit_cast<std::uint64_t>(options.residual_tolerance),
      std::bit_cast<std::uint64_t>(options.overlap_tolerance),
      std::bit_cast<std::uint64_t>(options.cas_weight_floor),
      std::bit_cast<std::uint64_t>(options.initial_noise),
      as<std::uint64_t>(options.two_site_sweeps), spilled_external != nullptr,
      restart != nullptr});

  BudgetAllocator budget(allocator, workspace_limit);
  const auto work = budget.GetAllocator();
  // Native MPOQC stores complementary operators of quadratic width on
  // each cut. Separate the library allowance from our owned work buffers.
  const auto native_bytes = MRCIMPSNativeBytes<T>(n, bond, roots);
  auto native_space = budget.ReserveBytes(native_bytes);
  context.Require(bool(native_space), ArrayErrorCode::kWorkspace);
  Session session(native, context, work, native_rows);
  binding.Text("autoqc-mrci-mps-v1");
  binding.Word(roots);
  binding.Word(as<std::uint64_t>(layout));
  binding.Word(model_size);
  binding.Word(model_coefficients.Size());
  const auto model_shape = model_coefficients.shape();
  for (auto i = 0UZ; i < model_shape[0]; ++i) {
    for (auto j = 0UZ; j < model_shape[1]; ++j) {
      binding.Scalar(model_coefficients.At({i, j}));
    }
  }
  const auto reference_identity =
      session.ReferenceIdentity(native_rows, binding);
  auto& resource = session.Resource();
  const auto endpoint_bytes =
      fused && (inactive_sites > 1 || external_sites > 1) ? workspace_limit / 4
                                                          : 0UZ;
  auto endpoint = budget.ReserveBytes(endpoint_bytes);
  context.Require(bool(endpoint), ArrayErrorCode::kWorkspace);
#ifdef _USE_BIG_SITE
  std::optional<DMRGTwoEndpointBigSite<S, T>> sites;
  std::optional<DMRGTwoEndpointBigSite<A, T>> audit_sites;
  DMRGSU2EndpointRows spin_rows(resource);
#endif
  const typename SingleInfo::Basis* site_basis = nullptr;
  const typename DMRGOccupationMPSInfo<A>::Basis* audit_basis = nullptr;

  std::shared_ptr<Operator> hamiltonian;
  std::shared_ptr<Audit> audit_hamiltonian;
  std::shared_ptr<block2::MPO<A, T>> audit_op;
  std::shared_ptr<MPO> mpo;
  ICMPSFrozenCore<T> frozen;
  S target{};
  const auto make_qc_mpo =
      [&]<class Q>(
          const std::shared_ptr<block2::HamiltonianQC<Q, T>>& operator_input,
          const char* tag) {
        const auto build = [&] {
          return session.template Make<block2::MPOQC<Q, T>>(
              operator_input, block2::QCTypes::NC, tag);
        };
        if (!spilled_external) {
          return build();
        }
        auto& count = block2::threading_()->n_threads_global;
        struct ThreadCount {
          explicit ThreadCount(int& value)
              : count(value), saved(std::exchange(value, 1)) {}
          ThreadCount(const ThreadCount&) = delete;
          ThreadCount& operator=(const ThreadCount&) = delete;
          ~ThreadCount() {
            count = saved;
          }
          int& count;
          int saved;
        } restore(count);
        return spilled_external->BuildLocalMPO(build);
      };
  const Timer<> mpo_timer;
  context.Validate([&] {
    const auto active = session.ActiveHamiltonian();
    const auto labels = ICMPSLabels<S>(integrals, n);
    const auto first = session.Target(native_rows.front());
    ArrayRequire(
        first.n() == as<int>(occupation.active_electrons) &&
            std::ranges::equal(active->orb_sym,
                               std::span(labels).subspan(occupation.inactive,
                                                         occupation.active)),
        ArrayErrorCode::kLayout);
    for (auto row : native_rows) {
      ArrayRequire(session.Target(row) == first, ArrayErrorCode::kLayout);
    }
    target = first;
    target.set_n(as<int>(occupation.TotalElectrons()));
    ArrayRequire(target.n() == as<int>(occupation.TotalElectrons()),
                 ArrayErrorCode::kOverflow);
    if (occupation.capacity == 1) {
      auto pg = first.pg();
      for (auto label : std::span(labels).first(occupation.inactive)) {
        pg = S::pg_mul(pg, label);
      }
      target.set_pg(pg);
    }
    frozen = ICMPSUnfoldInactive(integrals, work);
    using Integrals = ICMPSNativeIntegrals<T, External>;
    const auto input = session.template Make<Integrals>(integrals, frozen,
                                                        std::move(external));
    hamiltonian = session.template Make<Operator>(active->vacuum, as<int>(n),
                                                  labels, input);
    std::shared_ptr<MPO> raw = make_qc_mpo(hamiltonian, "mrci-h");
    input->Check();
    site_basis = &hamiltonian->basis;
#ifdef _USE_BIG_SITE
    if (fused) {
      sites.emplace(*site_basis, inactive_sites, external_sites, resource);
      site_basis = &sites->BasisStates();
      raw =
          sites->Fuse(std::move(raw), "mrci-h", resource, endpoint_bytes, true);
    }
#endif
    ArrayRequire(site_basis->size() >= 2 &&
                     (!options.two_site_sweeps || site_basis->size() > 2),
                 ArrayErrorCode::kShape);
    std::shared_ptr<block2::Rule<S, T>> rule =
        session.template Make<block2::RuleQC<S, T>>();
    if constexpr (!std::same_as<T, double>) {
      // Match block2main's use_complex rule for general complex integrals.
      rule = session.template Make<block2::NoTransposeRule<S, T>>(rule);
    }
    mpo = session.template Make<block2::SimplifiedMPO<S, T>>(raw, rule, false,
                                                             false);
    if (session.Root()) {
      const std::vector<typename A::pg_t> audit_labels(labels.begin(),
                                                       labels.end());
      audit_hamiltonian =
          session.template Make<Audit>(A{}, as<int>(n), audit_labels, input);
      audit_op = make_qc_mpo(audit_hamiltonian, "mrci-audit");
      input->Check();
      audit_basis = &audit_hamiltonian->basis;
#ifdef _USE_BIG_SITE
      if (sites) {
        audit_sites.emplace(*audit_basis, inactive_sites, external_sites,
                            resource);
        if constexpr (std::same_as<T, double>) {
          spin_rows.Build(*sites, *audit_sites, hamiltonian->basis,
                          *audit_basis, *hamiltonian->opf->cg, resource);
        }
        audit_basis = &audit_sites->BasisStates();
        audit_op = audit_sites->Fuse(std::move(audit_op), "mrci-audit",
                                     resource, endpoint_bytes, false);
      }
#endif
    }
#ifdef _USE_BIG_SITE
    if (sites) {
      inactive_sites = sites->InactiveSites();
      external_sites = sites->ExternalSites();
    }
#endif
  });
  if (const auto rule = session.Rule()) {
    auto qc = session.template Make<block2::ParallelRuleQC<S, T>>(
        rule->comm, rule->comm_type);
    mpo = session.template Make<block2::ParallelMPO<S, T>>(mpo, qc);
  }
  const auto mpo_seconds = mpo_timer.Elapsed().wall;
  const Timer<> seed_timer;
  const auto& basis = *site_basis;
  const auto& cg = hamiltonian->opf->cg;
  const auto vacuum = hamiltonian->vacuum;
  const auto single_info = [&] {
    return session.template Make<SingleInfo>(occupation, std::nullopt, vacuum,
                                             target, basis, inactive_sites,
                                             external_sites, resource);
  };
  std::pmr::vector<std::shared_ptr<MPS>> guesses(&resource);
  for (auto row : native_rows) {
    const auto tag = std::string("mrci-seed-") + std::to_string(row);
    const auto active = session.Copy(row, tag);
    context.Validate([&] {
      if (session.Root()) {
        Session::AuditGauge(active, session.ActiveHamiltonian()->opf->cg);
        ArrayRequire(active->dot == 1 &&
                         active->center + 1 == active->n_sites &&
                         active->canonical_form.back() == 'K',
                     ArrayErrorCode::kLayout);
        auto seed = DMRGEmbedProductSpectators<S, T>(
            active, basis, as<int>(inactive_sites), tag + "-full", resource);
        Session::AuditGauge(seed, cg);
        guesses.push_back(std::move(seed));
      }
    });
  }

  if (model_coefficients.Size()) {
    context.Validate([&] {
      if (!session.Root()) {
        return;
      }
      auto coefficients = AllocateSolverBuffer<T>(work, native_rows.size());
      std::pmr::vector<std::shared_ptr<MPS>> models(&resource);
      models.reserve(model_size);
      for (auto i = 0UZ; i < model_size; ++i) {
        auto nonzero = 0UZ;
        auto only = 0UZ;
        for (auto k = 0UZ; k < native_rows.size(); ++k) {
          const auto value = model_coefficients.At({i, k});
          coefficients.Data()[k] = value;
          if (value != T{}) {
            ++nonzero;
            only = k;
          }
        }
        if (nonzero == 1 && coefficients.Data()[only] == T{1}) {
          models.push_back(guesses[only]);
        } else {
          models.push_back(DMRGCombineResponseMPS<S, T>(
              guesses, coefficients.Span(), "mrci-model-" + std::to_string(i),
              native_bytes, resource));
        }
      }
      guesses.swap(models);
    });
  }

  std::shared_ptr<MultiMPS> state;
  MRCIMPSResult result;
  result.big_site = fused;
  result.mpo_seconds = mpo_seconds;
  result.reserved_native_bytes = ArraySizeAdd(native_bytes, endpoint_bytes);
  std::shared_ptr<MultiInfo> info;
  context.Validate([&] {
    const std::vector targets{target};
    info = session.template Make<MultiInfo>(occupation, std::nullopt, vacuum,
                                            targets, basis, inactive_sites,
                                            external_sites, resource);
    info->tag = "mrci-trial";
  });
  if (restart) {
    state =
        session.LoadContinuation(*restart, info, reference_identity, occupation,
                                 inactive_sites, external_sites, roots, bond);
  } else {
    context.Validate([&] {
      info->set_bond_dimension(as<block2::ubond_t>(bond));
      state = session.template Make<MultiMPS>(as<int>(basis.size()), 0, 2,
                                              as<int>(roots));
      state->info = info;
      if (session.Root()) {
        state->initialize(info);
        state->random_canonicalize();
        for (const auto& wfn : state->wfns) {
          ArrayRequire(wfn->total_memory >= roots, ArrayErrorCode::kShape);
          wfn->normalize();
        }
        state->save_mutable();
        info->save_mutable();
        state->save_data();
        state->deallocate();
      }
      info->deallocate_mutable();
    });
    context.Validate([&] {
      if (!session.Root()) {
        state->load_data();
      }
    });
    context.Validate([&] {
      if (!session.Root()) {
        return;
      }
      auto identity = session.template Make<block2::IdentityMPO<S, T>>(
          basis, basis, vacuum, hamiltonian->opf, "mrci-seed-identity");
      state->load_wavefunction(0);
      auto random_center = AllocateSolverBuffer<T>(
          work, (*state->wfns.front())[0]->total_memory);
      for (auto i = 0UZ; i < roots; ++i) {
        const auto center = (*state->wfns[i])[0];
        const auto orthogonalize = [&] {
          for (int pass = 0; pass < 2; ++pass) {
            for (auto j = 0UZ; j < i; ++j) {
              const auto previous = (*state->wfns[j])[0];
              T overlap{};
              ArrayRequire(BlasDotc<T>(center->total_memory, previous->data, 1,
                                       center->data, 1, overlap),
                           ArrayErrorCode::kBackend);
              for (auto k = 0UZ; k < center->total_memory; ++k) {
                center->data[k] -= overlap * previous->data[k];
              }
            }
          }
          const auto norm = center->norm();
          ArrayRequire(std::isfinite(norm), ArrayErrorCode::kNumeric);
          return norm;
        };
        double norm = 0.;
        if (i < guesses.size()) {
          ArrayRequire(center->total_memory == random_center.Size(),
                       ArrayErrorCode::kLayout);
          std::copy_n(center->data, random_center.Size(), random_center.Data());
          const auto tag =
              std::string("mrci-project-seed-") + std::to_string(i);
          const auto seed = guesses[i]->deep_copy(tag);
          Session::RightGauge(seed, cg, true);
          auto environment =
              session.template Make<Environment>(identity, state, seed, tag);
          environment->init_environments(false);
          Environment::contract_two_dot(0, seed);
          const auto effective = environment->eff_ham(
              block2::FuseTypes::FuseLR, true, false, center, seed->tensors[0]);
          (void)effective->multiply(0., nullptr);
          effective->deallocate();
          seed->unload_tensor(0);
          environment->remove_partition_files();
          norm = orthogonalize();
          if (norm > options.overlap_tolerance) {
            ++result.projected_seeds;
          } else {
            // The shared starting gauge can project distinct seeds onto the
            // same center direction. Keep Block2's independent random center.
            std::ranges::copy(random_center.Span(), center->data);
          }
        }
        if (norm <= options.overlap_tolerance) {
          norm = orthogonalize();
        }
        if (norm <= options.overlap_tolerance) {
          msg::println<1>(stderr, "MRCISD initial root {} center norm {:.3e}",
                          i, norm);
          throw ArrayError(ArrayErrorCode::kNumeric);
        }
        center->normalize();
      }
      state->save_wavefunction(0);
      state->unload_wavefunction(0);
    });
  }
  context.Broadcast(std::span(&result.projected_seeds, 1), 0);
  result.seed_seconds = seed_timer.Elapsed().wall;
  const Timer<> sweep_timer;
  bool next_forward = true;
  context.Validate([&] {
    auto environment =
        session.template Make<Environment>(mpo, state, state, "mrci-sweep");
    environment->cached_contraction = true;
    // The generic complex MultiMPS diagonal uses a dense three-factor
    // contraction for delayed operators. Keep CSR endpoint products eager.
    if (mpo->sparse_form.find('S') == std::string::npos) {
      environment->delayed_contraction = block2::OpNamesSet::normal_ops();
    }
    environment->init_environments(false);
    MRCIMultiSweep<S, T> sweep(environment, {as<block2::ubond_t>(bond)}, {0.});
    sweep.decomp_last_site = !fused;
    sweep.iprint = 0;
    sweep.cutoff = 0.;
    sweep.davidson_max_iter = 200;
    sweep.davidson_soft_max_iter = 160;
    // Block2's startup noise preserves weakly occupied bond channels. Leave
    // at least two tight, noise-free sweeps before energy-based termination.
    constexpr int noisy_sweeps = 4;
    const bool perturb = !restart && options.initial_noise > 0. &&
                         options.sweeps >= noisy_sweeps + 2;
    if (perturb) {
      sweep.noise_type = block2::NoiseTypes::ReducedPerturbativeCollected;
      sweep.noises.resize(noisy_sweeps + 1, 0.);
      std::fill_n(sweep.noises.begin(), noisy_sweeps, options.initial_noise);
    }
    const bool switch_sites = state->dot == 2 && options.two_site_sweeps > 0;
    const int startup =
        switch_sites ? options.two_site_sweeps
                     : std::min(perturb ? noisy_sweeps + 2 : 4, options.sweeps);
    const auto threshold =
        .01 * options.residual_tolerance * options.residual_tolerance;
    sweep.davidson_conv_thrds.assign(as<std::size_t>(options.sweeps),
                                     threshold);
    if (!restart && startup >= 4) {
      sweep.davidson_conv_thrds[0] = std::max(threshold, 1e-12);
      sweep.davidson_conv_thrds[1] = std::max(threshold, 1e-14);
    }
    const auto comm =
        environment->para_rule ? environment->para_rule->comm : nullptr;
    if (comm) {
      // Quiet native DMRG does not reset MPI timers at each sweep.
      comm->tcomm = comm->tidle = comm->twait = 0.;
    }
    sweep.solve(startup, !restart || restart->Forward(), 0.);
    ArrayRequire(sweep.energies.size() == as<std::size_t>(startup),
                 ArrayErrorCode::kBackend);
    if (options.sweeps > startup && !block2::has_abort_file()) {
      if (switch_sites) {
        // Start a fresh convergence history in the one-site variational space.
        result.sweeps = sweep.energies.size();
        environment->center = state->center;
        sweep.bond_dims.assign(1, as<block2::ubond_t>(bond));
        sweep.noises.erase(sweep.noises.begin(),
                           sweep.noises.begin() + startup);
        sweep.davidson_conv_thrds.erase(
            sweep.davidson_conv_thrds.begin(),
            sweep.davidson_conv_thrds.begin() + startup);
        environment->dot = 1;
        sweep.solve(options.sweeps - startup,
                    state->center == sweep.sweep_start_site,
                    options.sweep_tolerance);
        state->dot = 1;
        if (session.Root()) {
          state->save_data();
        }
      } else {
        sweep.solve(options.sweeps, sweep.forward, options.sweep_tolerance,
                    startup);
      }
    }
    if (state->dot == 1) {
      result.one_site_sweeps = sweep.energies.size();
    }
    const auto& frame = *block2::frame_<double>();
    const auto& stack_usage = frame.peak_used_memory;
    result.last_sweep_stack_peak_bytes =
        std::accumulate(stack_usage.begin(), stack_usage.end(), 0UZ);
    result.last_sweep_partition_io_seconds = frame.tread + frame.twrite;
    if (comm) {
      result.native_sweep_mpi_seconds = comm->tcomm + comm->tidle + comm->twait;
    }
    environment->remove_partition_files();
    next_forward = sweep.forward;
    result.sweeps += sweep.energies.size();
    result.discarded_weight = sweep.discarded_weights.back();
  });
  result.sweep_seconds = sweep_timer.Elapsed().wall;
  result.last_sweep_stack_peak_bytes =
      context.MaxCount(result.last_sweep_stack_peak_bytes);

  const DMRGNormProjection sd(occupation, inactive_sites, external_sites);
  const DMRGNormProjection cas(occupation, inactive_sites, external_sites,
                               DMRGChargeDefects{});
  const DMRGNormProjection reject_i(
      occupation, inactive_sites, external_sites, {},
      DMRGNormProjection::Part::kRejectedInactive);
  const DMRGNormProjection reject_e(
      occupation, inactive_sites, external_sites, {},
      DMRGNormProjection::Part::kRejectedExternal);
  const auto product = [&](std::span<const Term> terms,
                           const DMRGNormProjection& projector,
                           NDArray<T, 2> gram = {}) {
#ifdef _USE_BIG_SITE
    if constexpr (std::same_as<T, double>) {
      if (audit_sites) {
        return DMRGProductNormInto<S, T, true>(terms, *audit_basis, cg, work,
                                               &projector, gram,
                                               std::cref(spin_rows));
      }
    }
#endif
    return DMRGProductNormInto<S, T, true>(terms, *audit_basis, cg, work,
                                           &projector, gram);
  };

  std::pmr::vector<std::shared_ptr<MPS>> final(&resource);
  const Timer<> audit_timer;
  context.Validate([&] {
    result.roots = AllocateSolverBuffer<MRCIMPSRoot>(allocator, roots);
    result.overlap_spectrum = AllocateSolverBuffer<double>(allocator, roots);
    result.reference_overlaps = AllocateSolverBuffer<std::complex<double>>(
        allocator, ArrayMultiply(roots, model_size));
    result.cluster_buffer =
        AllocateSolverBuffer<MRCIMPSCluster>(allocator, roots);
    if (!session.Root()) {
      return;
    }
    std::pmr::vector<std::shared_ptr<MPS>> candidates(&resource);
    for (auto i = 0UZ; i < roots; ++i) {
      const auto tag = std::string("mrci-candidate-") + std::to_string(i);
      auto candidate =
          state->extract(as<int>(i), tag + "-multi")->make_single(tag);
      auto info = single_info();
      info->tag = tag;
      info->bond_dim = candidate->info->bond_dim;
      candidate->info = std::move(info);
      Session::AuditGauge(candidate, cg);
      candidates.push_back(std::move(candidate));
    }
    const auto count = ArrayMultiply(roots, roots);
    auto overlap_buffer = AllocateSolverBuffer<T>(work, count);
    auto h_buffer = AllocateSolverBuffer<T>(work, count);
    const NDArray<T, 2> overlap(overlap_buffer.Span(), {roots, roots});
    const NDArray<T, 2> h(h_buffer.Span(), {roots, roots});
    const T constant = as<T>(frozen.constant);
    for (auto i = 0UZ; i < roots; ++i) {
      const std::array bare{Term{nullptr, candidates[i], T{1}}};
      const auto leakage =
          std::hypot(product(bare, reject_i), product(bare, reject_e));
      if (!(leakage <= options.overlap_tolerance)) {
        msg::println<1>(stderr, "MRCISD candidate {} occupation leakage {:.3e}",
                        i, leakage);
        throw ArrayError(ArrayErrorCode::kNumeric);
      }
      for (auto j = 0UZ; j < roots; ++j) {
        const std::array terms{bare[0], Term{nullptr, candidates[j], T{1}},
                               Term{audit_op.get(), candidates[j], T{1}}};
        std::array<T, 9> cross{};
        (void)product(terms, sd, NDArray<T, 2>(cross, {3, 3}));
        overlap.At({i, j}) = cross[1];
        h.At({i, j}) = cross[2] + constant * cross[1];
      }
    }
    const auto asymmetry = MRCIMPSBilinear(h.AsConst(), false);
    if (!(asymmetry <= options.residual_tolerance)) {
      msg::println<1>(stderr, "MRCISD projected H Hermiticity defect {:.3e}",
                      asymmetry);
      throw ArrayError(ArrayErrorCode::kNumeric);
    }
    auto gauge_buffer = AllocateSolverBuffer<T>(work, count);
    auto hv_buffer = AllocateSolverBuffer<T>(work, count);
    auto small_buffer = AllocateSolverBuffer<T>(work, count);
    auto vectors_buffer = AllocateSolverBuffer<T>(work, count);
    auto energies = AllocateSolverBuffer<double>(work, roots);
    const NDArray<T, 2> gauge(gauge_buffer.Span(), {roots, roots});
    const NDArray<T, 2> hv(hv_buffer.Span(), {roots, roots});
    const NDArray<T, 2> small(small_buffer.Span(), {roots, roots});
    const NDArray<T, 2> vectors(vectors_buffer.Span(), {roots, roots});
    (void)SolveEffectiveHamiltonianInto(
        overlap.AsConst(),
        NDArray<double, 1>(result.overlap_spectrum.Span(), {roots}), {}, gauge,
        {}, {}, work);
    const auto min_overlap = result.overlap_spectrum.Span().front();
    if (!(min_overlap > options.overlap_tolerance)) {
      msg::println<1>(stderr, "MRCISD minimum overlap eigenvalue {:.3e}",
                      min_overlap);
      throw ArrayError(ArrayErrorCode::kNumeric);
    }
    for (auto i = 0UZ; i < roots; ++i) {
      for (auto j = 0UZ; j < roots; ++j) {
        gauge.At({i, j}) /= std::sqrt(result.overlap_spectrum.Data()[j]);
      }
    }
    MatmulInto(h.AsConst(), gauge.AsConst(), hv);
    MatmulInto(gauge.Adjoint(), hv.AsConst(), small);
    (void)SolveEffectiveHamiltonianInto(
        small.AsConst(), NDArray<double, 1>(energies.Span(), {roots}), {},
        vectors, {}, {}, work);
    MatmulInto(gauge.AsConst(), vectors.AsConst(), hv);
    auto coefficients = AllocateSolverBuffer<T>(work, roots);
    for (auto i = 0UZ; i < roots; ++i) {
      for (auto j = 0UZ; j < roots; ++j) {
        coefficients.Data()[j] = hv.At({j, i});
      }
      const auto tag = std::string("mrci-ritz-") + std::to_string(i);
      auto x =
          DMRGCombineResponseMPS<S, T>(candidates, coefficients.Span(), tag,
                                       native_bytes, resource, single_info());
      final.push_back(x);
      MRCIMPSRoot root{};
      root.energy = energies.Data()[i];
      root.retained_bond_dimension = x->info->bond_dim;
      const Term identity{nullptr, x, T{1}};
      const std::array bare{identity};
      root.occupation_leakage =
          std::hypot(product(bare, reject_i), product(bare, reject_e));
      const std::array residual{Term{audit_op.get(), x, T{1}},
                                Term{nullptr, x, constant - root.energy}};
      root.projected_residual = product(residual, sd);
      if (!(root.occupation_leakage <= options.overlap_tolerance) ||
          !(root.projected_residual <= options.residual_tolerance)) {
        msg::println<1>(stderr,
                        "MRCISD root {} energy {:.12f} projected residual "
                        "{:.3e} occupation leakage {:.3e}",
                        i, root.energy, root.projected_residual,
                        root.occupation_leakage);
        throw ArrayError(ArrayErrorCode::kNumeric);
      }
      const std::array relaxed{identity, Term{audit_op.get(), x, T{1}, true}};
      std::array<T, 4> cas_gram{};
      (void)product(relaxed, cas, NDArray<T, 2>(cas_gram, {2, 2}));
      root.cas_weight = std::real(cas_gram[0]);
      if (root.cas_weight > options.cas_weight_floor) {
        root.relaxed_cas_energy =
            frozen.constant + std::real(cas_gram[1]) / root.cas_weight;
        root.davidson =
            (1. - root.cas_weight) * (root.energy - root.relaxed_cas_energy);
        root.renormalized_davidson = root.davidson / root.cas_weight;
        root.energy_q = root.energy + root.davidson;
        root.energy_qr = root.energy + root.renormalized_davidson;
      } else {
        const auto invalid = std::numeric_limits<double>::quiet_NaN();
        root.relaxed_cas_energy = root.davidson = root.renormalized_davidson =
            root.energy_q = root.energy_qr = invalid;
      }
      for (auto j = 0UZ; j < model_size; ++j) {
        const std::array terms{identity, Term{nullptr, guesses[j], T{1}}};
        std::array<T, 4> cross{};
        (void)product(terms, sd, NDArray<T, 2>(cross, {2, 2}));
        result.reference_overlaps.Data()[i * model_size + j] =
            as<std::complex<double>>(ArrayConjugate(cross[1]));
        root.selected_weight += std::norm(cross[1]);
      }
      result.roots.Data()[i] = root;
    }
    for (auto i = 0UZ; i < roots; ++i) {
      for (auto j = 0UZ; j < roots; ++j) {
        const std::array terms{Term{nullptr, final[i], T{1}},
                               Term{nullptr, final[j], T{1}}};
        std::array<T, 4> cross{};
        (void)product(terms, sd, NDArray<T, 2>(cross, {2, 2}));
        overlap.At({i, j}) = cross[1];
      }
    }
    result.orthogonality_defect = MRCIMPSBilinear(overlap.AsConst(), true);
    ArrayRequire(result.orthogonality_defect <= options.overlap_tolerance,
                 ArrayErrorCode::kNumeric);
  });
  result.audit_seconds = audit_timer.Elapsed().wall;
  const Timer<> retain_timer;
  session.Retain(final, *state, next_forward, reference_identity, occupation,
                 inactive_sites, external_sites, result.states);
  context.Broadcast(std::as_writable_bytes(result.roots.Span()), 0);
  context.Broadcast(result.overlap_spectrum.Span(), 0);
  context.Broadcast(result.reference_overlaps.Span(), 0);
  context.Broadcast(std::span(&result.orthogonality_defect, 1), 0);
  for (auto first = 0UZ; first < roots;) {
    const auto eigenpairs = result.roots.Span();
    auto end = first + 1;
    while (end < roots &&
           eigenpairs[end].energy - eigenpairs[end - 1].energy <=
               std::max(options.sweep_tolerance,
                        eigenpairs[end].projected_residual +
                            eigenpairs[end - 1].projected_residual)) {
      ++end;
    }
    MRCIMPSCluster cluster{first, end - first, 0., 0.};
    for (const auto& root : eigenpairs.subspan(first, end - first)) {
      cluster.residual_norm =
          std::hypot(cluster.residual_norm, root.projected_residual);
      cluster.selected_weight += root.selected_weight;
    }
    result.cluster_buffer.Data()[result.cluster_count++] = cluster;
    first = end;
  }
  result.controlled_peak_bytes = context.MaxCount(budget.Stats().peak_bytes);
  result.retain_seconds = retain_timer.Elapsed().wall;
  result.solve_seconds = solve_timer.Elapsed().wall;
  return result;
}

struct BigSiteMRCISDOptions {
  std::size_t roots = 0;  // Use the number of supplied model states.
  std::size_t extra_frozen = 0;
  std::size_t workspace_limit = 512UZ << 20;
  GtoBackend integral_backend = kGtoBackend;
  ICStorage storage = ICStorage::kAuto;
  std::string_view scratch_dir{nullptr, 0};
  MRCIMPSOptions solver{};
};

// Each invocation optimizes one compatible native charge, spin and irrep
// block. The model selects seed states and the separate P-weight diagnostic.
template <class HF, std::size_t targets, LapackScalar T>
class BigSiteMRCISD {
 public:
  BigSiteMRCISD(const HF& hf, ICMCSCFReference<targets, T> reference)
      : hf_(hf), reference_(std::move(reference)) {}

  MRCIMPSResult Run(ExecutionContext& context,
                    const BigSiteMRCISDOptions& options = {},
                    std::span<const std::size_t> model_subset = {}) const {
    return Solve(context, options, model_subset, nullptr);
  }

  MRCIMPSResult Restart(ExecutionContext& context,
                        const DMRGRetainedMPSFiles& prior,
                        const BigSiteMRCISDOptions& options = {},
                        std::span<const std::size_t> model_subset = {}) const {
    return Solve(context, options, model_subset, &prior);
  }

 private:
  MRCIMPSResult Solve(ExecutionContext& context,
                      const BigSiteMRCISDOptions& options,
                      std::span<const std::size_t> model_subset,
                      const DMRGRetainedMPSFiles* restart) const {
#ifndef _USE_BIG_SITE
    context.Require(false, ArrayErrorCode::kBackend);
#endif
    context.Match(model_subset, 0, 0);
    context.Require(reference_.factory, ArrayErrorCode::kBackend);
    context.Require(
        options.workspace_limit && options.storage <= ICStorage::kOutOfCore,
        ArrayErrorCode::kLayout);
    context.MatchWords(std::array<std::uint64_t, 7>{
        options.roots, options.extra_frozen, options.workspace_limit,
        as<std::uint64_t>(options.integral_backend),
        as<std::uint64_t>(options.storage), options.solver.bond_dimension,
        restart != nullptr});
    const auto& mcscf = reference_.result;
    const auto& mol = mcscf.reference.Molecule();
    const auto owner = mol.ResourceOwner();
    context.Require(owner != nullptr, ArrayErrorCode::kWorkspace);
    const auto reservation = reference_.ReserveNative(context);
    const auto parent = mol.GetAllocator();
    const auto cap = reference_.AvailableBytes(context, 0);
    BudgetAllocator<true> budget(parent, cap);
    const auto allocator = budget.GetAllocator();
    const auto partition =
        reference_.Partition(context, budget, options.extra_frozen);
    const Timer<> timer;
    const auto ints = ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf, partition, ICIntegralDemand::kMRCISDNoEEEE,
        allocator, options.integral_backend);
    const auto ao2mo_time = timer.Elapsed().wall;
    const auto reference = reference_.Prepare(
        ints, allocator, context, ICNativeRDMCache{.rank_limit = 2});
    std::optional<ICReference<T>> subset;
    if (!model_subset.empty()) {
      subset.emplace(reference.Subset(model_subset, ints, allocator, &context));
    }
    const auto& model = subset ? *subset : reference;
    const auto* native = model.source ? model.source->NativeMPS() : nullptr;
    context.Require(native && model.rdm_rank_limit <= 2,
                    ArrayErrorCode::kBackend);
    context.Validate([&] { model.source->Check(); });
    const auto rdm = model.source->Profile();
    context.Require(
        rdm.native_rank_requests[3] == 0 && rdm.native_rank_requests[4] == 0,
        ArrayErrorCode::kBackend);
    const auto roots = options.roots
                           ? options.roots
                           : (restart ? restart->Roots() : model.n_states);
    context.Require(roots >= model.n_states, ArrayErrorCode::kShape);
    Buffer<std::size_t> rows;
    Buffer<T> coefficients;
    std::size_t relevant = 0;
    context.Validate([&] {
      const auto count = model.CoordinateCount();
      rows = AllocateSolverBuffer<std::size_t>(allocator, count);
      for (auto k = 0UZ; k < count; ++k) {
        for (auto i = 0UZ; i < model.n_states; ++i) {
          if (model.Coordinates(i)[k] != T{}) {
            rows.Data()[relevant++] = k;
            break;
          }
        }
      }
      ArrayRequire(relevant != 0 && count == native->rows.size(),
                   ArrayErrorCode::kLayout);
      coefficients = AllocateSolverBuffer<T>(
          allocator, ArrayMultiply(relevant, model.n_states));
      for (auto i = 0UZ; i < model.n_states; ++i) {
        for (auto k = 0UZ; k < relevant; ++k) {
          coefficients.Data()[i * relevant + k] =
              model.Coordinates(i)[rows.Data()[k]];
        }
      }
    });
    const auto reference_time = timer.Elapsed().wall - ao2mo_time;
    BasisHash binding;
    for (const auto x : mcscf.reference.Identity()) {
      binding.Byte(x);
    }
    for (const auto x : mcscf.reference.Frame().identity) {
      binding.Byte(x);
    }
    for (const auto x : mol.View().state_hash) {
      binding.Byte(x);
    }
    for (const auto word : mcscf.reference.PointGroupState().Words()) {
      binding.Word(word);
    }
    const auto c = mcscf.Coefficients();
    binding.Word(c.shape()[0]);
    binding.Word(c.shape()[1]);
    binding.Word(partition.n_frozen);
    binding.Word(partition.n_inactive);
    binding.Word(partition.n_active);
    binding.Word(partition.n_external);
    binding.Word(mcscf.active_electrons);
    binding.Word(as<std::uint64_t>(options.integral_backend));
    for (const auto col : partition.mo_order.Span()) {
      binding.Word(col);
      for (auto ao = 0UZ; ao < c.shape()[0]; ++ao) {
        binding.Scalar(c.At({ao, col}));
      }
    }
    const auto available = ICCommonCapacity(&context, budget.AvailableBytes());
    const auto native_ws = MRCIMPSNativeBytes<T>(
        ints.dims.Total(), options.solver.bond_dimension, roots);
    const auto solve_room = std::min(options.workspace_limit, available / 2);
    context.Require(native_ws < solve_room, ArrayErrorCode::kWorkspace);
    std::optional<ICExternalLadder<T>> eri;
    context.Validate([&] {
      eri.emplace(partition.n_external, allocator, nullptr,
                  ICIterationOptions{.storage = options.storage,
                                     .scratch_dir = options.scratch_dir},
                  available - solve_room);
    });
    if (PairCount(partition.n_external, ICExternalLadder<T>::kKind)) {
      MRCIPublishMolecularExternal<T>(
          *eri, mcscf.reference, mcscf.Coefficients(), partition.External(), {},
          options.integral_backend, allocator, context,
          ICCommonCapacity(&context, budget.AvailableBytes()),
          ICMolecularCoulombScale(hf_));
    }
    const auto limit = ICCommonCapacity(
        &context, std::min(options.workspace_limit, budget.AvailableBytes()));
    MRCIExternalAccess<T> io_reader(*eri);
    struct ExternalRead {
      MRCIExternalAccess<T>& reader;
      T operator()(std::size_t p, std::size_t q, std::size_t r,
                   std::size_t s) const noexcept {
        return reader.Read(p, q, r, s);
      }
      void Check() const {
        reader.Check();
      }
    };
    auto result = MRCISolveProjectedMPS(
        ints, *native, std::as_const(rows).Span().first(relevant), roots,
        ExternalRead{io_reader}, context, parent, limit, options.solver,
        MRCIMPSLayout::kBigSite,
        NDArray<const T, 2>(coefficients.Span(), {model.n_states, relevant}),
        eri->Spilled() ? &io_reader : nullptr, binding, restart);
    const auto after = model.source->Profile();
    context.Require(rdm.native_rank_requests == after.native_rank_requests &&
                        rdm.sweeps == after.sweeps &&
                        rdm.cache_hits == after.cache_hits,
                    ArrayErrorCode::kBackend);
    ICIterationProfile io;
    context.Validate([&] { eri->Finish(io); });
    result.resource_owner = owner;
    result.preparation_rdm = rdm;
    result.ao2mo_seconds = ao2mo_time;
    result.reference_seconds = reference_time;
    result.input_peak_bytes = budget.Stats().peak_bytes;
    result.eri_packed_bytes = io.eri_packed_bytes;
    result.eri_read_bytes = io.eri_read_bytes;
    result.eri_written_bytes = io.eri_written_bytes;
    return result;
  }

  const HF& hf_;
  ICMCSCFReference<targets, T> reference_;
};

}  // namespace autoqc

#endif

#endif  // AUTOQC_MRCI_MPS_HPP
