#ifndef AUTOQC_NEVPT2_UNCONTRACTED_HPP
#define AUTOQC_NEVPT2_UNCONTRACTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "nevpt2/nevpt2.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"

namespace autoqc {

struct NEVPT2UncontractedOptions {
  NEVPT2Method method = NEVPT2Method::kSS;
  MSContraction ms_contraction = MSContraction::kMSMR;
  QDType qd_type = QDType::kVanVleck;
  std::size_t state_index = 0;
  double shift = 0.;
  double reference_absolute_tolerance = 1e-10;
  double reference_relative_tolerance = 1e-9;
  bool semicanonicalize = true;
  std::size_t extra_frozen = 0;
  std::size_t workspace_limit = 512UZ << 20;
  GtoBackend integral_backend = kGtoBackend;
  NEVPT2MPSResponseOptions response{};
  ICEffectiveOptions effective{};

  void Validate() const {
    ArrayRequire(
        method <= NEVPT2Method::kMS && qd_type <= QDType::kBloch &&
            ms_contraction <= MSContraction::kMSMR &&
            (method == NEVPT2Method::kQD || qd_type == QDType::kVanVleck) &&
            (method == NEVPT2Method::kMS ||
             ms_contraction == MSContraction::kMSMR) &&
            (method == NEVPT2Method::kSS || state_index == 0) &&
            (method != NEVPT2Method::kQD || shift == 0.) && workspace_limit,
        ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(shift) &&
                     std::isfinite(reference_absolute_tolerance) &&
                     std::isfinite(reference_relative_tolerance) &&
                     reference_absolute_tolerance >= 0. &&
                     reference_relative_tolerance > 0.,
                 ArrayErrorCode::kNumeric);
    response.Validate();
    effective.Validate();
  }
};

template <LapackScalar T>
struct NEVPT2UncontractedResult {
  std::shared_ptr<const MoleOwner> resource_owner;
  NEVPT2Method method{};
  MSContraction requested_ms_contraction{};
  QDType qd_type{};
  bool big_site = false;
  double shift = 0.;
  std::size_t n_states = 0, ensemble_size = 0;
  Buffer<std::size_t> model_root_ids;
  Buffer<T> h_ref, h_eff;
  Buffer<double> total_energies;
  Buffer<std::complex<double>> eigenvalues, left_vectors, right_vectors;
  ICEffectiveReport effective_report{};
  std::array<NEVPT2MPSClassResult<T>, kICExternalSectorCount> sectors{};
  double ao2mo_seconds = 0., reference_seconds = 0.;
  ICNativeRDMProfile preparation_rdm{};
  std::array<std::size_t, 5> iteration_rdm_requests{};
  std::size_t iteration_npdm_sweeps = 0;

  std::string_view MethodLabel() const noexcept {
    if (!big_site) {
      return "UC-MPS-NEVPT2";
    }
    switch (method) {
      case NEVPT2Method::kSS:
        return "SS-UC-BigSite-NEVPT2";
      case NEVPT2Method::kMS:
        return "MS-UC-BigSite-NEVPT2";
      case NEVPT2Method::kQD:
        return "QD-UC-BigSite-NEVPT2";
    }
    return "UC-BigSite-NEVPT2";
  }
};

template <LapackScalar T>
class NEVPT2UncontractedPrepared {
 public:
  NEVPT2UncontractedPrepared(
      ICMOIntegrals<T> integrals, ICReference<T> reference,
      const NEVPT2UncontractedOptions& options, ExecutionContext& context,
      Allocator allocator, std::size_t workspace_limit,
      std::shared_ptr<const MoleOwner> resource_owner = {},
      std::shared_ptr<BudgetAllocator<true>> preparation_budget = {},
      std::size_t native_bytes = 0, double ao2mo_seconds = 0.,
      double reference_seconds = 0.)
      : resource_owner_(std::move(resource_owner)),
        preparation_budget_(std::move(preparation_budget)),
        integrals_(std::move(integrals)),
        reference_(std::move(reference)),
        options_(options),
        allocator_(allocator),
        workspace_limit_(workspace_limit),
        native_bytes_(native_bytes),
        ao2mo_seconds_(ao2mo_seconds),
        reference_seconds_(reference_seconds) {
    const Timer<> reference_timer;
    options_.Validate();
    ArrayRequire(reference_.source && reference_.source->NativeMPS() &&
                     reference_.rdm_rank_limit <= 2 &&
                     &reference_.source->Context() == &context,
                 ArrayErrorCode::kBackend);
    context.Require(integrals_.dims.n_active_electrons == reference_.n_act_elec,
                    ArrayErrorCode::kLayout);
    const bool ss = options_.method == NEVPT2Method::kSS;
    const bool qd = options_.method == NEVPT2Method::kQD;
    const auto prep =
        preparation_budget_ ? preparation_budget_->GetAllocator() : allocator_;
    if (ss) {
      const std::array state{options_.state_index};
      reference_ = reference_.Subset(state, integrals_, prep, &context);
    }
    reference_.Validate(integrals_, ss || qd);
    const auto n = reference_.n_active;
    const auto square = ArrayMultiply(n, n);
    if (qd) {
      row_density_ = AllocateSolverBuffer<T>(
          prep, ArrayMultiply(reference_.n_states, square));
      for (auto row = 0UZ; row < reference_.n_states; ++row) {
        const auto rdm = reference_.ComputeRDM(row, row, 1, prep, &context);
        std::ranges::copy(rdm.rdm1.Span(), row_density_.Data() + row * square);
      }
    } else {
      const auto rdm = ss ? reference_.ComputeRDM(0, 0, 1, prep, &context)
                          : ICReferenceRDM<T>{};
      const NDArray<const T, 2> density(
          ss ? rdm.rdm1.Span() : reference_.sa_rdm1.Span(), {n, n});
      ICPrepareFockAndOrbitals(integrals_, density, options_.semicanonicalize,
                               prep, eps_i_, eps_e_, &context);
    }
    preparation_rdm_ = reference_.source->Profile();
    context.Require(preparation_rdm_.native_rank_requests[3] == 0 &&
                        preparation_rdm_.native_rank_requests[4] == 0,
                    ArrayErrorCode::kBackend);
    reference_seconds_ += reference_timer.Elapsed().wall;
  }

  NEVPT2UncontractedResult<T> Run(
      ExecutionContext& context,
      std::span<const std::size_t> model_subset = {}) const {
    return Solve(context, NEVPT2SemiInternalSolver::kBigSiteMPS, model_subset);
  }

  // The layout argument is internal. The SDK facade binds the BigSite layout.
  NEVPT2UncontractedResult<T> Solve(
      ExecutionContext& context, NEVPT2SemiInternalSolver layout,
      std::span<const std::size_t> model_subset = {}) const {
    context.Validate([&] {
      ArrayRequire(&reference_.source->Context() == &context &&
                       NEVPT2HasMPSBackend(layout),
                   ArrayErrorCode::kBackend);
      reference_.source->Check();
    });
    context.Match(model_subset, 0, 0);
    using Reservation = decltype(resource_owner_->ReserveExternalBytes(0));
    std::optional<Reservation> native;
    context.Validate([&] {
      if (native_bytes_) {
        ArrayRequire(resource_owner_ != nullptr, ArrayErrorCode::kLayout);
        native.emplace(resource_owner_->ReserveExternalBytes(native_bytes_));
      }
    });
    const auto before = reference_.source->Profile();
    const bool qd = options_.method == NEVPT2Method::kQD;
    ArrayRequire(model_subset.empty() || options_.method != NEVPT2Method::kSS,
                 ArrayErrorCode::kLayout);
    const auto subset =
        model_subset.empty()
            ? std::optional<ICReference<T>>{}
            : std::optional{reference_.Subset(model_subset, integrals_,
                                              allocator_, &context)};
    const auto& ref = subset ? *subset : reference_;
    auto limit = workspace_limit_;
    if (preparation_budget_) {
      limit = std::min(limit, preparation_budget_->AvailableBytes());
    }
    if (resource_owner_) {
      limit = std::min(limit, resource_owner_->AvailableBytes());
    }
    limit = ICCommonCapacity(&context, limit);
    const NEVPT2Options native_options{
        .method = options_.method,
        .ms_contraction = options_.ms_contraction,
        .qd_type = options_.qd_type,
        .shift = options_.shift,
        .semi_internal_solver = layout,
        .mps_response = options_.response,
    };
    const auto solve = [&](const auto& integrals, const auto& eps_i,
                           const auto& eps_e, std::size_t available,
                           std::optional<std::size_t> row = {}) {
      return NEVPT2SolveNativeClasses<T, kICExternalSectorCount>(
          integrals, ref, eps_i.Span(), eps_e.Span(), native_options, &context,
          allocator_, available, row, options_.reference_absolute_tolerance,
          options_.reference_relative_tolerance);
    };
    NEVPT2UncontractedResult<T> result;
    result.resource_owner = resource_owner_;
    result.method = options_.method;
    result.requested_ms_contraction = options_.ms_contraction;
    result.qd_type = options_.qd_type;
    result.big_site = layout == NEVPT2SemiInternalSolver::kBigSiteMPS;
    result.shift = options_.shift;
    result.ao2mo_seconds = ao2mo_seconds_;
    result.reference_seconds = reference_seconds_;
    result.preparation_rdm = preparation_rdm_;
    result.n_states = ref.n_states;
    result.ensemble_size = ref.ensemble_size;
    const auto n = ref.n_states;
    if (qd) {
      const auto a = ref.n_active;
      const auto size = ArrayMultiply(a, a);
      BudgetAllocator budget(allocator_, limit);
      const auto work = budget.GetAllocator();
      for (auto row = 0UZ; row < n; ++row) {
        auto frame = integrals_.Clone(work);
        Buffer<double> eps_i, eps_e;
        const auto original = model_subset.empty() ? row : model_subset[row];
        ICPrepareFockAndOrbitals(
            frame,
            NDArray<const T, 2>(
                row_density_.Span().subspan(original * size, size), {a, a}),
            options_.semicanonicalize, work, eps_i, eps_e, &context);
        auto response =
            solve(frame, eps_i, eps_e, budget.AvailableBytes(), row);
        if (row == 0) {
          result.sectors = std::move(response);
          continue;
        }
        for (auto c = 0UZ; c < response.size(); ++c) {
          const auto copy_row = [&](auto& out, const auto& values) {
            std::copy_n(values.Data() + row * n, n, out.Data() + row * n);
          };
          auto& dest = result.sectors[c];
          const auto& src = response[c];
          copy_row(dest.coupling, src.coupling);
          copy_row(dest.overlap, src.overlap);
          copy_row(dest.functional_defect, src.functional_defect);
          dest.columns.Data()[row] = src.columns.Data()[row];
          dest.column_active_energies.Data()[row] =
              src.column_active_energies.Data()[row];
        }
      }
    } else {
      result.sectors = solve(integrals_, eps_i_, eps_e_, limit);
    }
    const bool bloch = qd && options_.qd_type == QDType::kBloch;
    const auto n2 = ArrayMultiply(n, n);
    result.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator_, n);
    for (auto i = 0UZ; i < n; ++i) {
      result.model_root_ids.Data()[i] =
          ref.model_root_ids.Size() == n ? ref.model_root_ids.Data()[i] : i;
    }
    result.h_ref = AllocateSolverBuffer<T>(allocator_, n2);
    result.h_eff = AllocateSolverBuffer<T>(allocator_, n2);
    std::ranges::copy(ref.h_ref.Span(), result.h_ref.Data());
    std::ranges::copy(ref.h_ref.Span(), result.h_eff.Data());
    for (const auto& sector : result.sectors) {
      for (auto i = 0UZ; i < n; ++i) {
        for (auto j = 0UZ; j < n; ++j) {
          const auto at = i * n + j;
          const auto other = j * n + i;
          const auto w = sector.coupling.Data()[at];
          result.h_eff.Data()[at] +=
              (bloch
                   ? w
                   : T{.5} *
                         (w + ArrayConjugate(sector.coupling.Data()[other]))) -
              options_.shift * sector.overlap.Data()[at];
        }
      }
    }
    result.total_energies = AllocateSolverBuffer<double>(allocator_, n);
    result.eigenvalues =
        AllocateSolverBuffer<std::complex<double>>(allocator_, n);
    result.left_vectors =
        AllocateSolverBuffer<std::complex<double>>(allocator_, n2);
    result.right_vectors =
        AllocateSolverBuffer<std::complex<double>>(allocator_, n2);
    auto effective = options_.effective;
    effective.mode =
        bloch ? ICEffectiveMode::kNonHermitian : ICEffectiveMode::kHermitian;
    result.effective_report = SolveEffectiveHamiltonianInto<T>(
        NDArray<const T, 2>(result.h_eff.Span(), {n, n}),
        NDArray<double, 1>(result.total_energies.Span(), {n}),
        NDArray<std::complex<double>, 1>(result.eigenvalues.Span(), {n}), {},
        NDArray<std::complex<double>, 2>(result.left_vectors.Span(), {n, n}),
        NDArray<std::complex<double>, 2>(result.right_vectors.Span(), {n, n}),
        allocator_, effective);
    const auto after = reference_.source->Profile();
    context.Require(before.native_rank_requests == after.native_rank_requests &&
                        before.sweeps == after.sweeps &&
                        before.cache_hits == after.cache_hits,
                    ArrayErrorCode::kBackend);
    return result;
  }

 private:
  std::shared_ptr<const MoleOwner> resource_owner_;
  std::shared_ptr<BudgetAllocator<true>> preparation_budget_;
  ICMOIntegrals<T> integrals_;
  ICReference<T> reference_;
  NEVPT2UncontractedOptions options_;
  Allocator allocator_;
  std::size_t workspace_limit_;
  std::size_t native_bytes_;
  double ao2mo_seconds_, reference_seconds_;
  Buffer<T> row_density_;
  Buffer<double> eps_i_, eps_e_;
  ICNativeRDMProfile preparation_rdm_;
};

template <class HF, std::size_t targets, LapackScalar T>
class BigSiteNEVPT2 {
 public:
  BigSiteNEVPT2(const HF& hf, ICMCSCFReference<targets, T> reference)
      : hf_(hf), reference_(std::move(reference)) {}

  NEVPT2UncontractedPrepared<T> Prepare(
      ExecutionContext& context,
      const NEVPT2UncontractedOptions& options = {}) const {
    context.Require(
        reference_.factory &&
            NEVPT2HasMPSBackend(NEVPT2SemiInternalSolver::kBigSiteMPS),
        ArrayErrorCode::kBackend);
    const auto& mcscf = reference_.result;
    const auto& mol = mcscf.reference.Molecule();
    auto owner = mol.ResourceOwner();
    context.Validate([&] {
      options.Validate();
      ArrayRequire(owner != nullptr, ArrayErrorCode::kLayout);
    });
    context.MatchWords(std::array<std::uint64_t, 22>{
        as<std::uint64_t>(options.method),
        as<std::uint64_t>(options.ms_contraction),
        as<std::uint64_t>(options.qd_type),
        options.state_index,
        std::bit_cast<std::uint64_t>(options.shift),
        options.semicanonicalize,
        options.extra_frozen,
        options.workspace_limit,
        as<std::uint64_t>(options.integral_backend),
        options.response.bond_dimension,
        as<std::uint64_t>(options.response.sweeps),
        as<std::uint64_t>(options.response.two_site_sweeps),
        std::bit_cast<std::uint64_t>(options.reference_absolute_tolerance),
        std::bit_cast<std::uint64_t>(options.reference_relative_tolerance),
        as<std::uint64_t>(options.response.local_iterations),
        std::bit_cast<std::uint64_t>(options.response.cutoff),
        std::bit_cast<std::uint64_t>(options.response.local_relative_tolerance),
        std::bit_cast<std::uint64_t>(
            options.response.residual_absolute_tolerance),
        std::bit_cast<std::uint64_t>(
            options.response.residual_relative_tolerance),
        std::bit_cast<std::uint64_t>(
            options.effective.imaginary_warning_tolerance),
        std::bit_cast<std::uint64_t>(
            options.effective.imaginary_failure_tolerance),
        std::bit_cast<std::uint64_t>(
            options.effective.biorthogonality_tolerance)});
    const auto reservation = reference_.ReserveNative(context);
    const auto parent = mol.GetAllocator();
    const auto native_bytes = mcscf.native_reservation_bytes;
    context.Require(native_bytes < context.MemoryLimit(),
                    ArrayErrorCode::kWorkspace);
    const auto cap = ICCommonCapacity(
        &context, std::min(context.MemoryLimit() - native_bytes,
                           owner->AvailableBytes()));
    using Budget = BudgetAllocator<true>;
    std::shared_ptr<Budget> prep;
    context.Validate([&] {
      prep = std::allocate_shared<Budget>(
          ResourceAllocator<Budget, decltype(owner)>(parent, owner), parent,
          cap);
    });
    const auto allocator = prep->GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf, allocator, options.extra_frozen);
    const Timer<> timer;
    auto ints = ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf, partition, ICIntegralDemand::kNEVPT2, allocator,
        options.integral_backend);
    const auto ao2mo_seconds = timer.Elapsed().wall;
    auto ref = reference_.Prepare(ints, allocator, context,
                                  ICNativeRDMCache{.rank_limit = 2});
    return NEVPT2UncontractedPrepared<T>(
        std::move(ints), std::move(ref), options, context, parent,
        options.workspace_limit, owner, std::move(prep), native_bytes,
        ao2mo_seconds, timer.Elapsed().wall - ao2mo_seconds);
  }

  NEVPT2UncontractedResult<T> Run(
      ExecutionContext& context, const NEVPT2UncontractedOptions& options = {},
      std::span<const std::size_t> model_subset = {}) const {
    return Prepare(context, options).Run(context, model_subset);
  }

 private:
  const HF& hf_;
  ICMCSCFReference<targets, T> reference_;
};

}  // namespace autoqc

#endif  // AUTOQC_NEVPT2_UNCONTRACTED_HPP
