#ifndef AUTOQC_CC_HIERARCHY_ORBITAL_HPP
#define AUTOQC_CC_HIERARCHY_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "cc/cc.hpp"
#include "cc/ccsdt.hpp"
#include "cc/distributed_hierarchy.hpp"
#include "cc/distributed_kernels.hpp"
#include "cc/distributed_psa.hpp"
#include "cc/distributed_psa_response.hpp"  // IWYU pragma: export
#include "cc/hierarchy.hpp"
#include "cc/iteration.hpp"
#include "cc/molecular_distributed.hpp"  // IWYU pragma: export
#include "cc/orbital.hpp"
#include "cc/psa1.hpp"
#include "cc/psa2.hpp"
#include "cc/psa3.hpp"
#include "cc/response.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "scf/iteration.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/contraction.hpp"
#include "wick/oo.hpp"
#include "wick/orbital.hpp"
#include "wick/program.hpp"
#include "wick/reference.hpp"

namespace autoqc {

// Finite installed profiles are explicit capabilities, not a rank limit of
// the connected generator. Missing profiles never run a lower-rank fallback.
template <std::size_t rank, class T>
struct CCHierarchyProfile : WickBuildRequest<WickMethodKind::kCC, rank> {};
template <class T>
struct CCHierarchyProfile<3, T> {
  using Kernels = CanonicalCCSDTProvider<T>;
  using DistributedKernels = CCDistributedTileProvider<T>;
  using RealCoulombKernels = CanonicalCCSDTRealCoulombProvider<T>;
  template <bool psa>
  using Workspace = std::conditional_t<
      psa, CCResidualWorkspace<Kernels, PSARank1, PSARank2, PSARank3>,
      CCResidualWorkspace<Kernels>>;
  template <bool psa>
  using RealCoulombWorkspace = std::conditional_t<
      psa,
      CCResidualWorkspace<RealCoulombKernels, PSARank1, PSARank2, PSARank3>,
      CCResidualWorkspace<RealCoulombKernels>>;
};

template <std::size_t rank, class Reference, bool real_coulomb_primal = false>
class CCHierarchyOrbitalWorkspace {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using Spec = CCSpec<rank>;
  static constexpr auto kSinglesPolicy = CCSinglesPolicy::kKeep;
  static_assert(std::same_as<W, RhfWaveFunction> ||
                std::same_as<W, RohfWaveFunction> ||
                std::same_as<W, UhfWaveFunction> ||
                std::same_as<W, GhfWaveFunction>);
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  static constexpr bool kUnrestricted = std::same_as<W, UhfWaveFunction>;
  static constexpr bool kPSA =
      std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction>;
  static constexpr std::size_t kSpins =
      std::same_as<W, GhfWaveFunction> ? 1 : 2;
  static constexpr auto kChannels = Physical::kFockChannels;
  using Profile = CCHierarchyProfile<rank, T>;
  static constexpr bool kRealCoulomb =
      real_coulomb_primal && std::is_floating_point_v<T> &&
      requires { typename Profile::RealCoulombKernels; };
  using Core = decltype([] {
    if constexpr (kRealCoulomb) {
      return std::type_identity<
          typename Profile::template RealCoulombWorkspace<kPSA>>{};
    } else {
      return std::type_identity<typename Profile::template Workspace<kPSA>>{};
    }
  }())::type;
  using Kernels = decltype([] {
    if constexpr (kRealCoulomb) {
      return std::type_identity<typename Profile::RealCoulombKernels>{};
    } else {
      return std::type_identity<typename Profile::Kernels>{};
    }
  }())::type;
  static_assert(
      [] {
        if (Kernels::kRanks.size() != rank) {
          return false;
        }
        for (std::size_t i = 0; i < rank; ++i) {
          if (Kernels::kRanks[i] != i + 1) {
            return false;
          }
        }
        return true;
      }(),
      "CC<r> requires the complete excitation set 1..r");
  static constexpr std::size_t kBlocks = Core::kBlocks;
  using Columns = std::array<std::span<const std::size_t>, kSpins>;

  explicit CCHierarchyOrbitalWorkspace(Physical& physical,
                                       std::size_t frozen_core = 0,
                                       EinsumExecutionPolicy execution = {})
      : CCHierarchyOrbitalWorkspace(physical, frozen_core, execution,
                                    WickContractionMode::kDerivative) {}

 private:
  CCHierarchyOrbitalWorkspace(Physical& physical, std::size_t frozen_core,
                              EinsumExecutionPolicy execution,
                              WickContractionMode mode)
      : CCHierarchyOrbitalWorkspace(
            physical, frozen_core, execution, mode,
            ReserveProgramBytes<Kernels>(
                physical.ReferenceState().SCF().Molecule().ResourceOwner())) {}

  CCHierarchyOrbitalWorkspace(Physical& physical, std::size_t frozen_core,
                              EinsumExecutionPolicy execution,
                              WickContractionMode mode,
                              std::pair<SharedMemoryReservations::Reservation,
                                        SharedMemoryReservations::Reservation>
                                  program)
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               Limit(physical)) {
    physical.ReferenceState().Validate();
    const auto& scf = physical.ReferenceState().SCF();
    const auto mo = scf.Report().rank;
    columns_ = Allocate<std::size_t>(ArrayMultiply(2 * kSpins, mo));
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      auto ordered = Allocate<std::size_t>(mo);
      const auto [dov, majority] = SelectPSACCSDColumns(
          scf.Occupations(0), scf.Occupations(1), frozen_core, ordered.Span());
      dov_ = dov;
      majority_ = majority;
      const auto [d, o, v] = dov;
      SetColumns(0, ordered.Span().first(d + o),
                 ordered.Span().subspan(d + o, v));
      SetColumns(1, ordered.Span().first(d), ordered.Span().subspan(d, o + v));
    } else if constexpr (kUnrestricted) {
      for (std::size_t s = 0; s < kSpins; ++s) {
        auto ordered = Allocate<std::size_t>(mo);
        const auto [no, nv] = SelectCorrelatedColumns(
            scf.Occupations(s), frozen_core, ordered.Span(), 1);
        SetColumns(s, ordered.Span().first(no), ordered.Span().subspan(no, nv));
      }
    } else {
      auto ordered = Allocate<std::size_t>(mo);
      const auto [no, nv] = SelectCorrelatedColumns(
          scf.Occupations(0), frozen_core, ordered.Span(), kPSA ? 2 : 1);
      for (std::size_t s = 0; s < kSpins; ++s) {
        SetColumns(s, ordered.Span().first(no), ordered.Span().subspan(no, nv));
      }
      dov_ = {no, 0, nv};
    }
    for (std::size_t s = 0; s < kSpins; ++s) {
      no_ = ArraySizeAdd(no_, occupied_[s].size());
      nv_ = ArraySizeAdd(nv_, virtuals_[s].size());
    }
    modes_ = Allocate<std::array<std::size_t, 2>>(ArraySizeAdd(no_, nv_));
    for (std::size_t part = 0; part < 2; ++part) {
      auto at = part ? no_ : 0;
      for (std::size_t s = 0; s < kSpins; ++s) {
        for (const auto col : part ? virtuals_[s] : occupied_[s]) {
          modes_.Span()[at++] = {s ^ majority_, col};
        }
      }
    }
    for (std::size_t p = 0; p < 20; ++p) {
      const auto arity = p < 4 ? 2UZ : 4UZ, mask = p < 4 ? p : p - 4;
      for (std::size_t a = 0; a < arity; ++a) {
        shapes_[p][a] = mask & (1UZ << a) ? nv_ : no_;
      }
      const auto shape = std::span(shapes_[p]).first(arity);
      ContiguousStrides(shape, std::span(strides_[p]).first(arity));
      memory_.Add(shape);
    }
    constexpr auto alignment = kDefaultAlignment / sizeof(T);
    memory_.elements = ArrayMultiply(
        ArraySizeAdd(memory_.elements, alignment - 1) / alignment, alignment);
    data_ = Allocate<T>(ArrayMultiply(3, memory_.elements));
    Update();
    // The inline Core descriptor was already charged by sizeof(this).
    const auto budget = ArraySizeAdd(phase_.AvailableBytes(), sizeof(Core));
    if constexpr (kPSA) {
      core_.emplace(phase_.GetAllocator(), dov_, Fields(), budget, execution,
                    mode);
    } else {
      core_.emplace(phase_.GetAllocator(), no_, nv_, Fields(), budget,
                    execution, mode);
    }
    if constexpr (kUnrestricted) {
      PrepareSpinCoordinates();
    }
    program.first.Commit();
    program.second.Commit();
  }

 public:
  CCHierarchyOrbitalWorkspace(const CCHierarchyOrbitalWorkspace&) = delete;
  CCHierarchyOrbitalWorkspace& operator=(const CCHierarchyOrbitalWorkspace&) =
      delete;
  CCHierarchyOrbitalWorkspace(CCHierarchyOrbitalWorkspace&&) = delete;
  CCHierarchyOrbitalWorkspace& operator=(CCHierarchyOrbitalWorkspace&&) =
      delete;
  ~CCHierarchyOrbitalWorkspace() = default;
  std::size_t AmplitudeElements() const {
    if constexpr (kUnrestricted) {
      return spin_offsets_.back();
    } else {
      return core_->AmplitudeElements();
    }
  }
  std::size_t BlockOffset(std::size_t b) const {
    ArrayRequire(b <= kBlocks, ArrayErrorCode::kBounds);
    if constexpr (kUnrestricted) {
      return spin_offsets_[b];
    } else {
      return core_->BlockOffset(b);
    }
  }
  std::size_t FieldElements() const {
    return physical_.ValueElements();
  }
  NDArray<const T, 1> Amplitude(std::span<const T> q,
                                std::size_t block) const& {
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    ArrayRequire(block < kBlocks, ArrayErrorCode::kBounds);
    const auto values = q.subspan(BlockOffset(block),
                                  BlockOffset(block + 1) - BlockOffset(block));
    return {values, {values.size()}};
  }
  NDArray<const T, 1> Amplitude(std::span<const T>,
                                std::size_t) const&& = delete;

  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  void PrepareExecution() {
    (void)core_->PrepareSharedDerivatives();
  }

  std::size_t MajoritySpin() const {
    return majority_;
  }
  std::size_t OccupiedModes() const {
    return no_;
  }
  std::size_t VirtualModes() const {
    return nv_;
  }
  const Columns& Occupied() const& {
    return occupied_;
  }
  const Columns& Virtuals() const& {
    return virtuals_;
  }
  const Columns& Occupied() const&& = delete;
  const Columns& Virtuals() const&& = delete;
  void Update() {
    revision_ = 0;
    physical_.ReferenceState().Validate();
    Parameters<false>(physical_.Values(), Data(0));
    for (const auto x : Data(0)) {
      ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
    }
    ArrayRequire(SolverFinite(physical_.ReferenceEnergy(physical_.Values())),
                 ArrayErrorCode::kNumeric);
    revision_ = physical_.Revision();
  }
  T ValueResidualInto(std::span<const T> q, std::span<T> residual) {
    return physical_.ReferenceEnergy(physical_.Values()) +
           CorrelationResidualInto(q, residual);
  }
  T JvpInto(std::span<const T> q, std::span<const T> direction,
            std::span<const T> fields, std::span<T> residual) {
    Check(q, std::array{direction, fields}, std::array{residual});
    ArrayRequire(direction.size() == q.size() && residual.size() == q.size() &&
                     (fields.empty() || fields.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    if (fields.empty()) {
      Zero(Data(1));
    } else {
      Parameters<false>(fields, Data(1));
    }
    const auto energy =
        core_->JvpInto(CanonicalInput(q, 0), CanonicalInput(direction, 1),
                       Directions(), CanonicalOutput(residual, 2));
    PublishSpin<false>(CanonicalOutput(residual, 2), residual);
    return energy +
           (fields.empty() ? T{} : fields[physical_.ReferenceEnergyOffset()]);
  }
  void VjpInto(std::span<const T> q, T energy_seed,
               std::span<const T> residual_seed, std::span<T> qbar,
               std::span<T> field_bar) {
    Check(q, std::array{residual_seed}, std::array{qbar, field_bar});
    ArrayRequire(qbar.size() == q.size() && residual_seed.size() == q.size() &&
                     field_bar.size() == FieldElements(),
                 ArrayErrorCode::kShape);
    Zero(Data(2));
    const auto bar = CanonicalOutput(qbar, 2);
    if constexpr (kUnrestricted) {
      Zero(bar);
    }
    core_->VjpInto(CanonicalInput(q, 0), energy_seed,
                   CanonicalInput(residual_seed, 1), bar, Adjoints());
    PublishSpin<true>(bar, qbar);
    Parameters<true>(field_bar, Data(2));
    field_bar[physical_.ReferenceEnergyOffset()] += energy_seed;
  }
  std::size_t VjpJvpWorkspaceElements() const {
    CheckVersion();
    return 0;
  }
  void VjpJvpInto(std::span<const T> q, std::span<const T> direction,
                  std::span<const T> field_direction, T seed, T dseed,
                  std::span<const T> rseed, std::span<const T> drseed,
                  std::span<T> qbar, std::span<T> field_bar,
                  std::span<T> scratch) {
    Check(q, std::array{direction, field_direction, rseed, drseed},
          std::array{qbar, field_bar, scratch});
    ArrayRequire(direction.size() == q.size() && rseed.size() == q.size() &&
                     drseed.size() == q.size() && qbar.size() == q.size() &&
                     field_bar.size() == FieldElements() &&
                     (field_direction.empty() ||
                      field_direction.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    if (field_direction.empty()) {
      Zero(Data(1));
    } else {
      Parameters<false>(field_direction, Data(1));
    }
    Zero(Data(2));
    const auto bar = CanonicalOutput(qbar, 4);
    if constexpr (kUnrestricted) {
      Zero(bar);
    }
    core_->VjpJvpInto(CanonicalInput(q, 0), CanonicalInput(direction, 1),
                      Directions(), seed, dseed, CanonicalInput(rseed, 2),
                      CanonicalInput(drseed, 3), bar, Adjoints());
    PublishSpin<true>(bar, qbar);
    Parameters<true>(field_bar, Data(2));
    field_bar[physical_.ReferenceEnergyOffset()] += dseed;
  }
  void GapsInto(std::span<double> gaps) const {
    CheckVersion();
    CheckOwned(std::as_bytes(gaps));
    ArrayRequire(!ArrayRangesOverlap(gaps.data(), gaps.size_bytes(),
                                     physical_.Values().data(),
                                     physical_.Values().size_bytes()),
                 ArrayErrorCode::kAliasing);
    if constexpr (kUnrestricted) {
      ArrayRequire(gaps.size() == AmplitudeElements(), ArrayErrorCode::kShape);
      const auto fields = Fields();
      const auto each = [&](auto&& visit) {
        EachBlock([&]<std::size_t b> {
          constexpr auto r = Kernels::kRanks[b];
          const WickExcitationLayout<r> layout(no_, nv_);
          for (auto i = spin_offsets_[b]; i < spin_offsets_[b + 1]; ++i) {
            const auto at = layout.Coordinates(spin_indices_.Span()[i] -
                                               core_->BlockOffset(b));
            double gap = 0;
            for (std::size_t a = 0; a < r; ++a) {
              gap += std::real(fields[3].At({at[r + a], at[r + a]}) -
                               fields[0].At({at[a], at[a]}));
            }
            visit(i, gap);
          }
        });
      };
      each([](std::size_t, double gap) {
        ArrayRequire(std::isfinite(gap) && gap != 0, ArrayErrorCode::kNumeric);
      });
      each([&](std::size_t i, double gap) { gaps[i] = gap; });
    } else {
      core_->GapsInto(gaps);
    }
  }

  std::size_t AdjointWorkspaceElements() const {
    return CCAdjointWorkspaceElements(*this);
  }
  SolverReport AdjointInto(std::span<const T> q, std::span<T> z,
                           std::span<T> field_gradient,
                           const LinearSolverOptions& options,
                           SolverWorkspace<NDArraySpace<T>>& krylov,
                           std::span<T> scratch,
                           double root_tolerance = 1e-10) {
    return CCAdjointInto<T>(*this, q, z, field_gradient, physical_.Values(),
                            options, krylov, scratch, root_tolerance,
                            [&](const auto& writes, auto backing) {
                              Check(q, {}, writes);
                              CheckOwned(backing);
                            });
  }
  std::size_t ResponseWorkspaceElements() {
    return CorrelatedResponseWorkspaceElements(*this);
  }
  SolverReport ResponseInto(std::span<const T> q, std::span<const T> z,
                            std::span<const T> field_direction,
                            std::span<T> direction, std::span<T> z_direction,
                            std::span<T> field_gradient,
                            std::span<T> field_gradient_direction,
                            const LinearSolverOptions& options,
                            SolverWorkspace<NDArraySpace<T>>& krylov,
                            std::span<T> scratch,
                            double root_tolerance = 1e-10) {
    return CorrelatedResponseInto<T, CorrelatedAdjointPreconditioning::kGaps>(
        *this, q, z, field_direction, direction, z_direction, field_gradient,
        field_gradient_direction, physical_.Values(), options, krylov, scratch,
        root_tolerance,
        [&](const auto& reads, const auto& writes, auto backing) {
          Check(q, reads, writes);
          CheckOwned(backing);
        });
  }

 private:
  template <std::size_t, class>
  friend class CCHierarchyMethod;
  T CorrelationResidualInto(std::span<const T> q, std::span<T> residual) {
    Check(q, {}, std::array{residual});
    ArrayRequire(residual.size() == q.size(), ArrayErrorCode::kShape);
    const auto energy = core_->ValueResidualInto(CanonicalInput(q, 0),
                                                 CanonicalOutput(residual, 1));
    PublishSpin<false>(CanonicalOutput(residual, 1), residual);
    return energy;
  }
  template <class F>
  static void EachBlock(F&& visit) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (visit.template operator()<b>(), ...);
    }(std::make_index_sequence<kBlocks>{});
  }
  void PrepareSpinCoordinates() {
    const auto oa = occupied_[0].size(), ob = occupied_[1].size(),
               va = virtuals_[0].size(), vb = virtuals_[1].size();
    EachBlock([&]<std::size_t b> {
      constexpr auto r = Kernels::kRanks[b];
      auto count = 0UZ;
      for (std::size_t a = 0; a <= r; ++a) {
        count = ArraySizeAdd(
            count,
            ArrayProduct(std::array{
                WickCombinationCount(oa, a), WickCombinationCount(ob, r - a),
                WickCombinationCount(va, a), WickCombinationCount(vb, r - a)}));
      }
      spin_offsets_[b + 1] = ArraySizeAdd(spin_offsets_[b], count);
    });
    spin_indices_ = Allocate<std::size_t>(spin_offsets_.back());
    spin_values_ = Allocate<T>(ArrayMultiply(5, core_->AmplitudeElements()));
    EachBlock([&]<std::size_t b> {
      constexpr auto r = Kernels::kRanks[b];
      const WickExcitationLayout<r> layout(no_, nv_);
      auto target = spin_offsets_[b];
      for (std::size_t i = 0; i < layout.Elements(); ++i) {
        const auto at = layout.Coordinates(i);
        std::size_t holes = 0, particles = 0;
        for (std::size_t a = 0; a < r; ++a) {
          holes += at[a] < oa;
          particles += at[r + a] < va;
        }
        if (holes == particles) {
          ArrayRequire(target < spin_offsets_[b + 1], ArrayErrorCode::kShape);
          spin_indices_.Span()[target++] = core_->BlockOffset(b) + i;
        }
      }
      ArrayRequire(target == spin_offsets_[b + 1], ArrayErrorCode::kShape);
    });
  }
  // Fixed-Ms amplitudes inject into canonical colex slots with unit weights.
  // Its transpose gathers/adds; residual seeds use the same injection.
  std::span<const T> CanonicalInput(std::span<const T> q, std::size_t bank) {
    if constexpr (kUnrestricted) {
      const auto out = SpinBank(bank);
      Zero(out);
      for (std::size_t i = 0; i < q.size(); ++i) {
        out[spin_indices_.Span()[i]] = q[i];
      }
      return out;
    } else {
      return q;
    }
  }
  std::span<T> CanonicalOutput(std::span<T> q, std::size_t bank) {
    if constexpr (kUnrestricted) {
      return SpinBank(bank);
    } else {
      return q;
    }
  }
  template <bool add>
  void PublishSpin(std::span<const T> full, std::span<T> q) const {
    if constexpr (kUnrestricted) {
      for (std::size_t i = 0; i < q.size(); ++i) {
        if constexpr (add) {
          q[i] += full[spin_indices_.Span()[i]];
        } else {
          q[i] = full[spin_indices_.Span()[i]];
        }
      }
    }
  }
  std::span<T> SpinBank(std::size_t bank) {
    return spin_values_.Span().subspan(bank * core_->AmplitudeElements(),
                                       core_->AmplitudeElements());
  }
  static std::size_t Limit(Physical& physical) {
    const auto budget = physical.ReferenceState()
                            .SCF()
                            .Molecule()
                            .ResourceOwner()
                            ->AvailableBytes();
    ArrayRequire(budget >= sizeof(CCHierarchyOrbitalWorkspace),
                 ArrayErrorCode::kWorkspace);
    return budget - sizeof(CCHierarchyOrbitalWorkspace);
  }
  template <class U>
  Buffer<U> Allocate(std::size_t n) {
    auto b = Buffer<U>::Create(phase_.GetAllocator(), n);
    if (!b) {
      throw std::bad_alloc();
    }
    return std::move(b).Value();
  }
  static void Zero(std::span<T> x) {
    std::fill(x.begin(), x.end(), T{});
  }
  void SetColumns(std::size_t s, std::span<const std::size_t> occupied,
                  std::span<const std::size_t> virtuals) {
    const auto mo = physical_.ReferenceState().SCF().Report().rank;
    auto into = columns_.Span().subspan(2 * s * mo, 2 * mo);
    std::copy(occupied.begin(), occupied.end(), into.begin());
    std::copy(virtuals.begin(), virtuals.end(), into.begin() + occupied.size());
    occupied_[s] = into.first(occupied.size());
    virtuals_[s] = into.subspan(occupied.size(), virtuals.size());
  }
  std::span<T> Data(std::size_t bank) {
    return data_.Span().subspan(bank * memory_.elements, memory_.elements);
  }
  std::span<const T> Data(std::size_t bank) const {
    return data_.Span().subspan(bank * memory_.elements, memory_.elements);
  }
  auto Fields() const {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return typename Core::Fields{NDArray<const T>(
          Data(0).subspan(memory_.offsets[p], memory_.counts[p]),
          std::span(shapes_[p]).first(p < 4 ? 2 : 4),
          std::span(strides_[p]).first(p < 4 ? 2 : 4))...};
    }(std::make_index_sequence<20>{});
  }
  auto Directions() {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return typename Core::FieldDirections{
          std::span<const T>(memory_.Bind(Data(1), p))...};
    }(std::make_index_sequence<20>{});
  }
  auto Adjoints() {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return typename Core::FieldAdjoints{memory_.Bind(Data(2), p)...};
    }(std::make_index_sequence<20>{});
  }
  template <bool reverse, class U>
  void Parameters(std::span<U> fields, std::span<T> packed) {
    CorrelatedOrbitalFieldsInto<reverse>(physical_, fields, modes_.Span(), no_,
                                         memory_, shapes_, packed);
  }
  void CheckVersion() const {
    ArrayRequire(revision_ && revision_ == physical_.Revision(),
                 ArrayErrorCode::kLayout);
  }
  void CheckOwned(std::span<const std::byte> x) const {
    if (core_) {
      core_->CheckExternalBacking(x);
    }
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {data_.Span().data(), data_.Bytes()},
          {columns_.Span().data(), columns_.Bytes()},
          {modes_.Span().data(), modes_.Bytes()}}) {
      ArrayRequire(!ArrayRangesOverlap(x.data(), x.size_bytes(), region.first,
                                       region.second),
                   ArrayErrorCode::kAliasing);
    }
    if constexpr (kUnrestricted) {
      for (const auto region :
           {std::pair<const void*, std::size_t>{spin_indices_.Span().data(),
                                                spin_indices_.Bytes()},
            {spin_values_.Span().data(), spin_values_.Bytes()}}) {
        ArrayRequire(!ArrayRangesOverlap(x.data(), x.size_bytes(), region.first,
                                         region.second),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes) const {
    CheckVersion();
    physical_.ReferenceState().Validate();
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(q));
    for (auto x : reads) {
      CheckOwned(std::as_bytes(x));
    }
    for (auto x : writes) {
      CheckOwned(std::as_bytes(x));
      ArrayRequire(!ArrayRangesOverlap(x.data(), x.size_bytes(), q.data(),
                                       q.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    const NDArray<const T, 1> source(physical_.Values(), {FieldElements()});
    const std::array inputs{source.AsDynamic()};
    CheckEinsumDerivativeBuffers<T>(inputs, reads, writes);
  }
  Physical& physical_;
  BudgetAllocator<> phase_;
  std::size_t no_ = 0, nv_ = 0, majority_ = 0, revision_ = 0;
  std::array<std::size_t, 3> dov_{};
  Buffer<std::size_t> columns_;
  Buffer<std::array<std::size_t, 2>> modes_;
  Columns occupied_{}, virtuals_{};
  TensorMemoryPlan<T, 20> memory_;
  std::array<std::array<std::size_t, 4>, 20> shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, 20> strides_{};
  Buffer<T> data_;
  std::array<std::size_t, kBlocks + 1> spin_offsets_{};
  Buffer<std::size_t> spin_indices_;
  Buffer<T> spin_values_;
  std::optional<Core> core_;
};

template <std::size_t rank, class Ref>
class CCHierarchyMethod;

template <std::size_t rank, class Ref>
class CCHierarchyResult {
 public:
  using T = Ref::Scalar;
  using Work = CCHierarchyOrbitalWorkspace<rank, Ref>;
  CCHierarchyResult(const CCHierarchyResult&) = delete;
  CCHierarchyResult& operator=(const CCHierarchyResult&) = delete;
  CCHierarchyResult(CCHierarchyResult&&) = default;
  CCHierarchyResult& operator=(CCHierarchyResult&&) = delete;
  ~CCHierarchyResult() = default;
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return report_.correlation_energy;
    } else {
      return {report_.correlation_energy, report_.imaginary_energy};
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }
  bool Converged() const {
    return report_.converged;
  }
  const CCSDReport& Report() const {
    return report_;
  }
  const SCFResult<T>& Reference() const& {
    return reference_.SCF();
  }
  const SCFResult<T>& Reference() const&& = delete;
  const Ref& ReferenceState() const& {
    return reference_;
  }
  const Ref& ReferenceState() const&& = delete;
  NDArray<const T, 1> Amplitude(std::size_t excitation_rank) const& {
    using Kernels = CCHierarchyProfile<rank, T>::Kernels;
    const auto found = std::ranges::find(Kernels::kRanks, excitation_rank);
    ArrayRequire(found != Kernels::kRanks.end(), ArrayErrorCode::kBounds);
    const auto b = as<std::size_t>(found - Kernels::kRanks.begin());
    const auto values =
        amplitudes_.Span().subspan(offsets_[b], offsets_[b + 1] - offsets_[b]);
    return {values, {values.size()}};
  }
  NDArray<const T, 1> Amplitude(std::size_t) const&& = delete;
  std::span<const std::size_t> Occupied(std::size_t s = 0) const& {
    ArrayRequire(s < Work::kSpins, ArrayErrorCode::kBounds);
    return columns_.Span().subspan(2 * s * mo_rank_, counts_[s][0]);
  }
  std::span<const std::size_t> Virtuals(std::size_t s = 0) const& {
    ArrayRequire(s < Work::kSpins, ArrayErrorCode::kBounds);
    return columns_.Span().subspan(2 * s * mo_rank_ + counts_[s][0],
                                   counts_[s][1]);
  }
  std::span<const std::size_t> Occupied(std::size_t = 0) const&& = delete;
  std::span<const std::size_t> Virtuals(std::size_t = 0) const&& = delete;
  std::size_t MajoritySpin() const {
    return majority_;
  }

 private:
  friend class CCHierarchyMethod<rank, Ref>;
  explicit CCHierarchyResult(Ref reference)
      : reference_(std::move(reference)) {}
  Ref reference_;
  Buffer<T> amplitudes_;
  Buffer<std::size_t> columns_;
  std::array<std::size_t, Work::kBlocks + 1> offsets_{};
  std::array<std::array<std::size_t, 2>, Work::kSpins> counts_{};
  std::size_t mo_rank_ = 0, majority_ = 0;
  CCSDReport report_;
};

template <std::size_t rank, class Ref>
class CCHierarchyMethod {
 public:
  using T = Ref::Scalar;
  using W = Ref::WaveFunctionType;
  using MethodType = Method<const typename Ref::HamiltonianType,
                            CorrelatedWaveFunction<W, CCSpec<rank>>>;
  using Work =
      CCHierarchyOrbitalWorkspace<rank, Ref, std::is_floating_point_v<T>>;
  using Result = CCHierarchyResult<rank, Ref>;

 private:
  static constexpr bool kMolecularDistributed =
      (std::same_as<W, GhfWaveFunction> || std::same_as<W, UhfWaveFunction>) &&
      requires { typename CCHierarchyProfile<rank, T>::DistributedKernels; };
  static constexpr bool kDistributedRoot =
      kMolecularDistributed || (Work::kPSA && requires {
        typename CCHierarchyProfile<rank, T>::DistributedKernels;
      });
  template <class Kernels>
  using DistributedRoot =
      std::conditional_t<Work::kPSA,
                         DistributedPSAHierarchyResult<
                             T, Kernels, typename Work::Core::PSACouplings>,
                         DistributedCCHierarchyResult<T, Kernels>>;

 public:
  explicit CCHierarchyMethod(Ref reference)
      : reference_(std::move(reference)) {}
  CCHierarchyMethod WithFrozenCore(std::size_t n) const {
    auto x = *this;
    x.frozen_ = n;
    return x;
  }
  CCHierarchyMethod WithBackend(GtoBackend b) const {
    auto x = *this;
    x.backend_ = b;
    return x;
  }
  CCHierarchyMethod WithOptions(CCSDOptions o) const {
    o.Validate();
    auto x = *this;
    x.options_ = o;
    return x;
  }
  CCHierarchyMethod WithExecution(ExecutionPolicy p) const {
    (void)ThreadingFor(p);
    auto x = *this;
    x.execution_ = p;
    return x;
  }
  std::size_t FrozenCore() const {
    return frozen_;
  }
  GtoBackend Backend() const {
    return backend_;
  }
  const ExecutionPolicy& Execution() const& {
    return execution_;
  }
  const ExecutionPolicy& Execution() const&& = delete;
  const CCSDOptions& Options() const& {
    return options_;
  }
  const CCSDOptions& Options() const&& = delete;
  const Ref& ReferenceState() const& {
    return reference_;
  }
  const Ref& ReferenceState() const&& = delete;
  auto Run(ExecutionContext& context) const
    requires kDistributedRoot
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    return MolecularPreparation().template RunCollective<Distributed, false>(
        context, nullptr);
  }
  auto RunWithLambda(ExecutionContext& context,
                     const LinearSolverOptions& solver = {}) const
    requires(kDistributedRoot && Work::kPSA)
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    typename CCSDMethod<Ref>::template OrbitalResponseFor<Distributed> response{
        .solver = solver};
    return MolecularPreparation().template RunCollective<Distributed, false>(
        context, nullptr, &response);
  }
#if defined(AUTOQC_USE_HDF5)
  auto RunWithLambda(
      ScratchSession& scratch, const LinearSolverOptions& solver = {},
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const
    requires(kDistributedRoot && Work::kPSA)
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    typename CCSDMethod<Ref>::template OrbitalResponseFor<Distributed> response{
        .solver = solver};
    return MolecularPreparation().template RunCollective<Distributed, false>(
        scratch.Context(), &scratch, &response, nullptr, storage);
  }
  auto Run(ScratchSession& scratch,
           CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const
    requires kDistributedRoot
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    return MolecularPreparation().template RunCollective<Distributed, false>(
        scratch.Context(), &scratch, nullptr, nullptr, storage);
  }
  auto RunAndSaveCheckpoint(ScratchSession& session,
                            std::string_view name = CheckpointName(),
                            std::uint64_t generation = 1,
                            ScratchSession* scratch = nullptr) const
    requires kDistributedRoot
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    ScratchPath path;
    typename CCSDMethod<Ref>::CollectiveCheckpoint checkpoint{name, generation,
                                                              &session, &path};
    auto result =
        MolecularPreparation().template RunCollective<Distributed, false>(
            session.Context(), scratch, nullptr, &checkpoint);
    return std::pair(std::move(result), path);
  }
  // Keep the right state on disk and return its report and checkpoint path.
  auto RunToCheckpoint(ScratchSession& session, ScratchSession& scratch,
                       std::string_view name = CheckpointName(),
                       std::uint64_t generation = 1,
                       std::string_view restart_path = {},
                       std::uint64_t restart_generation = 0) const
    requires kDistributedRoot
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    ScratchPath path;
    typename CCSDMethod<Ref>::CollectiveCheckpoint checkpoint{
        name, generation,   &session,          &path,
        true, restart_path, restart_generation};
    const auto result =
        MolecularPreparation().template RunCollective<Distributed, false>(
            session.Context(), &scratch, nullptr, &checkpoint,
            CCAmplitudeStorage::kHdf5);
    return std::pair(result.Report(), path);
  }
  // Publish the verified right root and return the orbital gradient without
  // loading the final amplitude bank. The gradient is in the fixed reference
  // frame.
  auto RunToCheckpoint(ScratchSession& session, ScratchSession& scratch,
                       NDArray<T, 2> gradient,
                       std::string_view name = CheckpointName(),
                       std::uint64_t generation = 1,
                       std::string_view restart_path = {},
                       std::uint64_t restart_generation = 0,
                       const LinearSolverOptions& solver = {}) const
    requires(kMolecularDistributed && std::same_as<W, GhfWaveFunction>)
  {
    ScratchPath path;
    typename CCSDMethod<Ref>::CollectiveCheckpoint checkpoint{
        name, generation,   &session,          &path,
        true, restart_path, restart_generation};
    const auto result =
        RunMolecularGradient(session.Context(), std::nullopt, gradient, solver,
                             &scratch, &checkpoint, CCAmplitudeStorage::kHdf5);
    return std::pair(result.Report(), path);
  }
  auto RunCollectiveFromCheckpoint(ExecutionContext& context,
                                   std::string_view path,
                                   std::uint64_t generation = 0,
                                   ScratchSession* scratch = nullptr) const
    requires kDistributedRoot
  {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    typename CCSDMethod<Ref>::CollectiveCheckpoint checkpoint{path, generation};
    return MolecularPreparation().template RunCollective<Distributed, false>(
        context, scratch, nullptr, &checkpoint);
  }
  auto RunWithOrbitalGradientFromCheckpointInto(
      ExecutionContext& context, std::string_view path, NDArray<T, 2> gradient,
      std::uint64_t generation = 0, const LinearSolverOptions& solver = {},
      ScratchSession* scratch = nullptr) const
    requires(kMolecularDistributed && std::same_as<W, GhfWaveFunction>)
  {
    typename CCSDMethod<Ref>::CollectiveCheckpoint checkpoint{path, generation};
    return RunMolecularGradient(context, std::nullopt, gradient, solver,
                                scratch, &checkpoint);
  }
  auto RunWithOrbitalGradientInto(
      ScratchSession& scratch, NDArray<T, 2> gradient,
      const LinearSolverOptions& solver = {},
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const
    requires kDistributedRoot
  {
    return RunMolecularGradient(scratch, std::nullopt, gradient, solver,
                                storage);
  }
  auto RunWithOrbitalGradientInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      NDArray<T, 2> gradient, const LinearSolverOptions& solver = {},
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const
    requires kDistributedRoot
  {
    return RunMolecularGradient(scratch, coordinates, gradient, solver,
                                storage);
  }
#endif
  auto RunWithOrbitalGradientInto(ExecutionContext& context,
                                  NDArray<T, 2> gradient,
                                  const LinearSolverOptions& solver = {}) const
    requires kDistributedRoot
  {
    return RunMolecularGradient(context, std::nullopt, gradient, solver);
  }
  auto RunWithOrbitalGradientInto(ExecutionContext& context,
                                  std::span<const T> coordinates,
                                  NDArray<T, 2> gradient,
                                  const LinearSolverOptions& solver = {}) const
    requires kDistributedRoot
  {
    return RunMolecularGradient(context, coordinates, gradient, solver);
  }
  // Overwrites the action of the relaxed real-energy Hessian in the
  // ordered Givens chart after verifying the right and left responses.
  SolverReport RunWithOrbitalHessianInto(
      ExecutionContext& context, std::span<const T> coordinates,
      std::span<const T> direction, NDArray<T, 2> output,
      const LinearSolverOptions& solver = {}) const
    requires kDistributedRoot
  {
    return RunMolecularHessian(context, coordinates, direction, output, solver);
  }
#if defined(AUTOQC_USE_HDF5)
  SolverReport RunWithOrbitalHessianInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      std::span<const T> direction, NDArray<T, 2> output,
      const LinearSolverOptions& solver = {},
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const
    requires kDistributedRoot
  {
    auto& context = scratch.Context();
    if constexpr (Work::kPSA) {
      if (storage == CCAmplitudeStorage::kHdf5) {
        try {
          return RunMolecularHessian(context, coordinates, direction, output,
                                     solver, &scratch, storage, true);
        } catch (const ArrayError& error) {
          if (error.Code() != ArrayErrorCode::kWorkspace) {
            throw;
          }
        }
        return RunMolecularHessian(context, coordinates, direction, output,
                                   solver, &scratch, storage);
      }
    }
    try {
      return RunMolecularHessian(context, coordinates, direction, output,
                                 solver, &scratch, storage);
    } catch (const ArrayError& error) {
      if (storage != CCAmplitudeStorage::kAuto ||
          error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
    return RunMolecularHessian(context, coordinates, direction, output, solver,
                               &scratch, storage, true);
  }
#endif
  Result Run() const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    reference_.Validate();
    options_.Validate();
    const auto& molecule = reference_.SCF().Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    BudgetAllocator phase(molecule.GetAllocator(), owner->AvailableBytes());
    Result result(reference_);
    result.report_.reference_energy = reference_.SCF().Report().energy;
    result.report_.frozen_core = frozen_;
    const auto allocate = [&]<class U>(std::size_t count, Allocator allocator) {
      auto b = Buffer<U>::Create(allocator, count);
      if (!b) {
        throw std::bad_alloc();
      }
      return std::move(b).Value();
    };
    const auto execution = EinsumPolicyFor(execution_);
    const auto external = WithCorrelatedAOERI(
        reference_.SCF(), backend_, execution_, phase.GetAllocator(),
        owner->AvailableBytes(), [&](auto source, auto frame) {
          CorrelatedOrbitalWorkspace<Ref> physical(reference_, source, frame,
                                                   execution);
          Work work(physical, frozen_, execution, WickContractionMode::kValue);
          const auto n = work.AmplitudeElements();
          result.amplitudes_ =
              allocate.template operator()<T>(n, molecule.GetAllocator());
          std::fill(result.amplitudes_.Span().begin(),
                    result.amplitudes_.Span().end(), T{});
          result.mo_rank_ = reference_.SCF().Report().rank;
          result.majority_ = work.MajoritySpin();
          result.columns_ = allocate.template operator()<std::size_t>(
              ArrayMultiply(2 * Work::kSpins, result.mo_rank_),
              molecule.GetAllocator());
          for (std::size_t s = 0; s < Work::kSpins; ++s) {
            const auto occupied = work.Occupied()[s],
                       virtuals = work.Virtuals()[s];
            result.counts_[s] = {occupied.size(), virtuals.size()};
            auto cols = result.columns_.Span().subspan(2 * s * result.mo_rank_,
                                                       2 * result.mo_rank_);
            std::copy(occupied.begin(), occupied.end(), cols.begin());
            std::copy(virtuals.begin(), virtuals.end(),
                      cols.begin() + occupied.size());
            result.report_.spin_occupied[s ^ result.majority_] =
                occupied.size();
            result.report_.spin_virtuals[s ^ result.majority_] =
                virtuals.size();
          }
          result.report_.occupied = work.OccupiedModes();
          result.report_.virtuals = work.VirtualModes();
          for (std::size_t b = 0; b <= Work::kBlocks; ++b) {
            result.offsets_[b] = work.BlockOffset(b);
          }
          auto residual =
              allocate.template operator()<T>(n, phase.GetAllocator());
          auto candidate =
              allocate.template operator()<T>(n, phase.GetAllocator());
          auto gaps =
              allocate.template operator()<double>(n, phase.GetAllocator());
          work.GapsInto(gaps.Span());
          const NDArraySpace<T, double> space(n);
          auto mixing_options = options_.mixing;
          const auto threading =
              ThreadingFor(execution_)
                  .ForCurrentTeam(execution_.blas, execution_.max_threads);
          mixing_options.execution = {threading.blas_threads, execution_.blas};
          const auto plan = DIISWorkspace(space, space, mixing_options,
                                          owner->AvailableBytes());
          auto memory = plan.Allocate(phase.GetAllocator());
          if (!memory) {
            throw std::bad_alloc();
          }
          MixingWorkspace mixing(plan, space, space, memory.Value().Span());
          const auto allocations = [&] {
            return phase.Stats().allocations + work.Allocations() +
                   physical.Allocations();
          };
          const auto before = allocations();
          CCSDIterateInto<T>(result.amplitudes_.Span(), residual.Span(),
                             candidate.Span(), gaps.Span(), options_,
                             mixing_options, mixing, result.report_, [&] {
                               return work.CorrelationResidualInto(
                                   result.amplitudes_.Span(), residual.Span());
                             });
          result.report_.hot_controlled_allocations = allocations() - before;
          ArrayRequire(result.report_.hot_controlled_allocations == 0,
                       ArrayErrorCode::kWorkspace);
          result.report_.controlled_peak_upper_bound_bytes =
              ArraySizeAdd(ArraySizeAdd(phase.Stats().peak_bytes, work.Bytes()),
                           ArraySizeAdd(physical.Bytes(),
                                        ArraySizeAdd(result.amplitudes_.Bytes(),
                                                     result.columns_.Bytes())));
        });
    result.report_.external_payload_bytes = external.first;
    return result;
  }

 private:
  static constexpr std::string_view CheckpointName() {
    if constexpr (rank == 3) {
      if constexpr (Work::kPSA) {
        return std::same_as<W, RohfWaveFunction> ? "roccsdt.chk" : "rccsdt.chk";
      }
      return std::same_as<W, UhfWaveFunction> ? "uccsdt.chk" : "gccsdt.chk";
    } else if constexpr (rank == 4) {
      if constexpr (Work::kPSA) {
        return std::same_as<W, RohfWaveFunction> ? "roccsdtq.chk"
                                                 : "rccsdtq.chk";
      }
      return std::same_as<W, UhfWaveFunction> ? "uccsdtq.chk" : "gccsdtq.chk";
    } else {
      return "cc-hierarchy.chk";
    }
  }

  SolverReport RunMolecularHessian(
      ExecutionContext& context, std::span<const T> coordinates,
      std::span<const T> direction, NDArray<T, 2> output,
      const LinearSolverOptions& solver, ScratchSession* scratch = nullptr,
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto,
      bool archive_right = false) const {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    typename CCSDMethod<Ref>::template OrbitalResponseFor<Distributed> response{
        .solver = solver,
        .gradient = &output,
        .coordinates = coordinates,
        .direction = direction,
        .archive_right = archive_right};
    const auto result =
        MolecularPreparation()
            .template RunCollective<Distributed, !Work::kPSA, true>(
                context, scratch, &response, nullptr, storage);
    const auto& stats = result.Report();
    response.adjoint.backing_bytes = stats.controlled_peak_upper_bound_bytes;
    response.adjoint.scratch_written_bytes = stats.adjoint_basis_spill_bytes;
    response.adjoint.scratch_read_bytes = stats.adjoint_basis_reload_bytes;
    response.adjoint.scratch_rhs_written_bytes = stats.adjoint_rhs_spill_bytes;
    response.adjoint.scratch_rhs_read_bytes = stats.adjoint_rhs_reload_bytes;
    return response.adjoint;
  }
  auto MolecularPreparation() const {
    return CCSDMethod<Ref>(reference_)
        .WithFrozenCore(frozen_)
        .WithBackend(backend_)
        .WithOptions(options_)
        .WithExecution(execution_);
  }
  auto RunMolecularGradient(
      ExecutionContext& context, std::optional<std::span<const T>> coordinates,
      NDArray<T, 2> gradient, const LinearSolverOptions& solver,
      ScratchSession* scratch = nullptr,
      CCSDMethod<Ref>::CollectiveCheckpoint* checkpoint = nullptr,
      CCAmplitudeStorage storage = CCAmplitudeStorage::kAuto) const {
    using Distributed = DistributedRoot<
        typename CCHierarchyProfile<rank, T>::DistributedKernels>;
    typename CCSDMethod<Ref>::template OrbitalResponseFor<Distributed> response{
        .solver = solver, .gradient = &gradient, .coordinates = coordinates};
    return MolecularPreparation()
        .template RunCollective<Distributed, !Work::kPSA>(
            context, scratch, &response, checkpoint, storage);
  }
#if defined(AUTOQC_USE_HDF5)
  auto RunMolecularGradient(ScratchSession& scratch,
                            std::optional<std::span<const T>> coordinates,
                            NDArray<T, 2> gradient,
                            const LinearSolverOptions& solver,
                            CCAmplitudeStorage storage) const {
    auto& context = scratch.Context();
    try {
      return RunMolecularGradient(context, coordinates, gradient, solver,
                                  &scratch, nullptr, storage);
    } catch (const ArrayError& error) {
      if (Work::kPSA || storage != CCAmplitudeStorage::kAuto ||
          error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
    return RunMolecularGradient(context, coordinates, gradient, solver,
                                &scratch, nullptr, CCAmplitudeStorage::kHdf5);
  }
#endif

  Ref reference_;
  std::size_t frozen_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
  CCSDOptions options_;
};

template <class H, class W, std::size_t rank, class Model, LapackScalar T>
  requires(
      rank > 2 && requires { typename CCHierarchyProfile<rank, T>::Kernels; } &&
      (std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction> ||
       std::same_as<W, UhfWaveFunction> || std::same_as<W, GhfWaveFunction>))
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, CCSpec<rank>>,
                           NoSymmetry, const CorrelatedReference<W, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(const H& h,
                   const CorrelatedReference<W, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return CCHierarchyMethod<rank, CorrelatedReference<W, Model, T>>(reference);
  }
};
template <class H, class W, std::size_t rank, class Model, LapackScalar T>
  requires(
      rank > 2 && requires { typename CCHierarchyProfile<rank, T>::Kernels; } &&
      (std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction> ||
       std::same_as<W, UhfWaveFunction> || std::same_as<W, GhfWaveFunction>))
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, CCSpec<rank>>,
                           NoSymmetry, CorrelatedReference<W, Model, T>>
    : MethodBindingTraits<H, CorrelatedWaveFunction<W, CCSpec<rank>>,
                          NoSymmetry, const CorrelatedReference<W, Model, T>> {
};
template <class Ref>
  requires requires(const Ref& r) { CC<3>(r); }
auto CCSDT(const Ref& reference) {
  return CC<3>(reference);
}

template <std::size_t rank, class Ref>
auto OO(const CCHierarchyMethod<rank, Ref>& method) {
  return OOCCSDMethod<Ref, CCSinglesPolicy::kKeep,
                      CCHierarchyOrbitalWorkspace<rank, Ref>>(method);
}

}  // namespace autoqc

#endif  // AUTOQC_CC_HIERARCHY_ORBITAL_HPP
