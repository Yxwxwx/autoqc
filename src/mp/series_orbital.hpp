#ifndef AUTOQC_MP_SERIES_ORBITAL_HPP
#define AUTOQC_MP_SERIES_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <utility>

#include "method.hpp"
#include "mp/molecular_distributed.hpp"
#include "mp/mp.hpp"
#include "mp/orbital.hpp"
#include "mp/response.hpp"
#include "mp/series.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/contraction.hpp"
#include "wick/oo.hpp"
#include "wick/orbital.hpp"

namespace autoqc {

// Borrows the physical trial and retains its ordered MO/spin identities.
// This optional header keeps high-order providers out of ordinary MP2 users.
// The resident full-index lowering is budgeted; it is not a spin-free kernel.
template <std::size_t order, class Reference>
class MPSeriesOrbitalWorkspace {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  using Spec = MPSpec<order>;
  static constexpr std::size_t kPerturbationOrder = order;
  static constexpr auto kFunctional = MP2Functional::kRS;
  static constexpr std::size_t kSpins =
      std::same_as<W, GhfWaveFunction> ? 1 : 2;
  static constexpr auto kCoordinates = std::same_as<W, GhfWaveFunction>
                                           ? MPSeriesCoordinates::kGeneral
                                           : MPSeriesCoordinates::kConstrained;
  using Core = MPSeriesWorkspace<order, T, kCoordinates>;
  using Kernels = Core::Kernels;
  using Columns = std::array<std::span<const std::size_t>, kSpins>;

  explicit MPSeriesOrbitalWorkspace(Physical& physical,
                                    std::size_t frozen_core = 0,
                                    EinsumExecutionPolicy execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               Limit(physical)),
        execution_(execution) {
    const auto& scf = physical_.ReferenceState().SCF();
    physical_.ReferenceState().Validate();
    const auto rank = scf.Report().rank;
    columns_ = Allocate<std::size_t>(ArrayMultiply(kSpins, rank));
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto sizes = SelectRohfMPColumns(
          scf.Occupations(0), scf.Occupations(1), frozen_core, columns_.Span());
      for (std::size_t s = 0; s < kSpins; ++s) {
        occupied_[s] = columns_.Span().subspan(s * rank, sizes[s].first);
        virtuals_[s] =
            columns_.Span().subspan(s * rank + sizes[s].first, sizes[s].second);
      }
    } else {
      for (std::size_t s = 0; s < kSpins; ++s) {
        const auto storage = columns_.Span().subspan(s * rank, rank);
        const auto channel = Physical::kFockChannels == 1 ? 0 : s;
        const auto [no, nv] = SelectCorrelatedColumns(
            scf.Occupations(channel), frozen_core, storage,
            std::same_as<W, RhfWaveFunction> ? 2 : 1);
        occupied_[s] = storage.first(no);
        virtuals_[s] = storage.subspan(no, nv);
      }
    }
    Prepare();
  }
  MPSeriesOrbitalWorkspace(Physical& physical, const Columns& occupied,
                           const Columns& virtuals,
                           EinsumExecutionPolicy execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               Limit(physical)),
        execution_(execution) {
    physical_.ReferenceState().Validate();
    const auto rank = physical_.ReferenceState().SCF().Report().rank;
    columns_ = Allocate<std::size_t>(ArrayMultiply(2 * kSpins, rank));
    for (std::size_t s = 0; s < kSpins; ++s) {
      ArrayRequire(occupied[s].size() <= rank && virtuals[s].size() <= rank,
                   ArrayErrorCode::kShape);
      auto storage = columns_.Span().subspan(2 * s * rank, 2 * rank);
      std::copy(occupied[s].begin(), occupied[s].end(), storage.begin());
      std::copy(virtuals[s].begin(), virtuals[s].end(), storage.begin() + rank);
      occupied_[s] = storage.first(occupied[s].size());
      virtuals_[s] = storage.subspan(rank, virtuals[s].size());
    }
    Prepare();
  }
  MPSeriesOrbitalWorkspace(const MPSeriesOrbitalWorkspace&) = delete;
  MPSeriesOrbitalWorkspace& operator=(const MPSeriesOrbitalWorkspace&) = delete;
  MPSeriesOrbitalWorkspace(MPSeriesOrbitalWorkspace&&) = delete;
  MPSeriesOrbitalWorkspace& operator=(MPSeriesOrbitalWorkspace&&) = delete;
  ~MPSeriesOrbitalWorkspace() = default;

  std::size_t AmplitudeElements() const {
    return core_->AmplitudeElements();
  }
  std::size_t FieldElements() const {
    return physical_.ValueElements();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  const Columns& Occupied() const& {
    return occupied_;
  }
  const Columns& Virtuals() const& {
    return virtuals_;
  }
  const Columns& Occupied() const&& = delete;
  const Columns& Virtuals() const&& = delete;
  std::array<std::size_t, 2> Orbital(std::size_t mode) const {
    ArrayRequire(mode < modes_.Size(), ArrayErrorCode::kBounds);
    return modes_.Span()[mode];
  }

  // Physical Update/Jvp/Vjp all advance the value revision, even at the same C.
  // A failed refresh invalidates this binding before touching caller outputs.
  void Update() {
    revision_ = 0;
    physical_.ReferenceState().Validate();
    Parameters<false>(physical_.Values(), Data(0));
    for (const auto x : Data(0)) {
      ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
    }
    ArrayRequire(SolverFinite(physical_.ReferenceEnergy(physical_.Values())),
                 ArrayErrorCode::kNumeric);
    ValidatePartition();
    revision_ = physical_.Revision();
  }
  T ValueResidualInto(std::span<const T> q, std::span<T> residual) {
    Check(q, {}, std::array{residual});
    ArrayRequire(residual.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    return core_->ValueResidualInto(q, ReferenceEnergy(), residual);
  }
  T JvpInto(std::span<const T> q, std::span<const T> direction,
            std::span<const T> field_direction, std::span<T> tangent) {
    Check(q, std::array{direction, field_direction}, std::array{tangent});
    ArrayRequire(direction.size() == AmplitudeElements() &&
                     tangent.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    PackDirection(field_direction);
    core_->JvpInto(q, direction, Directions(), tangent);
    return core_->EnergyJvpInto(
        q, direction, Directions(), ReferenceEnergy(),
        field_direction.empty()
            ? T{}
            : field_direction[physical_.ReferenceEnergyOffset()]);
  }
  void VjpInto(std::span<const T> q, T energy_seed,
               std::span<const T> residual_seed, std::span<T> q_bar,
               std::span<T> field_bar) {
    Check(q, std::array{residual_seed}, std::array{q_bar, field_bar});
    CheckReverse(residual_seed, q_bar, field_bar);
    std::fill(Data(2).begin(), Data(2).end(), T{});
    const auto reference_bar = core_->EnergyVjpInto(
        q, ReferenceEnergy(), energy_seed, q_bar, Adjoints());
    core_->VjpInto(q, residual_seed, q_bar, Adjoints());
    Parameters<true>(field_bar, Data(2));
    field_bar[physical_.ReferenceEnergyOffset()] += reference_bar;
  }
  std::size_t VjpJvpWorkspaceElements() {
    CheckRevision();
    return 0;
  }
  void VjpJvpInto(std::span<const T> q, std::span<const T> direction,
                  std::span<const T> field_direction, T energy_seed,
                  T energy_seed_direction, std::span<const T> residual_seed,
                  std::span<const T> residual_seed_direction,
                  std::span<T> q_bar, std::span<T> field_bar,
                  std::span<T> scratch = {}) {
    Check(q,
          std::array{direction, field_direction, residual_seed,
                     residual_seed_direction},
          std::array{q_bar, field_bar, scratch});
    CheckReverse(residual_seed, q_bar, field_bar);
    ArrayRequire(direction.size() == AmplitudeElements() &&
                     residual_seed_direction.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    PackDirection(field_direction);
    std::fill(Data(2).begin(), Data(2).end(), T{});
    const auto reference_bar = core_->EnergyVjpJvpInto(
        q, direction, Directions(), ReferenceEnergy(),
        field_direction.empty()
            ? T{}
            : field_direction[physical_.ReferenceEnergyOffset()],
        energy_seed, energy_seed_direction, q_bar, Adjoints());
    core_->VjpJvpInto(q, direction, Directions(), residual_seed,
                      residual_seed_direction, q_bar, Adjoints());
    Parameters<true>(field_bar, Data(2));
    field_bar[physical_.ReferenceEnergyOffset()] += reference_bar;
  }
  void CorrectionsInto(std::span<const T> q, std::span<T> corrections) {
    Check(q, {}, std::array{corrections});
    core_->CorrectionsInto(q, ReferenceEnergy(), corrections);
  }
  auto RootWorkspace(const LinearSolverOptions& options,
                     std::size_t budget = kMaxAllocation) {
    return SolveWorkspace<MPSeriesLinearSystem::kAdjoint>(options, budget);
  }
  template <MPSeriesLinearSystem system>
  auto SolveWorkspace(const LinearSolverOptions& options,
                      std::size_t budget = kMaxAllocation) {
    CheckRevision();
    return core_->template SolveWorkspace<system>(options, budget);
  }
  auto SolveInto(std::span<T> q, LinearSolverOptions options,
                 std::span<std::byte> backing) {
    Check(q, {}, {});
    ArrayRequire(
        !ArrayRangesOverlap(q.data(), q.size_bytes(), physical_.Values().data(),
                            physical_.Values().size_bytes()),
        ArrayErrorCode::kAliasing);
    CheckBacking(backing, std::array{std::span<const T>(q)});
    return core_->SolveInto(q, options, backing);
  }
  auto AdjointInto(std::span<const T> q, std::span<const T> rhs,
                   std::span<T> output, LinearSolverOptions options,
                   std::span<std::byte> backing) {
    Check(q, std::array{rhs}, std::array{output});
    CheckBacking(backing, std::array{q, rhs, std::span<const T>(output)});
    return core_->AdjointInto(q, rhs, output, options, backing);
  }
  auto LinearizedInto(std::span<const T> q, std::span<const T> rhs,
                      std::span<T> output, LinearSolverOptions options,
                      std::span<std::byte> backing) {
    Check(q, std::array{rhs}, std::array{output});
    CheckBacking(backing, std::array{q, rhs, std::span<const T>(output)});
    return core_->LinearizedInto(q, rhs, output, options, backing);
  }
  auto ResponseInto(std::span<const T> q, std::span<const T> field_direction,
                    std::span<T> direction, LinearSolverOptions options,
                    std::span<std::byte> backing,
                    double root_tolerance = 1e-10) {
    Check(q, std::array{field_direction}, std::array{direction});
    CheckBacking(backing,
                 std::array{q, field_direction, std::span<const T>(direction)});
    PackDirection(field_direction);
    return core_->ResponseInto(q, Directions(), direction, options, backing,
                               root_tolerance);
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
    return CorrelatedResponseInto<T>(
        *this, q, z, field_direction, direction, z_direction, field_gradient,
        field_gradient_direction, physical_.Values(), options, krylov, scratch,
        root_tolerance,
        [&](const auto& reads, const auto& writes, auto backing) {
          Check(q, reads, writes);
          CheckOwned(backing);
        });
  }

 private:
  static std::size_t Limit(Physical& physical) {
    const auto owner =
        physical.ReferenceState().SCF().Molecule().ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto limit = owner->AvailableBytes();
    ArrayRequire(limit >= sizeof(MPSeriesOrbitalWorkspace),
                 ArrayErrorCode::kWorkspace);
    return limit - sizeof(MPSeriesOrbitalWorkspace);
  }
  template <class U>
  Buffer<U> Allocate(std::size_t n) {
    auto value = Buffer<U>::Create(phase_.GetAllocator(), n);
    if (!value) {
      throw std::bad_alloc();
    }
    return std::move(value).Value();
  }
  template <class F>
  static void Each(F&& f) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (f.template operator()<b>(), ...);
    }(std::make_index_sequence<Core::kBlocks>{});
  }
  template <std::size_t b>
  auto Layout() const {
    return WickExcitationLayout<Kernels::kAmplitudeOrders[b][1]>(no_, nv_);
  }
  template <std::size_t r>
  bool Allowed(const std::array<std::size_t, 2 * r>& at) const {
    if constexpr (kSpins == 1) {
      return true;
    }
    int change = 0;
    for (std::size_t i = 0; i < r; ++i) {
      change +=
          as<int>(Orbital(at[i])[0]) - as<int>(Orbital(no_ + at[r + i])[0]);
    }
    return change == 0;
  }
  std::span<T> Data(std::size_t bank) {
    return data_.Span().subspan(bank * memory_.elements, memory_.elements);
  }
  auto Fields() {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return typename Core::Fields{NDArray<const T>(
          memory_.Bind(Data(0), p), std::span(shapes_[p]).first(p < 4 ? 2 : 4),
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
  T ReferenceEnergy() const {
    return physical_.ReferenceEnergy(physical_.Values());
  }
  void PackDirection(std::span<const T> fields) {
    ArrayRequire(fields.empty() || fields.size() == FieldElements(),
                 ArrayErrorCode::kShape);
    if (fields.empty()) {
      std::fill(Data(1).begin(), Data(1).end(), T{});
    } else {
      Parameters<false>(fields, Data(1));
    }
  }
  template <bool reverse, class U>
  void Parameters(std::span<U> fields, std::span<T> packed) {
    CorrelatedOrbitalFieldsInto<reverse>(physical_, fields, modes_.Span(), no_,
                                         memory_, shapes_, packed);
  }
  void Prepare() {
    auto program = ReserveProgramBytes<Kernels>(
        physical_.ReferenceState().SCF().Molecule().ResourceOwner());
    const auto& scf = physical_.ReferenceState().SCF();
    const auto rank = scf.Report().rank;
    for (std::size_t s = 0; s < kSpins; ++s) {
      const auto channel = Physical::kFockChannels == 1 ? 0 : s;
      for (std::size_t part = 0; part < 2; ++part) {
        const auto columns = part ? virtuals_[s] : occupied_[s];
        for (std::size_t k = 0; k < columns.size(); ++k) {
          const auto col = columns[k];
          ArrayRequire(col < rank && (part ? scf.Occupations(channel)[col] == 0
                                           : scf.Occupations(channel)[col] > 0),
                       ArrayErrorCode::kLayout);
          ArrayRequire(std::find(columns.begin(), columns.begin() + k, col) ==
                           columns.begin() + k,
                       ArrayErrorCode::kLayout);
        }
      }
    }
    if constexpr (std::same_as<W, RhfWaveFunction>) {
      ArrayRequire(std::ranges::equal(occupied_[0], occupied_[1]) &&
                       std::ranges::equal(virtuals_[0], virtuals_[1]),
                   ArrayErrorCode::kLayout);
    }
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      for (std::size_t p = 0; p < rank; ++p) {
        if (scf.Occupations(0)[p] && scf.Occupations(1)[p]) {
          ArrayRequire((std::find(occupied_[0].begin(), occupied_[0].end(),
                                  p) != occupied_[0].end()) ==
                           (std::find(occupied_[1].begin(), occupied_[1].end(),
                                      p) != occupied_[1].end()),
                       ArrayErrorCode::kLayout);
        }
      }
    }
    for (std::size_t s = 0; s < kSpins; ++s) {
      no_ = ArraySizeAdd(no_, occupied_[s].size());
      nv_ = ArraySizeAdd(nv_, virtuals_[s].size());
    }
    modes_ = Allocate<std::array<std::size_t, 2>>(ArraySizeAdd(no_, nv_));
    for (std::size_t part = 0; part < 2; ++part) {
      auto cursor = part ? no_ : 0;
      for (std::size_t s = 0; s < kSpins; ++s) {
        for (const auto col : part ? virtuals_[s] : occupied_[s]) {
          modes_.Span()[cursor++] = {s, col};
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
    // Each value/direction/adjoint bank must start at the plan's alignment.
    constexpr auto alignment = kDefaultAlignment / sizeof(T);
    memory_.elements = ArrayMultiply(
        ArraySizeAdd(memory_.elements, alignment - 1) / alignment, alignment);
    data_ = Allocate<T>(ArrayMultiply(3, memory_.elements));
    spectrum_ = Allocate<double>(modes_.Size());
    LapackWorkspaceSize largest{};
    std::size_t dim = 0;
    for (std::size_t s = 0; s < kSpins; ++s) {
      for (const auto columns : {occupied_[s], virtuals_[s]}) {
        if (columns.empty()) {
          continue;
        }
        dim = std::max(dim, columns.size());
        const auto query = EighWorkspace<T>(columns.size(), false);
        largest.scalar = std::max(largest.scalar, query.scalar);
        largest.real = std::max(largest.real, query.real);
        largest.integer = std::max(largest.integer, query.integer);
      }
    }
    vectors_ = Allocate<T>(ArrayMultiply(dim, dim));
    scalar_ = Allocate<T>(largest.scalar);
    real_ = Allocate<double>(largest.real);
    integer_ = Allocate<int>(largest.integer);
    Update();
    Buffer<std::uint8_t> mask;
    if constexpr (kSpins == 2) {
      std::size_t count = 0;
      Each([&]<std::size_t b> {
        count = ArraySizeAdd(count, Layout<b>().Elements());
      });
      mask = Allocate<std::uint8_t>(count);
      std::size_t cursor = 0;
      Each([&]<std::size_t b> {
        constexpr auto r = Kernels::kAmplitudeOrders[b][1];
        const auto layout = Layout<b>();
        for (std::size_t i = 0; i < layout.Elements(); ++i) {
          mask.Span()[cursor++] = Allowed<r>(layout.Coordinates(i));
        }
      });
    }
    core_.emplace(phase_.GetAllocator(), no_, nv_, Fields(), phase_.Limit(),
                  execution_, mask.Span());
    program.first.Commit();
    program.second.Commit();
  }
  void ValidatePartition() {
    const BlasThreadScope threads(execution_.blas.local_thread_override ? 1
                                                                        : 0);
    for (std::size_t part = 0; part < 2; ++part) {
      std::size_t start = 0;
      const auto width = part ? nv_ : no_, slot = part ? 3UZ : 0UZ;
      for (std::size_t s = 0; s < kSpins; ++s) {
        const auto dim = (part ? virtuals_[s] : occupied_[s]).size();
        if (!dim) {
          continue;
        }
        const NDArray<const T, 2> fock(memory_.Bind(Data(0), slot), {dim, dim},
                                       {as<std::ptrdiff_t>(width), 1},
                                       start * (width + 1));
        for (std::size_t i = 0; i < dim; ++i) {
          for (std::size_t j = 0; j < dim; ++j) {
            ArrayRequire(
                std::abs(fock.At({i, j}) - ArrayConjugate(fock.At({j, i}))) <=
                    1e-10 * (1 + std::abs(fock.At({i, j}))),
                ArrayErrorCode::kNumeric);
          }
        }
        const LapackWorkspace<T> work{scalar_.Span(), real_.Span(),
                                      integer_.Span()};
        ArrayRequire(
            EighInto(
                fock,
                NDArray<double, 1>(
                    spectrum_.Span().subspan((part ? no_ : 0) + start, dim),
                    {dim}),
                NDArray<T, 2>(vectors_.Span().first(ArrayMultiply(dim, dim)),
                              {dim, dim}),
                work) == 0,
            ArrayErrorCode::kBackend);
        start += dim;
      }
    }
    Each([&]<std::size_t b> {
      constexpr auto r = Kernels::kAmplitudeOrders[b][1];
      const auto layout = Layout<b>();
      for (std::size_t i = 0; i < layout.Elements(); ++i) {
        const auto at = layout.Coordinates(i);
        if (!Allowed<r>(at)) {
          continue;
        }
        double gap = 0;
        for (std::size_t a = 0; a < r; ++a) {
          gap += spectrum_.Span()[no_ + at[r + a]] - spectrum_.Span()[at[a]];
        }
        ArrayRequire(std::isfinite(gap) && gap != 0, ArrayErrorCode::kNumeric);
      }
    });
  }
  void CheckRevision() {
    physical_.ReferenceState().Validate();
    ArrayRequire(revision_ != 0 && revision_ == physical_.Revision(),
                 ArrayErrorCode::kLayout);
  }
  void CheckReverse(std::span<const T> seed, std::span<T> q_bar,
                    std::span<T> field_bar) {
    ArrayRequire(seed.size() == AmplitudeElements() &&
                     q_bar.size() == AmplitudeElements() &&
                     field_bar.size() == FieldElements(),
                 ArrayErrorCode::kShape);
  }
  void CheckOwned(std::span<const std::byte> storage) {
    const auto check = [&](const void* p, std::size_t n) {
      ArrayRequire(
          !ArrayRangesOverlap(storage.data(), storage.size_bytes(), p, n),
          ArrayErrorCode::kAliasing);
    };
    check(this, sizeof(*this));
    const auto owned = [&](const auto& buffer) {
      check(buffer.Span().data(), buffer.Bytes());
    };
    owned(columns_);
    owned(modes_);
    owned(data_);
    owned(spectrum_);
    owned(vectors_);
    owned(scalar_);
    owned(real_);
    owned(integer_);
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes) {
    CheckRevision();
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(q));
    for (auto r : reads) {
      CheckOwned(std::as_bytes(r));
    }
    for (std::size_t i = 0; i < writes.size(); ++i) {
      const auto out = writes[i];
      CheckOwned(std::as_bytes(out));
      const auto check = [&](auto span) {
        ArrayRequire(!ArrayRangesOverlap(out.data(), out.size_bytes(),
                                         span.data(), span.size_bytes()),
                     ArrayErrorCode::kAliasing);
      };
      check(q);
      check(reads);
      check(writes);
      check(physical_.Values());
      for (const auto r : reads) {
        check(r);
      }
      for (std::size_t j = 0; j < i; ++j) {
        check(writes[j]);
      }
    }
  }
  void CheckBacking(std::span<std::byte> backing,
                    std::span<const std::span<const T>> spans) {
    CheckOwned(backing);
    const auto check = [&](auto values) {
      ArrayRequire(!ArrayRangesOverlap(backing.data(), backing.size_bytes(),
                                       values.data(), values.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    check(physical_.Values());
    for (auto span : spans) {
      check(span);
    }
  }
  Physical& physical_;
  BudgetAllocator<> phase_;
  EinsumExecutionPolicy execution_;
  Buffer<std::size_t> columns_;
  Buffer<std::array<std::size_t, 2>> modes_;
  Columns occupied_{}, virtuals_{};
  std::size_t no_ = 0, nv_ = 0, revision_ = 0;
  std::array<std::array<std::size_t, 4>, 20> shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, 20> strides_{};
  TensorMemoryPlan<T, 20> memory_;
  Buffer<T> data_, vectors_, scalar_;
  Buffer<double> spectrum_, real_;
  Buffer<int> integer_;
  std::optional<Core> core_;
};

template <class Reference, class Work>
class DistributedOOMPResult {
 public:
  using T = Reference::Scalar;
  using Inner = DistributedMPSeriesResult<Work::kPerturbationOrder, Reference,
                                          MPDistributedProvider<T>>;

  const OOMPReport& Report() const& {
    return report_;
  }
  const OOMPReport& Report() const&& = delete;
  bool Converged() const {
    return report_.status == SolverStatus::kConverged;
  }
  double TotalEnergy() const {
    return report_.total_energy;
  }
  double CorrelationEnergy() const {
    return State().CorrelationEnergy();
  }
  const Inner& State() const& {
    ArrayRequire(report_.output_valid && current_, ArrayErrorCode::kNumeric);
    return *current_;
  }
  const Inner& State() const&& = delete;
  NDArray<const T, 1> Coordinates() const& {
    (void)State();
    return {point_.Span(), {point_.Size()}};
  }
  NDArray<const T, 1> Coordinates() const&& = delete;
  NDArray<const T, 1> OrbitalGradient() const& {
    (void)State();
    return {gradient_.Span(), {gradient_.Size()}};
  }
  NDArray<const T, 1> OrbitalGradient() const&& = delete;

 private:
  friend class OOMPMethod<Reference, Work>;
  Reference reference_;
  std::optional<Inner> current_;
  Buffer<T> point_, gradient_;
  OOMPReport report_;
  explicit DistributedOOMPResult(Reference reference)
      : reference_(std::move(reference)) {}
};

template <class W, LapackScalar T>
static std::array<std::size_t, 2> DistributedOOMPChartCounts(
    const SCFResult<T>& scf, std::size_t frozen) {
  constexpr bool rhf = std::same_as<W, RhfWaveFunction>;
  constexpr bool rohf = std::same_as<W, RohfWaveFunction>;
  constexpr auto spins = std::same_as<W, UhfWaveFunction> || rohf ? 2UZ : 1UZ;
  MP2Report report;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    const auto levels = scf.Occupations(spin);
    const auto occupied =
        as<std::size_t>(std::ranges::count(levels, rhf ? 2. : 1.));
    const auto virtuals = as<std::size_t>(std::ranges::count(levels, 0.));
    ArrayRequire(occupied + virtuals == levels.size() && frozen <= occupied,
                 ArrayErrorCode::kLayout);
    report.spin_occupied[spin] = occupied - frozen;
    report.spin_virtuals[spin] = virtuals;
  }
  return DistributedMPChartCounts<W>(report);
}

template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::Run(ExecutionContext& context,
                                      std::span<const T> initial) const
  requires kDistributed
{
  return RunCollective(context, initial, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::Run(ScratchSession& scratch,
                                      std::span<const T> initial) const
  requires kDistributed
{
  return RunCollective(scratch.Context(), initial, nullptr, &scratch);
}
#endif

template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::RunCollective(
    ExecutionContext& context, std::span<const T> initial,
    DistributedOOMPResult<Reference, Work>* restart,
    ScratchSession* scratch) const
  requires kDistributed
{
  constexpr auto order = Work::kPerturbationOrder;
  const auto& mol = reference_.SCF().Molecule();
  const auto owner = mol.ResourceOwner();
  const auto available = [&] {
    return owner->AvailableBytes(context.MemoryLimit());
  };
  const auto allocator = mol.GetAllocator();
  auto result = restart ? std::move(*restart)
                        : DistributedOOMPResult<Reference, Work>(reference_);
  auto& report = result.report_;
  report = {};
  report.perturbation_order = order;
  report.frozen_core = frozen_core_;
  std::size_t count = 0;
  Buffer<T> vectors;
  context.Validate([&] {
    reference_.Validate();
    options_.Validate();
    ArrayRequire(!scratch || (&scratch->Context() == &context &&
                              scratch->Scope() == StorageScope::kRankLocal),
                 ArrayErrorCode::kLayout);
    ArrayRequire(bool(owner), ArrayErrorCode::kWorkspace);
    report.coordinates =
        DistributedOOMPChartCounts<W>(reference_.SCF(), frozen_core_);
    count = ArraySizeAdd(report.coordinates[0], report.coordinates[1]);
    ArrayRequire(initial.empty() || initial.size() == count,
                 ArrayErrorCode::kShape);
    ArrayRequire(ArrayMultiply(ArrayMultiply(restart ? 6UZ : 8UZ, count),
                               sizeof(T)) <= available(),
                 ArrayErrorCode::kWorkspace);
    if (!restart) {
      result.point_ = GtoAllocate<T>(allocator, count);
      result.gradient_ = GtoAllocate<T>(allocator, count);
      std::ranges::copy(initial, result.point_.Span().begin());
    }
    vectors = GtoAllocate<T>(allocator, ArrayMultiply(6, count));
  });
  context.MatchWords(std::array<std::uint64_t, 11>{
      order, report.coordinates[0], report.coordinates[1], frozen_core_,
      options_.max_iterations, options_.history, options_.line_search_steps,
      std::bit_cast<std::uint64_t>(options_.gradient_tolerance),
      std::bit_cast<std::uint64_t>(options_.max_step),
      std::bit_cast<std::uint64_t>(options_.armijo), scratch != nullptr});
  using Space = NDArraySpace<T, double>;
  const Space space(count);
  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> backing;
  context.Validate([&] {
    plan.emplace(BFGSWorkspace(space, options_.history, available()));
    auto buffer = plan->Allocate(allocator);
    ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
    backing = std::move(buffer).Value();
  });
  SolverWorkspace work(*plan, space, backing.Span());
  const auto vector = [count](std::span<T> data) {
    return NDArray<T, 1>(data, {count});
  };
  const auto block = [&](std::size_t k) {
    return vector(vectors.Span().subspan(k * count, count));
  };
  const auto gradient = block(0);
  const auto persistent =
      ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes());
  const auto fixed =
      ArraySizeAdd(persistent, ArraySizeAdd(backing.Bytes(), vectors.Bytes()));
  report.resident_allocation_bytes = ArraySizeAdd(fixed, sizeof(result));
  const auto method = MP<order>(reference_)
                          .WithFrozenCore(frozen_core_)
                          .WithBackend(backend_)
                          .WithExecution(execution_);
  std::optional<typename decltype(result)::Inner> candidate;
  struct Evaluation {
    SolverStatus status = SolverStatus::kPartial;
    double energy = 0, norm = 0;
  };
  bool reuse = restart != nullptr;
  const auto evaluate = [&](std::span<const T> x) {
    candidate.reset();
    if (std::exchange(reuse, false)) {
      candidate.emplace(std::move(*result.current_));
      result.current_.reset();
      std::ranges::copy(result.gradient_.Span(), gradient.Storage().begin());
      report.external_payload_bytes =
          candidate->Report().external_payload_bytes;
      report.resident_allocation_bytes =
          std::max(report.resident_allocation_bytes,
                   ArraySizeAdd(fixed, candidate->LocalBytes()));
      return Evaluation{SolverStatus::kConverged, candidate->TotalEnergy(),
                        space.Norm(gradient)};
    }
    ++report.evaluations;
    try {
#if defined(AUTOQC_USE_HDF5)
      if (scratch) {
        candidate.emplace(
            method.RunWithOrbitalTrialInto(*scratch, x, gradient.Storage()));
      } else
#endif
      {
        candidate.emplace(
            method.RunWithOrbitalTrialInto(context, x, gradient.Storage()));
      }
      const auto& inner = candidate->Report();
      const auto previous = result.current_ ? result.current_->LocalBytes() : 0;
      report.resident_allocation_bytes =
          std::max(report.resident_allocation_bytes,
                   ArraySizeAdd(ArraySizeAdd(fixed, previous),
                                inner.controlled_peak_upper_bound_bytes));
      report.external_payload_bytes =
          std::max(report.external_payload_bytes, inner.external_payload_bytes);
      const auto energy = candidate->TotalEnergy(), norm = space.Norm(gradient);
      if (inner.converged && std::isfinite(energy) && std::isfinite(norm)) {
        return Evaluation{SolverStatus::kConverged, energy, norm};
      }
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kNumeric) {
        throw;
      }
    }
    ++report.inner_failures;
    return Evaluation{SolverStatus::kBreakdown};
  };
  const auto accept = [&] {
    result.current_.emplace(std::move(*candidate));
    candidate.reset();
    std::ranges::copy(gradient.Storage(), result.gradient_.Span().begin());
  };
  const auto restore = [&] {
    candidate.reset();
    std::ranges::copy(result.gradient_.Span(), gradient.Storage().begin());
  };
  const auto last = OptimizeCorrelatedOrbitalsInto(
      space, work, vector(result.point_.Span()), gradient, block(1), block(2),
      block(3), block(4), block(5), options_, report, evaluate, accept,
      restore);
  if (result.current_) {
    const auto& inner = result.current_->Report();
    report.total_energy = last.energy;
    report.reference_energy = inner.reference_energy;
    report.imaginary_energy = inner.imaginary_energy;
    report.gradient_norm = last.norm;
    report.primal_status = report.adjoint_status = SolverStatus::kConverged;
    report.result_bytes =
        ArraySizeAdd(persistent, result.current_->LocalBytes());
  }
  return result;
}

template <std::size_t order, class Reference>
  requires MPSeriesDerivativeProfile<order, typename Reference::Scalar>
auto OO(const MPSeriesMethod<order, Reference>& method) {
  return OOMPMethod<Reference, MPSeriesOrbitalWorkspace<order, Reference>>(
      method);
}

}  // namespace autoqc
#endif
