#ifndef AUTOQC_CC_DISTRIBUTED_HIERARCHY_HPP
#define AUTOQC_CC_DISTRIBUTED_HIERARCHY_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "cc/distributed_coupling.hpp"
#include "cc/iteration.hpp"
#include "cc/iteration_storage.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/linear_solver_storage.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wick/contraction.hpp"
#include "wick/distributed.hpp"
#include "wick/program.hpp"

namespace autoqc {

class MoleOwner;
class ScratchSession;
enum class CCSinglesPolicy : std::uint8_t;
#if defined(AUTOQC_USE_HDF5)
struct CCArchivedRootTarget {
  ScratchSession* files;
  ScratchFileId id;
  std::size_t* written_bytes;
  std::size_t* read_bytes;
};
#endif

template <LapackScalar T, class Provider>
class DistributedCCHierarchyResult;

// Canonical spin-orbital E/R in the generator's full-index convention.
// Each local bank follows the corresponding GA owner and compact tile order.
template <LapackScalar T, class Provider, bool derivatives = false>
class DistributedCCHierarchyPlan {
  static constexpr auto kBlocks = Provider::kRanks.size();
  static_assert(kBlocks > 0 &&
                std::tuple_size_v<typename Provider::Plans> == kBlocks + 1);
  static_assert([] {
    for (std::size_t b = 0; b < kBlocks; ++b) {
      if (Provider::kRanks[b] != b + 1) {
        return false;
      }
    }
    return true;
  }());
  using HighRanks = std::make_index_sequence<(kBlocks > 2 ? kBlocks - 2 : 0)>;
  template <class U, std::size_t... i>
  static auto View(std::index_sequence<i...>)
      -> DistributedWickView<U, 6 + 2 * i...>;
  template <class R, std::size_t... i>
  static auto Plan(WickEquationPlan<T, R>*, std::index_sequence<i...>)
      -> std::optional<
          DistributedWickEquationPlan<T, R, derivatives, (6 + 2 * i)...>>;
  template <std::size_t... i>
  static auto Plans(std::index_sequence<i...>) -> std::tuple<
      decltype(Plan(static_cast<std::tuple_element_t<
                        i, typename Provider::Plans>::value_type*>(nullptr),
                    HighRanks{}))...>;
  template <class U, std::size_t... i>
  static auto BlockViews(std::index_sequence<i...>)
      -> std::tuple<GlobalArrayView<U, 2 * Provider::kRanks[i]>...>;

 public:
  using Fields = std::array<DistributedWickInput<T>, 20>;
  using Inputs = std::array<decltype(View<const T>(HighRanks{})), 20 + kBlocks>;
  using Adjoints = std::array<decltype(View<T>(HighRanks{})), 20 + kBlocks>;
  using Residuals =
      decltype(BlockViews<T>(std::make_index_sequence<kBlocks>{}));
  using Seeds =
      decltype(BlockViews<const T>(std::make_index_sequence<kBlocks>{}));

  static auto RecipeIdentities() {
    return []<std::size_t... i>(std::index_sequence<i...>) {
      using Recipes = decltype(Plans(std::make_index_sequence<kBlocks + 1>{}));
      return std::array{
          std::tuple_element_t<i, Recipes>::value_type::RecipeIdentity()...};
    }(std::make_index_sequence<kBlocks + 1>{});
  }

  template <class F>
  static void ForBlocks(F&& visit) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (visit.template operator()<b, Provider::kRanks[b]>(), ...);
    }(std::make_index_sequence<kBlocks>{});
  }

  static Inputs Bind(const Fields& fields, const Seeds& amplitudes) {
    Inputs bindings{};
    for (std::size_t i = 0; i < fields.size(); ++i) {
      std::visit([&](auto view) { bindings[i] = view; }, fields[i]);
    }
    ForBlocks([&]<std::size_t b, std::size_t> {
      bindings[20 + b] = std::get<b>(amplitudes);
    });
    return bindings;
  }

  DistributedCCHierarchyPlan(ExecutionContext& context, Allocator allocator,
                             const Inputs& inputs, std::size_t limit,
                             EinsumExecutionPolicy execution = {},
                             std::span<const WickTileSource<T>> sources = {})
      : context_(context),
        budget_(allocator, std::min(limit, context.MemoryLimit())) {
    const auto prepare = [&](auto& slot) {
      using P = std::remove_reference_t<decltype(slot)>::value_type;
      slot.emplace(context, budget_.GetAllocator(), inputs,
                   budget_.AvailableBytes(), execution, sources,
                   P::Bindings::kStructuralZeros);
    };
    std::array<std::uint64_t, kBlocks> active{};
    for (std::size_t b = 0; b < active.size(); ++b) {
      active[b] =
          std::visit([](auto v) { return v.IsBound(); }, inputs[20 + b]);
    }
    context.MatchWords(active);
    context.Validate([&] {
      for (const auto& field : std::span(inputs).first(20)) {
        ArrayRequire(
            std::visit([](auto view) { return view.IsBound(); }, field),
            ArrayErrorCode::kLayout);
      }
    });
    prepare(std::get<0>(plans_));
    ForBlocks([&]<std::size_t b, std::size_t> {
      if (active[b]) {
        prepare(std::get<b + 1>(plans_));
      }
    });
  }

  template <class Select = std::nullptr_t>
  T ValueResidualInto(const Residuals& residual,
                      DistributedWickRemoteScratch<T>* shared = nullptr,
                      const Select& select = nullptr) {
    CheckBlocks(residual);
    const auto value = std::get<0>(plans_)->Value(shared);
    ForBlocks([&]<std::size_t b, std::size_t> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        plan->ResidualInto(std::get<b>(residual), shared, false, select);
      }
    });
    return value;
  }

  template <class Sink, class Select>
  T ValueResidualTiles(const Seeds& models, Sink&& sink, const Select& select,
                       DistributedWickRemoteScratch<T>* fixed = nullptr) {
    CheckBlocks(models);
    const auto value = std::get<0>(plans_)->Value(fixed);
    ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        const auto model = std::get<b>(models);
        plan->ForEachResidualTile(
            model,
            [&](std::size_t tile, auto values) {
              sink.template operator()<b, rank>(tile, values);
            },
            fixed, [&](std::size_t tile) { return select(model, tile); }, true);
      }
    });
    return value;
  }

  template <class SelectTile, class SelectElement>
  void PrepareResidualReuse(const Seeds& models, std::size_t bytes,
                            const SelectTile& select_tile,
                            const SelectElement& select_element)
    requires(!derivatives)
  {
    ForBlocks([&]<std::size_t b, std::size_t rank> {
      if constexpr (rank >= 4) {
        if (auto& plan = std::get<b + 1>(plans_)) {
          plan->PrepareResidualReuse(std::get<b>(models), bytes / kBlocks,
                                     select_tile, select_element);
        }
      }
    });
  }

  template <class Select = std::nullptr_t>
  T JvpInto(const Inputs& direction, const Residuals& output,
            DistributedWickRemoteScratch<T>* shared = nullptr,
            const Select& select = nullptr,
            std::span<const WickTileSource<T>> sources = {})
    requires derivatives
  {
    CheckBlocks(output);
    const auto value =
        std::get<0>(plans_)->ValueJvp(direction, shared, sources);
    ForBlocks([&]<std::size_t b, std::size_t> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        plan->ResidualJvpInto(direction, std::get<b>(output), false, shared,
                              select, sources);
      }
    });
    return value;
  }

  template <class Sink, class Select>
  void ResidualJvpTiles(const Inputs& direction, const Seeds& models,
                        const Sink& sink, const Select& select,
                        DistributedWickRemoteScratch<T>* shared,
                        std::span<const WickTileSource<T>> sources = {})
    requires derivatives
  {
    CheckBlocks(models);
    ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        const auto model = std::get<b>(models);
        plan->ForEachResidualJvpTile(
            direction, sources, model,
            [&](std::size_t tile, auto values) {
              sink.template operator()<b, rank>(tile, values);
            },
            shared, [&](std::size_t tile) { return select(model, tile); });
      }
    });
  }

  // Unnormalized ambient pullback; independent-coordinate solvers must
  // explicitly project their antisymmetric tangent/cotangent coordinates.
  template <class Read = std::nullptr_t, class Select = std::nullptr_t>
  void VjpInto(T energy_seed, const Seeds& seed, const Adjoints& bars,
               DistributedWickRemoteScratch<T>* shared = nullptr,
               const Read& read = nullptr,
               std::span<const WickTileSink<T>> sinks = {},
               const Select& select = nullptr)
    requires derivatives
  {
    CheckBlocks(seed);
    auto& energy = *std::get<0>(plans_);
    energy.ValidateAdjoints(bars, sinks);
    if (!sinks.empty()) {
      ForBlocks([&]<std::size_t b, std::size_t> {
        if (auto& plan = std::get<b + 1>(plans_)) {
          plan->ValidateAdjoints(bars, sinks);
        }
      });
    }
    energy.ValueVjpInto(energy_seed, bars, shared, sinks);
    ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        const auto model = std::get<b>(seed);
        if constexpr (std::same_as<Read, std::nullptr_t>) {
          plan->ResidualVjpInto(model, model.Descriptor().LocalStorage(), bars,
                                shared, sinks, select);
        } else {
          plan->ResidualVjpFromTiles(
              model, bars,
              [&](std::size_t id, NDArray<T> target) {
                read.template operator()<b, rank>(id, target);
              },
              shared, sinks, select);
        }
      }
    });
  }

  void PrepareDirectionalPullback()
    requires derivatives
  {
    std::apply(
        [&](auto&... blocks) {
          (void(blocks ? blocks->PrepareDirectionalPullback(
                             budget_.AvailableBytes())
                       : 0),
           ...);
        },
        plans_);
  }

  template <class Select = std::nullptr_t>
  void VjpJvpInto(T energy_seed, T energy_seed_direction, const Seeds& seed,
                  const Seeds* seed_direction, const Inputs& direction,
                  const Adjoints& bars,
                  DistributedWickRemoteScratch<T>* shared = nullptr,
                  const Select& select = nullptr)
    requires derivatives
  {
    context_.MatchWords(
        std::array<std::uint64_t, 1>{seed_direction != nullptr});
    CheckBlocks(seed);
    if (seed_direction) {
      CheckBlocks(*seed_direction);
      std::array<std::uint64_t, kBlocks> identities{};
      context_.Validate([&] {
        ForBlocks([&]<std::size_t b, std::size_t> {
          const auto model = std::get<b>(seed);
          if (model.IsBound()) {
            const auto dot = std::get<b>(*seed_direction);
            const auto& layout = dot.Descriptor();
            ArrayRequire(&layout.Context() == &context_ &&
                             layout.HasPayload() &&
                             layout.State() == GlobalArrayState::kComplete &&
                             !dot.IsConjugated(),
                         ArrayErrorCode::kLayout);
            GlobalArrayMatchLayout(dot, model);
            identities[b] = layout.Identity();
          }
        });
      });
      context_.MatchWords(identities);
    }
    auto& energy = *std::get<0>(plans_);
    energy.ValidateDirectionalPullback(direction, bars);
    energy.ValueVjpJvpInto(energy_seed, energy_seed_direction, direction, bars,
                           shared);
    ForBlocks([&]<std::size_t b, std::size_t> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        const auto model = std::get<b>(seed);
        const auto dot =
            seed_direction
                ? std::get<b>(*seed_direction).Descriptor().LocalStorage()
                : std::span<const T>{};
        plan->ResidualVjpJvpInto(model, model.Descriptor().LocalStorage(), dot,
                                 direction, bars, shared, {}, select);
      }
    });
  }

  template <class ReadSeed, class ReadSeedDirection, class Select>
  void VjpJvpFromTiles(T energy_seed, const Seeds& seed,
                       const Inputs& direction, const Adjoints& bars,
                       const ReadSeed& read, const ReadSeedDirection& read_dot,
                       std::span<const WickTileSource<T>> directions,
                       DistributedWickRemoteScratch<T>* shared,
                       const Select& select,
                       std::span<const WickTileSink<T>> sinks = {})
    requires derivatives
  {
    CheckBlocks(seed);
    auto& energy = *std::get<0>(plans_);
    energy.ValidateDirectionalPullback(direction, bars, directions, sinks);
    energy.ValueVjpJvpInto(energy_seed, T{}, direction, bars, shared,
                           directions, sinks);
    ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (auto& plan = std::get<b + 1>(plans_)) {
        const auto model = std::get<b>(seed);
        plan->ResidualVjpJvpFromTiles(
            model, direction, bars,
            [&](std::size_t tile, NDArray<T> target) {
              read.template operator()<b, rank>(tile, target);
            },
            [&](std::size_t tile, NDArray<T> target) {
              read_dot.template operator()<b, rank>(tile, target);
            },
            directions, sinks, shared, select);
      }
    });
  }

 private:
  friend class DistributedCCHierarchyResult<T, Provider>;
  // Only the fixed prefix may survive a contraction evaluation.
  void PrepareRemotePanelCache(std::size_t bytes,
                               std::size_t fixed = std::tuple_size_v<Fields>) {
    std::apply(
        [&](auto&... slots) {
          const auto prepare = [&](auto& plan) {
            if (plan) {
              bytes -= plan->PrepareRemotePanelCache(bytes, fixed);
            }
          };
          (prepare(slots), ...);
        },
        plans_);
  }

  void CheckBlocks(const auto& bank) const {
    context_.Validate([&] {
      ForBlocks([&]<std::size_t b, std::size_t> {
        ArrayRequire(
            bool(std::get<b + 1>(plans_)) == std::get<b>(bank).IsBound(),
            ArrayErrorCode::kLayout);
      });
    });
  }
  ExecutionContext& context_;
  BudgetAllocator<> budget_;
#if defined(AUTOQC_USE_MPI) && defined(AUTOQC_USE_HDF5)
  std::optional<MpiPanelExchange<T>> shared_cotangent_;
#endif
  decltype(Plans(std::make_index_sequence<kBlocks + 1>{})) plans_;
};

template <LapackScalar T, class Provider>
class DistributedCCHierarchyResult {
 public:
  using Plan = DistributedCCHierarchyPlan<T, Provider>;
  using Fields = Plan::Fields;
  using FieldAdjoints = std::array<DistributedWickAdjoint<T>, 20>;
  static constexpr std::size_t kBlocks = Provider::kRanks.size();
  using Energies = std::array<std::span<const double>, 2>;
  using SpinLabels = std::array<std::span<const std::uint8_t>, 2>;

  template <std::size_t rank>
  GlobalArrayView<const T, 2 * rank> Amplitudes() const&
    requires(rank > 0 && rank <= kBlocks)
  {
    const auto& values = std::get<rank - 1>(blocks_);
    return values && values->Handle().Size()
               ? values->Handle()
               : GlobalArrayView<const T, 2 * rank>{};
  }
  template <std::size_t rank>
  auto Amplitudes() const&& = delete;

  Plan::Seeds States() const& {
    typename Plan::Seeds values;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      std::get<b>(values) = Amplitudes<rank>();
    });
    return values;
  }
  Plan::Seeds States() const&& = delete;

  const CCSDReport& Report() const& {
    return report_;
  }
  const CCSDReport& Report() const&& = delete;
  bool Converged() const {
    return report_.converged;
  }
  // Owner-local Lambda follows the compact tile ordering of Amplitudes<rank>().
  template <std::size_t rank>
  std::span<const T> LocalLambda() const&
    requires(rank > 0 && rank <= kBlocks)
  {
    ArrayRequire(left_ready_, ArrayErrorCode::kLayout);
    const auto& block = std::get<rank - 1>(left_blocks_);
    return block ? block->Handle().Descriptor().LocalStorage()
                 : std::span<const T>{};
  }
  template <std::size_t rank>
  auto LocalLambda() const&& = delete;

  std::size_t LocalBytes() const {
    auto bytes = ArraySizeAdd(ArraySizeAdd(state_.Bytes(), left_.Bytes()),
                              spin_labels_.Bytes());
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      for (const auto* block :
           {&std::get<b>(blocks_), &std::get<b>(left_blocks_)}) {
        if (*block) {
          bytes = ArraySizeAdd(bytes, (*block)->MetadataBytes());
        }
      }
    });
    return bytes;
  }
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

  // Differentiate the converged real energy with respect to the prepared
  // Fock and antisymmetrized ERI fields. The caller publishes input and
  // selected output epochs. Contributions are added only after convergence.
  SolverReport AdjointInto(ExecutionContext& context, Allocator allocator,
                           const Fields& fields, const FieldAdjoints& gradients,
                           const LinearSolverOptions& options = {},
                           double primal_tolerance = 1e-8,
                           std::size_t byte_limit = kMaxAllocation,
                           EinsumExecutionPolicy execution = {}) const {
    return AdjointIntoImpl(context, allocator, fields, gradients, options,
                           primal_tolerance, byte_limit, execution, {},
                           nullptr);
  }

  // Add the relaxed Hessian action for a physical Fock/antisymmetrized ERI
  // direction in the fixed orbital frame. Unbound input directions are zero.
  // The report describes the last linear solve reached. Caller-owned field,
  // direction and output epochs follow the same contract as AdjointInto.
  SolverReport RelaxedHessianInto(ExecutionContext& context,
                                  Allocator allocator, const Fields& fields,
                                  const Fields& direction,
                                  const FieldAdjoints& output,
                                  const LinearSolverOptions& options = {},
                                  double primal_tolerance = 1e-8,
                                  std::size_t byte_limit = kMaxAllocation,
                                  EinsumExecutionPolicy execution = {}) const {
    return AdjointIntoImpl<true>(context, allocator, fields, output, options,
                                 primal_tolerance, byte_limit, execution, {},
                                 nullptr, &direction);
  }

 private:
  struct ArchivedAdjoint {
    Plan::Seeds layouts;
    std::span<const WickTileSource<T>> sources;
    ScratchSession& files;
    const MoleOwner& owner;
    bool force_basis;
    const Energies* packed_energies = nullptr;
    double* highest_rank_left = nullptr;
    std::span<const GlobalArrayView<const T, 2>> packed_layouts{};
    std::span<const WickTileSource<T>> packed_sources{};
    std::span<T> packed_panel{};
  };

  struct ArchivedLeft;
#if defined(AUTOQC_USE_HDF5)
  struct ArchivedLeft {
    HdfDataset<T, 2>& data;
    IOPlan<T, 2>& io;
    std::size_t elements;

    void Read(std::size_t offset, std::span<T> out) const {
      data.ReadBlockInto({0, offset}, NDArray<T, 2>(out, {1, out.size()}), io);
    }
    void Write(std::span<const T> values) const {
      ArrayRequire(values.size() == elements, ArrayErrorCode::kShape);
      if (elements) {
        Write(0, values);
      }
    }
    void Write(std::size_t offset, std::span<const T> values) const {
      data.WriteBlock({0, offset},
                      NDArray<const T, 2>(values, {1, values.size()}), io);
    }
  };

  template <std::size_t rank, class Shape>
  bool ForbiddenSpin(std::array<std::size_t, 2 * rank> index,
                     const Shape& shape, std::size_t linear) const {
    if (!spin_labels_.Size()) {
      return false;
    }
    for (std::size_t axis = 2 * rank; axis-- > 0;) {
      index[axis] += linear % shape[axis];
      linear /= shape[axis];
    }
    int spin = 0;
    for (std::size_t i = 0; i < rank; ++i) {
      spin += int(spin_labels_.Span()[report_.occupied + index[rank + i]]) -
              int(spin_labels_.Span()[index[i]]);
    }
    return spin != 0;
  }

  // The raw cotangent and projected result are separate HDF5 rows. A caller
  // can lend an idle tile panel for the projection.
  template <class Prepare, class Consume>
  SolverReport SolveArchivedAdjoint(
      const ArchivedAdjoint& archive, const ArchivedLeft* saved,
      const Plan::Seeds& models,
      DistributedCCHierarchyPlan<T, Provider, true>& plan,
      BudgetAllocator<>& budget, const LinearSolverOptions& options,
      const TensorMemoryPlan<T, kBlocks>& layout, std::size_t global,
      std::size_t largest, const Prepare& prepare, const Consume& consume,
      std::span<T> staging = {}) const {
    using Equations = DistributedCCHierarchyPlan<T, Provider, true>;
    using Rows = DiskKrylovRows<T>;
    auto& context = archive.files.Context();
    const auto a = budget.GetAllocator();
    Bank targets;
    typename Equations::Adjoints amplitude{};
    std::array<Buffer<std::size_t>, kBlocks> offsets;
    std::size_t tile_count = 0;
    [[maybe_unused]] bool projection_spans_tiles = false;
    const auto ranks = as<std::size_t>(context.Size());
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto model = std::get<b>(models);
      if (!model.IsBound()) {
        return;
      }
      const auto& d = model.Descriptor();
      GlobalArraySpec<2 * rank> spec{.shape = d.Shape(),
                                     .distribution = d.Distribution()};
      context.Validate([&] {
        ArrayRequire(spec.distribution == GlobalArrayDistribution::kCyclic,
                     ArrayErrorCode::kLayout);
        if constexpr (rank > 1) {
          projection_spans_tiles |= d.TileCount() > 1;
        }
        tile_count = std::min(64UZ, tile_count + std::min(64UZ, d.TileCount()));
        for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
          spec.boundaries[axis] = d.Boundaries(axis);
        }
        offsets[b] = AllocateSolverBuffer<std::size_t>(a, d.LocalTileCount());
        std::size_t count = 0;
        for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
          offsets[b].Span()[i] = count;
          const auto n = ArrayProduct(d.TileShape(d.LocalTileId(i)));
          count = ArraySizeAdd(count, n);
        }
        ArrayRequire(count == layout.counts[b], ArrayErrorCode::kShape);
      });
      amplitude[20 + b] = std::get<b>(targets)
                              .emplace(GlobalArray<T, 2 * rank>::Layout(
                                  context, a, spec, budget.AvailableBytes()))
                              .Handle();
    });
    Buffer<T> tile_storage, projection_storage;
    std::span<T> raw, projected;
    std::optional<BudgetAllocator<>::Reservation> cache_reservation;
    std::optional<decltype(archive.owner.ReserveExternalBytes(0))> external;
    context.Validate([&] {
      ArrayRequire(!saved || saved->elements == layout.elements,
                   ArrayErrorCode::kShape);
      auto cache = budget.ReserveBytes(kGmresFileCacheBytes);
      ArrayRequire(static_cast<bool>(cache), ArrayErrorCode::kWorkspace);
      cache_reservation.emplace(std::move(cache).Value());
      external.emplace(
          archive.owner.ReserveExternalBytes(kGmresFileCacheBytes));
      if (!staging.empty()) {
        ArrayRequire(staging.size() >= largest, ArrayErrorCode::kWorkspace);
        raw = staging;
      } else {
        tile_storage = AllocateSolverBuffer<T>(a, largest);
        raw = tile_storage.Span();
      }
    });
#if defined(AUTOQC_USE_MPI)
    MpiPanelExchange<T>* projection = nullptr;
    if (ranks > 1) {
      auto& exchange = plan.shared_cotangent_;
      if (!exchange) {
        exchange.emplace(context);
        const auto capacity =
            std::min(largest, context.Policy().transfer_bytes / sizeof(T));
        context.Require(exchange->Prepare(a, capacity, budget.AvailableBytes()),
                        ArrayErrorCode::kWorkspace);
        context.Validate([&] {
          std::apply(
              [&](auto&... slots) {
                const auto bind = [&](auto& slot) {
                  if (slot) {
                    slot->BindCotangentExchange(*exchange);
                  }
                };
                (bind(slots), ...);
              },
              plan.plans_);
        });
      }
      // A projection with only owner-local permutations needs no exchange.
      if (projection_spans_tiles) {
        projection = &*exchange;
      }
    }
#endif
    const auto tile_bytes = raw.first(largest).size_bytes();
    const auto room = budget.AvailableBytes();
    if (tile_bytes <= room && layout.Bytes() <= room - tile_bytes) {
      auto allocation = Buffer<T>::CreateForOverwrite(a, largest);
      if (allocation) {
        projection_storage = std::move(allocation).Value();
        projected = projection_storage.Span();
      }
    }
    const auto start = [&](std::size_t b, std::size_t tile) {
      return layout.offsets[b] + offsets[b].Span()[tile / ranks];
    };
    struct Destination {
      const Rows* file = nullptr;
      const decltype(start)& start_at;
      std::size_t block;
    };
    std::array<std::optional<Destination>, kBlocks> destinations;
    std::array<WickTileSink<T>, kBlocks> sinks;
    std::size_t used = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      if (const auto& target = std::get<b>(targets)) {
        destinations[b].emplace(Destination{nullptr, start, b});
        sinks[used++] = {
            20 + b, target->Descriptor().Identity(), &*destinations[b],
            [](const void* pointer, auto tile, auto offset,
               std::span<const T> values) {
              const auto& bar = *static_cast<const Destination*>(pointer);
              bar.file->Accumulate(bar.file->operator_scratch,
                                   bar.start_at(bar.block, tile) + offset,
                                   values);
            }};
      }
    });
    const auto sink = std::span(sinks).first(used);
    const auto clear = [&](const Rows& file, auto dest) {
      context.Validate([&] {
        file.ForBlocks([&](auto at, auto values, auto) {
          std::ranges::fill(values, T{});
          file.Write(file.operator_scratch, at, values);
          file.Write(dest, at, values);
        });
      });
      for (auto& target : destinations) {
        if (target) {
          target->file = &file;
        }
      }
    };
    const auto project = [&](const Rows& file, auto dest, T scale) {
      CollectivePhase(context, [&] {
        std::exception_ptr failure;
        const auto accumulate = [&](std::size_t b, auto tile, auto offset,
                                    std::span<const T> values) {
          if (!failure) {
            try {
              file.Accumulate(dest, start(b, tile) + offset, values);
            } catch (...) {
              failure = std::current_exception();
            }
          }
        };
#if defined(AUTOQC_USE_MPI)
        const auto receive = [&](const MpiPanelExchange<T>::Key& key,
                                 std::size_t offset,
                                 std::span<const T> values) {
          accumulate(key[0], key[1], offset, values);
        };
#endif
        try {
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            const auto model = std::get<b>(models);
            if (!model.IsBound()) {
              return;
            }
            const auto& d = model.Descriptor();
            for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
              const auto tile = d.LocalTileId(i);
              const auto shape = d.TileShape(tile);
              const auto origin = d.TileOrigin(tile);
              const auto n = ArrayProduct(shape);
              auto values = raw.first(n);
              file.Read(file.operator_scratch, start(b, tile), values);
              for (std::size_t j = 0; j < n; ++j) {
                if (ForbiddenSpin<rank>(origin, shape, j)) {
                  values[j] = T{};
                }
              }
              const NDArray<const T, 2 * rank> source(values, shape);
              ForEachAlternatingTile<rank>(
                  d, tile,
                  [&](auto to, const auto& axes, const auto&, T coefficient) {
                    const auto owner = d.Owner(to);
                    const auto write = [&](std::size_t offset,
                                           std::span<const T> panel) {
                      if (owner == context.Rank()) {
                        accumulate(b, to, offset, panel);
                      }
#if defined(AUTOQC_USE_MPI)
                      else {
                        ArrayRequire(projection != nullptr,
                                     ArrayErrorCode::kLayout);
                        projection->Send(owner, {b, to}, panel, receive,
                                         offset);
                      }
#endif
                    };
                    const auto transposed = source.TransposeView(axes);
                    const auto factor = scale * coefficient;
                    if (!projected.empty()) {
                      const auto panel = projected.first(n);
                      CopyInto(transposed,
                               NDArray<T, 2 * rank>(panel, d.TileShape(to)),
                               factor);
                      write(0, panel);
                      return;
                    }
                    // Accumulate uses the other Krylov block for readback.
                    for (std::size_t offset = 0; offset < n;) {
                      const auto panel = file.left.first(
                          std::min(file.left.size(), n - offset));
                      PackRangeInto(transposed, offset, panel);
                      for (auto& value : panel) {
                        value = factor * value;
                      }
                      write(offset, panel);
                      offset += panel.size();
                    }
                  });
            }
          });
        } catch (...) {
          failure = std::current_exception();
        }
#if defined(AUTOQC_USE_MPI)
        if (projection) {
          projection->Finish(receive);
        }
#endif
        if (failure) {
          std::rethrow_exception(failure);
        }
      });
    };
    using Cache = DistributedWickRemoteScratch<T>;
    Buffer<typename Cache::Key> cache_keys;
    Buffer<T> cache_values;
    std::optional<Cache> cache;
    const auto cached = [&]() -> Cache* { return cache ? &*cache : nullptr; };
    const auto pull = [&](const Rows& file, auto row, const auto& bars,
                          std::span<const WickTileSink<T>> output) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (auto& step = std::get<b + 1>(plan.plans_)) {
          const auto model = std::get<b>(models);
          step->ResidualVjpFromTiles(
              model, bars,
              [&](auto tile, auto target) {
                auto values = raw.first(target.Size());
                file.Read(row, start(b, tile), values);
                CopyInto(NDArray<const T, 2 * rank>(
                             values, model.Descriptor().TileShape(tile)),
                         target);
              },
              cached(), output);
        }
      });
    };
    ScratchSession files(context, a, archive.files.Directory(), "gccsdt",
                         "tile-adjoint",
                         {.scope = StorageScope::kRankLocal,
                          .retention = ScratchRetention::kDelete,
                          .max_files = 1});
    SolverReport result;
    try {
      result = DiskBlockGmresInto<T>(
          context, layout.elements, global,
          [&](const Rows& file, auto row, auto dest) {
            clear(file, dest);
            pull(file, row, amplitude, sink);
            project(file, dest, T{1});
          },
          options, files, a,
          ArraySizeAdd(budget.AvailableBytes(), kGmresFileCacheBytes),
          [&](const Rows& file, auto rhs, auto) {
            context.Validate([&] {
              const auto per_plan =
                  budget.AvailableBytes() / (2 * (kBlocks + 1));
              std::apply(
                  [&](auto&... slots) {
                    const auto prepare = [&](auto& slot) {
                      if (slot) {
                        slot->PrepareCotangentBuffer(
                            per_plan, std::min(32UZ, tile_count));
                      }
                    };
                    (prepare(slots), ...);
                  },
                  plan.plans_);
              const auto slots =
                  std::min(std::min(64UZ, 4 * tile_count),
                           budget.AvailableBytes() /
                               ArraySizeAdd(sizeof(typename Cache::Key),
                                            ArrayMultiply(largest, sizeof(T))));
              if (slots) {
                auto keys =
                    Buffer<typename Cache::Key>::CreateForOverwrite(a, slots);
                auto values = Buffer<T>::CreateForOverwrite(
                    a, ArrayMultiply(slots, largest));
                if (keys && values) {
                  cache_keys = std::move(keys).Value();
                  cache_values = std::move(values).Value();
                  cache.emplace(context, cache_keys.Span(), cache_values.Span(),
                                largest, Cache::Scope::kExternalOnly);
                }
              }
            });
            clear(file, rhs);
            prepare(amplitude, sink, cached());
            project(file, rhs, T{-1});
          },
          [&](const Rows& file, auto solution) {
            if (saved) {
              context.Validate([&] {
                file.ForBlocks([&](auto at, auto values, auto) {
                  file.Read(solution, at, values);
                  saved->Write(at, values);
                });
              });
            }
            consume(
                [&](std::size_t block, std::size_t tile, std::span<T> out) {
                  file.Read(solution, start(block, tile), out);
                },
                raw, cached());
          });
    } catch (...) {
      files.Finish(false);
      throw;
    }
    files.Finish(true);
    return result;
  }

  static bool FiniteAdjointFields(ExecutionContext& context,
                                  const FieldAdjoints& gradients) {
    const bool finite = std::ranges::all_of(gradients, [](const auto& slot) {
      return std::visit(
          [](auto view) {
            return !view.IsBound() ||
                   std::ranges::all_of(view.Descriptor().LocalStorage(),
                                       [](T x) { return SolverFinite(x); });
          },
          slot);
    });
    return !context.MaxCount(!finite);
  }

  // For full excitations of a Hermitian Hamiltonian, exp(T)^H exp(T)|0>
  // divided by ||exp(T)|0>||² is the normalized left ket in the CC basis.
  // Use it only as a small-space initializer. GMRES checks the true residual.
  static void InitializeCompleteArchiveLeft(
      const ArchivedAdjoint& archive, BudgetAllocator<>& budget, std::size_t no,
      std::size_t nv, const std::array<std::size_t, kBlocks + 1>& offsets,
      std::size_t first, std::span<const double> gaps, std::span<T> solution) {
    using Mask = std::array<std::uint64_t, 2>;
    struct Member {
      Mask mask;
      std::size_t index;
    };
    constexpr std::size_t kMaxDeterminants = 1024;
    if (archive.packed_layouts.empty() || std::min(no, nv) > kBlocks ||
        std::max(no, nv) > std::numeric_limits<std::uint64_t>::digits ||
        offsets.back() >= kMaxDeterminants) {
      return;
    }
    auto& context = archive.files.Context();
    const auto size = offsets.back() + 1;
    if (context.MaxCount(size *
                             (sizeof(Mask) + sizeof(Member) + 2 * sizeof(T)) >
                         budget.AvailableBytes())) {
      return;
    }
    Buffer<Mask> masks;
    Buffer<Member> lookup;
    Buffer<T> right, wave;
    context.Validate([&] {
      const auto a = budget.GetAllocator();
      masks = AllocateSolverBuffer<Mask>(a, size);
      lookup = AllocateSolverBuffer<Member>(a, size);
      right = AllocateSolverBuffer<T>(a, size);
      wave = AllocateSolverBuffer<T>(a, size);
      std::ranges::fill(right.Span(), T{});
      masks.Span()[0] = {};
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const WickExcitationLayout<rank> shape(no, nv);
        const auto& layout = archive.packed_layouts[b].Descriptor();
        const auto& source = archive.packed_sources[b];
        const auto cols = layout.Shape()[1];
        const auto base = offsets[b] + 1;
        for (std::size_t i = 0; i < shape.Elements(); ++i) {
          const auto index = shape.Coordinates(i);
          Mask mask{};
          for (std::size_t j = 0; j < rank; ++j) {
            mask[0] |= std::uint64_t{1} << index[j];
            mask[1] |= std::uint64_t{1} << index[rank + j];
          }
          masks.Span()[base + i] = mask;
        }
        for (std::size_t tile = 0; tile < layout.LocalTileCount(); ++tile) {
          const auto id = layout.LocalTileId(tile);
          const auto origin = layout.TileOrigin(id);
          const auto extent = layout.TileShape(id);
          const auto panel = archive.packed_panel.first(ArrayProduct(extent));
          source.read(source.provider, id, panel);
          for (std::size_t row = 0; row < extent[0]; ++row) {
            const auto start = (origin[0] + row) * cols + origin[1];
            for (std::size_t col = 0; col < extent[1]; ++col) {
              right.Span()[base + start + col] =
                  panel[row * extent[1] + col] / ExcitationWeight(rank);
            }
          }
        }
      });
      for (std::size_t i = 0; i < size; ++i) {
        lookup.Span()[i] = {masks.Span()[i], i};
      }
      std::ranges::sort(lookup.Span(), {}, &Member::mask);
    });
    context.Sum(right.Span());
    const auto contains = [](Mask total, Mask part) {
      return (total[0] & part[0]) == part[0] && (total[1] & part[1]) == part[1];
    };
    const auto remainder = [&](Mask total, Mask part) {
      const Mask rest{total[0] ^ part[0], total[1] ^ part[1]};
      const auto entry =
          std::ranges::lower_bound(lookup.Span(), rest, {}, &Member::mask);
      return entry->index;
    };
    // Multiplying disjoint excitations needs the merge sign of each list.
    const auto sign = [](Mask left, Mask right) {
      int parity = 0;
      for (std::size_t group = 0; group < left.size(); ++group) {
        for (auto bits = left[group]; bits; bits &= bits - 1) {
          const auto lower = (std::uint64_t{1} << std::countr_zero(bits)) - 1;
          parity ^= std::popcount(right[group] & lower) & 1;
        }
      }
      return parity ? -1. : 1.;
    };
    wave.Span()[0] = T{1};
    double norm2 = 1.;
    for (std::size_t i = 1; i < size; ++i) {
      const auto target = masks.Span()[i];
      const auto degree = std::popcount(target[0]);
      T value{};
      for (std::size_t j = 1; j <= i; ++j) {
        const auto part = masks.Span()[j];
        if (contains(target, part)) {
          const auto k = remainder(target, part);
          value += sign(part, masks.Span()[k]) * std::popcount(part[0]) *
                   right.Span()[j] * wave.Span()[k];
        }
      }
      // Degree-weighted recurrence for the nilpotent exponential exp(T).
      wave.Span()[i] = value / as<double>(degree);
      const auto magnitude = std::abs(wave.Span()[i]);
      norm2 += magnitude * magnitude;
    }
    if (!std::isfinite(norm2)) {
      return;
    }
    for (std::size_t i = 0; i < solution.size(); ++i) {
      const auto part = masks.Span()[first + i + 1];
      const auto rank = as<std::size_t>(std::popcount(part[0]));
      T value{};
      for (std::size_t j = first + i + 1; j < size; ++j) {
        const auto target = masks.Span()[j];
        if (contains(target, part)) {
          const auto k = remainder(target, part);
          value += sign(part, masks.Span()[k]) *
                   SolverConjugate(wave.Span()[k]) * wave.Span()[j];
        }
      }
      solution[i] = value * (gaps[i] / (norm2 * ExcitationWeight(rank)));
    }
  }

  SolverReport PackedArchivedAdjoint(const ArchivedAdjoint& archive,
                                     Allocator allocator, const Fields& fields,
                                     const FieldAdjoints& gradients,
                                     const LinearSolverOptions& options,
                                     double primal_tolerance, std::size_t limit,
                                     EinsumExecutionPolicy execution,
                                     bool& publishing) const {
    using Equations = DistributedCCHierarchyPlan<T, Provider, true>;
    using Space = GlobalArraySolverSpace<T, double>;
    SolverReport report;
    report.output_valid = false;
    if (!std::isfinite(report_.residual_norm) ||
        report_.residual_norm > primal_tolerance) {
      report.status = SolverStatus::kInvalidAssumption;
      return report;
    }
    auto& context = archive.files.Context();
    BudgetAllocator budget(allocator, std::min(limit, context.MemoryLimit()));
    const auto a = budget.GetAllocator();
    const auto& models = archive.layouts;
    const auto no = report_.occupied, nv = report_.virtuals;
    std::array<std::size_t, kBlocks + 1> offsets{};
    context.Validate([&] {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        offsets[b + 1] = ArraySizeAdd(
            offsets[b], WickExcitationLayout<rank>(no, nv).Elements());
      });
    });
    const auto total = offsets.back();
    const auto ranks = as<std::size_t>(context.Size());
    const auto width = (total - 1) / ranks + 1;
    const GlobalArraySpec<1> spec{{total}, {width}};
    GlobalArray<T, 1> local(context, a, spec, budget.AvailableBytes());
    const auto space = Space::Prepare(context, local.Handle().AsConst());
    const auto count = local.Descriptor().LocalStorage().size();
    const auto first =
        std::min(total, ArrayMultiply(width, std::size_t(context.Rank())));
    Buffer<T> solution, rhs, seed, bars;
    Buffer<double> gaps;
    Buffer<std::byte> work;
    const auto memory = GmresWorkspace(space, options, kMaxAllocation, true);
    context.Validate([&] {
      solution = AllocateSolverBuffer<T>(a, count);
      rhs = AllocateSolverBuffer<T>(a, count);
      seed = AllocateSolverBuffer<T>(a, total);
      bars = AllocateSolverBuffer<T>(a, total);
      gaps = AllocateSolverBuffer<double>(a, count);
      auto allocation = memory.Allocate(a);
      ArrayRequire(bool(allocation), ArrayErrorCode::kWorkspace);
      work = std::move(allocation).Value();
      std::ranges::fill(solution.Span(), T{});
      const auto& eigenvalues = *archive.packed_energies;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const WickExcitationLayout<rank> shape(no, nv);
        const auto begin = std::max(first, offsets[b]);
        const auto end = std::min(first + count, offsets[b + 1]);
        for (auto i = begin; i < end; ++i) {
          const auto at = shape.Coordinates(i - offsets[b]);
          double gap = 0.;
          for (std::size_t j = 0; j < rank; ++j) {
            gap += eigenvalues[1][at[rank + j]] - eigenvalues[0][at[j]];
          }
          gaps.Span()[i - first] =
              std::isfinite(gap) && std::abs(gap) > 1e-8 ? gap : 1.;
        }
      });
    });
    InitializeCompleteArchiveLeft(archive, budget, no, nv, offsets, first,
                                  gaps.Span(), solution.Span());
    SolverWorkspace workspace(memory, space, work.Span());
    Bank targets;
    typename Equations::Adjoints amplitude{}, field{};
    std::array<WickTileSink<T>, kBlocks> sinks{};
    std::size_t used = 0;
    const auto prepare_sinks =
        [&]<std::size_t... b>(std::index_sequence<b...>) {
          return std::tuple{PackedArchiveBar<Provider::kRanks[b]>{
              std::get<b>(models),
              bars.Span().subspan(offsets[b], offsets[b + 1] - offsets[b])}...};
        };
    auto destinations = prepare_sinks(std::make_index_sequence<kBlocks>{});
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto model = std::get<b>(models);
      if (!model.IsBound()) {
        return;
      }
      const auto& layout = model.Descriptor();
      GlobalArraySpec<2 * rank> spec{.shape = layout.Shape()};
      for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
        spec.boundaries[axis] = layout.Boundaries(axis);
      }
      auto& out = std::get<b>(targets);
      out.emplace(GlobalArray<T, 2 * rank>::Layout(context, a, spec,
                                                   budget.AvailableBytes()));
      amplitude[20 + b] = out->Handle();
      sinks[used++] = {20 + b, out->Descriptor().Identity(),
                       &std::get<b>(destinations), &PackedArchiveBar<rank>::Add,
                       WickTileSinkPlacement::kSource};
    });
    for (std::size_t i = 0; i < gradients.size(); ++i) {
      std::visit([&](auto view) { field[i] = view; }, gradients[i]);
    }
    Equations plan(context, a, Equations::Bind(fields, models),
                   budget.AvailableBytes(), execution, archive.sources);
    context.Validate([&] {
      plan.PrepareRemotePanelCache(
          std::min(64UZ << 20, budget.AvailableBytes() / 2),
          std::tuple_size_v<typename Equations::Inputs>);
    });
    context.Validate([&] {
      const auto bytes =
          std::min(32UZ << 20, budget.AvailableBytes() / 2) / (kBlocks + 1);
      std::apply(
          [&](auto&... equation) {
            const auto prepare = [&](auto& entry) {
              if (entry) {
                entry->PrepareCotangentBuffer(bytes);
              }
            };
            (prepare(equation), ...);
          },
          plan.plans_);
    });
    context.Validate([&] {
      const auto bytes = budget.AvailableBytes() / kBlocks;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if constexpr (rank >= 4) {
          if (auto& equation = std::get<b + 1>(plan.plans_)) {
            equation->PrepareResidualReuse(std::get<b>(models), bytes,
                                           kPSACanonicalTile,
                                           PSACanonicalCoordinate<rank>);
          }
        }
      });
    });
    auto& energy = *std::get<0>(plan.plans_);
    energy.ValidateAdjoints(field);
    const auto sink = std::span(sinks).first(used);
    const auto pull = [&](const auto& output,
                          std::span<const WickTileSink<T>> destination) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (auto& step = std::get<b + 1>(plan.plans_)) {
          const auto model = std::get<b>(models);
          const auto& layout = model.Descriptor();
          const WickExcitationLayout<rank> shape(no, nv);
          // The reduced residual is r! times its canonical samples.
          step->ResidualVjpFromTiles(
              model, output,
              [&](std::size_t id, NDArray<T> target) {
                FillInto(target, T{});
                ForEachPauliAllowed(
                    layout.TileOrigin(id), layout.TileShape(id),
                    [&](const auto& at, std::size_t index) {
                      if (PSACanonicalCoordinate<rank>(at)) {
                        target.data()[target.LinearOffset(index)] =
                            T(ExcitationWeight(rank)) *
                            seed.Span()[offsets[b] + shape.Map(at).first];
                      }
                    });
              },
              nullptr, destination, kPSACanonicalTile, rank >= 4);
        }
      });
    };
    const auto assemble_seed = [&](auto x) {
      std::ranges::fill(seed.Span(), T{});
      for (std::size_t i = 0; i < count; ++i) {
        seed.Span()[first + i] = x[i] / gaps.Span()[i];
      }
      context.Sum(seed.Span());
    };
    std::ranges::fill(bars.Span(), T{});
    energy.ValueVjpInto(T{-1}, amplitude, nullptr, sink);
    context.Sum(bars.Span());
    std::ranges::copy(bars.Span().subspan(first, count), rhs.Span().begin());
    report = GlobalArrayFgmresInto(
        space,
        [&](auto x, auto y) {
          assemble_seed(x.data());
          std::ranges::fill(bars.Span(), T{});
          pull(amplitude, sink);
          context.Sum(bars.Span());
          std::ranges::copy(bars.Span().subspan(first, count), y.data());
        },
        IdentityPreconditioner{}, NDArray<const T, 1>(rhs.Span(), {count}),
        NDArray<T, 1>(solution.Span(), {count}), options, workspace);
    report.output_valid =
        report.status == SolverStatus::kConverged && report.final_verified;
    if (report.output_valid) {
      assemble_seed(solution.Span());
      double norm = 0.;
      for (const auto value : seed.Span().subspan(offsets[kBlocks - 1])) {
        norm = std::hypot(norm, std::abs(value));
      }
      // The multiplier of the unscaled canonical residual is r! λ.
      *archive.highest_rank_left =
          norm * ExcitationWeight(Provider::kRanks.back());
      // These bars are consumed by the molecular pullback of the same reduced
      // Lagrangian. They are not exposed as unconstrained dense field bars.
      publishing = true;
      energy.ValueVjpInto(T{1}, field);
      pull(field, {});
      report.output_valid = FiniteAdjointFields(context, gradients);
      if (!report.output_valid) {
        report.status = SolverStatus::kNonfinite;
      }
    }
    return report;
  }

  SolverReport ArchivedAdjointInto(const ArchivedAdjoint& archive,
                                   const ArchivedLeft* saved,
                                   Allocator allocator, const Fields& fields,
                                   const FieldAdjoints& gradients,
                                   const LinearSolverOptions& options,
                                   double primal_tolerance, std::size_t limit,
                                   EinsumExecutionPolicy execution) const {
    using Equations = DistributedCCHierarchyPlan<T, Provider, true>;
    auto& context = archive.files.Context();
    BudgetAllocator<> budget(allocator, std::min(limit, context.MemoryLimit()));
    auto models = archive.layouts;
    TensorMemoryPlan<T, kBlocks> layout;
    std::size_t global = 0, largest = 0;
    typename Equations::Adjoints field{};
    context.Validate([&] {
      const auto& singles = std::get<0>(models).Descriptor();
      layout = QueryState(context, report_.occupied, report_.virtuals,
                          {singles.Boundaries(0)[1], singles.Boundaries(1)[1]})
                   .memory;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        auto& model = std::get<b>(models);
        if (!model.Size()) {
          model = {};
          return;
        }
        global = ArraySizeAdd(global, model.Size());
        std::array<std::size_t, 2 * rank> width{};
        for (std::size_t axis = 0; axis < width.size(); ++axis) {
          width[axis] = model.Descriptor().Boundaries(axis)[1];
        }
        largest = std::max(largest, ArrayProduct(width));
      });
    });
    for (std::size_t i = 0; i < gradients.size(); ++i) {
      std::visit([&](auto view) { field[i] = view; }, gradients[i]);
    }
    Equations plan(context, budget.GetAllocator(),
                   Equations::Bind(fields, models), budget.AvailableBytes(),
                   execution, archive.sources);
    auto& energy = *std::get<0>(plan.plans_);
    energy.ValidateAdjoints(field);
    double local_norm = 0.;
    const auto e = energy.Value();
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (auto& step = std::get<b + 1>(plan.plans_)) {
        const auto model = std::get<b>(models);
        step->ForEachResidualTile(model, [&](auto tile, auto values) {
          const auto origin = model.Descriptor().TileOrigin(tile);
          for (std::size_t i = 0; i < values.Size(); ++i) {
            if (!ForbiddenSpin<rank>(origin, values.shape(), i)) {
              local_norm = std::hypot(
                  local_norm, std::abs(values.Read(values.LinearOffset(i))));
            }
          }
        });
      }
    });
    const auto primal = ReduceLocalSolverNorm(context, local_norm);
    if (!SolverFinite(e) || !std::isfinite(primal) ||
        primal > primal_tolerance) {
      SolverReport invalid;
      invalid.status = !SolverFinite(e) || !std::isfinite(primal)
                           ? SolverStatus::kNonfinite
                           : SolverStatus::kInvalidAssumption;
      invalid.output_valid = false;
      return invalid;
    }
    auto result = SolveArchivedAdjoint(
        archive, saved, models, plan, budget, options, layout, global, largest,
        [&](const auto& amplitude, auto sink, auto* cache) {
          energy.ValueVjpInto(T{1}, amplitude, cache, sink);
        },
        [&](const auto& read, std::span<T> staging, auto* cache) {
          energy.ValueVjpInto(T{1}, field, cache);
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            if (auto& step = std::get<b + 1>(plan.plans_)) {
              const auto model = std::get<b>(models);
              step->ResidualVjpFromTiles(
                  model, field,
                  [&](auto tile, auto target) {
                    auto values = staging.first(target.Size());
                    read(b, tile, values);
                    CopyInto(NDArray<const T, 2 * rank>(
                                 values, model.Descriptor().TileShape(tile)),
                             target);
                  },
                  cache);
            }
          });
        });
    if (result.output_valid) {
      result.output_valid = FiniteAdjointFields(context, gradients);
      if (!result.output_valid) {
        result.status = SolverStatus::kNonfinite;
      }
    }
    return result;
  }
#endif

  template <bool hessian = false, bool verified_left = false>
    requires(!verified_left || hessian)
  SolverReport AdjointIntoImpl(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const FieldAdjoints& gradients, const LinearSolverOptions& options,
      double primal_tolerance, std::size_t byte_limit,
      EinsumExecutionPolicy execution, std::span<T> retained,
      const DistributedCCHierarchyResult* previous,
      const Fields* direction = nullptr,
      const ArchivedAdjoint* archive = nullptr,
      const ArchivedLeft* archived_left = nullptr) const {
    SolverReport report;
    report.output_valid = false;
    context.MatchWords(std::array<std::uint64_t, 8>{
        0x434348495341444aULL, report_.occupied, report_.virtuals,
        std::bit_cast<std::uint64_t>(primal_tolerance), hessian, verified_left,
        archive != nullptr, archived_left != nullptr});
    context.Validate([&] {
      options.Validate();
      ArrayRequire(std::isfinite(primal_tolerance) && primal_tolerance > 0,
                   ArrayErrorCode::kNumeric);
      ArrayRequire(!archive || !previous, ArrayErrorCode::kLayout);
      ArrayRequire(!archived_left || ((!hessian || verified_left) && archive &&
                                      retained.empty()),
                   ArrayErrorCode::kLayout);
      ArrayRequire(SolverThreads(options.execution) <= context.ThreadLimit(),
                   ArrayErrorCode::kThread);
    });
    if (context.MaxCount(!report_.converged)) {
      report.status = SolverStatus::kInvalidAssumption;
      return report;
    }
    if (!report_.occupied || !report_.virtuals) {
      report.status = SolverStatus::kConverged;
      report.Verify(0.);
      report.output_valid = true;
      return report;
    }
    bool publishing = false;
    const auto compact = [&](bool force_response = false) {
      return AdjointCompactInto<hessian, verified_left>(
          context, allocator, fields, gradients, options, primal_tolerance,
          byte_limit, execution, retained, previous, direction, archive,
          archived_left, publishing, force_response);
    };
#if defined(AUTOQC_USE_HDF5)
    if constexpr (!hessian) {
      if (archive && !context.MaxCount(!retained.empty())) {
        if constexpr (kBlocks >= 5 && !std::is_arithmetic_v<T>) {
          if (archive->packed_energies && !archived_left) {
            try {
              return PackedArchivedAdjoint(*archive, allocator, fields,
                                           gradients, options, primal_tolerance,
                                           byte_limit, execution, publishing);
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kWorkspace || publishing) {
                throw;
              }
            }
          }
        }
        bool use_blocks = archive->force_basis;
        if (!use_blocks) {
          bool below_resident_floor = false;
          context.Validate([&] {
            const auto& singles = std::get<0>(archive->layouts).Descriptor();
            const auto state = QueryState(
                context, report_.occupied, report_.virtuals,
                {singles.Boundaries(0)[1], singles.Boundaries(1)[1]});
            // The compact solver still needs two full work vectors and an
            // accumulator. Keep an additional full result unless archived.
            const auto vectors = archived_left ? 3UZ : 4UZ;
            below_resident_floor =
                state.memory.Bytes() >
                std::min(byte_limit, context.MemoryLimit()) / vectors;
          });
          use_blocks = context.MaxCount(below_resident_floor) != 0;
        }
        if (!use_blocks) {
          try {
            return compact();
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace || publishing) {
              throw;
            }
          }
        }
        return ArchivedAdjointInto(*archive, archived_left, allocator, fields,
                                   gradients, options, primal_tolerance,
                                   byte_limit, execution);
      }
    } else if constexpr (verified_left) {
      if (archive && !archive->force_basis) {
        try {
          return compact();
        } catch (const ArrayError& error) {
          if (error.Code() != ArrayErrorCode::kWorkspace || publishing) {
            throw;
          }
        }
        // Keep the verified root, physical directions and saved adjoint.
        return compact(true);
      }
    }
#endif
    return compact();
  }

  template <class Real>
  bool PrepareAdjointGaps(ExecutionContext& context, const Fields& fields,
                          const typename Plan::Seeds& states,
                          const TensorMemoryPlan<T, kBlocks>& layout,
                          BudgetAllocator<>& scratch, Buffer<Real>& gaps,
                          Buffer<T>& scaled_input) const {
    const auto a = scratch.GetAllocator();
    const auto occupied = report_.occupied, virtuals = report_.virtuals;
    const auto no_nv = ArraySizeAdd(occupied, virtuals);
    const auto spectrum_bytes = ArrayMultiply(no_nv, sizeof(Real));
    const auto room = scratch.AvailableBytes();
    const bool fits =
        spectrum_bytes <= room &&
        layout.elements <= (room - spectrum_bytes) / (sizeof(T) + sizeof(Real));
    if (context.MaxCount(!fits)) {
      return false;
    }
    Buffer<Real> diagonal;
    context.Validate([&] {
      diagonal = AllocateSolverBuffer<Real>(a, no_nv);
      const std::array extents{occupied, virtuals};
      for (std::size_t s = 0; s < extents.size(); ++s) {
        const auto fock = std::get<GlobalArrayView<const T, 2>>(fields[3 * s]);
        const auto& desc = fock.Descriptor();
        if (desc.Distribution() == GlobalArrayDistribution::kReplicated &&
            context.Rank() != 0) {
          continue;
        }
        auto values = diagonal.Span().subspan(s * occupied, extents[s]);
        for (std::size_t i = 0; i < desc.LocalTileCount(); ++i) {
          const auto id = desc.LocalTileId(i);
          const auto origin = desc.TileOrigin(id);
          const auto local = fock.LocalTile(id);
          const auto tile = local.View();
          const auto end = std::min(origin[0] + tile.shape()[0],
                                    origin[1] + tile.shape()[1]);
          for (auto j = std::max(origin[0], origin[1]); j < end; ++j) {
            values[j] = std::real(tile.At({j - origin[0], j - origin[1]}));
          }
        }
      }
    });
    context.Sum(diagonal.Span());
    context.Validate([&] {
      gaps = AllocateSolverBuffer<Real>(a, layout.elements);
      scaled_input = AllocateSolverBuffer<T>(a, layout.elements);
      std::ranges::fill(gaps.Span(), Real{1});
      Real scale{1};
      for (const auto e : diagonal.Span()) {
        scale = std::max(scale, std::abs(e));
      }
      const auto cutoff =
          std::sqrt(std::numeric_limits<Real>::epsilon()) * scale;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto view = std::get<b>(states);
        if (!view.IsBound()) {
          return;
        }
        const auto& desc = view.Descriptor();
        auto at = layout.offsets[b];
        for (std::size_t i = 0; i < desc.LocalTileCount(); ++i) {
          const auto tile = desc.LocalTileId(i);
          const auto origin = desc.TileOrigin(tile);
          const auto shape = desc.TileShape(tile);
          const auto count = ArrayProduct(shape);
          for (std::size_t j = 0; j < count; ++j, ++at) {
            auto index = origin;
            auto linear = j;
            for (std::size_t axis = shape.size(); axis-- > 0;) {
              index[axis] += linear % shape[axis];
              linear /= shape[axis];
            }
            // Give all permutations of an excitation the same scale.
            std::sort(index.begin(), index.begin() + rank);
            std::sort(index.begin() + rank, index.end());
            Real gap{};
            for (std::size_t k = 0; k < rank; ++k) {
              gap += diagonal.Span()[occupied + index[rank + k]] -
                     diagonal.Span()[index[k]];
            }
            if (std::isfinite(gap) && std::abs(gap) >= cutoff) {
              gaps.Span()[at] = gap;
            }
          }
        }
      });
    });
    return true;
  }

  template <bool hessian, bool verified_left>
  SolverReport AdjointCompactInto(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const FieldAdjoints& gradients, const LinearSolverOptions& options,
      double primal_tolerance, std::size_t byte_limit,
      EinsumExecutionPolicy execution, std::span<T> retained,
      const DistributedCCHierarchyResult* previous, const Fields* direction,
      const ArchivedAdjoint* archive, const ArchivedLeft* archived_left,
      [[maybe_unused]] bool& publishing,
      [[maybe_unused]] bool force_response) const {
    using Equations = DistributedCCHierarchyPlan<T, Provider, true>;
    using Space = GlobalArraySolverSpace<T, double>;
    SolverReport report;
    report.output_valid = false;
    BudgetAllocator scratch(allocator,
                            std::min(byte_limit, context.MemoryLimit()));
    const auto a = scratch.GetAllocator();
    auto states = archive ? archive->layouts : States();
    if (archive) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        auto& view = std::get<b>(states);
        if (!view.Size()) {
          view = {};
        }
      });
    }
    const auto model = [](auto view) {
      const auto& descriptor = view.Descriptor();
      constexpr auto rank =
          std::tuple_size_v<std::remove_cvref_t<decltype(descriptor.Shape())>>;
      GlobalArraySpec<rank> spec{.shape = descriptor.Shape(),
                                 .distribution = descriptor.Distribution()};
      for (std::size_t axis = 0; axis < rank; ++axis) {
        spec.boundaries[axis] = descriptor.Boundaries(axis);
      }
      return spec;
    };
    TensorMemoryPlan<T, kBlocks> layout;
    std::size_t payload = 0, global = 0;
#if defined(AUTOQC_USE_HDF5)
    std::size_t residual_metadata = 0;
#endif
    Buffer<T> rhs, lambda, accumulator, panel;
    std::size_t archive_tiles = 0, archive_stride = 0;
#if defined(AUTOQC_USE_HDF5)
    const bool stream_response = hessian && verified_left && archive &&
                                 (archive->force_basis || force_response);
#else
    constexpr bool stream_response = false;
#endif
    struct HessianState {
      Buffer<T> tangent, response;
      Bank arrays;
      Equations::Inputs right{}, total{};
    };
    std::conditional_t<hessian, HessianState, std::tuple<>> second;
    context.Validate([&] {
      std::size_t panel_size = 0;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto view = std::get<b>(states);
        if (!view.IsBound()) {
          layout.Add(std::array{0UZ});
          return;
        }
        const auto& desc = view.Descriptor();
        ArrayRequire(&desc.Context() == &context && !desc.RemoteAccessOpen(),
                     ArrayErrorCode::kLayout);
        const auto spec = model(view);
        const auto req = GlobalArray<T, 2 * rank>::Query(context, spec);
        layout.Add(std::array{req.elements}, req.alignment);
        payload = ArraySizeAdd(payload, req.elements);
        if (stream_response) {
          global = ArraySizeAdd(global, view.Size());
        }
#if defined(AUTOQC_USE_HDF5)
        if constexpr (!verified_left) {
          residual_metadata =
              ArraySizeAdd(residual_metadata, req.metadata_bytes);
        }
#endif
        if constexpr (rank > 1) {
          std::array<std::size_t, 2 * rank> width{};
          for (std::size_t i = 0; i < width.size(); ++i) {
            width[i] = spec.boundaries[i][1] - spec.boundaries[i][0];
          }
          panel_size = std::max(panel_size, ArrayProduct(width));
        }
        if (archive) {
          std::array<std::size_t, 2 * rank> width{};
          for (std::size_t i = 0; i < width.size(); ++i) {
            width[i] = spec.boundaries[i][1];
          }
          archive_stride = std::max(archive_stride, ArrayProduct(width));
          archive_tiles = ArraySizeAdd(archive_tiles, desc.TileCount());
        }
      });
      if (!archived_left && !verified_left && retained.empty()) {
        lambda = AllocateSolverBuffer<T>(a, layout.elements);
        retained = lambda.Span();
#if defined(AUTOQC_USE_HDF5)
      } else if (archived_left) {
        ArrayRequire(archived_left->elements == layout.elements,
                     ArrayErrorCode::kShape);
#endif
      } else {
        ArrayRequire(retained.size() == layout.elements,
                     ArrayErrorCode::kShape);
      }
      if (previous) {
        CheckRootLayout(context, *previous);
        ArrayRequire(
            previous->left_ready_ && previous->left_.Size() == retained.size(),
            ArrayErrorCode::kLayout);
        std::ranges::copy(previous->left_.Span(), retained.begin());
      }
      if (!stream_response) {
        auto values = layout.Allocate(a);
        ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
        accumulator = std::move(values).Value();
      }
      panel = AllocateSolverBuffer<T>(
          a, stream_response ? archive_stride : panel_size);
      if constexpr (hessian) {
        if (!stream_response) {
          auto tangent = layout.Allocate(a);
          auto response = layout.Allocate(a);
          ArrayRequire(tangent && response, ArrayErrorCode::kWorkspace);
          second.tangent = std::move(tangent).Value();
          second.response = std::move(response).Value();
        }
      }
    });
    decltype(blocks_) residuals;
    typename Plan::Residuals residual{};
    const auto prepare_resident_rhs = [&] {
      context.Validate([&] {
        auto block = layout.Allocate(a);
        ArrayRequire(bool(block), ArrayErrorCode::kWorkspace);
        rhs = std::move(block).Value();
      });
      if constexpr (!verified_left) {
        Plan::ForBlocks([&]<std::size_t b, std::size_t> {
          const auto q = std::get<b>(states);
          if (q.IsBound()) {
            std::get<b>(residual) =
                std::get<b>(residuals)
                    .emplace(context, a, model(q), layout.Bind(rhs.Span(), b))
                    .Handle();
          }
        });
      }
    };
    if (!archive) {
      prepare_resident_rhs();
    }
    decltype(blocks_) bars;
    typename Equations::Adjoints amplitude_bars{}, field_bars{};
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto q = std::get<b>(states);
      if (q.IsBound()) {
        const auto spec = model(q);
        if (!stream_response) {
          amplitude_bars[20 + b] =
              std::get<b>(bars)
                  .emplace(context, a, spec, layout.Bind(accumulator.Span(), b))
                  .Handle();
        }
        if constexpr (hessian) {
          auto& direction_block = std::get<b>(second.arrays);
          if (stream_response) {
            direction_block.emplace(
                GlobalArray<T, 2 * rank>::Layout(context, a, spec));
          } else {
            direction_block.emplace(context, a, spec,
                                    layout.Bind(second.tangent.Span(), b));
          }
          second.right[20 + b] = direction_block->Handle().AsConst();
        }
      } else if (archive && !stream_response) {
        std::get<b>(bars).emplace(
            context, a, model(std::get<b>(archive->layouts)), std::span<T>{});
      }
    });
    Buffer<std::uint8_t> forbidden;
    if (spin_labels_.Size() && !stream_response) {
      const auto holes = spin_labels_.Span().first(report_.occupied);
      const auto particles = spin_labels_.Span().subspan(report_.occupied);
      context.Validate([&] {
        forbidden = AllocateSolverBuffer<std::uint8_t>(a, layout.elements);
        Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
          const auto q = std::get<b>(states);
          if (!q.IsBound()) {
            return;
          }
          const auto& d = q.Descriptor();
          auto at = layout.offsets[b];
          for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
            const auto id = d.LocalTileId(i);
            const auto origin = d.TileOrigin(id);
            const auto shape = d.TileShape(id);
            for (std::size_t k = 0; k < ArrayProduct(shape); ++k) {
              auto index = origin;
              auto linear = k;
              for (std::size_t axis = shape.size(); axis-- > 0;) {
                index[axis] += linear % shape[axis];
                linear /= shape[axis];
              }
              int spin = 0;
              for (std::size_t j = 0; j < rank; ++j) {
                spin += int(particles[index[rank + j]]) - int(holes[index[j]]);
              }
              forbidden.Span()[at++] = spin != 0;
            }
          }
        });
      });
    }
    const auto mask_spin = [&](std::span<T> values) {
      for (std::size_t i = 0; i < forbidden.Size(); ++i) {
        if (forbidden.Span()[i]) {
          values[i] = T{};
        }
      }
    };
    if (!archived_left) {
      mask_spin(retained);
    }
    std::optional<Space> space;
    if (!stream_response) {
      space.emplace(std::apply(
          [&](const auto&... block) {
            return Space::Prepare(context, layout.elements - payload,
                                  block->Handle()...);
          },
          archive ? bars : blocks_));
    }
    for (std::size_t i = 0; i < gradients.size(); ++i) {
      std::visit([&](auto view) { field_bars[i] = view; }, gradients[i]);
    }
    Equations plan(
        context, a, Equations::Bind(fields, states), scratch.AvailableBytes(),
        execution,
        archive ? archive->sources : std::span<const WickTileSource<T>>{});
    auto& energy = *std::get<0>(plan.plans_);
    energy.ValidateAdjoints(field_bars);
    std::optional<SolverWorkspacePlan<Space>> memory;
    if (space) {
      context.Validate([&] {
        memory.emplace(GmresWorkspace(*space, options, kMaxAllocation, true));
      });
    }
#if defined(AUTOQC_USE_HDF5)
    bool needs_disk = false;
    context.Validate([&] {
      if (archive && memory) {
        const auto resident = ArraySizeAdd(
            memory->Bytes(), ArraySizeAdd(layout.Bytes(), residual_metadata));
        needs_disk = (!verified_left && archived_left) ||
                     archive->force_basis ||
                     resident > scratch.AvailableBytes();
      }
    });
    const bool disk_basis =
        stream_response || (archive && context.MaxCount(needs_disk));
#else
    constexpr bool disk_basis = false;
#endif
    Buffer<std::byte> backing;
    std::optional<SolverWorkspace<Space>> workspace;
    if (!disk_basis) {
      if (archive) {
        prepare_resident_rhs();
      }
      context.Validate([&] {
        ArrayRequire(memory->Bytes() <= scratch.AvailableBytes(),
                     ArrayErrorCode::kWorkspace);
        auto block = memory->Allocate(a);
        ArrayRequire(bool(block), ArrayErrorCode::kWorkspace);
        backing = std::move(block).Value();
        workspace.emplace(*memory, *space, backing.Span());
      });
    }
    if constexpr (hessian) {
      second.total = second.right;
      for (std::size_t i = 0; i < direction->size(); ++i) {
        std::visit([&](auto view) { second.total[i] = view; }, (*direction)[i]);
      }
      std::apply(
          [&](auto&... step) {
            (void(step ? step->PrepareDirectionalPullback(
                             scratch.AvailableBytes())
                       : 0),
             ...);
          },
          plan.plans_);
    }
    using Cache = DistributedWickRemoteScratch<T>;
    Buffer<typename Cache::Key> source_keys;
    Buffer<T> source_values;
    std::optional<Cache> cache;
    const auto cached = [&]() -> Cache* { return cache ? &*cache : nullptr; };
    const auto prepare_cotangents = [&](std::size_t per_recipe_limit) {
      std::apply(
          [&](auto&... slots) {
            const auto prepare = [&](auto& recipe) {
              if (recipe) {
                recipe->PrepareCotangentBuffer(
                    std::min(per_recipe_limit, scratch.AvailableBytes()));
              }
            };
            (prepare(slots), ...);
          },
          plan.plans_);
    };
    const bool across_nodes = context.NodeSize() < context.Size();
    const auto prepare_exchange = [&] {
      if (!across_nodes) {
        return;
      }
      std::apply(
          [&](auto&... slots) {
            const auto prepare = [&](auto& recipe) {
              if (recipe) {
                constexpr std::size_t kExchangeBytes = 512UZ << 10;
                recipe->PrepareCotangentExchange(
                    std::min(kExchangeBytes, scratch.AvailableBytes()));
              }
            };
            (prepare(slots), ...);
          },
          plan.plans_);
    };
    bool caches_ready = false;
    const auto prepare_caches = [&] {
      if (caches_ready) {
        return;
      }
      caches_ready = true;
      // The disk solver reserves its mandatory backing before this callback.
      prepare_exchange();
      context.Validate([&] {
        const auto slot_bytes =
            ArraySizeAdd(sizeof(typename Cache::Key),
                         ArrayMultiply(archive_stride, sizeof(T)));
        const auto slots = std::min(4 * std::min(archive_tiles, 64UZ),
                                    scratch.AvailableBytes() / slot_bytes);
        if (slots) {
          auto keys = Buffer<typename Cache::Key>::CreateForOverwrite(a, slots);
          if (!keys) {
            return;
          }
          auto values = Buffer<T>::CreateForOverwrite(
              a, ArrayMultiply(slots, archive_stride));
          if (!values) {
            return;
          }
          source_keys = std::move(keys).Value();
          source_values = std::move(values).Value();
          cache.emplace(context, source_keys.Span(), source_values.Span(),
                        archive_stride, Cache::Scope::kExternalOnly);
        }
      });
      prepare_cotangents(scratch.AvailableBytes());
    };
    if (!archive && across_nodes) {
      context.Validate([&] {
        // Leave room in each recipe for the immutable input panels.
        constexpr std::size_t kCotangentBytes = 192UZ << 10;
        prepare_cotangents(kCotangentBytes);
        plan.PrepareRemotePanelCache(
            scratch.AvailableBytes(),
            std::tuple_size_v<typename Equations::Inputs>);
      });
      prepare_exchange();
    }
    if (archive && !disk_basis) {
      prepare_caches();
    }
    using Real = decltype(std::abs(T{}));
    Buffer<Real> gaps;
    Buffer<T> scaled_input;
    bool precondition = false;
    if constexpr (hessian && kBlocks >= 4) {
      if (!archive && std::min(report_.occupied, report_.virtuals) >= 4) {
        precondition = PrepareAdjointGaps(context, fields, states, layout,
                                          scratch, gaps, scaled_input);
      }
    }
    const auto vec = [](auto values) {
      return NDArray<typename decltype(values)::element_type, 1>(
          values, {values.size()});
    };
    const auto for_active = [&](auto fn) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        if (const auto q = std::get<b>(states);
            q.IsBound() && std::get<b>(bars)) {
          fn(q, std::get<b>(bars)->Handle());
        }
      });
    };
    const auto close = [&] {
      for_active([](auto q, auto bar) {
        if (bar.Descriptor().RemoteAccessOpen()) {
          bar.CloseRemoteAccess();
        }
        if (q.Descriptor().RemoteAccessOpen()) {
          q.CloseRemoteAccess();
        }
      });
      if constexpr (hessian) {
        Plan::ForBlocks([&]<std::size_t b, std::size_t> {
          const auto& block = std::get<b>(second.arrays);
          if (block && block->Handle().Descriptor().RemoteAccessOpen()) {
            block->Handle().CloseRemoteAccess();
          }
        });
      }
    };
    const auto clear = [&] {
      std::ranges::fill(accumulator.Span(), T{});
      if (context.Size() > 1) {
        for_active([](auto, auto bar) { bar.Sync(); });
      }
    };
    const auto project = [&](std::span<T> output) {
      CollectivePhase(context, [&] {
        std::ranges::fill(output, T{});
        Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
          if (const auto& block = std::get<b>(bars)) {
            ProjectAlternating<rank>(
                block->Handle(),
                output.subspan(layout.offsets[b], layout.counts[b]),
                panel.Span());
          }
        });
        mask_spin(output);
      });
    };
    const auto pull = [&](std::span<const T> seed, const auto& target) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        if (auto& step = std::get<b + 1>(plan.plans_)) {
          step->ResidualVjpInto(
              std::get<b>(states),
              seed.subspan(layout.offsets[b], layout.counts[b]), target,
              cached());
        }
      });
    };
    const auto apply_left = [&](auto x, auto y) {
      clear();
      pull(std::span(x.data(), x.Size()), amplitude_bars);
      project(std::span(y.data(), y.Size()));
    };
    SolverReport traffic;
    const auto solve_system = [&]<class Consume = std::nullptr_t>(
                                  const auto& apply, std::span<T> result,
                                  const auto& prepare_rhs,
                                  [[maybe_unused]] Consume consume = nullptr) {
#if defined(AUTOQC_USE_HDF5)
      if (disk_basis) {
        std::optional<BudgetAllocator<>::Reservation> held;
        std::optional<decltype(archive->owner.ReserveExternalBytes(0))>
            external;
        context.Validate([&] {
          auto reservation = scratch.ReserveBytes(kGmresFileCacheBytes);
          ArrayRequire(static_cast<bool>(reservation),
                       ArrayErrorCode::kWorkspace);
          held.emplace(std::move(reservation).Value());
          external.emplace(
              archive->owner.ReserveExternalBytes(kGmresFileCacheBytes));
        });
        ScratchSession files(context, a, archive->files.Directory(), "gccsdt",
                             "adjoint",
                             {.scope = StorageScope::kRankLocal,
                              .retention = ScratchRetention::kDelete,
                              .max_files = 1});
        SolverReport solution;
        auto allocations = scratch.Stats().allocations;
        try {
          solution = DiskIdentityGmresInto(
              *space, apply, vec(result), options, files, a,
              scratch.AvailableBytes(), archive->force_basis,
              [&](auto stage) {
                prepare_caches();
                allocations = scratch.Stats().allocations;
                return prepare_rhs(std::span(stage.data(), stage.Size()));
              },
              consume);
          context.Require(allocations == scratch.Stats().allocations,
                          ArrayErrorCode::kWorkspace);
        } catch (...) {
          files.Finish(false);
          throw;
        }
        files.Finish(true);
        traffic.scratch_read_bytes = ArraySizeAdd(traffic.scratch_read_bytes,
                                                  solution.scratch_read_bytes);
        traffic.scratch_written_bytes = ArraySizeAdd(
            traffic.scratch_written_bytes, solution.scratch_written_bytes);
        traffic.scratch_rhs_read_bytes = ArraySizeAdd(
            traffic.scratch_rhs_read_bytes, solution.scratch_rhs_read_bytes);
        traffic.scratch_rhs_written_bytes =
            ArraySizeAdd(traffic.scratch_rhs_written_bytes,
                         solution.scratch_rhs_written_bytes);
        traffic.scratch_external_bytes = std::max(
            traffic.scratch_external_bytes, solution.scratch_external_bytes);
        return solution;
      }
#endif
      SolverReport solution;
      solution.status = prepare_rhs(rhs.Span());
      if (solution.status == SolverStatus::kConverged) {
        const auto rhs_view = vec(std::span<const T>(rhs.Span()));
        if (precondition) {
          // GMRES sees A D^-1 and the original right-hand side. Its verified
          // residual is therefore the physical residual, with one extra bank.
          for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] *= gaps.Span()[i];
          }
          solution = GlobalArrayFgmresInto(
              *space,
              [&](auto x, auto y) {
                for (std::size_t i = 0; i < x.Size(); ++i) {
                  scaled_input.Span()[i] = x.data()[i] / gaps.Span()[i];
                }
                apply(vec(std::span<const T>(scaled_input.Span())), y);
              },
              IdentityPreconditioner{}, rhs_view, vec(result), options,
              *workspace);
          for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] /= gaps.Span()[i];
          }
        } else {
          solution =
              GlobalArrayFgmresInto(*space, apply, IdentityPreconditioner{},
                                    rhs_view, vec(result), options, *workspace);
        }
      }
      return solution;
    };
    const auto solved = [&] {
      report.output_valid = false;
      return report.status == SolverStatus::kConverged && report.final_verified;
    };
    try {
      if (context.Size() > 1) {
        for_active([](auto q, auto bar) {
          if (q.Descriptor().HasPayload()) {
            q.OpenRemoteAccess();
          }
          bar.OpenRemoteAccess();
        });
        if constexpr (hessian) {
          Plan::ForBlocks([&]<std::size_t b, std::size_t> {
            if (auto& block = std::get<b>(second.arrays);
                block && block->Descriptor().HasPayload()) {
              block->Handle().OpenRemoteAccess();
            }
          });
        }
      }
      if constexpr (hessian) {
        if (!stream_response) {
          energy.ValidateDirectionalPullback(second.total, field_bars);
        }
      }
      [[maybe_unused]] const auto form_rhs = [&](std::span<T> output) {
        const auto e = disk_basis ? energy.Value(cached())
                                  : plan.ValueResidualInto(residual, cached());
        const auto primal_residual = [&] {
          if (!disk_basis) {
            mask_spin(rhs.Span());
            return space->Norm(vec(rhs.Span()));
          }
          double local = 0.;
          Plan::ForBlocks([&]<std::size_t b, std::size_t> {
            if (auto& step = std::get<b + 1>(plan.plans_)) {
              auto offset = layout.offsets[b];
              step->ForEachResidualTile(
                  std::get<b>(states),
                  [&](std::size_t, auto tile) {
                    if (!forbidden.Size()) {
                      local = std::hypot(local, autoqc::Norm(tile));
                      return;
                    }
                    for (std::size_t i = 0; i < tile.Size(); ++i) {
                      if (!forbidden.Span()[offset + i]) {
                        local = std::hypot(
                            local, std::abs(tile.Read(tile.LinearOffset(i))));
                      }
                    }
                    offset += tile.Size();
                  },
                  cached());
            }
          });
          return space->ReduceLocalNorm(local);
        }();
        if (!SolverFinite(e) || !std::isfinite(primal_residual)) {
          return SolverStatus::kNonfinite;
        }
        if (primal_residual > primal_tolerance) {
          return SolverStatus::kInvalidAssumption;
        }
        clear();
        energy.ValueVjpInto(T{-1}, amplitude_bars, cached());
        project(output);
        return SolverStatus::kConverged;
      };
      const auto solve = [&] {
        auto allocations = scratch.Stats().allocations;
        if constexpr (!verified_left) {
#if defined(AUTOQC_USE_HDF5)
          if (archived_left) {
            report = solve_system(apply_left, {}, form_rhs, [&](auto solution) {
              publishing = true;
              const std::span values(solution.data(), solution.Size());
              CollectivePhase(context, [&] { archived_left->Write(values); });
              energy.ValueVjpInto(T{1}, field_bars, cached());
              pull(values, field_bars);
            });
          } else
#endif
          {
            report = solve_system(apply_left, retained, form_rhs);
          }
          if (disk_basis) {
            allocations = scratch.Stats().allocations;
          }
          if (!solved()) {
            return;
          }
        }
        if constexpr (hessian) {
          const auto push = [&](const auto& input) {
            std::ranges::fill(accumulator.Span(), T{});
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              if (auto& step = std::get<b + 1>(plan.plans_)) {
                step->ResidualJvpInto(input, std::get<b>(bars)->Handle(), false,
                                      cached());
              }
            });
            mask_spin(accumulator.Span());
          };
          const auto publish_tangent = [&](std::span<const T> input) {
            std::ranges::copy(input, second.tangent.Span().begin());
            if (context.Size() > 1) {
              Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                if (auto& block = std::get<b>(second.arrays)) {
                  block->Handle().Sync();
                }
              });
            }
          };
          // Physical field directions preserve the alternating residual space.
          // The compact path can reuse its bar bank for forward products.
          if (context.Size() > 1) {
            for_active([](auto, auto bar) { bar.CloseRemoteAccess(); });
          }
          typename Equations::Inputs field_direction{};
          std::ranges::copy_n(second.total.begin(), 20,
                              field_direction.begin());
          const auto finish_response = [&](std::span<const WickTileSource<T>>
                                               sources,
                                           [[maybe_unused]] std::size_t
                                               snapshot_cache = 0) {
#if defined(AUTOQC_USE_HDF5)
            if (!sources.empty()) {
              energy.ValidateDirectionalPullback(second.total, field_bars,
                                                 sources);
              const auto mixed_tiles = [&](const auto& target,
                                           std::span<const WickTileSink<T>>
                                               sinks,
                                           std::span<T> staging, Cache* cache,
                                           const auto& read_delta) {
                Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                  if (auto& step = std::get<b + 1>(plan.plans_)) {
                    const auto model = std::get<b>(states);
                    auto next = layout.offsets[b];
                    const auto copy = [&](auto tile, std::span<T> values,
                                          NDArray<T> out) {
                      CopyInto(NDArray<const T, 2 * rank>(
                                   values, model.Descriptor().TileShape(tile)),
                               out);
                    };
                    step->ResidualVjpJvpFromTiles(
                        model, second.total, target,
                        [&](auto tile, NDArray<T> out) {
                          const auto values = staging.first(out.Size());
                          if (archived_left) {
                            archived_left->Read(next, values);
                          } else {
                            std::ranges::copy(
                                retained.subspan(next, values.size()),
                                values.begin());
                          }
                          next += values.size();
                          copy(tile, values, out);
                        },
                        [&](auto tile, NDArray<T> out) {
                          if constexpr (!std::same_as<
                                            std::decay_t<decltype(read_delta)>,
                                            std::nullptr_t>) {
                            auto values = staging.first(out.Size());
                            read_delta(b, tile, values);
                            copy(tile, values, out);
                          }
                        },
                        sources, sinks, cache);
                  }
                });
              };
              report = SolveArchivedAdjoint(
                  *archive, nullptr, states, plan, scratch, options, layout,
                  global, archive_stride,
                  [&](const auto& target, auto sink, auto* cache) {
                    energy.ValueVjpJvpInto(T{1}, T{}, second.total, target,
                                           cache, sources, sink);
                    mixed_tiles(target, sink, panel.Span(), cache, nullptr);
                  },
                  [&](const auto& read, std::span<T> staging, auto* cache) {
                    publishing = true;
                    energy.ValueVjpJvpInto(T{1}, T{}, second.total, field_bars,
                                           cache, sources);
                    mixed_tiles(field_bars, {}, staging, cache, read);
                  },
                  panel.Span());
              traffic.scratch_read_bytes = ArraySizeAdd(
                  traffic.scratch_read_bytes, report.scratch_read_bytes);
              traffic.scratch_written_bytes = ArraySizeAdd(
                  traffic.scratch_written_bytes, report.scratch_written_bytes);
              traffic.scratch_external_bytes = std::max(
                  traffic.scratch_external_bytes,
                  ArraySizeAdd(snapshot_cache, report.scratch_external_bytes));
              allocations = scratch.Stats().allocations;
              return;
            }
#endif
            if (context.Size() > 1) {
              for_active([](auto, auto bar) { bar.OpenRemoteAccess(); });
            }

            const auto mixed_pull = [&](const auto& target,
                                        std::span<const T> seed_direction) {
              Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                if (auto& step = std::get<b + 1>(plan.plans_)) {
                  const auto offset = layout.offsets[b],
                             count = layout.counts[b];
                  const auto delta =
                      seed_direction.empty()
                          ? std::span<const T>{}
                          : seed_direction.subspan(offset, count);
#if defined(AUTOQC_USE_HDF5)
                  if (archived_left) {
                    auto next = offset;
                    step->ResidualVjpJvpFromTiles(
                        std::get<b>(states),
                        [&](std::span<T> tile) {
                          archived_left->Read(next, tile);
                          next += tile.size();
                        },
                        delta, second.total, target, cached(), sources);
                    return;
                  }
#endif
                  step->ResidualVjpJvpInto(
                      std::get<b>(states), retained.subspan(offset, count),
                      delta, second.total, target, cached(), sources);
                }
              });
            };
            const auto form_response_rhs = [&](std::span<T> output) {
              clear();
              energy.ValueVjpJvpInto(T{1}, T{}, second.total, amplitude_bars,
                                     cached(), sources);
              mixed_pull(amplitude_bars, {});
              project(output);
              std::ranges::transform(output, output.begin(),
                                     [](T x) { return -x; });
              return SolverStatus::kConverged;
            };
            std::ranges::fill(second.response.Span(), T{});
            report = solve_system(apply_left, second.response.Span(),
                                  form_response_rhs);
            if (disk_basis) {
              allocations = scratch.Stats().allocations;
            }
            if (!solved()) {
              return;
            }
            publishing = true;
            energy.ValueVjpJvpInto(T{1}, T{}, second.total, field_bars,
                                   cached(), sources);
            mixed_pull(field_bars, second.response.Span());
          };
#if defined(AUTOQC_USE_HDF5)
          if (stream_response) {
            using Rows = DiskKrylovRows<T>;
            constexpr auto columns = kBlocks + 1;
            const auto ranks = as<std::size_t>(context.Size());
            Buffer<std::size_t> lengths, offsets;
            std::array<std::size_t, kBlocks> strides{};
            context.Validate([&] {
              lengths = AllocateSolverBuffer<std::size_t>(a, ranks);
              offsets = AllocateSolverBuffer<std::size_t>(
                  a, ArrayMultiply(ranks, columns));
              Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                const auto q = std::get<b>(states);
                if (q.IsBound()) {
                  const auto& d = q.Descriptor();
                  std::array<std::size_t, 2 * rank> width{};
                  for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
                    width[axis] = d.Boundaries(axis)[1];
                  }
                  strides[b] = ArrayProduct(width);
                }
                for (std::size_t owner = 0; owner < ranks; ++owner) {
                  offsets.Span()[owner * columns + b] = lengths.Span()[owner];
                  if (q.IsBound()) {
                    lengths.Span()[owner] = ArraySizeAdd(
                        lengths.Span()[owner],
                        ArrayMultiply(
                            strides[b],
                            q.Descriptor().TileCountForRank(as<int>(owner))));
                  }
                }
              });
            });
            const auto io = WithCCRankVectorSnapshot<T>(
                archive->files, scratch, archive->owner, lengths.Span(),
                archive_stride,
                [&](const auto& publish, const auto& read, std::size_t external,
                    const auto& cache_reads) {
                  using Read = std::remove_reference_t<decltype(read)>;
                  struct Source {
                    const Read* read = nullptr;
                    std::span<const std::size_t> offsets;
                    std::size_t rank_count, block, stride;
                  };
                  std::array<Source, kBlocks> readers;
                  std::array<WickTileSource<T>, kBlocks> bindings;
                  std::size_t used = 0;
                  Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                    if (const auto& q = std::get<b>(second.arrays)) {
                      readers[b] = {&read, offsets.Span(), ranks, b,
                                    strides[b]};
                      bindings[used++] = {
                          20 + b, q->Descriptor().Identity(), &readers[b],
                          [](const void* p, std::size_t tile,
                             std::span<T> values) {
                            const auto& source = *static_cast<const Source*>(p);
                            const auto owner = tile % source.rank_count;
                            const auto at =
                                source.offsets[owner * columns + source.block] +
                                tile / source.rank_count * source.stride;
                            (*source.read)(owner, at, values);
                          }};
                    }
                  });
                  const auto sources = std::span(bindings).first(used);
                  const auto publish_row = [&](const Rows& file,
                                               std::size_t row) {
                    publish([&](const auto& write) {
                      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                        const auto q = std::get<b>(states);
                        if (!q.IsBound()) {
                          return;
                        }
                        const auto& d = q.Descriptor();
                        const auto base =
                            offsets.Span()[context.Rank() * columns + b];
                        auto at = layout.offsets[b];
                        for (std::size_t local = 0; local < d.LocalTileCount();
                             ++local) {
                          const auto tile = d.LocalTileId(local);
                          auto values = panel.Span().first(
                              ArrayProduct(d.TileShape(tile)));
                          file.Read(row, at, values);
                          write(base + local * strides[b], values);
                          at += values.size();
                        }
                      });
                    });
                  };
                  const auto push_tiles =
                      [&](const auto& input,
                          std::span<const WickTileSource<T>> source,
                          const Rows& file, std::size_t row, T scale) {
                        context.Validate([&] {
                          file.ForBlocks([&](auto at, auto values, auto) {
                            std::ranges::fill(values, T{});
                            file.Write(row, at, values);
                          });
                        });
                        Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                          if (auto& step = std::get<b + 1>(plan.plans_)) {
                            auto at = layout.offsets[b];
                            const auto model = std::get<b>(states);
                            step->ForEachResidualJvpTile(
                                input, source, model,
                                [&](std::size_t tile, auto values) {
                                  auto values_packed =
                                      panel.Span().first(values.Size());
                                  PackRangeInto(values, 0, values_packed);
                                  const auto origin =
                                      model.Descriptor().TileOrigin(tile);
                                  for (std::size_t i = 0;
                                       i < values_packed.size(); ++i) {
                                    values_packed[i] =
                                        ForbiddenSpin<rank>(origin,
                                                            values.shape(), i)
                                            ? T{}
                                            : scale * values_packed[i];
                                  }
                                  file.Write(row, at, values_packed);
                                  at += values_packed.size();
                                },
                                cached());
                          }
                        });
                      };
                  {
                    std::optional<BudgetAllocator<>::Reservation> held;
                    std::optional<decltype(archive->owner.ReserveExternalBytes(
                        0))>
                        reserved;
                    context.Validate([&] {
                      auto cache = scratch.ReserveBytes(kGmresFileCacheBytes);
                      ArrayRequire(static_cast<bool>(cache),
                                   ArrayErrorCode::kWorkspace);
                      held.emplace(std::move(cache).Value());
                      reserved.emplace(archive->owner.ReserveExternalBytes(
                          kGmresFileCacheBytes));
                    });
                    ScratchSession files(
                        context, a, archive->files.Directory(), "gccsdt",
                        "forward",
                        {.scope = StorageScope::kRankLocal,
                         .retention = ScratchRetention::kDelete,
                         .max_files = 1});
                    try {
                      report = DiskBlockGmresInto<T>(
                          context, layout.elements, global,
                          [&](const Rows& file, auto input, auto output) {
                            publish_row(file, input);
                            push_tiles(second.right, sources, file, output,
                                       T{1});
                          },
                          options, files, a,
                          ArraySizeAdd(scratch.AvailableBytes(),
                                       kGmresFileCacheBytes),
                          [&](const Rows& file, auto rhs_row, auto) {
                            // The Krylov workspace has already been admitted.
                            cache_reads(true);
                            push_tiles(field_direction, {}, file, rhs_row,
                                       T{-1});
                          },
                          publish_row);
                    } catch (...) {
                      files.Finish(false);
                      throw;
                    }
                    files.Finish(true);
                  }
                  cache_reads(false);
                  traffic.scratch_read_bytes = ArraySizeAdd(
                      traffic.scratch_read_bytes, report.scratch_read_bytes);
                  traffic.scratch_written_bytes =
                      ArraySizeAdd(traffic.scratch_written_bytes,
                                   report.scratch_written_bytes);
                  traffic.scratch_external_bytes = std::max(
                      traffic.scratch_external_bytes,
                      ArraySizeAdd(external, report.scratch_external_bytes));
                  if (solved()) {
                    finish_response(sources, external);
                  }
                });
            traffic.scratch_read_bytes =
                ArraySizeAdd(traffic.scratch_read_bytes, io.read_bytes);
            traffic.scratch_written_bytes =
                ArraySizeAdd(traffic.scratch_written_bytes, io.written_bytes);
          } else
#endif
          {
            const auto form_forward_rhs = [&](std::span<T> output) {
              push(field_direction);
              std::ranges::transform(accumulator.Span(), output.begin(),
                                     [](T x) { return -x; });
              return SolverStatus::kConverged;
            };
            report = solve_system(
                [&](auto x, auto y) {
                  publish_tangent(std::span(x.data(), x.Size()));
                  push(second.right);
                  std::ranges::copy(accumulator.Span(), y.data());
                },
                second.response.Span(), form_forward_rhs);
            if (disk_basis) {
              allocations = scratch.Stats().allocations;
            }
            if (!solved()) {
              return;
            }
            publish_tangent(second.response.Span());
            finish_response({});
          }
          if (!solved()) {
            return;
          }
        } else if (!archived_left) {
          publishing = true;
          energy.ValueVjpInto(T{1}, field_bars, cached());
          pull(retained, field_bars);
        }
        bool finite = true;
        for (const auto& slot : gradients) {
          std::visit(
              [&](auto view) {
                if (view.IsBound()) {
                  finite &= std::ranges::all_of(
                      view.Descriptor().LocalStorage(),
                      [](T value) { return SolverFinite(value); });
                }
              },
              slot);
        }
        report.output_valid = !context.MaxCount(!finite);
        if (!report.output_valid) {
          report.status = SolverStatus::kNonfinite;
        }
        context.Require(allocations == scratch.Stats().allocations,
                        ArrayErrorCode::kWorkspace);
      };
      solve();
    } catch (...) {
      close();
      throw;
    }
    close();
    report.scratch_read_bytes = traffic.scratch_read_bytes;
    report.scratch_written_bytes = traffic.scratch_written_bytes;
    report.scratch_rhs_read_bytes = traffic.scratch_rhs_read_bytes;
    report.scratch_rhs_written_bytes = traffic.scratch_rhs_written_bytes;
    report.scratch_external_bytes = traffic.scratch_external_bytes;
    report.backing_bytes = scratch.Stats().peak_bytes;
    return report;
  }

 public:
  static DistributedCCHierarchyResult Run(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const Energies& energies, const CCSDOptions& options,
      std::size_t byte_limit, EinsumExecutionPolicy execution = {},
      const SpinLabels& spins = {}) {
    return RunImpl(context, allocator, fields, energies, options, byte_limit,
                   execution, spins, nullptr);
  }

 private:
#if defined(AUTOQC_USE_HDF5)
  template <class Checkpoint>
  static DistributedCCHierarchyResult RunMolecularCheckpoint(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const Energies& energies, const CCSDOptions& options,
      std::size_t byte_limit, EinsumExecutionPolicy execution,
      const SpinLabels& spins, const Checkpoint& checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build);
  template <class Checkpoint, class Models, class Read>
  static void WriteArchivedCheckpoint(
      ExecutionContext& context, BudgetAllocator<>& budget,
      const Checkpoint& checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build,
      std::size_t archive_cache, CCSDReport& report, const Models& models,
      const Read& read);
  template <class Checkpoint, class Models, class Store>
  static bool ReadArchivedCheckpoint(
      ExecutionContext& context, BudgetAllocator<>& budget,
      const Checkpoint& checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build,
      std::size_t archive_cache, CCSDReport& report, const Models& models,
      const Store& store);
#endif
  template <std::size_t... b>
  static auto Storage(std::index_sequence<b...>)
      -> std::tuple<std::optional<GlobalArray<T, 2 * Provider::kRanks[b]>>...>;
  using Bank = decltype(Storage(std::make_index_sequence<kBlocks>{}));

  void RetainSpinLabels(ExecutionContext& context, Allocator allocator,
                        const SpinLabels& spins, std::size_t byte_limit) {
    if (spins[0].empty() && spins[1].empty()) {
      return;
    }
    context.Validate([&] {
      const auto size = ArraySizeAdd(spins[0].size(), spins[1].size());
      ArrayRequire(size <= byte_limit, ArrayErrorCode::kWorkspace);
      spin_labels_ = AllocateSolverBuffer<std::uint8_t>(allocator, size);
      std::ranges::copy(spins[0], spin_labels_.Span().begin());
      std::ranges::copy(spins[1],
                        spin_labels_.Span().subspan(spins[0].size()).begin());
    });
  }

  struct StateLayout {
    std::size_t no, nv;
    std::array<std::size_t, 2> width;
    TensorMemoryPlan<T, kBlocks> memory;
    std::size_t metadata = 0, payload = 0;

    template <std::size_t rank>
    GlobalArraySpec<2 * rank> Spec() const {
      GlobalArraySpec<2 * rank> result;
      const bool active = rank <= std::min(no, nv);
      result.shape.fill(active ? nv : 0);
      std::fill_n(result.shape.begin(), rank, active ? no : 0);
      result.tile_shape.fill(width[1]);
      std::fill_n(result.tile_shape.begin(), rank, width[0]);
      return result;
    }
    std::size_t Bytes() const {
      return ArraySizeAdd(memory.Bytes(), metadata);
    }
  };
  static constexpr double ExcitationWeight(std::size_t rank) {
    double weight = 1.;
    for (std::size_t k = 2; k <= rank; ++k) {
      weight *= as<double>(k);
    }
    return weight;
  }

  static StateLayout QueryState(ExecutionContext& context, std::size_t no,
                                std::size_t nv,
                                std::array<std::size_t, 2> width) {
    StateLayout layout{no, nv, width, {}};
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto q = GlobalArray<T, 2 * rank>::Query(
          context, layout.template Spec<rank>());
      layout.memory.Add(std::array{q.elements}, q.alignment);
      layout.metadata = ArraySizeAdd(layout.metadata, q.metadata_bytes);
      layout.payload = ArraySizeAdd(layout.payload, q.elements);
    });
    return layout;
  }
  static void AllocateBank(ExecutionContext& context, Allocator allocator,
                           const StateLayout& layout, std::size_t limit,
                           Buffer<T>& data, Bank& blocks) {
    context.Validate([&] {
      ArrayRequire(layout.Bytes() <= limit, ArrayErrorCode::kWorkspace);
      auto values = layout.memory.Allocate(allocator);
      ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
      data = std::move(values).Value();
    });
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      std::get<b>(blocks).emplace(context, allocator,
                                  layout.template Spec<rank>(),
                                  layout.memory.Bind(data.Span(), b));
    });
  }
#if defined(AUTOQC_USE_HDF5)
  // A private scratch generation may replace both accepted payloads during
  // line search. Its local ordering is valid only on the same communicator.
  struct ParkedRoot {
    ScratchSession* files;
    ScratchFileId id;
    StateLayout layout;
    std::size_t* read_bytes;
  };
  static constexpr HdfCacheLimits kRootCaches{8UZ << 10, 16UZ << 10,
                                              16UZ << 10};
  static constexpr std::size_t kRootCacheBytes = kRootCaches.chunk_bytes +
                                                 kRootCaches.metadata_bytes +
                                                 kRootCaches.sieve_bytes;
  static constexpr std::size_t kRootIOBytes = 4UZ << 10;
  static constexpr std::size_t kRootTransferBytes =
      kRootCacheBytes + kRootIOBytes;

  template <class Work>
  static void WithArchivedLeft(const ArchivedAdjoint& right,
                               BudgetAllocator<>& budget, std::size_t room,
                               std::size_t size, SolverReport& report,
                               const Work& work) {
    auto& context = right.files.Context();
    const auto allocator = budget.GetAllocator();
    const auto external = ReserveRootIO(context, right.owner, room);
    std::optional<BudgetAllocator<>::Reservation> held;
    context.Validate([&] {
      auto reserve = budget.ReserveBytes(kRootCacheBytes);
      ArrayRequire(static_cast<bool>(reserve), ArrayErrorCode::kWorkspace);
      held.emplace(std::move(reserve).Value());
    });
    IOPlan<T, 2> io(context, allocator, kRootIOBytes);
    ScratchSession files(context, allocator, right.files.Directory(), "gccsdt",
                         "left-response",
                         {.scope = StorageScope::kRankLocal,
                          .retention = ScratchRetention::kDelete,
                          .max_files = 1});
    try {
      const auto id = files.Register("lambda");
      struct Store {
        Store(ScratchSession& session, ScratchFileId id, std::size_t elements)
            : file(session.Open(id, HdfFileMode::kCreateExclusive, 0,
                                kRootCaches)),
              data(file.template Create<T, 2>("lambda", {{1, elements}})) {}
        ScratchFile file;
        HdfDataset<T, 2> data;
      };
      std::optional<Store> store;
      CollectivePhase(context, [&] { store.emplace(files, id, size); });
      work(ArchivedLeft{store->data, io, size});
      CollectivePhase(context, [&] {
        store->data.Close();
        store->file.Close();
      });
    } catch (...) {
      files.Finish(false);
      throw;
    }
    files.Finish(true);
    report.scratch_solution_read_bytes = io.Stats().read_bytes;
    report.scratch_solution_written_bytes = io.Stats().written_bytes;
    report.scratch_external_bytes =
        ArraySizeAdd(report.scratch_external_bytes, kRootCacheBytes);
  }

  static auto ReserveRootIO(ExecutionContext& context, const MoleOwner& owner,
                            std::size_t byte_limit) {
    std::optional<decltype(owner.ReserveExternalBytes(0))> reserved;
    context.Validate([&] {
      ArrayRequire(kRootTransferBytes <= byte_limit,
                   ArrayErrorCode::kWorkspace);
      reserved.emplace(owner.ReserveExternalBytes(kRootCacheBytes));
    });
    return reserved;
  }

  template <class Transfer>
  static void WithCheckpointRootTiles(ExecutionContext& context,
                                      BudgetAllocator<>& budget,
                                      const StateLayout& layout,
                                      std::size_t bytes, Transfer&& transfer) {
    const auto allocator = budget.GetAllocator();
    Bank models;
    std::size_t largest = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      auto model = GlobalArray<T, 2 * rank>::Layout(
          context, allocator, layout.template Spec<rank>(),
          budget.AvailableBytes());
      const auto& d = model.Descriptor();
      context.Validate([&] {
        for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
          largest =
              std::max(largest, ArrayProduct(d.TileShape(d.LocalTileId(i))));
        }
      });
      std::get<b>(models).emplace(std::move(model));
    });
    Buffer<T> tile;
    std::optional<BudgetAllocator<>::Reservation> tracked;
    std::size_t local_io = 0;
    context.Validate([&] {
      const auto required =
          ArraySizeAdd(kRootTransferBytes, ArrayMultiply(largest, sizeof(T)));
      ArrayRequire(required <= budget.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      tile = AllocateSolverBuffer<T>(allocator, largest);
      auto reservation = budget.ReserveBytes(kRootCacheBytes);
      ArrayRequire(static_cast<bool>(reservation), ArrayErrorCode::kWorkspace);
      tracked.emplace(std::move(reservation).Value());
      local_io = std::min(bytes, budget.AvailableBytes() - kRootIOBytes);
      (void)IOPlan<T, 3>::Query(local_io);
    });
    const auto shared_io = context.MinCount(local_io);
    const auto root_io = ArraySizeAdd(budget.AvailableBytes(), kRootCacheBytes);
    transfer(std::as_const(models), tile.Span(), shared_io, root_io);
  }

  template <bool collective = false, class Work>
  void WriteParkedRoot(const CCArchivedRootTarget& target,
                       const MoleOwner& owner, const StateLayout& layout,
                       Allocator allocator, std::size_t limit, Work&& work) {
    auto& context = target.files->Context();
    const auto reserved = ReserveRootIO(context, owner, limit);
    IOPlan<T, 3> io(context, allocator, kRootIOBytes);
    auto file = target.files->Open(target.id, HdfFileMode::kCreateExclusive, 1,
                                   kRootCaches);
    struct Writer {
      Writer(ScratchFile& file, std::size_t size)
          : data(file.template Create<T, 3>("state", {{2, 1, size}})) {}
      HdfDataset<T, 3> data;
    };
    std::optional<Writer> writer;
    const auto prepare = [&] { writer.emplace(file, layout.memory.elements); };
    const auto transfer = [&] {
      work([&](bool left, std::size_t offset, std::span<const T> values) {
        writer->data.WriteBlock(
            {left ? 1UZ : 0UZ, 0, offset},
            NDArray<const T, 3>(values, {1, 1, values.size()}), io);
        *target.written_bytes =
            ArraySizeAdd(*target.written_bytes, values.size_bytes());
      });
    };
    const auto close = [&] {
      writer->data.Close();
      file.Close();
    };
    if constexpr (collective) {
      CollectivePhase(context, prepare);
      transfer();
      CollectivePhase(context, close);
    } else {
      CollectivePhase(context, [&] {
        prepare();
        transfer();
        close();
      });
    }
    parked_.emplace(target.files, target.id, layout, target.read_bytes);
    blocks_ = {};
    left_blocks_ = {};
    state_ = {};
    left_ = {};
    left_ready_ = false;
  }

  void ParkRoot(ScratchSession& files, ScratchFileId id, Allocator allocator,
                std::size_t limit, std::size_t& written, std::size_t& read) {
    auto& context = files.Context();
    std::optional<StateLayout> layout;
    context.Validate([&] {
      ArrayRequire(
          owner_ && !parked_ && left_ready_ && state_.Size() == left_.Size(),
          ArrayErrorCode::kLayout);
      const auto& singles = std::get<0>(blocks_)->Handle().Descriptor();
      ArrayRequire(&singles.Context() == &context && singles.Shape()[0] &&
                       singles.Shape()[1],
                   ArrayErrorCode::kLayout);
      layout = QueryState(context, singles.Shape()[0], singles.Shape()[1],
                          {singles.Boundaries(0)[1], singles.Boundaries(1)[1]});
      ArrayRequire(layout->memory.elements == state_.Size(),
                   ArrayErrorCode::kLayout);
    });
    WriteParkedRoot({&files, id, &written, &read}, *owner_, *layout, allocator,
                    limit, [&](const auto& store) {
                      store(false, 0, state_.Span());
                      store(true, 0, left_.Span());
                    });
  }

  template <bool collective = false, class Work>
  void ReadParkedRoot(Allocator allocator, std::size_t byte_limit,
                      Work&& work) const {
    const auto& root = *parked_;
    auto& context = root.files->Context();
    const auto reserved = ReserveRootIO(context, *owner_, byte_limit);
    IOPlan<T, 3> io(context, allocator, kRootIOBytes);
    auto file =
        root.files->Open(root.id, HdfFileMode::kReadOnly, 0, kRootCaches);
    struct Reader {
      explicit Reader(ScratchFile& file)
          : data(file.template Open<T, 3>("state")) {}
      HdfDataset<T, 3> data;
    };
    std::optional<Reader> reader;
    const auto prepare = [&] {
      auto& data = reader.emplace(file).data;
      StorageRequire(data.Describe().generation == 1 &&
                         data.Describe().shape ==
                             std::array{2UZ, 1UZ, root.layout.memory.elements},
                     StorageErrorCode::kSchema);
    };
    const auto transfer = [&] {
      work([&](bool left, std::size_t offset, std::span<T> values) {
        reader->data.ReadBlockInto({left ? 1UZ : 0UZ, 0, offset},
                                   NDArray<T, 3>(values, {1, 1, values.size()}),
                                   io);
        *root.read_bytes = ArraySizeAdd(*root.read_bytes, values.size_bytes());
      });
    };
    const auto close = [&] {
      reader->data.Close();
      file.Close();
    };
    if constexpr (collective) {
      CollectivePhase(context, prepare);
      transfer();
      CollectivePhase(context, close);
    } else {
      CollectivePhase(context, [&] {
        prepare();
        transfer();
        close();
      });
    }
  }

  void ReadRootLeft(ExecutionContext& context, Allocator allocator,
                    std::size_t room, std::span<T> left) const {
    if (parked_) {
      context.Require(parked_->layout.memory.elements == left.size(),
                      ArrayErrorCode::kLayout);
      ReadParkedRoot(allocator, room,
                     [&](const auto& read) { read(true, 0, left); });
    } else {
      context.Validate([&] {
        ArrayRequire(left_ready_ && left_.Size() == left.size(),
                     ArrayErrorCode::kLayout);
        std::ranges::copy(left_.Span(), left.begin());
      });
    }
  }

  void UnparkRoot(ExecutionContext& context, Allocator allocator,
                  std::size_t limit) {
    const auto& layout = parked_->layout;
    const auto banks = ArrayMultiply(2, layout.Bytes());
    context.Require(ArraySizeAdd(banks, kRootTransferBytes) <= limit,
                    ArrayErrorCode::kWorkspace);
    AllocateBank(context, allocator, layout, limit, state_, blocks_);
    AllocateBank(context, allocator, layout, limit - layout.Bytes(), left_,
                 left_blocks_);
    ReadParkedRoot(allocator, limit - banks, [&](const auto& read) {
      read(false, 0, state_.Span());
      read(true, 0, left_.Span());
    });
    left_ready_ = true;
    parked_.reset();
  }

  template <class View, class Visit>
  void VisitRootTiles(ExecutionContext& context, Allocator allocator,
                      std::size_t limit, const View& view,
                      Visit&& visit) const {
    if (!parked_) {
      CollectivePhase(context, [&] {
        Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
          const auto& prior = std::get<b>(blocks_);
          ArrayRequire(bool(prior), ArrayErrorCode::kLayout);
          const auto source = prior->Handle();
          CheckRootBlock(context, view.template operator()<b, rank>(), source);
          const auto& layout = source.Descriptor();
          for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
            const auto tile = layout.LocalTileId(i);
            const auto lease = source.LocalTile(tile);
            visit.template operator()<b, rank>(tile, lease.View().Storage());
          }
        });
      });
      return;
    }
    const auto& root = *parked_;
    Buffer<T> panel;
    context.Validate([&] {
      std::size_t largest = 0;
      ArrayRequire(&root.files->Context() == &context, ArrayErrorCode::kLayout);
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto& d = view.template operator()<b, rank>().Descriptor();
        const auto spec = root.layout.template Spec<rank>();
        ArrayRequire(
            d.Shape() == spec.shape && d.Distribution() == spec.distribution,
            ArrayErrorCode::kLayout);
        std::size_t count = 0;
        for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
          const auto size = ArrayProduct(d.TileShape(d.LocalTileId(i)));
          count = ArraySizeAdd(count, size);
          largest = std::max(largest, size);
        }
        for (std::size_t axis = 0; axis < spec.shape.size(); ++axis) {
          if (spec.shape[axis]) {
            ArrayRequire(d.Boundaries(axis)[1] ==
                             std::min(spec.tile_shape[axis], spec.shape[axis]),
                         ArrayErrorCode::kLayout);
          }
        }
        ArrayRequire(count == root.layout.memory.counts[b],
                     ArrayErrorCode::kLayout);
      });
      ArrayRequire(ArraySizeAdd(ArrayMultiply(largest, sizeof(T)),
                                kRootTransferBytes) <= limit,
                   ArrayErrorCode::kWorkspace);
      panel = AllocateSolverBuffer<T>(allocator, largest);
    });
    ReadParkedRoot(allocator, limit - panel.Bytes(), [&](const auto& read) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto& d = view.template operator()<b, rank>().Descriptor();
        auto offset = root.layout.memory.offsets[b];
        for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
          const auto tile = d.LocalTileId(i);
          const auto data = panel.Span().first(ArrayProduct(d.TileShape(tile)));
          read(false, offset, data);
          visit.template operator()<b, rank>(tile, data);
          offset += data.size();
        }
      });
    });
  }

  template <std::size_t rank>
  struct PackedArchiveSource {
    GlobalArrayView<const T, 2 * rank> full;
    GlobalArrayView<const T, 2> packed;
    std::span<T> panel;
    WickTileSource<T> source{};
    DistributedWickRemoteScratch<T>* cache = nullptr;

    static void Read(const void* state, std::size_t tile, std::span<T> values) {
      const auto& input = *static_cast<const PackedArchiveSource*>(state);
      input.Expand(tile, values, [&](auto id, auto into) {
        input.source.read(input.source.provider, id, into);
      });
    }

    template <class ReadTile>
    void Expand(std::size_t tile, std::span<T> values,
                const ReadTile& read_tile) const {
      const auto& ambient = full.Descriptor();
      const auto& compact = packed.Descriptor();
      const auto shape = ambient.TileShape(tile);
      ArrayRequire(values.size() == ArrayProduct(shape),
                   ArrayErrorCode::kShape);
      std::ranges::fill(values, T{});
      const WickExcitationLayout<rank> layout(ambient.Shape()[0],
                                              ambient.Shape()[rank]);
      const auto cols = compact.Shape()[1];
      constexpr auto scale = T(1. / ExcitationWeight(rank));
      auto last = compact.TileCount();
      ForEachPauliAllowed(
          ambient.TileOrigin(tile), shape, [&](const auto& at, std::size_t i) {
            const auto [index, sign] = layout.Map(at);
            const auto [id, offset] = PSAElementAddress(
                compact, std::array{index / cols, index % cols});
            if (id != last) {
              auto block = panel.first(ArrayProduct(compact.TileShape(id)));
              if (cache) {
                cache->Read({compact.Identity(), id, false}, block,
                            [&](auto into) { read_tile(id, into); });
              } else {
                read_tile(id, block);
              }
              last = id;
            }
            values[i] = T(sign) * scale * panel[offset];
          });
    }
  };

  template <std::size_t rank>
  struct PackedArchiveBar {
    GlobalArrayView<const T, 2 * rank> full;
    std::span<T> canonical;

    static void Add(const void* pointer, std::size_t tile, std::size_t first,
                    std::span<const T> values) {
      const auto& bar = *static_cast<const PackedArchiveBar*>(pointer);
      const auto& layout = bar.full.Descriptor();
      const WickExcitationLayout<rank> shape(layout.Shape()[0],
                                             layout.Shape()[rank]);
      constexpr auto scale = T(1. / ExcitationWeight(rank));
      ForEachPauliAllowed(
          layout.TileOrigin(tile), layout.TileShape(tile),
          [&](const auto& at, std::size_t index) {
            if (index >= first && index - first < values.size()) {
              const auto value = values[index - first];
              if (value != T{}) {
                const auto [offset, sign] = shape.Map(at);
                bar.canonical[offset] += T(sign) * scale * value;
              }
            }
          });
    }
  };

  template <class Room, class Release, class Checkpoint, class Respond>
  static DistributedCCHierarchyResult RunPackedArchive(
      ScratchSession& scratch, const MoleOwner& owner, BudgetAllocator<>& phase,
      Room&& room, const Fields& fields, const Energies& energies,
      std::array<std::size_t, 2> width, const CCSDOptions& options,
      EinsumExecutionPolicy execution, const Checkpoint& checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build,
      Release&& release, bool response, bool force_basis, Respond&& respond) {
    auto& context = scratch.Context();
    const auto a = phase.GetAllocator();
    const StateLayout layout{energies[0].size(), energies[1].size(), width, {}};
    typename Plan::Seeds views;
    const auto layouts = [&](const StateLayout& shape) {
      return [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::tuple{GlobalArray<T, 2 * Provider::kRanks[b]>::Layout(
            context, a, shape.template Spec<Provider::kRanks[b]>(), room())...};
      }(std::make_index_sequence<kBlocks>{});
    };
    const auto models = layouts(layout);
    const auto file_width = CCSDMOTileWidth(layout.no);
    // The checkpoint digest is partitioned by storage tile, independently of
    // the compute decomposition chosen for the current communicator.
    const auto with_file_layout = [&](std::size_t tile, const auto& use) {
      if (width == std::array{tile, tile}) {
        return use(models);
      }
      auto physical = layout;
      physical.width = {tile, tile};
      return use(layouts(physical));
    };
    std::array<GlobalArraySpec<2>, kBlocks> packed_specs;
    std::size_t panel_elements = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto model = std::get<b>(models).Handle();
      if (model.Size()) {
        std::get<b>(views) = model;
        const WickExcitationLayout<rank> shape(layout.no, layout.nv);
        const auto& packed = shape.PackedShape();
        packed_specs[b] = {packed, width};
        panel_elements = std::max(panel_elements,
                                  ArrayMultiply(std::min(width[0], packed[0]),
                                                std::min(width[1], packed[1])));
      } else {
        packed_specs[b] = {{0, 0}, width};
      }
    });
    const auto specs = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::tuple{packed_specs[b]...};
    }(std::make_index_sequence<kBlocks>{});
    Buffer<T> panel;
    context.Validate(
        [&] { panel = AllocateSolverBuffer<T>(a, panel_elements); });
    std::array<std::optional<GlobalArray<T, 2>>, kBlocks> residual;
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      if (std::get<b>(views).IsBound()) {
        residual[b].emplace(context, a, packed_specs[b], room());
      }
    });
    const auto for_residual = [&](const auto& visit) {
      for (auto& block : residual) {
        if (block) {
          visit(block->Handle());
        }
      }
    };
    const auto open = [&] {
      if (context.Size() > 1) {
        for_residual([](auto view) { view.OpenRemoteAccess(); });
      }
    };
    const auto close = [&] {
      for_residual([](auto view) {
        if (view.Descriptor().RemoteAccessOpen()) {
          view.CloseRemoteAccess();
        }
      });
    };
    DistributedCCHierarchyResult result;
    result.report_.occupied = layout.no;
    result.report_.virtuals = layout.nv;
    using Binding = std::variant<GlobalArrayView<const T, 2>>;
    const auto with_sources = [&](const auto& packed_view, auto sources,
                                  const auto& action) {
      auto readers = [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::tuple{PackedArchiveSource<Provider::kRanks[b]>{
            std::get<b>(views), packed_view(b), panel.Span(), sources[b]}...};
      }(std::make_index_sequence<kBlocks>{});
      std::array<WickTileSource<T>, kBlocks> bindings{};
      std::size_t count = 0;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto model = std::get<b>(views);
        if (model.IsBound()) {
          bindings[count++] = {20 + b, model.Descriptor().Identity(),
                               &std::get<b>(readers),
                               &PackedArchiveSource<rank>::Read};
        }
      });
      action(readers, std::span(bindings).first(count));
    };
    bool response_valid = !response;
    RunArchivedCC<T>(
        scratch, owner, phase, room, "gcc_packed",
        std::array<Binding, kBlocks>{}, specs, 0, options, result.report_,
        [&](const auto&, const auto& store) {
          if (checkpoint.restart_path.empty()) {
            return;
          }
          try {
            open();
            const auto restore = [&](const auto& file_models) {
              BudgetAllocator budget(a, room());
              return ReadArchivedCheckpoint(
                  context, budget, checkpoint, reference, build,
                  phase.ReservedBytes(), result.report_, file_models,
                  [&](std::size_t slot, std::size_t id,
                      std::span<const T> values) {
                    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                      if (slot == b) {
                        const auto model = std::get<b>(file_models).Handle();
                        if (kPSACanonicalTile(model, id)) {
                          const NDArray<const T, 2 * rank> tile(
                              values, model.Descriptor().TileShape(id));
                          PublishPSACanonicalTile<rank>(
                              model, id, tile.AsDynamic(),
                              residual[b]->Handle(), T(ExcitationWeight(rank)));
                        }
                      }
                    });
                  });
            };
            bool valid = with_file_layout(file_width, restore);
            if (!valid && file_width == 4) {
              // Early packed checkpoints kept the balanced width in the hash.
              valid = with_file_layout(3, restore);
            }
            context.Require(valid, ArrayErrorCode::kLayout);
            close();
          } catch (...) {
            close();
            throw;
          }
          CollectivePhase(context, [&] {
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              if (const auto& block = residual[b]) {
                const auto view = block->Handle();
                const auto& descriptor = view.Descriptor();
                for (std::size_t i = 0; i < descriptor.LocalTileCount(); ++i) {
                  const auto id = descriptor.LocalTileId(i);
                  const auto tile = view.LocalTile(id);
                  store(b, id, tile.View().Storage());
                }
              }
            });
          });
        },
        [&](const auto& packed_inputs,
            std::span<const WickTileSource<T>> sources, const auto& packed,
            const auto& iterate) {
          with_sources(
              [&](std::size_t b) {
                return std::get<GlobalArrayView<const T, 2>>(packed_inputs[b]);
              },
              sources,
              [&](auto& readers, auto bindings) {
                Plan equations(context, a, Plan::Bind(fields, views), room(),
                               execution, bindings);
                Buffer<double> gaps;
                context.Validate([&] {
                  gaps = AllocateSolverBuffer<double>(a, panel_elements);
                });
                const auto evaluate = [&](const auto& emit, auto* shared) {
                  std::apply(
                      [&](auto&... reader) { ((reader.cache = shared), ...); },
                      readers);
                  T energy{};
                  try {
                    open();
                    energy = equations.ValueResidualTiles(
                        views,
                        [&]<std::size_t b, std::size_t rank>(std::size_t id,
                                                             auto values) {
                          PublishPSACanonicalTile<rank>(
                              std::get<b>(views), id, values,
                              residual[b]->Handle(), T(ExcitationWeight(rank)));
                        },
                        kPSACanonicalTile);
                    close();
                  } catch (...) {
                    close();
                    throw;
                  }
                  CollectivePhase(context, [&] {
                    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                      if (!residual[b]) {
                        return;
                      }
                      const WickExcitationLayout<rank> excitation(layout.no,
                                                                  layout.nv);
                      const auto body = residual[b]->Handle().AsConst();
                      const auto& desc = body.Descriptor();
                      const auto cols = desc.Shape()[1];
                      for (std::size_t t = 0; t < desc.LocalTileCount(); ++t) {
                        const auto id = desc.LocalTileId(t);
                        const auto origin = desc.TileOrigin(id);
                        const auto lease = body.LocalTile(id);
                        const auto tile = lease.View();
                        auto gaps_tile = gaps.Span().first(tile.Size());
                        for (std::size_t i = 0; i < gaps_tile.size(); ++i) {
                          const auto at =
                              PSATileCoordinate(origin, tile.shape(), i);
                          const auto tuple =
                              excitation.Coordinates(at[0] * cols + at[1]);
                          double gap = 0.;
                          for (std::size_t k = 0; k < rank; ++k) {
                            gap += energies[1][tuple[rank + k]] -
                                   energies[0][tuple[k]];
                          }
                          gaps_tile[i] = gap;
                        }
                        emit(std::get<b>(packed).Handle(), b, id, tile,
                             gaps_tile);
                      }
                    });
                  });
                  return energy;
                };
                iterate(
                    evaluate, nullptr,
                    [&](std::size_t bytes) {
                      equations.PrepareResidualReuse(
                          views, bytes / 2, kPSACanonicalTile,
                          [](const auto& at) {
                            return PSACanonicalCoordinate<
                                std::tuple_size_v<
                                    std::remove_cvref_t<decltype(at)>> /
                                2>(at);
                          });
                      equations.PrepareRemotePanelCache(
                          std::min(bytes / 4, 32UZ << 20), 0);
                    },
                    64);
              });
        },
        nullptr, response,
        [&](const auto& packed_inputs, auto sources, ScratchSession& files) {
          for (auto& block : residual) {
            block.reset();
          }
          using Cache = DistributedWickRemoteScratch<T>;
          Buffer<typename Cache::Key> keys;
          Buffer<T> values;
          context.Validate([&] {
            const auto bytes =
                ArraySizeAdd(sizeof(typename Cache::Key),
                             ArrayMultiply(panel_elements, sizeof(T)));
            const auto slots = std::min(256UZ, room() / 16 / bytes);
            keys = AllocateSolverBuffer<typename Cache::Key>(a, slots);
            values = AllocateSolverBuffer<T>(
                a, ArrayMultiply(slots, panel_elements));
          });
          Cache cache(context, keys.Span(), values.Span(), panel_elements);
          with_sources(
              [&](std::size_t b) {
                return std::get<GlobalArrayView<const T, 2>>(packed_inputs[b]);
              },
              sources,
              [&](auto& readers, auto bindings) {
                std::apply(
                    [&](auto&... entry) { ((entry.cache = &cache), ...); },
                    readers);
                std::array<GlobalArrayView<const T, 2>, kBlocks> packed_layouts;
                for (std::size_t b = 0; b < kBlocks; ++b) {
                  packed_layouts[b] =
                      std::get<GlobalArrayView<const T, 2>>(packed_inputs[b]);
                }
                const ArchivedAdjoint archive{
                    views,
                    bindings,
                    files,
                    owner,
                    force_basis,
                    &energies,
                    &result.report_.adjoint_highest_rank_norm,
                    packed_layouts,
                    sources,
                    panel.Span()};
                response_valid = respond(result, archive);
              });
        },
        [&](const auto& packed, const auto& read) {
          for (auto& block : residual) {
            block.reset();
          }
          release();
          if (!response_valid) {
            return;
          }
          using Cache = DistributedWickRemoteScratch<T>;
          Buffer<typename Cache::Key> keys;
          Buffer<T> data;
          context.Validate([&] {
            const auto slot_bytes =
                ArraySizeAdd(sizeof(typename Cache::Key),
                             ArrayMultiply(panel_elements, sizeof(T)));
            const auto slots = std::min(256UZ, room() / 16 / slot_bytes);
            keys = AllocateSolverBuffer<typename Cache::Key>(a, slots);
            data = AllocateSolverBuffer<T>(
                a, ArrayMultiply(slots, panel_elements));
          });
          Cache cache(context, keys.Span(), data.Span(), panel_elements);
          with_file_layout(file_width, [&](const auto& file_models) {
            BudgetAllocator budget(a, room());
            WriteArchivedCheckpoint(
                context, budget, checkpoint, reference, build,
                phase.ReservedBytes(), result.report_, file_models,
                [&](std::size_t slot, std::size_t id, std::span<T> values) {
                  Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
                    if (slot == b) {
                      const PackedArchiveSource<rank> reader{
                          std::get<b>(file_models).Handle(),
                          std::get<b>(packed).Handle(),
                          panel.Span(),
                          {},
                          &cache};
                      reader.Expand(id, values, [&](auto tile, auto into) {
                        read(b, tile, into);
                      });
                    }
                  });
                });
          });
        },
        std::nullopt, true);
    result.report_.controlled_peak_upper_bound_bytes = phase.Stats().peak_bytes;
    result.report_.archived_amplitudes = true;
    return result;
  }

  template <class Room, class Release, class Checkpoint, class Respond>
  static DistributedCCHierarchyResult RunArchived(
      ScratchSession& scratch, const MoleOwner& owner, BudgetAllocator<>& phase,
      Room&& room, const Fields& fields, const Energies& energies,
      std::array<std::size_t, 2> width, const CCSDOptions& options,
      EinsumExecutionPolicy execution, const SpinLabels& spins,
      const Checkpoint* checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build,
      const DistributedCCHierarchyResult* seed, Release&& release,
      bool response, bool materialize, bool force_basis,
      const CCArchivedRootTarget* target, Respond&& respond) {
    if constexpr (kBlocks >= 5 && !std::is_arithmetic_v<T>) {
      if (spins[0].empty() && spins[1].empty() && !seed && !target &&
          checkpoint && checkpoint->streamed && checkpoint->writer) {
        return RunPackedArchive(scratch, owner, phase, room, fields, energies,
                                width, options, execution, *checkpoint,
                                reference, build, release, response,
                                force_basis, respond);
      }
    }
    auto& context = scratch.Context();
    StateLayout layout{};
    context.Validate([&] {
      layout =
          QueryState(context, energies[0].size(), energies[1].size(), width);
    });
    const auto specs = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::tuple{layout.template Spec<Provider::kRanks[b]>()...};
    }(std::make_index_sequence<kBlocks>{});
    DistributedCCHierarchyResult result;
    const bool collinear = !spins[0].empty() || !spins[1].empty();
    context.Validate([&] {
      ArrayRequire(!collinear || (spins[0].size() == energies[0].size() &&
                                  spins[1].size() == energies[1].size()),
                   ArrayErrorCode::kLayout);
    });
    result.RetainSpinLabels(context, owner.GetAllocator(), spins, room());
    result.report_.occupied = layout.no;
    result.report_.virtuals = layout.nv;
    std::size_t return_peak = 0, response_bytes = result.spin_labels_.Bytes();
    bool response_valid = !response;
    RunArchivedCC<T>(
        scratch, owner, phase, room, "gccsdt", Plan::Bind(fields, {}), specs,
        20, options, result.report_,
        [&](const auto& models, const auto& store) {
          if (checkpoint && !checkpoint->restart_path.empty()) {
            BudgetAllocator budget(phase.GetAllocator(), room());
            context.Require(
                ReadArchivedCheckpoint(context, budget, *checkpoint, reference,
                                       build, phase.ReservedBytes(),
                                       result.report_, models, store),
                ArrayErrorCode::kLayout);
          }
          if (seed) {
            context.Require(std::ranges::equal(result.spin_labels_.Span(),
                                               seed->spin_labels_.Span()),
                            ArrayErrorCode::kLayout);
            if (seed->parked_) {
              result.report_.external_payload_bytes = std::max(
                  result.report_.external_payload_bytes,
                  ArraySizeAdd(phase.ReservedBytes(), kRootCacheBytes));
            }
            seed->VisitRootTiles(
                context, phase.GetAllocator(), room(),
                [&]<std::size_t b, std::size_t>() {
                  return std::get<b>(models).Handle();
                },
                [&]<std::size_t b, std::size_t>(std::size_t tile,
                                                std::span<const T> values) {
                  store(b, tile, values);
                });
          }
        },
        [&](auto inputs, auto sources, const auto& models, auto iterate) {
          std::array<WickTileSource<T>, kBlocks> active{};
          std::size_t count = 0;
          Plan::ForBlocks([&]<std::size_t b, std::size_t> {
            if (std::get<b>(models).Handle().Size()) {
              active[count++] = sources[b];
            } else {
              inputs[20 + b] = {};
            }
          });
          Plan plan(context, phase.GetAllocator(), inputs, room(), execution,
                    std::span(active).first(count));
          iterate(*std::get<0>(plan.plans_), [&](const auto& emit) {
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              if (auto& recipe = std::get<b + 1>(plan.plans_)) {
                emit(*recipe, std::get<b>(models).Handle(), b);
              }
            });
          });
        },
        [&](std::size_t, const auto& index) -> std::optional<double> {
          constexpr auto rank =
              std::tuple_size_v<std::remove_cvref_t<decltype(index)>> / 2;
          double gap = 0.;
          int spin = 0;
          for (std::size_t i = 0; i < rank; ++i) {
            gap += energies[1][index[rank + i]] - energies[0][index[i]];
            if (collinear) {
              spin += int(spins[1][index[rank + i]]) - int(spins[0][index[i]]);
            }
            for (std::size_t j = 0; j < i; ++j) {
              if (index[i] == index[j] || index[rank + i] == index[rank + j]) {
                return std::nullopt;
              }
            }
          }
          if (spin) {
            return std::nullopt;
          }
          return gap;
        },
        response,
        [&](const auto& inputs, std::span<const WickTileSource<T>> sources,
            ScratchSession& files) {
          ArchivedAdjoint archive{{}, {}, files, owner, force_basis};
          std::array<WickTileSource<T>, kBlocks> active{};
          std::size_t count = 0;
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            const auto view =
                std::get<GlobalArrayView<const T, 2 * rank>>(inputs[20 + b]);
            std::get<b>(archive.layouts) = view;
            if (view.Size()) {
              active[count++] = sources[b];
            }
          });
          archive.sources = std::span(active).first(count);
          response_valid = respond(result, archive);
          response_bytes = result.LocalBytes();
        },
        [&](const auto& models, const auto& read) {
          release();
          if (!response_valid) {
            return;
          }
          if (checkpoint) {
            BudgetAllocator budget(phase.GetAllocator(), room());
            WriteArchivedCheckpoint(context, budget, *checkpoint, reference,
                                    build, phase.ReservedBytes(),
                                    result.report_, models, read);
            return;
          }
          if (target) {
            Buffer<T> panel;
            context.Validate([&] {
              ArrayRequire(result.left_ready_ &&
                               result.left_.Size() == layout.memory.elements,
                           ArrayErrorCode::kLayout);
              std::size_t largest = 0;
              Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                const auto& d = std::get<b>(models).Descriptor();
                for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
                  largest = std::max(
                      largest, ArrayProduct(d.TileShape(d.LocalTileId(i))));
                }
              });
              ArrayRequire(ArraySizeAdd(ArrayMultiply(largest, sizeof(T)),
                                        kRootTransferBytes) <= room(),
                           ArrayErrorCode::kWorkspace);
              panel = AllocateSolverBuffer<T>(phase.GetAllocator(), largest);
            });
            result.report_.external_payload_bytes =
                std::max(result.report_.external_payload_bytes,
                         ArraySizeAdd(phase.ReservedBytes(), kRootCacheBytes));
            result.WriteParkedRoot(
                *target, owner, layout, phase.GetAllocator(), room(),
                [&](const auto& store) {
                  Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                    const auto& d = std::get<b>(models).Descriptor();
                    auto offset = layout.memory.offsets[b];
                    for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
                      const auto id = d.LocalTileId(i);
                      auto out =
                          panel.Span().first(ArrayProduct(d.TileShape(id)));
                      read(b, id, out);
                      store(false, offset, out);
                      offset += out.size();
                    }
                  });
                  store(true, 0, result.left_.Span());
                });
            return;
          }
          if (!materialize) {
            return;
          }
          AllocateBank(context, owner.GetAllocator(), layout, room(),
                       result.state_, result.blocks_);
          CollectivePhase(context, [&] {
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              const auto view = std::get<b>(result.blocks_)->Handle();
              const auto& desc = view.Descriptor();
              for (std::size_t i = 0; i < desc.LocalTileCount(); ++i) {
                const auto id = desc.LocalTileId(i);
                const auto lease = view.WriteLocalTile(id);
                read(b, id, lease.View().Storage());
              }
            });
          });
          return_peak =
              ArraySizeAdd(result.LocalBytes(), phase.Stats().live_bytes);
        });
    result.report_.controlled_peak_upper_bound_bytes = std::max(
        return_peak, ArraySizeAdd(response_bytes, phase.Stats().peak_bytes));
    result.report_.archived_amplitudes = true;
    return result;
  }
#endif
  void PrepareLeft(ExecutionContext& context, Allocator allocator,
                   std::size_t limit) {
    StateLayout layout = [&] {
      std::optional<StateLayout> prepared;
      context.Validate([&] {
        const auto& singles = std::get<0>(blocks_)->Handle().Descriptor();
        prepared.emplace(
            QueryState(context, singles.Shape()[0], singles.Shape()[1],
                       {singles.Boundaries(0)[1], singles.Boundaries(1)[1]}));
        ArrayRequire(prepared->memory.elements == state_.Size(),
                     ArrayErrorCode::kLayout);
      });
      return *prepared;
    }();
    AllocateBank(context, allocator, layout, limit, left_, left_blocks_);
  }

  static void SolvePackedRoot(ExecutionContext& context, const Fields& fields,
                              const Energies& energies,
                              const StateLayout& storage,
                              const CCSDOptions& options,
                              EinsumExecutionPolicy execution,
                              BudgetAllocator<>& phase,
                              DistributedCCHierarchyResult& result) {
    using Space = GlobalArraySolverSpace<T, double>;
    const auto a = phase.GetAllocator();
    using PackedBank = std::array<std::optional<GlobalArray<T, 2>>, kBlocks>;
    std::array<GlobalArraySpec<2>, kBlocks> specs;
    TensorMemoryPlan<T, kBlocks> memory;
    std::size_t payload = 0, panel_size = 0;
    std::array<double, kBlocks> weights{};
    context.Validate([&] {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const WickExcitationLayout<rank> layout(storage.no, storage.nv);
        specs[b] = {layout.PackedShape(), storage.width};
        const auto query = GlobalArray<T, 2>::Query(context, specs[b]);
        memory.Add(std::array{query.elements}, query.alignment);
        payload = ArraySizeAdd(payload, query.elements);
        panel_size = std::max(
            panel_size,
            ArrayMultiply(std::min(specs[b].shape[0], specs[b].tile_shape[0]),
                          std::min(specs[b].shape[1], specs[b].tile_shape[1])));
        // There are (rank!)^2 signed copies in the ambient residual norm.
        weights[b] = ExcitationWeight(rank);
      });
    });
    Buffer<T> q, r, panel;
    Buffer<double> gaps;
    context.Validate([&] {
      auto amplitudes = memory.Allocate(a);
      ArrayRequire(bool(amplitudes), ArrayErrorCode::kWorkspace);
      q = std::move(amplitudes).Value();
      auto residual = memory.Allocate(a);
      ArrayRequire(bool(residual), ArrayErrorCode::kWorkspace);
      r = std::move(residual).Value();
      panel = AllocateSolverBuffer<T>(a, panel_size);
      gaps = AllocateSolverBuffer<double>(a, memory.elements);
      std::ranges::fill(gaps.Span(), 1.);
    });
    PackedBank amplitudes, residuals;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      amplitudes[b].emplace(context, a, specs[b], memory.Bind(q.Span(), b));
      residuals[b].emplace(context, a, specs[b], memory.Bind(r.Span(), b));
    }
    const auto space = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return Space::Prepare(context, memory.elements - payload,
                            amplitudes[b]->Handle().AsConst()...);
    }(std::make_index_sequence<kBlocks>{});
    struct SignedCopy {
      std::size_t tile, source, target;
      int sign;
    };
    std::array<Buffer<SignedCopy>, kBlocks> expansion;
    context.Validate([&] {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        const auto full = result.template Amplitudes<rank>();
        if (!full.IsBound()) {
          return;
        }
        const WickExcitationLayout<rank> layout(storage.no, storage.nv);
        const auto& packed = amplitudes[b]->Descriptor();
        const auto cols = packed.Shape()[1];
        auto denominator =
            gaps.Span().subspan(memory.offsets[b], memory.counts[b]);
        std::size_t base = 0;
        for (std::size_t i = 0; i < packed.LocalTileCount(); ++i) {
          const auto tile = packed.LocalTileId(i);
          const auto origin = packed.TileOrigin(tile);
          const auto shape = packed.TileShape(tile);
          const auto count = ArrayProduct(shape);
          for (std::size_t j = 0; j < count; ++j) {
            const auto at = PSATileCoordinate(origin, shape, j);
            const auto indices = layout.Coordinates(at[0] * cols + at[1]);
            double gap = 0.;
            for (std::size_t k = 0; k < rank; ++k) {
              gap += energies[1][indices[rank + k]] - energies[0][indices[k]];
            }
            ArrayRequire(std::isfinite(gap) && gap != 0.,
                         ArrayErrorCode::kNumeric);
            denominator[base + j] = gap;
          }
          base += count;
        }
        const auto& dst = full.Descriptor();
        const auto visit = [&](const auto& emit) {
          std::size_t base = 0;
          for (std::size_t t = 0; t < dst.LocalTileCount(); ++t) {
            const auto id = dst.LocalTileId(t);
            const auto shape = dst.TileShape(id);
            const auto origin = dst.TileOrigin(id);
            ForEachPauliAllowed(origin, shape,
                                [&](const auto& indices, std::size_t offset) {
                                  emit(indices, base + offset);
                                });
            base += ArrayProduct(shape);
          }
        };
        std::size_t count = 0;
        visit([&](const auto&, std::size_t) { ++count; });
        expansion[b] = AllocateSolverBuffer<SignedCopy>(a, count);
        count = 0;
        visit([&](const auto& indices, std::size_t target) {
          const auto [at, sign] = layout.Map(indices);
          const auto [tile, offset] =
              PSAElementAddress(packed, std::array{at / cols, at % cols});
          expansion[b].Span()[count++] = {tile, offset, target, sign};
        });
        std::ranges::sort(expansion[b].Span(), {}, &SignedCopy::tile);
      });
    });
    const auto models = result.States();
    Plan equations(context, a, Plan::Bind(fields, models),
                   phase.AvailableBytes(), execution);
    std::optional<MixingWorkspacePlan<Space, Space>> mixing_plan;
    context.Validate([&] {
      mixing_plan.emplace(
          DIISWorkspace(space, space, options.mixing, phase.AvailableBytes()));
    });
    Buffer<std::byte> history;
    context.Validate([&] {
      auto bytes = mixing_plan->Allocate(a);
      ArrayRequire(bool(bytes), ArrayErrorCode::kWorkspace);
      history = std::move(bytes).Value();
    });
    MixingWorkspace mixing(*mixing_plan, space, space, history.Span());
    context.Validate([&] {
      equations.PrepareResidualReuse(
          models, phase.AvailableBytes(), kPSACanonicalTile,
          [](const auto& at) {
            return PSACanonicalCoordinate<
                std::tuple_size_v<std::remove_cvref_t<decltype(at)>> / 2>(at);
          });
    });
    const auto visit_views = [&](const auto& f) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (std::get<b>(models).IsBound()) {
          f(amplitudes[b]->Handle());
          f(residuals[b]->Handle());
          f(std::get<b>(models));
        }
      });
    };
    const auto close = [&] {
      visit_views([](auto view) {
        if (view.Descriptor().RemoteAccessOpen()) {
          view.CloseRemoteAccess();
        }
      });
    };
    try {
      if (context.Size() > 1) {
        visit_views([](auto view) { view.OpenRemoteAccess(); });
      }
      const auto allocations = phase.Stats().allocations;
      CCSDIterateInto<T>(
          q.Span(), r.Span(), gaps.Span(), options, options.mixing, mixing,
          result.report_, [&] {
            Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
              const auto full = std::get<b>(models);
              if (!full.IsBound()) {
                return;
              }
              const auto source = amplitudes[b]->Handle().AsConst();
              const auto& descriptor = source.Descriptor();
              if (context.Size() > 1) {
                source.PublishLocalWrites();
              }
              context.Validate([&] {
                auto target = storage.memory.Bind(result.state_.Span(), b);
                auto current = descriptor.TileCount();
                const auto scale = T(1. / weights[b]);
                for (const auto& copy : expansion[b].Span()) {
                  if (current != copy.tile) {
                    current = copy.tile;
                    source.ReadTileInto(current,
                                        panel.Span().first(ArrayProduct(
                                            descriptor.TileShape(current))));
                  }
                  target[copy.target] =
                      T(copy.sign) * scale * panel.Span()[copy.source];
                }
              });
              if (context.Size() > 1) {
                full.PublishLocalWrites();
              }
            });
            const auto energy = equations.ValueResidualTiles(
                models,
                [&]<std::size_t b, std::size_t rank>(std::size_t id,
                                                     auto values) {
                  PublishPSACanonicalTile<rank>(std::get<b>(models), id, values,
                                                residuals[b]->Handle(),
                                                T(weights[b]));
                },
                kPSACanonicalTile);
            if (context.Size() > 1) {
              for (auto& block : residuals) {
                const auto view = block->Handle();
                if (view.Descriptor().RemoteAccessOpen()) {
                  view.Sync();
                }
              }
            }
            return energy;
          });
      result.report_.hot_controlled_allocations =
          phase.Stats().allocations - allocations;
      context.Require(!result.report_.hot_controlled_allocations,
                      ArrayErrorCode::kWorkspace);
    } catch (...) {
      close();
      throw;
    }
    close();
    result.report_.streamed_residual = true;
  }

  template <class Restore>
  static DistributedCCHierarchyResult RunImpl(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const Energies& energies, const CCSDOptions& options,
      std::size_t byte_limit, EinsumExecutionPolicy execution,
      const SpinLabels& spins, Restore&& restore) {
    const auto limit = std::min(byte_limit, context.MemoryLimit());
    const auto no = energies[0].size(), nv = energies[1].size();
    const bool collinear = !spins[0].empty() || !spins[1].empty();
    std::array<std::size_t, 2> width{};
    StateLayout storage{};
    DistributedCCHierarchyResult result;
    context.Validate([&] {
      options.Validate();
      ArrayRequire(
          SolverThreads(options.mixing.execution) <= context.ThreadLimit(),
          ArrayErrorCode::kThread);
      for (std::size_t s = 0; s < 2; ++s) {
        const auto& axis = energies[s];
        ArrayRequire(std::ranges::all_of(
                         axis, [](double x) { return std::isfinite(x); }) &&
                         (!collinear || spins[s].size() == axis.size()) &&
                         std::ranges::all_of(
                             spins[s], [](auto spin) { return spin <= 1; }),
                     ArrayErrorCode::kNumeric);
        const auto view = std::get<GlobalArrayView<const T, 2>>(fields[3 * s]);
        const auto edges = view.Descriptor().Boundaries(0);
        ArrayRequire(view.shape()[0] == axis.size(), ArrayErrorCode::kShape);
        width[s] = edges.size() > 1 ? edges[1] : 1;
      }
      storage = QueryState(context, no, nv, width);
    });
    context.MatchWords(std::array<std::uint64_t, 15>{
        0x4343484945524152ULL, no, nv, collinear, options.max_iterations,
        std::bit_cast<std::uint64_t>(options.energy_tolerance),
        std::bit_cast<std::uint64_t>(options.residual_tolerance),
        options.mixing.history, options.mixing.minimum_history,
        std::bit_cast<std::uint64_t>(options.mixing.damping),
        std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
        std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit),
        options.mixing.profile, as<std::uint64_t>(execution.max_threads),
        std::to_underlying(execution.threading)});
    std::uint64_t spectrum = 14695981039346656037ULL;
    for (std::size_t s = 0; s < 2; ++s) {
      for (const auto x : energies[s]) {
        spectrum =
            (spectrum ^ std::bit_cast<std::uint64_t>(x)) * 1099511628211ULL;
      }
      for (const auto x : spins[s]) {
        spectrum = (spectrum ^ x) * 1099511628211ULL;
      }
    }
    context.MatchWords(std::array{spectrum});
    result.RetainSpinLabels(context, allocator, spins, limit);
    AllocateBank(context, allocator, storage,
                 limit - result.spin_labels_.Bytes(), result.state_,
                 result.blocks_);
    const auto& layout = storage.memory;
    const auto result_bytes =
        ArraySizeAdd(storage.Bytes(), result.spin_labels_.Bytes());
    BudgetAllocator phase(allocator, limit - result_bytes);
    if constexpr (!std::same_as<Restore, std::nullptr_t>) {
      restore(result, phase);
    }
    if constexpr (kBlocks >= 5 && !std::is_arithmetic_v<T> &&
                  std::same_as<Restore, std::nullptr_t>) {
      if (!collinear) {
        result.report_.occupied = no;
        result.report_.virtuals = nv;
        SolvePackedRoot(context, fields, energies, storage, options, execution,
                        phase, result);
        result.report_.controlled_peak_upper_bound_bytes =
            ArraySizeAdd(result_bytes, phase.Stats().peak_bytes);
        return result;
      }
    }
    const auto local = phase.GetAllocator();
    Buffer<T> residual, candidate;
    Buffer<double> gaps;
    context.Validate([&] {
      auto values = layout.Allocate(local);
      ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
      residual = std::move(values).Value();
      candidate = AllocateSolverBuffer<T>(local, layout.elements);
      gaps = AllocateSolverBuffer<double>(local, layout.elements);
      std::ranges::fill(gaps.Span(), 1.);
    });
    decltype(result.blocks_) work;
    typename Plan::Residuals outputs;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      auto& block = std::get<b>(work).emplace(context, local,
                                              storage.template Spec<rank>(),
                                              layout.Bind(residual.Span(), b));
      if (rank <= std::min(no, nv)) {
        std::get<b>(outputs) = block.Handle();
      }
    });
    using Space = GlobalArraySolverSpace<T, double>;
    const auto space = std::apply(
        [&](const auto&... block) {
          return Space::Prepare(context, layout.elements - storage.payload,
                                block->Handle()...);
        },
        std::as_const(result.blocks_));
    Plan plan(context, local, Plan::Bind(fields, result.States()),
              phase.AvailableBytes(), execution);
    const auto mixing_plan = [&] {
      std::optional<MixingWorkspacePlan<Space, Space>> prepared;
      context.Validate([&] {
        prepared.emplace(DIISWorkspace(space, space, options.mixing,
                                       phase.AvailableBytes()));
      });
      return std::move(*prepared);
    }();
    Buffer<std::byte> history;
    context.Validate([&] {
      auto buffer = mixing_plan.Allocate(local);
      ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
      history = std::move(buffer).Value();
    });
    MixingWorkspace mixing(mixing_plan, space, space, history.Span());

    // Gap zero is reserved for forbidden coordinates and padding. A valid
    // excitation with a zero gap is a failed preconditioner admission.
    const auto visit = [&]<std::size_t rank>(GlobalArrayView<T, rank> dst,
                                             auto&& operation) {
      const auto& descriptor = dst.Descriptor();
      std::size_t offset = 0;
      for (std::size_t tile = 0; tile < descriptor.LocalTileCount(); ++tile) {
        const auto id = descriptor.LocalTileId(tile);
        const auto lease = dst.WriteLocalTile(id);
        const auto values = lease.View();
        const auto origin = descriptor.TileOrigin(id);
        for (std::size_t k = 0; k < values.Size(); ++k) {
          auto index = origin;
          auto rest = k;
          for (std::size_t d = rank; d-- > 0;) {
            index[d] += rest % values.shape()[d];
            rest /= values.shape()[d];
          }
          operation(index, offset + k);
        }
        offset += values.Size();
      }
    };
    context.Validate([&] {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        auto denominator =
            gaps.Span().subspan(layout.offsets[b], layout.counts[b]);
        visit(std::get<b>(work)->Handle(), [&](const auto& index,
                                               std::size_t k) {
          double gap = 0.;
          int spin = 0;
          bool allowed = true;
          for (std::size_t i = 0; i < rank; ++i) {
            gap += energies[1][index[rank + i]] - energies[0][index[i]];
            if (collinear) {
              spin += int(spins[1][index[rank + i]]) - int(spins[0][index[i]]);
            }
            for (std::size_t j = 0; j < i; ++j) {
              allowed &=
                  index[i] != index[j] && index[rank + i] != index[rank + j];
            }
          }
          if (allowed && !spin) {
            ArrayRequire(std::isfinite(gap) && gap != 0,
                         ArrayErrorCode::kNumeric);
            denominator[k] = gap;
          } else {
            denominator[k] = 0.;
          }
        });
      });
    });
    // Keep forbidden residuals zero while the solver receives nonzero gaps.
    Buffer<std::uint8_t> forbidden;
    context.Validate([&] {
      forbidden = AllocateSolverBuffer<std::uint8_t>(local, layout.elements);
      for (std::size_t i = 0; i < gaps.Size(); ++i) {
        forbidden.Span()[i] = gaps.Span()[i] == 0;
        if (forbidden.Span()[i]) {
          gaps.Span()[i] = 1.;
        }
      }
    });
    result.report_.occupied = no;
    result.report_.virtuals = nv;
    const auto q = result.States();
    const auto for_states = [&](auto action) {
      std::apply(
          [&](auto... views) {
            const auto apply = [&](auto view) {
              if (view.IsBound()) {
                action(view);
              }
            };
            (apply(views), ...);
          },
          q);
    };
    const auto close = [&] {
      for_states([](auto view) {
        if (view.Descriptor().RemoteAccessOpen()) {
          view.CloseRemoteAccess();
        }
      });
    };
    if (context.NodeSize() < context.Size()) {
      context.Validate(
          [&] { plan.PrepareRemotePanelCache(phase.AvailableBytes()); });
    }
    try {
      if (context.Size() > 1) {
        for_states([](auto view) { view.OpenRemoteAccess(); });
      }
      const auto allocations = phase.Stats().allocations;
      CCSDIterateInto<T>(result.state_.Span(), residual.Span(),
                         candidate.Span(), gaps.Span(), options, options.mixing,
                         mixing, result.report_, [&] {
                           if (context.Size() > 1) {
                             for_states([](auto view) { view.Sync(); });
                           }
                           const auto energy = plan.ValueResidualInto(outputs);
                           for (std::size_t i = 0; i < forbidden.Size(); ++i) {
                             if (forbidden.Span()[i]) {
                               residual.Span()[i] = T{};
                             }
                           }
                           return energy;
                         });
      result.report_.hot_controlled_allocations =
          phase.Stats().allocations - allocations;
      context.Require(!result.report_.hot_controlled_allocations,
                      ArrayErrorCode::kWorkspace);
    } catch (...) {
      close();
      throw;
    }
    close();
    result.report_.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(result_bytes, phase.Stats().peak_bytes);
    return result;
  }

  void CheckRootLayout(ExecutionContext& context,
                       const DistributedCCHierarchyResult& previous) const {
    ArrayRequire(
        std::ranges::equal(spin_labels_.Span(), previous.spin_labels_.Span()),
        ArrayErrorCode::kLayout);
    ArrayRequire(state_.Size() == previous.state_.Size(),
                 ArrayErrorCode::kShape);
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      const auto& block = std::get<b>(blocks_);
      const auto& prior = std::get<b>(previous.blocks_);
      ArrayRequire(bool(block) && bool(prior), ArrayErrorCode::kLayout);
      CheckRootBlock(context, block->Handle(), prior->Handle());
    });
  }
  template <std::size_t rank>
  static void CheckRootBlock(ExecutionContext& context,
                             GlobalArrayView<const T, rank> current,
                             GlobalArrayView<const T, rank> previous) {
    ArrayRequire(&current.Descriptor().Context() == &context &&
                     &previous.Descriptor().Context() == &context,
                 ArrayErrorCode::kLayout);
    GlobalArrayMatchLayout(current, previous);
  }
  static void AccumulateRootStep(std::array<double, 2>& norms,
                                 std::span<const T> current,
                                 std::span<const T> prior, double weight) {
    for (std::size_t i = 0; i < current.size(); ++i) {
      norms[0] = std::hypot(norms[0], weight * std::abs(current[i] - prior[i]));
      norms[1] = std::hypot(norms[1], weight * std::abs(prior[i]));
    }
  }
  static bool CheckRootStep(ExecutionContext& context,
                            std::array<double, 2> norms, double radius) {
    const auto scale = context.Max(std::max({1., norms[0], norms[1]}));
    for (auto& norm : norms) {
      norm /= scale;
      norm *= norm;
    }
    context.Sum(std::span(norms));
    return std::sqrt(norms[0]) <=
           radius * std::max(1. / scale, std::sqrt(norms[1]));
  }
#if defined(AUTOQC_USE_HDF5)
  static bool WithinRootStep(ExecutionContext& context, Allocator allocator,
                             std::size_t byte_limit,
                             const ArchivedAdjoint& archive,
                             const DistributedCCHierarchyResult& previous,
                             double radius) {
    Buffer<T> panel;
    context.Validate([&] {
      std::size_t largest = 0;
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        const auto& layout = std::get<b>(archive.layouts).Descriptor();
        for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
          largest = std::max(
              largest, ArrayProduct(layout.TileShape(layout.LocalTileId(i))));
        }
      });
      ArrayRequire(ArrayMultiply(largest, sizeof(T)) <= byte_limit,
                   ArrayErrorCode::kWorkspace);
      panel = AllocateSolverBuffer<T>(allocator, largest);
    });
    std::array<double, 2> norms{};
    previous.VisitRootTiles(
        context, allocator, byte_limit - panel.Bytes(),
        [&]<std::size_t b, std::size_t>() {
          return std::get<b>(archive.layouts);
        },
        [&]<std::size_t b, std::size_t rank>(std::size_t tile,
                                             std::span<const T> last) {
          constexpr double weight = [] {
            double weight = 1.;
            for (std::size_t k = 2; k <= rank; ++k) {
              weight /= as<double>(k);
            }
            return weight;
          }();
          const auto source = std::ranges::find(archive.sources, 20 + b,
                                                &WickTileSource<T>::binding);
          ArrayRequire(source != archive.sources.end(),
                       ArrayErrorCode::kLayout);
          const auto next = panel.Span().first(last.size());
          source->read(source->provider, tile, next);
          AccumulateRootStep(norms, next, last, weight);
          ArrayRequire(std::isfinite(norms[0]) && std::isfinite(norms[1]),
                       ArrayErrorCode::kNumeric);
        });
    return CheckRootStep(context, norms, radius);
  }
#endif

  bool WithinRootStep(ExecutionContext& context,
                      const DistributedCCHierarchyResult& previous,
                      double radius) const {
    std::array<double, 2> norms{};
    context.Validate([&] {
      CheckRootLayout(context, previous);
      double weight = 1.;
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        weight /= as<double>(rank);
        const auto current =
            std::get<b>(blocks_)->Handle().Descriptor().LocalStorage();
        const auto prior =
            std::get<b>(previous.blocks_)->Handle().Descriptor().LocalStorage();
        AccumulateRootStep(norms, current, prior, weight);
      });
      ArrayRequire(std::isfinite(norms[0]) && std::isfinite(norms[1]),
                   ArrayErrorCode::kNumeric);
    });
    return CheckRootStep(context, norms, radius);
  }

  // The two independently alternating groups each carry 1/r!.
  template <std::size_t rank, class Visit>
  static void ForEachAlternatingTile(
      const GlobalArrayDescriptor<T, 2 * rank>& descriptor, std::size_t tile,
      const Visit& visit) {
    constexpr auto permutations = [] {
      std::size_t count = 1;
      for (std::size_t i = 2; i <= rank; ++i) {
        count = ArrayMultiply(count, i);
      }
      return count;
    }();
    static constexpr auto kOrders = [] {
      std::array<std::pair<std::array<int, rank>, int>, permutations> result;
      std::array<int, rank> order{};
      for (std::size_t i = 0; i < rank; ++i) {
        order[i] = as<int>(i);
      }
      for (auto& [axes, sign] : result) {
        axes = order;
        sign = 1;
        for (std::size_t i = 0; i < rank; ++i) {
          for (std::size_t j = 0; j < i; ++j) {
            if (order[j] > order[i]) {
              sign = -sign;
            }
          }
        }
        std::next_permutation(order.begin(), order.end());
      }
      return result;
    }();
    constexpr double factor = 1. / double(permutations) / double(permutations);
    const auto coords = descriptor.Coordinates(tile);
    for (const auto& [holes, h] : kOrders) {
      for (const auto& [particles, p] : kOrders) {
        std::array<std::size_t, 2 * rank> permuted{};
        std::array<int, 2 * rank> axes{}, inverse{};
        for (std::size_t j = 0; j < rank; ++j) {
          axes[j] = holes[j];
          axes[rank + j] = as<int>(rank) + particles[j];
        }
        for (std::size_t j = 0; j < axes.size(); ++j) {
          permuted[j] = coords[axes[j]];
          inverse[axes[j]] = as<int>(j);
        }
        visit(descriptor.TileId(permuted), axes, inverse, T(factor * h * p));
      }
    }
  }

  // Orthogonal projection in the full-index real inner product.
  template <std::size_t rank>
  static void ProjectAlternating(GlobalArrayView<const T, 2 * rank> source,
                                 std::span<T> output, std::span<T> panel) {
    const auto& descriptor = source.Descriptor();
    if constexpr (rank == 1) {
      std::ranges::copy(descriptor.LocalStorage(), output.begin());
    } else {
      std::size_t buffered = descriptor.TileCount();
      for (std::size_t i = 0; i < descriptor.LocalTileCount(); ++i) {
        const auto tile = descriptor.LocalTileId(i);
        const auto shape = descriptor.TileShape(tile);
        const auto count = ArrayProduct(shape);
        const NDArray<T, 2 * rank> out(output.first(count), shape);
        output = output.subspan(count);
        ForEachAlternatingTile<rank>(
            descriptor, tile,
            [&](auto from, const auto&, const auto& inverse, T factor) {
              if (descriptor.IsLocal(from)) {
                const auto local = source.LocalTile(from);
                CopyInto(local.View().TransposeView(inverse), out, factor,
                         T{1});
              } else {
                const auto values = panel.first(count);
                if (buffered != from) {
                  source.ReadTileInto(from, values);
                  buffered = from;
                }
                const NDArray<const T, 2 * rank> input(
                    values, descriptor.TileShape(from));
                CopyInto(input.TransposeView(inverse), out, factor, T{1});
              }
            });
      }
    }
  }

  template <class>
  friend class CCSDMethod;
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  std::shared_ptr<const MoleOwner> owner_;
  Buffer<T> state_, left_;
  Buffer<std::uint8_t> spin_labels_;
  Bank blocks_, left_blocks_;
  CCSDReport report_;
#if defined(AUTOQC_USE_HDF5)
  std::optional<ParkedRoot> parked_;
#endif
  bool left_ready_ = false;
};

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_HIERARCHY_HPP
