#ifndef AUTOQC_CC_DISTRIBUTED_PSA_RESPONSE_HPP
#define AUTOQC_CC_DISTRIBUTED_PSA_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/distributed_psa.hpp"
#include "utils/cast.hpp"
#include "utils/linear_solver_storage.hpp"

namespace autoqc {

#if defined(AUTOQC_USE_HDF5)
template <class Work>
static decltype(auto) WithPSAGmresCache(ExecutionContext& context,
                                        BudgetAllocator<>& budget,
                                        const MoleOwner& owner,
                                        ScratchSession& files, Work&& work) {
  std::optional<BudgetAllocator<>::Reservation> held;
  std::optional<decltype(owner.ReserveExternalBytes(0))> external;
  context.Validate([&] {
    ArrayRequire(&files.Context() == &context &&
                     files.Scope() == StorageScope::kRankLocal,
                 ArrayErrorCode::kLayout);
    auto cache = budget.ReserveBytes(kGmresFileCacheBytes);
    ArrayRequire(static_cast<bool>(cache), ArrayErrorCode::kWorkspace);
    held.emplace(std::move(cache).Value());
    external.emplace(owner.ReserveExternalBytes(kGmresFileCacheBytes));
  });
  return std::forward<Work>(work)();
}

template <class Solve>
static SolverReport WithPSAGmresScratch(ExecutionContext& context,
                                        BudgetAllocator<>& budget,
                                        const MoleOwner& owner,
                                        ScratchSession& parent, Solve&& solve) {
  return WithPSAGmresCache(context, budget, owner, parent, [&] {
    ScratchSession basis(context, budget.GetAllocator(), parent.Directory(),
                         "psa-cc", "adjoint",
                         {.scope = StorageScope::kRankLocal,
                          .retention = ScratchRetention::kDelete,
                          .max_files = 1,
                          .shared_path = parent.SharedPath()});
    SolverReport report;
    try {
      report = std::forward<Solve>(solve)(basis);
    } catch (...) {
      basis.Finish(false);
      throw;
    }
    basis.Finish(true);
    return report;
  });
}

#endif

// Prepared E/R derivatives in the independent PSA coordinates. Field views,
// including directions and bars, use the underlying Wick epoch contract.
// This plan owns ambient work buffers, and borrows its field and compact
// models.
template <LapackScalar T, class Provider, class Couplings>
class DistributedPSAHierarchyResponse {
  using Plan = DistributedCCHierarchyPlan<T, Provider, true>;
  using Result = DistributedPSAHierarchyResult<T, Provider, Couplings>;
  using ArchivedLeft = Result::ArchivedLeft;
  static constexpr auto kBlocks = Provider::kRanks.size();
  static_assert(std::tuple_size_v<Couplings> == kBlocks);
  template <std::size_t... b>
  static auto Ambient(std::index_sequence<b...>)
      -> std::tuple<std::optional<GlobalArray<T, 2 * Provider::kRanks[b]>>...>;
  using Bank = decltype(Ambient(std::make_index_sequence<kBlocks>{}));
  using PackedBank = std::array<std::optional<GlobalArray<T, 2>>, kBlocks>;
  using Cache = DistributedWickRemoteScratch<T>;
  template <std::size_t... b>
  static auto Sources(std::index_sequence<b...>)
      -> std::tuple<PSAAmbientTileSource<T, Provider::kRanks[b]>...>;

 public:
  using Fields = Plan::Fields;
  using FieldAdjoints = std::array<DistributedWickAdjoint<T>, 20>;
  using Compact = std::array<GlobalArrayView<const T, 1>, kBlocks>;
  using CompactAdjoints = std::array<GlobalArrayView<T, 1>, kBlocks>;

  template <class AfterImport = std::nullptr_t>
  DistributedPSAHierarchyResponse(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      const Compact& amplitudes, std::array<std::size_t, 3> domains,
      std::size_t width, std::size_t limit,
      EinsumExecutionPolicy execution = {}, bool pack_right = false,
      std::span<const WickTileSource<T>> compact_sources = {},
      bool stream_seed = false, const AfterImport& after_import = nullptr)
      : context_(context),
        budget_(allocator, std::min(limit, context.MemoryLimit())),
        compact_(amplitudes),
        stream_seed_(stream_seed || !compact_sources.empty()) {
    const auto [d, o, v] = domains;
    context_.MatchWords(std::array<std::uint64_t, 8>{
        0x505341524553504fULL, d, o, v, width, pack_right, stream_seed_,
        compact_sources.size()});
    context_.Validate([&] {
      ArrayRequire(width > 0, ArrayErrorCode::kShape);
      no_ = ArraySizeAdd(ArrayMultiply(2, d), o);
      nv_ = ArraySizeAdd(ArrayMultiply(2, v), o);
    });
    CheckCompact(amplitudes, nullptr, compact_sources.empty());
    context_.Validate([&] {
      if (!compact_sources.empty()) {
        ArrayRequire(compact_sources.size() == kBlocks, ArrayErrorCode::kShape);
        for (std::size_t b = 0; b < kBlocks; ++b) {
          const auto& source = compact_sources[b];
          ArrayRequire(
              source.read && source.provider && source.binding == b &&
                  source.identity == compact_[b].Descriptor().Identity(),
              ArrayErrorCode::kLayout);
        }
      }
    });
    const auto a = budget_.GetAllocator();
    std::size_t elements = 0, sources = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      using Coupling = std::tuple_element_t<b, Couplings>;
      using Layout = PSAExcitationLayout<Coupling>;
      const auto storage = compact_sources.empty()
                               ? Layout::Storage::kResident
                               : Layout::Storage::kProcedural;
      std::optional<Layout> coupling;
      context_.Validate([&] {
        coupling.emplace(a, d, o, v, budget_.AvailableBytes(), storage);
        ArrayRequire(compact_[b].Size() == coupling->Elements(),
                     ArrayErrorCode::kShape);
      });
      if (!compact_[b].Size()) {
        return;
      }
      const WickExcitationLayout<rank> layout(no_, nv_);
      const auto packed = layout.PackedShape();
      const GlobalArraySpec<2> packed_spec{packed, {width, width}};
      canonical_[b].emplace(context_, a, packed_spec, budget_.AvailableBytes());
      maps_[b].emplace(context_, a, budget_.AvailableBytes(), *coupling,
                       compact_[b], canonical_[b]->Handle().AsConst());
      GlobalArraySpec<2 * rank> spec;
      spec.shape = layout.Shape();
      spec.tile_shape.fill(width);
      auto extents = spec.shape;
      for (auto& extent : extents) {
        extent = std::min(extent, width);
      }
      const auto tile_elements = ArrayProduct(extents);
      auto& native = std::get<b>(native_);
      if (pack_right && rank >= 3) {
        packed_right_[b].emplace(context_, a, packed_spec,
                                 budget_.AvailableBytes());
        native.emplace(GlobalArray<T, 2 * rank>::Layout(
            context_, a, spec, budget_.AvailableBytes()));
        auto& source = std::get<b>(right_sources_);
        source.native = native->Handle().AsConst();
        source.canonical = packed_right_[b]->Handle().AsConst();
        bindings_[sources++] = {20 + b, native->Descriptor().Identity(),
                                &source, &PSAAmbientTileSource<T, rank>::Read};
      } else {
        native.emplace(context_, a, spec, budget_.AvailableBytes());
      }
      if (packed_right_[b]) {
        context_.Validate([&] {
          const auto full =
              GlobalArray<T, 2 * rank>::Query(context_, spec).bytes;
          const auto packed_bytes = packed_right_[b]->Descriptor().LocalBytes();
          cache_room_ =
              ArraySizeAdd(cache_room_, full - std::min(full, packed_bytes));
          cache_stride_ = std::max(cache_stride_, tile_elements);
        });
      }
      elements =
          std::max({elements, tile_elements,
                    ArrayMultiply(std::min(width, packed[0]),
                                  std::min(width, packed[1])),
                    maps_[b]->WorkspaceElements(),
                    stream_seed_ ? maps_[b]->TileWorkspaceElements() : 0UZ});
    });
    context_.Validate([&] { panel_ = AllocateSolverBuffer<T>(a, elements); });
    std::apply([&](auto&... slot) { ((slot.panel = panel_.Span()), ...); },
               right_sources_);
    const auto prepare = [&] {
      equations_.emplace(context_, a, Plan::Bind(fields, Read(native_)),
                         budget_.AvailableBytes(), execution,
                         std::span(bindings_).first(sources));
    };
    if constexpr (std::same_as<AfterImport, std::nullptr_t>) {
      prepare();
    }
    if (compact_sources.empty()) {
      SetAmplitudes(amplitudes);
    } else {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (maps_[b]) {
          const bool packed = packed_right_[b].has_value();
          const auto canonical =
              (packed ? packed_right_[b] : canonical_[b])->Handle();
          const auto& source = compact_sources[b];
          maps_[b]->ExpandFromTiles(canonical, panel_.Span(),
                                    [&](std::size_t id, std::span<T> values) {
                                      source.read(source.provider, id, values);
                                    });
          if (!packed) {
            TransferPSARepresentatives<true>(
                context_, WickExcitationLayout<rank>(no_, nv_),
                canonical.AsConst(), std::get<b>(native_)->Handle(),
                panel_.Span());
          }
        }
      });
    }
    if constexpr (!std::same_as<AfterImport, std::nullptr_t>) {
      after_import();
      prepare();
    }
  }

  // Updates the prepared right-state snapshot without rebuilding the Wick
  // plans.
  void SetAmplitudes(const Compact& amplitudes) {
    CheckCompact(amplitudes);
    if (cache_) {
      cache_->Reset();
    }
    ExpandInto(amplitudes, native_);
  }

  std::size_t PreparePackedRightCache(std::size_t limit) {
    if (!cache_stride_) {
      return 0;
    }
    context_.Validate([&] {
      if (cache_) {
        return;
      }
      const auto room = std::min(
          {cache_room_ / 2, 64UZ << 10, limit, budget_.AvailableBytes()});
      const auto stride_bytes = ArrayMultiply(cache_stride_, sizeof(T));
      auto slots =
          room / ArraySizeAdd(stride_bytes, sizeof(typename Cache::Key));
      if (slots >= 4) {
        slots -= slots % 4;
      }
      if (!slots) {
        return;
      }
      const auto a = budget_.GetAllocator();
      auto keys = Buffer<typename Cache::Key>::CreateForOverwrite(a, slots);
      if (!keys) {
        return;
      }
      auto values =
          Buffer<T>::CreateForOverwrite(a, ArrayMultiply(slots, cache_stride_));
      if (!values) {
        return;
      }
      cache_keys_ = std::move(keys).Value();
      cache_values_ = std::move(values).Value();
      cache_.emplace(context_, cache_keys_.Span(), cache_values_.Span(),
                     cache_stride_, Cache::Scope::kExternalOnly);
    });
    return ArraySizeAdd(cache_keys_.Bytes(), cache_values_.Bytes());
  }

  T ValueResidualInto(const CompactAdjoints& residual) {
    CheckCompact(residual);
    PrepareAmbientOutput();
    const auto value = EvaluateValueResidual();
    ProjectInto(residual);
    return value;
  }

  T JvpInto(const Fields& field_direction, const Compact& amplitude_direction,
            const CompactAdjoints& residual_direction) {
    ArrayRequire(!stream_seed_, ArrayErrorCode::kLayout);
    CheckCompact(amplitude_direction);
    CheckCompact(residual_direction);
    PrepareAmbientWork();
    PrepareAmbientOutput();
    ExpandInto(amplitude_direction, work_);
    const auto value = EvaluateJvp(field_direction);
    ProjectInto(residual_direction);
    return value;
  }

  // Adds the real-inner-product pullback to the caller's existing bars.
  void VjpInto(T energy_seed, const Compact& residual_seed,
               const FieldAdjoints& field_bars,
               const CompactAdjoints& amplitude_bars) {
    CheckCompact(residual_seed);
    CheckCompact(amplitude_bars, &field_bars);
    if (stream_seed_) {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (maps_[b]) {
          ProjectSeed(b, residual_seed[b], canonical_[b]->Handle());
        }
      }
      PullStreamed(energy_seed, field_bars, canonical_);
    } else {
      PrepareAmbientWork();
      ExpandSeedInto(residual_seed, work_);
      PullResident(energy_seed, field_bars);
    }
    PublishCotangents(amplitude_bars);
  }

  void PrepareDirectionalPullback() {
    ArrayRequire(!stream_seed_, ArrayErrorCode::kLayout);
    if (directional_ready_) {
      return;
    }
    PrepareAmbientWork();
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (const auto& source = std::get<b>(native_)) {
        const auto spec = TileSpec(source->Descriptor());
        for (auto* bank : {&direction_, &seed_direction_}) {
          auto& destination = std::get<b>(*bank);
          if (!destination) {
            destination.emplace(context_, budget_.GetAllocator(), spec,
                                budget_.AvailableBytes());
          }
        }
      }
    });
    equations_->PrepareDirectionalPullback();
    directional_ready_ = true;
  }

  // Adds the derivative of the VJP along both the input and seed directions.
  // A null residual seed direction denotes zero.
  void VjpJvpInto(T energy_seed, T energy_seed_direction,
                  const Fields& field_direction,
                  const Compact& amplitude_direction,
                  const Compact& residual_seed,
                  const Compact* residual_seed_direction,
                  const FieldAdjoints& field_bars,
                  const CompactAdjoints& amplitude_bars) {
    context_.MatchWords(std::array<std::uint64_t, 2>{
        directional_ready_, residual_seed_direction != nullptr});
    context_.Require(directional_ready_, ArrayErrorCode::kWorkspace);
    CheckCompact(amplitude_direction);
    CheckCompact(residual_seed);
    CheckCompact(amplitude_bars, &field_bars);
    if (residual_seed_direction) {
      CheckCompact(*residual_seed_direction);
      ExpandSeedInto(*residual_seed_direction, seed_direction_);
    }
    ExpandInto(amplitude_direction, direction_);
    ExpandSeedInto(residual_seed, work_);
    PullMixed(energy_seed, energy_seed_direction, field_direction,
              residual_seed_direction != nullptr, field_bars);
    PublishCotangents(amplitude_bars);
  }

  std::size_t Bytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t Allocations() const {
    return budget_.Stats().allocations;
  }

  // Hessian action of the converged correlation energy in the fixed MO
  // fields. The caller publishes the field direction and additive outputs.
  SolverReport RelaxedHessianInto(
      const Compact& lambda, const Fields& field_direction,
      const FieldAdjoints& field_bars, LinearSolverOptions solver = {},
      double root_tolerance = 1e-8, ScratchSession* files = nullptr,
      [[maybe_unused]] const MoleOwner* owner = nullptr,
      bool force_disk = false, const ArchivedLeft* archived_left = nullptr) {
    context_.MatchWords(std::array<std::uint64_t, 3>{
        std::bit_cast<std::uint64_t>(root_tolerance), files != nullptr,
        force_disk});
    context_.Validate([&] {
      solver.Validate();
      ArrayRequire(SolverThreads(solver.execution) <= context_.ThreadLimit(),
                   ArrayErrorCode::kThread);
      ArrayRequire(std::isfinite(root_tolerance) && root_tolerance > 0.,
                   ArrayErrorCode::kNumeric);
    });
    context_.Require(!archived_left || stream_seed_, ArrayErrorCode::kLayout);
    CheckCompact(lambda, nullptr, archived_left == nullptr);
    context_.Validate([&] {
      for (const auto& slot : field_bars) {
        std::visit(
            [&](auto view) {
              if (view.IsBound()) {
                const auto bytes =
                    std::as_bytes(view.Descriptor().LocalStorage());
                for (std::size_t b = 0; b < kBlocks; ++b) {
                  compact_[b].Descriptor().CheckScratch(bytes);
                  lambda[b].Descriptor().CheckScratch(bytes);
                }
              }
            },
            slot);
      }
    });
#if defined(AUTOQC_USE_HDF5)
    if (stream_seed_) {
      context_.Require(files && owner, ArrayErrorCode::kLayout);
      return RelaxedHessianTiles(lambda, field_direction, field_bars, solver,
                                 root_tolerance, *files, *owner, archived_left);
    }
#else
    ArrayRequire(!stream_seed_, ArrayErrorCode::kLayout);
#endif
    bool publishing = false;
#if defined(AUTOQC_USE_HDF5)
    try {
#endif
      return RelaxedHessianBuffered(lambda, field_direction, field_bars, solver,
                                    root_tolerance, files, owner, force_disk,
                                    publishing);
#if defined(AUTOQC_USE_HDF5)
    } catch (const ArrayError& error) {
      if (!files || publishing || error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
      context_.Require(owner != nullptr, ArrayErrorCode::kLayout);
      return RelaxedHessianTiles(lambda, field_direction, field_bars, solver,
                                 root_tolerance, *files, *owner, nullptr);
    }
#endif
  }

 private:
  friend class DistributedPSAHierarchyResult<T, Provider, Couplings>;

  SolverReport RelaxedHessianBuffered(
      const Compact& lambda, const Fields& field_direction,
      const FieldAdjoints& field_bars, LinearSolverOptions solver,
      double root_tolerance, [[maybe_unused]] ScratchSession* files,
      [[maybe_unused]] const MoleOwner* owner, [[maybe_unused]] bool force_disk,
      bool& publishing) {
    const auto [specs, layout, payload, metadata] =
        SolverLayout(context_, compact_);
    (void)metadata;
    const auto space =
        MakeSolverSpace(context_, layout.elements - payload, compact_);
    solver.restart = std::max(1UZ, std::min(solver.restart, space.Dimension()));
    const auto a = budget_.GetAllocator();
    Buffer<T> seed, bar, rhs, right, left;
    Buffer<std::byte> backing;
    using Space = std::remove_cvref_t<decltype(space)>;
    std::optional<SolverWorkspacePlan<Space>> memory;
    context_.Validate([&] {
      for (auto* values : {&seed, &bar, &right, &left}) {
        auto buffer = layout.Allocate(a);
        ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
        *values = std::move(buffer).Value();
        std::ranges::fill(values->Span(), T{});
      }
      memory.emplace(GmresWorkspace(space, solver, kMaxAllocation, true));
    });
    std::array<std::optional<GlobalArray<T, 1>>, kBlocks> seeds, bars, tangents;
    Compact input, right_direction;
    CompactAdjoints output;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      input[b] =
          seeds[b]
              .emplace(context_, a, specs[b], layout.Bind(seed.Span(), b))
              .Handle()
              .AsConst();
      output[b] =
          bars[b]
              .emplace(context_, a, specs[b], layout.Bind(bar.Span(), b))
              .Handle();
      right_direction[b] =
          tangents[b]
              .emplace(context_, a, specs[b], layout.Bind(right.Span(), b))
              .Handle()
              .AsConst();
    }
    const auto vector = [](auto values) {
      return NDArray<typename decltype(values)::element_type, 1>(
          values, {values.size()});
    };
    SolverReport report;
    report.output_valid = false;
    const auto energy = ValueResidualInto(output);
    const auto primal_norm = space.Norm(vector(bar.Span()));
    if (!SolverFinite(energy) || !std::isfinite(primal_norm) ||
        primal_norm > root_tolerance) {
      report.status = SolverFinite(energy) && std::isfinite(primal_norm)
                          ? SolverStatus::kInvalidAssumption
                          : SolverStatus::kNonfinite;
      return report;
    }
    std::ranges::fill(bar.Span(), T{});
    VjpInto(T{1}, lambda, {}, output);
    const auto lambda_norm = space.Norm(vector(bar.Span()));
    if (!std::isfinite(lambda_norm) || lambda_norm > root_tolerance) {
      report.status = std::isfinite(lambda_norm)
                          ? SolverStatus::kInvalidAssumption
                          : SolverStatus::kNonfinite;
      return report;
    }
    PrepareDirectionalPullback();
#if defined(AUTOQC_USE_HDF5)
    const bool disk =
        files && space.Dimension() &&
        (force_disk ||
         context_.MaxCount(layout.Bytes() > budget_.AvailableBytes() ||
                           memory->Bytes() >
                               budget_.AvailableBytes() - layout.Bytes()));
#else
    constexpr bool disk = false;
#endif
    std::optional<SolverWorkspace<Space>> krylov;
    if (!disk) {
      context_.Validate([&] {
        auto right_hand_side = layout.Allocate(a);
        auto buffer = memory->Allocate(a);
        ArrayRequire(bool(right_hand_side) && bool(buffer),
                     ArrayErrorCode::kWorkspace);
        rhs = std::move(right_hand_side).Value();
        backing = std::move(buffer).Value();
        krylov.emplace(*memory, space, backing.Span());
      });
    }
    const auto solve = [&](const auto& apply, std::span<T> solution) {
      bool first_product = true;
      const auto action = [&](auto x, auto y) {
        // Verification starts from a zero response before any Krylov step.
        if (std::exchange(first_product, false) &&
            !context_.MaxCount(std::ranges::any_of(
                std::span(x.data(), x.Size()), [](T x) { return x != T{}; }))) {
          std::fill_n(y.data(), y.Size(), T{});
          return;
        }
        if (x.data() != seed.Data()) {
          std::copy_n(x.data(), x.Size(), seed.Data());
        }
        apply();
        if (y.data() != bar.Data()) {
          std::ranges::copy(bar.Span(), y.data());
        }
      };
      std::size_t allocations = 0;
      const auto form_rhs = [&](auto b) {
        auto room = budget_.AvailableBytes();
#if defined(AUTOQC_USE_HDF5)
        if (disk) {
          room -= std::min(room, sizeof(ScratchPath));
        }
#endif
        PreparePackedRightCache(room);
        allocations = Allocations();
        std::ranges::transform(bar.Span(), b.data(),
                               [](T value) { return -value; });
        return SolverStatus::kConverged;
      };
      SolverReport result;
#if defined(AUTOQC_USE_HDF5)
      if (disk) {
        context_.Require(owner != nullptr, ArrayErrorCode::kLayout);
        result = WithPSAGmresScratch(
            context_, budget_, *owner, *files, [&](ScratchSession& basis) {
              return DiskIdentityGmresInto(
                  space, action, vector(solution), solver, basis, a,
                  budget_.AvailableBytes(), force_disk, form_rhs);
            });
      } else
#endif
      {
        const auto b = vector(rhs.Span());
        form_rhs(b);
        result = GlobalArrayFgmresInto(space, action, IdentityPreconditioner{},
                                       b.AsConst(), vector(solution), solver,
                                       *krylov);
      }
      context_.Require(Allocations() == allocations,
                       ArrayErrorCode::kWorkspace);
      result.output_valid = false;
      return result;
    };
    JvpInto(field_direction, input, output);
    const auto right_report =
        solve([&] { JvpInto({}, input, output); }, right.Span());
    if (!Solved(right_report)) {
      return right_report;
    }
    std::ranges::fill(bar.Span(), T{});
    VjpJvpInto(T{1}, T{}, field_direction, right_direction, lambda, nullptr, {},
               output);
    report = solve(
        [&] {
          std::ranges::fill(bar.Span(), T{});
          VjpInto(T{}, input, {}, output);
        },
        left.Span());
    MergeResponseIo(report, right_report);
    if (Solved(report)) {
      const auto allocations = Allocations();
      std::ranges::copy(left.Span(), seed.Span().begin());
      std::ranges::fill(bar.Span(), T{});
      publishing = true;
      VjpJvpInto(T{1}, T{}, field_direction, right_direction, lambda, &input,
                 field_bars, output);
      CheckHessianOutput(report, field_bars);
      context_.Require(Allocations() == allocations,
                       ArrayErrorCode::kWorkspace);
    }
    return report;
  }

  Cache* Cached() {
    return cache_ ? &*cache_ : nullptr;
  }

  static auto SolverLayout(ExecutionContext& context, const Compact& models) {
    std::array<GlobalArraySpec<1>, kBlocks> specs;
    TensorMemoryPlan<T, kBlocks> layout;
    std::size_t payload = 0, metadata = 0;
    context.Validate([&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        const auto& source = models[b].Descriptor();
        if (!source.HasPayload()) {
          ArrayRequire(
              source.Distribution() == GlobalArrayDistribution::kCyclic,
              ArrayErrorCode::kLayout);
          const auto edges = source.Boundaries(0);
          for (std::size_t i = 1; i + 1 < edges.size(); ++i) {
            ArrayRequire(edges[i] - edges[i - 1] == edges[1],
                         ArrayErrorCode::kLayout);
          }
        }
        specs[b] = {.shape = source.Shape(),
                    .boundaries = {source.Boundaries(0)},
                    .distribution = source.Distribution()};
        const auto size = GlobalArray<T, 1>::Query(context, specs[b]);
        layout.Add(std::array{size.elements}, size.alignment);
        payload = ArraySizeAdd(payload, size.elements);
        metadata = ArraySizeAdd(metadata, size.metadata_bytes);
      }
    });
    return std::tuple{specs, layout, payload, metadata};
  }

  static auto MakeSolverSpace(ExecutionContext& context, std::size_t padding,
                              const Compact& models) {
    return [&]<std::size_t... b>(std::index_sequence<b...>) {
      return GlobalArraySolverSpace<T, double>::Prepare(context, padding,
                                                        models[b]...);
    }(std::make_index_sequence<kBlocks>{});
  }

  template <std::size_t rank>
  static GlobalArraySpec<rank> TileSpec(
      const GlobalArrayDescriptor<T, rank>& layout) {
    GlobalArraySpec<rank> spec{.shape = layout.Shape(),
                               .distribution = layout.Distribution()};
    for (std::size_t a = 0; a < rank; ++a) {
      spec.boundaries[a] = layout.Boundaries(a);
    }
    return spec;
  }

  struct PackedCotangents {
    explicit PackedCotangents(DistributedPSAHierarchyResponse& response)
        : panel(response.panel_.Span()) {
      auto& context = response.context_;
      auto& budget = response.budget_;
      const auto a = budget.GetAllocator();
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (response.maps_[b]) {
          using GA = GlobalArray<T, 2 * rank>;
          auto& model = std::get<b>(models);
          const auto spec =
              TileSpec(std::get<b>(response.native_)->Descriptor());
          model.emplace(GA::Layout(context, a, spec, budget.AvailableBytes()));
          values[b].emplace(context, a,
                            TileSpec(response.canonical_[b]->Descriptor()),
                            budget.AvailableBytes());
          sinks[used++] = {20 + b, model->Descriptor().Identity(), this,
                           [](const void* state, std::size_t id,
                              std::size_t offset, std::span<const T> input) {
                             auto& dst =
                                 *static_cast<const PackedCotangents*>(state);
                             AccumulatePSACanonicalTile<rank>(
                                 std::get<b>(dst.models)->Handle(), id, offset,
                                 input, dst.targets[b], dst.panel);
                           },
                           WickTileSinkPlacement::kSource};
          targets[b] = values[b]->Handle();
        }
      });
    }
    PackedCotangents(const PackedCotangents&) = delete;
    PackedCotangents& operator=(const PackedCotangents&) = delete;
    ~PackedCotangents() = default;

    std::span<const WickTileSink<T>> Sinks() const {
      return std::span(sinks).first(used);
    }

    Bank models;
    PackedBank values;
    std::array<GlobalArrayView<T, 2>, kBlocks> targets;
    std::array<WickTileSink<T>, kBlocks> sinks;
    std::size_t used = 0;
    std::span<T> panel;
  };

  void PrepareAmbientWork() {
    if (work_ready_) {
      return;
    }
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      auto& work = std::get<b>(work_);
      if (maps_[b] && !work) {
        work.emplace(context_, budget_.GetAllocator(),
                     TileSpec(std::get<b>(native_)->Descriptor()),
                     budget_.AvailableBytes());
      }
    });
    work_ready_ = true;
  }

  void PrepareAmbientOutput() {
    if (output_ready_) {
      return;
    }
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      auto& output = std::get<b>(output_);
      if (maps_[b] && !output) {
        output.emplace(context_, budget_.GetAllocator(),
                       TileSpec(std::get<b>(native_)->Descriptor()),
                       budget_.AvailableBytes());
      }
    });
    output_ready_ = true;
  }

  static bool Solved(const SolverReport& status) {
    return status.status == SolverStatus::kConverged && status.final_verified;
  }

  static void MergeResponseIo(SolverReport& report, const SolverReport& right) {
    report.scratch_read_bytes =
        ArraySizeAdd(report.scratch_read_bytes, right.scratch_read_bytes);
    report.scratch_written_bytes =
        ArraySizeAdd(report.scratch_written_bytes, right.scratch_written_bytes);
    report.scratch_rhs_read_bytes = ArraySizeAdd(report.scratch_rhs_read_bytes,
                                                 right.scratch_rhs_read_bytes);
    report.scratch_rhs_written_bytes = ArraySizeAdd(
        report.scratch_rhs_written_bytes, right.scratch_rhs_written_bytes);
    report.scratch_external_bytes =
        std::max(report.scratch_external_bytes, right.scratch_external_bytes);
  }

  void CheckHessianOutput(SolverReport& report, const FieldAdjoints& bars) {
    const bool finite = std::ranges::all_of(bars, [](const auto& slot) {
      return std::visit(
          [](auto view) {
            return !view.IsBound() ||
                   std::ranges::all_of(
                       view.Descriptor().LocalStorage(),
                       [](T value) { return SolverFinite(value); });
          },
          slot);
    });
    report.output_valid = !context_.MaxCount(!finite);
    if (!report.output_valid) {
      report.status = SolverStatus::kNonfinite;
    }
  }

  T EvaluateValueResidual() {
    return WithEpoch(
        [&] {
          return equations_->ValueResidualInto(Write(output_), Cached(),
                                               kPSACanonicalTile);
        },
        native_);
  }

  T EvaluateJvp(const Fields& field_direction) {
    return WithEpoch(
        [&] {
          return equations_->JvpInto(Plan::Bind(field_direction, Read(work_)),
                                     Write(output_), Cached(),
                                     kPSACanonicalTile);
        },
        native_, work_);
  }

#if defined(AUTOQC_USE_HDF5)
  using FileRows = DiskKrylovRows<T>;
  using CompactLayout = TensorMemoryPlan<T, kBlocks>;

  static std::size_t TileOffset(const CompactLayout& layout,
                                const Compact& models, std::size_t b,
                                std::size_t id) {
    const auto model = models[b];
    const auto& descriptor = model.Descriptor();
    if (!descriptor.HasPayload()) {
      ArrayRequire(descriptor.IsLocal(id), ArrayErrorCode::kBounds);
      return layout.offsets[b] +
             (id / descriptor.Context().Size()) * descriptor.Boundaries(0)[1];
    }
    const auto values = model.LocalTile(id);
    return layout.offsets[b] +
           as<std::size_t>(values.View().Storage().data() -
                           model.Descriptor().LocalStorage().data());
  }

  static void WriteRowPadding(const FileRows& file, std::size_t row,
                              const CompactLayout& layout) {
    std::array<T, kDefaultAlignment / sizeof(T)> zero{};
    auto end = 0UZ;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      if (end < layout.offsets[b]) {
        file.Write(row, end, std::span(zero).first(layout.offsets[b] - end));
      }
      end = layout.offsets[b] + layout.counts[b];
    }
  }

  std::size_t SolverSize(const Compact& models) const {
    std::size_t size = 0;
    context_.Validate([&] {
      for (const auto view : models) {
        size = ArraySizeAdd(size, view.Size());
      }
      (void)ArrayMultiply(size, std::is_arithmetic_v<T> ? 1UZ : 2UZ);
    });
    return size;
  }

  template <class Initialize, class Consume>
  SolverReport SolveLambdaTiles(
      const Compact& models, const CompactLayout& layout,
      LinearSolverOptions solver, ScratchSession& basis,
      BudgetAllocator<>& scratch, std::size_t& allocations,
      const Initialize& initialize, const Consume& consume,
      DiskBlockSolution* retained = nullptr) {
    PackedCotangents projected(*this);
    std::array<T, Result::kCompactTileSize> tile;
    const auto size = SolverSize(models);
    solver.restart =
        std::min(solver.restart, size * (std::is_arithmetic_v<T> ? 1UZ : 2UZ));
    const auto apply = [&](const FileRows& file, auto dest, auto read, T energy,
                           T scale) {
      LoadInputTiles<true>(canonical_, tile, read);
      PullProjected(energy, canonical_, projected);
      WriteCompactTiles<true>(
          projected.values, tile,
          [&](std::size_t b, std::size_t id, std::span<T> values) {
            if (scale != T{1}) {
              for (auto& value : values) {
                value *= scale;
              }
            }
            file.Write(dest, TileOffset(layout, models, b, id), values);
          });
      CollectivePhase(context_, [&] { WriteRowPadding(file, dest, layout); });
    };
    return DiskBlockGmresInto<T>(
        context_, layout.elements, size,
        [&](const FileRows& file, auto source, auto dest) {
          apply(
              file, dest,
              [&](std::size_t b, auto id, std::span<T> values) {
                file.Read(source, TileOffset(layout, models, b, id), values);
              },
              T{}, T{1});
        },
        solver, basis, scratch.GetAllocator(),
        ArraySizeAdd(scratch.AvailableBytes(), kGmresFileCacheBytes),
        [&](const FileRows& file, auto rhs, auto initial) {
          PreparePackedRightCache(scratch.AvailableBytes());
          allocations = scratch.Stats().allocations;
          apply(
              file, rhs,
              [](std::size_t, std::size_t, std::span<T> values) {
                std::ranges::fill(values, T{});
              },
              T{1}, T{-1});
          initialize(file, initial);
        },
        consume, retained);
  }

  SolverReport RelaxedHessianTiles(const Compact& lambda,
                                   const Fields& field_direction,
                                   const FieldAdjoints& field_bars,
                                   LinearSolverOptions solver,
                                   double root_tolerance, ScratchSession& files,
                                   const MoleOwner& owner,
                                   const ArchivedLeft* archived_left) {
    for (auto* bank : {&work_, &output_, &direction_, &seed_direction_}) {
      std::apply([](auto&... block) { (block.reset(), ...); }, *bank);
    }
    work_ready_ = output_ready_ = directional_ready_ = false;
    const auto [specs, layout, payload, metadata] =
        SolverLayout(context_, lambda);
    const auto size = SolverSize(lambda);
    const auto dimension = size * (std::is_arithmetic_v<T> ? 1UZ : 2UZ);
    solver.restart = std::max(1UZ, std::min(solver.restart, dimension));
    std::array<T, Result::kCompactTileSize> tile;
    const auto a = budget_.GetAllocator();
    Bank direction_models;
    PackedBank directions, lambda_tiles;
    PackedCotangents projected(*this);
    const auto models = Read(native_);
    decltype(Sources(std::make_index_sequence<kBlocks>{})) sources;
    std::array<WickTileSource<T>, kBlocks> bindings;
    auto used = 0UZ;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (maps_[b]) {
        using GA = GlobalArray<T, 2 * rank>;
        const auto spec = TileSpec(std::get<b>(native_)->Descriptor());
        auto& direction = std::get<b>(direction_models);
        direction.emplace(
            GA::Layout(context_, a, spec, budget_.AvailableBytes()));
        const auto packed = TileSpec(canonical_[b]->Descriptor());
        directions[b].emplace(context_, a, packed, budget_.AvailableBytes());
        lambda_tiles[b].emplace(context_, a, packed, budget_.AvailableBytes());
        if (!archived_left) {
          ProjectSeed(b, lambda[b], lambda_tiles[b]->Handle());
        }
        auto& source = std::get<b>(sources);
        source = {direction->Handle().AsConst(),
                  directions[b]->Handle().AsConst(), panel_.Span()};
        bindings[used++] = {20 + b, source.native.Descriptor().Identity(),
                            &source, &PSAAmbientTileSource<T, rank>::Read};
      }
    });
    std::size_t lambda_read_bytes = 0;
    if (archived_left && size) {
      WithPSAGmresCache(context_, budget_, owner, archived_left->files, [&] {
        const auto [id, row] = archived_left->solution;
        auto file = archived_left->files.Open(id, HdfFileMode::kReadOnly, 0,
                                              kGmresFileCache);
        auto data = file.template Open<T, 2>("vectors");
        IOPlan<T, 2> io(context_, a, 4096);
        context_.Require(data.Describe().shape[1] == layout.elements &&
                             row < data.Describe().shape[0],
                         ArrayErrorCode::kLayout);
        LoadInputTiles<true>(
            lambda_tiles, tile,
            [&](std::size_t b, std::size_t id, std::span<T> values) {
              data.ReadBlockInto({row, TileOffset(layout, lambda, b, id)},
                                 NDArray<T, 2>(values, {1, values.size()}), io);
            });
        lambda_read_bytes = io.Stats().read_bytes;
        CollectivePhase(context_, [&] {
          data.Close();
          file.Close();
        });
      });
    }
    const auto publish = [&]<std::size_t b, std::size_t rank>(std::size_t id,
                                                              auto values) {
      PublishPSACanonicalTile<rank>(std::get<b>(models), id, values,
                                    projected.targets[b]);
    };
    const auto norm = [&]<bool adjoint>() {
      auto value = 0.;
      WriteCompactTiles<adjoint>(
          projected.values, tile,
          [&](std::size_t, std::size_t, std::span<T> values) {
            value = std::hypot(
                value, Norm(NDArray<const T, 1>(values, {values.size()})));
          });
      return ReduceLocalSolverNorm(context_, value);
    };

    SolverReport report;
    report.output_valid = false;
    const auto energy = WithEpoch(
        [&] {
          return equations_->ValueResidualTiles(models, publish,
                                                kPSACanonicalTile, Cached());
        },
        native_, projected.values);
    const auto primal_norm = norm.template operator()<false>();
    if (!SolverFinite(energy) || !std::isfinite(primal_norm) ||
        primal_norm > root_tolerance) {
      report.status = SolverFinite(energy) && std::isfinite(primal_norm)
                          ? SolverStatus::kInvalidAssumption
                          : SolverStatus::kNonfinite;
      return report;
    }
    PullProjected(T{1}, lambda_tiles, projected);
    const auto lambda_norm = norm.template operator()<true>();
    if (!std::isfinite(lambda_norm) || lambda_norm > root_tolerance) {
      report.status = std::isfinite(lambda_norm)
                          ? SolverStatus::kInvalidAssumption
                          : SolverStatus::kNonfinite;
      return report;
    }
    equations_->PrepareDirectionalPullback();
    const auto bind_sources = [&](const PackedBank& values) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        if (values[b]) {
          std::get<b>(sources).canonical = values[b]->Handle();
        }
      });
      return std::span(bindings).first(used);
    };
    const auto pull_mixed = [&](bool seed_direction,
                                const FieldAdjoints& target) {
      const auto bars =
          seed_direction ? BindFieldBars(target) : ClearProjected(projected);
      const auto sources = bind_sources(directions);
      WithEpoch(
          [&] {
            equations_->VjpJvpFromTiles(
                T{1}, models,
                Plan::Bind(field_direction, Read(direction_models)), bars,
                [&]<std::size_t b, std::size_t rank>(std::size_t id,
                                                     NDArray<T> values) {
                  ReadPackedSeed<b, rank>(models, lambda_tiles, id, values);
                },
                [&]<std::size_t b, std::size_t rank>(std::size_t id,
                                                     NDArray<T> values) {
                  if (seed_direction) {
                    ReadPackedSeed<b, rank>(models, canonical_, id, values);
                  }
                },
                sources, Cached(), kPSACanonicalTile,
                seed_direction ? std::span<const WickTileSink<T>>{}
                               : projected.Sinks());
          },
          native_, directions, lambda_tiles, canonical_, projected.values);
    };

    const auto solve = [&]<bool adjoint>() {
      return WithPSAGmresScratch(
          context_, budget_, owner, files, [&](ScratchSession& basis) {
            const auto read = [&](const FileRows& file, auto row) {
              return
                  [&, row](std::size_t b, std::size_t id, std::span<T> values) {
                    file.Read(row, TileOffset(layout, lambda, b, id), values);
                  };
            };
            const auto write = [&](const FileRows& file, auto row, T scale) {
              WriteCompactTiles<adjoint>(
                  projected.values, tile,
                  [&](std::size_t b, std::size_t id, std::span<T> values) {
                    if (scale != T{1}) {
                      for (auto& value : values) {
                        value *= scale;
                      }
                    }
                    file.Write(row, TileOffset(layout, lambda, b, id), values);
                  });
              CollectivePhase(context_,
                              [&] { WriteRowPadding(file, row, layout); });
            };
            std::size_t allocations = 0;
            auto solved = DiskBlockGmresInto<T>(
                context_, layout.elements, size,
                [&](const FileRows& file, auto source, auto dest) {
                  LoadInputTiles<adjoint>(canonical_, tile, read(file, source));
                  if constexpr (adjoint) {
                    PullProjected(T{}, canonical_, projected);
                  } else {
                    const auto sources = bind_sources(canonical_);
                    WithEpoch(
                        [&] {
                          equations_->ResidualJvpTiles(
                              Plan::Bind({}, Read(direction_models)), models,
                              publish, kPSACanonicalTile, Cached(), sources);
                        },
                        native_, canonical_, projected.values);
                  }
                  write(file, dest, T{1});
                },
                solver, basis, budget_.GetAllocator(),
                ArraySizeAdd(budget_.AvailableBytes(), kGmresFileCacheBytes),
                [&](const FileRows& file, auto rhs, auto initial) {
                  PreparePackedRightCache(budget_.AvailableBytes());
                  allocations = Allocations();
                  if constexpr (adjoint) {
                    pull_mixed(false, {});
                  } else {
                    WithEpoch(
                        [&] {
                          equations_->ResidualJvpTiles(
                              Plan::Bind(field_direction, {}), models, publish,
                              kPSACanonicalTile, Cached());
                        },
                        native_, projected.values);
                  }
                  write(file, rhs, T{-1});
                  file.ForBlocks([&](auto first, auto values, auto) {
                    std::ranges::fill(values, T{});
                    file.Write(initial, first, values);
                  });
                },
                [&](const FileRows& file, auto row) {
                  if constexpr (adjoint) {
                    LoadInputTiles<true>(canonical_, tile, read(file, row));
                  } else {
                    LoadInputTiles<false>(directions, tile, read(file, row));
                  }
                });
            context_.Require(Allocations() == allocations,
                             ArrayErrorCode::kWorkspace);
            return solved;
          });
    };
    const auto right = solve.template operator()<false>();
    if (!Solved(right)) {
      return right;
    }
    report = solve.template operator()<true>();
    MergeResponseIo(report, right);
    report.scratch_solution_read_bytes = lambda_read_bytes;
    report.scratch_read_bytes =
        ArraySizeAdd(report.scratch_read_bytes, lambda_read_bytes);
    if (Solved(report)) {
      const auto allocations = Allocations();
      pull_mixed(true, field_bars);
      CheckHessianOutput(report, field_bars);
      context_.Require(Allocations() == allocations,
                       ArrayErrorCode::kWorkspace);
    }
    return report;
  }
#endif

  GlobalArrayView<T, 2> ProjectSeed(std::size_t b,
                                    GlobalArrayView<const T, 1> seed,
                                    GlobalArrayView<T, 2> canonical) {
    Fill(context_, canonical, T{});
    maps_[b]->ProjectVjpInto(seed, canonical, panel_.Span());
    return canonical;
  }

  void ExpandSeedInto(const Compact& residual_seed, Bank& target) {
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (maps_[b]) {
        TransferPSARepresentatives<false, true>(
            context_, WickExcitationLayout<rank>(no_, nv_),
            ProjectSeed(b, residual_seed[b], canonical_[b]->Handle()).AsConst(),
            std::get<b>(target)->Handle(), panel_.Span());
      }
    });
  }

  static Plan::Adjoints BindFieldBars(const FieldAdjoints& field_bars) {
    typename Plan::Adjoints bars{};
    for (std::size_t i = 0; i < field_bars.size(); ++i) {
      std::visit([&](auto view) { bars[i] = view; }, field_bars[i]);
    }
    return bars;
  }

  Plan::Adjoints ClearProjected(PackedCotangents& projected) {
    typename Plan::Adjoints bars{};
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      if (maps_[b]) {
        Fill(context_, projected.targets[b], T{});
        bars[20 + b] = std::get<b>(projected.models)->Handle();
      }
    });
    return bars;
  }

  void PullProjected(T energy_seed, const PackedBank& seeds,
                     PackedCotangents& projected) {
    const auto bars = ClearProjected(projected);
    WithEpoch(
        [&] { PullPackedSeeds(energy_seed, bars, seeds, projected.Sinks()); },
        native_, seeds, projected.values);
  }

  Plan::Adjoints ClearCotangents(const FieldAdjoints& field_bars) {
    PrepareAmbientOutput();
    auto bars = BindFieldBars(field_bars);
    Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      if (maps_[b]) {
        auto output = std::get<b>(output_)->Handle();
        Fill(context_, output, T{});
        bars[20 + b] = output;
      }
    });
    return bars;
  }

  void PullResident(T energy_seed, const FieldAdjoints& field_bars) {
    const auto bars = ClearCotangents(field_bars);
    WithEpoch(
        [&] {
          equations_->VjpInto(energy_seed, Read(work_), bars, Cached(), nullptr,
                              {}, kPSACanonicalTile);
        },
        native_, output_);
  }

  void PullMixed(T energy_seed, T energy_seed_direction,
                 const Fields& field_direction, bool seed_direction,
                 const FieldAdjoints& field_bars) {
    const auto dot =
        seed_direction ? Read(seed_direction_) : typename Plan::Seeds{};
    const auto bars = ClearCotangents(field_bars);
    WithEpoch(
        [&] {
          equations_->VjpJvpInto(energy_seed, energy_seed_direction,
                                 Read(work_), seed_direction ? &dot : nullptr,
                                 Plan::Bind(field_direction, Read(direction_)),
                                 bars, Cached(), kPSACanonicalTile);
        },
        native_, direction_, output_);
  }

  template <std::size_t b, std::size_t rank>
  void ReadPackedSeed(const Plan::Seeds& models, const PackedBank& seeds,
                      std::size_t tile, NDArray<T> target) {
    const PSAAmbientTileSource<T, rank> source{
        std::get<b>(models), seeds[b]->Handle(), panel_.Span()};
    source.ReadCanonical(tile, target);
  }

  void PullStreamed(T energy_seed, const FieldAdjoints& field_bars,
                    const PackedBank& seeds) {
    const auto bars = ClearCotangents(field_bars);
    WithEpoch([&] { PullPackedSeeds(energy_seed, bars, seeds, {}); }, native_,
              seeds, output_);
  }

  void PullPackedSeeds(T energy_seed, const Plan::Adjoints& bars,
                       const PackedBank& seeds,
                       std::span<const WickTileSink<T>> sinks) {
    const auto models = Read(native_);
    equations_->VjpInto(
        energy_seed, models, bars, Cached(),
        [&]<std::size_t b, std::size_t rank>(std::size_t tile,
                                             NDArray<T> target) {
          ReadPackedSeed<b, rank>(models, seeds, tile, target);
        },
        sinks, kPSACanonicalTile);
  }

  template <bool adjoint, class Emit>
  void ForEachCanonicalOutput(const Emit& emit) {
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (maps_[b]) {
        const auto canonical = canonical_[b]->Handle();
        TransferPSARepresentatives<adjoint, adjoint>(
            context_, WickExcitationLayout<rank>(no_, nv_),
            std::get<b>(output_)->Handle().AsConst(), canonical, panel_.Span());
        emit(b, canonical.AsConst());
      }
    });
  }

  void PublishCotangents(const CompactAdjoints& amplitude_bars) {
    ForEachCanonicalOutput<true>([&](std::size_t b, auto canonical) {
      maps_[b]->ExpandVjpInto(canonical, amplitude_bars[b], panel_.Span());
    });
  }

  template <bool adjoint, class ReadTile>
  void LoadInputTiles(PackedBank& packed, std::span<T> tile,
                      const ReadTile& read) {
    for (std::size_t b = 0; b < kBlocks; ++b) {
      if (maps_[b]) {
        maps_[b]->template ExpandLocalTiles<adjoint>(
            packed[b]->Handle(), panel_.Span(), tile,
            [&](std::size_t id, std::span<T> values) { read(b, id, values); });
      }
    }
  }

  template <bool adjoint, class EmitTile>
  void WriteCompactTiles(const PackedBank& packed, std::span<T> tile,
                         const EmitTile& emit) {
    for (std::size_t b = 0; b < kBlocks; ++b) {
      if (maps_[b]) {
        maps_[b]->template ProjectTiles<adjoint>(
            packed[b]->Handle(), panel_.Span(), tile,
            [&](std::size_t id, std::span<T> values) { emit(b, id, values); });
      }
    }
  }

  void CheckCompact(const auto& views,
                    const FieldAdjoints* field_bars = nullptr,
                    bool payload = true) const {
    std::array<std::uint64_t, kBlocks> identities{};
    context_.Validate([&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        const auto view = views[b];
        const auto& layout = view.Descriptor();
        ArrayRequire(
            &layout.Context() == &context_ && layout.HasPayload() == payload &&
                layout.State() == GlobalArrayState::kComplete &&
                !layout.RemoteAccessOpen() && !view.IsConjugated() &&
                layout.Distribution() != GlobalArrayDistribution::kReplicated,
            ArrayErrorCode::kLayout);
        GlobalArrayMatchLayout(view, compact_[b]);
        identities[b] = layout.Identity();
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(views)>,
                                     CompactAdjoints>) {
          const auto storage = std::as_bytes(layout.LocalStorage());
          for (const auto previous : std::span(views).first(b)) {
            previous.Descriptor().CheckScratch(storage);
          }
          if (field_bars) {
            for (const auto& slot : *field_bars) {
              std::visit(
                  [&](auto field) {
                    if (field.IsBound()) {
                      field.Descriptor().CheckScratch(storage);
                    }
                  },
                  slot);
            }
          }
        }
      }
    });
    context_.MatchWords(identities);
  }

  static Plan::Seeds Read(const Bank& bank) {
    return std::apply(
        [](const auto&... block) {
          return typename Plan::Seeds{
              (block ? block->Handle() : decltype(block->Handle()){})...};
        },
        bank);
  }
  static Plan::Residuals Write(Bank& bank) {
    return std::apply(
        [](auto&... block) {
          return typename Plan::Residuals{
              (block ? block->Handle() : decltype(block->Handle()){})...};
        },
        bank);
  }

  template <class Work, class... Banks>
  decltype(auto) WithEpoch(const Work& run, Banks&... banks) {
    const auto visit = [&](const auto& task) {
      const auto bank = [&](auto& values) {
        std::apply([&](auto&... block) { (task(block), ...); }, values);
      };
      bank(packed_right_);
      (bank(banks), ...);
    };
    const auto close = [&] {
      visit([](auto& block) {
        if (block && block->Descriptor().RemoteAccessOpen()) {
          block->Handle().CloseRemoteAccess();
        }
      });
    };
    try {
      if (context_.Size() > 1) {
        visit([](auto& block) {
          if (block && block->Descriptor().HasPayload()) {
            block->Handle().OpenRemoteAccess();
          }
        });
      }
      if constexpr (std::is_void_v<decltype(run())>) {
        run();
        close();
      } else {
        const auto value = run();
        close();
        return value;
      }
    } catch (...) {
      close();
      throw;
    }
  }

  void ExpandInto(const Compact& source, Bank& target) {
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (maps_[b]) {
        const bool packed = &target == &native_ && packed_right_[b];
        const auto canonical =
            (packed ? packed_right_[b] : canonical_[b])->Handle();
        maps_[b]->ExpandInto(source[b], canonical, panel_.Span());
        if (!packed) {
          TransferPSARepresentatives<true>(
              context_, WickExcitationLayout<rank>(no_, nv_),
              canonical.AsConst(), std::get<b>(target)->Handle(),
              panel_.Span());
        }
      }
    });
  }
  void ProjectInto(const CompactAdjoints& target) {
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (maps_[b]) {
        const auto canonical = canonical_[b]->Handle();
        TransferPSARepresentatives<false>(
            context_, WickExcitationLayout<rank>(no_, nv_),
            std::get<b>(output_)->Handle().AsConst(), canonical, panel_.Span());
        maps_[b]->ProjectInto(canonical.AsConst(), target[b], panel_.Span());
      }
    });
  }

  ExecutionContext& context_;
  BudgetAllocator<> budget_;
  Compact compact_;
  const bool stream_seed_;
  std::size_t no_ = 0, nv_ = 0;
  Bank native_, work_, output_, direction_, seed_direction_;
  bool work_ready_ = false, output_ready_ = false, directional_ready_ = false;
  PackedBank canonical_, packed_right_;
  std::array<std::optional<DistributedPSACoupling<T>>, kBlocks> maps_;
  decltype(Sources(std::make_index_sequence<kBlocks>{})) right_sources_;
  std::array<WickTileSource<T>, kBlocks> bindings_{};
  std::size_t cache_room_ = 0, cache_stride_ = 0;
  Buffer<typename Cache::Key> cache_keys_;
  Buffer<T> cache_values_;
  std::optional<Cache> cache_;
  Buffer<T> panel_;
  std::optional<Plan> equations_;
};

template <LapackScalar T, class Provider, class Couplings>
std::size_t DistributedPSAHierarchyResult<T, Provider, Couplings>::SolveLambda(
    ExecutionContext& context, Allocator allocator, std::size_t limit,
    const Fields& fields, std::array<std::size_t, 3> domains, std::size_t width,
    const LinearSolverOptions& options, EinsumExecutionPolicy execution,
    const FieldAdjoints& gradients,
    const DistributedPSAHierarchyResult* previous,
    [[maybe_unused]] ScratchSession* files, [[maybe_unused]] bool force_disk,
    const ArchivedRight* archived, bool verify_seed,
    [[maybe_unused]] ArchivedLeft* archived_left) {
  auto& report = left_report_.emplace();
  report.output_valid = false;
  if (!Converged()) {
    report.status = SolverStatus::kInvalidAssumption;
    return local_bytes_;
  }
  if (!report_.occupied || !report_.virtuals) {
    report.status = SolverStatus::kConverged;
    report.Verify(0.);
    report.output_valid = true;
    return local_bytes_;
  }

  using Response = DistributedPSAHierarchyResponse<T, Provider, Couplings>;
  using Space = GlobalArraySolverSpace<T, double>;
  typename Response::Compact models;
  for (std::size_t b = 0; b < kBlocks; ++b) {
    models[b] = archived ? archived->models[b] : blocks_[b]->Handle().AsConst();
  }
  const auto [specs, layout, payload, metadata] =
      Response::SolverLayout(context, models);
  if (std::ranges::all_of(models,
                          [](auto model) { return model.Size() == 0; })) {
    report.status = SolverStatus::kConverged;
    report.Verify(0.);
    report.output_valid = true;
    return ArraySizeAdd(local_bytes_, layout.Bytes());
  }
  const auto record = [&] {
    report_.adjoint_workspace_bytes = report.backing_bytes;
    report_.adjoint_workspace_vectors = report.capacity;
    report_.adjoint_basis_spill_bytes = report.scratch_written_bytes;
    report_.adjoint_basis_reload_bytes = report.scratch_read_bytes;
    report_.adjoint_rhs_spill_bytes = report.scratch_rhs_written_bytes;
    report_.adjoint_rhs_reload_bytes = report.scratch_rhs_read_bytes;
    report_.external_payload_bytes =
        std::max(report_.external_payload_bytes, report.scratch_external_bytes);
  };
#if defined(AUTOQC_USE_HDF5)
  if (archived_left) {
    context.Require(archived && !previous, ArrayErrorCode::kLayout);
    BudgetAllocator scratch(allocator, limit);
    const auto a = scratch.GetAllocator();
    report =
        WithPSAGmresCache(context, scratch, *owner_, archived_left->files, [&] {
          Response response(context, a, fields, models, domains, width,
                            scratch.AvailableBytes(), execution, true,
                            archived->sources, true);
          using Rows = DiskKrylovRows<T>;
          std::size_t allocations = 0;
          const auto solved = response.SolveLambdaTiles(
              models, layout, options, archived_left->files, scratch,
              allocations,
              [&](const Rows& file, auto initial) {
                file.ForBlocks([&](auto first, auto values, auto) {
                  std::ranges::fill(values, T{});
                  file.Write(initial, first, values);
                });
              },
              [&](const Rows& file, auto row) {
                std::array<T, kCompactTileSize> tile;
                response.template LoadInputTiles<true>(
                    response.canonical_, tile,
                    [&](std::size_t b, auto id, std::span<T> values) {
                      file.Read(row,
                                Response::TileOffset(layout, models, b, id),
                                values);
                    });
                const auto bars = Response::BindFieldBars(gradients);
                response.WithEpoch(
                    [&] {
                      response.PullPackedSeeds(T{1}, bars, response.canonical_,
                                               {});
                    },
                    response.native_, response.canonical_);
              },
              &archived_left->solution);
          context.Require(scratch.Stats().allocations == allocations,
                          ArrayErrorCode::kWorkspace);
          return solved;
        });
    record();
    return ArraySizeAdd(local_bytes_, scratch.Stats().peak_bytes);
  }
#endif
  const auto persistent = ArraySizeAdd(metadata, layout.Bytes());
  Buffer<T> left;
  context.Validate([&] {
    ArrayRequire(persistent <= limit, ArrayErrorCode::kWorkspace);
    auto memory = layout.Allocate(owner_->GetAllocator());
    ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
    left = std::move(memory).Value();
    std::ranges::fill(left.Span(), T{});
  });
  if (previous) {
#if defined(AUTOQC_USE_HDF5)
    if (previous->parked_) {
      previous->ReadParkedRoot(
          context, allocator, limit - persistent, [&](const auto& read) {
            for (std::size_t b = 0; b < kBlocks; ++b) {
              const auto values = layout.Bind(left.Span(), b);
              ArrayRequire(
                  models[b].Size() == previous->parked_->shapes[b] &&
                      values.size() == previous->parked_->offsets[b + 1] -
                                           previous->parked_->offsets[b],
                  ArrayErrorCode::kLayout);
              read(true, b, 0, values);
            }
          });
    } else
#endif
    {
      context.Validate([&] {
        for (std::size_t b = 0; b < kBlocks; ++b) {
          const auto source = previous->left_blocks_[b]->Handle();
          GlobalArrayMatchLayout(models[b], source);
          std::ranges::copy(source.Descriptor().LocalStorage(),
                            layout.Bind(left.Span(), b).begin());
        }
      });
    }
  }
  BudgetAllocator scratch(allocator, limit - persistent);
  const auto a = scratch.GetAllocator();
  Buffer<T> seed, bar, rhs;
  std::array<std::optional<GlobalArray<T, 1>>, kBlocks> seeds, bars, outputs;
  typename Response::Compact input, output_models;
  typename Response::CompactAdjoints output;
  for (std::size_t b = 0; b < kBlocks; ++b) {
    output_models[b] = outputs[b]
                           .emplace(context, owner_->GetAllocator(), specs[b],
                                    layout.Bind(left.Span(), b))
                           .Handle()
                           .AsConst();
  }
  const auto prepare_vectors = [&] {
    context.Validate([&] {
      const auto allocate = [&] {
        auto values = layout.Allocate(a);
        ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
        return std::move(values).Value();
      };
      seed = allocate();
      bar = allocate();
    });
    for (std::size_t b = 0; b < kBlocks; ++b) {
      input[b] = seeds[b]
                     .emplace(context, a, specs[b], layout.Bind(seed.Span(), b))
                     .Handle()
                     .AsConst();
      output[b] = bars[b]
                      .emplace(context, a, specs[b], layout.Bind(bar.Span(), b))
                      .Handle();
    }
  };
  bool tiled = false;
#if defined(AUTOQC_USE_HDF5)
  const auto release_vectors = [&] {
    for (std::size_t b = 0; b < kBlocks; ++b) {
      seeds[b].reset();
      bars[b].reset();
    }
    seed = {};
    bar = {};
  };
  try {
    prepare_vectors();
  } catch (const ArrayError& error) {
    if (!files || error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    release_vectors();
    tiled = true;
  }
#else
  prepare_vectors();
#endif
  const auto space = Response::MakeSolverSpace(
      context, layout.elements - payload, output_models);
  auto solver = options;
  solver.restart = std::min(solver.restart, space.Dimension());
  std::optional<Response> equations;
  const auto prepare_equations = [&](bool pack_right, bool ambient = true) {
    equations.emplace(
        context, a, fields, models, domains, width, scratch.AvailableBytes(),
        execution, pack_right,
        archived ? archived->sources : std::span<const WickTileSource<T>>{},
        pack_right);
    if (!ambient) {
      return;
    }
    try {
      equations->PrepareAmbientOutput();
      if (!equations->stream_seed_) {
        equations->PrepareAmbientWork();
      }
    } catch (...) {
      equations.reset();
      throw;
    }
  };
  const auto pullback = [&](T energy) {
    std::ranges::fill(bar.Span(), T{});
    equations->VjpInto(energy, input, {}, output);
  };
  std::size_t allocations = 0;
  const auto form_rhs = [&](auto b) {
    equations->PreparePackedRightCache(scratch.AvailableBytes());
    allocations = scratch.Stats().allocations;
    std::ranges::fill(seed.Span(), T{});
    pullback(T{1});
    std::ranges::transform(bar.Span(), b.data(), [](T x) { return -x; });
    return SolverStatus::kConverged;
  };
  const auto action = [&](auto x, auto y) {
    if (x.data() != seed.Data()) {
      std::copy_n(x.data(), x.Size(), seed.Data());
    }
    pullback(T{});
    if (y.data() != bar.Data()) {
      std::ranges::copy(bar.Span(), y.data());
    }
  };
  const auto publish = [&](const FieldAdjoints& field_bars) {
    std::ranges::copy(left.Span(), seed.Span().begin());
    std::ranges::fill(bar.Span(), T{});
    equations->VjpInto(T{1}, input, field_bars, output);
  };
  bool reused_seed = false, checked_seed = false;
  if (verify_seed && previous && !tiled) {
    try {
      prepare_equations(force_disk);
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
    if (equations) {
      equations->PreparePackedRightCache(scratch.AvailableBytes());
      allocations = scratch.Stats().allocations;
      publish({});
      checked_seed = true;
      const auto residual =
          space.Norm(NDArray<const T, 1>(bar.Span(), {bar.Size()}));
      // The absolute tolerance certifies the physical residual without a RHS.
      reused_seed =
          std::isfinite(residual) && residual <= solver.tolerance.absolute;
      if (reused_seed) {
        report.status = SolverStatus::kConverged;
        report.initial_residual = residual;
        report.threshold = solver.tolerance.absolute;
        report.Verify(residual);
      } else {
        equations.reset();
      }
    }
  }
  if (!reused_seed) {
    const NDArray<T, 1> x(left.Span(), {left.Size()});
    Buffer<std::byte> backing;
    std::optional<SolverWorkspacePlan<Space>> memory;
    const auto prepare_resident = [&] {
      context.Validate([&] {
        auto values = layout.Allocate(a);
        ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
        rhs = std::move(values).Value();
        memory.emplace(
            GmresWorkspace(space, solver, scratch.AvailableBytes(), true));
        auto workspace = memory->Allocate(a);
        ArrayRequire(bool(workspace), ArrayErrorCode::kWorkspace);
        backing = std::move(workspace).Value();
      });
      prepare_equations(false);
    };
#if defined(AUTOQC_USE_HDF5)
    bool disk = force_disk || tiled;
    if (!disk) {
      try {
        prepare_resident();
      } catch (const ArrayError& error) {
        if (!files || error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        rhs = {};
        backing = {};
        disk = true;
      }
    }
    if (disk) {
      context.Require(files != nullptr, ArrayErrorCode::kLayout);
      report = WithPSAGmresScratch(
          context, scratch, *owner_, *files, [&](ScratchSession& basis) {
            if (!tiled) {
              try {
                prepare_equations(true);
              } catch (const ArrayError& error) {
                if (error.Code() != ArrayErrorCode::kWorkspace) {
                  throw;
                }
                tiled = true;
              }
              if (!tiled) {
                bool fits = false;
                context.Validate([&] {
                  fits = DiskIdentityGmresMinimumBytes(space, solver) <=
                         scratch.AvailableBytes();
                });
                tiled = context.MaxCount(!fits) != 0;
              }
            }
            if (!tiled) {
              return DiskIdentityGmresInto(space, action, x, solver, basis, a,
                                           scratch.AvailableBytes(), force_disk,
                                           form_rhs);
            }
            equations.reset();
            release_vectors();
            prepare_equations(true, false);
            using Rows = DiskKrylovRows<T>;
            return equations->SolveLambdaTiles(
                output_models, layout, solver, basis, scratch, allocations,
                [&](const Rows& file, auto initial) {
                  if (layout.elements) {
                    file.Write(initial, 0, left.Span());
                  }
                },
                [&](const Rows& file, auto row) {
                  if (layout.elements) {
                    file.Read(row, 0, left.Span());
                  }
                });
          });
    } else
#else
    prepare_resident();
#endif
    {
      SolverWorkspace krylov(*memory, space, backing.Span());
      const NDArray<T, 1> b(rhs.Span(), {rhs.Size()});
      form_rhs(b);
      report = GlobalArrayFgmresInto(space, action, IdentityPreconditioner{},
                                     b.AsConst(), x, solver, krylov);
    }
  }
  if (checked_seed) {
    ++report.work.a_calls;
    ++report.work.a_vectors;
    ++report.work.verification_vectors;
  }
  report.output_valid =
      report.status == SolverStatus::kConverged && report.final_verified;
  if (report.output_valid &&
      std::ranges::any_of(gradients, [](const auto& slot) {
        return std::visit([](auto view) { return view.IsBound(); }, slot);
      })) {
#if defined(AUTOQC_USE_HDF5)
    if (tiled) {
      std::array<T, kCompactTileSize> tile;
      equations->template LoadInputTiles<true>(
          equations->canonical_, tile,
          [&](std::size_t b, std::size_t id, std::span<T> values) {
            const auto input = output_models[b].LocalTile(id);
            std::ranges::copy(input.View().Storage(), values.begin());
          });
      const auto bars = Response::BindFieldBars(gradients);
      equations->WithEpoch(
          [&] {
            equations->PullPackedSeeds(T{1}, bars, equations->canonical_, {});
          },
          equations->native_, equations->canonical_);
    } else
#endif
    {
      publish(gradients);
    }
  }
  context.Require(scratch.Stats().allocations == allocations,
                  ArrayErrorCode::kWorkspace);
  record();
  const auto peak = ArraySizeAdd(
      local_bytes_, ArraySizeAdd(persistent, scratch.Stats().peak_bytes));
  if (report.output_valid) {
    left_ = std::move(left);
    left_blocks_ = std::move(outputs);
    local_bytes_ = ArraySizeAdd(local_bytes_, persistent);
  }
  return peak;
}

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_PSA_RESPONSE_HPP
