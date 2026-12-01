#ifndef AUTOQC_AO2MO_STORAGE_HPP
#define AUTOQC_AO2MO_STORAGE_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/distributed.hpp"
#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"

namespace autoqc {

// Caller admits the rectangular AO window against a complete stored row.
template <AO2MOScalar T>
static void ReadAO2MOPackedPairPanel(const T* values, std::size_t k,
                                     std::size_t l, NDArray<T, 2> panel) {
  auto* target = panel.data();
  const auto strides = panel.strides();
  // Prepared rectangles are in bounds; use triangular row
  // intervals, as in the local symmetry packer.
  for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
    const auto a = k + i;
    const auto lower = l <= a ? std::min(panel.shape()[1], a - l + 1) : 0;
    auto* strip = target + i * strides[0];
    auto address = PairCount(a, PairKind::kSymmetric) + l;
    for (std::size_t j = 0; j < lower; ++j) {
      strip[j * strides[1]] = values[address + j];
    }
    address = PairCount(l + lower, PairKind::kSymmetric) + a;
    for (std::size_t j = lower; j < panel.shape()[1]; ++j) {
      strip[j * strides[1]] = values[address];
      address += l + j + 1;
    }
  }
}

#if defined(AUTOQC_USE_HDF5)
template <AO2MOScalar T>
static void ReadAO2MOPackedPairPanel(HdfDataset<T, 2>& half, std::size_t row,
                                     std::size_t k, std::size_t l,
                                     NDArray<T, 2> panel, IOPlan<T, 2>& io) {
  for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
    const auto lower =
        l <= k + i ? std::min(panel.shape()[1], k + i - l + 1) : 0;
    if (lower != 0) {
      auto strip = panel.SliceAxis(0, NDArraySlice::Range(i, i + 1))
                       .SliceAxis(1, NDArraySlice::Range(0, lower));
      half.ReadBlockInto({row, PairIndex(k + i, l, PairKind::kSymmetric)},
                         strip, io);
    }
  }
  const auto transposed = panel.TransposeView({1, 0});
  for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
    const auto upper = k < l + j ? std::min(panel.shape()[0], l + j - k) : 0;
    if (upper != 0) {
      auto strip = transposed.SliceAxis(0, NDArraySlice::Range(j, j + 1))
                       .SliceAxis(1, NDArraySlice::Range(0, upper));
      half.ReadBlockInto({row, PairIndex(l + j, k, PairKind::kSymmetric)},
                         strip, io);
    }
  }
}

// Handle one phase of a disposable RankLocal half. A collective callback
// may relay blocks, while a local callback sees only its own shard.
template <AO2MOScalar T, class Work>
void WithAO2MOHalfDataset(ScratchSession& session, ScratchFileId id,
                          std::array<std::size_t, 2> shape,
                          std::uint64_t generation, HdfFileMode mode,
                          bool collective, IOPlan<T, 2>& io, Work&& work,
                          HdfCacheLimits cache = {},
                          StorageFaults* faults = nullptr) {
  StorageRequire(session.Scope() == StorageScope::kRankLocal,
                 StorageErrorCode::kSchema);
  struct Dataset {
    HdfDataset<T, 2> data;
    Dataset(ScratchFile& file, std::array<std::size_t, 2> dimensions,
            bool create)
        : data(create ? file.Create<T, 2>("half", {dimensions})
                      : file.Open<T, 2>("half")) {}
  };
  {
    const bool create = mode == HdfFileMode::kCreateExclusive;
    auto file = session.Open(id, mode, create ? generation : 0, cache, faults);
    auto& context = file.File().Context();
    std::optional<Dataset> dataset;
    const auto close = [&](bool flush) {
      context.Validate([&] {
        if (dataset) {
          dataset->data.Close();
        }
      });
      dataset.reset();
      if (flush) {
        CollectivePhase(context, [&] { file.Flush(); });
      }
      CollectivePhase(context, [&] { file.Close(); });
    };
    try {
      context.MatchWords(std::array<std::uint64_t, 3>{
          shape[1], generation, std::same_as<T, double> ? 0U : 1U});
      context.Validate([&] {
        ArrayRequire(generation != 0 && file.File().Generation() == generation,
                     ArrayErrorCode::kLayout);
        (void)ArrayMultiply(ArrayProduct(shape), sizeof(T));
        dataset.emplace(file, shape, create);
        ArrayRequire(dataset->data.Describe().shape == shape,
                     ArrayErrorCode::kShape);
      });
      if (collective) {
        CollectivePhase(context, [&] { work(dataset->data, io); });
      } else {
        context.Validate([&] { work(dataset->data, io); });
      }
      close(mode != HdfFileMode::kReadOnly);
    } catch (...) {
      const auto failure = std::current_exception();
      close(false);
      std::rethrow_exception(failure);
    }
  }
}

// Complete, flush and close the primal before the consuming phase. The
// optional writable phase may replace a row only after its last primal read.
template <AO2MOScalar T, class Produce, class Consume>
void WithAO2MOHalfFile(ScratchSession& session, ScratchFileId id,
                       std::array<std::size_t, 2> shape,
                       std::uint64_t generation, IOPlan<T, 2>& io,
                       Produce&& produce, Consume&& consume,
                       HdfCacheLimits cache = {},
                       StorageFaults* faults = nullptr, bool replace = false) {
  WithAO2MOHalfDataset<T>(session, id, shape, generation,
                          HdfFileMode::kCreateExclusive, true, io, produce,
                          cache, faults);
  WithAO2MOHalfDataset<T>(
      session, id, shape, generation,
      replace ? HdfFileMode::kReadWrite : HdfFileMode::kReadOnly, false, io,
      consume, cache, faults);
}
#endif  // AUTOQC_USE_HDF5

struct AO2MOGtoOutcoreOptions {
  std::size_t tile = 64, ao_panel = 128, row_tile = 32;
  std::size_t half_cache_bytes = 1024UZ * 1024, io_bytes = 8UZ * 1024 * 1024;
  HdfCacheLimits cache{};
  bool allow_spill = HdfStorageAvailable(), fixed_row_tile = false;
  // Publish canonical p>=q rows in triangular order for identical real
  // bra selections. The request shape remains the full logical shape.
  bool symmetric_bra = false, require_half_cache = false;
};

// Prepared exact scalar-Coulomb source -> owner-local half -> bounded MO
// batches. The caller owns the plan/Mole, scratch session and final sink.
// No full AO tensor, half, or MO output is implicitly made resident.
template <AO2MOScalar T, std::size_t spins = 1>
  requires(spins == 1 || spins == 2)
class AO2MOGtoOutcoreWorkspace {
 public:
  using Request = AO2MORequest<T, T, T, T>;
  using Source = AO2MOGtoHalfWorkspace<T, spins>;
  using Pair = AO2MOPairWorkspace<T, spins>;
  struct Layout {
    AO2MOGtoOutcoreOptions options;
    GlobalArraySpec<2> relay;
    TensorMemoryPlan<T, 3> panels;
    std::array<std::size_t, 4> shape{};
    std::size_t n = 0, pairs = 0, local_rows = 0, controlled_bytes = 0;
    std::size_t external_bytes = 0, source_external_bytes = 0;
    std::size_t source_bytes = 0, pair_bytes = 0;
    std::size_t boundary_count = 0;
    bool caches_rows = false, unbounded_external = false;
  };
  static Layout Query(const ExecutionContext& context, const GtoPlan& plan,
                      MoleView molecule,
                      const std::array<Request, spins>& requests,
                      AO2MOGtoOutcoreOptions options = {},
                      std::size_t other_controlled_bytes = 0,
                      std::size_t external_bytes = 0) {
    const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpherical);
    const auto shape = requests[0].Shape();
    typename Source::Selections left, right, ket_left, ket_right;
    for (std::size_t spin = 0; spin < spins; ++spin) {
      requests[spin].Validate({frame, frame, frame, frame});
      ArrayRequire(requests[spin].Shape() == shape, ArrayErrorCode::kShape);
      left[spin] = std::get<0>(requests[spin].coefficients);
      right[spin] = std::get<1>(requests[spin].coefficients);
      ket_left[spin] = std::get<2>(requests[spin].coefficients);
      ket_right[spin] = std::get<3>(requests[spin].coefficients);
    }
    ArrayRequire(
        options.tile > 0 && options.ao_panel > 0 && options.row_tile > 0,
        ArrayErrorCode::kBounds);
    ArrayRequire(
        !options.allow_spill ||
            (options.cache.metadata_bytes >= 1024 &&
             options.cache.chunk_bytes > 0 && options.cache.sieve_bytes > 0),
        ArrayErrorCode::kWorkspace);
    ArrayRequire(!options.allow_spill || HdfStorageAvailable(),
                 ArrayErrorCode::kBackend);
    Layout layout;
    layout.options = options;
    layout.shape = shape;
    layout.n = frame.dimension;
    layout.pairs = PairCount(layout.n, PairKind::kSymmetric);
    const auto source =
        Source::Query(plan, molecule, left, right, options.ao_panel,
                      options.tile, options.symmetric_bra);
    const auto rows = options.symmetric_bra
                          ? PairCount(shape[0], PairKind::kSymmetric)
                          : ArrayMultiply(shape[0], shape[1]);
    const auto stripe =
        ArrayMultiply(as<std::size_t>(context.Size()), options.ao_panel);
    layout.relay = {.shape = {rows, stripe},
                    .tile_shape = {options.row_tile, stripe},
                    .distribution = GlobalArrayDistribution::kCyclic};
    const auto ga = GlobalArray<T, 2>::Query(context, layout.relay);
    layout.local_rows = ga.elements / stripe;
    layout.source_bytes = source.Bytes();
    layout.source_external_bytes = source.external_bytes;
    layout.unbounded_external = source.unbounded_external;
    layout.pair_bytes =
        Pair::Query(ket_left, ket_right, options.tile, options.row_tile)
            .Bytes();
    layout.boundary_count = PlanBoundaries(molecule, options.ao_panel);

    layout.panels.Add(std::array{rows, options.ao_panel});
    layout.panels.Add(std::array{context.Size() == 1 ? 0UZ : options.ao_panel});
    const auto cache_rows = options.require_half_cache
                                ? std::min(layout.local_rows, options.row_tile)
                                : options.row_tile;
    const auto cache_elements = ArrayMultiply(layout.pairs, cache_rows);
    layout.caches_rows =
        options.allow_spill &&
        (options.require_half_cache ||
         ArrayMultiply(cache_elements, sizeof(T)) <= options.half_cache_bytes);
    layout.panels.Add(std::array{layout.caches_rows ? cache_elements : 0UZ});
    // IO bytes are a ceiling; retain capacity for every planned transfer.
    const auto batch = std::min(rows, options.row_tile);
    const auto io_elements = std::max(
        {1UZ, std::min(options.tile, layout.n),
         ArrayMultiply(batch, std::min(layout.pairs, options.ao_panel)),
         layout.caches_rows ? ArrayMultiply(batch, layout.pairs) : 0UZ,
         ArrayProduct(std::array{batch, std::min(options.tile, shape[2]),
                                 std::min(options.tile, shape[3])})});
    constexpr auto kIoWordBytes =
        sizeof(T) +
        (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0);
    layout.options.io_bytes =
        options.allow_spill ? std::min(options.io_bytes,
                                       ArrayMultiply(io_elements, kIoWordBytes))
                            : 0;
    layout.controlled_bytes = ArraySizeAdd(
        sizeof(AO2MOGtoOutcoreWorkspace),
        ArraySizeAdd(
            layout.source_bytes - sizeof(Source),
            ArraySizeAdd(
                layout.pair_bytes,
                ArraySizeAdd(layout.panels.Bytes(),
                             context.Size() == 1 ? 0UZ : ga.TotalBytes()))));
    layout.controlled_bytes =
        ArraySizeAdd(layout.controlled_bytes,
                     ArrayMultiply(layout.boundary_count, sizeof(std::size_t)));
    layout.controlled_bytes =
        ArraySizeAdd(layout.controlled_bytes, other_controlled_bytes);
    std::size_t cache = 0;
    if (options.allow_spill) {
      cache = ArraySizeAdd(options.cache.chunk_bytes,
                           ArraySizeAdd(options.cache.metadata_bytes,
                                        options.cache.sieve_bytes));
      const auto io = IOPlan<T, 2>::Query(layout.options.io_bytes);
      layout.controlled_bytes =
          ArraySizeAdd(layout.controlled_bytes,
                       ArraySizeAdd(io.packed_bytes, io.converted_bytes));
    }
    layout.external_bytes = ArraySizeAdd(
        ArraySizeAdd(external_bytes, layout.source_external_bytes), cache);
    return layout;
  }
  template <class Plan, class Additional = std::size_t>
    requires(std::same_as<std::remove_cvref_t<Plan>, GtoPlan> &&
             std::is_lvalue_reference_v<Plan &&>)
  AO2MOGtoOutcoreWorkspace(ExecutionContext& context, Plan&& plan,
                           MoleView molecule,
                           const std::array<Request, spins>& requests,
                           Allocator allocator, std::size_t byte_limit,
                           AO2MOGtoOutcoreOptions options = {},
                           Additional additional = {},
                           std::size_t external_bytes = 0,
                           EinsumExecutionPolicy execution = {})
      : budget_(allocator, byte_limit),
        context_(context),
        source_{plan.Key(), 1},
        execution_(execution) {
    context_.Validate([&] {
      ValidateExecution();
      byte_limit = std::min({byte_limit, context_.MemoryLimit(),
                             MoleMemoryBytes(molecule.max_memory)});
    });
    for (const auto& request : requests) {
      const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpherical);
      MatchAO2MORequest(context_, source_, {frame, frame, frame, frame},
                        request);
    }
    context_.MatchWords(std::array<std::uint64_t, 13>{
        spins, options.tile, options.ao_panel, options.row_tile,
        options.half_cache_bytes, options.io_bytes, options.cache.chunk_bytes,
        options.cache.metadata_bytes, options.cache.sieve_bytes,
        options.allow_spill, options.fixed_row_tile, options.symmetric_bra,
        options.require_half_cache});
    constexpr auto minimum_io =
        sizeof(T) +
        (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0);
    std::size_t other_controlled_bytes = 0;
    for (;;) {
      std::size_t deficit = 0;
      context_.Validate([&] {
        layout_ = Query(context_, plan, molecule, requests, options, 0,
                        external_bytes);
        if constexpr (std::convertible_to<Additional, std::size_t>) {
          other_controlled_bytes = additional;
        } else {
          other_controlled_bytes = additional(layout_);
        }
        layout_.controlled_bytes =
            ArraySizeAdd(layout_.controlled_bytes, other_controlled_bytes);
        const auto total =
            ArraySizeAdd(layout_.controlled_bytes, layout_.external_bytes);
        deficit = total > byte_limit ? total - byte_limit : 0;
      });
      const auto excess = context_.MaxCount(deficit);
      if (excess == 0) {
        break;
      }
      const auto io_bytes = layout_.options.io_bytes / minimum_io * minimum_io;
      if (options.allow_spill && !options.require_half_cache &&
          options.half_cache_bytes > 0) {
        options.half_cache_bytes = 0;
      } else if (io_bytes >= minimum_io && excess <= io_bytes - minimum_io) {
        // Keep the numerical layout: smaller tiles can need more GA metadata.
        options.io_bytes = io_bytes - excess;
      } else {
        context_.Require(options.tile > 1 || options.ao_panel > 1 ||
                             (!options.fixed_row_tile && options.row_tile > 1),
                         ArrayErrorCode::kWorkspace);
        options.tile = std::max(1UZ, options.tile / 2);
        options.ao_panel = std::max(1UZ, options.ao_panel / 2);
        if (!options.fixed_row_tile) {
          options.row_tile = std::max(1UZ, options.row_tile / 2);
        }
      }
    }
    context_.Validate([&] {
      auto reserved = budget_.ReserveBytes(ArraySizeAdd(
          sizeof(*this),
          ArraySizeAdd(other_controlled_bytes, layout_.external_bytes)));
      ArrayRequire(static_cast<bool>(reserved), ArrayErrorCode::kWorkspace);
      reserved_.emplace(std::move(reserved).Value());
      typename Source::Selections left, right, ket_left, ket_right;
      for (std::size_t spin = 0; spin < spins; ++spin) {
        left[spin] = std::get<0>(requests[spin].coefficients);
        right[spin] = std::get<1>(requests[spin].coefficients);
        ket_left[spin] = std::get<2>(requests[spin].coefficients);
        ket_right[spin] = std::get<3>(requests[spin].coefficients);
      }
      const auto resource = budget_.GetAllocator();
      first_.emplace(
          plan, molecule, left, right, resource,
          ArraySizeAdd(layout_.source_bytes, layout_.source_external_bytes),
          options.ao_panel, options.tile, execution_, options.symmetric_bra);
      second_.emplace(ket_left, ket_right, resource,
                      ArraySizeAdd(sizeof(Pair), layout_.pair_bytes),
                      options.tile, options.row_tile);
      panels_ = GtoAllocate<T>(resource, layout_.panels.elements);
      if (layout_.options.io_bytes) {
        io_.emplace(resource, layout_.options.io_bytes);
      }
      boundaries_ = GtoAllocate<std::size_t>(resource, layout_.boundary_count);
      (void)PlanBoundaries(molecule, options.ao_panel, boundaries_.Span());
    });
    if (context_.Size() > 1) {
      relay_.emplace(context_, budget_.GetAllocator(), layout_.relay,
                     byte_limit);
    }
  }
  const Layout& Memory() const& {
    return layout_;
  }
  const Layout& Memory() const&& = delete;
  IOPlan<T, 2>& IO() & {
    ArrayRequire(io_.has_value(), ArrayErrorCode::kWorkspace);
    return *io_;
  }
  std::size_t SourceQuartets() const {
    return quartets_;
  }
  MemoryStats Stats() const {
    return budget_.Stats();
  }
  typename Source::ShellCache PrepareSourceCache(Allocator allocator,
                                                 std::size_t bytes) const {
    return typename Source::ShellCache(*first_, allocator, bytes);
  }
  // Recompute the Coulomb values for the AO producer's reverse interval.
  std::size_t ReadCoulombPairsInto(std::size_t first, NDArray<double, 2> out) {
    ArrayCheckScratch(panels_.Span(), out);
    return first_->ReadCoulombPairsInto(first, out);
  }
  // Owner supplies each cotangent half block; the original AO producer receives
  // its whole MO-row panel. Both callbacks are synchronous and owner-local.
  // The caller retains/recomputes the half values needed by the numerical VJP.
  template <class Produce, class Consume>
  AO2MOHalfRelayReport RelayAdjointInto(std::uint64_t generation,
                                        Produce&& produce, Consume&& consume) {
    context_.Validate([&] {
      ValidateExecution();
      ArrayRequire(generation != 0, ArrayErrorCode::kLayout);
    });
    if (ArrayProduct(layout_.shape) == 0) {
      return {.generation = generation, .complete = true};
    }
    const auto rows = layout_.relay.shape[0];
    const auto width = layout_.options.ao_panel;
    auto values = layout_.panels.Bind(panels_.Span(), 0);
    const auto boundaries = boundaries_.Span();
    if (relay_) {
      return RelayAO2MOHalfAdjointInto(
          context_, relay_->Handle(), layout_.pairs,
          NDArray<T, 2>(values, {rows, width}),
          layout_.panels.Bind(panels_.Span(), 1), generation, produce, consume,
          kMaxAllocation, boundaries);
    }
    AO2MOHalfRelayReport report{.generation = generation};
    const Timer<> total;
    for (std::size_t first = 0; rows != 0 && first < layout_.pairs;) {
      const auto count = boundaries.empty()
                             ? std::min(width, layout_.pairs - first)
                             : boundaries[report.rounds + 1] - first;
      const NDArray<T, 2> panel(values, {rows, count});
      Timer<> phase;
      produce(0UZ, 0UZ, first, panel);
      report.produce_seconds += phase.Elapsed().wall;
      phase.Reset();
      consume(first, panel.AsConst());
      report.consume_seconds += phase.Elapsed().wall;
      ++report.rounds;
      first += count;
    }
    report.wall_seconds = total.Elapsed().wall;
    report.complete = true;
    return report;
  }
  // Sink is synchronous and owner-local. It must preflight its output/aliases
  // and resources, and cannot retain blocks or enter collective file calls.
  // Each owner row tile receives all its ket panels before the next tile.
  // In replace mode the sink receives the writable half tile as a fifth
  // argument. It may replace the values on the last ket panel only.
  template <bool replace = false, class Write>
  AO2MOHalfRelayReport ExecuteResident(
      std::uint64_t generation, Write&& write, std::span<T> resident_half,
      typename Source::ShellCache* cache = nullptr) {
    context_.Validate([&] {
      ArrayRequire(resident_half.size() ==
                       ArrayMultiply(layout_.local_rows, layout_.pairs),
                   ArrayErrorCode::kWorkspace);
    });
    return ExecuteHalf<replace>(generation, write, resident_half, kNoHalfFile,
                                cache);
  }

  template <class Consume>
  AO2MOHalfRelayReport RelayReplacedHalfInto(std::uint64_t generation,
                                             std::span<const T> resident,
                                             Consume&& consume) {
    context_.Validate([&] {
      ArrayRequire(
          resident.size() == ArrayMultiply(layout_.local_rows, layout_.pairs),
          ArrayErrorCode::kShape);
    });
    return RelayReplacedHalf(generation, resident, kNoHalfFile, consume);
  }

#if defined(AUTOQC_USE_HDF5)
  // Caller-owned resident_half holds complete leading rows of this rank.
  template <bool replace = false, class Write>
  AO2MOHalfRelayReport Execute(ScratchSession& session, ScratchFileId id,
                               std::uint64_t generation, Write&& write,
                               StorageFaults* faults = nullptr,
                               std::span<T> resident_half = {}) {
    context_.Validate([&] {
      ArrayRequire(&session.Context() == &context_ &&
                       session.Scope() == StorageScope::kRankLocal,
                   ArrayErrorCode::kLayout);
    });
    const auto disk = [&](std::size_t stored, auto& produce, auto& consume) {
      context_.Validate([&] {
        ArrayRequire(layout_.options.allow_spill, ArrayErrorCode::kWorkspace);
        (void)session.Path(id);
      });
      WithAO2MOHalfFile<T>(
          session, id, {stored, layout_.pairs}, generation, IO(),
          [&](auto& half, auto& io) {
            produce([&](std::size_t row, std::size_t first, auto block) {
              half.WriteBlock({row, first}, block, io);
            });
          },
          [&](auto& half, auto& io) {
            consume(
                [&](std::size_t row, auto block) {
                  half.ReadBlockInto({row, 0}, block, io);
                },
                [&](std::size_t row, std::size_t k, std::size_t l, auto panel) {
                  ReadAO2MOPackedPairPanel(half, row, k, l, panel, io);
                },
                [&](std::size_t row, auto block) {
                  half.WriteBlock({row, 0}, block, io);
                });
          },
          layout_.options.cache, faults, replace);
    };
    return ExecuteHalf<replace>(generation, write, resident_half, disk);
  }

  // The preceding writable half execution must have finished and closed its
  // file on every rank. The reopened suffix and resident prefix now hold bars.
  template <class Consume>
  AO2MOHalfRelayReport RelayReplacedHalfInto(ScratchSession& session,
                                             ScratchFileId id,
                                             std::uint64_t file_generation,
                                             std::uint64_t relay_generation,
                                             std::span<const T> resident,
                                             Consume&& consume) {
    std::size_t stored = 0;
    context_.Validate([&] {
      ArrayRequire(&session.Context() == &context_ &&
                       session.Scope() == StorageScope::kRankLocal &&
                       layout_.pairs && resident.size() % layout_.pairs == 0 &&
                       resident.size() / layout_.pairs <= layout_.local_rows,
                   ArrayErrorCode::kLayout);
      stored = layout_.local_rows - resident.size() / layout_.pairs;
    });
    AO2MOHalfRelayReport report;
    WithAO2MOHalfDataset<T>(
        session, id, {stored, layout_.pairs}, file_generation,
        HdfFileMode::kReadOnly, true, IO(),
        [&](auto& half, auto& io) {
          report = RelayReplacedHalf(
              relay_generation, resident,
              [&](std::size_t row, std::size_t first, auto block) {
                half.ReadBlockInto({row, first}, block, io);
              },
              consume);
        },
        layout_.options.cache);
    return report;
  }
#endif

 private:
  static constexpr auto kNoHalfFile = [](auto&&...) {
    ArrayRequire(false, ArrayErrorCode::kLayout);
  };

  template <class Read, class Consume>
  AO2MOHalfRelayReport RelayReplacedHalf(std::uint64_t generation,
                                         std::span<const T> resident,
                                         Read&& read, Consume& consume) {
    const auto pairs = layout_.pairs;
    const auto retained = pairs ? resident.size() / pairs : 0;
    return RelayAdjointInto(
        generation,
        [&](std::size_t, std::size_t row, std::size_t first,
            NDArray<T, 2> out) {
          const auto count = out.shape()[0];
          const auto keep =
              row < retained ? std::min(count, retained - row) : 0UZ;
          if (keep) {
            const NDArray<const T, 2> values(resident, {keep, out.shape()[1]},
                                             {as<std::ptrdiff_t>(pairs), 1},
                                             row * pairs + first);
            CopyInto(values, out.SliceAxis(0, NDArraySlice::Range(0, keep)));
          }
          if (keep < count) {
            read(row + keep - retained, first,
                 out.SliceAxis(0, NDArraySlice::Range(keep, count)));
          }
        },
        consume);
  }

  template <bool replace, class Write, class File>
  AO2MOHalfRelayReport ExecuteHalf(
      std::uint64_t generation, Write& write, std::span<T> resident_half,
      File&& file, typename Source::ShellCache* source_cache = nullptr) {
    context_.Validate([&] {
      ValidateExecution();
      ArrayRequire(generation != 0, ArrayErrorCode::kLayout);
      ArrayRequire(
          resident_half.empty() ||
              (layout_.pairs > 0 && resident_half.size() % layout_.pairs == 0 &&
               resident_half.size() / layout_.pairs <= layout_.local_rows),
          ArrayErrorCode::kShape);
      ArrayCheckScratch(resident_half,
                        NDArray<T, 1>(panels_.Span(), {panels_.Span().size()}));
      if constexpr (replace) {
        ArrayRequire(layout_.pairs != 0 &&
                         (layout_.caches_rows ||
                          resident_half.size() ==
                              ArrayMultiply(layout_.local_rows, layout_.pairs)),
                     ArrayErrorCode::kWorkspace);
      }
    });
    context_.MatchWords(std::array<std::uint64_t, 1>{generation});
    quartets_ = 0;
    if (ArrayProduct(layout_.shape) == 0) {
      return {.generation = generation, .complete = true};
    }
    AO2MOHalfRelayReport report;
    const Timer<> total;
    const auto publish = [&](std::size_t local, std::size_t r, std::size_t s,
                             NDArray<const T, 3> block,
                             NDArray<T, 2> half = {}) {
      const auto width = layout_.options.row_tile;
      const auto global = (local / width * as<std::size_t>(context_.Size()) +
                           as<std::size_t>(context_.Rank())) *
                              width +
                          local % width;
      if constexpr (replace) {
        write(global, r, s, block, half);
      } else {
        write(global, r, s, block);
      }
    };
    if (layout_.pairs == 0) {
      context_.Validate([&] {
        second_->ExecuteBatches(
            layout_.local_rows,
            [](std::size_t, std::size_t, std::size_t, NDArray<T, 2>) {
              ArrayRequire(false, ArrayErrorCode::kLayout);
            },
            publish, execution_);
      });
      return {.generation = generation,
              .wall_seconds = total.Elapsed().wall,
              .complete = true};
    }
    const auto retained =
        resident_half.empty() ? 0 : resident_half.size() / layout_.pairs;
    const auto stored = layout_.local_rows - retained;
    const bool spills =
        context_.Size() == 1 ? stored != 0 : context_.MaxCount(stored) != 0;
    const NDArray<T, 2> memory(resident_half, {retained, layout_.pairs});
    const auto produce = [&](auto&& write_disk) {
      const auto store = [&](std::size_t row, std::size_t first,
                             NDArray<const T, 2> block) {
        const auto keep =
            row < retained ? std::min(retained - row, block.shape()[0]) : 0UZ;
        if (keep) {
          auto target =
              memory.SliceAxis(0, NDArraySlice::Range(row, row + keep))
                  .SliceAxis(
                      1, NDArraySlice::Range(first, first + block.shape()[1]));
          CopyInto(block.SliceAxis(0, NDArraySlice::Range(0, keep)), target);
        }
        if (keep < block.shape()[0]) {
          write_disk(
              row + keep - retained, first,
              block.SliceAxis(0, NDArraySlice::Range(keep, block.shape()[0])));
        }
      };
      if (!relay_) {
        report.generation = generation;
        const auto rows = layout_.local_rows;
        const auto capacity = layout_.options.ao_panel;
        const auto boundaries = boundaries_.Span();
        std::size_t window = 0;
        for (std::size_t first = 0; rows != 0 && first < layout_.pairs;
             ++window) {
          const auto count = boundaries.empty()
                                 ? std::min(capacity, layout_.pairs - first)
                                 : boundaries[window + 1] - first;
          const NDArray<T, 2> panel(layout_.panels.Bind(panels_.Span(), 0),
                                    {rows, count});
          Timer<> phase;
          quartets_ += first_->ReadInto(first, panel, source_cache);
          report.produce_seconds += phase.Elapsed().wall;
          phase.Reset();
          store(0, first, panel.AsConst());
          report.consume_seconds += phase.Elapsed().wall;
          first += count;
        }
        report.complete = true;
        return;
      }
      report = RelayAO2MOHalfInto(
          context_, relay_->Handle(), layout_.pairs,
          NDArray<T, 2>(layout_.panels.Bind(panels_.Span(), 0),
                        {layout_.relay.shape[0], layout_.options.ao_panel}),
          layout_.panels.Bind(panels_.Span(), 1), generation,
          [&](std::size_t first, NDArray<T, 2> target) {
            quartets_ += first_->ReadInto(first, target, source_cache);
          },
          [&](std::size_t, std::size_t row, std::size_t first,
              NDArray<const T, 2> block) { store(row, first, block); },
          kMaxAllocation, boundaries_.Span());
    };
    const auto consume = [&](auto&& read_rows, auto&& read_panel,
                             auto&& write_rows) {
      const Timer<> consume;
      auto cache = layout_.panels.Bind(panels_.Span(), 2);
      const auto width = layout_.options.row_tile;
      for (std::size_t begin = 0; begin < layout_.local_rows; begin += width) {
        const auto count = std::min(width, layout_.local_rows - begin);
        const auto keep =
            begin < retained ? std::min(count, retained - begin) : 0UZ;
        NDArray<T, 2> tile;
        if constexpr (replace) {
          if (keep == count) {
            tile =
                memory.SliceAxis(0, NDArraySlice::Range(begin, begin + count));
          } else {
            tile = NDArray<T, 2>(cache, {count, layout_.pairs});
            if (keep) {
              CopyInto(
                  memory.SliceAxis(0, NDArraySlice::Range(begin, begin + keep))
                      .AsConst(),
                  tile.SliceAxis(0, NDArraySlice::Range(0, keep)));
            }
            read_rows(begin + keep - retained,
                      tile.SliceAxis(0, NDArraySlice::Range(keep, count)));
          }
        } else if (layout_.caches_rows && keep < count) {
          read_rows(begin + keep - retained,
                    NDArray<T, 2>(cache, {count - keep, layout_.pairs}));
        }
        second_->ExecuteBatches(
            count,
            [&](std::size_t row, std::size_t k, std::size_t l,
                NDArray<T, 2> panel) {
              if (row < keep || layout_.caches_rows) {
                const auto* values = [&] {
                  if constexpr (replace) {
                    return tile.data() + row * layout_.pairs;
                  }
                  return row < keep
                             ? resident_half.data() +
                                   (begin + row) * layout_.pairs
                             : cache.data() + (row - keep) * layout_.pairs;
                }();
                ReadAO2MOPackedPairPanel(values, k, l, panel);
              } else {
                read_panel(begin + row - retained, k, l, panel);
              }
            },
            [&](std::size_t row, std::size_t r, std::size_t s,
                NDArray<const T, 3> block) {
              publish(begin + row, r, s, block, tile);
            },
            execution_);
        if constexpr (replace) {
          if (keep < count) {
            if (keep) {
              CopyInto(
                  tile.SliceAxis(0, NDArraySlice::Range(0, keep)).AsConst(),
                  memory.SliceAxis(0,
                                   NDArraySlice::Range(begin, begin + keep)));
            }
            write_rows(
                begin + keep - retained,
                tile.SliceAxis(0, NDArraySlice::Range(keep, count)).AsConst());
          }
        }
      }
      report.consume_seconds += consume.Elapsed().wall;
    };
    if (spills) {
      file(stored, produce, consume);
    } else {
      CollectivePhase(context_, [&] { produce(kNoHalfFile); });
      context_.Validate(
          [&] { consume(kNoHalfFile, kNoHalfFile, kNoHalfFile); });
    }
    report.wall_seconds = total.Elapsed().wall;
    return report;
  }

  void ValidateExecution() const {
    ArrayRequire(execution_.max_threads > 0 &&
                     execution_.max_threads <= context_.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(execution_.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
  }
  static std::size_t PlanBoundaries(MoleView molecule, std::size_t width,
                                    std::span<std::size_t> output = {}) {
    if (width == 1) {
      return 0;
    }
    const auto loc = molecule.layout.ao_loc[1];
    std::size_t count = 1, first = 0;
    if (!output.empty()) {
      output[0] = 0;
    }
    const auto append = [&](std::size_t end) {
      if (!output.empty()) {
        ArrayRequire(count < output.size(), ArrayErrorCode::kWorkspace);
        output[count] = end;
      }
      count = ArraySizeAdd(count, 1);
      first = end;
    };
    // Coalesce complete shell-row groups before I/O; split only oversized ones.
    for (std::size_t shell = 1; shell < loc.size(); ++shell) {
      const auto end = PairCount(loc[shell], PairKind::kSymmetric);
      if (end - first <= width) {
        continue;
      }
      const auto begin = PairCount(loc[shell - 1], PairKind::kSymmetric);
      if (begin > first) {
        append(begin);
      }
      for (auto blocks = (end - first - 1) / width; blocks != 0; --blocks) {
        append(first + width);
      }
    }
    const auto end = PairCount(loc.back(), PairKind::kSymmetric);
    if (first != end) {
      append(end);
    }
    return count;
  }
  BudgetAllocator<> budget_;
  ExecutionContext& context_;
  AO2MODataVersion source_;
  EinsumExecutionPolicy execution_;
  Layout layout_;
  std::optional<BudgetAllocator<>::Reservation> reserved_;
  std::optional<Source> first_;
  std::optional<Pair> second_;
  std::optional<GlobalArray<T, 2>> relay_;
  std::optional<IOPlan<T, 2>> io_;
  Buffer<T> panels_;
  Buffer<std::size_t> boundaries_;
  std::size_t quartets_ = 0;
};

#if defined(AUTOQC_USE_HDF5)
// Mole-resource entry; borrowed source/C and final sink remain caller-owned.
// Declare only live capacity not already charged to this Mole's resources.
template <AO2MOScalar T, std::size_t spins, class Plan, class Work>
  requires(std::same_as<std::remove_cvref_t<Plan>, GtoPlan> &&
           std::is_lvalue_reference_v<Plan &&>)
void WithAO2MOGtoOutcoreWorkspace(
    const Mole& molecule, ExecutionContext& context, Plan&& plan,
    const std::array<AO2MORequest<T, T, T, T>, spins>& requests, Work&& work,
    AO2MOGtoOutcoreOptions options = {}, std::size_t other_controlled_bytes = 0,
    std::size_t external_bytes = 0, EinsumExecutionPolicy execution = {}) {
  using Workspace = AO2MOGtoOutcoreWorkspace<T, spins>;
  const auto owner = molecule.ResourceOwner();
  std::optional<decltype(owner->ReserveExternalBytes(0))> reservation;
  std::size_t limit = 0;
  context.Validate([&] {
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto process = AcquireDefaultResources();
    const auto used = process->Limit() - process->AvailableBytes();
    const auto ceiling =
        std::min(molecule.MaxMemoryBytes(), context.MemoryLimit());
    ArrayRequire(used <= ceiling, ArrayErrorCode::kWorkspace);
    limit = std::min(owner->AvailableBytes(), ceiling - used);
    const auto cache =
        options.allow_spill
            ? ArraySizeAdd(options.cache.chunk_bytes,
                           ArraySizeAdd(options.cache.metadata_bytes,
                                        options.cache.sieve_bytes))
            : 0UZ;
    const auto source_external = Workspace::Source::ExternalPayloadBytes(plan);
    reservation.emplace(owner->ReserveExternalBytes(ArraySizeAdd(
        sizeof(Workspace),
        ArraySizeAdd(other_controlled_bytes,
                     ArraySizeAdd(source_external,
                                  ArraySizeAdd(external_bytes, cache))))));
  });
  Workspace workspace(context, plan, molecule.View(), requests,
                      molecule.GetAllocator(), limit, options,
                      other_controlled_bytes, external_bytes, execution);
  CollectivePhase(context, [&] { work(workspace); });
}

// Prepared outcore path. The caller owns and admits the registered scratch
// slot, IOPlan, file metadata and external HDF5 cache before entry.
template <AO2MOScalar T, std::size_t request_count, class Read, class Write>
AO2MOHalfRelayReport ExecuteAO2MOOutcore(
    AO2MOStreamWorkspace<T, request_count>& work, AO2MODataVersion source,
    std::uint64_t generation, ScratchSession& session, ScratchFileId id,
    IOPlan<T, 2>& io, Read&& read, Write&& write,
    const EinsumExecutionPolicy& execution = {}, HdfCacheLimits cache = {},
    StorageFaults* faults = nullptr) {
  work.Context().Validate([&] {
    ArrayRequire(&session.Context() == &work.Context() &&
                     session.Scope() == StorageScope::kRankLocal &&
                     !work.Layout().resident_half,
                 ArrayErrorCode::kLayout);
    (void)session.Path(id);
  });
  return work.ExecuteWithHalf(
      source, generation, read, write,
      [&](auto&& produce, auto&& consume) {
        WithAO2MOHalfFile<T>(
            session, id, {work.Layout().local_rows, work.Layout().ao_pairs},
            generation, io,
            [&](auto& data, auto& plan_io) {
              produce([&](std::size_t, std::size_t row, std::size_t begin,
                          NDArray<const T, 2> block) {
                data.WriteBlock({row, begin}, block, plan_io);
              });
            },
            [&](auto& data, auto& plan_io) {
              consume([&](std::size_t row, std::size_t k, std::size_t l,
                          NDArray<T, 2> panel) {
                const auto width = work.RemainingAOShape()[1];
                // A complete contiguous AO strip is one file interval.
                if (l == 0 && panel.shape()[1] == width &&
                    panel.IsContiguous()) {
                  data.ReadBlockInto(
                      {row, k * width},
                      panel.template Reshape<2>({1, panel.Size()}), plan_io);
                  return;
                }
                for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                  auto strip =
                      panel.SliceAxis(0, NDArraySlice::Range(i, i + 1));
                  data.ReadBlockInto({row, (k + i) * width + l}, strip,
                                     plan_io);
                }
              });
            },
            cache, faults);
      },
      execution);
}
#endif

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_STORAGE_HPP
