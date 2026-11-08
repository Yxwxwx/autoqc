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

#if defined(AUTOQC_USE_HDF5)
// Synchronous disposable half, not a checkpoint or a reusable scientific cache.
// Caller admits source/workspace/IOPlan/cache and aggregate shard disk bytes,
// and matches the scientific request before entering on all ranks. Produce is
// collective (e.g. a relay); consume is owner-local. Neither retains dataset
// views. Publish only a successfully flushed and closed generation; reopen it
// read-only and validate its schema before consumption. The session owns paths
// and resources and applies its explicit Finish policy.
template <AO2MOScalar T, class Produce, class Consume>
void WithAO2MOHalfFile(ScratchSession& session, ScratchFileId id,
                       std::array<std::size_t, 2> shape,
                       std::uint64_t generation, IOPlan<T, 2>& io,
                       Produce&& produce, Consume&& consume,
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
  const auto phase = [&](bool create) {
    auto file = session.Open(
        id, create ? HdfFileMode::kCreateExclusive : HdfFileMode::kReadOnly,
        create ? generation : 0, cache, faults);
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
      if (create) {
        CollectivePhase(context, [&] { produce(dataset->data, io); });
      } else {
        context.Validate([&] { consume(dataset->data, io); });
      }
      close(create);
    } catch (...) {
      const auto failure = std::current_exception();
      close(false);
      std::rethrow_exception(failure);
    }
  };
  phase(true);
  // Only the successful closed write generation can reach the reader.
  phase(false);
}
struct AO2MOGtoOutcoreOptions {
  std::size_t tile = 64, ao_panel = 128, row_tile = 32;
  std::size_t half_cache_bytes = 1024UZ * 1024, io_bytes = 8UZ * 1024 * 1024;
  HdfCacheLimits cache{};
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
    std::size_t external_bytes = 0, source_bytes = 0, pair_bytes = 0;
    std::size_t boundary_count = 0;
    bool caches_rows = false;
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
    ArrayRequire(options.cache.metadata_bytes >= 1024 &&
                     options.cache.chunk_bytes > 0 &&
                     options.cache.sieve_bytes > 0,
                 ArrayErrorCode::kWorkspace);
    Layout layout;
    layout.options = options;
    layout.shape = shape;
    layout.n = frame.dimension;
    layout.pairs = PairCount(layout.n, PairKind::kSymmetric);
    const auto rows = ArrayMultiply(shape[0], shape[1]);
    const auto stripe = ArrayMultiply(static_cast<std::size_t>(context.Size()),
                                      options.ao_panel);
    layout.relay = {.shape = {rows, stripe},
                    .tile_shape = {options.row_tile, stripe},
                    .distribution = GlobalArrayDistribution::kCyclic};
    const auto ga = GlobalArray<T, 2>::Query(context, layout.relay);
    layout.local_rows = ga.elements / stripe;
    layout.source_bytes = Source::Query(plan, molecule, left, right,
                                        options.ao_panel, options.tile)
                              .Bytes();
    layout.pair_bytes =
        Pair::Query(ket_left, ket_right, options.tile, options.row_tile)
            .Bytes();
    layout.boundary_count = PlanBoundaries(molecule, options.ao_panel);

    layout.panels.Add(std::array{rows, options.ao_panel});
    layout.panels.Add(std::array{context.Size() == 1 ? 0UZ : options.ao_panel});
    const auto cache_elements = ArrayMultiply(layout.pairs, options.row_tile);
    layout.caches_rows =
        ArrayMultiply(cache_elements, sizeof(T)) <= options.half_cache_bytes;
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
        std::min(options.io_bytes, ArrayMultiply(io_elements, kIoWordBytes));
    const auto io = IOPlan<T, 2>::Query(layout.options.io_bytes);
    layout.controlled_bytes = ArraySizeAdd(
        sizeof(AO2MOGtoOutcoreWorkspace),
        ArraySizeAdd(
            layout.source_bytes - sizeof(Source),
            ArraySizeAdd(
                layout.pair_bytes,
                ArraySizeAdd(
                    layout.panels.Bytes(),
                    ArraySizeAdd(
                        (context.Size() == 1 ? 0UZ : ga.TotalBytes()),
                        ArraySizeAdd(io.packed_bytes, io.converted_bytes))))));
    layout.controlled_bytes =
        ArraySizeAdd(layout.controlled_bytes,
                     ArrayMultiply(layout.boundary_count, sizeof(std::size_t)));
    layout.controlled_bytes =
        ArraySizeAdd(layout.controlled_bytes, other_controlled_bytes);
    layout.external_bytes = ArraySizeAdd(
        external_bytes, ArraySizeAdd(options.cache.chunk_bytes,
                                     ArraySizeAdd(options.cache.metadata_bytes,
                                                  options.cache.sieve_bytes)));
    return layout;
  }
  template <class Plan>
    requires(std::same_as<std::remove_cvref_t<Plan>, GtoPlan> &&
             std::is_lvalue_reference_v<Plan &&>)
  AO2MOGtoOutcoreWorkspace(ExecutionContext& context, Plan&& plan,
                           MoleView molecule,
                           const std::array<Request, spins>& requests,
                           Allocator allocator, std::size_t byte_limit,
                           AO2MOGtoOutcoreOptions options = {},
                           std::size_t other_controlled_bytes = 0,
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
    context_.MatchWords(std::array<std::uint64_t, 9>{
        spins, options.tile, options.ao_panel, options.row_tile,
        options.half_cache_bytes, options.io_bytes, options.cache.chunk_bytes,
        options.cache.metadata_bytes, options.cache.sieve_bytes});
    constexpr auto minimum_io =
        sizeof(T) +
        (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0);
    for (;;) {
      std::size_t deficit = 0;
      context_.Validate([&] {
        layout_ = Query(context_, plan, molecule, requests, options,
                        other_controlled_bytes, external_bytes);
        const auto total =
            ArraySizeAdd(layout_.controlled_bytes, layout_.external_bytes);
        deficit = total > byte_limit ? total - byte_limit : 0;
      });
      const auto excess = context_.MaxCount(deficit);
      if (excess == 0) {
        break;
      }
      const auto io = IOPlan<T, 2>::Query(layout_.options.io_bytes);
      const auto io_bytes = ArraySizeAdd(io.packed_bytes, io.converted_bytes);
      if (options.half_cache_bytes > 0) {
        options.half_cache_bytes = 0;
      } else if (excess <= io_bytes - minimum_io) {
        // Keep the numerical layout: smaller tiles can need more GA metadata.
        options.io_bytes = io_bytes - excess;
      } else {
        context_.Require(
            options.tile > 1 || options.ao_panel > 1 || options.row_tile > 1,
            ArrayErrorCode::kWorkspace);
        options.tile = std::max(1UZ, options.tile / 2);
        options.ao_panel = std::max(1UZ, options.ao_panel / 2);
        options.row_tile = std::max(1UZ, options.row_tile / 2);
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
      first_.emplace(plan, molecule, left, right, resource,
                     layout_.source_bytes, options.ao_panel, options.tile,
                     execution_);
      second_.emplace(ket_left, ket_right, resource,
                      ArraySizeAdd(sizeof(Pair), layout_.pair_bytes),
                      options.tile, options.row_tile);
      panels_ = GtoAllocate<T>(resource, layout_.panels.elements);
      io_.emplace(resource, layout_.options.io_bytes);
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
    return *io_;
  }
  std::size_t SourceQuartets() const {
    return quartets_;
  }
  MemoryStats Stats() const {
    return budget_.Stats();
  }
  // Sink is synchronous and owner-local. It must preflight its output/aliases
  // and resources, and cannot retain blocks or enter collective file calls.
  template <class Write>
  AO2MOHalfRelayReport Execute(ScratchSession& session, ScratchFileId id,
                               std::uint64_t generation, Write&& write,
                               StorageFaults* faults = nullptr) {
    context_.Validate([&] {
      ValidateExecution();
      ArrayRequire(&session.Context() == &context_ &&
                       session.Scope() == StorageScope::kRankLocal &&
                       generation != 0,
                   ArrayErrorCode::kLayout);
      (void)session.Path(id);
    });
    context_.MatchWords(std::array<std::uint64_t, 1>{generation});
    quartets_ = 0;
    if (ArrayProduct(layout_.shape) == 0) {
      return {.generation = generation, .complete = true};
    }
    AO2MOHalfRelayReport report;
    const Timer<> total;
    const auto publish = [&](std::size_t local, std::size_t r, std::size_t s,
                             NDArray<const T, 3> block) {
      const auto width = layout_.options.row_tile;
      const auto global =
          (local / width * static_cast<std::size_t>(context_.Size()) +
           static_cast<std::size_t>(context_.Rank())) *
              width +
          local % width;
      write(global, r, s, block);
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
    WithAO2MOHalfFile<T>(
        session, id, {layout_.local_rows, layout_.pairs}, generation, *io_,
        [&](auto& half, auto& io) {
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
              quartets_ += first_->ReadInto(first, panel);
              report.produce_seconds += phase.Elapsed().wall;
              phase.Reset();
              half.WriteBlock({0, first}, panel.AsConst(), io);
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
                quartets_ += first_->ReadInto(first, target);
              },
              [&](std::size_t, std::size_t row, std::size_t first,
                  NDArray<const T, 2> block) {
                half.WriteBlock({row, first}, block, io);
              },
              kMaxAllocation, boundaries_.Span());
        },
        [&](auto& half, auto& io) {
          const Timer<> consume;
          auto cache = layout_.panels.Bind(panels_.Span(), 2);
          const auto width = layout_.options.row_tile;
          for (std::size_t begin = 0; begin < layout_.local_rows;
               begin += width) {
            const auto count = std::min(width, layout_.local_rows - begin);
            if (layout_.caches_rows) {
              half.ReadBlockInto(
                  {begin, 0}, NDArray<T, 2>(cache, {count, layout_.pairs}), io);
            }
            second_->ExecuteBatches(
                count,
                [&](std::size_t row, std::size_t k, std::size_t l,
                    NDArray<T, 2> panel) {
                  if (layout_.caches_rows) {
                    const auto* values = cache.data() + row * layout_.pairs;
                    auto* target = panel.data();
                    const auto strides = panel.strides();
                    // Prepared rectangles are in bounds; use triangular row
                    // intervals, as in the local symmetry packer.
                    for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                      const auto a = k + i;
                      const auto lower =
                          l <= a ? std::min(panel.shape()[1], a - l + 1) : 0;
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
                  } else {
                    ReadPacked(half, begin + row, k, l, panel, io);
                  }
                },
                [&](std::size_t row, std::size_t r, std::size_t s,
                    NDArray<const T, 3> block) {
                  publish(begin + row, r, s, block);
                },
                execution_);
          }
          report.consume_seconds += consume.Elapsed().wall;
        },
        layout_.options.cache, faults);
    report.wall_seconds = total.Elapsed().wall;
    return report;
  }

 private:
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
  static void ReadPacked(HdfDataset<T, 2>& half, std::size_t row, std::size_t k,
                         std::size_t l, NDArray<T, 2> panel, IOPlan<T, 2>& io) {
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
    const auto cache = ArraySizeAdd(
        options.cache.chunk_bytes,
        ArraySizeAdd(options.cache.metadata_bytes, options.cache.sieve_bytes));
    reservation.emplace(owner->ReserveExternalBytes(ArraySizeAdd(
        sizeof(Workspace), ArraySizeAdd(other_controlled_bytes,
                                        ArraySizeAdd(external_bytes, cache)))));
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
