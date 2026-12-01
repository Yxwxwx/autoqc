#ifndef AUTOQC_CC_ITERATION_STORAGE_HPP
#define AUTOQC_CC_ITERATION_STORAGE_HPP

#include "utils/cast.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "cc/iteration.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole_builder.hpp"
#include "utils/linear_solver_storage.hpp"
#include "utils/mixing_storage.hpp"
#include "utils/scratch.hpp"
#include "wick/distributed.hpp"

namespace autoqc {

// Each publication writes one rank-local shard. Readers are opened only after
// all writers close, and are closed before any shard is overwritten.
template <LapackScalar T, class Work>
static IOStats WithCCRankVectorSnapshot(ScratchSession& parent,
                                        BudgetAllocator<>& budget,
                                        const MoleOwner& owner,
                                        std::span<const std::size_t> lengths,
                                        std::size_t tile_capacity,
                                        const Work& work) {
  auto& context = parent.Context();
  const auto a = budget.GetAllocator();
  const auto ranks = as<std::size_t>(context.Size());
  const auto cache_bytes = ArrayMultiply(ranks, kGmresFileCacheBytes);
  std::optional<BudgetAllocator<>::Reservation> held;
  std::optional<decltype(owner.ReserveExternalBytes(0))> external;
  context.Validate([&] {
    ArrayRequire(lengths.size() == ranks, ArrayErrorCode::kShape);
    auto reserve = budget.ReserveBytes(cache_bytes);
    ArrayRequire(static_cast<bool>(reserve), ArrayErrorCode::kWorkspace);
    held.emplace(std::move(reserve).Value());
    external.emplace(owner.ReserveExternalBytes(cache_bytes));
  });
  auto serial = context.Local({1, ExecutionMode::kSerial});
  ScratchSession files(context, a, parent.Directory(), "gccsdt", "direction",
                       {.scope = StorageScope::kRankLocal,
                        .retention = ScratchRetention::kDelete,
                        .max_files = 1});
  try {
    const auto id = files.Register("vector");
    const auto mine = files.Path(id);
    const auto path_bytes = ArraySizeAdd(context.MaxCount(mine.size()), 1);
    Buffer<char> paths;
    Buffer<std::byte> file_memory;
    context.Validate([&] {
      paths = AllocateSolverBuffer<char>(a, ArrayMultiply(ranks, path_bytes));
      file_memory = AllocateSolverBuffer<std::byte>(
          a, ArrayMultiply(ranks, std::max(path_bytes, 32UZ)));
    });
    for (int rank = 0; rank < context.Size(); ++rank) {
      auto path = paths.Span().subspan(rank * path_bytes, path_bytes);
      if (rank == context.Rank()) {
        std::ranges::copy(mine, path.begin());
      }
      context.Broadcast(std::as_writable_bytes(path), rank);
    }
    FixedBufferAllocator file_arena(file_memory.Span());
    {
      auto file = files.Open(id, HdfFileMode::kCreateExclusive, 0,
                             kGmresFileCache, file_arena.GetAllocator());
      auto data =
          file.template Create<T, 2>("v", {{1, lengths[context.Rank()]}});
      CollectivePhase(context, [&] {
        data.Close();
        file.Close();
      });
    }
    struct Reader {
      HdfFile file;
      HdfDataset<T, 2> data;
      Reader(ExecutionContext& c, Allocator allocator, std::string_view path,
             HdfRankShard shard)
          : file(c, allocator, path, HdfFileMode::kReadOnly, 0, kGmresFileCache,
                 nullptr,
                 {.scope = StorageScope::kRankLocal, .read_shard = shard}),
            data(file.template Open<T, 2>("v")) {}
    };
    PmrResource memory(a);
    std::pmr::list<std::optional<Reader>> readers(&memory);
    Buffer<std::optional<Reader>*> by_rank;
    context.Validate([&] {
      by_rank = AllocateSolverBuffer<std::optional<Reader>*>(a, ranks);
      for (auto& slot : by_rank.Span()) {
        slot = &readers.emplace_back();
      }
    });
    IOPlan<T, 2> io(context, a, 4096);
    using Cache = DistributedWickRemoteScratch<T>;
    Buffer<typename Cache::Key> keys;
    Buffer<T> values;
    std::optional<Cache> read_cache;
    const auto cache_reads = [&](bool enable) {
      if (!enable) {
        read_cache.reset();
        keys = {};
        values = {};
        return;
      }
      constexpr auto kCacheBytes = 1UZ << 20;
      const auto slot_bytes = ArraySizeAdd(
          sizeof(typename Cache::Key), ArrayMultiply(tile_capacity, sizeof(T)));
      const auto slots = std::min(
          32UZ, std::min(kCacheBytes, budget.AvailableBytes()) / slot_bytes);
      if (slots < 2 || !tile_capacity) {
        return;
      }
      auto cache_keys =
          Buffer<typename Cache::Key>::CreateForOverwrite(a, slots);
      auto cache_values =
          Buffer<T>::CreateForOverwrite(a, ArrayMultiply(slots, tile_capacity));
      if (cache_keys && cache_values) {
        keys = std::move(cache_keys).Value();
        values = std::move(cache_values).Value();
        read_cache.emplace(context, keys.Span(), values.Span(), tile_capacity);
      }
    };
    const auto close_readers = [&] {
      if (read_cache) {
        read_cache->Reset();
      }
      for (auto& reader : readers) {
        reader.reset();
      }
      file_arena.Reset();
    };
    const auto publish = [&](const auto& fill) {
      CollectivePhase(context, close_readers);
      {
        auto file = files.Open(id, HdfFileMode::kReadWrite, 0, kGmresFileCache,
                               file_arena.GetAllocator());
        auto data = file.template Open<T, 2>("v");
        CollectivePhase(context, [&] {
          fill([&](std::size_t offset, std::span<const T> values) {
            data.WriteBlock({0, offset},
                            NDArray<const T, 2>(values, {1, values.size()}),
                            io);
          });
          data.Close();
          file.Close();
        });
      }
      file_arena.Reset();
      CollectivePhase(context, [&] {
        for (int rank = 0; rank < context.Size(); ++rank) {
          if (!lengths[rank]) {
            continue;
          }
          auto& reader =
              by_rank.Span()[rank]->emplace(serial, file_arena.GetAllocator(),
                                            paths.Data() + rank * path_bytes,
                                            HdfRankShard{rank, context.Size()});
          StorageRequire(
              reader.data.Describe().shape == std::array{1UZ, lengths[rank]},
              StorageErrorCode::kSchema);
        }
      });
    };
    const auto read = [&](std::size_t rank, std::size_t offset,
                          std::span<T> output) {
      const auto load = [&](std::span<T> tile) {
        by_rank.Span()[rank]->value().data.ReadBlockInto(
            {0, offset}, NDArray<T, 2>(tile, {1, tile.size()}), io);
      };
      if (read_cache) {
        read_cache->Read({rank + 1, offset, false}, output, load);
      } else {
        load(output);
      }
    };
    work(publish, read, cache_bytes, cache_reads);
    CollectivePhase(context, close_readers);
    files.Finish(true);
    serial.Close();
    return io.Stats();
  } catch (...) {
    files.Finish(false);
    throw;
  }
}

// Files belong to the call. Only a completed, closed generation can supply
// panels, and the final callback consumes it before the session is released.
template <LapackScalar T, class Room, class Specs, class Inputs,
          class Initialize, class WithEquations, class Gap, class Respond,
          class Finish>
static void RunArchivedCC(
    ScratchSession& parent, const MoleOwner& owner, BudgetAllocator<>& budget,
    Room&& room, std::string_view name, Inputs fields, const Specs& specs,
    std::size_t first_binding, const CCSDOptions& options, CCSDReport& report,
    Initialize&& initialize, WithEquations&& with_equations, Gap&& get_gap,
    bool response, Respond&& respond, Finish&& finish,
    std::optional<HdfCacheLimits> response_cache = std::nullopt,
    bool remote_finish = false) {
  constexpr auto blocks = std::tuple_size_v<Specs>;
  auto& context = parent.Context();
  const auto a = budget.GetAllocator();
  constexpr HdfCacheLimits caches{8UZ << 10, 16UZ << 10, 16UZ << 10};
  constexpr auto cache_bytes =
      caches.chunk_bytes + caches.metadata_bytes + caches.sieve_bytes;
  const auto ranks = as<std::size_t>(context.Size());
  const auto external =
      ArraySizeAdd(ArrayMultiply(ranks + 1, cache_bytes), 64UZ << 10);
  std::optional<BudgetAllocator<>::Reservation> held;
  std::optional<decltype(owner.ReserveExternalBytes(0))> reserved;
  const auto reserve_caches = [&](std::size_t bytes) {
    held.reset();
    reserved.reset();
    context.Validate([&] {
      ArrayRequire(bytes <= room(), ArrayErrorCode::kWorkspace);
      auto res = budget.ReserveBytes(bytes);
      ArrayRequire(static_cast<bool>(res), ArrayErrorCode::kWorkspace);
      held.emplace(std::move(res).Value());
      reserved.emplace(owner.ReserveExternalBytes(bytes));
    });
  };
  reserve_caches(external);
  report.external_payload_bytes =
      std::max(report.external_payload_bytes, external);
  ScratchSession scratch(context, a, parent.Directory(), name, "right",
                         {.scope = StorageScope::kRankLocal,
                          .retention = ScratchRetention::kDelete,
                          .max_files = 3});
  try {
    const std::array ids{scratch.Register("even"), scratch.Register("odd")};
    auto serial = context.Local({1, ExecutionMode::kSerial});
    {
      struct Reader {
        Reader(ExecutionContext& c, Allocator a, std::string_view path,
               HdfCacheLimits limits, HdfRankShard shard,
               std::uint64_t generation, std::size_t size)
            : file(c, a, path, HdfFileMode::kReadOnly, 0, limits, nullptr,
                   {.scope = StorageScope::kRankLocal, .read_shard = shard}),
              t(file.template Open<T, 3>("t")) {
          StorageRequire(file.Generation() == generation &&
                             t.Describe().shape == std::array{1UZ, 1UZ, size},
                         StorageErrorCode::kSchema);
        }
        HdfFile file;
        HdfDataset<T, 3> t;
      };
      PmrResource resource(a);
      std::pmr::list<Reader> files(&resource);
      IOPlan<T, 3> io(context, a, 4UZ << 10);
      Buffer<Reader*> readers;
      context.Validate([&] {
        readers = GtoAllocate<Reader*>(a, ranks);
        std::ranges::fill(readers.Span(), nullptr);
      });
      Buffer<std::size_t> table;
      constexpr auto columns = blocks + 1;
      context.Validate([&] {
        table = GtoAllocate<std::size_t>(a, ArrayMultiply(ranks, columns));
        std::ranges::fill(table.Span(), 0UZ);
      });
      const auto offsets = [&](std::size_t owner) {
        return table.Span().subspan(owner * columns, columns);
      };
      std::array<std::size_t, blocks> strides{};
      const auto make_layout = [&]<std::size_t r>(
                                   const GlobalArraySpec<r>& spec,
                                   std::size_t block) {
        auto model = GlobalArray<T, r>::Layout(context, a, spec, room());
        const auto& d = model.Descriptor();
        context.Require(d.Distribution() == GlobalArrayDistribution::kCyclic,
                        ArrayErrorCode::kLayout);
        std::array<std::size_t, r> extent{};
        for (std::size_t axis = 0; axis < r; ++axis) {
          extent[axis] = std::min(spec.tile_shape[axis], spec.shape[axis]);
        }
        strides[block] = ArrayProduct(extent);
        for (int owner = 0; owner < context.Size(); ++owner) {
          auto base = offsets(owner);
          base[block + 1] = ArraySizeAdd(
              base[block],
              ArrayMultiply(d.TileCountForRank(owner), strides[block]));
        }
        fields[first_binding + block] = model.Handle().AsConst();
        return model;
      };
      const auto models = [&]<std::size_t... b>(std::index_sequence<b...>) {
        // List initialization preserves the block order for offsets.
        return std::tuple{make_layout(std::get<b>(specs), b)...};
      }(std::make_index_sequence<blocks>{});
      const auto panel = *std::ranges::max_element(strides);
      const auto local_offsets = offsets(context.Rank());
      const auto length = local_offsets.back();
      const auto offset = [&](std::size_t block, std::size_t tile) {
        return local_offsets[block] + (tile / ranks) * strides[block];
      };
      const auto open = [&](ScratchFileId id, std::uint64_t generation,
                            bool owner_only = false,
                            const HdfCacheLimits* limits = nullptr) {
        const auto open_one = [&](int owner, std::string_view path) {
          auto& reader =
              files.emplace_back(serial, a, path, limits ? *limits : caches,
                                 HdfRankShard{owner, context.Size()},
                                 generation, offsets(owner).back());
          readers.Span()[owner] = &reader;
        };
        if (owner_only) {
          CollectivePhase(context, [&] {
            if (length) {
              open_one(context.Rank(), scratch.Path(id));
            }
          });
          return;
        }
        for (int owner = 0; owner < context.Size(); ++owner) {
          if (offsets(owner).back() == 0) {
            continue;
          }
          std::array<char, 4096> path{};
          std::uint64_t size = 0;
          if (context.Rank() == owner) {
            const auto value = scratch.Path(id);
            std::ranges::copy(value, path.begin());
            size = value.size();
          }
          context.Broadcast(std::span(&size, 1), owner);
          context.Broadcast(std::as_writable_bytes(std::span(path).first(size)),
                            owner);
          CollectivePhase(context,
                          [&] { open_one(owner, {path.data(), size}); });
        }
      };
      const auto write = [&](ScratchFileId id, std::uint64_t generation,
                             auto&& body) {
        struct Writer {
          Writer(ScratchSession& scratch, ScratchFileId id,
                 std::uint64_t generation, HdfCacheLimits limits,
                 std::size_t length)
              : file(scratch.Open(id, HdfFileMode::kCreateExclusive, generation,
                                  limits)),
                data(file.template Create<T, 3>("t", {{1, 1, length}})) {}
          ScratchFile file;
          HdfDataset<T, 3> data;
        };
        std::optional<Writer> writer;
        CollectivePhase(context, [&] {
          writer.emplace(scratch, id, generation, caches, length);
        });
        body([&](std::size_t first, std::span<const T> v) {
          writer->data.WriteBlock({0, 0, first},
                                  NDArray<const T, 3>(v, {1, 1, v.size()}), io);
        });
        CollectivePhase(context, [&] {
          writer->data.Close();
          writer->file.Close();
        });
      };

      // Unwritten values in a new HDF5 dataset are zero, including padding.
      write(ids[0], 0, [&](const auto& store) {
        initialize(models, [&](std::size_t b, std::size_t tile,
                               std::span<const T> values) {
          store(offset(b, tile), values);
        });
      });
      struct Source {
        std::span<Reader*> owners;
        IOPlan<T, 3>* io;
        std::span<const std::size_t> offsets;
        std::size_t binding, stride;
        void Read(std::size_t tile, std::span<T> v) const {
          const auto count = owners.size();
          const auto owner = tile % count;
          ArrayRequire(owners[owner] != nullptr, ArrayErrorCode::kLayout);
          owners[owner]->t.ReadBlockInto(
              {0, 0,
               offsets[owner * columns + binding] + (tile / count) * stride},
              NDArray<T, 3>(v, {1, 1, v.size()}), *io);
        }
      };
      std::array<Source, blocks> sources{};
      std::array<WickTileSource<T>, blocks> bindings{};
      for (std::size_t b = 0; b < sources.size(); ++b) {
        sources[b] = {readers.Span(), &io, table.Span(), b, strides[b]};
        bindings[b] = {
            first_binding + b,
            std::visit([](auto v) { return v.Descriptor().Identity(); },
                       fields[first_binding + b]),
            &sources[b], [](const void* p, std::size_t tile, std::span<T> v) {
              static_cast<const Source*>(p)->Read(tile, v);
            }};
      }
      std::size_t epoch = 0;
      with_equations(
          fields, std::span<const WickTileSource<T>>(bindings), models,
          [&]<class Prepare = std::nullptr_t>(
              auto& energy, const auto& residual_tiles,
              const Prepare& prepare = nullptr,
              std::size_t compact_cache_tiles = 0) {
            // The mixing workspace owns only bounded resident history and
            // staging.
            struct Space : NDArraySpace<T, double> {
              Space(std::size_t n, ExecutionContext& c)
                  : NDArraySpace<T, double>(n), context(c) {}
              auto& Context() const {
                return context;
              }
              double ReduceLocalNorm(double norm) const {
                const auto scale =
                    context.Max(std::isfinite(norm)
                                    ? norm
                                    : std::numeric_limits<double>::infinity());
                if (!std::isfinite(scale) || scale == 0.) {
                  return scale;
                }
                const auto q = norm / scale;
                return scale * std::sqrt(context.Sum(q * q));
              }
              ExecutionContext& context;
            } space(length, context);
            // HDF5 paths and list nodes are opened once per owner at the start
            // of each generation, after the bounded DIIS workspace has been
            // prepared.
            const auto open_bytes = ArraySizeAdd(
                sizeof(ScratchPath),
                ArrayMultiply(ranks, sizeof(Reader) + sizeof(ScratchPath) +
                                         2 * sizeof(void*)));
            context.Require(open_bytes <= room(), ArrayErrorCode::kWorkspace);
            using Cache = DistributedWickRemoteScratch<T>;
            using Key = Cache::Key;
            const auto fit = DIISWorkspace(space, space, options.mixing);
            const auto minimum =
                DiskDIISWorkspace<T, Space, true, true>::MinimumBytes(space,
                                                                      fit);
            Buffer<Key> cache_keys;
            Buffer<T> cache_values, state_panel, step_panel;
            context.Validate([&] {
              state_panel = GtoAllocate<T>(a, panel);
              step_panel = GtoAllocate<T>(a, panel);
            });
            context.Validate([&] {
              const auto fixed = ArraySizeAdd(open_bytes, minimum);
              const auto available = room();
              ArrayRequire(fixed <= available, ArrayErrorCode::kWorkspace);
              const auto slot_bytes =
                  ArraySizeAdd(sizeof(Key), ArrayMultiply(panel, sizeof(T)));
              std::size_t tiles = std::min(64UZ, compact_cache_tiles);
              for (const auto& field : fields) {
                std::visit(
                    [&](auto view) {
                      if (view.IsBound()) {
                        const auto& d = view.Descriptor();
                        const auto cached =
                            d.TileCount() -
                            (d.HasPayload() ? d.LocalTileCount() : 0);
                        tiles = std::min(64UZ, tiles + std::min(64UZ, cached));
                      }
                    },
                    field);
              }
              // One set of slots serves this finite set of source tiles.
              const auto slots =
                  std::min(4 * tiles, (available - fixed) / slot_bytes);
              if (!slots) {
                return;
              }
              auto keys = Buffer<Key>::CreateForOverwrite(a, slots);
              if (keys) {
                auto values = Buffer<T>::CreateForOverwrite(
                    a, ArrayMultiply(slots, panel));
                if (values) {
                  cache_keys = std::move(keys).Value();
                  cache_values = std::move(values).Value();
                }
              }
            });
            Cache cache(context, cache_keys.Span(), cache_values.Span(), panel);
            auto* shared = cache_keys.Size() ? &cache : nullptr;
            const auto stats = WithDiskDIISWorkspace<T, true, true>(
                space, options.mixing, scratch, "diis", a, room() - open_bytes,
                [&](auto& mixing) {
                  if constexpr (!std::same_as<Prepare, std::nullptr_t>) {
                    context.Validate([&] {
                      const auto available = room();
                      prepare(available - std::min(available, open_bytes));
                    });
                  }
                  T previous{};
                  MixingHistory history;
                  for (std::size_t iteration = 0;; ++iteration) {
                    open(ids[epoch], iteration);
                    const auto before = budget.Stats().allocations;
                    cache.Reset();
                    const auto [slot, advanced] =
                        AdvanceMixingHistory(mixing, history);
                    double residual = 0.;
                    const auto emit_tile =
                        [&]<std::size_t r>(GlobalArrayView<const T, r> model,
                                           std::size_t b, std::size_t tile,
                                           auto sub,
                                           std::span<const double> gaps = {}) {
                          constexpr bool tile_gaps =
                              std::is_null_pointer_v<std::remove_cvref_t<Gap>>;
                          if constexpr (tile_gaps) {
                            ArrayRequire(gaps.size() == sub.Size(),
                                         ArrayErrorCode::kLayout);
                          }
                          const auto& d = model.Descriptor();
                          auto t = state_panel.Span().first(strides[b]);
                          auto step = step_panel.Span().first(strides[b]);
                          std::ranges::fill(t, T{});
                          std::ranges::fill(step, T{});
                          auto v = t.first(sub.Size());
                          sources[b].Read(tile, v);
                          const auto origin = d.TileOrigin(tile);
                          for (std::size_t k = 0; k < v.size(); ++k) {
                            const auto gap = [&]() -> std::optional<double> {
                              if constexpr (tile_gaps) {
                                return gaps[k];
                              } else {
                                auto at = origin;
                                auto n = k;
                                for (std::size_t j = r; j-- > 0;) {
                                  at[j] += n % sub.shape()[j];
                                  n /= sub.shape()[j];
                                }
                                return get_gap(b, at);
                              }
                            }();
                            if (!gap) {
                              continue;
                            }
                            const auto rv = sub.Read(sub.LinearOffset(k));
                            ArrayRequire(std::isfinite(*gap) && *gap != 0. &&
                                             SolverFinite(rv),
                                         ArrayErrorCode::kNumeric);
                            residual = std::hypot(residual, std::abs(rv));
                            step[k] = -rv / *gap;
                            v[k] += step[k];
                            ArrayRequire(
                                SolverFinite(step[k]) && SolverFinite(v[k]),
                                ArrayErrorCode::kNumeric);
                          }
                          const auto start = offset(b, tile);
                          mixing.StoreErrorBlock(slot, start, step);
                          mixing.StoreStateBlock(slot, start, t);
                        };
                    const auto e = [&] {
                      if constexpr (requires { energy.Value(shared); }) {
                        const auto value = energy.Value(shared);
                        residual_tiles([&](auto& recipe, auto model, auto b) {
                          recipe.ForEachResidualTile(
                              model,
                              [&](auto tile, auto values) {
                                emit_tile(model, b, tile, values);
                              },
                              shared);
                        });
                        return value;
                      } else {
                        return energy(emit_tile, shared);
                      }
                    }();
                    report.hot_controlled_allocations +=
                        budget.Stats().allocations - before;
                    CollectivePhase(context, [&] { files.clear(); });
                    report.iterations = iteration;
                    report.residual_norm = space.ReduceLocalNorm(residual);
                    report.correlation_energy = std::real(e);
                    report.imaginary_energy = std::imag(e);
                    report.energy_change =
                        iteration ? std::abs(e - previous) : 0.;
                    ArrayRequire(
                        SolverFinite(e) && std::isfinite(report.residual_norm),
                        ArrayErrorCode::kNumeric);
                    if (report.residual_norm <= options.residual_tolerance &&
                        report.energy_change <= options.energy_tolerance) {
                      report.converged = true;
                      report.status = SolverStatus::kConverged;
                      break;
                    }
                    if (iteration == options.max_iterations) {
                      break;
                    }
                    history = advanced;
                    const auto next = 1 - epoch;
                    write(ids[next], iteration + 1, [&](const auto& store) {
                      const auto fit =
                          mixing.DIISBlocksInto(history, options.mixing, store);
                      report.DIIS_extrapolations += fit.extrapolated;
                      report.DIIS_fallbacks +=
                          history.size >= options.mixing.minimum_history &&
                          !fit.extrapolated;
                    });
                    scratch.Remove(ids[epoch]);
                    epoch = next;
                    previous = e;
                  }
                });
            report.diis_history_resident_bytes = stats.resident_bytes;
            report.diis_history_spill_bytes = stats.written_bytes;
            report.diis_history_reload_bytes = stats.read_bytes;
          });
      if (response) {
        const auto limits = response_cache.value_or(caches);
        const auto response_cache_bytes =
            limits.chunk_bytes + limits.metadata_bytes + limits.sieve_bytes;
        reserve_caches(ArrayMultiply(ranks, response_cache_bytes));
        open(ids[epoch], report.iterations, false, &limits);
        bool reading = true;
        const auto close = [&] {
          if (reading) {
            CollectivePhase(context, [&] {
              std::ranges::fill(readers.Span(), nullptr);
              files.clear();
            });
            held.reset();
            reserved.reset();
            reading = false;
          }
        };
        const auto sources = std::span<const WickTileSource<T>>(bindings);
        if constexpr (requires { respond(fields, sources, scratch, close); }) {
          respond(fields, sources, scratch, close);
        } else {
          respond(fields, sources, scratch);
        }
        close();
      }
      reserve_caches(remote_finish ? ArrayMultiply(ranks, cache_bytes)
                                   : cache_bytes);
      open(ids[epoch], report.iterations, !remote_finish);
      finish(models,
             [&](std::size_t b, std::size_t tile, std::span<T> destination) {
               sources[b].Read(tile, destination);
             });
      CollectivePhase(context, [&] { files.clear(); });
      report.amplitude_spill_bytes = io.Stats().written_bytes;
      report.amplitude_reload_bytes = io.Stats().read_bytes;
      scratch.Remove(ids[epoch]);
    }
    serial.Close();
    report.streamed_residual = report.blocked_diis = true;
  } catch (...) {
    scratch.Finish(false);
    throw;
  }
  scratch.Finish(true);
}

}  // namespace autoqc
#endif
#endif
