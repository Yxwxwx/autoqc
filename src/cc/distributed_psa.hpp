#ifndef AUTOQC_CC_DISTRIBUTED_PSA_HPP
#define AUTOQC_CC_DISTRIBUTED_PSA_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "cc/coupling.hpp"
#include "cc/distributed_coupling.hpp"
#include "cc/distributed_hierarchy.hpp"
#include "cc/iteration.hpp"
#include "cc/iteration_storage.hpp"
#include "mol/mole_builder.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/linear_solver_storage.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/mixing_storage.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wick/contraction.hpp"
#include "wick/distributed.hpp"

namespace autoqc {

// Only owner tiles are populated. For expansion the index rule supplies the
// two fermionic permutation signs; selection reads one canonical
// representative.
template <bool expand, bool transpose = false, std::size_t rank, LapackScalar T,
          std::size_t in, std::size_t out>
static void TransferPSARepresentatives(ExecutionContext& context,
                                       const WickExcitationLayout<rank>& layout,
                                       GlobalArrayView<const T, in> input,
                                       GlobalArrayView<T, out> output,
                                       std::span<T> workspace) {
  constexpr bool to_ambient = expand != transpose;
  static_assert(in == (to_ambient ? 2 : 2 * rank));
  static_assert(out == (to_ambient ? 2 * rank : 2));
  const auto& from = input.Descriptor();
  const auto& to = output.Descriptor();
  const bool publish = context.Size() > 1 && from.TileCount() > 0;
  if (publish) {
    input.OpenRemoteAccess();
  }
  try {
    CollectivePhase(context, [&] {
      auto cached = from.TileCount();
      const auto read = [&](const auto& at) {
        const auto [source, index] = PSAElementAddress(from, at);
        if (source != cached) {
          input.ReadTileInto(
              source, workspace.first(ArrayProduct(from.TileShape(source))));
          cached = source;
        }
        return workspace[index];
      };
      for (std::size_t t = 0; t < to.LocalTileCount(); ++t) {
        const auto id = to.LocalTileId(t);
        const auto origin = to.TileOrigin(id);
        const auto lease = output.WriteLocalTile(id);
        const auto tile = lease.View();
        for (std::size_t offset = 0; offset < tile.Size(); ++offset) {
          const auto at = PSATileCoordinate(origin, tile.shape(), offset);
          const auto cols = layout.PackedShape()[1];
          if constexpr (to_ambient) {
            if constexpr (transpose) {
              if (!PSACanonicalCoordinate<rank>(at)) {
                tile.Storage()[offset] = T{};
                continue;
              }
            }
            const auto [row, parity] = layout.Map(at);
            if (parity == 0) {
              tile.Storage()[offset] = T{};
              continue;
            }
            tile.Storage()[offset] =
                T(parity) * read(std::array{row / cols, row % cols});
          } else if constexpr (transpose) {
            auto src = layout.Coordinates(at[0] * cols + at[1]);
            auto holes = std::span(src).first(rank);
            auto particles = std::span(src).subspan(rank);
            T sum{};
            do {
              do {
                sum += T(layout.Map(src).second) * read(src);
              } while (std::ranges::next_permutation(particles).found);
            } while (std::ranges::next_permutation(holes).found);
            tile.Storage()[offset] = sum;
          } else {
            tile.Storage()[offset] =
                read(layout.Coordinates(at[0] * cols + at[1]));
          }
        }
      }
    });
  } catch (...) {
    if (publish) {
      input.CloseRemoteAccess();
    }
    throw;
  }
  if (publish) {
    input.CloseRemoteAccess();
  }
}

// Wick requests immutable ambient tiles on the context thread. Reuse one
// packed input panel across sources and construct only the requested tile.
template <LapackScalar T, std::size_t rank>
struct PSAAmbientTileSource {
  GlobalArrayView<const T, 2 * rank> native;
  GlobalArrayView<const T, 2> canonical;
  std::span<T> panel;
  DistributedWickRemoteScratch<T>* cache = nullptr;

  static void Read(const void* state, std::size_t tile, std::span<T> values) {
    const auto& source = *static_cast<const PSAAmbientTileSource*>(state);
    source.template ReadTile<false>(
        tile, values.size(), [&](auto i, T value) { values[i] = value; });
  }

  void ReadCanonical(std::size_t tile, NDArray<T> target) const {
    ReadTile<true>(tile, target.Size(), [&](auto i, T value) {
      target.data()[target.LinearOffset(i)] = value;
    });
  }

 private:
  template <bool canonical_only, class Write>
  void ReadTile(std::size_t tile, std::size_t count, const Write& write) const {
    const auto& full = native.Descriptor();
    const auto& packed = canonical.Descriptor();
    const auto shape = full.TileShape(tile);
    const auto origin = full.TileOrigin(tile);
    const WickExcitationLayout<rank> layout(full.Shape()[0],
                                            full.Shape()[rank]);
    const auto cols = packed.Shape()[1];
    auto cached = packed.TileCount();
    for (std::size_t i = 0; i < count; ++i) {
      const auto at = PSATileCoordinate(origin, shape, i);
      if constexpr (canonical_only) {
        if (!PSACanonicalCoordinate<rank>(at)) {
          write(i, T{});
          continue;
        }
      }
      const auto [row, sign] = layout.Map(at);
      if (!sign) {
        write(i, T{});
        continue;
      }
      const auto [id, offset] =
          PSAElementAddress(packed, std::array{row / cols, row % cols});
      if (id != cached) {
        auto values = panel.first(ArrayProduct(packed.TileShape(id)));
        if (cache && !packed.IsLocal(id)) {
          cache->Read({packed.Identity(), id, false}, values,
                      [&](auto output) { canonical.ReadTileInto(id, output); });
        } else {
          canonical.ReadTileInto(id, values);
        }
        cached = id;
      }
      write(i, T(sign) * panel[offset]);
    }
  }
};

// The transpose of the ambient expansion accumulates every signed
// permutation into its canonical element.
template <std::size_t rank, LapackScalar T>
static void AccumulatePSACanonicalTile(
    GlobalArrayView<const T, 2 * rank> native, std::size_t id,
    std::size_t offset, std::span<const T> values,
    GlobalArrayView<T, 2> canonical, std::span<T> panel) {
  const auto& full = native.Descriptor();
  const auto& packed = canonical.Descriptor();
  const auto shape = full.TileShape(id);
  const auto origin = full.TileOrigin(id);
  const WickExcitationLayout<rank> layout(full.Shape()[0], full.Shape()[rank]);
  const auto cols = packed.Shape()[1];
  auto current = packed.TileCount();
  std::span<T> sums;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (values[i] == T{}) {
      continue;
    }
    const auto [row, parity] =
        layout.Map(PSATileCoordinate(origin, shape, offset + i));
    if (!parity) {
      continue;
    }
    const auto [tile, index] =
        PSAElementAddress(packed, std::array{row / cols, row % cols});
    if (tile != current) {
      if (!sums.empty()) {
        canonical.AddTileFrom(current, sums);
      }
      current = tile;
      sums = panel.first(ArrayProduct(packed.TileShape(tile)));
      std::ranges::fill(sums, T{});
    }
    sums[index] += T(parity) * values[i];
  }
  if (!sums.empty()) {
    canonical.AddTileFrom(current, sums);
  }
}

template <LapackScalar T, class Provider, class Couplings>
class DistributedPSAHierarchyResponse;

template <LapackScalar T, class Provider, class Couplings>
class DistributedPSAHierarchyResult {
  static constexpr auto kBlocks = Provider::kRanks.size();
  static_assert(std::tuple_size_v<Couplings> == kBlocks);
  template <std::size_t... b>
  static auto NativeBank(std::index_sequence<b...>)
      -> std::tuple<std::optional<GlobalArray<T, 2 * Provider::kRanks[b]>>...>;
  template <std::size_t... b>
  static auto Layouts(std::index_sequence<b...>) -> std::tuple<std::optional<
      PSAExcitationLayout<std::tuple_element_t<b, Couplings>>>...>;
  template <std::size_t... b>
  static auto Sources(std::index_sequence<b...>)
      -> std::tuple<PSAAmbientTileSource<T, Provider::kRanks[b]>...>;

 public:
  using Plan = DistributedCCHierarchyPlan<T, Provider>;
  using PSA = Couplings;
  using Fields = Plan::Fields;
  using FieldAdjoints = std::array<DistributedWickAdjoint<T>, 20>;

  template <std::size_t rank>
    requires(rank > 0 && rank <= kBlocks)
  GlobalArrayView<const T, 1> Amplitudes() const& {
    const auto& values = blocks_[rank - 1];
    return values ? values->Handle() : GlobalArrayView<const T, 1>{};
  }
  template <std::size_t rank>
  auto Amplitudes() const&& = delete;
  template <std::size_t rank>
    requires(rank > 0 && rank <= kBlocks)
  GlobalArrayView<const T, 1> Lambda() const& {
    ArrayRequire(LambdaReport().output_valid, ArrayErrorCode::kLayout);
    const auto& values = left_blocks_[rank - 1];
    return values ? values->Handle() : GlobalArrayView<const T, 1>{};
  }
  template <std::size_t rank>
  auto Lambda() const&& = delete;
  const SolverReport& LambdaReport() const& {
    ArrayRequire(left_report_.has_value(), ArrayErrorCode::kLayout);
    return *left_report_;
  }
  const SolverReport& LambdaReport() const&& = delete;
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
  std::size_t LocalBytes() const {
    return local_bytes_;
  }
  const CCSDReport& Report() const& {
    return report_;
  }
  const CCSDReport& Report() const&& = delete;

 private:
  template <class>
  friend class CCSDMethod;
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  friend class DistributedPSAHierarchyResponse<T, Provider, Couplings>;
  using Response = DistributedPSAHierarchyResponse<T, Provider, Couplings>;
  static constexpr std::size_t kCompactTileSize = 32;
  struct ArchivedRight {
    std::array<GlobalArrayView<const T, 1>, kBlocks> models;
    std::span<const WickTileSource<T>> sources;
  };
  struct ArchivedLeft;
#if defined(AUTOQC_USE_HDF5)
  struct ArchivedLeft {
    ScratchSession& files;
    DiskBlockSolution solution;
  };
#endif

  static GlobalArraySpec<1> CompactSpec(const ExecutionContext& context,
                                        std::size_t count) {
    const auto ranks = as<std::size_t>(context.Size());
    return {{count}, {std::clamp(count / ranks, 1UZ, kCompactTileSize)}};
  }

  static std::size_t ArchivedTileWidth(std::size_t no, std::size_t nv,
                                       std::size_t ranks, std::size_t width) {
    std::size_t highest = 0;
    for (const auto rank : Provider::kRanks) {
      if (rank <= std::min(no, nv)) {
        highest = std::max(highest, rank);
      }
    }
    Plan::ForBlocks([&]<std::size_t, std::size_t rank> {
      if constexpr (rank >= 4 && rank <= 16) {
        if (rank == highest) {
          width = PSABalancedTileWidth<rank>(no, nv, ranks, width);
        }
      }
    });
    return width;
  }

#if defined(AUTOQC_USE_HDF5)
  struct ParkedRoot {
    ScratchSession* files;
    ScratchFileId id;
    std::size_t* read_bytes;
    std::array<std::size_t, kBlocks> shapes{};
    std::array<std::size_t, kBlocks + 1> offsets{};
  };
  static constexpr HdfCacheLimits kRootCaches{8UZ << 10, 16UZ << 10,
                                              16UZ << 10};
  static constexpr auto kRootCacheBytes = kRootCaches.chunk_bytes +
                                          kRootCaches.metadata_bytes +
                                          kRootCaches.sieve_bytes;
  static constexpr std::size_t kRootIOBytes = 4UZ << 10;
  static constexpr auto kRootTransferBytes = kRootCacheBytes + kRootIOBytes;

  auto ReserveRootIO(ExecutionContext& context, std::size_t limit) const {
    std::optional<decltype(owner_->ReserveExternalBytes(0))> hold;
    context.Validate([&] {
      ArrayRequire(owner_ && kRootTransferBytes <= limit,
                   ArrayErrorCode::kWorkspace);
      hold.emplace(owner_->ReserveExternalBytes(kRootCacheBytes));
    });
    return hold;
  }

  template <bool write, bool collective = false, class Work>
  void TransferParkedRoot(const ParkedRoot& root, Allocator allocator,
                          std::size_t limit, std::size_t& traffic,
                          const Work& work) const {
    auto& context = root.files->Context();
    const auto held = ReserveRootIO(context, limit);
    IOPlan<T, 2> io(context, allocator, kRootIOBytes);
    auto file = root.files->Open(
        root.id, write ? HdfFileMode::kCreateExclusive : HdfFileMode::kReadOnly,
        write ? 1UZ : 0UZ, kRootCaches);
    struct Dataset {
      Dataset(ScratchFile& file, std::size_t size)
          : values([&] {
              if constexpr (write) {
                return file.template Create<T, 2>("state", {{2, size}});
              } else {
                return file.template Open<T, 2>("state");
              }
            }()) {}
      HdfDataset<T, 2> values;
    };
    std::optional<Dataset> data;
    const auto prepare = [&] {
      auto& values = data.emplace(file, root.offsets.back()).values;
      if constexpr (!write) {
        StorageRequire(
            values.Describe().generation == 1 &&
                values.Describe().shape == std::array{2UZ, root.offsets.back()},
            StorageErrorCode::kSchema);
      }
    };
    const auto transfer = [&] {
      using Element = std::conditional_t<write, const T, T>;
      work([&](bool left, std::size_t b, std::size_t offset,
               std::span<Element> values) {
        const auto count = root.offsets[b + 1] - root.offsets[b];
        ArrayRequire(offset <= count && values.size() <= count - offset,
                     ArrayErrorCode::kLayout);
        if (!values.empty()) {
          const std::array begin{left ? 1UZ : 0UZ, root.offsets[b] + offset};
          const NDArray<Element, 2> block(values, {1, values.size()});
          if constexpr (write) {
            data->values.WriteBlock(begin, block, io);
          } else {
            data->values.ReadBlockInto(begin, block, io);
          }
          traffic = ArraySizeAdd(traffic, values.size_bytes());
        }
      });
    };
    const auto close = [&] {
      data->values.Close();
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

  template <bool collective = false, class Work>
  void WriteParkedRoot(ParkedRoot root, Allocator allocator, std::size_t limit,
                       std::size_t& written, const Work& work) {
    TransferParkedRoot<true, collective>(root, allocator, limit, written, work);
    parked_ = root;
    blocks_ = {};
    left_blocks_ = {};
    state_ = {};
    left_ = {};
    local_bytes_ = 0;
  }

  void ParkRoot(ScratchSession& files, ScratchFileId id, Allocator allocator,
                std::size_t limit, std::size_t& written, std::size_t& read) {
    auto& context = files.Context();
    ParkedRoot root{&files, id, &read};
    context.Validate([&] {
      ArrayRequire(!parked_ && LambdaReport().output_valid,
                   ArrayErrorCode::kLayout);
      for (std::size_t b = 0; b < kBlocks; ++b) {
        ArrayRequire(bool(left_blocks_[b]), ArrayErrorCode::kLayout);
        const auto left = left_blocks_[b]->Handle().AsConst();
        const auto right = RootBlock(context, left, b);
        root.shapes[b] = right.Size();
        root.offsets[b + 1] = ArraySizeAdd(
            root.offsets[b], right.Descriptor().LocalStorage().size());
      }
    });
    WriteParkedRoot(root, allocator, limit, written, [&](const auto& store) {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        store(false, b, 0, blocks_[b]->Descriptor().LocalStorage());
        store(true, b, 0, left_blocks_[b]->Descriptor().LocalStorage());
      }
    });
  }

  template <bool collective = false, class Work>
  void ReadParkedRoot(ExecutionContext& context, Allocator allocator,
                      std::size_t limit, const Work& work) const {
    const auto& root = *parked_;
    context.Require(&root.files->Context() == &context,
                    ArrayErrorCode::kLayout);
    TransferParkedRoot<false, collective>(root, allocator, limit,
                                          *root.read_bytes, work);
  }

  template <class Work>
  static void WithCheckpointRootTiles(
      ExecutionContext& context, BudgetAllocator<>& budget,
      const std::array<std::size_t, kBlocks>& counts, std::size_t bytes,
      const Work& work) {
    std::array<std::optional<GlobalArray<T, 1>>, kBlocks> models;
    std::array<T, kCompactTileSize> tile;
    const auto a = budget.GetAllocator();
    for (std::size_t b = 0; b < kBlocks; ++b) {
      models[b].emplace(
          GlobalArray<T, 1>::Layout(context, a, CompactSpec(context, counts[b]),
                                    budget.AvailableBytes()));
    }
    std::optional<BudgetAllocator<>::Reservation> held;
    std::size_t local_io = 0;
    context.Validate([&] {
      ArrayRequire(kRootTransferBytes <= budget.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      auto reserved = budget.ReserveBytes(kRootCacheBytes);
      ArrayRequire(static_cast<bool>(reserved), ArrayErrorCode::kWorkspace);
      held.emplace(std::move(reserved).Value());
      local_io = std::min(bytes, budget.AvailableBytes() - kRootIOBytes);
      (void)IOPlan<T, 1>::Query(local_io);
    });
    const auto shared_io = context.MinCount(local_io);
    work(std::as_const(models), std::span<T>(tile), shared_io,
         ArraySizeAdd(budget.AvailableBytes(), kRootCacheBytes));
  }

  void UnparkRoot(ExecutionContext& context, Allocator allocator,
                  std::size_t limit) {
    std::array<GlobalArraySpec<1>, kBlocks> specs;
    std::size_t bytes = 0;
    context.Validate([&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        specs[b] = CompactSpec(context, parked_->shapes[b]);
        bytes = ArraySizeAdd(
            bytes, GlobalArray<T, 1>::Query(context, specs[b]).TotalBytes());
      }
      bytes = ArrayMultiply(bytes, 2);
      ArrayRequire(ArraySizeAdd(bytes, kRootTransferBytes) <= limit,
                   ArrayErrorCode::kWorkspace);
    });
    for (auto* bank : {&blocks_, &left_blocks_}) {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        (*bank)[b].emplace(context, allocator, specs[b]);
      }
    }
    ReadParkedRoot(context, allocator, limit - bytes, [&](const auto& read) {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        const auto fill = [&](auto output, bool left) {
          const auto& layout = output.Descriptor();
          std::size_t offset = 0;
          for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
            const auto tile = output.WriteLocalTile(layout.LocalTileId(i));
            const auto values = tile.View().Storage();
            read(left, b, offset, values);
            offset += values.size();
          }
        };
        fill(blocks_[b]->Handle(), false);
        fill(left_blocks_[b]->Handle(), true);
      }
    });
    local_bytes_ = bytes;
    parked_.reset();
  }
#endif

  GlobalArrayView<const T, 1> RootBlock(ExecutionContext& context,
                                        GlobalArrayView<const T, 1> model,
                                        std::size_t block) const {
    ArrayRequire(
        blocks_[block] && &blocks_[block]->Descriptor().Context() == &context,
        ArrayErrorCode::kLayout);
    const auto source = blocks_[block]->Handle();
    GlobalArrayMatchLayout(model, source);
    return source;
  }

  void RestoreRoot(ExecutionContext& context,
                   const DistributedPSAHierarchyResult& previous) {
    context.Validate([&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        const auto output = blocks_[b]->Handle();
        const auto source = previous.RootBlock(context, output.AsConst(), b);
        const auto& layout = output.Descriptor();
        for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
          const auto tile = layout.LocalTileId(i);
          const auto from = source.LocalTile(tile);
          const auto to = output.WriteLocalTile(tile);
          CopyInto(from.View(), to.View());
        }
      }
    });
  }

  template <class Model, class Visit>
  void VisitRootTiles(ExecutionContext& context,
                      [[maybe_unused]] Allocator allocator,
                      [[maybe_unused]] std::size_t limit, const Model& model,
                      const Visit& visit) const {
#if defined(AUTOQC_USE_HDF5)
    if (parked_) {
      ReadParkedRoot(context, allocator, limit, [&](const auto& read) {
        std::array<T, kCompactTileSize> panel;
        for (std::size_t b = 0; b < kBlocks; ++b) {
          const auto& layout = model(b).Descriptor();
          const auto spec = CompactSpec(context, parked_->shapes[b]);
          ArrayRequire(layout.Shape() == spec.shape &&
                           layout.Distribution() == spec.distribution &&
                           (layout.TileCount() == 0 ||
                            layout.Boundaries(0)[1] ==
                                std::min(spec.shape[0], spec.tile_shape[0])),
                       ArrayErrorCode::kLayout);
          std::size_t offset = 0;
          for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
            const auto id = layout.LocalTileId(i);
            const auto values = std::span(panel).first(layout.TileShape(id)[0]);
            read(false, b, offset, values);
            visit(b, id, std::span<const T>(values));
            offset += values.size();
          }
          ArrayRequire(offset == parked_->offsets[b + 1] - parked_->offsets[b],
                       ArrayErrorCode::kLayout);
        }
      });
      return;
    }
#endif
    CollectivePhase(context, [&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        const auto source = RootBlock(context, model(b), b);
        const auto& layout = source.Descriptor();
        for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
          const auto id = layout.LocalTileId(i);
          const auto tile = source.LocalTile(id);
          visit(b, id, tile.View().Storage());
        }
      }
    });
  }

  bool WithinRootStep(ExecutionContext& context, Allocator allocator,
                      std::size_t limit,
                      const DistributedPSAHierarchyResult& previous,
                      double radius,
                      const ArchivedRight* archived = nullptr) const {
    std::array<double, 2> norms{};
    std::array<T, kCompactTileSize> panel;
    previous.VisitRootTiles(
        context, allocator, limit,
        [&](std::size_t b) {
          return archived ? archived->models[b] : blocks_[b]->Handle();
        },
        [&](std::size_t b, std::size_t id, std::span<const T> seed) {
          const auto accumulate = [&](std::span<const T> values) {
            for (std::size_t k = 0; k < values.size(); ++k) {
              norms[0] = std::hypot(norms[0], std::abs(values[k] - seed[k]));
              norms[1] = std::hypot(norms[1], std::abs(seed[k]));
            }
          };
          if (archived) {
            auto values = std::span(panel).first(seed.size());
            const auto& source = archived->sources[b];
            source.read(source.provider, id, values);
            accumulate(values);
          } else {
            const auto tile = blocks_[b]->Handle().LocalTile(id);
            accumulate(tile.View().Storage());
          }
        });
    context.Require(std::isfinite(norms[0]) && std::isfinite(norms[1]),
                    ArrayErrorCode::kNumeric);
    const auto scale = context.Max(std::max(norms[0], norms[1]));
    if (scale == 0.) {
      return true;
    }
    for (auto& norm : norms) {
      norm = (norm / scale) * (norm / scale);
    }
    context.Sum(std::span(norms));
    return std::sqrt(norms[0]) <=
           radius * std::max(1. / scale, std::sqrt(norms[1]));
  }

  std::size_t SolveLambda(
      ExecutionContext& context, Allocator allocator, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::size_t width, const LinearSolverOptions& options,
      EinsumExecutionPolicy execution, const FieldAdjoints& gradients = {},
      const DistributedPSAHierarchyResult* previous = nullptr,
      ScratchSession* files = nullptr, bool force_disk = false,
      const ArchivedRight* archived = nullptr, bool verify_seed = false,
      ArchivedLeft* archived_left = nullptr);

#if defined(AUTOQC_USE_HDF5)
  template <class Checkpoint>
  static DistributedPSAHierarchyResult RunMolecularCheckpoint(
      ExecutionContext& context, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      const Checkpoint& checkpoint,
      const std::array<std::uint64_t, 4>& reference, std::uint64_t build,
      ScratchSession* scratch);
#endif

  template <class Restore = std::nullptr_t>
  static DistributedPSAHierarchyResult RunResident(
      ExecutionContext& context, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      ScratchSession* scratch, const Restore& restore = nullptr) {
    try {
      return RunImpl(context, owner, limit, fields, domains, energies, width,
                     options, execution, scratch, restore, false);
    } catch (const ArrayError& e) {
      if (e.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
    return RunImpl(context, owner, limit, fields, domains, energies, width,
                   options, execution, scratch, restore, true);
  }

  static bool CanArchive(ExecutionContext& context, ScratchSession* scratch) {
#if defined(AUTOQC_USE_HDF5)
    return scratch &&
           (context.Size() == context.NodeSize() || scratch->SharedPath());
#else
    (void)context;
    (void)scratch;
    return false;
#endif
  }

  static DistributedPSAHierarchyResult Run(
      ExecutionContext& context, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      ScratchSession* scratch, CCAmplitudeStorage storage,
      const DistributedPSAHierarchyResult* previous = nullptr) {
    const auto resident = [&] {
      return RunResident(context, owner, limit, fields, domains, energies,
                         width, options, execution, scratch,
                         [&](auto& candidate, auto&) {
                           if (previous) {
                             candidate.RestoreRoot(context, *previous);
                           }
                         });
    };
#if defined(AUTOQC_USE_HDF5)
    if (storage == CCAmplitudeStorage::kHdf5) {
      context.Require(CanArchive(context, scratch), ArrayErrorCode::kLayout);
    } else {
      try {
        return resident();
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace ||
            !CanArchive(context, scratch)) {
          throw;
        }
      }
    }
    return RunArchivedResult(*scratch, owner, limit, fields, domains, energies,
                             width, options, execution,
                             [&](auto& phase, auto room, auto& report,
                                 const auto& models, const auto& store) {
                               RestoreArchivedSeed(context, previous, phase,
                                                   room, report, models, store);
                             });
#else
    (void)storage;
    return resident();
#endif
  }

  template <class Restore>
  static DistributedPSAHierarchyResult RunImpl(
      ExecutionContext& context, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      [[maybe_unused]] ScratchSession* scratch, const Restore& restore,
      bool streamed) {
    const auto [d, o, v] = domains;
    const auto no = ArraySizeAdd(ArrayMultiply(2, d), o);
    const auto nv = ArraySizeAdd(ArrayMultiply(2, v), o);
    context.MatchWords(std::array<std::uint64_t, 15>{
        0x5053414849455241ULL, d, o, v, width, streamed, options.max_iterations,
        std::bit_cast<std::uint64_t>(options.energy_tolerance),
        std::bit_cast<std::uint64_t>(options.residual_tolerance),
        options.mixing.history, options.mixing.minimum_history,
        std::bit_cast<std::uint64_t>(options.mixing.damping),
        std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
        std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit),
        options.mixing.profile});
    const auto allocator = owner.GetAllocator();
    BudgetAllocator phase(allocator, std::min(limit, context.MemoryLimit()));
    const auto a = phase.GetAllocator();
    DistributedPSAHierarchyResult result;
    decltype(Layouts(std::make_index_sequence<kBlocks>{})) coupling;
    using Bank = decltype(NativeBank(std::make_index_sequence<kBlocks>{}));
    Bank native, projected;
    Buffer<T> r, panel;
    Buffer<double> gaps;
    std::array<std::optional<GlobalArray<T, 2>>, kBlocks> canonical;
    std::array<std::optional<GlobalArray<T, 2>>, kBlocks> canonical_residual;
    std::array<std::optional<GlobalArray<T, 1>>, kBlocks> residual;
    std::array<std::optional<DistributedPSACoupling<T>>, kBlocks> maps;
    std::array<GlobalArraySpec<1>, kBlocks> compact;
    TensorMemoryPlan<T, kBlocks> memory;
    std::size_t metadata = 0, payload = 0;
    context.Validate([&] {
      ArrayRequire(energies.size() == ArraySizeAdd(no, nv),
                   ArrayErrorCode::kShape);
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        const auto count = std::get<b>(coupling)
                               .emplace(a, d, o, v, phase.AvailableBytes())
                               .Elements();
        compact[b] = CompactSpec(context, count);
        const auto size = GlobalArray<T, 1>::Query(context, compact[b]);
        memory.Add(std::array{size.elements}, size.alignment);
        payload = ArraySizeAdd(payload, size.elements);
        metadata = ArraySizeAdd(metadata, size.metadata_bytes);
      });
    });
    const auto persistent = ArraySizeAdd(metadata, memory.Bytes());
    result.local_bytes_ = persistent;
    auto reserved = phase.ReserveBytes(persistent);
    context.Require(static_cast<bool>(reserved), ArrayErrorCode::kWorkspace);
    context.Validate([&] {
      auto q = memory.Allocate(allocator);
      ArrayRequire(bool(q), ArrayErrorCode::kWorkspace);
      result.state_ = std::move(q).Value();
      std::ranges::fill(result.state_.Span(), T{});
    });
    for (std::size_t b = 0; b < kBlocks; ++b) {
      result.blocks_[b].emplace(context, allocator, compact[b],
                                memory.Bind(result.state_.Span(), b));
    }
    if constexpr (!std::same_as<Restore, std::nullptr_t>) {
      restore(result, phase);
    }
    context.Validate([&] {
      auto work = memory.Allocate(a);
      ArrayRequire(bool(work), ArrayErrorCode::kWorkspace);
      r = std::move(work).Value();
      std::ranges::fill(r.Span(), T{});
      gaps = AllocateSolverBuffer<double>(a, memory.elements);
      std::ranges::fill(gaps.Span(), 1.);
    });
    typename Plan::Seeds q_views;
    typename Plan::Residuals r_views;
    std::size_t slab = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      if (!compact[b].shape[0]) {
        return;
      }
      residual[b].emplace(context, a, compact[b], memory.Bind(r.Span(), b));
      const auto packed = std::get<b>(coupling)->GeneralShape();
      canonical[b].emplace(context, a,
                           GlobalArraySpec<2>{packed, {width, width}},
                           phase.AvailableBytes());
      const WickExcitationLayout<rank> layout(no, nv);
      const GlobalArraySpec<2 * rank> full{
          layout.Shape(), [&] {
            std::array<std::size_t, 2 * rank> tile{};
            tile.fill(width);
            return tile;
          }()};
      auto& q = std::get<b>(native);
      if (streamed) {
        q.emplace(GlobalArray<T, 2 * rank>::Layout(context, a, full,
                                                   phase.AvailableBytes()));
        canonical_residual[b].emplace(
            context, a, GlobalArraySpec<2>{packed, {width, width}},
            phase.AvailableBytes());
      } else {
        q.emplace(context, a, full, phase.AvailableBytes());
        std::get<b>(r_views) =
            std::get<b>(projected)
                .emplace(context, a, full, phase.AvailableBytes())
                .Handle();
      }
      std::get<b>(q_views) = q->Handle().AsConst();
      maps[b].emplace(context, a, phase.AvailableBytes(),
                      *std::get<b>(coupling),
                      result.blocks_[b]->Handle().AsConst(),
                      canonical[b]->Handle().AsConst());
      context.Validate([&] {
        auto extents = full.shape;
        for (auto& n : extents) {
          n = std::min(n, width);
        }
        slab = std::max({slab, streamed ? 0UZ : ArrayProduct(extents),
                         ArrayMultiply(std::min(width, packed[0]),
                                       std::min(width, packed[1])),
                         maps[b]->WorkspaceElements()});
        auto values = gaps.Span().subspan(memory.offsets[b], memory.counts[b]);
        const auto& desc = result.blocks_[b]->Descriptor();
        std::get<b>(coupling)->ForEachCoordinate(
            [&](std::size_t index, const auto& at, std::size_t) {
              const auto [id, offset] =
                  PSAElementAddress(desc, std::array{index});
              if (!desc.IsLocal(id)) {
                return;
              }
              // Fixed-width 1D tiles are contiguous in owner order here.
              const auto local = id / as<std::size_t>(context.Size());
              values[local * compact[b].tile_shape[0] + offset] =
                  Gap(domains, energies, at);
            });
      });
    });
    const auto space = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return GlobalArraySolverSpace<T, double>::Prepare(
          context, memory.elements - payload,
          result.blocks_[b]->Handle().AsConst()...);
    }(std::make_index_sequence<kBlocks>{});
    if (space.Dimension() == 0) {
      result.report_.status = SolverStatus::kConverged;
      result.report_.converged = true;
      result.report_.controlled_peak_upper_bound_bytes =
          ArraySizeAdd(persistent, phase.Stats().peak_bytes);
      return result;
    }
    context.Validate([&] { panel = AllocateSolverBuffer<T>(a, slab); });
    decltype(Sources(std::make_index_sequence<kBlocks>{})) tile_sources;
    std::array<WickTileSource<T>, kBlocks> bindings{};
    std::size_t sources = 0;
    if (streamed) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (maps[b]) {
          auto& source = std::get<b>(tile_sources);
          const auto view = std::get<b>(q_views);
          source = {view, canonical[b]->Handle().AsConst(), panel.Span()};
          bindings[sources++] = {20 + b, view.Descriptor().Identity(), &source,
                                 &PSAAmbientTileSource<T, rank>::Read};
        }
      });
    }
    Plan equations(context, a, Plan::Bind(fields, q_views),
                   phase.AvailableBytes(), execution,
                   std::span(bindings).first(sources));
    const auto evaluate = [&] {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (maps[b]) {
          maps[b]->ExpandInto(result.blocks_[b]->Handle().AsConst(),
                              canonical[b]->Handle(), panel.Span());
          if (!streamed) {
            TransferPSARepresentatives<true>(
                context, WickExcitationLayout<rank>(no, nv),
                canonical[b]->Handle().AsConst(), std::get<b>(native)->Handle(),
                panel.Span());
          }
        }
      });
      if (streamed) {
        const auto energy = StreamValueResidual(context, equations, q_views,
                                                canonical, canonical_residual);
        for (std::size_t b = 0; b < kBlocks; ++b) {
          if (maps[b]) {
            maps[b]->ProjectInto(canonical_residual[b]->Handle().AsConst(),
                                 residual[b]->Handle(), panel.Span());
          }
        }
        return energy;
      }
      const auto close = [&] {
        Plan::ForBlocks([&]<std::size_t b, std::size_t> {
          const auto q = std::get<b>(q_views);
          if (q.IsBound() && q.Descriptor().RemoteAccessOpen()) {
            q.CloseRemoteAccess();
          }
        });
      };
      T energy;
      try {
        if (context.Size() > 1) {
          Plan::ForBlocks([&]<std::size_t b, std::size_t> {
            const auto q = std::get<b>(q_views);
            if (q.IsBound()) {
              q.OpenRemoteAccess();
            }
          });
        }
        energy = equations.ValueResidualInto(r_views);
      } catch (...) {
        close();
        throw;
      }
      close();
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        if (maps[b]) {
          TransferPSARepresentatives<false>(
              context, WickExcitationLayout<rank>(no, nv),
              std::get<b>(r_views).AsConst(), canonical[b]->Handle(),
              panel.Span());
          maps[b]->ProjectInto(canonical[b]->Handle().AsConst(),
                               residual[b]->Handle(), panel.Span());
        }
      });
      return energy;
    };
    const auto solve = [&](auto& mixing) {
      const auto allocated = phase.Stats().allocations;
      CCSDIterateInto<T>(result.state_.Span(), r.Span(), gaps.Span(), options,
                         options.mixing, mixing, result.report_, evaluate);
      result.report_.hot_controlled_allocations =
          phase.Stats().allocations - allocated;
      context.Require(result.report_.hot_controlled_allocations == 0,
                      ArrayErrorCode::kWorkspace);
    };
    using Space = std::remove_cvref_t<decltype(space)>;
    std::optional<MixingWorkspacePlan<Space, Space>> mix;
    context.Validate(
        [&] { mix.emplace(DIISWorkspace(space, space, options.mixing)); });
#if defined(AUTOQC_USE_HDF5)
    if (streamed && scratch &&
        context.MaxCount(mix->Bytes() > phase.AvailableBytes())) {
      constexpr auto cache = DiskDIISWorkspace<T, Space>::kCache;
      constexpr auto external =
          cache.chunk_bytes + cache.metadata_bytes + cache.sieve_bytes;
      std::optional<BudgetAllocator<>::Reservation> tracked;
      std::optional<decltype(owner.ReserveExternalBytes(0))> cache_reservation;
      context.Validate([&] {
        auto charge = phase.ReserveBytes(external);
        ArrayRequire(bool(charge), ArrayErrorCode::kWorkspace);
        tracked.emplace(std::move(charge).Value());
        cache_reservation.emplace(owner.ReserveExternalBytes(external));
      });
      const auto room =
          std::min(phase.AvailableBytes(), owner.AvailableBytes());
      const bool blocked = context.MaxCount(
          DiskDIISWorkspace<T, Space>::MinimumBytes(space, *mix) > room);
      const auto stats =
          blocked
              ? WithDiskDIISWorkspace<T, true>(space, options.mixing, *scratch,
                                               "psa_diis", a, room, solve)
              : WithDiskDIISWorkspace<T>(space, options.mixing, *scratch,
                                         "psa_diis", a, room, solve);
      result.report_.blocked_diis = blocked;
      result.report_.diis_history_resident_bytes = stats.resident_bytes;
      result.report_.diis_history_spill_bytes = stats.written_bytes;
      result.report_.diis_history_reload_bytes = stats.read_bytes;
      result.report_.external_payload_bytes = external;
    } else
#endif
    {
      Buffer<std::byte> history;
      context.Validate([&] {
        ArrayRequire(mix->Bytes() <= phase.AvailableBytes(),
                     ArrayErrorCode::kWorkspace);
        auto storage = mix->Allocate(a);
        ArrayRequire(static_cast<bool>(storage), ArrayErrorCode::kWorkspace);
        history = std::move(storage).Value();
      });
      MixingWorkspace mixing(*mix, space, space, history.Span());
      result.report_.diis_history_resident_bytes =
          ArrayMultiply(ArrayMultiply(2, mix->Capacity()),
                        ArrayMultiply(memory.elements, sizeof(T)));
      solve(mixing);
    }
    result.report_.streamed_residual = streamed;
    result.report_.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(persistent, phase.Stats().peak_bytes);
    return result;
  }

  using Canonical = std::array<std::optional<GlobalArray<T, 2>>, kBlocks>;

  static T StreamValueResidual(
      ExecutionContext& context, Plan& equations, const Plan::Seeds& models,
      Canonical& canonical, Canonical& residual,
      DistributedWickRemoteScratch<T>* fixed = nullptr) {
    const auto each = [&](auto&& operation) {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (canonical[b]) {
          operation(canonical[b]->Handle());
          operation(residual[b]->Handle());
        }
      }
    };
    const auto close = [&] {
      each([](auto view) {
        if (view.Descriptor().RemoteAccessOpen()) {
          view.CloseRemoteAccess();
        }
      });
    };
    try {
      if (context.Size() > 1) {
        each([](auto view) { view.OpenRemoteAccess(); });
      }
      const auto value = equations.ValueResidualTiles(
          models,
          [&]<std::size_t b, std::size_t rank>(std::size_t id, auto values) {
            PublishPSACanonicalTile<rank>(std::get<b>(models), id, values,
                                          residual[b]->Handle());
          },
          kPSACanonicalTile, fixed);
      close();
      return value;
    } catch (...) {
      close();
      throw;
    }
  }

  template <class Index>
  static double Gap(std::array<std::size_t, 3> domains,
                    std::span<const double> energies, const Index& at) {
    constexpr auto rank = std::tuple_size_v<Index> / 2;
    const auto [d, o, v] = domains;
    const auto no = 2 * d + o;
    const auto eps = [&](std::size_t p, bool virtuals) {
      if (virtuals && p >= o) {
        return .5 * (energies[no + p - o] + energies[no + v + p]);
      }
      if (!virtuals && p < d) {
        return .5 * (energies[p] + energies[d + o + p]);
      }
      const auto open = virtuals ? p : p - d;
      return .5 * (energies[d + open] + energies[no + v + open]);
    };
    double gap = 0.;
    for (std::size_t j = 0; j < rank; ++j) {
      gap += eps(at[rank + j], true) - eps(at[j], false);
    }
    return gap;
  }

#if defined(AUTOQC_USE_HDF5)
  static void RestoreArchivedSeed(ExecutionContext& context,
                                  const DistributedPSAHierarchyResult* previous,
                                  BudgetAllocator<>& phase, std::size_t room,
                                  CCSDReport& report, const auto& models,
                                  const auto& store) {
    if (previous) {
      const auto views = std::apply(
          [](const auto&... model) {
            return std::array{model.Handle().AsConst()...};
          },
          models);
      previous->VisitRootTiles(
          context, phase.GetAllocator(), room,
          [&](std::size_t b) { return views[b]; }, store);
      if (previous->parked_) {
        report.external_payload_bytes =
            std::max(report.external_payload_bytes,
                     ArraySizeAdd(phase.ReservedBytes(), kRootCacheBytes));
      }
    }
  }

  template <class Respond>
  static DistributedPSAHierarchyResult RunArchivedTrial(
      ScratchSession& scratch, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      const DistributedPSAHierarchyResult* previous,
      const CCArchivedRootTarget& target, const Respond& respond) {
    auto& context = scratch.Context();
    bool valid = false;
    return RunArchived(
        scratch, owner, limit, fields, domains, energies, width, options,
        execution,
        [&](auto& phase, auto room, auto& report, const auto& models,
            const auto& store) {
          RestoreArchivedSeed(context, previous, phase, room, report, models,
                              store);
        },
        [&](auto& phase, std::size_t room, auto& result, const auto& specs,
            const auto& models, const auto& read) {
          if (!valid) {
            return;
          }
          ParkedRoot root{target.files, target.id, target.read_bytes};
          context.Validate([&] {
            for (std::size_t b = 0; b < kBlocks; ++b) {
              ArrayRequire(bool(result.left_blocks_[b]),
                           ArrayErrorCode::kLayout);
              root.shapes[b] = specs[b].shape[0];
              root.offsets[b + 1] = ArraySizeAdd(
                  root.offsets[b],
                  result.left_blocks_[b]->Descriptor().LocalStorage().size());
            }
          });
          result.report_.external_payload_bytes =
              std::max(result.report_.external_payload_bytes,
                       ArraySizeAdd(phase.ReservedBytes(), kRootCacheBytes));
          result.WriteParkedRoot(
              root, phase.GetAllocator(), room, *target.written_bytes,
              [&](const auto& store) {
                std::array<T, kCompactTileSize> tile;
                Plan::ForBlocks([&]<std::size_t b, std::size_t> {
                  const auto& layout = std::get<b>(models).Descriptor();
                  std::size_t offset = 0;
                  for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
                    const auto id = layout.LocalTileId(i);
                    auto values =
                        std::span(tile).first(layout.TileShape(id)[0]);
                    read(b, id, values);
                    store(false, b, offset, values);
                    offset += values.size();
                  }
                  store(true, b, 0,
                        result.left_blocks_[b]->Descriptor().LocalStorage());
                });
              });
        },
        [&](auto& phase, auto room, auto& result, const ArchivedRight& right,
            const auto&) { valid = respond(phase, room, result, right); });
  }

  template <class Initialize>
  static DistributedPSAHierarchyResult RunArchivedResult(
      ScratchSession& scratch, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      const Initialize& initialize) {
    auto& context = scratch.Context();
    const auto allocator = owner.GetAllocator();
    return RunArchived(
        scratch, owner, limit, fields, domains, energies, width, options,
        execution, initialize,
        [&](auto& phase, auto room, auto& result, const auto& specs,
            const auto&, const auto& read) {
          context.Validate([&] {
            for (const auto& spec : specs) {
              result.local_bytes_ = ArraySizeAdd(
                  result.local_bytes_,
                  GlobalArray<T, 1>::Query(context, spec).TotalBytes());
            }
            ArrayRequire(result.local_bytes_ <= room,
                         ArrayErrorCode::kWorkspace);
          });
          auto held = phase.ReserveBytes(result.local_bytes_);
          context.Require(bool(held), ArrayErrorCode::kWorkspace);
          for (std::size_t b = 0; b < kBlocks; ++b) {
            result.blocks_[b].emplace(context, allocator, specs[b]);
          }
          CollectivePhase(context, [&] {
            for (std::size_t b = 0; b < kBlocks; ++b) {
              const auto output = result.blocks_[b]->Handle();
              const auto& layout = output.Descriptor();
              for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
                const auto id = layout.LocalTileId(i);
                const auto lease = output.WriteLocalTile(id);
                read(b, id, lease.View().Storage());
              }
            }
          });
          result.report_.controlled_peak_upper_bound_bytes =
              ArraySizeAdd(phase.Stats().live_bytes, result.local_bytes_);
        });
  }

  template <class Initialize, class Finish, class Respond = std::nullptr_t>
  static DistributedPSAHierarchyResult RunArchived(
      ScratchSession& scratch, const MoleOwner& owner, std::size_t limit,
      const Fields& fields, std::array<std::size_t, 3> domains,
      std::span<const double> energies, std::size_t width,
      const CCSDOptions& options, EinsumExecutionPolicy execution,
      const Initialize& initialize, const Finish& finish,
      const Respond& respond = nullptr) {
    auto& context = scratch.Context();
    const auto [d, o, v] = domains;
    const auto no = ArraySizeAdd(ArrayMultiply(2, d), o);
    const auto nv = ArraySizeAdd(ArrayMultiply(2, v), o);
    BudgetAllocator phase(owner.GetAllocator(),
                          std::min(limit, context.MemoryLimit()));
    const auto a = phase.GetAllocator();
    const auto room = [&] {
      return std::min(phase.AvailableBytes(), owner.AvailableBytes());
    };
    DistributedPSAHierarchyResult result;
    decltype(Layouts(std::make_index_sequence<kBlocks>{})) coupling;
    std::array<GlobalArraySpec<1>, kBlocks> compact;
    const auto ranks = as<std::size_t>(context.Size());
    context.MatchWords(std::array<std::uint64_t, 13>{
        0x5053414152434856ULL, d, o, v, width, options.max_iterations,
        std::bit_cast<std::uint64_t>(options.energy_tolerance),
        std::bit_cast<std::uint64_t>(options.residual_tolerance),
        options.mixing.history, options.mixing.minimum_history,
        std::bit_cast<std::uint64_t>(options.mixing.damping),
        std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
        std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit)});
    context.Validate([&] {
      ArrayRequire(energies.size() == ArraySizeAdd(no, nv),
                   ArrayErrorCode::kShape);
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        using Layout = std::tuple_element_t<b, decltype(coupling)>::value_type;
        auto& map = std::get<b>(coupling).emplace(a, d, o, v, room(),
                                                  Layout::Storage::kProcedural);
        const auto count = map.Elements();
        compact[b] = CompactSpec(context, count);
        const auto tile = compact[b].tile_shape[0];
        map.ForEachCoordinate(
            [&](std::size_t index, const auto& at, std::size_t) {
              const auto id = index / tile;
              if (id % ranks == as<std::size_t>(context.Rank())) {
                const auto gap = Gap(domains, energies, at);
                ArrayRequire(std::isfinite(gap) && gap != 0.,
                             ArrayErrorCode::kNumeric);
              }
            });
      });
    });
    using Binding = std::variant<GlobalArrayView<const T, 1>>;
    [[maybe_unused]] ArchivedRight right{};
    RunArchivedCC<T>(
        scratch, owner, phase, room, "psa_hierarchy",
        std::array<Binding, kBlocks>{}, compact, 0, options, result.report_,
        [&](const auto& layouts, const auto& store) {
          if constexpr (!std::same_as<Respond, std::nullptr_t>) {
            right.models = std::apply(
                [](const auto&... model) {
                  return std::array{model.Handle().AsConst()...};
                },
                layouts);
          }
          initialize(phase, room(), result.report_, layouts, store);
        },
        [&](auto, auto sources, const auto& layouts, const auto& iterate) {
          using Bank =
              decltype(NativeBank(std::make_index_sequence<kBlocks>{}));
          Bank native;
          Canonical canonical, residual;
          typename Plan::Seeds models;
          std::array<std::optional<DistributedPSACoupling<T>>, kBlocks> maps;
          decltype(Sources(std::make_index_sequence<kBlocks>{})) native_sources;
          std::array<WickTileSource<T>, kBlocks> bindings{};
          std::size_t active = 0, panel_elements = 0, tile_elements = 0;
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            const auto compact_model = std::get<b>(layouts).Handle();
            if (!compact_model.Size()) {
              return;
            }
            const auto packed = std::get<b>(coupling)->GeneralShape();
            const GlobalArraySpec<2> spec{packed, {width, width}};
            canonical[b].emplace(context, a, spec, room());
            residual[b].emplace(context, a, spec, room());
            const WickExcitationLayout<rank> layout(no, nv);
            GlobalArraySpec<2 * rank> full;
            full.shape = layout.Shape();
            full.tile_shape.fill(width);
            auto& q = std::get<b>(native).emplace(
                GlobalArray<T, 2 * rank>::Layout(context, a, full, room()));
            const auto model = q.Handle().AsConst();
            std::get<b>(models) = model;
            maps[b].emplace(context, a, room(), *std::get<b>(coupling),
                            compact_model, canonical[b]->Handle().AsConst());
            auto& source = std::get<b>(native_sources);
            source.native = model;
            source.canonical = canonical[b]->Handle().AsConst();
            bindings[active++] = {20 + b, model.Descriptor().Identity(),
                                  &source,
                                  &PSAAmbientTileSource<T, rank>::Read};
            panel_elements =
                std::max({panel_elements, maps[b]->TileWorkspaceElements(),
                          ArrayMultiply(std::min(width, packed[0]),
                                        std::min(width, packed[1]))});
            tile_elements = std::max(tile_elements, compact[b].tile_shape[0]);
          });
          Buffer<T> panel, projected;
          context.Validate([&] {
            panel = AllocateSolverBuffer<T>(a, panel_elements);
            projected = AllocateSolverBuffer<T>(a, tile_elements);
          });
          std::apply(
              [&](auto&... source) { ((source.panel = panel.Span()), ...); },
              native_sources);
          Plan equations(context, a, Plan::Bind(fields, models), room(),
                         execution, std::span(bindings).first(active));
          using Remote = DistributedWickRemoteScratch<T>;
          using Key = Remote::Key;
          Buffer<Key> field_keys;
          Buffer<T> field_values;
          std::optional<Remote> fixed;
          constexpr bool kHighRank = std::ranges::max(Provider::kRanks) >= 4;
          auto evaluate = [&](const auto& emit, auto* shared) {
            if constexpr (kHighRank) {
              if (ranks > 1) {
                std::apply(
                    [&](auto&... source) { ((source.cache = shared), ...); },
                    native_sources);
              }
            }
            std::array<double, kCompactTileSize> gap_panel{};
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              if (maps[b]) {
                maps[b]->ExpandFromTiles(
                    canonical[b]->Handle(), panel.Span(),
                    [&](std::size_t id, std::span<T> values) {
                      sources[b].read(sources[b].provider, id, values);
                    });
              }
            });
            const auto energy =
                StreamValueResidual(context, equations, models, canonical,
                                    residual, fixed ? &*fixed : nullptr);
            Plan::ForBlocks([&]<std::size_t b, std::size_t> {
              if (maps[b]) {
                const auto model = std::get<b>(layouts).Handle();
                const auto general = residual[b]->Handle().AsConst();
                const auto& descriptor = general.Descriptor();
                maps[b]->ProjectTiles(
                    general, panel.Span(), projected.Span(),
                    [&](std::size_t id, std::span<const T> values,
                        const auto& sources) {
                      auto gaps = std::span(gap_panel).first(values.size());
                      std::ranges::fill(gaps, 0.);
                      sources([&](std::size_t at, std::size_t tile,
                                  std::size_t offset) {
                        if (gaps[at] != 0.) {
                          return;
                        }
                        const auto index = PSATileCoordinate(
                            descriptor.TileOrigin(tile),
                            descriptor.TileShape(tile), offset);
                        const auto row =
                            index[0] * descriptor.Shape()[1] + index[1];
                        const auto spatial =
                            std::get<b>(coupling)->SpatialTuple(row);
                        gaps[at] = Gap(domains, energies, spatial);
                      });
                      emit(model, b, id,
                           NDArray<const T, 1>(values, {values.size()}), gaps);
                    });
              }
            });
            return energy;
          };
          if constexpr (kHighRank) {
            iterate(
                evaluate, nullptr,
                [&](std::size_t bytes) {
                  if (ranks > 1 && context.NodeSize() == context.Size()) {
                    constexpr auto kMaxPanels = 768UZ;
                    std::size_t tiles = 0;
                    for (const auto& field : fields) {
                      std::visit(
                          [&](auto view) {
                            const auto& layout = view.Descriptor();
                            tiles += std::min(
                                kMaxPanels - tiles,
                                layout.TileCount() - layout.LocalTileCount());
                          },
                          field);
                    }
                    const auto square = ArrayMultiply(width, width);
                    const auto stride = ArrayMultiply(square, square);
                    const auto slot_bytes = ArraySizeAdd(
                        sizeof(Key), ArrayMultiply(stride, sizeof(T)));
                    const auto slots = std::min(tiles, bytes / 8 / slot_bytes);
                    if (slots) {
                      auto keys = Buffer<Key>::CreateForOverwrite(a, slots);
                      if (keys) {
                        auto values = Buffer<T>::CreateForOverwrite(
                            a, ArrayMultiply(slots, stride));
                        if (values) {
                          field_keys = std::move(keys).Value();
                          field_values = std::move(values).Value();
                          bytes -= ArraySizeAdd(field_keys.Bytes(),
                                                field_values.Bytes());
                          fixed.emplace(context, field_keys.Span(),
                                        field_values.Span(), stride,
                                        Remote::Scope::kPrepared);
                          fixed->PrepareFixed(
                              std::span(fields).first(fields.size()));
                        }
                      }
                    }
                  }
                  equations.PrepareResidualReuse(
                      models, bytes, kPSACanonicalTile, [](const auto& at) {
                        return PSACanonicalCoordinate<
                            std::tuple_size_v<
                                std::remove_cvref_t<decltype(at)>> /
                            2>(at);
                      });
                },
                ranks > 1 ? 64UZ : 0UZ);
          } else {
            iterate(evaluate, nullptr);
          }
        },
        nullptr, !std::same_as<Respond, std::nullptr_t>,
        [&](auto, auto sources, auto&, const auto& close) {
          if constexpr (!std::same_as<Respond, std::nullptr_t>) {
            std::apply([](auto&... map) { (map.reset(), ...); }, coupling);
            right.sources = sources;
            respond(phase, room(), result, right, close);
            right.sources = {};
          }
        },
        [&](const auto& layouts, const auto& read) {
          finish(phase, room(), result, compact, layouts, read);
        },
        // The response imports this contiguous compact state once.
        HdfCacheLimits{1, 8UZ << 10, 4UZ << 10});
    result.report_.archived_amplitudes = true;
    result.report_.controlled_peak_upper_bound_bytes =
        std::max(result.report_.controlled_peak_upper_bound_bytes,
                 phase.Stats().peak_bytes);
    return result;
  }
#endif

  std::shared_ptr<const MoleOwner> owner_;
  Buffer<T> state_, left_;
  std::array<std::optional<GlobalArray<T, 1>>, kBlocks> blocks_, left_blocks_;
  CCSDReport report_;
  std::optional<SolverReport> left_report_;
  std::size_t local_bytes_ = 0;
#if defined(AUTOQC_USE_HDF5)
  std::optional<ParkedRoot> parked_;
#endif
};

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_PSA_HPP
