#ifndef AUTOQC_CC_DISTRIBUTED_COUPLING_HPP
#define AUTOQC_CC_DISTRIBUTED_COUPLING_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/coupling.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/solver.hpp"

namespace autoqc {

static constexpr std::size_t CCSDMOTileWidth(std::size_t occupied,
                                             bool restricted = false) {
  if (restricted) {
    return 4;
  }
  return occupied % 2 == 0 ? std::gcd(occupied, 4UZ) : 4UZ;
}

template <class T, std::size_t rank>
static std::pair<std::size_t, std::size_t> PSAElementAddress(
    const GlobalArrayDescriptor<T, rank>& layout,
    const std::array<std::size_t, rank>& at) {
  std::array<std::size_t, rank> tile{};
  std::size_t offset = 0;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const auto edges = layout.Boundaries(axis);
    const auto i = as<std::size_t>(std::ranges::upper_bound(edges, at[axis]) -
                                   edges.begin() - 1);
    tile[axis] = i;
    offset = offset * (edges[i + 1] - edges[i]) + at[axis] - edges[i];
  }
  return {layout.TileId(tile), offset};
}

template <std::size_t rank>
static std::array<std::size_t, rank> PSATileCoordinate(
    std::array<std::size_t, rank> origin, std::span<const std::size_t> shape,
    std::size_t index) {
  for (std::size_t a = rank; a-- > 0;) {
    origin[a] += index % shape[a];
    index /= shape[a];
  }
  return origin;
}

template <std::size_t arity, class Visit>
static void ForEachPauliAllowed(const std::array<std::size_t, arity>& origin,
                                const std::array<std::size_t, arity>& shape,
                                const Visit& visit) {
  static_assert(arity > 0 && arity % 2 == 0);
  constexpr auto rank = arity / 2;
  auto indices = origin;
  const auto walk = [&](const auto& self, std::size_t axis,
                        std::size_t offset) -> void {
    if (axis == arity) {
      visit(indices, offset);
      return;
    }
    const auto group = axis < rank ? 0UZ : rank;
    const auto used = std::span(indices).subspan(group, axis - group);
    for (std::size_t j = 0; j < shape[axis]; ++j) {
      const auto value = origin[axis] + j;
      if (std::ranges::find(used, value) == used.end()) {
        indices[axis] = value;
        self(self, axis + 1, offset * shape[axis] + j);
      }
    }
  };
  walk(walk, 0, 0);
}

template <std::size_t rank>
static bool PSACanonicalCoordinate(
    const std::array<std::size_t, 2 * rank>& at) {
  for (std::size_t i = 1; i < rank; ++i) {
    if (at[i - 1] >= at[i] || at[rank + i - 1] >= at[rank + i]) {
      return false;
    }
  }
  return true;
}

static constexpr auto kPSACanonicalTile = [](const auto& model,
                                             std::size_t tile) {
  const auto& layout = model.Descriptor();
  const auto coordinates = layout.Coordinates(tile);
  constexpr auto rank = std::tuple_size_v<decltype(coordinates)> / 2;
  // Greedily choose the smallest strictly increasing tuple in each group.
  for (const auto start : {0UZ, rank}) {
    std::size_t next = 0;
    for (auto axis = start; axis < start + rank; ++axis) {
      const auto edges = layout.Boundaries(axis);
      const auto index = std::max(next, edges[coordinates[axis]]);
      if (index >= edges[coordinates[axis] + 1]) {
        return false;
      }
      next = index + 1;
    }
  }
  return true;
};

template <std::size_t rank, LapackScalar T>
static void PublishPSACanonicalTile(GlobalArrayView<const T, 2 * rank> native,
                                    std::size_t id, NDArray<const T> values,
                                    GlobalArrayView<T, 2> canonical,
                                    T scale = T{1}) {
  const auto& full = native.Descriptor();
  const auto& packed = canonical.Descriptor();
  const auto shape = full.TileShape(id);
  const auto origin = full.TileOrigin(id);
  const WickExcitationLayout<rank> layout(full.Shape()[0], full.Shape()[rank]);
  const auto cols = packed.Shape()[1];
  for (std::size_t i = 0; i < values.Size(); ++i) {
    const auto at = PSATileCoordinate(origin, shape, i);
    if (PSACanonicalCoordinate<rank>(at)) {
      const auto row = layout.Map(at).first;
      const auto [tile, offset] =
          PSAElementAddress(packed, std::array{row / cols, row % cols});
      const auto raw = values.Read(values.LinearOffset(i));
      const auto value = scale == T{1} ? raw : scale * raw;
      canonical.PutTileRangeFrom(tile, offset, std::span(&value, 1));
    }
  }
}

template <std::size_t rank>
  requires(rank >= 4 && rank <= 16)
static constexpr std::size_t PSABalancedTileWidth(std::size_t no,
                                                  std::size_t nv,
                                                  std::size_t ranks,
                                                  std::size_t width) {
  constexpr std::size_t kMaxCoordinates = 256;
  if (width != 4 || ranks == 0 || (rank == 4 && ranks == 1) ||
      ranks > kMaxCoordinates || no > 16 || nv > 16) {
    return width;
  }
  const WickExcitationLayout<rank> layout(no, nv);
  if (layout.Elements() < 2 || layout.Elements() > kMaxCoordinates) {
    return width;
  }
  const auto score = [&](std::size_t candidate) {
    std::array<std::array<std::uint8_t, 2 * rank>, kMaxCoordinates> tiles;
    auto used = std::span(tiles).first(layout.Elements());
    for (std::size_t i = 0; i < used.size(); ++i) {
      const auto at = layout.Coordinates(i);
      for (std::size_t a = 0; a < at.size(); ++a) {
        used[i][a] = as<std::uint8_t>(at[a] / candidate);
      }
    }
    std::ranges::sort(used);
    const auto duplicates = std::ranges::unique(used);
    std::array<double, kMaxCoordinates> loads{};
    for (auto it = used.begin(); it != duplicates.begin(); ++it) {
      std::size_t owner = 0;
      double volume = 1.;
      for (std::size_t a = 0; a < it->size(); ++a) {
        const auto extent = layout.Shape()[a];
        const auto tile = (*it)[a];
        const auto tiles_per_axis = (extent - 1) / candidate + 1;
        owner = (owner * tiles_per_axis + tile) % ranks;
        volume *= as<double>(std::min(candidate, extent - tile * candidate));
      }
      loads[owner] += volume;
    }
    return std::pair{
        std::ranges::count_if(loads, [](double n) { return n > 0; }),
        std::ranges::max(loads)};
  };
  const auto [owners, peak] = score(width);
  if (ranks > 1 && as<std::size_t>(owners) == ranks) {
    return width;
  }
  const auto [split_owners, split_peak] = score(3);
  // A single rank needs a larger padding reduction to offset more panels.
  if (ranks == 1) {
    return 4. * split_peak <= peak ? 3 : width;
  }
  return split_owners > owners && 2. * split_peak <= peak ? 3 : width;
}

// Compact PSA coordinates use the host-generated spatial ordering. General
// coordinates use the colex hole-by-particle matrix. Resident maps gather
// into owner tiles. File-backed seeds accumulate one panel at a time.
template <LapackScalar T>
class DistributedPSACoupling {
  enum class Map : std::uint8_t { kExpand, kProject, kExpandVjp, kProjectVjp };
  struct Address {
    std::size_t tile, offset;
  };
  struct Entry {
    Address from, to;
    double primal, dual;
  };
  struct Schedule {
    Buffer<Entry> entries;
    std::size_t workspace = 0, panel_elements = 0;
    bool publish = false;
  };
  using CouplingVisitor = void (*)(const void*, std::size_t, std::size_t,
                                   double, double);
  struct Procedural {
    std::array<std::size_t, 3> domains;
    Allocator allocator;
    void (*visit)(const Procedural&, const void*, CouplingVisitor);
    Buffer<T> compact;
    Buffer<Address> representatives;
  };

 public:
  template <class Provider>
  DistributedPSACoupling(ExecutionContext& context, Allocator allocator,
                         std::size_t limit,
                         const PSAExcitationLayout<Provider>& coupling,
                         GlobalArrayView<const T, 1> compact,
                         GlobalArrayView<const T, 2> general)
      : context_(context),
        budget_(allocator, std::min(limit, context.MemoryLimit())),
        compact_(compact),
        general_(general) {
    context_.Validate([&] {
      CheckView(compact_, false);
      CheckView(general_);
      ArrayRequire(compact_.Descriptor().Shape()[0] == coupling.Elements() &&
                       general_.Descriptor().Shape() == coupling.GeneralShape(),
                   ArrayErrorCode::kShape);
    });
    const auto [d, o, v] = coupling.Domains();
    context_.MatchWords(std::array<std::uint64_t, 7>{
        0x505341434f55504cULL, Provider::kRank, d, o, v,
        compact_.Descriptor().Identity(), general_.Descriptor().Identity()});
    const auto prepare = [&] {
      context_.Validate([&] {
        const auto& c = compact_.Descriptor();
        const auto& g = general_.Descriptor();
        const auto visit = [&](auto&& process) {
          const auto cols = g.Shape()[1];
          coupling.ForEachCoupling([&](std::size_t col, std::size_t row,
                                       double primal, double dual) {
            const auto [ct, ci] = PSAElementAddress(c, std::array{col});
            const auto [gt, gi] =
                PSAElementAddress(g, std::array{row / cols, row % cols});
            process(Address{ct, ci}, Address{gt, gi}, primal, dual);
          });
        };
        std::size_t expansions = 0, projections = 0;
        visit([&](Address x, Address y, double, double) {
          expansions += g.IsLocal(y.tile);
          projections += c.IsLocal(x.tile);
        });
        auto a = budget_.GetAllocator();
        expansion_.entries = AllocateSolverBuffer<Entry>(a, expansions);
        projection_.entries = AllocateSolverBuffer<Entry>(a, projections);
        expansions = projections = 0;
        visit([&](Address x, Address y, double primal, double dual) {
          if (g.IsLocal(y.tile)) {
            expansion_.entries.Span()[expansions++] = {x, y, primal, dual};
          }
          if (c.IsLocal(x.tile)) {
            projection_.entries.Span()[projections++] = {y, x, primal, dual};
          }
        });
        Prepare(expansion_, c);
        Prepare(projection_, g);
      });
    };
    try {
      prepare();
    } catch (const ArrayError& error) {
      if (!coupling.IsProcedural() ||
          error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
      expansion_ = {};
      projection_ = {};
      procedural_.emplace(Procedural{
          {d, o, v},
          allocator,
          [](const Procedural& source, const void* state,
             CouplingVisitor visit) {
            const auto [holes, open, particles] = source.domains;
            using Layout = PSAExcitationLayout<Provider>;
            const Layout layout(source.allocator, holes, open, particles, 0,
                                Layout::Storage::kProcedural);
            layout.ForEachCoupling(
                [&](auto col, auto row, auto primal, auto dual) {
                  visit(state, col, row, primal, dual);
                });
          },
          {},
          {}});
      context_.Validate([&] {
        const auto c = MaxTileElements(compact_.Descriptor());
        const auto g = MaxTileElements(general_.Descriptor());
        expansion_.workspace = projection_.workspace = std::max(c, g);
        expansion_.panel_elements = c;
        projection_.panel_elements = g;
        auto a = budget_.GetAllocator();
        procedural_->compact = AllocateSolverBuffer<T>(a, c);
        procedural_->representatives = AllocateSolverBuffer<Address>(a, c);
        std::size_t previous = 0;
        coupling.ForEachCoupling([&](auto column, auto, auto, auto) {
          ArrayRequire(column >= previous, ArrayErrorCode::kLayout);
          previous = column;
        });
      });
    }
    expansion_.publish = context_.MaxCount(expansion_.workspace) != 0;
    projection_.publish = context_.MaxCount(projection_.workspace) != 0;
  }

  std::size_t WorkspaceElements() const {
    return std::max(expansion_.workspace, projection_.workspace);
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }

  void ExpandInto(GlobalArrayView<const T, 1> compact,
                  GlobalArrayView<T, 2> general, std::span<T> workspace) const {
    Apply<Map::kExpand>(compact, general, compact_, general_, expansion_,
                        workspace);
  }
  void ProjectInto(GlobalArrayView<const T, 2> general,
                   GlobalArrayView<T, 1> compact,
                   std::span<T> workspace) const {
    Apply<Map::kProject>(general, compact, general_, compact_, projection_,
                         workspace);
  }
  void ExpandVjpInto(GlobalArrayView<const T, 2> general,
                     GlobalArrayView<T, 1> compact,
                     std::span<T> workspace) const {
    Apply<Map::kExpandVjp>(general, compact, general_, compact_, projection_,
                           workspace);
  }
  void ProjectVjpInto(GlobalArrayView<const T, 1> compact,
                      GlobalArrayView<T, 2> general,
                      std::span<T> workspace) const {
    Apply<Map::kProjectVjp>(compact, general, compact_, general_, expansion_,
                            workspace);
  }

  template <class Read>
  void ExpandFromTiles(GlobalArrayView<T, 2> general, std::span<T> workspace,
                       const Read& read) const {
    if (procedural_) {
      ExpandLocalTiles<false>(general, workspace, procedural_->compact.Span(),
                              read);
      return;
    }
    context_.Validate([&] {
      CheckView(general);
      GlobalArrayMatchLayout(general, general_);
      ArrayRequire(workspace.size() >= expansion_.panel_elements,
                   ArrayErrorCode::kWorkspace);
      general.Descriptor().CheckScratch(std::as_bytes(workspace));
    });
    context_.MatchWords(std::array{general.Descriptor().Identity()});
    CollectivePhase(context_, [&] {
      auto pending = expansion_.entries.Span();
      const auto& target = general.Descriptor();
      const auto& source = compact_.Descriptor();
      auto cached = source.TileCount();
      const auto load = [&](std::size_t from) {
        const auto panel = workspace.first(source.TileShape(from)[0]);
        if (cached != from) {
          read(from, panel);
          cached = from;
        }
        return panel;
      };
      for (std::size_t local = 0; local < target.LocalTileCount(); ++local) {
        const auto tile = target.LocalTileId(local);
        const auto lease = general.WriteLocalTile(tile);
        GatherTile<true, false>(pending, tile, lease.View().Storage(), load);
      }
    });
  }

  template <bool project_adjoint, class Read>
  void ExpandLocalTiles(GlobalArrayView<T, 2> general, std::span<T> workspace,
                        std::span<T> compact, const Read& read) const {
    context_.Validate([&] {
      CheckView(general);
      GlobalArrayMatchLayout(general, general_);
      ArrayRequire(workspace.size() >= projection_.panel_elements,
                   ArrayErrorCode::kWorkspace);
      general.Descriptor().CheckScratch(std::as_bytes(workspace));
      general.Descriptor().CheckScratch(std::as_bytes(compact));
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                       compact.data(), compact.size_bytes()),
                   ArrayErrorCode::kAliasing);
      const auto& source = compact_.Descriptor();
      for (std::size_t i = 0; i < source.LocalTileCount(); ++i) {
        ArrayRequire(
            compact.size() >= source.TileShape(source.LocalTileId(i))[0],
            ArrayErrorCode::kWorkspace);
      }
    });
    Fill(context_, general, T{});
    if (procedural_) {
      ExpandProcedural<!project_adjoint>(general, workspace, compact, read);
      return;
    }
    if (projection_.publish) {
      general.OpenRemoteAccess();
    }
    try {
      CollectivePhase(context_, [&] {
        const auto& source = compact_.Descriptor();
        const auto& target = general.Descriptor();
        auto entries = projection_.entries.Span();
        while (!entries.empty()) {
          const auto from = entries.front().to.tile;
          const auto values = compact.first(source.TileShape(from)[0]);
          read(from, values);
          do {
            const auto to = entries.front().from.tile;
            const auto panel =
                workspace.first(ArrayProduct(target.TileShape(to)));
            std::ranges::fill(panel, T{});
            do {
              const auto& entry = entries.front();
              panel[entry.from.offset] +=
                  T(project_adjoint ? entry.dual : entry.primal) *
                  values[entry.to.offset];
              entries = entries.subspan(1);
            } while (!entries.empty() && entries.front().to.tile == from &&
                     entries.front().from.tile == to);
            if (projection_.publish) {
              general.AddTileFrom(to, panel);
            } else {
              auto lease = general.WriteLocalTile(to);
              const auto data = lease.View().Storage();
              std::ranges::transform(data, panel, data.begin(), std::plus<T>{});
            }
          } while (!entries.empty() && entries.front().to.tile == from);
        }
      });
    } catch (...) {
      if (projection_.publish) {
        general.CloseRemoteAccess();
      }
      throw;
    }
    if (projection_.publish) {
      general.CloseRemoteAccess();
    }
  }

  template <bool transpose_expansion = false, class Emit>
  void ProjectTiles(GlobalArrayView<const T, 2> general, std::span<T> workspace,
                    std::span<T> result, const Emit& emit) const {
    context_.Validate([&] {
      CheckView(general);
      GlobalArrayMatchLayout(general, general_);
      ArrayRequire(workspace.size() >= projection_.panel_elements,
                   ArrayErrorCode::kWorkspace);
      const auto& layout = compact_.Descriptor();
      for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
        ArrayRequire(
            result.size() >= layout.TileShape(layout.LocalTileId(i))[0],
            ArrayErrorCode::kWorkspace);
      }
      general.Descriptor().CheckScratch(std::as_bytes(workspace));
      general.Descriptor().CheckScratch(std::as_bytes(result));
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                       result.data(), result.size_bytes()),
                   ArrayErrorCode::kAliasing);
    });
    if (procedural_) {
      ProjectProcedural<transpose_expansion>(general, workspace, result, emit);
      return;
    }
    context_.MatchWords(std::array{general.Descriptor().Identity()});
    if (projection_.publish) {
      general.OpenRemoteAccess();
    }
    try {
      CollectivePhase(context_, [&] {
        auto pending = projection_.entries.Span();
        const auto& target = compact_.Descriptor();
        const auto& source = general.Descriptor();
        auto cached = source.TileCount();
        const auto load = [&](std::size_t from) {
          const auto panel =
              workspace.first(ArrayProduct(source.TileShape(from)));
          if (cached != from) {
            general.ReadTileInto(from, panel);
            cached = from;
          }
          return panel;
        };
        for (std::size_t local = 0; local < target.LocalTileCount(); ++local) {
          const auto tile = target.LocalTileId(local);
          const auto values = result.first(target.TileShape(tile)[0]);
          const auto entries = pending;
          GatherTile<transpose_expansion, false>(pending, tile, values, load);
          const auto sources = [&](const auto& visit) {
            for (const auto& entry :
                 entries.first(entries.size() - pending.size())) {
              visit(entry.to.offset, entry.from.tile, entry.from.offset);
            }
          };
          if constexpr (requires { emit(tile, values, sources); }) {
            emit(tile, values, sources);
          } else {
            emit(tile, values);
          }
        }
      });
    } catch (...) {
      if (projection_.publish) {
        general.CloseRemoteAccess();
      }
      throw;
    }
    if (projection_.publish) {
      general.CloseRemoteAccess();
    }
  }

  std::size_t TileWorkspaceElements() const {
    return std::max(expansion_.panel_elements, projection_.panel_elements);
  }

 private:
  template <std::size_t rank>
  static std::size_t MaxTileElements(const GlobalArrayDescriptor<T, rank>& d) {
    std::array<std::size_t, rank> shape{};
    for (std::size_t a = 0; a < rank; ++a) {
      const auto edges = d.Boundaries(a);
      for (std::size_t i = 1; i < edges.size(); ++i) {
        shape[a] = std::max(shape[a], edges[i] - edges[i - 1]);
      }
    }
    return ArrayProduct(shape);
  }

  template <class Visit>
  void VisitProcedural(const Visit& visit) const {
    procedural_->visit(*procedural_, &visit,
                       [](const void* state, std::size_t column,
                          std::size_t row, double primal, double dual) {
                         (*static_cast<const Visit*>(state))(column, row,
                                                             primal, dual);
                       });
  }

  template <class View, class Work>
  void WithProceduralWindow(View view, const Work& work) const {
    const bool publish = context_.Size() > 1;
    if (publish) {
      view.OpenRemoteAccess();
    }
    try {
      CollectivePhase(context_, work);
    } catch (...) {
      if (publish) {
        view.CloseRemoteAccess();
      }
      throw;
    }
    if (publish) {
      view.CloseRemoteAccess();
    }
  }

  template <bool primal, class Read>
  void ExpandProcedural(GlobalArrayView<T, 2> general, std::span<T> workspace,
                        std::span<T> compact, const Read& read) const {
    WithProceduralWindow(general, [&] {
      const auto& source = compact_.Descriptor();
      const auto& target = general.Descriptor();
      const auto cols = target.Shape()[1];
      auto input_tile = source.TileCount();
      auto output_tile = target.TileCount();
      std::span<T> result;
      const auto flush = [&] {
        if (!result.empty()) {
          general.AddTileFrom(output_tile, result);
        }
      };
      VisitProcedural([&](std::size_t column, std::size_t row,
                          double expansion_weight, double projection_weight) {
        const auto [ct, ci] = PSAElementAddress(source, std::array{column});
        if (!source.IsLocal(ct)) {
          return;
        }
        if (input_tile != ct) {
          read(ct, compact.first(source.TileShape(ct)[0]));
          input_tile = ct;
        }
        const auto value =
            T(primal ? expansion_weight : projection_weight) * compact[ci];
        if (value == T{}) {
          return;
        }
        const auto [gt, gi] =
            PSAElementAddress(target, std::array{row / cols, row % cols});
        if (output_tile != gt) {
          flush();
          output_tile = gt;
          result = workspace.first(ArrayProduct(target.TileShape(gt)));
          std::ranges::fill(result, T{});
        }
        result[gi] += value;
      });
      flush();
    });
  }

  template <bool primal, class Emit>
  void ProjectProcedural(GlobalArrayView<const T, 2> general,
                         std::span<T> workspace, std::span<T> result,
                         const Emit& emit) const {
    WithProceduralWindow(general, [&] {
      const auto& target = compact_.Descriptor();
      const auto& source = general.Descriptor();
      const auto cols = source.Shape()[1];
      auto current = target.TileCount();
      auto cached = source.TileCount();
      auto local = 0UZ;
      std::span<T> values;
      std::span<Address> representatives;
      const auto begin = [&] {
        if (local < target.LocalTileCount()) {
          current = target.LocalTileId(local);
          const auto count = target.TileShape(current)[0];
          values = result.first(count);
          representatives = procedural_->representatives.Span().first(count);
          std::ranges::fill(values, T{});
          std::ranges::fill(representatives, Address{source.TileCount(), 0});
        } else {
          current = target.TileCount();
        }
      };
      const auto finish = [&] {
        // Any coupled general representative determines the orbital gap.
        const auto sources = [&](const auto& visit) {
          for (std::size_t i = 0; i < representatives.size(); ++i) {
            if (representatives[i].tile != source.TileCount()) {
              visit(i, representatives[i].tile, representatives[i].offset);
            }
          }
        };
        if constexpr (requires { emit(current, values, sources); }) {
          emit(current, values, sources);
        } else {
          emit(current, values);
        }
        ++local;
        begin();
      };
      begin();
      if (local < target.LocalTileCount()) {
        VisitProcedural([&](std::size_t column, std::size_t row,
                            double expansion_weight, double projection_weight) {
          const auto [ct, ci] = PSAElementAddress(target, std::array{column});
          while (current < ct) {
            finish();
          }
          if (current != ct) {
            return;
          }
          const auto [gt, gi] =
              PSAElementAddress(source, std::array{row / cols, row % cols});
          if (representatives[ci].tile == source.TileCount()) {
            representatives[ci] = {gt, gi};
          }
          if (cached != gt) {
            general.ReadTileInto(
                gt, workspace.first(ArrayProduct(source.TileShape(gt))));
            cached = gt;
          }
          values[ci] +=
              T(primal ? expansion_weight : projection_weight) * workspace[gi];
        });
      }
      while (local < target.LocalTileCount()) {
        finish();
      }
    });
  }

  template <bool primal, bool add, class Entries, class Load>
  static void GatherTile(Entries& entries, std::size_t tile,
                         std::span<T> output, const Load& load) {
    if constexpr (!add) {
      std::ranges::fill(output, T{});
    }
    while (!entries.empty() && entries.front().to.tile == tile) {
      const auto from = entries.front().from.tile;
      const auto values = load(from);
      do {
        const auto& e = entries.front();
        output[e.to.offset] +=
            T(primal ? e.primal : e.dual) * values[e.from.offset];
        entries = entries.subspan(1);
      } while (!entries.empty() && entries.front().to.tile == tile &&
               entries.front().from.tile == from);
    }
  }

  template <std::size_t rank>
  static void Prepare(Schedule& schedule,
                      const GlobalArrayDescriptor<T, rank>& source) {
    std::ranges::sort(schedule.entries.Span(), {}, [](const Entry& entry) {
      return std::tuple{entry.to.tile,     entry.from.tile, entry.to.offset,
                        entry.from.offset, entry.primal,    entry.dual};
    });
    for (const auto& entry : schedule.entries.Span()) {
      const auto count = ArrayProduct(source.TileShape(entry.from.tile));
      schedule.panel_elements = std::max(schedule.panel_elements, count);
      if (!source.IsLocal(entry.from.tile)) {
        schedule.workspace = std::max(schedule.workspace, count);
      }
    }
  }

  void CheckView(auto view, bool payload = true) const {
    const auto& layout = view.Descriptor();
    ArrayRequire(
        &layout.Context() == &context_ && (!payload || layout.HasPayload()) &&
            layout.State() == GlobalArrayState::kComplete &&
            !layout.RemoteAccessOpen() && !view.IsConjugated() &&
            layout.Distribution() != GlobalArrayDistribution::kReplicated,
        ArrayErrorCode::kLayout);
  }

  template <Map map, std::size_t input_rank, std::size_t output_rank>
  void Apply(GlobalArrayView<const T, input_rank> input,
             GlobalArrayView<T, output_rank> output,
             GlobalArrayView<const T, input_rank> in_model,
             GlobalArrayView<const T, output_rank> out_model,
             const Schedule& schedule, std::span<T> workspace) const {
    constexpr bool add = map == Map::kExpandVjp || map == Map::kProjectVjp;
    constexpr bool primal = map == Map::kExpand || map == Map::kExpandVjp;
    context_.Validate([&] {
      CheckView(input);
      CheckView(output);
      GlobalArrayMatchLayout(input, in_model);
      GlobalArrayMatchLayout(output, out_model);
      ArrayRequire(workspace.size() >= schedule.workspace,
                   ArrayErrorCode::kWorkspace);
      const auto to = output.Descriptor().LocalStorage();
      input.Descriptor().CheckScratch(std::as_bytes(to));
      input.Descriptor().CheckScratch(std::as_bytes(workspace));
      output.Descriptor().CheckScratch(std::as_bytes(workspace));
    });
    context_.MatchWords(std::array<std::uint64_t, 4>{
        0x5053414150504c59ULL, std::to_underlying(map),
        input.Descriptor().Identity(), output.Descriptor().Identity()});
    if (procedural_) {
      if constexpr (input_rank == 1) {
        if constexpr (!add) {
          Fill(context_, output, T{});
        }
        ExpandProcedural<primal>(output, workspace, procedural_->compact.Span(),
                                 [&](std::size_t id, std::span<T> values) {
                                   const auto tile = input.LocalTile(id);
                                   std::ranges::copy(tile.View().Storage(),
                                                     values.begin());
                                 });
      } else {
        ProjectProcedural<primal>(
            input, workspace, procedural_->compact.Span(),
            [&](std::size_t id, std::span<const T> values) {
              auto tile = output.WriteLocalTile(id);
              auto dest = tile.View().Storage();
              if constexpr (add) {
                std::ranges::transform(dest, values, dest.begin(),
                                       std::plus<T>{});
              } else {
                std::ranges::copy(values, dest.begin());
              }
            });
      }
      return;
    }
    const auto& source = input.Descriptor();
    const auto& target = output.Descriptor();
    if (schedule.publish) {
      input.OpenRemoteAccess();
    }
    try {
      CollectivePhase(context_, [&] {
        auto entries = schedule.entries.Span();
        auto cached_tile = source.TileCount();
        for (std::size_t local = 0; local < target.LocalTileCount(); ++local) {
          const auto tile = target.LocalTileId(local);
          const auto lease = output.WriteLocalTile(tile);
          const auto data = lease.View().Storage();
          if constexpr (!add) {
            std::ranges::fill(data, T{});
          }
          while (!entries.empty() && entries.front().to.tile == tile) {
            const auto from = entries.front().from.tile;
            const auto accumulate = [&](std::span<const T> values) {
              do {
                const auto& e = entries.front();
                data[e.to.offset] +=
                    T(primal ? e.primal : e.dual) * values[e.from.offset];
                entries = entries.subspan(1);
              } while (!entries.empty() && entries.front().to.tile == tile &&
                       entries.front().from.tile == from);
            };
            if (source.IsLocal(from)) {
              const auto panel = input.LocalTile(from);
              accumulate(panel.View().Storage());
            } else {
              const auto panel =
                  workspace.first(ArrayProduct(source.TileShape(from)));
              if (from != cached_tile) {
                input.ReadTileInto(from, panel);
                cached_tile = from;
              }
              accumulate(panel);
            }
          }
        }
      });
    } catch (...) {
      if (schedule.publish) {
        input.CloseRemoteAccess();
      }
      throw;
    }
    if (schedule.publish) {
      input.CloseRemoteAccess();
    }
  }

  ExecutionContext& context_;
  BudgetAllocator<> budget_;
  GlobalArrayView<const T, 1> compact_;
  GlobalArrayView<const T, 2> general_;
  Schedule expansion_, projection_;
  mutable std::optional<Procedural> procedural_;
};

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_COUPLING_HPP
