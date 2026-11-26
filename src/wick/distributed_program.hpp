#ifndef AUTOQC_WICK_DISTRIBUTED_PROGRAM_HPP
#define AUTOQC_WICK_DISTRIBUTED_PROGRAM_HPP

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <limits>
#include <map>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/einsum.hpp"
#include "utils/ga.hpp"
#include "utils/parallel.hpp"
#include "wick/program.hpp"

#if defined(AUTOQC_USE_MPI)
namespace autoqc {

// Prepared owner-computes execution of an AOT Wick program. Source and
// result tiles retain their GA mapping. Only the intermediate owners vary.
template <class Data, std::size_t fixed_bindings, MpiArrayScalar T = double>
class DistributedWickValueProgram {
 public:
  using Shapes = std::array<std::span<const std::size_t>, Data::kLeaves>;

 private:
  using Shape = std::array<std::size_t, Data::kRank>;
  using PlanKey = std::tuple<std::size_t, bool, Shape, Shape, Shape>;
  struct Slot {
    Shape shape{}, grid{};
    std::size_t first = 0, count = 0;
  };
  struct Tile {
    Shape shape{}, origin{};
    std::array<std::ptrdiff_t, Data::kRank> strides{};
    std::size_t count = 0, offset = 0, phase = 0, owner = 0;
    std::size_t inbound = kNone;
    bool fixed = false;
  };
  struct Task {
    std::array<std::size_t, 2> sources;
    std::size_t step, target, phase, sequence;
    bool overwrite;
    const EinsumPlan<T>* plan = nullptr;
  };
  struct Team {
    std::size_t begin, end, first_tile, tiles;
  };
  struct Dependency {
    std::size_t phase, owner, consumer, tile;
    auto operator<=>(const Dependency&) const = default;
  };
  struct Fetch {
    std::size_t phase, owner, offset, destination, count;
    bool fixed;
    std::optional<GlobalArrayReadPattern<T>> pattern;
  };
  static constexpr auto kNone = std::numeric_limits<std::size_t>::max();
  static constexpr auto kLiteral = Data::kLeaves;
  static constexpr auto kFixedSlots = [] {
    std::array<bool, Data::kSlots> fixed;
    fixed.fill(true);
    for (std::size_t i = 0; i < Data::kLeaves; ++i) {
      fixed[i] = Data::bindings[i] < fixed_bindings;
    }
    for (const auto& step : Data::steps) {
      fixed[step.output] &= fixed[step.inputs[0]] && fixed[step.inputs[1]];
    }
    return fixed;
  }();
  using Input = NDArray<const T>;

 public:
  DistributedWickValueProgram(ExecutionContext& context, Allocator allocator,
                              const Shapes& shapes, std::size_t width,
                              std::size_t byte_limit,
                              EinsumExecutionPolicy execution)
      : context_(context),
        budget_(allocator, byte_limit),
        resource_(budget_.GetAllocator()),
        tiles_(&resource_),
        tasks_(&resource_),
        teams_(&resource_),
        team_tiles_(&resource_),
        fetches_(&resource_),
        plans_(&resource_),
        width_(width),
        rank_(context.Rank()),
        ranks_(context.Size()) {
    static_assert(Data::zero_outputs.empty());
    static_assert(!std::is_floating_point_v<T> ||
                  std::ranges::all_of(Data::steps, [](const auto& step) {
                    return step.imaginary == 0.;
                  }));
    std::pmr::vector<int> nodes(&resource_);
    if (context.NodeSize() < context.Size()) {
      context_.Validate([&] { nodes.assign(ranks_, 0); });
      nodes[rank_] = context_.NodeLeader();
      for (int owner = 0; owner < context_.Size(); ++owner) {
        context_.Broadcast(std::span(nodes).subspan(owner, 1), owner);
      }
    }
    context_.Validate([&] {
      std::pmr::vector<std::size_t> sizes(ranks_, 0UZ, &resource_);
      ArrayRequire(
          width_ && ranks_ > 1 && context_.Policy().transfer_bytes >= sizeof(T),
          ArrayErrorCode::kWorkspace);
      PrepareSlots(shapes);
      PlaceIntermediates(nodes);
      for (auto& tile : tiles_) {
        tile.offset = sizes[tile.owner];
        sizes[tile.owner] = ArraySizeAdd(tile.offset, tile.count);
      }
      std::pmr::vector<Dependency> dependencies(&resource_);
      PrepareTaskGraph(dependencies);
      PrepareFetches(dependencies);
      const auto maximum = *std::ranges::max_element(sizes);
      stride_ = std::max(1UZ, maximum);
      local_ = Allocate(stride_);
      remote_ = Allocate(remote_count_);
    });
    const GlobalArraySpec<1> spec{{ArrayMultiply(stride_, ranks_)}, {stride_}};
    arena_.emplace(context_, budget_.GetAllocator(), spec, local_.Span(),
                   budget_.AvailableBytes());
    context_.Validate([&] { PrepareContractions(execution); });
  }

  void Open() {
    arena_->Handle().OpenRemoteAccess();
  }

  void Close() {
    arena_->Handle().CloseRemoteAccess();
  }

  void Evaluate() {
    const auto arena = arena_->Handle().AsConst();
    const auto allocations = budget_.Stats().allocations;
    std::size_t work = 0, get = 0, team = 0;
    const auto contract = [&](std::size_t i, std::span<T> scratch) {
      const auto& task = tasks_[i];
      if (!fixed_ready_ || !tiles_[task.target].fixed) {
        const auto& step = Data::steps[task.step];
        const auto ports = Ports(task);
        task.plan->Execute(std::span(ports).first(PortCount(step)),
                           Target(task), scratch, Coefficient(step),
                           task.overwrite ? T{} : T{1});
      }
    };
    for (std::size_t phase = 0; phase <= phases_; ++phase) {
      // Remote tile sources are read only after their last producing phase.
      arena.PublishLocalWrites();
      CollectivePhase(context_, [&] {
        GlobalArrayReadBatch batch(context_);
        while (get < fetches_.size() && fetches_[get].phase == phase) {
          const auto& job = fetches_[get++];
          if (fixed_ready_ && job.fixed) {
            continue;
          }
          auto dst = remote_.Span().subspan(job.destination, job.count);
          const auto ready =
              job.pattern ? arena.TryReadRemoteTilePattern(
                                job.owner, job.offset, dst, *job.pattern, batch)
                          : arena.TryReadRemoteTileRange(job.owner, job.offset,
                                                         dst, batch);
          ArrayRequire(ready, ArrayErrorCode::kCommunication);
        }
        batch.Wait();
        while (work < tasks_.size() && tasks_[work].phase == phase) {
          if (team == teams_.size() || teams_[team].begin != work) {
            contract(work++, scratch_.Span());
            continue;
          }
          const auto& group = teams_[team++];
          if (!fixed_ready_ || !tiles_[tasks_[work].target].fixed) {
            const auto lanes = std::min(team_threads_, group.tiles);
            context_.ForEach(lanes, [&](std::size_t lane, WorkerContext) {
              const auto scratch =
                  lane == 0 ? scratch_.Span()
                            : team_scratch_.Span().subspan(
                                  (lane - 1) * team_stride_, team_stride_);
              for (std::size_t tile = lane; tile < group.tiles; tile += lanes) {
                const auto first = group.first_tile + tile;
                const auto end =
                    tile + 1 < group.tiles ? team_tiles_[first + 1] : group.end;
                for (auto i = team_tiles_[first]; i < end; ++i) {
                  contract(i, scratch);
                }
              }
            });
          }
          work = group.end;
        }
        if (phase == phases_) {
          ArrayRequire(work == tasks_.size() && get == fetches_.size() &&
                           allocations == budget_.Stats().allocations,
                       ArrayErrorCode::kWorkspace);
        }
      });
    }
    fixed_ready_ = true;
  }

  template <class Fields>
  void Load(const Fields& fields, bool dynamic) {
    if (!dynamic) {
      fixed_ready_ = false;
    }
    for (std::size_t s = 0; s < Data::kLeaves; ++s) {
      const auto binding = Data::bindings[s];
      if (kFixedSlots[s] == dynamic) {
        continue;
      }
      std::visit(
          [&](const auto view) {
            const auto& layout = view.Descriptor();
            const auto& slot = slots_[s];
            ArrayRequire(layout.TileCount() == slot.count,
                         ArrayErrorCode::kLayout);
            for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
              const auto id = layout.LocalTileId(i);
              const auto& tile = tiles_[slot.first + id];
              const auto lease = view.LocalTile(id);
              const auto& from = lease.View();
              const auto real_shape =
                  std::span(tile.shape).first(Data::slots[s].arity);
              ArrayRequire(tile.owner == rank_ &&
                               std::ranges::equal(real_shape, from.shape()),
                           ArrayErrorCode::kLayout);
              PackRangeInto(from, 0,
                            local_.Span().subspan(tile.offset, tile.count));
            }
          },
          fields[binding]);
    }
  }

  T Energy() const {
    const auto& tile = tiles_[slots_[Data::outputs[0]].first];
    return context_.Sum(tile.owner == rank_ ? local_.Span()[tile.offset] : T{});
  }

  template <std::size_t rank>
  void Store(std::size_t root, GlobalArrayView<T, rank> output) const {
    ArrayRequire(root < Data::outputs.size(), ArrayErrorCode::kBounds);
    const auto s = Data::outputs[root];
    const auto& slot = slots_[s];
    const auto& layout = output.Descriptor();
    ArrayRequire(layout.TileCount() == slot.count, ArrayErrorCode::kLayout);
    for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
      const auto id = layout.LocalTileId(local);
      const auto& tile = tiles_[slot.first + id];
      const auto lease = output.WriteLocalTile(id);
      const auto dst = lease.View();
      ArrayRequire(tile.owner == rank_ &&
                       std::ranges::equal(dst.shape(),
                                          std::span(tile.shape).first(rank)),
                   ArrayErrorCode::kLayout);
      std::ranges::copy(local_.Span().subspan(tile.offset, tile.count),
                        dst.Storage().begin());
    }
  }

 private:
  Buffer<T> Allocate(std::size_t elements) {
    auto result =
        Buffer<T>::CreateForOverwrite(budget_.GetAllocator(), elements);
    ArrayRequire(bool(result), ArrayErrorCode::kWorkspace);
    return std::move(result).Value();
  }

  static constexpr T Coefficient(const auto& step) {
    if constexpr (std::is_floating_point_v<T>) {
      return static_cast<T>(step.real);
    } else {
      using Scalar = T::value_type;
      return {static_cast<Scalar>(step.real),
              static_cast<Scalar>(step.imaginary)};
    }
  }

  static std::size_t PortCount(const auto& step) {
    return step.inputs[1] == kLiteral ? 1 : 2;
  }

  std::size_t ContractionWork(std::size_t s,
                              std::array<std::size_t, 2> input) const {
    const auto& step = Data::steps[s];
    const auto ports = PortCount(step);
    std::array<std::size_t, Data::kAxes> dimensions;
    dimensions.fill(1);
    for (std::size_t p = 0, lab = 0; p < ports; ++p) {
      for (std::size_t a = 0; a < step.ranks[p]; ++a) {
        dimensions[step.labels[lab++]] = tiles_[input[p]].shape[a];
      }
    }
    return ArrayMultiply(ports, ArrayProduct(dimensions));
  }

  void PrepareSlots(const Shapes& shapes) {
    for (std::size_t s = 0; s < slots_.size(); ++s) {
      auto& slot = slots_[s];
      const auto& spec = Data::slots[s];
      for (std::size_t a = 0; a < spec.arity; ++a) {
        const auto [leaf, axis] = spec.witnesses[a];
        slot.shape[a] = shapes[leaf][axis];
        slot.grid[a] = slot.shape[a] / width_ + (slot.shape[a] % width_ != 0);
      }
      const auto grid = std::span(slot.grid).first(spec.arity);
      slot.first = tiles_.size();
      slot.count = ArrayProduct(grid);
      const bool root =
          std::ranges::find(Data::outputs, s) != Data::outputs.end();
      const auto shift = s > kLiteral && !root ? s % ranks_ : 0UZ;
      for (std::size_t i = 0; i < slot.count; ++i) {
        auto& tile = tiles_.emplace_back();
        tile.owner = (i + shift) % ranks_;
        tile.fixed = kFixedSlots[s];
        auto code = i;
        for (std::size_t a = spec.arity; a-- > 0;) {
          tile.origin[a] = (code % grid[a]) * width_;
          tile.shape[a] = std::min(width_, slot.shape[a] - tile.origin[a]);
          code /= grid[a];
        }
        const auto shape = std::span(tile.shape).first(spec.arity);
        ContiguousStrides(shape, std::span(tile.strides).first(spec.arity));
        tile.count = ArrayProduct(shape);
      }
    }
  }

  void ForEachOutputStep(const auto& visit) {
    std::array<std::size_t, Data::kSlots> pending{};
    for (const auto& step : Data::steps) {
      ++pending[step.output];
    }
    for (std::size_t s = 0; s < Data::steps.size(); ++s) {
      const auto& step = Data::steps[s];
      const auto& out = slots_[step.output];
      const auto ports = PortCount(step);
      std::array<std::size_t, Data::kAxes> radices{};
      for (std::size_t p = 0, lab = 0; p < ports; ++p) {
        const auto slot = step.inputs[p];
        ArrayRequire(pending[slot] == 0, ArrayErrorCode::kExpression);
        for (std::size_t a = 0; a < step.ranks[p]; ++a) {
          auto& n = radices[step.labels[lab++]];
          const auto extent = slots_[slot].grid[a];
          ArrayRequire(!n || n == extent, ArrayErrorCode::kExpression);
          n = extent;
        }
      }
      std::ranges::replace(radices, 0UZ, 1UZ);
      for (std::size_t a = 0; a < step.output_rank; ++a) {
        radices[step.free_labels[a]] = 1;
      }
      const auto rounds = ArrayProduct(radices);
      for (std::size_t i = 0; i < out.count; ++i) {
        const auto to = out.first + i;
        const auto& dst = tiles_[to];
        const auto bind = [&](std::size_t r) {
          auto code = r;
          std::array<std::size_t, Data::kAxes> at{};
          for (std::size_t a = Data::kAxes; a-- > 0;) {
            at[a] = code % radices[a];
            code /= radices[a];
          }
          for (std::size_t a = 0; a < step.output_rank; ++a) {
            at[step.free_labels[a]] = dst.origin[a] / width_;
          }
          std::array<std::size_t, 2> input{};
          for (std::size_t p = 0, lab = 0; p < ports; ++p) {
            const auto sid = step.inputs[p];
            const auto& src = slots_[sid];
            std::size_t id = 0;
            for (std::size_t a = 0; a < step.ranks[p]; ++a) {
              id = id * src.grid[a] + at[step.labels[lab++]];
            }
            input[p] = src.first + id;
          }
          return input;
        };
        visit(s, to, rounds, bind);
      }
      --pending[step.output];
    }
  }

  void PlaceIntermediates(std::span<const int> nodes) {
    using Edge = std::pair<std::size_t, std::size_t>;
    std::pmr::vector<Edge> outgoing(&resource_);
    std::pmr::vector<std::size_t> work(tiles_.size(), 0UZ, &resource_);
    ForEachOutputStep([&](std::size_t s, std::size_t to, std::size_t rounds,
                          const auto& bind) {
      const auto& step = Data::steps[s];
      const auto ports = PortCount(step);
      for (std::size_t r = 0; r < rounds; ++r) {
        const auto input = bind(r);
        for (std::size_t p = 0; p < ports; ++p) {
          outgoing.emplace_back(input[p], to);
        }
        work[to] = ArraySizeAdd(work[to], ContractionWork(s, input));
      }
    });
    std::ranges::sort(outgoing);
    outgoing.erase(std::ranges::unique(outgoing).begin(), outgoing.end());
    std::pmr::vector<Edge> incoming(&resource_);
    for (const auto& [from, to] : outgoing) {
      incoming.emplace_back(to, from);
    }
    std::ranges::sort(incoming);
    const auto from = [&](std::size_t i) {
      return std::ranges::equal_range(incoming, i, {}, &Edge::first);
    };
    const auto to = [&](std::size_t i) {
      return std::ranges::equal_range(outgoing, i, {}, &Edge::first);
    };
    std::pmr::vector<std::size_t> load(ranks_, 0UZ, &resource_),
        steady_load(ranks_, 0UZ, &resource_),
        counts(ArrayMultiply(tiles_.size(), ranks_), 0UZ, &resource_),
        movable(&resource_);
    std::pmr::vector<std::array<std::size_t, 2>> priority(tiles_.size(), {},
                                                          &resource_);
    const auto consumer = [&](std::size_t i, std::size_t rank) -> std::size_t& {
      return counts[i * ranks_ + rank];
    };
    for (std::size_t i = 0; i < work.size(); ++i) {
      const auto owner = tiles_[i].owner;
      load[owner] = ArraySizeAdd(load[owner], work[i]);
      if (!tiles_[i].fixed) {
        steady_load[owner] = ArraySizeAdd(steady_load[owner], work[i]);
      }
    }
    for (const auto& [src, dst] : outgoing) {
      ++consumer(src, tiles_[dst].owner);
    }
    for (std::size_t s = kLiteral + 1; s < slots_.size(); ++s) {
      if (std::ranges::find(Data::outputs, s) != Data::outputs.end()) {
        continue;
      }
      const auto& slot = slots_[s];
      for (std::size_t i = slot.first; i < slot.first + slot.count; ++i) {
        movable.push_back(i);
        auto& weight = priority[i];
        weight[tiles_[i].fixed] = ArrayMultiply(tiles_[i].count, to(i).size());
        for (const auto& edge : from(i)) {
          const auto& source = tiles_[edge.second];
          weight[source.fixed] =
              ArraySizeAdd(weight[source.fixed], source.count);
        }
      }
    }
    std::ranges::sort(movable, [&](std::size_t a, std::size_t b) {
      return priority[a] != priority[b] ? priority[a] > priority[b] : a < b;
    });
    const auto load_cap = [&](std::span<const std::size_t> loads) {
      const auto total =
          std::accumulate(loads.begin(), loads.end(), 0UZ,
                          [](auto a, auto b) { return ArraySizeAdd(a, b); });
      const auto divisor = ArrayMultiply(5, ranks_);
      const auto scaled = ArrayMultiply(6, total);
      return std::max(*std::ranges::max_element(loads),
                      scaled / divisor + (scaled % divisor != 0));
    };
    const auto cap = load_cap(load), steady_cap = load_cap(steady_load);
    const auto distance = [&](std::size_t a, std::size_t b) {
      return a == b ? 0. : nodes.empty() || nodes[a] == nodes[b] ? 1. : 8.;
    };
    // Rank each move by recurring traffic first and one-time traffic second.
    // Count a source once per consumer rank, regardless of its local uses.
    for (int sweep = 0; sweep < 4; ++sweep) {
      for (const auto i : movable) {
        auto& tile = tiles_[i];
        const auto old = tile.owner;
        const auto recurring = tile.fixed ? 0UZ : work[i];
        std::tuple<std::array<double, 2>, double, double, std::size_t> choice{
            {}, 0., 0., old};
        for (std::size_t rank = 0; rank < ranks_; ++rank) {
          if (rank == old || work[i] > cap - load[rank] ||
              recurring > steady_cap - steady_load[rank]) {
            continue;
          }
          std::array<double, 2> delta{};
          for (std::size_t peer = 0; peer < ranks_; ++peer) {
            if (consumer(i, peer)) {
              delta[tile.fixed] +=
                  (distance(rank, peer) - distance(old, peer)) * tile.count;
            }
          }
          for (const auto& edge : from(i)) {
            const auto src = edge.second;
            const auto& source = tiles_[src];
            if (consumer(src, old) == 1) {
              delta[source.fixed] -= distance(source.owner, old) * source.count;
            }
            if (!consumer(src, rank)) {
              delta[source.fixed] +=
                  distance(source.owner, rank) * source.count;
            }
          }
          choice = std::min(
              choice,
              std::tuple{delta,
                         static_cast<double>(steady_load[rank]) -
                             double(steady_load[old]),
                         static_cast<double>(load[rank]) - double(load[old]),
                         rank});
        }
        const auto chosen = std::get<3>(choice);
        if (chosen != old) {
          for (const auto& edge : from(i)) {
            --consumer(edge.second, old);
            ++consumer(edge.second, chosen);
          }
          load[old] -= work[i];
          load[chosen] += work[i];
          steady_load[old] -= recurring;
          steady_load[chosen] += recurring;
          tile.owner = chosen;
        }
      }
    }
  }

  void PrepareTaskGraph(std::pmr::vector<Dependency>& dependencies) {
    ForEachOutputStep([&](std::size_t s, std::size_t to, std::size_t rounds,
                          const auto& bind) {
      const auto& step = Data::steps[s];
      auto& dst = tiles_[to];
      auto phase = dst.phase;
      const auto begin = tasks_.size();
      for (std::size_t r = 0; r < rounds; ++r) {
        const auto input = bind(r);
        for (std::size_t p = 0; p < PortCount(step); ++p) {
          const auto sid = step.inputs[p];
          const auto& tile = tiles_[input[p]];
          const bool remote = dst.owner != tile.owner;
          const auto available = sid > kLiteral ? tile.phase + remote : 0UZ;
          phase = std::max(phase, available);
          if (remote) {
            dependencies.push_back(
                {available, tile.owner, dst.owner, input[p]});
          }
        }
        if (dst.owner == rank_) {
          tasks_.push_back(
              {input, s, to, phase, tasks_.size(), step.first && r == 0});
        }
      }
      dst.phase = phase;
      phases_ = std::max(phases_, phase);
      for (std::size_t t = begin; t < tasks_.size(); ++t) {
        tasks_[t].phase = phase;
      }
    });
    std::ranges::sort(tasks_, [](const Task& a, const Task& b) {
      return std::tie(a.phase, a.sequence) < std::tie(b.phase, b.sequence);
    });
  }

  void PrepareFetches(std::pmr::vector<Dependency>& dependencies) {
    // Keep immutable panels in separate requests so later epochs can skip them.
    const auto group = [&](const Dependency& dep) {
      return std::tuple{dep.phase, dep.owner, dep.consumer,
                        tiles_[dep.tile].fixed};
    };
    std::ranges::sort(dependencies, {}, [&](const Dependency& dep) {
      return std::pair{group(dep), dep.tile};
    });
    const auto end = std::ranges::unique(dependencies).begin();
    constexpr auto max_int =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    constexpr auto max_extent =
        static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max()) /
        sizeof(T);
    const auto limit = std::min({context_.Policy().transfer_bytes / sizeof(T),
                                 max_int / sizeof(T), max_extent});
    const auto max_displacement = std::min(max_int, max_extent - limit);
    for (auto first = dependencies.begin(); first != end;) {
      if (first->consumer != rank_) {
        ++first;
        continue;
      }
      std::array<int, 16> lengths{}, displacements{};
      std::size_t start = 0, destination = remote_count_, blocks = 0, count = 0,
                  previous_end = 0;
      const auto commit = [&] {
        auto& job = fetches_.emplace_back(
            Fetch{first->phase, first->owner, start, destination, count,
                  tiles_[first->tile].fixed, std::nullopt});
        if (blocks > 1) {
          job.pattern.emplace(context_, std::span(lengths).first(blocks),
                              std::span(displacements).first(blocks));
        }
        destination += count;
        count = blocks = 0;
      };
      auto next = first;
      for (; next != end && group(*first) == group(*next); ++next) {
        auto& tile = tiles_[next->tile];
        ArrayRequire(tile.inbound == kNone, ArrayErrorCode::kExpression);
        tile.inbound = remote_count_;
        remote_count_ = ArraySizeAdd(remote_count_, tile.count);
        for (std::size_t done = 0; done < tile.count;) {
          const auto offset = tile.offset + done;
          const bool adjacent = offset == previous_end;
          if (blocks && ((!adjacent && blocks == lengths.size()) ||
                         offset - start > max_displacement)) {
            commit();
          }
          if (!blocks) {
            start = offset;
          }
          const auto take = std::min(tile.count - done, limit - count);
          if (blocks && adjacent) {
            lengths[blocks - 1] += static_cast<int>(take);
          } else {
            displacements[blocks] = static_cast<int>(offset - start);
            lengths[blocks++] = static_cast<int>(take);
          }
          count += take;
          done += take;
          previous_end = offset + take;
          if (count == limit) {
            commit();
          }
        }
      }
      if (blocks) {
        commit();
      }
      first = next;
    }
  }

  auto Ports(const Task& task) const {
    const auto& step = Data::steps[task.step];
    static constexpr T kOne{1};
    const Input scalar(std::span(&kOne, 1), {}, {});
    std::array<Input, 2> result{scalar, scalar};
    for (std::size_t p = 0; p < PortCount(step); ++p) {
      const auto& tile = tiles_[task.sources[p]];
      const auto values =
          tile.owner == rank_
              ? local_.Span().subspan(tile.offset, tile.count)
              : remote_.Span().subspan(tile.inbound, tile.count);
      const auto r = step.ranks[p];
      result[p] =
          Input(values, std::span(tile.shape).first(r),
                std::span(tile.strides).first(r), 0, step.conjugates[p]);
    }
    return result;
  }

  NDArray<T> Target(const Task& task) {
    const auto& tile = tiles_[task.target];
    const auto r = Data::steps[task.step].output_rank;
    return NDArray<T>(local_.Span().subspan(tile.offset, tile.count),
                      std::span(tile.shape).first(r),
                      std::span(tile.strides).first(r));
  }

  void PrepareTeams(EinsumExecutionPolicy execution) {
    if (execution.threading != EinsumThreading::kAuto ||
        !execution.blas.SupportsThreads(1) ||
        execution.blas.concurrent_calls != BlasSupport::kSupported) {
      return;
    }
    team_threads_ = std::min(execution.max_threads,
                             ThreadingFor(context_.Policy()).outer_threads);
    if (team_threads_ < 2) {
      return;
    }
    // Reuse the einsum planner's work estimate for OpenMP team startup.
    constexpr std::size_t kTeamStartupWork = 65536;
    for (std::size_t begin = 0; begin < tasks_.size();) {
      auto end = begin;
      const auto first = team_tiles_.size();
      std::size_t total = 0, largest = 0;
      const auto& head = tasks_[begin];
      while (end < tasks_.size() && tasks_[end].phase == head.phase &&
             tasks_[end].step == head.step) {
        const auto target = tasks_[end].target;
        team_tiles_.push_back(end);
        std::size_t work = 0;
        do {
          work = ArraySizeAdd(
              work, ContractionWork(head.step, tasks_[end++].sources));
        } while (end < tasks_.size() && tasks_[end].phase == head.phase &&
                 tasks_[end].step == head.step && tasks_[end].target == target);
        total = ArraySizeAdd(total, work);
        largest = std::max(largest, work);
      }
      if (total - largest >= kTeamStartupWork) {
        teams_.push_back({begin, end, first, team_tiles_.size() - first});
      } else {
        team_tiles_.resize(first);
      }
      begin = end;
    }
  }

  void PrepareContractions(EinsumExecutionPolicy execution) {
    PrepareTeams(execution);
    std::size_t elements = 0, team = 0;
    constexpr std::array order{std::pair{1UZ, 2UZ}};
    for (std::size_t i = 0; i < tasks_.size(); ++i) {
      auto& task = tasks_[i];
      const auto& step = Data::steps[task.step];
      const auto ports = Ports(task);
      const std::array labels{
          std::span(step.labels).first(step.ranks[0]),
          std::span(step.labels).subspan(step.ranks[0], step.ranks[1])};
      const auto n = PortCount(step);
      if (team < teams_.size() && i == teams_[team].end) {
        ++team;
      }
      const bool grouped = team < teams_.size() && i >= teams_[team].begin;
      auto policy = execution;
      if (grouped) {
        policy.threading = EinsumThreading::kSerial;
      }
      // Dense tile strides follow their shapes, and each step fixes the
      // equation and conjugation. The plan binds storage only on Execute.
      const auto& output = tiles_[task.target];
      const PlanKey key{task.step, grouped, tiles_[task.sources[0]].shape,
                        n == 2 ? tiles_[task.sources[1]].shape : Shape{},
                        output.shape};
      const auto plan =
          plans_
              .try_emplace(
                  key, budget_.GetAllocator(), std::span(labels).first(n),
                  std::span(step.free_labels).first(step.output_rank),
                  std::span(order).first(n - 1), std::span(ports).first(n),
                  budget_.AvailableBytes(), policy,
                  std::span(output.strides).first(step.output_rank))
              .first;
      task.plan = &plan->second;
      const auto workspace = task.plan->WorkspaceElements();
      elements = std::max(elements, workspace);
      if (grouped) {
        team_stride_ = std::max(team_stride_, workspace);
      }
    }
    scratch_ = Allocate(elements);
    if (!teams_.empty() && team_stride_) {
      const auto capacity = ArrayMultiply(team_stride_, team_threads_ - 1);
      auto backing =
          Buffer<T>::CreateForOverwrite(budget_.GetAllocator(), capacity);
      if (backing) {
        team_scratch_ = std::move(backing).Value();
      } else {
        teams_.clear();
      }
    }
  }

  ExecutionContext& context_;
  BudgetAllocator<> budget_;
  PmrResource resource_;
  std::array<Slot, Data::kSlots> slots_;
  std::pmr::vector<Tile> tiles_;
  std::pmr::vector<Task> tasks_;
  std::pmr::vector<Team> teams_;
  std::pmr::vector<std::size_t> team_tiles_;
  std::pmr::vector<Fetch> fetches_;
  std::pmr::map<PlanKey, EinsumPlan<T>> plans_;
  std::size_t width_, rank_, ranks_, stride_ = 0, remote_count_ = 0,
                                     phases_ = 0;
  bool fixed_ready_ = false;
  std::size_t team_threads_ = 1, team_stride_ = 0;
  Buffer<T> local_, remote_, scratch_, team_scratch_;
  std::optional<GlobalArray<T, 1>> arena_;
};

}  // namespace autoqc
#endif  // defined(AUTOQC_USE_MPI)

#endif  // AUTOQC_WICK_DISTRIBUTED_PROGRAM_HPP
