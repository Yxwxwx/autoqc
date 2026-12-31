#ifndef AUTOQC_CC_DISTRIBUTED_ROCC_HPP
#define AUTOQC_CC_DISTRIBUTED_ROCC_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "ao2mo/plan.hpp"
#include "ao2mo/storage.hpp"
#include "cc/cc.hpp"
#include "cc/distributed_ccsd.hpp"
#include "cc/iteration.hpp"
#include "cc/kernels.hpp"
#include "cc/rocc.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_io.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wick/distributed.hpp"

namespace autoqc {

template <class T>
using DistributedPSACCSDView =
    std::variant<GlobalArrayView<T, 1>, GlobalArrayView<T, 2>,
                 GlobalArrayView<T, 4>>;

template <class T>
using DistributedPSACCSDCompact = std::array<DistributedPSACCSDView<T>, 9>;

template <class T>
using DistributedPSACCSDNative = std::array<DistributedPSACCSDView<T>, 5>;

template <class T, std::size_t blocks>
std::size_t DistributedPSACCSDPanelElements(
    const std::array<DistributedPSACCSDView<T>, blocks>& arrays) {
  std::size_t panel = 0;
  for (const auto& array : arrays) {
    std::visit(
        [&](const auto& view) {
          const auto& d = view.Descriptor();
          if (d.TileCount() == 0) {
            return;
          }
          std::array<std::size_t, 4> largest{};
          for (std::size_t axis = 0; axis < d.Shape().size(); ++axis) {
            const auto edges = d.Boundaries(axis);
            for (std::size_t i = 1; i < edges.size(); ++i) {
              largest[axis] = std::max(largest[axis], edges[i] - edges[i - 1]);
            }
          }
          panel = std::max(
              panel, ArrayProduct(std::span(largest).first(d.Shape().size())));
        },
        array);
  }
  return panel;
}

template <class Layout>
static std::pair<std::size_t, std::size_t> PSACCSDTileOffset(
    const Layout& layout, std::array<std::size_t, 4> at) {
  constexpr auto rank =
      std::tuple_size_v<std::remove_cvref_t<decltype(layout.Shape())>>;
  std::array<std::size_t, rank> coordinates{};
  std::size_t offset = 0;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const auto edges = layout.Boundaries(axis);
    const auto edge = std::ranges::upper_bound(edges, at[axis]);
    ArrayRequire(edge != edges.begin() && edge != edges.end(),
                 ArrayErrorCode::kBounds);
    const auto i = coordinates[axis] = edge - edges.begin() - 1;
    offset = offset * (edges[i + 1] - edges[i]) + (at[axis] - edges[i]);
  }
  return {layout.TileId(coordinates), offset};
}

// Forward overwrites owner tiles; the transpose adds to caller-initialized
// output through bounded tile reductions. At least one largest tile is needed
// for MPI, up to eight tiles are reused when the caller provides the space.
template <bool expand, bool transpose = false, LapackScalar T, std::size_t read,
          std::size_t write>
void ApplyDistributedPSACCSDInto(
    ExecutionContext& context, std::array<std::size_t, 3> domains,
    const std::array<DistributedPSACCSDView<const T>, read>& input,
    const std::array<DistributedPSACCSDView<T>, write>& output,
    std::span<T> workspace = {}) {
  static_assert((expand != transpose && read == 9 && write == 5) ||
                (expand == transpose && read == 5 && write == 9));
  const auto [d, o, v] = domains;
  const bool mpi = context.Size() > 1;
  std::array<std::uint64_t, 6 + read + write> keys{
      0x505341434353444dULL, expand, transpose, d, o, v};
  std::size_t panel = 0;
  context.Validate([&] {
    const auto native = PSACCSDNativeShapes(d, o, v);
    const auto packed = PSACCSDStorageShapes(d, o, v);
    std::array<std::span<const T>, read + write> regions;
    const auto verify = [&]<std::size_t n, class V>(
                            const std::array<V, n>& arrays, std::size_t start) {
      for (std::size_t block = 0; block < n; ++block) {
        std::visit(
            [&](const auto& view) {
              const auto& desc = view.Descriptor();
              const auto rank =
                  n == 9 ? PSACCSDStorageRank(as<PSACCSDTensor>(block))
                         : (block < 2 ? 2UZ : 4UZ);
              const auto& expected = n == 9 ? packed[block] : native[block];
              ArrayRequire(std::ranges::equal(desc.Shape(),
                                              std::span(expected).first(rank)),
                           ArrayErrorCode::kShape);
              ArrayRequire(&desc.Context() == &context && desc.HasPayload() &&
                               desc.State() == GlobalArrayState::kComplete &&
                               !desc.RemoteAccessOpen() &&
                               !view.IsConjugated() &&
                               desc.Distribution() !=
                                   GlobalArrayDistribution::kReplicated,
                           ArrayErrorCode::kLayout);
              desc.CheckScratch(std::as_bytes(workspace));
              auto values = desc.LocalStorage();
              const auto k = start + block;
              for (std::size_t i = 0; i < k; ++i) {
                ArrayRequire(keys[6 + i] != desc.Identity() &&
                                 !ArrayRangesOverlap(
                                     regions[i].data(), regions[i].size_bytes(),
                                     values.data(), values.size_bytes()),
                             ArrayErrorCode::kAliasing);
              }
              regions[k] = values;
              keys[6 + k] = desc.Identity();
            },
            arrays[block]);
      }
    };
    verify(input, 0);
    verify(output, read);
    if (mpi) {
      if constexpr (transpose) {
        panel = DistributedPSACCSDPanelElements(output);
      } else {
        panel = DistributedPSACCSDPanelElements(input);
      }
      ArrayRequire(workspace.size() >= panel, ArrayErrorCode::kWorkspace);
    }
  });
  context.MatchWords(keys);
  struct Panel {
    std::size_t block, tile, size;
  };
  constexpr auto missing = read + write;
  std::array<Panel, 8> cache;
  cache.fill({missing, 0, 0});
  const auto lanes =
      panel ? std::min(cache.size(), workspace.size() / panel) : 0;
  const auto buffer = [&](std::size_t lane, std::size_t size) {
    return workspace.subspan(lane * panel, size);
  };
  const auto flush = [&](std::size_t lane) {
    if constexpr (transpose) {
      const auto& key = cache[lane];
      if (key.block != missing) {
        std::visit(
            [&](auto view) {
              view.AddTileFrom(key.tile, buffer(lane, key.size));
            },
            output[key.block]);
      }
    }
  };
  const auto address = [&](auto view, std::size_t block, std::size_t tile,
                           std::size_t offset) {
    const auto& layout = view.Descriptor();
    const auto lane = (block * 17 + tile) % lanes;
    auto& key = cache[lane];
    if (key.block != block || key.tile != tile) {
      flush(lane);
      key = {block, tile, ArrayProduct(layout.TileShape(tile))};
      if constexpr (transpose) {
        std::ranges::fill(buffer(lane, key.size), T{});
      } else {
        view.ReadTileInto(tile, buffer(lane, key.size));
      }
    }
    return buffer(lane, key.size).data() + offset;
  };
  const auto visit_rows = [&](std::size_t block, auto view) {
    const auto& layout = view.Descriptor();
    for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
      const auto tile = layout.LocalTileId(local);
      const auto tile_origin = layout.TileOrigin(tile);
      std::array<std::size_t, 4> origin{};
      std::ranges::copy(tile_origin, origin.begin());
      const auto lease = [&] {
        if constexpr (transpose) {
          return view.LocalTile(tile);
        } else {
          return view.WriteLocalTile(tile);
        }
      }();
      const auto values = lease.View().Storage();
      ForEachPSACCSDIndex(
          lease.View().shape(), origin, [&](std::size_t i, auto index) {
            T value{};
            VisitPSACCSDTerms<expand>(
                domains, block, index,
                [&](std::size_t other, auto at, double weight) {
                  if constexpr (transpose) {
                    std::visit(
                        [&](auto target) {
                          const auto delta = T(weight) * values[i];
                          const auto [target_tile, offset] =
                              PSACCSDTileOffset(target.Descriptor(), at);
                          if (mpi) {
                            *address(target, other, target_tile, offset) +=
                                delta;
                          } else {
                            const auto target_lease =
                                target.WriteLocalTile(target_tile);
                            target_lease.View().Storage()[offset] += delta;
                          }
                        },
                        output[other]);
                  } else {
                    std::visit(
                        [&](auto source) {
                          const auto& desc = source.Descriptor();
                          const auto [source_tile, offset] =
                              PSACCSDTileOffset(desc, at);
                          if (desc.IsLocal(source_tile)) {
                            const auto source_lease =
                                source.LocalTile(source_tile);
                            value += T(weight) *
                                     source_lease.View().Storage()[offset];
                          } else {
                            value += T(weight) * *address(source, other,
                                                          source_tile, offset);
                          }
                        },
                        input[other]);
                  }
                });
            if constexpr (!transpose) {
              values[i] = value;
            }
          });
    }
  };
  const auto& remote = [&]() -> const auto& {
    if constexpr (transpose) {
      return output;
    } else {
      return input;
    }
  }();
  const auto close = [&] {
    if (mpi) {
      for (const auto& binding : remote) {
        std::visit(
            [](auto x) {
              if (x.Descriptor().RemoteAccessOpen()) {
                x.CloseRemoteAccess();
              }
            },
            binding);
      }
    }
  };
  try {
    if (mpi) {
      for (const auto& binding : remote) {
        std::visit(
            [](auto x) {
              if (x.Descriptor().TileCount()) {
                x.OpenRemoteAccess();
              }
            },
            binding);
      }
    }
    CollectivePhase(context, [&] {
      const auto& rows = [&]() -> const auto& {
        if constexpr (transpose) {
          return input;
        } else {
          return output;
        }
      }();
      for (std::size_t block = 0; block < rows.size(); ++block) {
        std::visit([&](auto x) { visit_rows(block, x); }, rows[block]);
      }
      for (std::size_t lane = 0; lane < lanes; ++lane) {
        flush(lane);
      }
    });
  } catch (...) {
    close();
    throw;
  }
  close();
}

template <LapackScalar T, class Work>
static decltype(auto) WithPSACCSDNativeEpoch(
    ExecutionContext& context, const DistributedPSACCSDNative<T>& blocks,
    Work&& work) {
  enum class Phase : std::uint8_t { kOpen, kClose };
  const auto epoch = [&](Phase phase) {
    if (context.Size() == 1) {
      return;
    }
    for (const auto& field : blocks) {
      std::visit(
          [&](auto x) {
            if (phase == Phase::kOpen) {
              x.OpenRemoteAccess();
            } else if (x.Descriptor().RemoteAccessOpen()) {
              x.CloseRemoteAccess();
            }
          },
          field);
    }
  };
  try {
    epoch(Phase::kOpen);
    if constexpr (std::is_void_v<std::invoke_result_t<Work>>) {
      std::forward<Work>(work)();
      epoch(Phase::kClose);
    } else {
      auto value = std::forward<Work>(work)();
      epoch(Phase::kClose);
      return value;
    }
  } catch (...) {
    epoch(Phase::kClose);
    throw;
  }
}

// Compact PSA coordinates are the independent variables. The native
// spin-block Wick polynomials are an internal numerical representation.
template <LapackScalar T, bool derivatives = false>
class DistributedPSACCSDPlan {
  template <class R>
  using Plan = std::optional<DistributedWickEquationPlan<T, R, derivatives>>;
  using Fields = std::span<const DistributedWickInput<T>, 56>;
  using FieldBars = std::span<const DistributedWickAdjoint<T>, 56>;
  using Inputs = std::array<DistributedWickInput<T>, 61>;
  using Adjoints = std::array<DistributedWickAdjoint<T>, 61>;

 public:
  // Physical fields remain in their caller-managed read epoch. Scratch arrays
  // are caller-owned, complete, disjoint and closed between evaluations.
  DistributedPSACCSDPlan(ExecutionContext& context, Allocator allocator,
                         std::array<std::size_t, 3> domains, Fields fields,
                         DistributedPSACCSDNative<T> native_amplitudes,
                         DistributedPSACCSDNative<T> native_residual,
                         std::size_t byte_limit,
                         EinsumExecutionPolicy execution = {})
      : context_(context),
        domains_(domains),
        native_(native_amplitudes),
        residual_(native_residual),
        budget_(allocator, std::min(byte_limit, context.MemoryLimit())) {
    Inputs inputs;
    context_.Validate([&] {
      inputs = Bind(fields, native_);
      CheckDisjoint(native_, residual_);
      CheckDisjoint(native_, fields);
      CheckDisjoint(residual_, fields);
    });
    std::apply(
        [&](auto&... p) {
          (p.emplace(context_, budget_.GetAllocator(), inputs,
                     budget_.AvailableBytes(), execution),
           ...);
        },
        plans_);
  }

  T ValueResidualInto(const DistributedPSACCSDCompact<const T>& amplitudes,
                      const DistributedPSACCSDCompact<T>& residual,
                      std::span<T> panels) {
    ApplyDistributedPSACCSDInto<true>(context_, domains_, amplitudes, native_,
                                      panels);
    const auto e = WithPSACCSDNativeEpoch(context_, native_, [&] {
      ForResiduals(residual_,
                   [](auto& plan, auto view) { plan.ResidualInto(view); });
      return std::get<0>(plans_)->Value();
    });
    ApplyDistributedPSACCSDInto<false>(context_, domains_, Read(residual_),
                                       residual, panels);
    return e;
  }

  T JvpInto(const DistributedPSACCSDCompact<const T>& amplitudes,
            const DistributedPSACCSDCompact<const T>& directions,
            Fields field_directions,
            const DistributedPSACCSDNative<T>& native_direction,
            const DistributedPSACCSDCompact<T>& residual_direction,
            std::span<T> panels)
    requires derivatives
  {
    Inputs inputs;
    context_.Validate([&] {
      inputs = Bind(field_directions, native_direction);
      CheckDisjoint(native_, native_direction);
      CheckDisjoint(residual_, native_direction);
      CheckDisjoint(native_direction, field_directions);
      CheckDisjoint(native_, field_directions);
      CheckDisjoint(residual_, field_directions);
    });
    ApplyDistributedPSACCSDInto<true>(context_, domains_, amplitudes, native_,
                                      panels);
    ApplyDistributedPSACCSDInto<true>(context_, domains_, directions,
                                      native_direction, panels);
    const auto e = WithPSACCSDNativeEpoch(context_, native_, [&] {
      return WithPSACCSDNativeEpoch(context_, native_direction, [&] {
        ForResiduals(residual_, [&](auto& plan, auto view) {
          plan.ResidualJvpInto(inputs, view);
        });
        return std::get<0>(plans_)->ValueJvp(inputs);
      });
    });
    ApplyDistributedPSACCSDInto<false>(context_, domains_, Read(residual_),
                                       residual_direction, panels);
    return e;
  }

  // Accumulates into compact and physical cotangents. Unbound physical
  // ports are inactive; bound ports use caller-managed write epochs.
  void VjpInto(const DistributedPSACCSDCompact<const T>& amplitudes, T energy,
               const DistributedPSACCSDCompact<const T>& residual_seed,
               FieldBars field_bars,
               const DistributedPSACCSDNative<T>& native_bars,
               const DistributedPSACCSDCompact<T>& amplitude_bars,
               std::span<T> panels)
    requires derivatives
  {
    Adjoints bars;
    context_.Validate([&] {
      bars = Bind(field_bars, native_bars);
      CheckDisjoint(native_, native_bars);
      CheckDisjoint(residual_, native_bars);
      CheckDisjoint(native_bars, field_bars);
      CheckDisjoint(residual_, field_bars);
    });
    context_.MatchWords(GlobalArrayScalarWords(energy));
    ApplyDistributedPSACCSDInto<true>(context_, domains_, amplitudes, native_,
                                      panels);
    for (const auto& view : residual_) {
      std::visit([&](auto x) { Fill(context_, x, T{}); }, view);
    }
    ApplyDistributedPSACCSDInto<false, true>(context_, domains_, residual_seed,
                                             residual_, panels);
    for (const auto& view : native_bars) {
      std::visit([&](auto x) { Fill(context_, x, T{}); }, view);
    }
    WithPSACCSDNativeEpoch(context_, native_, [&] {
      WithPSACCSDNativeEpoch(context_, native_bars, [&] {
        if (energy != T{}) {
          std::get<0>(plans_)->ValueVjpInto(energy, bars);
        }
        ForResiduals(residual_, [&](auto& plan, auto view) {
          plan.ResidualVjpInto(view.AsConst(), bars);
        });
      });
    });
    ApplyDistributedPSACCSDInto<true, true>(
        context_, domains_, Read(native_bars), amplitude_bars, panels);
  }

 private:
  static void CheckDisjoint(const auto& lhs, const auto& rhs) {
    for (const auto& x : lhs) {
      for (const auto& y : rhs) {
        std::visit(
            [](auto a, auto b) {
              if (!b.IsBound()) {
                return;
              }
              const auto& first = a.Descriptor();
              const auto& second = b.Descriptor();
              const auto u = first.LocalStorage(), v = second.LocalStorage();
              ArrayRequire(first.Identity() != second.Identity() &&
                               !ArrayRangesOverlap(u.data(), u.size_bytes(),
                                                   v.data(), v.size_bytes()),
                           ArrayErrorCode::kAliasing);
            },
            x, y);
      }
    }
  }

  static DistributedPSACCSDNative<const T> Read(
      const DistributedPSACCSDNative<T>& arrays) {
    DistributedPSACCSDNative<const T> result;
    for (std::size_t i = 0; i < arrays.size(); ++i) {
      result[i] = std::visit(
          [](auto v) -> DistributedPSACCSDView<const T> { return v.AsConst(); },
          arrays[i]);
    }
    return result;
  }

  template <class V>
  static auto Bind(std::span<const V, 56> fields,
                   const DistributedPSACCSDNative<T>& amplitudes) {
    std::array<V, 61> result;
    std::ranges::copy(fields, result.begin());
    const auto typed = [&]<std::size_t rank>(std::size_t b) -> V {
      using View = GlobalArrayView<T, rank>;
      const auto* q = std::get_if<View>(&amplitudes[b]);
      ArrayRequire(q && q->IsBound(), ArrayErrorCode::kLayout);
      if constexpr (std::same_as<V, DistributedWickInput<T>>) {
        return q->AsConst();
      } else {
        return *q;
      }
    };
    for (std::size_t b = 0; b < amplitudes.size(); ++b) {
      result[56 + b] = b < 2 ? typed.template operator()<2>(b)
                             : typed.template operator()<4>(b);
    }
    return result;
  }

  template <class Work>
  void ForResiduals(const DistributedPSACCSDNative<T>& arrays, Work&& work) {
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (work(*std::get<1 + i>(plans_),
            std::get < GlobalArrayView<T, i<2 ? 2 : 4>>(arrays[i])),
       ...);
    }(std::make_index_sequence<5>{});
  }

  ExecutionContext& context_;
  std::array<std::size_t, 3> domains_;
  DistributedPSACCSDNative<T> native_, residual_;
  BudgetAllocator<> budget_;
  std::tuple<Plan<CompactUnrestrictedCCSDEnergyPlanRecipeData>,
             Plan<CompactUnrestrictedCCSDSinglesAlphaPlanRecipeData>,
             Plan<CompactUnrestrictedCCSDSinglesBetaPlanRecipeData>,
             Plan<CompactUnrestrictedCCSDDoublesAAPlanRecipeData>,
             Plan<CompactUnrestrictedCCSDDoublesABPlanRecipeData>,
             Plan<CompactUnrestrictedCCSDDoublesBBPlanRecipeData>>
      plans_;
};

template <LapackScalar T, bool compact>
class DistributedPSACCSDState {
 public:
  static constexpr std::size_t kBlocks = compact ? 9 : 5;
  using Views = std::array<DistributedPSACCSDView<T>, kBlocks>;
  using Inputs = std::array<DistributedPSACCSDView<const T>, kBlocks>;

  DistributedPSACCSDState(ExecutionContext& context, Allocator allocator,
                          std::array<std::size_t, 3> domains, std::size_t width,
                          std::size_t byte_limit) {
    const auto [d, o, v] = domains;
    const auto shapes = [&] {
      if constexpr (compact) {
        return PSACCSDStorageShapes(d, o, v);
      } else {
        return PSACCSDNativeShapes(d, o, v);
      }
    }();
    const auto rank = [&](std::size_t block) {
      if constexpr (compact) {
        return PSACCSDStorageRank(as<PSACCSDTensor>(block));
      } else {
        return block < 2 ? 2UZ : 4UZ;
      }
    };
    const auto setup = [&]<class Action>(std::size_t b, Action&& action) {
      const auto make = [&]<std::size_t r> {
        GlobalArraySpec<r> spec;
        std::copy_n(shapes[b].begin(), r, spec.shape.begin());
        spec.tile_shape.fill(width);
        action(b, spec);
      };
      switch (rank(b)) {
        case 1:
          make.template operator()<1>();
          return;
        case 2:
          make.template operator()<2>();
          return;
        case 4:
          make.template operator()<4>();
          return;
      }
    };
    TensorMemoryPlan<T, kBlocks> memory;
    context.Validate([&] {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        setup(b,
              [&]<std::size_t r>(std::size_t, const GlobalArraySpec<r>& spec) {
                const auto q = GlobalArray<T, r>::Query(context, spec);
                memory.Add(std::array{q.elements}, q.alignment);
                bytes_ = ArraySizeAdd(bytes_, q.metadata_bytes);
                padding_ = ArraySizeAdd(padding_, q.elements);
              });
      }
      bytes_ = ArraySizeAdd(bytes_, memory.Bytes());
      padding_ = memory.elements - padding_;
      ArrayRequire(bytes_ <= byte_limit, ArrayErrorCode::kWorkspace);
      auto values = memory.Allocate(allocator);
      if (!values) {
        throw std::bad_alloc();
      }
      values_ = std::move(values).Value();
      std::ranges::fill(values_.Span(), T{});
    });
    for (std::size_t b = 0; b < kBlocks; ++b) {
      setup(b, [&]<std::size_t r>(std::size_t slot,
                                  const GlobalArraySpec<r>& spec) {
        auto& array = arrays_[slot].template emplace<GlobalArray<T, r>>(
            context, allocator, spec, memory.Bind(values_.Span(), slot));
        views_[slot] = array.Handle();
      });
    }
  }

  const Views& Write() {
    return views_;
  }
  Inputs Read() const {
    Inputs result;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      result[b] = std::visit(
          [](auto x) -> DistributedPSACCSDView<const T> { return x.AsConst(); },
          views_[b]);
    }
    return result;
  }
  std::span<T> LocalValues() {
    return values_.Span();
  }
  std::span<const T> LocalValues() const {
    return values_.Span();
  }
  std::size_t Bytes() const {
    return bytes_;
  }
  auto SolverSpace(ExecutionContext& context) const
    requires compact
  {
    const auto p = Read();
    return GlobalArraySolverSpace<T, double>::Prepare(
        context, padding_, std::get<GlobalArrayView<const T, 2>>(p[0]),
        std::get<GlobalArrayView<const T, 2>>(p[1]),
        std::get<GlobalArrayView<const T, 2>>(p[2]),
        std::get<GlobalArrayView<const T, 1>>(p[3]),
        std::get<GlobalArrayView<const T, 4>>(p[4]),
        std::get<GlobalArrayView<const T, 2>>(p[5]),
        std::get<GlobalArrayView<const T, 4>>(p[6]),
        std::get<GlobalArrayView<const T, 4>>(p[7]),
        std::get<GlobalArrayView<const T, 2>>(p[8]));
  }

 private:
  Buffer<T> values_;
  std::array<std::variant<std::monostate, GlobalArray<T, 1>, GlobalArray<T, 2>,
                          GlobalArray<T, 4>>,
             kBlocks>
      arrays_;
  Views views_;
  std::size_t bytes_ = 0, padding_ = 0;
};

template <LapackScalar T>
class DistributedRestrictedOpenShellCCSDResult {
 public:
  bool Converged() const {
    return report_.converged;
  }
  std::size_t LocalBytes() const {
    return ArraySizeAdd(amplitudes_ ? amplitudes_->Bytes() : 0,
                        adjoints_ ? adjoints_->Bytes() : 0);
  }
  double CorrelationEnergy() const {
    return report_.correlation_energy;
  }
  double TotalEnergy() const {
    return report_.reference_energy + report_.correlation_energy;
  }
  const CCSDReport& Report() const& {
    return report_;
  }
  const CCSDReport& Report() const&& = delete;
  std::array<std::size_t, 3> Domains() const {
    return domains_;
  }
  std::size_t MajoritySpin() const {
    return majority_;
  }
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  DistributedPSACCSDView<const T> Amplitudes(PSACCSDTensor tensor) const& {
    (void)PSACCSDStorageRank(tensor);
    return amplitudes_->Read()[std::to_underlying(tensor)];
  }
  DistributedPSACCSDView<const T> Amplitudes(PSACCSDTensor) const&& = delete;
  DistributedPSACCSDView<const T> Lambda(PSACCSDTensor tensor) const& {
    (void)PSACCSDStorageRank(tensor);
    ArrayRequire(adjoints_.has_value(), ArrayErrorCode::kLayout);
    return adjoints_->Read()[std::to_underlying(tensor)];
  }
  DistributedPSACCSDView<const T> Lambda(PSACCSDTensor) const&& = delete;

 private:
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  template <class>
  friend class RestrictedOpenShellCCSDMethod;
  explicit DistributedRestrictedOpenShellCCSDResult(SCFResult<T> reference)
      : reference_(std::move(reference)) {}
  static constexpr std::size_t kWidth = 4;
  SCFResult<T> reference_;
  GtoBackend backend_{};
  double scale_ = 1.;
  std::array<std::size_t, 3> domains_{};
  std::size_t majority_ = 0;
  bool trial_ = false;
  std::optional<DistributedPSACCSDState<T, true>> amplitudes_, adjoints_;
  CCSDReport report_;
};

template <std::size_t rank>
static GlobalArraySpec<rank> PSACCSDWickLayout(
    std::size_t slot, const std::array<std::size_t, 2>& no,
    const std::array<std::size_t, 2>& nv, std::size_t width) {
  GlobalArraySpec<rank> spec;
  const auto shape = UnrestrictedCCSDShape(slot, no, nv);
  std::copy_n(shape.begin(), rank, spec.shape.begin());
  spec.tile_shape.fill(width);
  return spec;
}

template <LapackScalar T>
static SolverReport SolveDistributedPSACCSDLeftInto(
    ExecutionContext& context, BudgetAllocator<>& budget,
    DistributedPSACCSDPlan<T, true>& equations,
    const DistributedPSACCSDCompact<const T>& amplitudes,
    DistributedPSACCSDState<T, true>& seed,
    DistributedPSACCSDState<T, true>& bar,
    const DistributedPSACCSDNative<T>& native_bar, std::span<T> panels,
    LinearSolverOptions solver, std::span<const T> initial) {
  const auto space = seed.SolverSpace(context);
  solver.restart = std::max(1UZ, std::min(solver.restart, space.Dimension()));
  using Space = std::remove_cvref_t<decltype(space)>;
  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> backing;
  std::optional<SolverWorkspace<Space>> krylov;
  Buffer<T> rhs, left;
  context.Validate([&] {
    const auto count = seed.LocalValues().size();
    const auto scalars = ArrayMultiply(ArrayMultiply(2, count), sizeof(T));
    ArrayRequire(scalars <= budget.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    const auto a = budget.GetAllocator();
    rhs = GtoAllocate<T>(a, count);
    left = GtoAllocate<T>(a, count);
    plan.emplace(GmresWorkspace(space, solver, budget.AvailableBytes(), true));
    auto memory = plan->Allocate(a);
    if (!memory) {
      throw std::bad_alloc();
    }
    backing = std::move(memory).Value();
    krylov.emplace(*plan, space, backing.Span());
    ArrayRequire(initial.empty() || initial.size() == left.Size(),
                 ArrayErrorCode::kLayout);
    std::ranges::fill(left.Span(), T{});
    std::ranges::copy(initial, left.Span().begin());
  });
  const auto seeded = seed.Read();
  const std::array<DistributedWickAdjoint<T>, 56> inactive{};
  const auto apply = [&](T e) {
    std::ranges::fill(bar.LocalValues(), T{});
    equations.VjpInto(amplitudes, e, seeded, inactive, native_bar, bar.Write(),
                      panels);
  };
  std::ranges::fill(seed.LocalValues(), T{});
  apply(T{1});
  std::ranges::transform(bar.LocalValues(), rhs.Span().begin(),
                         [](T x) { return -x; });
  const auto action = [&](auto x, auto y) {
    std::copy_n(x.data(), x.Size(), seed.LocalValues().begin());
    apply(T{});
    std::ranges::copy(bar.LocalValues(), y.data());
  };
  const NDArray<const T, 1> b(rhs.Span(), {rhs.Size()});
  const NDArray<T, 1> x(left.Span(), {left.Size()});
  const auto report = GlobalArrayFgmresInto(
      space, action, IdentityPreconditioner{}, b, x, solver, *krylov);
  context.Require(
      report.status == SolverStatus::kConverged && report.final_verified,
      ArrayErrorCode::kNumeric);
  std::ranges::copy(left.Span(), seed.LocalValues().begin());
  return report;
}

template <LapackScalar T>
static double DistributedPSACCSDOrbitalResponse(
    ExecutionContext& context, BudgetAllocator<>& budget,
    std::span<const DistributedWickInput<T>, 56> fields,
    const std::array<std::size_t, 3>& domains,
    const std::array<std::size_t, 2>& no, const std::array<std::size_t, 2>& nv,
    std::size_t width, const DistributedPSACCSDCompact<const T>& amplitudes,
    DistributedPSACCSDState<T, true>& seed,
    DistributedPSACCSDState<T, false>& native,
    DistributedPSACCSDState<T, false>& projection, std::span<T> panels,
    std::size_t p, std::size_t q, T direction, LinearSolverOptions solver,
    const EinsumExecutionPolicy& execution, CCSDReport& result,
    std::optional<NDArray<T, 2>> gradient, SolverReport& left,
    std::span<const T> initial) {
  const auto a = budget.GetAllocator();
  DistributedPSACCSDState<T, true> bar(context, a, domains, width,
                                       budget.AvailableBytes());
  DistributedPSACCSDState<T, false> native_bar(context, a, domains, width,
                                               budget.AvailableBytes());
  DistributedPSACCSDPlan<T, true> equations(context, a, domains, fields,
                                            native.Write(), projection.Write(),
                                            budget.AvailableBytes(), execution);
  left = SolveDistributedPSACCSDLeftInto(context, budget, equations, amplitudes,
                                         seed, bar, native_bar.Write(), panels,
                                         solver, initial);
  result.adjoint_workspace_vectors = left.capacity;
  result.adjoint_workspace_bytes = left.backing_bytes;
  std::array<std::optional<GlobalArray<T, 2>>, 8> one;
  std::array<std::optional<GlobalArray<T, 4>>, 48> two;
  std::array<DistributedWickAdjoint<T>, 56> gradients;
  for (std::size_t i = 0; i < one.size(); ++i) {
    const auto spec = PSACCSDWickLayout<2>(i, no, nv, width);
    gradients[i] =
        one[i].emplace(context, a, spec, budget.AvailableBytes()).Handle();
  }
  for (std::size_t i = 0; i < two.size(); ++i) {
    const auto slot = one.size() + i;
    const auto spec = PSACCSDWickLayout<4>(slot, no, nv, width);
    gradients[slot] =
        two[i].emplace(context, a, spec, budget.AvailableBytes()).Handle();
  }
  Buffer<T> orbital_panels;
  context.Validate([&] {
    orbital_panels = GtoAllocate<T>(
        a, context.Size() == 1
               ? 0UZ
               : ArrayProduct(std::array{gradient ? 1UZ : 4UZ, width, width,
                                         width, width}));
  });
  const auto close = [&] {
    for (const auto& gradient : gradients) {
      std::visit(
          [](auto x) {
            if (x.Descriptor().RemoteAccessOpen()) {
              x.CloseRemoteAccess();
            }
          },
          gradient);
    }
  };
  try {
    for (const auto& gradient : gradients) {
      std::visit(
          [&](auto x) {
            Fill(context, x, T{});
            if (context.Size() > 1) {
              x.OpenRemoteAccess();
            }
          },
          gradient);
    }
    std::ranges::fill(bar.LocalValues(), T{});
    equations.VjpInto(amplitudes, T{1}, seed.Read(), gradients,
                      native_bar.Write(), bar.Write(), panels);
  } catch (...) {
    close();
    throw;
  }
  close();
  if (gradient) {
    Buffer<T> values;
    const auto m = ArraySizeAdd(no[0], nv[0]);
    const auto square = ArrayMultiply(m, m);
    context.Validate([&] {
      const auto n = ArrayMultiply(5, square);
      ArrayRequire(ArrayMultiply(n, sizeof(T)) <= budget.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      values = GtoAllocate<T>(a, n);
    });
    const auto packed = values.Span().first(square);
    const NDArray<T, 2> output(packed, {m, m});
    DistributedCollinearCCSDOrbitalGradient<true, T>(
        context, fields, gradients, width, {output, NDArray<T, 2>{}}, packed,
        orbital_panels.Span(), values.Span().subspan(square), no, domains);
    CopyInto(output.AsConst(), *gradient);
    return 0.;
  }
  return DistributedCollinearCCSDOrbitalDerivative<true, T>(
      context, fields, gradients, no, width, 0, p, q, direction,
      orbital_panels.Span());
}

template <LapackScalar T>
class DistributedPSACCSDTrial {
 public:
  DistributedPSACCSDTrial(Allocator allocator, std::size_t limit,
                          std::array<std::size_t, 2> no,
                          std::span<const T> coordinates,
                          std::span<const std::size_t> columns,
                          NDArray<const T, 2> base,
                          EinsumExecutionPolicy execution) {
    const auto n = columns.size(), rows = base.shape()[0];
    const auto square = ArrayMultiply(n, n);
    auto occupations = GtoAllocate<double>(allocator, ArrayMultiply(2, n));
    for (std::size_t s = 0; s < no.size(); ++s) {
      const auto occupation = occupations.Span().subspan(s * n, n);
      std::ranges::fill(occupation.first(no[s]), 1.);
      std::ranges::fill(occupation.subspan(no[s]), 0.);
    }
    chart_.emplace(NDArray<const double, 2>(occupations.Span(), {2, n}),
                   allocator, std::span<const std::uint8_t>{}, limit);
    ArrayRequire(chart_->Coordinates() == coordinates.size(),
                 ArrayErrorCode::kShape);
    rotation_ = GtoAllocate<T>(allocator, square);
    coefficients_ = GtoAllocate<T>(allocator, ArrayMultiply(rows, n));
    auto identity = GtoAllocate<T>(allocator, square);
    auto packed = GtoAllocate<T>(allocator, coefficients_.Size());
    const NDArray<T, 2> eye(identity.Span(), {n, n}),
        u(rotation_.Span(), {n, n}), selected(packed.Span(), {rows, n});
    FillIdentity(eye);
    chart_->RotateInto(eye.AsConst(),
                       NDArray<const T, 1>(coordinates, {coordinates.size()}),
                       u);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        selected.At({i, j}) = base.At({i, columns[j]});
      }
    }
    MatmulInto(execution, selected.AsConst(), u.AsConst(),
               NDArray<T, 2>(coefficients_.Span(), {rows, n}));
  }

  NDArray<const T, 2> Coefficients(std::size_t rows) const {
    return {coefficients_.Span(), {rows, chart_->Orbitals()}};
  }
  void ReleaseCoefficients() {
    coefficients_ = {};
  }

  void RotateFock(Allocator allocator, std::array<NDArray<T, 2>, 2> fock,
                  EinsumExecutionPolicy execution) const {
    const auto n = chart_->Orbitals();
    const auto u = Rotation();
    auto work = GtoAllocate<T>(allocator, rotation_.Size());
    const NDArray<T, 2> tmp(work.Span(), {n, n});
    for (const auto f : fock) {
      MatmulInto(execution, f.AsConst(), u, tmp);
      MatmulInto(execution, u.Adjoint(), tmp.AsConst(), f);
    }
  }

  double UpdateFock(ExecutionContext& context, Allocator allocator,
                    std::span<const DistributedWickInput<T>, 56> fields,
                    std::array<std::size_t, 2> no,
                    std::array<NDArray<T, 2>, 2> fock,
                    EinsumExecutionPolicy execution, double energy) const {
    const auto n = chart_->Orbitals(), square = rotation_.Size();
    std::array<NDArray<T, 2>, 2> delta, potential;
    Buffer<T> work;
    context.Validate([&] {
      work = GtoAllocate<T>(allocator, ArrayMultiply(4, square));
      std::ranges::fill(work.Span(), T{});
      for (std::size_t s = 0; s < no.size(); ++s) {
        delta[s] = {work.Span().subspan(s * square, square), {n, n}};
        potential[s] = {work.Span().subspan((s + 2) * square, square), {n, n}};
        const auto occupied =
            Rotation().SliceAxis(0, NDArraySlice::Range(0, no[s]));
        for (std::size_t i = 0; i < no[s]; ++i) {
          delta[s].At({i, i}) = T{1};
        }
        MatmulInto(execution, occupied.Adjoint(), occupied, delta[s], {}, T{-1},
                   T{1});
      }
      UnrestrictedCCSDPotentialLocal<T>(
          fields, no, {delta[0].AsConst(), delta[1].AsConst()}, potential);
    });
    context.Sum(work.Span().last(2 * square));
    context.Validate([&] {
      for (std::size_t s = 0; s < no.size(); ++s) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            auto& f = fock[s].At({i, j});
            const auto v = potential[s].At({i, j});
            energy += std::real((f + T{.5} * v) * delta[s].At({j, i}));
            f += v;
            ArrayRequire(SolverFinite(f), ArrayErrorCode::kNumeric);
          }
        }
      }
      ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    });
    return energy;
  }

  void Pullback(Allocator allocator, std::span<const T> coordinates,
                NDArray<const T, 2> gradient, std::span<T> output) const {
    const auto n = chart_->Orbitals(), square = rotation_.Size();
    const auto offset = ArrayMultiply(2, square);
    const auto count = chart_->RotateVjpWorkspaceElements(n);
    auto work = GtoAllocate<T>(allocator, ArraySizeAdd(offset, count));
    const NDArray<T, 2> eye(work.Span().first(square), {n, n}),
        seed(work.Span().subspan(square, square), {n, n});
    FillIdentity(eye);
    FillInto(seed, T{});
    const auto u = Rotation();
    for (const auto [a, b] : chart_->Pairs()) {
      const auto g = T{.5} * gradient.At({a, b});
      for (std::size_t p = 0; p < n; ++p) {
        seed.At({p, a}) += u.At({p, b}) * g;
        seed.At({p, b}) -= u.At({p, a}) * ArrayConjugate(g);
      }
    }
    std::ranges::fill(output, T{});
    chart_->RotateVjpInto(
        eye.AsConst(), NDArray<const T, 1>(coordinates, {coordinates.size()}),
        seed.AsConst(), output, work.Span().subspan(offset, count));
  }

 private:
  static void FillIdentity(NDArray<T, 2> eye) {
    FillInto(eye, T{});
    for (std::size_t i = 0; i < eye.shape()[0]; ++i) {
      eye.At({i, i}) = T{1};
    }
  }
  NDArray<const T, 2> Rotation() const {
    return {rotation_.Span(), {chart_->Orbitals(), chart_->Orbitals()}};
  }
  std::optional<SCFOrbitalChart> chart_;
  Buffer<T> rotation_, coefficients_;
};

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::Run(ExecutionContext& context) const {
  return RunCollective(context, nullptr);
}

template <class Reference>
std::pair<DistributedRestrictedOpenShellCCSDResult<
              typename RestrictedOpenShellCCSDMethod<Reference>::T>,
          double>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalDerivative(
    ExecutionContext& context, std::size_t p, std::size_t q, T direction,
    const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{p, q, direction, solver, 0., std::nullopt};
  auto result = RunCollective(context, nullptr, nullptr, &orbital);
  return {std::move(result), orbital.value};
}

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, NDArray<T, 2> gradient,
    const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{0, 0, T{}, solver, 0., gradient};
  return RunCollective(context, nullptr, nullptr, &orbital);
}

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, std::span<const T> coordinates,
    NDArray<T, 1> gradient, const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{0,           0,       T{}, solver, 0., std::nullopt,
                           coordinates, gradient};
  return RunCollective(context, nullptr, nullptr, &orbital);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::Run(ScratchSession& scratch) const {
  return RunCollective(scratch.Context(), &scratch);
}

template <class Reference>
std::pair<DistributedRestrictedOpenShellCCSDResult<
              typename RestrictedOpenShellCCSDMethod<Reference>::T>,
          double>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalDerivative(
    ScratchSession& scratch, std::size_t p, std::size_t q, T direction,
    const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{p, q, direction, solver, 0., std::nullopt};
  auto result = RunCollective(scratch.Context(), &scratch, nullptr, &orbital);
  return {std::move(result), orbital.value};
}

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, NDArray<T, 2> gradient,
    const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{0, 0, T{}, solver, 0., gradient};
  return RunCollective(scratch.Context(), &scratch, nullptr, &orbital);
}

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, std::span<const T> coordinates,
    NDArray<T, 1> gradient, const LinearSolverOptions& solver) const {
  OrbitalDirection orbital{0,           0,       T{}, solver, 0., std::nullopt,
                           coordinates, gradient};
  return RunCollective(scratch.Context(), &scratch, nullptr, &orbital);
}
#endif

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunCollective(
    ExecutionContext& context, ScratchSession* scratch,
    DistributedRestrictedOpenShellCCSDResult<T>* restart,
    OrbitalDirection* orbital) const {
  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const auto owner = mol.ResourceOwner();
  context.Require(bool(owner), ArrayErrorCode::kWorkspace);
  const auto allocator = mol.GetAllocator();
  BudgetAllocator phase(allocator,
                        owner->AvailableBytes(context.MemoryLimit()));
  const auto p = phase.GetAllocator();
  const auto room = [&] {
    return std::min(phase.AvailableBytes(),
                    owner->AvailableBytes(context.MemoryLimit()));
  };
  const auto frame = scf.Frame();
  const auto rank = scf.Report().rank, n = frame.dimension;
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  const auto execution = EinsumPolicyFor(execution_);
  auto options = options_;
  using Result = DistributedRestrictedOpenShellCCSDResult<T>;
  Result result(scf);
  result.backend_ = backend_;
  result.scale_ = scale;
  AO2MODataVersion revision{};
  Buffer<std::size_t> selected;
  context.Validate([&] {
    reference_.Validate();
    options.Validate();
    ArrayRequire(!scratch || (&scratch->Context() == &context &&
                              scratch->Scope() == StorageScope::kRankLocal),
                 ArrayErrorCode::kLayout);
    ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(
        scf.Channels() == 2 &&
            frame == MakeAOFrame(mol.View(), AoRepresentation::kSpherical),
        ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    options.mixing.execution = {
        ThreadingFor(execution_)
            .ForCurrentTeam(execution_.blas, execution_.max_threads)
            .blas_threads,
        execution_.blas};
    ArrayRequire(ArrayMultiply(rank, sizeof(std::size_t)) <= room(),
                 ArrayErrorCode::kWorkspace);
    selected = GtoAllocate<std::size_t>(p, rank);
    std::tie(result.domains_, result.majority_) = SelectPSACCSDColumns(
        scf.Occupations(0), scf.Occupations(1), frozen_core_, selected.Span());
    BasisHash hash;
    for (auto byte : scf.Identity()) {
      hash.Byte(byte);
    }
    for (auto count : result.domains_) {
      hash.Word(count);
    }
    hash.Word(result.majority_);
    for (auto column : selected.Span().first(rank - frozen_core_)) {
      hash.Word(column);
    }
    for (std::size_t s = 0; s < scf.Channels(); ++s) {
      const auto cov = scf.Coefficients(s);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < rank; ++j) {
          for (auto word : GlobalArrayScalarWords(cov.At({i, j}))) {
            hash.Word(word);
          }
        }
      }
      for (auto value : scf.Fock(s).Storage()) {
        for (auto word : GlobalArrayScalarWords(value)) {
          hash.Word(word);
        }
      }
    }
    revision = {hash.Finish(), 1};
  });
  std::array<std::uint64_t, 23> identity{
      0x5053414343534452ULL,
      std::to_underlying(backend_),
      frozen_core_,
      std::bit_cast<std::uint64_t>(scale),
      options.max_iterations,
      std::bit_cast<std::uint64_t>(scf.Report().energy),
      std::bit_cast<std::uint64_t>(options.energy_tolerance),
      std::bit_cast<std::uint64_t>(options.residual_tolerance),
      options.mixing.history,
      options.mixing.minimum_history,
      std::bit_cast<std::uint64_t>(options.mixing.damping),
      std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
      std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit),
      options.mixing.profile,
      as<std::uint64_t>(execution.max_threads),
      std::to_underlying(execution.threading),
      scratch != nullptr,
      restart != nullptr,
      orbital != nullptr};
  EncodeMoleDigest(revision.identity, std::span(identity).last(4));
  context.MatchWords(identity);
  const auto [d, o, v] = result.domains_;
  const auto m = rank - frozen_core_;
  result.trial_ = orbital && orbital->chart_gradient.has_value();
  if (orbital) {
    context.Validate([&] {
      orbital->solver.Validate();
      ArrayRequire(
          SolverThreads(orbital->solver.execution) <= context.ThreadLimit(),
          ArrayErrorCode::kThread);
      ArrayRequire(SolverFinite(orbital->direction), ArrayErrorCode::kNumeric);
      const auto check_output = [&](const auto& out) {
        ArrayRequire(!out.IsConjugated() && out.IsNonOverlapping(),
                     ArrayErrorCode::kLayout);
        ArrayCheckOutput(out, scf.Overlap(), scf.Hcore(), scf.Fock(0),
                         scf.Fock(1), scf.Coefficients(0), scf.Coefficients(1),
                         scf.Density(0), scf.Density(1));
      };
      if (result.trial_) {
        ArrayRequire(!scf.Report().point_group.active, ArrayErrorCode::kLayout);
        const auto x = orbital->coordinates;
        const auto pairs =
            ArraySizeAdd(ArrayMultiply(d, o), ArrayMultiply(d + o, v));
        const auto out = *orbital->chart_gradient;
        ArrayRequire(x.size() == pairs && out.Size() == pairs,
                     ArrayErrorCode::kShape);
        check_output(out);
        ArrayCheckOutput(out, NDArray<const T, 1>(x, {x.size()}));
        BasisHash hash;
        for (const auto byte : revision.identity) {
          hash.Byte(byte);
        }
        for (const auto z : x) {
          ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
          for (const auto word : GlobalArrayScalarWords(z)) {
            hash.Word(word);
          }
        }
        revision.identity = hash.Finish();
      } else if (orbital->gradient) {
        const auto out = *orbital->gradient;
        ArrayRequire(std::ranges::equal(out.shape(), std::array{m, m}),
                     ArrayErrorCode::kShape);
        check_output(out);
      } else {
        const auto domain = [&](std::size_t k) {
          return k < d ? 0UZ : k < d + o ? 1UZ : 2UZ;
        };
        ArrayRequire(orbital->p < orbital->q && orbital->q < m &&
                         domain(orbital->p) != domain(orbital->q),
                     ArrayErrorCode::kBounds);
      }
    });
    const auto words = GlobalArrayScalarWords(orbital->direction);
    std::array<std::uint64_t, 13> chart_id{
        orbital->p,
        orbital->q,
        words[0],
        words[1],
        orbital->gradient.has_value(),
        result.trial_,
        orbital->coefficients != nullptr,
        orbital->seed != nullptr,
        std::bit_cast<std::uint64_t>(orbital->max_root_step)};
    EncodeMoleDigest(revision.identity, std::span(chart_id).last(4));
    context.MatchWords(chart_id);
  }
  const auto majority = result.majority_;
  const std::array no{d + o, d}, nv{v, o + v};
  auto& report = result.report_;
  report.reference_energy = scf.Report().energy;
  report.frozen_core = frozen_core_;
  for (std::size_t s = 0; s < no.size(); ++s) {
    report.spin_occupied[s ^ majority] = no[s];
    report.spin_virtuals[s ^ majority] = nv[s];
    report.occupied = ArraySizeAdd(report.occupied, no[s]);
    report.virtuals = ArraySizeAdd(report.virtuals, nv[s]);
  }
  constexpr auto width = Result::kWidth;
  if (restart) {
    context.Require(restart->amplitudes_.has_value() &&
                        restart->domains_ == result.domains_ &&
                        restart->majority_ == result.majority_ &&
                        restart->backend_ == backend_ &&
                        restart->scale_ == scale,
                    ArrayErrorCode::kLayout);
    result.amplitudes_.emplace(std::move(*restart->amplitudes_));
    restart->amplitudes_.reset();
  } else {
    result.amplitudes_.emplace(context, allocator, result.domains_, width,
                               room());
  }
  auto& amplitudes = *result.amplitudes_;
  const auto space = amplitudes.SolverSpace(context);
  // OO retains the accepted Lambda independently of the response phase.
  if (orbital && orbital->coefficients) {
    result.adjoints_.emplace(context, allocator, result.domains_, width,
                             room());
  }
  if (space.Dimension() == 0) {
    if (orbital) {
      if (orbital->gradient) {
        FillInto(*orbital->gradient, T{});
      }
      if (orbital->coefficients) {
        CopyInto(scf.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank)),
                 *orbital->coefficients);
      }
      orbital->adjoint.status = SolverStatus::kConverged;
      orbital->adjoint.Verify(0.);
    }
    report.converged = true;
    report.status = SolverStatus::kConverged;
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(result.LocalBytes(), phase.Stats().peak_bytes);
    return result;
  }
  DistributedPSACCSDState<T, true> residual(context, p, result.domains_, width,
                                            room());
  DistributedPSACCSDState<T, false> native(context, p, result.domains_, width,
                                           room());
  DistributedPSACCSDState<T, false> projection(context, p, result.domains_,
                                               width, room());
  Buffer<T> focks;
  const auto fock = [&](std::size_t spin) {
    return NDArray<T, 2>(focks.Span().subspan(spin * m * m, m * m), {m, m});
  };
  auto c = scf.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
  std::optional<DistributedPSACCSDTrial<T>> trial;
  auto active = selected.Span().first(m);
  context.Validate([&] {
    if (result.trial_) {
      trial.emplace(p, room(), no, orbital->coordinates, active, c, execution);
      const auto base = c;
      c = trial->Coefficients(n);
      if (orbital->coefficients) {
        const auto out = *orbital->coefficients;
        CopyInto(base, out);
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            out.At({i, active[j]}) = c.At({i, j});
          }
        }
      }
    }
    const auto square = ArrayMultiply(m, m);
    const auto count = ArrayMultiply(2, square);
    const auto work =
        context.Rank() == 0
            ? ArraySizeAdd(ArrayMultiply(n, rank), ArrayMultiply(rank, rank))
            : 0UZ;
    ArrayRequire(ArrayMultiply(ArraySizeAdd(count, work), sizeof(T)) <= room(),
                 ArrayErrorCode::kWorkspace);
    focks = GtoAllocate<T>(p, count);
    if (context.Rank() == 0) {
      auto workspace = GtoAllocate<T>(p, work);
      PreparePSACCSDProjectedFock(scf, selected.Span().first(m), majority,
                                  {fock(0), fock(1)}, workspace.Span(),
                                  execution);
    }
    if (trial) {
      if (context.Rank() == 0) {
        trial->RotateFock(p, {fock(0), fock(1)}, execution);
      }
      std::iota(active.begin(), active.end(), 0UZ);
    }
  });
  context.Broadcast(focks.Span(), 0);
  std::array<std::optional<GlobalArray<T, 2>>, 8> one;
  std::array<std::array<std::optional<GlobalArray<T, 4>>, 16>, 3> two;
  std::array<DistributedWickInput<T>, 56> fields;
  const auto publish_fock = [&](std::size_t slot, GlobalArrayView<T, 2> out) {
    const auto spin = slot / 4;
    const auto full = fock(spin).AsConst();
    MapTiles(context, out,
             [&](const auto& origin, auto values, WorkerContext&) {
               const auto ox = origin[0] + ((slot & 1) ? no[spin] : 0);
               const auto oy = origin[1] + ((slot & 2) ? no[spin] : 0);
               for (std::size_t i = 0; i < values.shape()[0]; ++i) {
                 for (std::size_t j = 0; j < values.shape()[1]; ++j) {
                   values.At({i, j}) = full.At({ox + i, oy + j});
                 }
               }
             });
  };
  for (std::size_t slot = 0; slot < one.size(); ++slot) {
    const auto spec = PSACCSDWickLayout<2>(slot, no, nv, width);
    auto out = one[slot].emplace(context, p, spec, room()).Handle();
    if (!trial) {
      publish_fock(slot, out);
    }
    fields[slot] = out.AsConst();
  }
  for (std::size_t group = 0; group < two.size(); ++group) {
    for (std::size_t b = 0; b < two[group].size(); ++b) {
      const auto slot = 8 + 16 * group + b;
      const auto spec = PSACCSDWickLayout<4>(slot, no, nv, width);
      fields[slot] =
          two[group][b].emplace(context, p, spec, room()).Handle().AsConst();
    }
  }
  const auto epochs = [&](bool open) {
    for (const auto& field : fields) {
      std::visit(
          [&](auto x) {
            if (open) {
              if (context.Size() > 1) {
                x.OpenRemoteAccess();
              }
            } else if (x.Descriptor().RemoteAccessOpen()) {
              x.CloseRemoteAccess();
            }
          },
          field);
    }
  };
  try {
    epochs(true);
    {
      std::optional<GtoPlan> source;
      context.Validate([&] {
        auto req =
            GtoRequest(backend_, GtoOperator::kCoulomb, frame.representation);
        req.memory_mode = GtoMemoryMode::kAllowExternal;
        source.emplace(req, mol.View(), GtoSymmetry::kS1, p, room());
      });
      const AO2MOSelection<T> select{frame, revision, c, active, 0};
      const std::array requests{GeneralAO2MO(select, select, select, select)};
      const auto pairs = PairCount(n, PairKind::kSymmetric);
      const auto ranks = as<std::size_t>(context.Size());
      AO2MOGtoOutcoreOptions schedule{
          .ao_panel = std::min(128UZ, pairs / ranks + (pairs % ranks != 0)),
          .row_tile = ArrayMultiply(m, width),
          .allow_spill = false,
          .fixed_row_tile = true};
      using Transform = AO2MOGtoOutcoreWorkspace<T, 1>;
      const auto row_size = [&](const auto& memory) {
        return ArrayMultiply(memory.pairs, sizeof(T));
      };
      const auto half_bytes = [&](const auto& memory) {
        return ArrayMultiply(memory.local_rows, row_size(memory));
      };
      Buffer<T> tile, half;
      context.Validate([&] { tile = GtoAllocate<T>(p, width * width); });
      const auto limit = room();
      if (scratch) {
        auto resident = schedule;
        for (;;) {
          bool fits = false;
          context.Validate([&] {
            const auto q = Transform::Query(context, *source, mol.View(),
                                            requests, resident);
            fits = ArraySizeAdd(half_bytes(q),
                                ArraySizeAdd(q.controlled_bytes,
                                             q.external_bytes)) <= limit;
          });
          if (!context.MaxCount(!fits)) {
            schedule = resident;
            break;
          }
          if (resident.tile == width && resident.ao_panel == 1) {
            schedule.allow_spill = true;
            schedule.io_bytes = 64UZ << 10;
            schedule.cache = {.chunk_bytes = 1, .metadata_bytes = 64UZ << 10};
            break;
          }
          resident.tile = std::max(width, resident.tile / 2);
          resident.ao_panel = std::max(1UZ, resident.ao_panel / 2);
        }
      }
      const auto path_bytes = schedule.allow_spill ? sizeof(ScratchPath) : 0UZ;
      context.Require(limit >= path_bytes, ArrayErrorCode::kWorkspace);
      Transform transform(
          context, *source, mol.View(), requests, p, limit - path_bytes,
          schedule,
          [&](const auto& memory) {
            return schedule.allow_spill ? 0UZ : half_bytes(memory);
          },
          0, execution);
      const auto& memory = transform.Memory();
      std::optional<decltype(owner->ReserveExternalBytes(0))> reservation;
      context.Validate([&] {
        reservation.emplace(owner->ReserveExternalBytes(
            ArraySizeAdd(memory.external_bytes, sizeof(Transform))));
        const auto available = room();
        ArrayRequire(available >= path_bytes, ArrayErrorCode::kWorkspace);
        const auto kept = std::min(memory.local_rows,
                                   (available - path_bytes) / row_size(memory));
        ArrayRequire(schedule.allow_spill || kept == memory.local_rows,
                     ArrayErrorCode::kWorkspace);
        half = GtoAllocate<T>(p, ArrayMultiply(kept, memory.pairs));
        report.integral_resident_bytes = half.Bytes();
        report.integral_spill_bytes =
            ArrayMultiply(memory.local_rows - kept, row_size(memory));
        report.external_payload_bytes = memory.external_bytes;
        report.unbounded_external |= memory.unbounded_external;
      });
      const auto publish = [&](auto first, auto r, auto s, auto values) {
        for (std::size_t group = 0; group < two.size(); ++group) {
          PublishSpatialCCSDMoTiles(
              two[group], {no[group == 2 ? 1 : 0], no[group == 0 ? 0 : 1]},
              {m, m}, width, first, r, s, values, T(scale), tile.Span());
        }
      };
#if defined(AUTOQC_USE_HDF5)
      if (schedule.allow_spill &&
          context.MaxCount(report.integral_spill_bytes)) {
        const auto file = scratch->Register("roccsd_half");
        context.Require(
            transform.Execute(*scratch, file, 1, publish, nullptr, half.Span())
                .complete,
            ArrayErrorCode::kLayout);
        scratch->Remove(file);
      } else
#endif
      {
        context.Require(
            transform.ExecuteResident(1, publish, half.Span()).complete,
            ArrayErrorCode::kLayout);
      }
    }
    if (context.Size() > 1) {
      for (const auto& group : two) {
        for (const auto& block : group) {
          block->Handle().Sync();
        }
      }
    }
    if (trial) {
      trial->ReleaseCoefficients();
      report.reference_energy =
          trial->UpdateFock(context, p, fields, no, {fock(0), fock(1)},
                            execution, report.reference_energy);
      for (std::size_t slot = 0; slot < one.size(); ++slot) {
        const auto out = one[slot]->Handle();
        publish_fock(slot, out);
        if (context.Size() > 1) {
          out.Sync();
        }
      }
    }
    const auto count = amplitudes.LocalValues().size();
    Buffer<double> gaps;
    Buffer<T> panels;
    const auto cap =
        std::max(DistributedPSACCSDPanelElements(amplitudes.Write()),
                 DistributedPSACCSDPanelElements(projection.Write()));
    context.Validate([&] {
      const auto panels_count =
          context.Size() == 1 ? 0UZ : ArrayMultiply(8, cap);
      const auto bytes = ArraySizeAdd(ArrayMultiply(count, sizeof(double)),
                                      ArrayMultiply(panels_count, sizeof(T)));
      ArrayRequire(bytes <= room(), ArrayErrorCode::kWorkspace);
      panels = GtoAllocate<T>(p, panels_count);
      gaps = GtoAllocate<double>(p, count);
      std::ranges::fill(gaps.Span(), 1.);
      const auto eps = [&](std::size_t i) {
        return .5 * std::real(fock(0).At({i, i}) + fock(1).At({i, i}));
      };
      const auto packed = amplitudes.Read();
      for (std::size_t block = 0; block < packed.size(); ++block) {
        std::visit(
            [&](auto x) {
              const auto& layout = x.Descriptor();
              for (std::size_t k = 0; k < layout.LocalTileCount(); ++k) {
                const auto tile_id = layout.LocalTileId(k);
                const auto lease = x.LocalTile(tile_id);
                const auto view = lease.View();
                const auto offset = as<std::size_t>(
                    view.data() - amplitudes.LocalValues().data());
                std::array<std::size_t, 4> origin{};
                std::ranges::copy(layout.TileOrigin(tile_id), origin.begin());
                ForEachPSACCSDIndex(view.shape(), origin, [&](auto i, auto at) {
                  auto gap =
                      PSACCSDCoordinateGap(result.domains_, block, at, eps);
                  ArrayRequire(std::isfinite(gap) && gap != 0,
                               ArrayErrorCode::kNumeric);
                  gaps.Span()[offset + i] = gap;
                });
              }
            },
            packed[block]);
      }
    });
    focks = {};
    selected = {};
    if (orbital && orbital->seed) {
      context.Validate([&] {
        const auto& previous = *orbital->seed;
        ArrayRequire(previous.trial_ && previous.domains_ == result.domains_ &&
                         previous.majority_ == result.majority_ &&
                         previous.backend_ == result.backend_ &&
                         previous.scale_ == result.scale_,
                     ArrayErrorCode::kLayout);
        const auto old = std::as_const(*previous.amplitudes_).LocalValues();
        ArrayRequire(old.size() == amplitudes.LocalValues().size(),
                     ArrayErrorCode::kLayout);
        std::ranges::copy(old, amplitudes.LocalValues().begin());
      });
    }
    {
      std::optional<decltype(DIISWorkspace(space, space, options.mixing))> plan;
      std::optional<Buffer<std::byte>> history;
      context.Validate([&] {
        plan.emplace(DIISWorkspace(space, space, options.mixing, room()));
        auto data = plan->Allocate(p);
        if (!data) {
          throw std::bad_alloc();
        }
        history.emplace(std::move(data).Value());
      });
      MixingWorkspace mixing(*plan, space, space, history->Span());
      DistributedPSACCSDPlan<T> equations(context, p, result.domains_, fields,
                                          native.Write(), projection.Write(),
                                          room(), execution);
      const auto packed = amplitudes.Read();
      const auto before = phase.Stats().allocations;
      CCSDIterateInto<T>(amplitudes.LocalValues(), residual.LocalValues(),
                         gaps.Span(), options, options.mixing, mixing, report,
                         [&] {
                           return equations.ValueResidualInto(
                               packed, residual.Write(), panels.Span());
                         });
      report.hot_controlled_allocations = phase.Stats().allocations - before;
      ArrayRequire(report.hot_controlled_allocations == 0,
                   ArrayErrorCode::kWorkspace);
    }
    if (orbital) {
      const bool converged = report.converged &&
                             report.residual_norm <= options.residual_tolerance;
      context.Require(converged, ArrayErrorCode::kNumeric);
      if (orbital->seed) {
        const auto old =
            std::as_const(*orbital->seed->amplitudes_).LocalValues();
        auto difference = residual.LocalValues();
        std::ranges::transform(amplitudes.LocalValues(), old,
                               difference.begin(), std::minus<T>{});
        const auto view = [](auto values) {
          return NDArray<const T, 1>(values, {values.size()});
        };
        if (space.Norm(view(difference)) >
            orbital->max_root_step * std::max(1., space.Norm(view(old)))) {
          orbital->root_rejected = true;
          report.controlled_peak_upper_bound_bytes =
              ArraySizeAdd(result.LocalBytes(), phase.Stats().peak_bytes);
          epochs(false);
          return result;
        }
      }
      Buffer<T> physical;
      auto output = orbital->gradient;
      if (trial) {
        context.Validate([&] {
          physical = GtoAllocate<T>(p, ArrayMultiply(m, m));
          output.emplace(physical.Span(), std::array{m, m});
        });
      }
      std::span<const T> initial;
      if (orbital->seed && orbital->seed->adjoints_) {
        initial = orbital->seed->adjoints_->LocalValues();
      }
      orbital->value = DistributedPSACCSDOrbitalResponse<T>(
          context, phase, fields, result.domains_, no, nv, width,
          amplitudes.Read(), residual, native, projection, panels.Span(),
          orbital->p, orbital->q, orbital->direction, orbital->solver,
          execution, report, output, orbital->adjoint, initial);
      if (result.adjoints_) {
        std::ranges::copy(residual.LocalValues(),
                          result.adjoints_->LocalValues().begin());
      }
      if (trial) {
        Buffer<T> chart_values;
        context.Validate([&] {
          chart_values = GtoAllocate<T>(p, orbital->coordinates.size());
          trial->Pullback(p, orbital->coordinates, output->AsConst(),
                          chart_values.Span());
        });
        CopyInto(
            NDArray<const T, 1>(chart_values.Span(), {chart_values.Size()}),
            *orbital->chart_gradient);
      }
    }
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(result.LocalBytes(), phase.Stats().peak_bytes);
  } catch (...) {
    epochs(false);
    throw;
  }
  epochs(false);
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_CC_DISTRIBUTED_ROCC_HPP
