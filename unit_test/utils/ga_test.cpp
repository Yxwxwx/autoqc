#if defined(AUTOQC_USE_MPI)
#include <mpi.h>

#include <concepts>
#include <cstdint>
#include <variant>

#include "utils/linear_solver.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wick/program.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "cc/distributed.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wick/distributed.hpp"

namespace autoqc {
static RuntimeOptions TestRuntimeOptions() {
  bool mpi = false;
#if defined(AUTOQC_USE_MPI)
  mpi = std::getenv("AUTOQC_GA_TEST_LOCAL") == nullptr;
#endif
  return {.use_mpi = mpi,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

static ExecutionPolicy DistributedTestPolicy() {
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = std::min(2, omp_get_max_threads());
#endif
  policy.transfer_bytes = 3 * sizeof(std::complex<double>);
  return policy;
}
template <class T>
T DistributedTestValue(std::size_t i, std::size_t j) {
  const auto real = 0.1 * as<double>((3 * i + j) % 13) - 0.3;
  if constexpr (std::is_arithmetic_v<T>) {
    return as<T>(real);
  } else {
    return T(as<ArrayReal<T>>(real),
             as<ArrayReal<T>>(0.03 * as<double>((i + j) % 7)));
  }
}
template <class T, std::size_t rank, class F>
static void GenerateArray(ExecutionContext& context,
                          GlobalArrayView<T, rank> tensor, F&& function) {
  MapTiles(context, tensor,
           [&](const auto& origin, const auto& view, WorkerContext&) {
             for (std::size_t i = 0; i < view.Size(); ++i) {
               auto linear = i;
               auto coordinate = origin;
               for (std::size_t axis = rank; axis > 0; --axis) {
                 coordinate[axis - 1] += linear % view.shape()[axis - 1];
                 linear /= view.shape()[axis - 1];
               }
               view.data()[i] = function(coordinate);
             }
           });
}

template <class T>
static void CheckRemoteGemm(
    GlobalArrayGemmSchedule schedule = GlobalArrayGemmSchedule::kStreaming,
    GlobalArrayDistribution distribution = GlobalArrayDistribution::kCyclic) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArray<T, 2> a(context, budget.GetAllocator(), {{7, 5}, {3, 2}});
    GlobalArray<T, 2> b(context, budget.GetAllocator(), {{5, 11}, {2, 4}});
    GlobalArraySpec<2> output_spec{{7, 11}, {3, 4}};
    output_spec.distribution = distribution;
    GlobalArray<T, 2> c(context, budget.GetAllocator(), output_spec);
    GenerateArray(context, a.Handle(), [](const auto& index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    GenerateArray(context, b.Handle(), [](const auto& index) {
      return DistributedTestValue<T>(index[1], index[0] + 2);
    });
    GlobalArrayGemmPlan<T, 2> gemm(
        context, budget.GetAllocator(), a.Handle().Conjugate(), b.Handle(),
        c.Handle(), {3, 3, 2}, kMaxAllocation, schedule);
    const std::size_t copies =
        schedule == GlobalArrayGemmSchedule::kConcurrentOwners &&
                context.Size() > 1
            ? 2
            : 1;
    EXPECT_LE(gemm.Stats().workspace_bytes,
              copies * (3 * 2 + 2 * 3) * sizeof(T));
    const auto allocations = budget.Stats().allocations;
    const auto messages = context.Stats().messages;
    for (int round = 0; round < 4; ++round) {
      Fill(context, c.Handle(), T{3});
      gemm.Execute(T{2}, T{0.5});
      MapTiles(
          context, c.Handle().AsConst(),
          [&](const auto& origin, const auto& view, WorkerContext&) {
            for (std::size_t i = 0; i < view.shape()[0]; ++i) {
              for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                T expected{1.5};
                for (std::size_t k = 0; k < 5; ++k) {
                  expected += T{2} *
                              ArrayConjugate(
                                  DistributedTestValue<T>(origin[0] + i, k)) *
                              DistributedTestValue<T>(origin[1] + j, k + 2);
                }
                constexpr double tolerance =
                    std::is_same_v<ArrayReal<T>, float> ? 1e-5 : 2e-12;
                EXPECT_NEAR(std::abs(view.At({i, j}) - expected), 0, tolerance);
              }
            }
          });
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_GT(gemm.Stats().panels, 1);
    EXPECT_GT(gemm.Stats().local_gemm_calls, 0);
    if (schedule == GlobalArrayGemmSchedule::kConcurrentOwners) {
      EXPECT_EQ(gemm.Stats().max_active_owners,
                as<std::size_t>(context.Size()));
      if (context.Size() > 1) {
        EXPECT_LT(gemm.Stats().compute_rounds, gemm.Stats().panels);
      }
    } else {
      EXPECT_EQ(gemm.Stats().max_active_owners, 1);
      EXPECT_EQ(gemm.Stats().compute_rounds, gemm.Stats().panels);
    }
#ifdef _OPENMP
    EXPECT_EQ(context.Stats().max_threads_observed,
              context.Policy().max_threads);
#endif
    if (context.Size() > 1) {
      EXPECT_GT(context.Stats().messages, messages);
      EXPECT_GT(context.Stats().received_bytes, 0);
      EXPECT_GT(context.Stats().protocol_calls, 0);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}
TEST(GlobalArray, SameHighLevelRemoteGemmRealAndComplexAcrossAllModes) {
  CheckRemoteGemm<float>();
  CheckRemoteGemm<double>();
  CheckRemoteGemm<std::complex<float>>();
  CheckRemoteGemm<std::complex<double>>();
}

#if defined(AUTOQC_USE_MPI)
TEST(GlobalArray, SharedWindowUsesDisjointArrayOffsets) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext ctx(runtime, DistributedTestPolicy());
  if (ctx.Size() > 1) {
    alignas(kDefaultAlignment) std::array<double, 32> arena{};
    GlobalArray<double, 2> a(ctx, SystemAllocator(), {{3, 3}, {2, 2}},
                             std::span(arena).first<16>());
    GlobalArray<double, 2> b(ctx, SystemAllocator(), {{3, 3}, {2, 2}},
                             std::span(arena).last<16>());
    GenerateArray(ctx, a.Handle(), [rank = ctx.Rank()](const auto& at) {
      return 1. + rank + 5. * double(at[0]) + double(at[1]);
    });
    GenerateArray(ctx, b.Handle(),
                  [rank = ctx.Rank()](const auto&) { return 10. + rank; });
    using View = std::variant<GlobalArrayView<const double, 2>>;
    const std::array<View, 2> arrays{a.Handle().AsConst(),
                                     b.Handle().AsConst()};
    const std::array wrong{0UZ, ctx.Rank() == 0 ? 8UZ : 16UZ};
    GlobalArrayRemoteGroup<double, View, 2> invalid(ctx, arena, arrays, wrong);
    EXPECT_THROW(invalid.Open(), ArrayError);
    const std::array offsets{0UZ, 16UZ};
    GlobalArrayRemoteGroup<double, View, 2> group(ctx, arena, arrays, offsets);
    group.Open();
    EXPECT_THROW(b.Handle().CloseRemoteAccess(), ArrayError);
    const auto& layout = b.Descriptor();
    const auto peer = (ctx.Rank() + 1) % ctx.Size();
    const auto tile = layout.TileIdForRank(0, peer);
    const auto shape = layout.TileShape(tile);
    const auto count = ArrayProduct(shape);
    std::array<double, 4> read_a{}, read_b{}, scratch{};
    auto lhs = std::span(read_a).first(count);
    auto rhs = std::span(read_b).first(count);
    GlobalArrayReadBatch reads(ctx);
    EXPECT_TRUE(a.Handle().TryReadRemoteTile(tile, lhs, reads));
    EXPECT_TRUE(b.Handle().TryReadRemoteTile(tile, rhs, reads));
    reads.Wait();
    const auto origin = layout.TileOrigin(tile);
    for (std::size_t i = 0; i < count; ++i) {
      const auto row = origin[0] + i / shape[1];
      const auto column = origin[1] + i % shape[1];
      EXPECT_EQ(lhs[i], 1. + peer + 5. * as<double>(row) + as<double>(column));
    }
    EXPECT_TRUE(
        std::ranges::all_of(rhs, [&](auto x) { return x == 10. + peer; }));
    std::array<double, 1> last{};
    EXPECT_THROW(b.Handle().TryReadRemoteTileRange(tile, count, last, reads),
                 ArrayError);
    EXPECT_EQ(last[0], 0.);
    EXPECT_TRUE(
        b.Handle().TryReadRemoteTileRange(tile, count - 1, last, reads));
    reads.Wait();
    EXPECT_EQ(last[0], 10. + peer);
    if (!a.Descriptor().IsLocal(0)) {
      const GlobalArrayReadPattern<double> pattern(ctx, std::array{1, 1},
                                                   std::array{0, 3});
      std::array<double, 2> selected{};
      EXPECT_THROW(
          a.Handle().TryReadRemoteTilePattern(0, 1, selected, pattern, reads),
          ArrayError);
      EXPECT_TRUE(
          a.Handle().TryReadRemoteTilePattern(0, 0, selected, pattern, reads));
      reads.Wait();
      EXPECT_EQ(selected, (std::array{1., 7.}));
    }
    b.Handle().GetInto(layout.TileOrigin(tile), NDArray<double, 2>(rhs, shape),
                       scratch);
    EXPECT_TRUE(
        std::ranges::all_of(rhs, [&](auto x) { return x == 10. + peer; }));
    std::ranges::fill(rhs, 100. + ctx.Rank());
    b.Handle().StageTileFrom(tile, rhs);
    group.Sync();
    const auto local = layout.LocalTileId(0);
    const auto previous = (ctx.Rank() + ctx.Size() - 1) % ctx.Size();
    const auto values = b.Handle().LocalTile(local);
    EXPECT_TRUE(std::ranges::all_of(
        values.View().Storage(), [&](auto x) { return x == 100. + previous; }));
    group.Close();
    EXPECT_FALSE(a.Descriptor().RemoteAccessOpen());
    EXPECT_FALSE(b.Descriptor().RemoteAccessOpen());
  }
  ctx.Close();
  runtime.Shutdown();
}
#endif

// Match the fields emitted by the Wick generator.
// NOLINTBEGIN(readability-identifier-naming)
struct DistributedWickMatmulRecipe {
  static constexpr std::size_t kBindings = 2, kMaxInputs = 2, kDomains = 2;
  static constexpr bool kComplexCoefficients = false;
  static constexpr std::array<std::size_t, 2> binding_ranks{2, 2},
      output_domains{0, 0};
  static constexpr std::array<std::size_t, 4> binding_domains{0, 1, 1, 0};
  static constexpr std::array<WickEquationInput, 2> uses{
      {{0, true}, {1, false}}};
  static constexpr std::array labels{0, 2, 2, 1};
  static constexpr std::array output_labels{0, 1};
  static constexpr std::array orders{std::pair{1UZ, 2UZ}};
  static constexpr std::array<WickEquationStep, 1> terms{
      {{0, 2, 0, 0, .5, 0.}}};
};

struct DistributedWickPermutedMatmulRecipe : DistributedWickMatmulRecipe {
  static constexpr bool kComplexCoefficients = true;
  static constexpr std::array output_labels{0, 1, 1, 0};
  static constexpr std::array<WickEquationStep, 2> terms{
      {{0, 2, 0, 0, .5, 0.}, {0, 2, 0, 0, -.25, .125}}};
};

// NOLINTEND(readability-identifier-naming)

TEST(GlobalArray, DistributedWickTailTilesAndPublication) {
  using T = std::complex<double>;
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext ctx(runtime, DistributedTestPolicy());
  {
    BudgetAllocator budget(SystemAllocator(), 2UZ << 20);
    const auto a = budget.GetAllocator();
    GlobalArray<T, 2> x(ctx, a, {{3, 5}, {2, 2}}), y(ctx, a, {{5, 3}, {2, 2}}),
        result(ctx, a, {{3, 3}, {2, 2}});
    const auto value = [](auto i, auto j) {
      return DistributedTestValue<T>(i, j);
    };
    GenerateArray(ctx, x.Handle(),
                  [&](auto at) { return value(at[0], at[1]); });
    GenerateArray(ctx, y.Handle(),
                  [&](auto at) { return value(at[1], at[0] + 2); });
    using Plan = DistributedWickEquationPlan<T, DistributedWickMatmulRecipe>;
    const Plan::Inputs inputs{x.Handle().AsConst(), y.Handle().AsConst()};
    EXPECT_THROW((Plan(ctx, a, inputs, 32)), ArrayError);
    Plan plan(ctx, a, inputs, 1UZ << 20);
    EXPECT_LT(plan.PanelBytes(), 512U);
    Fill(ctx, result.Handle(), T{5});
    if (ctx.Size() > 1) {
      EXPECT_THROW(plan.ResidualInto(result.Handle()), ArrayError);
      EXPECT_THROW(x.Handle().PublishLocalWrites(), ArrayError);
      EXPECT_EQ(Sum(ctx, result.Handle()), T{45});
      x.Handle().OpenRemoteAccess();
      y.Handle().OpenRemoteAccess();
      auto mismatched = ctx.Rank() == 0 ? x.Handle() : y.Handle();
      EXPECT_THROW(mismatched.PublishLocalWrites(), ArrayError);
    }
    const std::array tail{1UZ, 1UZ};
    Plan exact(ctx, a, inputs, 1UZ << 20, {}, {}, Plan::Bindings::kAll, tail);
    EXPECT_THROW(exact.ResidualInto(result.Handle()), ArrayError);
    EXPECT_EQ(Sum(ctx, result.Handle()), T{45});
    const auto required = plan.MemoryBytes();
    EXPECT_EQ(plan.PrepareRemotePanelCache(1), 0U);
    {
      auto held = budget.ReserveBytes(budget.AvailableBytes() - 48);
      ASSERT_TRUE(held);
      EXPECT_EQ(plan.PrepareRemotePanelCache(256), 0U);
      EXPECT_EQ(budget.AvailableBytes(), 48U);
    }
    const auto cached = plan.PrepareRemotePanelCache(256);
    EXPECT_EQ(cached > 0, ctx.Size() > 1);
    EXPECT_LE(cached, 256U);
    EXPECT_EQ(plan.MemoryBytes(), required + cached);
    const auto evaluate = [&](Plan& equation, T shift_x, T shift_y,
                              DistributedWickRemoteScratch<T>* shared =
                                  nullptr) {
      const auto allocations = budget.Stats().allocations;
      equation.ResidualInto(result.Handle(), shared);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      MapTiles(
          ctx, result.Handle().AsConst(),
          [&](const auto& origin, const auto& tile, WorkerContext&) {
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
                T expected{};
                for (std::size_t k = 0; k < 5; ++k) {
                  expected += .5 *
                              std::conj(value(origin[0] + i, k) + shift_x) *
                              (value(origin[1] + j, k + 2) + shift_y);
                }
                EXPECT_NEAR(std::abs(tile.At({i, j}) - expected), 0., 2e-13);
              }
            }
          });
    };
    evaluate(plan, {}, {});
    if (ctx.Size() > 1) {
      std::array<DistributedWickRemoteScratch<T>::Key, 2> keys;
      std::array<T, 8> tiles;
      DistributedWickRemoteScratch<T> fixed(
          ctx, keys, tiles, 4,
          DistributedWickRemoteScratch<T>::Scope::kPrepared);
      fixed.PrepareFixed(std::span<const Plan::Inputs::value_type>(inputs));
      EXPECT_TRUE(fixed.HasPreparedTiles());
      evaluate(plan, {}, {}, &fixed);
    }
    {
      std::size_t visited = 0;
      plan.ForEachResidualTile(
          result.Handle().AsConst(), [&](std::size_t tile, auto values) {
            const auto expected = result.Handle().LocalTile(tile);
            EXPECT_TRUE(
                std::ranges::equal(values.shape(), expected.View().shape()));
            for (std::size_t i = 0; i < values.Size(); ++i) {
              EXPECT_EQ(values.Read(values.LinearOffset(i)),
                        expected.View().Storage()[i]);
            }
            ++visited;
          });
      EXPECT_EQ(visited, result.LocalTileCount());
    }
    {
      using Reuse =
          DistributedWickEquationPlan<T, DistributedWickPermutedMatmulRecipe>;
      auto model = GlobalArray<T, 2>::Layout(ctx, a, {{3, 3}, {2, 2}});
      const auto view = model.Handle().AsConst();
      const auto keep = [](auto at) { return at[0] >= at[1]; };
      const auto all_tiles = [](auto, std::size_t) { return true; };
      const auto product = [&](std::size_t i, std::size_t j) {
        T product{};
        for (std::size_t k = 0; k < 5; ++k) {
          product += std::conj(value(i, k)) * value(j, k + 2);
        }
        return product;
      };
      for (const auto allowance : {1UZ, 16UZ << 10}) {
        Reuse reuse(ctx, a, inputs, 1UZ << 20);
        const auto baseline = reuse.MemoryBytes();
        reuse.PrepareResidualReuse(view, allowance, all_tiles, keep);
        if (allowance == 1) {
          EXPECT_EQ(reuse.MemoryBytes(), baseline);
        } else {
          EXPECT_GT(reuse.MemoryBytes(), baseline);
        }
        std::size_t visited = 0;
        const auto allocations = budget.Stats().allocations;
        reuse.ForEachResidualTile(
            view,
            [&](std::size_t id, auto values) {
              const auto origin = model.Descriptor().TileOrigin(id);
              for (std::size_t i = 0; i < values.shape()[0]; ++i) {
                for (std::size_t j = 0; j < values.shape()[1]; ++j) {
                  const auto row = origin[0] + i, col = origin[1] + j;
                  if (keep(std::array{row, col})) {
                    EXPECT_NEAR(std::abs(values.At({i, j}) -
                                         (T{.5} * product(row, col) +
                                          T{-.25, .125} * product(col, row))),
                                0., 2e-13);
                    ++visited;
                  }
                }
              }
            },
            nullptr, [](std::size_t) { return true; }, true);
        EXPECT_EQ(budget.Stats().allocations, allocations);
        EXPECT_EQ(ctx.Sum(double(visited)), 6.);
      }
    }
    const T final_x{.08, -.09};
    std::array<DistributedWickRemoteScratch<T>::Key, 8> keys;
    std::array<T, 32> storage;
    DistributedWickRemoteScratch<T> shared(ctx, keys, storage, 4);
    for (const auto shift : {T{}, final_x}) {
      GenerateArray(ctx, x.Handle(),
                    [&](auto at) { return value(at[0], at[1]) + shift; });
      if (ctx.Size() > 1) {
        x.Handle().PublishLocalWrites();
      }
      shared.Reset();
      evaluate(plan, shift, {}, &shared);
      evaluate(plan, shift, {}, &shared);
    }
    for (const auto cache_limit : {256UZ, 8192UZ}) {
      Plan persistent(ctx, a, inputs, 1UZ << 20);
      EXPECT_THROW(
          persistent.PrepareRemotePanelCache(cache_limit, inputs.size() + 1),
          ArrayError);
      const auto bytes = persistent.PrepareRemotePanelCache(cache_limit, 1);
      EXPECT_EQ(bytes > 0, ctx.Size() > 1);
      EXPECT_LE(bytes, cache_limit);
      if (bytes) {
        EXPECT_EQ(persistent.PrepareRemotePanelCache(cache_limit, 1), bytes);
        EXPECT_THROW(persistent.PrepareRemotePanelCache(cache_limit),
                     ArrayError);
      }
      for (const auto shift : {T{}, T{.13, .21}}) {
        GenerateArray(ctx, y.Handle(),
                      [&](auto at) { return value(at[1], at[0] + 2) + shift; });
        if (ctx.Size() > 1) {
          y.Handle().Sync();
        }
        evaluate(persistent, final_x, shift);
      }
    }
    if (ctx.Size() > 1) {
      x.Handle().CloseRemoteAccess();
      y.Handle().CloseRemoteAccess();
      result.Handle().OpenRemoteAccess();
    }
    // Every rank contributes to the same ragged tile, including its owner.
    const auto before = Sum(ctx, result.Handle());
    const auto contribution = T{.125 * (ctx.Rank() + 1), -.25};
    result.Handle().AddTileFrom(3, std::span(&contribution, 1));
    if (ctx.Size() > 1) {
      result.Handle().Sync();
    }
    const auto total =
        T{.0625 * ctx.Size() * (ctx.Size() + 1), -.25 * ctx.Size()};
    EXPECT_NEAR(std::abs(Sum(ctx, result.Handle()) - before - total), 0.,
                2e-13);
    const std::array overwritten{T{.62, -.12}};
    if (ctx.Rank() == 0) {
      auto staged = overwritten;
      result.Handle().StageTileFrom(3, staged);
      staged[0] = T{};
    }
    if (ctx.Size() > 1) {
      result.Handle().Sync();
    }
    std::array<T, 1> checked{};
    result.Handle().ReadTileInto(3, checked);
    EXPECT_EQ(checked, overwritten);
    std::array<T, 4> expected{}, actual{};
    if (ctx.Rank() == 0) {
      result.Handle().ReadTileInto(0, expected);
    }
    ctx.Broadcast(std::span(expected), 0);
    expected[1] = T{2., -3.};
    expected[2] = T{-4., 5.};
    if (ctx.Rank() == 0) {
      result.Handle().PutTileRangeFrom(0, 1, std::span(expected).subspan(1, 1));
    }
    if (ctx.Rank() == ctx.Size() - 1) {
      result.Handle().PutTileRangeFrom(0, 2, std::span(expected).subspan(2, 1));
    }
    EXPECT_THROW(result.Handle().PutTileRangeFrom(0, 4, overwritten),
                 ArrayError);
    if (ctx.Size() > 1) {
      result.Handle().Sync();
    }
    result.Handle().ReadTileInto(0, actual);
    EXPECT_EQ(actual, expected);
    if (ctx.Size() > 1) {
      result.Handle().CloseRemoteAccess();
    }
    for (auto distribution :
         {GlobalArrayDistribution::kBlock, GlobalArrayDistribution::kCyclic}) {
      constexpr std::array<std::size_t, 4> edges{0, 2, 4, 6};
      GlobalArraySpec<2> spec{{8, 6}, {2, 2}};
      spec.distribution = distribution;
      if (distribution == GlobalArrayDistribution::kBlock) {
        spec.boundaries[1] = edges;
      }
      GlobalArray<T, 2> grid(ctx, a, spec);
      const auto view = grid.Handle();
      const auto& layout = grid.Descriptor();
      GenerateArray(ctx, view, [&](auto at) { return value(at[0], at[1]); });
      if (ctx.Size() > 1) {
        view.OpenRemoteAccess();
      }
      for (std::size_t id = 0; id < layout.TileCount(); ++id) {
        const auto at = layout.TileOrigin(id);
        view.ReadTileInto(id, actual);
        EXPECT_EQ(actual,
                  (std::array<T, 4>{
                      value(at[0], at[1]), value(at[0], at[1] + 1),
                      value(at[0] + 1, at[1]), value(at[0] + 1, at[1] + 1)}));
      }
      if (ctx.Size() > 1) {
        view.CloseRemoteAccess();
      }
    }
  }
  ctx.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_TEST_HAS_AUTODIFF)
TEST(GlobalArray, DistributedWickCotangentFlushesTailAndCollidingTiles) {
  using T = std::complex<double>;
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext ctx(runtime, DistributedTestPolicy());
  {
    BudgetAllocator budget(SystemAllocator(), 2UZ << 20);
    const auto a = budget.GetAllocator();
    const GlobalArraySpec<2> left{{3, 5}, {2, 2}}, right{{5, 3}, {2, 2}};
    GlobalArray<T, 2> x(ctx, a, left), y(ctx, a, right), bx(ctx, a, left),
        by(ctx, a, right), seed(ctx, a, {{3, 3}, {2, 2}});
    const auto xv = [](std::size_t i, std::size_t k) {
      return DistributedTestValue<T>(i, k);
    };
    const auto yv = [](std::size_t k, std::size_t j) {
      return DistributedTestValue<T>(j, k + 2);
    };
    const auto sv = [](std::size_t i, std::size_t j) {
      return DistributedTestValue<T>(i + 4, j + 3);
    };
    GenerateArray(ctx, x.Handle(), [&](auto at) { return xv(at[0], at[1]); });
    GenerateArray(ctx, y.Handle(), [&](auto at) { return yv(at[0], at[1]); });
    GenerateArray(ctx, seed.Handle(),
                  [&](auto at) { return sv(at[0], at[1]); });
    const T initial{.125, -.25};
    Fill(ctx, bx.Handle(), initial);
    Fill(ctx, by.Handle(), initial);
    using Plan =
        DistributedWickEquationPlan<T, DistributedWickMatmulRecipe, true>;
    // The conjugated binding cancels the conjugation in the Wick recipe.
    Plan plan(ctx, a, {x.Handle().AsConst().Conjugate(), y.Handle().AsConst()},
              1UZ << 20);
    constexpr auto slot_bytes = 4 * sizeof(T) + 2 * sizeof(std::size_t);
    const auto required = plan.MemoryBytes();
    EXPECT_EQ(plan.PrepareCotangentBuffer(slot_bytes - 1), 0U);
    {
      const auto room = slot_bytes - sizeof(T);
      auto held = budget.ReserveBytes(budget.AvailableBytes() - room);
      ASSERT_TRUE(held);
      EXPECT_EQ(plan.PrepareCotangentBuffer(slot_bytes), 0U);
      EXPECT_EQ(budget.AvailableBytes(), room);
    }
    const auto prepared = ctx.Size() > 1 ? 2 * slot_bytes : 0UZ;
    EXPECT_EQ(plan.PrepareCotangentBuffer(2 * slot_bytes), prepared);
    EXPECT_EQ(plan.PrepareCotangentBuffer(slot_bytes), prepared);
    EXPECT_EQ(plan.MemoryBytes(), required + prepared);
    EXPECT_FALSE(plan.PrepareCotangentExchange(
        ctx.Rank() == 0 ? 0 : budget.AvailableBytes()));
    EXPECT_EQ(plan.MemoryBytes(), required + prepared);
    EXPECT_EQ(plan.PrepareCotangentExchange(budget.AvailableBytes()),
              ctx.Size() > 1);
    const std::array arrays{x.Handle(), y.Handle(), bx.Handle(), by.Handle()};
    if (ctx.Size() > 1) {
      for (const auto view : arrays) {
        view.OpenRemoteAccess();
      }
    }
    const auto check = [&](auto view, auto expected) {
      MapTiles(ctx, view.AsConst(),
               [&](const auto& origin, const auto& tile, WorkerContext&) {
                 for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
                   for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
                     EXPECT_NEAR(
                         std::abs(tile.At({i, j}) -
                                  expected(origin[0] + i, origin[1] + j)),
                         0., 2e-13);
                   }
                 }
               });
    };
    Plan::Adjoints bars{bx.Handle(), by.Handle()};
    const auto allocations = budget.Stats().allocations;
    for (int round = 1; round <= 2; ++round) {
      plan.ResidualVjpInto(seed.Handle().AsConst(), bars);
      check(bx.Handle(), [&](std::size_t i, std::size_t k) {
        auto expected = initial;
        for (std::size_t j = 0; j < 3; ++j) {
          expected += (.5 * round) * sv(i, j) * std::conj(yv(k, j));
        }
        return expected;
      });
      check(by.Handle(), [&](std::size_t k, std::size_t j) {
        auto expected = initial;
        for (std::size_t i = 0; i < 3; ++i) {
          expected += .5 * std::conj(xv(i, k)) * sv(i, j);
        }
        return expected;
      });
      bars[1] = GlobalArrayView<T, 2>{};
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);

    const auto dx = GlobalArray<T, 2>::Layout(ctx, a, left);
    const auto dy = dx.Handle();
    const auto output_model =
        GlobalArray<T, 2>::Layout(ctx, a, {{3, 3}, {2, 2}});
    auto direction_source = WickTileSource<T>{
        0, dy.Descriptor().Identity(), &dy,
        [](const void* provider, std::size_t tile, std::span<T> values) {
          const auto direction =
              *static_cast<const GlobalArrayView<const T, 2>*>(provider);
          const auto& layout = direction.Descriptor();
          const auto shape = layout.TileShape(tile);
          const auto origin = layout.TileOrigin(tile);
          for (std::size_t i = 0; i < shape[0]; ++i) {
            for (std::size_t j = 0; j < shape[1]; ++j) {
              values[i * shape[1] + j] =
                  T{.25, .5} *
                  DistributedTestValue<T>(origin[0] + i, origin[1] + j);
            }
          }
        }};
    Plan::Inputs external{dy.Conjugate(), GlobalArrayView<const T, 2>{}};
    const auto before_jvp = budget.Stats().allocations;
    std::size_t tiles = 0;
    const auto model = output_model.Handle();
    const auto check_jvp = [&](bool both) {
      tiles = 0;
      plan.ForEachResidualJvpTile(
          external, std::span(&direction_source, 1), model,
          [&](std::size_t tile, auto panel) {
            ++tiles;
            const auto at = model.Descriptor().TileOrigin(tile);
            for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
              for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
                T expected{};
                for (std::size_t k = 0; k < 5; ++k) {
                  const T factor = T{.25 + as<double>(both), .5};
                  expected += .5 * factor * xv(at[0] + i, k) * yv(k, at[1] + j);
                }
                EXPECT_NEAR(std::abs(panel.At({i, j}) - expected), 0., 2e-13);
              }
            }
          });
      EXPECT_EQ(tiles, model.Descriptor().LocalTileCount());
    };
    const auto identity = direction_source.identity;
    direction_source.identity = ~identity;
    EXPECT_THROW(
        plan.ForEachResidualJvpTile(external, std::span(&direction_source, 1),
                                    model, [&](auto...) { ++tiles; }),
        ArrayError);
    EXPECT_EQ(tiles, 0U);
    direction_source.identity = identity;
    check_jvp(false);
    external[1] = y.Handle().AsConst();
    check_jvp(true);
    EXPECT_EQ(budget.Stats().allocations, before_jvp);

    const auto first_order_bytes = plan.MemoryBytes();
    EXPECT_THROW((void)plan.PrepareDirectionalPullback(0), ArrayError);
    EXPECT_EQ(plan.MemoryBytes(), first_order_bytes);
    const auto mixed_bytes =
        plan.PrepareDirectionalPullback(budget.AvailableBytes());
    ASSERT_GT(mixed_bytes, 0U);
    EXPECT_EQ(plan.MemoryBytes(), first_order_bytes + mixed_bytes);
    const auto hot_allocations = budget.Stats().allocations;
    Fill(ctx, bx.Handle(), initial);
    Fill(ctx, by.Handle(), initial);
    const auto source = seed.Handle().AsConst();
    const auto packed_seed = source.Descriptor().LocalStorage();
    const Plan::Inputs directions{x.Handle().AsConst().Conjugate(),
                                  y.Handle().AsConst()};
    const Plan::Adjoints mixed{bx.Handle(), by.Handle()};
    // At direction (x,y,seed), each bilinear pullback gains two equal terms.
    plan.ResidualVjpJvpInto(source, packed_seed, packed_seed, directions,
                            mixed);
    check(bx.Handle(), [&](std::size_t i, std::size_t k) {
      auto expected = initial;
      for (std::size_t j = 0; j < 3; ++j) {
        expected += sv(i, j) * std::conj(yv(k, j));
      }
      return expected;
    });
    check(by.Handle(), [&](std::size_t k, std::size_t j) {
      auto expected = initial;
      for (std::size_t i = 0; i < 3; ++i) {
        expected += std::conj(xv(i, k)) * sv(i, j);
      }
      return expected;
    });
    EXPECT_EQ(budget.Stats().allocations, hot_allocations);
    check(seed.Handle(), sv);
    if (ctx.Size() > 1) {
      for (const auto view : arrays) {
        view.CloseRemoteAccess();
      }
    }
  }
  ctx.Close();
  runtime.Shutdown();
}
#endif

template <class T>
static void CheckCCParticleLadder(ExecutionContext& context) {
  constexpr auto no = 3UZ, nv = 5UZ, holes = 3UZ, particles = 10UZ;
  const GlobalArraySpec<2> rows{{holes, particles}, {1, particles}};
  const GlobalArraySpec<2> panels{{particles, particles}, {3, particles}};
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  const auto value = [](std::size_t i, std::size_t a) {
    return DistributedTestValue<T>(i + 1, a);
  };
  const auto interaction = [](std::size_t k, std::size_t a) {
    return DistributedTestValue<T>(a + 1, k + 1);
  };
  GlobalArray<T, 2> t(context, allocator, rows), r(context, allocator, rows),
      dt(context, allocator, rows), w(context, allocator, panels),
      dw(context, allocator, panels);
  GenerateArray(context, t.Handle(), [&](auto x) { return value(x[0], x[1]); });
  GenerateArray(context, w.Handle(),
                [&](auto x) { return interaction(x[0], x[1]); });
  GenerateArray(context, dt.Handle(),
                [&](auto x) { return T{.1} * interaction(x[0], x[1]); });
  GenerateArray(context, dw.Handle(),
                [&](auto x) { return T{.2} * value(x[0], x[1]); });
  constexpr std::array block{2UZ, 4UZ, 2UZ};
  constexpr auto bytes = block[1] * block[2] * sizeof(T);
  Fill(context, r.Handle(), T{7});
  if (context.Size() > 1) {
    EXPECT_THROW(
        (PrepareDistributedCCParticleLadder(
            context, allocator, t.Handle().AsConst(), w.Handle().AsConst(),
            r.Handle(), no, nv, block, bytes - 1)),
        ArrayError);
  }
  EXPECT_EQ(Sum(context, r.Handle()), T{7 * holes * particles});
  const auto prepare = [&](const auto& left, const auto& right) {
    return PrepareDistributedCCParticleLadder(context, allocator, left.Handle(),
                                              right.Handle(), r.Handle(), no,
                                              nv, block, bytes);
  };
  auto primal = prepare(t, w);
  auto left = prepare(dt, w);
  auto right = prepare(t, dw);
  GlobalArray<T, 2> seed(context, allocator, rows),
      tbar(context, allocator, rows), wbar(context, allocator, panels);
  const auto seed_value = [](std::size_t i, std::size_t a) {
    return T{.3} * DistributedTestValue<T>(a, i + 2);
  };
  GenerateArray(context, seed.Handle(),
                [&](auto x) { return seed_value(x[0], x[1]); });
  auto vjp =
      Buffer<T>::Create(allocator, primal.OwnerRowsVjpWorkspaceElements());
  ASSERT_TRUE(vjp);
  const auto allocations = budget.Stats().allocations;
  const auto received = context.Stats().received_bytes;
  primal.Execute(T{2}, T{.5});
  const auto received_delta =
      as<double>(context.Stats().received_bytes - received);
  EXPECT_EQ(context.Sum(received_delta),
            double(context.Size() - 1) * particles * particles * sizeof(T));
  EXPECT_EQ(primal.Stats().workspace_bytes, context.Size() == 1 ? 0 : bytes);
  EXPECT_EQ(primal.Stats().max_active_owners,
            std::min(holes, std::size_t(context.Size())));
  const auto compare = [&](bool tangent) {
    MapTiles(context, r.Handle().AsConst(),
             [&](const auto& origin, const auto& tile, WorkerContext&) {
               for (std::size_t p = 0; p < tile.shape()[0]; ++p) {
                 const auto i = origin[0] + p;
                 for (std::size_t a = 0; a < particles; ++a) {
                   T expected = tangent ? T{} : T{3.5};
                   for (std::size_t c = 0; c < nv; ++c) {
                     for (std::size_t d = 0; d < nv; ++d) {
                       if (c == d) {
                         continue;
                       }
                       const auto hi = std::max(c, d), lo = std::min(c, d);
                       const auto k = hi * (hi - 1) / 2 + lo;
                       const T sign = c > d ? T{1} : T{-1};
                       const auto wp = sign * interaction(k, a);
                       const auto tp = sign * value(i, k);
                       if (tangent) {
                         expected +=
                             T{.5} * (T{.1} * sign * interaction(i, k) * wp +
                                      tp * T{.2} * sign * value(k, a));
                       } else {
                         expected += T{2} * T{.5} * tp * wp;
                       }
                     }
                   }
                   EXPECT_NEAR(std::abs(tile.At({p, a}) - expected), 0., 2e-12);
                 }
               }
             });
  };
  compare(false);
  left.Execute();
  right.Execute(T{1}, T{1});
  compare(true);
  Fill(context, tbar.Handle(), T{3});
  Fill(context, wbar.Handle(), T{4});
  auto scratch = vjp.Value().Span();
  EXPECT_THROW(
      primal.OwnerRowsVjpInto(seed.Handle().AsConst(), tbar.Handle(),
                              wbar.Handle(), scratch.first(scratch.size() - 1)),
      ArrayError);
  EXPECT_EQ(Sum(context, tbar.Handle()), T{3 * holes * particles});
  EXPECT_EQ(Sum(context, wbar.Handle()), T{4 * particles * particles});
  const T scale = [] {
    if constexpr (std::same_as<T, double>) {
      return 0.7;
    } else {
      return T{0.7, 0.2};
    }
  }();
  primal.OwnerRowsVjpInto(seed.Handle().AsConst(), tbar.Handle(), wbar.Handle(),
                          scratch, scale);
  MapTiles(context, tbar.Handle().AsConst(),
           [&](const auto& origin, const auto& tile, WorkerContext&) {
             for (std::size_t row = 0; row < tile.shape()[0]; ++row) {
               const auto i = origin[0] + row;
               for (std::size_t k = 0; k < particles; ++k) {
                 T expected{3};
                 for (std::size_t a = 0; a < particles; ++a) {
                   expected += ArrayConjugate(scale) * seed_value(i, a) *
                               ArrayConjugate(interaction(k, a));
                 }
                 EXPECT_NEAR(std::abs(tile.At({row, k}) - expected), 0., 2e-12);
               }
             }
           });
  MapTiles(context, wbar.Handle().AsConst(),
           [&](const auto& origin, const auto& tile, WorkerContext&) {
             for (std::size_t row = 0; row < tile.shape()[0]; ++row) {
               const auto k = origin[0] + row;
               for (std::size_t a = 0; a < particles; ++a) {
                 T expected{4};
                 for (std::size_t i = 0; i < holes; ++i) {
                   expected += ArrayConjugate(scale) *
                               ArrayConjugate(value(i, k)) * seed_value(i, a);
                 }
                 EXPECT_NEAR(std::abs(tile.At({row, a}) - expected), 0., 2e-12);
               }
             }
           });
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(GlobalArray, SameSpinParticleLadderStreamsOnlyInteractionPanels) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  CheckCCParticleLadder<double>(context);
  CheckCCParticleLadder<std::complex<double>>(context);
  context.Close();
  runtime.Shutdown();
}

template <class T>
static void CheckDoublesLadderKrylov(ExecutionContext& context) {
  constexpr auto no = 3UZ, nv = 4UZ, holes = 3UZ, particles = 6UZ;
  const GlobalArraySpec<2> rows{{holes, particles}, {1, particles}};
  const GlobalArraySpec<2> panels{{particles, particles}, {4, particles}};
  BudgetAllocator memory(SystemAllocator(), 64UZ << 10);
  const auto allocator = memory.GetAllocator();
  const GlobalArray<T, 2> model(context, allocator, rows);
  GlobalArray<T, 2> w(context, allocator, panels),
      hole_weights(context, allocator, {{holes, holes}, {1, holes}}),
      result(context, allocator, rows);
  const auto interaction = [](std::size_t k, std::size_t a) {
    return .04 * DistributedTestValue<T>(k + 1, a + 2);
  };
  const auto exact = [](std::size_t i, std::size_t a) {
    return DistributedTestValue<T>(i + 2, a);
  };
  const auto hole = [](std::size_t i, std::size_t k) {
    return .035 * DistributedTestValue<T>(i + 3, k);
  };
  GenerateArray(context, w.Handle(),
                [&](auto x) { return interaction(x[0], x[1]); });
  GenerateArray(context, hole_weights.Handle(),
                [&](auto x) { return hole(x[0], x[1]); });
  auto ladder = PrepareDistributedCCParticleLadder(
      context, allocator, model.Handle(), w.Handle().AsConst(), result.Handle(),
      no, nv, {2, 3, 2});
  const auto bytes = 2 * sizeof(T);
  if (context.Size() > 1) {
    EXPECT_THROW(
        (PrepareDistributedCCHoleLadder(context, allocator, model.Handle(),
                                        hole_weights.Handle().AsConst(), no, nv,
                                        {2, 2}, bytes - 1)),
        ArrayError);
  }
  auto hole_ladder = PrepareDistributedCCHoleLadder(
      context, allocator, model.Handle(), hole_weights.Handle().AsConst(), no,
      nv, {2, 2}, bytes);
  EXPECT_EQ(hole_ladder.WorkspaceBytes(), context.Size() == 1 ? 0 : bytes);
  Fill(context, result.Handle(), T{99});
  const auto space =
      GlobalArraySolverSpace<T, double>::Prepare(context, model.Handle());
  const auto local = space.StorageElements(1);
  EXPECT_EQ(local, model.LocalTileCount() * particles);
  std::array<T, holes * particles> rhs{}, solution{}, values{}, bars{};
  std::array<double, holes * particles> gaps{};
  for (std::size_t row = 0; row < model.LocalTileCount(); ++row) {
    const auto i = model.LocalTileId(row);
    for (std::size_t a = 0; a < particles; ++a) {
      const auto offset = row * particles + a;
      values[offset] = exact(i, a);
      gaps[offset] = 2. + .03 * (i + a);
    }
  }
  const auto view = [local](auto& values) {
    using U = typename std::remove_reference_t<decltype(values)>::value_type;
    return NDArray<U, 1>(std::span(values).first(local), {local});
  };
  LinearSolverOptions options;
  options.restart = 10;
  options.orthogonalization.method = GramSchmidt::kCgs2;
  const auto plan = GmresWorkspace(space, options, memory.AvailableBytes());
  auto backing = plan.Allocate(allocator);
  context.Require(bool(backing));
  SolverWorkspace work(plan, space, backing.Value().Span());
  const auto allocations = memory.Stats().allocations;
  const auto solve = [&]<bool adjoint> {
    const auto action = [&](auto x, auto y) {
      hole_ladder.template Execute<adjoint>(std::span(x.data(), x.Size()),
                                            std::span(y.data(), y.Size()));
      CCParticleLadderJacobianInto<adjoint>(
          ladder, std::span(gaps).first(local), std::span(x.data(), x.Size()),
          std::span(y.data(), y.Size()), T{1});
    };
    for (std::size_t row = 0; row < model.LocalTileCount(); ++row) {
      const auto i = model.LocalTileId(row);
      for (std::size_t a = 0; a < particles; ++a) {
        const auto offset = row * particles + a;
        T value = gaps[offset] * exact(i, a);
        for (std::size_t k = 0; k < particles; ++k) {
          value += exact(i, k) * (adjoint ? ArrayConjugate(interaction(a, k))
                                          : interaction(k, a));
        }
        for (std::size_t k = 0; k < holes; ++k) {
          value +=
              (adjoint ? ArrayConjugate(hole(k, i)) : hole(i, k)) * exact(k, a);
        }
        rhs[offset] = value;
      }
    }
    action(view(values).AsConst(), view(bars));
    for (std::size_t i = 0; i < local; ++i) {
      EXPECT_NEAR(std::abs(bars[i] - rhs[i]), 0., 1e-13);
    }
    std::fill(solution.begin(), solution.end(), T{});
    const auto report = GlobalArrayFgmresInto(
        space, action, IdentityPreconditioner{}, view(rhs).AsConst(),
        view(solution), options, work);
    EXPECT_EQ(report.status, SolverStatus::kConverged);
    EXPECT_TRUE(report.final_verified);
    EXPECT_LT(report.true_residual, 1e-9);
    for (std::size_t i = 0; i < local; ++i) {
      EXPECT_NEAR(std::abs(solution[i] - values[i]), 0., 1e-9);
    }
  };
  solve.template operator()<false>();
  solve.template operator()<true>();
  const auto before = solution;
  const auto input = std::span(solution).first(local);
  EXPECT_THROW(ladder.OwnerRowsInto(input, input), ArrayError);
  EXPECT_THROW(hole_ladder.Execute(input, input), ArrayError);
  EXPECT_EQ(solution, before);
  if (context.Size() > 1) {
    EXPECT_THROW(ladder.OwnerRowsInto(
                     std::span(values).first(local - (context.Rank() == 0)),
                     std::span(solution).first(local)),
                 ArrayError);
    EXPECT_THROW(hole_ladder.Execute(
                     std::span(values).first(local - (context.Rank() == 0)),
                     std::span(solution).first(local)),
                 ArrayError);
    EXPECT_EQ(solution, before);
  }
  ladder.OwnerRowsInto(std::span(values).first(local), input, T{}, T{2});
  for (std::size_t i = 0; i < local; ++i) {
    EXPECT_EQ(solution[i], T{2} * before[i]);
  }
  const auto received = context.Stats().received_bytes;
  hole_ladder.Execute(std::span(values).first(local), input);
  EXPECT_EQ(context.Sum(double(context.Stats().received_bytes - received)),
            double(context.Size() - 1) * holes * particles * sizeof(T));
  std::array<T, holes * holes> weights_bar;
  weights_bar.fill(T{2});
  auto bar = std::span(weights_bar).first(model.LocalTileCount() * holes);
  const auto seed = [](std::size_t i, std::size_t a) {
    return DistributedTestValue<T>(a, i + 5);
  };
  for (std::size_t row = 0; row < model.LocalTileCount(); ++row) {
    for (std::size_t a = 0; a < particles; ++a) {
      bars[row * particles + a] = seed(model.LocalTileId(row), a);
    }
  }
  const auto scale = [] {
    if constexpr (std::same_as<T, double>) {
      return .4;
    } else {
      return T{.4, .2};
    }
  }();
  hole_ladder.CoefficientVjpInto(std::span(values).first(local),
                                 std::span(bars).first(local), bar, scale);
  for (std::size_t row = 0; row < model.LocalTileCount(); ++row) {
    for (std::size_t k = 0; k < holes; ++k) {
      T expected{2};
      for (std::size_t a = 0; a < particles; ++a) {
        expected += ArrayConjugate(scale) * seed(model.LocalTileId(row), a) *
                    ArrayConjugate(exact(k, a));
      }
      EXPECT_NEAR(std::abs(bar[row * holes + k] - expected), 0., 1e-13);
    }
  }
  EXPECT_EQ(Sum(context, result.Handle()), T{99 * holes * particles});
  EXPECT_EQ(memory.Stats().allocations, allocations);
}

TEST(GlobalArray, SameSpinDoublesLaddersKrylovUsesLocalVectors) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  CheckDoublesLadderKrylov<double>(context);
  CheckDoublesLadderKrylov<std::complex<double>>(context);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, ReadSelectedRowElementsAcrossTiles) {
  using T = std::complex<double>;
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  constexpr std::array<std::size_t, 13> columns{0, 2, 3,  4,  5,  6, 7,
                                                8, 9, 11, 15, 16, 17};
  constexpr std::array<std::size_t, 2> duplicate{2, 2}, invalid{7, 18};
  const auto row = 2UZ + as<std::size_t>(context.Rank() % 2);
  for (auto distribution :
       {GlobalArrayDistribution::kCyclic, GlobalArrayDistribution::kBlock,
        GlobalArrayDistribution::kReplicated}) {
    GlobalArray<T, 2> source(
        context, budget.GetAllocator(),
        {.shape = {4, 18}, .tile_shape = {2, 8}, .distribution = distribution});
    GenerateArray(context, source.Handle(), [](auto index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    const auto view = source.Handle().Conjugate();
    std::array<T, columns.size()> output{};
    EXPECT_THROW(view.GetRowElementsInto(row, columns, output), ArrayError);
    const auto allocations = budget.Stats().allocations;
    view.OpenRemoteAccess();
    view.GetRowElementsInto(row, {}, {});
    EXPECT_THROW(
        view.GetRowElementsInto(row, duplicate, std::span(output).first(2)),
        ArrayError);
    EXPECT_THROW(
        view.GetRowElementsInto(row, invalid, std::span(output).first(2)),
        ArrayError);
    view.GetRowElementsInto(row, columns, output);
    view.CloseRemoteAccess();
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (auto i = 0UZ; i < columns.size(); ++i) {
      EXPECT_EQ(output[i], std::conj(DistributedTestValue<T>(row, columns[i])));
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray,
     CollectivePreparationFailureAndLayoutMismatchPreserveOutputs) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator failing(SystemAllocator(),
                          context.Rank() == 0 ? 0 : kMaxAllocation);
  EXPECT_THROW((GlobalArray<double, 2>(context, failing.GetAllocator(),
                                       {{3, 5}, {2, 2}})),
               ArrayError);
  EXPECT_EQ(failing.Stats().live_bytes, 0);
  {
    GlobalArray<double, 2> a(context, SystemAllocator(), {{3, 5}, {2, 2}});
    GlobalArray<double, 2> b(context, SystemAllocator(), {{5, 3}, {2, 2}});
    GlobalArray<double, 2> c(context, SystemAllocator(), {{3, 3}, {2, 2}});
    Fill(context, c.Handle(), 7.0);
    EXPECT_THROW(
        (GlobalArrayGemmPlan<double, 2>(context, SystemAllocator(), a.Handle(),
                                        b.Handle(), c.Handle(), {2, 2, 2}, 1)),
        ArrayError);
    EXPECT_EQ(Sum(context, c.Handle()), 63);
    EXPECT_THROW(Copy(context, a.Handle(), c.Handle()), ArrayError);
    EXPECT_EQ(Sum(context, c.Handle()), 63);
    if (context.Size() > 1) {
      GlobalArraySpec<2> inconsistent{{3, context.Rank() == 0 ? 5U : 6U},
                                      {2, 2}};
      EXPECT_THROW(
          (GlobalArray<double, 2>(context, SystemAllocator(), inconsistent)),
          ArrayError);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, StableOwnerMoveAndExactMetadataBudget) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  constexpr GlobalArraySpec<2> spec{{7, 3}, {2, 3}};
  using Grid = GlobalArray<double, 2>;
  static_assert(Grid::Query(spec, 2, 0).elements == 12 &&
                Grid::Query(spec, 2, 1).elements == 9);
  static_assert(Grid::Query(spec, 8, 7).bytes == 0);
  constexpr GlobalArraySpec<2> large{{4096, 4096}, {1, 1}};
  static_assert(Grid::Query(large, 8, 7).elements == (1UZ << 21));
  EXPECT_THROW((void)Grid::Query(spec, 0, 0), ArrayError);
  EXPECT_THROW((void)Grid::Query(spec, 3, 3), ArrayError);
  const GlobalArraySpec<2> oversized{{kMaxAllocation, 2}, {1, 1}};
  EXPECT_THROW((GlobalArray<double, 2>::Query(context, oversized)), ArrayError);
  const auto required = GlobalArray<double, 2>::Query(context, spec);
  EXPECT_GT(required.metadata_bytes, 0);
  BudgetAllocator tight(SystemAllocator(),
                        required.TotalBytes() - (context.Rank() == 0));
  EXPECT_THROW((Grid(context, tight.GetAllocator(), spec)), ArrayError);
  EXPECT_EQ(tight.Stats().live_bytes, 0);
  if (!context.Rank()) {
    EXPECT_EQ(tight.Stats().allocations, 0);
  }
  EXPECT_THROW((GlobalArray<double, 2>(context, budget.GetAllocator(), spec,
                                       required.TotalBytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  if (context.Size() > 1) {
    // A ragged prefix is a sum over earlier tiles of this owner only.
    for (auto distribution :
         {GlobalArrayDistribution::kBlock, GlobalArrayDistribution::kCyclic}) {
      constexpr std::array edges{0UZ, 1UZ, 4UZ, 7UZ};
      GlobalArraySpec<3> uneven{{5, 7, 5}, {2, 0, 2}};
      uneven.boundaries[1] = edges;
      uneven.distribution = distribution;
      GlobalArray<double, 3> grid(context, budget.GetAllocator(), uneven);
      const auto view = grid.Handle();
      const auto value = [](const auto& at) {
        return as<double>(100 * at[0] + 10 * at[1] + at[2]);
      };
      GenerateArray(context, view, value);
      view.OpenRemoteAccess();
      for (auto id = grid.TileCount(); id-- > 0;) {
        const auto begin = grid.Descriptor().TileOrigin(id);
        const auto size = grid.Descriptor().TileShape(id);
        std::array<double, 12> buf{};
        view.ReadTileInto(id, std::span(buf).first(ArrayProduct(size)));
        auto i = 0UZ;
        for (auto x = 0UZ; x < size[0]; ++x) {
          for (auto y = 0UZ; y < size[1]; ++y) {
            for (auto z = 0UZ; z < size[2]; ++z) {
              EXPECT_EQ(buf[i++], value(std::array{begin[0] + x, begin[1] + y,
                                                   begin[2] + z}));
            }
          }
        }
      }
      view.CloseRemoteAccess();
    }
    auto jagged = spec;
    const std::array edges{0UZ, context.Rank() == 0 ? 1UZ : 2UZ, 7UZ};
    jagged.boundaries[0] = edges;
    EXPECT_THROW(
        (GlobalArray<double, 2>(context, budget.GetAllocator(), jagged)),
        ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
    alignas(kDefaultAlignment) std::array<double, 21> data{};
    const auto elements = required.elements - (context.Rank() == 0 ? 1UZ : 0UZ);
    EXPECT_THROW((GlobalArray<double, 2>(context, budget.GetAllocator(), spec,
                                         std::span(data).first(elements),
                                         required.TotalBytes())),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  {
    GlobalArray<double, 2> original(context, budget.GetAllocator(), spec,
                                    required.TotalBytes());
    Fill(context, original.Handle(), 2.0);
    auto view = original.Handle();
    const auto* descriptor = &view.Descriptor();
    EXPECT_EQ(original.MetadataBytes(), required.metadata_bytes);
    EXPECT_EQ(budget.Stats().live_bytes, required.TotalBytes());
    const auto allocations = budget.Stats().allocations;
    GlobalArray<double, 2> moved(std::move_if_noexcept(original));
    EXPECT_FALSE(original.Handle().IsBound());
    EXPECT_EQ(&moved.Descriptor(), descriptor);
    EXPECT_DOUBLE_EQ(Sum(context, view), 42);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    if (moved.LocalTileCount()) {
      const auto lease = view.LocalTile(moved.LocalTileId(0));
      static_assert(
          std::is_same_v<decltype(lease.View().data()), const double*>);
      GlobalArray<double, 2> again(std::move(moved));
      EXPECT_DOUBLE_EQ(lease.View().At({0, 0}), 2);
      // Return ownership before the retained lease is destroyed.
      moved = std::move(again);
    }
    EXPECT_THROW(context.Close(), ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

template <class T, class C = T>
static void CheckDistributedFgmres(ExecutionContext& context) {
  constexpr std::size_t n = 3;
  const auto scalar = [](double re, [[maybe_unused]] double im) -> T {
    if constexpr (std::same_as<T, double>) {
      return re;
    } else {
      return {re, im};
    }
  };
  const std::array exact{scalar(.7, .2), scalar(-.1, .6), scalar(.4, -.7)};
  const std::array diagonal{scalar(2., -.1), scalar(3., .2), scalar(4., .3)};
  const std::array left{scalar(.3, -.4), scalar(.2, .3), scalar(-.1, .2)};
  const std::array right{scalar(.8, .1), scalar(.6, -.4), scalar(-.2, -.3)};
  BudgetAllocator memory(SystemAllocator(), 32UZ << 10);
  const auto allocator = memory.GetAllocator();
  const GlobalArray<T, 1> model(context, allocator, {{n}, {1}});
  const auto space =
      GlobalArraySolverSpace<T, C>::Prepare(context, model.Handle());
  const auto local = model.Descriptor().LocalTileCount();
  EXPECT_EQ(space.Dimension(), (std::same_as<T, C> ? n : 2 * n));
  EXPECT_EQ(space.StorageElements(1), local);
  EXPECT_DOUBLE_EQ(context.Sum(double(local)), n);
  std::array<T, n> b{}, x{}, y{}, jx{}, jhy{};
  std::array<std::size_t, n> index{};
  for (std::size_t l = 0; l < local; ++l) {
    const auto i = model.LocalTileId(l);
    index[l] = i;
    x[l] = exact[i];
    y[l] = right[i];
    for (std::size_t j = 0; j < n; ++j) {
      b[l] +=
          ((i == j ? diagonal[i] : T{}) + left[i] * ArrayConjugate(right[j])) *
          exact[j];
    }
  }
  const auto view = [local](auto& values) {
    return NDArray<T, 1>(std::span(values).first(local), {local});
  };
  const auto multiply = [&](auto input, auto output, bool adjoint) {
    const auto& to = adjoint ? right : left;
    const auto& from = adjoint ? left : right;
    T product{};
    for (std::size_t l = 0; l < local; ++l) {
      product += ArrayConjugate(from[index[l]]) * input.data()[l];
    }
    product = context.Sum(product);
    for (std::size_t l = 0; l < local; ++l) {
      const auto i = index[l];
      output.data()[l] = (adjoint ? ArrayConjugate(diagonal[i]) : diagonal[i]) *
                             input.data()[l] +
                         to[i] * product;
    }
  };
  const auto action = [&](auto input, auto output) {
    multiply(input, output, false);
  };
  action(view(x).AsConst(), view(jx));
  multiply(view(y).AsConst(), view(jhy), true);
  EXPECT_NEAR(
      std::abs(space.Dotc(view(y), view(jx)) - space.Dotc(view(jhy), view(x))),
      0., 1e-13);
  std::array<C, 1> gram{};
  const NDArray<const T, 2> q(std::span(y).first(local), {local, 1});
  const NDArray<const T, 2> w(std::span(jx).first(local), {local, 1});
  space.GramInto(q, w, ArrayColumnMatrix(std::span<C>(gram), 1, 1));
  EXPECT_NEAR(std::abs(gram[0] - space.Dotc(view(y), view(jx))), 0., 1e-13);
  double reference_norm = 0;
  for (const auto value : exact) {
    reference_norm = std::hypot(reference_norm, std::abs(value));
  }
  EXPECT_NEAR(space.Norm(view(x)), reference_norm, 1e-14);
  space.Scale(C{1e200}, view(x));
  EXPECT_NEAR(space.Norm(view(x)) / 1e200, reference_norm, 1e-14);
  space.Scale(C{1e-300}, view(x));
  EXPECT_NEAR(space.Norm(view(x)) / 1e-100, reference_norm, 1e-14);
  if (context.Rank() == 0) {
    x[0] = std::numeric_limits<double>::quiet_NaN();
  }
  EXPECT_TRUE(std::isnan(space.Norm(view(x))));
  FillInto(view(x), T{});

  LinearSolverOptions options;
  options.restart = 2 * n;
  options.orthogonalization.method = GramSchmidt::kCgs2;
  const auto plan = GmresWorkspace(space, options, memory.AvailableBytes());
  auto backing = plan.Allocate(allocator);
  context.Require(bool(backing));
  SolverWorkspace work(plan, space, backing.Value().Span());
  const auto allocations = memory.Stats().allocations;
  const auto solve = [&](const auto& op, const auto& precondition,
                         const auto& controls, auto... monitor) {
    return GlobalArrayFgmresInto(space, op, precondition, view(b).AsConst(),
                                 view(x), controls, work, monitor...);
  };
  const auto report = solve(action, IdentityPreconditioner{}, options);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_TRUE(report.final_verified);
  EXPECT_LT(report.true_residual, 1e-10);
  for (std::size_t l = 0; l < local; ++l) {
    EXPECT_NEAR(std::abs(x[l] - exact[index[l]]), 0., 1e-11);
  }
  EXPECT_EQ(memory.Stats().allocations, allocations);

  FillInto(view(x), T{});
  const auto fail_action = [&](auto, auto output) {
    FillInto(output, T{});
    return context.Rank() != 0;
  };
  EXPECT_EQ(solve(fail_action, IdentityPreconditioner{}, options).status,
            SolverStatus::kOperatorFailure);
  const auto fail_precondition = [&](auto, auto output, SolverStep) {
    FillInto(output, T{});
    return context.Rank() != 0;
  };
  EXPECT_EQ(solve(action, fail_precondition, options).status,
            SolverStatus::kPreconditionerFailure);
  EXPECT_EQ(solve(action, IdentityPreconditioner{}, options,
                  [&](SolverSnapshot) { return context.Rank() != 0; })
                .status,
            SolverStatus::kUserStop);
  if (context.Size() > 1) {
    auto mismatched = options;
    mismatched.max_iterations += (context.Rank() == 0);
    EXPECT_THROW(solve(action, IdentityPreconditioner{}, mismatched),
                 ArrayError);
  }
  for (std::size_t l = 0; l < local; ++l) {
    EXPECT_EQ(x[l], T{});
  }
}

TEST(GlobalArray, DIISReducesDependentFactorsWithEmptyOwners) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  {
    const auto allocator = SystemAllocator();
    GlobalArray<double, 1> model(context, allocator, {{1}, {1}});
    const auto space = GlobalArraySolverSpace<double>::Prepare(
        context, model.Handle().AsConst());
    const auto count = space.StorageElements(1);
    MixingOptions options;
    options.history = 3;
    const auto plan = DIISWorkspace(space, space, options);
    auto storage = plan.Allocate(allocator);
    ASSERT_TRUE(bool(storage));
    MixingWorkspace workspace(plan, space, space, storage.Value().Span());
    MixingHistory history;
    for (const auto [x, e] : std::array{std::pair{2., 1.}, std::pair{4., -1.},
                                        std::pair{6., .25}}) {
      const NDArray<const double, 1> state(std::span(&x, count), {count});
      const NDArray<const double, 1> error(std::span(&e, count), {count});
      history = PushMixingHistoryInto(workspace, history, state, error);
    }
    double value = 0.;
    const NDArray<double, 1> out(std::span(&value, count), {count});
    const auto report = DIISInto(workspace, history, out, options);
    EXPECT_TRUE(report.extrapolated);
    EXPECT_EQ(report.rank, 1U);
    EXPECT_NEAR(report.fitted_residual, 0., 2e-14);
    if (count) {
      EXPECT_NEAR(value, 6. + 1. / 17., 2e-14);
    }
    history = {};
    for (const double x : {2., 4., 6.}) {
      constexpr double e = 1.;
      const NDArray<const double, 1> state(std::span(&x, count), {count});
      const NDArray<const double, 1> error(std::span(&e, count), {count});
      history = PushMixingHistoryInto(workspace, history, state, error);
    }
    const auto zero = DIISInto(workspace, history, out, options);
    EXPECT_EQ(zero.status, SolverStatus::kBreakdown);
    EXPECT_EQ(zero.rank, 0U);
    EXPECT_FALSE(zero.extrapolated);
    if (count) {
      EXPECT_EQ(value, 6.);
    }
    history = {};
    for (const auto [x, e] :
         std::array{std::pair{1., 1e308}, std::pair{2., -1e308}}) {
      const NDArray<const double, 1> state(std::span(&x, count), {count});
      const NDArray<const double, 1> error(std::span(&e, count), {count});
      history = PushMixingHistoryInto(workspace, history, state, error);
    }
    const auto fallback = DIISInto(workspace, history, out, options);
    EXPECT_EQ(fallback.status, SolverStatus::kNonfinite);
    if (count) {
      EXPECT_EQ(value, 2.);
    }
  }
  {
    using Complex = std::complex<double>;
    const auto allocator = SystemAllocator();
    GlobalArray<Complex, 1> model(context, allocator, {{1}, {1}});
    const auto space = GlobalArraySolverSpace<Complex>::Prepare(
        context, model.Handle().AsConst());
    const auto count = space.StorageElements(1);
    MixingOptions options;
    options.history = 2;
    const auto plan = DIISWorkspace<Complex>(space, space, options);
    auto storage = plan.Allocate(allocator);
    ASSERT_TRUE(bool(storage));
    MixingWorkspace workspace(plan, space, space, storage.Value().Span());
    MixingHistory history;
    for (const auto& [x, e] :
         std::array{std::pair{Complex{2., 0.}, Complex{1., 0.}},
                    std::pair{Complex{4., 0.}, Complex{0., 1.}}}) {
      const NDArray<const Complex, 1> state(std::span(&x, count), {count});
      const NDArray<const Complex, 1> error(std::span(&e, count), {count});
      history = PushMixingHistoryInto(workspace, history, state, error);
    }
    Complex value{};
    const NDArray<Complex, 1> out(std::span(&value, count), {count});
    const auto report = DIISInto(workspace, history, out, options);
    EXPECT_TRUE(report.extrapolated);
    EXPECT_EQ(report.rank, 1U);
    EXPECT_NEAR(report.fitted_residual, 0., 2e-14);
    if (count) {
      EXPECT_NEAR(std::abs(value - Complex{3., 1.}), 0., 2e-14);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, OwnerLocalKrylovAndCollectiveFailure) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  try {
    context.Require(context.Rank() != 0, ArrayErrorCode::kNumeric);
    ADD_FAILURE();
  } catch (const ArrayError& error) {
    EXPECT_EQ(error.Code(), ArrayErrorCode::kNumeric);
  }
  if (context.Size() > 1) {
    const std::array<std::uint64_t, 2> words{1, 2};
    EXPECT_THROW(
        context.MatchWords(std::span(words).first(context.Rank() == 0 ? 1 : 2)),
        ArrayError);
    if (context.Rank() == 0) {
      EXPECT_THROW(context.Require(true), ArrayError);
    } else {
      EXPECT_THROW(context.MatchWords(words), ArrayError);
    }
    context.MatchWords(words);
    if (context.Rank() == 0) {
      EXPECT_THROW(context.Sum(1.f), ArrayError);
    } else {
      EXPECT_THROW(context.Sum(1.), ArrayError);
    }
    const auto protocol = context.Stats().protocol_calls;
    EXPECT_EQ(context.Sum(1.), double(context.Size()));
    EXPECT_EQ(context.Max(double(context.Rank())), double(context.Size() - 1));
    EXPECT_EQ(context.Stats().protocol_calls - protocol, 2U);
  }
  CheckDistributedFgmres<double>(context);
  CheckDistributedFgmres<std::complex<double>>(context);
  CheckDistributedFgmres<std::complex<double>, double>(context);
  {
    const GlobalArray<double, 1> replicas(
        context, SystemAllocator(),
        {.shape = {3},
         .tile_shape = {1},
         .distribution = GlobalArrayDistribution::kReplicated});
    EXPECT_THROW(
        GlobalArraySolverSpace<double>::Prepare(context, replicas.Handle()),
        ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::TestRuntimeOptions(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int result = 1;
  try {
    result = RUN_ALL_TESTS();
#if defined(AUTOQC_USE_MPI)
    if (autoqc::TestRuntimeOptions().use_mpi) {
      int global = 1;
      MPI_Allreduce(&result, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      result = global;
    }
#endif
    runtime.Shutdown();
  } catch (...) {
#if defined(AUTOQC_USE_MPI)
    if (autoqc::TestRuntimeOptions().use_mpi) {
      MPI_Abort(MPI_COMM_WORLD, 3);
    }
#endif
    return 3;
  }
  return result;
} catch (...) {
#if defined(AUTOQC_USE_MPI)
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
#endif
  return 3;
}
