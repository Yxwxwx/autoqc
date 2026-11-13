#if defined(AUTOQC_USE_MPI)
#include <mpi.h>

#include "utils/threading.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ga.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
#if defined(AUTOQC_USE_MPI)
inline constexpr bool kDistributedTestMpi = true;
#else
inline constexpr bool kDistributedTestMpi = false;
#endif
static RuntimeOptions TestRuntimeOptions() {
  return {.use_mpi = kDistributedTestMpi,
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
  const auto real = 0.1 * static_cast<double>((3 * i + j) % 13) - 0.3;
  if constexpr (std::is_arithmetic_v<T>) {
    return static_cast<T>(real);
  } else {
    return T(
        static_cast<ArrayReal<T>>(real),
        static_cast<ArrayReal<T>>(0.03 * static_cast<double>((i + j) % 7)));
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
                static_cast<std::size_t>(context.Size()));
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
  const GlobalArraySpec<2> spec{{7, 3}, {2, 3}};
  const GlobalArraySpec<2> oversized{{kMaxAllocation, 2}, {1, 1}};
  EXPECT_THROW((GlobalArray<double, 2>::Query(context, oversized)), ArrayError);
  const auto required = GlobalArray<double, 2>::Query(context, spec);
  EXPECT_GT(required.metadata_bytes, 0);
  EXPECT_THROW((GlobalArray<double, 2>(context, budget.GetAllocator(), spec,
                                       required.TotalBytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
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

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::TestRuntimeOptions(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int result = 1;
  try {
    result = RUN_ALL_TESTS();
#if defined(AUTOQC_USE_MPI)
    int global = 1;
    MPI_Allreduce(&result, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    result = global;
#endif
    runtime.Shutdown();
  } catch (...) {
#if defined(AUTOQC_USE_MPI)
    MPI_Abort(MPI_COMM_WORLD, 3);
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
