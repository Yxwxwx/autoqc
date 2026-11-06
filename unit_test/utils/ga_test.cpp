#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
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
                       .node_memory_bytes = 512 * 1024 * 1024}};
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

TEST(GlobalArray, OwnerOnlyNonuniformTilesAndPureHandleCopies) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const std::array<std::size_t, 4> rows{0, 1, 4, 7};
    const std::array<std::size_t, 4> columns{0, 2, 3, 5};
    GlobalArraySpec<2> spec{
        {7, 5}, {}, {rows, columns}, GlobalArrayDistribution::kBlock};
    GlobalArray<double, 2> storage(context, budget.GetAllocator(), spec);
    auto tensor = storage.Handle();
    auto copied = tensor;
    EXPECT_EQ(copied.Descriptor().Identity(), tensor.Descriptor().Identity());
    GenerateArray(context, tensor, [](const auto& index) {
      return static_cast<double>(index[0] * 5 + index[1]);
    });
    EXPECT_DOUBLE_EQ(Sum(context, copied), 35 * 34.0 / 2);
    EXPECT_DOUBLE_EQ(context.Sum(static_cast<double>(storage.LocalBytes())),
                     35 * sizeof(double));
    std::size_t owned = 0;
    for (std::size_t i = 0; i < storage.TileCount(); ++i) {
      if (storage.Owner(i) == context.Rank()) {
        ++owned;
        auto lease = tensor.LocalTile(i);
        EXPECT_EQ(lease.View().Size(),
                  ArrayProduct(storage.Descriptor().TileShape(i)));
      } else {
        EXPECT_THROW(tensor.LocalTile(i), ArrayError);
      }
    }
    EXPECT_EQ(owned, storage.LocalTileCount());
    EXPECT_THROW(context.Close(), ArrayError);
    EXPECT_THROW(storage.Descriptor().IsLocal(storage.TileCount()), ArrayError);
    EXPECT_GT(storage.MetadataBytes(), sizeof(storage));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, EmptyRanksReplicatedIsExplicitAndNormIsStable) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  {
    GlobalArray<double, 2> a(context, SystemAllocator(), {{1, 1}, {1, 1}});
    Fill(context, a.Handle(), 3e200);
    EXPECT_DOUBLE_EQ(Norm(context, a.Handle()), 3e200);
    if (context.Rank() != 0) {
      EXPECT_EQ(a.LocalTileCount(), 0);
      EXPECT_EQ(a.LocalBytes(), 0);
    }
    GlobalArraySpec<2> replicated{
        {2, 3}, {1, 2}, {}, GlobalArrayDistribution::kReplicated};
    GlobalArray<double, 2> r(context, SystemAllocator(), replicated);
    Fill(context, r.Handle(), 2.0);
    EXPECT_EQ(r.LocalBytes(), 6 * sizeof(double));
    EXPECT_EQ(Sum(context, r.Handle()), 12);
    EXPECT_NEAR(Norm(context, r.Handle()), std::sqrt(24.0), 1e-14);
    Fill(context, a.Handle(), std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(std::isnan(Norm(context, a.Handle())));
    GlobalArray<double, 2> empty(context, SystemAllocator(), {{0, 5}, {2, 2}});
    Fill(context, empty.Handle(), 1.0);
    EXPECT_EQ(Sum(context, empty.Handle()), 0);
    EXPECT_EQ(Norm(context, empty.Handle()), 0);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, CopyConjugationAxpyAndCopySpecialValues) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  using T = std::complex<double>;
  {
    GlobalArray<T, 2> a(context, SystemAllocator(), {{3, 5}, {2, 2}});
    GlobalArray<T, 2> b(context, SystemAllocator(), {{3, 5}, {2, 2}});
    GenerateArray(context, a.Handle(), [](const auto& index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    Copy(context, a.Handle().Conjugate(), b.Handle());
    EXPECT_NEAR(std::abs(Sum(context, b.Handle()) -
                         std::conj(Sum(context, a.Handle()))),
                0, 1e-13);
    Axpy(context, a.Handle().Conjugate(), b.Handle(), T{2});
    EXPECT_NEAR(std::abs(Sum(context, b.Handle()) -
                         T{3} * std::conj(Sum(context, a.Handle()))),
                0, 1e-13);
    const T special(std::numeric_limits<double>::infinity(), -0.0);
    Fill(context, a.Handle(), special);
    Copy(context, a.Handle(), b.Handle());
    MapTiles(context, b.Handle().AsConst(),
             [&](const auto&, const auto& view, WorkerContext&) {
               for (std::size_t i = 0; i < view.Size(); ++i) {
                 EXPECT_EQ(view.data()[i].real(), special.real());
                 EXPECT_TRUE(std::signbit(view.data()[i].imag()));
               }
             });
  }
  context.Close();
  runtime.Shutdown();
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

TEST(GlobalArray, ConcurrentOwnersUseBoundedPanelsForCyclicAndBlockOutputs) {
  for (auto distribution :
       {GlobalArrayDistribution::kCyclic, GlobalArrayDistribution::kBlock}) {
    CheckRemoteGemm<float>(GlobalArrayGemmSchedule::kConcurrentOwners,
                           distribution);
    CheckRemoteGemm<double>(GlobalArrayGemmSchedule::kConcurrentOwners,
                            distribution);
    CheckRemoteGemm<std::complex<float>>(
        GlobalArrayGemmSchedule::kConcurrentOwners, distribution);
    CheckRemoteGemm<std::complex<double>>(
        GlobalArrayGemmSchedule::kConcurrentOwners, distribution);
  }
}

TEST(GlobalArray, OwnerScheduleAdmissionCoordinatesBudgetsAndEmptyRanks) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  {
    GlobalArray<double, 2> a(context, SystemAllocator(), {{2, 3}, {2, 3}});
    GlobalArray<double, 2> b(context, SystemAllocator(), {{3, 2}, {3, 2}});
    GlobalArray<double, 2> c(context, SystemAllocator(), {{2, 2}, {2, 2}});
    Fill(context, a.Handle(), 2.0);
    Fill(context, b.Handle(), 3.0);
    constexpr std::size_t kPairBytes = (2 * 3 + 3 * 2) * sizeof(double);
    const auto limit =
        context.Rank() == context.Size() - 1 ? kPairBytes : 2 * kPairBytes;
    GlobalArrayGemmPlan<double, 2> reference(context, SystemAllocator(),
                                             a.Handle(), b.Handle(), c.Handle(),
                                             {2, 2, 3}, limit);
    EXPECT_EQ(reference.Schedule(), GlobalArrayGemmSchedule::kStreaming);
    EXPECT_EQ(reference.Stats().workspace_bytes, kPairBytes);
    reference.Execute();
    EXPECT_DOUBLE_EQ(Sum(context, c.Handle()), 72);
    GlobalArrayGemmPlan<double, 2> concurrent(
        context, SystemAllocator(), a.Handle(), b.Handle(), c.Handle(),
        {2, 2, 3}, 2 * kPairBytes, GlobalArrayGemmSchedule::kConcurrentOwners);
    concurrent.Execute();
    EXPECT_DOUBLE_EQ(Sum(context, c.Handle()), 72);
    EXPECT_EQ(concurrent.Stats().max_active_owners, 1);
    EXPECT_EQ(concurrent.Stats().local_panels, context.Rank() == 0 ? 1 : 0);
    if (context.Size() > 1) {
      EXPECT_THROW(
          (GlobalArrayGemmPlan<double, 2>(
              context, SystemAllocator(), a.Handle(), b.Handle(), c.Handle(),
              {2, 2, 3}, limit, GlobalArrayGemmSchedule::kConcurrentOwners)),
          ArrayError);
      const auto schedule = context.Rank() == 0
                                ? GlobalArrayGemmSchedule::kStreaming
                                : GlobalArrayGemmSchedule::kConcurrentOwners;
      EXPECT_THROW((GlobalArrayGemmPlan<double, 2>(
                       context, SystemAllocator(), a.Handle(), b.Handle(),
                       c.Handle(), {2, 2, 3}, 2 * kPairBytes, schedule)),
                   ArrayError);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, FourDimensionalComplexContractionAndConjugation) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArray<T, 4> a(context, budget.GetAllocator(),
                        {{3, 2, 5, 3}, {2, 1, 2, 2}});
    GlobalArray<T, 4> b(context, budget.GetAllocator(),
                        {{5, 3, 2, 3}, {2, 2, 1, 2}});
    GlobalArray<T, 4> c(context, budget.GetAllocator(),
                        {{3, 2, 2, 3}, {2, 1, 1, 2}});
    const auto av = [](const auto& p) {
      return DistributedTestValue<T>(p[0] * 2 + p[1], p[2] * 3 + p[3]);
    };
    const auto bv = [](const auto& p) {
      return DistributedTestValue<T>(p[2] * 3 + p[3], p[0] * 3 + p[1] + 1);
    };
    GenerateArray(context, a.Handle(), av);
    GenerateArray(context, b.Handle(), bv);
    GlobalArrayGemmPlan<T, 4> plan(context, budget.GetAllocator(), a.Handle(),
                                   b.Handle().Conjugate(), c.Handle(),
                                   {3, 2, 3});
    const auto allocations = budget.Stats().allocations;
    plan.Execute();
    EXPECT_EQ(plan.Stats().max_active_owners,
              static_cast<std::size_t>(context.Size()));
    MapTiles(
        context, c.Handle().AsConst(),
        [&](const auto& origin, const auto& view, WorkerContext&) {
          for (std::size_t i = 0; i < view.Size(); ++i) {
            auto q = i;
            auto p = origin;
            for (std::size_t axis = 4; axis > 0; --axis) {
              p[axis - 1] += q % view.shape()[axis - 1];
              q /= view.shape()[axis - 1];
            }
            T expected{};
            for (std::size_t k = 0; k < 5; ++k) {
              for (std::size_t l = 0; l < 3; ++l) {
                expected += av(std::array{p[0], p[1], k, l}) *
                            std::conj(bv(std::array{k, l, p[2], p[3]}));
              }
            }
            EXPECT_NEAR(
                std::abs(view.Read(static_cast<std::ptrdiff_t>(i)) - expected),
                0, 2e-12);
          }
        });
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, SequentialGlobalArrayPhasePlanAndZeroReduction) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArray<double, 2> a(context, budget.GetAllocator(), {{3, 0}, {2, 1}});
    GlobalArray<double, 2> b(context, budget.GetAllocator(), {{0, 5}, {1, 2}});
    GlobalArray<double, 2> c(context, budget.GetAllocator(), {{3, 5}, {2, 2}});
    GlobalArray<double, 2> d(context, budget.GetAllocator(), {{3, 5}, {2, 2}});
    GlobalArrayGemmPlan<double, 2> gemm(context, budget.GetAllocator(),
                                        a.Handle(), b.Handle(), c.Handle());
    EXPECT_EQ(gemm.Stats().workspace_bytes, 0);
    using Step = GlobalArrayPhase<double, 2>;
    GlobalArrayPhasePlan<double, 2, 4> phases(
        context,
        std::array{Step::Fill(c.Handle(), 3.0), Step::Gemm(gemm, 1.0, 2.0),
                   Step::Copy(c.Handle(), d.Handle()),
                   Step::Axpy(c.Handle(), d.Handle(), -0.5)});
    const auto allocations = budget.Stats().allocations;
    for (int i = 0; i < 10; ++i) {
      phases.Execute();
      EXPECT_EQ(Sum(context, d.Handle()), 45);
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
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

TEST(GlobalArray, ExplicitSubgroupsAndLegacySerialContextRejection) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  {
    auto duplicate = context.Duplicate();
    auto group = duplicate.Split(context.Rank() % 2, -context.Rank());
    EXPECT_EQ(group.Sum(1.0), static_cast<double>(group.Size()));
    {
      GlobalArray<double, 2> tensor(group, SystemAllocator(), {{2, 3}, {1, 2}});
      Fill(group, tensor.Handle(), 1.0);
      EXPECT_EQ(Sum(group, tensor.Handle()), 6);
    }
    group.Close();
    duplicate.Close();
  }
#if defined(AUTOQC_USE_MPI)
  Runtime serial;
  ExecutionContext local(serial);
  std::array<double, 1> data{}, scratch{};
  NDArray<double, 1> view(data, {1});
  EXPECT_THROW(MpiBroadcastInto(local, view, std::span<double>(scratch), 0),
               ArrayError);
  local.Close();
  serial.Shutdown();
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, FrozenGemmStillChecksPlanAndScalarsBeforeUpdatingOutputs) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  {
    GlobalArray<std::complex<double>, 2> a(context, SystemAllocator(),
                                           {{2, 2}, {1, 1}});
    GlobalArray<std::complex<double>, 2> b(context, SystemAllocator(),
                                           {{2, 2}, {1, 1}});
    GlobalArray<std::complex<double>, 2> c(context, SystemAllocator(),
                                           {{2, 2}, {1, 1}});
    Fill(context, a.Handle(), std::complex<double>{1, 0});
    Fill(context, b.Handle(), std::complex<double>{2, 0});
    Fill(context, c.Handle(), std::complex<double>{7, 0});
    GlobalArrayGemmPlan<std::complex<double>, 2> first(
        context, SystemAllocator(), a.Handle(), b.Handle(), c.Handle());
    GlobalArrayGemmPlan<std::complex<double>, 2> second(
        context, SystemAllocator(), a.Handle().Conjugate(), b.Handle(),
        c.Handle());
    if (context.Size() > 1) {
      EXPECT_THROW((context.Rank() == 0 ? first : second).Execute(),
                   ArrayError);
      EXPECT_THROW(first.Execute({1, context.Rank() == 0 ? 0.0 : 1.0}),
                   ArrayError);
      EXPECT_THROW(first.Execute({1, 0}, {context.Rank() == 0 ? 0.0 : -0.0, 0}),
                   ArrayError);
      EXPECT_EQ(Sum(context, c.Handle()), (std::complex<double>{28, 0}));
    }
    first.Execute();
    EXPECT_EQ(Sum(context, c.Handle()), (std::complex<double>{16, 0}));
  }
  context.Close();
  runtime.Shutdown();
}

template <class T>
static void CheckUnifiedRemoteAccess(GlobalArrayDistribution distribution) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const GlobalArraySpec<2> spec{{7, 5}, {3, 2}, {}, distribution};
    GlobalArray<T, 2> storage(context, budget.GetAllocator(), spec);
    auto array = storage.Handle();
    static_assert(std::is_same_v<decltype(array), GlobalArrayView<T, 2>>);
    GenerateArray(context, array, [](const auto& index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    const auto protocols = context.Stats().protocol_calls;
    EXPECT_TRUE(array.IsBound());
    EXPECT_EQ(array.Size(), 35);
    EXPECT_EQ(array.Bytes(), 35 * sizeof(T));
    EXPECT_EQ(array.shape()[0], 7);
    EXPECT_EQ(context.Stats().protocol_calls, protocols);
    std::array<T, 12> values{};
    NDArray<T, 2> local(values, {4, 3}, {-3, 1}, 9);
    std::array<T, 2> scratch{};
    const std::array<std::size_t, 2> origin{1, 1};
    EXPECT_THROW(array.GetInto(origin, local, std::span<T>(scratch)),
                 ArrayError);
    EXPECT_THROW(array.Sync(), ArrayError);
    array.OpenRemoteAccess();
    EXPECT_THROW(array.OpenRemoteAccess(), ArrayError);
    const auto allocations = budget.Stats().allocations;
    if (context.Rank() == 0) {
      array.GetInto(origin, local, std::span<T>(scratch));
      for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          EXPECT_EQ(local.At({i, j}), DistributedTestValue<T>(i + 1, j + 1));
        }
      }
      EXPECT_THROW(array.GetInto(origin, local, std::span<T>{}), ArrayError);
      const std::array<std::size_t, 2> bad{5, 4};
      EXPECT_THROW(array.GetInto(bad, local, std::span<T>(scratch)),
                   ArrayError);
      std::fill(values.begin(), values.end(), DistributedTestValue<T>(2, 3));
      array.PutFrom(origin, local.Conjugate(), std::span<T>(scratch));
    }
    array.Sync();
    MapTiles(context, array,
             [&](const auto& start, const auto& view, WorkerContext&) {
               for (std::size_t i = 0; i < view.shape()[0]; ++i) {
                 for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                   const auto row = start[0] + i, column = start[1] + j;
                   const auto expected =
                       row >= 1 && row < 5 && column >= 1 && column < 4
                           ? ArrayConjugate(DistributedTestValue<T>(2, 3))
                           : DistributedTestValue<T>(row, column);
                   EXPECT_EQ(view.At({i, j}), expected);
                 }
               }
             });
    array.Sync();
    if (context.Rank() == context.Size() - 1) {
      array.Conjugate().GetInto(origin, local, std::span<T>(scratch));
      for (const auto value : values) {
        EXPECT_EQ(value, DistributedTestValue<T>(2, 3));
      }
      NDArray<T, 2> empty(std::span<T>{}, {0, 3});
      array.GetInto(origin, empty, std::span<T>{});
    }
    EXPECT_THROW(context.Execute(1,
                                 [&](std::size_t, WorkerContext&) {
                                   array.GetInto(origin, local,
                                                 std::span<T>(scratch));
                                 }),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    array.CloseRemoteAccess();
    EXPECT_THROW(array.GetInto(origin, local, std::span<T>(scratch)),
                 ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, ExplicitOneSidedRemoteAccessUsesLocalNDArray) {
  for (const auto distribution :
       {GlobalArrayDistribution::kBlock, GlobalArrayDistribution::kCyclic,
        GlobalArrayDistribution::kReplicated}) {
    CheckUnifiedRemoteAccess<float>(distribution);
    CheckUnifiedRemoteAccess<double>(distribution);
    CheckUnifiedRemoteAccess<std::complex<float>>(distribution);
    CheckUnifiedRemoteAccess<std::complex<double>>(distribution);
  }
}

TEST(GlobalArray, RemoteAccessSupportsEmptyRanksAndRejectsLocalPayloadAliases) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  {
    GlobalArray<double, 2> storage(context, SystemAllocator(),
                                   {{1, 1}, {1, 1}});
    const auto array = storage.Handle();
    Fill(context, array, 7.0);
    array.OpenRemoteAccess();
    const std::array<std::size_t, 2> origin{};
    std::array<double, 1> output{}, scratch{};
    NDArray<double, 2> local(output, {1, 1});
    if (context.Rank() == 0) {
      const auto lease = array.WriteLocalTile(0);
      EXPECT_THROW(
          array.GetInto(origin, lease.View(), std::span<double>(scratch)),
          ArrayError);
      EXPECT_THROW(array.GetInto(origin, local, lease.View().Storage()),
                   ArrayError);
    }
    if (context.Rank() == context.Size() - 1) {
      array.GetInto(origin, local, std::span<double>(scratch));
      EXPECT_EQ(output[0], 7.0);
      output[0] = 11;
      array.PutFrom(origin, local, std::span<double>(scratch));
    }
    array.Sync();
    EXPECT_EQ(Sum(context, array), 11.0);
    array.CloseRemoteAccess();
  }
  context.Close();
  runtime.Shutdown();
}

template <ModuleMemoryElement T>
static void CheckExternalArrayResources() {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const GlobalArraySpec<2> as{{7, 5}, {3, 2}}, bs{{5, 4}, {2, 2}},
        cs{{7, 4}, {3, 2}};
    const auto calls = context.Stats().protocol_calls;
    const auto qa = GlobalArray<T, 2>::Query(context, as);
    const auto qb = GlobalArray<T, 2>::Query(context, bs);
    const auto qc = GlobalArray<T, 2>::Query(context, cs);
    EXPECT_EQ(context.Stats().protocol_calls, calls);
    EXPECT_EQ(budget.Stats().allocations, 0);
    const auto payload_plan = ModuleMemoryPlan<3>::Prepare(std::array{
        ModuleMemorySlot::For<T>(qa.elements, 0, 2, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<T>(qb.elements, 0, 2, MemoryPurpose::kPersistent),
        ModuleMemorySlot::For<T>(qc.elements, 0, 2,
                                 MemoryPurpose::kPersistent)});
    auto payload = payload_plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(payload);
    ModuleResources payloads(payload_plan, payload.Value().Span());
    payloads.BeginPhaseForOverwrite(0);
    EXPECT_THROW(
        (GlobalArray<T, 2>(context, budget.GetAllocator(), as,
                           context.Rank() == 0 ? std::span<T>{}
                                               : payloads.template Get<T>(0))),
        ArrayError);
    alignas(kDefaultAlignment) std::array<T, 128> misaligned{};
    EXPECT_THROW((GlobalArray<T, 2>(context, budget.GetAllocator(), as,
                                    context.Rank() == 0
                                        ? std::span<T>(misaligned).subspan(1)
                                        : payloads.template Get<T>(0))),
                 ArrayError);
    GlobalArray<T, 2> a(context, budget.GetAllocator(), as,
                        payloads.template Get<T>(0));
    GlobalArray<T, 2> b(context, budget.GetAllocator(), bs,
                        payloads.template Get<T>(1));
    GlobalArray<T, 2> c(context, budget.GetAllocator(), cs,
                        payloads.template Get<T>(2));
    EXPECT_EQ(a.LocalBytes(), qa.bytes);
    const auto req = GlobalArrayGemmPlan<T, 2>::Query(
        context, a.Handle(), b.Handle(), c.Handle(), {2, 2, 2});
    const auto panel_plan = ModuleMemoryPlan<8>::Prepare(std::array{
        ModuleMemorySlot::For<T>(req.left, 0, 1, MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.right, 0, 1,
                                 MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.pairs == 2 ? req.left : 0, 0, 1,
                                 MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.pairs == 2 ? req.right : 0, 0, 1,
                                 MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.left, 1, 2, MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.right, 1, 2,
                                 MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.pairs == 2 ? req.left : 0, 1, 2,
                                 MemoryPurpose::kCommunication),
        ModuleMemorySlot::For<T>(req.pairs == 2 ? req.right : 0, 1, 2,
                                 MemoryPurpose::kCommunication)});
    auto panels = panel_plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(panels);
    ModuleResources workspace(panel_plan, panels.Value().Span());
    BudgetAllocator failing(SystemAllocator(), 0);
    Fill(context, a.Handle(), T{2});
    Fill(context, b.Handle(), T{3});
    Fill(context, c.Handle(), T{7});
    T expected{7};
    T* first_panel = nullptr;
    for (std::size_t phase = 0; phase < 2; ++phase) {
      workspace.BeginPhaseForOverwrite(phase);
      const auto base = 4 * phase;
      GlobalArrayGemmWorkspace<T> memory{workspace.template Get<T>(base),
                                         workspace.template Get<T>(base + 1),
                                         workspace.template Get<T>(base + 2),
                                         workspace.template Get<T>(base + 3)};
      if (phase == 0) {
        first_panel = memory.left.data();
      } else {
        EXPECT_EQ(memory.left.data(), first_panel);
      }
      auto bad = memory;
      bad.right = bad.left;
      EXPECT_THROW((GlobalArrayGemmPlan<T, 2>(context, failing.GetAllocator(),
                                              a.Handle(), b.Handle(),
                                              c.Handle(), bad, {2, 2, 2})),
                   ArrayError);
      bad = memory;
      if (context.Rank() == 0) {
        bad.left = {};
      }
      EXPECT_THROW((GlobalArrayGemmPlan<T, 2>(context, failing.GetAllocator(),
                                              a.Handle(), b.Handle(),
                                              c.Handle(), bad, {2, 2, 2})),
                   ArrayError);
      bad = memory;
      if (context.Rank() == 0) {
        bad.left = std::span<T>(misaligned).subspan(1, req.left);
      }
      EXPECT_THROW((GlobalArrayGemmPlan<T, 2>(context, failing.GetAllocator(),
                                              a.Handle(), b.Handle(),
                                              c.Handle(), bad, {2, 2, 2})),
                   ArrayError);
      EXPECT_THROW((GlobalArrayGemmPlan<T, 2>(
                       context, failing.GetAllocator(), a.Handle(), b.Handle(),
                       c.Handle(), memory, {2, 2, 2}, req.Bytes() - 1,
                       GlobalArrayGemmSchedule::kConcurrentOwners)),
                   ArrayError);
      if (context.Size() > 1) {
        bad = memory;
        if (context.Rank() == 0) {
          bad.staging_left = {};
          bad.staging_right = {};
        }
        EXPECT_THROW((GlobalArrayGemmPlan<T, 2>(
                         context, failing.GetAllocator(), a.Handle(),
                         b.Handle(), c.Handle(), bad, {2, 2, 2}, req.Bytes(),
                         GlobalArrayGemmSchedule::kConcurrentOwners)),
                     ArrayError);
        GlobalArrayGemmPlan<T, 2> fallback(context, failing.GetAllocator(),
                                           a.Handle(), b.Handle(), c.Handle(),
                                           bad, {2, 2, 2}, req.Bytes());
        EXPECT_EQ(fallback.Schedule(), GlobalArrayGemmSchedule::kStreaming);
        EXPECT_EQ(fallback.Stats().workspace_bytes, req.Bytes() / 2);
        fallback.Execute(T{}, T{1});
      }
      EXPECT_NEAR(std::abs(Sum(context, c.Handle()) - T{28} * expected), 0.0,
                  1e-11);
      {
        GlobalArrayGemmPlan<T, 2> gemm(context, failing.GetAllocator(),
                                       a.Handle(), b.Handle(), c.Handle(),
                                       memory, {2, 2, 2}, req.Bytes());
        EXPECT_EQ(gemm.Stats().workspace_bytes, req.Bytes());
        const auto allocations = budget.Stats().allocations;
        for (int repeat = 0; repeat < 3; ++repeat) {
          gemm.Execute(T{0.5}, T{0.25});
          expected = T{15} + T{0.25} * expected;
          EXPECT_NEAR(std::abs(Sum(context, c.Handle()) - T{28} * expected),
                      0.0, 1e-11);
        }
        EXPECT_EQ(budget.Stats().allocations, allocations);
        EXPECT_EQ(failing.Stats().allocations, 0);
      }
    }
    workspace.BeginPhase(2);
    payloads.BeginPhase(1);
    EXPECT_NEAR(std::abs(Sum(context, c.Handle()) - T{28} * expected), 0.0,
                1e-11);
    EXPECT_THROW(payloads.BeginPhase(0), ArrayError);
    a.Handle().OpenRemoteAccess();
    if (context.Rank() == context.Size() - 1) {
      std::array<T, 1> result{}, scratch{};
      a.Handle().GetInto(std::array<std::size_t, 2>{0, 0},
                         NDArray<T, 2>(result, {1, 1}), std::span<T>(scratch));
      EXPECT_EQ(result[0], T{2});
    }
    a.Handle().CloseRemoteAccess();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArray, ExternalPayloadAndPanelsComposeWithMonotonicModulePhases) {
  CheckExternalArrayResources<double>();
  CheckExternalArrayResources<std::complex<double>>();
}

TEST(GlobalArray,
     DistinctDistributedDescriptorsRejectOverlappingExternalPayloads) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  {
    alignas(kDefaultAlignment) std::array<double, 4> payload{};
    const GlobalArraySpec<2> spec{{2, 2}, {1, 1}};
    GlobalArray<double, 2> a(context, SystemAllocator(), spec,
                             std::span<double>(payload));
    GlobalArray<double, 2> b(context, SystemAllocator(), spec,
                             std::span<double>(payload));
    GlobalArray<double, 2> c(context, SystemAllocator(), spec);
    Fill(context, a.Handle(), 7.0);
    EXPECT_THROW(Copy(context, a.Handle(), b.Handle()), ArrayError);
    EXPECT_THROW(Axpy(context, a.Handle(), b.Handle(), 1.0), ArrayError);
    EXPECT_THROW(
        (GlobalArrayGemmPlan<double, 2>(context, SystemAllocator(), a.Handle(),
                                        c.Handle(), b.Handle())),
        ArrayError);
    EXPECT_EQ(Sum(context, a.Handle()), 28);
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
    GlobalArray<double, 2> moved(std::move(original));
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

TEST(GlobalArray, PartialSumRequiresExplicitBoundedFinalization) {
  using T = std::complex<double>;
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArraySpec<2> spec{{3, 5},
                            {2, 3},
                            {},
                            GlobalArrayDistribution::kReplicated,
                            GlobalArrayState::kPartialSum};
    auto invalid = spec;
    invalid.distribution = GlobalArrayDistribution::kBlock;
    EXPECT_THROW((GlobalArray<T, 2>(context, budget.GetAllocator(), invalid)),
                 ArrayError);
    GlobalArray<T, 2> partial(context, budget.GetAllocator(), spec);
    GenerateArray(context, partial.Handle(), [&](const auto& index) {
      return T(static_cast<double>((context.Rank() + 1) *
                                   (index[0] * 5 + index[1] + 1)),
               context.Rank() + 1);
    });
    EXPECT_THROW(Norm(context, partial.Handle()), ArrayError);
    EXPECT_THROW(Sum(context, partial.Handle()), ArrayError);
    EXPECT_THROW(partial.Handle().OpenRemoteAccess(), ArrayError);
    spec.state = GlobalArrayState::kComplete;
    const double ranks = context.Size();
    const double factor = ranks * (ranks + 1) / 2;
    for (const auto placement :
         {GlobalArrayDistribution::kBlock, GlobalArrayDistribution::kCyclic,
          GlobalArrayDistribution::kReplicated}) {
      spec.distribution = placement;
      GlobalArray<T, 2> complete(context, budget.GetAllocator(), spec);
      Fill(context, complete.Handle(), T{-7});
      EXPECT_THROW(Copy(context, partial.Handle(), complete.Handle()),
                   ArrayError);
      EXPECT_THROW(FinalizeSumInto(context, partial.Handle(), complete.Handle(),
                                   std::span<T>{}),
                   ArrayError);
      EXPECT_EQ(Sum(context, complete.Handle()), T(-105));
      std::array<T, 2> scratch{};
      {
        auto lease = partial.Handle().WriteLocalTile(0);
        EXPECT_THROW(FinalizeSumInto(
                         context, partial.Handle(), complete.Handle(),
                         context.Rank() == 0 ? lease.View().Storage().first(1)
                                             : std::span<T>(scratch)),
                     ArrayError);
      }
      EXPECT_EQ(Sum(context, complete.Handle()), T(-105));
      const auto allocations = budget.Stats().allocations;
      FinalizeSumInto(context, partial.Handle().Conjugate(), complete.Handle(),
                      std::span(scratch));
      MapTiles(context, complete.Handle().AsConst(),
               [&](const auto& origin, const auto& tile, WorkerContext&) {
                 for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
                   for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
                     EXPECT_EQ(
                         tile.At({i, j}),
                         T(factor * ((origin[0] + i) * 5 + origin[1] + j + 1),
                           -factor));
                   }
                 }
               });
      EXPECT_EQ(budget.Stats().allocations, allocations);
      if (placement == GlobalArrayDistribution::kReplicated) {
        EXPECT_THROW(complete.Handle().WriteLocalTile(0), ArrayError);
        GenerateArray(context, complete.Handle(),
                      [&](const auto&) { return T(context.Rank() + 1); });
        MapTiles(context, complete.Handle().AsConst(),
                 [](const auto&, const auto& tile, WorkerContext&) {
                   for (const auto value : tile.Storage()) {
                     EXPECT_EQ(value, T{1});
                   }
                 });
        EXPECT_EQ(Sum(context, complete.Handle()), T{15});
      }
    }
    spec.shape = {0, 5};
    spec.state = GlobalArrayState::kPartialSum;
    spec.distribution = GlobalArrayDistribution::kReplicated;
    GlobalArray<T, 2> empty_partial(context, budget.GetAllocator(), spec);
    spec.state = GlobalArrayState::kComplete;
    spec.distribution = GlobalArrayDistribution::kCyclic;
    GlobalArray<T, 2> empty_complete(context, budget.GetAllocator(), spec);
    FinalizeSumInto(context, empty_partial.Handle(), empty_complete.Handle(),
                    std::span<T>{});
    EXPECT_EQ(Norm(context, empty_complete.Handle()), 0);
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
