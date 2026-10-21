#if defined(AUTOQC_TEST_DISTRIBUTED)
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

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
#if defined(AUTOQC_USE_MPI)
inline constexpr bool kDistributedTestMpi = true;
#else
inline constexpr bool kDistributedTestMpi = false;
#endif
static ExecutionPolicy DistributedTestPolicy() {
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 2;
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
static void GenerateArray(ExecutionContext& context, NDArray<T, rank> tensor,
                          F&& function) {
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

TEST(NDArrayDistributed, OwnerOnlyNonuniformTilesAndPureHandleCopies) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const std::array<std::size_t, 4> rows{0, 1, 4, 7};
    const std::array<std::size_t, 4> columns{0, 2, 3, 5};
    NDArraySpec<2> spec{
        {7, 5}, {}, {rows, columns}, NDArrayDistribution::kBlock};
    NDArrayStorage<double, 2> storage(context, budget.GetAllocator(), spec);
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
        EXPECT_EQ(lease.View().Size(), ArrayProduct(storage.TileShape(i)));
      } else {
        EXPECT_THROW(tensor.LocalTile(i), ArrayError);
      }
    }
    EXPECT_EQ(owned, storage.LocalTileCount());
    EXPECT_THROW(context.Close(), ArrayError);
    EXPECT_THROW(storage.IsLocal(storage.TileCount()), ArrayError);
    EXPECT_GT(storage.MetadataBytes(), sizeof(storage));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(NDArrayDistributed, EmptyRanksReplicatedIsExplicitAndNormIsStable) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  {
    NDArrayStorage<double, 2> a(context, SystemAllocator(), {{1, 1}, {1, 1}});
    Fill(context, a.Handle(), 3e200);
    EXPECT_DOUBLE_EQ(Norm(context, a.Handle()), 3e200);
    if (context.Rank() != 0) {
      EXPECT_EQ(a.LocalTileCount(), 0);
      EXPECT_EQ(a.LocalBytes(), 0);
    }
    NDArraySpec<2> replicated{
        {2, 3}, {1, 2}, {}, NDArrayDistribution::kReplicated};
    NDArrayStorage<double, 2> r(context, SystemAllocator(), replicated);
    Fill(context, r.Handle(), 2.0);
    EXPECT_EQ(r.LocalBytes(), 6 * sizeof(double));
    EXPECT_EQ(Sum(context, r.Handle()), 12);
    EXPECT_NEAR(Norm(context, r.Handle()), std::sqrt(24.0), 1e-14);
    Fill(context, a.Handle(), std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(std::isnan(Norm(context, a.Handle())));
    NDArrayStorage<double, 2> empty(context, SystemAllocator(),
                                    {{0, 5}, {2, 2}});
    Fill(context, empty.Handle(), 1.0);
    EXPECT_EQ(Sum(context, empty.Handle()), 0);
    EXPECT_EQ(Norm(context, empty.Handle()), 0);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(NDArrayDistributed, CopyConjugationAxpyAndCopySpecialValues) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  using T = std::complex<double>;
  {
    NDArrayStorage<T, 2> a(context, SystemAllocator(), {{3, 5}, {2, 2}});
    NDArrayStorage<T, 2> b(context, SystemAllocator(), {{3, 5}, {2, 2}});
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
    NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kStreaming,
    NDArrayDistribution distribution = NDArrayDistribution::kCyclic) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    NDArrayStorage<T, 2> a(context, budget.GetAllocator(), {{7, 5}, {3, 2}});
    NDArrayStorage<T, 2> b(context, budget.GetAllocator(), {{5, 11}, {2, 4}});
    NDArraySpec<2> output_spec{{7, 11}, {3, 4}};
    output_spec.distribution = distribution;
    NDArrayStorage<T, 2> c(context, budget.GetAllocator(), output_spec);
    GenerateArray(context, a.Handle(), [](const auto& index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    GenerateArray(context, b.Handle(), [](const auto& index) {
      return DistributedTestValue<T>(index[1], index[0] + 2);
    });
    NDArrayGemmPlan<T, 2> gemm(context, budget.GetAllocator(),
                               a.Handle().Conjugate(), b.Handle(), c.Handle(),
                               {3, 3, 2}, kMaxAllocation, schedule);
    const std::size_t copies =
        schedule == NDArrayGemmSchedule::kConcurrentOwners && context.Size() > 1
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
    if (schedule == NDArrayGemmSchedule::kConcurrentOwners) {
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
    EXPECT_EQ(context.Stats().max_threads_observed, 2);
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
TEST(NDArrayDistributed, SameHighLevelRemoteGemmRealAndComplexAcrossAllModes) {
  CheckRemoteGemm<float>();
  CheckRemoteGemm<double>();
  CheckRemoteGemm<std::complex<float>>();
  CheckRemoteGemm<std::complex<double>>();
}

TEST(NDArrayDistributed,
     ConcurrentOwnersUseBoundedPanelsForCyclicAndBlockOutputs) {
  for (auto distribution :
       {NDArrayDistribution::kCyclic, NDArrayDistribution::kBlock}) {
    CheckRemoteGemm<float>(NDArrayGemmSchedule::kConcurrentOwners,
                           distribution);
    CheckRemoteGemm<double>(NDArrayGemmSchedule::kConcurrentOwners,
                            distribution);
    CheckRemoteGemm<std::complex<float>>(NDArrayGemmSchedule::kConcurrentOwners,
                                         distribution);
    CheckRemoteGemm<std::complex<double>>(
        NDArrayGemmSchedule::kConcurrentOwners, distribution);
  }
}

TEST(NDArrayDistributed,
     OwnerScheduleAdmissionCoordinatesBudgetsAndEmptyRanks) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  {
    NDArrayStorage<double, 2> a(context, SystemAllocator(), {{2, 3}, {2, 3}});
    NDArrayStorage<double, 2> b(context, SystemAllocator(), {{3, 2}, {3, 2}});
    NDArrayStorage<double, 2> c(context, SystemAllocator(), {{2, 2}, {2, 2}});
    Fill(context, a.Handle(), 2.0);
    Fill(context, b.Handle(), 3.0);
    constexpr std::size_t kPairBytes = (2 * 3 + 3 * 2) * sizeof(double);
    const auto limit =
        context.Rank() == context.Size() - 1 ? kPairBytes : 2 * kPairBytes;
    NDArrayGemmPlan<double, 2> reference(context, SystemAllocator(), a.Handle(),
                                         b.Handle(), c.Handle(), {2, 2, 3},
                                         limit);
    EXPECT_EQ(reference.Schedule(), NDArrayGemmSchedule::kStreaming);
    EXPECT_EQ(reference.Stats().workspace_bytes, kPairBytes);
    reference.Execute();
    EXPECT_DOUBLE_EQ(Sum(context, c.Handle()), 72);
    NDArrayGemmPlan<double, 2> concurrent(
        context, SystemAllocator(), a.Handle(), b.Handle(), c.Handle(),
        {2, 2, 3}, 2 * kPairBytes, NDArrayGemmSchedule::kConcurrentOwners);
    concurrent.Execute();
    EXPECT_DOUBLE_EQ(Sum(context, c.Handle()), 72);
    EXPECT_EQ(concurrent.Stats().max_active_owners, 1);
    EXPECT_EQ(concurrent.Stats().local_panels, context.Rank() == 0 ? 1 : 0);
    if (context.Size() > 1) {
      EXPECT_THROW(
          (NDArrayGemmPlan<double, 2>(context, SystemAllocator(), a.Handle(),
                                      b.Handle(), c.Handle(), {2, 2, 3}, limit,
                                      NDArrayGemmSchedule::kConcurrentOwners)),
          ArrayError);
      const auto schedule = context.Rank() == 0
                                ? NDArrayGemmSchedule::kStreaming
                                : NDArrayGemmSchedule::kConcurrentOwners;
      EXPECT_THROW((NDArrayGemmPlan<double, 2>(
                       context, SystemAllocator(), a.Handle(), b.Handle(),
                       c.Handle(), {2, 2, 3}, 2 * kPairBytes, schedule)),
                   ArrayError);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(NDArrayDistributed, FourDimensionalComplexContractionAndConjugation) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  {
    NDArrayStorage<T, 4> a(context, budget.GetAllocator(),
                           {{3, 2, 5, 3}, {2, 1, 2, 2}});
    NDArrayStorage<T, 4> b(context, budget.GetAllocator(),
                           {{5, 3, 2, 3}, {2, 2, 1, 2}});
    NDArrayStorage<T, 4> c(context, budget.GetAllocator(),
                           {{3, 2, 2, 3}, {2, 1, 1, 2}});
    const auto av = [](const auto& p) {
      return DistributedTestValue<T>(p[0] * 2 + p[1], p[2] * 3 + p[3]);
    };
    const auto bv = [](const auto& p) {
      return DistributedTestValue<T>(p[2] * 3 + p[3], p[0] * 3 + p[1] + 1);
    };
    GenerateArray(context, a.Handle(), av);
    GenerateArray(context, b.Handle(), bv);
    NDArrayGemmPlan<T, 4> plan(context, budget.GetAllocator(), a.Handle(),
                               b.Handle().Conjugate(), c.Handle(), {3, 2, 3});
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

TEST(NDArrayDistributed, SequentialPhasePlanAndZeroReduction) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    NDArrayStorage<double, 2> a(context, budget.GetAllocator(),
                                {{3, 0}, {2, 1}});
    NDArrayStorage<double, 2> b(context, budget.GetAllocator(),
                                {{0, 5}, {1, 2}});
    NDArrayStorage<double, 2> c(context, budget.GetAllocator(),
                                {{3, 5}, {2, 2}});
    NDArrayStorage<double, 2> d(context, budget.GetAllocator(),
                                {{3, 5}, {2, 2}});
    NDArrayGemmPlan<double, 2> gemm(context, budget.GetAllocator(), a.Handle(),
                                    b.Handle(), c.Handle());
    EXPECT_EQ(gemm.Stats().workspace_bytes, 0);
    using Step = NDArrayPhase<double, 2>;
    PhasePlan<double, 2, 4> phases(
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

TEST(NDArrayDistributed,
     CollectivePreparationFailureAndLayoutMismatchPreserveOutputs) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator failing(SystemAllocator(),
                          context.Rank() == 0 ? 0 : kMaxAllocation);
  EXPECT_THROW((NDArrayStorage<double, 2>(context, failing.GetAllocator(),
                                          {{3, 5}, {2, 2}})),
               ArrayError);
  EXPECT_EQ(failing.Stats().live_bytes, 0);
  {
    NDArrayStorage<double, 2> a(context, SystemAllocator(), {{3, 5}, {2, 2}});
    NDArrayStorage<double, 2> b(context, SystemAllocator(), {{5, 3}, {2, 2}});
    NDArrayStorage<double, 2> c(context, SystemAllocator(), {{3, 3}, {2, 2}});
    Fill(context, c.Handle(), 7.0);
    EXPECT_THROW(
        (NDArrayGemmPlan<double, 2>(context, SystemAllocator(), a.Handle(),
                                    b.Handle(), c.Handle(), {2, 2, 2}, 1)),
        ArrayError);
    EXPECT_EQ(Sum(context, c.Handle()), 63);
    EXPECT_THROW(Copy(context, a.Handle(), c.Handle()), ArrayError);
    EXPECT_EQ(Sum(context, c.Handle()), 63);
    if (context.Size() > 1) {
      NDArraySpec<2> inconsistent{{3, context.Rank() == 0 ? 5U : 6U}, {2, 2}};
      EXPECT_THROW(
          (NDArrayStorage<double, 2>(context, SystemAllocator(), inconsistent)),
          ArrayError);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(NDArrayDistributed, ExplicitSubgroupsAndLegacySerialContextRejection) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime);
  {
    auto duplicate = context.Duplicate();
    auto group = duplicate.Split(context.Rank() % 2, -context.Rank());
    EXPECT_EQ(group.Sum(1.0), static_cast<double>(group.Size()));
    {
      NDArrayStorage<double, 2> tensor(group, SystemAllocator(),
                                       {{2, 3}, {1, 2}});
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

TEST(NDArrayDistributed,
     FrozenGemmStillChecksPlanAndScalarsBeforeUpdatingOutputs) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime);
  {
    NDArrayStorage<std::complex<double>, 2> a(context, SystemAllocator(),
                                              {{2, 2}, {1, 1}});
    NDArrayStorage<std::complex<double>, 2> b(context, SystemAllocator(),
                                              {{2, 2}, {1, 1}});
    NDArrayStorage<std::complex<double>, 2> c(context, SystemAllocator(),
                                              {{2, 2}, {1, 1}});
    Fill(context, a.Handle(), std::complex<double>{1, 0});
    Fill(context, b.Handle(), std::complex<double>{2, 0});
    Fill(context, c.Handle(), std::complex<double>{7, 0});
    NDArrayGemmPlan<std::complex<double>, 2> first(
        context, SystemAllocator(), a.Handle(), b.Handle(), c.Handle());
    NDArrayGemmPlan<std::complex<double>, 2> second(context, SystemAllocator(),
                                                    a.Handle().Conjugate(),
                                                    b.Handle(), c.Handle());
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
static void CheckUnifiedRemoteAccess(NDArrayDistribution distribution) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const NDArraySpec<2> spec{{7, 5}, {3, 2}, {}, distribution};
    NDArrayStorage<T, 2> storage(context, budget.GetAllocator(), spec);
    auto array = storage.Handle();
    static_assert(std::is_same_v<decltype(array), NDArray<T, 2>>);
    GenerateArray(context, array, [](const auto& index) {
      return DistributedTestValue<T>(index[0], index[1]);
    });
    const auto protocols = context.Stats().protocol_calls;
    EXPECT_TRUE(array.IsDistributed());
    EXPECT_EQ(array.Size(), 35);
    EXPECT_EQ(array.Bytes(), 35 * sizeof(T));
    EXPECT_EQ(array.shape()[0], 7);
    EXPECT_FALSE(array.IsContiguous());
    EXPECT_THROW(array.data(), ArrayError);
    EXPECT_THROW(array.At({0, 0}), ArrayError);
    EXPECT_THROW(array.strides(), ArrayError);
    EXPECT_THROW(array.AsDynamic(), ArrayError);
    EXPECT_THROW(array.TransposeView({1, 0}), ArrayError);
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

TEST(NDArrayDistributed, OneNDArrayTypeProvidesExplicitOneSidedRemoteAccess) {
  for (const auto distribution :
       {NDArrayDistribution::kBlock, NDArrayDistribution::kCyclic,
        NDArrayDistribution::kReplicated}) {
    CheckUnifiedRemoteAccess<float>(distribution);
    CheckUnifiedRemoteAccess<double>(distribution);
    CheckUnifiedRemoteAccess<std::complex<float>>(distribution);
    CheckUnifiedRemoteAccess<std::complex<double>>(distribution);
  }
}

TEST(NDArrayDistributed,
     RemoteAccessSupportsEmptyRanksAndRejectsLocalPayloadAliases) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime);
  {
    NDArrayStorage<double, 2> storage(context, SystemAllocator(),
                                      {{1, 1}, {1, 1}});
    const auto array = storage.Handle();
    Fill(context, array, 7.0);
    array.OpenRemoteAccess();
    const std::array<std::size_t, 2> origin{};
    std::array<double, 1> output{}, scratch{};
    NDArray<double, 2> local(output, {1, 1});
    if (context.Rank() == 0) {
      const auto lease = array.LocalTile(0);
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
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime, DistributedTestPolicy());
  BudgetAllocator budget(SystemAllocator());
  {
    const NDArraySpec<2> as{{7, 5}, {3, 2}}, bs{{5, 4}, {2, 2}},
        cs{{7, 4}, {3, 2}};
    const auto calls = context.Stats().protocol_calls;
    const auto qa = NDArrayStorage<T, 2>::Query(context, as);
    const auto qb = NDArrayStorage<T, 2>::Query(context, bs);
    const auto qc = NDArrayStorage<T, 2>::Query(context, cs);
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
    EXPECT_THROW((NDArrayStorage<T, 2>(context, budget.GetAllocator(), as,
                                       context.Rank() == 0
                                           ? std::span<T>{}
                                           : payloads.template Get<T>(0))),
                 ArrayError);
    alignas(kDefaultAlignment) std::array<T, 128> misaligned{};
    EXPECT_THROW((NDArrayStorage<T, 2>(context, budget.GetAllocator(), as,
                                       context.Rank() == 0
                                           ? std::span<T>(misaligned).subspan(1)
                                           : payloads.template Get<T>(0))),
                 ArrayError);
    NDArrayStorage<T, 2> a(context, budget.GetAllocator(), as,
                           payloads.template Get<T>(0));
    NDArrayStorage<T, 2> b(context, budget.GetAllocator(), bs,
                           payloads.template Get<T>(1));
    NDArrayStorage<T, 2> c(context, budget.GetAllocator(), cs,
                           payloads.template Get<T>(2));
    EXPECT_EQ(a.LocalBytes(), qa.bytes);
    const auto req = NDArrayGemmPlan<T, 2>::Query(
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
      NDArrayGemmWorkspace<T> memory{workspace.template Get<T>(base),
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
      EXPECT_THROW(
          (NDArrayGemmPlan<T, 2>(context, failing.GetAllocator(), a.Handle(),
                                 b.Handle(), c.Handle(), bad, {2, 2, 2})),
          ArrayError);
      bad = memory;
      if (context.Rank() == 0) {
        bad.left = {};
      }
      EXPECT_THROW(
          (NDArrayGemmPlan<T, 2>(context, failing.GetAllocator(), a.Handle(),
                                 b.Handle(), c.Handle(), bad, {2, 2, 2})),
          ArrayError);
      bad = memory;
      if (context.Rank() == 0) {
        bad.left = std::span<T>(misaligned).subspan(1, req.left);
      }
      EXPECT_THROW(
          (NDArrayGemmPlan<T, 2>(context, failing.GetAllocator(), a.Handle(),
                                 b.Handle(), c.Handle(), bad, {2, 2, 2})),
          ArrayError);
      EXPECT_THROW((NDArrayGemmPlan<T, 2>(
                       context, failing.GetAllocator(), a.Handle(), b.Handle(),
                       c.Handle(), memory, {2, 2, 2}, req.Bytes() - 1,
                       NDArrayGemmSchedule::kConcurrentOwners)),
                   ArrayError);
      if (context.Size() > 1) {
        bad = memory;
        if (context.Rank() == 0) {
          bad.staging_left = {};
          bad.staging_right = {};
        }
        EXPECT_THROW((NDArrayGemmPlan<T, 2>(
                         context, failing.GetAllocator(), a.Handle(),
                         b.Handle(), c.Handle(), bad, {2, 2, 2}, req.Bytes(),
                         NDArrayGemmSchedule::kConcurrentOwners)),
                     ArrayError);
        NDArrayGemmPlan<T, 2> fallback(context, failing.GetAllocator(),
                                       a.Handle(), b.Handle(), c.Handle(), bad,
                                       {2, 2, 2}, req.Bytes());
        EXPECT_EQ(fallback.Schedule(), NDArrayGemmSchedule::kStreaming);
        EXPECT_EQ(fallback.Stats().workspace_bytes, req.Bytes() / 2);
        fallback.Execute(T{}, T{1});
      }
      EXPECT_NEAR(std::abs(Sum(context, c.Handle()) - T{28} * expected), 0.0,
                  1e-11);
      {
        NDArrayGemmPlan<T, 2> gemm(context, failing.GetAllocator(), a.Handle(),
                                   b.Handle(), c.Handle(), memory, {2, 2, 2},
                                   req.Bytes());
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

TEST(NDArrayDistributed,
     ExternalPayloadAndPanelsComposeWithMonotonicModulePhases) {
  CheckExternalArrayResources<double>();
  CheckExternalArrayResources<std::complex<double>>();
}

TEST(NDArrayDistributed,
     DistinctDistributedDescriptorsRejectOverlappingExternalPayloads) {
  Runtime runtime(kDistributedTestMpi);
  ExecutionContext context(runtime);
  {
    alignas(kDefaultAlignment) std::array<double, 4> payload{};
    const NDArraySpec<2> spec{{2, 2}, {1, 1}};
    NDArrayStorage<double, 2> a(context, SystemAllocator(), spec,
                                std::span<double>(payload));
    NDArrayStorage<double, 2> b(context, SystemAllocator(), spec,
                                std::span<double>(payload));
    NDArrayStorage<double, 2> c(context, SystemAllocator(), spec);
    Fill(context, a.Handle(), 7.0);
    EXPECT_THROW(Copy(context, a.Handle(), b.Handle()), ArrayError);
    EXPECT_THROW(Axpy(context, a.Handle(), b.Handle(), 1.0), ArrayError);
    EXPECT_THROW(
        (NDArrayGemmPlan<double, 2>(context, SystemAllocator(), a.Handle(),
                                    c.Handle(), b.Handle())),
        ArrayError);
    EXPECT_EQ(Sum(context, a.Handle()), 28);
  }
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::kDistributedTestMpi, &argc, &argv);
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

#elif defined(AUTOQC_TEST_MPI)
#include <span>

#include "utils/allocator.hpp"
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <thread>

#include <gtest/gtest.h>

#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
template <class T>
T MpiTestValue(double x, double y = 0) {
  if constexpr (std::is_arithmetic_v<T>) {
    return T(x);
  } else {
    return T(ArrayReal<T>(x), ArrayReal<T>(y));
  }
}
template <class T>
void CheckCollectives() {
  MpiArrayContext context(MPI_COMM_WORLD);
  BudgetAllocator budget(SystemAllocator());
  {
    auto memory = Buffer<T>::Create(budget.GetAllocator(), 6);
    context.Require(bool(memory));
    auto scratch = memory.Value().Span();
    std::array<T, 16> raw{}, result{};
    const bool odd = context.Rank() % 2;
    NDArray<T, 2> a(raw, {2, 3},
                    odd ? std::array<std::ptrdiff_t, 2>{1, 4}
                        : std::array<std::ptrdiff_t, 2>{6, -1},
                    odd ? 0 : 2);
    NDArray<T, 2> out(result, {2, 3}, {1, 4});
    const int root = context.Size() - 1;
    for (std::size_t i = 0; i < 6; ++i) {
      a.data()[a.LinearOffset(i)] = MpiTestValue<T>(i + context.Rank(), 2 * i);
    }
    const auto allocations = budget.Stats().allocations;
    MpiBroadcastInto(context, a, scratch, root);
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_EQ(a.Read(a.LinearOffset(i)), MpiTestValue<T>(i + root, 2 * i));
    }
    for (std::size_t i = 0; i < 6; ++i) {
      a.data()[a.LinearOffset(i)] += T(context.Rank());
    }
    MpiAllreduceSumInto(context, a.Conjugate(), out, scratch);
    const double ranks = context.Size();
    const double rank_sum = ranks * (ranks - 1) / 2;
    for (std::size_t i = 0; i < 6; ++i) {
      const T expected =
          MpiTestValue<T>(ranks * (static_cast<double>(i) + root) + rank_sum,
                          -2 * static_cast<double>(i) * ranks);
      EXPECT_EQ(out.Read(out.LinearOffset(i)), expected);
    }
    // In-place sum is safe because each rank packs before committing output.
    MpiAllreduceSumInto(context, out.AsConst(), out, scratch);
    EXPECT_EQ(out.At({0, 0}), T(ranks * (ranks * root + rank_sum)));
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(NDArrayMpi, FloatAndComplexCollectivesRespectLogicalLayout) {
  CheckCollectives<float>();
  CheckCollectives<double>();
  CheckCollectives<std::complex<float>>();
  CheckCollectives<std::complex<double>>();
}
TEST(NDArrayMpi, ValidationFailureOnOneRankPreservesEveryOutput) {
  MpiArrayContext context(MPI_COMM_WORLD);
  std::array<double, 6> data{1, 2, 3, 4, 5, 6}, scratch{};
  const auto original = data;
  NDArray<double, 2> a(data, {2, 3});
  auto work = std::span(scratch);
  EXPECT_THROW(
      MpiBroadcastInto(context, a, work.first(context.Rank() == 0 ? 5 : 6), 0),
      ArrayError);
  EXPECT_EQ(data, original);
  EXPECT_THROW(MpiAllreduceSumInto(
                   context, a, a, context.Rank() == 0 ? std::span(data) : work),
               ArrayError);
  EXPECT_EQ(data, original);
  EXPECT_THROW(context.Require(context.Rank() != 0), ArrayError);
  EXPECT_THROW(MpiBroadcastInto(context, a, work, context.Rank() == 0 ? -1 : 0),
               ArrayError);
  EXPECT_THROW(MpiBroadcastInto(context, a, work,
                                context.Rank() == 0 ? context.Size() : 0),
               ArrayError);
  NDArray<double, 2> overlap(data, {2, 3},
                             context.Rank() == 0
                                 ? std::array<std::ptrdiff_t, 2>{0, 1}
                                 : std::array<std::ptrdiff_t, 2>{3, 1});
  EXPECT_THROW(MpiAllreduceSumInto(context, a, overlap, work), ArrayError);
  EXPECT_EQ(data, original);
}
TEST(NDArrayMpi, MismatchedShapeTypeRootAndOperationFailCollectively) {
  MpiArrayContext context(MPI_COMM_WORLD);
  if (context.Size() == 1) {
    GTEST_SKIP();
  }
  std::array<double, 6> data{1, 2, 3, 4, 5, 6}, scratch{};
  const auto original = data;
  const auto shape = context.Rank() == 0 ? std::array<std::size_t, 2>{2, 3}
                                         : std::array<std::size_t, 2>{3, 2};
  NDArray<double, 2> a(data, shape);
  auto work = std::span(scratch);
  EXPECT_THROW(MpiBroadcastInto(context, a, work, 0), ArrayError);
  NDArray<double, 2> b(data, {2, 3});
  EXPECT_THROW(MpiBroadcastInto(context, b, work, context.Rank()), ArrayError);
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiBroadcastInto(context, b, work, 0), ArrayError);
  } else {
    EXPECT_THROW(MpiAllreduceSumInto(context, b, b, work), ArrayError);
  }
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiAllreduceSumInto(context, b, b, work), ArrayError);
  } else {
    std::array<float, 6> floats{}, temp{};
    NDArray<float, 2> c(floats, {2, 3});
    EXPECT_THROW(MpiAllreduceSumInto(context, c, c, std::span(temp)),
                 ArrayError);
  }
  // Different ranks must reject before entering a different number of shape
  // checks.
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiBroadcastInto(context, b, work, 0), ArrayError);
  } else {
    NDArray<double, 1> c(data, {6});
    EXPECT_THROW(MpiBroadcastInto(context, c, work, 0), ArrayError);
  }
  EXPECT_EQ(data, original);
  // A failed preflight must leave the communicator usable for the next
  // operation.
  MpiBroadcastInto(context, b, work, 0);
  EXPECT_EQ(data, original);
}
TEST(NDArrayMpi, SubcommunicatorScalarAndEmptyArrays) {
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm group = MPI_COMM_NULL;
  MpiArrayContext::Check(
      MPI_Comm_split(MPI_COMM_WORLD, world_rank % 2, -world_rank, &group));
  {
    MpiArrayContext context(group);
    double value = context.Rank() + 1, scratch = 0;
    NDArray<double, 0> scalar(std::span(&value, 1), {});
    MpiAllreduceSumInto(context, scalar, scalar, std::span(&scratch, 1));
    EXPECT_EQ(value, context.Size() * (context.Size() + 1) / 2);
    value = context.Rank();
    MpiBroadcastInto(context, scalar, std::span(&scratch, 1),
                     context.Size() - 1);
    EXPECT_EQ(value, context.Size() - 1);
    NDArray<double, 2> empty({}, {0, 3});
    MpiBroadcastInto(context, empty, std::span<double>{}, 0);
    MpiAllreduceSumInto(context, empty, empty, std::span<double>{});
  }
  MpiArrayContext::Check(MPI_Comm_free(&group));
  EXPECT_EQ(ArrayMpiCount(std::size_t(std::numeric_limits<int>::max()) + 1),
            std::numeric_limits<int>::max());
  EXPECT_EQ(ArrayMpiCount(0), 0);
}
TEST(NDArrayMpi, DynamicMetadataAcrossShapeChunks) {
  MpiArrayContext context(MPI_COMM_WORLD);
  std::array<std::size_t, 65> shape{};
  std::array<std::ptrdiff_t, 65> strides{};
  shape.fill(1);
  shape[0] = 0;
  ContiguousStrides(shape, strides);
  NDArray<double> empty({}, shape, strides);
  MpiBroadcastInto(context, empty, std::span<double>{}, 0);
  if (context.Size() > 1) {
    shape.back() = context.Rank() == 0 ? 2 : 1;
    ContiguousStrides(shape, strides);
    NDArray<double> mismatch({}, shape, strides);
    EXPECT_THROW(MpiBroadcastInto(context, mismatch, std::span<double>{}, 0),
                 ArrayError);
  }
}
TEST(NDArrayMpi, WorkerRejectsBeforeCallingMpi) {
  MpiArrayContext context(MPI_COMM_WORLD);
  bool rejected = false;
  std::jthread worker([&] {
    try {
      context.Require(true);
    } catch (const ArrayError& error) {
      rejected = error.Code() == ArrayErrorCode::kThread;
    }
  });
  worker.join();
  EXPECT_TRUE(rejected);
  context.Require(rejected);
}
template <class T>
void CheckDistributedContraction() {
  MpiArrayContext context(MPI_COMM_WORLD);
  // K=3 gives uneven partitions and an empty rank in the four-rank run.
  const std::size_t begin = 3 * context.Rank() / context.Size();
  const std::size_t end = 3 * (context.Rank() + 1) / context.Size();
  std::array<T, 48> av{}, bv{};
  NDArray<T, 2> a(av, {16, end - begin}), b(bv, {end - begin, 16});
  for (std::size_t i = 0; i < 16; ++i) {
    for (std::size_t k = begin; k < end; ++k) {
      a.At({i, k - begin}) =
          MpiTestValue<T>(i + k + 1, .25 * static_cast<double>(k));
      b.At({k - begin, i}) =
          MpiTestValue<T>(static_cast<int>(i) - static_cast<int>(k), -.5);
    }
  }
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  {
    EinsumPlan<T> plan(budget.GetAllocator(), "ik,kj->ij", inputs);
    std::array<std::array<T, 256>, 2> results{};
    std::array<std::array<T, 2048>, 2> scratch{};
    std::array<int, 2> workers{};
    context.Require(plan.WorkspaceElements() <= scratch[0].size());
    const auto allocations = budget.Stats().allocations;
#ifdef _OPENMP
#pragma omp parallel for num_threads(2)
#endif
    for (int replica = 0; replica < 2; ++replica) {
      plan.Execute(inputs, NDArray<T, 2>(results[replica], {16, 16}),
                   scratch[replica]);
#ifdef _OPENMP
      workers[replica] = omp_get_thread_num();
#endif
    }
#ifdef _OPENMP
    EXPECT_NE(workers[0], workers[1]);
#else
    EXPECT_EQ(workers[0], workers[1]);
#endif
    EXPECT_EQ(results[0], results[1]);
    NDArray<T, 2> result(results[0], {16, 16});
    MpiAllreduceSumInto(context, result, result, std::span(scratch[0]));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < 16; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        T expected{};
        for (std::size_t k = 0; k < 3; ++k) {
          expected +=
              MpiTestValue<T>(i + k + 1, .25 * static_cast<double>(k)) *
              MpiTestValue<T>(static_cast<int>(j) - static_cast<int>(k), -.5);
        }
        EXPECT_LT(std::abs(result.At({i, j}) - expected), 1e-11);
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(NDArrayMpi, RealAndComplexEinsumWithOpenMpAndEmptyRanks) {
  CheckDistributedContraction<double>();
  CheckDistributedContraction<std::complex<double>>();
}
}  // namespace autoqc

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) !=
      MPI_SUCCESS) {
    return 2;
  }
  if (provided < MPI_THREAD_FUNNELED) {
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int local = 1, global = 1;
  try {
    local = RUN_ALL_TESTS();
  } catch (...) {
    MPI_Abort(MPI_COMM_WORLD, 3);
    return 3;
  }
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global;
}

#else
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <new>
#include <span>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ndarray.hpp"

#if ((defined(AUTOQC_USE_MKL)))
#include <mkl_service.h>
#endif

// ndarray
namespace autoqc {
using Matrix = NDArray<double, 2>;
using Complex = std::complex<double>;
static_assert(std::is_constructible_v<NDArray<const double, 2>, Matrix>);
static_assert(!std::is_convertible_v<Matrix, NDArray<const double, 2>>);
static_assert(!std::is_constructible_v<Matrix, NDArray<const double, 2>>);

TEST(NDArray, StaticMetadataCopiesAndDynamicMetadataBorrows) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix original(data, {2, 3});
  auto copy = original;
  EXPECT_NE(original.shape().data(), copy.shape().data());
  EXPECT_EQ(original.data(), copy.data());
  copy.At({1, 2}) = 7;
  EXPECT_EQ(original.At({1, 2}), 7);
  const auto borrowed = original.AsDynamic();
  EXPECT_EQ(borrowed.shape().data(), original.shape().data());
  const auto readonly = original.AsConst();
  static_assert(std::is_same_v<decltype(readonly.data()), const double*>);
  EXPECT_EQ(readonly.At({1, 2}), 7);
  const NDArray<const double, 2> explicit_readonly(original);
  EXPECT_EQ(explicit_readonly.data(), original.data());
  EXPECT_EQ(explicit_readonly.At({1, 2}), 7);
}

TEST(NDArray, ColumnMajorAndPaddedRows) {
  std::array<double, 10> data{};
  Matrix padded(data, {2, 3}, {5, 1});
  EXPECT_FALSE(padded.IsContiguous());
  EXPECT_TRUE(padded.IsNonOverlapping());
  FillInto(padded, 4.0);
  EXPECT_EQ(data[3], 0);
  EXPECT_EQ(data[4], 0);
  EXPECT_EQ(data[7], 4);
  Matrix column(data, {2, 3}, ArrayOrder::kColumnMajor);
  EXPECT_TRUE(column.IsContiguous(ArrayOrder::kColumnMajor));
  column.At({1, 2}) = 9;
  EXPECT_EQ(data[5], 9);
}

TEST(NDArray, NegativeSlicesAndOmittedStop) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  auto reversed = matrix.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  EXPECT_EQ(reversed.At({0, 0}), 2);
  EXPECT_EQ(reversed.At({1, 2}), 3);
  reversed.At({0, 1}) = 10;
  EXPECT_EQ(matrix.At({0, 1}), 10);
  auto empty = matrix.SliceAxis(1, NDArraySlice::Range({}, -1, -1));
  EXPECT_EQ(empty.Size(), 0);
  auto step = matrix.SliceAxis(1, NDArraySlice::Range(-3, 3, 2));
  EXPECT_EQ(step.shape()[1], 2);
  EXPECT_EQ(step.At({1, 1}), 5);
  EXPECT_THROW(matrix.SliceAxis(2, NDArraySlice::All()), ArrayError);
}

TEST(NDArray, ParsedSliceIndexAndNewAxis) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  std::array<NDArraySlice, 3> slices;
  std::array<std::size_t, 3> shape{};
  std::array<std::ptrdiff_t, 3> strides{};
  const auto count = NDArraySlice::Parse("-1, None, ::-1", slices);
  auto view = matrix.Slice(std::span(slices).first(count), shape, strides);
  EXPECT_EQ(view.Rank(), 2);
  EXPECT_EQ(view.shape()[0], 1);
  EXPECT_EQ(view.At({0, 0}), 5);
  EXPECT_EQ(view.At({0, 2}), 3);
  EXPECT_THROW(NDArraySlice::Parse("::0", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("a", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("1:2:3:4", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("0,0,0,0", slices), ArrayError);
}

TEST(NDArray, PermutationsAreViewsAndRejectDuplicates) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  auto transposed = matrix.TransposeView({1, 0});
  EXPECT_EQ(transposed.shape()[0], 3);
  EXPECT_EQ(transposed.At({2, 1}), 5);
  transposed.At({1, 0}) = -2;
  EXPECT_EQ(data[1], -2);
  EXPECT_THROW(matrix.TransposeView({0, 0}), ArrayError);
  EXPECT_THROW(matrix.TransposeView({0, 2}), ArrayError);
}

TEST(NDArray, TransposeConjugateAndAdjointStayDistinct) {
  std::array<Complex, 4> data{Complex(1, 2), Complex(3, 4), Complex(5, 6),
                              Complex(7, 8)};
  NDArray<Complex, 2> matrix(data, {2, 2});
  EXPECT_EQ(matrix.TransposeView({1, 0}).At({0, 1}), data[2]);
  auto conjugated = matrix.Conjugate();
  static_assert(std::is_same_v<decltype(conjugated.data()), const Complex*>);
  EXPECT_EQ(conjugated.At({0, 1}), std::conj(data[1]));
  EXPECT_EQ(conjugated.data()[1], data[1]);
  EXPECT_EQ(conjugated.Conjugate().At({0, 1}), data[1]);
  auto adjoint = matrix.Adjoint();
  EXPECT_EQ(adjoint.At({0, 1}), std::conj(data[2]));
  auto reverse = conjugated.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  EXPECT_EQ(reverse.At({0, 0}), std::conj(data[1]));
  std::array<Complex, 4> copied;
  CopyInto(adjoint, NDArray<Complex, 2>(copied, {2, 2}));
  EXPECT_EQ(copied[1], std::conj(data[2]));
}

TEST(NDArray, DiagonalWithArbitraryIntegerLabels) {
  std::array<double, 18> data{};
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<double>(i);
  }
  NDArray<double, 3> matrix(data, {3, 2, 3});
  std::array<std::size_t, 3> shape{};
  std::array<std::ptrdiff_t, 3> strides{};
  std::array groups{1001, -70, 1001};
  auto diagonal = matrix.DiagView(groups, shape, strides);
  EXPECT_EQ(diagonal.Rank(), 2);
  EXPECT_EQ(diagonal.At({2, 1}), matrix.At({2, 1, 2}));
  groups = {1001, 1001, -70};
  EXPECT_THROW(matrix.DiagView(groups, shape, strides), ArrayError);
}

TEST(NDArray, BroadcastIsReadOnlyAndDoesNotAllocate) {
  std::array<double, 3> data{1, 2, 3};
  NDArray<double, 1> vector(data, {3});
  std::array<std::size_t, 2> shape{4, 3};
  std::array<std::ptrdiff_t, 2> strides{};
  auto broadcast = vector.BroadcastTo(shape, strides);
  static_assert(std::is_same_v<decltype(broadcast.data()), const double*>);
  EXPECT_EQ(broadcast.Size(), 12);
  EXPECT_EQ(broadcast.At({3, 2}), 3);
  EXPECT_FALSE(broadcast.IsNonOverlapping());
  EXPECT_FALSE(broadcast.IsContiguous());
  shape[1] = 2;
  EXPECT_THROW(vector.BroadcastTo(shape, strides), ArrayError);
}

TEST(NDArray, EmptyAndScalarViews) {
  Matrix empty(std::span<double>{}, {3, 0});
  EXPECT_EQ(empty.Size(), 0);
  EXPECT_EQ(empty.MaxStorageSpan(), 0);
  FillInto(empty, 4.0);
  EXPECT_EQ(empty.SliceAxis(0, NDArraySlice::Range({}, {}, -1)).Size(), 0);
  EXPECT_THROW(empty.At({0, 0}), ArrayError);
  double value = 3;
  NDArray<double, 0> scalar(std::span(&value, 1), {});
  EXPECT_EQ(scalar.Size(), 1);
  EXPECT_EQ(scalar.At({}), 3);
  EXPECT_THROW((NDArray<double, 0>(std::span<double>{}, {})), ArrayError);
}

TEST(NDArray, ShapeStrideAndStorageOverflowRejected) {
  std::array<double, 8> data{};
  EXPECT_THROW((Matrix(data, {2, 5})), ArrayError);
  EXPECT_THROW((Matrix(data, {2, 2}, {4, -1})), ArrayError);
  EXPECT_THROW(
      (Matrix(data, {2, 2}, {static_cast<std::ptrdiff_t>(kMaxAllocation), 1})),
      ArrayError);
  EXPECT_THROW((Matrix(data, {kMaxAllocation, 2})), ArrayError);
  EXPECT_THROW(
      ArrayStrideProduct(std::numeric_limits<std::ptrdiff_t>::min(), -1),
      ArrayError);
  EXPECT_THROW(ArrayAdd(std::numeric_limits<std::ptrdiff_t>::max(), 1),
               ArrayError);
  EXPECT_THROW(
      NDArraySlice::Range({}, {}, std::numeric_limits<std::ptrdiff_t>::min()),
      ArrayError);
  EXPECT_THROW((Matrix(data, {1, 1}, {1, 1}, 9)), ArrayError);
}

TEST(NDArray, SingletonExtremeStridesDoNotAdvanceOrOverflow) {
  constexpr auto low = std::numeric_limits<std::ptrdiff_t>::min();
  constexpr auto high = std::numeric_limits<std::ptrdiff_t>::max();
  static_assert(ArrayMagnitude(low) == kMaxAllocation + 1);
  static_assert(ArrayStrideProduct(low, 0) == 0);
  static_assert(ArrayStrideProduct(low, 1) == low);
  static_assert(ArrayStrideProduct(-high, -1) == high);
  std::array<double, 8> data{1, 2, 3, 4};
  Matrix singleton(data, {1, 4}, {low, -1}, 3);
  EXPECT_TRUE(singleton.IsNonOverlapping());
  EXPECT_EQ(singleton.At({0, 3}), 1);
  EXPECT_EQ(singleton.SliceAxis(0, NDArraySlice::Range({}, {}, -1)).At({0, 0}),
            4);
  FillInto(singleton, 7.);
  EXPECT_EQ(data[0], 7.);
  Matrix empty(data, {0, 4}, {low, high});
  EXPECT_TRUE(empty.IsNonOverlapping());
  Matrix broadcast(data, {2, 2}, {0, 1});
  EXPECT_FALSE(broadcast.IsNonOverlapping());
  Matrix interleaved(data, {2, 3}, {3, 2});
  EXPECT_FALSE(interleaved.IsNonOverlapping());
  NDArray<double, 0> scalar(std::span{data}.first(1), {});
  EXPECT_TRUE(scalar.IsNonOverlapping());
  EXPECT_THROW(ArrayStrideProduct(low, -1), ArrayError);
  EXPECT_THROW(ArrayStrideProduct(low, 2), ArrayError);
  EXPECT_THROW(ArrayStrideProduct(high, 2), ArrayError);
  EXPECT_THROW((Matrix(data, {2, 1}, {low, 0})), ArrayError);
  EXPECT_THROW((Matrix(data, {1, 1}, {0, 0}, kMaxAllocation)), ArrayError);
}

TEST(NDArray, CopyHandlesZeroBetaAndRejectsUnsafeAlias) {
  std::array<double, 8> data{1, 2, 3, 4};
  std::array<double, 4> result;
  result.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix source{std::span(data).first(4), {2, 2}};
  Matrix target(result, {2, 2});
  CopyInto(source, target, 2.0, 0.0);
  EXPECT_EQ(result[3], 8);
  CopyInto(source, source, 2.0, 3.0);
  EXPECT_EQ(data[3], 20);
  auto transpose = source.TransposeView({1, 0});
  EXPECT_THROW(CopyInto(source, transpose), ArrayError);
  Matrix overlapping(data, {2, 2}, {1, 1});
  EXPECT_THROW(FillInto(overlapping, 1.0), ArrayError);
  source.At({0, 0}) = std::numeric_limits<double>::quiet_NaN();
  CopyInto(source, target, 0.0, 0.0);
  EXPECT_EQ(result[0], 0);
}

template <class Real>
static void CheckComplexUnitCopy() {
  using T = std::complex<Real>;
  constexpr std::size_t kMaximum = 257;
  const T guard(Real(42), Real(-37));
  const std::array<T, 7> special{
      T(0, -Real(0)),
      T(-Real(0), 0),
      T(std::numeric_limits<Real>::denorm_min(), Real(-1)),
      T(std::numeric_limits<Real>::infinity(), Real(1)),
      T(Real(1), -std::numeric_limits<Real>::infinity()),
      T(std::numeric_limits<Real>::quiet_NaN(), Real(2)),
      T(std::numeric_limits<Real>::max(), std::numeric_limits<Real>::min())};
  for (std::size_t count = 0; count <= kMaximum; ++count) {
    for (bool conjugated : {false, true}) {
      for (bool inplace : {false, true}) {
        std::array<T, kMaximum + 2> input, output, expected;
        input.fill(guard);
        output.fill(guard);
        for (std::size_t i = 0; i < count; ++i) {
          input[i + 1] = T(Real(i + 1) / Real(8), -Real(i + 2) / Real(16));
        }
        // Exercise both an all-normal vector prefix and scalar fallback.
        if (count % 3 == 1) {
          input[1 + count / 4] = special[count % special.size()];
        }
        if (count % 3 == 2) {
          for (std::size_t i = 0; i < count; i += 3) {
            input[i + 1] = special[(i / 3) % special.size()];
          }
        }
        volatile Real one = 1;
        volatile Real zero = 0;
        const T alpha(one, zero);
        for (std::size_t i = 0; i < count; ++i) {
          expected[i] =
              alpha * (conjugated ? std::conj(input[i + 1]) : input[i + 1]);
        }
        const NDArray<const T, 1> source(std::span(input).subspan(1, count),
                                         {count});
        auto& destination = inplace ? input : output;
        CopyInto(
            conjugated ? source.Conjugate() : source,
            NDArray<T, 1>(std::span(destination).subspan(1, count), {count}));
        EXPECT_EQ(destination.front(), guard);
        for (std::size_t i = count + 1; i < destination.size(); ++i) {
          EXPECT_EQ(destination[i], guard);
        }
        for (std::size_t i = 0; i < count; ++i) {
          for (auto pair :
               {std::array{destination[i + 1].real(), expected[i].real()},
                std::array{destination[i + 1].imag(), expected[i].imag()}}) {
            if (std::isnan(pair[1])) {
              EXPECT_TRUE(std::isnan(pair[0]));
            } else {
              EXPECT_EQ(pair[0], pair[1]);
              EXPECT_EQ(std::signbit(pair[0]), std::signbit(pair[1]));
            }
          }
        }
      }
    }
  }
}

TEST(NDArray, ComplexFloatUnitCopyPreservesArithmeticAndBounds) {
  CheckComplexUnitCopy<float>();
}

TEST(NDArray, ComplexDoubleUnitCopyPreservesArithmeticAndBounds) {
  CheckComplexUnitCopy<double>();
}

TEST(NDArray, CopyFoldsCommonSuffixWithoutCrossingThreadRanges) {
  std::array<double, 210> input{}, result{};
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<double>(i) / 8 + 1;
  }
  NDArray<const double, 4> physical(input, {3, 2, 5, 7});
  const auto source = physical.TransposeView({1, 0, 2, 3});
  for (bool reversed : {false, true}) {
    NDArray<double, 4> output(result, {2, 3, 5, 7},
                              {105, 35, reversed ? -7 : 7, reversed ? -1 : 1},
                              reversed ? 34 : 0);
    for (bool partial : {false, true}) {
      result.fill(123);
      if (partial) {
        ArrayCopyRange(source, output, 2., 3., 7, 63);
      } else {
        CopyInto(source, output, 2., 3.);
      }
      for (std::size_t i = 0; i < result.size(); ++i) {
        const auto original = ((i / 35) % 3 * 2 + i / 105) * 35 + i % 35;
        const double expected =
            partial && (i < 7 || i >= 63) ? 123 : 2 * input[original] + 3 * 123;
        EXPECT_EQ(output.Read(output.LinearOffset(i)), expected);
      }
    }
  }
}

TEST(NDArray, ReshapeAndStableNorm) {
  std::array<double, 6> data{1e200, -1e200};
  Matrix matrix(data, {2, 3});
  auto flat = matrix.Reshape<1>({6});
  EXPECT_EQ(flat.data(), matrix.data());
  EXPECT_NEAR(Norm(flat) / 1e200, std::sqrt(2.0), 1e-15);
  EXPECT_THROW(matrix.TransposeView({1, 0}).Reshape<1>({6}), ArrayError);
  EXPECT_THROW(matrix.Reshape<1>({7}), ArrayError);
}

TEST(NDArray, DynamicRankDoesNotHaveAnInlineRankLimit) {
  std::array<std::size_t, 80> shape;
  std::array<std::ptrdiff_t, 80> strides;
  shape.fill(1);
  strides.fill(1);
  double value = 4;
  NDArray<double> view(std::span(&value, 1), shape, strides);
  EXPECT_EQ(view.Rank(), 80);
  EXPECT_EQ(view.Size(), 1);
  EXPECT_EQ(Norm(view), 4);
}

TEST(NDArray, NormPropagatesNaNEvenAfterInfinity) {
  std::array<double, 3> values{std::numeric_limits<double>::infinity(), 1,
                               std::numeric_limits<double>::quiet_NaN()};
  NDArray<double, 1> view(values, {3});
  EXPECT_TRUE(std::isnan(Norm(view)));
  values[2] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(Norm(view), std::numeric_limits<double>::infinity());
}

TEST(NDArray, SingleComplexNormPreservesOffsetConjugationAndSpecialValues) {
  using Complex = std::complex<double>;
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const auto inf = std::numeric_limits<double>::infinity();
  const auto large = std::numeric_limits<double>::max() / 4;
  const auto tiny = std::numeric_limits<double>::denorm_min();
  std::array<Complex, 3> values{Complex(17), Complex{}, Complex(19)};
  const NDArray<const Complex, 1> view(values, {1}, {-1}, 1);
  for (const auto value :
       {Complex(3, 4), Complex(-0., -0.), Complex(large, large),
        Complex(tiny, tiny), Complex(nan, 1), Complex(inf, nan)}) {
    values[1] = value;
    const auto expected = std::hypot(value.real(), value.imag());
    for (const auto actual : {Norm(view), Norm(view.Conjugate())}) {
      if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(actual));
      } else {
        EXPECT_EQ(actual, expected);
        EXPECT_FALSE(std::signbit(actual));
      }
    }
  }
  EXPECT_EQ(values.front(), Complex(17));
  EXPECT_EQ(values.back(), Complex(19));
}

template <class T>
static void CheckRealNormBoundaries() {
  std::array<T, 515> values;
  const auto tiny = std::numeric_limits<T>::denorm_min();
  for (std::size_t count = 0; count <= 513; ++count) {
    for (int kind = 0; kind < 8; ++kind) {
      SCOPED_TRACE(count);
      SCOPED_TRACE(kind);
      values.fill(T(-17));
      long double reference = 0;
      bool nan = false, infinite = false;
      for (std::size_t i = 0; i < count; ++i) {
        T value = T(static_cast<int>(i % 13) - 6) / 7;
        if (kind == 1) {
          value *= std::numeric_limits<T>::max() / 32;
        } else if (kind == 2) {
          value = tiny * T(i % 13);
        } else if (kind == 3) {
          value = -T(0);
        } else if (kind == 4) {
          value = i == count / 3 ? std::numeric_limits<T>::max() / 32 : tiny;
        } else if (kind == 5 && i == count / 3) {
          value = std::numeric_limits<T>::infinity();
        } else if (kind == 6) {
          value = i == count / 3 ? std::numeric_limits<T>::infinity()
                                 : std::numeric_limits<T>::quiet_NaN();
        } else if (kind == 7) {
          value = std::numeric_limits<T>::quiet_NaN();
        }
        values[i + 1] = value;
        nan = nan || std::isnan(value);
        infinite = infinite || std::isinf(value);
        reference = std::hypot(reference, static_cast<long double>(value));
      }
      const NDArray<const T, 1> contiguous(std::span(values).subspan(1, count),
                                           {count});
      const NDArray<const T, 1> reversed(values, {count}, {-1}, count);
      for (const T actual : {Norm(contiguous), Norm(reversed)}) {
        if (nan) {
          EXPECT_TRUE(std::isnan(actual));
        } else if (infinite) {
          EXPECT_EQ(actual, std::numeric_limits<T>::infinity());
        } else {
          EXPECT_LE(std::abs(static_cast<long double>(actual) - reference),
                    8 * std::numeric_limits<T>::epsilon() * reference + tiny);
          if (actual == 0) {
            EXPECT_FALSE(std::signbit(actual));
          }
        }
      }
      EXPECT_EQ(values.front(), T(-17));
      EXPECT_EQ(values.back(), T(-17));
    }
  }
}

TEST(NDArray, RealNormVectorTailsDynamicRangeAndStridedFallback) {
  CheckRealNormBoundaries<float>();
  CheckRealNormBoundaries<double>();
}

template <class A, class B, class T>
void CheckMatmul(const A& a, const B& b, NDArray<T, 2> c, T alpha, T beta) {
  std::array<T, 32> expected{};
  std::array<T, 256> work{};
  const auto m = c.shape()[0], n = c.shape()[1], k = a.shape()[1];
  ASSERT_LE(m * n, expected.size());
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      T sum{};
      for (std::size_t q = 0; q < k; ++q) {
        sum += a.At({i, q}) * b.At({q, j});
      }
      expected[i * n + j] =
          alpha * sum + (beta == T{} ? T{} : beta * c.At({i, j}));
    }
  }
  ASSERT_LE(MatmulWorkspace(a, b, c), work.size());
  MatmulInto(a, b, c, std::span<T>(work), alpha, beta);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(std::abs(c.At({i, j}) - expected[i * n + j]), 0.0, 1e-12);
    }
  }
}

TEST(Matmul, RowColumnMajorPaddedAndReversedInputs) {
  std::array<double, 40> a_data{}, b_data{}, c_data{};
  for (std::size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] = (static_cast<int>(i % 7) - 3) * 0.3;
    b_data[i] = (static_cast<int>(i % 5) - 2) * 0.7;
  }
  Matrix a(a_data, {3, 4}, {8, 1}, 1);
  Matrix b(b_data, {4, 2}, {1, 6});
  Matrix c(c_data, {3, 2}, {1, 5});
  CheckMatmul(a, b, c, 2.0, 0.0);
  CheckMatmul(a.SliceAxis(1, NDArraySlice::Range({}, {}, -1)), b, c, -0.3, 0.8);
  Matrix row_c(c_data, {3, 2}, {4, 1});
  EXPECT_EQ(MatmulWorkspace(a, b, row_c), 0);
  CheckMatmul(a, b, row_c, 1.0, 0.5);
}

TEST(Matmul, ComplexConjugateAndAdjointWithNaNOutput) {
  std::array<Complex, 12> a_data{}, b_data{}, c_data{};
  for (std::size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] =
        Complex(static_cast<double>(i) * 0.2, static_cast<double>(i % 3) * 0.3);
    b_data[i] = Complex(static_cast<double>(i) * 0.1,
                        static_cast<double>(i % 4) * -0.2);
  }
  NDArray<Complex, 2> a(a_data, {3, 4});
  NDArray<Complex, 2> b(b_data, {2, 4});
  NDArray<Complex, 2> c(c_data, {3, 2});
  c_data.fill(Complex(std::numeric_limits<double>::quiet_NaN(), 0));
  CheckMatmul(a.Conjugate(), b.Adjoint(), c, Complex(0.3, 0.2), Complex{});
  CheckMatmul(a, b.TransposeView({1, 0}), c, Complex(0.5, -0.3),
              Complex(0.8, 0.1));
  CheckMatmul(a.Conjugate(), b.Adjoint(), c, Complex(1), Complex(0.5));
}

TEST(Matmul, PackingPreservesComplexComponentsWithoutArithmetic) {
  const auto infinity = std::numeric_limits<double>::infinity();
  const std::array<Complex, 4> values{Complex(infinity, 1), Complex{},
                                      Complex{}, Complex{1}};
  std::array<Complex, 4> right{Complex(infinity, 2), Complex{1}, Complex{1},
                               Complex{1}};
  std::array<Complex, 8> input{}, output{};
  std::array<Complex, 12> scratch{};
  NDArray<Complex, 2> a(input, {2, 2}, {5, -2}, 2);
  NDArray<Complex, 2> b(right, {2, 2});
  NDArray<Complex, 2> c(output, {2, 2}, {5, 2});
  for (std::size_t i = 0; i < values.size(); ++i) {
    a.At({i / 2, i % 2}) = values[i];
  }
  const auto check = [](Complex actual, Complex expected) {
    for (auto parts : {std::array{actual.real(), expected.real()},
                       std::array{actual.imag(), expected.imag()}}) {
      if (std::isnan(parts[1])) {
        EXPECT_TRUE(std::isnan(parts[0]));
      } else {
        EXPECT_EQ(parts[0], parts[1]);
        EXPECT_EQ(std::signbit(parts[0]), std::signbit(parts[1]));
      }
    }
  };
  for (bool conjugated : {false, true}) {
    const auto view = conjugated ? a.Conjugate() : a.AsConst();
    std::array<Complex, 4> packed{};
    for (std::size_t i = 0; i < packed.size(); ++i) {
      packed[i] = view.At({i / 2, i % 2});
    }
    for (auto beta : {Complex{}, Complex(0.5, 0.25)}) {
      std::array<Complex, 4> expected{};
      expected.fill(Complex(infinity, 1));
      FillInto(c, expected[0]);
      ASSERT_EQ(MatmulWorkspace(view, b, c), 8);
      ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 2,
                           Complex{1}, packed.data(), 2, right.data(), 2, beta,
                           expected.data(), 2));
      MatmulInto(view, b, c, std::span<Complex>(scratch), Complex{1}, beta);
      for (std::size_t i = 0; i < packed.size(); ++i) {
        check(scratch[i], packed[i]);
        check(c.At({i / 2, i % 2}), expected[i]);
      }
    }
  }
}

TEST(Matmul, FailurePreflightPreservesOutputAndInputs) {
  std::array<double, 12> data{};
  std::array<double, 4> output{7, 7, 7, 7};
  Matrix a(data, {2, 2});
  auto reversed = a.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  Matrix c(output, {2, 2});
  EXPECT_THROW(MatmulInto(reversed, a, c), ArrayError);
  EXPECT_EQ(output[0], 7);
  EXPECT_THROW(MatmulInto(reversed, a, c, std::span<double>(data)), ArrayError);
  EXPECT_EQ(data[0], 0);
  EXPECT_THROW(MatmulInto(a, a, a), ArrayError);
  Matrix invalid(data, {3, 2});
  EXPECT_THROW(MatmulWorkspace(a, invalid, c), ArrayError);
  EXPECT_FALSE(
      BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
               static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1, 1,
               1, 1.0, data.data(), 1, data.data(), 1, 0.0, output.data(), 1));
  EXPECT_EQ(output[0], 7);
}

TEST(Matmul, EmptyReductionAndZeroAlphaDoNotReadInputsOrOldOutput) {
  std::array<double, 6> output;
  output.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix a(std::span<double>{}, {2, 0});
  Matrix b(std::span<double>{}, {0, 3});
  Matrix c(output, {2, 3});
  MatmulInto(a, b, c);
  EXPECT_EQ(Norm(c), 0);
  std::array<double, 6> nan;
  nan.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix left(nan, {2, 2});
  Matrix right(nan, {2, 3});
  output.fill(std::numeric_limits<double>::quiet_NaN());
  MatmulInto(left, right, c, {}, 0.0, 0.0);
  EXPECT_EQ(Norm(c), 0);
}

TEST(Matmul, PortableKernelDoesNotSkipZeroTimesNaN) {
  std::array<double, 2> a{0, 1};
  std::array<double, 16> b{};
  std::array<double, 8> c{};
  b[0] = std::numeric_limits<double>::quiet_NaN();
  MatmulInto(Matrix(a, {1, 2}), Matrix(b, {2, 8}), Matrix(c, {1, 8}));
  EXPECT_TRUE(std::isnan(c[0]));
}

TEST(NDArray, CopyInnerStridesConjugationAndZeroAlpha) {
  using T = std::complex<double>;
  std::array<T, 60> av{}, bv{};
  for (std::size_t i = 0; i < av.size(); ++i) {
    av[i] = T(static_cast<double>(i % 7), static_cast<double>(i % 11));
  }
  bv.fill(T(2, -1));
  NDArray<T, 3> a(av, {2, 3, 5}, {30, 10, 2});
  NDArray<T, 3> b(bv, {2, 3, 5}, {30, 10, -2}, 8);
  const auto source = a.Conjugate();
  const T alpha(.5, -.2), beta(.3, .1);
  CopyInto(source, b, alpha, beta);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        EXPECT_EQ(b.At({i, j, k}),
                  alpha * source.At({i, j, k}) + beta * T(2, -1));
      }
    }
  }
  av.fill(T(std::numeric_limits<double>::quiet_NaN(), 0));
  CopyInto(source, b, T{}, T{});
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        EXPECT_EQ(b.At({i, j, k}), T{});
      }
    }
  }
  std::array<double, 2> real{0., -0.}, out{1., -0.};
  NDArray<double, 1> input(real, {2}), output(out, {2});
  CopyInto(input, output, 0., 1.);
  EXPECT_TRUE(std::signbit(out[1]));
}
TEST(NDArray, CheckedSizeAdditionAndFixedDiagnostics) {
  EXPECT_EQ(ArraySizeAdd(kMaxAllocation, 0), kMaxAllocation);
  EXPECT_THROW(ArraySizeAdd(kMaxAllocation, 1), ArrayError);
  EXPECT_THROW(ArraySizeAdd(std::numeric_limits<std::size_t>::max(), 0),
               ArrayError);
  EXPECT_STREQ(ArrayError(ArrayErrorCode::kNumeric).what(),
               "non-finite input or invalid numerical parameter");
  EXPECT_STREQ(ArrayError(ArrayErrorCode::kThread).what(),
               "operation requires the owning thread outside OpenMP regions");
  EXPECT_STREQ(
      ArrayError(ArrayErrorCode::kTopology).what(),
      "MPI execution requires one rank per node; use OpenMP within nodes");
  // Intentionally invalid representation exercises the fallback diagnostic.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_STREQ(ArrayError(static_cast<ArrayErrorCode>(-1)).what(),
               "array error");
}
TEST(NDArray, BoundedPackUnpackUsesLogicalOrderForNonSelfInversePermutation) {
  std::array<double, 24> source_data{}, output_data{};
  NDArray<double, 3> source(source_data, {2, 3, 4});
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 4; ++k) {
        source.At({i, j, k}) = static_cast<double>(100 * i + 10 * j + k);
      }
    }
  }
  const auto permuted = source.TransposeView({1, 2, 0}).AsConst();
  NDArray<double, 3> output(output_data, {3, 4, 2}, ArrayOrder::kColumnMajor);
  std::array<double, 5> buffer{};
  for (std::size_t first = 0; first < permuted.Size(); first += buffer.size()) {
    auto block = std::span(buffer).first(
        std::min(buffer.size(), permuted.Size() - first));
    PackRangeInto(permuted, first, block);
    for (std::size_t i = 0; i < block.size(); ++i) {
      const auto logical = first + i;
      EXPECT_EQ(block[i],
                source.At({logical % 2, logical / 8, logical / 2 % 4}));
    }
    UnpackRangeInto(block, first, output);
  }
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t k = 0; k < 4; ++k) {
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(output.At({j, k, i}), source.At({i, j, k}));
      }
    }
  }
}

TEST(NDArray,
     BoundedPackPreservesSpecialValuesAndConjugationWithoutArithmetic) {
  const auto infinity = std::numeric_limits<double>::infinity();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<Complex, 6> pattern{
      Complex(infinity, 1), Complex(1, -infinity), Complex(0., -0.),
      Complex(-0., 0.),     Complex(nan, 2),       Complex(3, nan)};
  for (bool reversed : {false, true}) {
    std::array<Complex, 12> input{}, dest{};
    NDArray<Complex, 2> source(input, {2, 3}, {3, reversed ? -1 : 1},
                               reversed ? 2 : 0);
    NDArray<Complex, 2> output(dest, {2, 3}, {-1, 4}, 1);
    for (std::size_t i = 0; i < 6; ++i) {
      source.At({i / 3, i % 3}) = pattern[i];
    }
    for (bool conjugated : {false, true}) {
      const auto view = conjugated ? source.Conjugate() : source.AsConst();
      std::array<Complex, 2> buffer{};
      for (std::size_t first = 0; first < 6; first += buffer.size()) {
        PackRangeInto(view, first, std::span(buffer));
        UnpackRangeInto(buffer, first, output);
      }
      for (std::size_t i = 0; i < 6; ++i) {
        const auto actual = output.At({i / 3, i % 3});
        const auto expected = conjugated ? std::conj(pattern[i]) : pattern[i];
        for (auto components : {std::array{actual.real(), expected.real()},
                                std::array{actual.imag(), expected.imag()}}) {
          if (std::isnan(components[1])) {
            EXPECT_TRUE(std::isnan(components[0]));
          } else {
            EXPECT_EQ(components[0], components[1]);
            EXPECT_EQ(std::signbit(components[0]), std::signbit(components[1]));
          }
        }
      }
    }
  }
}

TEST(NDArray, BoundedPackHandlesBroadcastEmptyAndScalarViews) {
  std::array<double, 3> data{1, 2, 3};
  NDArray<const double, 2> broadcast(data, {4, 3}, {0, 1});
  std::array<double, 2> buffer{};
  for (std::size_t first = 0; first < broadcast.Size(); first += 2) {
    PackRangeInto(broadcast, first, std::span(buffer));
    EXPECT_EQ(buffer[0], data[first % 3]);
    EXPECT_EQ(buffer[1], data[(first + 1) % 3]);
  }
  NDArray<double, 0> scalar(data, {});
  PackRangeInto(scalar, 0, std::span(buffer).first(1));
  EXPECT_EQ(buffer[0], 1.);
  buffer[0] = 7.;
  UnpackRangeInto(std::span(buffer).first(1), 0, scalar);
  EXPECT_EQ(data[0], 7.);
  PackRangeInto(scalar, 1, std::span<double>{});
  UnpackRangeInto(std::span<const double>{}, 1, scalar);
  Matrix empty({}, {0, 3});
  PackRangeInto(empty, 0, std::span<double>{});
  UnpackRangeInto(std::span<const double>{}, 0, empty);
}

TEST(NDArray, BoundedPackCrossesNegativeAffineSuffixAndSingleton) {
  std::array<double, 6> input{1, 2, 3, 4, 5, 6};
  std::array<double, 13> dest{};
  std::array<double, 4> buffer{};
  constexpr auto singleton = std::numeric_limits<std::ptrdiff_t>::min();
  NDArray<const double, 3> source(input, {2, 1, 3}, {-3, singleton, -1}, 5);
  NDArray<double, 3> output(dest, {2, 1, 3}, {8, singleton, 2});
  PackRangeInto(source, 1, std::span(buffer));
  EXPECT_EQ(buffer, (std::array<double, 4>{5, 4, 3, 2}));
  UnpackRangeInto(buffer, 1, output);
  EXPECT_EQ(dest,
            (std::array<double, 13>{0, 0, 5, 0, 4, 0, 0, 0, 3, 0, 2, 0, 0}));
}

TEST(NDArray, BoundedPackUnpackPreflightPreservesAllBuffers) {
  std::array<double, 4> values{1, 2, 3, 4}, buffer{11, 12, 13, 14};
  const auto original_values = values, original_buffer = buffer;
  Matrix view(values, {2, 2}), overlapping(values, {2, 2}, {0, 1});
  EXPECT_THROW(PackRangeInto(view, 1, std::span(buffer)), ArrayError);
  EXPECT_THROW(PackRangeInto(view, std::numeric_limits<std::size_t>::max(),
                             std::span<double>{}),
               ArrayError);
  EXPECT_THROW(PackRangeInto(view, 0, std::span(values)), ArrayError);
  EXPECT_THROW(UnpackRangeInto(buffer, 1, view), ArrayError);
  EXPECT_THROW(
      UnpackRangeInto(buffer, std::numeric_limits<std::size_t>::max(), view),
      ArrayError);
  EXPECT_THROW(UnpackRangeInto(values, 0, view), ArrayError);
  EXPECT_THROW(UnpackRangeInto(buffer, 0, overlapping), ArrayError);
  EXPECT_EQ(values, original_values);
  EXPECT_EQ(buffer, original_buffer);
}
}  // namespace autoqc

// Einsum planning and execution
namespace autoqc {
template <class T, std::size_t n, std::size_t r>
void RunEinsum(std::string_view expression,
               const std::array<NDArray<const T>, n>& inputs,
               NDArray<T, r> output, T alpha = T{1}, T beta = T{}) {
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  {
    EinsumPlan<T> plan(budget.GetAllocator(), expression, inputs);
    auto work =
        Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements());
    ASSERT_TRUE(work);
    const auto allocations = budget.Stats().allocations;
    plan.Execute(inputs, output, work.Value().Span(), alpha, beta);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, MatrixChainChoosesCheaperPair) {
  std::array<double, 24> av{}, bv{};
  std::array<double, 4> cv{};
  for (std::size_t i = 0; i < 24; ++i) {
    av[i] = static_cast<double>(i % 7) - 2;
    bv[i] = static_cast<double>(i % 5) - 1;
  }
  NDArray<double, 2> a(av, {2, 12}), b(bv, {12, 2}), c(cv, {2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          a.AsDynamic().AsConst()};
  std::array<double, 24> result{};
  NDArray<double, 2> output(result, {2, 12});
  EinsumPlan<double> plan(SystemAllocator(), "ik,kj,jl->il", inputs);
  EXPECT_EQ(plan.Steps(), 2);
  EXPECT_EQ(plan.Operations(), 192);
  auto work =
      Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
  ASSERT_TRUE(work);
  plan.Execute(inputs, output, work.Value().Span());
  MatmulInto(a, b, c);
  std::array<double, 24> expected{};
  MatmulInto(c, a, NDArray<double, 2>(expected, {2, 12}));
  EXPECT_EQ(result, expected);
}
TEST(Einsum, UnaryDiagonalReductionAndPermutation) {
  std::array<double, 9> a{1, 2, 3, 4, 5, 6, 7, 8, 9};
  NDArray<double, 2> view(a, {3, 3});
  const std::array inputs{view.AsDynamic().AsConst()};
  double result = 0;
  RunEinsum("ii->", inputs, NDArray<double, 0>(std::span(&result, 1), {}));
  EXPECT_EQ(result, 15);
  std::array<double, 3> diagonal{}, sums{};
  RunEinsum("ii->i", inputs, NDArray<double, 1>(diagonal, {3}));
  EXPECT_EQ(diagonal, (std::array{1., 5., 9.}));
  RunEinsum("ij->j", inputs, NDArray<double, 1>(sums, {3}));
  EXPECT_EQ(sums, (std::array{12., 15., 18.}));
  std::array<double, 9> transpose{};
  RunEinsum("ji", inputs, NDArray<double, 2>(transpose, {3, 3}));
  EXPECT_EQ(transpose, (std::array{1., 4., 7., 2., 5., 8., 3., 6., 9.}));
}
TEST(Einsum, EllipsisBroadcastAndBatchContraction) {
  std::array<double, 24> a{};
  std::array<double, 12> b{};
  std::array<double, 16> out{};
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<double>(i % 7) - 3;
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<double>(i % 5) - 2;
  }
  NDArray<double, 4> av(a, {2, 2, 2, 3});
  NDArray<double, 3> bv(b, {2, 3, 2});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst()};
  NDArray<double, 4> result(out, {2, 2, 2, 2});
  RunEinsum("...ik,...kj->...ij", inputs, result);
  for (std::size_t x = 0; x < 2; ++x) {
    for (std::size_t y = 0; y < 2; ++y) {
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          double expected = 0;
          for (std::size_t k = 0; k < 3; ++k) {
            expected += av.At({x, y, i, k}) * bv.At({y, k, j});
          }
          EXPECT_EQ(result.At({x, y, i, j}), expected);
        }
      }
    }
  }
}
TEST(Einsum, ComplexStridedConjugationAndOutputOrder) {
  using T = std::complex<double>;
  std::array<T, 30> a{}, b{}, out{};
  for (std::size_t i = 0; i < 30; ++i) {
    a[i] = T(static_cast<double>(i % 7) - 2, static_cast<double>(i % 3) - 1);
    b[i] = T(static_cast<double>(i % 5) - 1, static_cast<double>(i % 4) - 2);
    out[i] = T(2, 3);
  }
  NDArray<T, 3> aa(a, {2, 3, 2}, {15, 4, 2});
  NDArray<T, 3> bb(b, {2, 2, 3}, {15, 6, 2});
  const auto av = aa.SliceAxis(1, NDArraySlice::Range({}, {}, -1)).Conjugate();
  const auto bv = bb.Conjugate();
  const std::array inputs{av.AsDynamic(), bv.AsDynamic()};
  NDArray<T, 3> result(out, {2, 2, 2}, {1, 4, 12});
  RunEinsum("bki,bjk->jbi", inputs, result, T(.5, -.3), T(.2, .7));
  for (std::size_t batch = 0; batch < 2; ++batch) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        T expected{};
        for (std::size_t k = 0; k < 3; ++k) {
          expected += av.At({batch, k, i}) * bv.At({batch, j, k});
        }
        EXPECT_LT(std::abs(result.At({j, batch, i}) -
                           (T(.5, -.3) * expected + T(.2, .7) * T(2, 3))),
                  1e-12);
      }
    }
  }
}
TEST(Einsum, IntegerLabelsAndMultiwaySharedAxis) {
  std::array<double, 6> a{1, 2, 3, 4, 5, 6}, b{2, 3, 4, 5, 6, 7};
  std::array<double, 3> c{3, 2, 1}, out{};
  NDArray<double, 2> av(a, {3, 2}), bv(b, {3, 2});
  NDArray<double, 1> cv(c, {3});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst(),
                          cv.AsDynamic().AsConst()};
  const std::array al{std::numeric_limits<int>::min(), 42};
  const std::array cl{std::numeric_limits<int>::min()};
  const std::array<std::span<const int>, 3> labels{al, al, cl};
  EinsumPlan<double> plan(SystemAllocator(), labels, cl, inputs);
  auto work =
      Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
  ASSERT_TRUE(work);
  plan.Execute(inputs, NDArray<double, 1>(out, {3}), work.Value().Span());
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(out[i],
              (a[i * 2] * b[i * 2] + a[i * 2 + 1] * b[i * 2 + 1]) * c[i]);
  }
}
TEST(Einsum, EmptyReductionScalarAndOuterProduct) {
  NDArray<double, 2> a({}, {2, 0}), b({}, {0, 3});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  std::array<double, 6> result;
  result.fill(std::numeric_limits<double>::quiet_NaN());
  RunEinsum("ik,kj->ij", inputs, NDArray<double, 2>(result, {2, 3}));
  for (auto v : result) {
    EXPECT_EQ(v, 0);
  }
  std::array<double, 2> x{2, 3};
  std::array<double, 3> y{4, 5, 6};
  NDArray<double, 1> xv(x, {2}), yv(y, {3});
  RunEinsum("i,j->ij",
            std::array{xv.AsDynamic().AsConst(), yv.AsDynamic().AsConst()},
            NDArray<double, 2>(result, {2, 3}));
  EXPECT_EQ(result, (std::array{8., 10., 12., 12., 15., 18.}));
  double scalar = 4, output = 1;
  NDArray<double, 0> sv(std::span(&scalar, 1), {});
  RunEinsum("->", std::array{sv.AsDynamic().AsConst()},
            NDArray<double, 0>(std::span(&output, 1), {}));
  EXPECT_EQ(output, 4);
  const std::array scalar_inputs{sv.AsDynamic().AsConst()};
  for (auto expression : {"...->...", "...->", "->..."}) {
    EXPECT_THROW(
        (EinsumPlan<double>(SystemAllocator(), expression, scalar_inputs)),
        ArrayError);
  }
}
TEST(Einsum, FailuresPreserveOutputAndReleaseMetadata) {
  std::array<double, 4> data{1, 2, 3, 4}, out{71, 71, 71, 71};
  NDArray<double, 2> a(data, {2, 2}), c(out, {2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), a.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  for (auto expr :
       {"ij,jk->ikx", "ij,jk->ii", "ij->i", "i..,jk->ik", "ij,jk->ik->ik"}) {
    EXPECT_THROW((EinsumPlan<double>(budget.GetAllocator(), expr, inputs)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  EXPECT_THROW(
      (EinsumPlan<double>(budget.GetAllocator(), "ij,jk->ik", inputs, 0)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  EinsumPlan<double> plan(budget.GetAllocator(), "ij,jk->ik", inputs);
  EXPECT_THROW(plan.Execute(inputs, c, {}), ArrayError);
  EXPECT_THROW(plan.Execute(inputs, c, std::span<double>(data)), ArrayError);
  auto work =
      Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
  ASSERT_TRUE(work);
  EXPECT_THROW(plan.Execute(inputs, a, work.Value().Span()), ArrayError);
  auto changed = a.TransposeView({1, 0});
  const std::array different{changed.AsDynamic().AsConst(),
                             a.AsDynamic().AsConst()};
  EXPECT_THROW(plan.Execute(different, c, work.Value().Span()), ArrayError);
  EXPECT_EQ(out, (std::array{71., 71., 71., 71.}));
}
TEST(Einsum, PlanOwnsMetadataAndCanRebindData) {
  std::array<double, 4> a{1, 2, 3, 4}, b{5, 6, 7, 8}, c{};
  std::array<std::size_t, 2> shape{2, 2};
  std::array<std::ptrdiff_t, 2> strides{2, 1};
  std::array inputs{NDArray<const double>(a, shape, strides),
                    NDArray<const double>(b, shape, strides)};
  EinsumPlan<double> plan(SystemAllocator(), "ij,jk->ik", inputs);
  auto work =
      Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
  ASSERT_TRUE(work);
  shape[0] = 0;
  strides[0] = 99;
  NDArray<double, 2> av(a, {2, 2}), bv(b, {2, 2});
  inputs = {bv.AsDynamic().AsConst(), av.AsDynamic().AsConst()};
  plan.Execute(inputs, NDArray<double, 2>(c, {2, 2}), work.Value().Span());
  EXPECT_EQ(c, (std::array{23., 34., 31., 46.}));
}
TEST(Einsum, DynamicProgrammingBeatsGreedyCounterexample) {
  std::array<double, 8> a{};
  std::array<double, 4> b{};
  std::array<double, 20> c{};
  std::array<double, 40> d{};
  a.fill(1);
  b.fill(2);
  c.fill(3);
  d.fill(4);
  NDArray<double, 2> av(a, {4, 2}), bv(b, {2, 2}), cv(c, {2, 10}),
      dv(d, {10, 4});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst(),
                          cv.AsDynamic().AsConst(), dv.AsDynamic().AsConst()};
  EinsumPlan<double> optimal(SystemAllocator(), "ab,bc,cd,de->ae", inputs);
  EinsumPlan<double> greedy(SystemAllocator(), "ab,bc,cd,de->ae", inputs,
                            kMaxAllocation, EinsumOptimize::kGreedy);
  EXPECT_EQ(optimal.Operations(), 256);
  EXPECT_EQ(greedy.Operations(), 512);
  std::array<double, 16> output{};
  auto work =
      Buffer<double>::Create(SystemAllocator(), optimal.WorkspaceElements());
  ASSERT_TRUE(work);
  optimal.Execute(inputs, NDArray<double, 2>(output, {4, 4}),
                  work.Value().Span());
  for (auto value : output) {
    EXPECT_EQ(value, 960);
  }
}
TEST(Einsum, WorkspaceBudgetSelectsMoreExpensiveFeasiblePath) {
  BudgetAllocator budget(SystemAllocator());
  std::array<double, 6> a{};
  std::array<double, 96> b{};
  std::array<double, 256> c{};
  a.fill(1);
  b.fill(2);
  c.fill(3);
  NDArray<double, 2> av(a, {2, 3}), bv(b, {3, 32}), cv(c, {32, 8});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst(),
                          cv.AsDynamic().AsConst()};
  {
    EinsumPlan<double> unconstrained(budget.GetAllocator(), "ab,bc,cd->ad",
                                     inputs);
    EXPECT_EQ(unconstrained.Operations(), 1408);
    EXPECT_EQ(unconstrained.WorkspaceElements(), 80);
    for (auto optimizer :
         {EinsumOptimize::kAuto, EinsumOptimize::kDynamicProgramming}) {
      EinsumPlan<double> constrained(budget.GetAllocator(), "ab,bc,cd->ad",
                                     inputs, 40 * sizeof(double), optimizer);
      EXPECT_EQ(constrained.Operations(), 1632);
      EXPECT_EQ(constrained.WorkspaceElements(), 40);
      std::array<double, 42> scratch{};
      scratch.front() = 71;
      scratch.back() = 73;
      std::array<double, 16> output{};
      const auto allocations = budget.Stats().allocations;
      constrained.Execute(inputs, NDArray<double, 2>(output, {2, 8}),
                          std::span<double>(scratch).subspan(1, 40));
      for (double value : output) {
        EXPECT_EQ(value, 576);
      }
      EXPECT_EQ(scratch.front(), 71);
      EXPECT_EQ(scratch.back(), 73);
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
    EXPECT_THROW((EinsumPlan<double>(budget.GetAllocator(), "ab,bc,cd->ad",
                                     inputs, 40 * sizeof(double) - 1)),
                 ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, BudgetSearchIncludesComplexPackingAndOperandOrientation) {
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  std::array<T, 6> a{};
  std::array<T, 96> b{};
  std::array<T, 256> c{};
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = T(static_cast<double>(i % 3) - 1, .25);
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = T(static_cast<double>(i % 5) - 2, -.5);
  }
  for (std::size_t i = 0; i < c.size(); ++i) {
    c[i] = T(static_cast<double>(i % 7) - 3, .125);
  }
  NDArray<T, 2> av(a, {2, 3}), cv(c, {32, 8});
  // Positive strides permit a zero-pack path only by changing operand
  // orientation; negative strides force packing whose 96 elements must also fit
  // the budget.
  for (bool reversed : {false, true}) {
    NDArray<T, 2> bv(b, {3, 32}, {32, reversed ? -1 : 1}, reversed ? 31 : 0);
    const auto conjugated = bv.Conjugate();
    const std::array inputs{av.AsDynamic().AsConst(), conjugated.AsDynamic(),
                            cv.AsDynamic().AsConst()};
    const std::size_t elements = reversed ? 136 : 40;
    EinsumPlan<T> plan(budget.GetAllocator(), "ab,bc,cd->ad", inputs,
                       elements * sizeof(T));
    EXPECT_EQ(plan.WorkspaceElements(), elements);
    EXPECT_EQ(plan.Operations(), 1632);
    std::array<T, 138> scratch{};
    scratch.front() = T(71);
    scratch[elements + 1] = T(73);
    std::array<T, 32> data{};
    NDArray<T, 2> output(data, {2, 8}, {16, -2}, 14);
    FillInto(output, T(2, -1));
    const auto allocations = budget.Stats().allocations;
    plan.Execute(inputs, output, std::span<T>(scratch).subspan(1, elements),
                 T(.5), T(2));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        T reference{};
        for (std::size_t k = 0; k < 3; ++k) {
          for (std::size_t l = 0; l < 32; ++l) {
            reference += av.At({i, k}) * conjugated.At({k, l}) * cv.At({l, j});
          }
        }
        EXPECT_LT(std::abs(output.At({i, j}) - (T(.5) * reference + T(4, -2))),
                  1e-11);
      }
    }
    EXPECT_EQ(scratch.front(), T(71));
    EXPECT_EQ(scratch[elements + 1], T(73));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, BudgetSearchRetainsUnaryIntermediates) {
  BudgetAllocator budget(SystemAllocator());
  std::array<double, 6> a{};
  std::array<double, 96> b{};
  std::array<double, 512> c{};
  a.fill(1);
  b.fill(2);
  c.fill(3);
  NDArray<double, 2> av(a, {2, 3}), bv(b, {3, 32});
  NDArray<double, 3> cv(c, {32, 8, 2});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst(),
                          cv.AsDynamic().AsConst()};
  {
    EinsumPlan<double> original(budget.GetAllocator(), "ab,bc,cde->ad", inputs);
    EXPECT_EQ(original.WorkspaceElements(), 336);
    EinsumPlan<double> constrained(budget.GetAllocator(), "ab,bc,cde->ad",
                                   inputs, 280 * sizeof(double));
    EXPECT_EQ(constrained.WorkspaceElements(), 280);
    EXPECT_EQ(constrained.Operations(), 2144);
    std::array<double, 280> scratch{};
    std::array<double, 16> output{};
    constrained.Execute(inputs, NDArray<double, 2>(output, {2, 8}), scratch);
    for (double value : output) {
      EXPECT_EQ(value, 1152);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, TensorNetworksMatchIndependentIndexEnumeration) {
  for (std::string_view expression :
       {"mi,na,mnkl,kj,lb->iajb", "ij,jk,kl,lm->im", "abc,acd,bd->",
        "ii,ij,jk->k", "abc,cbd->da", "ab,bc,ca->", "abc,bd,ce->ade",
        "ab,ab,ab->", "ij,kl->ik", "imjn,lnkm->ijkl"}) {
    SCOPED_TRACE(expression);
    PmrResource resource(SystemAllocator());
    std::pmr::vector<NDArray<const double>> inputs(&resource);
    std::array<std::array<double, 256>, 5> storage{};
    std::array<std::array<std::size_t, 8>, 5> shape{};
    std::array<std::array<std::ptrdiff_t, 8>, 5> strides{};
    std::array<std::string_view, 5> labels{};
    std::array<int, 128> axis;
    axis.fill(-1);
    std::size_t rank = 0;
    const auto arrow = expression.find("->");
    const auto output_labels = expression.substr(arrow + 2);
    std::size_t begin = 0;
    while (begin <= arrow) {
      auto end = expression.find(',', begin);
      if (end == std::string_view::npos || end > arrow) {
        end = arrow;
      }
      const auto operand = inputs.size();
      labels[operand] = expression.substr(begin, end - begin);
      auto dims = std::span(shape[operand]).first(labels[operand].size());
      std::fill(dims.begin(), dims.end(), 2);
      auto steps = std::span(strides[operand]).first(dims.size());
      ContiguousStrides(dims, steps);
      for (auto label : labels[operand]) {
        if (axis[static_cast<unsigned char>(label)] < 0) {
          axis[static_cast<unsigned char>(label)] = static_cast<int>(rank++);
        }
      }
      for (std::size_t i = 0; i < storage[operand].size(); ++i) {
        storage[operand][i] =
            static_cast<double>((i * 7 + operand * 3) % 11) - 5;
      }
      inputs.emplace_back(storage[operand], dims, steps);
      if (end == arrow) {
        break;
      }
      begin = end + 1;
    }
    std::array<double, 256> expected{}, output{};
    const auto index = [&](std::string_view term, std::size_t assignment) {
      std::size_t result = 0;
      for (auto label : term) {
        result = result * 2 +
                 ((assignment >> axis[static_cast<unsigned char>(label)]) & 1);
      }
      return result;
    };
    for (std::size_t assignment = 0; assignment < (std::size_t{1} << rank);
         ++assignment) {
      double product = 1;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        product *= storage[i][index(labels[i], assignment)];
      }
      expected[index(output_labels, assignment)] += product;
    }
    std::array<std::size_t, 8> dims{};
    std::array<std::ptrdiff_t, 8> steps{};
    auto output_shape = std::span(dims).first(output_labels.size());
    std::fill(output_shape.begin(), output_shape.end(), 2);
    auto output_strides = std::span(steps).first(output_labels.size());
    ContiguousStrides(output_shape, output_strides);
    for (auto mode :
         {EinsumOptimize::kGreedy, EinsumOptimize::kDynamicProgramming}) {
      EinsumPlan<double> plan(SystemAllocator(), expression, inputs,
                              kMaxAllocation, mode);
      auto work =
          Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
      ASSERT_TRUE(work);
      output.fill(0);
      plan.Execute(inputs,
                   NDArray<double>(output, output_shape, output_strides),
                   work.Value().Span());
      for (std::size_t i = 0; i < ArrayProduct(output_shape); ++i) {
        EXPECT_EQ(output[i], expected[i]);
      }
    }
  }
}
TEST(Einsum, MetadataDoesNotUseDefaultPmrResource) {
  struct Restore {
    Restore() = default;
    Restore(const Restore&) = delete;
    Restore& operator=(const Restore&) = delete;
    std::pmr::memory_resource* previous =
        std::pmr::set_default_resource(std::pmr::null_memory_resource());
    ~Restore() {
      std::pmr::set_default_resource(previous);
    }
  } restore;
  std::array<double, 4> a{1, 2, 3, 4}, b{};
  NDArray<double, 2> av(a, {2, 2});
  RunEinsum("ij,jk->ik",
            std::array{av.AsDynamic().AsConst(), av.AsDynamic().AsConst()},
            NDArray<double, 2>(b, {2, 2}));
  EXPECT_EQ(b, (std::array{7., 10., 15., 22.}));
  constexpr auto compiled = MakeEinsumPlan(
      MakeEinsumPath<double>("ij,jk->ik", std::array<std::size_t, 2>{2, 2},
                             std::array<std::size_t, 2>{2, 2}));
  std::array<double, compiled.WorkspaceElements()> scratch{};
  compiled.Execute(
      std::array{av.AsDynamic().AsConst(), av.AsDynamic().AsConst()},
      NDArray<double, 2>(b, {2, 2}), scratch);
  EXPECT_EQ(b, (std::array{7., 10., 15., 22.}));
  BudgetAllocator budget(SystemAllocator(), 0);
  const std::array inputs{av.AsDynamic().AsConst()};
  EXPECT_THROW((EinsumPlan<double>(budget.GetAllocator(), "ii->", inputs)),
               std::bad_alloc);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, BroadcastDimensionsOfOneAndMissingEllipsisAxes) {
  std::array<double, 3> a{2, 3, 4};
  std::array<double, 6> b{1, 2, 3, 4, 5, 6}, out{};
  NDArray<double, 2> av(a, {1, 3}), bv(b, {2, 3});
  RunEinsum("...i,...i->...i",
            std::array{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst()},
            NDArray<double, 2>(out, {2, 3}));
  EXPECT_EQ(out, (std::array{2., 6., 12., 8., 15., 24.}));
  double scalar = 2;
  NDArray<double, 0> sv(std::span(&scalar, 1), {});
  RunEinsum(",...i->...i",
            std::array{sv.AsDynamic().AsConst(), bv.AsDynamic().AsConst()},
            NDArray<double, 2>(out, {2, 3}));
  EXPECT_EQ(out, (std::array{2., 4., 6., 8., 10., 12.}));
}
TEST(Einsum, LargerNetworkReusesIntermediateCapacity) {
  PmrResource resource(SystemAllocator());
  std::pmr::vector<NDArray<const double>> inputs(&resource);
  std::pmr::vector<std::span<const int>> labels(&resource);
  double value = 2, result = 0;
  NDArray<double, 0> scalar(std::span(&value, 1), {});
  for (int i = 0; i < 20; ++i) {
    inputs.push_back(scalar.AsDynamic().AsConst());
    labels.emplace_back();
  }
  EinsumPlan<double> plan(SystemAllocator(), labels, {}, inputs,
                          2 * sizeof(double));
  EXPECT_EQ(plan.WorkspaceElements(), 2);
  EXPECT_EQ(plan.Steps(), 19);
  std::array<double, 2> scratch{};
  plan.Execute(inputs, NDArray<double, 0>(std::span(&result, 1), {}), scratch);
  EXPECT_EQ(result, 1048576);
}
TEST(Einsum, ImmutablePlanExecutesWithIndependentConcurrentWorkspaces) {
  std::array<double, 4> a{1, 2, 3, 4}, b{5, 6, 7, 8}, first{}, second{};
  NDArray<double, 2> av(a, {2, 2}), bv(b, {2, 2});
  const std::array inputs{av.AsDynamic().AsConst(), bv.AsDynamic().AsConst()};
  const EinsumPlan<double> plan(SystemAllocator(), "ij,jk->ik", inputs);
  std::array<double, 32> scratch1{}, scratch2{};
  ASSERT_LE(plan.WorkspaceElements(), scratch1.size());
  const auto concurrent = [&](const auto& prepared) {
    std::jthread one([&] {
      prepared.Execute(inputs, NDArray<double, 2>(first, {2, 2}), scratch1);
    });
    std::jthread two([&] {
      prepared.Execute(inputs, NDArray<double, 2>(second, {2, 2}), scratch2);
    });
    one.join();
    two.join();
    EXPECT_EQ(first, (std::array{19., 22., 43., 50.}));
    EXPECT_EQ(second, first);
  };
  concurrent(plan);
  constexpr auto compiled = MakeEinsumPlan(
      MakeEinsumPath<double>("ij,jk->ik", std::array<std::size_t, 2>{2, 2},
                             std::array<std::size_t, 2>{2, 2}));
  concurrent(compiled);
}

TEST(Einsum, AutomaticScheduleHonorsWorkspaceAndThreadBudget) {
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  auto aa =
      Buffer<T>::Create(budget.GetAllocator(), std::size_t{8} * 32 * 24 * 4);
  auto bb =
      Buffer<T>::Create(budget.GetAllocator(), std::size_t{8} * 4 * 32 * 24);
  auto yy = Buffer<T>::Create(budget.GetAllocator(), std::size_t{8} * 32 * 32);
  auto rr = Buffer<T>::Create(budget.GetAllocator(), std::size_t{8} * 32 * 32);
  ASSERT_TRUE(aa && bb && yy && rr);
  for (std::size_t i = 0; i < aa.Value().Size(); ++i) {
    aa.Value().Data()[i] =
        T(static_cast<double>(i % 7) / 9, static_cast<double>(i % 5) / 7);
    bb.Value().Data()[i] =
        T(static_cast<double>(i % 11) / 13, -static_cast<double>(i % 3) / 5);
  }
  NDArray<T, 4> a(aa.Value().Span(), {8, 32, 24, 4}),
      b(bb.Value().Span(), {8, 4, 32, 24});
  NDArray<T, 3> y(yy.Value().Span(), {8, 32, 32}),
      r(rr.Value().Span(), {8, 32, 32});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().Conjugate()};
  EinsumPlan<T> serial(budget.GetAllocator(), "bikl,bljk->bij", inputs);
  auto baseline_work =
      Buffer<T>::Create(budget.GetAllocator(), serial.WorkspaceElements());
  ASSERT_TRUE(baseline_work);
  serial.Execute(inputs, r, baseline_work.Value().Span());
  for (auto mode : {EinsumThreading::kAuto, EinsumThreading::kBatch,
                    EinsumThreading::kGemm, EinsumThreading::kSerial}) {
    for (int threads : {1, 3, 4}) {
      EinsumPlan<T> plan(budget.GetAllocator(), "bikl,bljk->bij", inputs,
                         kMaxAllocation, EinsumOptimize::kAuto,
                         {threads, mode});
      const auto schedule = plan.Schedule(0);
      EXPECT_GE(schedule.threads, 1);
      EXPECT_LE(schedule.threads, threads);
#ifdef _OPENMP
      if (threads == 4 && mode == EinsumThreading::kAuto) {
        EXPECT_EQ(schedule.threading, EinsumThreading::kBatch);
      }
#endif
      auto scratch =
          Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements());
      ASSERT_TRUE(scratch);
      const auto allocations = budget.Stats().allocations;
#if defined(AUTOQC_BLAS_THREADED)
      const auto previous = mkl_get_max_threads();
#endif
      plan.Execute(inputs, y, scratch.Value().Span());
      EXPECT_EQ(budget.Stats().allocations, allocations);
#if defined(AUTOQC_BLAS_THREADED)
      EXPECT_EQ(mkl_get_max_threads(), previous);
#endif
      for (std::size_t i = 0; i < yy.Value().Size(); ++i) {
        ASSERT_LT(std::abs(yy.Value().Data()[i] - rr.Value().Data()[i]), 1e-11);
      }
    }
  }
  EinsumPlan<T> limited(budget.GetAllocator(), "bikl,bljk->bij", inputs,
                        serial.WorkspaceBytes(), EinsumOptimize::kAuto, {4});
  EXPECT_LE(limited.WorkspaceBytes(), serial.WorkspaceBytes());
  limited.Execute(inputs, y, baseline_work.Value().Span());
  for (std::size_t i = 0; i < yy.Value().Size(); ++i) {
    ASSERT_LT(std::abs(yy.Value().Data()[i] - rr.Value().Data()[i]), 1e-11);
  }
}

TEST(Einsum, LargeGemmScheduleAndInvalidExecutionPolicy) {
  auto data = Buffer<double>::Create(SystemAllocator(), std::size_t{256} * 256);
  ASSERT_TRUE(data);
  NDArray<double, 2> a(data.Value().Span(), {256, 256});
  const std::array inputs{a.AsDynamic().AsConst(), a.AsDynamic().AsConst()};
  EinsumPlan<double> plan(SystemAllocator(), "ik,kj->ij", inputs,
                          kMaxAllocation, EinsumOptimize::kAuto, {16});
#if defined(AUTOQC_BLAS_THREADED)
  EXPECT_EQ(plan.Schedule(0).threading, EinsumThreading::kGemm);
  EXPECT_EQ(plan.Schedule(0).threads, 16);
#else
  EXPECT_EQ(plan.Schedule(0).threads, 1);
#endif
  EXPECT_THROW(plan.Schedule(1), ArrayError);
  EXPECT_THROW((EinsumPlan<double>(SystemAllocator(), "ik,kj->ij", inputs,
                                   kMaxAllocation, EinsumOptimize::kAuto, {0})),
               ArrayError);
  EXPECT_THROW(
      (EinsumPlan<double>(
          SystemAllocator(), "ik,kj->ij", inputs, kMaxAllocation,
          EinsumOptimize::kAuto,
          // Intentionally invalid policy tests the public rejection contract.
          // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
          {4, static_cast<EinsumThreading>(99)})),
      ArrayError);
}

#if defined(_OPENMP) && defined(AUTOQC_BLAS_THREADED)
TEST(Einsum, ExistingOpenMpTeamRestoresWorkerThreadSettings) {
  auto aa = Buffer<double>::Create(SystemAllocator(), std::size_t{128} * 128);
  auto yy =
      Buffer<double>::Create(SystemAllocator(), std::size_t{2} * 128 * 128);
  ASSERT_TRUE(aa && yy);
  std::fill(aa.Value().Span().begin(), aa.Value().Span().end(), .5);
  NDArray<double, 2> a(aa.Value().Span(), {128, 128});
  const std::array inputs{a.AsDynamic().AsConst(), a.AsDynamic().AsConst()};
  const EinsumPlan<double> plan(SystemAllocator(), "ik,kj->ij", inputs,
                                kMaxAllocation, EinsumOptimize::kAuto, {16});
  auto scratch = Buffer<double>::Create(
      SystemAllocator(), std::size_t{2} * plan.WorkspaceElements());
  ASSERT_TRUE(scratch);
  std::array<int, 2> before{}, after{};
#pragma omp parallel for num_threads(2)
  for (int i = 0; i < 2; ++i) {
    before[i] = mkl_get_max_threads();
    plan.Execute(inputs,
                 NDArray<double, 2>(yy.Value().Span().subspan(
                                        static_cast<std::size_t>(i) * 128 * 128,
                                        std::size_t{128} * 128),
                                    {128, 128}),
                 scratch.Value().Span().subspan(i * plan.WorkspaceElements(),
                                                plan.WorkspaceElements()));
    after[i] = mkl_get_max_threads();
  }
  EXPECT_EQ(before, after);
  for (auto value : yy.Value().Span()) {
    EXPECT_EQ(value, 32.);
  }
}
#endif

TEST(Einsum, FinalGemmAndPackedNegativeStridePreserveScaling) {
  using T = std::complex<double>;
  std::array<T, 30> av{};
  std::array<T, 45> bv{};
  for (std::size_t i = 0; i < av.size(); ++i) {
    av[i] = T(static_cast<double>(i % 7) / 9, -static_cast<double>(i % 5) / 7);
  }
  for (std::size_t i = 0; i < bv.size(); ++i) {
    bv[i] = T(static_cast<double>(i % 11) / 13, static_cast<double>(i % 3) / 5);
  }
  NDArray<T, 3> a(av, {2, 3, 5}), b(bv, {5, 3, 3});
  for (bool reverse : {false, true}) {
    const auto input =
        reverse ? a.SliceAxis(2, NDArraySlice::Range({}, {}, -1)).Conjugate()
                : a.Conjugate();
    const std::array inputs{input.AsDynamic(), b.AsDynamic().AsConst()};
    EinsumPlan<T> plan(SystemAllocator(), "ikl,ljk->ij", inputs);
    auto scratch =
        Buffer<T>::Create(SystemAllocator(), plan.WorkspaceElements());
    ASSERT_TRUE(scratch);
    const T alpha(.5, -.2), beta(.3, .1);
    for (auto strides :
         {std::array<std::ptrdiff_t, 2>{3, 1}, {5, 1}, {5, -1}}) {
      std::array<T, 10> storage;
      storage.fill(T(std::numeric_limits<double>::quiet_NaN(), 0));
      NDArray<T, 2> output(storage, {2, 3}, strides, strides[1] < 0 ? 2 : 0);
      plan.Execute(inputs, output, scratch.Value().Span(), alpha, T{});
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          T sum{};
          for (std::size_t k = 0; k < 3; ++k) {
            for (std::size_t l = 0; l < 5; ++l) {
              sum += input.At({i, k, l}) * b.At({l, j, k});
            }
          }
          EXPECT_LT(std::abs(output.At({i, j}) - alpha * sum), 1e-12);
        }
      }
      plan.Execute(inputs, output, scratch.Value().Span(), alpha, beta);
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          T sum{};
          for (std::size_t k = 0; k < 3; ++k) {
            for (std::size_t l = 0; l < 5; ++l) {
              sum += input.At({i, k, l}) * b.At({l, j, k});
            }
          }
          EXPECT_LT(
              std::abs(output.At({i, j}) - (alpha * sum + beta * alpha * sum)),
              1e-12);
        }
      }
    }
  }
}
TEST(Einsum, ParallelPackingPreservesConjugationAndNegativeStrides) {
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  {
    auto aa =
        Buffer<T>::Create(budget.GetAllocator(), std::size_t{48} * 24 * 32);
    auto bb =
        Buffer<T>::Create(budget.GetAllocator(), std::size_t{32} * 12 * 24);
    ASSERT_TRUE(aa && bb);
    for (std::size_t i = 0; i < aa.Value().Size(); ++i) {
      aa.Value().Data()[i] =
          T(static_cast<double>(i % 7) / 9, static_cast<double>(i % 5) / 7);
    }
    for (std::size_t i = 0; i < bb.Value().Size(); ++i) {
      bb.Value().Data()[i] =
          T(static_cast<double>(i % 11) / 13, -static_cast<double>(i % 3) / 5);
    }
    NDArray<T, 3> a(aa.Value().Span(), {48, 24, 32}),
        b(bb.Value().Span(), {32, 12, 24});
    const auto input =
        a.SliceAxis(2, NDArraySlice::Range({}, {}, -1)).Conjugate();
    const std::array inputs{input.AsDynamic(), b.AsDynamic().AsConst()};
    EinsumPlan<T> plan(budget.GetAllocator(), "ikl,ljk->ij", inputs,
                       kMaxAllocation, EinsumOptimize::kAuto,
                       {4, EinsumThreading::kGemm});
    auto scratch =
        Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements() + 2);
    ASSERT_TRUE(scratch);
    scratch.Value().Span().front() = scratch.Value().Span().back() =
        T(123, 456);
    std::array<T, std::size_t{48} * 12> values{};
    values.fill(T(.2, -.3));
    NDArray<T, 2> output(values, {48, 12}, {12, -1}, 11);
    const T alpha(.5, -.2), beta(.3, .1);
    const auto allocations = budget.Stats().allocations;
    plan.Execute(inputs, output,
                 scratch.Value().Span().subspan(1, plan.WorkspaceElements()),
                 alpha, beta);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_EQ(scratch.Value().Span().front(), T(123, 456));
    EXPECT_EQ(scratch.Value().Span().back(), T(123, 456));
    for (std::size_t i = 0; i < 48; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        T sum{};
        for (std::size_t k = 0; k < 24; ++k) {
          for (std::size_t l = 0; l < 32; ++l) {
            sum += input.At({i, k, l}) * b.At({l, j, k});
          }
        }
        EXPECT_LT(std::abs(output.At({i, j}) - alpha * sum - beta * T(.2, -.3)),
                  2e-11);
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(Einsum, PackedFinalAxesFollowOutputOrder) {
  using T = std::complex<double>;
  std::array<T, std::size_t{2} * 3 * 4 * 5> aa{};
  std::array<T, std::size_t{6} * 5 * 7 * 3> bb{};
  std::array<T, std::size_t{2} * 4 * 7 * 6> yy{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    aa[i] = T(static_cast<double>(i % 7), static_cast<double>(i % 5));
  }
  for (std::size_t i = 0; i < bb.size(); ++i) {
    bb[i] = T(static_cast<double>(i % 11), -static_cast<double>(i % 3));
  }
  NDArray<T, 4> a(aa, {2, 3, 4, 5}), b(bb, {6, 5, 7, 3});
  const std::array inputs{a.AsDynamic().Conjugate(), b.AsDynamic().AsConst()};
  for (auto strides :
       {std::array<std::ptrdiff_t, 4>{168, 42, 6, 1}, {168, 42, 6, -1}}) {
    yy.fill(T(2, 3));
    NDArray<T, 4> output(yy, {2, 4, 7, 6}, strides, strides[3] < 0 ? 5 : 0);
    RunEinsum("imjn,lnkm->ijkl", inputs, output, T(.5, -.25), T(.25, .5));
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        for (std::size_t k = 0; k < 7; ++k) {
          for (std::size_t l = 0; l < 6; ++l) {
            T sum{};
            for (std::size_t m = 0; m < 3; ++m) {
              for (std::size_t n = 0; n < 5; ++n) {
                sum += std::conj(a.At({i, m, j, n})) * b.At({l, n, k, m});
              }
            }
            EXPECT_EQ(output.At({i, j, k, l}),
                      T(.5, -.25) * sum + T(.25, .5) * T(2, 3));
          }
        }
      }
    }
  }
}
TEST(Einsum, LargeFinalCopyPreservesConjugationScalingAndStrides) {
  using T = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  {
    auto aa = Buffer<T>::Create(budget.GetAllocator(), std::size_t{129} * 257);
    auto yy = Buffer<T>::Create(budget.GetAllocator(), std::size_t{257} * 259);
    ASSERT_TRUE(aa && yy);
    for (std::size_t i = 0; i < aa.Value().Size(); ++i) {
      aa.Value().Data()[i] =
          T(static_cast<double>(i % 7) / 8, -static_cast<double>(i % 5) / 4);
    }
    NDArray<T, 2> a(aa.Value().Span(), {129, 257});
    const std::array inputs{a.AsDynamic().Conjugate()};
    for (std::string_view expression : {"ji->ij", "ij->ij"}) {
      for (auto mode : {EinsumThreading::kAuto, EinsumThreading::kSerial}) {
        EinsumPlan<T> plan(budget.GetAllocator(), expression, inputs,
                           kMaxAllocation, EinsumOptimize::kAuto, {4, mode});
        auto work =
            Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements());
        ASSERT_TRUE(work);
        const auto shape = plan.OutputShape();
        for (bool reversed : {false, true}) {
          NDArray<T, 2> output(
              yy.Value().Span(), {shape[0], shape[1]},
              {static_cast<std::ptrdiff_t>(shape[1] + (reversed ? 2 : 0)),
               reversed ? -1 : 1},
              reversed ? shape[1] - 1 : 0);
          for (T beta : {T{}, T(.25, .5)}) {
            const T initial =
                beta == T{} ? T(std::numeric_limits<double>::quiet_NaN(), 0)
                            : T(2, 3);
            std::fill(yy.Value().Span().begin(), yy.Value().Span().end(),
                      initial);
            const T alpha(.5, -.25);
            const auto allocations = budget.Stats().allocations;
            plan.Execute(inputs, output, work.Value().Span(), alpha, beta);
            EXPECT_EQ(budget.Stats().allocations, allocations);
            for (std::size_t i = 0; i < shape[0]; ++i) {
              for (std::size_t j = 0; j < shape[1]; ++j) {
                const T value =
                    expression == "ji->ij" ? a.At({j, i}) : a.At({i, j});
                EXPECT_EQ(output.At({i, j}),
                          alpha * std::conj(value) + beta * T(2, 3));
              }
            }
          }
        }
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, StaticPathParsesAndOptimizesAtCompileTime) {
  constexpr auto path = MakeEinsumPath<double>(
      "ab,bc,cd,de->ae", std::array<std::size_t, 2>{4, 2},
      std::array<std::size_t, 2>{2, 2}, std::array<std::size_t, 2>{2, 10},
      std::array<std::size_t, 2>{10, 4});
  static_assert(path.operations == 256 && path.order.size() == 3);
  static_assert(path.output_rank == 2 && path.output[0] == 'a');
  std::array<double, 8> aa{};
  std::array<double, 4> bb{};
  std::array<double, 20> cc{};
  std::array<double, 40> dd{};
  aa.fill(1);
  bb.fill(2);
  cc.fill(3);
  dd.fill(4);
  NDArray<double, 2> a(aa, {4, 2}), b(bb, {2, 2}), c(cc, {2, 10}),
      d(dd, {10, 4});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          c.AsDynamic().AsConst(), d.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  {
    auto mutable_path = path;
    EinsumPlan<double> compiled(budget.GetAllocator(), mutable_path, inputs);
    mutable_path.labels.fill(0);
    mutable_path.output.fill(0);
    EXPECT_EQ(compiled.Operations(), path.operations);
    auto work = Buffer<double>::Create(budget.GetAllocator(),
                                       compiled.WorkspaceElements());
    ASSERT_TRUE(work);
    std::array<double, 16> output{};
    const auto allocations = budget.Stats().allocations;
    compiled.Execute(inputs, NDArray<double, 2>(output, {4, 4}),
                     work.Value().Span());
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (double value : output) {
      EXPECT_EQ(value, 960);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  auto invalid = path;
  invalid.order[0] = {0, 0};
  EXPECT_THROW((EinsumPlan<double>(budget.GetAllocator(), invalid, inputs)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  auto different = inputs;
  // Same rank and storage size, different extents must not reuse the path.
  NDArray<double, 2> changed(aa, {2, 4});
  different[0] = changed.AsDynamic().AsConst();
  EXPECT_THROW((EinsumPlan<double>(budget.GetAllocator(), path, different)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(Einsum, StaticComplexPathUsesActualStridesAndWorkspace) {
  using T = std::complex<double>;
  constexpr auto path = MakeEinsumPath<T>(
      "mi,na,mnkl,kj,lb->iajb", std::array<std::size_t, 2>{2, 3},
      std::array<std::size_t, 2>{2, 4}, std::array<std::size_t, 4>{2, 2, 2, 2},
      std::array<std::size_t, 2>{2, 5}, std::array<std::size_t, 2>{2, 6});
  std::array<T, 16> aa{}, bb{}, gg{}, cc{}, dd{};
  for (std::size_t i = 0; i < 16; ++i) {
    aa[i] = T(static_cast<double>(i % 7) / 8, static_cast<double>(i % 3) / 4);
    bb[i] = T(static_cast<double>(i % 5) / 8, -static_cast<double>(i % 4) / 4);
    gg[i] = T(static_cast<double>(i % 11) / 8, static_cast<double>(i % 5) / 4);
    cc[i] = T(static_cast<double>(i % 3) / 8, static_cast<double>(i % 2) / 4);
    dd[i] = T(static_cast<double>(i % 2) / 8, -static_cast<double>(i % 5) / 4);
  }
  NDArray<T, 2> a(aa, {2, 3}), b(bb, {2, 4}), c(cc, {2, 5}), d(dd, {2, 6});
  NDArray<T, 4> g(gg, {2, 2, 2, 2});
  const auto reversed =
      g.SliceAxis(2, NDArraySlice::Range({}, {}, -1)).Conjugate();
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          reversed.AsDynamic(), c.AsDynamic().AsConst(),
                          d.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  {
    EinsumPlan<T> compiled(budget.GetAllocator(), path, inputs);
    EinsumPlan<T> dynamic(budget.GetAllocator(), "mi,na,mnkl,kj,lb->iajb",
                          inputs);
    EXPECT_EQ(compiled.Operations(), path.operations);
    EXPECT_EQ(compiled.Operations(), dynamic.Operations());
    EXPECT_EQ(compiled.WorkspaceElements(), dynamic.WorkspaceElements());
    auto work =
        Buffer<T>::Create(budget.GetAllocator(), compiled.WorkspaceElements());
    ASSERT_TRUE(work);
    std::array<T, 360> yy{}, rr{};
    yy.fill(T(2, 3));
    rr.fill(T(2, 3));
    NDArray<T, 4> output(yy, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
    NDArray<T, 4> reference(rr, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
    const auto allocations = budget.Stats().allocations;
    compiled.Execute(inputs, output, work.Value().Span(), T(.5, -.25),
                     T(.25, .5));
    dynamic.Execute(inputs, reference, work.Value().Span(), T(.5, -.25),
                    T(.25, .5));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < yy.size(); ++i) {
      EXPECT_LT(std::abs(yy[i] - rr[i]), 1e-11);
    }
    ASSERT_GT(compiled.WorkspaceBytes(), 0);
    EXPECT_THROW((EinsumPlan<T>(budget.GetAllocator(), path, inputs,
                                compiled.WorkspaceBytes() - 1)),
                 ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(Einsum, StaticPathSupportsEllipsisDiagonalUnaryBroadcastAndScalars) {
  constexpr auto batched = MakeEinsumPath<double>(
      "...ik,...kj->...ij", std::array<std::size_t, 4>{2, 3, 2, 4},
      std::array<std::size_t, 3>{3, 4, 5});
  static_assert(batched.operations == 480 && batched.output_rank == 4);
  constexpr auto diagonal =
      MakeEinsumPath<double>("ii,ij", std::array<std::size_t, 2>{3, 3},
                             std::array<std::size_t, 2>{3, 2});
  static_assert(diagonal.operations == 12 && diagonal.output_rank == 1 &&
                diagonal.output[0] == 'j');
  constexpr auto unary =
      MakeEinsumPath<double>("ijk->i", std::array<std::size_t, 3>{2, 3, 4});
  static_assert(unary.operations == 24);
  constexpr auto scalar =
      MakeEinsumPath<double>("->", std::array<std::size_t, 0>{});
  static_assert(scalar.output_rank == 0 && scalar.operations == 0);
  constexpr auto broadcast =
      MakeEinsumPath<double>("ij,jk->ik", std::array<std::size_t, 2>{2, 1},
                             std::array<std::size_t, 2>{3, 4});
  static_assert(broadcast.operations == 48);
  std::array<double, 60> aa{}, bb{}, yy{};
  aa.fill(2);
  bb.fill(3);
  NDArray<double, 4> a(aa, {2, 3, 2, 4});
  NDArray<double, 3> b(bb, {3, 4, 5});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  EinsumPlan<double> plan(SystemAllocator(), batched, inputs);
  auto work =
      Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
  ASSERT_TRUE(work);
  plan.Execute(inputs, NDArray<double, 4>(yy, {2, 3, 2, 5}),
               work.Value().Span());
  for (double value : yy) {
    EXPECT_EQ(value, 24);
  }
  NDArray<double, 2> square(aa, {3, 3}), matrix(bb, {3, 2});
  const std::array diagonal_inputs{square.AsDynamic().AsConst(),
                                   matrix.AsDynamic().AsConst()};
  EinsumPlan<double> diagonal_plan(SystemAllocator(), diagonal,
                                   diagonal_inputs);
  auto dw = Buffer<double>::Create(SystemAllocator(),
                                   diagonal_plan.WorkspaceElements());
  ASSERT_TRUE(dw);
  diagonal_plan.Execute(diagonal_inputs, NDArray<double, 1>(yy, {2}),
                        dw.Value().Span());
  EXPECT_EQ(yy[0], 18);
  EXPECT_EQ(yy[1], 18);
  NDArray<double, 3> tensor(aa, {2, 3, 4});
  const std::array unary_inputs{tensor.AsDynamic().AsConst()};
  EinsumPlan<double> unary_plan(SystemAllocator(), unary, unary_inputs);
  auto uw =
      Buffer<double>::Create(SystemAllocator(), unary_plan.WorkspaceElements());
  ASSERT_TRUE(uw);
  unary_plan.Execute(unary_inputs, NDArray<double, 1>(yy, {2}),
                     uw.Value().Span());
  EXPECT_EQ(yy[0], 24);
  EXPECT_EQ(yy[1], 24);
  double value = 7, result = 0;
  NDArray<double, 0> number(std::span(&value, 1), {});
  const std::array scalar_inputs{number.AsDynamic().AsConst()};
  EinsumPlan<double> scalar_plan(SystemAllocator(), scalar, scalar_inputs);
  scalar_plan.Execute(scalar_inputs,
                      NDArray<double, 0>(std::span(&result, 1), {}), {});
  EXPECT_EQ(result, 7);
  NDArray<double, 2> small(aa, {2, 1}), wide(bb, {3, 4});
  const std::array broadcast_inputs{small.AsDynamic().AsConst(),
                                    wide.AsDynamic().AsConst()};
  EinsumPlan<double> broadcast_plan(SystemAllocator(), broadcast,
                                    broadcast_inputs);
  auto bw = Buffer<double>::Create(SystemAllocator(),
                                   broadcast_plan.WorkspaceElements());
  ASSERT_TRUE(bw);
  broadcast_plan.Execute(broadcast_inputs, NDArray<double, 2>(yy, {2, 4}),
                         bw.Value().Span());
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(yy[i], 18);
  }
  const auto verify = [&](const auto& compiled, const auto& bound,
                          const auto& output, double expected) {
    std::array<double, 256> scratch{};
    ASSERT_LE(compiled.WorkspaceElements(), scratch.size());
    compiled.Execute(bound, output, scratch);
    for (std::size_t i = 0; i < output.Size(); ++i) {
      EXPECT_EQ(output.Read(output.LinearOffset(i)), expected);
    }
  };
  constexpr auto compiled_batch = MakeEinsumPlan(batched);
  constexpr auto compiled_diagonal = MakeEinsumPlan(diagonal);
  constexpr auto compiled_unary = MakeEinsumPlan(unary);
  constexpr auto compiled_scalar = MakeEinsumPlan(scalar);
  constexpr auto compiled_broadcast = MakeEinsumPlan(broadcast);
  verify(compiled_batch, inputs, NDArray<double, 4>(yy, {2, 3, 2, 5}), 24);
  verify(compiled_diagonal, diagonal_inputs, NDArray<double, 1>(yy, {2}), 18);
  verify(compiled_unary, unary_inputs, NDArray<double, 1>(yy, {2}), 24);
  verify(compiled_scalar, scalar_inputs,
         NDArray<double, 0>(std::span(&result, 1), {}), 7);
  verify(compiled_broadcast, broadcast_inputs, NDArray<double, 2>(yy, {2, 4}),
         18);
  constexpr auto empty = MakeEinsumPlan(
      MakeEinsumPath<double>("ik,kj->ij", std::array<std::size_t, 2>{2, 0},
                             std::array<std::size_t, 2>{0, 3}));
  NDArray<double, 2> empty_a({}, {2, 0}), empty_b({}, {0, 3});
  yy.fill(std::numeric_limits<double>::quiet_NaN());
  verify(
      empty,
      std::array{empty_a.AsDynamic().AsConst(), empty_b.AsDynamic().AsConst()},
      NDArray<double, 2>(yy, {2, 3}), 0);
}
template <class Real>
void CheckSimdUnitCopy() {
  using T = std::complex<Real>;
  using Bits =
      std::conditional_t<sizeof(Real) == 4, std::uint32_t, std::uint64_t>;
  struct alignas(64) Storage {
    Real padding{};
    std::array<T, 32> data{};
  } input, output;
  const std::array values{Real{},
                          -Real{},
                          Real{1},
                          Real{-1},
                          std::numeric_limits<Real>::quiet_NaN(),
                          std::numeric_limits<Real>::infinity(),
                          -std::numeric_limits<Real>::infinity(),
                          std::numeric_limits<Real>::denorm_min(),
                          std::numeric_limits<Real>::max()};
  for (std::size_t i = 0; i < input.data.size(); ++i) {
    input.data[i] =
        T(values[i % values.size()], values[(i * 3 + 1) % values.size()]);
  }
  for (std::size_t i = 1; i <= 8; ++i) {
    input.data[i] = T(Real(i + 1), -Real(i + 2));
  }
  input.data[1] =
      T(std::numeric_limits<Real>::max(), std::numeric_limits<Real>::min());
  const T guard(123, 456);
  for (bool conjugated : {false, true}) {
    for (std::size_t count : {0, 1, 3, 4, 5, 7, 8, 13, 19}) {
      output.data.fill(guard);
      NDArray<const T, 1> source(input.data, {count}, {1}, 1, conjugated);
      NDArray<T, 1> dest(output.data, {count}, {1}, 1);
      CopyInto(source, dest);
      EXPECT_EQ(output.data.front(), guard);
      EXPECT_EQ(output.data[count + 1], guard);
      for (std::size_t i = 0; i < count; ++i) {
        const T expected = T{1} * (conjugated ? std::conj(input.data[i + 1])
                                              : input.data[i + 1]);
        for (auto pair :
             {std::pair{output.data[i + 1].real(), expected.real()},
              std::pair{output.data[i + 1].imag(), expected.imag()}}) {
          if (std::isnan(pair.second)) {
            EXPECT_TRUE(std::isnan(pair.first));
          } else {
            EXPECT_EQ(std::bit_cast<Bits>(pair.first),
                      std::bit_cast<Bits>(pair.second));
          }
        }
      }
    }
  }
}
TEST(Einsum, SimdUnitCopyPreservesIeeeValuesAlignmentAndTails) {
  CheckSimdUnitCopy<float>();
  CheckSimdUnitCopy<double>();
}

template <class T>
void CheckCompiledAoMo() {
  // Dimensions alone construct the complete plan; no numerical input exists
  // yet.
  constexpr std::size_t nao = 2;
  constexpr auto path = MakeEinsumPath<T>(
      "mi,na,mnkl,kj,lb->iajb", std::array<std::size_t, 2>{nao, 3},
      std::array<std::size_t, 2>{nao, 4},
      std::array<std::size_t, 4>{nao, nao, nao, nao},
      std::array<std::size_t, 2>{nao, 5}, std::array<std::size_t, 2>{nao, 6});
  constexpr std::array<std::ptrdiff_t, 12> strides{3,  1, 4, 1, 8, 4,
                                                   -2, 1, 5, 1, 6, 1};
  constexpr bool complex = !std::is_arithmetic_v<T>;
  constexpr auto plan =
      MakeEinsumPlan(path, {4, EinsumThreading::kAuto}, kMaxAllocation, strides,
                     std::array{false, false, complex, false, false});
  static_assert(plan.Operations() == path.operations && plan.Steps() == 4);
  static_assert(plan.OutputShape()[0] == 3 && plan.OutputShape()[3] == 6);
  static_assert(plan.WorkspaceElements() > 0);
  static_assert(std::is_trivially_destructible_v<decltype(plan)>);
  std::array<T, 16> aa{}, bb{}, gg{}, cc{}, dd{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    const auto value = [&](std::size_t modulus, double imaginary) -> T {
      const double real = static_cast<double>(i % modulus) / 8 - .25;
      if constexpr (complex) {
        return {real, imaginary};
      } else {
        return real + imaginary;
      }
    };
    aa[i] = value(7, .25);
    bb[i] = value(5, -.125);
    gg[i] = value(11, static_cast<double>(i % 3) / 4);
    cc[i] = value(3, .375);
    dd[i] = value(2, -.25);
  }
  NDArray<T, 2> a(aa, {nao, 3}), b(bb, {nao, 4}), c(cc, {nao, 5}),
      d(dd, {nao, 6});
  NDArray<const T, 4> g(gg, {nao, nao, nao, nao}, {8, 4, -2, 1}, 2, complex);
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          g.AsDynamic().AsConst(), c.AsDynamic().AsConst(),
                          d.AsDynamic().AsConst()};
  std::array<T, 360> yy{}, rr{};
  NDArray<T, 4> output(yy, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  NDArray<T, 4> reference(rr, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  BudgetAllocator budget(SystemAllocator());
  {
    auto work =
        Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements());
    ASSERT_TRUE(work);
    EinsumPlan<T> runtime(budget.GetAllocator(), path, inputs, kMaxAllocation,
                          {4, EinsumThreading::kAuto});
    EXPECT_EQ(plan.WorkspaceBytes(), runtime.WorkspaceBytes());
    for (std::size_t step = 0; step < plan.Steps(); ++step) {
      EXPECT_EQ(plan.Schedule(step).threading,
                runtime.Schedule(step).threading);
      EXPECT_EQ(plan.Schedule(step).threads, runtime.Schedule(step).threads);
    }
    for (T alpha : {T{1}, T{.5}, T{0}}) {
      yy.fill(T{2});
      rr.fill(T{2});
      const auto allocations = budget.Stats().allocations;
      plan.Execute(inputs, output, work.Value().Span(), alpha, T{.25});
      runtime.Execute(inputs, reference, work.Value().Span(), alpha, T{.25});
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < yy.size(); ++i) {
        EXPECT_LT(std::abs(yy[i] - rr[i]), 1e-11);
      }
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t x = 0; x < 4; ++x) {
          for (std::size_t j = 0; j < 5; ++j) {
            for (std::size_t y = 0; y < 6; ++y) {
              T sum{};
              for (std::size_t m = 0; m < nao; ++m) {
                for (std::size_t n = 0; n < nao; ++n) {
                  for (std::size_t k = 0; k < nao; ++k) {
                    for (std::size_t l = 0; l < nao; ++l) {
                      sum += a.At({m, i}) * b.At({n, x}) * g.At({m, n, k, l}) *
                             c.At({k, j}) * d.At({l, y});
                    }
                  }
                }
              }
              EXPECT_LT(
                  std::abs(output.At({i, x, j, y}) - (alpha * sum + T{.5})),
                  1e-11);
            }
          }
        }
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, CompiledAoMoUsesOnlyDimensionsUntilExecution) {
  CheckCompiledAoMo<double>();
  CheckCompiledAoMo<std::complex<double>>();
}

TEST(Einsum, CompiledPlanValidatesBindingsBeforeWriting) {
  constexpr auto plan = MakeEinsumPlan(
      MakeEinsumPath<double>("ij,jk->ik", std::array<std::size_t, 2>{2, 2},
                             std::array<std::size_t, 2>{2, 2}));
  std::array<double, 4> aa{1, 2, 3, 4}, bb{5, 6, 7, 8}, yy{};
  NDArray<double, 2> a(aa, {2, 2}), b(bb, {2, 2}), output(yy, {2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  std::array<double, plan.WorkspaceElements()> work{};
  yy.fill(-9);
  EXPECT_THROW(
      plan.Execute(inputs, output, std::span(work).first(work.size() - 1)),
      ArrayError);
  auto changed = inputs;
  NDArray<double, 2> column_major(aa, {2, 2}, {1, 2});
  changed[0] = column_major.AsDynamic().AsConst();
  EXPECT_THROW(plan.Execute(changed, output, work), ArrayError);
  changed[0] = inputs[0].Conjugate();
  EXPECT_THROW(plan.Execute(changed, output, work), ArrayError);
  NDArray<double, 2> different_shape(aa, {1, 4});
  changed[0] = different_shape.AsDynamic().AsConst();
  EXPECT_THROW(plan.Execute(changed, output, work), ArrayError);
  EXPECT_THROW(plan.Execute(inputs, NDArray<double, 2>(yy, {1, 4}), work),
               ArrayError);
  EXPECT_THROW(plan.Execute(inputs, a, work), ArrayError);
  for (double value : yy) {
    EXPECT_EQ(value, -9);
  }
  EXPECT_EQ(aa, (std::array{1., 2., 3., 4.}));
  yy.fill(std::numeric_limits<double>::quiet_NaN());
  plan.Execute(inputs, output, work);
  EXPECT_EQ(yy, (std::array{19., 22., 43., 50.}));
  bb = {1, 0, 0, 1};
  plan.Execute(inputs, output, work);
  EXPECT_EQ(yy, aa);
}
TEST(Einsum, BoundedMetadataUsesLogicalSizeForSpansAndCopies) {
  ArrayEinsumVector<int, 5> values;
  values.push_back(7);
  values.push_back(9);
  const auto copy = values;
  EXPECT_EQ(std::span(values).size(), 2);
  EXPECT_EQ(std::span<const int>(copy).size(), 2);
  EXPECT_TRUE(std::ranges::equal(copy, std::array{7, 9}));
  values.resize(0);
  EXPECT_TRUE(std::span(values).empty());
  EXPECT_EQ(copy.size(), 2);
  ArrayEinsumVector<int, 0> empty;
  EXPECT_NE(empty.data(), nullptr);
  EXPECT_TRUE(std::span(empty).empty());
  EXPECT_THROW(empty.push_back(1), ArrayError);
}
TEST(Einsum, SharedParserCombinesEllipsisDiagonalBroadcastAndUnaryReduction) {
  constexpr auto path = MakeEinsumPath<double>(
      " ...iiq, ...ij -> ...j ", std::array<std::size_t, 5>{2, 1, 3, 3, 2},
      std::array<std::size_t, 3>{2, 3, 2});
  constexpr auto compiled = MakeEinsumPlan(path);
  std::array<double, 36> a{};
  std::array<double, 12> b{};
  std::array<double, 8> expected{}, actual{};
  std::fill(a.begin(), a.end(), 1.);
  std::fill(b.begin(), b.end(), 2.);
  const NDArray<const double, 5> av(a, {2, 1, 3, 3, 2});
  const NDArray<const double, 3> bv(b, {2, 3, 2});
  const std::array inputs{av.AsDynamic(), bv.AsDynamic()};
  const EinsumPlan<double> runtime(SystemAllocator(), " ...iiq, ...ij -> ...j ",
                                   inputs);
  EXPECT_EQ(path.operations, runtime.Operations());
  EXPECT_EQ(compiled.Operations(), runtime.Operations());
  EXPECT_EQ(compiled.WorkspaceBytes(), runtime.WorkspaceBytes());
  auto workspace =
      Buffer<double>::Create(SystemAllocator(), runtime.WorkspaceElements());
  ASSERT_TRUE(workspace);
  runtime.Execute(inputs, NDArray<double, 3>(expected, {2, 2, 2}),
                  workspace.Value().Span());
  compiled.Execute(inputs, NDArray<double, 3>(actual, {2, 2, 2}),
                   workspace.Value().Span());
  EXPECT_EQ(expected, actual);
  for (auto value : actual) {
    EXPECT_EQ(value, 12.);
  }
}
TEST(Einsum, StaticParserSupportsZeroWidthVectorEllipses) {
  constexpr auto leading = MakeEinsumPlan(
      MakeEinsumPath<double>("...i->...i", std::array<std::size_t, 1>{3}));
  constexpr auto trailing = MakeEinsumPlan(
      MakeEinsumPath<double>("i...->i...", std::array<std::size_t, 1>{3}));
  std::array<double, 3> values{1, 2, 3}, result{};
  const NDArray<const double, 1> view(values, {3});
  const std::array inputs{view.AsDynamic()};
  for (const auto* plan : {&leading, &trailing}) {
    plan->Execute(inputs, NDArray<double, 1>(result, {3}), {});
    EXPECT_EQ(result, values);
  }
}

template <class Plan, class A, class B, class T>
void CheckBoundMatmul(const Plan& plan, const A& a, const B& b,
                      NDArray<T, 2> output,
                      std::span<std::type_identity_t<T>> work, T alpha = T{1},
                      T beta = T{}) {
  ASSERT_LE(output.Size(), 64);
  std::array<T, 64> expected{};
  for (std::size_t i = 0; i < output.shape()[0]; ++i) {
    for (std::size_t j = 0; j < output.shape()[1]; ++j) {
      T sum{};
      for (std::size_t k = 0; k < a.shape()[1]; ++k) {
        sum += a.At({i, k}) * b.At({k, j});
      }
      expected[i * output.shape()[1] + j] =
          beta == T{} ? alpha * sum : alpha * sum + beta * output.At({i, j});
    }
  }
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  plan.Execute(inputs, output, work, alpha, beta);
  for (std::size_t i = 0; i < output.Size(); ++i) {
    EXPECT_LT(std::abs(output.Read(output.LinearOffset(i)) - expected[i]),
              1e-11);
  }
}

template <class T>
void CheckZeroScratchBoundGemm() {
  constexpr auto path =
      MakeEinsumPath<T>("ik,kj->ij", std::array<std::size_t, 2>{2, 3},
                        std::array<std::size_t, 2>{3, 4});
  constexpr std::array<std::ptrdiff_t, 2> strides{4, 1};
  constexpr auto compiled = MakeEinsumPlan(path, {}, 0, {}, {}, strides);
  static_assert(compiled.IsOutputBound() && compiled.WorkspaceBytes() == 0 &&
                compiled.PackingBytes() == 0);
  std::array<T, 8> aa{};
  std::array<T, 12> bb{};
  std::array<T, 8> cc{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    aa[i] = T(static_cast<double>(i) + 1);
  }
  for (std::size_t i = 0; i < bb.size(); ++i) {
    bb[i] = T(static_cast<double>(i % 5) - 2);
  }
  NDArray<T, 2> a(aa, {2, 3}), b(bb, {3, 4}), c(cc, {2, 4});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator metadata(SystemAllocator());
  std::array<std::ptrdiff_t, 2> mutable_strides = strides;
  const EinsumPlan<T> runtime(metadata.GetAllocator(), "ik,kj->ij", inputs, 0,
                              EinsumOptimize::kAuto, {}, mutable_strides);
  const EinsumPlan<T> frozen(metadata.GetAllocator(), path, inputs, 0, {},
                             c.strides());
  const std::array la{0, 1}, lb{1, 2}, lc{0, 2};
  const std::array<std::span<const int>, 2> labels{la, lb};
  const EinsumPlan<T> integer_labels(metadata.GetAllocator(), labels, lc,
                                     inputs, 0, EinsumOptimize::kAuto, {},
                                     c.strides());
  mutable_strides = {1, 2};
  EXPECT_TRUE(runtime.IsOutputBound());
  EXPECT_EQ(runtime.WorkspaceElements(), 0);
  EXPECT_EQ(frozen.WorkspaceElements(), 0);
  const auto allocations = metadata.Stats().allocations;
  for (int repeat = 0; repeat < 20; ++repeat) {
    cc.fill(T(std::numeric_limits<double>::quiet_NaN()));
    CheckBoundMatmul(runtime, a, b, c, std::span<T>{}, T(2));
    CheckBoundMatmul(frozen, a, b, c, std::span<T>{}, T(.5), T(3));
    CheckBoundMatmul(compiled, a, b, c, std::span<T>{}, T(2), T(-1));
    CheckBoundMatmul(integer_labels, a, b, c, std::span<T>{});
  }
  EXPECT_EQ(metadata.Stats().allocations, allocations);
  const auto before = cc;
  EXPECT_THROW(runtime.Execute(inputs, c.TransposeView({1, 0}), {}),
               ArrayError);
  NDArray<T, 2> changed(cc, {2, 4}, {1, 2});
  EXPECT_THROW(runtime.Execute(inputs, changed, {}), ArrayError);
  EXPECT_THROW(runtime.Execute(inputs, NDArray<T, 2>(aa, {2, 4}), {}),
               ArrayError);
  EXPECT_EQ(cc, before);
  aa.fill(T(std::numeric_limits<double>::quiet_NaN()));
  runtime.Execute(inputs, c, {}, T{}, T{});
  for (T value : cc) {
    EXPECT_EQ(value, T{});
  }
}

TEST(Einsum, OutputBoundRealGemmHasGenuineZeroScratch) {
  CheckZeroScratchBoundGemm<double>();
}
TEST(Einsum, OutputBoundComplexGemmHasGenuineZeroScratch) {
  CheckZeroScratchBoundGemm<std::complex<double>>();
}

TEST(Einsum, OutputBoundAdjointGemmAndUnaryPermutationNeedNoPacking) {
  using T = std::complex<double>;
  constexpr auto path =
      MakeEinsumPath<T>("ik,kj->ij", std::array<std::size_t, 2>{2, 3},
                        std::array<std::size_t, 2>{3, 2});
  constexpr std::array<std::ptrdiff_t, 4> strides{1, 2, 2, 1};
  constexpr std::array<std::ptrdiff_t, 2> output_strides{2, 1};
  constexpr auto compiled =
      MakeEinsumPlan(path, {}, 0, strides, {true, false}, output_strides);
  static_assert(compiled.WorkspaceElements() == 0);
  std::array<T, 6> aa{T(1, 2), T(2, 3), T(3, 4), T(4, 5), T(5, 6), T(6, 7)};
  std::array<T, 6> bb{T(2, -1), T(3, -2), T(4, -3), T(5, -4), T(6, -5), T(7)};
  std::array<T, 6> yy{};
  NDArray<T, 2> original(aa, {3, 2}), b(bb, {3, 2}), y(yy, {2, 2});
  const auto a = original.Adjoint();
  CheckBoundMatmul(compiled, a, b, y, std::span<T>{});
  const std::array inputs{a.AsDynamic(), b.AsDynamic().AsConst()};
  const EinsumPlan<T> runtime(SystemAllocator(), "ik,kj->ij", inputs, 0,
                              EinsumOptimize::kAuto, {}, y.strides());
  CheckBoundMatmul(runtime, a, b, y, std::span<T>{}, T(.5, .25), T(2));
  constexpr auto permutation = MakeEinsumPlan(
      MakeEinsumPath<T>("ij->ji", std::array<std::size_t, 2>{2, 3}), {}, 0, {},
      {}, output_strides);
  static_assert(permutation.WorkspaceElements() == 0);
  NDArray<T, 2> source(aa, {2, 3}), transposed(yy, {3, 2});
  const std::array unary_inputs{source.AsDynamic().AsConst()};
  permutation.Execute(unary_inputs, transposed, {});
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_EQ(transposed.At({j, i}), source.At({i, j}));
    }
  }
}

TEST(Einsum, OutputBindingAccountsForPackingAndNonDirectOutput) {
  using T = std::complex<double>;
  std::array<T, 6> aa{T(1, 2), T(2, 3), T(3, 4), T(4, 5), T(5, 6), T(6, 7)};
  std::array<T, 6> bb{T(2, -1), T(3, -2), T(4, -3), T(5, -4), T(6, -5), T(7)};
  std::array<T, 8> cc{};
  NDArray<T, 2> a(aa, {2, 3}, {3, -1}, 2), b(bb, {3, 2});
  const auto conjugated = a.Conjugate();
  const std::array inputs{conjugated.AsDynamic(), b.AsDynamic().AsConst()};
  for (bool direct : {true, false}) {
    NDArray<T, 2> c(cc, {2, 2}, {direct ? 2 : 5, direct ? 1 : -2},
                    direct ? 0 : 2);
    const std::size_t count = direct ? 6 : 10;
    const EinsumPlan<T> plan(SystemAllocator(), "ik,kj->ij", inputs,
                             count * sizeof(T), EinsumOptimize::kAuto, {},
                             c.strides());
    EXPECT_EQ(plan.WorkspaceElements(), count);
    EXPECT_EQ(plan.PackingBytes(), 6 * sizeof(T));
    EXPECT_THROW((EinsumPlan<T>(SystemAllocator(), "ik,kj->ij", inputs,
                                count * sizeof(T) - 1, EinsumOptimize::kAuto,
                                {}, c.strides())),
                 ArrayError);
    std::array<T, 12> scratch{};
    scratch.front() = T(71);
    scratch[count + 1] = T(73);
    cc.fill(T(9, -1));
    const auto before = cc;
    EXPECT_THROW(
        plan.Execute(inputs, c, std::span(scratch).subspan(1, count - 1)),
        ArrayError);
    EXPECT_THROW(plan.Execute(inputs, c, std::span(aa)), ArrayError);
    EXPECT_EQ(cc, before);
    CheckBoundMatmul(plan, conjugated, b, c,
                     std::span(scratch).subspan(1, count), T(.5, .25), T(2));
    EXPECT_EQ(scratch.front(), T(71));
    EXPECT_EQ(scratch[count + 1], T(73));
  }
}

TEST(Einsum, OutputBoundFrozenPathAndTransposedOutputHaveExactBudgets) {
  constexpr auto path =
      MakeEinsumPath<double>("ik,kj->ij", std::array<std::size_t, 2>{2, 3},
                             std::array<std::size_t, 2>{3, 2});
  constexpr std::array<std::ptrdiff_t, 2> column{1, 2};
  constexpr auto compiled =
      MakeEinsumPlan(path, {}, 4 * sizeof(double), {}, {}, column);
  static_assert(compiled.WorkspaceElements() == 4);
  std::array<double, 6> aa{1, 2, 3, 4, 5, 6}, bb{2, 3, 4, 5, 6, 7};
  std::array<double, 4> cc{}, scratch{};
  NDArray<double, 2> a(aa, {2, 3}), b(bb, {3, 2}), c(cc, {2, 2}, column);
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  const EinsumPlan<double> frozen(SystemAllocator(), path, inputs,
                                  compiled.WorkspaceBytes(), {}, c.strides());
  CheckBoundMatmul(compiled, a, b, c, std::span(scratch));
  CheckBoundMatmul(frozen, a, b, c, std::span(scratch));
  EXPECT_THROW(
      (EinsumPlan<double>(SystemAllocator(), path, inputs, 0, {}, c.strides())),
      ArrayError);
  // Runtime budget recovery may choose B^T A^T to write column-major directly.
  const EinsumPlan<double> recovered(SystemAllocator(), "ik,kj->ij", inputs, 0,
                                     EinsumOptimize::kAuto, {}, c.strides());
  EXPECT_EQ(recovered.WorkspaceElements(), 0);
  CheckBoundMatmul(recovered, a, b, c, std::span<double>{});
}

TEST(Einsum, OutputBindingKeepsAllStillLiveIntermediates) {
  std::array<double, 4> aa{1, 2, 3, 4}, bb{2, 3, 4, 5}, cc{3, 4, 5, 6}, yy{};
  NDArray<double, 2> a(aa, {2, 2}), b(bb, {2, 2}), c(cc, {2, 2}), y(yy, {2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          c.AsDynamic().AsConst()};
  const EinsumPlan<double> plan(SystemAllocator(), "ij,ij,ij->ij", inputs,
                                4 * sizeof(double), EinsumOptimize::kAuto, {},
                                y.strides());
  EXPECT_EQ(plan.WorkspaceElements(), 4);
  std::array<double, 4> scratch{};
  plan.Execute(inputs, y, scratch);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(yy[i], aa[i] * bb[i] * cc[i]);
  }
  EXPECT_THROW((EinsumPlan<double>(SystemAllocator(), "ij,ij,ij->ij", inputs,
                                   4 * sizeof(double) - 1,
                                   EinsumOptimize::kAuto, {}, y.strides())),
               ArrayError);
}

TEST(Einsum, OutputBoundUnaryZeroReductionAndInvalidLayouts) {
  constexpr std::array<std::ptrdiff_t, 1> vector_strides{1};
  constexpr auto unary = MakeEinsumPlan(
      MakeEinsumPath<double>("ij->i", std::array<std::size_t, 2>{2, 3}), {}, 0,
      {}, {}, vector_strides);
  constexpr std::array<std::ptrdiff_t, 2> matrix_strides{3, 1};
  constexpr auto empty_k = MakeEinsumPlan(
      MakeEinsumPath<double>("ik,kj->ij", std::array<std::size_t, 2>{2, 0},
                             std::array<std::size_t, 2>{0, 3}),
      {}, 0, {}, {}, matrix_strides);
  static_assert(unary.WorkspaceElements() == 0 &&
                empty_k.WorkspaceElements() == 0);
  constexpr auto scalar = MakeEinsumPlan(
      MakeEinsumPath<double>("i->", std::array<std::size_t, 1>{3}), {}, 0, {},
      {}, std::span<const std::ptrdiff_t>{});
  static_assert(scalar.IsOutputBound() && scalar.WorkspaceElements() == 0);
  std::array<double, 6> aa{1, 2, 3, 4, 5, 6}, yy{};
  NDArray<double, 2> a(aa, {2, 3});
  const std::array inputs{a.AsDynamic().AsConst()};
  NDArray<double, 1> y(yy, {2});
  unary.Execute(inputs, y, {});
  EXPECT_EQ(yy[0], 6.);
  EXPECT_EQ(yy[1], 15.);
  NDArray<double, 1> vector(aa, {3});
  const std::array vector_input{vector.AsDynamic().AsConst()};
  double scalar_value = std::numeric_limits<double>::quiet_NaN();
  scalar.Execute(vector_input,
                 NDArray<double, 0>(std::span(&scalar_value, 1), {}), {});
  EXPECT_EQ(scalar_value, 6.);
  NDArray<double, 2> empty_a({}, {2, 0}), empty_b({}, {0, 3}),
      output(yy, {2, 3});
  const std::array empty_inputs{empty_a.AsDynamic().AsConst(),
                                empty_b.AsDynamic().AsConst()};
  yy.fill(std::numeric_limits<double>::quiet_NaN());
  empty_k.Execute(empty_inputs, output, {});
  for (auto value : yy) {
    EXPECT_EQ(value, 0.);
  }
  empty_k.Execute(empty_inputs, output, {}, 2., 3.);
  constexpr auto empty_output = MakeEinsumPlan(
      MakeEinsumPath<double>("ik,kj->ij", std::array<std::size_t, 2>{0, 3},
                             std::array<std::size_t, 2>{3, 4}),
      {}, 0, {}, {}, std::array<std::ptrdiff_t, 2>{4, 1});
  static_assert(empty_output.WorkspaceElements() == 0);
  std::array<double, 12> nonempty_values{};
  NDArray<double, 2> zero_rows({}, {0, 3}), nonempty_b(nonempty_values, {3, 4}),
      zero_result({}, {0, 4});
  empty_output.Execute(std::array{zero_rows.AsDynamic().AsConst(),
                                  nonempty_b.AsDynamic().AsConst()},
                       zero_result, {});
  const std::array<std::ptrdiff_t, 1> invalid_rank{1};
  EXPECT_THROW(
      (EinsumPlan<double>(SystemAllocator(), "ij->ij", inputs, kMaxAllocation,
                          EinsumOptimize::kAuto, {}, invalid_rank)),
      ArrayError);
  const std::array<std::ptrdiff_t, 2> broadcast{0, 1};
  EXPECT_THROW(
      (EinsumPlan<double>(SystemAllocator(), "ij->ij", inputs, kMaxAllocation,
                          EinsumOptimize::kAuto, {}, broadcast)),
      ArrayError);
}
TEST(Einsum, OutputBindingIncludesEveryWorkersPacking) {
  using T = std::complex<double>;
  constexpr std::array<std::ptrdiff_t, 6> strides{56, 7, -1, 42, 6, 1};
  constexpr std::array<std::ptrdiff_t, 3> output_strides{48, 6, 1};
  constexpr auto path =
      MakeEinsumPath<T>("bik,bkj->bij", std::array<std::size_t, 3>{8, 8, 7},
                        std::array<std::size_t, 3>{8, 7, 6});
  constexpr auto compiled =
      MakeEinsumPlan(path, {4, EinsumThreading::kBatch}, kMaxAllocation,
                     strides, {}, output_strides);
  std::array<T, 448> aa{};
  std::array<T, 336> bb{};
  std::array<T, 384> yy{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    aa[i] = T(static_cast<double>(i % 7), -.5);
  }
  for (std::size_t i = 0; i < bb.size(); ++i) {
    bb[i] = T(static_cast<double>(i % 5), .25);
  }
  NDArray<T, 3> a(aa, {8, 8, 7}, {56, 7, -1}, 6), b(bb, {8, 7, 6});
  NDArray<T, 3> y(yy, {8, 8, 6});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  const auto check = [&](const auto& plan) {
    const auto copies = plan.Schedule(0).threading == EinsumThreading::kBatch
                            ? plan.Schedule(0).threads
                            : 1;
    EXPECT_EQ(plan.WorkspaceElements(), 56 * static_cast<std::size_t>(copies));
    EXPECT_EQ(plan.WorkspaceBytes(), plan.PackingBytes());
    auto scratch = Buffer<T>::CreateForOverwrite(budget.GetAllocator(),
                                                 plan.WorkspaceElements());
    ASSERT_TRUE(scratch);
    const auto allocations = budget.Stats().allocations;
    yy.fill(T(std::numeric_limits<double>::quiet_NaN()));
    plan.Execute(inputs, y, scratch.Value().Span());
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t batch = 0; batch < 8; ++batch) {
      for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
          T expected{};
          for (std::size_t k = 0; k < 7; ++k) {
            expected += a.At({batch, i, k}) * b.At({batch, k, j});
          }
          EXPECT_LT(std::abs(y.At({batch, i, j}) - expected), 1e-11);
        }
      }
    }
  };
  for (auto mode : {EinsumThreading::kSerial, EinsumThreading::kAuto,
                    EinsumThreading::kBatch, EinsumThreading::kGemm}) {
    const EinsumPlan<T> plan(budget.GetAllocator(), "bik,bkj->bij", inputs,
                             kMaxAllocation, EinsumOptimize::kAuto, {4, mode},
                             y.strides());
    check(plan);
  }
  check(compiled);
}
TEST(Einsum, CapabilityPolicyCannotInventOverrideOrConcurrency) {
  std::array<double, 32> aa{}, bb{}, yy{};
  aa.fill(2.);
  bb.fill(3.);
  NDArray<double, 3> a(aa, {8, 2, 2}), b(bb, {8, 2, 2}), y(yy, {8, 2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  auto capabilities = ConfiguredBlasCapabilities();
  capabilities.concurrent_calls = BlasSupport::kUnsupported;
  const EinsumPlan<double> restricted(
      SystemAllocator(), "bik,bkj->bij", inputs, 0, EinsumOptimize::kAuto,
      {4, EinsumThreading::kBatch, capabilities}, y.strides());
  EXPECT_EQ(restricted.Schedule(0).threading, EinsumThreading::kSerial);
  restricted.Execute(inputs, y, {});
  for (double value : yy) {
    EXPECT_EQ(value, 12.);
  }
#ifdef _OPENMP
  yy.fill(71.);
  bool rejected = false;
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      try {
        restricted.Execute(inputs, y, {});
      } catch (const ArrayError& error) {
        rejected = error.Code() == ArrayErrorCode::kBackend;
      }
    }
  }
  EXPECT_TRUE(rejected);
  for (double value : yy) {
    EXPECT_EQ(value, 71.);
  }
#endif
  capabilities = ConfiguredBlasCapabilities();
  capabilities.local_thread_override = !capabilities.local_thread_override;
  EXPECT_THROW(
      (EinsumPlan<double>(
          SystemAllocator(), "bik,bkj->bij", inputs, 0, EinsumOptimize::kAuto,
          {4, EinsumThreading::kAuto, capabilities}, y.strides())),
      ArrayError);
}

TEST(Einsum, NativeScalarFallbackDoesNotClaimInnerBlasParallelism) {
  std::array<long double, 4> aa{1, 2, 3, 4}, bb{2, 3, 4, 5}, yy{};
  NDArray<long double, 2> a(aa, {2, 2}), b(bb, {2, 2}), y(yy, {2, 2});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  const EinsumPlan<long double> plan(SystemAllocator(), "ik,kj->ij", inputs, 0,
                                     EinsumOptimize::kAuto,
                                     {16, EinsumThreading::kGemm}, y.strides());
  EXPECT_EQ(plan.BackendCapabilities().backend, BlasBackend::kNative);
  EXPECT_EQ(plan.Schedule(0).threading, EinsumThreading::kSerial);
  plan.Execute(inputs, y, {});
  EXPECT_EQ(yy, (std::array<long double, 4>{10, 13, 22, 29}));
}

TEST(Einsum, BoundBudgetSearchIncludesOutputStorageDecision) {
  std::array<double, 6> aa{};
  std::array<double, 96> bb{};
  std::array<double, 256> cc{};
  std::array<double, 16> yy{};
  aa.fill(1.);
  bb.fill(2.);
  cc.fill(3.);
  NDArray<double, 2> a(aa, {2, 3}), b(bb, {3, 32}), c(cc, {32, 8}),
      y(yy, {2, 8});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          c.AsDynamic().AsConst()};
  const EinsumPlan<double> plan(SystemAllocator(), "ab,bc,cd->ad", inputs,
                                24 * sizeof(double), EinsumOptimize::kAuto, {},
                                y.strides());
  EXPECT_EQ(plan.Operations(), 1632);
  EXPECT_EQ(plan.WorkspaceElements(), 24);
  std::array<double, 24> scratch{};
  plan.Execute(inputs, y, scratch);
  for (double value : yy) {
    EXPECT_EQ(value, 576.);
  }
}

TEST(Einsum, OutputBindingRejectsExtremePhysicalSpanBeforeExecution) {
  std::array<double, 2> data{1, 2};
  NDArray<double, 1> source(data, {2});
  const std::array inputs{source.AsDynamic().AsConst()};
  BudgetAllocator metadata(SystemAllocator());
  for (auto stride :
       {std::numeric_limits<std::ptrdiff_t>::min(),
        static_cast<std::ptrdiff_t>(kMaxAllocation / sizeof(double) + 1)}) {
    const std::array layout{stride};
    try {
      const EinsumPlan<double> invalid(metadata.GetAllocator(), "i->i", inputs,
                                       kMaxAllocation, EinsumOptimize::kAuto,
                                       {}, layout);
      FAIL() << "invalid output span accepted";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kOverflow);
    }
    EXPECT_EQ(metadata.Stats().live_bytes, 0);
  }
  const std::array singleton_layout{std::numeric_limits<std::ptrdiff_t>::min()};
  NDArray<double, 1> singleton(data, {1});
  const std::array single_input{singleton.AsDynamic().AsConst()};
  const EinsumPlan<double> valid(metadata.GetAllocator(), "i->i", single_input,
                                 0, EinsumOptimize::kAuto, {},
                                 singleton_layout);
  double output = 0;
  valid.Execute(
      single_input,
      NDArray<double, 1>(std::span(&output, 1), {1}, singleton_layout), {});
  EXPECT_EQ(output, 1.);
}
}  // namespace autoqc
#endif
