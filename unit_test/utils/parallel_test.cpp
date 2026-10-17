#include "utils/parallel.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <thread>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

static void SyntheticLocalAlgorithm(ExecutionContext& context,
                                    std::span<double> output) {
  context.Execute(output.size(), [&](std::size_t i, WorkerContext& worker) {
    std::fill(worker.scratch.begin(), worker.scratch.end(), std::byte(i));
    output[i] = static_cast<double>(i * i + 3);
  });
}

TEST(Parallel, CapabilitiesAndExplicitRuntimeLifetime) {
  Runtime runtime;
  EXPECT_FALSE(runtime.Capabilities().mpi);
  EXPECT_FALSE(runtime.OwnsMpi());
#ifdef _OPENMP
  EXPECT_TRUE(runtime.Capabilities().openmp);
#else
  EXPECT_FALSE(runtime.Capabilities().openmp);
#endif
#if defined(AUTOQC_USE_HDF5)
  EXPECT_TRUE(runtime.Capabilities().hdf5);
  EXPECT_EQ(runtime.Capabilities().hdf5_version[0], 1);
#else
  EXPECT_FALSE(runtime.Capabilities().hdf5);
#endif
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Rank(), 0);
  EXPECT_EQ(context.Size(), 1);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
  context.Close();
  runtime.Shutdown();
  EXPECT_THROW(context.Require(true), ArrayError);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
}

TEST(Parallel, StorageTransportCountsAreExactAndLocalWhenMpiIsDisabled) {
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto value = static_cast<std::size_t>(std::uint64_t{1} << 54) + 1;
  EXPECT_EQ(context.MaxCount(value), value);
  std::array<std::uint64_t, 2> words{std::numeric_limits<std::uint64_t>::max(),
                                     17};
  context.Broadcast(std::span(words), 0);
  EXPECT_EQ(words[0], std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(context.Stats().messages, 0);
  EXPECT_THROW(context.MaxCount(kMaxAllocation + 1), ArrayError);
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, ModuleWorkerScratchAndSteadyStateExecution) {
  Runtime runtime;
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 4;
#endif
  const auto bytes = ExecutionContext::WorkerScratchBytes(policy, 13);
  const auto plan = ModuleMemoryPlan<1>::Prepare(std::array{
      ModuleMemorySlot::For<std::byte>(bytes, 0, 1, MemoryPurpose::kWorker)});
  BudgetAllocator budget(SystemAllocator());
  {
    auto backing = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(backing);
    ModuleResources resources(plan, backing.Value().Span());
    resources.BeginPhaseForOverwrite(0);
    ExecutionContext context(runtime, policy, resources.Get<std::byte>(0), 13);
    std::array<double, 16> result{};
    std::array<std::uintptr_t, 16> scratch_addresses{};
    const auto allocations = budget.Stats().allocations;
    for (int round = 0; round < 20; ++round) {
      SyntheticLocalAlgorithm(context, result);
    }
    context.Execute(result.size(), [&](std::size_t i, WorkerContext& worker) {
      EXPECT_EQ(worker.scratch.size(), 13);
      EXPECT_EQ(worker.blas_threads, 1);
      scratch_addresses[i] =
          reinterpret_cast<std::uintptr_t>(worker.scratch.data());
      std::fill(worker.scratch.begin(), worker.scratch.end(), std::byte(i));
      EXPECT_EQ(worker.scratch.back(), std::byte(i));
#if defined(AUTOQC_USE_MKL)
      EXPECT_EQ(mkl_get_max_threads(), 1);
#endif
    });
    for (std::size_t i = 0; i < result.size(); ++i) {
      EXPECT_EQ(result[i], static_cast<double>(i * i + 3));
      EXPECT_EQ(scratch_addresses[i] % kDefaultAlignment, 0);
    }
    std::ranges::sort(scratch_addresses);
    const auto end =
        std::unique(scratch_addresses.begin(), scratch_addresses.end());
    EXPECT_EQ(std::distance(scratch_addresses.begin(), end),
              policy.max_threads);
    EXPECT_EQ(context.Stats().actual_threads, policy.max_threads);
    EXPECT_EQ(context.Stats().worker_scratch_bytes, bytes);
    EXPECT_EQ(context.Stats().tasks, 21 * result.size());
    EXPECT_EQ(budget.Stats().allocations, allocations);
    context.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  runtime.Shutdown();
}

TEST(Parallel, DynamicSchedulingAndEmptyExecution) {
  Runtime runtime;
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 2;
#endif
  policy.schedule = LocalSchedule::kDynamic;
  ExecutionContext context(runtime, policy);
  std::array<double, 31> result{};
  SyntheticLocalAlgorithm(context, result);
  for (std::size_t i = 0; i < result.size(); ++i) {
    EXPECT_EQ(result[i], static_cast<double>(i * i + 3));
  }
  context.Execute(0, [](std::size_t, WorkerContext&) { ADD_FAILURE(); });
  EXPECT_EQ(context.Stats().actual_threads, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, WorkerErrorsJoinAndContextRemainsUsable) {
  Runtime runtime;
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 2;
#endif
  ExecutionContext context(runtime, policy);
  std::array<int, 9> visited{};
  EXPECT_THROW(context.Execute(visited.size(),
                               [&](std::size_t i, WorkerContext&) {
                                 visited[i] = 1;
                                 if (i == 3) {
                                   throw ArrayError(ArrayErrorCode::kNumeric);
                                 }
                               }),
               ArrayError);
  EXPECT_TRUE(
      std::ranges::all_of(visited, [](int value) { return value == 1; }));
  EXPECT_THROW(
      context.ForEach(
          1, [&](std::size_t, WorkerContext&) { context.Require(true); }),
      ArrayError);
  EXPECT_THROW(context.ForEach(
                   1, [&](std::size_t, WorkerContext&) { runtime.Shutdown(); }),
               ArrayError);
  context.Execute(1, [&](std::size_t, WorkerContext&) { visited[0] = 7; });
  EXPECT_EQ(visited[0], 7);
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, ValidationCallbacksCannotEnterCollectives) {
  Runtime runtime;
  ExecutionContext context(runtime);
  EXPECT_THROW(context.Validate([&] { context.Require(true); }), ArrayError);
  EXPECT_THROW(context.Validate([&] { runtime.Shutdown(); }), ArrayError);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, ScratchAndPolicyFailuresPrecedeCallbacks) {
  Runtime runtime;
  ExecutionPolicy invalid;
  invalid.max_threads = 0;
  EXPECT_THROW(ExecutionContext(runtime, invalid), ArrayError);
  alignas(64) std::array<std::byte, 128> scratch{};
  EXPECT_THROW(ExecutionContext(runtime, {}, std::span(scratch).first(12), 13),
               ArrayError);
  EXPECT_THROW(ExecutionContext(runtime, {}, std::span(scratch).subspan(1), 13),
               ArrayError);
#ifndef _OPENMP
  invalid = {};
  invalid.mode = ExecutionMode::kOuterParallel;
  invalid.max_threads = 2;
  EXPECT_THROW(ExecutionContext(runtime, invalid), ArrayError);
#endif
  ExecutionContext context(runtime);
  EXPECT_THROW(
      context.Execute(std::numeric_limits<std::size_t>::max(),
                      [](std::size_t, WorkerContext&) { ADD_FAILURE(); }),
      ArrayError);
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, ForeignThreadAndExistingOpenMpRegionRejectBeforeWork) {
  Runtime runtime;
  ExecutionContext context(runtime);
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
#ifdef _OPENMP
  rejected = false;
#pragma omp parallel num_threads(1)
  {
    try {
      context.Execute(1, [](std::size_t, WorkerContext&) { ADD_FAILURE(); });
    } catch (const ArrayError& error) {
      rejected = error.Code() == ArrayErrorCode::kThread;
    }
  }
  EXPECT_TRUE(rejected);
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(Parallel, InnerBlasUsesExclusiveCallerAndRestoresOverride) {
  Runtime runtime;
  ExecutionPolicy policy;
  policy.mode = ExecutionMode::kInnerBlas;
  policy.max_threads = 2;
  if (!policy.blas.SupportsThreads(2)) {
    EXPECT_THROW(ExecutionContext(runtime, policy), ArrayError);
  } else {
#if defined(AUTOQC_USE_MKL)
    const int previous = mkl_get_max_threads();
#endif
    ExecutionContext context(runtime, policy);
    context.Execute(5, [&](std::size_t, WorkerContext& worker) {
      EXPECT_EQ(worker.blas_threads, 2);
#if defined(AUTOQC_USE_MKL)
      EXPECT_EQ(mkl_get_max_threads(), 2);
#endif
    });
    EXPECT_EQ(context.Stats().actual_threads, 1);
#if defined(AUTOQC_USE_MKL)
    EXPECT_EQ(mkl_get_max_threads(), previous);
#endif
    context.Close();
  }
  runtime.Shutdown();
}

#if !defined(AUTOQC_USE_MPI)
TEST(Parallel, MissingMpiIsAnExplicitFailure) {
  EXPECT_THROW(Runtime(true), ArrayError);
}
#endif

}  // namespace autoqc
