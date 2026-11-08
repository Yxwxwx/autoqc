#if defined(AUTOQC_TEST_MPI)
#include "utils/allocator.hpp"
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <string_view>
#include <type_traits>

#include <gtest/gtest.h>

#include "utils/parallel.hpp"

namespace autoqc {

static RuntimeOptions SharedNodeTestOptions() {
  return {.use_mpi = true,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512 * 1024 * 1024}};
}

TEST(ParallelMpi, PreparationPhaseCoordinatesFailureAfterLocalContext) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  EXPECT_THROW(CollectivePhase(context,
                               [&] {
                                 auto local = context.Local();
                                 EXPECT_EQ(local.Size(), 1);
                                 if (context.Rank() == context.Size() - 1) {
                                   throw std::bad_alloc();
                                 }
                               }),
               ArrayError);
  EXPECT_NO_THROW(CollectivePhase(context, [] {}));
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, BorrowedHostAndPrivateCommunicatorLifetime) {
  Runtime runtime(SharedNodeTestOptions());
  EXPECT_FALSE(runtime.OwnsMpi());
  EXPECT_GE(runtime.Capabilities().mpi_thread_support, MPI_THREAD_FUNNELED);
  ExecutionContext context(runtime);
  int comparison = MPI_IDENT;
  ASSERT_EQ(
      MPI_Comm_compare(MPI_COMM_WORLD, context.Communicator(), &comparison),
      MPI_SUCCESS);
  EXPECT_EQ(comparison, MPI_CONGRUENT);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
  context.Close();
  runtime.Shutdown();
  int finalized = 1;
  EXPECT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
  EXPECT_EQ(finalized, 0);
}

TEST(ParallelMpi, SingleRankPrepareAndWorkerFailureAreCoordinated) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = std::min(2, omp_get_max_threads());
#endif
  ExecutionContext context(runtime, policy);
  EXPECT_THROW(context.Validate([&] {
    if (context.Rank() == 0) {
      throw std::bad_alloc();
    }
  }),
               ArrayError);
  EXPECT_THROW(context.Validate([&] {
    if (context.Rank() == 0) {
      context.Require(true);
    }
  }),
               ArrayError);
  std::array<int, 5> output{};
  EXPECT_THROW(context.Execute(output.size(),
                               [&](std::size_t i, WorkerContext&) {
                                 output[i] = 1;
                                 if (context.Rank() == 0 && i == 2) {
                                   throw ArrayError(ArrayErrorCode::kNumeric);
                                 }
                               }),
               ArrayError);
  context.Execute(context.Rank() == 0 ? 0 : output.size(),
                  [&](std::size_t i, WorkerContext&) { output[i] = 7; });
  EXPECT_EQ(output[0], context.Rank() == 0 ? 1 : 7);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, OperationAndExactStructureMismatchRejectBeforePayload) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  if (context.Size() == 1) {
    context.Close();
    runtime.Shutdown();
    GTEST_SKIP() << "mismatch needs two ranks";
  }
  if (context.Rank() == 0) {
    EXPECT_THROW(context.Require(true), ArrayError);
  } else {
    EXPECT_THROW(context.Sum(2.0), ArrayError);
  }
  std::array<std::uint64_t, 4> words{1, 2, 3, 4};
  EXPECT_THROW(
      context.MatchWords(std::span(words).first(context.Rank() == 0 ? 3 : 4)),
      ArrayError);
  if (context.Rank() == 0) {
    EXPECT_THROW(context.Sum(2.0F), ArrayError);
  } else {
    EXPECT_THROW(context.Sum(2.0), ArrayError);
  }
  const auto ranks = static_cast<double>(context.Size());
  EXPECT_EQ(context.Sum(static_cast<double>(context.Rank() + 1)),
            ranks * (ranks + 1) / 2);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, ExactWordComparisonPreservesAllBitsAndChunkBoundaries) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  std::array<std::uint64_t, 65> words{};
  for (std::size_t i = 0; i < words.size(); ++i) {
    words[i] = i % 3 == 0 ? 0 : i % 3 == 1 ? UINT64_MAX : UINT64_C(1) << 63;
  }
  context.MatchWords({});
  context.MatchWords(words);
  if (context.Size() > 1) {
    for (const std::size_t index : {0U, 31U, 32U, 64U}) {
      for (const int owner : {0, context.Size() - 1}) {
        const auto saved = words[index];
        if (context.Rank() == owner) {
          words[index] ^= UINT64_C(1) << (index % 64);
        }
        EXPECT_THROW(context.MatchWords(words), ArrayError);
        words[index] = saved;
        context.MatchWords(words);
      }
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, InternalPhasesRetainFailureCoordinationWithoutNestedHeaders) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  if (context.Size() == 1) {
    context.Close();
    runtime.Shutdown();
    GTEST_SKIP() << "protocol-call accounting needs two ranks";
  }
  auto calls = context.Stats().protocol_calls;
  context.Execute(context.Rank() == 0 ? 1 : 0,
                  [](std::size_t, WorkerContext&) {});
  EXPECT_EQ(context.Stats().protocol_calls - calls, 3);
  calls = context.Stats().protocol_calls;
  std::array<double, 1> value{7.0};
  context.Broadcast(std::span(value), 0);
  EXPECT_EQ(context.Stats().protocol_calls - calls, 3);
  calls = context.Stats().protocol_calls;
  EXPECT_EQ(context.MaxCount(context.Rank() == 0 ? 19 : 0), 19);
  EXPECT_EQ(context.Stats().protocol_calls - calls, 3);
  calls = context.Stats().protocol_calls;
  EXPECT_THROW(context.Execute(context.Rank() == 0 ? kMaxAllocation + 1 : 1,
                               [](std::size_t, WorkerContext&) {
                                 ADD_FAILURE()
                                     << "preflight must preserve output";
                               }),
               ArrayError);
  EXPECT_EQ(context.Stats().protocol_calls - calls, 2);
  calls = context.Stats().protocol_calls;
  EXPECT_THROW(context.Execute(1,
                               [&](std::size_t, WorkerContext&) {
                                 if (context.Rank() == 0) {
                                   throw ArrayError(ArrayErrorCode::kNumeric);
                                 }
                               }),
               ArrayError);
  EXPECT_EQ(context.Stats().protocol_calls - calls, 3);
  context.Execute(0, [](std::size_t, WorkerContext&) { ADD_FAILURE(); });
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, BoundedTypedBroadcastAndEmptyRanks) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 3 * sizeof(std::complex<double>);
  ExecutionContext context(runtime, policy);
  std::array<std::complex<double>, 17> values{};
  const int root = context.Size() - 1;
  if (context.Rank() == root) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = {static_cast<double>(i), -static_cast<double>(i)};
    }
  }
  context.Broadcast(std::span<std::complex<double>>(values), root);
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], (std::complex<double>(static_cast<double>(i),
                                               -static_cast<double>(i))));
  }
  EXPECT_EQ(context.Stats().messages, context.Size() > 1 ? 6 : 0);
  EXPECT_EQ(context.Stats().received_bytes,
            context.Rank() == root ? 0 : values.size() * sizeof(values[0]));
  EXPECT_EQ(context.Stats().sent_bytes,
            context.Rank() == root
                ? values.size() * sizeof(values[0]) * (context.Size() - 1)
                : 0);
  context.Broadcast(std::span<double>{}, 0);
  if (context.Size() > 1) {
    EXPECT_THROW(context.Broadcast(std::span<std::complex<double>>(values),
                                   context.Rank()),
                 ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

template <MpiTransferScalar T>
static void CheckFixedWidthBroadcast(ExecutionContext& context) {
  std::array<T, 11> values{};
  const int root = context.Size() - 1;
  if (context.Rank() == root) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      if constexpr (std::is_same_v<T, std::byte>) {
        values[i] = static_cast<T>(i + 17);
      } else {
        values[i] =
            static_cast<T>(std::numeric_limits<T>::max() - static_cast<T>(i));
      }
    }
  }
  context.Broadcast(std::span(values), root);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if constexpr (std::is_same_v<T, std::byte>) {
      EXPECT_EQ(values[i], static_cast<T>(i + 17));
    } else {
      EXPECT_EQ(values[i], static_cast<T>(std::numeric_limits<T>::max() -
                                          static_cast<T>(i)));
    }
  }
}
TEST(ParallelMpi, FixedWidthStorageTransportAndExactLargeRoundCounts) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 3 * sizeof(std::uint64_t);
  ExecutionContext context(runtime, policy);
  CheckFixedWidthBroadcast<std::int8_t>(context);
  CheckFixedWidthBroadcast<std::uint8_t>(context);
  CheckFixedWidthBroadcast<std::int16_t>(context);
  CheckFixedWidthBroadcast<std::uint16_t>(context);
  CheckFixedWidthBroadcast<std::int32_t>(context);
  CheckFixedWidthBroadcast<std::uint32_t>(context);
  CheckFixedWidthBroadcast<std::int64_t>(context);
  CheckFixedWidthBroadcast<std::uint64_t>(context);
  CheckFixedWidthBroadcast<std::byte>(context);
  const auto base = static_cast<std::size_t>(std::uint64_t{1} << 54);
  EXPECT_EQ(context.MaxCount(base + context.Rank()), base + context.Size() - 1);
  EXPECT_EQ(context.MaxCount(context.Rank() == 0 ? 17 : 0), 17);
  EXPECT_THROW(context.MaxCount(context.Rank() == 0 ? kMaxAllocation + 1 : 0),
               ArrayError);
  if (context.Size() == 1) {
    context.Close();
    runtime.Shutdown();
    return;
  }
  if (context.Rank() == 0) {
    std::array<std::int64_t, 2> value{};
    EXPECT_THROW(context.Broadcast(std::span(value), 0), ArrayError);
  } else {
    std::array<std::uint64_t, 2> value{};
    EXPECT_THROW(context.Broadcast(std::span(value), 0), ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, LocalContextWhilePeersWaitHasNoCommunicatorOrCollectives) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext calculation(runtime);
  std::array<double, 1> ready{};
  if (calculation.Rank() == 0) {
    ExecutionPolicy policy;
#ifdef _OPENMP
    policy.mode = ExecutionMode::kOuterParallel;
    policy.max_threads = std::min(2, omp_get_max_threads());
#endif
    auto local = calculation.Local(policy);
    EXPECT_EQ(local.Rank(), 0);
    EXPECT_EQ(local.Size(), 1);
    EXPECT_EQ(local.Communicator(), MPI_COMM_NULL);
    EXPECT_EQ(local.MemoryLimit(), calculation.MemoryLimit());
    EXPECT_THROW(runtime.Shutdown(), ArrayError);
    std::array<double, 5> values{};
    local.Execute(values.size(),
                  [&](std::size_t i, WorkerContext&) { values[i] = i + 1; });
    local.Sum(std::span(values));
    EXPECT_EQ(values.back(), 5);
    EXPECT_THROW(local.Validate([] { throw std::bad_alloc(); }), ArrayError);
    local.Require(true);
    EXPECT_EQ(local.Stats().protocol_calls, 0);
    EXPECT_EQ(local.Stats().messages, 0);
    EXPECT_EQ(local.Stats().max_threads_observed, policy.max_threads);
    EXPECT_FALSE(runtime.OwnsMpi());
    local.Close();
    ready[0] = 17;
  }
  // Non-root enters this while root is executing its independent local work.
  calculation.Broadcast(std::span(ready), 0);
  EXPECT_EQ(ready[0], 17);
  EXPECT_THROW(calculation.Validate([&] { auto local = calculation.Local(); }),
               ArrayError);
  calculation.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, NodeBudgetsArePartitionedAndSubgroupsCannotEnlargeThem) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  EXPECT_LE(context.NodeSize(), 4);
  EXPECT_GE(context.NodeRank(), 0);
  EXPECT_LT(context.NodeRank(), context.NodeSize());
  EXPECT_EQ(context.ThreadLimit(), 8 / context.NodeSize());
  EXPECT_EQ(context.MemoryLimit(), (512U * 1024 * 1024) / context.NodeSize());
  auto child = context.Split(context.Rank(), 0);
  EXPECT_EQ(child.Size(), 1);
  EXPECT_EQ(child.ThreadLimit(), context.ThreadLimit());
  EXPECT_EQ(child.MemoryLimit(), context.MemoryLimit());
  child.Close();
  auto duplicate = context.Duplicate();
  EXPECT_EQ(duplicate.NodeSize(), context.NodeSize());
  EXPECT_EQ(duplicate.MemoryLimit(), context.MemoryLimit());
  duplicate.Close();
  ExecutionPolicy excessive;
  excessive.max_threads = context.ThreadLimit() + 1;
  EXPECT_THROW((ExecutionContext(runtime, excessive)), ArrayError);
  auto invalid = SharedNodeTestOptions().topology;
  invalid.node_memory_bytes = 0;
  EXPECT_THROW((ExecutionContext(MPI_COMM_WORLD, invalid)), ArrayError);
  if (context.Size() > 1) {
    auto mismatch = SharedNodeTestOptions().topology;
    mismatch.node_threads += context.Rank() == 0 ? 1 : 0;
    EXPECT_THROW((ExecutionContext(MPI_COMM_WORLD, mismatch)), ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

template <MpiArrayScalar T>
static void CheckBulkReductions(ExecutionContext& context) {
  std::array<T, 17> values{}, output{};
  for (std::size_t i = 0; i < values.size(); ++i) {
    if constexpr (std::is_arithmetic_v<T>) {
      values[i] = static_cast<T>((context.Rank() + 1) * (i + 1));
    } else {
      using Real = typename T::value_type;
      const auto v = static_cast<Real>((context.Rank() + 1) * (i + 1));
      values[i] = T(v, -v);
    }
  }
  const auto original = values;
  const int root = context.Size() - 1;
  auto target = context.Rank() == root ? std::span<T>(output) : std::span<T>{};
  context.ReduceSum(std::span<const T>(values), target, root);
  EXPECT_EQ(values, original);
  const auto messages = context.Stats().messages;
  context.Sum(std::span(values));
  const auto chunk = context.Policy().transfer_bytes / sizeof(T);
  EXPECT_EQ(context.Stats().messages - messages,
            context.Size() > 1 ? (values.size() + chunk - 1) / chunk : 0);
  const auto coefficient = context.Size() * (context.Size() + 1) / 2;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto expected = original[i] / T(context.Rank() + 1) * T(coefficient);
    EXPECT_EQ(values[i], expected);
    EXPECT_EQ(output[i], context.Rank() == root ? expected : T{});
  }
  values = original;
  auto in_place =
      context.Rank() == root ? std::span<T>(values) : std::span<T>{};
  context.ReduceSum(std::span<const T>(values), in_place, root);
  EXPECT_EQ(values, context.Rank() == root ? output : original);
  context.Sum(std::span<T>{});
  context.ReduceSum(std::span<const T>{}, std::span<T>{}, root);
  EXPECT_THROW(context.ReduceSum(std::span<const T>(original), target, -1),
               ArrayError);
}

TEST(ParallelMpi, BulkReductionsHandleComplexChunkTailsAndRejectBeforeWrites) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 3 * sizeof(std::complex<double>);
  ExecutionContext context(runtime, policy);
  CheckBulkReductions<float>(context);
  CheckBulkReductions<double>(context);
  CheckBulkReductions<std::complex<float>>(context);
  CheckBulkReductions<std::complex<double>>(context);
  std::array<double, 5> data{1, 2, 3, 4, 5};
  const auto original = data;
  const auto input = std::span<const double>(data).first(4);
  auto overlap =
      context.Rank() == 0 ? std::span(data).subspan(1) : std::span<double>{};
  EXPECT_THROW(context.ReduceSum(input, overlap, 0), ArrayError);
  EXPECT_EQ(data, original);
  auto wrong_size =
      context.Rank() == 0 ? std::span(data).first(2) : std::span<double>{};
  EXPECT_THROW(context.ReduceSum(input, wrong_size, 0), ArrayError);
  EXPECT_EQ(data, original);
  if (context.Size() > 1) {
    EXPECT_THROW(
        context.Sum(std::span(data).first(context.Rank() == 0 ? 3 : 4)),
        ArrayError);
    if (context.Rank() == 0) {
      EXPECT_THROW(context.Sum(std::span(data)), ArrayError);
    } else {
      std::array<float, 5> other{};
      EXPECT_THROW(context.Sum(std::span(other)), ArrayError);
    }
    EXPECT_EQ(data, original);
  }
  context.Require(true);
  context.Close();
  policy.transfer_bytes = 1;
  ExecutionContext small_chunks(runtime, policy);
  EXPECT_THROW(small_chunks.Sum(std::span(data)), ArrayError);
  EXPECT_EQ(data, original);
  small_chunks.Close();
  runtime.Shutdown();
}

TEST(ParallelMpiHost, RejectsSingleThreadSupport) {
  int provided = 0;
  ASSERT_EQ(MPI_Query_thread(&provided), MPI_SUCCESS);
  if (provided != MPI_THREAD_SINGLE) {
    GTEST_SKIP();
  }
  bool rejected = false;
  try {
    Runtime runtime(SharedNodeTestOptions());
    runtime.Shutdown();
  } catch (const ArrayError& error) {
    rejected = error.Code() == ArrayErrorCode::kThread;
  }
  EXPECT_TRUE(rejected);
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  if (argc > 1 && std::string_view(argv[1]) == "--host-single") {
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided) !=
        MPI_SUCCESS) {
      return 2;
    }
    ::testing::InitGoogleTest(&argc, argv);
    ::testing::GTEST_FLAG(filter) = "ParallelMpiHost.*";
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return provided == MPI_THREAD_SINGLE ? result : 1;
  }
  const bool strict =
      argc > 1 && std::string_view(argv[1]) == "--reject-intranode";
  autoqc::Runtime runtime(strict ? autoqc::RuntimeOptions{.use_mpi = true}
                                 : autoqc::SharedNodeTestOptions(),
                          &argc, &argv);
  if (!runtime.OwnsMpi()) {
    return 2;
  }
  if (argc > 1 && std::string_view(argv[1]) == "--reject-intranode") {
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &node);
    int count = 0, maximum = 0;
    MPI_Comm_size(node, &count);
    MPI_Comm_free(&node);
    MPI_Allreduce(&count, &maximum, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (maximum < 2) {
      runtime.Shutdown();
      return 77;
    }
    int rejected = 0, all_rejected = 0;
    try {
      autoqc::ExecutionContext context(runtime);
      context.Close();
    } catch (const autoqc::ArrayError& error) {
      rejected += error.Code() == autoqc::ArrayErrorCode::kTopology ? 1 : 0;
    }
    try {
      autoqc::ExecutionContext context(MPI_COMM_WORLD);
      context.Close();
    } catch (const autoqc::ArrayError& error) {
      rejected += error.Code() == autoqc::ArrayErrorCode::kTopology ? 1 : 0;
    }
    MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    runtime.Shutdown();
    return all_rejected == 2 ? 0 : 1;
  }
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int local = 1, global = 1;
  try {
    local = RUN_ALL_TESTS();
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    runtime.Shutdown();
  } catch (...) {
    MPI_Abort(MPI_COMM_WORLD, 3);
    return 3;
  }
  int finalized = 0;
  MPI_Finalized(&finalized);
  return finalized ? global : 2;
} catch (...) {
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
  return 3;
}

#else
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <limits>
#include <span>
#include <thread>

#include <gtest/gtest.h>

#include "utils/affinity.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/memory_plan.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

#if ((defined(AUTOQC_USE_MKL)))
#include <mkl_service.h>
#endif

// parallel
namespace autoqc {

TEST(ParallelBinding, InvalidArgumentsAndForeignThreadLeaveResourcesUntouched) {
  BudgetAllocator budget(SystemAllocator());
  EXPECT_THROW(BindCpuSocket(-1, budget.GetAllocator()), ArrayError);
  EXPECT_THROW(BindCpuSocket(0, budget.GetAllocator(), -1), ArrayError);
  bool rejected = false;
  std::jthread worker([&] {
    try {
      BindCpuSocket(0, budget.GetAllocator(), 1, false);
    } catch (const ArrayError&) {
      rejected = true;
    }
  });
  worker.join();
  EXPECT_TRUE(rejected);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  EXPECT_EQ(budget.Stats().allocations, 0);
}

#if defined(__linux__)
static void CheckStartupBinding() {
  try {
    unsigned cpu = 0;
    ArrayRequire(syscall(SYS_getcpu, &cpu, nullptr, nullptr) == 0);
    std::array<char, 128> path{};
    const auto end = msg::format_to(
        path.begin(),
        "/sys/devices/system/cpu/cpu{}/topology/physical_package_id", cpu);
    *end = '\0';
    const int file = open(path.data(), O_RDONLY | O_CLOEXEC);
    ArrayRequire(file >= 0);
    std::array<char, 32> text{};
    const auto bytes = read(file, text.data(), text.size());
    const auto closed = close(file);
    ArrayRequire(bytes > 0 && closed == 0);
    int socket = -1;
    ArrayRequire(std::from_chars(text.data(), text.data() + bytes, socket).ec ==
                 std::errc{});
    BudgetAllocator limited(SystemAllocator(), 256);
    bool exhausted = false;
    try {
      BindCpuSocket(socket, limited.GetAllocator(), 1, false);
    } catch (const std::bad_alloc&) {
      exhausted = true;
    }
    ArrayRequire(exhausted && limited.Stats().live_bytes == 0);
    BudgetAllocator budget(SystemAllocator());
    const auto info = BindCpuSocket(socket, budget.GetAllocator(), 0, false);
    ArrayRequire(info.socket == socket && info.cores > 0 &&
                 info.logical_cpus >= info.cores && !info.memory_bound);
    ArrayRequire(budget.Stats().live_bytes == 0);
#ifdef _OPENMP
    ArrayRequire(info.threads == info.cores &&
                 omp_get_max_threads() == info.threads &&
                 omp_get_proc_bind() == omp_proc_bind_close);
    auto backing = Buffer<int>::Create(budget.GetAllocator(),
                                       ArrayMultiply(2, info.logical_cpus));
    ArrayRequire(static_cast<bool>(backing));
    int failures = 0;
#pragma omp parallel num_threads(std::min(2, info.threads)) \
    reduction(+ : failures)
    {
      unsigned actual = 0;
      failures += syscall(SYS_getcpu, &actual, nullptr, nullptr) != 0;
      const int place = omp_get_place_num();
      const auto offset =
          static_cast<std::size_t>(omp_get_thread_num()) * info.logical_cpus;
      auto members = backing.Value().Span().subspan(offset, info.logical_cpus);
      const auto count = omp_get_place_num_procs(place);
      if (place < 0 || count <= 0 || count > static_cast<int>(members.size())) {
        ++failures;
      } else {
        omp_get_place_proc_ids(place, members.data());
        failures +=
            std::find(members.begin(), members.begin() + count,
                      static_cast<int>(actual)) == members.begin() + count;
      }
    }
    ArrayRequire(failures == 0);
    backing.Value() = {};
#else
    ArrayRequire(info.threads == 1);
#endif
    ArrayRequire(budget.Stats().live_bytes == 0);
    std::exit(0);
  } catch (const std::exception& error) {
    msg::println<0>(stderr, "binding test: {}", error.what());
    std::exit(1);
  }
}

TEST(ParallelBinding, FreshProcessBindsAvailableSocketAndOpenMpWorkers) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  // Re-exec isolates process-global startup configuration from other tests.
  EXPECT_EXIT(CheckStartupBinding(), ::testing::ExitedWithCode(0), "");
}
#endif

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

TEST(Parallel, LocalContextAndBulkReductionsRemainLocalWithoutMpi) {
  constexpr auto kIntMax =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  static_assert(ArrayMpiCount(kIntMax + 7, kIntMax + 3) ==
                std::numeric_limits<int>::max());
  static_assert(ArrayMpiCount(kIntMax + 7, 3) == 3);
  static_assert(ArrayMpiCount(0) == 0);
  Runtime runtime;
  ExecutionContext parent(runtime);
  auto local = parent.Local();
  EXPECT_EQ(local.Rank(), 0);
  EXPECT_EQ(local.Size(), 1);
  std::array<double, 3> input{1, 2, 3}, output{};
  local.ReduceSum(std::span<const double>(input), std::span<double>(output), 0);
  EXPECT_EQ(input, output);
  local.Sum(std::span(output));
  EXPECT_EQ(input, output);
  EXPECT_EQ(local.Stats().messages, 0);
  EXPECT_EQ(local.Stats().protocol_calls, 0);
  EXPECT_THROW(local.ReduceSum(std::span<const double>(input),
                               std::span<double>(output), 1),
               ArrayError);
  EXPECT_THROW(local.ReduceSum(std::span<const double>(input),
                               std::span<double>(output), -1),
               ArrayError);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
  local.Close();
  parent.Close();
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

TEST(Parallel, PreparationPhaseSupportsLocalContextAndNullFacade) {
  Runtime runtime;
  ExecutionContext context(runtime);
  EXPECT_NO_THROW(CollectivePhase(context, [&] {
    auto local = context.Local();
    EXPECT_EQ(local.Size(), 1);
  }));
  EXPECT_THROW(CollectivePhase(context, [] { throw std::bad_alloc(); }),
               ArrayError);
  EXPECT_THROW(CollectivePhase(static_cast<ExecutionContext*>(nullptr),
                               [] { throw std::bad_alloc(); }),
               std::bad_alloc);
  EXPECT_NO_THROW(CollectivePhase(context, [] {}));
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
#endif
