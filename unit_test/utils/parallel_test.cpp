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
#include "utils/threading.hpp"

namespace autoqc {

static RuntimeOptions SharedNodeTestOptions() {
  return {.use_mpi = true,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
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
#include <cstdlib>
#include <exception>
#include <span>
#include <system_error>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>

#include <sys/syscall.h>
#endif

#include <gtest/gtest.h>

#include "utils/affinity.hpp"
#include "utils/allocator.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

#if ((defined(AUTOQC_USE_MKL)))
#include <mkl_service.h>
#endif

// parallel
namespace autoqc {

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

}  // namespace autoqc
#endif
