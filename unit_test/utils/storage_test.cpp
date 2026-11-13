#if defined(AUTOQC_TEST_DISTRIBUTED)
#include <stdlib.h>
#if defined(AUTOQC_USE_HDF5)
#include <H5Fpublic.h>
#endif

#include <hdf5.h>
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif
#if defined(_WIN32)
#include <direct.h>

#include <chrono>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string_view>
#include <thread>
#include <type_traits>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/storage.hpp"

namespace autoqc {
#if defined(AUTOQC_USE_MPI)
inline constexpr bool kStorageTestUseMpi = true;
#else
inline constexpr bool kStorageTestUseMpi = false;
#endif
static RuntimeOptions TestRuntimeOptions() {
  return {.use_mpi = kStorageTestUseMpi,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

static bool CreateStorageTestDirectory(std::span<char> directory) {
#if defined(_WIN32)
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  for (int attempt = 0; attempt < 128; ++attempt) {
    const auto formatted =
        msg::format_to_n(directory.data(), directory.size() - 1,
                         "storage-shared-{}-{}", nonce, attempt);
    *formatted.out = '\0';
    const auto size = formatted.size;
    if (size <= 0 || static_cast<std::size_t>(size) >= directory.size()) {
      return false;
    }
    if (_mkdir(directory.data()) == 0) {
      return true;
    }
    if (errno != EEXIST) {
      return false;
    }
  }
  return false;
#else
  constexpr std::string_view kPattern = "storage-shared-XXXXXX";
  std::copy(kPattern.begin(), kPattern.end(), directory.begin());
  return mkdtemp(directory.data()) != nullptr;
#endif
}
static int RemoveStorageTestDirectory(const char* directory) {
#if defined(_WIN32)
  return _rmdir(directory);
#else
  return rmdir(directory);
#endif
}
static ExecutionPolicy StorageMpiPolicy() {
  ExecutionPolicy policy;
  policy.transfer_bytes = sizeof(std::complex<double>);
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = std::min(2, omp_get_max_threads());
#endif
  return policy;
}
static HdfStoragePolicy RootStoragePolicy(const ExecutionContext& context) {
  return {StorageScope::kShared, HdfBackend::kRootStreaming, false, true,
          context.Size() - 1};
}
// Atomically owns a test directory under CTest's tmp/ build directory. Cleanup
// is local and touches only that directory's registered file, never a
// collective.
class SharedStorageTestPath {
 public:
  explicit SharedStorageTestPath(ExecutionContext& context)
      : context_(context) {
    context.Validate([&] {
      if (context.Rank() == 0) {
        StorageRequire(CreateStorageTestDirectory(directory_),
                       StorageErrorCode::kIo);
        const auto formatted = msg::format_to_n(
            path_.data(), static_cast<std::ptrdiff_t>(path_.size() - 1),
            "{}/data.h5", directory_.data());
        *formatted.out = '\0';
        const auto size = formatted.size;
        ArrayRequire(size > 0 && static_cast<std::size_t>(size) < path_.size());
      }
    });
    context.Broadcast(std::as_writable_bytes(std::span(path_)), 0);
  }
  SharedStorageTestPath(const SharedStorageTestPath&) = delete;
  SharedStorageTestPath& operator=(const SharedStorageTestPath&) = delete;
  ~SharedStorageTestPath() {
    if (context_.Rank() == 0) {
      const int removed = std::remove(path_.data());
      EXPECT_TRUE(removed == 0 || errno == ENOENT);
      EXPECT_EQ(RemoveStorageTestDirectory(directory_.data()), 0);
    }
  }
  const char* Get() const noexcept {
    return path_.data();
  }
  const char* Directory() const noexcept {
    return directory_.data();
  }

 private:
  ExecutionContext& context_;
  std::array<char, 128> path_{}, directory_{};
};
template <class T>
static T StorageMpiValue(std::size_t i, std::size_t j) {
  const auto real = static_cast<double>((3 * i + j) % 13) * 0.1 - 0.3;
  if constexpr (std::is_arithmetic_v<T>) {
    return static_cast<T>(real);
  } else {
    return T(
        static_cast<ArrayReal<T>>(real),
        static_cast<ArrayReal<T>>(static_cast<double>((i + j) % 7) * 0.03));
  }
}
template <class T>
static void GenerateStoredTensor(ExecutionContext& context,
                                 GlobalArrayView<T, 2> tensor) {
  MapTiles(context, tensor,
           [](const auto& origin, const auto& view, WorkerContext&) {
             for (std::size_t i = 0; i < view.shape()[0]; ++i) {
               for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                 view.At({i, j}) =
                     StorageMpiValue<T>(origin[0] + i, origin[1] + j);
               }
             }
           });
}
template <class T>
static void CheckStoredGemm() {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  BudgetAllocator budget(SystemAllocator());
  SharedStorageTestPath path(context);
  {
    GlobalArray<T, 2> a(context, budget.GetAllocator(), {{7, 5}, {3, 2}});
    GlobalArray<T, 2> b(context, budget.GetAllocator(), {{5, 11}, {2, 4}});
    GlobalArray<T, 2> c(context, budget.GetAllocator(), {{7, 11}, {3, 4}});
    GlobalArray<T, 2> restored(context, budget.GetAllocator(),
                               {{7, 11}, {2, 5}});
    GlobalArrayGemmPlan<T, 2> gemm(context, budget.GetAllocator(),
                                   a.Handle().Conjugate(), b.Handle(),
                                   c.Handle(), {3, 3, 2});
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 31, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<T, 2>("contraction", {{7, 11}});
    IOPlan<T, 2> io(
        budget.GetAllocator(),
        3 * (sizeof(T) +
             (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0)));
    // All plans are prepared while numerical values remain unknown.
    GenerateStoredTensor(context, a.Handle());
    GenerateStoredTensor(context, b.Handle());
    const auto allocations = budget.Stats().allocations;
    const auto live = budget.Stats().live_bytes;
    for (int round = 0; round < 3; ++round) {
      gemm.Execute();
      auto previous_rounds = io.Stats().tensor_rounds;
      auto previous_tiles = io.Stats().local_tensor_tiles;
      data.WriteArray(c.Handle().Conjugate(), io);
      const auto ranks = static_cast<std::size_t>(context.Size());
      EXPECT_EQ(io.Stats().tensor_rounds - previous_rounds,
                (9 + ranks - 1) / ranks);
      EXPECT_EQ(io.Stats().local_tensor_tiles - previous_tiles,
                c.LocalTileCount());
      EXPECT_EQ(io.Stats().max_submitting_ranks,
                std::min(ranks, std::size_t{9}));
      Fill(context, restored.Handle(), T{});
      previous_rounds = io.Stats().tensor_rounds;
      previous_tiles = io.Stats().local_tensor_tiles;
      data.ReadArrayInto(restored.Handle(), io);
      EXPECT_EQ(io.Stats().tensor_rounds - previous_rounds,
                (12 + ranks - 1) / ranks);
      EXPECT_EQ(io.Stats().local_tensor_tiles - previous_tiles,
                restored.LocalTileCount());
      MapTiles(
          context, restored.Handle().AsConst(),
          [&](const auto& origin, const auto& view, WorkerContext&) {
            for (std::size_t i = 0; i < view.shape()[0]; ++i) {
              for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                T expected{};
                for (std::size_t k = 0; k < 5; ++k) {
                  expected +=
                      ArrayConjugate(StorageMpiValue<T>(origin[0] + i, k)) *
                      StorageMpiValue<T>(k, origin[1] + j);
                }
                expected = ArrayConjugate(expected);
                const double tolerance =
                    sizeof(ArrayReal<T>) == sizeof(float) ? 2e-6 : 2e-13;
                EXPECT_NEAR(std::abs(view.At({i, j}) - expected), 0, tolerance);
              }
            }
          });
      EXPECT_TRUE(io.Stats().output_valid);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      EXPECT_EQ(budget.Stats().live_bytes, live);
    }
#ifdef _OPENMP
    EXPECT_EQ(context.Stats().max_threads_observed, 2);
#endif
    EXPECT_LE(io.Stats().buffer_bytes, 6 * sizeof(T));
    EXPECT_EQ(file.Backend(), HdfBackend::kRootStreaming);
    EXPECT_FALSE(io.Stats().requested_collective);
    EXPECT_EQ(io.Stats().actual_mode, HdfIoMode::kSerial);
    if (kStorageTestUseMpi) {
      EXPECT_GT(context.Stats().received_bytes, 0);
    } else {
      EXPECT_EQ(context.Stats().received_bytes, 0);
    }
    data.Close();
    file.Flush();
    file.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, RemoteGemmAndRetiledSharedRoundTripAllFourScalars) {
  CheckStoredGemm<float>();
  CheckStoredGemm<double>();
  CheckStoredGemm<std::complex<float>>();
  CheckStoredGemm<std::complex<double>>();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::TestRuntimeOptions(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int local = 1, global = 1;
  try {
    local = RUN_ALL_TESTS();
    if (H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL) != 0) {
      local = 1;
    }
#if defined(AUTOQC_USE_MPI)
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#else
    global = local;
#endif
    runtime.Shutdown();
  } catch (...) {
#if defined(AUTOQC_USE_MPI)
    MPI_Abort(MPI_COMM_WORLD, 3);
#endif
    return 3;
  }
  return global;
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

#else
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/storage.hpp"

// storage
#ifdef AUTOQC_USE_HDF5
#include <chrono>
#include <complex>
#include <cstdint>
#include <type_traits>

#include "utils/msg.hpp"
#endif

namespace autoqc {
static_assert(std::is_same_v<IOPlan<double, 2>::Wire, double>);
static_assert(std::is_same_v<IOPlan<std::byte, 2>::Wire, std::byte>);
static_assert(std::is_same_v<IOPlan<std::complex<float>, 2>::Wire,
                             StorageComplexPod<float>>);
static_assert(std::is_same_v<IOPlan<std::complex<double>, 2>::Wire,
                             StorageComplexPod<double>>);
static_assert(sizeof(StorageWire<std::complex<double>>) == 2 * sizeof(double));

#if defined(AUTOQC_USE_HDF5)
// CTest's working directory is the configured build beneath ./tmp/.
class StorageTestPath {
 public:
  explicit StorageTestPath(const char* key) {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto formatted = msg::format_to_n(
        path_.data(), static_cast<std::ptrdiff_t>(path_.size() - 1),
        "storage-{}-{}.h5", key, nonce);
    *formatted.out = '\0';
    const auto size = formatted.size;
    if (size <= 0 || static_cast<std::size_t>(size) >= path_.size()) {
      throw StorageError(StorageErrorCode::kName);
    }
  }
  StorageTestPath(const StorageTestPath&) = delete;
  StorageTestPath& operator=(const StorageTestPath&) = delete;
  ~StorageTestPath() {
    std::remove(path_.data());
  }
  const char* Get() const noexcept {
    return path_.data();
  }

 private:
  std::array<char, 160> path_{};
};

template <StorageScalar T>
static T StorageTestValue(std::size_t i) {
  if constexpr (kStorageComplex<T>) {
    using Real = typename T::value_type;
    return T(static_cast<Real>(i) - Real{7}, static_cast<Real>(i % 5));
  } else {
    return static_cast<T>(i);
  }
}
template <StorageScalar T>
static void CheckStorageType() {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("dtype");
  BudgetAllocator budget(SystemAllocator());
  std::array<T, 35> source{}, output{};
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = StorageTestValue<T>(i);
  }
  {
    IOPlan<T, 2> plan(
        budget.GetAllocator(),
        3 * (sizeof(T) +
             (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0)));
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 17);
    auto data = file.Create<T, 2>("typed", {{5, 7}});
    const auto allocations = budget.Stats().allocations;
    for (int round = 0; round < 3; ++round) {
      data.WriteBlock({0, 0}, NDArray<T, 2>(source, {5, 7}), plan);
      data.ReadBlockInto({0, 0}, NDArray<T, 2>(output, {5, 7}), plan);
      EXPECT_EQ(output, source);
    }
    EXPECT_TRUE(plan.Stats().output_valid);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_EQ(plan.Stats().written_bytes, 3 * source.size() * sizeof(T));
    EXPECT_EQ(plan.Stats().read_bytes, 3 * source.size() * sizeof(T));
    EXPECT_EQ(plan.Stats().packed_bytes, 0U);
    EXPECT_GT(plan.Stats().calls, 6);
    if constexpr (kStorageComplex<T>) {
      auto input = NDArray<T, 2>(source, {5, 7});
      data.WriteBlock({0, 0}, input.Conjugate(), plan);
      data.ReadBlockInto({0, 0}, NDArray<T, 2>(output, {5, 7}), plan);
      for (std::size_t i = 0; i < source.size(); ++i) {
        EXPECT_EQ(output[i], std::conj(source[i]));
      }
      data.WriteBlock({0, 0}, input, plan);
      const auto saved = output;
      EXPECT_THROW((NDArray<T, 2>(output, {5, 7}, {7, 1}, 0, true)),
                   ArrayError);
      EXPECT_EQ(output, saved);
      const NDArray<T, 2> reordered(output, {5, 7}, ArrayOrder::kColumnMajor);
      data.ReadBlockInto({0, 0}, reordered, plan);
      for (std::size_t i = 0; i < source.size(); ++i) {
        EXPECT_EQ(reordered.Read(reordered.LinearOffset(i)), source[i]);
      }
      EXPECT_GT(plan.Stats().packed_bytes, 0U);
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
    data.Close();
    file.Flush();
    file.Close();
  }
  {
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kReadOnly);
    auto data = file.Open<T, 2>("typed");
    IOPlan<T, 2> plan(
        budget.GetAllocator(),
        4 * (sizeof(T) +
             (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0)));
    EXPECT_EQ(data.Describe().shape, (std::array<std::size_t, 2>{5, 7}));
    EXPECT_EQ(data.Describe().dtype, StorageType<T>());
    EXPECT_EQ(data.Describe().generation, 17);
    data.ReadBlockInto({0, 0}, NDArray<T, 2>(output, {5, 7}), plan);
    EXPECT_EQ(output, source);
    EXPECT_THROW(data.WriteBlock({0, 0}, NDArray<T, 2>(source, {5, 7}), plan),
                 ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}
TEST(Storage, AllFixedWidthTypesRoundTripWithoutExecutionAllocation) {
  CheckStorageType<float>();
  CheckStorageType<double>();
  CheckStorageType<std::complex<float>>();
  CheckStorageType<std::complex<double>>();
  CheckStorageType<std::int8_t>();
  CheckStorageType<std::uint8_t>();
  CheckStorageType<std::int16_t>();
  CheckStorageType<std::uint16_t>();
  CheckStorageType<std::int32_t>();
  CheckStorageType<std::uint32_t>();
  CheckStorageType<std::int64_t>();
  CheckStorageType<std::uint64_t>();
  CheckStorageType<std::byte>();
}

TEST(Storage, HyperslabsValidationEmptyBlocksAndReadOnlySchema) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("blocks");
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 4);
    auto data = file.Create<std::int32_t, 2>("integer", {{7, 11}});
    IOPlan<std::int32_t, 2> plan(SystemAllocator(), 3 * sizeof(std::int32_t));
    std::array<std::int32_t, 77> output{};
    data.WriteBlock({0, 0}, NDArray<std::int32_t, 2>(output, {7, 11}), plan);
    std::array<std::int32_t, 15> input{};
    input.fill(9);
    data.WriteBlock({4, 6}, NDArray<std::int32_t, 2>(input, {3, 5}), plan);
    data.ReadBlockInto({0, 0}, NDArray<std::int32_t, 2>(output, {7, 11}), plan);
    for (std::size_t i = 0; i < 7; ++i) {
      for (std::size_t j = 0; j < 11; ++j) {
        EXPECT_EQ(output[i * 11 + j], i >= 4 && j >= 6 ? 9 : 0);
      }
    }
    const auto before = output;
    EXPECT_THROW(data.ReadBlockInto(
                     {7, 0}, NDArray<std::int32_t, 2>(output, {7, 11}), plan),
                 ArrayError);
    EXPECT_EQ(output, before);
    EXPECT_TRUE(plan.Stats().output_valid);
    NDArray<std::int32_t, 2> alias(output, {2, 2}, {1, 1});
    EXPECT_THROW(data.ReadBlockInto({0, 0}, alias, plan), ArrayError);
    EXPECT_EQ(output, before);
    std::array<std::int32_t, 0> empty{};
    const auto calls = plan.Stats().calls;
    data.WriteBlock({7, 11}, NDArray<std::int32_t, 2>(empty, {0, 0}), plan);
    data.ReadBlockInto({7, 11}, NDArray<std::int32_t, 2>(empty, {0, 0}), plan);
    EXPECT_EQ(plan.Stats().calls, calls);
    EXPECT_THROW((file.Open<double, 2>("integer")), StorageError);
    EXPECT_THROW((file.Open<std::int32_t, 3>("integer")), StorageError);
    EXPECT_THROW((file.Create<float, 2>("../escape", {{1, 1}})), StorageError);
    EXPECT_THROW(file.Close(), StorageError);
    EXPECT_THROW(context.Close(), ArrayError);
    data.Close();
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}

#endif  // AUTOQC_USE_HDF5
}  // namespace autoqc
#endif
