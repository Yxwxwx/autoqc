#include "utils/storage.hpp"

#include <array>
#include <chrono>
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
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
TEST(Storage, CapabilityNamesAndBoundedBytePacking) {
#if defined(AUTOQC_USE_HDF5)
  EXPECT_TRUE(HdfStorageAvailable());
#else
  EXPECT_FALSE(HdfStorageAvailable());
#endif
  EXPECT_NO_THROW(CheckStorageName("module-17.data"));
  for (const auto* name : {"", ".", "..", "../x", "/absolute", "x/y", "x\\y"}) {
    EXPECT_THROW(CheckStorageName(name), StorageError);
  }
  BudgetAllocator budget(SystemAllocator());
  {
    IOPlan<std::byte, 2> plan(budget.GetAllocator(), 3);
    EXPECT_EQ(plan.Capacity(), 3);
    EXPECT_EQ(plan.Stats().buffer_bytes, 3);
    std::array<std::byte, 6> bytes{std::byte{1}, std::byte{2}, std::byte{3},
                                   std::byte{4}, std::byte{5}, std::byte{6}};
    NDArray<std::byte, 2> view(bytes, {2, 3});
    std::array<std::byte, 3> packed{};
    PackRangeInto(view.SliceAxis(1, NDArraySlice::Range({}, {}, -1)), 1,
                  std::span(packed));
    EXPECT_EQ(packed, (std::array{std::byte{2}, std::byte{1}, std::byte{6}}));
    UnpackRangeInto(std::span<const std::byte>(packed), 0, view);
    EXPECT_EQ(bytes[0], std::byte{2});
    EXPECT_THROW((IOPlan<double, 2>(budget.GetAllocator(), 7)), ArrayError);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(Storage, BackendSelectionIsExplicitAndMissingCapabilitiesReject) {
  Runtime runtime;
  ExecutionContext context(runtime);
  if (HdfStorageAvailable()) {
    EXPECT_EQ(SelectHdfBackend(context, {}), HdfBackend::kSerial);
    HdfStoragePolicy shared{StorageScope::kShared, HdfBackend::kAuto, false,
                            true};
    EXPECT_THROW(SelectHdfBackend(context, shared), StorageError);
    shared.allow_root_streaming = true;
    EXPECT_EQ(SelectHdfBackend(context, shared), HdfBackend::kRootStreaming);
    shared.backend = HdfBackend::kParallel;
    EXPECT_THROW(SelectHdfBackend(context, shared), StorageError);
    shared.backend = HdfBackend::kRootStreaming;
    shared.shared_path = false;
    EXPECT_THROW(SelectHdfBackend(context, shared), ArrayError);
  } else {
    EXPECT_THROW(SelectHdfBackend(context, {}), StorageError);
  }
  context.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_USE_HDF5)
// CTest's working directory is the configured build beneath ./tmp/.
class StorageTestPath {
 public:
  explicit StorageTestPath(const char* key) {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const int size =
        std::snprintf(path_.data(), path_.size(), "storage-%s-%lld.h5", key,
                      static_cast<long long>(nonce));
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
    EXPECT_GT(plan.Stats().calls, 6);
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
TEST(Storage,
     NonSelfInversePermutationNegativeStrideConjugationAndSpecialValues) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("layout");
  using T = std::complex<double>;
  std::array<T, 80> storage{};
  NDArray<T, 3> padded(storage, {2, 3, 5}, {40, 10, 1});
  for (std::size_t i = 0; i < padded.Size(); ++i) {
    padded.data()[padded.LinearOffset(i)] = StorageTestValue<T>(i);
  }
  padded.At({0, 0, 0}) = T(std::numeric_limits<double>::infinity(), -0.0);
  padded.At({1, 2, 4}) = T(std::numeric_limits<double>::quiet_NaN(), 2.0);
  auto input = padded.TransposeView({1, 2, 0})
                   .SliceAxis(1, NDArraySlice::Range({}, {}, -1))
                   .Conjugate();
  std::array<T, 30> output_data{};
  auto output = NDArray<T, 3>(output_data, {3, 5, 2}, ArrayOrder::kColumnMajor)
                    .SliceAxis(0, NDArraySlice::Range({}, {}, -1));
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive);
    auto data = file.Create<T, 3>("permuted",
                                  {{3, 5, 2}, HdfLayout::kChunked, {2, 3, 1}});
    IOPlan<T, 3> plan(SystemAllocator(),
                      3 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    EXPECT_EQ(data.Describe().chunks, (std::array<std::size_t, 3>{2, 3, 1}));
    data.WriteBlock({0, 0, 0}, input, plan);
    data.ReadBlockInto({0, 0, 0}, output, plan);
    for (std::size_t i = 0; i < input.Size(); ++i) {
      const auto expected = input.Read(input.LinearOffset(i));
      const auto actual = output.Read(output.LinearOffset(i));
      if (std::isnan(expected.real())) {
        EXPECT_TRUE(std::isnan(actual.real()));
      } else {
        EXPECT_EQ(actual.real(), expected.real());
      }
      EXPECT_EQ(actual.imag(), expected.imag());
      if (expected.imag() == 0) {
        EXPECT_EQ(std::signbit(actual.imag()), std::signbit(expected.imag()));
      }
    }
  }
  context.Close();
  runtime.Shutdown();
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
TEST(Storage, AllocationFailureThreadGuardAndExplicitCloseOrder) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("lifetime");
  {
    BudgetAllocator zero(SystemAllocator(), 0);
    EXPECT_THROW((IOPlan<double, 2>(zero.GetAllocator(), 24)), ArrayError);
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive);
    auto data = file.Create<double, 2>("data", {{2, 3}});
    bool rejected = false;
    std::thread worker([&] {
      try {
        auto wrong_thread = file.Open<double, 2>("data");
      } catch (const ArrayError&) {
        rejected = true;
      }
    });
    worker.join();
    EXPECT_TRUE(rejected);
    data.Close();
    data.Close();
    file.Close();
    file.Close();
    EXPECT_THROW(file.Flush(), StorageError);
  }
  context.Close();
  runtime.Shutdown();
}
TEST(Storage, EmptyDatasetAndChunkPolicyAreExplicit) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("empty");
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive);
    EXPECT_THROW(
        (file.Create<double, 2>("bad", {{2, 3}, HdfLayout::kChunked, {0, 2}})),
        ArrayError);
    auto empty = file.Create<double, 2>("empty", {{0, 7}});
    std::array<double, 0> values{};
    IOPlan<double, 2> plan(SystemAllocator(), sizeof(double));
    empty.WriteBlock({0, 0}, NDArray<double, 2>(values, {0, 7}), plan);
    empty.ReadBlockInto({0, 0}, NDArray<double, 2>(values, {0, 7}), plan);
    EXPECT_TRUE(plan.Stats().output_valid);
    EXPECT_EQ(plan.Stats().calls, 0);
    empty.Close();
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Storage, InterruptedReadInvalidatesOutputAndCloseFailureIsExplicit) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("faults");
  StorageFaults faults;
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, &faults);
    auto data = file.Create<double, 2>("data", {{2, 7}});
    IOPlan<double, 2> plan(SystemAllocator(), 3 * sizeof(double));
    std::array<double, 14> input{}, output{};
    input.fill(9);
    output.fill(-1);
    data.WriteBlock({0, 0}, NDArray<double, 2>(input, {2, 7}), plan);
    faults.reads_before_error = 1;
    EXPECT_THROW(
        data.ReadBlockInto({0, 0}, NDArray<double, 2>(output, {2, 7}), plan),
        StorageError);
    EXPECT_FALSE(plan.Stats().output_valid);
    EXPECT_EQ(output[0], 9);
    EXPECT_EQ(output[3], -1);
    data.ReadBlockInto({0, 0}, NDArray<double, 2>(output, {2, 7}), plan);
    EXPECT_TRUE(plan.Stats().output_valid);
    EXPECT_EQ(input, output);
    faults.writes_before_error = 0;
    EXPECT_THROW(
        data.WriteBlock({0, 0}, NDArray<double, 2>(input, {2, 7}), plan),
        StorageError);
    data.Close();
    faults.fail_close = true;
    EXPECT_THROW(file.Close(), StorageError);
    EXPECT_THROW(context.Close(), ArrayError);
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Storage, SharedSingleRankUsesTheSameBoundedTransfer) {
  Runtime runtime;
  ExecutionContext context(runtime);
  StorageTestPath path("shared-local");
  {
    HdfStoragePolicy policy{StorageScope::kShared, HdfBackend::kRootStreaming,
                            false, true};
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 9, {}, nullptr, policy);
    auto data = file.Create<double, 2>("data", {{2, 7}});
    IOPlan<double, 2> plan(SystemAllocator(), 3 * sizeof(double));
    std::array<double, 14> input{}, output{};
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<double>(i);
    }
    data.WriteBlock({0, 0}, NDArray<double, 2>(input, {2, 7}), plan);
    data.ReadBlockInto({0, 0}, NDArray<double, 2>(output, {2, 7}), plan);
    EXPECT_EQ(input, output);
    EXPECT_EQ(file.Backend(), HdfBackend::kRootStreaming);
    EXPECT_FALSE(plan.Stats().requested_collective);
    EXPECT_EQ(plan.Stats().actual_mode, HdfIoMode::kSerial);
    data.Close();
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Storage, H5pyInteroperability) {
  const char* stage = std::getenv("AUTOQC_STORAGE_INTEROP_STAGE");
  const char* path = std::getenv("AUTOQC_STORAGE_INTEROP_PATH");
  if (!stage || !path) {
    GTEST_SKIP() << "Invoked by independent h5py integration driver";
  }
  Runtime runtime;
  ExecutionContext context(runtime);
  using T = std::complex<double>;
  std::array<T, 30> values{};
  std::array<std::int64_t, 4> integers{
      std::numeric_limits<std::int64_t>::min(), -9007199254740993LL,
      9007199254740993LL, std::numeric_limits<std::int64_t>::max()};
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = StorageTestValue<T>(i);
  }
  if (std::string_view(stage) == "write") {
    HdfFile file(context, SystemAllocator(), path,
                 HdfFileMode::kCreateExclusive, 23);
    auto data = file.Create<T, 3>("complex",
                                  {{3, 5, 2}, HdfLayout::kChunked, {2, 3, 1}});
    IOPlan<T, 3> plan(SystemAllocator(),
                      8 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    auto input =
        NDArray<T, 3>(values, {2, 3, 5}).TransposeView({1, 2, 0}).Conjugate();
    data.WriteBlock({0, 0, 0}, input, plan);
    auto fixed = file.Create<std::int64_t, 1>("integer", {{4}});
    IOPlan<std::int64_t, 1> fixed_plan(SystemAllocator(),
                                       2 * sizeof(std::int64_t));
    fixed.WriteBlock({0}, NDArray<std::int64_t, 1>(integers, {4}), fixed_plan);
    fixed.Close();
    data.Close();
    file.Flush();
    file.Close();
  } else {
    ASSERT_EQ(std::string_view(stage), "read");
    HdfFile file(context, SystemAllocator(), path, HdfFileMode::kReadOnly);
    EXPECT_EQ(file.Generation(), 31);
    auto data = file.Open<T, 3>("complex");
    IOPlan<T, 3> plan(SystemAllocator(),
                      8 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    std::array<T, 30> output{};
    auto destination =
        NDArray<T, 3>(output, {3, 5, 2}, ArrayOrder::kColumnMajor);
    data.ReadBlockInto({0, 0, 0}, destination, plan);
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 5; ++j) {
        for (std::size_t k = 0; k < 2; ++k) {
          const auto linear = (k * 3 + i) * 5 + j;
          EXPECT_EQ(destination.At({i, j, k}),
                    std::conj(StorageTestValue<T>(linear)));
        }
      }
    }
    auto fixed = file.Open<std::int64_t, 1>("integer");
    IOPlan<std::int64_t, 1> fixed_plan(SystemAllocator(),
                                       2 * sizeof(std::int64_t));
    std::array<std::int64_t, 4> result{};
    fixed.ReadBlockInto({0}, NDArray<std::int64_t, 1>(result, {4}), fixed_plan);
    EXPECT_EQ(result, integers);
  }
  context.Close();
  runtime.Shutdown();
}
#endif  // AUTOQC_USE_HDF5
}  // namespace autoqc
