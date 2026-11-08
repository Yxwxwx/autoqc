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

template <ModuleMemoryElement T>
static void CheckExternalIOResources() {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArray<T, 2> source(context, budget.GetAllocator(), {{7, 5}, {3, 2}});
    GlobalArray<T, 2> output(context, budget.GetAllocator(), {{7, 5}, {2, 3}});
    const auto req = IOPlan<T, 2>::Query(
        3 * (sizeof(T) +
             (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0)));
    EXPECT_EQ(req.elements, 3);
    EXPECT_THROW((IOPlan<T, 2>::Query(0)), ArrayError);
    const auto plan = ModuleMemoryPlan<4>::Prepare(std::array{
        ModuleMemorySlot::For<T>(req.elements, 0, 1, MemoryPurpose::kIo),
        ModuleMemorySlot::For<std::byte>(req.converted_bytes, 0, 1,
                                         MemoryPurpose::kIo),
        ModuleMemorySlot::For<T>(req.elements, 1, 2, MemoryPurpose::kIo),
        ModuleMemorySlot::For<std::byte>(req.converted_bytes, 1, 2,
                                         MemoryPurpose::kIo)});
    auto backing = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(backing);
    ModuleResources resources(plan, backing.Value().Span());
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 1, {}, nullptr,
                 RootStoragePolicy(context));
    auto dataset = file.Create<T, 2>("external", {{7, 5}});
    GenerateStoredTensor(context, source.Handle());
    T* first = nullptr;
    for (std::size_t phase = 0; phase < 2; ++phase) {
      resources.BeginPhaseForOverwrite(phase);
      const auto packed = resources.template Get<T>(2 * phase);
      const auto conversion = resources.template Get<std::byte>(2 * phase + 1);
      if (phase == 0) {
        first = packed.data();
      } else {
        EXPECT_EQ(packed.data(), first);
      }
      alignas(kDefaultAlignment) std::array<T, 8> misaligned{};
      EXPECT_THROW(
          (IOPlan<T, 2>(context,
                        std::span<T>(misaligned).subspan(1, req.elements),
                        conversion)),
          ArrayError);
      if constexpr (kStorageComplex<T>) {
        const auto incomplete = context.Rank() == 0
                                    ? conversion.first(conversion.size() - 1)
                                    : conversion;
        EXPECT_THROW((IOPlan<T, 2>(context, packed, incomplete)), ArrayError);
        EXPECT_THROW((IOPlan<T, 2>(context, packed,
                                   conversion.first(conversion.size() - 1))),
                     ArrayError);
        EXPECT_THROW(
            (IOPlan<T, 2>(context, packed, std::as_writable_bytes(packed))),
            ArrayError);
      }
      {
        IOPlan<T, 2> io(context, packed, conversion);
        EXPECT_EQ(io.Stats().buffer_bytes,
                  req.packed_bytes + req.converted_bytes);
        const auto allocations = budget.Stats().allocations;
        for (int repeat = 0; repeat < 3; ++repeat) {
          dataset.WriteArray(source.Handle().Conjugate(), io);
          Fill(context, output.Handle(), T{});
          dataset.ReadArrayInto(output.Handle(), io);
          EXPECT_TRUE(io.Stats().output_valid);
          MapTiles(context, output.Handle(),
                   [](const auto& origin, const auto& view, WorkerContext&) {
                     for (std::size_t i = 0; i < view.shape()[0]; ++i) {
                       for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                         EXPECT_EQ(view.At({i, j}),
                                   ArrayConjugate(StorageMpiValue<T>(
                                       origin[0] + i, origin[1] + j)));
                       }
                     }
                   });
        }
        EXPECT_EQ(budget.Stats().allocations, allocations);
      }
      {
        auto lease = source.Handle().WriteLocalTile(source.LocalTileId(0));
        IOPlan<T, 2> aliases(
            context, lease.View().Storage().first(req.elements), conversion);
        EXPECT_THROW(dataset.WriteArray(source.Handle(), aliases), ArrayError);
        EXPECT_THROW(dataset.ReadArrayInto(source.Handle(), aliases),
                     ArrayError);
      }
    }
    resources.BeginPhase(2);
    EXPECT_THROW(resources.BeginPhase(0), ArrayError);
    dataset.Close();
    file.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(StorageMpi,
     ExternalIOBuffersReuseModulePhasesWithoutExecutionAllocations) {
  CheckExternalIOResources<double>();
  CheckExternalIOResources<std::complex<double>>();
}

TEST(StorageMpi,
     LocalTileBatchesKeepReplicatedWritesCanonicalAndReadsReplicated) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  BudgetAllocator budget(SystemAllocator());
  {
    GlobalArraySpec<2> spec{{3, 5}, {2, 3}};
    spec.distribution = GlobalArrayDistribution::kReplicated;
    GlobalArray<double, 2> tensor(context, budget.GetAllocator(), spec);
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 1, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<double, 2>("replica", {{3, 5}});
    IOPlan<double, 2> io(budget.GetAllocator(), 3 * sizeof(double));
    {
      auto partial_spec = spec;
      partial_spec.state = GlobalArrayState::kPartialSum;
      GlobalArray<double, 2> partial(context, budget.GetAllocator(),
                                     partial_spec);
      Fill(context, partial.Handle(), 3.0);
      EXPECT_THROW(data.WriteArray(partial.Handle(), io), ArrayError);
      EXPECT_THROW(data.ReadArrayInto(partial.Handle(), io), ArrayError);
      EXPECT_EQ(io.Stats().tensor_rounds, 0);
    }
    const double value = context.Rank() + 1;
    MapTiles(context, tensor.Handle(),
             [&](const auto&, const auto& view, WorkerContext&) {
               FillInto(view, value);
             });
    const auto allocations = budget.Stats().allocations;
    data.WriteArray(tensor.Handle(), io);
    EXPECT_EQ(io.Stats().tensor_rounds, 4);
    EXPECT_EQ(io.Stats().local_tensor_tiles, context.Rank() == 0 ? 4 : 0);
    EXPECT_EQ(io.Stats().max_submitting_ranks, 1);
    Fill(context, tensor.Handle(), -1.0);
    data.ReadArrayInto(tensor.Handle(), io);
    EXPECT_EQ(io.Stats().tensor_rounds, 8);
    EXPECT_EQ(io.Stats().local_tensor_tiles, context.Rank() == 0 ? 8 : 4);
    EXPECT_EQ(io.Stats().max_submitting_ranks,
              static_cast<std::size_t>(context.Size()));
    MapTiles(context, tensor.Handle().AsConst(),
             [](const auto&, const auto& view, WorkerContext&) {
               for (std::size_t i = 0; i < view.Size(); ++i) {
                 EXPECT_DOUBLE_EQ(view.Read(view.LinearOffset(i)), 1);
               }
             });
    EXPECT_EQ(budget.Stats().allocations, allocations);
    data.Close();
    file.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, NonuniformFourDimensionalComplexDataAndEmptyRanks) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  using T = std::complex<double>;
  {
    GlobalArray<T, 4> source(context, SystemAllocator(),
                             {{1, 2, 1, 3}, {1, 2, 1, 3}});
    GlobalArray<T, 4> output(context, SystemAllocator(),
                             {{1, 2, 1, 3}, {1, 1, 1, 2}});
    Fill(context, source.Handle(), T(3, -2));
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 7, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<T, 4>(
        "four", {{1, 2, 1, 3}, HdfLayout::kChunked, {1, 1, 1, 2}});
    IOPlan<T, 4> io(SystemAllocator(),
                    2 * (sizeof(T) + sizeof(IOPlan<T, 4>::Wire)));
    data.WriteArray(source.Handle().Conjugate(), io);
    data.ReadArrayInto(output.Handle(), io);
    EXPECT_EQ(Sum(context, output.Handle()), T(18, 12));
    if (context.Rank() != 0) {
      EXPECT_EQ(source.LocalBytes(), 0);
    }
    data.Close();
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, MetadataBudgetOverlapAndInvalidRankBlockRejectBeforePayload) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  {
    BudgetAllocator zero(SystemAllocator(),
                         context.Rank() == 0 ? 0 : kMaxAllocation);
    EXPECT_THROW((HdfFile(context, zero.GetAllocator(), path.Get(),
                          HdfFileMode::kCreateExclusive, 0, {}, nullptr,
                          RootStoragePolicy(context))),
                 ArrayError);
    if (!HdfParallelAvailable()) {
      auto required = RootStoragePolicy(context);
      required.backend = HdfBackend::kParallel;
      EXPECT_THROW(
          (HdfFile(context, SystemAllocator(), path.Get(),
                   HdfFileMode::kCreateExclusive, 0, {}, nullptr, required)),
          ArrayError);
    }
    auto mismatch = RootStoragePolicy(context);
    if (context.Rank() == 0) {
      mismatch.backend = HdfBackend::kAuto;
    }
    EXPECT_THROW(
        (HdfFile(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr, mismatch)),
        ArrayError);
    auto automatic = RootStoragePolicy(context);
    automatic.backend = HdfBackend::kAuto;
    automatic.allow_root_streaming = true;
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr, automatic);
    EXPECT_EQ(file.Backend(), HdfParallelAvailable()
                                  ? HdfBackend::kParallel
                                  : HdfBackend::kRootStreaming);
    EXPECT_THROW((file.Create<double, 2>(context.Rank() == 0 ? "left" : "right",
                                         {{7, 3}})),
                 ArrayError);
    auto data = file.Create<double, 2>(
        "data", {{static_cast<std::size_t>(context.Size()), 3}});
    IOPlan<double, 2> io(SystemAllocator(), 3 * sizeof(double));
    IOPlan<double, 2> mismatched_io(
        SystemAllocator(), (context.Rank() == 0 ? 1 : 2) * sizeof(double));
    std::array<double, 3> values{7, 7, 7};
    const std::array<std::size_t, 2> offset{
        static_cast<std::size_t>(context.Rank()), 0};
    EXPECT_THROW(data.WriteBlock(offset, NDArray<double, 2>(values, {1, 3}),
                                 mismatched_io),
                 ArrayError);
    EXPECT_THROW(
        data.WriteBlock({0, 0}, NDArray<double, 2>(values, {1, 3}), io),
        ArrayError);
    EXPECT_THROW(
        data.ReadBlockInto(
            {context.Rank() == 0 ? static_cast<std::size_t>(context.Size())
                                 : offset[0],
             0},
            NDArray<double, 2>(values, {1, 3}), io),
        ArrayError);
    EXPECT_EQ(values, (std::array<double, 3>{7, 7, 7}));
    data.ReadBlockInto(offset, NDArray<double, 2>(values, {1, 3}), io);
    EXPECT_EQ(values, (std::array<double, 3>{0, 0, 0}));
    EXPECT_THROW(file.Close(), ArrayError);
    EXPECT_THROW(context.Close(), ArrayError);
    data.Close();
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, ReadAndCloseFaultsCoordinateAndMarkTheWholeTensorInvalid) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  StorageFaults faults;
  {
    GlobalArray<double, 2> source(context, SystemAllocator(), {{7, 5}, {3, 2}});
    GlobalArray<double, 2> output(context, SystemAllocator(), {{7, 5}, {2, 3}});
    GenerateStoredTensor(context, source.Handle());
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, &faults,
                 RootStoragePolicy(context));
    auto data = file.Create<double, 2>("data", {{7, 5}});
    IOPlan<double, 2> io(SystemAllocator(), 2 * sizeof(double));
    data.WriteArray(source.Handle(), io);
    if (context.Rank() == context.Size() - 1) {
      faults.reads_before_error = 1;
    }
    EXPECT_THROW(data.ReadArrayInto(output.Handle(), io), ArrayError);
    EXPECT_FALSE(io.Stats().output_valid);
    data.ReadArrayInto(output.Handle(), io);
    EXPECT_TRUE(io.Stats().output_valid);
    EXPECT_NEAR(Sum(context, output.Handle()), Sum(context, source.Handle()),
                1e-13);
    bool rejected = false;
    if (context.Rank() == 0) {
      std::thread worker([&] {
        try {
          file.Flush();
        } catch (const ArrayError&) {
          rejected = true;
        }
      });
      worker.join();
      EXPECT_TRUE(rejected);
    }
    context.Require(true);
    data.Close();
    if (context.Rank() == 0) {
      faults.fail_close = true;
    }
    EXPECT_THROW(file.Close(), ArrayError);
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi,
     RankLocalFilesRemainDistinctAndCannotBeOpenedAsCanonicalSharedData) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath shared(context);
  std::array<char, 192> local_path{};
  const auto path = std::string_view(shared.Get());
  const auto formatted =
      msg::format_to_n(local_path.data(), local_path.size() - 1,
                       "{}-rank-{}.h5", path, context.Rank());
  *formatted.out = '\0';
  const auto size = formatted.size;
  context.Require(
      size > 0 && static_cast<std::size_t>(size) < local_path.size(),
      ArrayErrorCode::kBounds);
  {
    HdfStoragePolicy local{StorageScope::kRankLocal};
    HdfFile file(context, SystemAllocator(), local_path.data(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr, local);
    auto data = file.Create<std::uint64_t, 1>("metadata", {{3}});
    IOPlan<std::uint64_t, 1> io(SystemAllocator(), sizeof(std::uint64_t));
    std::array<std::uint64_t, 3> values{
        std::uint64_t{1} << 54, static_cast<std::uint64_t>(context.Rank()),
        std::numeric_limits<std::uint64_t>::max()},
        result{};
    data.WriteBlock({0}, NDArray<std::uint64_t, 1>(values, {3}), io);
    data.ReadBlockInto({0}, NDArray<std::uint64_t, 1>(result, {3}), io);
    EXPECT_EQ(values, result);
    EXPECT_EQ(file.Scope(), StorageScope::kRankLocal);
    data.Close();
    file.Close();
  }
  {
    HdfStoragePolicy local{StorageScope::kRankLocal};
    HdfFile file(context, SystemAllocator(), local_path.data(),
                 HdfFileMode::kReadOnly, 0, {}, nullptr, local);
    auto data = file.Open<std::uint64_t, 1>("metadata");
    data.Close();
    file.Close();
  }
  auto canonical_path = local_path;
  context.Broadcast(std::as_writable_bytes(std::span(canonical_path)), 0);
  EXPECT_THROW((HdfFile(context, SystemAllocator(), canonical_path.data(),
                        HdfFileMode::kReadOnly, 0, {}, nullptr,
                        RootStoragePolicy(context))),
               ArrayError);
  EXPECT_EQ(std::remove(local_path.data()), 0);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, SharedNegativeStridePermutationConjugationAndSpecialValues) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  using T = std::complex<double>;
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<T, 3>(
        "layout", {{3 * static_cast<std::size_t>(context.Size()), 5, 2},
                   HdfLayout::kChunked,
                   {2, 3, 1}});
    IOPlan<T, 3> io(SystemAllocator(),
                    3 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    std::array<T, 30> source{}, destination{};
    for (std::size_t i = 0; i < source.size(); ++i) {
      source[i] =
          StorageMpiValue<T>(static_cast<std::size_t>(context.Rank()), i);
    }
    source[0] = T(std::numeric_limits<double>::infinity(), -0.0);
    source.back() = T(std::numeric_limits<double>::quiet_NaN(), 2.0);
    auto input = NDArray<T, 3>(source, {2, 3, 5})
                     .TransposeView({1, 2, 0})
                     .SliceAxis(1, NDArraySlice::Range({}, {}, -1))
                     .Conjugate();
    auto output =
        NDArray<T, 3>(destination, {3, 5, 2}, ArrayOrder::kColumnMajor)
            .SliceAxis(0, NDArraySlice::Range({}, {}, -1));
    const std::array<std::size_t, 3> offset{
        3 * static_cast<std::size_t>(context.Rank()), 0, 0};
    data.WriteBlock(offset, input, io);
    data.ReadBlockInto(offset, output, io);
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
    data.Close();
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}

template <StorageScalar T>
static void CheckSharedFixedWidth() {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  {
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<T, 1>(
        "data", {{5 * static_cast<std::size_t>(context.Size())}});
    IOPlan<T, 1> io(SystemAllocator(), 2 * sizeof(T));
    std::array<T, 5> source{}, destination{};
    for (std::size_t i = 0; i < source.size(); ++i) {
      if constexpr (std::is_same_v<T, std::byte>) {
        source[i] = static_cast<T>(i + 17);
      } else {
        source[i] =
            static_cast<T>(std::numeric_limits<T>::max() - static_cast<T>(i));
      }
    }
    const std::array<std::size_t, 1> offset{
        5 * static_cast<std::size_t>(context.Rank())};
    data.WriteBlock(offset, NDArray<T, 1>(source, {5}), io);
    data.ReadBlockInto(offset, NDArray<T, 1>(destination, {5}), io);
    EXPECT_EQ(source, destination);
    data.Close();
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, SharedFixedWidthIntegersAndBytesKeepExactValues) {
  CheckSharedFixedWidth<std::int8_t>();
  CheckSharedFixedWidth<std::uint8_t>();
  CheckSharedFixedWidth<std::int16_t>();
  CheckSharedFixedWidth<std::uint16_t>();
  CheckSharedFixedWidth<std::int32_t>();
  CheckSharedFixedWidth<std::uint32_t>();
  CheckSharedFixedWidth<std::int64_t>();
  CheckSharedFixedWidth<std::uint64_t>();
  CheckSharedFixedWidth<std::byte>();
}

TEST(StorageMpi, BoundedRowGroupsPreserveHigherRankPrefixesAndStridedViews) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  BudgetAllocator budget(SystemAllocator());
  using T = std::complex<double>;
  {
    HdfFile file(context, budget.GetAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr,
                 RootStoragePolicy(context));
    auto data = file.Create<T, 3>(
        "groups", {{2 * static_cast<std::size_t>(context.Size()), 5, 3}});
    IOPlan<T, 3> io(budget.GetAllocator(),
                    8 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    std::array<T, 30> source{}, destination{};
    for (std::size_t i = 0; i < source.size(); ++i) {
      source[i] =
          StorageMpiValue<T>(i, static_cast<std::size_t>(context.Rank()));
    }
    auto input =
        NDArray<T, 3>(source, {5, 3, 2}).TransposeView({2, 0, 1}).Conjugate();
    auto output =
        NDArray<T, 3>(destination, {2, 5, 3}, ArrayOrder::kColumnMajor)
            .SliceAxis(1, NDArraySlice::Range({}, {}, -1));
    const std::array<std::size_t, 3> offset{
        2 * static_cast<std::size_t>(context.Rank()), 0, 0};
    const auto allocations = budget.Stats().allocations;
    data.WriteBlock(offset, input, io);
    data.ReadBlockInto(offset, output, io);
    for (std::size_t i = 0; i < input.Size(); ++i) {
      EXPECT_EQ(output.Read(output.LinearOffset(i)),
                input.Read(input.LinearOffset(i)));
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_LT(context.MaxCount(static_cast<std::size_t>(io.Stats().calls)),
              20 * static_cast<std::size_t>(context.Size()));
    EXPECT_LE(io.Stats().buffer_bytes,
              8 * (sizeof(T) + sizeof(IOPlan<T, 3>::Wire)));
    data.Close();
    file.Close();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}

TEST(StorageMpi, ParallelHdf5UnequalBlocksAndEmptySelections) {
  if (!HdfParallelAvailable()) {
    GTEST_SKIP()
        << "Selected HDF5 is serial; RootStreaming is not MPIO evidence";
  }
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  SharedStorageTestPath path(context);
  {
    HdfStoragePolicy policy{StorageScope::kShared, HdfBackend::kParallel, false,
                            true};
    HdfFile file(context, SystemAllocator(), path.Get(),
                 HdfFileMode::kCreateExclusive, 0, {}, nullptr, policy);
    auto data = file.Create<double, 2>("data", {{5, 7}});
    IOPlan<double, 2> io(SystemAllocator(), 3 * sizeof(double));
    std::array<double, 21> source{}, output{};
    source.fill(static_cast<double>(context.Rank() + 1));
    const std::size_t rows = context.Rank() == 0   ? 3
                             : context.Rank() == 1 ? 2
                                                   : 0;
    const std::size_t origin = context.Rank() == 0   ? 0
                               : context.Rank() == 1 ? 3
                                                     : 5;
    data.WriteBlock({origin, 0}, NDArray<double, 2>(source, {rows, 7}), io);
    data.ReadBlockInto({origin, 0}, NDArray<double, 2>(output, {rows, 7}), io);
    for (std::size_t i = 0; i < rows * 7; ++i) {
      EXPECT_EQ(source[i], output[i]);
    }
    EXPECT_TRUE(io.Stats().requested_collective);
    EXPECT_EQ(io.Stats().calls, 18);
    if (context.Rank() != 0) {
      EXPECT_GT(io.Stats().empty_calls, 0);
    }
    EXPECT_EQ(file.Backend(), HdfBackend::kParallel);
    data.Close();
    file.Close();
  }
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, ParallelTensorBatchesSubmitLocalTilesWithEmptyRanks) {
  if (!HdfParallelAvailable()) {
    GTEST_SKIP() << "Serial HDF5 cannot validate native concurrent MPIO";
  }
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  for (auto distribution :
       {GlobalArrayDistribution::kBlock, GlobalArrayDistribution::kCyclic}) {
    SharedStorageTestPath path(context);
    {
      GlobalArraySpec<2> spec{{7, 5}, {3, 5}};
      spec.distribution = distribution;
      GlobalArray<double, 2> source(context, SystemAllocator(), spec);
      GlobalArray<double, 2> output(context, SystemAllocator(),
                                    {{7, 5}, {2, 5}});
      HdfFile file(context, SystemAllocator(), path.Get(),
                   HdfFileMode::kCreateExclusive, 1, {}, nullptr,
                   {StorageScope::kShared, HdfBackend::kParallel, false, true});
      auto data = file.Create<double, 2>("batched", {{7, 5}});
      IOPlan<double, 2> io(SystemAllocator(), 3 * sizeof(double));
      GenerateStoredTensor(context, source.Handle());
      data.WriteArray(source.Handle(), io);
      const auto ranks = static_cast<std::size_t>(context.Size());
      EXPECT_EQ(io.Stats().tensor_rounds, (3 + ranks - 1) / ranks);
      EXPECT_EQ(io.Stats().max_submitting_ranks,
                std::min(ranks, std::size_t{3}));
      data.ReadArrayInto(output.Handle(), io);
      EXPECT_TRUE(io.Stats().requested_collective);
      EXPECT_TRUE(io.Stats().output_valid);
      MapTiles(context, output.Handle().AsConst(),
               [](const auto& origin, const auto& view, WorkerContext&) {
                 for (std::size_t i = 0; i < view.shape()[0]; ++i) {
                   for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                     EXPECT_DOUBLE_EQ(
                         view.At({i, j}),
                         StorageMpiValue<double>(origin[0] + i, origin[1] + j));
                   }
                 }
               });
      data.Close();
      file.Close();
    }
  }
  context.Close();
  runtime.Shutdown();
}
TEST(StorageMpi, SharedFileDifferentRanksAndTiling) {
  const char* stage = std::getenv("AUTOQC_STORAGE_CROSS_STAGE");
  const char* path = std::getenv("AUTOQC_STORAGE_CROSS_PATH");
  if (!stage || !path) {
    GTEST_SKIP() << "Invoked by cross-rank subprocess integration driver";
  }
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, StorageMpiPolicy());
  {
    const bool write = std::string_view(stage) == "write";
    GlobalArray<std::complex<double>, 2> tensor(
        context, SystemAllocator(),
        write ? GlobalArraySpec<2>{{7, 11}, {2, 3}}
              : GlobalArraySpec<2>{{7, 11}, {3, 5}});
    HdfFile file(context, SystemAllocator(), path,
                 write ? HdfFileMode::kCreateExclusive : HdfFileMode::kReadOnly,
                 19, {}, nullptr, RootStoragePolicy(context));
    IOPlan<std::complex<double>, 2> io(
        SystemAllocator(), 3 * (sizeof(std::complex<double>) +
                                sizeof(IOPlan<std::complex<double>, 2>::Wire)));
    if (write) {
      GenerateStoredTensor(context, tensor.Handle());
      auto data = file.Create<std::complex<double>, 2>("data", {{7, 11}});
      data.WriteArray(tensor.Handle(), io);
      data.Close();
    } else {
      auto data = file.Open<std::complex<double>, 2>("data");
      data.ReadArrayInto(tensor.Handle(), io);
      MapTiles(context, tensor.Handle().AsConst(),
               [](const auto& origin, const auto& view, WorkerContext&) {
                 for (std::size_t i = 0; i < view.shape()[0]; ++i) {
                   for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                     EXPECT_EQ(view.At({i, j}),
                               StorageMpiValue<std::complex<double>>(
                                   origin[0] + i, origin[1] + j));
                   }
                 }
               });
      EXPECT_EQ(file.Generation(), 19);
      data.Close();
    }
    file.Close();
  }
  context.Close();
  runtime.Shutdown();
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
#include <limits>
#include <thread>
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
    std::array<T, 30> dense_source{}, dense_output{};
    for (std::size_t i = 0; i < input.Size(); ++i) {
      dense_source[i] = input.Read(input.LinearOffset(i));
    }
    for (const bool dense : {false, true}) {
      const NDArray<const T, 3> source =
          dense ? NDArray<const T, 3>(dense_source, {3, 5, 2})
                : input.AsConst();
      const auto destination =
          dense ? NDArray<T, 3>(dense_output, {3, 5, 2}) : output;
      const auto packed_before = plan.Stats().packed_bytes;
      data.WriteBlock({0, 0, 0}, source, plan);
      data.ReadBlockInto({0, 0, 0}, destination, plan);
      if (dense) {
        EXPECT_EQ(plan.Stats().packed_bytes, packed_before);
      }
      for (std::size_t i = 0; i < input.Size(); ++i) {
        const auto expected = input.Read(input.LinearOffset(i));
        const auto actual = destination.Read(destination.LinearOffset(i));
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
#endif
