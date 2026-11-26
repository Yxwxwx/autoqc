#include <stdlib.h>

#include "utils/threading.hpp"
#if defined(AUTOQC_USE_HDF5)
#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Gpublic.h>
#include <H5Ppublic.h>
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/checkpoint.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"

#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif
#if defined(AUTOQC_USE_HDF5)
#include <hdf5.h>
#endif
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#include <unistd.h>
#endif

#ifdef AUTOQC_USE_HDF5
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "utils/ga.hpp"
#include "utils/ndarray.hpp"
#endif

namespace autoqc {
#if defined(AUTOQC_USE_MPI)
inline constexpr bool kCheckpointTestMpi = true;
#else
inline constexpr bool kCheckpointTestMpi = false;
#endif
static RuntimeOptions TestRuntimeOptions() {
  return {.use_mpi = kCheckpointTestMpi,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

#if defined(AUTOQC_USE_HDF5) && (defined(__unix__) || defined(__APPLE__)) && \
    !defined(__EMSCRIPTEN__) && !defined(__wasm__)
static ExecutionPolicy CheckpointTestExecution() {
  ExecutionPolicy policy;
  policy.transfer_bytes = 16;
#ifdef _OPENMP
  policy.max_threads = std::min(2, omp_get_max_threads());
  policy.mode = ExecutionMode::kOuterParallel;
#endif
  return policy;
}
static ScratchPolicy CheckpointTestScratchPolicy(
    const ExecutionContext& context) {
  return {context.Size() > 1 ? StorageScope::kShared : StorageScope::kSerial,
          ScratchRetention::kDelete,
          2,
          0,
          context.Size() > 1,
          context.Size() - 1};
}
static HdfStoragePolicy CheckpointTestStoragePolicy(
    const ExecutionContext& context) {
  return {context.Size() > 1 ? StorageScope::kShared : StorageScope::kSerial,
          context.Size() > 1 ? HdfBackend::kRootStreaming : HdfBackend::kSerial,
          false, context.Size() > 1, context.Size() - 1};
}
class CheckpointTestRoot {
 public:
  explicit CheckpointTestRoot(ExecutionContext& context) : context_(context) {
    context.Validate([&] {
      if (context.Rank() == 0) {
        constexpr std::string_view kPattern = "checkpoint-test-XXXXXX";
        std::copy(kPattern.begin(), kPattern.end(), path_.begin());
        StorageRequire(mkdtemp(path_.data()) != nullptr, StorageErrorCode::kIo);
      }
    });
    context.Broadcast(std::as_writable_bytes(std::span(path_)), 0);
  }
  CheckpointTestRoot(const CheckpointTestRoot&) = delete;
  CheckpointTestRoot& operator=(const CheckpointTestRoot&) = delete;
  ~CheckpointTestRoot() {
    if (context_.Rank() == 0) {
      EXPECT_EQ(rmdir(path_.data()), 0);
    }
  }
  const char* Path() const noexcept {
    return path_.data();
  }
  void Remember(const ScratchSession& session, std::string_view formal) {
    formal_.Assign(formal);
    module_.Assign(session.Directory());
    run_.Assign(path_.data());
    run_.Component(session.RunId());
  }
  void Cleanup() {
    context_.Validate([&] {
      if (context_.Rank() == 0) {
        ASSERT_EQ(unlink(formal_.CStr()), 0);
        ASSERT_EQ(rmdir(module_.CStr()), 0);
        ASSERT_EQ(rmdir(run_.CStr()), 0);
      }
    });
  }

 private:
  ExecutionContext& context_;
  std::array<char, 64> path_{};
  ScratchPath formal_, module_, run_;
};
static std::array<CheckpointArraySpec, 2> CheckpointTestSpecs() {
  return {CheckpointArray<double, 2>("real", {5, 7}),
          CheckpointArray<std::complex<double>, 2>(
              "spinor", {5, 7}, HdfLayout::kChunked, {2, 3})};
}
template <class T>
static T CheckpointTestValue(std::size_t i, std::size_t j, int seed) {
  const auto real =
      static_cast<double>(seed) * 100 + static_cast<double>(i * 7 + j);
  if constexpr (std::is_same_v<T, double>) {
    return real;
  } else {
    return T(real, static_cast<double>(seed) + static_cast<double>(i) -
                       static_cast<double>(j));
  }
}
template <class T>
static void FillCheckpointTensor(ExecutionContext& context,
                                 GlobalArrayView<T, 2> tensor, int seed) {
  MapTiles(context, tensor,
           [=](const auto& origin, const auto& view, WorkerContext&) {
             for (std::size_t i = 0; i < view.shape()[0]; ++i) {
               for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                 view.At({i, j}) =
                     CheckpointTestValue<T>(origin[0] + i, origin[1] + j, seed);
               }
             }
           });
}
template <class T>
static void VerifyCheckpointTensor(ExecutionContext& context,
                                   GlobalArrayView<T, 2> tensor, int seed,
                                   bool conjugated) {
  MapTiles(context, tensor,
           [=](const auto& origin, const auto& view, WorkerContext&) {
             for (std::size_t i = 0; i < view.shape()[0]; ++i) {
               for (std::size_t j = 0; j < view.shape()[1]; ++j) {
                 auto expected =
                     CheckpointTestValue<T>(origin[0] + i, origin[1] + j, seed);
                 if (conjugated) {
                   expected = ArrayConjugate(expected);
                 }
                 EXPECT_EQ(view.At({i, j}), expected);
               }
             }
           });
}
static void ReadCheckpointPair(ExecutionContext& context, Allocator allocator,
                               std::string_view path, std::uint64_t generation,
                               int seed) {
  auto specs = CheckpointTestSpecs();
  // Restore depends on logical schema, not the writer's chunk choice.
  specs[1].layout = HdfLayout::kContiguous;
  specs[1].chunks.fill(0);
  GlobalArray<double, 2> real(context, allocator, {{5, 7}, {2, 5}});
  GlobalArray<std::complex<double>, 2> spinor(context, allocator,
                                              {{5, 7}, {4, 2}});
  IOPlan<double, 2> real_io(context, allocator, 16);
  IOPlan<std::complex<double>, 2> complex_io(context, allocator, 64);
  CheckpointReader reader(context, allocator, path, specs,
                          CheckpointTestStoragePolicy(context), generation);
  EXPECT_EQ(reader.Generation(), generation);
  reader.ReadArrayInto("real", real.Handle(), real_io);
  reader.ReadArrayInto("spinor", spinor.Handle(), complex_io);
  EXPECT_TRUE(real_io.Stats().output_valid);
  EXPECT_TRUE(complex_io.Stats().output_valid);
  VerifyCheckpointTensor(context, real.Handle(), seed, false);
  VerifyCheckpointTensor(context, spinor.Handle(), seed, true);
  reader.Close();
}

static void CheckCheckpointLargerThanBudget(ExecutionContext& context) {
  constexpr std::size_t kBudget = 128UZ << 10;
  constexpr std::size_t kElements = (512UZ << 10) / sizeof(double) + 17;
  constexpr HdfCacheLimits kCache{1, 8UZ << 10, 4UZ << 10};
  constexpr std::string_view kName = "t3";
  CheckpointTestRoot root(context);
  BudgetAllocator budget(SystemAllocator(), kBudget);
  const auto allocator = budget.GetAllocator();
  const auto external = budget.ReserveBytes(
      kCache.chunk_bytes + kCache.metadata_bytes + kCache.sieve_bytes);
  ASSERT_TRUE(bool(external));
  EXPECT_GT(kElements * sizeof(double), kBudget * context.Size());
  const auto policy = CheckpointTestStoragePolicy(context);
  ScratchSession session(context, allocator, root.Path(), "run", "module",
                         CheckpointTestScratchPolicy(context));
  {
    const std::array specs{CheckpointArray<double, 1>(kName, {kElements})};
    CheckpointPlan plan(session, allocator, "bounded", specs, policy.backend,
                        false, kCache);
    root.Remember(session, plan.Path());
    auto tile = Buffer<double>::CreateForOverwrite(allocator, 1536);
    ASSERT_TRUE(bool(tile));
    IOPlan<double, 1> io(context, allocator, 4096);
    const auto expected = [](std::size_t i) { return double(i) / 32 - 7; };
    {
      const auto model = GlobalArray<double, 1>::Layout(context, allocator,
                                                        {{kElements}, {1024}});
      auto writer = plan.Begin(1);
      writer.WriteTiles<double, 1>(
          kName, model.Handle().AsConst(), tile.Value().Span(), io,
          [&](std::size_t id, std::span<double> out) {
            const auto first = model.Descriptor().TileOrigin(id)[0];
            for (std::size_t i = 0; i < out.size(); ++i) {
              out[i] = expected(first + i);
            }
          });
      writer.Commit();
    }
    {
      const auto model = GlobalArray<double, 1>::Layout(context, allocator,
                                                        {{kElements}, {1536}});
      CheckpointReader reader(context, allocator, plan.Path(), specs, policy, 1,
                              kCache);
      std::size_t checked = 0;
      bool valid = true;
      reader.ReadTilesInto<double, 1>(
          kName, model.Handle().AsConst(), tile.Value().Span(), io,
          [&](std::size_t id, NDArray<const double, 1> values) {
            const auto first = model.Descriptor().TileOrigin(id)[0];
            const auto tile_values = values.Storage();
            for (std::size_t i = 0; i < tile_values.size(); ++i) {
              valid &= tile_values[i] == expected(first + i);
            }
            checked += tile_values.size();
          });
      reader.Close();
      EXPECT_TRUE(valid);
      EXPECT_EQ(context.Sum(double(checked)), double(kElements));
    }
    EXPECT_LE(budget.Stats().peak_bytes + budget.ReservedBytes(), kBudget);
  }
  session.Finish(true);
  root.Cleanup();
}

TEST(Checkpoint, MultiarrayCommitRetilingAndRepeatedBoundedGenerations) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, CheckpointTestExecution());
  {
    CheckpointTestRoot root(context);
    BudgetAllocator budget(SystemAllocator());
    {
      ScratchSession session(context, budget.GetAllocator(), root.Path(), "run",
                             "module", CheckpointTestScratchPolicy(context));
      {
        const auto specs = CheckpointTestSpecs();
        constexpr std::string_view kPublication =
            "multiarray_checkpoint_with_a_name_longer_than_thirty_two_bytes";
        CheckpointPlan plan(session, budget.GetAllocator(), kPublication, specs,
                            CheckpointTestStoragePolicy(context).backend);
        root.Remember(session, plan.Path());
        GlobalArray<double, 2> real(context, budget.GetAllocator(),
                                    {{5, 7}, {3, 4}});
        GlobalArray<std::complex<double>, 2> spinor(
            context, budget.GetAllocator(), {{5, 7}, {2, 3}});
        IOPlan<double, 2> real_io(context, budget.GetAllocator(), 16);
        IOPlan<std::complex<double>, 2> complex_io(context,
                                                   budget.GetAllocator(), 64);
        const auto live = budget.Stats().live_bytes;
        for (int seed = 1; seed <= 3; ++seed) {
          // Numerical values are produced only after all plans/resources exist.
          FillCheckpointTensor(context, real.Handle(), seed);
          FillCheckpointTensor(context, spinor.Handle(), seed);
          {
            auto writer = plan.Begin(static_cast<std::uint64_t>(seed));
            EXPECT_THROW(writer.Commit(), ArrayError);
            EXPECT_THROW(plan.Begin(99), ArrayError);
            writer.WriteArray("real", real.Handle(), real_io);
            EXPECT_THROW(writer.Commit(), ArrayError);
            EXPECT_THROW(writer.WriteArray("real", real.Handle(), real_io),
                         ArrayError);
            writer.WriteArray("spinor", spinor.Handle().Conjugate(),
                              complex_io);
            writer.Commit();
            EXPECT_TRUE(writer.Committed());
            EXPECT_FALSE(plan.Active());
          }
          ReadCheckpointPair(context, budget.GetAllocator(), plan.Path(),
                             static_cast<std::uint64_t>(seed), seed);
          EXPECT_EQ(budget.Stats().live_bytes, live);
          EXPECT_EQ(session.Stats().registered_files, 2);
          EXPECT_THROW(plan.Begin(static_cast<std::uint64_t>(seed)),
                       ArrayError);
        }
      }
      session.Finish(true);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
    root.Cleanup();
  }
  CheckCheckpointLargerThanBudget(context);
  context.Close();
  runtime.Shutdown();
}

static void CheckCheckpointFailureRecovery(std::string_view publication) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, CheckpointTestExecution());
  {
    CheckpointTestRoot root(context);
    ScratchFaults scratch_faults;
    ScratchSession session(context, SystemAllocator(), root.Path(), "run",
                           "module", CheckpointTestScratchPolicy(context),
                           &scratch_faults);
    {
      const auto specs = CheckpointTestSpecs();
      CheckpointPlan plan(session, SystemAllocator(), publication, specs,
                          CheckpointTestStoragePolicy(context).backend);
      EXPECT_TRUE(plan.Path().ends_with(publication.ends_with(".chk") ? ".chk"
                                                                      : ".h5"));
      root.Remember(session, plan.Path());
      GlobalArray<double, 2> real(context, SystemAllocator(), {{5, 7}, {3, 4}});
      GlobalArray<std::complex<double>, 2> spinor(context, SystemAllocator(),
                                                  {{5, 7}, {2, 3}});
      IOPlan<double, 2> real_io(context, SystemAllocator(), 16);
      IOPlan<std::complex<double>, 2> complex_io(context, SystemAllocator(),
                                                 64);
      FillCheckpointTensor(context, real.Handle(), 1);
      FillCheckpointTensor(context, spinor.Handle(), 1);
      {
        auto writer = plan.Begin(1);
        writer.WriteArray("real", real.Handle(), real_io);
        writer.WriteArray("spinor", spinor.Handle().Conjugate(), complex_io);
        writer.Commit();
      }
      FillCheckpointTensor(context, real.Handle(), 2);
      FillCheckpointTensor(context, spinor.Handle(), 2);
      for (int fault = 0; fault < 3; ++fault) {
        StorageFaults storage_faults;
        {
          auto writer = plan.Begin(2, &storage_faults);
          if (fault == 0) {
            if (context.Rank() == context.Size() - 1) {
              storage_faults.writes_before_error = 1;
            }
            EXPECT_THROW(writer.WriteArray("real", real.Handle(), real_io),
                         ArrayError);
            EXPECT_THROW(writer.Commit(), ArrayError);
          } else {
            writer.WriteArray("real", real.Handle(), real_io);
            writer.WriteArray("spinor", spinor.Handle().Conjugate(),
                              complex_io);
            storage_faults.fail_close =
                fault == 1 && context.Rank() == context.Size() - 1;
            scratch_faults.fail_before_replace =
                fault == 2 && context.Rank() == context.Size() - 1;
            EXPECT_THROW(writer.Commit(), ArrayError);
          }
          writer.Abort();
        }
        ScratchPath staging_name;
        staging_name.Assign(publication);
        staging_name.Append("--staging");
        const auto staging = session.Register(staging_name.View());
        EXPECT_THROW(
            (CheckpointReader(context, SystemAllocator(), session.Path(staging),
                              specs, CheckpointTestStoragePolicy(context))),
            ArrayError);
        ReadCheckpointPair(context, SystemAllocator(), plan.Path(), 1, 1);
        plan.DiscardStaging();
      }
      {
        auto writer = plan.Begin(2);
        writer.WriteArray("real", real.Handle(), real_io);
        writer.WriteArray("spinor", spinor.Handle().Conjugate(), complex_io);
        writer.Commit();
      }
      ReadCheckpointPair(context, SystemAllocator(), plan.Path(), 2, 2);
    }
    session.Finish(true);
    root.Cleanup();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Checkpoint, WriteCloseAndPrerenameFailuresPreserveEntireOldGeneration) {
  CheckCheckpointFailureRecovery("snapshot");
}
TEST(Checkpoint, ChkFileRestoresRealAndComplexStateAfterFailedUpdate) {
  CheckCheckpointFailureRecovery("scf.chk");
}

#endif
}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::TestRuntimeOptions(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int result = RUN_ALL_TESTS();
#if defined(AUTOQC_USE_HDF5)
  if (H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL) != 0) {
    result = 1;
  }
#endif
#if defined(AUTOQC_USE_MPI)
  int global = 1;
  MPI_Allreduce(&result, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  result = global;
#endif
  runtime.Shutdown();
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
