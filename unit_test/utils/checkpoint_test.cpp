#include <stdlib.h>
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
                       .node_memory_bytes = 512 * 1024 * 1024}};
}

TEST(Checkpoint, CapabilitiesAndManifestAdmission) {
  EXPECT_EQ(CheckpointWriteAvailable(),
            HdfStorageAvailable() && ScratchFilesystemAvailable());
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime);
  const auto spec = CheckpointArray<double, 2>("array", {5, 7});
  EXPECT_EQ(spec.rank, 2);
  EXPECT_EQ(spec.dtype, StorageDtype::kFloat64);
  BudgetAllocator budget(SystemAllocator(),
                         context.Rank() == 0 ? 0 : kMaxAllocation);
  EXPECT_THROW(
      (CheckpointManifest(context, budget.GetAllocator(), std::span(&spec, 1))),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  auto invalid = spec;
  invalid.rank = 33;
  EXPECT_THROW(
      (CheckpointManifest(context, SystemAllocator(), std::span(&invalid, 1))),
      ArrayError);
  std::array duplicate{spec, spec};
  EXPECT_THROW((CheckpointManifest(context, SystemAllocator(), duplicate)),
               ArrayError);
  context.Close();
  runtime.Shutdown();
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

template <StorageScalar T>
static void CheckTypedCheckpoint(ExecutionContext& context,
                                 ScratchSession& session,
                                 std::uint64_t generation) {
  const auto rows = static_cast<std::size_t>(context.Size());
  const auto spec = CheckpointArray<T, 2>("data", {rows, 3});
  CheckpointPlan plan(session, SystemAllocator(), "typed", std::span(&spec, 1),
                      CheckpointTestStoragePolicy(context).backend);
  IOPlan<T, 2> io(
      context, SystemAllocator(),
      2 * (sizeof(T) +
           (kStorageComplex<T> ? sizeof(typename IOPlan<T, 2>::Wire) : 0)));
  std::array<T, 3> input{}, output{};
  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto value = context.Rank() * 3 + static_cast<int>(i);
    if constexpr (kStorageComplex<T>) {
      using Real = typename T::value_type;
      input[i] = T(static_cast<Real>(value), Real{2});
    } else {
      input[i] = static_cast<T>(value);
    }
  }
  const std::array<std::size_t, 2> offset{
      static_cast<std::size_t>(context.Rank()), 0};
  {
    auto writer = plan.Begin(generation);
    EXPECT_THROW(writer.WriteBlock("data", offset,
                                   NDArray<T, 2>(std::span<T>{}, {0, 3}), io),
                 ArrayError);
    if (context.Size() > 1) {
      EXPECT_THROW(
          writer.WriteBlock("data", {0, 0}, NDArray<T, 2>(input, {1, 3}), io),
          ArrayError);
    }
    writer.WriteBlock("data", offset, NDArray<T, 2>(input, {1, 3}), io);
    writer.Commit();
  }
  CheckpointReader reader(context, SystemAllocator(), plan.Path(),
                          std::span(&spec, 1),
                          CheckpointTestStoragePolicy(context), generation);
  reader.ReadBlockInto("data", offset, NDArray<T, 2>(output, {1, 3}), io);
  EXPECT_EQ(output, input);
  reader.Close();
}
TEST(Checkpoint, AllScalarTypesRequireExactDisjointFullCoverage) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, CheckpointTestExecution());
  {
    CheckpointTestRoot root(context);
    ScratchSession session(context, SystemAllocator(), root.Path(), "run",
                           "module", CheckpointTestScratchPolicy(context));
    CheckTypedCheckpoint<float>(context, session, 1);
    CheckTypedCheckpoint<double>(context, session, 2);
    CheckTypedCheckpoint<std::complex<float>>(context, session, 3);
    CheckTypedCheckpoint<std::complex<double>>(context, session, 4);
    CheckTypedCheckpoint<std::int8_t>(context, session, 5);
    CheckTypedCheckpoint<std::uint8_t>(context, session, 6);
    CheckTypedCheckpoint<std::int16_t>(context, session, 7);
    CheckTypedCheckpoint<std::uint16_t>(context, session, 8);
    CheckTypedCheckpoint<std::int32_t>(context, session, 9);
    CheckTypedCheckpoint<std::uint32_t>(context, session, 10);
    CheckTypedCheckpoint<std::int64_t>(context, session, 11);
    CheckTypedCheckpoint<std::uint64_t>(context, session, 12);
    CheckTypedCheckpoint<std::byte>(context, session, 13);
    root.Remember(session, session.Path(session.Register(
                               "typed", ScratchUse::kCheckpoint)));
    session.Finish(true);
    root.Cleanup();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Checkpoint, ReaderRejectsWrongGenerationSchemaAndIncompleteContent) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, CheckpointTestExecution());
  {
    CheckpointTestRoot root(context);
    ScratchSession session(context, SystemAllocator(), root.Path(), "run",
                           "module", CheckpointTestScratchPolicy(context));
    {
      const auto specs = CheckpointTestSpecs();
      CheckpointPlan plan(session, SystemAllocator(), "snapshot", specs,
                          CheckpointTestStoragePolicy(context).backend);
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
      EXPECT_THROW(
          (CheckpointReader(context, SystemAllocator(), plan.Path(), specs,
                            CheckpointTestStoragePolicy(context), 2)),
          ArrayError);
      auto wrong = specs;
      wrong[0].shape[0] = 6;
      EXPECT_THROW(
          (CheckpointReader(context, SystemAllocator(), plan.Path(), wrong,
                            CheckpointTestStoragePolicy(context))),
          ArrayError);
      if (context.Size() == 1) {
        const std::array prototypes{
            CheckpointArray<double, 2>("real", {0, 0}),
            CheckpointArray<std::complex<double>, 2>("spinor", {0, 0}),
            CheckpointArray<double, 1>("optional", {0})};
        {
          CheckpointReader discovered(context, SystemAllocator(), plan.Path(),
                                      prototypes, {}, 1, {}, nullptr,
                                      CheckpointReadMode::kDiscoverShapes);
          ASSERT_EQ(discovered.Entries().size(), 2U);
          EXPECT_EQ(discovered.Entries()[0].shape[0], 5U);
          EXPECT_EQ(discovered.Entries()[0].shape[1], 7U);
          std::array<double, 35> data{};
          IOPlan<double, 2> io(SystemAllocator(), 16);
          discovered.ReadBlockInto("real", {0, 0},
                                   NDArray<double, 2>(data, {5, 7}), io);
          discovered.Close();
        }
        auto incompatible = prototypes;
        incompatible[0].dtype = StorageDtype::kUint64;
        EXPECT_THROW((CheckpointReader(context, SystemAllocator(), plan.Path(),
                                       incompatible, {}, 1, {}, nullptr,
                                       CheckpointReadMode::kDiscoverShapes)),
                     ArrayError);
        EXPECT_THROW(
            (CheckpointReader(context, SystemAllocator(), plan.Path(),
                              std::span(prototypes).first(1), {}, 1, {},
                              nullptr, CheckpointReadMode::kDiscoverShapes)),
            ArrayError);
      }
      EXPECT_THROW((CheckpointReader(context, SystemAllocator(), plan.Path(),
                                     std::span(specs).first(1),
                                     CheckpointTestStoragePolicy(context))),
                   ArrayError);
      for (int fault = 0; fault < 3; ++fault) {
        context.Validate([&] {
          if (context.Rank() == 0) {
            ScratchPath path;
            path.Assign(plan.Path());
            HdfHandle file(H5Fopen(path.CStr(), H5F_ACC_RDWR, H5P_DEFAULT),
                           H5Fclose);
            if (fault == 0) {
              HdfWriteInteger(file.Get(), "checkpoint_schema", 9);
            }
            if (fault == 1) {
              HdfHandle group(
                  H5Gopen2(file.Get(), "/manifest/real", H5P_DEFAULT),
                  H5Gclose);
              HdfWriteInteger(group.Get(), "complete", 0);
              group.Close();
            }
            if (fault == 2) {
              HdfHandle data(
                  H5Dopen2(file.Get(), "/arrays/spinor/data", H5P_DEFAULT),
                  H5Dclose);
              HdfWriteInteger(data.Get(), "generation", 99);
              data.Close();
            }
            file.Close();
          }
        });
        EXPECT_THROW(
            (CheckpointReader(context, SystemAllocator(), plan.Path(), specs,
                              CheckpointTestStoragePolicy(context))),
            ArrayError);
        if (context.Size() == 1) {
          EXPECT_THROW((CheckpointReader(context, SystemAllocator(),
                                         plan.Path(), specs, {}, 0, {}, nullptr,
                                         CheckpointReadMode::kDiscoverShapes)),
                       ArrayError);
        }
        context.Validate([&] {
          if (context.Rank() == 0) {
            ScratchPath path;
            path.Assign(plan.Path());
            HdfHandle file(H5Fopen(path.CStr(), H5F_ACC_RDWR, H5P_DEFAULT),
                           H5Fclose);
            HdfWriteInteger(file.Get(), "checkpoint_schema", 1);
            HdfHandle group(H5Gopen2(file.Get(), "/manifest/real", H5P_DEFAULT),
                            H5Gclose);
            HdfWriteInteger(group.Get(), "complete", 1);
            group.Close();
            HdfHandle data(
                H5Dopen2(file.Get(), "/arrays/spinor/data", H5P_DEFAULT),
                H5Dclose);
            HdfWriteInteger(data.Get(), "generation", 1);
            data.Close();
            file.Close();
          }
        });
      }
      ReadCheckpointPair(context, SystemAllocator(), plan.Path(), 1, 1);
    }
    session.Finish(true);
    root.Cleanup();
  }
  context.Close();
  runtime.Shutdown();
}
static void CheckSparseSnapshot(ExecutionContext& context, HdfBackend backend) {
  CheckpointTestRoot root(context);
  ScratchSession session(context, SystemAllocator(), root.Path(), "run",
                         "module", CheckpointTestScratchPolicy(context));
  {
    const std::array specs{
        CheckpointArray<std::complex<double>, 4>("rank4", {1, 1, 1, 1}),
        CheckpointArray<std::uint64_t, 2>("empty", {0, 3})};
    CheckpointPlan plan(session, SystemAllocator(), "sparse", specs, backend);
    root.Remember(session, plan.Path());
    GlobalArray<std::complex<double>, 4> input(context, SystemAllocator(),
                                               {{1, 1, 1, 1}, {1, 1, 1, 1}});
    GlobalArray<std::complex<double>, 4> output(context, SystemAllocator(),
                                                {{1, 1, 1, 1}, {1, 1, 1, 1}});
    IOPlan<std::complex<double>, 4> complex_io(context, SystemAllocator(), 32);
    IOPlan<std::uint64_t, 2> integer_io(context, SystemAllocator(), 8);
    Fill(context, input.Handle(), std::complex<double>(2, 3));
    {
      auto writer = plan.Begin(1);
      writer.WriteArray("rank4", input.Handle().Conjugate(), complex_io);
      writer.WriteBlock(
          "empty", {0, 0},
          NDArray<std::uint64_t, 2>(std::span<std::uint64_t>{}, {0, 3}),
          integer_io);
      writer.Commit();
    }
    auto policy = CheckpointTestStoragePolicy(context);
    policy.backend = backend;
    CheckpointReader reader(context, SystemAllocator(), plan.Path(), specs,
                            policy, 1);
    reader.ReadArrayInto("rank4", output.Handle(), complex_io);
    reader.ReadBlockInto(
        "empty", {0, 0},
        NDArray<std::uint64_t, 2>(std::span<std::uint64_t>{}, {0, 3}),
        integer_io);
    EXPECT_TRUE(integer_io.Stats().output_valid);
    EXPECT_EQ(Sum(context, output.Handle()), std::complex<double>(2, -3));
    reader.Close();
  }
  session.Finish(true);
  root.Cleanup();
}
TEST(Checkpoint, FourDimensionalAndZeroExtentArraysWithEmptyRanks) {
  Runtime runtime(TestRuntimeOptions());
  ExecutionContext context(runtime, CheckpointTestExecution());
  CheckSparseSnapshot(context, CheckpointTestStoragePolicy(context).backend);
  context.Close();
  runtime.Shutdown();
}
TEST(Checkpoint, ActualParallelSnapshotWithEmptyRanks) {
  Runtime runtime(TestRuntimeOptions());
  if (!runtime.Capabilities().parallel_hdf5 || !runtime.Capabilities().mpi) {
    runtime.Shutdown();
    GTEST_SKIP() << "Actual Parallel HDF5 unavailable; RootStreaming is not "
                    "MPIO evidence";
  }
  ExecutionContext context(runtime, CheckpointTestExecution());
  CheckSparseSnapshot(context, HdfBackend::kParallel);
  context.Close();
  runtime.Shutdown();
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
