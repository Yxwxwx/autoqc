#include <stdlib.h>

#include "utils/threading.hpp"
#if defined(AUTOQC_USE_HDF5)
#include <H5Fpublic.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string_view>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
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
#include <fcntl.h>
#include <unistd.h>

#include <sys/stat.h>
#endif

#ifdef AUTOQC_USE_HDF5
#include <cstddef>

#include "utils/ndarray.hpp"
#endif

namespace autoqc {
#if defined(AUTOQC_USE_MPI)
inline constexpr bool kScratchTestMpi = true;
#else
inline constexpr bool kScratchTestMpi = false;
#endif

static constexpr RuntimeOptions ScratchTestRuntime() {
  return {.use_mpi = kScratchTestMpi,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
class ScratchTestRoot {
 public:
  explicit ScratchTestRoot(ExecutionContext& context, bool shared = false)
      : owns_(!shared || context.Rank() == 0) {
    context.Validate([&] {
      if (owns_) {
        constexpr std::string_view kPattern = "scratch-test-XXXXXX";
        std::copy(kPattern.begin(), kPattern.end(), path_.begin());
        StorageRequire(mkdtemp(path_.data()) != nullptr, StorageErrorCode::kIo);
      }
    });
    if (shared) {
      context.Broadcast(std::as_writable_bytes(std::span(path_)), 0);
    }
  }
  ScratchTestRoot(const ScratchTestRoot&) = delete;
  ScratchTestRoot& operator=(const ScratchTestRoot&) = delete;
  ~ScratchTestRoot() {
    if (owns_) {
      EXPECT_EQ(rmdir(path_.data()), 0);
    }
  }
  const char* Path() const noexcept {
    return path_.data();
  }

 private:
  bool owns_;
  std::array<char, 64> path_{};
};
static ScratchPolicy LocalScratchPolicy() {
  ScratchPolicy policy;
  if (kScratchTestMpi) {
    policy.scope = StorageScope::kRankLocal;
  }
  policy.max_files = 3;
  return policy;
}
static bool ScratchTestExists(const ScratchPath& path) {
  struct stat status{};
  return lstat(path.CStr(), &status) == 0;
}
static ScratchPath ScratchTestRunPath(const ScratchTestRoot& root,
                                      const ScratchSession& session) {
  ScratchPath path;
  path.Assign(root.Path());
  path.Component(session.RunId());
  return path;
}
static void RemoveScratchTestDirectories(const ScratchPath& module,
                                         const ScratchPath& run) {
  ASSERT_EQ(rmdir(module.CStr()), 0);
  ASSERT_EQ(rmdir(run.CStr()), 0);
}

TEST(Scratch, RejectsSymlinksTraversalUnsafeParentsAndDiskAdmission) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    auto policy = LocalScratchPolicy();
    ScratchPath link, escaped, unsafe;
    link.Assign(root.Path());
    link.Component("link");
    ASSERT_EQ(symlink(".", link.CStr()), 0);
    EXPECT_THROW((ScratchSession(context, SystemAllocator(), link.View(), "run",
                                 "module", policy)),
                 ArrayError);
    escaped.Assign(root.Path());
    escaped.Component("..");
    EXPECT_THROW((ScratchSession(context, SystemAllocator(), escaped.View(),
                                 "run", "module", policy)),
                 ArrayError);
    unsafe.Assign(root.Path());
    unsafe.Component("unsafe");
    ASSERT_EQ(mkdir(unsafe.CStr(), 0700), 0);
    ASSERT_EQ(chmod(unsafe.CStr(), 0777), 0);
    EXPECT_THROW((ScratchSession(context, SystemAllocator(), unsafe.View(),
                                 "run", "module", policy)),
                 ArrayError);
    ASSERT_EQ(chmod(unsafe.CStr(), 0700), 0);
    ASSERT_EQ(rmdir(unsafe.CStr()), 0);
    ASSERT_EQ(unlink(link.CStr()), 0);
    // Admission is checked before creating the run namespace.
    policy.advisory_bytes = std::numeric_limits<std::uint64_t>::max();
    EXPECT_THROW((ScratchSession(context, SystemAllocator(), root.Path(),
                                 "disk", "module", policy)),
                 ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_USE_HDF5)
static void WriteScratchValue(ScratchSession& session, ScratchFileId id,
                              double value,
                              HdfBackend backend = HdfBackend::kAuto,
                              StorageFaults* faults = nullptr) {
  auto file =
      session.Open(id, HdfFileMode::kCreateExclusive, 7, {}, faults, backend);
  IOPlan<double, 1> io(file.File().Context(), SystemAllocator(),
                       sizeof(double));
  auto data = file.Create<double, 1>("value", {{1}});
  if (session.Scope() == StorageScope::kShared) {
    const auto size = file.File().Context().Rank() == 0 ? std::size_t{1} : 0;
    data.WriteBlock({0}, NDArray<double, 1>(std::span(&value, size), {size}),
                    io);
  } else {
    data.WriteBlock({0}, NDArray<double, 1>(std::span(&value, 1), {1}), io);
  }
  data.Close();
  file.Flush();
  file.Close();
}

TEST(Scratch, SharedLeaseAndAtomicReplaceKeepOldFileOnExpectedFailures) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionPolicy execution;
  execution.transfer_bytes = 16;
  ExecutionContext context(runtime, execution);
  {
    ScratchTestRoot root(context, true);
    ScratchPolicy policy{StorageScope::kShared, ScratchRetention::kDelete, 2, 0,
                         true};
    policy.root = context.Size() - 1;
    ScratchFaults faults;
    ScratchPath formal_path, module, run;
    {
      ScratchSession session(context, SystemAllocator(), root.Path(),
                             "snapshot", "module", policy, &faults);
      const auto formal = session.Register("formal", ScratchUse::kCheckpoint);
      const auto staging = session.Register("staging");
      formal_path.Assign(session.Path(formal));
      module.Assign(session.Directory());
      run = ScratchTestRunPath(root, session);
      WriteScratchValue(session, staging, 1, HdfBackend::kRootStreaming);
      session.ReplaceCheckpoint(staging, formal);
      {
        StorageFaults write_fault;
        write_fault.writes_before_error =
            context.Rank() == policy.root
                ? 1
                : std::numeric_limits<std::size_t>::max();
        auto file = session.Open(staging, HdfFileMode::kCreateExclusive, 8, {},
                                 &write_fault, HdfBackend::kRootStreaming);
        auto data = file.Create<double, 1>("value", {{3}});
        IOPlan<double, 1> io(context, SystemAllocator(), sizeof(double));
        std::array<double, 3> values{2, 3, 4};
        const auto size = context.Rank() == 0 ? values.size() : 0;
        EXPECT_THROW(
            data.WriteBlock(
                {0}, NDArray<double, 1>(std::span(values).first(size), {size}),
                io),
            ArrayError);
        data.Close();
        file.Close();
      }
      session.Remove(staging);
      WriteScratchValue(session, staging, 2, HdfBackend::kRootStreaming);
      {
        StorageFaults close_fault;
        auto file = session.Open(staging, HdfFileMode::kReadWrite, 0, {},
                                 &close_fault, HdfBackend::kRootStreaming);
        close_fault.fail_close = context.Rank() == policy.root;
        EXPECT_THROW(file.Close(), ArrayError);
        EXPECT_THROW(session.ReplaceCheckpoint(staging, formal), ArrayError);
        file.Close();
      }
      faults.fail_before_replace = context.Rank() == policy.root;
      EXPECT_THROW(session.ReplaceCheckpoint(staging, formal), ArrayError);
      {
        auto file = session.Open(formal, HdfFileMode::kReadOnly, 0, {}, nullptr,
                                 HdfBackend::kRootStreaming);
        auto data = file.Open<double, 1>("value");
        IOPlan<double, 1> io(context, SystemAllocator(), sizeof(double));
        double value = 0;
        data.ReadBlockInto({0}, NDArray<double, 1>(std::span(&value, 1), {1}),
                           io);
        EXPECT_EQ(value, 1);
        EXPECT_THROW(session.Finish(true), ArrayError);
        data.Close();
        file.Close();
      }
      session.ReplaceCheckpoint(staging, formal);
      {
        auto file = session.Open(formal, HdfFileMode::kReadOnly, 0, {}, nullptr,
                                 HdfBackend::kRootStreaming);
        auto data = file.Open<double, 1>("value");
        IOPlan<double, 1> io(context, SystemAllocator(), sizeof(double));
        double value = 0;
        data.ReadBlockInto({0}, NDArray<double, 1>(std::span(&value, 1), {1}),
                           io);
        EXPECT_EQ(value, 2);
        data.Close();
        file.Close();
      }
      session.Finish(true);
      EXPECT_EQ(session.Stats().replacements, 2);
    }
    context.Validate([&] {
      if (context.Rank() == 0) {
        EXPECT_TRUE(ScratchTestExists(formal_path));
        ASSERT_EQ(unlink(formal_path.CStr()), 0);
        RemoveScratchTestDirectories(module, run);
      }
    });
  }
  context.Close();
  runtime.Shutdown();
}

#endif
#else

#endif
}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::ScratchTestRuntime(), &argc, &argv);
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
