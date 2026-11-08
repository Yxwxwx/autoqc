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

TEST(Scratch, NamesCapacityAllocationAndForeignIds) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    auto policy = LocalScratchPolicy();
    policy.max_files = 2;
    BudgetAllocator budget(SystemAllocator());
    BudgetAllocator zero(SystemAllocator(), 0);
    EXPECT_THROW((ScratchSession(context, zero.GetAllocator(), root.Path(),
                                 "run", "module", policy)),
                 ArrayError);
    EXPECT_EQ(zero.Stats().live_bytes, 0);
    for (const auto* name : {"", ".", "..", "../x", "/x", "a/b"}) {
      EXPECT_THROW((ScratchSession(context, budget.GetAllocator(), root.Path(),
                                   name, "module", policy)),
                   ArrayError);
    }
    {
      ScratchSession first(context, budget.GetAllocator(), root.Path(), "run",
                           "module", policy);
      ScratchSession second(context, budget.GetAllocator(), root.Path(), "run",
                            "module", policy);
      EXPECT_NE(first.RunId(), second.RunId());
      auto module_path = ScratchTestRunPath(root, first);
      module_path.Component("module");
      EXPECT_TRUE(first.Directory().ends_with(module_path.View()));
      const auto before = budget.Stats().allocations;
      const auto id = first.Register("array");
      EXPECT_EQ(id, first.Register("array"));
      EXPECT_THROW(first.Register("../escape"), ArrayError);
      EXPECT_THROW(first.Register("array", ScratchUse::kRetained), ArrayError);
      EXPECT_THROW(second.Path(id), StorageError);
      EXPECT_THROW(second.Remove(id), ArrayError);
      first.Register("other");
      EXPECT_THROW(first.Register("third"), ArrayError);
      EXPECT_EQ(first.Stats().registered_files, 2);
      EXPECT_EQ(budget.Stats().allocations, before);
      EXPECT_GT(first.Stats().metadata_bytes, 0);
      EXPECT_GT(first.Stats().advisory_available_bytes, 0);
      first.Finish(true);
      second.Finish(true);
      EXPECT_TRUE(first.Stats().finished);
      EXPECT_THROW(first.Register("after"), ArrayError);
    }
    ScratchFaults faults;
    faults.fail_create = true;
    EXPECT_THROW((ScratchSession(context, budget.GetAllocator(), root.Path(),
                                 "failed", "module", policy, &faults)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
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

TEST(Scratch, CleanupLeavesUnregisteredFilesAndForeignSymlinksUntouched) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    ScratchPath module, run, foreign, link;
    {
      ScratchSession session(context, SystemAllocator(), root.Path(), "run",
                             "module", LocalScratchPolicy());
      module.Assign(session.Directory());
      run = ScratchTestRunPath(root, session);
      foreign = module;
      foreign.Component("user-owned.txt");
      const int fd =
          open(foreign.CStr(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      ASSERT_GE(fd, 0);
      ASSERT_EQ(close(fd), 0);
      link = module;
      link.Component("foreign.h5");
      ASSERT_EQ(symlink("user-owned.txt", link.CStr()), 0);
      EXPECT_THROW(session.Register("foreign"), ArrayError);
      session.Register("reserved");
      session.Finish(true);
    }
    EXPECT_TRUE(ScratchTestExists(foreign));
    EXPECT_TRUE(ScratchTestExists(link));
    ASSERT_EQ(unlink(link.CStr()), 0);
    ASSERT_EQ(unlink(foreign.CStr()), 0);
    RemoveScratchTestDirectories(module, run);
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

TEST(Scratch, ExplicitRetentionAndUnfinishedDestruction) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    for (const auto retention :
         {ScratchRetention::kDelete, ScratchRetention::kKeep,
          ScratchRetention::kKeepOnFailure}) {
      for (const bool success : {false, true}) {
        auto policy = LocalScratchPolicy();
        policy.retention = retention;
        ScratchPath module, run;
        std::array<ScratchPath, 3> paths{};
        {
          ScratchSession session(context, SystemAllocator(), root.Path(),
                                 "retention", "module", policy);
          module.Assign(session.Directory());
          run = ScratchTestRunPath(root, session);
          const std::array uses{ScratchUse::kTemporary, ScratchUse::kRetained,
                                ScratchUse::kCheckpoint};
          for (std::size_t i = 0; i < uses.size(); ++i) {
            ScratchPath name;
            name.Assign("file-");
            name.Number(i);
            const auto id = session.Register(name.View(), uses[i]);
            paths[i].Assign(session.Path(id));
            WriteScratchValue(session, id, static_cast<double>(i));
          }
          session.Finish(success);
          EXPECT_EQ(session.Stats().open_files, 0);
        }
        const bool keep_temp =
            retention == ScratchRetention::kKeep ||
            (retention == ScratchRetention::kKeepOnFailure && !success);
        EXPECT_EQ(ScratchTestExists(paths[0]), keep_temp);
        EXPECT_TRUE(ScratchTestExists(paths[1]));
        EXPECT_TRUE(ScratchTestExists(paths[2]));
        for (const auto& path : paths) {
          if (ScratchTestExists(path)) {
            ASSERT_EQ(unlink(path.CStr()), 0);
          }
        }
        RemoveScratchTestDirectories(module, run);
      }
    }
    ScratchPath module, run, path;
    {
      ScratchSession session(context, SystemAllocator(), root.Path(),
                             "unfinished", "module", LocalScratchPolicy());
      module.Assign(session.Directory());
      run = ScratchTestRunPath(root, session);
      const auto id = session.Register("temporary");
      path.Assign(session.Path(id));
      WriteScratchValue(session, id, 1);
    }
    EXPECT_TRUE(ScratchTestExists(path));
    ASSERT_EQ(unlink(path.CStr()), 0);
    RemoveScratchTestDirectories(module, run);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Scratch, FileLeasesCloseFailureCleanupRetryAndBoundedRegistry) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    ScratchFaults faults;
    BudgetAllocator budget(SystemAllocator());
    {
      ScratchSession session(context, budget.GetAllocator(), root.Path(),
                             "leases", "module", LocalScratchPolicy(), &faults);
      const auto id = session.Register("file");
      IOPlan<double, 1> io(context, budget.GetAllocator(), sizeof(double));
      const auto live = budget.Stats().live_bytes;
      for (int repeat = 0; repeat < 4; ++repeat) {
        {
          StorageFaults storage_faults;
          auto file = session.Open(id, HdfFileMode::kCreateExclusive, 1, {},
                                   &storage_faults);
          auto data = file.Create<double, 1>("data", {{1}});
          double value = 2;
          const auto allocations = budget.Stats().allocations;
          data.WriteBlock({0}, NDArray<double, 1>(std::span(&value, 1), {1}),
                          io);
          EXPECT_EQ(budget.Stats().allocations, allocations);
          EXPECT_THROW(session.Finish(true), ArrayError);
          EXPECT_THROW(session.Remove(id), ArrayError);
          EXPECT_THROW(file.Close(), StorageError);
          data.Close();
          storage_faults.fail_close = true;
          EXPECT_THROW(file.Close(), StorageError);
          EXPECT_EQ(session.Stats().open_files, 1);
          file.Close();
          EXPECT_EQ(session.Stats().open_files, 0);
        }
        faults.fail_cleanup = true;
        EXPECT_THROW(session.Remove(id), ArrayError);
        session.Remove(id);
        EXPECT_EQ(session.Stats().registered_files, 1);
        EXPECT_EQ(budget.Stats().live_bytes, live);
      }
      session.Finish(true);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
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

TEST(Scratch, OneRankWorkspaceFailureIsCoordinatedBeforeFiles) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator(),
                         context.Rank() == 0 ? 0 : kMaxAllocation);
  EXPECT_THROW((IOPlan<double, 2>(context, budget.GetAllocator(), 64)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  {
    ScratchTestRoot root(context, true);
    ScratchPolicy policy{StorageScope::kShared, ScratchRetention::kDelete, 2, 0,
                         true};
    EXPECT_THROW((ScratchSession(context, budget.GetAllocator(), root.Path(),
                                 "oom", "module", policy)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Scratch, CleanupRejectsReplacedInodesAndSymlinks) {
  Runtime runtime(ScratchTestRuntime());
  ExecutionContext context(runtime);
  {
    ScratchTestRoot root(context);
    ScratchSession session(context, SystemAllocator(), root.Path(), "replace",
                           "module", LocalScratchPolicy());
    const auto id = session.Register("owned");
    WriteScratchValue(session, id, 1);
    ScratchPath path, saved;
    path.Assign(session.Path(id));
    saved = path;
    saved.Append(".saved");
    ASSERT_EQ(std::rename(path.CStr(), saved.CStr()), 0);
    ASSERT_EQ(symlink(saved.CStr(), path.CStr()), 0);
    EXPECT_THROW(session.Remove(id), ArrayError);
    EXPECT_TRUE(ScratchTestExists(saved));
    ASSERT_EQ(unlink(path.CStr()), 0);
    const int fd =
        open(path.CStr(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(close(fd), 0);
    EXPECT_THROW(session.Remove(id), ArrayError);
    EXPECT_TRUE(ScratchTestExists(saved));
    ASSERT_EQ(unlink(path.CStr()), 0);
    ASSERT_EQ(std::rename(saved.CStr(), path.CStr()), 0);
    session.Remove(id);
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif
#else
TEST(Scratch, UnsupportedFilesystemIsReported) {
  EXPECT_FALSE(ScratchFilesystemAvailable());
}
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
