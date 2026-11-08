#ifndef AUTOQC_PARALLEL_HPP
#define AUTOQC_PARALLEL_HPP

#if defined(AUTOQC_USE_HDF5)
#include <H5public.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/threading.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

namespace autoqc {

struct RuntimeCapabilities {
  bool mpi = false;
  bool openmp = false;
  bool hdf5 = false;
  bool parallel_hdf5 = false;
  bool hdf5_threadsafe = false;
  int mpi_thread_support = 0;
  std::array<unsigned, 3> hdf5_version{};
  BlasCapabilities blas = ConfiguredBlasCapabilities();
};

// Explicit node admission, not CPU affinity. Shared-node ranks must partition
// a caller-provided node thread/memory budget before preparing numerical work.
struct MpiTopology {
  int max_ranks_per_node = 1;
  int node_threads = 0;
  std::size_t node_memory_bytes = 0;
};
struct RuntimeOptions {
  bool use_mpi = false;
  MpiTopology topology{};
};

// Initialization and Shutdown are explicit. An owning Runtime must be shut
// down after every context/file closes; its destructor never calls MPI.
class Runtime {
 public:
  explicit Runtime(bool use_mpi = false, int* argc = nullptr,
                   char*** argv = nullptr)
      : Runtime(RuntimeOptions{.use_mpi = use_mpi}, argc, argv) {}
  explicit Runtime(RuntimeOptions options, int* argc = nullptr,
                   char*** argv = nullptr)
      : thread_(std::this_thread::get_id()), options_(options) {
    const bool use_mpi = options.use_mpi;
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
    capabilities_.openmp = true;
#endif
#if defined(AUTOQC_USE_MPI)
    if (use_mpi) {
      int initialized = 0, finalized = 0;
      Check(MPI_Initialized(&initialized));
      Check(MPI_Finalized(&finalized));
      ArrayRequire(!finalized, ArrayErrorCode::kCommunication);
      int provided = 0;
      if (!initialized) {
        Check(MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided));
        owns_mpi_ = true;
        if (provided < MPI_THREAD_FUNNELED) {
          MPI_Abort(MPI_COMM_WORLD, 1);
          std::terminate();
        }
      } else {
        int main = 0;
        Check(MPI_Is_thread_main(&main));
        ArrayRequire(main != 0, ArrayErrorCode::kThread);
        Check(MPI_Query_thread(&provided));
        ArrayRequire(provided >= MPI_THREAD_FUNNELED, ArrayErrorCode::kThread);
      }
      capabilities_.mpi = true;
      capabilities_.mpi_thread_support = provided;
    }
#else
    (void)argc;
    (void)argv;
    ArrayRequire(!use_mpi, ArrayErrorCode::kBackend);
#endif
    capabilities_.blas = GetBlasCapabilities();
#if defined(AUTOQC_USE_HDF5)
    capabilities_.hdf5 = true;
#if defined(AUTOQC_HDF5_PARALLEL)
    capabilities_.parallel_hdf5 = true;
#endif
    hbool_t threadsafe = false;
    // Capability queries do not acquire owned HDF5 file handles.
    const auto version = H5get_libversion(&capabilities_.hdf5_version[0],
                                          &capabilities_.hdf5_version[1],
                                          &capabilities_.hdf5_version[2]);
    const auto safety = H5is_library_threadsafe(&threadsafe);
    if (version < 0 || safety < 0) {
      if (owns_mpi_) {
#if defined(AUTOQC_USE_MPI)
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        std::terminate();
      }
      throw ArrayError(ArrayErrorCode::kBackend);
    }
    capabilities_.hdf5_threadsafe = threadsafe != 0;
#endif
  }
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() {
    if (contexts_ || (active_ && owns_mpi_)) {
      std::terminate();
    }
  }
  const RuntimeCapabilities& Capabilities() const noexcept {
    return capabilities_;
  }
  bool OwnsMpi() const noexcept {
    return owns_mpi_;
  }
  void CheckThread() const {
    ArrayRequire(active_, ArrayErrorCode::kBackend);
    ArrayRequire(thread_ == std::this_thread::get_id() && !executing_,
                 ArrayErrorCode::kThread);
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    if (capabilities_.mpi) {
#if defined(AUTOQC_USE_MPI)
      int finalized = 0;
      Check(MPI_Finalized(&finalized));
      ArrayRequire(!finalized, ArrayErrorCode::kCommunication);
#endif
    }
  }
  // Collective for an owning MPI runtime; Local for a borrowed/serial runtime.
  void Shutdown() {
    ArrayRequire(!validating_, ArrayErrorCode::kThread);
    CheckThread();
#if defined(AUTOQC_USE_MPI)
    if (owns_mpi_) {
      int local = contexts_ != 0, global = 0;
      const int status =
          MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      if (status != MPI_SUCCESS) {
        MPI_Abort(MPI_COMM_WORLD, status);
        std::terminate();
      }
      ArrayRequire(!global, ArrayErrorCode::kBackend);
      if (MPI_Finalize() != MPI_SUCCESS) {
        // Finalize may already have torn down MPI; do not call MPI_Abort.
        std::terminate();
      }
    } else {
      ArrayRequire(contexts_ == 0, ArrayErrorCode::kBackend);
    }
#else
    ArrayRequire(contexts_ == 0, ArrayErrorCode::kBackend);
#endif
    active_ = false;
  }

 private:
  friend class ExecutionContext;
  static void Check(int status) {
    ArrayRequire(status == 0, ArrayErrorCode::kCommunication);
  }
  std::thread::id thread_;
  RuntimeCapabilities capabilities_;
  RuntimeOptions options_;
  std::size_t contexts_ = 0;
  bool active_ = true, owns_mpi_ = false, executing_ = false,
       validating_ = false;
};

struct WorkerContext {
  std::span<std::byte> scratch;
  int blas_threads;
};
struct ExecutionStats {
  std::uint64_t tasks = 0, sent_bytes = 0, received_bytes = 0, messages = 0;
  std::uint64_t protocol_calls = 0;
  std::size_t worker_scratch_bytes = 0;
  int actual_threads = 0, max_threads_observed = 0;
  double compute_seconds = 0, communication_seconds = 0, protocol_seconds = 0;
};

template <class T>
concept MpiArrayScalar =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, std::complex<float>> ||
    std::is_same_v<T, std::complex<double>>;
// Typed transport also serves storage metadata and fixed-width integer arrays.
// Numeric reductions remain restricted to their supported scalar operations.
template <class T>
concept MpiTransferScalar =
    MpiArrayScalar<T> || std::is_same_v<T, std::int8_t> ||
    std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::int16_t> ||
    std::is_same_v<T, std::uint16_t> || std::is_same_v<T, std::int32_t> ||
    std::is_same_v<T, std::uint32_t> || std::is_same_v<T, std::int64_t> ||
    std::is_same_v<T, std::uint64_t> || std::is_same_v<T, std::byte>;
template <MpiTransferScalar T>
constexpr std::uint64_t ArrayMpiTypeTag() {
  if constexpr (std::is_same_v<T, float>) {
    return 1;
  } else if constexpr (std::is_same_v<T, double>) {
    return 2;
  } else if constexpr (std::is_same_v<T, std::complex<float>>) {
    return 3;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    return 4;
  } else if constexpr (std::is_same_v<T, std::byte>) {
    return 13;
  } else {
    return std::uint64_t{5} +
           std::uint64_t{2} * (sizeof(T) == 1   ? 0
                               : sizeof(T) == 2 ? 1
                               : sizeof(T) == 4 ? 2
                                                : 3) +
           std::is_unsigned_v<T>;
  }
}
#if defined(AUTOQC_USE_MPI)
template <MpiTransferScalar T>
MPI_Datatype ArrayMpiType() {
  if constexpr (std::is_same_v<T, float>) {
    return MPI_FLOAT;
  } else if constexpr (std::is_same_v<T, double>) {
    return MPI_DOUBLE;
  } else if constexpr (std::is_same_v<T, std::complex<float>>) {
    return MPI_CXX_FLOAT_COMPLEX;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    return MPI_CXX_DOUBLE_COMPLEX;
  } else if constexpr (std::is_same_v<T, std::int8_t>) {
    return MPI_INT8_T;
  } else if constexpr (std::is_same_v<T, std::uint8_t>) {
    return MPI_UINT8_T;
  } else if constexpr (std::is_same_v<T, std::int16_t>) {
    return MPI_INT16_T;
  } else if constexpr (std::is_same_v<T, std::uint16_t>) {
    return MPI_UINT16_T;
  } else if constexpr (std::is_same_v<T, std::int32_t>) {
    return MPI_INT32_T;
  } else if constexpr (std::is_same_v<T, std::uint32_t>) {
    return MPI_UINT32_T;
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    return MPI_INT64_T;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    return MPI_UINT64_T;
  } else {
    return MPI_BYTE;
  }
}
#endif
constexpr int ArrayMpiCount(
    std::size_t remaining,
    std::size_t limit = std::numeric_limits<int>::max()) {
  return static_cast<int>(std::min(
      remaining, std::min(limit, static_cast<std::size_t>(
                                     std::numeric_limits<int>::max()))));
}

// No dynamic metadata. Scratch is borrowed from caller-owned ModuleResources
// or equivalent storage. Close is explicit/collective for an owned MPI group.
class ExecutionContext {
  enum class Protocol : std::uint8_t {
    kRequire = 1,
    kValidate,
    kMatchWords,
    kMatchArray,
    kExecute,
    kBroadcast,
    kSum,
    kClose,
    kIdentity,
    kMax,
    kDuplicate,
    kSplit,
    kMaxCount,
    kSumSpan,
    kReduceSum
  };

 public:
  // Collective when runtime uses MPI; Local otherwise. Creates a private group
  // only after coordinated preflight, leaving the host communicator unchanged.
  explicit ExecutionContext(Runtime& runtime, ExecutionPolicy policy = {},
                            std::span<std::byte> scratch = {},
                            std::size_t bytes_per_worker = 0)
      : runtime_(&runtime),
        thread_(std::this_thread::get_id()),
        policy_(policy),
        topology_(runtime.options_.topology),
        scratch_(scratch),
        bytes_per_worker_(bytes_per_worker) {
    ArrayRequire(!runtime.validating_, ArrayErrorCode::kThread);
    runtime.CheckThread();
#if defined(AUTOQC_USE_MPI)
    if (runtime.Capabilities().mpi) {
      communicator_ = MPI_COMM_WORLD;
      BindCommunicator();
    }
#endif
    Validate([&] { ValidatePolicy(); });
#if defined(AUTOQC_USE_MPI)
    if (communicator_ != MPI_COMM_NULL) {
      MPI_Comm group = MPI_COMM_NULL;
      Call(MPI_Comm_dup(communicator_, &group));
      communicator_ = group;
      Call(MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_RETURN));
      owns_communicator_ = true;
    }
#endif
    ++runtime.contexts_;
  }
#if defined(AUTOQC_USE_MPI)
  // Collective expert boundary: borrow and check an initialized group.
  explicit ExecutionContext(MPI_Comm communicator, MpiTopology topology = {})
      : thread_(std::this_thread::get_id()),
        topology_(topology),
        communicator_(communicator) {
    int initialized = 0, finalized = 0, main = 0;
    Check(MPI_Initialized(&initialized));
    Check(MPI_Finalized(&finalized));
    ArrayRequire(initialized && !finalized && communicator != MPI_COMM_NULL,
                 ArrayErrorCode::kCommunication);
    CheckThread();
    Check(MPI_Is_thread_main(&main));
    ArrayRequire(main != 0, ArrayErrorCode::kThread);
    int provided = 0;
    Check(MPI_Query_thread(&provided));
    ArrayRequire(provided >= MPI_THREAD_FUNNELED, ArrayErrorCode::kThread);
    BindCommunicator();
    Validate([&] { ValidatePolicy(); });
  }
  MPI_Comm Communicator() const noexcept {
    return communicator_;
  }
#endif
  ExecutionContext(const ExecutionContext&) = delete;
  ExecutionContext& operator=(const ExecutionContext&) = delete;
  ~ExecutionContext() {
    if (owns_communicator_ || resources_) {
      std::terminate();
    }
    Detach();
  }
  int Rank() const noexcept {
    return rank_;
  }
  int Size() const noexcept {
    return size_;
  }
  int NodeRank() const noexcept {
    return node_rank_;
  }
  int NodeSize() const noexcept {
    return node_size_;
  }
  int ThreadLimit() const noexcept {
    return thread_limit_;
  }
  std::size_t MemoryLimit() const noexcept {
    return memory_limit_;
  }
  // Local, even while other ranks wait in a calculation collective. Borrows
  // the same Runtime and admission limits; never duplicates a communicator.
  ExecutionContext Local(ExecutionPolicy policy = {},
                         std::span<std::byte> scratch = {},
                         std::size_t bytes_per_worker = 0) {
    return ExecutionContext(*this, policy, scratch, bytes_per_worker);
  }
  const ExecutionPolicy& Policy() const noexcept {
    return policy_;
  }
  const ExecutionStats& Stats() const noexcept {
    return stats_;
  }
  // Collective group construction. Children borrow the same Runtime, inherit
  // policy, and use only their explicitly supplied worker backing.
  ExecutionContext Duplicate(std::span<std::byte> scratch = {},
                             std::size_t bytes_per_worker = 0) {
    return ExecutionContext(*this, false, 0, 0, scratch, bytes_per_worker);
  }
  ExecutionContext Split(int color, int key, std::span<std::byte> scratch = {},
                         std::size_t bytes_per_worker = 0) {
    return ExecutionContext(*this, true, color, key, scratch, bytes_per_worker);
  }
  std::uint64_t NewIdentity() const {
    Enter(Protocol::kIdentity);
    return epoch_;
  }
  // Local registration by synchronous storage/plan owners, never a collective.
  void RetainResource() noexcept {
    if (!active_ || thread_ != std::this_thread::get_id() ||
        resources_ == std::numeric_limits<std::size_t>::max()) {
      std::terminate();
    }
    ++resources_;
  }
  void ReleaseResource() noexcept {
    if (!resources_ || thread_ != std::this_thread::get_id()) {
      std::terminate();
    }
    --resources_;
  }
  void CheckTransport(int status) const {
    CheckThread();
#if defined(AUTOQC_USE_MPI)
    Call(status);
#else
    Check(status);
#endif
  }
  // Backend fail-fast after an unsafe collective failure. Never performs MPI
  // from a worker or attempts recovery during arbitrary exception unwinding.
  [[noreturn]] void Abort() const noexcept {
    bool owner = thread_ == std::this_thread::get_id();
#ifdef _OPENMP
    owner = owner && omp_get_level() == 0;
#endif
#if defined(AUTOQC_USE_MPI)
    if (owner && communicator_ != MPI_COMM_NULL) {
      MPI_Abort(communicator_, 1);
    }
#else
    (void)owner;
#endif
    std::terminate();
  }
  static constexpr std::size_t WorkerScratchBytes(const ExecutionPolicy& policy,
                                                  std::size_t bytes) {
    ArrayRequire(policy.max_threads > 0, ArrayErrorCode::kThread);
    const auto stride = ArraySizeAdd(bytes, kDefaultAlignment - 1) /
                        kDefaultAlignment * kDefaultAlignment;
    return ArrayMultiply(stride, policy.mode == ExecutionMode::kOuterParallel
                                     ? policy.max_threads
                                     : 1);
  }
  static void Check(int status) {
    ArrayRequire(status == 0, ArrayErrorCode::kCommunication);
  }
  void CheckThread() const {
    ArrayRequire(active_, ArrayErrorCode::kBackend);
    ArrayRequire(thread_ == std::this_thread::get_id() && !executing_,
                 ArrayErrorCode::kThread);
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    if (runtime_) {
      runtime_->CheckThread();
    }
#if defined(AUTOQC_USE_MPI)
    else if (communicator_ != MPI_COMM_NULL) {
      int finalized = 0;
      Check(MPI_Finalized(&finalized));
      ArrayRequire(!finalized, ArrayErrorCode::kCommunication);
    }
#endif
  }
  // Collective. Every public protocol starts with the same fixed-size header.
  void Require(bool valid,
               ArrayErrorCode code = ArrayErrorCode::kWorkspace) const {
    Enter(Protocol::kRequire);
    Coordinate(valid ? 0 : static_cast<int>(code) + 1);
  }
  template <class F>
  void Validate(F&& validate) const {
    Enter(Protocol::kValidate);
    ValidatePhase(std::forward<F>(validate));
  }
  void MatchWords(std::span<const std::uint64_t> words) const {
    Enter(Protocol::kMatchWords);
    Equal(std::array<std::uint64_t, 1>{words.size()});
    for (std::size_t base = 0; base < words.size(); base += 32) {
      Equal(
          words.subspan(base, std::min(std::size_t{32}, words.size() - base)));
    }
  }
  void Match(std::span<const std::size_t> shape, int type, int root) const {
    Enter(Protocol::kMatchArray);
    Equal(std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(root) + 1,
                                       static_cast<std::uint64_t>(type),
                                       shape.size()});
    for (std::size_t base = 0; base < shape.size(); base += 32) {
      std::array<std::uint64_t, 32> dims{};
      const auto count = std::min(shape.size() - base, dims.size());
      std::copy_n(shape.begin() + static_cast<std::ptrdiff_t>(base), count,
                  dims.begin());
      Equal(std::span(dims).first(count));
    }
  }
  // Local; callbacks may use scratch but cannot enter this context recursively.
  // A worker failure can leave partial output; it never crosses an OMP block.
  template <class F>
  void ForEach(std::size_t count, F&& function) {
    CheckThread();
    ValidateWork(count);
    if (!count) {
      stats_.actual_threads = 0;
      return;
    }
    std::atomic<int> error{0};
    const auto invoke = [&](std::size_t index, int worker, int blas_threads) {
      int failure = 0;
      try {
        WorkerContext context{
            bytes_per_worker_
                ? scratch_.subspan(worker_stride_ * worker, bytes_per_worker_)
                : std::span<std::byte>{},
            blas_threads};
        function(index, context);
      } catch (const ArrayError& status) {
        failure = static_cast<int>(status.Code()) + 1;
      } catch (const std::bad_alloc&) {
        failure = static_cast<int>(ArrayErrorCode::kWorkspace) + 1;
      } catch (...) {
        failure = static_cast<int>(ArrayErrorCode::kBackend) + 1;
      }
      int previous = error.load(std::memory_order_relaxed);
      while (previous < failure &&
             !error.compare_exchange_weak(previous, failure,
                                          std::memory_order_relaxed)) {
      }
    };
    const auto threading = ThreadingFor(policy_);
    const auto start = std::chrono::steady_clock::now();
    executing_ = true;
    if (runtime_) {
      runtime_->executing_ = true;
    }
    if (threading.outer_threads > 1) {
#ifdef _OPENMP
      const int threads = static_cast<int>(
          std::min(count, static_cast<std::size_t>(threading.outer_threads)));
#pragma omp parallel num_threads(threads)
      {
        const int worker = omp_get_thread_num();
        BlasThreadScope scope(policy_.blas.local_thread_override ? 1 : 0);
#pragma omp master
        {
          stats_.actual_threads = omp_get_num_threads();
        }
        if (policy_.schedule == LocalSchedule::kDynamic) {
#pragma omp for schedule(dynamic, 1) nowait
          for (std::size_t i = 0; i < count; ++i) {
            invoke(i, worker, 1);
          }
        } else {
#pragma omp for schedule(static) nowait
          for (std::size_t i = 0; i < count; ++i) {
            invoke(i, worker, 1);
          }
        }
      }
#endif
    } else {
      const int threads = threading.blas_threads;
      BlasThreadScope scope(policy_.blas.local_thread_override ? threads : 0);
      stats_.actual_threads = 1;
      for (std::size_t i = 0; i < count; ++i) {
        invoke(i, 0, threads);
      }
    }
    executing_ = false;
    if (runtime_) {
      runtime_->executing_ = false;
    }
    stats_.tasks += count;
    stats_.max_threads_observed =
        std::max(stats_.max_threads_observed, stats_.actual_threads);
    stats_.compute_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    if (const int failure = error.load(std::memory_order_relaxed)) {
      throw ArrayError(static_cast<ArrayErrorCode>(failure - 1));
    }
  }
  // Collective; local task counts may differ, including zero on some ranks.
  template <class F>
  void Execute(std::size_t count, F&& function) {
    Enter(Protocol::kExecute);
    ValidatePhase([&] { ValidateWork(count); });
    ValidatePhase([&] { ForEach(count, std::forward<F>(function)); });
  }
  template <MpiTransferScalar T, std::size_t extent = std::dynamic_extent>
  void Broadcast(std::span<T, extent> values, int root) {
    Enter(Protocol::kBroadcast);
    Equal(std::array<std::uint64_t, 4>{values.size(), ArrayMpiTypeTag<T>(),
                                       static_cast<std::uint64_t>(root),
                                       policy_.transfer_bytes});
    ValidatePhase([&] {
      ArrayRequire(root >= 0 && root < size_, ArrayErrorCode::kBounds);
      ArrayRequire(policy_.transfer_bytes >= sizeof(T),
                   ArrayErrorCode::kWorkspace);
      (void)ArrayMultiply(values.size(), sizeof(T));
    });
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t base = 0; base < values.size();) {
        const int count = ArrayMpiCount(values.size() - base,
                                        policy_.transfer_bytes / sizeof(T));
        Call(MPI_Bcast(values.data() + base, count, ArrayMpiType<T>(), root,
                       communicator_));
        const auto bytes = static_cast<std::uint64_t>(count) * sizeof(T);
        if (rank_ == root) {
          stats_.sent_bytes += bytes * static_cast<std::uint64_t>(size_ - 1);
        } else {
          stats_.received_bytes += bytes;
        }
        ++stats_.messages;
        base += static_cast<std::size_t>(count);
      }
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
    }
#endif
  }
  // Collective, in-place contiguous buffers. Strided arrays pack explicitly.
  template <MpiArrayScalar T, std::size_t extent = std::dynamic_extent>
  void Sum(std::span<T, extent> values) const {
    ReduceSpan<T>(values, values, -1, true);
  }
  // Only root supplies output. Exact root input/output alias is supported;
  // non-root input is preserved. Partial overlap is rejected before writes.
  template <MpiArrayScalar T, std::size_t extent = std::dynamic_extent,
            std::size_t output_extent = std::dynamic_extent>
  void ReduceSum(std::span<const T, extent> values,
                 std::span<T, output_extent> output, int root) const {
    ReduceSpan<T>(values, output, root, false);
  }
  template <MpiArrayScalar T>
  T Sum(T value) const {
    return Reduce(value, false);
  }
  template <class T>
  T Max(T value) const
    requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
  {
    return Reduce(value, true);
  }
  // Collective, exact integer coordination for common transfer rounds. Counts
  // are never converted to floating point, including above 2^53.
  std::size_t MaxCount(std::size_t value) const {
    Enter(Protocol::kMaxCount);
    ValidatePhase([&] {
      ArrayRequire(value <= kMaxAllocation, ArrayErrorCode::kOverflow);
    });
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      const std::uint64_t local = value;
      std::uint64_t result = 0;
      Call(MPI_Allreduce(&local, &result, 1, MPI_UINT64_T, MPI_MAX,
                         communicator_));
      ++stats_.messages;
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
      Coordinate(result <= kMaxAllocation
                     ? 0
                     : static_cast<int>(ArrayErrorCode::kOverflow) + 1);
      return static_cast<std::size_t>(result);
    }
#endif
    return value;
  }
  void Close() {
    ArrayRequire(!validating_ && (!runtime_ || !runtime_->validating_),
                 ArrayErrorCode::kThread);
    CheckThread();
#if defined(AUTOQC_USE_MPI)
    if (owns_communicator_) {
      Enter(Protocol::kClose);
      Coordinate(resources_ ? static_cast<int>(ArrayErrorCode::kBackend) + 1
                            : 0);
      Call(MPI_Comm_free(&communicator_));
      owns_communicator_ = false;
    }
#endif
    ArrayRequire(resources_ == 0, ArrayErrorCode::kBackend);
    Detach();
    active_ = false;
  }

 private:
  ExecutionContext(ExecutionContext& parent, ExecutionPolicy policy,
                   std::span<std::byte> scratch, std::size_t bytes_per_worker)
      : runtime_(parent.runtime_),
        thread_(std::this_thread::get_id()),
        policy_(policy),
        topology_(parent.topology_),
        scratch_(scratch),
        bytes_per_worker_(bytes_per_worker),
        thread_limit_(parent.thread_limit_),
        memory_limit_(parent.memory_limit_) {
    ArrayRequire(!parent.validating_ && (!runtime_ || !runtime_->validating_),
                 ArrayErrorCode::kThread);
    parent.CheckThread();
    ValidatePolicy();
    if (runtime_) {
      ++runtime_->contexts_;
    }
  }
  ExecutionContext(ExecutionContext& parent, bool split, int color, int key,
                   std::span<std::byte> scratch, std::size_t bytes_per_worker)
      : runtime_(parent.runtime_),
        thread_(std::this_thread::get_id()),
        policy_(parent.policy_),
        topology_(parent.topology_),
        scratch_(scratch),
        bytes_per_worker_(bytes_per_worker),
        thread_limit_(parent.thread_limit_),
        memory_limit_(parent.memory_limit_) {
    parent.Enter(split ? Protocol::kSplit : Protocol::kDuplicate);
    parent.Validate([&] {
      ArrayRequire(!split || color >= 0, ArrayErrorCode::kBounds);
      ValidatePolicy();
    });
#if defined(AUTOQC_USE_MPI)
    if (parent.communicator_ != MPI_COMM_NULL) {
      if (split) {
        parent.Call(
            MPI_Comm_split(parent.communicator_, color, key, &communicator_));
      } else {
        parent.Call(MPI_Comm_dup(parent.communicator_, &communicator_));
      }
      owns_communicator_ = true;
      Call(MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_RETURN));
      try {
        BindCommunicator();
      } catch (...) {
        Call(MPI_Comm_free(&communicator_));
        owns_communicator_ = false;
        throw;
      }
    }
#else
    (void)key;
#endif
    if (runtime_) {
      ++runtime_->contexts_;
    }
  }
  template <MpiArrayScalar T>
  T Reduce(T value, bool maximum) const {
    Enter(maximum ? Protocol::kMax : Protocol::kSum);
    Equal(std::array<std::uint64_t, 1>{ArrayMpiTypeTag<T>()});
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      T result{};
      Call(MPI_Allreduce(&value, &result, 1, ArrayMpiType<T>(),
                         maximum ? MPI_MAX : MPI_SUM, communicator_));
      ++stats_.messages;
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
      return result;
    }
#endif
    return value;
  }
  template <MpiArrayScalar T>
  void ReduceSpan(std::span<const T> input, std::span<T> output, int root,
                  bool all) const {
    Enter(all ? Protocol::kSumSpan : Protocol::kReduceSum);
    Equal(std::array<std::uint64_t, 4>{input.size(), ArrayMpiTypeTag<T>(),
                                       static_cast<std::uint64_t>(root),
                                       policy_.transfer_bytes});
    ValidatePhase([&] {
      ArrayRequire((all ? root == -1 : root >= 0 && root < size_),
                   ArrayErrorCode::kBounds);
      const bool receiving = root == -1 || rank_ == root;
      ArrayRequire(output.size() == (receiving ? input.size() : 0),
                   ArrayErrorCode::kShape);
      const auto bytes = ArrayMultiply(input.size(), sizeof(T));
      ArrayRequire(policy_.transfer_bytes >= sizeof(T),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(
          !receiving || input.data() == output.data() ||
              !ArrayRangesOverlap(input.data(), bytes, output.data(), bytes),
          ArrayErrorCode::kAliasing);
    });
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t base = 0; base < input.size();) {
        const int count = ArrayMpiCount(input.size() - base,
                                        policy_.transfer_bytes / sizeof(T));
        auto* destination = output.empty() ? nullptr : output.data() + base;
        const void* source = input.data() + base;
        if (destination == source) {
          source = MPI_IN_PLACE;
        }
        if (root == -1) {
          Call(MPI_Allreduce(source, destination, count, ArrayMpiType<T>(),
                             MPI_SUM, communicator_));
        } else {
          Call(MPI_Reduce(source, destination, count, ArrayMpiType<T>(),
                          MPI_SUM, root, communicator_));
        }
        ++stats_.messages;
        base += static_cast<std::size_t>(count);
      }
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
      return;
    }
#endif
    if (input.data() != output.data()) {
      std::ranges::copy(input, output.begin());
    }
  }
  void ValidatePolicy() {
    ArrayRequire(
        topology_.max_ranks_per_node > 0 && topology_.node_threads >= 0 &&
            topology_.node_memory_bytes <= kMaxAllocation &&
            (topology_.max_ranks_per_node == 1 ||
             (topology_.node_threads > 0 && topology_.node_memory_bytes > 0)),
        ArrayErrorCode::kTopology);
    ArrayRequire(policy_.max_threads <= thread_limit_,
                 ArrayErrorCode::kTopology);
    ArrayRequire(policy_.mode <= ExecutionMode::kInnerBlas &&
                     policy_.schedule <= LocalSchedule::kDynamic &&
                     policy_.max_threads > 0 && policy_.transfer_bytes > 0,
                 ArrayErrorCode::kThread);
    ArrayRequire(BlasCapabilitiesCompatible(policy_.blas),
                 ArrayErrorCode::kBackend);
    ThreadingFor(policy_).Validate(policy_.blas, policy_.max_threads);
    const auto bytes = WorkerScratchBytes(policy_, bytes_per_worker_);
    ArrayRequire(scratch_.size() >= bytes && bytes <= memory_limit_,
                 ArrayErrorCode::kWorkspace);
    if (bytes) {
      ArrayRequire(reinterpret_cast<std::uintptr_t>(scratch_.data()) %
                           kDefaultAlignment ==
                       0,
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(
          !ArrayRangesOverlap(scratch_.data(), bytes, this, sizeof(*this)) &&
              (!runtime_ || !ArrayRangesOverlap(scratch_.data(), bytes,
                                                runtime_, sizeof(Runtime))),
          ArrayErrorCode::kAliasing);
    }
    scratch_ = scratch_.first(bytes);
    worker_stride_ = WorkerScratchBytes(ExecutionPolicy{}, bytes_per_worker_);
    stats_.worker_scratch_bytes = bytes;
  }
  void ValidateWork(std::size_t count) const {
    ArrayRequire(count <= kMaxAllocation, ArrayErrorCode::kOverflow);
#if defined(AUTOQC_USE_OPENBLAS)
    ArrayRequire(openblas_get_num_threads() == policy_.blas.fixed_threads,
                 ArrayErrorCode::kBackend);
#endif
  }
  // Internal phases share their public operation's entry header, but retain
  // separate preflight and post-join failure coordination.
  template <class F>
  void ValidatePhase(F&& validate) const {
    int error = 0;
    validating_ = true;
    if (runtime_) {
      runtime_->validating_ = true;
    }
    try {
      validate();
    } catch (const ArrayError& failure) {
      error = static_cast<int>(failure.Code()) + 1;
    } catch (const std::bad_alloc&) {
      error = static_cast<int>(ArrayErrorCode::kWorkspace) + 1;
    } catch (...) {
      error = static_cast<int>(ArrayErrorCode::kBackend) + 1;
    }
    validating_ = false;
    if (runtime_) {
      runtime_->validating_ = false;
    }
    Coordinate(error);
  }
  void Enter(Protocol operation) const {
    ArrayRequire(!validating_ && (!runtime_ || !runtime_->validating_),
                 ArrayErrorCode::kThread);
    CheckThread();
    Equal(std::array<std::uint64_t, 2>{epoch_,
                                       static_cast<std::uint64_t>(operation)});
    ArrayRequire(epoch_ < std::numeric_limits<std::uint64_t>::max(),
                 ArrayErrorCode::kOverflow);
    ++epoch_;
  }
  void Coordinate(int error) const {
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      int global = 0;
      Call(MPI_Allreduce(&error, &global, 1, MPI_INT, MPI_MAX, communicator_));
      error = global;
      ++stats_.protocol_calls;
      stats_.protocol_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
    }
#endif
    if (error) {
      throw ArrayError(static_cast<ArrayErrorCode>(error - 1));
    }
  }
  void Equal(std::span<const std::uint64_t> values) const {
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      // Unsigned complement reverses order: min(~x) is ~max(x).
      std::array<std::uint64_t, 64> bounds{};
      for (std::size_t i = 0; i < values.size(); ++i) {
        bounds[2 * i] = values[i];
        bounds[2 * i + 1] = ~values[i];
      }
      Call(MPI_Allreduce(MPI_IN_PLACE, bounds.data(),
                         static_cast<int>(2 * values.size()), MPI_UINT64_T,
                         MPI_MIN, communicator_));
      ++stats_.protocol_calls;
      stats_.protocol_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
      for (std::size_t i = 0; i < values.size(); ++i) {
        ArrayRequire(bounds[2 * i] == ~bounds[2 * i + 1]);
      }
    }
#else
    (void)values;
#endif
  }
#if defined(AUTOQC_USE_MPI)
  void BindCommunicator() {
    int inter = 0;
    Call(MPI_Comm_test_inter(communicator_, &inter));
    ArrayRequire(!inter, ArrayErrorCode::kCommunication);
    Call(MPI_Comm_rank(communicator_, &rank_));
    Call(MPI_Comm_size(communicator_, &size_));
    Equal(std::array<std::uint64_t, 3>{
        static_cast<std::uint64_t>(topology_.max_ranks_per_node),
        static_cast<std::uint64_t>(topology_.node_threads),
        topology_.node_memory_bytes});
    if (size_ > 1) {
      MPI_Comm node = MPI_COMM_NULL;
      Call(MPI_Comm_split_type(communicator_, MPI_COMM_TYPE_SHARED, rank_,
                               MPI_INFO_NULL, &node));
      Call(MPI_Comm_rank(node, &node_rank_));
      Call(MPI_Comm_size(node, &node_size_));
      Call(MPI_Comm_free(&node));
    }
    Coordinate(node_size_ <= topology_.max_ranks_per_node
                   ? 0
                   : static_cast<int>(ArrayErrorCode::kTopology) + 1);
    if (topology_.node_threads > 0) {
      thread_limit_ =
          std::min(thread_limit_, topology_.node_threads / node_size_);
    }
    if (topology_.node_memory_bytes > 0) {
      memory_limit_ =
          std::min(memory_limit_, topology_.node_memory_bytes /
                                      static_cast<std::size_t>(node_size_));
    }
  }
  void Call(int status) const {
    if (status != MPI_SUCCESS) {
      MPI_Abort(communicator_, status);
      std::terminate();
    }
  }
#endif
  void Detach() noexcept {
    if (runtime_) {
      --runtime_->contexts_;
      runtime_ = nullptr;
    }
  }
  Runtime* runtime_ = nullptr;
  std::thread::id thread_;
  ExecutionPolicy policy_;
  MpiTopology topology_;
  std::span<std::byte> scratch_;
  std::size_t bytes_per_worker_ = 0, worker_stride_ = 0;
  std::size_t resources_ = 0;
  mutable std::uint64_t epoch_ = 0;
  mutable bool validating_ = false;
  int rank_ = 0, size_ = 1, node_rank_ = 0, node_size_ = 1;
  int thread_limit_ = std::numeric_limits<int>::max();
  std::size_t memory_limit_ = kMaxAllocation;
  bool active_ = true, executing_ = false, owns_communicator_ = false;
  mutable ExecutionStats stats_;
#if defined(AUTOQC_USE_MPI)
  MPI_Comm communicator_ = MPI_COMM_NULL;
#endif
};

// Local preparation may itself enter a local-only GTO context. Coordinate
// after it returns, without marking the shared Runtime as inside Validate.
template <class Work>
void CollectivePhase(ExecutionContext& context, Work&& work) {
  auto code = ArrayErrorCode::kBackend;
  bool valid = true;
  try {
    std::forward<Work>(work)();
  } catch (const ArrayError& error) {
    valid = false;
    code = error.Code();
  } catch (const std::bad_alloc&) {
    valid = false;
    code = ArrayErrorCode::kWorkspace;
  } catch (...) {
    valid = false;
  }
  context.Require(valid, code);
}

// Shared orchestration also serves the original local facade.
template <class Work>
void CollectivePhase(ExecutionContext* context, Work&& work) {
  if (context) {
    CollectivePhase(*context, std::forward<Work>(work));
  } else {
    std::forward<Work>(work)();
  }
}

#if defined(AUTOQC_USE_MPI)
using MpiArrayContext = ExecutionContext;

#endif

}  // namespace autoqc
#endif  // AUTOQC_PARALLEL_HPP
