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
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/threading.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>

#include <memory>
#endif

namespace autoqc {

// Prefix of a balanced block decomposition. The first remainder ranks
// receive one extra element. Multiplication cannot exceed count.
constexpr std::size_t PartitionOffset(std::size_t count, std::size_t ranks,
                                      std::size_t boundary) {
  ArrayRequire(ranks && boundary <= ranks, ArrayErrorCode::kBounds);
  return count / ranks * boundary + std::min(boundary, count % ranks);
}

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

  struct Limits {
    int threads;
    std::size_t memory_bytes;
  };
  constexpr Limits PerRank(int local_ranks) const {
    ArrayRequire(local_ranks > 0 && local_ranks <= max_ranks_per_node &&
                     node_threads >= 0 && node_memory_bytes <= kMaxAllocation &&
                     (max_ranks_per_node == 1 ||
                      (node_threads >= local_ranks &&
                       node_memory_bytes >= as<std::size_t>(local_ranks))),
                 ArrayErrorCode::kTopology);
    return {node_threads ? node_threads / local_ranks
                         : std::numeric_limits<int>::max(),
            node_memory_bytes ? node_memory_bytes / as<std::size_t>(local_ranks)
                              : kMaxAllocation};
  }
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

enum class PanelOwnership : std::uint8_t { kNone, kNode, kShared };
enum class PanelScope : std::uint8_t { kNode, kShared };

template <MpiArrayScalar T>
struct NodePreparedPanel {
  std::span<T> shared, local;
};

template <MpiArrayScalar T>
struct NodeGroupedPanel {
  std::span<T> values;
  std::size_t shared_count;
};

inline constexpr std::size_t kMPIQueuedSlices = 8;

template <MpiArrayScalar T>
struct OwnerPreparedPanel {
  static constexpr std::size_t kMetadataWords = 4;
  static constexpr std::size_t kQueuedSlices = kMPIQueuedSlices;
  static constexpr std::size_t kLayoutWords = 2 * kQueuedSlices + 1;

  std::span<T> values;
  std::size_t first, count;
};

// No dynamic metadata. Scratch is borrowed from caller-owned ModuleResources
// or equivalent storage. Close is explicit/collective for an owned MPI group.
class ExecutionContext {
  struct PanelGroups {
#if defined(AUTOQC_USE_MPI)
    MPI_Comm node = MPI_COMM_NULL, leaders = MPI_COMM_NULL;
#endif
  };
  enum class PreparedPanelTransport : std::uint8_t {
    kFlat,
    kNodeSum,
    kNodeReduce
  };
  struct SparsePanelSupport {
    std::size_t used = 0, limit = 0;
  };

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
    kReduceSum,
    kSumExactZeros,
    kAgreePrepared,
    kSumPreparedPanels,
    kSumNodeGroupedPreparedPanels,
    kTrySumSharedPreparedPanels,
    kResolvePanelOwnership,
    kSumNodeOwnedPreparedPanels,
    kSumScheduledNodeOwnedPreparedPanels,
    kSumExactZeroPreparedPanels,
    kReducePreparedPanels,
    kMaxSpan,
    kReduceNodeGroupedPreparedPanels,
    kGatherOwnedPreparedPanels,
    kPublishArrayLocalWrites,
    kMinCount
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
  // The shared-memory group's first rank in this communicator.
  int NodeLeader() const noexcept {
    return node_leader_;
  }
  int MaxNodeSize() const noexcept {
    return max_node_size_;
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
    const auto error =
        Enter(Protocol::kRequire, {}, valid ? 0 : as<unsigned>(code) + 1);
    if (error) {
      throw ArrayError(as<ArrayErrorCode>(error - 1));
    }
  }
  template <class F>
  void Validate(F&& validate) const {
    Enter(Protocol::kValidate);
    ValidatePhase(std::forward<F>(validate));
  }
  // Run local preparation and agree on a shared fallback in its preflight.
  template <class F>
  bool AgreePrepared(F&& prepare) const {
    Enter(Protocol::kAgreePrepared);
    bool ready = false;
    const auto check = [&] { ready = std::forward<F>(prepare)(); };
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto error = LocalValidationError(check);
      return CoordinateCount(!ready, error) == 0;
    }
#endif
    ValidatePhase(check);
    return ready;
  }
  void MatchWords(std::span<const std::uint64_t> words) const {
    std::array<std::uint64_t, 4> metadata{words.size()};
    const auto first = std::min(words.size(), metadata.size() - 1);
    std::ranges::copy(words.first(first), metadata.begin() + 1);
    Enter(Protocol::kMatchWords, metadata);
    for (std::size_t base = first; base < words.size(); base += 32) {
      Equal(words.subspan(base, std::min(32UZ, words.size() - base)));
    }
  }
  void Match(std::span<const std::size_t> shape, int type, int root) const {
    const auto first = std::min(shape.size(), 1UZ);
    Enter(Protocol::kMatchArray,
          {as<std::uint64_t>(root) + 1, as<std::uint64_t>(type), shape.size(),
           first ? shape.front() : 0});
    for (std::size_t base = first; base < shape.size(); base += 32) {
      std::array<std::uint64_t, 32> dims{};
      const auto count = std::min(shape.size() - base, dims.size());
      std::copy_n(shape.begin() + as<std::ptrdiff_t>(base), count,
                  dims.begin());
      Equal(std::span(dims).first(count));
    }
  }
  // Allocation stays on the caller. Only first touch uses the local team.
  template <AllocatorElement T,
            BufferInitialization init = BufferInitialization::kValue>
  [[nodiscard]] Buffer<T> AllocateBuffer(Allocator allocator,
                                         std::size_t count) const {
    CheckThread();
    auto memory = Buffer<T>::template CreateParallel<init>(
        allocator, count, ThreadingFor(policy_).outer_threads);
    if (!memory) {
      throw std::bad_alloc();
    }
    return std::move(memory).Value();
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
          std::min(count, as<std::size_t>(threading.outer_threads)));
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
      throw ArrayError(as<ArrayErrorCode>(failure - 1));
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
    Enter(Protocol::kBroadcast,
          {values.size(), ArrayMpiTypeTag<T>(), as<std::uint64_t>(root),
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
      const auto type = ArrayMpiType<T>();
      TransferChunks(values.size(), policy_.transfer_bytes / sizeof(T),
                     size_ > max_node_size_,
                     [&](auto base, int count, auto, MPI_Request* request) {
                       auto* data = values.data() + base;
                       return request ? MPI_Ibcast(data, count, type, root,
                                                   communicator_, request)
                                      : MPI_Bcast(data, count, type, root,
                                                  communicator_);
                     });
      if (rank_ == root) {
        stats_.sent_bytes += values.size_bytes() * as<std::uint64_t>(size_ - 1);
      } else {
        stats_.received_bytes += values.size_bytes();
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
    Sum(values, [] {});
  }
  // Prepare the local payload after validating the reduction descriptor.
  // A preparation failure is coordinated before any payload collective.
  // Like Validate(), preparation must stay within the local rank.
  template <MpiArrayScalar T, std::size_t extent, class Prepare>
  void Sum(std::span<T, extent> values, Prepare&& prepare) const {
    ReduceSpan<T>(values, values, -1, true, std::forward<Prepare>(prepare));
  }
  template <class T, std::size_t extent, class Prepare>
    requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
  void Max(std::span<T, extent> values, Prepare&& prepare) const {
    ReduceSpan<T, true>(values, values, -1, true,
                        std::forward<Prepare>(prepare));
  }
  // Collective sum with caller-owned scratch for compact (index, value)
  // records. A local hint can decline compression. Every rank then uses the
  // dense sum if any rank declines or exceeds the shared record limit.
  // Returns false only if the multi-rank preflight proved the payload empty.
  template <MpiArrayScalar T, std::size_t extent, class Prepare>
  bool SumExactZeros(std::span<T, extent> values, std::span<T> scratch,
                     bool local_sparse, Prepare&& prepare) const {
    Enter(Protocol::kSumExactZeros, {values.size(), ArrayMpiTypeTag<T>(),
                                     scratch.size(), policy_.transfer_bytes});
    const auto validate = [&] {
      ValidateSparsePanelSpans<T>(values, scratch);
      std::forward<Prepare>(prepare)();
    };
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      SparsePanelSupport support;
      const auto error = LocalValidationError([&] {
        validate();
        support = PrepareSparsePayload<T>(values, scratch, local_sparse);
      });
      const auto count = CoordinateCount(support.used, error);
      return SumSparsePayload<T>(values, scratch, support, count);
    }
#else
    (void)local_sparse;
#endif
    ValidatePhase(validate);
    return true;
  }

  // The producer consumes the previous result when active is true and
  // returns the next panel or nullopt. False marks the first call and MPI
  // panels that were empty on every rank. Scratch is reused after the producer
  // returns. The producer itself runs locally.
  template <MpiArrayScalar T, class Produce>
  void SumExactZeroPreparedPanels(std::span<T> scratch, bool local_sparse,
                                  Produce&& produce) const {
    Enter(Protocol::kSumExactZeroPreparedPanels,
          {scratch.size(), ArrayMpiTypeTag<T>(), policy_.transfer_bytes});
#if !defined(AUTOQC_USE_MPI)
    (void)local_sparse;
#endif
    bool active = false;
    for (;;) {
      std::optional<std::span<T>> panel;
      SparsePanelSupport support;
      const auto error = LocalValidationError([&] {
        panel = produce(active);
        if (panel) {
          ValidateSparsePanelSpans<T>(*panel, scratch);
#if defined(AUTOQC_USE_MPI)
          if (size_ > 1) {
            support = PrepareSparsePayload<T>(*panel, scratch, local_sparse);
          }
#endif
        }
      });
      [[maybe_unused]] const auto count = MatchPreparedPanel<false, true>(
          panel ? panel->size() + 1 : 0, error, PanelGroups{}, support.used);
      if (!panel) {
        return;
      }
#if defined(AUTOQC_USE_MPI)
      if (size_ > 1) {
        active = SumSparsePayload<T>(*panel, scratch, support, count);
        continue;
      }
#endif
      active = true;
    }
  }
  // The rank-local producer returns a panel of matching length or nullopt.
  // Prior panels are complete when the producer is called again. Each step
  // agrees on length and preparation errors before entering the payload sum.
  template <MpiArrayScalar T, class Produce>
  void SumPreparedPanels(Produce&& produce) const {
    Enter(Protocol::kSumPreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes});
    RunPreparedPanels<T, PreparedPanelTransport::kFlat>(produce, PanelGroups{});
  }

  // Produce the next panel after consuming the previous completed result.
  // Each element starts on one rank at its final position in values.
  // With repeated rows, values ends at the last logical element. All rows
  // use the same [first,first+count) coverage and may have trailing padding.
  // Across nodes, each shared-memory group must be contiguous. No
  // producer has run when this returns false.
  template <MpiArrayScalar T, class Produce>
  bool TryGatherOwnedPreparedPanels(std::span<std::uint64_t> ownership,
                                    std::span<int> layout, Produce&& produce,
                                    std::size_t rows = 1,
                                    std::size_t stride = 0) const {
    Enter(Protocol::kGatherOwnedPreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes, rows, stride});
#if defined(AUTOQC_USE_MPI)
    if (size_ <= 1) {
      return false;
    }
    const auto ranks = as<std::size_t>(size_);
    using Panel = OwnerPreparedPanel<T>;
    constexpr auto kWords = Panel::kMetadataWords;
    const auto check_distinct = [](auto a, auto b) {
      ArrayRequire(!ArrayRangesOverlap(a.data(), a.size_bytes(), b.data(),
                                       b.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    ValidatePhase([&] {
      ArrayRequire(
          ownership.size() == ArrayMultiply(ranks, kWords) &&
              layout.size() == ArrayMultiply(ranks, Panel::kLayoutWords),
          ArrayErrorCode::kWorkspace);
      check_distinct(ownership, layout);
    });
    const auto metadata = [&](std::size_t rank) {
      return ownership.subspan(rank * kWords, kWords);
    };
    const auto local = metadata(as<std::size_t>(rank_));
    const auto share_metadata = [&] {
      const auto start = std::chrono::steady_clock::now();
      Call(MPI_Allgather(MPI_IN_PLACE, 0, MPI_UINT64_T, ownership.data(),
                         static_cast<int>(kWords), MPI_UINT64_T,
                         communicator_));
      ++stats_.protocol_calls;
      stats_.protocol_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
    };
    // A single host can exchange directly. Each rank is then its own group,
    // including for small chunks or displacements beyond the MPI int range.
    const bool flat = max_node_size_ == 1 || size_ == max_node_size_;
    const auto node_first = as<std::size_t>(flat ? rank_ : rank_ - node_rank_);
    const auto local_ranks = as<std::size_t>(flat ? 1 : node_size_);
    local[0] = node_first;
    local[1] = local_ranks;
    local[2] = local[3] = 0;
    share_metadata();
    const auto node_ends = layout.last(ranks);
    auto nodes = 0UZ;
    for (auto first = 0UZ; first < ranks;) {
      const auto count = as<std::size_t>(metadata(first)[1]);
      if (!count || count > ranks - first) {
        return false;
      }
      const auto end = first + count;
      for (auto rank = first; rank < end; ++rank) {
        const auto record = metadata(rank);
        if (record[0] != first || record[1] != count) {
          return false;
        }
      }
      node_ends[nodes++] = static_cast<int>(end);
      first = end;
    }

    const auto run = [&](const PanelGroups& groups) {
      const bool leader = groups.leaders != MPI_COMM_NULL;
      const auto type = ArrayMpiType<T>();
      const auto chunk = policy_.transfer_bytes / sizeof(T);
      const auto step = flat && ranks > 1 ? chunk / ranks : 0UZ;
      for (;;) {
        std::optional<OwnerPreparedPanel<T>> panel;
        auto width = 0UZ;
        const auto error = LocalValidationError([&] {
          panel = produce();
          if (panel) {
            const auto [values, first, count] = *panel;
            ArrayRequire(rows > 0, ArrayErrorCode::kShape);
            const auto prefix = ArrayMultiply(rows - 1, stride);
            ArrayRequire(prefix <= values.size(), ArrayErrorCode::kShape);
            width = values.size() - prefix;
            ArrayRequire((rows == 1 || (stride && width <= stride)) &&
                             first <= width && count <= width - first,
                         ArrayErrorCode::kShape);
            ArrayRequire(chunk != 0, ArrayErrorCode::kWorkspace);
            (void)ArrayMultiply(values.size(), sizeof(T));
            check_distinct(ownership, values);
            check_distinct(layout, values);
          }
        });
        local[0] = error;
        local[1] = panel && !error ? panel->values.size() + 1 : 0;
        local[2] = panel && !error ? panel->first : 0;
        local[3] = panel && !error ? panel->count : 0;
        share_metadata();
        auto failure = std::uint64_t{};
        for (auto rank = 0UZ; rank < ranks; ++rank) {
          failure = std::max(failure, metadata(rank)[0]);
        }
        if (failure) {
          throw ArrayError(as<ArrayErrorCode>(failure - 1));
        }
        auto end = 0UZ;
        for (auto rank = 0UZ; rank < ranks; ++rank) {
          const auto record = metadata(rank);
          ArrayRequire(record[1] == local[1] && record[2] == end,
                       ArrayErrorCode::kShape);
          end += record[3];
        }
        if (!panel) {
          return;
        }
        ArrayRequire(end == width, ArrayErrorCode::kShape);
        const auto start = std::chrono::steady_clock::now();
        const auto boundary = [&](std::size_t rank) {
          return rank == ranks ? end : as<std::size_t>(metadata(rank)[2]);
        };
        // For a flat group send one stripe from every owner in each
        // round, instead of repeatedly broadcasting a single contiguous chunk.
        if (step && end <= as<std::size_t>(std::numeric_limits<int>::max())) {
          auto largest = 0UZ;
          for (auto r = 0UZ; r < ranks; ++r) {
            largest = std::max(largest, boundary(r + 1) - boundary(r));
          }
          const auto stripes = largest ? 1 + (largest - 1) / step : 0UZ;
          TransferChunks(
              ArrayMultiply(rows, stripes), 1, true,
              [&](auto stripe, int, auto slot, MPI_Request* request) {
                const auto first = (stripe % stripes) * step;
                const auto counts = layout.subspan(2 * slot * ranks, ranks);
                const auto offsets =
                    layout.subspan((2 * slot + 1) * ranks, ranks);
                for (auto r = 0UZ; r < ranks; ++r) {
                  const auto pos =
                      std::min(boundary(r + 1), boundary(r) + first);
                  offsets[r] = as<int>(pos);
                  counts[r] = ArrayMpiCount(boundary(r + 1) - pos, step);
                }
                auto* data = panel->values.data() + (stripe / stripes) * stride;
                return request ? MPI_Iallgatherv(MPI_IN_PLACE, 0, type, data,
                                                 counts.data(), offsets.data(),
                                                 type, groups.leaders, request)
                               : MPI_Allgatherv(MPI_IN_PLACE, 0, type, data,
                                                counts.data(), offsets.data(),
                                                type, groups.leaders);
              });
          stats_.communication_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            start)
                  .count();
          continue;
        }
        const auto nonleader_begin = boundary(node_first + 1);
        const auto nonleader_end = boundary(node_first + local_ranks);
        std::array<MPI_Request, Panel::kQueuedSlices> requests;
        for (auto row = 0UZ; row < rows; ++row) {
          auto* data = panel->values.data() + row * stride;
          for (auto first = 0UZ; first < end;) {
            const auto batch = first;
            auto queued = 0UZ;
            while (first < end && queued < requests.size()) {
              const auto counts = layout.subspan(2 * queued * ranks, ranks);
              const auto offsets =
                  layout.subspan((2 * queued + 1) * ranks, ranks);
              const auto length =
                  as<std::size_t>(ArrayMpiCount(end - first, chunk));
              const auto place = [&](std::size_t slot, std::size_t begin,
                                     std::size_t last) {
                begin = std::clamp(begin, first, first + length);
                last = std::clamp(last, first, first + length);
                counts[slot] = static_cast<int>(last - begin);
                offsets[slot] = static_cast<int>(begin - first);
              };
              auto* const slice = data + first;
              if (std::max(first, nonleader_begin) <
                  std::min(first + length, nonleader_end)) {
                for (auto rank = 0UZ; rank < local_ranks; ++rank) {
                  place(rank, boundary(node_first + rank),
                        boundary(node_first + rank + 1));
                }
                const auto own = as<std::size_t>(node_rank_);
                Call(MPI_Gatherv(leader ? MPI_IN_PLACE : slice + offsets[own],
                                 counts[own], type, leader ? slice : nullptr,
                                 counts.data(), offsets.data(), type, 0,
                                 groups.node));
              }
              if (leader) {
                auto node_begin = 0UZ;
                for (auto node = 0UZ; node < nodes; ++node) {
                  const auto node_end = as<std::size_t>(node_ends[node]);
                  place(node, boundary(node_begin), boundary(node_end));
                  node_begin = node_end;
                }
                Call(MPI_Iallgatherv(MPI_IN_PLACE, 0, type, slice,
                                     counts.data(), offsets.data(), type,
                                     groups.leaders, &requests[queued]));
              }
              ++queued;
              first += length;
            }
            if (leader) {
              Call(MPI_Waitall(static_cast<int>(queued), requests.data(),
                               MPI_STATUSES_IGNORE));
            }
            if (local_ranks > 1) {
              for (auto at = batch; at < first;) {
                const int length = ArrayMpiCount(first - at, chunk);
                Call(MPI_Bcast(data + at, length, type, 0, groups.node));
                at += as<std::size_t>(length);
              }
            }
            stats_.messages += queued;
          }
        }
        stats_.communication_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
      }
    };
    if (flat) {
      run({MPI_COMM_SELF, communicator_});
    } else {
      WithPanelGroups(-1, run);
    }
    return true;
#else
    (void)ownership;
    (void)layout;
    (void)produce;
    return false;
#endif
  }

  // As with SumPreparedPanels, the producer may consume the previous result
  // before filling the next panel. Only root receives the reduced values.
  template <MpiArrayScalar T, class Produce>
  void ReducePreparedPanels(int root, Produce&& produce) const {
    RunRootPreparedPanels<T, false>(root, produce);
  }

  // Node representatives can overwrite their panels with partial sums.
  // The complete result is available only at root before the next call.
  template <MpiArrayScalar T, class Produce>
  void ReduceNodeGroupedPreparedPanels(int root, Produce&& produce) const {
    RunRootPreparedPanels<T, true>(root, produce);
  }

  // Requests node grouping for a prepared panel sweep. With one rank per node,
  // a shared-only panel uses the context communicator for the queued sums.
  // A NodeGroupedPanel adds a node-local suffix after its shared prefix.
  // Across multiple nodes, prefix lengths agree globally and total lengths
  // agree within each node.
  template <MpiArrayScalar T, class Produce>
  void SumNodeGroupedPreparedPanels(Produce&& produce) const {
    constexpr bool partitioned =
        std::is_same_v<std::invoke_result_t<Produce&>,
                       std::optional<NodeGroupedPanel<T>>>;
    Enter(Protocol::kSumNodeGroupedPreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes, partitioned});
#if defined(AUTOQC_USE_MPI)
    if constexpr (!partitioned) {
      if (size_ > 1 && max_node_size_ == 1) {
        RunPreparedPanels<T, PreparedPanelTransport::kNodeSum>(
            produce, PanelGroups{MPI_COMM_SELF, communicator_});
        return;
      }
    }
    if (size_ > node_size_ && max_node_size_ > 1) {
      WithPanelGroups(-1, [&](const PanelGroups& groups) {
        RunPreparedPanels<T, PreparedPanelTransport::kNodeSum, partitioned>(
            produce, groups);
      });
      return;
    }
#endif
    RunPreparedPanels<T, PreparedPanelTransport::kFlat, partitioned>(
        produce, PanelGroups{});
  }
  // Mark assigns the supplied node tag to each locally needed position.
  // The resulting ownership is relative to this rank's node.
  template <class Mark>
  bool ResolvePanelOwnership(std::span<std::uint64_t> workspace,
                             std::span<PanelOwnership> owners,
                             Mark&& mark) const {
    Enter(Protocol::kResolvePanelOwnership,
          {workspace.size(), policy_.transfer_bytes});
    std::uint32_t label = as<std::uint32_t>(rank_) + 1;
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      MPI_Comm node = MPI_COMM_NULL;
      Call(MPI_Comm_split_type(communicator_, MPI_COMM_TYPE_SHARED, rank_,
                               MPI_INFO_NULL, &node));
      Call(MPI_Bcast(&label, 1, MPI_UINT32_T, 0, node));
      Call(MPI_Comm_free(&node));
    }
#endif
    // OR preserves the complementary halves of a unique label.
    const auto tag = (std::uint64_t{label} << 32) | ~label;
    ValidatePhase([&] {
      ArrayRequire(workspace.size() == owners.size(), ArrayErrorCode::kShape);
      ArrayRequire(policy_.transfer_bytes >= sizeof(std::uint64_t),
                   ArrayErrorCode::kWorkspace);
      const auto bytes = ArrayMultiply(workspace.size(), sizeof(std::uint64_t));
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), bytes, owners.data(),
                                       owners.size_bytes()),
                   ArrayErrorCode::kAliasing);
      std::ranges::fill(workspace, std::uint64_t{0});
      std::forward<Mark>(mark)(workspace, tag);
      ArrayRequire(std::ranges::all_of(
                       workspace, [tag](auto x) { return !x || x == tag; }),
                   ArrayErrorCode::kLayout);
    });
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      const auto start = std::chrono::steady_clock::now();
      for (auto offset = 0UZ; offset < workspace.size();) {
        const auto count =
            ArrayMpiCount(workspace.size() - offset,
                          policy_.transfer_bytes / sizeof(std::uint64_t));
        Call(MPI_Allreduce(MPI_IN_PLACE, workspace.data() + offset, count,
                           MPI_UINT64_T, MPI_BOR, communicator_));
        offset += count;
        ++stats_.messages;
      }
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
    }
#endif
    bool can_omit = false;
    for (std::size_t i = 0; i < workspace.size(); ++i) {
      const auto bits = workspace[i];
      const bool unique =
          as<std::uint32_t>(bits >> 32) == as<std::uint32_t>(~bits);
      owners[i] = bits == tag       ? PanelOwnership::kNode
                  : !bits || unique ? PanelOwnership::kNone
                                    : PanelOwnership::kShared;
      can_omit |= unique || !bits;
    }
    return can_omit;
  }

  // Local spans may have different lengths on separate nodes. Each rank
  // consumes its previous result before producing the next pair of spans.
  template <MpiArrayScalar T, class Produce>
  void SumNodeOwnedPreparedPanels(Produce&& produce) const {
    Enter(Protocol::kSumNodeOwnedPreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes});
    RunNodeOwnedPreparedPanels<T, false>(produce, {}, 0);
  }

  // The common schedule lists pages in producer order, repeated by root tile.
  // A node remembers preparation failure until the next shared page or the
  // end of the sweep. The final producer call consumes the last page.
  template <MpiArrayScalar T, class Produce>
  void SumNodeOwnedPreparedPanels(std::span<const PanelScope> pages,
                                  std::size_t root_tiles,
                                  Produce&& produce) const {
    Enter(Protocol::kSumScheduledNodeOwnedPreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes, pages.size(),
           root_tiles});
    ValidatePhase([&] {
      ArrayRequire(root_tiles || pages.empty(), ArrayErrorCode::kShape);
      ArrayRequire(std::ranges::all_of(pages,
                                       [](auto scope) {
                                         return scope == PanelScope::kNode ||
                                                scope == PanelScope::kShared;
                                       }),
                   ArrayErrorCode::kLayout);
    });
    for (auto next = 0UZ; next < pages.size();) {
      std::array<std::uint64_t, 32> words{};
      auto used = 0UZ;
      while (used < words.size() && next < pages.size()) {
        for (auto bit = 0UZ; bit < 64 && next < pages.size(); ++bit) {
          words[used] |= as<std::uint64_t>(pages[next++] == PanelScope::kShared)
                         << bit;
        }
        ++used;
      }
      Equal(std::span(words).first(used));
    }
    RunNodeOwnedPreparedPanels<T, true>(produce, pages, root_tiles);
  }
  // A single-node producer writes a prefix of staging and returns its length.
  // The last reduced prefix is read-only and valid for that producer call.
  // False means that no producer ran and all ranks may use another transport.
  // With a transform, the producer returns {elements, row width}. Each rank
  // transforms its disjoint whole rows in place before publishing the result.
  template <MpiArrayScalar T, class Produce, class Transform = std::nullptr_t>
  bool TrySumSharedPreparedPanels(std::size_t capacity,
                                  BudgetAllocator<true>& budget,
                                  Produce&& produce,
                                  Transform&& transform = nullptr) const {
    constexpr bool transformed = !std::is_same_v<Transform, std::nullptr_t>;
    Enter(
        Protocol::kTrySumSharedPreparedPanels,
        {ArrayMpiTypeTag<T>(), capacity, policy_.transfer_bytes, transformed});
#if defined(AUTOQC_USE_MPI)
    static_assert(std::is_trivially_copyable_v<T>);
    if (size_ < 2 || size_ != node_size_ || !owns_communicator_ || !capacity ||
        policy_.transfer_bytes < sizeof(T) ||
        capacity > std::min(kMaxAllocation,
                            std::size_t{std::numeric_limits<MPI_Aint>::max()}) /
                       (as<std::size_t>(size_) + 1) / sizeof(T)) {
      return false;
    }
    const auto bytes = capacity * sizeof(T);
    const auto local_bytes = rank_ == 0 ? 2 * bytes : bytes;
    auto reservation = budget.ReserveBytes(local_bytes);
    auto peers = Buffer<T*>::CreateForOverwrite(budget.GetAllocator(), size_);
    if (CoordinateCount(!reservation || !peers, 0)) {
      return false;
    }

    MPI_Win window = MPI_WIN_NULL;
    void* address = nullptr;
    Call(MPI_Win_allocate_shared(as<MPI_Aint>(local_bytes), sizeof(T),
                                 MPI_INFO_NULL, communicator_,
                                 static_cast<void*>(&address), &window));
    const int* model = nullptr;
    int available = 0;
    Call(MPI_Win_get_attr(window, MPI_WIN_MODEL, static_cast<void*>(&model),
                          &available));
    bool compatible = available && *model == MPI_WIN_UNIFIED;
    auto peer = peers.Value().Span();
    for (int r = 0; compatible && r < size_; ++r) {
      MPI_Aint extent = 0;
      int displacement = 0;
      void* base = nullptr;
      Call(MPI_Win_shared_query(window, r, &extent, &displacement,
                                static_cast<void*>(&base)));
      compatible = base &&
                   reinterpret_cast<std::uintptr_t>(base) % alignof(T) == 0 &&
                   extent >= as<MPI_Aint>(r == 0 ? 2 * bytes : bytes);
      peer[r] = static_cast<T*>(base);
    }
    if (CoordinateCount(!compatible, 0)) {
      Call(MPI_Win_free(&window));
      return false;
    }
    auto* const local = static_cast<T*>(address);
    std::uninitialized_default_construct_n(local, local_bytes / sizeof(T));
    Call(MPI_Win_lock_all(0, window));
    const auto close = [&] {
      Call(MPI_Win_unlock_all(window));
      Call(MPI_Win_free(&window));
    };
    std::span<const T> previous;
    try {
      for (;;) {
        // Sum in place over rank zero's contribution. Its other half keeps
        // the previous result live until every producer has finished reading.
        auto* const total =
            previous.data() == peer[0] ? peer[0] + capacity : peer[0];
        const std::span<T> staging(rank_ == 0 ? total : local, capacity);
        std::optional<std::size_t> count;
        std::size_t width = 1;
        const auto error = LocalValidationError([&] {
          if constexpr (transformed) {
            if (const auto panel = produce(staging, previous)) {
              count = (*panel)[0];
              width = (*panel)[1];
              ArrayRequire(width && *count % width == 0,
                           ArrayErrorCode::kShape);
            }
          } else {
            count = produce(staging, previous);
          }
          ArrayRequire(!count || *count <= capacity, ArrayErrorCode::kShape);
        });
        // Publish staging and wait for all readers of the previous result.
        Call(MPI_Win_sync(window));
        MatchPreparedPanel<false, false, transformed>(
            count ? *count + 1 : 0, error, PanelGroups{}, 0, width);
        if (!count) {
          break;
        }
        if (*count == 0) {
          previous = {};
          continue;
        }
        const auto start = std::chrono::steady_clock::now();
        Call(MPI_Win_sync(window));
        const auto row_count = *count / width;
        const auto first = (row_count * rank_ / size_) * width;
        const auto last = (row_count * (rank_ + 1) / size_) * width;
        for (int r = 1; r < size_; ++r) {
          for (auto i = first; i < last; ++i) {
            total[i] += peer[r][i];
          }
        }
        ++stats_.messages;
        if constexpr (transformed) {
          stats_.communication_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            start)
                  .count();
          const auto transform_error = LocalValidationError([&] {
            if (first < last) {
              transform(std::span<T>(total + first, last - first), width);
            }
          });
          Call(MPI_Win_sync(window));
          Coordinate(transform_error);
        } else {
          Call(MPI_Win_sync(window));
          Call(MPI_Barrier(communicator_));
        }
        Call(MPI_Win_sync(window));
        previous = std::span<const T>(total, *count);
        if constexpr (!transformed) {
          stats_.communication_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            start)
                  .count();
        }
      }
    } catch (...) {
      close();
      throw;
    }
    close();
    return true;
#else
    (void)budget;
    (void)produce;
    (void)transform;
    return false;
#endif
  }
  // Only root supplies output. Exact root input/output alias is supported;
  // non-root input is preserved. Partial overlap is rejected before writes.
  template <MpiArrayScalar T, std::size_t extent = std::dynamic_extent,
            std::size_t output_extent = std::dynamic_extent>
  void ReduceSum(std::span<const T, extent> values,
                 std::span<T, output_extent> output, int root) const {
    ReduceSpan<T>(values, output, root, false, [] {});
  }
  template <MpiArrayScalar T>
  T Sum(T value) const {
    return Reduce(value, false);
  }
  // Scalar preparation is checked collectively before reducing its result.
  template <MpiArrayScalar T, class Prepare>
    requires std::is_invocable_r_v<T, Prepare>
  T Sum(Prepare&& prepare) const {
    return Reduce(T{}, false, std::forward<Prepare>(prepare));
  }
  template <class T>
  T Max(T value) const
    requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
  {
    return Reduce(value, true);
  }
  template <class T, class Prepare>
    requires((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
             std::is_invocable_r_v<T, Prepare>)
  T Max(Prepare&& prepare) const {
    return Reduce(T{}, true, std::forward<Prepare>(prepare));
  }
  // Collective, exact integer coordination for common transfer rounds. Counts
  // are never converted to floating point, including above 2^53.
  std::size_t MaxCount(std::size_t value) const {
    const auto maximum = Enter(Protocol::kMaxCount, {}, value);
    ArrayRequire(maximum <= kMaxAllocation, ArrayErrorCode::kOverflow);
    return as<std::size_t>(maximum);
  }
  std::size_t MinCount(std::size_t value) const {
    // Reverse valid counts so an invalid one still wins the collective.
    const auto reversed =
        Enter(Protocol::kMinCount, {},
              value <= kMaxAllocation ? kMaxAllocation - value : value);
    ArrayRequire(reversed <= kMaxAllocation, ArrayErrorCode::kOverflow);
    return kMaxAllocation - as<std::size_t>(reversed);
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
  template <MpiArrayScalar T, class Prepare = std::nullptr_t>
  T Reduce(T value, bool maximum, Prepare&& prepare = nullptr) const {
    constexpr bool prepared =
        !std::is_same_v<std::remove_cvref_t<Prepare>, std::nullptr_t>;
    Enter(maximum ? Protocol::kMax : Protocol::kSum,
          {ArrayMpiTypeTag<T>(), prepared});
    if constexpr (prepared) {
      ValidatePhase([&] { value = std::forward<Prepare>(prepare)(); });
    }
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
  template <MpiArrayScalar T, bool maximum = false, class Prepare>
  void ReduceSpan(std::span<const T> input, std::span<T> output, int root,
                  bool all, Prepare&& prepare) const {
    Enter(maximum ? Protocol::kMaxSpan
                  : (all ? Protocol::kSumSpan : Protocol::kReduceSum),
          {input.size(), ArrayMpiTypeTag<T>(), as<std::uint64_t>(root),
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
      std::forward<Prepare>(prepare)();
    });
    ReducePayload<T, false, false, maximum>(input, output, root);
  }

  template <MpiArrayScalar T, bool scheduled, class Produce>
  void RunNodeOwnedPreparedPanels(Produce& produce,
                                  std::span<const PanelScope> pages,
                                  std::size_t root_tiles) const {
    const auto run = [&]<bool grouped>(const PanelGroups& groups) {
      const auto step = [&](PanelScope scope, int& error) {
        std::optional<NodePreparedPanel<T>> panel;
        if (!error) {
          error = LocalValidationError([&] {
            panel = produce();
            if constexpr (scheduled) {
              ArrayRequire(panel && (panel->shared.empty() ==
                                     (scope == PanelScope::kNode)),
                           ArrayErrorCode::kShape);
            }
            if (panel) {
              ArrayRequire(policy_.transfer_bytes >= sizeof(T),
                           ArrayErrorCode::kWorkspace);
              const auto shared_bytes =
                  ArrayMultiply(panel->shared.size(), sizeof(T));
              const auto local_bytes =
                  ArrayMultiply(panel->local.size(), sizeof(T));
              ArrayRequire(
                  !ArrayRangesOverlap(panel->shared.data(), shared_bytes,
                                      panel->local.data(), local_bytes),
                  ArrayErrorCode::kAliasing);
            }
          });
        }
        error = MatchNodePreparedPanel(panel ? panel->local.size() + 1 : 0,
                                       error, groups);
        if (scope == PanelScope::kShared) {
          MatchPreparedPanel<false>(panel ? panel->shared.size() + 1 : 0, error,
                                    groups);
        }
        if (panel && !error) {
          if (scope == PanelScope::kShared) {
            ReducePayload<T, grouped>(panel->shared, panel->shared, -1,
                                      &groups);
          }
          ReducePayload<T, false, true>(panel->local, panel->local, -1,
                                        &groups);
        }
        return panel.has_value();
      };
      int error = 0;
      if constexpr (scheduled) {
        for (const auto scope : pages) {
          for (auto tile = 0UZ; tile < root_tiles; ++tile) {
            step(scope, error);
          }
        }
        if (!error) {
          error = LocalValidationError(
              [&] { ArrayRequire(!produce(), ArrayErrorCode::kShape); });
        }
        Coordinate(error);
      } else {
        while (step(PanelScope::kShared, error)) {
        }
      }
    };
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1 && max_node_size_ == 1) {
      run.template operator()<true>(PanelGroups{MPI_COMM_SELF, communicator_});
      return;
    }
    if (max_node_size_ > 1) {
      WithPanelGroups(-1, [&](const PanelGroups& groups) {
        if (size_ > max_node_size_) {
          run.template operator()<true>(groups);
        } else {
          run.template operator()<false>(groups);
        }
      });
      return;
    }
#endif
    run.template operator()<false>(PanelGroups{});
  }

  int MatchNodePreparedPanel(std::uint64_t length, int error,
                             const PanelGroups& groups) const {
#if defined(AUTOQC_USE_MPI)
    if (node_size_ > 1) {
      std::array<std::uint64_t, 3> bounds{length, ~length,
                                          as<std::uint64_t>(error)};
      const auto start = std::chrono::steady_clock::now();
      Call(MPI_Allreduce(MPI_IN_PLACE, bounds.data(),
                         static_cast<int>(bounds.size()), MPI_UINT64_T, MPI_MAX,
                         groups.node));
      ++stats_.protocol_calls;
      stats_.protocol_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
      if (!bounds[2] && bounds[0] != ~bounds[1]) {
        return static_cast<int>(ArrayErrorCode::kShape) + 1;
      }
      error = static_cast<int>(bounds[2]);
    }
#else
    (void)length;
    (void)groups;
#endif
    return error;
  }

  template <MpiArrayScalar T>
  void ValidateSparsePanelSpans(std::span<const T> values,
                                std::span<T> scratch) const {
    ArrayRequire(policy_.transfer_bytes >= sizeof(T),
                 ArrayErrorCode::kWorkspace);
    const auto bytes = ArrayMultiply(values.size(), sizeof(T));
    const auto scratch_bytes = ArrayMultiply(scratch.size(), sizeof(T));
    ArrayRequire(!ArrayRangesOverlap(values.data(), bytes, scratch.data(),
                                     scratch_bytes),
                 ArrayErrorCode::kAliasing);
  }

#if defined(AUTOQC_USE_MPI)
  template <MpiArrayScalar T>
  SparsePanelSupport PrepareSparsePayload(std::span<const T> values,
                                          std::span<T> scratch,
                                          bool local_sparse) const {
    using Real = decltype(std::real(T{}));
    const auto ranks = as<std::size_t>(size_);
    const auto limit =
        std::min({scratch.size() / (ranks + 1) / 2,
                  policy_.transfer_bytes / sizeof(T) / ranks / 2,
                  values.size() / ranks / 8,
                  as<std::size_t>(std::numeric_limits<int>::max()) / 2});
    if constexpr (std::numeric_limits<Real>::radix != 2) {
      local_sparse = false;
    }
    if constexpr (std::numeric_limits<Real>::digits <
                  std::numeric_limits<std::size_t>::digits) {
      local_sparse &= values.size() <=
                      (std::size_t{1} << std::numeric_limits<Real>::digits);
    }
    if (!local_sparse) {
      return {limit + 1, limit};
    }
    auto used = 0UZ;
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (values[i] != T{}) {
        if (used == limit) {
          return {limit + 1, limit};
        }
        // Transport indices exactly in the scalar type. Zero denotes padding.
        scratch[2 * used] = T(as<Real>(i + 1));
        scratch[2 * used + 1] = values[i];
        ++used;
      }
    }
    return {used, limit};
  }

  template <MpiArrayScalar T>
  bool SumSparsePayload(std::span<T> values, std::span<T> scratch,
                        SparsePanelSupport support, std::size_t count) const {
    if (count == 0) {
      return false;
    }
    if (count > support.limit) {
      ReducePayload<T>(values, values, -1);
      return true;
    }
    const auto ranks = as<std::size_t>(size_);
    const auto width = 2 * count, used = 2 * support.used;
    std::ranges::fill(scratch.subspan(used, width - used), T{});
    const auto received = scratch.subspan(width, width * ranks);
    const auto start = std::chrono::steady_clock::now();
    Call(MPI_Allgather(scratch.data(), static_cast<int>(width),
                       ArrayMpiType<T>(), received.data(),
                       static_cast<int>(width), ArrayMpiType<T>(),
                       communicator_));
    ++stats_.messages;
    const auto bytes = width * sizeof(T) * (ranks - 1);
    stats_.sent_bytes += bytes;
    stats_.received_bytes += bytes;
    stats_.communication_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::ranges::fill(values, T{});
    for (std::size_t i = 0; i < received.size(); i += 2) {
      const auto address = as<std::size_t>(std::real(received[i]));
      if (address) {
        values[address - 1] += received[i + 1];
      }
    }
    return true;
  }
#endif

  template <MpiArrayScalar T, bool node_grouped, class Produce>
  void RunRootPreparedPanels(int root, Produce& produce) const {
    Enter(node_grouped ? Protocol::kReduceNodeGroupedPreparedPanels
                       : Protocol::kReducePreparedPanels,
          {ArrayMpiTypeTag<T>(), policy_.transfer_bytes,
           as<std::uint64_t>(root)});
    ArrayRequire(0 <= root && root < size_, ArrayErrorCode::kBounds);
#if defined(AUTOQC_USE_MPI)
    if constexpr (node_grouped) {
      if (size_ > node_size_ && max_node_size_ > 1) {
        WithPanelGroups(root, [&](const PanelGroups& groups) {
          RunPreparedPanels<T, PreparedPanelTransport::kNodeReduce>(
              produce, groups, root);
        });
        return;
      }
    }
#endif
    RunPreparedPanels<T, PreparedPanelTransport::kFlat>(produce, PanelGroups{},
                                                        root);
  }

  template <MpiArrayScalar T, PreparedPanelTransport transport,
            bool partitioned = false, class Produce>
  void RunPreparedPanels(Produce& produce, const PanelGroups& groups,
                         int root = -1) const {
    constexpr bool node_sum = transport == PreparedPanelTransport::kNodeSum;
    for (;;) {
      std::optional<std::span<T>> panel;
      std::size_t shared_size = 0;
      const auto error = LocalValidationError([&] {
        if constexpr (partitioned) {
          if (const auto prepared = produce()) {
            panel = prepared->values;
            ArrayRequire(prepared->shared_count <= panel->size(),
                         ArrayErrorCode::kShape);
            shared_size =
                size_ > node_size_ ? prepared->shared_count : panel->size();
          }
        } else {
          panel = produce();
        }
        if (panel) {
          ArrayRequire(policy_.transfer_bytes >= sizeof(T),
                       ArrayErrorCode::kWorkspace);
          (void)ArrayMultiply(panel->size(), sizeof(T));
        }
      });
#if defined(AUTOQC_USE_MPI)
      if constexpr (partitioned && node_sum) {
        MatchGroupedPanel(panel ? shared_size + 1 : 0,
                          panel ? panel->size() + 1 : 0, error, groups);
      } else
#endif
      {
        MatchPreparedPanel<node_sum>(
            panel ? (partitioned ? shared_size : panel->size()) + 1 : 0, error,
            groups);
      }
      if (!panel) {
        return;
      }
      if constexpr (transport == PreparedPanelTransport::kNodeReduce) {
#if defined(AUTOQC_USE_MPI)
        ReducePreparedPanelOnNodes(*panel, groups, root);
#endif
      } else if constexpr (partitioned) {
        if constexpr (!node_sum) {
          *panel = panel->first(shared_size);
        }
        ReducePayload<T, node_sum>(*panel, *panel, -1, &groups, shared_size);
      } else {
        const auto output =
            root == -1 || root == rank_ ? *panel : std::span<T>{};
        ReducePayload<T, node_sum>(*panel, output, root, &groups);
      }
    }
  }

  template <MpiArrayScalar T, bool grouped = false, bool local_node = false,
            bool maximum = false>
  void ReducePayload(
      std::span<const T> input, std::span<T> output, int root,
      const PanelGroups* groups = nullptr,
      [[maybe_unused]] std::size_t shared_size = std::dynamic_extent) const {
#if defined(AUTOQC_USE_MPI)
    if ((local_node ? node_size_ : size_) > 1) {
      const auto start = std::chrono::steady_clock::now();
      if constexpr (grouped) {
        stats_.messages += SumQueuedOnNodes(
            output, *groups, std::min(output.size(), shared_size));
      } else {
        const auto type = ArrayMpiType<T>();
        const auto comm = local_node ? groups->node : communicator_;
        TransferChunks(
            input.size(), policy_.transfer_bytes / sizeof(T),
            !local_node && size_ > max_node_size_,
            [&](auto base, int count, auto, MPI_Request* request) {
              auto* destination =
                  output.empty() ? nullptr : output.data() + base;
              const void* source = input.data() + base;
              if (source == destination) {
                source = MPI_IN_PLACE;
              }
              if (root == -1) {
                const auto op = maximum ? MPI_MAX : MPI_SUM;
                return request ? MPI_Iallreduce(source, destination, count,
                                                type, op, comm, request)
                               : MPI_Allreduce(source, destination, count, type,
                                               op, comm);
              }
              return request ? MPI_Ireduce(source, destination, count, type,
                                           MPI_SUM, root, comm, request)
                             : MPI_Reduce(source, destination, count, type,
                                          MPI_SUM, root, comm);
            });
      }
      stats_.communication_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
      return;
    }
#else
    (void)root;
    (void)groups;
#endif
    if (input.data() != output.data()) {
      std::ranges::copy(input, output.begin());
    }
  }
  void ValidatePolicy() {
    // Local and split contexts inherit their parent's tighter ceiling.
    const auto limits = topology_.PerRank(node_size_);
    thread_limit_ = std::min(thread_limit_, limits.threads);
    memory_limit_ = std::min(memory_limit_, limits.memory_bytes);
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
    Coordinate(LocalValidationError(std::forward<F>(validate)));
  }
  template <bool grouped, bool sparse = false, bool match_width = false>
  std::size_t MatchPreparedPanel(std::uint64_t size, int error,
                                 const PanelGroups& groups,
                                 std::size_t used = 0,
                                 std::size_t width = 0) const {
    static_assert(!sparse || !match_width);
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      std::array<std::uint64_t, match_width ? 5
                                : sparse    ? 4
                                            : 3>
          match{as<std::uint64_t>(error), size, ~size};
      if constexpr (sparse) {
        match[3] = used;
      }
      if constexpr (match_width) {
        match[3] = width;
        match[4] = ~match[3];
      }
      const auto start = std::chrono::steady_clock::now();
      if constexpr (grouped) {
        ReduceOnNodes(match.data(), static_cast<int>(match.size()),
                      MPI_UINT64_T, MPI_MAX, groups);
      } else {
        Call(MPI_Allreduce(MPI_IN_PLACE, match.data(),
                           static_cast<int>(match.size()), MPI_UINT64_T,
                           MPI_MAX, communicator_));
      }
      ++stats_.protocol_calls;
      stats_.protocol_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
      error = static_cast<int>(match[0]);
      if (!error) {
        ArrayRequire(match[1] == ~match[2], ArrayErrorCode::kShape);
        if constexpr (match_width) {
          ArrayRequire(match[3] == ~match[4], ArrayErrorCode::kShape);
        }
        if constexpr (sparse) {
          used = as<std::size_t>(match[3]);
        }
      }
    }
#else
    (void)size;
    (void)groups;
    (void)width;
#endif
    if (error) {
      throw ArrayError(as<ArrayErrorCode>(error - 1));
    }
    return used;
  }
  template <class F>
  int LocalValidationError(F&& validate) const {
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
    return error;
  }
#if defined(AUTOQC_USE_MPI)
  std::size_t CoordinateCount(std::size_t count, int error) const {
    std::array<std::uint64_t, 2> record{as<std::uint64_t>(error), count};
    const auto start = std::chrono::steady_clock::now();
    Call(MPI_Allreduce(MPI_IN_PLACE, record.data(),
                       static_cast<int>(record.size()), MPI_UINT64_T, MPI_MAX,
                       communicator_));
    ++stats_.protocol_calls;
    stats_.protocol_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    if (record[0]) {
      throw ArrayError(as<ArrayErrorCode>(record[0] - 1));
    }
    return as<std::size_t>(record[1]);
  }
#endif
  template <class, std::size_t>
  friend class GlobalArrayDescriptor;

  std::uint64_t Enter(Protocol operation,
                      std::array<std::uint64_t, 4> metadata = {},
                      std::uint64_t maximum = 0) const {
    ArrayRequire(!validating_ && (!runtime_ || !runtime_->validating_),
                 ArrayErrorCode::kThread);
    CheckThread();
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      // Every operation must enter with the same MPI count and datatype.
      const auto code = as<std::uint64_t>(operation);
      std::array<std::uint64_t, 13> bounds{
          epoch_,       ~epoch_,      code,         ~code,       metadata[0],
          ~metadata[0], metadata[1],  ~metadata[1], metadata[2], ~metadata[2],
          metadata[3],  ~metadata[3], ~maximum};
      ReduceControl(bounds);
      ArrayRequire(bounds[0] == ~bounds[1] && bounds[2] == ~bounds[3]);
      ArrayRequire(epoch_ < std::numeric_limits<std::uint64_t>::max(),
                   ArrayErrorCode::kOverflow);
      ++epoch_;
      for (auto i = 4UZ; i < bounds.size() - 1; i += 2) {
        ArrayRequire(bounds[i] == ~bounds[i + 1]);
      }
      return ~bounds.back();
    }
#else
    (void)operation;
    (void)metadata;
#endif
    ArrayRequire(epoch_ < std::numeric_limits<std::uint64_t>::max(),
                 ArrayErrorCode::kOverflow);
    ++epoch_;
    return maximum;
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
      throw ArrayError(as<ArrayErrorCode>(error - 1));
    }
  }
  void Equal(std::span<const std::uint64_t> values) const {
#if defined(AUTOQC_USE_MPI)
    if (size_ > 1) {
      // Unsigned complement reverses order: min(~x) is ~max(x).
      std::array<std::uint64_t, 64> bounds{};
      for (std::size_t i = 0; i < values.size(); ++i) {
        bounds[2 * i] = values[i];
        bounds[2 * i + 1] = ~values[i];
      }
      ReduceControl(std::span(bounds).first(2 * values.size()));
      for (std::size_t i = 0; i < values.size(); ++i) {
        ArrayRequire(bounds[2 * i] == ~bounds[2 * i + 1]);
      }
    }
#else
    (void)values;
#endif
  }
#if defined(AUTOQC_USE_MPI)
  void ReduceControl(std::span<std::uint64_t> bounds) const {
    const auto start = std::chrono::steady_clock::now();
    Call(MPI_Allreduce(MPI_IN_PLACE, bounds.data(),
                       static_cast<int>(bounds.size()), MPI_UINT64_T, MPI_MIN,
                       communicator_));
    ++stats_.protocol_calls;
    stats_.protocol_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }
#endif
#if defined(AUTOQC_USE_MPI)
  template <class Work>
  void WithPanelGroups(int root, Work&& work) const {
    PanelGroups groups;
    // Put the requested output rank first in both groups.
    const auto key = rank_ == root ? -1 : rank_;
    Call(MPI_Comm_split_type(communicator_, MPI_COMM_TYPE_SHARED, key,
                             MPI_INFO_NULL, &groups.node));
    if (size_ > max_node_size_) {
      auto position = node_rank_;
      if (root >= 0) {
        Call(MPI_Comm_rank(groups.node, &position));
      }
      Call(MPI_Comm_split(communicator_, position == 0 ? 0 : MPI_UNDEFINED, key,
                          &groups.leaders));
    }
    const auto close = [&] {
      if (groups.leaders != MPI_COMM_NULL) {
        Call(MPI_Comm_free(&groups.leaders));
      }
      Call(MPI_Comm_free(&groups.node));
    };
    try {
      work(groups);
    } catch (...) {
      close();
      throw;
    }
    close();
  }

  template <MpiArrayScalar T>
  void ReducePreparedPanelOnNodes(std::span<T> input, const PanelGroups& groups,
                                  int root) const {
    const auto start = std::chrono::steady_clock::now();
    const bool leader = groups.leaders != MPI_COMM_NULL;
    const bool owns = rank_ == root;
    const auto type = ArrayMpiType<T>();
    const auto chunk = policy_.transfer_bytes / sizeof(T);
    for (std::size_t first = 0; first < input.size();) {
      const auto count = ArrayMpiCount(input.size() - first, chunk);
      auto* const slice = input.data() + first;
      if (node_size_ > 1) {
        Call(MPI_Reduce(leader ? MPI_IN_PLACE : slice, leader ? slice : nullptr,
                        count, type, MPI_SUM, 0, groups.node));
      }
      if (leader) {
        Call(MPI_Reduce(owns ? MPI_IN_PLACE : slice, owns ? slice : nullptr,
                        count, type, MPI_SUM, 0, groups.leaders));
      }
      ++stats_.messages;
      first += as<std::size_t>(count);
    }
    stats_.communication_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }

  void MatchGroupedPanel(std::uint64_t shared, std::uint64_t total, int error,
                         const PanelGroups& groups) const {
    std::array<std::uint64_t, 5> match{as<std::uint64_t>(error), shared,
                                       ~shared, total, ~total};
    const auto start = std::chrono::steady_clock::now();
    const bool leader = groups.leaders != MPI_COMM_NULL;
    Call(MPI_Reduce(
        leader ? MPI_IN_PLACE : match.data(), leader ? match.data() : nullptr,
        static_cast<int>(match.size()), MPI_UINT64_T, MPI_MAX, 0, groups.node));
    if (leader) {
      if (!match[0] && match[3] != ~match[4]) {
        match[0] = static_cast<int>(ArrayErrorCode::kShape) + 1;
      }
      Call(MPI_Allreduce(MPI_IN_PLACE, match.data(), 3, MPI_UINT64_T, MPI_MAX,
                         groups.leaders));
    }
    Call(MPI_Bcast(match.data(), 3, MPI_UINT64_T, 0, groups.node));
    ++stats_.protocol_calls;
    stats_.protocol_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    if (match[0]) {
      throw ArrayError(as<ArrayErrorCode>(match[0] - 1));
    }
    ArrayRequire(match[1] == ~match[2], ArrayErrorCode::kShape);
  }

  template <MpiArrayScalar T>
  std::size_t SumQueuedOnNodes(std::span<T> values, const PanelGroups& groups,
                               std::size_t shared_size) const {
    if (values.empty()) {
      return 0;
    }
    const auto type = ArrayMpiType<T>();
    const auto chunk =
        as<std::size_t>(ArrayMpiCount(policy_.transfer_bytes / sizeof(T)));
    // The shared count agrees across nodes, while the packet length may vary.
    if (shared_size <= chunk) {
      std::size_t slices = 0;
      for (auto first = 0UZ; first < values.size();) {
        const auto count = std::min(chunk, values.size() - first);
        ReduceOnNodes(values.data() + first, static_cast<int>(count), type,
                      MPI_SUM, groups,
                      first == 0 ? static_cast<int>(shared_size) : 0);
        first += count;
        ++slices;
      }
      return slices;
    }
    const bool leader = groups.leaders != MPI_COMM_NULL;
    std::array<MPI_Request, 4> requests;
    std::size_t messages = 0;
    for (std::size_t first = 0; first < values.size();) {
      const auto begin = first;
      std::size_t used = 0, queued = 0;
      // Each outstanding request holds a disjoint slice until the wait.
      while (first < values.size() && used < requests.size()) {
        const auto count = std::min(chunk, values.size() - first);
        auto* const slice = values.data() + first;
        Call(MPI_Reduce(leader ? MPI_IN_PLACE : slice, leader ? slice : nullptr,
                        static_cast<int>(count), type, MPI_SUM, 0,
                        groups.node));
        if (leader && first < shared_size) {
          const auto count_shared = std::min(count, shared_size - first);
          Call(MPI_Iallreduce(MPI_IN_PLACE, slice,
                              static_cast<int>(count_shared), type, MPI_SUM,
                              groups.leaders, &requests[queued++]));
        }
        first += count;
        ++used;
      }
      if (queued) {
        Call(MPI_Waitall(static_cast<int>(queued), requests.data(),
                         MPI_STATUSES_IGNORE));
      }
      for (auto offset = begin; offset < first;) {
        const auto count = std::min(chunk, first - offset);
        Call(MPI_Bcast(values.data() + offset, static_cast<int>(count), type, 0,
                       groups.node));
        offset += count;
      }
      messages += used;
    }
    return messages;
  }

  void ReduceOnNodes(void* values, int count, MPI_Datatype type, MPI_Op op,
                     const PanelGroups& groups, int shared_count = -1) const {
    const bool leader = groups.leaders != MPI_COMM_NULL;
    Call(MPI_Reduce(leader ? MPI_IN_PLACE : values, leader ? values : nullptr,
                    count, type, op, 0, groups.node));
    if (leader && shared_count != 0) {
      Call(MPI_Allreduce(MPI_IN_PLACE, values,
                         shared_count < 0 ? count : shared_count, type, op,
                         groups.leaders));
    }
    Call(MPI_Bcast(values, count, type, 0, groups.node));
  }

  void BindCommunicator() {
    int inter = 0;
    Call(MPI_Comm_test_inter(communicator_, &inter));
    ArrayRequire(!inter, ArrayErrorCode::kCommunication);
    Call(MPI_Comm_rank(communicator_, &rank_));
    Call(MPI_Comm_size(communicator_, &size_));
    Equal(std::array<std::uint64_t, 3>{
        as<std::uint64_t>(topology_.max_ranks_per_node),
        as<std::uint64_t>(topology_.node_threads),
        topology_.node_memory_bytes});
    if (size_ > 1) {
      MPI_Comm node = MPI_COMM_NULL;
      Call(MPI_Comm_split_type(communicator_, MPI_COMM_TYPE_SHARED, rank_,
                               MPI_INFO_NULL, &node));
      Call(MPI_Comm_rank(node, &node_rank_));
      Call(MPI_Comm_size(node, &node_size_));
      node_leader_ = rank_;
      Call(MPI_Bcast(&node_leader_, 1, MPI_INT, 0, node));
      Call(MPI_Comm_free(&node));
    }
    const auto error = node_size_ <= topology_.max_ranks_per_node
                           ? 0
                           : static_cast<int>(ArrayErrorCode::kTopology) + 1;
    if (size_ > 1) {
      max_node_size_ = static_cast<int>(CoordinateCount(node_size_, error));
    } else {
      Coordinate(error);
    }
  }
  // Keep the configured per-message bound. Each in-flight slice must
  // retain disjoint payload and any MPI count/displacement arrays.
  template <class Submit>
  void TransferChunks(std::size_t size, std::size_t limit, bool overlap,
                      Submit&& submit) const {
    std::array<MPI_Request, kMPIQueuedSlices> requests;
    const bool pipeline = overlap && size > limit;
    auto pending = 0UZ;
    for (auto first = 0UZ; first < size;) {
      const auto count = ArrayMpiCount(size - first, limit);
      Call(submit(first, count, pending,
                  pipeline ? &requests[pending] : nullptr));
      ++stats_.messages;
      first += as<std::size_t>(count);
      if (pipeline && (++pending == requests.size() || first == size)) {
        Call(MPI_Waitall(as<int>(pending), requests.data(),
                         MPI_STATUSES_IGNORE));
        pending = 0;
      }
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
  int max_node_size_ = 1, node_leader_ = 0;
  int thread_limit_ = std::numeric_limits<int>::max();
  std::size_t memory_limit_ = kMaxAllocation;
  bool active_ = true, executing_ = false, owns_communicator_ = false;
  mutable ExecutionStats stats_;
#if defined(AUTOQC_USE_MPI)
  MPI_Comm communicator_ = MPI_COMM_NULL;
#endif
};

#if defined(AUTOQC_USE_MPI)
// Bounded, synchronous completion of a sparse owner exchange. Every sender
// keeps its packet until the receiver matches it, including during finishing.
template <MpiArrayScalar T>
class MpiPanelExchange {
 public:
  using Key = std::array<std::uint64_t, 2>;

  explicit MpiPanelExchange(const ExecutionContext& context)
      : context_(context) {
    requests_.fill(MPI_REQUEST_NULL);
  }
  MpiPanelExchange(const MpiPanelExchange&) = delete;
  MpiPanelExchange& operator=(const MpiPanelExchange&) = delete;
  ~MpiPanelExchange() {
    if (comm_ != MPI_COMM_NULL) {
      try {
        context_.CheckThread();
        context_.CheckTransport(MPI_Comm_free(&comm_));
      } catch (...) {
        context_.Abort();
      }
    }
  }

  bool ReadyFor(const ExecutionContext& context) const noexcept {
    return &context_ == &context && comm_ != MPI_COMM_NULL;
  }

  bool Prepare(Allocator allocator, std::size_t elements, std::size_t limit) {
    context_.CheckThread();
    capacity_ = static_cast<int>(std::min(elements, (64UZ << 10) / sizeof(T)));
    int header_bytes = 0, data_bytes = 0;
    auto comm = context_.Communicator();
    context_.CheckTransport(
        MPI_Pack_size(4, MPI_UINT64_T, comm, &header_bytes));
    context_.CheckTransport(
        MPI_Pack_size(capacity_, ArrayMpiType<T>(), comm, &data_bytes));
    slot_bytes_ = ArraySizeAdd(header_bytes, data_bytes);
    const auto packet_bytes = ArrayMultiply(kSlots + 1, slot_bytes_);
    bool ready = false;
    if (capacity_ &&
        ArraySizeAdd(packet_bytes, ArrayMultiply(capacity_, sizeof(T))) <=
            limit) {
      auto packets =
          Buffer<std::byte>::CreateForOverwrite(allocator, packet_bytes);
      auto inbound = Buffer<T>::CreateForOverwrite(allocator, capacity_);
      if (packets && inbound) {
        packets_ = std::move(packets).Value();
        inbound_ = std::move(inbound).Value();
        ready = true;
      }
    }
    if (context_.MaxCount(!ready)) {
      return false;
    }
    context_.CheckTransport(MPI_Comm_dup(comm, &comm_));
    return true;
  }

  template <class Receive>
  void Send(int owner, const Key& key, std::span<const T> values,
            const Receive& receive, std::size_t first = 0) {
    ArraySizeAdd(first, values.size());
    for (std::size_t offset = 0; offset < values.size();) {
      std::size_t slot = 0;
      for (; slot < kSlots; ++slot) {
        if (Complete(requests_[slot])) {
          break;
        }
      }
      if (slot == kSlots) {
        Progress(receive);
        continue;
      }
      auto packet = Packet(slot);
      auto count = ArrayMpiCount(values.size() - offset, capacity_);
      const std::array<std::uint64_t, 4> header{key[0], key[1], first + offset,
                                                as<std::uint64_t>(count)};
      int position = 0;
      context_.CheckTransport(MPI_Pack(header.data(), header.size(),
                                       MPI_UINT64_T, packet.data(),
                                       packet.size(), &position, comm_));
      context_.CheckTransport(MPI_Pack(values.data() + offset, count,
                                       ArrayMpiType<T>(), packet.data(),
                                       packet.size(), &position, comm_));
      context_.CheckTransport(MPI_Issend(packet.data(), position, MPI_PACKED,
                                         owner, 0, comm_, &requests_[slot]));
      offset += count;
    }
  }

  template <class Receive>
  void Finish(const Receive& receive) {
    for (auto& request : requests_) {
      while (!Complete(request)) {
        Progress(receive);
      }
    }
    MPI_Request joined = MPI_REQUEST_NULL;
    context_.CheckTransport(MPI_Ibarrier(comm_, &joined));
    while (!Complete(joined)) {
      Progress(receive);
    }
  }

 private:
  static constexpr std::size_t kSlots = 4;
  bool Complete(MPI_Request& request) const {
    if (request == MPI_REQUEST_NULL) {
      return true;
    }
    int complete = 0;
    context_.CheckTransport(MPI_Test(&request, &complete, MPI_STATUS_IGNORE));
    return complete != 0;
  }
  std::span<std::byte> Packet(std::size_t slot) {
    return packets_.Span().subspan(slot * slot_bytes_, slot_bytes_);
  }
  template <class Receive>
  void Progress(const Receive& receive) {
    MPI_Status source;
    int available = 0;
    context_.CheckTransport(
        MPI_Iprobe(MPI_ANY_SOURCE, 0, comm_, &available, &source));
    if (!available) {
      return;
    }
    auto packet = Packet(kSlots);
    int length = 0;
    context_.CheckTransport(MPI_Get_count(&source, MPI_PACKED, &length));
    context_.CheckTransport(MPI_Recv(packet.data(), packet.size(), MPI_PACKED,
                                     source.MPI_SOURCE, 0, comm_,
                                     MPI_STATUS_IGNORE));
    std::array<std::uint64_t, 4> header{};
    int position = 0;
    context_.CheckTransport(MPI_Unpack(packet.data(), length, &position,
                                       header.data(), header.size(),
                                       MPI_UINT64_T, comm_));
    if (!header[3] || header[3] > as<std::uint64_t>(capacity_)) {
      context_.Abort();
    }
    const auto count = static_cast<int>(header[3]);
    context_.CheckTransport(MPI_Unpack(packet.data(), length, &position,
                                       inbound_.Data(), count,
                                       ArrayMpiType<T>(), comm_));
    try {
      ArrayRequire(position == length, ArrayErrorCode::kCommunication);
      receive(Key{header[0], header[1]}, header[2],
              inbound_.Span().first(count));
    } catch (...) {
      context_.Abort();
    }
  }

  const ExecutionContext& context_;
  MPI_Comm comm_ = MPI_COMM_NULL;
  std::array<MPI_Request, kSlots> requests_{};
  Buffer<std::byte> packets_;
  Buffer<T> inbound_;
  std::size_t slot_bytes_ = 0;
  int capacity_ = 0;
};
#endif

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
