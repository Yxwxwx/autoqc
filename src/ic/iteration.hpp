#ifndef AUTOQC_IC_ITERATION_HPP
#define AUTOQC_IC_ITERATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ci/rdm_layout.hpp"
#include "ic/driver.hpp"
#include "ic/equations.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"

namespace autoqc {

enum class ICStorage : std::uint8_t { kAuto, kInCore, kOutOfCore };

struct ICIterationOptions {
  ICStorage storage = ICStorage::kAuto;
  RDMLayoutPolicy rdm_layout = RDMLayoutPolicy::kAuto;
  ICTimeReversalPolicy time_reversal = ICTimeReversalPolicy::kAuto;
  bool use_symmetry = true;
  bool use_canonical_outputs = true;
  std::size_t operand_cache_bytes = 0;
  std::size_t memory_budget_bytes = 0;
  std::string_view scratch_dir;

  template <LapackScalar T>
  ICPrepareFlags<> Preparation(std::size_t active) const {
    ArrayRequire(storage <= ICStorage::kOutOfCore &&
                     time_reversal <= ICTimeReversalPolicy::kForce,
                 ArrayErrorCode::kLayout);
    return {.rdm_layout = ICResolveRDMLayout<T>(rdm_layout, active),
            .operand_cache_bytes = operand_cache_bytes,
            .use_canonical_outputs = use_canonical_outputs,
            .use_symmetry_blocking = use_symmetry,
            .time_reversal = time_reversal};
  }
};

struct ICIterationMemory {
  bool stream_active_matrices = false;
  std::size_t integral_bytes = 0, class_bytes = 0, pair_bytes = 0,
              eigh_bytes = 0;
  std::size_t planned_bytes = 0, limit = 0, peak_bytes = 0;
  std::size_t retained_basis_bytes = 0, solver_live_bytes = 0;
  // The outer molecular build may own transformed integrals and the CAS
  // reference concurrently with the low-level solve.
  std::size_t input_live_bytes = 0, input_peak_bytes = 0;
  std::size_t tuple_bytes = 0;
};

inline std::size_t ICIterationLimit(const ICIterationOptions& options,
                                    const ExecutionContext* context,
                                    std::size_t available = kMaxAllocation) {
  if (context && context->MemoryLimit()) {
    available = std::min(available, context->MemoryLimit());
  }
  return options.memory_budget_bytes
             ? std::min(available, options.memory_budget_bytes)
             : available;
}

// The solver's long-vector operations run between the parallel Wick phases.
// Only a thread-local BLAS override may borrow the outer team here.
inline SolverExecutionPolicy ICSolverPolicy(const ExecutionContext* context,
                                            std::size_t length) {
  if (!context) {
    const auto blas = ConfiguredBlasCapabilities();
    return {
        blas.local_thread_override ? DefaultThreadLimit() : blas.fixed_threads,
        blas};
  }
  const auto& policy = context->Policy();
  const auto team = ThreadingFor(policy);
  const auto threads =
      policy.blas.local_thread_override &&
              length / as<std::size_t>(context->Size()) >= 65536
          ? std::max(team.blas_threads, team.outer_threads)
          : team.blas_threads;
  return {threads, policy.blas};
}

// A dense metric belongs to one rank. Its LAPACK solve and congruences
// run between outer teams, including when other ranks own different blocks.
inline int ICMetricBlasThreads(const ExecutionContext* context, std::size_t n) {
  if (!context || n <= 256 || !context->Policy().blas.local_thread_override) {
    return 0;
  }
  const auto& policy = context->Policy();
  const auto team = ThreadingFor(policy);
  return SolverThreads(
      {std::max(team.outer_threads, team.blas_threads), policy.blas});
}

// Local contiguous chunks only. A worker owns all components of a tuple.
template <class F>
void ICForRows(ExecutionContext* context, std::size_t rows,
               std::size_t elements, F&& work) {
  if (!rows) {
    return;
  }
  const auto lanes =
      context && elements >= 65536
          ? std::min(rows, as<std::size_t>(
                               ThreadingFor(context->Policy()).outer_threads))
          : 1UZ;
  if (lanes == 1) {
    work(0UZ, rows);
    return;
  }
  context->ForEach(lanes, [&](auto lane, WorkerContext) {
    const auto begin = PartitionOffset(rows, lanes, lane);
    work(begin, PartitionOffset(rows, lanes, lane + 1) - begin);
  });
}

inline std::pair<std::size_t, std::size_t> ICOwnedRange(
    std::size_t n, const ExecutionContext* context) {
  if (!context || context->Size() == 1) {
    return {0, n};
  }
  const auto ranks = as<std::size_t>(context->Size()),
             rank = as<std::size_t>(context->Rank());
  const auto base = n / ranks, extra = n % ranks,
             first = rank * base + std::min(rank, extra);
  return {first, first + base + as<std::size_t>(rank < extra)};
}

template <LapackScalar T>
constexpr ICIterationMemory ICIterationPreflight(
    ICSpaceDimensions dims, std::size_t states, ICIntegralDemand demand,
    ICRDMStorageLayout layout, std::size_t limit,
    ICStorage storage = ICStorage::kAuto,
    std::span<const std::size_t> largest_blocks = {},
    std::size_t lapack_bytes = 0, std::size_t wick_worker_bytes = 0,
    bool prepaid_frame = false) {
  const auto classes =
      ICPlanClasses<T>(dims, states, ICClassSelection::kAll, largest_blocks);
  ICIterationMemory result{.limit = limit};
  const auto largest = ArrayMultiply(classes.largest, classes.largest);
  result.pair_bytes = ICRDMPairBytes<T>(
      dims.n_active, ICDyallRDMRank(ICClassSelection::kAll), layout);
  result.integral_bytes =
      prepaid_frame ? 0UZ : ICPlanIntegrals<T>(dims, demand).Bytes();
  result.tuple_bytes = ArrayMultiply(classes.tuples, sizeof(ICExternalTuple));
  result.eigh_bytes =
      std::max(ICMetricSpace<T>::PeakBytes(classes.largest),
               ArraySizeAdd(ArrayMultiply(ArrayMultiply(2, largest), sizeof(T)),
                            lapack_bytes));
  const auto workspace = [&](bool disk, std::size_t worker = 0) {
    return ModuleMemoryPlan<8>::Prepare(
               {ModuleMemorySlot::For<std::byte>(result.integral_bytes, 0, 3,
                                                 MemoryPurpose::kPersistent),
                ModuleMemorySlot::For<std::byte>(result.tuple_bytes, 1, 3,
                                                 MemoryPurpose::kPhase),
                ModuleMemorySlot::For<T>(classes.sources, 1, 3,
                                         MemoryPurpose::kPhase),
                ModuleMemorySlot::For<T>(disk ? 0 : classes.matrices, 1, 3,
                                         MemoryPurpose::kPhase),
                ModuleMemorySlot::For<T>(
                    disk ? ArrayMultiply(2, classes.tile) : 0, 1, 3,
                    MemoryPurpose::kWorker),
                ModuleMemorySlot::For<std::byte>(
                    ArraySizeAdd(result.pair_bytes, worker), 1, 2,
                    MemoryPurpose::kWorker),
                ModuleMemorySlot::For<T>(disk ? ArrayMultiply(2, largest) : 0,
                                         2, 3, MemoryPurpose::kPhase),
                ModuleMemorySlot::For<std::byte>(result.eigh_bytes, 2, 3,
                                                 MemoryPurpose::kPhase)})
        .Bytes();
  };
  result.stream_active_matrices =
      storage == ICStorage::kOutOfCore ||
      (storage == ICStorage::kAuto && workspace(false) > limit);
#if defined(AUTOQC_USE_HDF5)
  // Use the pair-worker estimate for placement only. Its upper bound must
  // never prevent a resident solve or reject a feasible streamed calculation.
  if (storage == ICStorage::kAuto && !result.stream_active_matrices &&
      wick_worker_bytes && workspace(false, wick_worker_bytes) > limit &&
      workspace(true) < workspace(false)) {
    result.stream_active_matrices = true;
  }
#else
  (void)wick_worker_bytes;
#endif
  result.class_bytes = ArrayMultiply(
      ArraySizeAdd(classes.sources,
                   result.stream_active_matrices
                       ? ArraySizeAdd(ArrayMultiply(2, largest),
                                      ArrayMultiply(2, classes.tile))
                       : classes.matrices),
      sizeof(T));
  result.planned_bytes = workspace(result.stream_active_matrices);
  ArrayRequire(result.planned_bytes <= limit, ArrayErrorCode::kWorkspace);
  return result;
}

// The actual symmetry block sizes become known after preparing the orbitals.
template <LapackScalar T>
void ICCheckIterationInputs(ICSpaceDimensions dims, std::size_t states,
                            ICIntegralDemand demand,
                            const ICIterationOptions& options,
                            std::size_t limit, bool prepaid_frame = false) {
  constexpr std::array<std::size_t, ICClassCount<T>()> pending{};
  (void)ICIterationPreflight<T>(
      dims, states, demand,
      ICResolveRDMLayout<T>(options.rdm_layout, dims.n_active), limit,
      options.storage, pending, 0, 0, prepaid_frame);
}

inline std::size_t ICRDMCacheBudget(const ICIterationMemory& memory,
                                    ICStorage storage, std::size_t available) {
  if (storage != ICStorage::kAuto) {
    return available;
  }
  const auto staging =
      ArraySizeAdd(memory.pair_bytes, 2 * sizeof(std::complex<double>));
  return std::min(available,
                  std::max(staging, memory.limit - memory.planned_bytes));
}

struct ICIterationProfile {
  ICPrepareProfile preparation;
  ICIterationMemory memory;
  ICNativeRDMProfile native_rdm{};
  std::size_t eri_packed_bytes = 0, eri_read_bytes = 0, eri_written_bytes = 0;
  std::size_t local_rdm_pairs = 0, resident_rdm_bytes = 0;
  std::size_t rdm_read_bytes = 0, rdm_written_bytes = 0;
  std::size_t operator_applications = 0, wick_plan_builds = 0;
  double ao2mo_seconds = 0, reference_seconds = 0, orbital_seconds = 0,
         basis_seconds = 0, solver_seconds = 0;
  double operator_seconds = 0, wick_binding_seconds = 0,
         wick_action_seconds = 0;
  std::size_t history_read_bytes = 0, history_written_bytes = 0;
  std::size_t history_workspace_bytes = 0;
  std::size_t class_read_bytes = 0, class_written_bytes = 0;
  std::size_t root_read_bytes = 0, root_written_bytes = 0;
  std::size_t local_solver_elements = 0, global_solver_elements = 0;
};

#if defined(AUTOQC_USE_HDF5)
// Rank-local datasets use a local child context even when a peer is inside a
// solver collective. The session outlives every open file and dataset.
class ICIterationScratch {
 public:
  ICIterationScratch(ExecutionContext* parent, Allocator allocator,
                     std::string_view directory)
      : local_(parent ? parent->Local()
                      : ExecutionContext(runtime_.emplace(
                            RuntimeOptions{.use_mpi = false}))),
        session_(local_, allocator, Root(directory), "ic", "iteration",
                 {.scope = StorageScope::kRankLocal,
                  .retention = ScratchRetention::kDelete,
                  .max_files = 1}) {}
  ICIterationScratch(const ICIterationScratch&) = delete;
  ICIterationScratch& operator=(const ICIterationScratch&) = delete;
  ~ICIterationScratch() {
    if (!session_.Stats().finished) {
      try {
        session_.Finish(false);
      } catch (...) {
        return;  // Normal completion propagates close errors from Finish().
      }
    }
  }
  ScratchSession& Session() {
    return session_;
  }

 private:
  static std::string_view Root(std::string_view directory) {
    if (!directory.empty()) {
      return directory;
    }
    const char* tmp = std::getenv("TMPDIR");
    return tmp && *tmp ? tmp : "/tmp";
  }
  std::optional<Runtime> runtime_;
  ExecutionContext local_;
  ScratchSession session_;
};

template <LapackScalar T>
class ICIterationRows {
 public:
  ICIterationRows(ExecutionContext* context, Allocator allocator,
                  std::string_view directory, std::size_t rows,
                  std::size_t width, std::size_t io_bytes)
      : scratch_(context, allocator, directory),
        io_(allocator, io_bytes),
        file_(scratch_.Session().Open(scratch_.Session().Register("rows"),
                                      HdfFileMode::kCreateExclusive, 1,
                                      {.chunk_bytes = 4096,
                                       .metadata_bytes = 64UZ << 10,
                                       .sieve_bytes = 4096})),
        rows_(file_.template Create<T, 2>("values", {.shape = {rows, width}})) {
  }

  void Write(std::size_t row, std::size_t offset, std::span<const T> data) {
    if (!data.empty()) {
      rows_.WriteBlock({row, offset},
                       NDArray<const T, 2>(data, {1, data.size()}), io_);
    }
  }
  void Read(std::size_t row, std::size_t offset, std::span<T> data) {
    if (!data.empty()) {
      rows_.ReadBlockInto({row, offset}, NDArray<T, 2>(data, {1, data.size()}),
                          io_);
    }
  }
  const IOStats& Stats() const {
    return io_.Stats();
  }
  void Finish() {
    rows_.Close();
    file_.Close();
    scratch_.Session().Finish(true);
  }

 private:
  ICIterationScratch scratch_;
  IOPlan<T, 2> io_;
  ScratchFile file_;
  HdfDataset<T, 2> rows_;
};
#endif

// Equal-width rows for retained root columns. Reads borrow the resident
// payload or fill the supplied slab when the bank is on disk.
template <LapackScalar T>
class ICIterationBank {
 public:
  ICIterationBank(std::size_t rows, std::size_t width,
                  const ICIterationOptions& options, ExecutionContext* context,
                  Allocator allocator, std::size_t limit)
      : width_(width) {
    const auto elements = ArrayMultiply(rows, width);
    const auto bytes = ArrayMultiply(elements, sizeof(T));
    if (!elements ||
        (options.storage != ICStorage::kOutOfCore && bytes <= limit)) {
      values_ = AllocateSolverBuffer<T>(allocator, elements);
      return;
    }
    ArrayRequire(options.storage != ICStorage::kInCore,
                 ArrayErrorCode::kWorkspace);
#if defined(AUTOQC_USE_HDF5)
    disk_.emplace(
        context, allocator, options.scratch_dir, rows, width,
        std::min({limit, 64UZ << 10,
                  ArrayMultiply(bytes, kStorageComplex<T> ? 2UZ : 1UZ)}));
#else
    (void)context;
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  void Write(std::size_t row, std::size_t offset, std::span<const T> values) {
#if defined(AUTOQC_USE_HDF5)
    if (disk_) {
      disk_->Write(row, offset, values);
      return;
    }
#endif
    std::ranges::copy(
        values,
        values_.Span().subspan(row * width_ + offset, values.size()).begin());
  }
  std::span<const T> Read(std::size_t row, std::size_t offset,
                          std::span<T> scratch) {
#if defined(AUTOQC_USE_HDF5)
    if (disk_) {
      disk_->Read(row, offset, scratch);
      return scratch;
    }
#endif
    return values_.Span().subspan(row * width_ + offset, scratch.size());
  }
  void Finish([[maybe_unused]] ICIterationProfile& profile) {
#if defined(AUTOQC_USE_HDF5)
    if (disk_) {
      profile.root_read_bytes += disk_->Stats().read_bytes;
      profile.root_written_bytes += disk_->Stats().written_bytes;
      disk_->Finish();
    }
#endif
  }

 private:
  std::size_t width_;
  Buffer<T> values_;
#if defined(AUTOQC_USE_HDF5)
  std::optional<ICIterationRows<T>> disk_;
#endif
};

// Solver banks occupy only the local GA tile. The physical Wick action
// currently consumes a full trial and returns a reduced full sigma.
template <LapackScalar T>
class ICDistributedCoordinates {
 public:
  ICDistributedCoordinates(ExecutionContext& context, Allocator allocator,
                           std::size_t n)
      : layout_(GlobalArray<T, 1>::Layout(
            context, allocator,
            {.shape = {n},
             .tile_shape = {std::max(
                 1UZ, n / as<std::size_t>(context.Size()) +
                          as<std::size_t>(n % as<std::size_t>(context.Size()) !=
                                          0))},
             .distribution = GlobalArrayDistribution::kBlock})) {
    if (layout_.LocalTileCount()) {
      const auto tile = layout_.LocalTileId(0);
      offset_ = layout_.Descriptor().TileOrigin(tile)[0];
      length_ = layout_.Descriptor().TileShape(tile)[0];
    }
    CollectivePhase(context, [&] {
      trial_ = AllocateSolverBuffer<T>(allocator, n);
      image_ = AllocateSolverBuffer<T>(allocator, n);
    });
    if (context.Size() > 1 &&
        (ArrayMultiply(n, sizeof(T)) >= context.Policy().transfer_bytes ||
         context.Size() > context.MaxNodeSize())) {
      const auto ranks = as<std::size_t>(context.Size());
      auto owners = Buffer<std::uint64_t>::Create(
          allocator, ArrayMultiply(ranks, Panel::kMetadataWords));
      auto layout = Buffer<int>::Create(
          allocator, ArrayMultiply(ranks, Panel::kLayoutWords));
      if (!context.MaxCount(!owners || !layout)) {
        ownership_ = std::move(owners).Value();
        counts_ = std::move(layout).Value();
      }
    }
  }
  auto Space() const {
    return GlobalArraySolverSpace<T>::Prepare(layout_.Descriptor().Context(),
                                              layout_.Handle());
  }
  std::size_t Offset() const {
    return offset_;
  }
  void Collect(std::span<const T> local, std::span<T> full) {
    const auto& desc = layout_.Descriptor();
    ArrayRequire(local.size() == length_ && full.size() == desc.Shape()[0],
                 ArrayErrorCode::kShape);
    if (!local.empty() && local.data() != full.data() + offset_) {
      std::ranges::copy(local, full.subspan(offset_).begin());
    }
    if (ownership_.Size()) {
      bool sent = false;
      if (desc.Context().template TryGatherOwnedPreparedPanels<T>(
              ownership_.Span(), counts_.Span(), [&]() -> std::optional<Panel> {
                if (std::exchange(sent, true)) {
                  return std::nullopt;
                }
                return Panel{full, length_ ? offset_ : full.size(), length_};
              })) {
        return;
      }
    }
    for (std::size_t tile = 0; tile < layout_.TileCount(); ++tile) {
      desc.Context().Broadcast(
          full.subspan(desc.TileOrigin(tile)[0], desc.TileShape(tile)[0]),
          layout_.Owner(tile));
    }
  }
  template <class F>
  void Apply(F&& f, std::span<const T> input, std::span<T> output) {
    Collect(input, trial_.Span());
    f(trial_.Span(), image_.Span());
    std::ranges::copy(image_.Span().subspan(offset_, output.size()),
                      output.begin());
  }

  // f returns a rank contribution. Only the owner needs each finished tile.
  template <class F>
  void ApplyAdditive(F&& f, std::span<const T> input, std::span<T> output) {
    Collect(input, trial_.Span());
    f(trial_.Span(), image_.Span());
    const auto& desc = layout_.Descriptor();
    auto& context = desc.Context();
    const std::span<const T> image = image_.Span();
    for (auto tile = 0UZ; tile < layout_.TileCount(); ++tile) {
      const auto owner = layout_.Owner(tile);
      const auto part =
          image.subspan(desc.TileOrigin(tile)[0], desc.TileShape(tile)[0]);
      context.ReduceSum(part, owner == context.Rank() ? output : std::span<T>{},
                        owner);
    }
  }

 private:
  using Panel = OwnerPreparedPanel<T>;
  Buffer<std::uint64_t> ownership_;
  Buffer<int> counts_;
  GlobalArray<T, 1> layout_;
  Buffer<T> trial_, image_;
  std::size_t offset_ = 0, length_ = 0;
};

template <LapackScalar T, class F>
decltype(auto) ICWithSolverSpace([[maybe_unused]] ExecutionContext* context,
                                 [[maybe_unused]] Allocator allocator,
                                 std::size_t n, F&& solve) {
#if defined(AUTOQC_USE_MPI)
  if (context && context->Size() > 1) {
    ICDistributedCoordinates<T> coords(*context, allocator, n);
    return solve(coords.Space(), &coords);
  }
#endif
  return solve(NDArraySpace<T>(n),
               static_cast<ICDistributedCoordinates<T>*>(nullptr));
}

// Each locally owned unordered transition is produced by ICPrepareBundle.
// A disk read supplies both directed Wick actions, with independent amplitudes.
template <LapackScalar T>
class ICTransitionStore {
 public:
  ICTransitionStore(const ICReference<T>& ref, std::size_t active,
                    std::size_t degree, ICRDMStorageLayout layout,
                    const ICIterationOptions& options, std::size_t cache_budget,
                    Allocator allocator, ExecutionContext* context)
      : allocator_(allocator),
        worker_allocator_(allocator),
        pmr_(allocator),
        indices_(AllocateSolverBuffer<std::size_t>(
            allocator, PairCount(ref.n_states, PairKind::kSymmetric))),
        entries_(&pmr_),
        states_(ref.n_states),
        active_(active),
        degree_(degree),
        layout_(layout),
        options_(options),
        budget_(cache_budget),
        context_(context),
        counts_(ICRDMElements<T>(active, degree, layout)) {
    if (options.use_symmetry && ref.has_state_symmetry &&
        ref.state_irreps.Size() == ref.n_states) {
      irreps_ = ref.state_irreps.Span();
    }
    std::ranges::fill(indices_.Span(), kMaxAllocation);
  }

  bool HasLocalPairs() const {
    return !entries_.empty() || borrowed_.has_value();
  }
  bool HasStateSymmetry() const {
    return !irreps_.empty();
  }
  std::uint8_t Sector(const ICSymmetryInfo& sym, std::size_t b,
                      std::size_t k) const {
    return irreps_.empty() || !sym.IsNontrivial()
               ? 0
               : sym.Multiply(irreps_[b], sym.Dual(irreps_[k]));
  }
  bool PrepareClasses(const ICPrepareFlags<>& flags,
                      [[maybe_unused]] const ICPreparedBundle<T>& bundle,
                      [[maybe_unused]] ICSpaceDimensions dims) {
    if (!flags.need_metric || flags.dyall_diagonal_only) {
      return false;
    }
    std::size_t largest = 0;
    for (std::size_t c = 0; c < ICClassCount<T>(); ++c) {
      const auto d = ICClassActiveDim<T>(c, active_);
      const auto tile = ArrayMultiply(d, d);
      largest = std::max(largest, tile);
      class_offsets_[c + 1] =
          ArraySizeAdd(class_offsets_[c],
                       ArrayMultiply(tile, ArrayMultiply(states_, states_)));
    }
    const auto length =
        ArrayMultiply(flags.need_active_fock || flags.need_dyall ? 2UZ : 1UZ,
                      class_offsets_.back());
    if (!length || (!flags.stream_active_matrices &&
                    options_.storage != ICStorage::kOutOfCore)) {
      return false;
    }
    ArrayRequire(options_.storage != ICStorage::kInCore,
                 ArrayErrorCode::kWorkspace);
#if defined(AUTOQC_USE_HDF5)
    if (flags.use_symmetry_blocking && bundle.has_state_symmetry) {
      for (std::size_t c = 0; c < ICClassCount<T>(); ++c) {
        const auto d = ICClassActiveDim<T>(c, active_);
        auto active = AllocateSolverBuffer<std::uint8_t>(allocator_, d);
        ICActiveOperatorIrrepsInto<T>(c, bundle.symmetry.ActiveIrreps(dims),
                                      bundle.symmetry, active.Span());
        auto& sectors = class_sectors_[c];
        sectors = AllocateSolverBuffer<std::uint8_t>(allocator_,
                                                     ArrayMultiply(d, states_));
        for (std::size_t st = 0; st < states_; ++st) {
          for (std::size_t i = 0; i < d; ++i) {
            sectors.Data()[st * d + i] =
                bundle.symmetry.Multiply(active.Data()[i], irreps_[st]);
          }
        }
      }
    }
    classes_.emplace(context_, allocator_, options_.scratch_dir, 1, length,
                     std::min(budget_, 64UZ << 10));
    class_tile_ = AllocateSolverBuffer<T>(allocator_, largest);
    class_reverse_ = AllocateSolverBuffer<T>(allocator_, largest);
    return true;
#else
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  template <class Fill>
  void StoreClassTile(std::size_t c, std::size_t b, std::size_t k, bool metric,
                      bool mirror, Fill&& fill) {
#if defined(AUTOQC_USE_HDF5)
    const auto d = ICClassActiveDim<T>(c, active_), count = ArrayMultiply(d, d);
    const NDArray<T, 2> tile(class_tile_.Span().first(count), {d, d});
    FillInto(tile, T{});
    fill(tile);
    const auto sectors = class_sectors_[c].Span();
    if (!sectors.empty() &&
        !ICRespectsSectors<T>(tile.AsConst(), sectors.subspan(b * d, d),
                              sectors.subspan(k * d, d))) {
      cross_sector_[c] = true;
    }
    if (mirror && b > k) {
      const NDArray<T, 2> reversed(class_reverse_.Span().first(count), {d, d});
      CopyInto(tile.Adjoint(), reversed);
      classes_->Write(0, ClassOffset(c, k, b, metric, count),
                      std::span(reversed.data(), count));
    } else {
      classes_->Write(0, ClassOffset(c, b, k, metric, count),
                      class_tile_.Span().first(count));
    }
#else
    (void)c;
    (void)b;
    (void)k;
    (void)metric;
    (void)mirror;
    (void)fill;
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  void LoadClass(ICPreparedBundle<T>& bundle, std::size_t c,
                 const ICPrepareFlags<>& flags) {
#if defined(AUTOQC_USE_HDF5)
    if (!classes_) {
      return;
    }
    auto& block = bundle.classes[c];
    const auto d = block.d_act, md = block.TotalActDim(),
               count = ArrayMultiply(d, d);
    if (!d || !block.n_tuples) {
      return;
    }
    auto load = [&](Buffer<T>& matrix, bool metric, bool mirror) {
      CollectivePhase(context_, [&] {
        matrix = AllocateSolverBuffer<T>(allocator_, ArrayMultiply(md, md));
        std::ranges::fill(matrix.Span(), T{});
        for (std::size_t b = 0; b < states_; ++b) {
          for (std::size_t k = mirror ? b : 0; k < states_; ++k) {
            if (indices_.Data()[PairIndex(std::max(b, k), std::min(b, k),
                                          PairKind::kSymmetric)] ==
                kMaxAllocation) {
              continue;
            }
            auto data = class_tile_.Span().first(count);
            classes_->Read(0, ClassOffset(c, b, k, metric, count), data);
            const NDArray<const T, 2> tile(data, {d, d});
            const auto part = [&](std::size_t i, std::size_t j) {
              return NDArray<T, 2>(matrix.Span(), {d, d},
                                   {as<std::ptrdiff_t>(md), 1},
                                   (i * d) * md + j * d);
            };
            CopyInto(tile, part(b, k));
            if (mirror && b != k) {
              CopyInto(tile.Adjoint(), part(k, b));
            }
          }
        }
      });
      if (context_ && context_->Size() > 1) {
        context_->Sum(matrix.Span());
      }
    };
    load(block.metric, true, true);
    if (flags.need_active_fock || flags.need_dyall) {
      load(flags.need_active_fock ? block.active_fock : block.dyall_active,
           false, flags.need_active_fock);
    }
    ICRestoreActiveClass(bundle, c, flags);
#else
    (void)bundle;
    (void)c;
    (void)flags;
#endif
  }
  bool CanSplit(std::size_t c, const ICPreparedClass<T>& cls,
                const ICPrepareFlags<>& flags,
                std::span<const std::uint8_t> sectors) const {
    if (cls.metric.Size()) {
      const auto n = sectors.size();
      const auto& op = flags.need_dyall ? cls.dyall_active : cls.active_fock;
      return ICRespectsSectors<T>({cls.metric.Span(), {n, n}}, sectors,
                                  sectors) &&
             ICRespectsSectors<T>({op.Span(), {n, n}}, sectors, sectors);
    }
#if defined(AUTOQC_USE_HDF5)
    return !cross_sector_[c];
#else
    (void)c;
    return false;
#endif
  }
  // Read a principal submatrix in physical generator order. Disk tiles are
  // directed commutators for Dyall, and triangular in state pairs for S/F.
  void LoadActiveBlock(ICPreparedBundle<T>& bundle, std::size_t c,
                       const ICPrepareFlags<>& flags,
                       std::span<const std::size_t> rows, NDArray<T, 2> metric,
                       NDArray<T, 2> op) {
    auto& blk = bundle.classes[c];
    const auto n = rows.size(), d = blk.d_act, md = blk.TotalActDim();
    const auto& h = flags.need_dyall ? blk.dyall_active : blk.active_fock;
    if (blk.metric.Size()) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const auto index = rows[i] * md + rows[j];
          metric.At({i, j}) = blk.metric.Data()[index];
          op.At({i, j}) = h.Data()[index];
        }
      }
      return;
    }
#if defined(AUTOQC_USE_HDF5)
    ArrayRequire(classes_.has_value(), ArrayErrorCode::kWorkspace);
    auto load = [&](NDArray<T, 2> target, bool overlap) {
      CollectivePhase(context_, [&] {
        FillInto(target, T{});
        const bool mirror = overlap || flags.need_active_fock;
        for (std::size_t i = 0; i < n; ++i) {
          const auto b = rows[i] / d, mu = rows[i] % d;
          for (std::size_t j = 0; j < n;) {
            const auto k = rows[j] / d, nu = rows[j] % d;
            const auto first = rows.begin() + as<std::ptrdiff_t>(j);
            const auto last = std::lower_bound(first, rows.end(), (k + 1) * d);
            const auto end = as<std::size_t>(last - rows.begin());
            if ((!mirror || b <= k) &&
                indices_.Data()[PairIndex(std::max(b, k), std::min(b, k),
                                          PairKind::kSymmetric)] !=
                    kMaxAllocation) {
              const auto width = rows[end - 1] - rows[j] + 1;
              auto row = class_tile_.Span().first(width);
              classes_->Read(
                  0, ClassOffset(c, b, k, overlap, d * d) + mu * d + nu, row);
              for (std::size_t t = j; t < end; ++t) {
                const auto value = row[rows[t] - rows[j]];
                target.At({i, t}) = value;
                if (mirror && b < k) {
                  target.At({t, i}) = ArrayConjugate(value);
                }
              }
            }
            j = end;
          }
        }
      });
      if (context_ && context_->Size() > 1) {
        context_->Sum(std::span(target.data(), n * n));
      }
    };
    load(metric, true);
    load(op, false);
    if (flags.need_dyall) {
      // H_act = [H,O] + S H_ref. Scalar H_ref can couple only equal state
      // irreps, so every nonzero term belongs to this same principal block.
      CollectivePhase(context_, [&] {
        auto index = AllocateSolverBuffer<std::size_t>(allocator_, md);
        std::ranges::fill(index.Span(), n);
        for (std::size_t i = 0; i < n; ++i) {
          index.Data()[rows[i]] = i;
        }
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = i; j < n; ++j) {
            const auto bi = rows[i] / d, kj = rows[j] / d;
            T right = op.At({i, j}), left = ArrayConjugate(op.At({j, i}));
            for (std::size_t l = 0; l < states_; ++l) {
              const auto col = index.Data()[l * d + rows[j] % d],
                         row = index.Data()[l * d + rows[i] % d];
              if (col < n) {
                right += metric.At({i, col}) *
                         bundle.active_h_ref.Data()[l * states_ + kj];
              }
              if (row < n) {
                left += bundle.active_h_ref.Data()[bi * states_ + l] *
                        metric.At({row, j});
              }
            }
            blk.dyall_restoration_defect =
                std::max(blk.dyall_restoration_defect, std::abs(right - left));
            const T value = T{0.5} * (right + left);
            op.At({i, j}) = value;
            if (i != j) {
              op.At({j, i}) = ArrayConjugate(value);
            }
          }
        }
      });
    }
#else
    (void)d;
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  void Register(std::size_t b, std::size_t k) {
    indices_.Data()[PairIndex(std::max(b, k), std::min(b, k),
                              PairKind::kSymmetric)] = entries_.size();
    entries_.emplace_back(b, k);
  }
  void Prepare() {
    const auto bytes = ICRDMPairBytes<T>(active_, degree_, layout_);
    const auto total = ArrayMultiply(entries_.size(), bytes);
    const bool disk =
        options_.storage == ICStorage::kOutOfCore || total > budget_;
    if (!disk || entries_.empty()) {
      return;
    }
    ArrayRequire(options_.storage != ICStorage::kInCore,
                 ArrayErrorCode::kWorkspace);
#if defined(AUTOQC_USE_HDF5)
    // One transition is irreducible for the present Wick leaf binding.
    const auto wire = sizeof(T) * (kStorageComplex<T> ? 2UZ : 1UZ);
    ArrayRequire(bytes <= budget_ && budget_ - bytes >= wire,
                 ArrayErrorCode::kWorkspace);
    rows_.emplace(
        context_, allocator_, options_.scratch_dir, entries_.size(),
        bytes / sizeof(T),
        std::min({budget_ - bytes, 64UZ << 10, std::max(wire, bytes)}));
    staging_.n_active = active_;
    staging_.max_rank = degree_;
    staging_.layout = layout_;
    auto payload = Payloads(staging_);
    for (std::size_t k = 0; k <= degree_; ++k) {
      *payload[k] = AllocateSolverBuffer<T>(allocator_, counts_[k]);
    }
#else
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  std::size_t Degree() const noexcept {
    return degree_;
  }
  Allocator WorkerAllocator() {
    return worker_allocator_.GetAllocator();
  }
  bool OnDisk() const noexcept {
#if defined(AUTOQC_USE_HDF5)
    return rows_.has_value() || classes_.has_value();
#else
    return false;
#endif
  }
  void Save(std::size_t b, std::size_t k, ICReferenceRDM<T>& value) {
    const auto i = indices_.Data()[PairIndex(std::max(b, k), std::min(b, k),
                                             PairKind::kSymmetric)];
    auto& entry = entries_.at(i);
    ArrayRequire(entry.bra == b && entry.ket == k &&
                     value.max_rank >= degree_ && value.layout == layout_ &&
                     value.n_active == active_,
                 ArrayErrorCode::kLayout);
    auto payload = Payloads(value);
    for (std::size_t d = 0; d <= degree_; ++d) {
      ArrayRequire(payload[d]->Size() == counts_[d], ArrayErrorCode::kShape);
    }
#if defined(AUTOQC_USE_HDF5)
    if (rows_) {
      std::size_t offset = 0;
      for (std::size_t d = 0; d <= degree_; ++d) {
        rows_->Write(i, offset, payload[d]->Span());
        offset += counts_[d];
      }
      return;
    }
#endif
    for (std::size_t d = degree_ + 1; d <= value.max_rank; ++d) {
      *payload[d] = {};
    }
    value.max_rank = degree_;
    entry.rdm = std::move(value);
  }

  bool CanGroupKets() const {
    return entries_.size() > 1 && !borrowed_ &&
           shared_reverse_ == kMaxAllocation && !OnDisk();
  }
  template <bool layouts_only = false, class Apply>
  void ForEach(Apply&& apply, auto& batch) {
    if (!batch || states_ == 1) {
      ForEach<layouts_only>(std::forward<Apply>(apply));
      return;
    }
    ArrayRequire(CanGroupKets(), ArrayErrorCode::kLayout);
    for (auto k = 0UZ; k < states_; ++k) {
      batch.Reset();
      for (auto b = 0UZ; b < states_; ++b) {
        const auto index = indices_.Data()[PairIndex(
            std::max(b, k), std::min(b, k), PairKind::kSymmetric)];
        if (index != kMaxAllocation) {
          const auto& e = entries_[index];
          apply(b, k, e.rdm, k != e.ket, index + 2);
        }
      }
    }
  }
  template <bool layouts_only = false, class Apply>
  void ForEach(Apply&& apply) {
    if (borrowed_) {
      apply(borrowed_->ket, borrowed_->bra, borrowed_->rdm,
            borrowed_->ket != borrowed_->bra, 2);
      return;
    }
    std::size_t first = 0, last = entries_.size();
    if constexpr (layouts_only) {
      if (last) {
        while (first < last && (first == shared_reverse_ ||
                                entries_[first].bra == entries_[first].ket)) {
          ++first;
        }
        if (first == last) {
          first = 0;
        }
        last = first + 1;
      }
    }
    for (std::size_t i = first; i < last; ++i) {
      const auto& e = entries_[i];
      const auto* rdm = &e.rdm;
#if defined(AUTOQC_USE_HDF5)
      if (rows_) {
        auto payload = Payloads(staging_);
        std::size_t offset = 0;
        for (std::size_t d = 0; d <= degree_; ++d) {
          rows_->Read(i, offset, payload[d]->Span());
          offset += counts_[d];
        }
        staging_.rdm0 = staging_.rdm0_buf.Data()[0];
        rdm = &staging_;
      }
#endif
      apply(e.bra, e.ket, *rdm, false, i + 2);
      if (e.bra != e.ket && i != shared_reverse_) {
        apply(e.ket, e.bra, *rdm, true, i + 2);
      }
    }
  }

  // Share the one diagonal transition only when every worker can retain
  // it. The Krylov action must assign each Wick output to exactly one rank.
  bool ShareSingle() {
    if (states_ != 1 || !context_ || context_->Size() == 1 || !degree_ ||
        context_->MaxCount(OnDisk() || ICRDMPairBytes<T>(active_, degree_,
                                                         layout_) > budget_)) {
      return false;
    }
    return SharePair(*context_, 0, 0);
  }
  // An idle rank can execute the reverse action with one read-only copy of
  // its partner's packed transition. The physical amplitudes stay independent.
  void ShareReverse(
      std::span<const std::pair<std::size_t, std::size_t>> pairs) {
    if (!context_ || !degree_ || pairs.empty() ||
        std::ranges::none_of(
            pairs,
            [](const auto& pair) { return pair.first != pair.second; }) ||
        context_->MaxCount(OnDisk() || ICRDMPairBytes<T>(active_, degree_,
                                                         layout_) > budget_)) {
      return;
    }
    const auto rank = as<std::size_t>(context_->Rank());
    const auto group =
        rank >= pairs.size() && rank - pairs.size() < pairs.size()
            ? rank - pairs.size()
            : rank;
    auto peers = context_->Split(as<int>(group), context_->Rank());
    try {
      if (group < pairs.size() && peers.Size() == 2) {
        const auto [b, k] = pairs[group];
        if (b != k) {
          SharePair(peers, b, k);
        }
      }
    } catch (...) {
      peers.Close();
      throw;
    }
    peers.Close();
  }

  void FinishClasses([[maybe_unused]] ICIterationProfile& profile) {
#if defined(AUTOQC_USE_HDF5)
    if (classes_) {
      profile.class_read_bytes += classes_->Stats().read_bytes;
      profile.class_written_bytes += classes_->Stats().written_bytes;
      classes_->Finish();
      classes_.reset();
      class_tile_ = {};
      class_reverse_ = {};
      class_sectors_ = {};
    }
#endif
  }
  void Finish(ICIterationProfile& profile) {
    profile.local_rdm_pairs += entries_.size();
#if defined(AUTOQC_USE_HDF5)
    if (rows_) {
      profile.rdm_read_bytes += rows_->Stats().read_bytes;
      profile.rdm_written_bytes += rows_->Stats().written_bytes;
      rows_->Finish();
      return;
    }
#endif
    profile.resident_rdm_bytes = std::max(
        profile.resident_rdm_bytes,
        ArrayMultiply(entries_.size() + as<std::size_t>(borrowed_.has_value()),
                      ICRDMPairBytes<T>(active_, degree_, layout_)));
  }

 private:
  bool SharePair(ExecutionContext& peers, std::size_t b, std::size_t k) {
    const bool receive = peers.Rank() != 0;
    if (receive) {
      auto& rdm = borrowed_.emplace(b, k).rdm;
      rdm.n_active = active_;
      rdm.max_rank = degree_;
      rdm.layout = layout_;
      auto payload = Payloads(rdm);
      for (std::size_t d = 0; d <= degree_; ++d) {
        auto buf = Buffer<T>::CreateForOverwrite(allocator_, counts_[d]);
        if (!buf) {
          borrowed_.reset();
          break;
        }
        *payload[d] = std::move(buf).Value();
      }
    }
    if (peers.MaxCount(receive && !borrowed_)) {
      borrowed_.reset();
      return false;
    }
    const auto index = indices_.Data()[PairIndex(std::max(b, k), std::min(b, k),
                                                 PairKind::kSymmetric)];
    auto& rdm = receive ? borrowed_->rdm : entries_[index].rdm;
    auto payload = Payloads(rdm);
    for (std::size_t d = 0; d <= degree_; ++d) {
      peers.Broadcast(payload[d]->Span(), 0);
    }
    rdm.rdm0 = rdm.rdm0_buf.Data()[0];
    if (!receive && b != k) {
      shared_reverse_ = index;
    }
    return true;
  }
  std::size_t ClassOffset(std::size_t c, std::size_t b, std::size_t k,
                          bool metric, std::size_t count) const {
    return (metric ? 0 : class_offsets_.back()) + class_offsets_[c] +
           (b * states_ + k) * count;
  }
  std::array<std::size_t, ICClassCount<T>() + 1> class_offsets_{};
  static auto Payloads(ICReferenceRDM<T>& v) {
    return std::array{&v.rdm0_buf, &v.rdm1, &v.rdm2, &v.rdm3, &v.rdm4};
  }
  struct Entry {
    std::size_t bra, ket;
    ICReferenceRDM<T> rdm;
    Entry(std::size_t b, std::size_t k) : bra(b), ket(k) {}
  };
  std::span<const std::uint8_t> irreps_;
  Allocator allocator_;
  BudgetAllocator<true> worker_allocator_;
  PmrResource pmr_;
  Buffer<std::size_t> indices_;
  std::pmr::vector<Entry> entries_;
  std::optional<Entry> borrowed_;
  std::size_t shared_reverse_ = kMaxAllocation;
  std::size_t states_, active_, degree_;
  ICRDMStorageLayout layout_;
  ICIterationOptions options_;
  std::size_t budget_;
  ExecutionContext* context_;
  std::array<std::size_t, 5> counts_;
#if defined(AUTOQC_USE_HDF5)
  std::optional<ICIterationRows<T>> rows_, classes_;
  std::array<Buffer<std::uint8_t>, ICClassCount<T>()> class_sectors_;
  std::array<bool, ICClassCount<T>()> cross_sector_{};
  Buffer<T> class_tile_, class_reverse_;
  ICReferenceRDM<T> staging_;
#endif
};

// Prepared maps between an orthonormal external vector and the primitive
// amplitude channels consumed and produced by the generated Wick programs.
template <LapackScalar T>
class ICIterationChannels {
  static constexpr auto kClasses = ICClassCount<T>();
  static constexpr auto kChannels = ICChannelCount<T>();
  struct Class {
    std::span<const ICExternalTuple> tuples;
    std::size_t offset = 0;
    NDArray<const T, 2> x;
    Buffer<T> conjugate;
    Buffer<T> sigma;
  };

 public:
  template <class Bases>
  ICIterationChannels(const ICMOIntegrals<T>& ints, const Bases& bases,
                      std::size_t states, Allocator allocator,
                      ExecutionContext* context = nullptr)
      : context_(context),
        dims_(ints.dims),
        states_(states),
        pmr_(allocator),
        views_(&pmr_) {
    std::array<std::size_t, kChannels + 1> offsets{};
    for (std::size_t ch = 0; ch < kChannels; ++ch) {
      const auto& desc = std::same_as<T, double> ? kICScalarChannels[ch]
                                                 : kICSpinorChannels[ch];
      std::size_t size = 1;
      for (std::size_t k = desc.arity; k-- > 0;) {
        shapes_[ch][k] = ints.DomainExtent(desc.domains[k]);
        strides_[ch][k] = as<std::ptrdiff_t>(size);
        size = ArrayMultiply(size, shapes_[ch][k]);
      }
      offsets[ch + 1] = ArraySizeAdd(offsets[ch], size);
    }
    amplitudes_ = AllocateSolverBuffer<T>(
        allocator, ArrayMultiply(states, offsets.back()));
    std::ranges::fill(amplitudes_.Span(), T{});
    views_.reserve(ArrayMultiply(states, kChannels));
    for (std::size_t k = 0; k < states; ++k) {
      for (std::size_t ch = 0; ch < kChannels; ++ch) {
        const auto& desc = std::same_as<T, double> ? kICScalarChannels[ch]
                                                   : kICSpinorChannels[ch];
        views_.emplace_back(
            amplitudes_.Span().subspan(k * offsets.back() + offsets[ch],
                                       offsets[ch + 1] - offsets[ch]),
            std::span(shapes_[ch]).first(desc.arity),
            std::span(strides_[ch]).first(desc.arity));
      }
    }
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& b = bases[c];
      if (!b.r || !b.n_tuples) {
        continue;
      }
      auto& target = classes_[c];
      target.x = b.Transform();
      target.tuples = b.tuples;
      target.offset = b.offset;
      target.sigma = AllocateSolverBuffer<T>(
          allocator, ArrayMultiply(b.d_raw, b.n_tuples));
      if constexpr (!std::same_as<T, double>) {
        target.conjugate = AllocateSolverBuffer<T>(allocator, target.x.Size());
        CopyInto(target.x.Conjugate(),
                 NDArray<T, 2>(target.conjugate.Span(), {b.d_raw, b.r}));
      }
    }
  }

  std::span<const NDArray<const T>> Amplitudes(std::size_t ket) const {
    return std::span(views_).subspan(ket * kChannels, kChannels);
  }
  void Lift(std::span<const T> input) {
    // Spinor tuple slots are unique and overwritten on every application.
    // Scalar plus and minus families accumulate into the same channels.
    if constexpr (std::same_as<T, double>) {
      ICForRows(context_, amplitudes_.Size(), amplitudes_.Size(),
                [&](auto first, auto n) {
                  std::fill_n(amplitudes_.Data() + first, n, T{});
                });
    }
    ForClasses([&](std::size_t c, const Class& b, auto tuples, auto offset,
                   NDArray<T, 2> sigma) {
      const auto m = tuples.size(), r = b.x.shape()[1];
      MatmulInto(NDArray<const T, 2>(input.subspan(offset, m * r), {m, r}),
                 b.x.TransposeView({1, 0}), sigma);
      for (auto st = 0UZ; st < states_; ++st) {
        std::array<std::span<T>, kChannels> amplitudes;
        auto begin = st * (amplitudes_.Size() / states_);
        for (auto ch = 0UZ; ch < kChannels; ++ch) {
          const auto size = views_[st * kChannels + ch].Size();
          amplitudes[ch] = amplitudes_.Span().subspan(begin, size);
          begin += size;
        }
        auto rows = StateRows(sigma, st).AsConst();
        ICMapClassChannelsImpl<T, true, !std::same_as<T, double>>(
            c, tuples, dims_, amplitudes, rows);
      }
      FillInto(sigma, T{});
    });
  }
  template <class Meta, class Workspace>
  void Gather(std::size_t bra, const Workspace& ws) {
    std::array<std::optional<NDArray<const T>>, kChannels> outputs;
    for (std::size_t ch = 0; ch < Meta::kOutputIndex.size(); ++ch) {
      const auto slot = Meta::kOutputIndex[ch];
      if (slot != Meta::kEmptyOutput && ws.HasOutput(slot)) {
        outputs[ch] = ws.Output(slot);
      }
    }
    ForClasses([&](std::size_t c, const Class&, auto tuples, auto, auto sigma) {
      ICGatherChannelsToClass<T>(c, tuples, dims_, outputs,
                                 StateRows(sigma, bra));
    });
  }
  void ProjectAdd(std::span<T> output) {
    ForClasses([&](auto, const Class& b, auto tuples, auto offset, auto sigma) {
      const auto m = tuples.size(), d = b.x.shape()[0], r = b.x.shape()[1];
      auto x = b.x;
      if constexpr (!std::same_as<T, double>) {
        x = {b.conjugate.Span(), {d, r}};
      }
      MatmulInto(sigma.AsConst(), x,
                 NDArray<T, 2>(output.subspan(offset, m * r), {m, r}), {}, T{1},
                 T{1});
    });
  }

 private:
  // ICEnumerateExternalTuples assigns each canonical pair to one row.
  // Keep the class loop ordered for families that share an amplitude.
  template <class F>
  void ForClasses(F&& work) {
    for (auto c = 0UZ; c < kClasses; ++c) {
      auto& b = classes_[c];
      if (b.tuples.empty()) {
        continue;
      }
      const auto d = b.x.shape()[0], r = b.x.shape()[1];
      ICForRows(
          context_, b.tuples.size(), b.sigma.Size(), [&](auto first, auto m) {
            const NDArray<T, 2> sigma(b.sigma.Span().subspan(first * d, m * d),
                                      {m, d});
            work(c, b, b.tuples.subspan(first, m), b.offset + first * r, sigma);
          });
    }
  }
  NDArray<T, 2> StateRows(NDArray<T, 2> sigma, std::size_t st) const {
    const auto d = sigma.shape()[1], active = d / states_;
    return {sigma.Storage(),
            {sigma.shape()[0], active},
            {as<std::ptrdiff_t>(d), 1},
            st * active};
  }
  ExecutionContext* context_;
  ICSpaceDimensions dims_;
  std::size_t states_;
  PmrResource pmr_;
  std::pmr::vector<NDArray<const T>> views_;
  std::array<std::array<std::size_t, 4>, kChannels> shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, kChannels> strides_{};
  Buffer<T> amplitudes_;
  std::array<Class, kClasses> classes_{};
};

}  // namespace autoqc
#endif  // AUTOQC_IC_ITERATION_HPP
