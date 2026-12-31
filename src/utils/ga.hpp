#ifndef AUTOQC_UTILS_GA_HPP
#define AUTOQC_UTILS_GA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

#ifdef AUTOQC_USE_MPI
#include <mpi.h>

#include <complex>
#include <variant>
#endif

namespace autoqc {

#if defined(AUTOQC_USE_MPI)
template <class A, MpiArrayScalar T, std::size_t r>
void ArrayMpiInto(const MpiArrayContext& context, const A& input,
                  NDArray<T, r> output, std::span<T> workspace, int root,
                  bool broadcast) {
  static_assert(std::is_same_v<typename A::ValueType, T>);
  context.Validate([&] {
    ArrayRequire(context.Communicator() != MPI_COMM_NULL,
                 ArrayErrorCode::kCommunication);
    ArrayRequire(!broadcast || (root >= 0 && root < context.Size()),
                 ArrayErrorCode::kBounds);
    ArrayRequire(std::ranges::equal(input.shape(), output.shape()));
    ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    ArrayRequire(workspace.size() >= output.Size(), ArrayErrorCode::kWorkspace);
    const auto bytes = ArrayMultiply(workspace.size(), sizeof(T));
    const auto disjoint = [&](const auto& view) {
      return !ArrayRangesOverlap(workspace.data(), bytes, view.StorageBegin(),
                                 view.MaxStorageSpan() * sizeof(T)) &&
             !ArrayRangesOverlap(workspace.data(), bytes, view.shape().data(),
                                 view.shape().size_bytes()) &&
             !ArrayRangesOverlap(workspace.data(), bytes, view.strides().data(),
                                 view.strides().size_bytes());
    };
    ArrayRequire(disjoint(input) && disjoint(output),
                 ArrayErrorCode::kAliasing);
  });
  constexpr int type = std::is_same_v<T, float>                 ? 1
                       : std::is_same_v<T, double>              ? 2
                       : std::is_same_v<T, std::complex<float>> ? 3
                                                                : 4;
  context.Match(output.shape(), type, root);
  const auto count = output.Size();
  // Compatibility entry: full caller-provided scratch, synchronous completion.
  if (root == -1 || context.Rank() == root) {
    PackRangeInto(input, 0, workspace.first(count));
  }
  for (std::size_t base = 0; base < count;) {
    const int chunk = ArrayMpiCount(count - base);
    const int status =
        root == -1
            // MPI_IN_PLACE is supplied by the C API.
            // NOLINTNEXTLINE(google-readability-casting)
            ? MPI_Allreduce(MPI_IN_PLACE, workspace.data() + base, chunk,
                            ArrayMpiType<T>(), MPI_SUM, context.Communicator())
            : MPI_Bcast(workspace.data() + base, chunk, ArrayMpiType<T>(), root,
                        context.Communicator());
    context.CheckTransport(status);
    base += as<std::size_t>(chunk);
  }
  UnpackRangeInto(workspace.first(count), 0, output);
}

// Workspace: output.Size() elements of T; no autoqc allocations or MPI requests
// survive a call. MPI's own buffers are external memory. Validation failure on
// any rank preserves all outputs. MPI transport failures follow the
// communicator's error handler; recovery from rank failure is not provided.
template <MpiArrayScalar T, std::size_t r>
void MpiBroadcastInto(const MpiArrayContext& context, NDArray<T, r> values,
                      std::span<std::type_identity_t<T>> workspace, int root) {
  ArrayMpiInto(context, values, values, workspace, root, true);
}
template <class A, MpiArrayScalar T, std::size_t r>
void MpiAllreduceSumInto(const MpiArrayContext& context, const A& input,
                         NDArray<T, r> output,
                         std::span<std::type_identity_t<T>> workspace) {
  ArrayMpiInto(context, input, output, workspace, -1, false);
}
#endif

// Placement and contribution state are independent of payload ownership.
enum class GlobalArrayDistribution : std::uint8_t {
  kBlock,
  kCyclic,
  kReplicated
};
enum class GlobalArrayState : std::uint8_t { kComplete, kPartialSum };
enum class GlobalArrayTileTransfer : std::uint8_t { kRead, kAdd, kPut, kStage };

struct GlobalArrayTransferCounts {
  std::size_t fragments = 0, flushes = 0;
};
template <std::size_t rank>
struct GlobalArraySpec {
  std::array<std::size_t, rank> shape{}, tile_shape{};
  // Nonempty boundaries override tile_shape for that axis; Prepare copies them.
  std::array<std::span<const std::size_t>, rank> boundaries{};
  GlobalArrayDistribution distribution = GlobalArrayDistribution::kCyclic;
  GlobalArrayState state = GlobalArrayState::kComplete;
};
enum class GlobalArrayOperation : std::uint8_t {
  kCreate,
  kMap,
  kFill,
  kCopy,
  kAxpy,
  kSum,
  kNorm,
  kPrepareGemm,
  kGemm,
  kPhases,
  kOpenRemote,
  kCloseRemote,
  kSync,
  kFinalize,
  kGemmVjp,
  kGemmOwnerRowsInto,
  kPrepareLeftMultiply,
  kLeftMultiplyInto,
  kLeftCoefficientVjp,
  kOpenRemoteGroup,
  kSyncRemoteGroup,
  kCloseRemoteGroup
};
template <class T>
static std::array<std::uint64_t, 2> GlobalArrayScalarWords(T value) {
  const auto bits = [](auto component) -> std::uint64_t {
    if constexpr (sizeof(component) == sizeof(std::uint32_t)) {
      return std::bit_cast<std::uint32_t>(component);
    } else {
      return std::bit_cast<std::uint64_t>(component);
    }
  };
  if constexpr (std::is_arithmetic_v<T>) {
    return {bits(value), 0};
  } else {
    return {bits(value.real()), bits(value.imag())};
  }
}

constexpr std::pair<std::size_t, std::size_t> GlobalArrayRowSplit(
    std::size_t size, std::size_t parts, std::size_t part) {
  return {PartitionOffset(size, parts, part),
          size / parts + (part < size % parts)};
}
enum class GlobalArrayBacking : std::uint8_t { kOwned, kBorrowed, kLayout };

struct GlobalArrayRequirements {
  std::size_t elements = 0, bytes = 0, metadata_bytes = 0;
  constexpr std::size_t TotalBytes() const {
    return ArraySizeAdd(bytes, metadata_bytes);
  }
  std::size_t boundary_entries = 0, offset_entries = 0;
  std::size_t alignment = kDefaultAlignment;
};
template <class T, std::size_t rank>
class GlobalArray;
template <class T, std::size_t rank>
class GlobalArrayDescriptor;
template <class T, std::size_t rank>
class GlobalArrayView;
template <class T, std::size_t rank>
class TileLease;
template <class T, std::size_t rank>
static TileLease<T, rank> GlobalArrayWriteTile(GlobalArrayView<T, rank>,
                                               std::size_t);

#if defined(AUTOQC_USE_MPI)
template <MpiArrayScalar T, class View, std::size_t n>
class GlobalArrayRemoteGroup;

inline void PublishGlobalArrayWindow(const ExecutionContext& context,
                                     MPI_Win window) {
  context.CheckTransport(MPI_Win_flush_all(window));
  context.CheckTransport(MPI_Win_sync(window));
  context.CheckTransport(MPI_Barrier(context.Communicator()));
  context.CheckTransport(MPI_Win_sync(window));
}

template <MpiArrayScalar T>
class GlobalArrayReadPattern {
 public:
  // Ordered disjoint segments, with displacements in elements from the
  // start of a tile range. Prepare outside the numerical loop.
  GlobalArrayReadPattern(ExecutionContext& context,
                         std::span<const int> lengths,
                         std::span<const int> displacements)
      : context_(context) {
    ArrayRequire(
        lengths.size() == displacements.size() && !lengths.empty() &&
            lengths.size() <= as<std::size_t>(std::numeric_limits<int>::max()),
        ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
      ArrayRequire(lengths[i] > 0 && displacements[i] >= 0 &&
                       as<std::size_t>(displacements[i]) >= extent_,
                   ArrayErrorCode::kLayout);
      extent_ = ArraySizeAdd(displacements[i], lengths[i]);
      elements_ = ArraySizeAdd(elements_, lengths[i]);
    }
    ArrayRequire(
        elements_ <= context_.Policy().transfer_bytes / sizeof(T) &&
            elements_ <=
                as<std::size_t>(std::numeric_limits<int>::max()) / sizeof(T),
        ArrayErrorCode::kWorkspace);
    ArrayRequire(ArrayMultiply(extent_, sizeof(T)) <=
                     as<std::size_t>(std::numeric_limits<MPI_Aint>::max()),
                 ArrayErrorCode::kOverflow);
    context_.CheckTransport(
        MPI_Type_indexed(static_cast<int>(lengths.size()), lengths.data(),
                         displacements.data(), ArrayMpiType<T>(), &type_));
    context_.CheckTransport(MPI_Type_commit(&type_));
    context_.RetainResource();
  }
  GlobalArrayReadPattern(const GlobalArrayReadPattern&) = delete;
  GlobalArrayReadPattern& operator=(const GlobalArrayReadPattern&) = delete;
  GlobalArrayReadPattern& operator=(GlobalArrayReadPattern&&) = delete;
  GlobalArrayReadPattern(GlobalArrayReadPattern&& other) noexcept
      : context_(other.context_),
        elements_(other.elements_),
        extent_(other.extent_),
        type_(std::exchange(other.type_, MPI_DATATYPE_NULL)) {}
  ~GlobalArrayReadPattern() {
    if (type_ != MPI_DATATYPE_NULL) {
      try {
        context_.CheckThread();
        context_.CheckTransport(MPI_Type_free(&type_));
        context_.ReleaseResource();
      } catch (...) {
        context_.Abort();
      }
    }
  }

 private:
  template <class, std::size_t>
  friend class GlobalArrayDescriptor;

  ExecutionContext& context_;
  std::size_t elements_ = 0, extent_ = 0;
  MPI_Datatype type_ = MPI_DATATYPE_NULL;
};

// Local, owner-thread batch. Keep the read epochs, patterns and destinations
// alive until Wait (also performed on scope exit).
class GlobalArrayReadBatch {
 public:
  explicit GlobalArrayReadBatch(const ExecutionContext& context)
      : context_(context) {}
  GlobalArrayReadBatch(const GlobalArrayReadBatch&) = delete;
  GlobalArrayReadBatch& operator=(const GlobalArrayReadBatch&) = delete;
  ~GlobalArrayReadBatch() {
    try {
      Wait();
    } catch (...) {
      context_.Abort();
    }
  }

  void Wait() {
    if (size_) {
      context_.CheckThread();
      context_.CheckTransport(
          MPI_Waitall(size_, requests_.data(), MPI_STATUSES_IGNORE));
      size_ = 0;
    }
  }

 private:
  template <class, std::size_t>
  friend class GlobalArrayDescriptor;

  template <class T>
  void Get(std::span<T> output, int count, int owner, MPI_Aint displacement,
           MPI_Win window, MPI_Datatype pattern = MPI_DATATYPE_NULL) {
    if (size_ == static_cast<int>(requests_.size())) {
      Wait();
    }
    context_.CheckTransport(
        MPI_Rget(output.data(), count, ArrayMpiType<T>(), owner, displacement,
                 pattern == MPI_DATATYPE_NULL ? count : 1,
                 pattern == MPI_DATATYPE_NULL ? ArrayMpiType<T>() : pattern,
                 window, &requests_[size_++]));
  }

  const ExecutionContext& context_;
  std::array<MPI_Request, 16> requests_{};
  int size_ = 0;
};
#endif

// Borrowed descriptor; local tiles remain ordinary NDArray views. The owner,
// allocator and context must outlive all borrowed views and plans.
template <class T, std::size_t rank>
class GlobalArrayView {
 public:
  using ValueType = std::remove_const_t<T>;
  GlobalArrayView() = default;
  template <class U>
    requires std::is_convertible_v<U*, T*>
  explicit GlobalArrayView(GlobalArrayView<U, rank> other)
      : storage_(other.storage_), conjugated_(other.conjugated_) {}
  bool IsBound() const noexcept {
    return storage_ != nullptr;
  }
  const GlobalArrayDescriptor<ValueType, rank>& Descriptor() const {
    ArrayRequire(IsBound(), ArrayErrorCode::kLayout);
    return *storage_;
  }
  std::span<const std::size_t> shape() const {
    return Descriptor().Shape();
  }
  std::size_t Size() const {
    return ArrayProduct(shape());
  }
  std::size_t Bytes() const {
    return ArrayMultiply(Size(), sizeof(T));
  }
  bool IsConjugated() const noexcept {
    return conjugated_;
  }
  GlobalArrayView<const ValueType, rank> AsConst() const {
    return GlobalArrayView<const ValueType, rank>(*this);
  }
  auto Conjugate() const {
    auto result = AsConst();
    result.conjugated_ = !result.conjugated_;
    return result;
  }
  TileLease<const ValueType, rank> LocalTile(std::size_t tile) const;
  TileLease<T, rank> WriteLocalTile(std::size_t tile) const
    requires(!std::is_const_v<T>);
  void OpenRemoteAccess() const {
    Descriptor().OpenRemoteAccess();
  }
  void CloseRemoteAccess() const {
    Descriptor().CloseRemoteAccess();
  }
  void Sync() const {
    Descriptor().Sync();
  }
  // Collective publication of local stores for the next remote read phase.
  // Finish all preceding remote reads first. Remote writes require Sync().
  void PublishLocalWrites() const {
    Descriptor().PublishLocalWrites();
  }
  // Local operation. Remote tiles require an open, synchronized read epoch.
  void ReadTileInto(std::size_t tile, std::span<ValueType> output) const {
    Descriptor().ReadTileInto(tile, output);
    if (conjugated_ && !std::is_arithmetic_v<ValueType>) {
      std::ranges::transform(output, output.begin(),
                             [](auto x) { return ArrayConjugate(x); });
    }
  }
#if defined(AUTOQC_USE_MPI)
  // False leaves output untouched and permits synchronous fallback.
  bool TryReadRemoteTile(std::size_t tile, std::span<ValueType> output,
                         GlobalArrayReadBatch& batch) const {
    return !conjugated_ && Descriptor().TryReadRemoteTile(tile, output, batch);
  }
  bool TryReadRemoteTileRange(std::size_t tile, std::size_t offset,
                              std::span<ValueType> output,
                              GlobalArrayReadBatch& batch) const {
    return !conjugated_ &&
           Descriptor().TryReadRemoteTile(tile, output, batch, offset, true);
  }
  bool TryReadRemoteTilePattern(
      std::size_t tile, std::size_t offset, std::span<ValueType> output,
      const GlobalArrayReadPattern<ValueType>& pattern,
      GlobalArrayReadBatch& batch) const {
    return !conjugated_ && Descriptor().TryReadRemoteTile(
                               tile, output, batch, offset, true, &pattern);
  }
#endif
  // Add a compact panel during a published write epoch. No simultaneous
  // direct stores may target that array before the next Sync.
  void AddTileFrom(std::size_t tile, std::span<const ValueType> input) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template TransferTile<GlobalArrayTileTransfer::kAdd>(tile,
                                                                      input);
  }
  // The caller assigns a single writer to each complete tile in an epoch.
  void PutTileFrom(std::size_t tile, std::span<const ValueType> input) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template TransferTile<GlobalArrayTileTransfer::kPut>(tile,
                                                                      input);
  }
  // Single-writer epoch. The input can be reused when this returns. A Sync
  // must precede access to staged tiles.
  void StageTileFrom(std::size_t tile, std::span<const ValueType> input) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template TransferTile<GlobalArrayTileTransfer::kStage>(tile,
                                                                        input);
  }
  // The caller assigns one writer to each element. Remote writes to disjoint
  // contiguous ranges of the same tile are allowed during a write epoch.
  void PutTileRangeFrom(std::size_t tile, std::size_t offset,
                        std::span<const ValueType> input) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template TransferTile<GlobalArrayTileTransfer::kPut, true>(
        tile, input, offset);
  }
  template <std::size_t r>
  void GetInto(std::span<const std::size_t> origin,
               NDArray<ValueType, r> output,
               std::span<ValueType> workspace) const {
    Descriptor().template Transfer<true>(origin, output, workspace,
                                         conjugated_);
  }
  // Read strictly increasing column indices from one row in an open remote
  // access epoch. The call is rank-local and completes before output is used.
  void GetRowElementsInto(std::size_t row, std::span<const std::size_t> columns,
                          std::span<ValueType> output) const
    requires(rank == 2)
  {
    Descriptor().GetRowElements(row, columns, output, conjugated_);
  }
  template <class U, std::size_t r>
  void PutFrom(std::span<const std::size_t> origin, NDArray<U, r> input,
               std::span<ValueType> workspace) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template Transfer<false>(origin, input, workspace, false);
  }
  // Synchronous transfer of a rectangular panel. Unit-stride rows can share
  // one MPI operation up to the context transfer limit.
  template <bool read, class U>
  GlobalArrayTransferCounts TransferRows(std::span<const std::size_t> origin,
                                         NDArray<U, 2> panel,
                                         std::span<ValueType> workspace) const
    requires(rank == 2 && (read ? !std::is_const_v<U> : !std::is_const_v<T>))
  {
    return Descriptor().template Transfer<read, true>(origin, panel, workspace,
                                                      read && conjugated_);
  }

 private:
  template <class, std::size_t>
  friend class GlobalArray;
  template <class, std::size_t>
  friend class GlobalArrayDescriptor;
  template <class, std::size_t>
  friend class GlobalArrayView;
  template <class, std::size_t>
  friend class TileLease;
  template <class U, std::size_t r>
  friend TileLease<U, r> GlobalArrayWriteTile(GlobalArrayView<U, r>,
                                              std::size_t);
  using StoragePointer =
      std::conditional_t<std::is_const_v<T>,
                         const GlobalArrayDescriptor<ValueType, rank>*,
                         GlobalArrayDescriptor<ValueType, rank>*>;
  explicit GlobalArrayView(StoragePointer storage) : storage_(storage) {}
  StoragePointer storage_ = nullptr;
  bool conjugated_ = false;
};

template <class T, std::size_t rank>
class GlobalArrayDescriptor {
  static_assert(MpiArrayScalar<T>);
  static_assert(rank > 0 && rank <= 32);
  struct ConstructionKey {};
  template <class, std::size_t>
  friend class GlobalArray;
#if defined(AUTOQC_USE_MPI)
  template <MpiArrayScalar U, class View, std::size_t n>
  friend class GlobalArrayRemoteGroup;
#endif

 public:
  // Local, allocation-free; numerical values need not exist yet. Metadata
  // entries are allocated separately through the explicit PMR resource.
  static GlobalArrayRequirements Query(const ExecutionContext& context,
                                       const GlobalArraySpec<rank>& spec,
                                       bool payload = true) {
    return Query(spec, as<std::size_t>(context.Size()),
                 as<std::size_t>(context.Rank()), payload);
  }
  static constexpr GlobalArrayRequirements Query(
      const GlobalArraySpec<rank>& spec, std::size_t ranks, std::size_t process,
      bool payload = true) {
    ArrayRequire(process < ranks &&
                     ranks <= as<std::size_t>(std::numeric_limits<int>::max()),
                 ArrayErrorCode::kBounds);
    ArrayRequire(spec.distribution <= GlobalArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        spec.state <= GlobalArrayState::kPartialSum &&
            (spec.state != GlobalArrayState::kPartialSum ||
             spec.distribution == GlobalArrayDistribution::kReplicated),
        ArrayErrorCode::kLayout);
    const auto total = ArrayProduct(spec.shape);
    (void)ArrayMultiply(total, sizeof(T));
    bool uniform = true;
    std::array<std::size_t, rank> counts{};
    GlobalArrayRequirements required;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto boundaries = spec.boundaries[axis];
      if (!boundaries.empty()) {
        ArrayRequire(boundaries.front() == 0 &&
                     boundaries.back() == spec.shape[axis]);
        for (std::size_t i = 1; i < boundaries.size(); ++i) {
          ArrayRequire(boundaries[i] > boundaries[i - 1]);
          uniform &= boundaries[i] - boundaries[i - 1] == boundaries[1];
        }
        counts[axis] = boundaries.size() - 1;
      } else {
        ArrayRequire(spec.tile_shape[axis] != 0, ArrayErrorCode::kShape);
        counts[axis] = spec.shape[axis] / spec.tile_shape[axis] +
                       (spec.shape[axis] % spec.tile_shape[axis] != 0);
        uniform &=
            counts[axis] <= 1 || spec.shape[axis] % spec.tile_shape[axis] == 0;
      }
      required.boundary_entries = ArraySizeAdd(required.boundary_entries,
                                               ArraySizeAdd(counts[axis], 1));
    }
    const auto tiles = ArrayProduct(counts);
    const auto local = spec.distribution == GlobalArrayDistribution::kReplicated
                           ? tiles
                           : tiles / ranks + (process < tiles % ranks);
    required.offset_entries = payload ? ArraySizeAdd(local, 1) : 0;
    if (payload && local) {
      if (local == tiles || uniform) {
        required.elements = local == tiles ? total : (total / tiles) * local;
      } else {
        const auto begin = PartitionOffset(tiles, ranks, process);
        for (std::size_t i = 0; i < local; ++i) {
          auto tile = spec.distribution == GlobalArrayDistribution::kCyclic
                          ? i * ranks + process
                          : begin + i;
          std::size_t elements = 1;
          for (std::size_t axis = rank; axis-- > 0;) {
            const auto coordinate = tile % counts[axis];
            tile /= counts[axis];
            const auto boundaries = spec.boundaries[axis];
            const auto extent =
                boundaries.empty()
                    ? std::min(
                          spec.tile_shape[axis],
                          spec.shape[axis] - coordinate * spec.tile_shape[axis])
                    : boundaries[coordinate + 1] - boundaries[coordinate];
            elements = ArrayMultiply(elements, extent);
          }
          required.elements = ArraySizeAdd(required.elements, elements);
        }
      }
    }
    required.bytes = ArrayMultiply(required.elements, sizeof(T));
    required.metadata_bytes = ArraySizeAdd(
        sizeof(GlobalArrayDescriptor),
        ArrayMultiply(
            ArraySizeAdd(required.boundary_entries, required.offset_entries),
            sizeof(std::size_t)));
    (void)required.TotalBytes();
    return required;
  }
  // Collective. Only local tile payload and local offset metadata are
  // allocated.
  // Borrow existing live T objects. Caller storage must outlive this owner,
  // every lease/plan, and any open MPI window.
  GlobalArrayDescriptor(ConstructionKey, ExecutionContext& context,
                        Allocator allocator, const GlobalArraySpec<rank>& spec,
                        GlobalArrayBacking backing, std::span<T> payload,
                        const GlobalArrayRequirements& required,
                        std::size_t local_byte_limit)
      : context_(context),
        budget_(allocator,
                local_byte_limit - sizeof(GlobalArrayDescriptor) -
                    (backing == GlobalArrayBacking::kBorrowed ? required.bytes
                                                              : 0)),
        resource_(budget_.GetAllocator()),
        boundaries_(&resource_),
        offsets_(&resource_),
        shape_(spec.shape),
        distribution_(spec.distribution),
        state_(spec.state),
        has_payload_(backing != GlobalArrayBacking::kLayout) {
    std::array<std::uint64_t, 6 + rank> identity{
        as<std::uint64_t>(GlobalArrayOperation::kCreate),
        rank,
        ArrayMpiTypeTag<T>(),
        as<std::uint64_t>(distribution_),
        as<std::uint64_t>(state_),
        as<std::uint64_t>(backing)};
    std::ranges::copy(shape_, identity.begin() + 6);
    context.MatchWords(identity);
    context.ValidatePhase([&] {
      boundaries_.reserve(required.boundary_entries);
      PrepareBoundaries(spec);
    });
    // Each axis starts with zero and its remaining edges strictly increase.
    context.Match(boundaries_, 0, 0);
    context.ValidatePhase([&] {
      const auto processes = as<std::size_t>(context.Size());
      const auto process = as<std::size_t>(context.Rank());
      local_begin_ = PartitionOffset(tiles_, processes, process);
      local_tiles_ = TileCountForRank(context_.Rank());
      if (!has_payload_) {
        return;
      }
      offsets_.reserve(required.offset_entries);
      offsets_.push_back(0);
      for (std::size_t i = 0; i < local_tiles_; ++i) {
        offsets_.push_back(ArraySizeAdd(
            offsets_.back(), ArrayProduct(TileShape(LocalTileId(i)))));
      }
      ArrayRequire(offsets_.back() == required.elements,
                   ArrayErrorCode::kLayout);
      if (backing == GlobalArrayBacking::kBorrowed) {
        ArrayRequire(payload.size() >= required.elements &&
                         (!required.elements ||
                          reinterpret_cast<std::uintptr_t>(payload.data()) %
                                  required.alignment ==
                              0),
                     ArrayErrorCode::kWorkspace);
        data_ = payload.first(required.elements);
        ArrayRequire(
            !ArrayRangesOverlap(data_.data(), data_.size_bytes(), this,
                                sizeof(*this)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(), &context_,
                                    sizeof(context_)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(),
                                    boundaries_.data(),
                                    boundaries_.size() * sizeof(std::size_t)) &&
                !ArrayRangesOverlap(data_.data(), data_.size_bytes(),
                                    offsets_.data(),
                                    offsets_.size() * sizeof(std::size_t)),
            ArrayErrorCode::kAliasing);
      } else {
        auto memory = Buffer<T>::CreateForOverwrite(budget_.GetAllocator(),
                                                    offsets_.back());
        ArrayRequire(static_cast<bool>(memory), ArrayErrorCode::kWorkspace);
        owner_ = std::move(memory).Value();
        data_ = owner_.Span();
      }
    });
    // The boundary match already reserved a unique collective epoch.
    identity_ = context.epoch_;
    context.RetainResource();
  }

  GlobalArrayDescriptor(const GlobalArrayDescriptor&) = delete;
  GlobalArrayDescriptor& operator=(const GlobalArrayDescriptor&) = delete;
  ~GlobalArrayDescriptor() {
    if (remote_open_ || borrows_.load(std::memory_order_relaxed)) {
      std::terminate();
    }
    context_.ReleaseResource();
  }
  GlobalArrayView<T, rank> Handle() {
    return GlobalArrayView<T, rank>(this);
  }
  GlobalArrayView<const T, rank> Handle() const {
    return GlobalArrayView<const T, rank>(this);
  }
  GlobalArrayState State() const noexcept {
    return state_;
  }
  ExecutionContext& Context() const noexcept {
    return context_;
  }
  std::uint64_t Identity() const noexcept {
    return identity_;
  }
  bool HasPayload() const noexcept {
    return has_payload_;
  }
  const std::array<std::size_t, rank>& Shape() const noexcept {
    return shape_;
  }
  const std::array<std::size_t, rank>& TileCounts() const noexcept {
    return tile_counts_;
  }
  GlobalArrayDistribution Distribution() const noexcept {
    return distribution_;
  }
  std::span<const std::size_t> Boundaries(std::size_t axis) const {
    ArrayRequire(axis < rank, ArrayErrorCode::kBounds);
    return std::span(boundaries_)
        .subspan(axis_offsets_[axis],
                 axis_offsets_[axis + 1] - axis_offsets_[axis]);
  }
  std::size_t TileCount() const noexcept {
    return tiles_;
  }
  std::size_t LocalTileCount() const noexcept {
    return local_tiles_;
  }
  std::size_t TileCountForRank(int process) const {
    ArrayRequire(process >= 0 && process < context_.Size(),
                 ArrayErrorCode::kBounds);
    const auto ranks = as<std::size_t>(context_.Size());
    return distribution_ == GlobalArrayDistribution::kReplicated
               ? tiles_
               : tiles_ / ranks + (as<std::size_t>(process) < tiles_ % ranks);
  }
  std::size_t TileIdForRank(std::size_t local, int process) const {
    ArrayRequire(local < TileCountForRank(process), ArrayErrorCode::kBounds);
    const auto ranks = as<std::size_t>(context_.Size());
    const auto owner = as<std::size_t>(process);
    return distribution_ == GlobalArrayDistribution::kCyclic
               ? local * ranks + owner
           : distribution_ == GlobalArrayDistribution::kBlock
               ? PartitionOffset(tiles_, ranks, owner) + local
               : local;
  }
  std::size_t LocalBytes() const noexcept {
    return data_.size_bytes();
  }
  std::span<const T> LocalStorage() const {
    ArrayRequire(has_payload_, ArrayErrorCode::kLayout);
    return data_;
  }
  bool RemoteAccessOpen() const noexcept {
    return remote_open_;
  }
  void ReadTileInto(std::size_t tile, std::span<T> output) const {
    TransferTile<GlobalArrayTileTransfer::kRead>(tile, output);
  }

 private:
#if defined(AUTOQC_USE_MPI)
  // Element count preceding this tile in lexicographic order. Each earlier
  // slab spans all trailing axes. The product was checked at construction.
  std::size_t TilePrefix(std::size_t tile) const {
    std::size_t prefix = 0, slab = 1;
    for (auto axis = rank; axis-- > 0;) {
      const auto i = tile % tile_counts_[axis];
      tile /= tile_counts_[axis];
      const auto edges = Boundaries(axis);
      prefix = prefix * (edges[i + 1] - edges[i]) + edges[i] * slab;
      slab *= shape_[axis];
    }
    return prefix;
  }

  std::size_t RemoteDisplacement(std::size_t tile, int owner) const {
    if (uniform_tile_elements_) {
      const auto index = distribution_ == GlobalArrayDistribution::kCyclic
                             ? tile / as<std::size_t>(context_.Size())
                             : tile - TileIdForRank(0, owner);
      return index * uniform_tile_elements_;
    }
    if (distribution_ == GlobalArrayDistribution::kBlock) {
      return TilePrefix(tile) - TilePrefix(TileIdForRank(0, owner));
    }
    if (context_.Size() == 2) {
      // Among the preceding tiles, exactly ceil(tile / 2) are local.
      return TilePrefix(tile) - offsets_[tile / 2 + tile % 2];
    }
    std::size_t displacement = 0;
    for (std::size_t i = 0; TileIdForRank(i, owner) != tile; ++i) {
      displacement = ArraySizeAdd(
          displacement, ArrayProduct(TileShape(TileIdForRank(i, owner))));
    }
    return displacement;
  }

  bool TryReadRemoteTile(
      std::size_t tile, std::span<T> output, GlobalArrayReadBatch& batch,
      std::size_t offset = 0, bool range = false,
      const GlobalArrayReadPattern<T>* pattern = nullptr) const {
    const auto transfer = context_.Policy().transfer_bytes / sizeof(T);
    if (output.empty() || output.size() > transfer ||
        output.size() > as<std::size_t>(std::numeric_limits<int>::max()) ||
        IsLocal(tile)) {
      return false;
    }
    context_.CheckThread();
    ArrayRequire(&batch.context_ == &context_ && remote_open_ && has_payload_ &&
                     state_ == GlobalArrayState::kComplete,
                 ArrayErrorCode::kLayout);
    const auto elements = ArrayProduct(TileShape(tile));
    const auto extent = pattern ? pattern->extent_ : output.size();
    ArrayRequire(range ? offset <= elements && extent <= elements - offset
                       : output.size() == elements,
                 ArrayErrorCode::kShape);
    ArrayRequire(!pattern || (&pattern->context_ == &context_ &&
                              pattern->type_ != MPI_DATATYPE_NULL &&
                              pattern->elements_ == output.size()),
                 ArrayErrorCode::kLayout);
    CheckScratch(std::as_bytes(output));
    const auto owner = Owner(tile);
    batch.Get(output, static_cast<int>(output.size()), owner,
              static_cast<MPI_Aint>(window_offset_ +
                                    RemoteDisplacement(tile, owner) + offset),
              window_, pattern ? pattern->type_ : MPI_DATATYPE_NULL);
    return true;
  }
#endif

  template <GlobalArrayTileTransfer mode, bool partial = false>
  void TransferTile(std::size_t tile,
                    std::span<std::conditional_t<
                        mode == GlobalArrayTileTransfer::kRead, T, const T>>
                        values,
                    std::size_t offset = 0) const {
    constexpr bool write = mode != GlobalArrayTileTransfer::kRead;
    constexpr bool add = mode == GlobalArrayTileTransfer::kAdd;
    context_.CheckThread();
    ArrayRequire(
        has_payload_ && state_ == GlobalArrayState::kComplete &&
            (!write || distribution_ != GlobalArrayDistribution::kReplicated),
        ArrayErrorCode::kLayout);
    const auto elements = ArrayProduct(TileShape(tile));
    if constexpr (partial) {
      static_assert(mode == GlobalArrayTileTransfer::kPut);
      ArrayRequire(offset <= elements && values.size() <= elements - offset,
                   ArrayErrorCode::kBounds);
    } else {
      ArrayRequire(values.size() == elements, ArrayErrorCode::kShape);
    }
    CheckScratch(std::as_bytes(values));
    const auto local = IsLocal(tile);
    if (local && (!write || context_.Size() == 1)) {
      const auto [start, count] = LocalRange(tile);
      if constexpr (add) {
        for (std::size_t i = 0; i < count; ++i) {
          data_[start + i] += values[i];
        }
      } else if constexpr (write) {
        std::copy(values.begin(), values.end(), data_.data() + start + offset);
      } else {
        std::copy_n(data_.data() + start, count, values.begin());
      }
      return;
    }
    ArrayRequire(remote_open_, ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    const auto owner = Owner(tile);
    const auto displacement =
        local ? LocalRange(tile).first : RemoteDisplacement(tile, owner);
    const auto transfer = context_.Policy().transfer_bytes / sizeof(T);
    ArrayRequire(transfer != 0, ArrayErrorCode::kWorkspace);
    for (std::size_t base = 0; base < values.size();) {
      const auto count = ArrayMpiCount(values.size() - base, transfer);
      const auto at =
          static_cast<MPI_Aint>(window_offset_ + displacement + offset + base);
      if constexpr (add) {
        context_.CheckTransport(MPI_Accumulate(
            values.data() + base, count, ArrayMpiType<T>(), owner, at, count,
            ArrayMpiType<T>(), MPI_SUM, window_));
      } else if constexpr (write) {
        context_.CheckTransport(MPI_Put(values.data() + base, count,
                                        ArrayMpiType<T>(), owner, at, count,
                                        ArrayMpiType<T>(), window_));
      } else {
        context_.CheckTransport(MPI_Get(values.data() + base, count,
                                        ArrayMpiType<T>(), owner, at, count,
                                        ArrayMpiType<T>(), window_));
      }
      base += as<std::size_t>(count);
    }
    if constexpr (mode == GlobalArrayTileTransfer::kStage) {
      context_.CheckTransport(MPI_Win_flush_local(owner, window_));
    } else {
      context_.CheckTransport(MPI_Win_flush(owner, window_));
    }
#endif
  }

 public:
  void OpenRemoteAccess() const {
    RemoteEntry(GlobalArrayOperation::kOpenRemote);
    context_.Require(
        has_payload_ && !remote_open_ && state_ == GlobalArrayState::kComplete,
        ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    if (context_.Size() > 1) {
      context_.Validate([&] {
        ArrayRequire(data_.size_bytes() <=
                         as<std::size_t>(std::numeric_limits<MPI_Aint>::max()),
                     ArrayErrorCode::kOverflow);
      });
      context_.CheckTransport(MPI_Win_create(
          data_.data(), static_cast<MPI_Aint>(data_.size_bytes()), sizeof(T),
          MPI_INFO_NULL, context_.Communicator(), &window_));
      context_.CheckTransport(
          MPI_Win_set_errhandler(window_, MPI_ERRORS_RETURN));
      context_.CheckTransport(MPI_Win_lock_all(0, window_));
    }
#endif
    remote_open_ = true;
    Sync();
  }
  void CloseRemoteAccess() const {
    RemoteEntry(GlobalArrayOperation::kCloseRemote);
#if defined(AUTOQC_USE_MPI)
    context_.Require(remote_open_ && !shared_window_, ArrayErrorCode::kBackend);
#else
    context_.Require(remote_open_, ArrayErrorCode::kBackend);
#endif
    Sync();
#if defined(AUTOQC_USE_MPI)
    if (window_ != MPI_WIN_NULL) {
      context_.CheckTransport(MPI_Win_unlock_all(window_));
      context_.CheckTransport(MPI_Win_free(&window_));
    }
#endif
    remote_open_ = false;
  }
  // Publish local writes, join completed origin transfers, then acquire remote
  // writes. Call between local kernels and remote access, never concurrently.
  void Sync() const {
    RemoteEntry(GlobalArrayOperation::kSync);
    context_.Require(remote_open_, ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    if (window_ != MPI_WIN_NULL) {
      PublishGlobalArrayWindow(context_, window_);
    }
#endif
  }

  void PublishLocalWrites() const {
    context_.CheckThread();
    const bool valid = remote_open_;
#if defined(AUTOQC_USE_MPI)
    if (valid && window_ != MPI_WIN_NULL) {
      context_.CheckTransport(MPI_Win_sync(window_));
    }
#endif
    if (const auto error = context_.Enter(
            ExecutionContext::Protocol::kPublishArrayLocalWrites, {identity_},
            valid ? 0 : as<unsigned>(ArrayErrorCode::kBackend) + 1)) {
      throw ArrayError(as<ArrayErrorCode>(error - 1));
    }
  }

 private:
  template <class, std::size_t>
  friend class GlobalArrayView;
  template <bool read, bool group_rows = false, class U, std::size_t local_rank>
  GlobalArrayTransferCounts Transfer(std::span<const std::size_t> origin,
                                     NDArray<U, local_rank> local,
                                     std::span<T> workspace,
                                     bool conjugated) const {
    static_assert(std::is_same_v<std::remove_const_t<U>, T>);
    context_.CheckThread();
    ArrayRequire(remote_open_ && state_ == GlobalArrayState::kComplete,
                 ArrayErrorCode::kBackend);
    ArrayRequire(origin.size() == rank && local.Rank() == rank);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      ArrayRequire(origin[axis] <= shape_[axis] &&
                       local.shape()[axis] <= shape_[axis] - origin[axis],
                   ArrayErrorCode::kBounds);
    }
    if constexpr (read) {
      ArrayRequire(local.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    }
    ArrayCheckScratch(workspace, local);
    const std::array control{
        std::as_bytes(origin), std::as_bytes(std::span(boundaries_)),
        std::as_bytes(std::span(offsets_)), std::as_bytes(std::span(this, 1)),
        std::as_bytes(std::span(&context_, 1))};
    for (const auto region : control) {
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                       region.data(), region.size()) &&
                       !ArrayRangesOverlap(local.StorageBegin(),
                                           local.MaxStorageSpan() * sizeof(T),
                                           region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
    ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                     data_.data(), data_.size_bytes()) &&
                     !ArrayRangesOverlap(local.StorageBegin(),
                                         local.MaxStorageSpan() * sizeof(T),
                                         data_.data(), data_.size_bytes()),
                 ArrayErrorCode::kAliasing);
    GlobalArrayTransferCounts counts;
    if (!local.Size()) {
      return counts;
    }
    ArrayRequire(
        !workspace.empty() && context_.Policy().transfer_bytes >= sizeof(T),
        ArrayErrorCode::kWorkspace);
    for (int process = 0; process < context_.Size(); ++process) {
      if constexpr (read) {
        if (distribution_ == GlobalArrayDistribution::kReplicated &&
            process != 0) {
          continue;
        }
      }
      std::size_t offset = 0;
      for (std::size_t i = 0; i < TileCountForRank(process); ++i) {
        const auto tile = TileIdForRank(i, process);
        const auto tile_origin = TileOrigin(tile), tile_shape = TileShape(tile);
        std::array<std::size_t, rank> begin{}, extent{}, index{};
        for (std::size_t axis = 0; axis < rank; ++axis) {
          begin[axis] = std::max(origin[axis], tile_origin[axis]);
          const auto end = std::min(origin[axis] + local.shape()[axis],
                                    tile_origin[axis] + tile_shape[axis]);
          extent[axis] = end > begin[axis] ? end - begin[axis] : 0;
        }
        const auto elements = ArrayProduct(extent);
#if defined(AUTOQC_USE_MPI)
        if constexpr (group_rows) {
          constexpr auto max_int =
              as<std::size_t>(std::numeric_limits<int>::max());
          const auto cap =
              std::min(max_int, context_.Policy().transfer_bytes / sizeof(T));
          if (window_ != MPI_WIN_NULL && elements && extent[0] > 1 &&
              extent[1] <= cap / 2 && local.strides()[1] == 1 &&
              local.strides()[0] >= as<std::ptrdiff_t>(extent[1]) &&
              as<std::size_t>(local.strides()[0]) <= max_int &&
              tile_shape[1] <= max_int &&
              (read ? !conjugated : !local.IsConjugated())) {
            const auto remote = (begin[0] - tile_origin[0]) * tile_shape[1] +
                                begin[1] - tile_origin[1];
            const auto position = local.Offset(
                std::array{begin[0] - origin[0], begin[1] - origin[1]});
            const auto local_stride = local.strides()[0];
            const auto type = ArrayMpiType<T>();
            const auto column_count = static_cast<int>(extent[1]);
            for (std::size_t row = 0; row < extent[0];) {
              const auto rows = std::min(extent[0] - row, cap / extent[1]);
              const auto row_count = static_cast<int>(rows);
              MPI_Datatype origin_type = MPI_DATATYPE_NULL;
              MPI_Datatype target_type = MPI_DATATYPE_NULL;
              context_.CheckTransport(MPI_Type_vector(
                  row_count, column_count, static_cast<int>(local_stride), type,
                  &origin_type));
              context_.CheckTransport(MPI_Type_vector(
                  row_count, column_count, static_cast<int>(tile_shape[1]),
                  type, &target_type));
              context_.CheckTransport(MPI_Type_commit(&origin_type));
              context_.CheckTransport(MPI_Type_commit(&target_type));
              const auto displacement = static_cast<MPI_Aint>(
                  window_offset_ + offset + remote + row * tile_shape[1]);
              auto* data = local.data() + position +
                           as<std::ptrdiff_t>(row) * local_stride;
              if constexpr (read) {
                context_.CheckTransport(MPI_Get(data, 1, origin_type, process,
                                                displacement, 1, target_type,
                                                window_));
              } else {
                context_.CheckTransport(MPI_Put(data, 1, origin_type, process,
                                                displacement, 1, target_type,
                                                window_));
              }
              context_.CheckTransport(MPI_Win_flush(process, window_));
              context_.CheckTransport(MPI_Type_free(&target_type));
              context_.CheckTransport(MPI_Type_free(&origin_type));
              ++counts.fragments;
              ++counts.flushes;
              row += rows;
            }
            offset += ArrayProduct(tile_shape);
            continue;
          }
        }
#endif
        for (std::size_t first = 0; first < elements;) {
          auto linear = first;
          std::size_t remote = 0;
          for (std::size_t axis = rank; axis-- > 0;) {
            index[axis] = begin[axis] + linear % extent[axis];
            linear /= extent[axis];
          }
          for (std::size_t axis = 0; axis < rank; ++axis) {
            remote =
                remote * tile_shape[axis] + index[axis] - tile_origin[axis];
            index[axis] -= origin[axis];
          }
          const auto width = std::min(
              {workspace.size(), context_.Policy().transfer_bytes / sizeof(T),
               extent.back() - first % extent.back(),
               as<std::size_t>(std::numeric_limits<int>::max())});
          const auto position = local.Offset(index);
          if constexpr (!read) {
            for (std::size_t j = 0; j < width; ++j) {
              workspace[j] = local.Read(position + as<std::ptrdiff_t>(j) *
                                                       local.strides().back());
            }
          }
#if defined(AUTOQC_USE_MPI)
          if (window_ != MPI_WIN_NULL) {
            const auto displacement =
                static_cast<MPI_Aint>(window_offset_ + offset + remote);
            const int count = static_cast<int>(width);
            if constexpr (read) {
              context_.CheckTransport(
                  MPI_Get(workspace.data(), count, ArrayMpiType<T>(), process,
                          displacement, count, ArrayMpiType<T>(), window_));
            } else {
              context_.CheckTransport(
                  MPI_Put(workspace.data(), count, ArrayMpiType<T>(), process,
                          displacement, count, ArrayMpiType<T>(), window_));
            }
            context_.CheckTransport(MPI_Win_flush(process, window_));
            if constexpr (group_rows) {
              ++counts.flushes;
            }
          } else
#endif
          {
            if constexpr (read) {
              std::copy_n(data_.data() + offset + remote, width,
                          workspace.data());
            } else {
              std::copy_n(workspace.data(), width,
                          data_.data() + offset + remote);
            }
          }
          if constexpr (read) {
            for (std::size_t j = 0; j < width; ++j) {
              local.data()[position +
                           as<std::ptrdiff_t>(j) * local.strides().back()] =
                  conjugated ? ArrayConjugate(workspace[j]) : workspace[j];
            }
          }
          first += width;
          if constexpr (group_rows) {
            ++counts.fragments;
          }
        }
        offset += ArrayProduct(tile_shape);
      }
    }
    return counts;
  }

  void GetRowElements(std::size_t row, std::span<const std::size_t> columns,
                      std::span<T> output, bool conjugated) const
    requires(rank == 2)
  {
    context_.CheckThread();
    ArrayRequire(remote_open_ && state_ == GlobalArrayState::kComplete,
                 ArrayErrorCode::kBackend);
    ArrayRequire(output.size() == columns.size(), ArrayErrorCode::kShape);
    ArrayRequire(row < shape_[0] &&
                     (columns.empty() ||
                      (columns.back() < shape_[1] &&
                       std::ranges::adjacent_find(
                           columns, [](auto a, auto b) { return a >= b; }) ==
                           columns.end())),
                 ArrayErrorCode::kBounds);
    CheckScratch(std::as_bytes(output));
    ArrayRequire(!ArrayRangesOverlap(columns.data(), columns.size_bytes(),
                                     output.data(), output.size_bytes()),
                 ArrayErrorCode::kAliasing);
    if (columns.empty()) {
      return;
    }
    const auto transfer = context_.Policy().transfer_bytes / sizeof(T);
    ArrayRequire(transfer, ArrayErrorCode::kWorkspace);
    for (int process = 0; process < context_.Size(); ++process) {
      std::size_t offset = 0;
      for (std::size_t i = 0; i < TileCountForRank(process); ++i) {
        const auto tile = TileIdForRank(i, process);
        const auto origin = TileOrigin(tile);
        const auto extent = TileShape(tile);
        const auto start = offset;
        offset += extent[0] * extent[1];
        if (row < origin[0] || row - origin[0] >= extent[0]) {
          continue;
        }
        const auto first = std::ranges::lower_bound(columns, origin[1]);
        const auto last =
            std::lower_bound(first, columns.end(), origin[1] + extent[1]);
        const auto width = std::size_t(last - first);
        if (!width) {
          continue;
        }
        const auto values =
            output.subspan(std::size_t(first - columns.begin()), width);
        const auto base = start + (row - origin[0]) * extent[1];
#if defined(AUTOQC_USE_MPI)
        if (window_ != MPI_WIN_NULL && process != context_.Rank()) {
          // A datatype collects only the requested elements. Its metadata is
          // bounded and released after the origin buffer completes.
          std::array<MPI_Aint, 128> displacements;
          for (auto done = 0UZ; done < width;) {
            const auto size =
                std::min({width - done, transfer, displacements.size()});
            const auto col = first[done];
            const auto count = static_cast<int>(size);
            const auto displacement =
                static_cast<MPI_Aint>(base + col - origin[1]);
            const auto scalar = ArrayMpiType<T>();
            MPI_Datatype datatype = scalar;
            const bool indirect = first[done + size - 1] - col != size - 1;
            if (indirect) {
              for (auto j = 0UZ; j < size; ++j) {
                displacements[j] =
                    static_cast<MPI_Aint>((first[done + j] - col) * sizeof(T));
              }
              context_.CheckTransport(MPI_Type_create_hindexed_block(
                  count, 1, displacements.data(), scalar, &datatype));
              context_.CheckTransport(MPI_Type_commit(&datatype));
            }
            context_.CheckTransport(
                MPI_Get(values.data() + done, count, scalar, process,
                        displacement, indirect ? 1 : count, datatype, window_));
            context_.CheckTransport(MPI_Win_flush_local(process, window_));
            if (indirect) {
              context_.CheckTransport(MPI_Type_free(&datatype));
            }
            done += size;
          }
          continue;
        }
#endif
        for (auto j = 0UZ; j < width; ++j) {
          values[j] = data_[base + first[j] - origin[1]];
        }
      }
      if (distribution_ == GlobalArrayDistribution::kReplicated) {
        break;
      }
    }
    if (conjugated) {
      for (auto& value : output) {
        value = ArrayConjugate(value);
      }
    }
  }

 public:
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArrayMultiply(ArraySizeAdd(boundaries_.capacity(), offsets_.capacity()),
                      sizeof(std::size_t)));
  }
  void CheckScratch(std::span<const std::byte> scratch) const {
    const std::array regions{std::as_bytes(std::span(this, 1)),
                             std::as_bytes(std::span(&context_, 1)),
                             std::as_bytes(std::span(boundaries_)),
                             std::as_bytes(std::span(offsets_)),
                             std::as_bytes(data_)};
    for (const auto region : regions) {
      ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size(),
                                       region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
  }
  std::size_t LocalTileId(std::size_t local) const {
    ArrayRequire(local < local_tiles_, ArrayErrorCode::kBounds);
    return distribution_ == GlobalArrayDistribution::kCyclic
               ? local * as<std::size_t>(context_.Size()) +
                     as<std::size_t>(context_.Rank())
           : distribution_ == GlobalArrayDistribution::kBlock
               ? local_begin_ + local
               : local;
  }
  int Owner(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    if (distribution_ == GlobalArrayDistribution::kReplicated) {
      return 0;
    }
    if (distribution_ == GlobalArrayDistribution::kCyclic) {
      return static_cast<int>(tile % as<std::size_t>(context_.Size()));
    }
    const auto processes = as<std::size_t>(context_.Size());
    const auto quotient = tiles_ / processes, remainder = tiles_ % processes;
    if (quotient == 0) {
      return static_cast<int>(tile);
    }
    const auto high = quotient * remainder + remainder;
    return static_cast<int>(tile < high ? tile / (quotient + 1)
                                        : remainder + (tile - high) / quotient);
  }
  bool IsLocal(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    return distribution_ == GlobalArrayDistribution::kReplicated ||
           Owner(tile) == context_.Rank();
  }
  std::array<std::size_t, rank> Coordinates(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    std::array<std::size_t, rank> result{};
    for (std::size_t axis = rank; axis > 0; --axis) {
      result[axis - 1] = tile % tile_counts_[axis - 1];
      tile /= tile_counts_[axis - 1];
    }
    return result;
  }
  std::size_t TileId(const std::array<std::size_t, rank>& coordinates) const {
    std::size_t tile = 0;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      ArrayRequire(coordinates[axis] < tile_counts_[axis],
                   ArrayErrorCode::kBounds);
      tile = tile * tile_counts_[axis] + coordinates[axis];
    }
    return tile;
  }
  std::array<std::size_t, rank> TileOrigin(std::size_t tile) const {
    auto coordinates = Coordinates(tile);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      coordinates[axis] = Boundaries(axis)[coordinates[axis]];
    }
    return coordinates;
  }
  std::array<std::size_t, rank> TileShape(std::size_t tile) const {
    auto coordinates = Coordinates(tile);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto boundaries = Boundaries(axis);
      const auto index = coordinates[axis];
      coordinates[axis] = boundaries[index + 1] - boundaries[index];
    }
    return coordinates;
  }
  void RetainBorrow() const noexcept {
    if (borrows_.fetch_add(1, std::memory_order_relaxed) ==
        std::numeric_limits<std::size_t>::max()) {
      std::terminate();
    }
  }
  void ReleaseBorrow() const noexcept {
    if (!borrows_.fetch_sub(1, std::memory_order_relaxed)) {
      std::terminate();
    }
  }

 private:
  template <class, std::size_t>
  friend class TileLease;
  void RemoteEntry(GlobalArrayOperation operation) const {
    context_.MatchWords(std::array<std::uint64_t, 4>{
        as<std::uint64_t>(operation), identity_, rank, ArrayMpiTypeTag<T>()});
  }
  std::pair<std::size_t, std::size_t> LocalRange(std::size_t tile) const {
    ArrayRequire(has_payload_, ArrayErrorCode::kLayout);
    ArrayRequire(tile < tiles_ && IsLocal(tile), ArrayErrorCode::kBounds);
    const auto local = distribution_ == GlobalArrayDistribution::kCyclic
                           ? tile / as<std::size_t>(context_.Size())
                       : distribution_ == GlobalArrayDistribution::kBlock
                           ? tile - local_begin_
                           : tile;
    return {offsets_[local], offsets_[local + 1] - offsets_[local]};
  }
  NDArray<const T, rank> ReadView(std::size_t tile, bool conjugated) const {
    const auto [start, count] = LocalRange(tile);
    const auto shape = TileShape(tile);
    const NDArray<const T, rank> view(data_.subspan(start, count), shape);
    return conjugated ? view.Conjugate() : view;
  }
  NDArray<T, rank> WriteView(std::size_t tile) {
    const auto [start, count] = LocalRange(tile);
    return NDArray<T, rank>(data_.subspan(start, count), TileShape(tile));
  }
  void PrepareBoundaries(const GlobalArraySpec<rank>& spec) {
    ArrayRequire(distribution_ <= GlobalArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    const auto elements = ArrayProduct(shape_);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      axis_offsets_[axis] = boundaries_.size();
      auto supplied = spec.boundaries[axis];
      if (!supplied.empty()) {
        ArrayRequire(supplied.front() == 0 && supplied.back() == shape_[axis]);
        for (std::size_t i = 1; i < supplied.size(); ++i) {
          ArrayRequire(supplied[i] > supplied[i - 1]);
        }
        boundaries_.insert(boundaries_.end(), supplied.begin(), supplied.end());
      } else {
        ArrayRequire(spec.tile_shape[axis] != 0, ArrayErrorCode::kShape);
        boundaries_.push_back(0);
        for (std::size_t base = 0; base < shape_[axis];) {
          base += std::min(spec.tile_shape[axis], shape_[axis] - base);
          boundaries_.push_back(base);
        }
      }
      tile_counts_[axis] = boundaries_.size() - axis_offsets_[axis] - 1;
    }
    axis_offsets_[rank] = boundaries_.size();
    tiles_ = ArrayProduct(tile_counts_);
#if defined(AUTOQC_USE_MPI)
    if (has_payload_ && context_.Size() > 1 && tiles_) {
      for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto edges = Boundaries(axis);
        const auto width = edges[1] - edges[0];
        if (shape_[axis] % width ||
            shape_[axis] / width != tile_counts_[axis] ||
            (!spec.boundaries[axis].empty() &&
             std::ranges::adjacent_find(edges, [width](auto a, auto b) {
               return b - a != width;
             }) != edges.end())) {
          return;
        }
      }
      uniform_tile_elements_ = elements / tiles_;
    }
#else
    (void)elements;
#endif
  }
  ExecutionContext& context_;
  BudgetAllocator<false> budget_;
  PmrResource resource_;
  std::pmr::vector<std::size_t> boundaries_, offsets_;
  [[maybe_unused]] std::size_t uniform_tile_elements_ = 0;
  Buffer<T> owner_;
  std::span<T> data_;
  std::array<std::size_t, rank> shape_, tile_counts_{};
  std::array<std::size_t, rank + 1> axis_offsets_{};
  GlobalArrayDistribution distribution_;
  GlobalArrayState state_;
  bool has_payload_;
  std::size_t tiles_ = 0, local_tiles_ = 0, local_begin_ = 0;
  std::uint64_t identity_ = 0;
  mutable std::atomic<std::size_t> borrows_{0};
  mutable bool remote_open_ = false;
#if defined(AUTOQC_USE_MPI)
  mutable MPI_Win window_ = MPI_WIN_NULL;
  mutable std::size_t window_offset_ = 0;
  mutable bool shared_window_ = false;
#endif
};

template <class T, std::size_t rank>
class TileLease {
 public:
  TileLease(const TileLease&) = delete;
  TileLease& operator=(const TileLease&) = delete;
  ~TileLease() {
    storage_->ReleaseBorrow();
  }
  const NDArray<T, rank>& View() const noexcept {
    return view_;
  }

 private:
  template <class, std::size_t>
  friend class GlobalArrayView;
  template <class U, std::size_t r>
  friend TileLease<U, r> GlobalArrayWriteTile(GlobalArrayView<U, r>,
                                              std::size_t);
  TileLease(const GlobalArrayView<T, rank>& tensor, std::size_t tile)
      : storage_(tensor.storage_), view_([&] {
          if constexpr (std::is_const_v<T>) {
            return storage_->ReadView(tile, tensor.conjugated_);
          } else {
            return storage_->WriteView(tile);
          }
        }()) {
    storage_->RetainBorrow();
  }
  typename GlobalArrayView<T, rank>::StoragePointer storage_;
  NDArray<T, rank> view_;
};

template <class T, std::size_t rank>
TileLease<const typename GlobalArrayView<T, rank>::ValueType, rank>
GlobalArrayView<T, rank>::LocalTile(std::size_t tile) const {
  (void)Descriptor();
  return TileLease<const ValueType, rank>(AsConst(), tile);
}
template <class T, std::size_t rank>
TileLease<T, rank> GlobalArrayView<T, rank>::WriteLocalTile(
    std::size_t tile) const
  requires(!std::is_const_v<T>)
{
  ArrayRequire(
      Descriptor().Distribution() != GlobalArrayDistribution::kReplicated ||
          Descriptor().State() == GlobalArrayState::kPartialSum,
      ArrayErrorCode::kLayout);
  return TileLease<T, rank>(*this, tile);
}
// Internal entry for already admitted collective updates, including replica
// I/O.
template <class T, std::size_t rank>
static TileLease<T, rank> GlobalArrayWriteTile(GlobalArrayView<T, rank> view,
                                               std::size_t tile) {
  (void)view.Descriptor();
  return TileLease<T, rank>(view, tile);
}

// Only this handle owns the immovable descriptor; moving it preserves leases
// and PMR allocator addresses. Destruction is local and requires closed RMA.
template <class T, std::size_t rank>
class GlobalArray {
 public:
  static GlobalArrayRequirements Query(const ExecutionContext& context,
                                       const GlobalArraySpec<rank>& spec) {
    return GlobalArrayDescriptor<T, rank>::Query(context, spec);
  }
  static constexpr GlobalArrayRequirements Query(
      const GlobalArraySpec<rank>& spec, std::size_t ranks,
      std::size_t process) {
    return GlobalArrayDescriptor<T, rank>::Query(spec, ranks, process);
  }
  GlobalArray(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<rank>& spec,
              std::size_t limit = kMaxAllocation)
      : GlobalArray(context, allocator, spec, {}, GlobalArrayBacking::kOwned,
                    limit) {}
  GlobalArray(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<rank>& spec, std::span<T> payload,
              std::size_t limit = kMaxAllocation)
      : GlobalArray(context, allocator, spec, payload,
                    GlobalArrayBacking::kBorrowed, limit) {}
  static GlobalArrayRequirements QueryLayout(
      const ExecutionContext& context, const GlobalArraySpec<rank>& spec) {
    return GlobalArrayDescriptor<T, rank>::Query(context, spec, false);
  }
  // Keeps collective identity and tile ownership for an external provider.
  // LocalTile/ReadTile/RemoteAccess require ordinary numerical storage.
  static GlobalArray Layout(ExecutionContext& context, Allocator allocator,
                            const GlobalArraySpec<rank>& spec,
                            std::size_t limit = kMaxAllocation) {
    return GlobalArray(context, allocator, spec, {},
                       GlobalArrayBacking::kLayout, limit);
  }
  GlobalArray(const GlobalArray&) = delete;
  GlobalArray& operator=(const GlobalArray&) = delete;
  GlobalArray(GlobalArray&& other) noexcept
      : backing_(std::move(other.backing_)),
        descriptor_(std::exchange(other.descriptor_, nullptr)) {}
  GlobalArray& operator=(GlobalArray&& other) noexcept {
    if (this != &other) {
      if (descriptor_) {
        std::destroy_at(descriptor_);
      }
      backing_ = std::move(other.backing_);
      descriptor_ = std::exchange(other.descriptor_, nullptr);
    }
    return *this;
  }
  ~GlobalArray() {
    if (descriptor_) {
      std::destroy_at(descriptor_);
    }
  }
  GlobalArrayView<T, rank> Handle() {
    return GlobalArrayView<T, rank>(descriptor_);
  }
  GlobalArrayView<const T, rank> Handle() const {
    return GlobalArrayView<const T, rank>(descriptor_);
  }
  const GlobalArrayDescriptor<T, rank>& Descriptor() const {
    return Handle().Descriptor();
  }
  std::size_t LocalBytes() const {
    return Descriptor().LocalBytes();
  }
  std::size_t MetadataBytes() const {
    return Descriptor().MetadataBytes();
  }
  std::size_t LocalTileCount() const {
    return Descriptor().LocalTileCount();
  }
  std::size_t LocalTileId(std::size_t i) const {
    return Descriptor().LocalTileId(i);
  }
  std::size_t TileCount() const {
    return Descriptor().TileCount();
  }
  int Owner(std::size_t i) const {
    return Descriptor().Owner(i);
  }

 private:
  GlobalArray(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<rank>& spec, std::span<T> payload,
              GlobalArrayBacking backing, std::size_t limit) {
    limit = std::min(limit, context.MemoryLimit());
    GlobalArrayRequirements required;
    context.Validate([&] {
      required = backing == GlobalArrayBacking::kLayout
                     ? QueryLayout(context, spec)
                     : Query(context, spec);
      const auto needed = backing == GlobalArrayBacking::kBorrowed
                              ? required.metadata_bytes
                              : required.TotalBytes();
      ArrayRequire(required.TotalBytes() <= limit &&
                       needed <= allocator.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      auto memory = Buffer<std::byte>::CreateForOverwrite(
          allocator, sizeof(GlobalArrayDescriptor<T, rank>),
          std::max(kDefaultAlignment, alignof(GlobalArrayDescriptor<T, rank>)));
      ArrayRequire(static_cast<bool>(memory), ArrayErrorCode::kWorkspace);
      backing_ = std::move(memory).Value();
    });
    auto* pointer =
        reinterpret_cast<GlobalArrayDescriptor<T, rank>*>(backing_.Data());
    // Coordinate allocation before the descriptor constructor enters MPI.
    using Key = typename GlobalArrayDescriptor<T, rank>::ConstructionKey;
    descriptor_ = std::construct_at(pointer, Key{}, context, allocator, spec,
                                    backing, payload, required, limit);
  }
  Buffer<std::byte> backing_;
  GlobalArrayDescriptor<T, rank>* descriptor_ = nullptr;
};

#if defined(AUTOQC_USE_MPI)
// Bind disjoint arrays in one rank-local arena. Array offsets, in elements,
// agree across ranks. Keep the view bindings and arena live through Close.
template <MpiArrayScalar T, class View, std::size_t n>
class GlobalArrayRemoteGroup {
 public:
  GlobalArrayRemoteGroup(ExecutionContext& context, std::span<T> arena,
                         std::span<const View, n> arrays,
                         std::span<const std::size_t, n> offsets)
      : context_(context), arena_(arena), arrays_(arrays), offsets_(offsets) {}
  GlobalArrayRemoteGroup(const GlobalArrayRemoteGroup&) = delete;
  GlobalArrayRemoteGroup& operator=(const GlobalArrayRemoteGroup&) = delete;
  ~GlobalArrayRemoteGroup() {
    if (IsOpen()) {
      std::terminate();
    }
  }
  bool IsOpen() const {
    return window_ != MPI_WIN_NULL;
  }

  void Open() {
    std::array<std::uint64_t, 1 + 2 * n> words{
        std::to_underlying(GlobalArrayOperation::kOpenRemoteGroup)};
    context_.Validate([&] {
      ArrayRequire(
          !IsOpen() && context_.Size() > 1 &&
              arena_.size_bytes() <=
                  as<std::size_t>(std::numeric_limits<MPI_Aint>::max()),
          ArrayErrorCode::kLayout);
      std::size_t end = 0;
      Visit([&](const auto& d, std::size_t slot) {
        const auto offset = offsets_[slot];
        ArrayRequire(&d.Context() == &context_ && d.has_payload_ &&
                         !d.remote_open_ &&
                         d.state_ == GlobalArrayState::kComplete &&
                         offset >= end && offset <= arena_.size() &&
                         d.data_.size() <= arena_.size() - offset,
                     ArrayErrorCode::kLayout);
        ArrayRequire(d.data_.data() == arena_.subspan(offset).data(),
                     ArrayErrorCode::kAliasing);
        end = offset + d.data_.size();
        words[1 + 2 * slot] = d.Identity();
        words[2 + 2 * slot] = offset;
      });
    });
    context_.MatchWords(words);
    identity_ = context_.NewIdentity();
    context_.CheckTransport(MPI_Win_create(
        arena_.data(), static_cast<MPI_Aint>(arena_.size_bytes()), sizeof(T),
        MPI_INFO_NULL, context_.Communicator(), &window_));
    context_.CheckTransport(MPI_Win_set_errhandler(window_, MPI_ERRORS_RETURN));
    context_.CheckTransport(MPI_Win_lock_all(0, window_));
    Visit([&](const auto& d, std::size_t slot) {
      d.window_ = window_;
      d.window_offset_ = offsets_[slot];
      d.shared_window_ = d.remote_open_ = true;
    });
    context_.RetainResource();
    PublishGlobalArrayWindow(context_, window_);
  }

  void Sync() const {
    Enter(GlobalArrayOperation::kSyncRemoteGroup);
    PublishGlobalArrayWindow(context_, window_);
  }
  void Close() {
    Enter(GlobalArrayOperation::kCloseRemoteGroup);
    PublishGlobalArrayWindow(context_, window_);
    context_.CheckTransport(MPI_Win_unlock_all(window_));
    context_.CheckTransport(MPI_Win_free(&window_));
    Visit([](const auto& d, std::size_t) {
      d.window_ = MPI_WIN_NULL;
      d.window_offset_ = 0;
      d.shared_window_ = d.remote_open_ = false;
    });
    context_.ReleaseResource();
  }

 private:
  void Visit(const auto& visit) const {
    for (std::size_t i = 0; i < n; ++i) {
      std::visit(
          [&](auto view) {
            if (view.IsBound()) {
              visit(view.Descriptor(), i);
            }
          },
          arrays_[i]);
    }
  }
  void Enter(GlobalArrayOperation operation) const {
    context_.MatchWords(
        std::array<std::uint64_t, 2>{std::to_underlying(operation), identity_});
    context_.Require(IsOpen(), ArrayErrorCode::kBackend);
  }
  ExecutionContext& context_;
  std::span<T> arena_;
  std::span<const View, n> arrays_;
  std::span<const std::size_t, n> offsets_;
  MPI_Win window_ = MPI_WIN_NULL;
  std::uint64_t identity_ = 0;
};
#endif

template <class T, std::size_t rank>
static void GlobalArrayBegin(ExecutionContext& context,
                             GlobalArrayOperation operation,
                             GlobalArrayView<T, rank> tensor) {
  context.MatchWords(
      std::array<std::uint64_t, 3>{as<std::uint64_t>(operation), rank,
                                   ArrayMpiTypeTag<std::remove_const_t<T>>()});
  context.Validate([&] {
    ArrayRequire(tensor.IsBound() && &tensor.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      tensor.Descriptor().Identity(), tensor.IsConjugated()});
}
template <class T, std::size_t rank>
static void GlobalArrayMatchLayout(
    GlobalArrayView<T, rank> input,
    GlobalArrayView<const std::remove_const_t<T>, rank> other) {
  ArrayRequire(std::ranges::equal(input.Descriptor().Shape(),
                                  other.Descriptor().Shape()));
  ArrayRequire(input.Descriptor().Distribution() ==
               other.Descriptor().Distribution());
  for (std::size_t axis = 0; axis < rank; ++axis) {
    ArrayRequire(std::ranges::equal(input.Descriptor().Boundaries(axis),
                                    other.Descriptor().Boundaries(axis)));
  }
}
template <class T, std::size_t rank, class F>
void MapTiles(ExecutionContext& context, GlobalArrayView<T, rank> tensor,
              F&& function) {
  GlobalArrayBegin(context, GlobalArrayOperation::kMap, tensor);
  const bool replica =
      tensor.Descriptor().Distribution() ==
          GlobalArrayDistribution::kReplicated &&
      tensor.Descriptor().State() == GlobalArrayState::kComplete;
  if constexpr (!std::is_const_v<T>) {
    context.Require(!replica || context.Policy().transfer_bytes >= sizeof(T),
                    ArrayErrorCode::kWorkspace);
  }
  const auto count = !std::is_const_v<T> && replica && context.Rank() != 0
                         ? 0
                         : tensor.Descriptor().LocalTileCount();
  context.Execute(count, [&](std::size_t local, WorkerContext& worker) {
    const auto tile = tensor.Descriptor().LocalTileId(local);
    auto lease = GlobalArrayWriteTile(tensor, tile);
    function(tensor.Descriptor().TileOrigin(tile), lease.View(), worker);
  });
  if constexpr (!std::is_const_v<T>) {
    if (replica) {
      for (std::size_t local = 0; local < tensor.Descriptor().LocalTileCount();
           ++local) {
        auto tile = GlobalArrayWriteTile(
            tensor, tensor.Descriptor().LocalTileId(local));
        context.Broadcast(tile.View().Storage(), 0);
      }
    }
  }
}
template <class T, std::size_t rank>
void Fill(ExecutionContext& context, GlobalArrayView<T, rank> output, T value)
  requires(!std::is_const_v<T>)
{
  GlobalArrayBegin(context, GlobalArrayOperation::kFill, output);
  context.MatchWords(GlobalArrayScalarWords(value));
  context.Execute(output.Descriptor().LocalTileCount(),
                  [&](std::size_t local, WorkerContext&) {
                    auto lease = GlobalArrayWriteTile(
                        output, output.Descriptor().LocalTileId(local));
                    FillInto(lease.View(), value);
                  });
}
template <class A, class T, std::size_t rank>
static void GlobalArrayCopyAxpy(ExecutionContext& context,
                                GlobalArrayView<A, rank> source,
                                GlobalArrayView<T, rank> output, T alpha,
                                bool copy) {
  static_assert(std::is_same_v<std::remove_const_t<A>, T>);
  GlobalArrayBegin(
      context, copy ? GlobalArrayOperation::kCopy : GlobalArrayOperation::kAxpy,
      output);
  context.Validate([&] {
    ArrayRequire(source.IsBound() && &source.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);
    GlobalArrayMatchLayout(output, source.AsConst());
    ArrayRequire(source.Descriptor().State() == output.Descriptor().State(),
                 ArrayErrorCode::kLayout);
    const auto from = source.Descriptor().LocalStorage();
    const auto to = output.Descriptor().LocalStorage();
    ArrayRequire(
        source.Descriptor().Identity() == output.Descriptor().Identity() ||
            !ArrayRangesOverlap(from.data(), from.size_bytes(), to.data(),
                                to.size_bytes()),
        ArrayErrorCode::kAliasing);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      source.Descriptor().Identity(), source.IsConjugated()});
  context.MatchWords(GlobalArrayScalarWords(alpha));
  context.Execute(output.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                            WorkerContext&) {
    const auto tile = output.Descriptor().LocalTileId(local);
    auto from = source.AsConst().LocalTile(tile);
    auto to = GlobalArrayWriteTile(output, tile);
    for (std::size_t i = 0; i < to.View().Size(); ++i) {
      const auto value = from.View().Read(as<std::ptrdiff_t>(i));
      auto& dest = to.View().data()[i];
      dest = copy ? value : dest + alpha * value;
    }
  });
}
template <class A, class T, std::size_t rank>
void Copy(ExecutionContext& context, GlobalArrayView<A, rank> source,
          GlobalArrayView<T, rank> output)
  requires(!std::is_const_v<T>)
{
  GlobalArrayCopyAxpy(context, source, output, T{1}, true);
}
template <class A, class T, std::size_t rank>
void Axpy(ExecutionContext& context, GlobalArrayView<A, rank> source,
          GlobalArrayView<T, rank> output, T alpha)
  requires(!std::is_const_v<T>)
{
  GlobalArrayCopyAxpy(context, source, output, alpha, false);
}

// Finalize replicated local contributions into a distinct Complete array.
// Scratch is bounded; placement may change, but tile boundaries must agree.
template <class A, MpiArrayScalar T, std::size_t rank>
void FinalizeSumInto(ExecutionContext& context,
                     GlobalArrayView<A, rank> partial,
                     GlobalArrayView<T, rank> output,
                     std::span<std::type_identity_t<T>> workspace) {
  static_assert(std::is_same_v<std::remove_const_t<A>, T>);
  GlobalArrayBegin(context, GlobalArrayOperation::kFinalize, output);
  context.Validate([&] {
    ArrayRequire(
        partial.IsBound() && &partial.Descriptor().Context() == &context,
        ArrayErrorCode::kBackend);
    const auto& from = partial.Descriptor();
    const auto& to = output.Descriptor();
    ArrayRequire(from.State() == GlobalArrayState::kPartialSum &&
                     to.State() == GlobalArrayState::kComplete &&
                     from.Shape() == to.Shape(),
                 ArrayErrorCode::kLayout);
    for (std::size_t axis = 0; axis < rank; ++axis) {
      ArrayRequire(
          std::ranges::equal(from.Boundaries(axis), to.Boundaries(axis)),
          ArrayErrorCode::kLayout);
    }
    ArrayRequire((!output.Size() || !workspace.empty()) &&
                     context.Policy().transfer_bytes >= sizeof(T),
                 ArrayErrorCode::kWorkspace);
    (void)ArrayMultiply(workspace.size(), sizeof(T));
    const auto input = from.LocalStorage(), target = to.LocalStorage();
    from.CheckScratch(std::as_bytes(workspace));
    to.CheckScratch(std::as_bytes(workspace));
    ArrayRequire(from.Identity() != to.Identity() &&
                     !ArrayRangesOverlap(input.data(), input.size_bytes(),
                                         target.data(), target.size_bytes()),
                 ArrayErrorCode::kAliasing);
    ArrayRequire(
        ArraySizeAdd(
            ArraySizeAdd(from.LocalBytes(), from.MetadataBytes()),
            ArraySizeAdd(ArraySizeAdd(to.LocalBytes(), to.MetadataBytes()),
                         workspace.size_bytes())) <= context.MemoryLimit(),
        ArrayErrorCode::kWorkspace);
  });
  context.MatchWords(
      std::array<std::uint64_t, 3>{partial.Descriptor().Identity(),
                                   partial.IsConjugated(), workspace.size()});
  for (std::size_t tile = 0; tile < partial.Descriptor().TileCount(); ++tile) {
    auto from = partial.LocalTile(tile);
    for (std::size_t first = 0; first < from.View().Size();) {
      const auto count = std::min(workspace.size(), from.View().Size() - first);
      auto panel = workspace.first(count);
      PackRangeInto(from.View(), first, panel);
      context.Sum(panel);
      if (output.Descriptor().IsLocal(tile)) {
        auto to = GlobalArrayWriteTile(output, tile);
        UnpackRangeInto(panel, first, to.View());
      }
      first += count;
    }
  }
}

template <class T, std::size_t rank>
std::remove_const_t<T> Sum(ExecutionContext& context,
                           GlobalArrayView<T, rank> tensor) {
  GlobalArrayBegin(context, GlobalArrayOperation::kSum, tensor);
  context.Require(tensor.Descriptor().State() == GlobalArrayState::kComplete,
                  ArrayErrorCode::kLayout);
  std::remove_const_t<T> result{};
  if (tensor.Descriptor().Distribution() !=
          GlobalArrayDistribution::kReplicated ||
      context.Rank() == 0) {
    for (std::size_t tile = 0; tile < tensor.Descriptor().LocalTileCount();
         ++tile) {
      auto lease = tensor.LocalTile(tensor.Descriptor().LocalTileId(tile));
      for (std::size_t i = 0; i < lease.View().Size(); ++i) {
        result += lease.View().Read(as<std::ptrdiff_t>(i));
      }
    }
  }
  return context.Sum(result);
}
template <class T, std::size_t rank>
ArrayReal<T> Norm(ExecutionContext& context, GlobalArrayView<T, rank> tensor) {
  GlobalArrayBegin(context, GlobalArrayOperation::kNorm, tensor);
  context.Require(tensor.Descriptor().State() == GlobalArrayState::kComplete,
                  ArrayErrorCode::kLayout);
  using Real = ArrayReal<T>;
  Real scale = 0;
  bool nan = false, infinite = false;
  const bool contributes = tensor.Descriptor().Distribution() !=
                               GlobalArrayDistribution::kReplicated ||
                           context.Rank() == 0;
  const auto visit = [&](auto&& function) {
    if (contributes) {
      for (std::size_t tile = 0; tile < tensor.Descriptor().LocalTileCount();
           ++tile) {
        auto lease = tensor.LocalTile(tensor.Descriptor().LocalTileId(tile));
        for (std::size_t i = 0; i < lease.View().Size(); ++i) {
          function(std::abs(lease.View().Read(as<std::ptrdiff_t>(i))));
        }
      }
    }
  };
  visit([&](Real value) {
    nan = nan || std::isnan(value);
    infinite = infinite || std::isinf(value);
    scale = std::max(scale, value);
  });
  if (context.Sum(as<double>(nan)) != 0) {
    return std::numeric_limits<Real>::quiet_NaN();
  }
  if (context.Sum(as<double>(infinite)) != 0) {
    return std::numeric_limits<Real>::infinity();
  }
  scale = context.Max(scale);
  if (scale == 0) {
    return 0;
  }
  Real squared = 0;
  visit([&](Real value) {
    const Real x = value / scale;
    squared += x * x;
  });
  return scale * std::sqrt(context.Sum(squared));
}

struct GlobalArrayGemmStats {
  std::size_t workspace_bytes = 0;
  std::uint64_t panels = 0, packed_bytes = 0;
  std::uint64_t compute_rounds = 0, local_panels = 0, local_gemm_calls = 0;
  std::size_t max_active_owners = 0;
  double packing_seconds = 0;
};
enum class GlobalArrayGemmSchedule : std::uint8_t {
  kAuto,
  kStreaming,
  kConcurrentOwners,
  kOwnerRows
};

template <class T>
struct GlobalArrayGemmWorkspace {
  std::span<T> left, right, staging_left, staging_right;
};
struct GlobalArrayGemmRequirements {
  std::array<std::size_t, 3> block{};
  std::size_t left = 0, right = 0, pairs = 1;
  std::size_t alignment = kDefaultAlignment;
  std::size_t Bytes() const {
    return ArrayMultiply(ArrayMultiply(ArraySizeAdd(left, right), pairs),
                         element_bytes);
  }
  std::size_t element_bytes = 0;
};

// Rank 2: ik,kj->ij. Rank 4: abij,ijcd->abcd. Physical tiles remain row-major;
// Axis boundaries match except for OwnerRows, which takes whole local rows
// from A and streams the reduction panels using B's row boundaries.
template <MpiArrayScalar T, std::size_t rank>
class GlobalArrayGemmPlan {
  static_assert(rank == 2 || rank == 4);
  static constexpr std::size_t kHalf = rank / 2;

 public:
  // Local query; Auto reports the two-pair upper bound on multiple ranks.
  template <class A, class B>
  static GlobalArrayGemmRequirements Query(
      ExecutionContext& context, GlobalArrayView<A, rank> a,
      GlobalArrayView<B, rank> b, GlobalArrayView<T, rank> c,
      std::array<std::size_t, 3> block = {64, 64, 64},
      GlobalArrayGemmSchedule schedule = GlobalArrayGemmSchedule::kAuto) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    ArrayRequire(c.IsBound() && &c.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);

    ArrayRequire(schedule <= GlobalArrayGemmSchedule::kOwnerRows,
                 ArrayErrorCode::kLayout);
    ArrayRequire(context.Policy().transfer_bytes >= sizeof(T),
                 ArrayErrorCode::kWorkspace);
    ArrayRequire(a.IsBound() && b.IsBound() &&
                     &a.Descriptor().Context() == &context &&
                     &b.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);
    ArrayRequire(a.Descriptor().State() == GlobalArrayState::kComplete &&
                     b.Descriptor().State() == GlobalArrayState::kComplete &&
                     c.Descriptor().State() == GlobalArrayState::kComplete,
                 ArrayErrorCode::kLayout);
    ArrayRequire(c.Descriptor().Identity() != a.Descriptor().Identity() &&
                     c.Descriptor().Identity() != b.Descriptor().Identity(),
                 ArrayErrorCode::kAliasing);
    const auto output = c.Descriptor().LocalStorage();
    for (const auto input :
         {a.Descriptor().LocalStorage(), b.Descriptor().LocalStorage()}) {
      ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                       input.data(), input.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    ArrayRequire(
        c.Descriptor().Distribution() != GlobalArrayDistribution::kReplicated,
        ArrayErrorCode::kLayout);
    const bool owner_rows = schedule == GlobalArrayGemmSchedule::kOwnerRows;
    const bool direct_right = owner_rows && context.Size() == 1 &&
                              (!b.IsConjugated() || std::is_arithmetic_v<T>);
    if (owner_rows) {
      const auto& left = a.Descriptor();
      const auto& right = b.Descriptor();
      const auto& output = c.Descriptor();
      ArrayRequire(rank == 2 && left.Distribution() == output.Distribution() &&
                       left.TileCounts()[1] <= 1 &&
                       right.TileCounts()[1] <= 1 &&
                       output.TileCounts()[1] <= 1 &&
                       left.Shape()[1] == right.Shape()[0] &&
                       (std::is_arithmetic_v<T> || !a.IsConjugated()),
                   ArrayErrorCode::kLayout);
      ArrayRequire(left.Shape()[1] <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
    }
    for (std::size_t axis = 0; axis < kHalf; ++axis) {
      ArrayRequire(
          std::ranges::equal(a.Descriptor().Boundaries(axis),
                             c.Descriptor().Boundaries(axis)) &&
          std::ranges::equal(b.Descriptor().Boundaries(axis + kHalf),
                             c.Descriptor().Boundaries(axis + kHalf)) &&
          (owner_rows ||
           std::ranges::equal(a.Descriptor().Boundaries(axis + kHalf),
                              b.Descriptor().Boundaries(axis))));
    }
    for (auto extent : block) {
      ArrayRequire(extent > 0, ArrayErrorCode::kWorkspace);
    }
    block[0] = std::min(block[0], MaxExtent(c.Descriptor(), 0));
    block[1] = std::min(block[1], MaxExtent(c.Descriptor(), kHalf));
    block[2] =
        std::min(block[2], owner_rows ? MaxExtent(b.Descriptor(), 0)
                                      : MaxExtent(a.Descriptor(), kHalf));
    ArrayRequire(
        MaxExtent(c.Descriptor(), kHalf) <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kOverflow);
    for (auto extent : block) {
      ArrayRequire(extent <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
    }
    const GlobalArrayGemmRequirements required{
        block,
        owner_rows ? 0 : ArrayMultiply(block[0], block[2]),
        direct_right ? 0 : ArrayMultiply(block[2], block[1]),
        context.Size() > 1 && !owner_rows &&
                schedule != GlobalArrayGemmSchedule::kStreaming
            ? std::size_t{2}
            : std::size_t{1},
        kDefaultAlignment,
        sizeof(T)};
    (void)required.Bytes();
    return required;
  }
  template <class A, class B>
  GlobalArrayGemmPlan(
      ExecutionContext& context, Allocator allocator,
      GlobalArrayView<A, rank> a, GlobalArrayView<B, rank> b,
      GlobalArrayView<T, rank> c,
      std::array<std::size_t, 3> block = {64, 64, 64},
      std::size_t workspace_limit = kMaxAllocation,
      GlobalArrayGemmSchedule schedule = GlobalArrayGemmSchedule::kAuto)
      : GlobalArrayGemmPlan(context, allocator, a, b, c, {}, false, block,
                            workspace_limit, schedule) {}
  template <class A, class B>
  GlobalArrayGemmPlan(
      ExecutionContext& context, Allocator allocator,
      GlobalArrayView<A, rank> a, GlobalArrayView<B, rank> b,
      GlobalArrayView<T, rank> c, GlobalArrayGemmWorkspace<T> workspace,
      std::array<std::size_t, 3> block = {64, 64, 64},
      std::size_t workspace_limit = kMaxAllocation,
      GlobalArrayGemmSchedule schedule = GlobalArrayGemmSchedule::kAuto)
      : GlobalArrayGemmPlan(context, allocator, a, b, c, workspace, true, block,
                            workspace_limit, schedule) {}

 private:
  template <class A, class B>
  GlobalArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                      GlobalArrayView<A, rank> a, GlobalArrayView<B, rank> b,
                      GlobalArrayView<T, rank> c,
                      GlobalArrayGemmWorkspace<T> workspace, bool borrowed,
                      std::array<std::size_t, 3> block,
                      std::size_t workspace_limit,
                      GlobalArrayGemmSchedule schedule)
      : context_(context),
        a_(a.AsConst()),
        b_(b.AsConst()),
        c_(c),
        block_(block) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    GlobalArrayBegin(context, GlobalArrayOperation::kPrepareGemm, c);
    context.Match(block, 0, 0);
    context.MatchWords(
        std::array<std::uint64_t, 1>{context.Policy().transfer_bytes});
    context.MatchWords(
        std::array<std::uint64_t, 1>{as<std::uint64_t>(schedule)});
    GlobalArrayGemmRequirements required;
    context.Validate([&] {
      required = Query(context, a_, b_, c_, block_,
                       schedule == GlobalArrayGemmSchedule::kOwnerRows
                           ? schedule
                           : GlobalArrayGemmSchedule::kStreaming);
      ArrayRequire(schedule <= GlobalArrayGemmSchedule::kOwnerRows,
                   ArrayErrorCode::kLayout);
      block_ = required.block;
      stats_.workspace_bytes = required.Bytes();
      ArrayRequire(stats_.workspace_bytes <= workspace_limit,
                   ArrayErrorCode::kWorkspace);
    });
    const bool extra = context.Size() > 1;
    const bool fits =
        !extra ||
        (stats_.workspace_bytes <= workspace_limit / 2 &&
         (!borrowed || (workspace.staging_left.size() >= required.left &&
                        workspace.staging_right.size() >= required.right)));
    schedule_ = schedule == GlobalArrayGemmSchedule::kAuto
                    ? (extra && context.MaxCount(!fits) == 0
                           ? GlobalArrayGemmSchedule::kConcurrentOwners
                           : GlobalArrayGemmSchedule::kStreaming)
                    : schedule;
    context.Validate([&] {
      required.pairs =
          schedule_ == GlobalArrayGemmSchedule::kConcurrentOwners && extra ? 2
                                                                           : 1;
      ArrayRequire(required.pairs == 1 || fits, ArrayErrorCode::kWorkspace);
      stats_.workspace_bytes = required.Bytes();
      std::array<std::span<T>, 4> spans{workspace.left, workspace.right,
                                        workspace.staging_left,
                                        workspace.staging_right};
      const std::array counts{required.left, required.right,
                              required.pairs == 2 ? required.left : 0,
                              required.pairs == 2 ? required.right : 0};
      for (std::size_t i = 0; i < spans.size(); ++i) {
        if (borrowed) {
          ArrayRequire(spans[i].size() >= counts[i],
                       ArrayErrorCode::kWorkspace);
          spans[i] = spans[i].first(counts[i]);
        } else {
          auto buffer = Buffer<T>::CreateForOverwrite(allocator, counts[i]);
          ArrayRequire(static_cast<bool>(buffer), ArrayErrorCode::kWorkspace);
          backing_[i] = std::move(buffer).Value();
          spans[i] = backing_[i].Span();
        }
        ArrayRequire(spans[i].empty() ||
                         reinterpret_cast<std::uintptr_t>(spans[i].data()) %
                                 required.alignment ==
                             0,
                     ArrayErrorCode::kWorkspace);
        for (std::size_t j = 0; j < i; ++j) {
          ArrayRequire(
              !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                  spans[j].data(), spans[j].size_bytes()),
              ArrayErrorCode::kAliasing);
        }
        for (const auto* owner :
             {&a_.Descriptor(), &b_.Descriptor(), &c_.Descriptor()}) {
          const auto payload = owner->LocalStorage();
          ArrayRequire(
              !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                  payload.data(), payload.size_bytes()),
              ArrayErrorCode::kAliasing);
        }
        ArrayRequire(
            !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(), this,
                                sizeof(*this)) &&
                !ArrayRangesOverlap(spans[i].data(), spans[i].size_bytes(),
                                    &context_, sizeof(context_)),
            ArrayErrorCode::kAliasing);
      }
      workspace_ = {spans[0], spans[1], spans[2], spans[3]};
    });
    context.MatchWords(OperandWords());
    if constexpr (rank == 2) {
      if (schedule_ == GlobalArrayGemmSchedule::kOwnerRows) {
        context.Validate([&] {
          const auto tiles = c_.Descriptor().LocalTileCount();
          row_tasks_ =
              context_.Policy().mode == ExecutionMode::kOuterParallel
                  ? std::max(1UZ,
                             as<std::size_t>(context_.Policy().max_threads) /
                                 std::max(1UZ, tiles))
                  : 1UZ;
          (void)ArrayMultiply(tiles, row_tasks_);
          for (std::size_t i = 0; i < tiles; ++i) {
            const auto rows =
                c_.Descriptor().TileShape(c_.Descriptor().LocalTileId(i))[0];
            for (std::size_t part = 0; part < row_tasks_; ++part) {
              const auto count = rows / row_tasks_ + (part < rows % row_tasks_);
              row_calls_ = ArraySizeAdd(
                  row_calls_, count / block_[0] + (count % block_[0] != 0));
            }
          }
        });
      }
    }
    identity_ = context.NewIdentity();
    owners_ = {&a_.Descriptor(), &b_.Descriptor(), &c_.Descriptor()};
    for (const auto* owner : owners_) {
      owner->RetainBorrow();
    }
    context.RetainResource();
  }

 public:
  GlobalArrayGemmPlan(const GlobalArrayGemmPlan&) = delete;
  GlobalArrayGemmPlan& operator=(const GlobalArrayGemmPlan&) = delete;
  ~GlobalArrayGemmPlan() {
    for (const auto* owner : owners_) {
      owner->ReleaseBorrow();
    }
    context_.ReleaseResource();
  }
  const GlobalArrayGemmStats& Stats() const noexcept {
    return stats_;
  }
  GlobalArrayGemmSchedule Schedule() const noexcept {
    return schedule_;
  }
  GlobalArrayView<T, rank> Output() const noexcept {
    return c_;
  }
  std::array<std::uint64_t, 5> OperandWords() const {
    return {a_.Descriptor().Identity(), b_.Descriptor().Identity(),
            c_.Descriptor().Identity(), a_.IsConjugated(), b_.IsConjugated()};
  }
  std::uint64_t Identity() const noexcept {
    return identity_;
  }
  void Execute(T alpha = T{1}, T beta = T{}) {
    // Preparation freezes layouts and retains all owners; execution still
    // matches the exact plan, operands, conjugations and scalar bit patterns.
    const auto operands = OperandWords();
    const auto aw = GlobalArrayScalarWords(alpha),
               bw = GlobalArrayScalarWords(beta);
    context_.MatchWords(std::array<std::uint64_t, 13>{
        as<std::uint64_t>(GlobalArrayOperation::kGemm), rank,
        ArrayMpiTypeTag<T>(), identity_, operands[0], operands[1], operands[2],
        operands[3], operands[4], aw[0], aw[1], bw[0], bw[1]});
    context_.Execute(c_.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                           WorkerContext&) {
      auto tile = GlobalArrayWriteTile(c_, c_.Descriptor().LocalTileId(local));
      for (std::size_t i = 0; i < tile.View().Size(); ++i) {
        auto& value = tile.View().data()[i];
        if (beta == T{}) {
          value = T{};
        } else if (beta != T{1}) {
          value *= beta;
        }
      }
    });
    if (alpha == T{} || !block_[0] || !block_[1] || !block_[2]) {
      return;
    }
    if constexpr (rank == 2) {
      if (schedule_ == GlobalArrayGemmSchedule::kOwnerRows) {
        ExecuteOwnerRows(alpha);
        return;
      }
    }
    std::size_t reductions = 1;
    for (std::size_t axis = kHalf; axis < rank; ++axis) {
      reductions =
          ArrayMultiply(reductions, a_.Descriptor().TileCounts()[axis]);
    }
    if (schedule_ == GlobalArrayGemmSchedule::kConcurrentOwners) {
      ExecuteConcurrent(alpha, reductions);
    } else {
      ExecuteStreaming(alpha, reductions);
    }
  }

  // Independent compact local vectors in the prepared tiles' storage order.
  // Computes alpha * input * B (or B^H) + beta * output, optionally adding
  // a real diagonal in the same local vector order.
  template <bool adjoint = false>
  void OwnerRowsInto(
      std::span<const T> input, std::span<T> output, T alpha = T{1},
      T beta = T{},
      std::optional<std::span<const ArrayReal<T>>> diagonal = std::nullopt)
    requires(rank == 2)
  {
    const auto aw = GlobalArrayScalarWords(alpha),
               bw = GlobalArrayScalarWords(beta);
    context_.MatchWords(std::array<std::uint64_t, 8>{
        as<std::uint64_t>(GlobalArrayOperation::kGemmOwnerRowsInto), identity_,
        adjoint, diagonal.has_value(), aw[0], aw[1], bw[0], bw[1]});
    const auto& in = adjoint ? c_.Descriptor() : a_.Descriptor();
    const auto& out = adjoint ? a_.Descriptor() : c_.Descriptor();
    context_.Validate([&] {
      ArrayRequire(schedule_ == GlobalArrayGemmSchedule::kOwnerRows,
                   ArrayErrorCode::kLayout);
      ArrayRequire(input.size() == in.LocalStorage().size() &&
                       output.size() == out.LocalStorage().size(),
                   ArrayErrorCode::kShape);
      for (const auto* layout : owners_) {
        layout->CheckScratch(std::as_bytes(output));
      }
      const auto panel = workspace_.right;
      if (diagonal) {
        ArrayRequire(in.Shape()[1] == out.Shape()[1] &&
                         diagonal->size() == output.size(),
                     ArrayErrorCode::kShape);
        ArrayRequire(
            !ArrayRangesOverlap(diagonal->data(), diagonal->size_bytes(),
                                output.data(), output.size_bytes()) &&
                !ArrayRangesOverlap(diagonal->data(), diagonal->size_bytes(),
                                    panel.data(), panel.size_bytes()),
            ArrayErrorCode::kAliasing);
      }
      ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(), this,
                                       sizeof(*this)) &&
                       !ArrayRangesOverlap(output.data(), output.size_bytes(),
                                           input.data(), input.size_bytes()) &&
                       !ArrayRangesOverlap(output.data(), output.size_bytes(),
                                           panel.data(), panel.size_bytes()) &&
                       !ArrayRangesOverlap(input.data(), input.size_bytes(),
                                           panel.data(), panel.size_bytes()),
                   ArrayErrorCode::kAliasing);
    });
    const auto stride = out.Shape()[1];
    const auto rows = stride ? output.size() / stride : 0;
    const auto workers =
        std::min(rows, context_.Policy().mode == ExecutionMode::kOuterParallel
                           ? as<std::size_t>(context_.Policy().max_threads)
                           : 1UZ);
    if (beta != T{1} || diagonal) {
      context_.Execute(workers, [&](std::size_t worker, WorkerContext&) {
        const auto [first, count] = GlobalArrayRowSplit(rows, workers, worker);
        auto values = output.subspan(first * stride, count * stride);
        if (diagonal) {
          for (std::size_t i = 0; i < values.size(); ++i) {
            const auto at = first * stride + i;
            values[i] = (beta == T{} ? T{} : beta * values[i]) +
                        (*diagonal)[at] * input[at];
          }
        } else if (beta == T{}) {
          std::ranges::fill(values, T{});
        } else {
          for (auto& value : values) {
            value *= beta;
          }
        }
      });
    }
    if (alpha == T{} || !block_[0] || !block_[1] || !block_[2]) {
      return;
    }
    std::size_t calls = 0;
    for (std::size_t worker = 0; worker < workers; ++worker) {
      const auto count = GlobalArrayRowSplit(rows, workers, worker).second;
      calls += count / block_[0] + (count % block_[0] != 0);
    }
    stats_.max_active_owners =
        std::min(out.TileCount(), as<std::size_t>(context_.Size()));
    ForEachOwnerRowsPanel([&](auto, auto, std::size_t k0, std::size_t n0,
                              std::size_t k, std::size_t n, const T* panel,
                              std::size_t ldb) {
      context_.Execute(workers, [&](std::size_t worker, WorkerContext&) {
        const auto [first, count] = GlobalArrayRowSplit(rows, workers, worker);
        for (std::size_t i = 0; i < count; i += block_[0]) {
          AccumulateOwnerRows<adjoint>(input.data(), output.data(), first + i,
                                       std::min(block_[0], count - i), k0, n0,
                                       k, n, panel, ldb, alpha);
        }
      });
      RecordOwnerRowsPanel(rows != 0, calls);
    });
  }

  // Real-inner-product pullback of alpha * A * B in the OwnerRows layout.
  // Adds into the adjoints. Only the owner of a B tile adds its reduced panel.
  std::size_t OwnerRowsVjpWorkspaceElements() const
    requires(rank == 2)
  {
    ArrayRequire(schedule_ == GlobalArrayGemmSchedule::kOwnerRows,
                 ArrayErrorCode::kLayout);
    return ArrayMultiply(block_[2], block_[1]);
  }
  void OwnerRowsVjpInto(GlobalArrayView<const T, 2> seed,
                        GlobalArrayView<T, 2> left_adjoint,
                        GlobalArrayView<T, 2> right_adjoint,
                        std::span<std::type_identity_t<T>> workspace,
                        T alpha = T{1})
    requires(rank == 2)
  {
    const auto aw = GlobalArrayScalarWords(alpha);
    context_.MatchWords(std::array<std::uint64_t, 6>{
        as<std::uint64_t>(GlobalArrayOperation::kGemmVjp), rank, identity_,
        aw[0], aw[1], workspace.size()});
    context_.Validate([&] {
      ArrayRequire(workspace.size() >= OwnerRowsVjpWorkspaceElements(),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(
          !seed.IsConjugated() && b_.Descriptor().Distribution() !=
                                      GlobalArrayDistribution::kReplicated,
          ArrayErrorCode::kLayout);
      for (const auto& operand :
           {seed, left_adjoint.AsConst(), right_adjoint.AsConst()}) {
        ArrayRequire(
            &operand.Descriptor().Context() == &context_ &&
                operand.Descriptor().State() == GlobalArrayState::kComplete,
            ArrayErrorCode::kLayout);
      }
      GlobalArrayMatchLayout(seed, c_.AsConst());
      GlobalArrayMatchLayout(left_adjoint, a_);
      GlobalArrayMatchLayout(right_adjoint, b_);
      const auto scratch = std::as_bytes(workspace);
      for (auto operand : {a_, b_, c_.AsConst(), seed, left_adjoint.AsConst(),
                           right_adjoint.AsConst()}) {
        operand.Descriptor().CheckScratch(scratch);
      }
      ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size(),
                                       workspace_.right.data(),
                                       workspace_.right.size_bytes()),
                   ArrayErrorCode::kAliasing);
      const auto check_write = [&](auto destination, auto source) {
        const auto values = destination.Descriptor().LocalStorage();
        const auto other = source.Descriptor().LocalStorage();
        ArrayRequire(destination.Descriptor().Identity() !=
                             source.Descriptor().Identity() &&
                         !ArrayRangesOverlap(values.data(), values.size_bytes(),
                                             other.data(), other.size_bytes()),
                     ArrayErrorCode::kAliasing);
      };
      for (auto input : {a_, b_, c_.AsConst(), seed}) {
        check_write(left_adjoint, input);
        check_write(right_adjoint, input);
      }
      check_write(left_adjoint, right_adjoint);
    });
    context_.MatchWords(std::array<std::uint64_t, 3>{
        seed.Descriptor().Identity(), left_adjoint.Descriptor().Identity(),
        right_adjoint.Descriptor().Identity()});
    if (alpha == T{} || !block_[0] || !block_[1] || !block_[2]) {
      return;
    }
    const auto scale = ArrayConjugate(alpha);
    const auto& output = c_.Descriptor();
    const auto width = output.Shape()[1], stride = a_.Descriptor().Shape()[1];
    const auto local = output.LocalTileCount();
    ForEachOwnerRowsPanel([&](std::size_t id, std::size_t first_k,
                              std::size_t k0, std::size_t n0, std::size_t k,
                              std::size_t n, const T* panel, std::size_t ldb) {
      ForEachOwnedRow([&](std::size_t tile, std::size_t row, std::size_t m) {
        const auto bar = seed.LocalTile(tile);
        auto left = left_adjoint.WriteLocalTile(tile);
        AccumulateOwnerRows<true>(bar.View().data(), left.View().data(), row, m,
                                  k0, n0, k, n, panel, ldb, scale);
      });
      auto partial = workspace.first(k * n);
      std::ranges::fill(partial, T{});
      const auto workers =
          context_.Policy().mode == ExecutionMode::kOuterParallel
              ? std::min(k, as<std::size_t>(context_.Policy().max_threads))
              : 1UZ;
      context_.Execute(
          local ? workers : 0, [&](std::size_t worker, WorkerContext&) {
            const auto [first, rows] = GlobalArrayRowSplit(k, workers, worker);
            for (std::size_t i = 0; i < local; ++i) {
              const auto tile = output.LocalTileId(i);
              const auto left = a_.LocalTile(tile);
              const auto bar = seed.LocalTile(tile);
              const auto m = left.View().shape()[0];
              for (std::size_t row = 0; row < m; row += block_[0]) {
                ArrayRequire(
                    BlasGemm(BlasOperation::kAdjoint, BlasOperation::kNone,
                             rows, n, std::min(block_[0], m - row), scale,
                             left.View().data() + row * stride + k0 + first,
                             stride, bar.View().data() + row * width + n0,
                             width, T{1}, partial.data() + first * n, n),
                    ArrayErrorCode::kOverflow);
              }
            }
          });
      const auto owner = b_.Descriptor().Owner(id);
      const bool receiving = context_.Rank() == owner;
      if (context_.Size() > 1) {
        context_.ReduceSum(std::span<const T>(partial),
                           receiving ? partial : std::span<T>{}, owner);
      }
      if (receiving) {
        auto bar = right_adjoint.WriteLocalTile(id);
        for (std::size_t p = 0; p < k; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            const auto value = partial[p * n + q];
            bar.View().At({first_k + p, n0 + q}) +=
                b_.IsConjugated() ? ArrayConjugate(value) : value;
          }
        }
      }
    });
  }

 private:
  template <bool adjoint = false>
  void AccumulateOwnerRows(const T* input, T* output, std::size_t row,
                           std::size_t m, std::size_t k0, std::size_t n0,
                           std::size_t k, std::size_t n, const T* panel,
                           std::size_t panel_stride, T alpha) const
    requires(rank == 2)
  {
    const auto inner = a_.Descriptor().Shape()[1];
    const auto width = c_.Descriptor().Shape()[1];
    const auto in_stride = adjoint ? width : inner;
    const auto out_stride = adjoint ? inner : width;
    ArrayRequire(
        BlasGemm(BlasOperation::kNone,
                 adjoint ? BlasOperation::kAdjoint : BlasOperation::kNone, m,
                 adjoint ? k : n, adjoint ? n : k, alpha,
                 input + row * in_stride + (adjoint ? n0 : k0), in_stride,
                 panel, panel_stride, T{1},
                 output + row * out_stride + (adjoint ? k0 : n0), out_stride),
        ArrayErrorCode::kOverflow);
  }
  void RecordOwnerRowsPanel(bool local, std::size_t calls) {
    ++stats_.compute_rounds;
    ++stats_.panels;
    stats_.local_panels += local;
    stats_.local_gemm_calls += calls;
  }

  template <class F>
  void ForEachOwnedRow(F&& work)
    requires(rank == 2)
  {
    const auto& output = c_.Descriptor();
    context_.Execute(output.LocalTileCount() * row_tasks_, [&](std::size_t task,
                                                               WorkerContext&) {
      const auto tile = output.LocalTileId(task / row_tasks_);
      const auto [first, rows] = GlobalArrayRowSplit(
          output.TileShape(tile)[0], row_tasks_, task % row_tasks_);
      for (std::size_t i = 0; i < rows; i += block_[0]) {
        work(tile, first + i, std::min(block_[0], rows - i));
      }
    });
  }

  void ExecuteOwnerRows(T alpha)
    requires(rank == 2)
  {
    const auto& output = c_.Descriptor();
    const auto local = output.LocalTileCount();
    const auto compute = [&](std::size_t, std::size_t, std::size_t k0,
                             std::size_t n0, std::size_t k, std::size_t n,
                             const T* panel, std::size_t ldb) {
      ForEachOwnedRow(
          [&](std::size_t tile, std::size_t row, std::size_t count) {
            auto dst = c_.WriteLocalTile(tile);
            const auto left = a_.LocalTile(tile);
            AccumulateOwnerRows(left.View().data(), dst.View().data(), row,
                                count, k0, n0, k, n, panel, ldb, alpha);
          });
      RecordOwnerRowsPanel(local != 0, row_calls_);
    };
    stats_.max_active_owners =
        std::min(output.TileCount(), as<std::size_t>(context_.Size()));
    ForEachOwnerRowsPanel(compute);
  }

  template <class F>
  void ForEachOwnerRowsPanel(F&& consume)
    requires(rank == 2)
  {
    const auto& right = b_.Descriptor();
    const auto width = c_.Descriptor().Shape()[1];
    for (std::size_t tile = 0; tile < right.TileCount(); ++tile) {
      const auto start = right.TileOrigin(tile)[0];
      const auto rows = right.TileShape(tile)[0];
      for (std::size_t first_k = 0; first_k < rows; first_k += block_[2]) {
        const auto k = std::min(block_[2], rows - first_k);
        for (std::size_t n0 = 0; n0 < width; n0 += block_[1]) {
          const auto n = std::min(block_[1], width - n0);
          if (context_.Size() == 1 &&
              (!b_.IsConjugated() || std::is_arithmetic_v<T>)) {
            const auto lease = b_.LocalTile(tile);
            consume(tile, first_k, start + first_k, n0, k, n,
                    lease.View().data() + first_k * width + n0, width);
          } else {
            auto panel = workspace_.right.first(k * n);
            context_.Validate(
                [&] { PackPanel(b_, tile, first_k, k, n0, n, panel); });
            context_.Broadcast(panel, right.Owner(tile));
            consume(tile, first_k, start + first_k, n0, k, n, panel.data(), n);
          }
        }
      }
    }
  }

  void ExecuteStreaming(T alpha, std::size_t reductions) {
    for (std::size_t output = 0; output < c_.Descriptor().TileCount();
         ++output) {
      const auto out_shape = c_.Descriptor().TileShape(output);
      const auto coords = c_.Descriptor().Coordinates(output);
      const auto m = GroupExtent(out_shape, 0),
                 n = GroupExtent(out_shape, kHalf);
      for (std::size_t first_m = 0; first_m < m; first_m += block_[0]) {
        const auto rows = std::min(block_[0], m - first_m);
        for (std::size_t first_n = 0; first_n < n; first_n += block_[1]) {
          const auto columns = std::min(block_[1], n - first_n);
          for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
            auto ai = coords, bi = coords;
            auto linear = reduction;
            for (std::size_t axis = rank; axis > kHalf; --axis) {
              ai[axis - 1] = linear % a_.Descriptor().TileCounts()[axis - 1];
              bi[axis - 1 - kHalf] = ai[axis - 1];
              linear /= a_.Descriptor().TileCounts()[axis - 1];
            }
            const auto at = a_.Descriptor().TileId(ai),
                       bt = b_.Descriptor().TileId(bi);
            const auto k = GroupExtent(a_.Descriptor().TileShape(at), kHalf);
            for (std::size_t first_k = 0; first_k < k; first_k += block_[2]) {
              const auto inner = std::min(block_[2], k - first_k);
              auto pa = workspace_.left.first(rows * inner);
              auto pb = workspace_.right.first(inner * columns);
              context_.Validate([&] {
                PackPanel(a_, at, first_m, rows, first_k, inner, pa);
                PackPanel(b_, bt, first_k, inner, first_n, columns, pb);
              });
              context_.Broadcast(pa, a_.Descriptor().Owner(at));
              context_.Broadcast(pb, b_.Descriptor().Owner(bt));
              const bool owner =
                  c_.Descriptor().Owner(output) == context_.Rank();
              ComputePanel(output, first_m, rows, first_n, columns, inner,
                           alpha, pa, pb, owner);
              stats_.max_active_owners = 1;
              ++stats_.panels;
            }
          }
        }
      }
    }
  }

  std::pair<std::size_t, std::size_t> InputTiles(std::size_t output,
                                                 std::size_t reduction) const {
    auto ai = c_.Descriptor().Coordinates(output), bi = ai;
    for (std::size_t axis = rank; axis > kHalf; --axis) {
      ai[axis - 1] = reduction % a_.Descriptor().TileCounts()[axis - 1];
      bi[axis - 1 - kHalf] = ai[axis - 1];
      reduction /= a_.Descriptor().TileCounts()[axis - 1];
    }
    return {a_.Descriptor().TileId(ai), b_.Descriptor().TileId(bi)};
  }
  // Keep this rank's panels while other owners reuse a single staging pair.
  // All ranks traverse the same owner/fragment order before concurrent compute.
  void ExecuteConcurrent(T alpha, std::size_t reductions) {
    const auto& output = c_.Descriptor();
    const auto rounds = output.TileCountForRank(0);
    const auto max_m = MaxExtent(output, 0), max_n = MaxExtent(output, kHalf);
    for (std::size_t round = 0; round < rounds; ++round) {
      for (std::size_t first_m = 0; first_m < max_m; first_m += block_[0]) {
        for (std::size_t first_n = 0; first_n < max_n; first_n += block_[1]) {
          for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
            const auto at = InputTiles(0, reduction).first;
            const auto k = GroupExtent(a_.Descriptor().TileShape(at), kHalf);
            for (std::size_t first_k = 0; first_k < k; first_k += block_[2]) {
              const auto inner = std::min(block_[2], k - first_k);
              std::size_t local_tile = 0, local_rows = 0, local_columns = 0;
              std::size_t active = 0;
              for (int process = 0; process < context_.Size(); ++process) {
                if (round >= output.TileCountForRank(process)) {
                  continue;
                }
                const auto tile = output.TileIdForRank(round, process);
                const auto shape = output.TileShape(tile);
                const auto m = GroupExtent(shape, 0),
                           n = GroupExtent(shape, kHalf);
                if (first_m >= m || first_n >= n) {
                  continue;
                }
                const auto rows = std::min(block_[0], m - first_m);
                const auto columns = std::min(block_[1], n - first_n);
                const bool owner = process == context_.Rank();
                auto pa = (owner ? workspace_.left : workspace_.staging_left)
                              .first(rows * inner);
                auto pb = (owner ? workspace_.right : workspace_.staging_right)
                              .first(inner * columns);
                const auto [left, right] = InputTiles(tile, reduction);
                context_.Validate([&] {
                  PackPanel(a_, left, first_m, rows, first_k, inner, pa);
                  PackPanel(b_, right, first_k, inner, first_n, columns, pb);
                });
                context_.Broadcast(pa, a_.Descriptor().Owner(left));
                context_.Broadcast(pb, b_.Descriptor().Owner(right));
                ++stats_.panels;
                ++active;
                if (owner) {
                  local_tile = tile;
                  local_rows = rows;
                  local_columns = columns;
                }
              }
              if (active) {
                stats_.max_active_owners =
                    std::max(stats_.max_active_owners, active);
                ComputePanel(local_tile, first_m, local_rows, first_n,
                             local_columns, inner, alpha,
                             workspace_.left.first(local_rows * inner),
                             workspace_.right.first(inner * local_columns),
                             local_rows != 0 && local_columns != 0);
              }
            }
          }
        }
      }
    }
  }
  void ComputePanel(std::size_t output, std::size_t first_m, std::size_t rows,
                    std::size_t first_n, std::size_t columns, std::size_t inner,
                    T alpha, std::span<T> pa, std::span<T> pb, bool owner) {
    const bool outer = context_.Policy().mode == ExecutionMode::kOuterParallel;
    const auto tasks =
        outer ? std::min(rows, as<std::size_t>(context_.Policy().max_threads))
              : std::size_t{1};
    context_.Execute(owner ? tasks : 0, [&](std::size_t task, WorkerContext&) {
      auto tile = GlobalArrayWriteTile(c_, output);
      const auto shape = c_.Descriptor().TileShape(output);
      const auto n = GroupExtent(shape, kHalf);
      const auto row = (rows / tasks) * task + std::min(task, rows % tasks);
      const auto count = rows / tasks + (task < rows % tasks);
      auto* dest = tile.View().data() + (first_m + row) * n + first_n;
      ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, count,
                            columns, inner, alpha, pa.data() + row * inner,
                            inner, pb.data(), columns, T{1}, dest, n),
                   ArrayErrorCode::kOverflow);
    });
    ++stats_.compute_rounds;
    stats_.local_panels += owner;
    stats_.local_gemm_calls += owner ? tasks : 0;
  }
  static std::size_t GroupExtent(const std::array<std::size_t, rank>& shape,
                                 std::size_t first) {
    return ArrayProduct(std::span(shape).subspan(first, kHalf));
  }
  static std::size_t MaxExtent(const GlobalArrayDescriptor<T, rank>& tensor,
                               std::size_t first) {
    std::size_t result = 1;
    for (std::size_t axis = first; axis < first + kHalf; ++axis) {
      const auto boundaries = tensor.Boundaries(axis);
      std::size_t extent = 0;
      for (std::size_t i = 1; i < boundaries.size(); ++i) {
        extent = std::max(extent, boundaries[i] - boundaries[i - 1]);
      }
      result = ArrayMultiply(result, extent);
    }
    return result;
  }
  void PackPanel(GlobalArrayView<const T, rank> source, std::size_t tile,
                 std::size_t row, std::size_t rows, std::size_t column,
                 std::size_t columns, std::span<T> buffer) {
    if (source.Descriptor().Owner(tile) == context_.Rank()) {
      const auto start = std::chrono::steady_clock::now();
      auto lease = source.LocalTile(tile);
      const auto shape = source.Descriptor().TileShape(tile);
      // Prepared panels are disjoint; each physical tile is row-major even
      // for rank4. Copy contiguous rows without rebuilding sliced descriptors.
      const auto stride = GroupExtent(shape, kHalf);
      const auto* data = lease.View().data();
      const bool dense = columns == stride;
      const auto count = dense ? rows * columns : columns;
      for (std::size_t i = 0; i < (dense ? 1 : rows); ++i) {
        const auto* from = data + (row + i) * stride + column;
        auto* to = buffer.data() + i * columns;
        if (source.IsConjugated() && !std::is_arithmetic_v<T>) {
          std::transform(from, from + count, to,
                         [](T value) { return ArrayConjugate(value); });
        } else {
          std::copy_n(from, count, to);
        }
      }
      stats_.packed_bytes += buffer.size_bytes();
      stats_.packing_seconds += std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
    }
  }
  ExecutionContext& context_;
  GlobalArrayView<const T, rank> a_, b_;
  GlobalArrayView<T, rank> c_;
  std::array<std::size_t, 3> block_;
  std::array<Buffer<T>, 4> backing_;
  GlobalArrayGemmWorkspace<T> workspace_;
  GlobalArrayGemmSchedule schedule_ = GlobalArrayGemmSchedule::kStreaming;
  std::uint64_t identity_ = 0;
  GlobalArrayGemmStats stats_;
  std::size_t row_tasks_ = 1, row_calls_ = 0;
  std::array<const GlobalArrayDescriptor<T, rank>*, 3> owners_{};
};

// A square coefficient matrix and compact vectors with matching row owners.
// Forward streams one vector panel to all row owners. Reverse accumulates a
// panel locally and reduces it to that panel's unique vector owner.
template <MpiArrayScalar T>
class GlobalArrayLeftMultiplyPlan {
 public:
  GlobalArrayLeftMultiplyPlan(ExecutionContext& context, Allocator allocator,
                              GlobalArrayView<const T, 2> matrix,
                              GlobalArrayView<const T, 2> layout,
                              std::array<std::size_t, 2> panel = {64, 128},
                              std::size_t limit = kMaxAllocation)
      : context_(context), matrix_(matrix), layout_(layout), panel_(panel) {
    context_.Validate([&] {
      const auto& a = matrix_.Descriptor();
      const auto& x = layout_.Descriptor();
      ArrayRequire(
          &a.Context() == &context_ && &x.Context() == &context_ &&
              a.State() == GlobalArrayState::kComplete &&
              x.State() == GlobalArrayState::kComplete &&
              x.Distribution() != GlobalArrayDistribution::kReplicated &&
              a.Distribution() == x.Distribution() && a.TileCounts()[1] <= 1 &&
              x.TileCounts()[1] <= 1 && !matrix_.IsConjugated() &&
              !layout_.IsConjugated() &&
              std::ranges::equal(a.Boundaries(0), x.Boundaries(0)),
          ArrayErrorCode::kLayout);
      const auto [rows, columns] = x.Shape();
      ArrayRequire(a.Shape() == std::array{rows, rows}, ArrayErrorCode::kShape);
      ArrayRequire(rows <= BlasCapabilities::kIntegerLimit &&
                       columns <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
      ArrayRequire(panel_[0] && panel_[1] &&
                       context_.Policy().transfer_bytes >= sizeof(T),
                   ArrayErrorCode::kWorkspace);
    });
    context_.MatchWords(std::array<std::uint64_t, 6>{
        as<std::uint64_t>(GlobalArrayOperation::kPrepareLeftMultiply),
        ArrayMpiTypeTag<T>(), matrix_.Descriptor().Identity(),
        layout_.Descriptor().Identity(), panel_[0], panel_[1]});
    context_.Validate([&] {
      std::size_t max_rows = 0;
      const auto bounds = layout_.Descriptor().Boundaries(0);
      for (std::size_t i = 1; i < bounds.size(); ++i) {
        max_rows = std::max(max_rows, bounds[i] - bounds[i - 1]);
      }
      panel_[0] = std::min(panel_[0], max_rows);
      panel_[1] = std::min(panel_[1], layout_.shape()[1]);
      const auto count =
          context_.Size() == 1 ? 0UZ : ArrayMultiply(panel_[0], panel_[1]);
      ArrayRequire(ArrayMultiply(count, sizeof(T)) <=
                       std::min(limit, context_.MemoryLimit()),
                   ArrayErrorCode::kWorkspace);
      auto memory = Buffer<T>::CreateForOverwrite(allocator, count);
      ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
      buffer_ = std::move(memory).Value();
    });
    identity_ = context_.NewIdentity();
    matrix_.Descriptor().RetainBorrow();
    layout_.Descriptor().RetainBorrow();
    context_.RetainResource();
  }
  GlobalArrayLeftMultiplyPlan(const GlobalArrayLeftMultiplyPlan&) = delete;
  GlobalArrayLeftMultiplyPlan& operator=(const GlobalArrayLeftMultiplyPlan&) =
      delete;
  ~GlobalArrayLeftMultiplyPlan() {
    layout_.Descriptor().ReleaseBorrow();
    matrix_.Descriptor().ReleaseBorrow();
    context_.ReleaseResource();
  }
  std::size_t WorkspaceBytes() const noexcept {
    return buffer_.Bytes();
  }

  template <bool adjoint = false>
  void Execute(std::span<const T> input, std::span<T> output, T alpha = T{1},
               T beta = T{}) {
    const auto aw = GlobalArrayScalarWords(alpha);
    const auto bw = GlobalArrayScalarWords(beta);
    context_.MatchWords(std::array<std::uint64_t, 7>{
        as<std::uint64_t>(GlobalArrayOperation::kLeftMultiplyInto), identity_,
        adjoint, aw[0], aw[1], bw[0], bw[1]});
    const auto& layout = layout_.Descriptor();
    context_.Validate([&] {
      const auto size = layout.LocalStorage().size();
      ArrayRequire(input.size() == size && output.size() == size,
                   ArrayErrorCode::kShape);
      CheckBuffers(input, {}, output);
    });
    const auto [rows, columns] = layout.Shape();
    if (!rows || !columns) {
      return;
    }
    const auto local = output.size() / columns;
    const auto matrix = matrix_.Descriptor().LocalStorage();
    constexpr auto op =
        adjoint ? BlasOperation::kAdjoint : BlasOperation::kNone;
    if (context_.Size() == 1) {
      ForRows(local, [&](std::size_t first, std::size_t count) {
        ArrayRequire(
            BlasGemm(op, BlasOperation::kNone, count, columns, rows, alpha,
                     matrix.data() + (adjoint ? first : first * rows), rows,
                     input.data(), columns, beta,
                     output.data() + first * columns, columns),
            ArrayErrorCode::kOverflow);
      });
      return;
    }
    if (beta != T{1}) {
      ForRows(local, [&](std::size_t first, std::size_t count) {
        for (auto& value : output.subspan(first * columns, count * columns)) {
          value = beta == T{} ? T{} : beta * value;
        }
      });
    }
    if (alpha == T{}) {
      return;
    }
    ForPanels([&](const Panel& panel) {
      const auto [owner, origin, start, column, k, n, values] = panel;
      if constexpr (adjoint) {
        ForRows(k, [&](std::size_t row, std::size_t count) {
          auto target = values.subspan(row * n, count * n);
          if (!local) {
            std::ranges::fill(target, T{});
            return;
          }
          ArrayRequire(
              BlasGemm(op, BlasOperation::kNone, count, n, local, alpha,
                       matrix.data() + origin + row, rows,
                       input.data() + column, columns, T{}, target.data(), n),
              ArrayErrorCode::kOverflow);
        });
        context_.ReduceSum(std::span<const T>(values),
                           context_.Rank() == owner ? values : std::span<T>{},
                           owner);
        if (context_.Rank() == owner) {
          for (std::size_t row = 0; row < k; ++row) {
            for (std::size_t j = 0; j < n; ++j) {
              output[start + row * columns + j] += values[row * n + j];
            }
          }
        }
      } else {
        BroadcastPanel(panel, input, columns);
        ForRows(local, [&](std::size_t row, std::size_t count) {
          ArrayRequire(
              BlasGemm(op, BlasOperation::kNone, count, n, k, alpha,
                       matrix.data() + row * rows + origin, rows, values.data(),
                       n, T{1}, output.data() + row * columns + column,
                       columns),
              ArrayErrorCode::kOverflow);
        });
      }
    });
  }

  // Add the coefficient pullback of alpha * A * input in local A row order.
  void CoefficientVjpInto(std::span<const T> input, std::span<const T> seed,
                          std::span<T> output, T alpha = T{1}) {
    const auto aw = GlobalArrayScalarWords(alpha);
    context_.MatchWords(std::array<std::uint64_t, 4>{
        as<std::uint64_t>(GlobalArrayOperation::kLeftCoefficientVjp), identity_,
        aw[0], aw[1]});
    const auto& layout = layout_.Descriptor();
    context_.Validate([&] {
      ArrayRequire(
          input.size() == layout.LocalStorage().size() &&
              seed.size() == input.size() &&
              output.size() == matrix_.Descriptor().LocalStorage().size(),
          ArrayErrorCode::kShape);
      CheckBuffers(input, seed, output);
    });
    const auto [rows, columns] = layout.Shape();
    if (!rows || !columns || alpha == T{}) {
      return;
    }
    const auto accumulate = [&](std::size_t origin, std::size_t width,
                                std::size_t column, std::size_t inner,
                                const T* values, std::size_t stride) {
      ForRows(input.size() / columns, [&](std::size_t row, std::size_t count) {
        ArrayRequire(
            BlasGemm(BlasOperation::kNone, BlasOperation::kAdjoint, count,
                     width, inner, ArrayConjugate(alpha),
                     seed.data() + row * columns + column, columns, values,
                     stride, T{1}, output.data() + row * rows + origin, rows),
            ArrayErrorCode::kOverflow);
      });
    };
    if (context_.Size() == 1) {
      accumulate(0, rows, 0, columns, input.data(), columns);
      return;
    }
    ForPanels([&](const Panel& panel) {
      BroadcastPanel(panel, input, columns);
      accumulate(panel.origin, panel.rows, panel.column, panel.columns,
                 panel.values.data(), panel.columns);
    });
  }

 private:
  struct Panel {
    int owner;
    std::size_t origin, start, column, rows, columns;
    std::span<T> values;
  };
  void CheckBuffers(std::span<const T> input, std::span<const T> seed,
                    std::span<T> output) const {
    layout_.Descriptor().CheckScratch(std::as_bytes(output));
    matrix_.Descriptor().CheckScratch(std::as_bytes(output));
    const auto scratch = std::as_bytes(buffer_.Span());
    const auto write = std::as_bytes(output);
    for (auto read : {std::as_bytes(input), std::as_bytes(seed),
                      std::as_bytes(std::span(this, 1)), scratch}) {
      ArrayRequire(!ArrayRangesOverlap(write.data(), write.size(), read.data(),
                                       read.size()),
                   ArrayErrorCode::kAliasing);
    }
    for (auto read : {std::as_bytes(input), std::as_bytes(seed)}) {
      ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size(),
                                       read.data(), read.size()),
                   ArrayErrorCode::kAliasing);
    }
  }
  template <class F>
  void ForPanels(F&& function) {
    const auto& layout = layout_.Descriptor();
    const auto columns = layout.Shape()[1];
    for (std::size_t tile = 0; tile < layout.TileCount(); ++tile) {
      const auto owner = layout.Owner(tile);
      std::size_t offset = 0;
      if (context_.Rank() == owner) {
        const auto lease = layout_.LocalTile(tile);
        offset =
            as<std::size_t>(lease.View().data() - layout.LocalStorage().data());
      }
      const auto origin = layout.TileOrigin(tile)[0];
      const auto height = layout.TileShape(tile)[0];
      for (std::size_t first = 0; first < height; first += panel_[0]) {
        const auto k = std::min(panel_[0], height - first);
        for (std::size_t column = 0; column < columns; column += panel_[1]) {
          const auto n = std::min(panel_[1], columns - column);
          function(Panel{owner, origin + first,
                         offset + first * columns + column, column, k, n,
                         buffer_.Span().first(k * n)});
        }
      }
    }
  }
  void BroadcastPanel(const Panel& panel, std::span<const T> input,
                      std::size_t columns) {
    if (context_.Rank() == panel.owner) {
      for (std::size_t row = 0; row < panel.rows; ++row) {
        std::copy_n(input.data() + panel.start + row * columns, panel.columns,
                    panel.values.data() + row * panel.columns);
      }
    }
    context_.Broadcast(panel.values, panel.owner);
  }

  template <class F>
  void ForRows(std::size_t rows, F&& apply) {
    const auto jobs =
        std::min(rows, context_.Policy().mode == ExecutionMode::kOuterParallel
                           ? as<std::size_t>(context_.Policy().max_threads)
                           : 1UZ);
    context_.Execute(jobs, [&](std::size_t task, WorkerContext&) {
      const auto [first, count] = GlobalArrayRowSplit(rows, jobs, task);
      apply(first, count);
    });
  }
  ExecutionContext& context_;
  GlobalArrayView<const T, 2> matrix_, layout_;
  std::array<std::size_t, 2> panel_;
  Buffer<T> buffer_;
  std::uint64_t identity_ = 0;
};

template <MpiArrayScalar T, std::size_t rank>
struct GlobalArrayPhase {
  enum class Kind : std::uint8_t { kFill, kCopy, kAxpy, kGemm };
  Kind kind;
  GlobalArrayView<T, rank> output;
  GlobalArrayView<const T, rank> input;
  GlobalArrayGemmPlan<T, rank>* gemm = nullptr;
  T alpha{}, beta{};
  static GlobalArrayPhase Fill(GlobalArrayView<T, rank> output, T value) {
    return {Kind::kFill, output, {}, nullptr, value, T{}};
  }
  template <class A>
  static GlobalArrayPhase Copy(GlobalArrayView<A, rank> source,
                               GlobalArrayView<T, rank> output) {
    return {Kind::kCopy, output, source.AsConst(), nullptr, T{1}, T{}};
  }
  template <class A>
  static GlobalArrayPhase Axpy(GlobalArrayView<A, rank> source,
                               GlobalArrayView<T, rank> output, T alpha) {
    return {Kind::kAxpy, output, source.AsConst(), nullptr, alpha, T{1}};
  }
  static GlobalArrayPhase Gemm(GlobalArrayGemmPlan<T, rank>& plan,
                               T alpha = T{1}, T beta = T{}) {
    return {Kind::kGemm, plan.Output(), {}, &plan, alpha, beta};
  }
};

// Finite synchronous builtin operations; no closure serialization or task DAG.
// Tensor owners and referenced GEMM plans must outlive this borrowed plan.
template <MpiArrayScalar T, std::size_t rank, std::size_t phases>
class GlobalArrayPhasePlan {
 public:
  GlobalArrayPhasePlan(
      ExecutionContext& context,
      const std::array<GlobalArrayPhase<T, rank>, phases>& operations)
      : context_(context), operations_(operations) {
    Match();
    context_.RetainResource();
    for (const auto& owners : owners_) {
      for (const auto* owner : owners) {
        if (owner) {
          owner->RetainBorrow();
        }
      }
    }
  }
  GlobalArrayPhasePlan(const GlobalArrayPhasePlan&) = delete;
  GlobalArrayPhasePlan& operator=(const GlobalArrayPhasePlan&) = delete;
  ~GlobalArrayPhasePlan() {
    // Match validated these descriptors; accessing unchecked cached pointers
    // keeps destruction local and non-throwing.
    for (const auto& owners : owners_) {
      for (const auto* owner : owners) {
        if (owner) {
          owner->ReleaseBorrow();
        }
      }
    }
    context_.ReleaseResource();
  }
  void Execute() {
    Match();
    for (const auto& operation : operations_) {
      using Kind = typename GlobalArrayPhase<T, rank>::Kind;
      switch (operation.kind) {
        case Kind::kFill:
          autoqc::Fill(context_, operation.output, operation.alpha);
          break;
        case Kind::kCopy:
          autoqc::Copy(context_, operation.input, operation.output);
          break;
        case Kind::kAxpy:
          autoqc::Axpy(context_, operation.input, operation.output,
                       operation.alpha);
          break;
        case Kind::kGemm:
          operation.gemm->Execute(operation.alpha, operation.beta);
          break;
      }
    }
  }

 private:
  void Match() {
    context_.MatchWords(std::array<std::uint64_t, 4>{
        as<std::uint64_t>(GlobalArrayOperation::kPhases), phases, rank,
        ArrayMpiTypeTag<T>()});
    context_.Validate([&] {
      using Kind = typename GlobalArrayPhase<T, rank>::Kind;
      for (std::size_t i = 0; i < phases; ++i) {
        const auto& op = operations_[i];
        ArrayRequire(op.kind <= Kind::kGemm && op.output.IsBound() &&
                         &op.output.Descriptor().Context() == &context_,
                     ArrayErrorCode::kBackend);
        owners_[i][0] = &op.output.Descriptor();
        ArrayRequire(op.kind == Kind::kGemm || !op.gemm,
                     ArrayErrorCode::kBackend);
        ArrayRequire(op.kind == Kind::kCopy || op.kind == Kind::kAxpy ||
                         !op.input.IsBound(),
                     ArrayErrorCode::kBackend);
        if (op.kind == Kind::kCopy || op.kind == Kind::kAxpy) {
          ArrayRequire(op.input.IsBound() &&
                           &op.input.Descriptor().Context() == &context_,
                       ArrayErrorCode::kBackend);
          GlobalArrayMatchLayout(op.output, op.input);
          ArrayRequire(
              op.input.Descriptor().State() == op.output.Descriptor().State(),
              ArrayErrorCode::kLayout);
          const auto from = op.input.Descriptor().LocalStorage();
          const auto to = op.output.Descriptor().LocalStorage();
          ArrayRequire(op.input.Descriptor().Identity() ==
                               op.output.Descriptor().Identity() ||
                           !ArrayRangesOverlap(from.data(), from.size_bytes(),
                                               to.data(), to.size_bytes()),
                       ArrayErrorCode::kAliasing);
          owners_[i][1] = &op.input.Descriptor();
        } else if (op.kind == Kind::kGemm) {
          ArrayRequire(
              op.gemm &&
                  &op.gemm->Output().Descriptor().Context() == &context_ &&
                  op.gemm->Output().Descriptor().Identity() ==
                      op.output.Descriptor().Identity(),
              ArrayErrorCode::kBackend);
        }
      }
    });
    for (const auto& op : operations_) {
      context_.MatchWords(std::array<std::uint64_t, 5>{
          as<std::uint64_t>(op.kind), op.output.Descriptor().Identity(),
          op.input.IsBound() ? op.input.Descriptor().Identity() : 0,
          op.gemm ? op.gemm->Identity() : 0, op.input.IsConjugated()});
      context_.MatchWords(GlobalArrayScalarWords(op.alpha));
      context_.MatchWords(GlobalArrayScalarWords(op.beta));
    }
  }
  ExecutionContext& context_;
  std::array<GlobalArrayPhase<T, rank>, phases> operations_;
  std::array<std::array<const GlobalArrayDescriptor<T, rank>*, 2>, phases>
      owners_{};
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_GA_HPP
