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
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

#ifdef AUTOQC_USE_MPI
#include <mpi.h>

#include <complex>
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
    base += static_cast<std::size_t>(chunk);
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
  kFinalize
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
struct GlobalArrayRequirements {
  std::size_t elements = 0, bytes = 0, metadata_bytes = 0;
  std::size_t TotalBytes() const {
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
  template <std::size_t r>
  void GetInto(std::span<const std::size_t> origin,
               NDArray<ValueType, r> output,
               std::span<ValueType> workspace) const {
    Descriptor().template Transfer<true>(origin, output, workspace,
                                         conjugated_);
  }
  template <class U, std::size_t r>
  void PutFrom(std::span<const std::size_t> origin, NDArray<U, r> input,
               std::span<ValueType> workspace) const
    requires(!std::is_const_v<T>)
  {
    Descriptor().template Transfer<false>(origin, input, workspace, false);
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

 public:
  // Local, allocation-free; numerical values need not exist yet. Metadata
  // entries are allocated separately through the explicit PMR resource.
  static GlobalArrayRequirements Query(const ExecutionContext& context,
                                       const GlobalArraySpec<rank>& spec) {
    ArrayRequire(spec.distribution <= GlobalArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        spec.state <= GlobalArrayState::kPartialSum &&
            (spec.state != GlobalArrayState::kPartialSum ||
             spec.distribution == GlobalArrayDistribution::kReplicated),
        ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayProduct(spec.shape), sizeof(T));
    std::array<std::size_t, rank> counts{};
    GlobalArrayRequirements required;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto boundaries = spec.boundaries[axis];
      if (!boundaries.empty()) {
        ArrayRequire(boundaries.front() == 0 &&
                     boundaries.back() == spec.shape[axis]);
        for (std::size_t i = 1; i < boundaries.size(); ++i) {
          ArrayRequire(boundaries[i] > boundaries[i - 1]);
        }
        counts[axis] = boundaries.size() - 1;
      } else {
        ArrayRequire(spec.tile_shape[axis] != 0, ArrayErrorCode::kShape);
        counts[axis] = spec.shape[axis] / spec.tile_shape[axis] +
                       (spec.shape[axis] % spec.tile_shape[axis] != 0);
      }
      required.boundary_entries = ArraySizeAdd(required.boundary_entries,
                                               ArraySizeAdd(counts[axis], 1));
    }
    const auto tiles = ArrayProduct(counts);
    const auto ranks = static_cast<std::size_t>(context.Size());
    const auto process = static_cast<std::size_t>(context.Rank());
    const auto local = spec.distribution == GlobalArrayDistribution::kReplicated
                           ? tiles
                           : tiles / ranks + (process < tiles % ranks);
    required.offset_entries = ArraySizeAdd(local, 1);
    const auto begin =
        tiles / ranks * process + std::min(process, tiles % ranks);
    for (std::size_t i = 0; i < local; ++i) {
      auto tile = spec.distribution == GlobalArrayDistribution::kCyclic
                      ? i * ranks + process
                  : spec.distribution == GlobalArrayDistribution::kBlock
                      ? begin + i
                      : i;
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
  GlobalArrayDescriptor(ConstructionKey, ExecutionContext& context,
                        Allocator allocator, const GlobalArraySpec<rank>& spec,
                        std::size_t local_byte_limit = kMaxAllocation)
      : GlobalArrayDescriptor(context, allocator, spec, {}, false,
                              local_byte_limit) {}
  // Borrow existing live T objects. Caller storage must outlive this owner,
  // every lease/plan, and any open MPI window.
  GlobalArrayDescriptor(ConstructionKey, ExecutionContext& context,
                        Allocator allocator, const GlobalArraySpec<rank>& spec,
                        std::span<T> payload,
                        std::size_t local_byte_limit = kMaxAllocation)
      : GlobalArrayDescriptor(context, allocator, spec, payload, true,
                              local_byte_limit) {}

 private:
  GlobalArrayDescriptor(ExecutionContext& context, Allocator allocator,
                        const GlobalArraySpec<rank>& spec, std::span<T> payload,
                        bool borrowed, std::size_t local_byte_limit)
      : context_(context),
        budget_(allocator, local_byte_limit - sizeof(GlobalArrayDescriptor) -
                               (borrowed ? Query(context, spec).bytes : 0)),
        resource_(budget_.GetAllocator()),
        boundaries_(&resource_),
        offsets_(&resource_),
        shape_(spec.shape),
        distribution_(spec.distribution),
        state_(spec.state) {
    context.MatchWords(std::array<std::uint64_t, 5>{
        static_cast<std::uint64_t>(GlobalArrayOperation::kCreate), rank,
        ArrayMpiTypeTag<T>(), static_cast<std::uint64_t>(distribution_),
        static_cast<std::uint64_t>(state_)});
    GlobalArrayRequirements required;
    context.Validate([&] {
      required = Query(context, spec);
      ArrayRequire(required.TotalBytes() <= local_byte_limit,
                   ArrayErrorCode::kWorkspace);
      boundaries_.reserve(required.boundary_entries);
      PrepareBoundaries(spec);
    });
    context.Match(shape_, static_cast<int>(ArrayMpiTypeTag<T>()), 0);
    context.Match(tile_counts_, 0, 0);
    context.Match(boundaries_, 0, 0);
    context.Validate([&] {
      const auto processes = static_cast<std::size_t>(context.Size());
      const auto process = static_cast<std::size_t>(context.Rank());
      const auto quotient = tiles_ / processes, remainder = tiles_ % processes;
      local_begin_ = quotient * process + std::min(process, remainder);
      local_tiles_ = distribution_ == GlobalArrayDistribution::kReplicated
                         ? tiles_
                         : quotient + (process < remainder);
      offsets_.reserve(ArraySizeAdd(local_tiles_, 1));
      offsets_.push_back(0);
      for (std::size_t i = 0; i < local_tiles_; ++i) {
        offsets_.push_back(ArraySizeAdd(
            offsets_.back(), ArrayProduct(TileShape(LocalTileId(i)))));
      }
      ArrayRequire(
          ArrayMultiply(offsets_.back(), sizeof(T)) <= local_byte_limit,
          ArrayErrorCode::kWorkspace);
      if (borrowed) {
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
    identity_ = context.NewIdentity();
    context.RetainResource();
  }

 public:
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
    const auto ranks = static_cast<std::size_t>(context_.Size());
    return distribution_ == GlobalArrayDistribution::kReplicated
               ? tiles_
               : tiles_ / ranks +
                     (static_cast<std::size_t>(process) < tiles_ % ranks);
  }
  std::size_t TileIdForRank(std::size_t local, int process) const {
    ArrayRequire(local < TileCountForRank(process), ArrayErrorCode::kBounds);
    const auto ranks = static_cast<std::size_t>(context_.Size());
    const auto owner = static_cast<std::size_t>(process);
    return distribution_ == GlobalArrayDistribution::kCyclic
               ? local * ranks + owner
           : distribution_ == GlobalArrayDistribution::kBlock
               ? (tiles_ / ranks) * owner + std::min(owner, tiles_ % ranks) +
                     local
               : local;
  }
  std::size_t LocalBytes() const noexcept {
    return data_.size_bytes();
  }
  std::span<const T> LocalStorage() const noexcept {
    return data_;
  }
  void OpenRemoteAccess() const {
    RemoteEntry(GlobalArrayOperation::kOpenRemote);
    context_.Require(!remote_open_ && state_ == GlobalArrayState::kComplete,
                     ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_MPI)
    if (context_.Size() > 1) {
      context_.Validate([&] {
        ArrayRequire(
            data_.size_bytes() <=
                static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max()),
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
    context_.Require(remote_open_, ArrayErrorCode::kBackend);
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
      context_.CheckTransport(MPI_Win_flush_all(window_));
      context_.CheckTransport(MPI_Win_sync(window_));
      context_.CheckTransport(MPI_Barrier(context_.Communicator()));
      context_.CheckTransport(MPI_Win_sync(window_));
    }
#endif
  }

 private:
  template <class, std::size_t>
  friend class GlobalArrayView;
  template <bool read, class U, std::size_t local_rank>
  void Transfer(std::span<const std::size_t> origin,
                NDArray<U, local_rank> local, std::span<T> workspace,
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
    if (!local.Size()) {
      return;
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
               static_cast<std::size_t>(std::numeric_limits<int>::max())});
          const auto position = local.Offset(index);
          if constexpr (!read) {
            for (std::size_t j = 0; j < width; ++j) {
              workspace[j] =
                  local.Read(position + static_cast<std::ptrdiff_t>(j) *
                                            local.strides().back());
            }
          }
#if defined(AUTOQC_USE_MPI)
          if (window_ != MPI_WIN_NULL) {
            const auto displacement = static_cast<MPI_Aint>(offset + remote);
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
              local.data()[position + static_cast<std::ptrdiff_t>(j) *
                                          local.strides().back()] =
                  conjugated ? ArrayConjugate(workspace[j]) : workspace[j];
            }
          }
          first += width;
        }
        offset += ArrayProduct(tile_shape);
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
               ? local * static_cast<std::size_t>(context_.Size()) +
                     static_cast<std::size_t>(context_.Rank())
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
      return static_cast<int>(tile % static_cast<std::size_t>(context_.Size()));
    }
    const auto processes = static_cast<std::size_t>(context_.Size());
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
    context_.MatchWords(
        std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(operation),
                                     identity_, rank, ArrayMpiTypeTag<T>()});
  }
  std::pair<std::size_t, std::size_t> LocalRange(std::size_t tile) const {
    ArrayRequire(tile < tiles_ && IsLocal(tile), ArrayErrorCode::kBounds);
    const auto local = distribution_ == GlobalArrayDistribution::kCyclic
                           ? tile / static_cast<std::size_t>(context_.Size())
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
    (void)ArrayProduct(shape_);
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
  }
  ExecutionContext& context_;
  BudgetAllocator<false> budget_;
  PmrResource resource_;
  std::pmr::vector<std::size_t> boundaries_, offsets_;
  Buffer<T> owner_;
  std::span<T> data_;
  std::array<std::size_t, rank> shape_, tile_counts_{};
  std::array<std::size_t, rank + 1> axis_offsets_{};
  GlobalArrayDistribution distribution_;
  GlobalArrayState state_;
  std::size_t tiles_ = 0, local_tiles_ = 0, local_begin_ = 0;
  std::uint64_t identity_ = 0;
  mutable std::atomic<std::size_t> borrows_{0};
  mutable bool remote_open_ = false;
#if defined(AUTOQC_USE_MPI)
  mutable MPI_Win window_ = MPI_WIN_NULL;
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
  GlobalArray(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<rank>& spec,
              std::size_t limit = kMaxAllocation)
      : GlobalArray(context, allocator, spec, {}, false, limit) {}
  GlobalArray(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<rank>& spec, std::span<T> payload,
              std::size_t limit = kMaxAllocation)
      : GlobalArray(context, allocator, spec, payload, true, limit) {}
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
              bool borrowed, std::size_t limit) {
    limit = std::min(limit, context.MemoryLimit());
    context.Validate([&] {
      const auto required = Query(context, spec);
      ArrayRequire(required.TotalBytes() <= limit, ArrayErrorCode::kWorkspace);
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
    descriptor_ = borrowed ? std::construct_at(pointer, Key{}, context,
                                               allocator, spec, payload, limit)
                           : std::construct_at(pointer, Key{}, context,
                                               allocator, spec, limit);
  }
  Buffer<std::byte> backing_;
  GlobalArrayDescriptor<T, rank>* descriptor_ = nullptr;
};

template <class T, std::size_t rank>
static void GlobalArrayBegin(ExecutionContext& context,
                             GlobalArrayOperation operation,
                             GlobalArrayView<T, rank> tensor) {
  context.MatchWords(
      std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(operation), rank,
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
      const auto value = from.View().Read(static_cast<std::ptrdiff_t>(i));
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
        result += lease.View().Read(static_cast<std::ptrdiff_t>(i));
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
          function(std::abs(lease.View().Read(static_cast<std::ptrdiff_t>(i))));
        }
      }
    }
  };
  visit([&](Real value) {
    nan = nan || std::isnan(value);
    infinite = infinite || std::isinf(value);
    scale = std::max(scale, value);
  });
  if (context.Sum(static_cast<double>(nan)) != 0) {
    return std::numeric_limits<Real>::quiet_NaN();
  }
  if (context.Sum(static_cast<double>(infinite)) != 0) {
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
  kConcurrentOwners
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
// axis boundaries must match exactly. Inputs can be read-only/conjugated.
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

    ArrayRequire(schedule <= GlobalArrayGemmSchedule::kConcurrentOwners,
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
    for (std::size_t axis = 0; axis < kHalf; ++axis) {
      ArrayRequire(
          std::ranges::equal(a.Descriptor().Boundaries(axis),
                             c.Descriptor().Boundaries(axis)) &&
          std::ranges::equal(b.Descriptor().Boundaries(axis + kHalf),
                             c.Descriptor().Boundaries(axis + kHalf)) &&
          std::ranges::equal(a.Descriptor().Boundaries(axis + kHalf),
                             b.Descriptor().Boundaries(axis)));
    }
    for (auto extent : block) {
      ArrayRequire(extent > 0, ArrayErrorCode::kWorkspace);
    }
    block[0] = std::min(block[0], MaxExtent(c.Descriptor(), 0));
    block[1] = std::min(block[1], MaxExtent(c.Descriptor(), kHalf));
    block[2] = std::min(block[2], MaxExtent(a.Descriptor(), kHalf));
    ArrayRequire(
        MaxExtent(c.Descriptor(), kHalf) <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kOverflow);
    for (auto extent : block) {
      ArrayRequire(extent <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
    }
    const GlobalArrayGemmRequirements required{
        block,
        ArrayMultiply(block[0], block[2]),
        ArrayMultiply(block[2], block[1]),
        context.Size() > 1 && schedule != GlobalArrayGemmSchedule::kStreaming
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
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(schedule)});
    GlobalArrayGemmRequirements required;
    context.Validate([&] {
      required = Query(context, a_, b_, c_, block_,
                       GlobalArrayGemmSchedule::kStreaming);
      ArrayRequire(schedule <= GlobalArrayGemmSchedule::kConcurrentOwners,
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
        static_cast<std::uint64_t>(GlobalArrayOperation::kGemm), rank,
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
    if (alpha == T{} || !block_[2]) {
      return;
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

 private:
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
        outer
            ? std::min(rows,
                       static_cast<std::size_t>(context_.Policy().max_threads))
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
  std::array<const GlobalArrayDescriptor<T, rank>*, 3> owners_{};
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
        static_cast<std::uint64_t>(GlobalArrayOperation::kPhases), phases, rank,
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
          static_cast<std::uint64_t>(op.kind),
          op.output.Descriptor().Identity(),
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
