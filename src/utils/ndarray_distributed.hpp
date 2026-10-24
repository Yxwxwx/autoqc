#ifndef AUTOQC_UTILS_NDARRAY_DISTRIBUTED_HPP
#define AUTOQC_UTILS_NDARRAY_DISTRIBUTED_HPP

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
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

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

// Distributed descriptors and synchronous operations share the array interface.
enum class NDArrayDistribution : std::uint8_t { kBlock, kCyclic, kReplicated };
template <std::size_t rank>
struct NDArraySpec {
  std::array<std::size_t, rank> shape{}, tile_shape{};
  // Nonempty boundaries override tile_shape for that axis; Prepare copies them.
  std::array<std::span<const std::size_t>, rank> boundaries{};
  NDArrayDistribution distribution = NDArrayDistribution::kCyclic;
};
enum class NDArrayOperation : std::uint8_t {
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
  kSync
};
template <class T>
static std::array<std::uint64_t, 2> NDArrayScalarWords(T value) {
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
struct NDArrayStorageRequirements {
  std::size_t elements = 0, bytes = 0;
  std::size_t boundary_entries = 0, offset_entries = 0;
  std::size_t alignment = kDefaultAlignment;
};
template <class T, std::size_t rank>
class NDArrayStorage {
  static_assert(MpiArrayScalar<T>);
  static_assert(rank > 0 && rank <= 32);

 public:
  // Local, allocation-free; numerical values need not exist yet. Metadata
  // entries are allocated separately through the explicit PMR resource.
  static NDArrayStorageRequirements Query(const ExecutionContext& context,
                                          const NDArraySpec<rank>& spec) {
    ArrayRequire(spec.distribution <= NDArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayProduct(spec.shape), sizeof(T));
    std::array<std::size_t, rank> counts{};
    NDArrayStorageRequirements required;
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
    const auto local = spec.distribution == NDArrayDistribution::kReplicated
                           ? tiles
                           : tiles / ranks + (process < tiles % ranks);
    required.offset_entries = ArraySizeAdd(local, 1);
    const auto begin =
        tiles / ranks * process + std::min(process, tiles % ranks);
    for (std::size_t i = 0; i < local; ++i) {
      auto tile = spec.distribution == NDArrayDistribution::kCyclic
                      ? i * ranks + process
                  : spec.distribution == NDArrayDistribution::kBlock ? begin + i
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
    (void)ArrayMultiply(
        ArraySizeAdd(required.boundary_entries, required.offset_entries),
        sizeof(std::size_t));
    return required;
  }
  // Collective. Only local tile payload and local offset metadata are
  // allocated.
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec,
                 std::size_t local_byte_limit = kMaxAllocation)
      : NDArrayStorage(context, allocator, spec, {}, false, local_byte_limit) {}
  // Borrow existing live T objects. Caller storage must outlive this owner,
  // every lease/plan, and any open MPI window.
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec, std::span<T> payload,
                 std::size_t local_byte_limit = kMaxAllocation)
      : NDArrayStorage(context, allocator, spec, payload, true,
                       local_byte_limit) {}

 private:
  NDArrayStorage(ExecutionContext& context, Allocator allocator,
                 const NDArraySpec<rank>& spec, std::span<T> payload,
                 bool borrowed, std::size_t local_byte_limit)
      : context_(context),
        resource_(allocator),
        boundaries_(&resource_),
        offsets_(&resource_),
        shape_(spec.shape),
        distribution_(spec.distribution) {
    context.MatchWords(std::array<std::uint64_t, 4>{
        static_cast<std::uint64_t>(NDArrayOperation::kCreate), rank,
        ArrayMpiTypeTag<T>(), static_cast<std::uint64_t>(distribution_)});
    NDArrayStorageRequirements required;
    context.Validate([&] {
      required = Query(context, spec);
      ArrayRequire(required.bytes <= local_byte_limit,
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
      local_tiles_ = distribution_ == NDArrayDistribution::kReplicated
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
        auto memory = Buffer<T>::CreateForOverwrite(allocator, offsets_.back());
        ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
        owner_ = std::move(memory).Value();
        data_ = owner_.Span();
      }
    });
    identity_ = context.NewIdentity();
    context.RetainResource();
  }

 public:
  NDArrayStorage(const NDArrayStorage&) = delete;
  NDArrayStorage& operator=(const NDArrayStorage&) = delete;
  ~NDArrayStorage() {
    if (remote_open_ || borrows_.load(std::memory_order_relaxed)) {
      std::terminate();
    }
    context_.ReleaseResource();
  }
  NDArray<T, rank> Handle() {
    return NDArray<T, rank>(this);
  }
  NDArray<const T, rank> Handle() const {
    return NDArray<const T, rank>(this);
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
  NDArrayDistribution Distribution() const noexcept {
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
    return distribution_ == NDArrayDistribution::kReplicated
               ? tiles_
               : tiles_ / ranks +
                     (static_cast<std::size_t>(process) < tiles_ % ranks);
  }
  std::size_t TileIdForRank(std::size_t local, int process) const {
    ArrayRequire(local < TileCountForRank(process), ArrayErrorCode::kBounds);
    const auto ranks = static_cast<std::size_t>(context_.Size());
    const auto owner = static_cast<std::size_t>(process);
    return distribution_ == NDArrayDistribution::kCyclic ? local * ranks + owner
           : distribution_ == NDArrayDistribution::kBlock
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
    RemoteEntry(NDArrayOperation::kOpenRemote);
    context_.Require(!remote_open_, ArrayErrorCode::kBackend);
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
    RemoteEntry(NDArrayOperation::kCloseRemote);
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
    RemoteEntry(NDArrayOperation::kSync);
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

  template <bool read, class U, std::size_t local_rank>
  void Transfer(std::span<const std::size_t> origin,
                NDArray<U, local_rank> local, std::span<T> workspace,
                bool conjugated) const {
    static_assert(std::is_same_v<std::remove_const_t<U>, T>);
    context_.CheckThread();
    ArrayRequire(remote_open_ && !local.IsDistributed(),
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
        if (distribution_ == NDArrayDistribution::kReplicated && process != 0) {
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
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArrayMultiply(ArraySizeAdd(boundaries_.capacity(), offsets_.capacity()),
                      sizeof(std::size_t)));
  }
  std::size_t LocalTileId(std::size_t local) const {
    ArrayRequire(local < local_tiles_, ArrayErrorCode::kBounds);
    return distribution_ == NDArrayDistribution::kCyclic
               ? local * static_cast<std::size_t>(context_.Size()) +
                     static_cast<std::size_t>(context_.Rank())
           : distribution_ == NDArrayDistribution::kBlock ? local_begin_ + local
                                                          : local;
  }
  int Owner(std::size_t tile) const {
    ArrayRequire(tile < tiles_, ArrayErrorCode::kBounds);
    if (distribution_ == NDArrayDistribution::kReplicated) {
      return 0;
    }
    if (distribution_ == NDArrayDistribution::kCyclic) {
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
    return distribution_ == NDArrayDistribution::kReplicated ||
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
  void RemoteEntry(NDArrayOperation operation) const {
    context_.MatchWords(
        std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(operation),
                                     identity_, rank, ArrayMpiTypeTag<T>()});
  }
  std::pair<std::size_t, std::size_t> LocalRange(std::size_t tile) const {
    ArrayRequire(tile < tiles_ && IsLocal(tile), ArrayErrorCode::kBounds);
    const auto local = distribution_ == NDArrayDistribution::kCyclic
                           ? tile / static_cast<std::size_t>(context_.Size())
                       : distribution_ == NDArrayDistribution::kBlock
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
  void PrepareBoundaries(const NDArraySpec<rank>& spec) {
    ArrayRequire(distribution_ <= NDArrayDistribution::kReplicated,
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
  PmrResource resource_;
  std::pmr::vector<std::size_t> boundaries_, offsets_;
  Buffer<T> owner_;
  std::span<T> data_;
  std::array<std::size_t, rank> shape_, tile_counts_{};
  std::array<std::size_t, rank + 1> axis_offsets_{};
  NDArrayDistribution distribution_;
  std::size_t tiles_ = 0, local_tiles_ = 0, local_begin_ = 0;
  std::uint64_t identity_ = 0;
  mutable std::atomic<std::size_t> borrows_{0};
  mutable bool remote_open_ = false;
#if defined(AUTOQC_USE_MPI)
  mutable MPI_Win window_ = MPI_WIN_NULL;
#endif
};

template <class T, std::size_t r>
NDArray<T, r>::NDArray(StoragePointer storage)
    : shape_(storage->Shape()),
      size_(ArrayProduct(shape_)),
      distributed_(storage) {
  (void)ArrayMultiply(size_, sizeof(T));
}
template <class T, std::size_t r>
const NDArrayStorage<typename NDArray<T, r>::ValueType, r>&
NDArray<T, r>::Descriptor() const {
  ArrayRequire(IsDistributed(), ArrayErrorCode::kLayout);
  return *distributed_;
}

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
  friend class NDArray<T, rank>;
  TileLease(const NDArray<T, rank>& tensor, std::size_t tile)
      : storage_(tensor.distributed_), view_([&] {
          if constexpr (std::is_const_v<T>) {
            return storage_->ReadView(tile, tensor.conjugated_);
          } else {
            return storage_->WriteView(tile);
          }
        }()) {
    storage_->RetainBorrow();
  }
  typename NDArray<T, rank>::StoragePointer storage_;
  NDArray<T, rank> view_;
};

template <class T, std::size_t r>
TileLease<T, r> NDArray<T, r>::LocalTile(std::size_t tile) const {
  (void)Descriptor();
  return TileLease<T, r>(*this, tile);
}
template <class T, std::size_t r>
void NDArray<T, r>::OpenRemoteAccess() const {
  Descriptor().OpenRemoteAccess();
}
template <class T, std::size_t r>
void NDArray<T, r>::CloseRemoteAccess() const {
  Descriptor().CloseRemoteAccess();
}
template <class T, std::size_t r>
void NDArray<T, r>::Sync() const {
  Descriptor().Sync();
}
template <class T, std::size_t r>
template <std::size_t output_rank>
void NDArray<T, r>::GetInto(std::span<const std::size_t> origin,
                            NDArray<ValueType, output_rank> output,
                            std::span<ValueType> workspace) const {
  Descriptor().template Transfer<true>(origin, output, workspace, conjugated_);
}
template <class T, std::size_t r>
template <class U, std::size_t input_rank>
void NDArray<T, r>::PutFrom(std::span<const std::size_t> origin,
                            NDArray<U, input_rank> input,
                            std::span<ValueType> workspace) const
  requires(!std::is_const_v<T>)
{
  Descriptor().template Transfer<false>(origin, input, workspace, false);
}

template <class T, std::size_t rank>
static void NDArrayBegin(ExecutionContext& context, NDArrayOperation operation,
                         NDArray<T, rank> tensor) {
  context.MatchWords(
      std::array<std::uint64_t, 3>{static_cast<std::uint64_t>(operation), rank,
                                   ArrayMpiTypeTag<std::remove_const_t<T>>()});
  context.Validate([&] {
    ArrayRequire(
        tensor.IsDistributed() && &tensor.Descriptor().Context() == &context,
        ArrayErrorCode::kBackend);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      tensor.Descriptor().Identity(), tensor.IsConjugated()});
}
template <class T, std::size_t rank>
static void NDArrayMatchLayout(
    NDArray<T, rank> input, NDArray<const std::remove_const_t<T>, rank> other) {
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
void MapTiles(ExecutionContext& context, NDArray<T, rank> tensor,
              F&& function) {
  NDArrayBegin(context, NDArrayOperation::kMap, tensor);
  context.Execute(tensor.Descriptor().LocalTileCount(),
                  [&](std::size_t local, WorkerContext& worker) {
                    const auto tile = tensor.Descriptor().LocalTileId(local);
                    auto lease = tensor.LocalTile(tile);
                    function(tensor.Descriptor().TileOrigin(tile), lease.View(),
                             worker);
                  });
}
template <class T, std::size_t rank>
void Fill(ExecutionContext& context, NDArray<T, rank> output, T value)
  requires(!std::is_const_v<T>)
{
  NDArrayBegin(context, NDArrayOperation::kFill, output);
  context.MatchWords(NDArrayScalarWords(value));
  context.Execute(output.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                            WorkerContext&) {
    auto lease = output.LocalTile(output.Descriptor().LocalTileId(local));
    FillInto(lease.View(), value);
  });
}
template <class A, class T, std::size_t rank>
static void NDArrayCopyAxpy(ExecutionContext& context, NDArray<A, rank> source,
                            NDArray<T, rank> output, T alpha, bool copy) {
  static_assert(std::is_same_v<std::remove_const_t<A>, T>);
  NDArrayBegin(context,
               copy ? NDArrayOperation::kCopy : NDArrayOperation::kAxpy,
               output);
  context.Validate([&] {
    ArrayRequire(
        source.IsDistributed() && &source.Descriptor().Context() == &context,
        ArrayErrorCode::kBackend);
    NDArrayMatchLayout(output, source.AsConst());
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
  context.MatchWords(NDArrayScalarWords(alpha));
  context.Execute(output.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                            WorkerContext&) {
    const auto tile = output.Descriptor().LocalTileId(local);
    auto from = source.AsConst().LocalTile(tile);
    auto to = output.LocalTile(tile);
    for (std::size_t i = 0; i < to.View().Size(); ++i) {
      const auto value = from.View().Read(static_cast<std::ptrdiff_t>(i));
      auto& dest = to.View().data()[i];
      dest = copy ? value : dest + alpha * value;
    }
  });
}
template <class A, class T, std::size_t rank>
void Copy(ExecutionContext& context, NDArray<A, rank> source,
          NDArray<T, rank> output)
  requires(!std::is_const_v<T>)
{
  NDArrayCopyAxpy(context, source, output, T{1}, true);
}
template <class A, class T, std::size_t rank>
void Axpy(ExecutionContext& context, NDArray<A, rank> source,
          NDArray<T, rank> output, T alpha)
  requires(!std::is_const_v<T>)
{
  NDArrayCopyAxpy(context, source, output, alpha, false);
}
template <class T, std::size_t rank>
std::remove_const_t<T> Sum(ExecutionContext& context, NDArray<T, rank> tensor) {
  NDArrayBegin(context, NDArrayOperation::kSum, tensor);
  std::remove_const_t<T> result{};
  if (tensor.Descriptor().Distribution() != NDArrayDistribution::kReplicated ||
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
ArrayReal<T> Norm(ExecutionContext& context, NDArray<T, rank> tensor) {
  NDArrayBegin(context, NDArrayOperation::kNorm, tensor);
  using Real = ArrayReal<T>;
  Real scale = 0;
  bool nan = false, infinite = false;
  const bool contributes =
      tensor.Descriptor().Distribution() != NDArrayDistribution::kReplicated ||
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

struct NDArrayGemmStats {
  std::size_t workspace_bytes = 0;
  std::uint64_t panels = 0, packed_bytes = 0;
  std::uint64_t compute_rounds = 0, local_panels = 0, local_gemm_calls = 0;
  std::size_t max_active_owners = 0;
  double packing_seconds = 0;
};
enum class NDArrayGemmSchedule : std::uint8_t {
  kAuto,
  kStreaming,
  kConcurrentOwners
};

template <class T>
struct NDArrayGemmWorkspace {
  std::span<T> left, right, staging_left, staging_right;
};
struct NDArrayGemmRequirements {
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
class NDArrayGemmPlan {
  static_assert(rank == 2 || rank == 4);
  static constexpr std::size_t kHalf = rank / 2;

 public:
  // Local query; Auto reports the two-pair upper bound on multiple ranks.
  template <class A, class B>
  static NDArrayGemmRequirements Query(
      ExecutionContext& context, NDArray<A, rank> a, NDArray<B, rank> b,
      NDArray<T, rank> c, std::array<std::size_t, 3> block = {64, 64, 64},
      NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    ArrayRequire(c.IsDistributed() && &c.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);

    ArrayRequire(schedule <= NDArrayGemmSchedule::kConcurrentOwners,
                 ArrayErrorCode::kLayout);
    ArrayRequire(context.Policy().transfer_bytes >= sizeof(T),
                 ArrayErrorCode::kWorkspace);
    ArrayRequire(a.IsDistributed() && b.IsDistributed() &&
                     &a.Descriptor().Context() == &context &&
                     &b.Descriptor().Context() == &context,
                 ArrayErrorCode::kBackend);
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
        c.Descriptor().Distribution() != NDArrayDistribution::kReplicated,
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
    const NDArrayGemmRequirements required{
        block,
        ArrayMultiply(block[0], block[2]),
        ArrayMultiply(block[2], block[1]),
        context.Size() > 1 && schedule != NDArrayGemmSchedule::kStreaming
            ? std::size_t{2}
            : std::size_t{1},
        kDefaultAlignment,
        sizeof(T)};
    (void)required.Bytes();
    return required;
  }
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  std::array<std::size_t, 3> block = {64, 64, 64},
                  std::size_t workspace_limit = kMaxAllocation,
                  NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto)
      : NDArrayGemmPlan(context, allocator, a, b, c, {}, false, block,
                        workspace_limit, schedule) {}
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  NDArrayGemmWorkspace<T> workspace,
                  std::array<std::size_t, 3> block = {64, 64, 64},
                  std::size_t workspace_limit = kMaxAllocation,
                  NDArrayGemmSchedule schedule = NDArrayGemmSchedule::kAuto)
      : NDArrayGemmPlan(context, allocator, a, b, c, workspace, true, block,
                        workspace_limit, schedule) {}

 private:
  template <class A, class B>
  NDArrayGemmPlan(ExecutionContext& context, Allocator allocator,
                  NDArray<A, rank> a, NDArray<B, rank> b, NDArray<T, rank> c,
                  NDArrayGemmWorkspace<T> workspace, bool borrowed,
                  std::array<std::size_t, 3> block, std::size_t workspace_limit,
                  NDArrayGemmSchedule schedule)
      : context_(context),
        a_(a.AsConst()),
        b_(b.AsConst()),
        c_(c),
        block_(block) {
    static_assert(std::is_same_v<std::remove_const_t<A>, T> &&
                  std::is_same_v<std::remove_const_t<B>, T>);
    NDArrayBegin(context, NDArrayOperation::kPrepareGemm, c);
    context.Match(block, 0, 0);
    context.MatchWords(
        std::array<std::uint64_t, 1>{context.Policy().transfer_bytes});
    context.MatchWords(
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(schedule)});
    NDArrayGemmRequirements required;
    context.Validate([&] {
      required =
          Query(context, a_, b_, c_, block_, NDArrayGemmSchedule::kStreaming);
      ArrayRequire(schedule <= NDArrayGemmSchedule::kConcurrentOwners,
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
    schedule_ = schedule == NDArrayGemmSchedule::kAuto
                    ? (extra && context.MaxCount(!fits) == 0
                           ? NDArrayGemmSchedule::kConcurrentOwners
                           : NDArrayGemmSchedule::kStreaming)
                    : schedule;
    context.Validate([&] {
      required.pairs =
          schedule_ == NDArrayGemmSchedule::kConcurrentOwners && extra ? 2 : 1;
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
          ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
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
  NDArrayGemmPlan(const NDArrayGemmPlan&) = delete;
  NDArrayGemmPlan& operator=(const NDArrayGemmPlan&) = delete;
  ~NDArrayGemmPlan() {
    for (const auto* owner : owners_) {
      owner->ReleaseBorrow();
    }
    context_.ReleaseResource();
  }
  const NDArrayGemmStats& Stats() const noexcept {
    return stats_;
  }
  NDArrayGemmSchedule Schedule() const noexcept {
    return schedule_;
  }
  NDArray<T, rank> Output() const noexcept {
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
    const auto aw = NDArrayScalarWords(alpha), bw = NDArrayScalarWords(beta);
    context_.MatchWords(std::array<std::uint64_t, 13>{
        static_cast<std::uint64_t>(NDArrayOperation::kGemm), rank,
        ArrayMpiTypeTag<T>(), identity_, operands[0], operands[1], operands[2],
        operands[3], operands[4], aw[0], aw[1], bw[0], bw[1]});
    context_.Execute(c_.Descriptor().LocalTileCount(), [&](std::size_t local,
                                                           WorkerContext&) {
      auto tile = c_.LocalTile(c_.Descriptor().LocalTileId(local));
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
    if (schedule_ == NDArrayGemmSchedule::kConcurrentOwners) {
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
      auto tile = c_.LocalTile(output);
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
  static std::size_t MaxExtent(const NDArrayStorage<T, rank>& tensor,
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
  void PackPanel(NDArray<const T, rank> source, std::size_t tile,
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
  NDArray<const T, rank> a_, b_;
  NDArray<T, rank> c_;
  std::array<std::size_t, 3> block_;
  std::array<Buffer<T>, 4> backing_;
  NDArrayGemmWorkspace<T> workspace_;
  NDArrayGemmSchedule schedule_ = NDArrayGemmSchedule::kStreaming;
  std::uint64_t identity_ = 0;
  NDArrayGemmStats stats_;
  std::array<const NDArrayStorage<T, rank>*, 3> owners_{};
};

template <MpiArrayScalar T, std::size_t rank>
struct NDArrayPhase {
  enum class Kind : std::uint8_t { kFill, kCopy, kAxpy, kGemm };
  Kind kind;
  NDArray<T, rank> output;
  NDArray<const T, rank> input;
  NDArrayGemmPlan<T, rank>* gemm = nullptr;
  T alpha{}, beta{};
  static NDArrayPhase Fill(NDArray<T, rank> output, T value) {
    return {Kind::kFill, output, {}, nullptr, value, T{}};
  }
  template <class A>
  static NDArrayPhase Copy(NDArray<A, rank> source, NDArray<T, rank> output) {
    return {Kind::kCopy, output, source.AsConst(), nullptr, T{1}, T{}};
  }
  template <class A>
  static NDArrayPhase Axpy(NDArray<A, rank> source, NDArray<T, rank> output,
                           T alpha) {
    return {Kind::kAxpy, output, source.AsConst(), nullptr, alpha, T{1}};
  }
  static NDArrayPhase Gemm(NDArrayGemmPlan<T, rank>& plan, T alpha = T{1},
                           T beta = T{}) {
    return {Kind::kGemm, plan.Output(), {}, &plan, alpha, beta};
  }
};

// Finite synchronous builtin operations; no closure serialization or task DAG.
// Tensor owners and referenced GEMM plans must outlive this borrowed plan.
template <MpiArrayScalar T, std::size_t rank, std::size_t phases>
class PhasePlan {
 public:
  PhasePlan(ExecutionContext& context,
            const std::array<NDArrayPhase<T, rank>, phases>& operations)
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
  PhasePlan(const PhasePlan&) = delete;
  PhasePlan& operator=(const PhasePlan&) = delete;
  ~PhasePlan() {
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
      using Kind = typename NDArrayPhase<T, rank>::Kind;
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
        static_cast<std::uint64_t>(NDArrayOperation::kPhases), phases, rank,
        ArrayMpiTypeTag<T>()});
    context_.Validate([&] {
      using Kind = typename NDArrayPhase<T, rank>::Kind;
      for (std::size_t i = 0; i < phases; ++i) {
        const auto& op = operations_[i];
        ArrayRequire(op.kind <= Kind::kGemm && op.output.IsDistributed() &&
                         &op.output.Descriptor().Context() == &context_,
                     ArrayErrorCode::kBackend);
        owners_[i][0] = &op.output.Descriptor();
        ArrayRequire(op.kind == Kind::kGemm || !op.gemm,
                     ArrayErrorCode::kBackend);
        ArrayRequire(op.kind == Kind::kCopy || op.kind == Kind::kAxpy ||
                         !op.input.IsDistributed(),
                     ArrayErrorCode::kBackend);
        if (op.kind == Kind::kCopy || op.kind == Kind::kAxpy) {
          ArrayRequire(op.input.IsDistributed() &&
                           &op.input.Descriptor().Context() == &context_,
                       ArrayErrorCode::kBackend);
          NDArrayMatchLayout(op.output, op.input);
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
          op.input.IsDistributed() ? op.input.Descriptor().Identity() : 0,
          op.gemm ? op.gemm->Identity() : 0, op.input.IsConjugated()});
      context_.MatchWords(NDArrayScalarWords(op.alpha));
      context_.MatchWords(NDArrayScalarWords(op.beta));
    }
  }
  ExecutionContext& context_;
  std::array<NDArrayPhase<T, rank>, phases> operations_;
  std::array<std::array<const NDArrayStorage<T, rank>*, 2>, phases> owners_{};
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_NDARRAY_DISTRIBUTED_HPP
