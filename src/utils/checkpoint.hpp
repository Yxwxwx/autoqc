#ifndef AUTOQC_CHECKPOINT_HPP
#define AUTOQC_CHECKPOINT_HPP

#if defined(AUTOQC_USE_HDF5)
#include <H5Dpublic.h>
#include <H5Gpublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <H5public.h>

#include "utils/ga.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"

#ifdef AUTOQC_USE_HDF5
#include <complex>
#include <exception>
#include <utility>
#endif

namespace autoqc {

constexpr bool CheckpointWriteAvailable() noexcept {
  return HdfStorageAvailable() && ScratchFilesystemAvailable();
}
struct CheckpointArraySpec {
  std::string_view name;
  StorageDtype dtype = StorageDtype::kByte;
  std::size_t rank = 0;
  std::array<std::size_t, 32> shape{}, chunks{};
  HdfLayout layout = HdfLayout::kContiguous;
};
enum class CheckpointReadMode : std::uint8_t { kExact, kDiscoverShapes };
template <StorageScalar T, std::size_t rank>
CheckpointArraySpec CheckpointArray(std::string_view name,
                                    std::array<std::size_t, rank> shape,
                                    HdfLayout layout = HdfLayout::kContiguous,
                                    std::array<std::size_t, rank> chunks = {}) {
  static_assert(rank > 0 && rank <= 32);
  CheckpointArraySpec spec;
  spec.name = name;
  spec.dtype = StorageType<T>();
  spec.rank = rank;
  spec.layout = layout;
  std::copy(shape.begin(), shape.end(), spec.shape.begin());
  std::copy(chunks.begin(), chunks.end(), spec.chunks.begin());
  return spec;
}
inline std::size_t CheckpointElementBytes(StorageDtype dtype) {
  switch (dtype) {
    case StorageDtype::kFloat32:
    case StorageDtype::kInt32:
    case StorageDtype::kUint32:
      return 4;
    case StorageDtype::kFloat64:
    case StorageDtype::kComplex64:
    case StorageDtype::kInt64:
    case StorageDtype::kUint64:
      return 8;
    case StorageDtype::kComplex128:
      return 16;
    case StorageDtype::kInt16:
    case StorageDtype::kUint16:
      return 2;
    case StorageDtype::kInt8:
    case StorageDtype::kUint8:
    case StorageDtype::kByte:
      return 1;
  }
  throw StorageError(StorageErrorCode::kSchema);
}
struct CheckpointEntry {
  std::array<char, 129> name{};
  StorageDtype dtype = StorageDtype::kByte;
  std::size_t rank = 0;
  std::array<std::size_t, 32> shape{}, chunks{};
  HdfLayout layout = HdfLayout::kContiguous;
  bool complete = false;
  template <std::size_t r>
  HdfDatasetSpec<r> DatasetSpec() const {
    HdfDatasetSpec<r> spec;
    spec.layout = layout;
    std::copy_n(shape.begin(), r, spec.shape.begin());
    std::copy_n(chunks.begin(), r, spec.chunks.begin());
    return spec;
  }
};

// Collective preparation; owns a bounded deep copy of all caller metadata.
class CheckpointManifest {
 public:
  CheckpointManifest(ExecutionContext& context, Allocator allocator,
                     std::span<const CheckpointArraySpec> specs)
      : resource_(allocator), entries_(&resource_) {
    context.MatchWords(std::array<std::uint64_t, 2>{0x43484b4d, specs.size()});
    context.Validate([&] {
      StorageRequire(!specs.empty(), StorageErrorCode::kSchema);
      (void)ArrayMultiply(specs.size(), sizeof(CheckpointEntry));
      entries_.resize(specs.size());
      for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        CheckStorageName(spec.name);
        ArrayRequire(spec.rank > 0 && spec.rank <= 32 &&
                         spec.dtype <= StorageDtype::kByte &&
                         spec.layout <= HdfLayout::kChunked,
                     ArrayErrorCode::kLayout);
        auto& entry = entries_[i];
        std::copy(spec.name.begin(), spec.name.end(), entry.name.begin());
        entry.dtype = spec.dtype;
        entry.rank = spec.rank;
        entry.layout = spec.layout;
        std::copy_n(spec.shape.begin(), spec.rank, entry.shape.begin());
        std::copy_n(spec.chunks.begin(), spec.rank, entry.chunks.begin());
        const auto bytes = CheckpointElementBytes(spec.dtype);
        (void)ArrayMultiply(
            ArrayProduct(std::span(entry.shape).first(spec.rank)), bytes);
        for (std::size_t axis = 0; axis < spec.rank; ++axis) {
          ArrayRequire(spec.layout == HdfLayout::kChunked
                           ? entry.chunks[axis] > 0 &&
                                 (entry.shape[axis] == 0 ||
                                  entry.chunks[axis] <= entry.shape[axis])
                           : entry.chunks[axis] == 0,
                       ArrayErrorCode::kLayout);
        }
        if (spec.layout == HdfLayout::kChunked) {
          ArrayRequire(
              ArrayMultiply(
                  ArrayProduct(std::span(entry.chunks).first(spec.rank)),
                  bytes) < std::numeric_limits<std::uint32_t>::max(),
              ArrayErrorCode::kOverflow);
        }
        for (std::size_t j = 0; j < i; ++j) {
          StorageRequire(spec.name != std::string_view(entries_[j].name.data()),
                         StorageErrorCode::kSchema);
        }
      }
    });
    for (const auto& entry : entries_) {
      StorageMatchText(context, entry.name.data());
      std::array<std::uint64_t, 67> words{};
      words[0] = static_cast<std::uint64_t>(entry.dtype);
      words[1] = entry.rank;
      words[2] = static_cast<std::uint64_t>(entry.layout);
      for (std::size_t i = 0; i < 32; ++i) {
        words[3 + i] = entry.shape[i];
        words[35 + i] = entry.chunks[i];
      }
      context.MatchWords(words);
    }
  }
  CheckpointManifest(const CheckpointManifest&) = delete;
  CheckpointManifest& operator=(const CheckpointManifest&) = delete;
  ~CheckpointManifest() = default;
  std::span<CheckpointEntry> Entries() noexcept {
    return entries_;
  }
  std::span<const CheckpointEntry> Entries() const noexcept {
    return entries_;
  }
  std::size_t MetadataBytes() const {
    return entries_.capacity() * sizeof(CheckpointEntry);
  }
  std::size_t Index(std::string_view name) const {
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      if (name == entries_[i].name.data()) {
        return i;
      }
    }
    throw StorageError(StorageErrorCode::kSchema);
  }
#if defined(AUTOQC_USE_HDF5)
  void DiscoverShapes(HdfFile& file);
#endif

 private:
  PmrResource resource_;
  std::pmr::vector<CheckpointEntry> entries_;
};

#if defined(AUTOQC_USE_HDF5)
inline HdfHandle CheckpointDiskType(StorageDtype dtype, HdfGuard guard) {
  switch (dtype) {
    case StorageDtype::kFloat32:
      return HdfType<float>(true, guard);
    case StorageDtype::kFloat64:
      return HdfType<double>(true, guard);
    case StorageDtype::kComplex64:
      return HdfType<std::complex<float>>(true, guard);
    case StorageDtype::kComplex128:
      return HdfType<std::complex<double>>(true, guard);
    case StorageDtype::kInt8:
      return HdfType<std::int8_t>(true, guard);
    case StorageDtype::kUint8:
      return HdfType<std::uint8_t>(true, guard);
    case StorageDtype::kInt16:
      return HdfType<std::int16_t>(true, guard);
    case StorageDtype::kUint16:
      return HdfType<std::uint16_t>(true, guard);
    case StorageDtype::kInt32:
      return HdfType<std::int32_t>(true, guard);
    case StorageDtype::kUint32:
      return HdfType<std::uint32_t>(true, guard);
    case StorageDtype::kInt64:
      return HdfType<std::int64_t>(true, guard);
    case StorageDtype::kUint64:
      return HdfType<std::uint64_t>(true, guard);
    case StorageDtype::kByte:
      return HdfType<std::byte>(true, guard);
  }
  throw StorageError(StorageErrorCode::kSchema);
}

// Metadata hooks reuse the existing file's checked native/MPIO boundary.
class CheckpointMetadata {
 public:
  // The caller supplies a bounded, ordered schema: only a prefix may exist.
  // Names, scalar types and ranks remain prescribed; only extents are read.
  static std::size_t DiscoverShapes(HdfFile& file,
                                    std::span<CheckpointEntry> entries) {
    std::size_t count = 0;
    Native(file, [&] {
      const auto guard = file.guard_;
      const auto required =
          HdfReadInteger(file.file_.Get(), "required_arrays", guard);
      guard.Require(required > 0 && required <= entries.size(),
                    StorageErrorCode::kSchema);
      count = static_cast<std::size_t>(required);
      HdfHandle manifest(H5Gopen2(file.file_.Get(), "/manifest", H5P_DEFAULT),
                         H5Gclose, guard);
      for (auto& entry : entries.first(count)) {
        HdfHandle group(
            H5Gopen2(manifest.Get(), entry.name.data(), H5P_DEFAULT), H5Gclose,
            guard);
        HdfMatchText(group.Get(), "logical_dtype", StorageTypeName(entry.dtype),
                     guard);
        guard.Require(HdfReadInteger(group.Get(), "rank", guard) == entry.rank,
                      StorageErrorCode::kSchema);
        for (std::size_t axis = 0; axis < entry.rank; ++axis) {
          ScratchPath name;
          name.Assign("extent_");
          name.Number(axis);
          const auto extent = HdfReadInteger(group.Get(), name.CStr(), guard);
          ArrayRequire(std::in_range<std::size_t>(extent),
                       ArrayErrorCode::kOverflow);
          entry.shape[axis] = static_cast<std::size_t>(extent);
        }
        (void)ArrayMultiply(
            ArrayProduct(std::span(entry.shape).first(entry.rank)),
            CheckpointElementBytes(entry.dtype));
      }
    });
    if (file.Backend() == HdfBackend::kRootStreaming) {
      file.context_.Broadcast(std::span(&count, 1), file.policy_.root);
      for (auto& entry : entries.first(count)) {
        file.context_.Broadcast(std::span(entry.shape).first(entry.rank),
                                file.policy_.root);
      }
    }
    return count;
  }
  template <class F>
  static void Execute(F&& function) {
    try {
      function();
    } catch (const StorageError&) {
      throw ArrayError(ArrayErrorCode::kBackend);
    }
  }
  template <class File>
  static void CloseAfterFailure(File& file) {
    try {
      file.Close();
    } catch (...) {
      file.Close();
    }
  }
  template <class F>
  static void Native(HdfFile& file, F&& function) {
    file.context_.MatchWords(
        std::array<std::uint64_t, 2>{0x43484b48, file.identity_});
    file.context_.Validate([&] {
      file.CheckOpen();
      StorageRequire(file.datasets_ == 0, StorageErrorCode::kLifetime);
    });
    if (file.Scope() == StorageScope::kSerial) {
      file.context_.Validate(std::forward<F>(function));
    } else {
      file.Native(std::forward<F>(function));
    }
  }
  static void Initialize(HdfFile& file,
                         std::span<const CheckpointEntry> entries,
                         std::string_view publication) {
    Native(file, [&] {
      const auto guard = file.guard_;
      HdfWriteInteger(file.file_.Get(), "checkpoint_schema", 1, guard);
      HdfWriteInteger(file.file_.Get(), "required_arrays", entries.size(),
                      guard);
      HdfWriteText(file.file_.Get(), "publication_name", publication, guard);
      HdfHandle manifest(H5Gcreate2(file.file_.Get(), "/manifest", H5P_DEFAULT,
                                    H5P_DEFAULT, H5P_DEFAULT),
                         H5Gclose, guard);
      for (const auto& entry : entries) {
        HdfHandle group(H5Gcreate2(manifest.Get(), entry.name.data(),
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                        H5Gclose, guard);
        HdfWriteText(group.Get(), "logical_dtype", StorageTypeName(entry.dtype),
                     guard);
        HdfWriteInteger(group.Get(), "rank", entry.rank, guard);
        HdfWriteInteger(group.Get(), "complete", 0, guard);
        for (std::size_t i = 0; i < entry.rank; ++i) {
          ScratchPath axis;
          axis.Assign("extent_");
          axis.Number(i);
          HdfWriteInteger(group.Get(), axis.CStr(), entry.shape[i], guard);
        }
        group.Close();
      }
      manifest.Close();
    });
  }
  static void CompleteArray(HdfFile& file, std::string_view name) {
    Native(file, [&] {
      ScratchPath path;
      path.Assign("/manifest/");
      path.Append(name);
      HdfHandle group(H5Gopen2(file.file_.Get(), path.CStr(), H5P_DEFAULT),
                      H5Gclose, file.guard_);
      file.guard_.Require(
          HdfReadInteger(group.Get(), "complete", file.guard_) == 0,
          StorageErrorCode::kSchema);
      HdfWriteInteger(group.Get(), "complete", 1, file.guard_);
      group.Close();
    });
  }
  static void Verify(HdfFile& file, std::span<const CheckpointEntry> entries,
                     std::string_view publication) {
    Native(file, [&] {
      const auto guard = file.guard_;
      guard.Require(
          HdfReadInteger(file.file_.Get(), "checkpoint_schema", guard) == 1 &&
              HdfReadInteger(file.file_.Get(), "required_arrays", guard) ==
                  entries.size() &&
              file.Generation() > 0,
          StorageErrorCode::kSchema);
      HdfMatchText(file.file_.Get(), "publication_name", publication, guard);
      HdfHandle manifest(H5Gopen2(file.file_.Get(), "/manifest", H5P_DEFAULT),
                         H5Gclose, guard);
      HdfHandle arrays(H5Gopen2(file.file_.Get(), "/arrays", H5P_DEFAULT),
                       H5Gclose, guard);
      H5G_info_t info{};
      HdfCheck(H5Gget_info(manifest.Get(), &info), guard);
      guard.Require(info.nlinks == entries.size(), StorageErrorCode::kSchema);
      HdfCheck(H5Gget_info(arrays.Get(), &info), guard);
      guard.Require(info.nlinks == entries.size(), StorageErrorCode::kSchema);
      HdfHandle access(H5Pcreate(H5P_DATASET_ACCESS), H5Pclose, guard);
      HdfCheck(
          H5Pset_chunk_cache(access.Get(), 17, file.limits_.chunk_bytes, 0.0),
          guard);
      for (const auto& entry : entries) {
        HdfHandle group(
            H5Gopen2(manifest.Get(), entry.name.data(), H5P_DEFAULT), H5Gclose,
            guard);
        HdfMatchText(group.Get(), "logical_dtype", StorageTypeName(entry.dtype),
                     guard);
        guard.Require(
            HdfReadInteger(group.Get(), "rank", guard) == entry.rank &&
                HdfReadInteger(group.Get(), "complete", guard) == 1,
            StorageErrorCode::kSchema);
        for (std::size_t i = 0; i < entry.rank; ++i) {
          ScratchPath axis;
          axis.Assign("extent_");
          axis.Number(i);
          guard.Require(
              HdfReadInteger(group.Get(), axis.CStr(), guard) == entry.shape[i],
              StorageErrorCode::kSchema);
        }
        ScratchPath path;
        path.Assign(entry.name.data());
        path.Component("data");
        HdfHandle data(H5Dopen2(arrays.Get(), path.CStr(), access.Get()),
                       H5Dclose, guard);
        HdfHandle type(H5Dget_type(data.Get()), H5Tclose, guard);
        auto expected = CheckpointDiskType(entry.dtype, guard);
        HdfHandle space(H5Dget_space(data.Get()), H5Sclose, guard);
        guard.Require(H5Tequal(type.Get(), expected.Get()) > 0 &&
                          H5Sget_simple_extent_ndims(space.Get()) ==
                              static_cast<int>(entry.rank),
                      StorageErrorCode::kSchema);
        std::array<hsize_t, 32> shape{};
        HdfCheck(H5Sget_simple_extent_dims(space.Get(), shape.data(), nullptr),
                 guard);
        for (std::size_t i = 0; i < entry.rank; ++i) {
          guard.Require(shape[i] == entry.shape[i], StorageErrorCode::kSchema);
        }
        HdfMatchText(data.Get(), "logical_dtype", StorageTypeName(entry.dtype),
                     guard);
        HdfMatchText(data.Get(), "logical_order", "C", guard);
        HdfMatchText(data.Get(), "complex_encoding",
                     entry.dtype == StorageDtype::kComplex64 ||
                             entry.dtype == StorageDtype::kComplex128
                         ? "compound_r_i"
                         : "none",
                     guard);
        guard.Require(HdfReadInteger(data.Get(), "generation", guard) ==
                          file.Generation(),
                      StorageErrorCode::kSchema);
        HdfHandle create(H5Dget_create_plist(data.Get()), H5Pclose, guard);
        const auto layout = H5Pget_layout(create.Get());
        guard.Require(H5Pget_nfilters(create.Get()) == 0 &&
                          H5Pget_external_count(create.Get()) == 0 &&
                          (layout == H5D_CHUNKED || layout == H5D_CONTIGUOUS) &&
                          (file.mode_ == HdfFileMode::kReadOnly ||
                           layout == (entry.layout == HdfLayout::kChunked
                                          ? H5D_CHUNKED
                                          : H5D_CONTIGUOUS)),
                      StorageErrorCode::kSchema);
        if (layout == H5D_CHUNKED) {
          std::array<hsize_t, 32> chunks{};
          HdfCheck(H5Pget_chunk(create.Get(), static_cast<int>(entry.rank),
                                chunks.data()),
                   guard);
          for (std::size_t i = 0; i < entry.rank; ++i) {
            guard.Require(
                chunks[i] > 0 &&
                    (entry.shape[i] == 0 || chunks[i] <= entry.shape[i]) &&
                    (file.mode_ == HdfFileMode::kReadOnly ||
                     chunks[i] == entry.chunks[i]),
                StorageErrorCode::kSchema);
          }
        }
        create.Close();
        space.Close();
        expected.Close();
        type.Close();
        data.Close();
        group.Close();
      }
      access.Close();
      arrays.Close();
      manifest.Close();
    });
  }
  static void CompleteSnapshot(HdfFile& file) {
    Native(file, [&] {
      file.guard_.Require(
          HdfReadInteger(file.file_.Get(), "state", file.guard_) ==
              static_cast<std::uint64_t>(HdfFileState::kStaging),
          StorageErrorCode::kSchema);
      HdfWriteInteger(file.file_.Get(), "state",
                      static_cast<std::uint64_t>(HdfFileState::kComplete),
                      file.guard_);
    });
    file.state_ = HdfFileState::kComplete;
  }
};

inline void CheckpointManifest::DiscoverShapes(HdfFile& file) {
  entries_.resize(CheckpointMetadata::DiscoverShapes(file, entries_));
}

template <MpiArrayScalar T, std::size_t rank>
static void CheckCheckpointTileBuffer(
    ExecutionContext& context, GlobalArrayView<const T, rank> model,
    const std::array<std::size_t, rank>& shape, std::span<T> tile_buffer) {
  context.Validate([&] {
    const auto& layout = model.Descriptor();
    ArrayRequire(
        &layout.Context() == &context &&
            layout.State() == GlobalArrayState::kComplete &&
            layout.Distribution() != GlobalArrayDistribution::kReplicated &&
            !model.IsConjugated() && layout.Shape() == shape,
        ArrayErrorCode::kLayout);
    layout.CheckScratch(std::as_bytes(tile_buffer));
    for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
      ArrayRequire(ArrayProduct(layout.TileShape(layout.LocalTileId(i))) <=
                       tile_buffer.size(),
                   ArrayErrorCode::kWorkspace);
    }
  });
  context.MatchWords(std::array{model.Descriptor().Identity()});
}

template <MpiArrayScalar T, std::size_t rank, class Visit>
static void ForEachCheckpointTileBuffer(ExecutionContext& context,
                                        GlobalArrayView<const T, rank> model,
                                        std::span<T> tile_buffer,
                                        Visit&& visit) {
  const auto& layout = model.Descriptor();
  const auto rounds = context.MaxCount(layout.LocalTileCount());
  for (std::size_t i = 0; i < rounds; ++i) {
    if (i < layout.LocalTileCount()) {
      const auto tile = layout.LocalTileId(i);
      const auto shape = layout.TileShape(tile);
      visit(tile, layout.TileOrigin(tile),
            NDArray<T, rank>(tile_buffer.first(ArrayProduct(shape)), shape));
    } else {
      const std::array<std::size_t, rank> empty{};
      visit(layout.TileCount(), empty, NDArray<T, rank>(std::span<T>{}, empty));
    }
  }
}

class CheckpointWriter;
class CheckpointPlan {
 public:
  CheckpointPlan(ScratchSession& session, Allocator allocator,
                 std::string_view name,
                 std::span<const CheckpointArraySpec> arrays,
                 HdfBackend backend = HdfBackend::kAuto,
                 bool allow_root_streaming = false, HdfCacheLimits limits = {})
      : session_(session),
        context_(session.context_),
        manifest_(context_, allocator, arrays),
        backend_(backend),
        allow_root_streaming_(allow_root_streaming),
        limits_(limits) {
    context_.MatchWords(std::array<std::uint64_t, 6>{
        0x43484b50, static_cast<std::uint64_t>(backend), allow_root_streaming,
        limits.chunk_bytes, limits.metadata_bytes, limits.sieve_bytes});
    context_.Validate([&] {
      session.CheckActive();
      StorageRequire(CheckpointWriteAvailable(),
                     StorageErrorCode::kUnavailable);
      ArrayRequire(session.Scope() != StorageScope::kRankLocal,
                   ArrayErrorCode::kLayout);
      CheckStorageName(name);
      StorageRequire(name.size() <= 112, StorageErrorCode::kName);
      ArrayRequire(limits.metadata_bytes >= 1024 && limits.chunk_bytes > 0 &&
                       limits.sieve_bytes > 0,
                   ArrayErrorCode::kWorkspace);
      publication_.Assign(name);
      (void)SelectHdfBackend(
          context_, {session.policy_.scope, backend, allow_root_streaming,
                     session.policy_.shared_path, session.policy_.root});
    });
    StorageMatchText(context_, name);
    identity_ = context_.NewIdentity();
    formal_ = session_.Register(name, ScratchUse::kCheckpoint);
    ScratchPath staging;
    staging.Assign(name);
    staging.Append("--staging");
    staging_ = session_.Register(staging.View());
    formal_path_.Assign(session_.Path(formal_));
    context_.RetainResource();
    retained_ = true;
  }
  CheckpointPlan(const CheckpointPlan&) = delete;
  CheckpointPlan& operator=(const CheckpointPlan&) = delete;
  ~CheckpointPlan() {
    if (active_) {
      std::terminate();
    }
    if (retained_) {
      context_.ReleaseResource();
    }
  }
  CheckpointWriter Begin(std::uint64_t generation,
                         StorageFaults* faults = nullptr);
  void DiscardStaging() {
    Enter(2);
    context_.Require(!active_, ArrayErrorCode::kWorkspace);
    session_.Remove(staging_);
  }
  std::string_view Path() const noexcept {
    return formal_path_.View();
  }
  std::size_t MetadataBytes() const {
    return manifest_.MetadataBytes();
  }
  bool Active() const noexcept {
    return active_;
  }

 private:
  friend class CheckpointWriter;
  void Enter(std::uint64_t operation) const {
    context_.MatchWords(
        std::array<std::uint64_t, 3>{0x43484b50, identity_, operation});
  }
  void Activate(std::uint64_t generation) {
    Enter(1);
    context_.MatchWords(std::array<std::uint64_t, 1>{generation});
    context_.Validate([&] {
      session_.CheckActive();
      StorageRequire(
          !active_ && !session_.Get(staging_).created && generation > 0,
          StorageErrorCode::kLifetime);
    });
    if (session_.Get(formal_).created) {
      auto old = session_.Open(formal_, HdfFileMode::kReadOnly, 0, limits_,
                               nullptr, backend_, allow_root_streaming_,
                               HdfFileState::kComplete);
      const auto previous = old.File().Generation();
      old.Close();
      context_.Require(generation > previous, ArrayErrorCode::kLayout);
    }
    for (auto& entry : manifest_.Entries()) {
      entry.complete = false;
    }
    active_ = true;
  }
  ScratchFile OpenStaging(std::uint64_t generation, StorageFaults* faults) {
    return session_.Open(staging_, HdfFileMode::kCreateExclusive, generation,
                         limits_, faults, backend_, allow_root_streaming_,
                         HdfFileState::kStaging);
  }
  ScratchSession& session_;
  ExecutionContext& context_;
  CheckpointManifest manifest_;
  HdfBackend backend_;
  bool allow_root_streaming_;
  HdfCacheLimits limits_;
  ScratchFileId formal_, staging_;
  ScratchPath publication_, formal_path_;
  std::uint64_t identity_ = 0;
  bool retained_ = false, active_ = false;
};

// Collective synchronous transaction. Commit/Abort are explicit; Abort keeps
// staging for the configured session retention or an explicit DiscardStaging.
class CheckpointWriter {
 public:
  CheckpointWriter(const CheckpointWriter&) = delete;
  CheckpointWriter& operator=(const CheckpointWriter&) = delete;
  ~CheckpointWriter() = default;
  template <class U, std::size_t rank>
  void WriteArray(std::string_view name, GlobalArrayView<U, rank> tensor,
                  IOPlan<std::remove_const_t<U>, rank>& io)
    requires(MpiArrayScalar<std::remove_const_t<U>>)
  {
    using T = std::remove_const_t<U>;
    const auto index = Prepare<T, rank>(name);
    plan_.context_.Validate([&] {
      ArrayRequire(tensor.Descriptor().State() == GlobalArrayState::kComplete &&
                   &tensor.Descriptor().Context() == &plan_.context_ &&
                   tensor.Descriptor().Shape() ==
                       plan_.manifest_.Entries()[index]
                           .template DatasetSpec<rank>()
                           .shape);
    });
    Write<T, rank>(index, [&](auto& data) { data.WriteArray(tensor, io); });
  }
  // The layout proves complete, disjoint coverage. Each owner supplies one
  // logical tile at a time through the synchronous local reader.
  template <MpiArrayScalar T, std::size_t rank, class Read>
  void WriteTiles(std::string_view name, GlobalArrayView<const T, rank> model,
                  std::span<T> tile_buffer, IOPlan<T, rank>& io, Read&& read) {
    const auto index = Prepare<T, rank>(name);
    auto& context = plan_.context_;
    CheckCheckpointTileBuffer(
        context, model,
        plan_.manifest_.Entries()[index].template DatasetSpec<rank>().shape,
        tile_buffer);
    Write<T, rank>(index, [&](auto& data) {
      ForEachCheckpointTileBuffer(context, model, tile_buffer,
                                  [&](auto tile, const auto& origin, auto out) {
                                    CollectivePhase(context, [&] {
                                      if (out.Size()) {
                                        read(tile, out.Storage());
                                      }
                                    });
                                    data.WriteBlock(origin, out.AsConst(), io);
                                  });
    });
  }
  template <class U, std::size_t rank>
  void WriteBlock(std::string_view name,
                  const std::array<std::size_t, rank>& offset,
                  NDArray<U, rank> input,
                  IOPlan<std::remove_const_t<U>, rank>& io)
    requires(StorageScalar<std::remove_const_t<U>>)
  {
    using T = std::remove_const_t<U>;
    const auto index = Prepare<T, rank>(name);
    CheckCoverage(index, offset, input.shape());
    Write<T, rank>(index,
                   [&](auto& data) { data.WriteBlock(offset, input, io); });
  }

  template <class Read>
  void WriteByteStream(std::string_view name, std::span<std::byte> buffer,
                       IOPlan<std::byte, 1>& io, Read&& read) {
    const auto index = Prepare<std::byte, 1>(name);
    auto& context = plan_.context_;
    context.MatchWords(std::array<std::uint64_t, 1>{buffer.size()});
    context.Require(!buffer.empty(), ArrayErrorCode::kWorkspace);
    const auto size = plan_.manifest_.Entries()[index].shape[0];
    Write<std::byte, 1>(index, [&](auto& data) {
      for (auto start = 0UZ; start < size;) {
        const auto count = std::min(buffer.size(), size - start);
        const auto values =
            context.Rank() == 0 ? buffer.first(count) : std::span<std::byte>{};
        context.Validate([&] {
          if (context.Rank() == 0) {
            read(values);
          }
        });
        data.WriteBlock(
            {start}, NDArray<const std::byte, 1>(values, {values.size()}), io);
        start += count;
      }
    });
  }
  void Commit() {
    plan_.Enter(5);
    plan_.context_.Validate([&] {
      CheckWritable();
      for (const auto& entry : plan_.manifest_.Entries()) {
        StorageRequire(entry.complete, StorageErrorCode::kSchema);
      }
    });
    try {
      CheckpointMetadata::Verify(file_.File(), plan_.manifest_.Entries(),
                                 plan_.publication_.View());
      CheckpointMetadata::CompleteSnapshot(file_.File());
      CheckpointMetadata::Execute([&] {
        file_.Flush();
        file_.Close();
      });
      closed_ = true;
      plan_.session_.ReplaceCheckpoint(plan_.staging_, plan_.formal_);
      committed_ = true;
      activation_.Close();
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  void Abort() {
    plan_.Enter(6);
    plan_.context_.Require(!committed_, ArrayErrorCode::kLayout);
    if (!closed_) {
      CheckpointMetadata::Execute([&] { file_.Close(); });
      closed_ = true;
    }
    failed_ = true;
    activation_.Close();
  }
  bool Committed() const noexcept {
    return committed_;
  }

 private:
  friend class CheckpointPlan;
  class Activation {
   public:
    Activation(CheckpointPlan& plan, std::uint64_t generation) : plan_(plan) {
      plan_.Activate(generation);
    }
    Activation(const Activation&) = delete;
    Activation& operator=(const Activation&) = delete;
    ~Activation() {
      Close();
    }
    void Close() noexcept {
      if (active_) {
        plan_.active_ = false;
        active_ = false;
      }
    }

   private:
    CheckpointPlan& plan_;
    bool active_ = true;
  };
  CheckpointWriter(CheckpointPlan& plan, std::uint64_t generation,
                   StorageFaults* faults) try
      : plan_(plan),
        activation_(plan, generation),
        file_(plan.OpenStaging(generation, faults)) {
    try {
      CheckpointMetadata::Initialize(file_.File(), plan_.manifest_.Entries(),
                                     plan_.publication_.View());
    } catch (...) {
      CheckpointMetadata::CloseAfterFailure(file_);
      // Begin failed before the caller could take ownership of staging.
      activation_.Close();
      plan_.DiscardStaging();
      throw;
    }
  } catch (const StorageError&) {
    throw ArrayError(ArrayErrorCode::kBackend);
  }
  void CheckWritable() const {
    StorageRequire(plan_.active_ && !closed_ && !failed_ && !committed_,
                   StorageErrorCode::kLifetime);
  }
  template <StorageScalar T, std::size_t rank>
  std::size_t Prepare(std::string_view name) {
    plan_.Enter(3);
    StorageMatchText(plan_.context_, name);
    std::size_t index = 0;
    plan_.context_.Validate([&] {
      CheckWritable();
      index = plan_.manifest_.Index(name);
      const auto& entry = plan_.manifest_.Entries()[index];
      StorageRequire(!entry.complete && entry.rank == rank &&
                         entry.dtype == StorageType<T>(),
                     StorageErrorCode::kSchema);
    });
    return index;
  }
  template <std::size_t rank>
  void CheckCoverage(std::size_t index,
                     const std::array<std::size_t, rank>& offset,
                     std::span<const std::size_t> shape) {
    auto& context = plan_.context_;
    const auto global =
        plan_.manifest_.Entries()[index].template DatasetSpec<rank>().shape;
    context.Validate([&] {
      for (std::size_t i = 0; i < rank; ++i) {
        ArrayRequire(
            offset[i] <= global[i] && shape[i] <= global[i] - offset[i],
            ArrayErrorCode::kBounds);
      }
    });
    std::size_t total = 0;
    bool overlaps = false;
    for (int source = 0; source < context.Size(); ++source) {
      std::array<std::uint64_t, 2 * rank> words{};
      if (source == context.Rank()) {
        for (std::size_t i = 0; i < rank; ++i) {
          words[i] = offset[i];
          words[rank + i] = shape[i];
        }
      }
      context.Broadcast(std::span(words), source);
      context.Validate([&] {
        std::array<std::size_t, rank> block{};
        for (std::size_t i = 0; i < rank; ++i) {
          ArrayRequire(words[rank + i] <= kMaxAllocation,
                       ArrayErrorCode::kOverflow);
          block[i] = static_cast<std::size_t>(words[rank + i]);
        }
        const auto count = ArrayProduct(block);
        total = ArraySizeAdd(total, count);
        bool intersection =
            source < context.Rank() && count && ArrayProduct(shape);
        for (std::size_t i = 0; i < rank; ++i) {
          intersection = intersection &&
                         offset[i] < words[i] + words[rank + i] &&
                         words[i] < offset[i] + shape[i];
        }
        overlaps = overlaps || intersection;
      });
    }
    context.Require(!overlaps && total == ArrayProduct(global),
                    ArrayErrorCode::kAliasing);
  }
  template <StorageScalar T, std::size_t rank, class F>
  void Write(std::size_t index, F&& function) {
    auto& entry = plan_.manifest_.Entries()[index];
    try {
      CheckpointMetadata::Execute([&] {
        auto data = file_.Create<T, rank>(entry.name.data(),
                                          entry.template DatasetSpec<rank>());
        try {
          function(data);
          data.Close();
        } catch (...) {
          data.Close();
          throw;
        }
      });
      CheckpointMetadata::CompleteArray(file_.File(), entry.name.data());
      entry.complete = true;
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  CheckpointPlan& plan_;
  Activation activation_;
  ScratchFile file_;
  bool failed_ = false, closed_ = false, committed_ = false;
};
inline CheckpointWriter CheckpointPlan::Begin(std::uint64_t generation,
                                              StorageFaults* faults) {
  return CheckpointWriter(*this, generation, faults);
}

// Opens only the configured publication name, never a staging discovery scan.
// Construction verifies the complete required set and every actual dataset.
class CheckpointReader {
 public:
  CheckpointReader(ExecutionContext& context, Allocator allocator,
                   std::string_view formal_path,
                   std::span<const CheckpointArraySpec> arrays,
                   HdfStoragePolicy policy = {},
                   std::uint64_t expected_generation = 0,
                   HdfCacheLimits limits = {}, StorageFaults* faults = nullptr,
                   CheckpointReadMode mode = CheckpointReadMode::kExact) try
      : context_(context),
        manifest_(context, allocator, arrays),
        file_(context, allocator,
              ValidatePath(context, formal_path, policy, expected_generation),
              HdfFileMode::kReadOnly, 0, limits, faults, policy,
              HdfFileState::kComplete) {
    try {
      context_.Require(mode <= CheckpointReadMode::kDiscoverShapes,
                       ArrayErrorCode::kLayout);
      context_.MatchWords(
          std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(mode)});
      if (mode == CheckpointReadMode::kDiscoverShapes) {
        manifest_.DiscoverShapes(file_);
      }
      CheckpointMetadata::Verify(file_, manifest_.Entries(),
                                 Publication(formal_path));
      context_.Require(
          expected_generation == 0 || file_.Generation() == expected_generation,
          ArrayErrorCode::kLayout);
    } catch (...) {
      CheckpointMetadata::CloseAfterFailure(file_);
      throw;
    }
  } catch (const StorageError&) {
    throw ArrayError(ArrayErrorCode::kBackend);
  }
  CheckpointReader(const CheckpointReader&) = delete;
  CheckpointReader& operator=(const CheckpointReader&) = delete;
  ~CheckpointReader() = default;
  template <MpiArrayScalar T, std::size_t rank>
  void ReadArrayInto(std::string_view name, GlobalArrayView<T, rank> tensor,
                     IOPlan<T, rank>& io) {
    const auto index = Prepare<T, rank>(name);
    context_.Validate([&] {
      ArrayRequire(
          tensor.Descriptor().State() == GlobalArrayState::kComplete &&
          &tensor.Descriptor().Context() == &context_ &&
          tensor.Descriptor().Shape() ==
              manifest_.Entries()[index].template DatasetSpec<rank>().shape);
    });
    CheckpointMetadata::Execute([&] {
      auto data = file_.Open<T, rank>(manifest_.Entries()[index].name.data());
      try {
        data.ReadArrayInto(tensor, io);
        data.Close();
      } catch (...) {
        data.Close();
        throw;
      }
    });
  }
  // The sink consumes a borrowed tile synchronously after each read.
  template <MpiArrayScalar T, std::size_t rank, class Store>
  void ReadTilesInto(std::string_view name,
                     GlobalArrayView<const T, rank> model,
                     std::span<T> tile_buffer, IOPlan<T, rank>& io,
                     Store&& store) {
    const auto index = Prepare<T, rank>(name);
    const auto& entry = manifest_.Entries()[index];
    CheckCheckpointTileBuffer(
        context_, model, entry.template DatasetSpec<rank>().shape, tile_buffer);
    CheckpointMetadata::Execute([&] {
      auto data = file_.Open<T, rank>(entry.name.data());
      try {
        ForEachCheckpointTileBuffer(
            context_, model, tile_buffer,
            [&](auto tile, const auto& origin, auto out) {
              data.ReadBlockInto(origin, out, io);
              CollectivePhase(context_, [&] {
                if (out.Size()) {
                  store(tile, out.AsConst());
                }
              });
            });
        data.Close();
      } catch (...) {
        data.Close();
        throw;
      }
    });
  }
  template <StorageScalar T, std::size_t rank>
  void ReadBlockInto(std::string_view name,
                     const std::array<std::size_t, rank>& offset,
                     NDArray<T, rank> output, IOPlan<T, rank>& io) {
    const auto index = Prepare<T, rank>(name);
    CheckpointMetadata::Execute([&] {
      auto data = file_.Open<T, rank>(manifest_.Entries()[index].name.data());
      try {
        data.ReadBlockInto(offset, output, io);
        data.Close();
      } catch (...) {
        data.Close();
        throw;
      }
    });
  }

  template <class Write>
  void ReadByteStream(std::string_view name, std::span<std::byte> buffer,
                      IOPlan<std::byte, 1>& io, Write&& write) {
    const auto index = Prepare<std::byte, 1>(name);
    context_.MatchWords(std::array<std::uint64_t, 1>{buffer.size()});
    context_.Require(!buffer.empty(), ArrayErrorCode::kWorkspace);
    const auto size = manifest_.Entries()[index].shape[0];
    CheckpointMetadata::Execute([&] {
      auto data =
          file_.Open<std::byte, 1>(manifest_.Entries()[index].name.data());
      try {
        for (auto start = 0UZ; start < size;) {
          const auto count = std::min(buffer.size(), size - start);
          const auto values = context_.Rank() == 0 ? buffer.first(count)
                                                   : std::span<std::byte>{};
          data.ReadBlockInto(
              {start}, NDArray<std::byte, 1>(values, {values.size()}), io);
          context_.Validate([&] {
            if (context_.Rank() == 0) {
              write(std::span<const std::byte>(values));
            }
          });
          start += count;
        }
        data.Close();
      } catch (...) {
        data.Close();
        throw;
      }
    });
  }
  void Close() {
    CheckpointMetadata::Execute([&] { file_.Close(); });
  }
  std::uint64_t Generation() const noexcept {
    return file_.Generation();
  }
  HdfBackend Backend() const noexcept {
    return file_.Backend();
  }
  std::span<const CheckpointEntry> Entries() const noexcept {
    return manifest_.Entries();
  }

 private:
  static std::string_view Publication(std::string_view path) {
    const auto slash = path.find_last_of("/\\");
    const auto filename = path.substr(slash == path.npos ? 0 : slash + 1);
    if (filename.ends_with(".chk")) {
      return filename;
    }
    StorageRequire(filename.ends_with(".h5"), StorageErrorCode::kName);
    return filename.substr(0, filename.size() - 3);
  }
  static std::string_view ValidatePath(ExecutionContext& context,
                                       std::string_view path,
                                       HdfStoragePolicy policy,
                                       std::uint64_t generation) {
    context.MatchWords(std::array<std::uint64_t, 2>{0x43484b52, generation});
    context.Validate([&] {
      CheckStorageName(Publication(path));
      ArrayRequire(policy.scope != StorageScope::kRankLocal,
                   ArrayErrorCode::kLayout);
    });
    return path;
  }
  template <StorageScalar T, std::size_t rank>
  std::size_t Prepare(std::string_view name) {
    context_.MatchWords(
        std::array<std::uint64_t, 2>{0x43484b52, file_.Generation()});
    StorageMatchText(context_, name);
    std::size_t index = 0;
    context_.Validate([&] {
      index = manifest_.Index(name);
      const auto& entry = manifest_.Entries()[index];
      StorageRequire(entry.dtype == StorageType<T>() && entry.rank == rank,
                     StorageErrorCode::kSchema);
    });
    return index;
  }
  ExecutionContext& context_;
  CheckpointManifest manifest_;
  HdfFile file_;
};
#endif

}  // namespace autoqc
#endif  // AUTOQC_CHECKPOINT_HPP
