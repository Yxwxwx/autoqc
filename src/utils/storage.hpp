#ifndef AUTOQC_STORAGE_HPP
#define AUTOQC_STORAGE_HPP

#if defined(AUTOQC_HDF5_PARALLEL)
#include <H5FDmpio.h>
#endif
#if defined(AUTOQC_USE_HDF5)
#include <H5ACpublic.h>
#include <H5Apublic.h>
#include <H5Cpublic.h>
#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Gpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <H5public.h>
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/parallel.hpp"

#ifdef AUTOQC_USE_HDF5
#include <chrono>
#include <string>

#include "utils/ga.hpp"
#include "utils/ndarray.hpp"
#endif

namespace autoqc {

enum class StorageErrorCode : std::uint8_t {
  kUnavailable,
  kIo,
  kSchema,
  kName,
  kLifetime
};
class StorageError final : public std::exception {
 public:
  explicit StorageError(StorageErrorCode code) noexcept : code_(code) {}
  StorageErrorCode Code() const noexcept {
    return code_;
  }
  const char* what() const noexcept override {
    static constexpr std::array kMessages{
        "storage backend unavailable", "storage I/O failed",
        "incompatible storage schema", "invalid logical storage name",
        "storage lifetime violation"};
    const auto index = static_cast<std::size_t>(code_);
    return index < kMessages.size() ? kMessages[index] : "storage error";
  }

 private:
  StorageErrorCode code_;
};
inline void StorageRequire(bool valid, StorageErrorCode code) {
  if (!valid) {
    throw StorageError(code);
  }
}
constexpr bool HdfStorageAvailable() noexcept {
#if defined(AUTOQC_USE_HDF5)
  return true;
#else
  return false;
#endif
}
inline void CheckStorageName(std::string_view name) {
  StorageRequire(
      !name.empty() && name.size() <= 128 && name != "." && name != "..",
      StorageErrorCode::kName);
  for (const char c : name) {
    StorageRequire((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                       c == '.',
                   StorageErrorCode::kName);
  }
}

enum class StorageDtype : std::uint8_t {
  kFloat32,
  kFloat64,
  kComplex64,
  kComplex128,
  kInt8,
  kUint8,
  kInt16,
  kUint16,
  kInt32,
  kUint32,
  kInt64,
  kUint64,
  kByte
};
template <class T>
concept StorageScalar =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, std::complex<float>> ||
    std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::int8_t> ||
    std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::int16_t> ||
    std::is_same_v<T, std::uint16_t> || std::is_same_v<T, std::int32_t> ||
    std::is_same_v<T, std::uint32_t> || std::is_same_v<T, std::int64_t> ||
    std::is_same_v<T, std::uint64_t> || std::is_same_v<T, std::byte>;
template <StorageScalar T>
constexpr StorageDtype StorageType() {
  if constexpr (std::is_same_v<T, float>) {
    return StorageDtype::kFloat32;
  } else if constexpr (std::is_same_v<T, double>) {
    return StorageDtype::kFloat64;
  } else if constexpr (std::is_same_v<T, std::complex<float>>) {
    return StorageDtype::kComplex64;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    return StorageDtype::kComplex128;
  } else if constexpr (std::is_same_v<T, std::int8_t>) {
    return StorageDtype::kInt8;
  } else if constexpr (std::is_same_v<T, std::uint8_t>) {
    return StorageDtype::kUint8;
  } else if constexpr (std::is_same_v<T, std::int16_t>) {
    return StorageDtype::kInt16;
  } else if constexpr (std::is_same_v<T, std::uint16_t>) {
    return StorageDtype::kUint16;
  } else if constexpr (std::is_same_v<T, std::int32_t>) {
    return StorageDtype::kInt32;
  } else if constexpr (std::is_same_v<T, std::uint32_t>) {
    return StorageDtype::kUint32;
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    return StorageDtype::kInt64;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    return StorageDtype::kUint64;
  } else {
    return StorageDtype::kByte;
  }
}
constexpr std::string_view StorageTypeName(StorageDtype type) {
  constexpr std::array<std::string_view, 13> kNames{
      "float32", "float64", "complex64", "complex128", "int8",
      "uint8",   "int16",   "uint16",    "int32",      "uint32",
      "int64",   "uint64",  "byte"};
  return kNames[static_cast<std::size_t>(type)];
}
template <StorageScalar T>
inline constexpr bool kStorageComplex =
    std::is_same_v<T, std::complex<float>> ||
    std::is_same_v<T, std::complex<double>>;
template <class T>
struct StorageComplexPod {
  T r, i;
};
template <StorageScalar T>
using StorageWire = decltype([] {
  if constexpr (kStorageComplex<T>) {
    return StorageComplexPod<typename T::value_type>{};
  } else {
    return T{};
  }
}());
enum class HdfIoMode : std::uint8_t {
  kSerial,
  kNoCollective,
  kChunkIndependent,
  kChunkCollective,
  kChunkMixed,
  kContiguousCollective
};
struct IOStats {
  std::size_t buffer_bytes = 0;
  std::uint64_t read_bytes = 0, written_bytes = 0, calls = 0, packed_bytes = 0;
  double pack_seconds = 0, io_seconds = 0;
  bool output_valid = false, requested_collective = false;
  HdfIoMode actual_mode = HdfIoMode::kSerial;
  std::array<std::uint64_t, 6> actual_modes{};
  std::uint64_t empty_calls = 0;
  std::uint64_t tensor_rounds = 0, local_tensor_tiles = 0;
  std::size_t max_submitting_ranks = 0;
  std::uint32_t local_no_collective_cause = 0, global_no_collective_cause = 0;
};

// Local, reusable bounded storage. The allocator and plan outlive each
// transfer. Complex conversion has a separate, fully charged POD buffer; no ABI
// aliasing.
template <StorageScalar T, std::size_t rank>
class IOPlan {
 public:
  static_assert(rank > 0 && rank <= 32);
  using Wire = StorageWire<T>;
  struct Requirements {
    std::size_t elements, packed_bytes, converted_bytes;
    std::size_t alignment = kDefaultAlignment;
  };
  static Requirements Query(std::size_t byte_limit) {
    constexpr auto kBytes = sizeof(T) + (kStorageComplex<T> ? sizeof(Wire) : 0);
    const auto count = byte_limit / kBytes;
    ArrayRequire(count > 0, ArrayErrorCode::kWorkspace);
    return {count, ArrayMultiply(count, sizeof(T)),
            kStorageComplex<T> ? ArrayMultiply(count, sizeof(Wire)) : 0};
  }
  explicit IOPlan(Allocator allocator, std::size_t byte_limit) {
    Initialize(allocator, byte_limit);
  }
  // Collective preflight coordinates a single rank's workspace allocation
  // failure before any staging file or HDF5 collective is started.
  IOPlan(ExecutionContext& context, Allocator allocator,
         std::size_t byte_limit) {
    context.MatchWords(std::array<std::uint64_t, 4>{
        0x494f504c, rank, ArrayMpiTypeTag<T>(), byte_limit});
    context.Validate([&] { Initialize(allocator, byte_limit); });
  }
  IOPlan(std::span<T> packed, std::span<std::byte> conversion) {
    Bind(packed, conversion);
  }
  IOPlan(ExecutionContext& context, std::span<T> packed,
         std::span<std::byte> conversion) {
    context.MatchWords(std::array<std::uint64_t, 4>{
        0x494f504c, rank, ArrayMpiTypeTag<T>(), packed.size()});
    try {
      context.Validate([&] {
        ArrayRequire(
            !ArrayRangesOverlap(packed.data(), packed.size_bytes(), &context,
                                sizeof(context)) &&
                !ArrayRangesOverlap(conversion.data(), conversion.size(),
                                    &context, sizeof(context)),
            ArrayErrorCode::kAliasing);
        Bind(packed, conversion);
      });
    } catch (...) {
      ReleaseConversion();
      throw;
    }
  }
  IOPlan(const IOPlan&) = delete;
  IOPlan& operator=(const IOPlan&) = delete;
  ~IOPlan() {
    ReleaseConversion();
  }
  std::size_t Capacity() const noexcept {
    return packed_.size();
  }
  const IOStats& Stats() const noexcept {
    return stats_;
  }

 private:
  void ReleaseConversion() noexcept {
    if (borrowed_conversion_) {
      std::destroy_n(converted_.data(), converted_.size());
      borrowed_conversion_ = false;
    }
  }
  void Initialize(Allocator allocator, std::size_t byte_limit) {
    const auto count = Query(byte_limit).elements;
    auto packed = Buffer<T>::CreateForOverwrite(allocator, count);
    ArrayRequire(static_cast<bool>(packed), ArrayErrorCode::kWorkspace);
    packed_owner_ = std::move(packed).Value();
    packed_ = packed_owner_.Span();
    if constexpr (kStorageComplex<T>) {
      static_assert(std::is_standard_layout_v<Wire>);
      auto converted = Buffer<Wire>::CreateForOverwrite(allocator, count);
      ArrayRequire(static_cast<bool>(converted), ArrayErrorCode::kWorkspace);
      converted_owner_ = std::move(converted).Value();
      converted_ = converted_owner_.Span();
    }
    stats_.buffer_bytes = packed_.size_bytes() + converted_.size_bytes();
  }
  // Packed T objects already belong to the caller. Conversion POD objects
  // live inside caller byte storage only while this plan is alive.
  void Bind(std::span<T> packed, std::span<std::byte> conversion) {
    const auto required = Query(ArrayMultiply(
        packed.size(), sizeof(T) + (kStorageComplex<T> ? sizeof(Wire) : 0)));
    ArrayRequire(conversion.size() >= required.converted_bytes &&
                     reinterpret_cast<std::uintptr_t>(packed.data()) %
                             required.alignment ==
                         0 &&
                     (!required.converted_bytes ||
                      reinterpret_cast<std::uintptr_t>(conversion.data()) %
                              required.alignment ==
                          0),
                 ArrayErrorCode::kWorkspace);
    conversion = conversion.first(required.converted_bytes);
    ArrayRequire(!ArrayRangesOverlap(packed.data(), packed.size_bytes(),
                                     conversion.data(), conversion.size()) &&
                     !ArrayRangesOverlap(packed.data(), packed.size_bytes(),
                                         this, sizeof(*this)) &&
                     !ArrayRangesOverlap(conversion.data(), conversion.size(),
                                         this, sizeof(*this)),
                 ArrayErrorCode::kAliasing);
    packed_ = packed;
    if constexpr (kStorageComplex<T>) {
      auto* converted = reinterpret_cast<Wire*>(conversion.data());
      std::uninitialized_default_construct_n(converted, packed.size());
      converted_ = {converted, packed.size()};
      borrowed_conversion_ = true;
    }
    stats_.buffer_bytes = packed_.size_bytes() + converted_.size_bytes();
  }
  template <StorageScalar U, std::size_t n>
  friend class HdfDataset;
  void* WireData() noexcept {
    if constexpr (kStorageComplex<T>) {
      return converted_.data();
    } else {
      return packed_.data();
    }
  }
  void Encode(std::size_t count) {
    if constexpr (kStorageComplex<T>) {
      for (std::size_t i = 0; i < count; ++i) {
        converted_.data()[i] = {packed_.data()[i].real(),
                                packed_.data()[i].imag()};
      }
    }
  }
  void Decode(std::size_t count) {
    if constexpr (kStorageComplex<T>) {
      for (std::size_t i = 0; i < count; ++i) {
        packed_.data()[i] = T(converted_.data()[i].r, converted_.data()[i].i);
      }
    }
  }
  Buffer<T> packed_owner_;
  Buffer<Wire> converted_owner_;
  std::span<T> packed_;
  std::span<Wire> converted_;
  bool borrowed_conversion_ = false;
  IOStats stats_;
};

enum class HdfFileMode : std::uint8_t {
  kCreateExclusive,
  kReadOnly,
  kReadWrite
};
enum class HdfFileState : std::uint8_t { kOrdinary, kStaging, kComplete };
enum class HdfLayout : std::uint8_t { kContiguous, kChunked };
struct HdfCacheLimits {
  std::size_t chunk_bytes = std::size_t{64} * 1024;
  std::size_t metadata_bytes = std::size_t{1} * 1024 * 1024;
  std::size_t sieve_bytes = std::size_t{64} * 1024;
};
// Optional one-shot adapter seam for bounded failure tests, never a real disk
// exhaustion or transport failure. The caller owns it until the file closes.
struct StorageFaults {
  std::size_t reads_before_error = std::numeric_limits<std::size_t>::max();
  std::size_t writes_before_error = std::numeric_limits<std::size_t>::max();
  bool fail_close = false;
};
template <std::size_t rank>
struct HdfDatasetSpec {
  std::array<std::size_t, rank> shape{};
  HdfLayout layout = HdfLayout::kContiguous;
  std::array<std::size_t, rank> chunks{};
};
template <std::size_t rank>
struct HdfDescription {
  std::array<std::size_t, rank> shape{}, chunks{};
  StorageDtype dtype;
  HdfLayout layout;
  std::uint64_t generation;
};

enum class StorageScope : std::uint8_t { kSerial, kRankLocal, kShared };
enum class HdfBackend : std::uint8_t {
  kAuto,
  kSerial,
  kParallel,
  kRootStreaming
};
struct HdfRankShard {
  int rank = 0, writers = 0;
};
struct HdfStoragePolicy {
  StorageScope scope = StorageScope::kSerial;
  HdfBackend backend = HdfBackend::kAuto;
  bool allow_root_streaming = false;
  bool shared_path = false;
  int root = 0;
  // An immutable rank-local shard may be opened by another process using a
  // private serial context after the writer closes that generation.
  HdfRankShard read_shard{};
};
constexpr bool HdfParallelAvailable() noexcept {
#if defined(AUTOQC_HDF5_PARALLEL)
  return true;
#else
  return false;
#endif
}
// Local capability selection; constructors coordinate failures before I/O.
inline HdfBackend SelectHdfBackend(const ExecutionContext& context,
                                   const HdfStoragePolicy& policy) {
  StorageRequire(HdfStorageAvailable(), StorageErrorCode::kUnavailable);
  ArrayRequire(policy.scope <= StorageScope::kShared &&
                   policy.backend <= HdfBackend::kRootStreaming &&
                   policy.root >= 0 && policy.root < context.Size(),
               ArrayErrorCode::kLayout);
  if (policy.scope != StorageScope::kShared) {
    ArrayRequire(policy.backend == HdfBackend::kAuto ||
                     policy.backend == HdfBackend::kSerial,
                 ArrayErrorCode::kLayout);
    ArrayRequire(policy.scope != StorageScope::kSerial || context.Size() == 1,
                 ArrayErrorCode::kLayout);
    return HdfBackend::kSerial;
  }
  ArrayRequire(policy.shared_path, ArrayErrorCode::kLayout);
  bool parallel = false;
#if defined(AUTOQC_HDF5_PARALLEL) && defined(AUTOQC_USE_MPI)
  parallel = context.Communicator() != MPI_COMM_NULL;
#endif
  if (policy.backend == HdfBackend::kParallel) {
    StorageRequire(parallel, StorageErrorCode::kUnavailable);
    return HdfBackend::kParallel;
  }
  if (policy.backend == HdfBackend::kRootStreaming ||
      (policy.backend == HdfBackend::kAuto && !parallel &&
       policy.allow_root_streaming)) {
    return HdfBackend::kRootStreaming;
  }
  StorageRequire(policy.backend == HdfBackend::kAuto && parallel,
                 StorageErrorCode::kUnavailable);
  return HdfBackend::kParallel;
}
inline void StorageMatchText(const ExecutionContext& context,
                             std::string_view value) {
  context.MatchWords(std::array<std::uint64_t, 1>{value.size()});
  for (std::size_t base = 0; base < value.size();) {
    std::array<std::uint64_t, 32> words{};
    const auto count = std::min(value.size() - base, words.size() * 8);
    for (std::size_t i = 0; i < count; ++i) {
      words[i / 8] |= static_cast<std::uint64_t>(
                          static_cast<unsigned char>(value[base + i]))
                      << (8 * (i % 8));
    }
    context.MatchWords(std::span(words).first((count + 7) / 8));
    base += count;
  }
}

#if defined(AUTOQC_USE_HDF5)
// An explicit per-handle policy, never a global current error handler. MPIO
// failures/unclosed handles abort without attempting destructor collectives.
class HdfGuard {
 public:
  HdfGuard() = default;
  explicit HdfGuard(ExecutionContext& context) : context_(&context) {}
  void Require(bool valid, StorageErrorCode code) const {
    if (!valid && context_) {
      context_->Abort();
    }
    StorageRequire(valid, code);
  }
  bool IsCollective() const noexcept {
    return context_ != nullptr;
  }
  [[noreturn]] void Abort() const noexcept {
    if (context_) {
      context_->Abort();
    }
    std::terminate();
  }

 private:
  ExecutionContext* context_ = nullptr;
};
inline void HdfCheck(herr_t status, HdfGuard guard = {}) {
  guard.Require(status >= 0, StorageErrorCode::kIo);
}
// Backend-only handle. Serial destruction is local; an unclosed collective
// handle aborts without attempting HDF5 operations during unwinding.
class HdfHandle {
 public:
  HdfHandle() = default;
  HdfHandle(hid_t id, herr_t (*close)(hid_t), HdfGuard guard = {})
      : id_(id), close_(close), guard_(guard) {
    guard_.Require(id >= 0, StorageErrorCode::kIo);
  }
  HdfHandle(const HdfHandle&) = delete;
  HdfHandle& operator=(const HdfHandle&) = delete;
  HdfHandle(HdfHandle&& other) noexcept
      : id_(std::exchange(other.id_, -1)),
        close_(other.close_),
        guard_(other.guard_) {}
  HdfHandle& operator=(HdfHandle&& other) noexcept {
    if (this != &other) {
      Reset();
      id_ = std::exchange(other.id_, -1);
      close_ = other.close_;
      guard_ = other.guard_;
    }
    return *this;
  }
  ~HdfHandle() {
    Reset();
  }
  hid_t Get() const noexcept {
    return id_;
  }
  bool IsOpen() const noexcept {
    return id_ >= 0;
  }
  void Close() {
    if (IsOpen()) {
      HdfCheck(close_(id_), guard_);
      id_ = -1;
    }
  }

 private:
  void Reset() noexcept {
    if (IsOpen() && guard_.IsCollective()) {
      guard_.Abort();
    }
    if (IsOpen() && close_(std::exchange(id_, -1)) < 0) {
      std::terminate();
    }
  }
  hid_t id_ = -1;
  herr_t (*close_)(hid_t) = nullptr;
  HdfGuard guard_;
};

template <StorageScalar T>
HdfHandle HdfType(bool disk, HdfGuard guard = {}) {
  if constexpr (kStorageComplex<T>) {
    using Real = typename T::value_type;
    using Pod = StorageComplexPod<Real>;
    const auto width = disk ? 2 * sizeof(Real) : sizeof(Pod);
    HdfHandle type(H5Tcreate(H5T_COMPOUND, width), H5Tclose, guard);
    auto component = HdfType<Real>(disk, guard);
    HdfCheck(H5Tinsert(type.Get(), "r", disk ? 0 : offsetof(Pod, r),
                       component.Get()),
             guard);
    HdfCheck(H5Tinsert(type.Get(), "i", disk ? sizeof(Real) : offsetof(Pod, i),
                       component.Get()),
             guard);
    component.Close();
    return type;
  } else {
    static_assert(CHAR_BIT == 8);
    static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
                  std::numeric_limits<float>::is_iec559 &&
                  std::numeric_limits<double>::is_iec559);
    hid_t id = -1;
    if constexpr (std::is_same_v<T, float>) {
      id = disk ? H5T_IEEE_F32LE : H5T_NATIVE_FLOAT;
    } else if constexpr (std::is_same_v<T, double>) {
      id = disk ? H5T_IEEE_F64LE : H5T_NATIVE_DOUBLE;
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
      id = disk ? H5T_STD_I8LE : H5T_NATIVE_INT8;
    } else if constexpr (std::is_same_v<T, std::uint8_t> ||
                         std::is_same_v<T, std::byte>) {
      id = disk ? H5T_STD_U8LE : H5T_NATIVE_UINT8;
    } else if constexpr (std::is_same_v<T, std::int16_t>) {
      id = disk ? H5T_STD_I16LE : H5T_NATIVE_INT16;
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
      id = disk ? H5T_STD_U16LE : H5T_NATIVE_UINT16;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
      id = disk ? H5T_STD_I32LE : H5T_NATIVE_INT32;
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
      id = disk ? H5T_STD_U32LE : H5T_NATIVE_UINT32;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      id = disk ? H5T_STD_I64LE : H5T_NATIVE_INT64;
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
      id = disk ? H5T_STD_U64LE : H5T_NATIVE_UINT64;
    }
    return HdfHandle(H5Tcopy(id), H5Tclose, guard);
  }
}
inline void HdfWriteInteger(hid_t object, const char* name, std::uint64_t value,
                            HdfGuard guard = {}) {
  HdfHandle space(H5Screate(H5S_SCALAR), H5Sclose, guard);
  const auto exists = H5Aexists(object, name);
  HdfCheck(exists, guard);
  HdfHandle attr(exists ? H5Aopen(object, name, H5P_DEFAULT)
                        : H5Acreate2(object, name, H5T_STD_U64LE, space.Get(),
                                     H5P_DEFAULT, H5P_DEFAULT),
                 H5Aclose, guard);
  HdfCheck(H5Awrite(attr.Get(), H5T_NATIVE_UINT64, &value), guard);
  attr.Close();
  space.Close();
}
inline std::uint64_t HdfReadInteger(hid_t object, const char* name,
                                    HdfGuard guard = {}) {
  HdfHandle attr(H5Aopen(object, name, H5P_DEFAULT), H5Aclose, guard);
  HdfHandle space(H5Aget_space(attr.Get()), H5Sclose, guard);
  HdfHandle type(H5Aget_type(attr.Get()), H5Tclose, guard);
  guard.Require(H5Sget_simple_extent_type(space.Get()) == H5S_SCALAR &&
                    H5Tequal(type.Get(), H5T_STD_U64LE) > 0,
                StorageErrorCode::kSchema);
  std::uint64_t value = 0;
  HdfCheck(H5Aread(attr.Get(), H5T_NATIVE_UINT64, &value), guard);
  type.Close();
  space.Close();
  attr.Close();
  return value;
}
inline void HdfWriteText(hid_t object, const char* name, std::string_view value,
                         HdfGuard guard = {}) {
  guard.Require(!value.empty() && value.size() <= 128,
                StorageErrorCode::kSchema);
  HdfHandle type(H5Tcopy(H5T_C_S1), H5Tclose, guard);
  HdfCheck(H5Tset_size(type.Get(), value.size()), guard);
  HdfCheck(H5Tset_strpad(type.Get(), H5T_STR_NULLPAD), guard);
  HdfHandle space(H5Screate(H5S_SCALAR), H5Sclose, guard);
  HdfHandle attr(H5Acreate2(object, name, type.Get(), space.Get(), H5P_DEFAULT,
                            H5P_DEFAULT),
                 H5Aclose, guard);
  HdfCheck(H5Awrite(attr.Get(), type.Get(), value.data()), guard);
  attr.Close();
  space.Close();
  type.Close();
}
inline void HdfMatchText(hid_t object, const char* name,
                         std::string_view expected, HdfGuard guard = {}) {
  HdfHandle attr(H5Aopen(object, name, H5P_DEFAULT), H5Aclose, guard);
  HdfHandle type(H5Aget_type(attr.Get()), H5Tclose, guard);
  HdfHandle space(H5Aget_space(attr.Get()), H5Sclose, guard);
  guard.Require(H5Tget_class(type.Get()) == H5T_STRING &&
                    H5Tis_variable_str(type.Get()) == 0 &&
                    H5Tget_size(type.Get()) == expected.size() &&
                    expected.size() <= 128 &&
                    H5Sget_simple_extent_type(space.Get()) == H5S_SCALAR,
                StorageErrorCode::kSchema);
  std::array<char, 128> text{};
  HdfCheck(H5Aread(attr.Get(), type.Get(), text.data()), guard);
  guard.Require(std::equal(expected.begin(), expected.end(), text.begin()),
                StorageErrorCode::kSchema);
  space.Close();
  type.Close();
  attr.Close();
}

template <StorageScalar T, std::size_t rank>
class HdfDataset;

enum class StorageOperation : std::uint8_t {
  kCreateFile,
  kFlush,
  kCloseFile,
  kPrepareDataset,
  kCloseDataset,
  kRead,
  kWrite,
  kReadArray,
  kWriteArray
};

// Creation is Collective for an MPI context. Serial/RankLocal data/close are
// Local; Shared metadata/data/close are Collective, with explicit completion.
class HdfFile {
 public:
  HdfFile(ExecutionContext& context, Allocator allocator, std::string_view path,
          HdfFileMode mode, std::uint64_t generation = 0,
          HdfCacheLimits limits = {}, StorageFaults* faults = nullptr,
          HdfStoragePolicy policy = {},
          HdfFileState state = HdfFileState::kOrdinary)
      : context_(context),
        resource_(allocator),
        path_(&resource_),
        mode_(mode),
        state_(state),
        limits_(limits),
        generation_(generation),
        faults_(faults),
        policy_(policy) {
    context_.MatchWords(std::array<std::uint64_t, 16>{
        static_cast<std::uint64_t>(StorageOperation::kCreateFile),
        static_cast<std::uint64_t>(mode),
        static_cast<std::uint64_t>(policy.scope),
        static_cast<std::uint64_t>(policy.backend), policy.allow_root_streaming,
        policy.shared_path, static_cast<std::uint64_t>(policy.root), generation,
        limits.chunk_bytes, limits.metadata_bytes, limits.sieve_bytes,
        context.Policy().transfer_bytes, 1, static_cast<std::uint64_t>(state),
        static_cast<std::uint64_t>(policy.read_shard.rank),
        static_cast<std::uint64_t>(policy.read_shard.writers)});
    context_.Validate([&] {
      StorageRequire(!path.empty() && path.find('\0') == path.npos,
                     StorageErrorCode::kName);
      ArrayRequire(limits.metadata_bytes >= 1024 && limits.chunk_bytes > 0 &&
                       limits.sieve_bytes > 0,
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(mode <= HdfFileMode::kReadWrite, ArrayErrorCode::kLayout);
      ArrayRequire(state <= HdfFileState::kComplete, ArrayErrorCode::kLayout);
      const auto shard = policy.read_shard;
      ArrayRequire((!shard.writers && !shard.rank) ||
                       (policy.scope == StorageScope::kRankLocal &&
                        mode == HdfFileMode::kReadOnly && context.Size() == 1 &&
                        shard.rank >= 0 && shard.rank < shard.writers),
                   ArrayErrorCode::kLayout);
      backend_ = SelectHdfBackend(context_, policy);
      if (IsShared()) {
        ArrayRequire(context.Policy().transfer_bytes >= sizeof(std::uint64_t),
                     ArrayErrorCode::kWorkspace);
      }
      path_.assign(path);
    });
    context_.MatchWords(
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(backend_)});
    if (IsShared()) {
      StorageMatchText(context_, path_);
    }
    if (backend_ == HdfBackend::kParallel) {
      guard_ = HdfGuard(context_);
    }
    identity_ = context_.NewIdentity();
    if (policy_.scope == StorageScope::kRankLocal) {
      context_.Validate([&] { Initialize(); });
    } else {
      Native([&] { Initialize(); });
    }
    if (IsShared()) {
      context_.Broadcast(std::span(&generation_, 1), policy_.root);
    }
    context_.RetainResource();
    retained_ = true;
  }
  HdfFile(const HdfFile&) = delete;
  HdfFile& operator=(const HdfFile&) = delete;
  ~HdfFile() {
    if (IsShared() && retained_) {
      context_.Abort();
    }
    try {
      Close();
    } catch (...) {
      std::terminate();
    }
  }
  template <StorageScalar T, std::size_t rank>
  HdfDataset<T, rank> Create(std::string_view name, HdfDatasetSpec<rank> spec) {
    return HdfDataset<T, rank>(*this, name, &spec);
  }
  template <StorageScalar T, std::size_t rank>
  HdfDataset<T, rank> Open(std::string_view name) {
    return HdfDataset<T, rank>(*this, name, nullptr);
  }
  void Flush() {
    Enter(StorageOperation::kFlush);
    Validate([&] { CheckOpen(); });
    Native([&] {
      HdfCheck(H5Fflush(file_.Get(),
                        IsShared() ? H5F_SCOPE_GLOBAL : H5F_SCOPE_LOCAL),
               guard_);
    });
  }
  void Close() {
    if (!retained_) {
      return;
    }
    Enter(StorageOperation::kCloseFile);
    Validate([&] {
      CheckOpen();
      StorageRequire(datasets_ == 0, StorageErrorCode::kLifetime);
      if (faults_ && std::exchange(faults_->fail_close, false)) {
        throw StorageError(StorageErrorCode::kIo);
      }
    });
    Native([&] { file_.Close(); });
    context_.ReleaseResource();
    retained_ = false;
  }
  std::string_view Path() const noexcept {
    return path_;
  }
  std::uint64_t Generation() const noexcept {
    return generation_;
  }
  HdfFileState State() const noexcept {
    return state_;
  }
  const HdfCacheLimits& CacheLimits() const noexcept {
    return limits_;
  }
  StorageScope Scope() const noexcept {
    return policy_.scope;
  }
  HdfBackend Backend() const noexcept {
    return backend_;
  }
  ExecutionContext& Context() const noexcept {
    return context_;
  }

 private:
  friend class CheckpointMetadata;
  template <StorageScalar T, std::size_t rank>
  friend class HdfDataset;
  bool IsShared() const noexcept {
    return policy_.scope == StorageScope::kShared;
  }
  void Enter(StorageOperation operation, std::uint64_t dataset = 0) const {
    context_.CheckThread();
    if (IsShared()) {
      context_.MatchWords(std::array<std::uint64_t, 3>{
          static_cast<std::uint64_t>(operation), identity_, dataset});
    }
  }
  template <class F>
  void Validate(F&& function) const {
    if (IsShared()) {
      context_.Validate(std::forward<F>(function));
    } else {
      context_.CheckThread();
      function();
    }
  }
  // MPIO calls must remain outside Validate callbacks. Serial native calls on
  // the single writer contain no MPI and can coordinate expected I/O errors.
  template <class F>
  void Native(F&& function) const {
    if (backend_ == HdfBackend::kRootStreaming) {
      context_.Validate([&] {
        if (context_.Rank() == policy_.root) {
          function();
        }
      });
    } else if (backend_ == HdfBackend::kParallel) {
      try {
        function();
      } catch (...) {
        context_.Abort();
      }
    } else {
      function();
    }
  }
  void CheckOpen() const {
    context_.CheckThread();
    StorageRequire(retained_, StorageErrorCode::kLifetime);
  }
  void CheckTransfer(bool read) {
    if (!faults_) {
      return;
    }
    auto& remaining =
        read ? faults_->reads_before_error : faults_->writes_before_error;
    if (remaining == 0) {
      remaining = std::numeric_limits<std::size_t>::max();
      throw StorageError(StorageErrorCode::kIo);
    }
    if (remaining != std::numeric_limits<std::size_t>::max()) {
      --remaining;
    }
  }
  void Initialize() {
    HdfHandle access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose, guard_);
    HdfCheck(H5Pset_fclose_degree(access.Get(), H5F_CLOSE_SEMI), guard_);
    HdfCheck(H5Pset_cache(access.Get(), 0, 17, limits_.chunk_bytes, 0.0),
             guard_);
    HdfCheck(H5Pset_sieve_buf_size(access.Get(), limits_.sieve_bytes), guard_);
    H5AC_cache_config_t cache{};
    cache.version = H5AC__CURR_CACHE_CONFIG_VERSION;
    HdfCheck(H5Pget_mdc_config(access.Get(), &cache), guard_);
    cache.set_initial_size = true;
    cache.initial_size = limits_.metadata_bytes;
    cache.min_size = limits_.metadata_bytes;
    cache.max_size = limits_.metadata_bytes;
    cache.incr_mode = H5C_incr__off;
    cache.flash_incr_mode = H5C_flash_incr__off;
    cache.decr_mode = H5C_decr__off;
    HdfCheck(H5Pset_mdc_config(access.Get(), &cache), guard_);
#if defined(AUTOQC_HDF5_PARALLEL) && defined(AUTOQC_USE_MPI)
    if (backend_ == HdfBackend::kParallel) {
      HdfCheck(H5Pset_fapl_mpio(access.Get(), context_.Communicator(),
                                MPI_INFO_NULL),
               guard_);
      HdfCheck(H5Pset_all_coll_metadata_ops(access.Get(), true), guard_);
      HdfCheck(H5Pset_coll_metadata_write(access.Get(), true), guard_);
    }
#endif
    file_ = HdfHandle(
        mode_ == HdfFileMode::kCreateExclusive
            ? H5Fcreate(path_.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access.Get())
            : H5Fopen(path_.c_str(),
                      mode_ == HdfFileMode::kReadOnly ? H5F_ACC_RDONLY
                                                      : H5F_ACC_RDWR,
                      access.Get()),
        H5Fclose, guard_);
    access.Close();
    if (mode_ == HdfFileMode::kCreateExclusive) {
      HdfWriteInteger(file_.Get(), "schema_version", 1, guard_);
      HdfWriteInteger(file_.Get(), "generation", generation_, guard_);
      HdfWriteInteger(file_.Get(), "state", static_cast<std::uint64_t>(state_),
                      guard_);
      HdfWriteInteger(file_.Get(), "storage_scope",
                      static_cast<std::uint64_t>(policy_.scope), guard_);
      if (policy_.scope == StorageScope::kRankLocal) {
        HdfWriteInteger(file_.Get(), "writer_rank",
                        static_cast<std::uint64_t>(context_.Rank()), guard_);
        HdfWriteInteger(file_.Get(), "writer_ranks",
                        static_cast<std::uint64_t>(context_.Size()), guard_);
      }
      HdfHandle arrays(H5Gcreate2(file_.Get(), "/arrays", H5P_DEFAULT,
                                  H5P_DEFAULT, H5P_DEFAULT),
                       H5Gclose, guard_);
      arrays.Close();
    } else {
      guard_.Require(
          HdfReadInteger(file_.Get(), "schema_version", guard_) == 1 &&
              HdfReadInteger(file_.Get(), "state", guard_) ==
                  static_cast<std::uint64_t>(state_),
          StorageErrorCode::kSchema);
      generation_ = HdfReadInteger(file_.Get(), "generation", guard_);
      const auto has_scope = H5Aexists(file_.Get(), "storage_scope");
      HdfCheck(has_scope, guard_);
      const auto stored_scope =
          has_scope ? HdfReadInteger(file_.Get(), "storage_scope", guard_) : 0;
      guard_.Require(
          stored_scope <= static_cast<std::uint64_t>(StorageScope::kShared),
          StorageErrorCode::kSchema);
      if (policy_.scope == StorageScope::kRankLocal) {
        const auto shard = policy_.read_shard.writers
                               ? policy_.read_shard
                               : HdfRankShard{context_.Rank(), context_.Size()};
        guard_.Require(
            stored_scope ==
                    static_cast<std::uint64_t>(StorageScope::kRankLocal) &&
                HdfReadInteger(file_.Get(), "writer_rank", guard_) ==
                    static_cast<std::uint64_t>(shard.rank) &&
                HdfReadInteger(file_.Get(), "writer_ranks", guard_) ==
                    static_cast<std::uint64_t>(shard.writers),
            StorageErrorCode::kSchema);
      } else {
        guard_.Require(stored_scope !=
                           static_cast<std::uint64_t>(StorageScope::kRankLocal),
                       StorageErrorCode::kSchema);
      }
    }
  }
  ExecutionContext& context_;
  PmrResource resource_;
  std::pmr::string path_;
  HdfFileMode mode_;
  HdfFileState state_;
  HdfCacheLimits limits_;
  std::uint64_t generation_, identity_ = 0, next_dataset_ = 0;
  StorageFaults* faults_;
  HdfStoragePolicy policy_;
  HdfBackend backend_ = HdfBackend::kSerial;
  HdfGuard guard_;
  HdfHandle file_;
  std::size_t datasets_ = 0;
  bool retained_ = false;
};

template <StorageScalar T, std::size_t rank>
class HdfDataset {
 public:
  static_assert(rank > 0 && rank <= 32);
  using Shape = std::array<std::size_t, rank>;
  HdfDataset(const HdfDataset&) = delete;
  HdfDataset& operator=(const HdfDataset&) = delete;
  ~HdfDataset() {
    if (retained_ && file_.IsShared()) {
      file_.context_.Abort();
    }
    try {
      Close();
    } catch (...) {
      std::terminate();
    }
  }
  const HdfDescription<rank>& Describe() const noexcept {
    return description_;
  }
  bool IsLocalReadOnly() const noexcept {
    return retained_ && !file_.IsShared() &&
           file_.mode_ == HdfFileMode::kReadOnly;
  }
  // Shared calls are Collective, with arbitrary nonoverlapping per-rank blocks.
  // Serial/RankLocal calls are Local. The view shape is the logical block size.
  template <class U>
  void WriteBlock(const Shape& offset, NDArray<U, rank> input,
                  IOPlan<T, rank>& plan)
    requires(std::is_same_v<std::remove_const_t<U>, T>)
  {
    Transfer<false>(offset, input, plan);
  }
  void ReadBlockInto(const Shape& offset, NDArray<T, rank> output,
                     IOPlan<T, rank>& plan) {
    Transfer<true>(offset, output, plan);
  }
  // Collective high-level tensor I/O; the algorithm never branches on rank.
  template <class U>
  void WriteArray(GlobalArrayView<U, rank> tensor, IOPlan<T, rank>& plan)
    requires(MpiArrayScalar<std::remove_const_t<U>> &&
             std::is_same_v<std::remove_const_t<U>, T>)
  {
    TransferArray<false>(tensor, plan);
  }
  template <MpiArrayScalar U = T>
  void ReadArrayInto(GlobalArrayView<U, rank> tensor, IOPlan<T, rank>& plan)
    requires(std::is_same_v<U, T>)
  {
    TransferArray<true>(tensor, plan);
  }
  void Close() {
    if (!retained_) {
      return;
    }
    file_.Enter(StorageOperation::kCloseDataset, identity_);
    file_.Validate([&] { file_.CheckOpen(); });
    file_.Native([&] {
      transfer_.Close();
      memory_space_.Close();
      file_space_.Close();
      memory_type_.Close();
      dataset_.Close();
    });
    --file_.datasets_;
    retained_ = false;
  }

 private:
  friend class HdfFile;
  HdfDataset(HdfFile& file, std::string_view name,
             const HdfDatasetSpec<rank>* spec)
      : file_(file) {
    file_.Enter(StorageOperation::kPrepareDataset);
    file_.Validate([&] {
      file_.CheckOpen();
      CheckStorageName(name);
      if (spec) {
        CheckSpec(*spec);
      }
    });
    if (file_.IsShared()) {
      file_.context_.MatchWords(std::array<std::uint64_t, 3>{
          rank, ArrayMpiTypeTag<T>(), spec != nullptr});
      StorageMatchText(file_.context_, name);
      if (spec) {
        std::array<std::uint64_t, 2 * rank + 1> words{};
        words.back() = static_cast<std::uint64_t>(spec->layout);
        for (std::size_t i = 0; i < rank; ++i) {
          words[i] = spec->shape[i];
          words[rank + i] = spec->chunks[i];
        }
        file_.context_.MatchWords(words);
      }
    }
    file_.Native([&] { Initialize(name, spec); });
    if (file_.IsShared()) {
      std::array<std::uint64_t, 2 * rank + 2> words{};
      for (std::size_t i = 0; i < rank; ++i) {
        words[i] = description_.shape[i];
        words[rank + i] = description_.chunks[i];
      }
      words[2 * rank] = static_cast<std::uint64_t>(description_.layout);
      words[2 * rank + 1] = description_.generation;
      file_.context_.Broadcast(std::span(words), file_.policy_.root);
      file_.Validate([&] {
        for (std::size_t i = 0; i < rank; ++i) {
          ArrayRequire(
              words[i] <= kMaxAllocation && words[rank + i] <= kMaxAllocation,
              ArrayErrorCode::kOverflow);
          description_.shape[i] = static_cast<std::size_t>(words[i]);
          description_.chunks[i] = static_cast<std::size_t>(words[rank + i]);
        }
        ArrayRequire(
            words[2 * rank] <= static_cast<std::uint64_t>(HdfLayout::kChunked),
            ArrayErrorCode::kLayout);
        (void)ArrayMultiply(ArrayProduct(description_.shape), sizeof(T));
        description_.dtype = StorageType<T>();
        description_.layout = static_cast<HdfLayout>(words[2 * rank]);
        description_.generation = words[2 * rank + 1];
      });
      identity_ = file_.context_.NewIdentity();
    } else {
      identity_ = ++file_.next_dataset_;
    }
    ++file_.datasets_;
    retained_ = true;
  }
  void CheckSpec(const HdfDatasetSpec<rank>& spec) const {
    ArrayRequire(file_.mode_ != HdfFileMode::kReadOnly,
                 ArrayErrorCode::kLayout);
    ArrayRequire(spec.layout <= HdfLayout::kChunked, ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayProduct(spec.shape), sizeof(T));
    if (spec.layout == HdfLayout::kChunked) {
      for (std::size_t i = 0; i < rank; ++i) {
        ArrayRequire(spec.chunks[i] > 0 && (spec.shape[i] == 0 ||
                                            spec.chunks[i] <= spec.shape[i]),
                     ArrayErrorCode::kLayout);
      }
      ArrayRequire(ArrayMultiply(ArrayProduct(spec.chunks), sizeof(T)) <
                       std::numeric_limits<std::uint32_t>::max(),
                   ArrayErrorCode::kOverflow);
    }
  }
  void Initialize(std::string_view name, const HdfDatasetSpec<rank>* spec) {
    auto& file = file_;
    const auto guard = file.guard_;
    memory_type_ = HdfType<T>(false, guard);
    std::array<char, 160> path{};
    constexpr std::string_view kPrefix = "/arrays/";
    std::copy(kPrefix.begin(), kPrefix.end(), path.begin());
    std::copy(name.begin(), name.end(), path.begin() + kPrefix.size());
    const auto end = kPrefix.size() + name.size();
    description_.dtype = StorageType<T>();
    description_.generation = file.Generation();
    auto disk_type = HdfType<T>(true, guard);
    HdfHandle access(H5Pcreate(H5P_DATASET_ACCESS), H5Pclose, guard);
    HdfCheck(
        H5Pset_chunk_cache(access.Get(), 17, file.limits_.chunk_bytes, 0.0),
        guard);
    if (spec) {
      ArrayRequire(file.mode_ != HdfFileMode::kReadOnly,
                   ArrayErrorCode::kLayout);
      ArrayRequire(spec->layout <= HdfLayout::kChunked,
                   ArrayErrorCode::kLayout);
      (void)ArrayMultiply(ArrayProduct(spec->shape), sizeof(T));
      std::array<hsize_t, rank> shape{}, chunks{};
      for (std::size_t i = 0; i < rank; ++i) {
        shape[i] = spec->shape[i];
        chunks[i] = spec->chunks[i];
      }
      HdfHandle space(H5Screate_simple(rank, shape.data(), nullptr), H5Sclose,
                      guard);
      HdfHandle create(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, guard);
      if (spec->layout == HdfLayout::kChunked) {
        for (std::size_t i = 0; i < rank; ++i) {
          ArrayRequire(
              chunks[i] > 0 && (shape[i] == 0 || chunks[i] <= shape[i]),
              ArrayErrorCode::kLayout);
        }
        const auto bytes = ArrayMultiply(ArrayProduct(spec->chunks), sizeof(T));
        ArrayRequire(bytes < std::numeric_limits<std::uint32_t>::max(),
                     ArrayErrorCode::kOverflow);
        HdfCheck(H5Pset_chunk(create.Get(), rank, chunks.data()), guard);
      }
      HdfHandle group(H5Gcreate2(file.file_.Get(), path.data(), H5P_DEFAULT,
                                 H5P_DEFAULT, H5P_DEFAULT),
                      H5Gclose, guard);
      std::copy_n("/data", 6, path.data() + end);
      dataset_ = HdfHandle(
          H5Dcreate2(file.file_.Get(), path.data(), disk_type.Get(),
                     space.Get(), H5P_DEFAULT, create.Get(), access.Get()),
          H5Dclose, guard);
      HdfWriteText(dataset_.Get(), "logical_dtype",
                   StorageTypeName(StorageType<T>()), guard);
      HdfWriteText(dataset_.Get(), "logical_order", "C", guard);
      HdfWriteText(dataset_.Get(), "complex_encoding",
                   kStorageComplex<T> ? "compound_r_i" : "none", guard);
      HdfWriteInteger(dataset_.Get(), "generation", description_.generation,
                      guard);
      description_.shape = spec->shape;
      description_.chunks =
          spec->layout == HdfLayout::kChunked ? spec->chunks : Shape{};
      description_.layout = spec->layout;
      group.Close();
      create.Close();
      space.Close();
    } else {
      std::copy_n("/data", 6, path.data() + end);
      dataset_ =
          HdfHandle(H5Dopen2(file.file_.Get(), path.data(), access.Get()),
                    H5Dclose, guard);
      HdfHandle type(H5Dget_type(dataset_.Get()), H5Tclose, guard);
      HdfHandle space(H5Dget_space(dataset_.Get()), H5Sclose, guard);
      guard.Require(
          H5Tequal(type.Get(), disk_type.Get()) > 0 &&
              H5Sget_simple_extent_ndims(space.Get()) == static_cast<int>(rank),
          StorageErrorCode::kSchema);
      std::array<hsize_t, rank> shape{}, chunks{};
      HdfCheck(H5Sget_simple_extent_dims(space.Get(), shape.data(), nullptr),
               guard);
      for (std::size_t i = 0; i < rank; ++i) {
        ArrayRequire(shape[i] <= kMaxAllocation, ArrayErrorCode::kOverflow);
        description_.shape[i] = static_cast<std::size_t>(shape[i]);
      }
      (void)ArrayMultiply(ArrayProduct(description_.shape), sizeof(T));
      HdfMatchText(dataset_.Get(), "logical_dtype",
                   StorageTypeName(StorageType<T>()), guard);
      HdfMatchText(dataset_.Get(), "logical_order", "C", guard);
      HdfMatchText(dataset_.Get(), "complex_encoding",
                   kStorageComplex<T> ? "compound_r_i" : "none", guard);
      guard.Require(HdfReadInteger(dataset_.Get(), "generation", guard) ==
                        file.Generation(),
                    StorageErrorCode::kSchema);
      HdfHandle create(H5Dget_create_plist(dataset_.Get()), H5Pclose, guard);
      guard.Require(H5Pget_nfilters(create.Get()) == 0 &&
                        H5Pget_external_count(create.Get()) == 0,
                    StorageErrorCode::kSchema);
      const auto layout = H5Pget_layout(create.Get());
      guard.Require(layout == H5D_CONTIGUOUS || layout == H5D_CHUNKED,
                    StorageErrorCode::kSchema);
      description_.layout =
          layout == H5D_CHUNKED ? HdfLayout::kChunked : HdfLayout::kContiguous;
      if (layout == H5D_CHUNKED) {
        HdfCheck(H5Pget_chunk(create.Get(), rank, chunks.data()), guard);
        for (std::size_t i = 0; i < rank; ++i) {
          description_.chunks[i] = static_cast<std::size_t>(chunks[i]);
        }
      }
      create.Close();
      space.Close();
      type.Close();
    }
    access.Close();
    disk_type.Close();
    file_space_ = HdfHandle(H5Dget_space(dataset_.Get()), H5Sclose, guard);
    const hsize_t initial = 1;
    memory_space_ =
        HdfHandle(H5Screate_simple(1, &initial, nullptr), H5Sclose, guard);
    transfer_ = HdfHandle(H5Pcreate(H5P_DATASET_XFER), H5Pclose, guard);
    // No HDF5 conversion staging: memory/disk primitive widths match. The
    // adapter still budgets third-party cache and allocator overhead
    // separately.
    HdfCheck(
        H5Pset_buffer(transfer_.Get(), sizeof(typename IOPlan<T, rank>::Wire),
                      nullptr, nullptr),
        guard);
#if defined(AUTOQC_HDF5_PARALLEL) && defined(AUTOQC_USE_MPI)
    if (file.backend_ == HdfBackend::kParallel) {
      HdfCheck(H5Pset_dxpl_mpio(transfer_.Get(), H5FD_MPIO_COLLECTIVE), guard);
    }
#endif
  }
  std::array<std::uint64_t, 2 * rank> BlockWords(
      const Shape& offset, std::span<const std::size_t> shape) const {
    std::array<std::uint64_t, 2 * rank> words{};
    for (std::size_t i = 0; i < rank; ++i) {
      words[i] = offset[i];
      words[rank + i] = shape[i];
    }
    return words;
  }
  void CheckDisjointBlocks(const Shape& offset,
                           std::span<const std::size_t> shape) const {
    auto& context = file_.context_;
    bool overlaps = false;
    for (int source = 0; source < context.Size(); ++source) {
      auto words = BlockWords(offset, shape);
      context.Broadcast(std::span(words), source);
      bool intersection = source != context.Rank() && ArrayProduct(shape) != 0;
      for (std::size_t axis = 0; axis < rank; ++axis) {
        intersection = intersection && words[rank + axis] != 0 &&
                       offset[axis] < words[axis] + words[rank + axis] &&
                       words[axis] < offset[axis] + shape[axis];
      }
      overlaps = overlaps || intersection;
    }
    context.Require(!overlaps, ArrayErrorCode::kAliasing);
  }
  // Batch complete rows only within the penultimate axis, so higher-rank
  // prefix boundaries always remain a single rectangular hyperslab.
  static std::size_t FragmentWidth(std::span<const std::size_t> shape,
                                   std::size_t first, std::size_t capacity) {
    const auto columns = shape.back();
    if constexpr (rank > 1) {
      if (first % columns == 0 && capacity >= columns) {
        const auto remaining_rows =
            shape[rank - 2] - (first / columns) % shape[rank - 2];
        return std::min(capacity / columns, remaining_rows) * columns;
      }
    }
    return std::min(capacity, columns - first % columns);
  }
  static std::size_t FragmentRounds(std::span<const std::size_t> shape,
                                    std::size_t capacity) {
    const auto size = ArrayProduct(shape);
    if (!size) {
      return 0;
    }
    const auto columns = shape.back();
    if constexpr (rank > 1) {
      if (capacity >= columns) {
        const auto rows = shape[rank - 2], batch_rows = capacity / columns;
        return ArrayMultiply(size / ArrayMultiply(rows, columns),
                             rows / batch_rows + (rows % batch_rows != 0));
      }
    }
    return ArrayMultiply(size / columns,
                         columns / capacity + (columns % capacity != 0));
  }
  // A bounded rectangle, or an explicit empty selection for a padded MPIO
  // round.
  void Select(const Shape& offset, std::span<const std::size_t> shape,
              std::size_t first, std::size_t width) {
    const auto guard = file_.guard_;
    const hsize_t extent = std::max(std::size_t{1}, width);
    HdfCheck(H5Sset_extent_simple(memory_space_.Get(), 1, &extent, nullptr),
             guard);
    if (!width) {
      HdfCheck(H5Sselect_none(memory_space_.Get()), guard);
      HdfCheck(H5Sselect_none(file_space_.Get()), guard);
      return;
    }
    HdfCheck(H5Sselect_all(memory_space_.Get()), guard);
    std::array<hsize_t, rank> start{}, count{};
    count.fill(1);
    count.back() = width;
    if constexpr (rank > 1) {
      if (first % shape.back() == 0 && width >= shape.back()) {
        count.back() = shape.back();
        count[rank - 2] = width / shape.back();
      }
    }
    for (std::size_t axis = rank; axis > 0; --axis) {
      start[axis - 1] = offset[axis - 1] + first % shape[axis - 1];
      first /= shape[axis - 1];
    }
    HdfCheck(H5Sselect_hyperslab(file_space_.Get(), H5S_SELECT_SET,
                                 start.data(), nullptr, count.data(), nullptr),
             guard);
  }
  template <bool read>
  void NativeTransfer(const Shape& offset, std::span<const std::size_t> shape,
                      std::size_t first, std::size_t width,
                      IOPlan<T, rank>& plan, void* direct = nullptr) {
    Select(offset, shape, first, width);
    auto start = std::chrono::steady_clock::now();
    if constexpr (!read) {
      if (!direct) {
        plan.Encode(width);
      }
    }
    plan.stats_.pack_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    start = std::chrono::steady_clock::now();
    if constexpr (read) {
      HdfCheck(H5Dread(dataset_.Get(), memory_type_.Get(), memory_space_.Get(),
                       file_space_.Get(), transfer_.Get(),
                       (direct ? direct : plan.WireData())),
               file_.guard_);
    } else {
      HdfCheck(H5Dwrite(dataset_.Get(), memory_type_.Get(), memory_space_.Get(),
                        file_space_.Get(), transfer_.Get(),
                        (direct ? direct : plan.WireData())),
               file_.guard_);
    }
    plan.stats_.io_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    start = std::chrono::steady_clock::now();
    if constexpr (read) {
      if (!direct) {
        plan.Decode(width);
      }
    }
    plan.stats_.pack_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    if (file_.backend_ != HdfBackend::kParallel) {
      plan.stats_.actual_mode = HdfIoMode::kSerial;
      plan.stats_.local_no_collective_cause = 0;
      plan.stats_.global_no_collective_cause = 0;
    }
    ++plan.stats_.calls;
    plan.stats_.empty_calls += width == 0;
    if constexpr (read) {
      plan.stats_.read_bytes += width * sizeof(T);
    } else {
      plan.stats_.written_bytes += width * sizeof(T);
    }
#if defined(AUTOQC_HDF5_PARALLEL) && defined(AUTOQC_USE_MPI)
    if (file_.backend_ == HdfBackend::kParallel) {
      H5D_mpio_actual_io_mode_t actual = H5D_MPIO_NO_COLLECTIVE;
      HdfCheck(H5Pget_mpio_actual_io_mode(transfer_.Get(), &actual),
               file_.guard_);
      HdfCheck(H5Pget_mpio_no_collective_cause(
                   transfer_.Get(), &plan.stats_.local_no_collective_cause,
                   &plan.stats_.global_no_collective_cause),
               file_.guard_);
      switch (actual) {
        case H5D_MPIO_NO_COLLECTIVE:
          plan.stats_.actual_mode = HdfIoMode::kNoCollective;
          break;
        case H5D_MPIO_CHUNK_INDEPENDENT:
          plan.stats_.actual_mode = HdfIoMode::kChunkIndependent;
          break;
        case H5D_MPIO_CHUNK_COLLECTIVE:
          plan.stats_.actual_mode = HdfIoMode::kChunkCollective;
          break;
        case H5D_MPIO_CHUNK_MIXED:
          plan.stats_.actual_mode = HdfIoMode::kChunkMixed;
          break;
        case H5D_MPIO_CONTIGUOUS_COLLECTIVE:
          plan.stats_.actual_mode = HdfIoMode::kContiguousCollective;
          break;
        default:
          file_.context_.Abort();
      }
    }
#endif
    ++plan.stats_
          .actual_modes[static_cast<std::size_t>(plan.stats_.actual_mode)];
  }
  template <bool read, class U>
  void PackOrUnpack(NDArray<U, rank> view, std::size_t first, std::size_t width,
                    IOPlan<T, rank>& plan) {
    const auto start = std::chrono::steady_clock::now();
    if constexpr (read) {
      UnpackRangeInto(plan.packed_.first(width), first, view);
    } else {
      PackRangeInto(view, first, plan.packed_.first(width));
    }
    plan.stats_.pack_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    plan.stats_.packed_bytes += width * sizeof(T);
  }
  template <bool read, class U>
  void Transfer(const Shape& offset, NDArray<U, rank> view,
                IOPlan<T, rank>& plan) {
    file_.Enter(read ? StorageOperation::kRead : StorageOperation::kWrite,
                identity_);
    file_.Validate([&] {
      file_.CheckOpen();
      StorageRequire(retained_, StorageErrorCode::kLifetime);
      ArrayRequire(read || file_.mode_ != HdfFileMode::kReadOnly,
                   ArrayErrorCode::kLayout);
      if constexpr (read) {
        ArrayRequire(view.IsNonOverlapping(), ArrayErrorCode::kAliasing);
      }
      for (std::size_t axis = 0; axis < rank; ++axis) {
        ArrayRequire(
            offset[axis] <= description_.shape[axis] &&
                view.shape()[axis] <= description_.shape[axis] - offset[axis],
            ArrayErrorCode::kBounds);
      }
      ArrayCheckScratch(plan.packed_, view);
      if constexpr (kStorageComplex<T>) {
        ArrayCheckScratch(plan.converted_, view);
      }
      if (file_.IsShared()) {
        ArrayRequire(file_.context_.Policy().transfer_bytes >= sizeof(T),
                     ArrayErrorCode::kWorkspace);
      }
    });
    if (file_.IsShared()) {
      file_.context_.MatchWords(std::array<std::uint64_t, 3>{
          rank, ArrayMpiTypeTag<T>(), plan.Capacity()});
      if constexpr (!read) {
        CheckDisjointBlocks(offset, view.shape());
      }
    }
    if constexpr (read) {
      plan.stats_.output_valid = false;
    }
    plan.stats_.requested_collective = file_.backend_ == HdfBackend::kParallel;
    if (file_.backend_ == HdfBackend::kRootStreaming) {
      TransferRoot<read>(offset, view, plan);
    } else {
      // Complex array access guarantees adjacent real/imaginary components.
      // Match the existing wire offsets before borrowing native object bytes.
      constexpr bool compatible = [] {
        if constexpr (kStorageComplex<T>) {
          using Wire = typename IOPlan<T, rank>::Wire;
          return std::is_trivially_copyable_v<T> && sizeof(T) == sizeof(Wire) &&
                 offsetof(Wire, r) == 0 &&
                 offsetof(Wire, i) == sizeof(typename T::value_type);
        } else {
          return true;
        }
      }();
      const bool direct =
          compatible && view.IsContiguous() && !view.IsConjugated();
      const auto local_rounds = FragmentRounds(view.shape(), plan.Capacity());
      const auto rounds = file_.IsShared()
                              ? file_.context_.MaxCount(local_rounds)
                              : local_rounds;
      std::size_t first = 0;
      for (std::size_t round = 0; round < rounds; ++round) {
        const auto width =
            first < view.Size()
                ? FragmentWidth(view.shape(), first, plan.Capacity())
                : 0;
        file_.Validate([&] {
          file_.CheckTransfer(read);
          if constexpr (!read) {
            if (width && !direct) {
              PackOrUnpack<false>(view, first, width, plan);
            }
          }
        });
        file_.Native([&] {
          NativeTransfer<read>(
              offset, view.shape(), first, width, plan,
              direct && width ? const_cast<T*>(view.data() + first) : nullptr);
        });
        if constexpr (read) {
          file_.Validate([&] {
            if (width && !direct) {
              PackOrUnpack<true>(view, first, width, plan);
            }
          });
        }
        first += width;
      }
    }
    if constexpr (read) {
      plan.stats_.output_valid = true;
    }
  }
  template <bool read, class U>
  void TransferRoot(const Shape& offset, NDArray<U, rank> view,
                    IOPlan<T, rank>& plan) {
    auto& context = file_.context_;
    for (int source = 0; source < context.Size(); ++source) {
      auto words = BlockWords(offset, view.shape());
      context.Broadcast(std::span(words), source);
      Shape block_offset{}, block_shape{};
      for (std::size_t i = 0; i < rank; ++i) {
        block_offset[i] = static_cast<std::size_t>(words[i]);
        block_shape[i] = static_cast<std::size_t>(words[rank + i]);
      }
      const auto size = ArrayProduct(block_shape);
      for (std::size_t first = 0; first < size;) {
        const auto width = FragmentWidth(block_shape, first, plan.Capacity());
        if constexpr (!read) {
          file_.Validate([&] {
            if (context.Rank() == source) {
              PackOrUnpack<false>(view, first, width, plan);
            }
          });
          context.Broadcast(plan.packed_.first(width), source);
        }
        file_.Native([&] {
          file_.CheckTransfer(read);
          NativeTransfer<read>(block_offset, block_shape, first, width, plan);
        });
        if constexpr (read) {
          context.Broadcast(plan.packed_.first(width), file_.policy_.root);
          file_.Validate([&] {
            if (context.Rank() == source) {
              PackOrUnpack<true>(view, first, width, plan);
            }
          });
        }
        first += width;
      }
    }
  }
  template <bool read, class U>
  void TransferArray(GlobalArrayView<U, rank> tensor, IOPlan<T, rank>& plan) {
    file_.Enter(
        read ? StorageOperation::kReadArray : StorageOperation::kWriteArray,
        identity_);
    // Even RankLocal tensor operations are collective at the algorithm level.
    auto& context = file_.context_;
    context.MatchWords(std::array<std::uint64_t, 4>{
        static_cast<std::uint64_t>(read ? StorageOperation::kReadArray
                                        : StorageOperation::kWriteArray),
        rank, ArrayMpiTypeTag<T>(), identity_});
    context.Validate([&] {
      file_.CheckOpen();
      StorageRequire(retained_, StorageErrorCode::kLifetime);
      ArrayRequire(file_.Scope() != StorageScope::kRankLocal,
                   ArrayErrorCode::kLayout);
      ArrayRequire(&tensor.Descriptor().Context() == &context &&
                   tensor.Descriptor().Shape() == description_.shape);
      ArrayRequire(tensor.Descriptor().State() == GlobalArrayState::kComplete,
                   ArrayErrorCode::kLayout);
      const auto payload = tensor.Descriptor().LocalStorage();
      ArrayRequire(
          !ArrayRangesOverlap(payload.data(), payload.size_bytes(),
                              plan.packed_.data(), plan.packed_.size_bytes()) &&
              !ArrayRangesOverlap(payload.data(), payload.size_bytes(),
                                  plan.converted_.data(),
                                  plan.converted_.size_bytes()),
          ArrayErrorCode::kAliasing);
    });
    context.MatchWords(std::array<std::uint64_t, 2>{
        tensor.Descriptor().Identity(), tensor.IsConjugated()});
    const auto& descriptor = tensor.Descriptor();
    const bool replicated =
        descriptor.Distribution() == GlobalArrayDistribution::kReplicated;
    const auto local_tiles = !read && replicated && context.Rank() != 0
                                 ? 0
                                 : descriptor.LocalTileCount();
    const auto rounds = context.MaxCount(local_tiles);
    if constexpr (read) {
      plan.stats_.output_valid = false;
    }
    try {
      for (std::size_t round = 0; round < rounds; ++round) {
        std::size_t participants = 0;
        for (int process = 0; process < context.Size(); ++process) {
          participants += (read || !replicated || process == 0) &&
                          round < descriptor.TileCountForRank(process);
        }
        ++plan.stats_.tensor_rounds;
        plan.stats_.max_submitting_ranks =
            std::max(plan.stats_.max_submitting_ranks, participants);
        if (round < local_tiles) {
          const auto tile = descriptor.LocalTileId(round);
          auto lease = GlobalArrayWriteTile(tensor, tile);
          if constexpr (read) {
            ReadBlockInto(descriptor.TileOrigin(tile), lease.View(), plan);
          } else {
            WriteBlock(descriptor.TileOrigin(tile), lease.View(), plan);
          }
          ++plan.stats_.local_tensor_tiles;
        } else if (file_.IsShared()) {
          Shape empty{};
          if constexpr (read) {
            ReadBlockInto(Shape{}, NDArray<T, rank>(std::span<T>{}, empty),
                          plan);
          } else {
            WriteBlock(Shape{},
                       NDArray<const T, rank>(std::span<const T>{}, empty),
                       plan);
          }
        }
      }
    } catch (...) {
      if constexpr (read) {
        plan.stats_.output_valid = false;
      }
      throw;
    }
    if constexpr (read) {
      plan.stats_.output_valid = true;
    }
  }
  HdfFile& file_;
  HdfDescription<rank> description_{};
  HdfHandle memory_type_, dataset_, file_space_, memory_space_, transfer_;
  std::uint64_t identity_ = 0;
  bool retained_ = false;
};
#endif  // AUTOQC_USE_HDF5

}  // namespace autoqc
#endif  // AUTOQC_STORAGE_HPP
