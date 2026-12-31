#ifndef AUTOQC_ALLOCATOR_HPP
#define AUTOQC_ALLOCATOR_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <new>
#include <optional>
#include <source_location>
#include <span>
#include <type_traits>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils/cast.hpp"

namespace autoqc {

inline constexpr std::size_t kDefaultAlignment = 64;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
inline constexpr std::size_t kHugePageBytes = 2UZ << 20;
#endif
inline constexpr std::size_t kMaxAllocation =
    as<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
// Shared checked bounds and fixed diagnostics for arrays and execution
// resources.
enum class ArrayErrorCode : std::uint8_t {
  kShape,
  kBounds,
  kOverflow,
  kAliasing,
  kWorkspace,
  kExpression,
  kLayout,
  kBackend,
  kNumeric,
  kCommunication,
  kThread,
  kTopology
};
// Fixed diagnostics; only the C++ exception runtime may allocate on failure.
class ArrayError final : public std::exception {
 public:
  explicit ArrayError(ArrayErrorCode code) noexcept : code_(code) {}
  ArrayErrorCode Code() const noexcept {
    return code_;
  }
  const char* what() const noexcept override {
    static constexpr std::array kMessages{
        "incompatible array shape or rank",
        "array index or storage bounds exceeded",
        "array size, stride or backend integer overflow",
        "unsupported overlapping array storage",
        "insufficient or misaligned workspace",
        "invalid array expression",
        "unsupported array layout",
        "numerical backend failed",
        "non-finite input or invalid numerical parameter",
        "MPI communication unavailable or failed",
        "operation requires the owning thread outside OpenMP regions",
        "MPI placement or thread budget violates the configured node policy"};
    const auto index = as<std::size_t>(code_);
    return index < kMessages.size() ? kMessages[index] : "array error";
  }

 private:
  ArrayErrorCode code_;
};
constexpr void ArrayRequire(bool valid,
                            ArrayErrorCode code = ArrayErrorCode::kShape) {
  if (!valid) {
    throw ArrayError(code);
  }
}
constexpr std::size_t ArrayMultiply(std::size_t a, std::size_t b) {
  ArrayRequire(a <= kMaxAllocation && b <= kMaxAllocation &&
                   (b == 0 || a <= kMaxAllocation / b),
               ArrayErrorCode::kOverflow);
  return a * b;
}
constexpr std::size_t ArraySizeAdd(std::size_t a, std::size_t b) {
  ArrayRequire(a <= kMaxAllocation && b <= kMaxAllocation - a,
               ArrayErrorCode::kOverflow);
  return a + b;
}
inline bool ArrayRangesOverlap(const void* a, std::size_t na, const void* b,
                               std::size_t nb) {
  if (na == 0 || nb == 0) {
    return false;
  }
  const auto* pa = static_cast<const std::byte*>(a);
  const auto* pb = static_cast<const std::byte*>(b);
  const std::less<> less;
  return less(pa, pb + nb) && less(pb, pa + na);
}

enum class MemoryErrorCode : std::uint8_t {
  kOutOfMemory,
  kInvalidAlignment,
  kSizeOverflow
};

// A value, not an exception. Diagnostics never allocate.
struct MemoryError {
  MemoryErrorCode code;
  std::size_t bytes;
  std::size_t alignment;
  std::source_location location = std::source_location::current();
};

template <class T>
class [[nodiscard]] MemoryResult {
 public:
  explicit MemoryResult(T value) noexcept(
      std::is_nothrow_move_constructible_v<T>)
      : value_(std::move(value)) {}
  explicit MemoryResult(MemoryError error) noexcept : error_(error) {}
  explicit operator bool() const noexcept {
    return value_.has_value();
  }
  T& Value() & noexcept {
    assert(value_);
    return *value_;
  }
  const T& Value() const& noexcept {
    assert(value_);
    return *value_;
  }
  T&& Value() && noexcept {
    assert(value_);
    return std::move(*value_);
  }
  const MemoryError& Error() const noexcept {
    assert(!value_);
    return error_;
  }

 private:
  std::optional<T> value_;
  MemoryError error_{MemoryErrorCode::kOutOfMemory, 0, 0};
};

constexpr bool ValidAlignment(std::size_t alignment) noexcept {
  return alignment != 0 && (alignment & (alignment - 1)) == 0;
}
inline MemoryResult<std::size_t> CheckedBytes(
    std::size_t count, std::size_t element_size,
    std::source_location location = std::source_location::current()) noexcept {
  if (element_size != 0 && count > kMaxAllocation / element_size) {
    return MemoryResult<std::size_t>{MemoryError{
        MemoryErrorCode::kSizeOverflow, count, element_size, location}};
  }
  return MemoryResult<std::size_t>{count * element_size};
}
enum class BufferInitialization : std::uint8_t { kValue, kDefault, kOverwrite };

// Typed allocation value-initializes numerical/POD elements. Owning containers
// and custom constructors that might allocate are deliberately excluded.
template <class T>
concept AllocatorElement =
    !std::is_const_v<T> && !std::is_volatile_v<T> && !std::is_array_v<T> &&
    std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T> &&
    std::is_default_constructible_v<T> &&
    std::is_nothrow_copy_assignable_v<T> &&
    (std::is_trivial_v<T> || std::is_same_v<T, std::complex<float>> ||
     std::is_same_v<T, std::complex<double>> ||
     std::is_same_v<T, std::complex<long double>>);

// A two-pointer borrowed handle. Copies share state, not ownership. Backend
// state and its immutable table must outlive every handle and allocation.
class Allocator {
 public:
  struct VTable {
    // Nonzero sizes and valid alignment. Failure leaves existing storage
    // intact.
    void* (*alloc)(void*, std::size_t, std::size_t) noexcept;
    bool (*resize)(void*, void*, std::size_t, std::size_t,
                   std::size_t) noexcept;
    // Preserve min(old,new) bytes; success may move, null means
    // unsupported/OOM.
    void* (*remap)(void*, void*, std::size_t, std::size_t,
                   std::size_t) noexcept;
    void (*free)(void*, void*, std::size_t, std::size_t) noexcept;
    std::size_t (*available)(const void*) = nullptr;
  };
  constexpr Allocator(void* context, const VTable& vtable) noexcept
      : context_(context), vtable_(&vtable) {}
  // Upper bound for planning only. Unknown physical capacity, padding and
  // concurrent allocations can still cause an admitted request to fail.
  [[nodiscard]] std::size_t AvailableBytes() const {
    return vtable_->available ? vtable_->available(context_) : kMaxAllocation;
  }
  [[nodiscard]] MemoryResult<std::span<std::byte>> AllocBytes(
      std::size_t bytes, std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) const noexcept {
    using Result = MemoryResult<std::span<std::byte>>;
    if (!ValidAlignment(alignment)) {
      return Result{MemoryError{MemoryErrorCode::kInvalidAlignment, bytes,
                                alignment, location}};
    }
    if (bytes > kMaxAllocation) {
      return Result{MemoryError{MemoryErrorCode::kSizeOverflow, bytes,
                                alignment, location}};
    }
    if (bytes == 0) {
      return Result{std::span<std::byte>{}};
    }
    auto* pointer =
        static_cast<std::byte*>(vtable_->alloc(context_, bytes, alignment));
    if (!pointer) {
      return Result{MemoryError{MemoryErrorCode::kOutOfMemory, bytes, alignment,
                                location}};
    }
    return Result{std::span<std::byte>{pointer, bytes}};
  }
  // Pass the latest successful size and original alignment. Wrong allocator,
  // stale span or double free violates the contract. Empty frees do nothing.
  void FreeBytes(std::span<std::byte> memory,
                 std::size_t alignment = kDefaultAlignment) const noexcept {
    if (!memory.empty()) {
      vtable_->free(context_, memory.data(), memory.size(), alignment);
    }
  }
  // In-place only, except an initially empty span. False leaves span intact.
  [[nodiscard]] bool ResizeBytes(
      std::span<std::byte>& memory, std::size_t bytes,
      std::size_t alignment = kDefaultAlignment) const noexcept {
    if (!ValidAlignment(alignment) || bytes > kMaxAllocation) {
      return false;
    }
    if (bytes == 0) {
      FreeBytes(memory, alignment);
      memory = {};
      return true;
    }
    if (memory.empty()) {
      auto result = AllocBytes(bytes, alignment);
      if (!result) {
        return false;
      }
      memory = result.Value();
      return true;
    }
    if (bytes != memory.size() &&
        !vtable_->resize(context_, memory.data(), memory.size(), alignment,
                         bytes)) {
      return false;
    }
    memory = {memory.data(), bytes};
    return true;
  }
  // Remap never performs the generic allocate/copy/free fallback.
  [[nodiscard]] bool RemapBytes(
      std::span<std::byte>& memory, std::size_t bytes,
      std::size_t alignment = kDefaultAlignment) const noexcept {
    if (!ValidAlignment(alignment) || bytes > kMaxAllocation) {
      return false;
    }
    if (memory.empty() || bytes == 0 || bytes == memory.size()) {
      return ResizeBytes(memory, bytes, alignment);
    }
    auto* pointer = static_cast<std::byte*>(vtable_->remap(
        context_, memory.data(), memory.size(), alignment, bytes));
    if (!pointer) {
      return false;
    }
    memory = {pointer, bytes};
    return true;
  }
  [[nodiscard]] MemoryResult<std::span<std::byte>> ReallocBytes(
      std::span<std::byte> memory, std::size_t bytes,
      std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) const noexcept {
    if (memory.empty()) {
      return AllocBytes(bytes, alignment, location);
    }
    if (RemapBytes(memory, bytes, alignment)) {
      return MemoryResult<std::span<std::byte>>{memory};
    }
    auto result = AllocBytes(bytes, alignment, location);
    if (!result) {
      return result;
    }
    if (!memory.empty()) {
      std::memcpy(result.Value().data(), memory.data(),
                  std::min(bytes, memory.size()));
    }
    FreeBytes(memory, alignment);
    return result;
  }
  template <AllocatorElement T>
  [[nodiscard]] MemoryResult<std::span<T>> Alloc(
      std::size_t count, std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) const noexcept {
    return AllocInitialized<T, BufferInitialization::kValue>(count, alignment,
                                                             location);
  }
  // Starts object lifetimes. Trivial elements remain indeterminate until
  // written; complex and other nontrivial default constructors stay safe.
  template <AllocatorElement T>
  [[nodiscard]] MemoryResult<std::span<T>> AllocForOverwrite(
      std::size_t count, std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) const noexcept {
    return AllocInitialized<T, BufferInitialization::kDefault>(count, alignment,
                                                               location);
  }
  template <AllocatorElement T>
  void Free(std::span<T> memory,
            std::size_t alignment = kDefaultAlignment) const noexcept {
    if (memory.empty()) {
      return;
    }
    std::destroy_n(memory.data(), memory.size());
    FreeBytes(std::as_writable_bytes(memory), std::max(alignment, alignof(T)));
  }
  template <AllocatorElement T>
  [[nodiscard]] MemoryResult<std::span<T>> Realloc(
      std::span<T> memory, std::size_t count,
      std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) const noexcept {
    using Result = MemoryResult<std::span<T>>;
    if (!ValidAlignment(alignment)) {
      return Result{MemoryError{MemoryErrorCode::kInvalidAlignment, count,
                                alignment, location}};
    }
    auto bytes = CheckedBytes(count, sizeof(T), location);
    if (!bytes) {
      return Result{bytes.Error()};
    }
    if (count == 0) {
      Free(memory, alignment);
      return Result{std::span<T>{}};
    }
    auto raw = std::as_writable_bytes(memory);
    if (!memory.empty() &&
        RemapBytes(raw, bytes.Value(), std::max(alignment, alignof(T)))) {
      auto* pointer = reinterpret_cast<T*>(raw.data());
      if (count > memory.size()) {
        std::uninitialized_value_construct_n(pointer + memory.size(),
                                             count - memory.size());
      }
      return Result{std::span<T>{pointer, count}};
    }
    auto result = Alloc<T>(count, alignment, location);
    if (!result) {
      return result;
    }
    if (!memory.empty()) {
      std::copy_n(memory.data(), std::min(count, memory.size()),
                  result.Value().data());
    }
    Free(memory, alignment);
    return result;
  }
  friend bool operator==(Allocator, Allocator) = default;

 private:
  template <AllocatorElement>
  friend class Buffer;

  template <AllocatorElement T, BufferInitialization init>
  [[nodiscard]] MemoryResult<std::span<T>> AllocInitialized(
      std::size_t count, std::size_t alignment = kDefaultAlignment,
      std::source_location location = std::source_location::current(),
      [[maybe_unused]] int workers = 1) const noexcept {
    using Result = MemoryResult<std::span<T>>;
    if (!ValidAlignment(alignment)) {
      return Result{MemoryError{MemoryErrorCode::kInvalidAlignment, count,
                                alignment, location}};
    }
    auto bytes = CheckedBytes(count, sizeof(T), location);
    if (!bytes) {
      return Result{bytes.Error()};
    }
    auto raw =
        AllocBytes(bytes.Value(), std::max(alignment, alignof(T)), location);
    if (!raw) {
      return Result{raw.Error()};
    }
    if (count == 0) {
      return Result{std::span<T>{}};
    }
    auto* pointer = reinterpret_cast<T*>(raw.Value().data());
    if constexpr (init == BufferInitialization::kOverwrite) {
      static_assert(std::is_trivially_copy_constructible_v<T>);
#if defined(_OPENMP) && defined(__linux__) && defined(MADV_HUGEPAGE)
      // Fault in the large pages before a parallel, strided producer. A
      // single store per page avoids streaming the whole output twice.
      if (workers > 1 && bytes.Value() >= (64UZ << 20) && !omp_get_level()) {
        const auto size = bytes.Value();
        auto* base = raw.Value().data();
#pragma omp parallel for schedule(static) num_threads(workers)
        for (auto i = 0UZ; i < size; i += kHugePageBytes) {
          base[i] = std::byte{};
        }
      }
#endif
      // The non-allocating placement overload starts implicit-lifetime
      // objects in this slice even when the allocator reuses an arena.
      pointer =
          static_cast<T*>(::operator new(bytes.Value(), raw.Value().data()));
    } else if constexpr (init == BufferInitialization::kDefault &&
                         std::is_trivially_default_constructible_v<T>) {
      std::uninitialized_default_construct_n(pointer, count);
#ifdef _OPENMP
    } else if (workers > 1 && bytes.Value() >= (1UZ << 20) &&
               !omp_get_level()) {
#pragma omp parallel num_threads(workers)
      {
        const auto lanes = as<std::size_t>(omp_get_num_threads()),
                   lane = as<std::size_t>(omp_get_thread_num());
        const auto n = count / lanes, rem = count % lanes;
        std::uninitialized_value_construct_n(
            pointer + n * lane + std::min(lane, rem),
            n + as<std::size_t>(lane < rem));
      }
#endif
    } else {
      std::uninitialized_value_construct_n(pointer, count);
    }
    return Result{std::span<T>{pointer, count}};
  }
  void* context_;
  const VTable* vtable_;
};
static_assert(sizeof(Allocator) == 2 * sizeof(void*));
static_assert(std::is_trivially_copyable_v<Allocator>);

// The system backend boundary. No global resource switching or hidden header.
inline Allocator SystemAllocator() noexcept {
  static constexpr Allocator::VTable kVTable{
      [](void*, std::size_t bytes, std::size_t alignment) noexcept -> void* {
        void* base = ::operator new(
            bytes, std::align_val_t(std::max(alignment, kDefaultAlignment)),
            std::nothrow);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        // Hint only on whole 2 MiB ranges owned by this allocation.
        void* interior = base;
        if (base && bytes >= (64UZ << 20) &&
            std::align(kHugePageBytes, kHugePageBytes, interior, bytes)) {
          (void)::madvise(interior, bytes - bytes % kHugePageBytes,
                          MADV_HUGEPAGE);
        }
#endif
        return base;
      },
      [](void*, void*, std::size_t, std::size_t, std::size_t) noexcept {
        return false;
      },
      [](void*, void*, std::size_t, std::size_t,
         std::size_t) noexcept -> void* { return nullptr; },
      [](void*, void* pointer, std::size_t, std::size_t alignment) noexcept {
        ::operator delete(
            pointer, std::align_val_t(std::max(alignment, kDefaultAlignment)));
      }};
  return {nullptr, kVTable};
}
struct MemoryStats {
  std::size_t live_bytes = 0, peak_bytes = 0, allocations = 0,
              live_allocations = 0;
};

// Logical bytes, excluding child padding/caches. Failed calls leave stats
// intact. thread_safe serializes child calls too; the child must not reenter
// this wrapper.
template <bool thread_safe = false>
class BudgetAllocator {
 public:
  // Admission only: no backing allocation and no implicit charge to child.
  // The budget must outlive every reservation, just as it outlives buffers.
  class Reservation {
   public:
    Reservation() = default;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)) {}
    Reservation& operator=(Reservation&& other) noexcept {
      if (this != &other) {
        Reset();
        owner_ = std::exchange(other.owner_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
      }
      return *this;
    }
    ~Reservation() {
      Reset();
    }
    std::size_t Bytes() const noexcept {
      return bytes_;
    }
    void Reset() noexcept {
      if (owner_) {
        const std::lock_guard guard(owner_->mutex_);
        assert(bytes_ <= owner_->reserved_bytes_);
        owner_->reserved_bytes_ -= bytes_;
        owner_ = nullptr;
        bytes_ = 0;
      }
    }

   private:
    friend class BudgetAllocator;
    Reservation(BudgetAllocator* owner, std::size_t bytes) noexcept
        : owner_(owner), bytes_(bytes) {}
    BudgetAllocator* owner_ = nullptr;
    std::size_t bytes_ = 0;
  };

  explicit BudgetAllocator(
      Allocator child,
      std::size_t limit = std::numeric_limits<std::size_t>::max()) noexcept
      : child_(child), limit_(limit) {}
  BudgetAllocator(const BudgetAllocator&) = delete;
  BudgetAllocator& operator=(const BudgetAllocator&) = delete;
  ~BudgetAllocator() = default;
  Allocator GetAllocator() noexcept {
    return {this, kVTable};
  }
  MemoryStats Stats() const {
    const std::lock_guard guard(mutex_);
    return stats_;
  }
  std::size_t Limit() const noexcept {
    return limit_;
  }
  std::size_t ReservedBytes() const {
    const std::lock_guard guard(mutex_);
    return reserved_bytes_;
  }
  std::size_t AvailableBytes() const {
    const std::lock_guard guard(mutex_);
    return std::min(limit_ - reserved_bytes_ - stats_.live_bytes,
                    child_.AvailableBytes());
  }
  MemoryResult<Reservation> ReserveBytes(
      std::size_t bytes,
      std::source_location location = std::source_location::current()) {
    using Result = MemoryResult<Reservation>;
    if (bytes > kMaxAllocation) {
      return Result{
          MemoryError{MemoryErrorCode::kSizeOverflow, bytes, 0, location}};
    }
    const std::lock_guard guard(mutex_);
    if (!Admits(0, bytes)) {
      return Result{
          MemoryError{MemoryErrorCode::kOutOfMemory, bytes, 0, location}};
    }
    reserved_bytes_ += bytes;
    return Result{Reservation{bytes == 0 ? nullptr : this, bytes}};
  }

 private:
  struct NoMutex {
    // std::lock_guard requires the BasicLockable method names.
    // NOLINTNEXTLINE(readability-identifier-naming)
    void lock() noexcept {}
    // NOLINTNEXTLINE(readability-identifier-naming)
    void unlock() noexcept {}
  };
  using Mutex = std::conditional_t<thread_safe, std::mutex, NoMutex>;
  bool Admits(std::size_t old_size, std::size_t new_size) const noexcept {
    return new_size <=
           limit_ - reserved_bytes_ - (stats_.live_bytes - old_size);
  }
  void ResizeStats(std::size_t old_size, std::size_t new_size) noexcept {
    stats_.live_bytes = stats_.live_bytes - old_size + new_size;
    stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
  }
  static void* Alloc(void* context, std::size_t bytes,
                     std::size_t alignment) noexcept {
    auto& self = *static_cast<BudgetAllocator*>(context);
    const std::lock_guard guard(self.mutex_);
    if (!self.Admits(0, bytes) ||
        self.stats_.allocations == std::numeric_limits<std::size_t>::max()) {
      return nullptr;
    }
    auto result = self.child_.AllocBytes(bytes, alignment);
    if (!result) {
      return nullptr;
    }
    self.ResizeStats(0, bytes);
    ++self.stats_.allocations;
    ++self.stats_.live_allocations;
    return result.Value().data();
  }
  static bool Resize(void* context, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    auto& self = *static_cast<BudgetAllocator*>(context);
    const std::lock_guard guard(self.mutex_);
    if (!self.Admits(old_size, new_size)) {
      return false;
    }
    std::span memory{static_cast<std::byte*>(pointer), old_size};
    if (!self.child_.ResizeBytes(memory, new_size, alignment)) {
      return false;
    }
    self.ResizeStats(old_size, new_size);
    return true;
  }
  static void* Remap(void* context, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    auto& self = *static_cast<BudgetAllocator*>(context);
    const std::lock_guard guard(self.mutex_);
    if (!self.Admits(old_size, new_size)) {
      return nullptr;
    }
    std::span memory{static_cast<std::byte*>(pointer), old_size};
    if (!self.child_.RemapBytes(memory, new_size, alignment)) {
      return nullptr;
    }
    self.ResizeStats(old_size, new_size);
    return memory.data();
  }
  static void Free(void* context, void* pointer, std::size_t bytes,
                   std::size_t alignment) noexcept {
    auto& self = *static_cast<BudgetAllocator*>(context);
    const std::lock_guard guard(self.mutex_);
    assert(self.stats_.live_allocations && bytes <= self.stats_.live_bytes);
    self.child_.FreeBytes({static_cast<std::byte*>(pointer), bytes}, alignment);
    self.stats_.live_bytes -= bytes;
    --self.stats_.live_allocations;
  }
  static std::size_t Available(const void* context) {
    return static_cast<const BudgetAllocator*>(context)->AvailableBytes();
  }
  static constexpr Allocator::VTable kVTable{Alloc, Resize, Remap, Free,
                                             Available};
  Allocator child_;
  std::size_t limit_;
  std::size_t reserved_bytes_ = 0;
  MemoryStats stats_;
  [[no_unique_address]] mutable Mutex mutex_;
};

// Borrows storage, never grows upstream, single-threaded. Free/resize reclaim
// only the tail; alignment gaps can remain until Reset.
class FixedBufferAllocator {
 public:
  class Checkpoint {
   public:
    Checkpoint(const Checkpoint&) = default;
    Checkpoint& operator=(const Checkpoint&) = default;
    ~Checkpoint() = default;

   private:
    friend class FixedBufferAllocator;
    Checkpoint(const FixedBufferAllocator* owner, std::size_t offset,
               std::size_t id, std::size_t parent) noexcept
        : owner_(owner), offset_(offset), id_(id), parent_(parent) {}
    const FixedBufferAllocator* owner_;
    std::size_t offset_, id_, parent_;
  };
  explicit FixedBufferAllocator(std::span<std::byte> storage) noexcept
      : storage_(storage) {}
  FixedBufferAllocator(const FixedBufferAllocator&) = delete;
  FixedBufferAllocator& operator=(const FixedBufferAllocator&) = delete;
  ~FixedBufferAllocator() = default;
  Allocator GetAllocator() noexcept {
    return {this, kVTable};
  }
  std::size_t Capacity() const noexcept {
    return storage_.size();
  }
  std::size_t Used() const noexcept {
    return used_;
  }
  [[nodiscard]] MemoryResult<Checkpoint> Mark() noexcept {
    if (next_checkpoint_ == std::numeric_limits<std::size_t>::max()) {
      return MemoryResult<Checkpoint>{
          MemoryError{MemoryErrorCode::kSizeOverflow, 0, 0}};
    }
    const Checkpoint mark(this, used_, ++next_checkpoint_, active_checkpoint_);
    active_checkpoint_ = next_checkpoint_;
    return MemoryResult<Checkpoint>{mark};
  }
  // LIFO only. Post-mark objects/consumers must have ended; pre-mark
  // allocations must not be freed/resized while a mark is active.
  [[nodiscard]] bool Rewind(const Checkpoint& mark) noexcept {
    if (mark.owner_ != this || mark.id_ != active_checkpoint_ ||
        used_ < mark.offset_) {
      return false;
    }
    used_ = mark.offset_;
    active_checkpoint_ = mark.parent_;
    return true;
  }
  // Bulk invalidation: all objects, views and in-flight operations must have
  // ended first. Reset does not run object destructors or track raw borrows.
  void Reset() noexcept {
    used_ = 0;
    active_checkpoint_ = 0;
  }

 private:
  static void* Alloc(void* context, std::size_t bytes,
                     std::size_t alignment) noexcept {
    auto& self = *static_cast<FixedBufferAllocator*>(context);
    if (self.storage_.empty()) {
      return nullptr;
    }
    void* pointer = self.storage_.data() + self.used_;
    auto remaining = self.storage_.size() - self.used_;
    if (!std::align(alignment, bytes, pointer, remaining)) {
      return nullptr;
    }
    self.used_ = self.storage_.size() - remaining + bytes;
    return pointer;
  }
  static bool Resize(void* context, void* pointer, std::size_t old_size,
                     std::size_t, std::size_t new_size) noexcept {
    auto& self = *static_cast<FixedBufferAllocator*>(context);
    if (static_cast<std::byte*>(pointer) + old_size !=
        self.storage_.data() + self.used_) {
      return new_size <= old_size;
    }
    if (new_size > old_size &&
        new_size - old_size > self.storage_.size() - self.used_) {
      return false;
    }
    self.used_ = self.used_ - old_size + new_size;
    return true;
  }
  static void* Remap(void* context, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    return Resize(context, pointer, old_size, alignment, new_size) ? pointer
                                                                   : nullptr;
  }
  static void Free(void* context, void* pointer, std::size_t bytes,
                   std::size_t) noexcept {
    auto& self = *static_cast<FixedBufferAllocator*>(context);
    if (static_cast<std::byte*>(pointer) + bytes ==
        self.storage_.data() + self.used_) {
      self.used_ -= bytes;
    }
  }
  static std::size_t Available(const void* context) {
    const auto& self = *static_cast<const FixedBufferAllocator*>(context);
    return self.Capacity() - self.Used();
  }
  static constexpr Allocator::VTable kVTable{Alloc, Resize, Remap, Free,
                                             Available};
  std::span<std::byte> storage_;
  std::size_t used_ = 0;
  // Never reused, including across Reset; stale/copied tokens cannot rewind.
  std::size_t next_checkpoint_ = 0, active_checkpoint_ = 0;
};

enum class ArenaReset : std::uint8_t { kRetainCapacity, kFreeAll };
// Growable single-threaded arena. Metadata lives in child allocations. Use a
// FixedBufferAllocator for preflighted hot paths which must never grow.
class ArenaAllocator {
 public:
  explicit ArenaAllocator(Allocator child,
                          std::size_t block_size = 4096) noexcept
      : child_(child), block_size_(block_size) {}
  ArenaAllocator(const ArenaAllocator&) = delete;
  ArenaAllocator& operator=(const ArenaAllocator&) = delete;
  ~ArenaAllocator() {
    Reset(ArenaReset::kFreeAll);
  }
  Allocator GetAllocator() noexcept {
    return {this, kVTable};
  }
  // Includes metadata and padding. Charge backing once, not again as
  // suballocations.
  std::size_t Capacity() const noexcept {
    return capacity_;
  }
  std::size_t PeakCapacity() const noexcept {
    return peak_capacity_;
  }
  bool Overlaps(std::span<const std::byte> memory) const noexcept {
    if (memory.empty()) {
      return false;
    }
    const std::less<> less;
    for (const auto* block = head_; block; block = block->next) {
      const auto* begin = reinterpret_cast<const std::byte*>(block);
      if (less(memory.data(), begin + block->bytes) &&
          less(begin, memory.data() + memory.size())) {
        return true;
      }
    }
    return false;
  }
  std::size_t Used() const noexcept {
    std::size_t total = 0;
    for (auto* block = head_; block; block = block->next) {
      total += block->buffer.Used();
    }
    return total;
  }
  // Same lifetime precondition as FixedBufferAllocator::Reset. Individual frees
  // are optional for raw allocations whose users have already ended.
  void Reset(ArenaReset mode = ArenaReset::kRetainCapacity) noexcept {
    if (mode == ArenaReset::kRetainCapacity) {
      for (auto* block = head_; block; block = block->next) {
        block->buffer.Reset();
      }
    } else {
      while (head_) {
        auto* block = head_;
        head_ = block->next;
        const auto bytes = block->bytes;
        std::destroy_at(block);
        child_.FreeBytes({reinterpret_cast<std::byte*>(block), bytes},
                         alignof(Block));
      }
      capacity_ = 0;
    }
    current_ = head_;
  }

 private:
  struct Block {
    Block* next;
    std::size_t bytes;
    FixedBufferAllocator buffer;
    Block(Block* next_block, std::size_t size,
          std::span<std::byte> storage) noexcept
        : next(next_block), bytes(size), buffer(storage) {}
  };
  static void* Alloc(void* context, std::size_t bytes,
                     std::size_t alignment) noexcept {
    auto& self = *static_cast<ArenaAllocator*>(context);
    for (auto* block = self.current_; block; block = block->next) {
      auto result = block->buffer.GetAllocator().AllocBytes(bytes, alignment);
      if (result) {
        self.current_ = block;
        return result.Value().data();
      }
    }
    if (alignment - 1 > kMaxAllocation - sizeof(Block) ||
        bytes > kMaxAllocation - sizeof(Block) - (alignment - 1)) {
      return nullptr;
    }
    const auto required = sizeof(Block) + alignment - 1 + bytes;
    const auto block_bytes = std::max(required, self.block_size_);
    if (block_bytes > kMaxAllocation - self.capacity_) {
      return nullptr;
    }
    auto result = self.child_.AllocBytes(block_bytes, alignof(Block));
    if (!result) {
      return nullptr;
    }
    auto memory = result.Value();
    auto* block =
        std::construct_at(reinterpret_cast<Block*>(memory.data()), self.head_,
                          block_bytes, memory.subspan(sizeof(Block)));
    self.head_ = self.current_ = block;
    self.capacity_ += block_bytes;
    self.peak_capacity_ = std::max(self.peak_capacity_, self.capacity_);
    return block->buffer.GetAllocator()
        .AllocBytes(bytes, alignment)
        .Value()
        .data();
  }
  static Block* Find(ArenaAllocator& self, void* pointer) noexcept {
    const std::less<> less;
    for (auto* block = self.head_; block; block = block->next) {
      const auto* begin = reinterpret_cast<std::byte*>(block) + sizeof(Block);
      const auto* end = reinterpret_cast<std::byte*>(block) + block->bytes;
      if (!less(pointer, begin) && less(pointer, end)) {
        return block;
      }
    }
    assert(false && "allocation does not belong to this arena");
    return nullptr;
  }
  static bool Resize(void* context, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    auto& self = *static_cast<ArenaAllocator*>(context);
    std::span memory{static_cast<std::byte*>(pointer), old_size};
    return Find(self, pointer)
        ->buffer.GetAllocator()
        .ResizeBytes(memory, new_size, alignment);
  }
  static void* Remap(void* context, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    return Resize(context, pointer, old_size, alignment, new_size) ? pointer
                                                                   : nullptr;
  }
  static void Free(void* context, void* pointer, std::size_t bytes,
                   std::size_t alignment) noexcept {
    auto& self = *static_cast<ArenaAllocator*>(context);
    Find(self, pointer)
        ->buffer.GetAllocator()
        .FreeBytes({static_cast<std::byte*>(pointer), bytes}, alignment);
  }
  static constexpr Allocator::VTable kVTable{Alloc, Resize, Remap, Free};
  Allocator child_;
  std::size_t block_size_;
  Block* head_ = nullptr;
  Block* current_ = nullptr;
  std::size_t capacity_ = 0, peak_capacity_ = 0;
};

template <AllocatorElement T>
class Buffer {
 public:
  Buffer() noexcept = default;
  ~Buffer() {
    Release();
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept
      : allocator_(other.allocator_),
        memory_(std::exchange(other.memory_, {})),
        alignment_(other.alignment_) {
    other.allocator_.reset();
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      Release();
      allocator_ = other.allocator_;
      memory_ = std::exchange(other.memory_, {});
      alignment_ = other.alignment_;
      other.allocator_.reset();
    }
    return *this;
  }
  [[nodiscard]] static MemoryResult<Buffer> Create(
      Allocator allocator, std::size_t count,
      std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) noexcept {
    auto result = allocator.Alloc<T>(count, alignment, location);
    if (!result) {
      return MemoryResult<Buffer>{result.Error()};
    }
    return MemoryResult<Buffer>{Buffer(allocator, result.Value(), alignment)};
  }
  // Only first touch is parallel. The allocator is called once on the caller.
  // kOverwrite leaves numerical initialization to the producer.
  template <BufferInitialization init = BufferInitialization::kValue>
  [[nodiscard]] static MemoryResult<Buffer> CreateParallel(
      Allocator allocator, std::size_t count, int workers,
      std::source_location location =
          std::source_location::current()) noexcept {
    auto result = allocator.AllocInitialized<T, init>(count, kDefaultAlignment,
                                                      location, workers);
    if (!result) {
      return MemoryResult<Buffer>{result.Error()};
    }
    return MemoryResult<Buffer>{
        Buffer(allocator, result.Value(), kDefaultAlignment)};
  }
  [[nodiscard]] static MemoryResult<Buffer> CreateForOverwrite(
      Allocator allocator, std::size_t count,
      std::size_t alignment = kDefaultAlignment,
      std::source_location location =
          std::source_location::current()) noexcept {
    auto result = allocator.AllocForOverwrite<T>(count, alignment, location);
    if (!result) {
      return MemoryResult<Buffer>{result.Error()};
    }
    return MemoryResult<Buffer>{Buffer(allocator, result.Value(), alignment)};
  }
  [[nodiscard]] MemoryResult<Buffer> Clone(
      Allocator destination,
      std::source_location location =
          std::source_location::current()) const noexcept {
    if constexpr (std::is_nothrow_copy_constructible_v<T>) {
      auto raw = destination.AllocBytes(Bytes(), alignment_, location);
      if (!raw) {
        return MemoryResult<Buffer>{raw.Error()};
      }
      auto* pointer = reinterpret_cast<T*>(raw.Value().data());
      if (!memory_.empty()) {
        std::uninitialized_copy_n(Data(), Size(), pointer);
      }
      return MemoryResult<Buffer>{
          Buffer(destination, {pointer, Size()}, alignment_)};
    } else {
      auto result = Create(destination, Size(), alignment_, location);
      if (result && !memory_.empty()) {
        std::copy_n(Data(), Size(), result.Value().Data());
      }
      return result;
    }
  }
  T* Data() noexcept {
    return memory_.data();
  }
  const T* Data() const noexcept {
    return memory_.data();
  }
  std::span<T> Span() noexcept {
    return memory_;
  }
  std::span<const T> Span() const noexcept {
    return memory_;
  }
  std::size_t Size() const noexcept {
    return memory_.size();
  }
  std::size_t Bytes() const noexcept {
    return memory_.size_bytes();
  }
  std::size_t Alignment() const noexcept {
    return alignment_;
  }

 private:
  Buffer(Allocator allocator, std::span<T> memory,
         std::size_t alignment) noexcept
      : allocator_(allocator),
        memory_(memory),
        alignment_(std::max(alignment, alignof(T))) {}
  void Release() noexcept {
    if (allocator_) {
      allocator_->Free(memory_, alignment_);
    }
  }
  std::optional<Allocator> allocator_;
  std::span<T> memory_;
  std::size_t alignment_ = std::max(kDefaultAlignment, alignof(T));
};

// Only this PMR interoperability boundary translates failure into an exception.
// The adapter and backend must both outlive their PMR containers.
class PmrResource final : public std::pmr::memory_resource {
 public:
  explicit PmrResource(Allocator allocator) noexcept : allocator_(allocator) {}
  PmrResource(const PmrResource&) = delete;
  PmrResource& operator=(const PmrResource&) = delete;
  ~PmrResource() override = default;

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    auto result =
        allocator_.AllocBytes(std::max(bytes, std::size_t{1}), alignment);
    if (!result) {
      throw std::bad_alloc{};
    }
    return result.Value().data();
  }
  void do_deallocate(void* pointer, std::size_t bytes,
                     std::size_t alignment) override {
    allocator_.FreeBytes(
        {static_cast<std::byte*>(pointer), std::max(bytes, std::size_t{1})},
        alignment);
  }
  bool do_is_equal(
      const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }
  Allocator allocator_;
};

}  // namespace autoqc
#endif  // AUTOQC_ALLOCATOR_HPP
