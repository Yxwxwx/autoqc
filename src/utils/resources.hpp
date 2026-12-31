#ifndef AUTOQC_RESOURCES_HPP
#define AUTOQC_RESOURCES_HPP

#include <algorithm>
#include <atomic>
#include <cassert>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"  // IWYU pragma: export

namespace autoqc {

class DefaultResources;

// Intrusive lease: the process registry borrows, and the last lease releases
// the resource. Its bootstrap is one explicitly sized allocation.
class DefaultResourceLease {
 public:
  DefaultResourceLease() noexcept = default;
  DefaultResourceLease(const DefaultResourceLease& other) noexcept;
  DefaultResourceLease& operator=(const DefaultResourceLease& other) noexcept;
  DefaultResourceLease(DefaultResourceLease&& other) noexcept;
  DefaultResourceLease& operator=(DefaultResourceLease&& other) noexcept;
  ~DefaultResourceLease();
  DefaultResources* operator->() const noexcept {
    return resource_;
  }
  explicit operator bool() const noexcept {
    return resource_ != nullptr;
  }
  friend bool operator==(const DefaultResourceLease&,
                         const DefaultResourceLease&) = default;

 private:
  friend DefaultResourceLease AcquireDefaultResources();
  explicit DefaultResourceLease(DefaultResources* resource)
      : resource_(resource) {}
  void Release() noexcept;
  DefaultResources* resource_ = nullptr;
};

// STL control-block adapter, not a pool. The lease protects origin through
// deallocation, including after the managed object's destructor.
template <class T, class Lease = DefaultResourceLease>
class ResourceAllocator {
 public:
  // The standard allocator_traits contract requires this spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  using value_type = T;
  explicit ResourceAllocator(Allocator origin, Lease lease = {})
      : origin_(origin), lease_(std::move(lease)) {}
  template <class U>
  explicit ResourceAllocator(const ResourceAllocator<U, Lease>& other) noexcept
      : origin_(other.origin_), lease_(other.lease_) {}
  // NOLINTNEXTLINE(readability-identifier-naming)
  T* allocate(std::size_t count) {
    const auto bytes = CheckedBytes(count, sizeof(T));
    if (!bytes) {
      throw std::bad_alloc{};
    }
    auto memory = origin_.AllocBytes(bytes.Value(), alignof(T));
    if (!memory) {
      throw std::bad_alloc{};
    }
    return reinterpret_cast<T*>(memory.Value().data());
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  void deallocate(T* data, std::size_t count) noexcept {
    origin_.FreeBytes({reinterpret_cast<std::byte*>(data), count * sizeof(T)},
                      alignof(T));
  }
  template <class U>
  bool operator==(const ResourceAllocator<U, Lease>& other) const noexcept {
    return origin_ == other.origin_ && lease_ == other.lease_;
  }

 private:
  template <class, class>
  friend class ResourceAllocator;
  Allocator origin_;
  Lease lease_;
};

class ResourceRegistryLock {
 public:
  // BasicLockable spelling; this only protects short lease/registry updates.
  // NOLINTNEXTLINE(readability-identifier-naming)
  void lock() noexcept {
    while (flag_.test_and_set(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  void unlock() noexcept {
    flag_.clear(std::memory_order_release);
  }

 private:
  std::atomic_flag flag_;
};

// Admission for immutable storage outside this allocator (e.g. compiled data).
// Provisional users share one charge. Commit retains it until this owner dies;
// releasing a guard never claims to unmap executable/static pages.
class SharedMemoryReservations {
  struct Entry {
    Entry(const void* key, BudgetAllocator<true>::Reservation memory)
        : identity(key), capacity(std::move(memory)) {}
    const void* identity;
    BudgetAllocator<true>::Reservation capacity;
    std::size_t users = 1;
    bool committed = false;
  };

 public:
  // The registry and its budget must outlive every guard.
  class Reservation {
   public:
    Reservation() = default;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), entry_(other.entry_) {}
    Reservation& operator=(Reservation&& other) noexcept {
      if (this != &other) {
        Reset();
        owner_ = std::exchange(other.owner_, nullptr);
        entry_ = other.entry_;
      }
      return *this;
    }
    ~Reservation() {
      Reset();
    }
    std::size_t Bytes() const noexcept {
      return owner_ ? entry_->capacity.Bytes() : 0;
    }
    void Commit() const noexcept {
      if (owner_) {
        const std::lock_guard guard(owner_->mutex_);
        entry_->committed = true;
      }
    }
    void Reset() noexcept {
      if (owner_) {
        const std::lock_guard guard(owner_->mutex_);
        assert(entry_->users > 0);
        if (--entry_->users == 0 && !entry_->committed) {
          owner_->bytes_ -= entry_->capacity.Bytes();
          for (auto at = owner_->entries_.begin(); at != owner_->entries_.end();
               ++at) {
            if (&*at == entry_) {
              owner_->entries_.erase(at);
              break;
            }
          }
        }
        owner_ = nullptr;
      }
    }

   private:
    friend class SharedMemoryReservations;
    Reservation(SharedMemoryReservations* owner, Entry* entry) noexcept
        : owner_(owner), entry_(entry) {}
    SharedMemoryReservations* owner_ = nullptr;
    Entry* entry_ = nullptr;
  };

  explicit SharedMemoryReservations(BudgetAllocator<true>& budget) noexcept
      : budget_(budget),
        metadata_(budget.GetAllocator()),
        entries_(&metadata_) {}
  SharedMemoryReservations(const SharedMemoryReservations&) = delete;
  SharedMemoryReservations& operator=(const SharedMemoryReservations&) = delete;
  ~SharedMemoryReservations() {
#ifndef NDEBUG
    for (const auto& entry : entries_) {
      assert(entry.users == 0);
    }
#endif
  }
  Reservation Reserve(const void* identity, std::size_t bytes) {
    ArrayRequire(bytes <= kMaxAllocation, ArrayErrorCode::kOverflow);
    ArrayRequire(identity != nullptr || bytes == 0, ArrayErrorCode::kLayout);
    const std::lock_guard guard(mutex_);
    for (auto& entry : entries_) {
      if (entry.identity == identity) {
        ArrayRequire(entry.capacity.Bytes() == bytes, ArrayErrorCode::kLayout);
        ArrayRequire(entry.users < std::numeric_limits<std::size_t>::max(),
                     ArrayErrorCode::kOverflow);
        ++entry.users;
        return Reservation(this, &entry);
      }
    }
    if (bytes == 0) {
      return {};
    }
    ArrayRequire(bytes <= kMaxAllocation - bytes_, ArrayErrorCode::kOverflow);
    auto memory = budget_.ReserveBytes(bytes);
    ArrayRequire(static_cast<bool>(memory), ArrayErrorCode::kWorkspace);
    // If metadata allocation fails, the provisional capacity rolls back too.
    entries_.emplace_front(identity, std::move(memory).Value());
    bytes_ += bytes;
    return Reservation(this, &entries_.front());
  }
  std::size_t Bytes() const noexcept {
    const std::lock_guard guard(mutex_);
    return bytes_;
  }

 private:
  BudgetAllocator<true>& budget_;
  PmrResource metadata_;
  std::pmr::list<Entry> entries_;
  mutable ResourceRegistryLock mutex_;
  std::size_t bytes_ = 0;
};

// Compiled tables share admission with their owner; guards do not own its
// lifetime. Providers without tables leave the existing resource path intact.
template <class Program, class Owner>
auto ReserveProgramBytes(const std::shared_ptr<const Owner>& owner) {
  if constexpr (requires { Program::StaticBytes(); }) {
    static_assert(requires { Program::StaticIdentity(); });
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    return owner->ReserveProgramBytes(Program::StaticIdentity(),
                                      Program::StaticBytes());
  } else {
    return std::pair<SharedMemoryReservations::Reservation,
                     SharedMemoryReservations::Reservation>{};
  }
}

// Automatic facade resources. Kernels still receive explicit allocator and
// workspace values; acquiring a lease does not initialize MPI or OpenMP.
class DefaultResources {
 public:
  DefaultResources(const DefaultResources&) = delete;
  DefaultResources& operator=(const DefaultResources&) = delete;
  ~DefaultResources() = default;
  Allocator GetAllocator() {
    return budget_.GetAllocator();
  }
  MemoryStats Stats() const;
  std::size_t AvailableBytes() const {
    return budget_.AvailableBytes();
  }
  // A rank ceiling also covers earlier allocations and external reservations.
  std::size_t AvailableBytes(std::size_t ceiling) const {
    const auto used = Limit() - AvailableBytes();
    const auto limit = std::min(ceiling, Limit());
    return limit - std::min(used, limit);
  }
  auto ReserveBytes(std::size_t bytes) {
    return budget_.ReserveBytes(bytes);
  }
  auto ReserveProgramBytes(const void* identity, std::size_t bytes) {
    return programs_.Reserve(identity, bytes);
  }
  std::size_t ProgramBytes() const noexcept {
    return programs_.Bytes();
  }
  std::size_t Limit() const {
    return limit_;
  }
  int Threads() const {
    return threads_;
  }

 private:
  friend class DefaultResourceLease;
  friend DefaultResourceLease AcquireDefaultResources();
  DefaultResources(std::size_t limit, int threads) noexcept;
  std::size_t references_ = 1, limit_;
  int threads_;
  BudgetAllocator<true> budget_;
  SharedMemoryReservations programs_;
};

// AUTOQC_MEMORY (default 256MiB), AUTOQC_THREADS (default 1) freeze on the
// first successful acquisition. Every live facade shares the process limit.
DefaultResourceLease AcquireDefaultResources();

inline std::size_t DefaultMemoryLimit() {
  const auto* environment = std::getenv("AUTOQC_MEMORY");
  if (!environment) {
    return std::size_t{256} * std::size_t{1024} * 1024;
  }
  const std::string_view text(environment);
  std::size_t count = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), count);
  const std::string_view suffix(end, text.data() + text.size());
  std::size_t scale = 1;
  if (suffix == "KiB") {
    scale = 1024;
  } else if (suffix == "MiB") {
    scale = std::size_t{1024} * 1024;
  } else if (suffix == "GiB") {
    scale = std::size_t{1024} * 1024 * 1024;
  } else if (!suffix.empty() && suffix != "B") {
    throw ArrayError(ArrayErrorCode::kWorkspace);
  }
  if (error != std::errc{} || !count || count > kMaxAllocation / scale) {
    throw ArrayError(ArrayErrorCode::kWorkspace);
  }
  return count * scale;
}

inline int DefaultThreadLimit() {
  const auto* environment = std::getenv("AUTOQC_THREADS");
  if (!environment) {
    return 1;
  }
  const std::string_view text(environment);
  int threads = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), threads);
  ArrayRequire(
      error == std::errc{} && end == text.data() + text.size() && threads > 0,
      ArrayErrorCode::kThread);
  return threads;
}

inline DefaultResources::DefaultResources(std::size_t limit,
                                          int threads) noexcept
    : limit_(limit),
      threads_(threads),
      budget_(SystemAllocator(), limit - sizeof(DefaultResources)),
      programs_(budget_) {}

inline MemoryStats DefaultResources::Stats() const {
  auto stats = budget_.Stats();
  stats.live_bytes += sizeof(DefaultResources);
  stats.peak_bytes += sizeof(DefaultResources);
  ++stats.live_allocations;
  ++stats.allocations;
  return stats;
}

struct DefaultRegistry {
  ResourceRegistryLock mutex;
  DefaultResources* resource = nullptr;
  std::optional<std::pair<std::size_t, int>> config;
};
// No static destructor owns resources or tears down registry synchronization.
static_assert(std::is_trivially_destructible_v<DefaultRegistry>);
inline DefaultRegistry& DefaultResourceRegistry() {
  static DefaultRegistry registry;
  return registry;
}

inline DefaultResourceLease::DefaultResourceLease(
    const DefaultResourceLease& other) noexcept
    : resource_(other.resource_) {
  if (resource_) {
    const std::lock_guard guard(DefaultResourceRegistry().mutex);
    if (resource_->references_ == std::numeric_limits<std::size_t>::max()) {
      std::terminate();
    }
    ++resource_->references_;
  }
}
inline DefaultResourceLease& DefaultResourceLease::operator=(
    const DefaultResourceLease& other) noexcept {
  if (this != &other) {
    DefaultResourceLease copy(other);
    std::swap(resource_, copy.resource_);
  }
  return *this;
}
inline DefaultResourceLease::DefaultResourceLease(
    DefaultResourceLease&& other) noexcept
    : resource_(std::exchange(other.resource_, nullptr)) {}
inline DefaultResourceLease& DefaultResourceLease::operator=(
    DefaultResourceLease&& other) noexcept {
  if (this != &other) {
    Release();
    resource_ = std::exchange(other.resource_, nullptr);
  }
  return *this;
}
inline DefaultResourceLease::~DefaultResourceLease() {
  Release();
}
inline void DefaultResourceLease::Release() noexcept {
  if (!resource_) {
    return;
  }
  auto& registry = DefaultResourceRegistry();
  const std::lock_guard guard(registry.mutex);
  if (--resource_->references_ == 0) {
    registry.resource = nullptr;
    std::destroy_at(resource_);
    SystemAllocator().FreeBytes(
        {reinterpret_cast<std::byte*>(resource_), sizeof(DefaultResources)},
        alignof(DefaultResources));
  }
  resource_ = nullptr;
}

inline DefaultResourceLease AcquireDefaultResources() {
  auto& registry = DefaultResourceRegistry();
  const std::lock_guard guard(registry.mutex);
  if (registry.resource) {
    if (registry.resource->references_ ==
        std::numeric_limits<std::size_t>::max()) {
      throw std::bad_alloc{};
    }
    ++registry.resource->references_;
  } else {
    const auto settings =
        registry.config ? *registry.config
                        : std::pair{DefaultMemoryLimit(), DefaultThreadLimit()};
    if (settings.first < sizeof(DefaultResources)) {
      throw std::bad_alloc{};
    }
    auto memory = SystemAllocator().AllocBytes(sizeof(DefaultResources),
                                               alignof(DefaultResources));
    if (!memory) {
      throw std::bad_alloc{};
    }
    auto* resource = reinterpret_cast<DefaultResources*>(memory.Value().data());
    // This constructor is noexcept in effect: only value fields and the
    // existing non-allocating BudgetAllocator/mutex are initialized.
    registry.resource =
        ::new (resource) DefaultResources(settings.first, settings.second);
    registry.config = settings;
  }
  return DefaultResourceLease(registry.resource);
}

}  // namespace autoqc
#endif  // AUTOQC_RESOURCES_HPP
