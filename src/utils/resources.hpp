#ifndef AUTOQC_RESOURCES_HPP
#define AUTOQC_RESOURCES_HPP

#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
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
  auto ReserveBytes(std::size_t bytes) {
    return budget_.ReserveBytes(bytes);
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
      budget_(SystemAllocator(), limit - sizeof(DefaultResources)) {}

inline MemoryStats DefaultResources::Stats() const {
  auto stats = budget_.Stats();
  stats.live_bytes += sizeof(DefaultResources);
  stats.peak_bytes += sizeof(DefaultResources);
  ++stats.live_allocations;
  ++stats.allocations;
  return stats;
}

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
