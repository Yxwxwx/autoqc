#include "utils/resources.hpp"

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

namespace autoqc {

static std::size_t MemoryLimit() {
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

static int ThreadLimit() {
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

DefaultResources::DefaultResources(std::size_t limit, int threads) noexcept
    : limit_(limit),
      threads_(threads),
      budget_(SystemAllocator(), limit - sizeof(DefaultResources)) {}

MemoryStats DefaultResources::Stats() const {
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
static DefaultRegistry& Registry() {
  static DefaultRegistry registry;
  return registry;
}

DefaultResourceLease::DefaultResourceLease(
    const DefaultResourceLease& other) noexcept
    : resource_(other.resource_) {
  if (resource_) {
    const std::lock_guard guard(Registry().mutex);
    if (resource_->references_ == std::numeric_limits<std::size_t>::max()) {
      std::terminate();
    }
    ++resource_->references_;
  }
}
DefaultResourceLease& DefaultResourceLease::operator=(
    const DefaultResourceLease& other) noexcept {
  if (this != &other) {
    DefaultResourceLease copy(other);
    std::swap(resource_, copy.resource_);
  }
  return *this;
}
DefaultResourceLease::DefaultResourceLease(
    DefaultResourceLease&& other) noexcept
    : resource_(std::exchange(other.resource_, nullptr)) {}
DefaultResourceLease& DefaultResourceLease::operator=(
    DefaultResourceLease&& other) noexcept {
  if (this != &other) {
    Release();
    resource_ = std::exchange(other.resource_, nullptr);
  }
  return *this;
}
DefaultResourceLease::~DefaultResourceLease() {
  Release();
}
void DefaultResourceLease::Release() noexcept {
  if (!resource_) {
    return;
  }
  auto& registry = Registry();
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

DefaultResourceLease AcquireDefaultResources() {
  auto& registry = Registry();
  const std::lock_guard guard(registry.mutex);
  if (registry.resource) {
    if (registry.resource->references_ ==
        std::numeric_limits<std::size_t>::max()) {
      throw std::bad_alloc{};
    }
    ++registry.resource->references_;
  } else {
    const auto settings = registry.config
                              ? *registry.config
                              : std::pair{MemoryLimit(), ThreadLimit()};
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
