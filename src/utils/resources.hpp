#ifndef AUTOQC_RESOURCES_HPP
#define AUTOQC_RESOURCES_HPP

#include <cstddef>
#include <new>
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
template <class T>
class ResourceAllocator {
 public:
  // The standard allocator_traits contract requires this spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  using value_type = T;
  explicit ResourceAllocator(Allocator origin, DefaultResourceLease lease = {})
      : origin_(origin), lease_(std::move(lease)) {}
  template <class U>
  explicit ResourceAllocator(const ResourceAllocator<U>& other) noexcept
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
  bool operator==(const ResourceAllocator<U>& other) const noexcept {
    return origin_ == other.origin_ && lease_ == other.lease_;
  }

 private:
  template <class>
  friend class ResourceAllocator;
  Allocator origin_;
  DefaultResourceLease lease_;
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

}  // namespace autoqc
#endif
