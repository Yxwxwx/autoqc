#include "utils/allocator.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "utils/cast.hpp"
#include "utils/resources.hpp"

namespace autoqc {
struct alignas(256) AlignedValue {
  double value;
};

static_assert(AllocatorElement<double>);
static_assert(AllocatorElement<std::complex<double>>);
static_assert(AllocatorElement<AlignedValue>);
static_assert(!AllocatorElement<const double>);
static_assert(!AllocatorElement<std::pmr::string>);
static_assert(!AllocatorElement<double[3]>);
static_assert(!std::is_copy_constructible_v<Buffer<double>>);
static_assert(std::is_nothrow_move_constructible_v<Buffer<double>>);
static_assert(!std::is_move_constructible_v<FixedBufferAllocator>);
static_assert(!std::is_move_constructible_v<ArenaAllocator>);
static_assert(std::is_constructible_v<MemoryResult<int>, int>);
static_assert(std::is_constructible_v<MemoryResult<int>, MemoryError>);
static_assert(!std::is_convertible_v<int, MemoryResult<int>>);
static_assert(!std::is_convertible_v<MemoryError, MemoryResult<int>>);

// A user backend needs no inheritance. These callbacks intentionally provide
// moving remap, which the System backend cannot offer through standard C++.
struct TestBackend {
  bool fail = false;
  bool move = false;
  int calls = 0, frees = 0;
  int fail_at = 0;
  std::size_t last_bytes = 0, last_alignment = 0;
  static void* Alloc(void* state, std::size_t bytes,
                     std::size_t alignment) noexcept {
    auto& self = *static_cast<TestBackend*>(state);
    ++self.calls;
    if (self.fail || self.calls == self.fail_at) {
      return nullptr;
    }
    auto result = SystemAllocator().AllocBytes(bytes, alignment);
    if (!result) {
      return nullptr;
    }
    self.last_bytes = bytes;
    self.last_alignment = alignment;
    return result.Value().data();
  }
  static void Free(void* state, void* pointer, std::size_t bytes,
                   std::size_t alignment) noexcept {
    auto& self = *static_cast<TestBackend*>(state);
    ++self.frees;
    self.last_bytes = bytes;
    self.last_alignment = alignment;
    SystemAllocator().FreeBytes({static_cast<std::byte*>(pointer), bytes},
                                alignment);
  }
  static void* Remap(void* state, void* pointer, std::size_t old_size,
                     std::size_t alignment, std::size_t new_size) noexcept {
    auto& self = *static_cast<TestBackend*>(state);
    if (!self.move) {
      return nullptr;
    }
    auto* result = Alloc(state, new_size, alignment);
    if (result) {
      std::memcpy(result, pointer, std::min(old_size, new_size));
      Free(state, pointer, old_size, alignment);
    }
    return result;
  }
  Allocator GetAllocator() noexcept {
    return {this, kVTable};
  }
  static constexpr Allocator::VTable kVTable{
      Alloc,
      [](void*, void*, std::size_t, std::size_t, std::size_t) noexcept {
        return false;
      },
      Remap, Free};
};

TEST(Allocator, AlignmentZeroAndOverAlignedElements) {
  auto allocator = SystemAllocator();
  for (std::size_t alignment : {1, 8, 64, 256, 4096}) {
    for (std::size_t bytes : {0, 1, 17, 4096}) {
      auto result = allocator.AllocBytes(bytes, alignment);
      ASSERT_TRUE(result);
      EXPECT_EQ(result.Value().size(), bytes);
      if (bytes) {
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(result.Value().data()) % alignment,
            0);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(result.Value().data()) % 64,
                  0);
      } else {
        EXPECT_EQ(result.Value().data(), nullptr);
      }
      allocator.FreeBytes(result.Value(), alignment);
    }
  }
  // Large, non-page-sized requests retain their original bounds and alignment.
  constexpr auto kBytes = (64UZ << 20) + 13;
  auto large = allocator.AllocBytes(kBytes, 4096);
  ASSERT_TRUE(large);
  EXPECT_EQ(large.Value().size(), kBytes);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(large.Value().data()) % 4096, 0UZ);
  large.Value().back() = std::byte{1};
  EXPECT_EQ(large.Value().back(), std::byte{1});
  allocator.FreeBytes(large.Value(), 4096);
  TestBackend state;
  {
    auto result = Buffer<AlignedValue>::Create(state.GetAllocator(), 2, 8);
    ASSERT_TRUE(result);
    EXPECT_EQ(result.Value().Alignment(), 256);
    EXPECT_EQ(result.Value().Span()[0].value, 0);
  }
  EXPECT_EQ(state.last_alignment, 256);
  EXPECT_EQ(state.last_bytes, 512);
}

TEST(Allocator, ReallocFailureKeepsOldDataAndSuccessPreservesPrefix) {
  TestBackend state;
  auto allocator = state.GetAllocator();
  auto first = allocator.Alloc<std::complex<double>>(2);
  ASSERT_TRUE(first);
  first.Value()[1] = {3, -4};
  state.fail = true;
  auto failed = allocator.Realloc(first.Value(), 8);
  ASSERT_FALSE(failed);
  EXPECT_EQ(first.Value()[1], std::complex<double>(3, -4));
  EXPECT_EQ(state.frees, 0);
  auto invalid = allocator.Realloc(first.Value(), 8, 3);
  EXPECT_FALSE(invalid);
  state.fail = false;
  auto grown = allocator.Realloc(first.Value(), 8);
  ASSERT_TRUE(grown);
  EXPECT_EQ(grown.Value()[1], std::complex<double>(3, -4));
  EXPECT_EQ(grown.Value()[7], std::complex<double>());
  EXPECT_EQ(state.frees, 1);
  auto empty = allocator.Realloc(grown.Value(), 0);
  ASSERT_TRUE(empty);
  EXPECT_TRUE(empty.Value().empty());
  EXPECT_EQ(state.frees, 2);
}

TEST(Allocator, ComplexOverwriteRetainsOwnershipAndValueDefault) {
  using T = std::complex<double>;
  TestBackend state;
  {
    auto values = Buffer<T>::CreateParallel<BufferInitialization::kOverwrite>(
        state.GetAllocator(), 17, 2);
    ASSERT_TRUE(values);
    for (auto i = 0UZ; i < 17; ++i) {
      values.Value().Span()[i] = {as<double>(i), -1.};
    }
    EXPECT_EQ(values.Value().Span().back(), T(16., -1.));
    auto initialized = Buffer<T>::CreateParallel(state.GetAllocator(), 17, 2);
    ASSERT_TRUE(initialized);
    EXPECT_EQ(initialized.Value().Span().back(), T{});
  }
  EXPECT_EQ(state.calls, 2);
  EXPECT_EQ(state.frees, state.calls);
  state.fail = true;
  EXPECT_FALSE(Buffer<T>::CreateParallel<BufferInitialization::kOverwrite>(
      state.GetAllocator(), 17, 2));
}

TEST(BudgetAllocator, LimitUpstreamFailureAndIndependentCounters) {
  TestBackend state;
  state.fail = true;
  BudgetAllocator budget(state.GetAllocator(), 128),
      other(SystemAllocator(), 128);
  auto allocator = budget.GetAllocator();
  EXPECT_FALSE(allocator.AllocBytes(128));
  EXPECT_EQ(budget.Stats().allocations, 0);
  state.fail = false;
  auto a = allocator.AllocBytes(80);
  ASSERT_TRUE(a);
  auto b = allocator.AllocBytes(48);
  ASSERT_TRUE(b);
  EXPECT_FALSE(allocator.AllocBytes(1));
  EXPECT_EQ(state.calls, 3);
  EXPECT_TRUE(allocator.AllocBytes(0));
  EXPECT_EQ(budget.Stats().live_bytes, 128);
  EXPECT_EQ(budget.Stats().live_allocations, 2);
  EXPECT_EQ(other.Stats().live_bytes, 0);
  allocator.FreeBytes(a.Value());
  allocator.FreeBytes(b.Value());
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  EXPECT_EQ(budget.Stats().peak_bytes, 128);
}

TEST(BudgetAllocator, PlanningThroughBorrowedAllocatorRespectsEachLimit) {
  std::array<std::byte, 256> bytes{};
  FixedBufferAllocator backing(bytes);
  BudgetAllocator<true> parent(backing.GetAllocator(), 512);
  BudgetAllocator method(parent.GetAllocator(), 192);
  const auto view = method.GetAllocator();
  EXPECT_EQ(SystemAllocator().AvailableBytes(), kMaxAllocation);
  EXPECT_EQ(parent.GetAllocator().AvailableBytes(), bytes.size());
  EXPECT_EQ(parent.AvailableBytes(), bytes.size());
  EXPECT_EQ(view.AvailableBytes(), 192U);
  {
    auto reserved = parent.ReserveBytes(400);
    ASSERT_TRUE(reserved);
    EXPECT_EQ(view.AvailableBytes(), 112U);
    auto owned = view.AllocBytes(64, 1);
    ASSERT_TRUE(owned);
    EXPECT_EQ(view.AvailableBytes(), 48U);
    EXPECT_EQ(method.AvailableBytes(), 48U);
    EXPECT_EQ(backing.GetAllocator().AvailableBytes(), 192U);
    view.FreeBytes(owned.Value());
  }
  EXPECT_EQ(view.AvailableBytes(), 192U);
  EXPECT_EQ(parent.Stats().allocations, 1U);
}

TEST(BudgetAllocator, ReservationsShareAdmissionWithoutAllocatingBacking) {
  TestBackend state;
  BudgetAllocator budget(state.GetAllocator(), 128);
  auto allocator = budget.GetAllocator();
  auto data = allocator.AllocBytes(32);
  ASSERT_TRUE(data);
  {
    auto held = budget.ReserveBytes(64);
    ASSERT_TRUE(held);
    EXPECT_EQ(state.calls, 1);
    EXPECT_EQ(budget.ReservedBytes(), 64U);
    EXPECT_EQ(budget.AvailableBytes(), 32U);
    EXPECT_EQ(budget.Stats().live_bytes, 32U);
    EXPECT_EQ(budget.Stats().peak_bytes, 32U);
    EXPECT_FALSE(budget.ReserveBytes(33));
    EXPECT_FALSE(allocator.AllocBytes(33));
    EXPECT_FALSE(allocator.ReallocBytes(data.Value(), 64));
    EXPECT_EQ(state.calls, 1);
    auto second = budget.ReserveBytes(16);
    ASSERT_TRUE(second);
    auto moved = std::move(held.Value());
    EXPECT_EQ(held.Value().Bytes(), 0U);
    moved = std::move(second.Value());
    EXPECT_EQ(budget.ReservedBytes(), 16U);
    EXPECT_EQ(moved.Bytes(), 16U);
    moved.Reset();
    moved.Reset();
    EXPECT_EQ(budget.AvailableBytes(), 96U);
    auto exact = budget.ReserveBytes(96);
    ASSERT_TRUE(exact);
    EXPECT_EQ(budget.AvailableBytes(), 0U);
    EXPECT_TRUE(budget.ReserveBytes(0));
    EXPECT_FALSE(budget.ReserveBytes(1));
  }
  EXPECT_EQ(budget.ReservedBytes(), 0U);
  EXPECT_EQ(budget.Stats().allocations, 1U);
  const auto overflow =
      budget.ReserveBytes(std::numeric_limits<std::size_t>::max());
  ASSERT_FALSE(overflow);
  EXPECT_EQ(overflow.Error().code, MemoryErrorCode::kSizeOverflow);
  allocator.FreeBytes(data.Value());
  EXPECT_EQ(budget.AvailableBytes(), 128U);
}

TEST(ArenaAllocator, GrowthFailureRetainedReuseAndFreeAll) {
  BudgetAllocator backing(SystemAllocator(), 512);
  {
    ArenaAllocator arena(backing.GetAllocator(), 256);
    auto allocator = arena.GetAllocator();
    EXPECT_EQ(backing.Stats().allocations, 0);
    auto a = allocator.AllocBytes(128, 1), b = allocator.AllocBytes(128, 1);
    ASSERT_TRUE(a && b);
    EXPECT_EQ(arena.Capacity(), 512);
    EXPECT_TRUE(arena.Overlaps(a.Value()));
    EXPECT_TRUE(arena.Overlaps(b.Value().last(1)));
    EXPECT_FALSE(arena.Overlaps({}));
    const std::array<std::byte, 8> external{};
    EXPECT_FALSE(arena.Overlaps(external));
    EXPECT_EQ(backing.Stats().live_bytes, 512);
    auto failed = allocator.AllocBytes(512);
    EXPECT_FALSE(failed);
    EXPECT_EQ(backing.Stats().allocations, 2);
    EXPECT_EQ(arena.Capacity(), 512);
    arena.Reset();
    EXPECT_EQ(arena.Used(), 0);
    EXPECT_TRUE(allocator.AllocBytes(128, 1));
    EXPECT_TRUE(allocator.AllocBytes(128, 1));
    EXPECT_EQ(backing.Stats().allocations, 2);
    arena.Reset(ArenaReset::kFreeAll);
    EXPECT_EQ(arena.Capacity(), 0);
    EXPECT_EQ(backing.Stats().live_bytes, 0);
    EXPECT_TRUE(allocator.AllocBytes(128, 1));
  }
  EXPECT_EQ(backing.Stats().live_bytes, 0);
  EXPECT_EQ(backing.Stats().live_allocations, 0);
}

TEST(Buffer, ParallelInitializationUsesOneAllocationAndCoversOddTail) {
  using C = std::complex<double>;
  constexpr auto count = (1UZ << 16) + 1;
  constexpr auto bytes = count * sizeof(C);
  auto storage = Buffer<std::byte>::Create(SystemAllocator(), bytes);
  ASSERT_TRUE(storage);
  std::ranges::fill(storage.Value().Span(), std::byte{0xa5});
  FixedBufferAllocator fixed(storage.Value().Span());
  BudgetAllocator budget(fixed.GetAllocator(), bytes);
  {
    auto data = Buffer<C>::CreateParallel(budget.GetAllocator(), count, 2);
    ASSERT_TRUE(data);
    EXPECT_EQ(data.Value().Size(), count);
    EXPECT_TRUE(
        std::ranges::all_of(data.Value().Span(), [](C z) { return z == C{}; }));
    EXPECT_EQ(budget.Stats().allocations, 1U);
    EXPECT_EQ(budget.Stats().live_bytes, bytes);
    EXPECT_FALSE(Buffer<C>::CreateParallel(budget.GetAllocator(), 1, 2));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(Buffer, MoveCloneEmptyAndFailurePreserveOwnership) {
  BudgetAllocator first(SystemAllocator(), 1024),
      second(SystemAllocator(), 1024), deny(SystemAllocator(), 0);
  {
    auto a = Buffer<double>::Create(first.GetAllocator(), 4);
    ASSERT_TRUE(a);
    a.Value().Span()[1] = 7.25;
    auto* original = a.Value().Data();
    auto b = Buffer<double>::Create(second.GetAllocator(), 2);
    ASSERT_TRUE(b);
    b.Value() = std::move(a.Value());
    EXPECT_EQ(a.Value().Data(), nullptr);
    EXPECT_EQ(b.Value().Data(), original);
    EXPECT_EQ(second.Stats().live_bytes, 0);
    auto* self = &b.Value();
    b.Value() = std::move(*self);
    EXPECT_EQ(b.Value().Data(), original);
    auto failed = b.Value().Clone(deny.GetAllocator());
    EXPECT_FALSE(failed);
    auto clone = b.Value().Clone(second.GetAllocator());
    ASSERT_TRUE(clone);
    clone.Value().Span()[1] = 9;
    EXPECT_EQ(b.Value().Span()[1], 7.25);
    auto empty = Buffer<double>::Create(deny.GetAllocator(), 0);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty.Value().Span().empty());
    EXPECT_EQ(deny.Stats().allocations, 0);
  }
  EXPECT_EQ(first.Stats().live_bytes, 0);
  EXPECT_EQ(second.Stats().live_bytes, 0);
}

TEST(SharedMemoryReservations, OneChargeRollbackMoveAndPersistentCommit) {
  static const std::array<int, 2> kIdentities{};
  BudgetAllocator<true> budget(SystemAllocator(), 8192);
  {
    SharedMemoryReservations memory(budget);
    auto first = memory.Reserve(&kIdentities[0], 64);
    const auto allocations = budget.Stats().allocations;
    auto same = memory.Reserve(&kIdentities[0], 64);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_EQ(memory.Bytes(), 64U);
    EXPECT_EQ(budget.ReservedBytes(), 64U);
    EXPECT_THROW(memory.Reserve(&kIdentities[0], 65), ArrayError);
    EXPECT_THROW(memory.Reserve(&kIdentities[0], 0), ArrayError);
    EXPECT_THROW(memory.Reserve(nullptr, 1), ArrayError);
    EXPECT_THROW(memory.Reserve(&kIdentities[1],
                                std::numeric_limits<std::size_t>::max()),
                 ArrayError);
    auto moved = std::move(same);
    EXPECT_EQ(moved.Bytes(), 64U);
    // A moved-from reservation explicitly guarantees an empty, queryable guard.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_EQ(same.Bytes(), 0U);
    first.Reset();
    EXPECT_EQ(memory.Bytes(), 64U);
    moved.Reset();
    EXPECT_EQ(memory.Bytes(), 0U);
    EXPECT_EQ(budget.ReservedBytes(), 0U);
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    auto retained = memory.Reserve(&kIdentities[1], 128);
    retained.Commit();
    retained.Reset();
    EXPECT_EQ(memory.Bytes(), 128U);
    const auto committed_allocations = budget.Stats().allocations;
    {
      auto reuse = memory.Reserve(&kIdentities[1], 128);
      EXPECT_EQ(budget.Stats().allocations, committed_allocations);
      auto pending = memory.Reserve(&kIdentities[0], 64);
      reuse = std::move(pending);
      EXPECT_EQ(memory.Bytes(), 192U);
    }
    EXPECT_EQ(memory.Bytes(), 128U);
    EXPECT_EQ(budget.ReservedBytes(), 128U);
    EXPECT_EQ(memory.Reserve(nullptr, 0).Bytes(), 0U);
  }
  EXPECT_EQ(budget.ReservedBytes(), 0U);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_EQ(budget.AvailableBytes(), budget.Limit());
}

TEST(SharedMemoryReservations, CapacityAndMetadataFailureCanRetry) {
  static const int kIdentity = 0;
  TestBackend origin;
  BudgetAllocator<true> budget(origin.GetAllocator(), 8192);
  SharedMemoryReservations memory(budget);
  origin.fail = true;
  EXPECT_THROW(memory.Reserve(&kIdentity, 256), std::bad_alloc);
  EXPECT_EQ(memory.Bytes(), 0U);
  EXPECT_EQ(budget.ReservedBytes(), 0U);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  origin.fail = false;
  {
    auto accepted = memory.Reserve(&kIdentity, 256);
    const auto live = budget.Stats().live_bytes;
    EXPECT_THROW(memory.Reserve(&origin, budget.Limit()), ArrayError);
    EXPECT_EQ(memory.Bytes(), 256U);
    EXPECT_EQ(budget.Stats().live_bytes, live);
  }
  EXPECT_EQ(memory.Bytes(), 0U);
  EXPECT_EQ(budget.ReservedBytes(), 0U);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_EQ(origin.frees, 1);
}

TEST(PmrResource, NestedContainersExplicitCopyWithoutDefaultResource) {
  BudgetAllocator backing(SystemAllocator(), 8192),
      persistent(SystemAllocator(), 8192);
  auto storage = Buffer<std::byte>::Create(backing.GetAllocator(), 8192);
  ASSERT_TRUE(storage);
  FixedBufferAllocator fixed(storage.Value().Span());
  PmrResource scratch(fixed.GetAllocator()),
      destination(persistent.GetAllocator());
  bool correct = true;
  struct Restore {
    explicit Restore(std::pmr::memory_resource* previous)
        : previous_(previous) {}
    Restore(const Restore&) = delete;
    Restore& operator=(const Restore&) = delete;
    ~Restore() {
      std::pmr::set_default_resource(previous_);
    }

   private:
    std::pmr::memory_resource* previous_;
  };
  {
    Restore restore{
        std::pmr::set_default_resource(std::pmr::null_memory_resource())};
    for (int i = 0; i < 32; ++i) {
      {
        std::pmr::vector<std::pmr::string> labels(&scratch);
        labels.emplace_back(128, 'a');
        labels.emplace_back(128, 'b');
        std::pmr::vector<std::pmr::string> copy(labels, &destination);
        correct &= labels[0].get_allocator().resource() == &scratch &&
                   copy[0].get_allocator().resource() == &destination &&
                   copy == labels;
      }
      fixed.Reset();
    }
  }
  EXPECT_TRUE(correct);
  EXPECT_EQ(backing.Stats().allocations, 1);
  EXPECT_EQ(persistent.Stats().live_bytes, 0);
}
}  // namespace autoqc
