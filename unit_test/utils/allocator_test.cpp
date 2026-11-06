#include "utils/allocator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <new>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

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

TEST(Allocator, HandleCopySharesBackendAndExplicitFree) {
  TestBackend state;
  auto original = state.GetAllocator();
  auto copy = original;
  EXPECT_EQ(original, copy);
  auto result = copy.Alloc<double>(8);
  ASSERT_TRUE(result);
  EXPECT_EQ(state.calls, 1);
  EXPECT_EQ(result.Value()[3], 0.0);
  original.Free(result.Value());
  EXPECT_EQ(state.frees, 1);
  EXPECT_EQ(state.last_bytes, 64);
}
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
TEST(Allocator, ErrorsAreValuesAndKeepCallerLocation) {
  TestBackend state;
  state.fail = true;
  auto allocator = state.GetAllocator();
  const auto where = std::source_location::current();
  auto failed = allocator.Alloc<double>(4, 128, where);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.Error().code, MemoryErrorCode::kOutOfMemory);
  EXPECT_EQ(failed.Error().bytes, 32);
  EXPECT_EQ(failed.Error().alignment, 128);
  EXPECT_EQ(failed.Error().location.line(), where.line());
  EXPECT_STREQ(failed.Error().location.file_name(), where.file_name());
  for (std::size_t alignment : {0, 3, 63}) {
    auto result = allocator.Alloc<double>(0, alignment);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.Error().code, MemoryErrorCode::kInvalidAlignment);
  }
  auto overflow = allocator.Alloc<double>(kMaxAllocation / sizeof(double) + 1);
  ASSERT_FALSE(overflow);
  EXPECT_EQ(overflow.Error().code, MemoryErrorCode::kSizeOverflow);
  EXPECT_FALSE(allocator.AllocBytes(std::numeric_limits<std::size_t>::max()));
  EXPECT_EQ(state.calls, 1);
  EXPECT_TRUE(allocator.Alloc<double>(0));
  EXPECT_EQ(CheckedBytes(0, std::numeric_limits<std::size_t>::max()).Value(),
            0);
  EXPECT_EQ(CheckedBytes(kMaxAllocation / 8, 8).Value(),
            (kMaxAllocation / 8) * 8);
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

TEST(Allocator, OverwriteStartsLifetimesAndPreservesSafeComplexConstruction) {
  TestBackend state;
  auto allocator = state.GetAllocator();
  auto raw = allocator.AllocForOverwrite<double>(7, 256);
  ASSERT_TRUE(raw);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(raw.Value().data()) % 256, 0);
  for (std::size_t i = 0; i < raw.Value().size(); ++i) {
    raw.Value()[i] = static_cast<double>(i);
  }
  EXPECT_EQ(raw.Value()[6], 6.);
  allocator.Free(raw.Value(), 256);
  auto complex = Buffer<std::complex<double>>::CreateForOverwrite(allocator, 3);
  ASSERT_TRUE(complex);
  EXPECT_EQ(complex.Value().Data()[2], std::complex<double>());
  auto values = Buffer<int>::CreateForOverwrite(allocator, 3);
  ASSERT_TRUE(values);
  std::fill(values.Value().Span().begin(), values.Value().Span().end(), 42);
  auto clone = values.Value().Clone(allocator);
  ASSERT_TRUE(clone);
  EXPECT_EQ(clone.Value().Data()[2], 42);
  const auto calls = state.calls;
  EXPECT_TRUE(allocator.AllocForOverwrite<double>(0));
  EXPECT_TRUE(Buffer<double>::CreateForOverwrite(allocator, 0));
  EXPECT_EQ(state.calls, calls);
  EXPECT_FALSE(allocator.AllocForOverwrite<double>(2, 3));
  EXPECT_FALSE(allocator.AllocForOverwrite<double>(kMaxAllocation));
  state.fail_at = state.calls + 1;
  auto failed = values.Value().Clone(allocator);
  EXPECT_FALSE(failed);
  EXPECT_EQ(values.Value().Data()[0], 42);
  auto location = std::source_location::current();
  state.fail = true;
  auto error = allocator.AllocForOverwrite<int>(1, 64, location);
  ASSERT_FALSE(error);
  EXPECT_EQ(error.Error().location.line(), location.line());
}

TEST(BudgetAllocator, ReallocFallbackChargesOldAndNewBeforeRelease) {
  for (std::size_t limit : {128, 160}) {
    TestBackend state;
    BudgetAllocator budget(state.GetAllocator(), limit);
    auto allocator = budget.GetAllocator();
    auto old = allocator.Alloc<int>(16);
    ASSERT_TRUE(old);
    old.Value()[5] = 71;
    auto result = allocator.Realloc(old.Value(), 24);
    if (limit == 128) {
      EXPECT_FALSE(result);
      EXPECT_EQ(old.Value()[5], 71);
      EXPECT_EQ(budget.Stats().allocations, 1);
      EXPECT_EQ(budget.Stats().live_bytes, 64);
      EXPECT_EQ(budget.Stats().peak_bytes, 64);
      EXPECT_EQ(state.calls, 1);
      EXPECT_EQ(state.frees, 0);
      allocator.Free(old.Value());
    } else {
      ASSERT_TRUE(result);
      EXPECT_EQ(result.Value()[5], 71);
      EXPECT_EQ(result.Value()[23], 0);
      EXPECT_EQ(budget.Stats().allocations, 2);
      EXPECT_EQ(budget.Stats().live_bytes, 96);
      EXPECT_EQ(budget.Stats().peak_bytes, 160);
      EXPECT_EQ(state.calls, 2);
      EXPECT_EQ(state.frees, 1);
      allocator.Free(result.Value());
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
  }
}

TEST(Allocator, NthAllocationFailureDoesNotChangeStatisticsOrOldData) {
  TestBackend state;
  state.fail_at = 2;
  BudgetAllocator budget(state.GetAllocator());
  auto allocator = budget.GetAllocator();
  auto old = allocator.AllocBytes(32);
  ASSERT_TRUE(old);
  old.Value()[9] = std::byte{17};
  EXPECT_FALSE(allocator.ReallocBytes(old.Value(), 64));
  EXPECT_EQ(old.Value()[9], std::byte{17});
  EXPECT_EQ(budget.Stats().allocations, 1);
  EXPECT_EQ(budget.Stats().peak_bytes, 32);
  EXPECT_EQ(budget.Stats().live_allocations, 1);
  allocator.FreeBytes(old.Value());
}
TEST(Allocator, MovingRemapAndFailedRemapAreDistinctFromFallback) {
  TestBackend state;
  state.move = true;
  BudgetAllocator budget(state.GetAllocator(), 128);
  auto allocator = budget.GetAllocator();
  auto result = allocator.AllocBytes(64);
  ASSERT_TRUE(result);
  auto memory = result.Value();
  memory[5] = std::byte{42};
  auto* old = memory.data();
  state.fail = true;
  EXPECT_FALSE(allocator.RemapBytes(memory, 128));
  EXPECT_EQ(memory.data(), old);
  EXPECT_EQ(budget.Stats().live_bytes, 64);
  state.fail = false;
  EXPECT_TRUE(allocator.RemapBytes(memory, 128));
  EXPECT_NE(memory.data(), old);
  EXPECT_EQ(memory[5], std::byte{42});
  EXPECT_EQ(budget.Stats().live_bytes, 128);
  EXPECT_EQ(budget.Stats().allocations, 1);
  allocator.FreeBytes(memory);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(Allocator, ByteReallocationFallbackAndEmptyResize) {
  TestBackend state;
  auto allocator = state.GetAllocator();
  std::span<std::byte> memory;
  state.fail = true;
  EXPECT_FALSE(allocator.ReallocBytes(memory, 16));
  EXPECT_EQ(state.calls, 1);
  state.fail = false;
  EXPECT_TRUE(allocator.ResizeBytes(memory, 16, 128));
  memory[3] = std::byte{77};
  auto* original = memory.data();
  EXPECT_FALSE(allocator.ResizeBytes(memory, 32, 128));
  EXPECT_FALSE(allocator.RemapBytes(memory, 32, 128));
  EXPECT_EQ(memory.data(), original);
  state.fail = true;
  EXPECT_FALSE(allocator.ReallocBytes(memory, 32, 128));
  EXPECT_EQ(memory[3], std::byte{77});
  EXPECT_EQ(state.frees, 0);
  state.fail = false;
  auto grown = allocator.ReallocBytes(memory, 32, 128);
  ASSERT_TRUE(grown);
  EXPECT_EQ(grown.Value()[3], std::byte{77});
  EXPECT_EQ(state.frees, 1);
  auto empty = allocator.ReallocBytes(grown.Value(), 0, 128);
  ASSERT_TRUE(empty);
  EXPECT_TRUE(empty.Value().empty());
  EXPECT_EQ(state.frees, 2);
  EXPECT_EQ(state.last_alignment, 128);
}

TEST(Allocator, TypedMovingRemapPreservesComplexObjectValues) {
  TestBackend state;
  state.move = true;
  auto allocator = state.GetAllocator();
  auto original = allocator.Alloc<std::complex<double>>(2);
  ASSERT_TRUE(original);
  original.Value()[0] = {3, -7};
  auto resized = allocator.Realloc(original.Value(), 6);
  ASSERT_TRUE(resized);
  EXPECT_EQ(resized.Value()[0], std::complex<double>(3, -7));
  EXPECT_EQ(resized.Value()[5], std::complex<double>());
  allocator.Free(resized.Value());
  EXPECT_EQ(state.frees, 2);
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
TEST(FixedBufferAllocator, ExactCapacityAndReuseAfterUsersEnd) {
  alignas(64) std::array<std::byte, 128> storage;
  FixedBufferAllocator fixed(storage);
  auto allocator = fixed.GetAllocator();
  auto result = allocator.Alloc<double>(16);
  ASSERT_TRUE(result);
  EXPECT_EQ(fixed.Used(), 128);
  EXPECT_FALSE(allocator.AllocBytes(1));
  allocator.Free(result.Value());
  EXPECT_EQ(fixed.Used(), 0);
  auto again = allocator.Alloc<double>(16);
  ASSERT_TRUE(again);
  EXPECT_EQ(again.Value().data(), result.Value().data());
  // Raw data has no remaining users; bulk reset is allowed without Free.
  fixed.Reset();
  EXPECT_EQ(fixed.Used(), 0);
  FixedBufferAllocator empty({});
  EXPECT_TRUE(empty.GetAllocator().AllocBytes(0));
  EXPECT_FALSE(empty.GetAllocator().AllocBytes(1));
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
    auto moved = std::move(held).Value();
    EXPECT_EQ(held.Value().Bytes(), 0U);
    moved = std::move(second).Value();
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
TEST(BudgetAllocator, ConcurrentReservationsAndCrossThreadRelease) {
  BudgetAllocator<true> budget(SystemAllocator(), 64);
  std::array<BudgetAllocator<true>::Reservation, 4> reservations;
  std::array<std::jthread, 4> workers;
  std::barrier ready(4);
  std::atomic<int> successes{0};
  for (std::size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::jthread([&, i] {
      ready.arrive_and_wait();
      auto result = budget.ReserveBytes(64);
      if (result) {
        reservations[i] = std::move(result).Value();
        ++successes;
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(successes.load(), 1);
  EXPECT_EQ(budget.ReservedBytes(), 64U);
  EXPECT_EQ(budget.Stats().allocations, 0U);
  EXPECT_FALSE(budget.GetAllocator().AllocBytes(1));
  for (auto& reservation : reservations) {
    reservation.Reset();
  }
  EXPECT_EQ(budget.AvailableBytes(), 64U);
}
TEST(FixedBufferAllocator, PaddingAndTailResizeDoNotGrowUpstream) {
  alignas(256) std::array<std::byte, 512> storage;
  FixedBufferAllocator fixed{std::span{storage}.subspan(1)};
  BudgetAllocator budget(fixed.GetAllocator(), 256);
  auto allocator = budget.GetAllocator();
  auto result = allocator.AllocBytes(64, 64);
  ASSERT_TRUE(result);
  auto memory = result.Value();
  auto* original = memory.data();
  EXPECT_EQ(fixed.Used(), 127);
  EXPECT_TRUE(allocator.ResizeBytes(memory, 128, 64));
  EXPECT_EQ(memory.data(), original);
  EXPECT_EQ(budget.Stats().live_bytes, 128);
  EXPECT_EQ(fixed.Used(), 191);
  EXPECT_FALSE(allocator.ResizeBytes(memory, 257, 64));
  EXPECT_EQ(memory.size(), 128);
  EXPECT_TRUE(allocator.ResizeBytes(memory, 32, 64));
  EXPECT_EQ(budget.Stats().live_bytes, 32);
  EXPECT_TRUE(allocator.ResizeBytes(memory, 0, 64));
  EXPECT_TRUE(memory.empty());
  EXPECT_EQ(fixed.Used(), 63);
  fixed.Reset();
  EXPECT_EQ(fixed.Used(), 0);
}
TEST(FixedBufferAllocator, NonTailGrowthFailsWithoutOverwritingNeighbor) {
  alignas(64) std::array<std::byte, 512> storage;
  FixedBufferAllocator fixed(storage);
  auto allocator = fixed.GetAllocator();
  auto a = allocator.AllocBytes(64);
  auto b = allocator.AllocBytes(64);
  ASSERT_TRUE(a && b);
  b.Value()[0] = std::byte{99};
  auto memory = a.Value();
  EXPECT_FALSE(allocator.ResizeBytes(memory, 128));
  EXPECT_EQ(b.Value()[0], std::byte{99});
  EXPECT_TRUE(allocator.ResizeBytes(memory, 32));
  EXPECT_EQ(fixed.Used(), 128);
  allocator.FreeBytes(memory);
  EXPECT_EQ(fixed.Used(), 128);
  allocator.FreeBytes(b.Value());
  EXPECT_EQ(fixed.Used(), 64);
  fixed.Reset();
}
TEST(FixedBufferAllocator, TypedInPlaceReallocInitializesNewElements) {
  alignas(64) std::array<std::byte, 512> storage;
  FixedBufferAllocator fixed(storage);
  auto allocator = fixed.GetAllocator();
  auto first = allocator.Alloc<std::complex<double>>(2);
  ASSERT_TRUE(first);
  first.Value()[0] = {2, 3};
  auto grown = allocator.Realloc(first.Value(), 8);
  ASSERT_TRUE(grown);
  EXPECT_EQ(grown.Value().data(), first.Value().data());
  EXPECT_EQ(grown.Value()[0], std::complex<double>(2, 3));
  EXPECT_EQ(grown.Value()[7], std::complex<double>());
  allocator.Free(grown.Value());
  EXPECT_EQ(fixed.Used(), 0);
}

TEST(FixedBufferAllocator, CheckpointsRestorePaddingAndRejectStaleTokens) {
  alignas(256) std::array<std::byte, 1024> storage{};
  FixedBufferAllocator fixed(std::span{storage}.subspan(1));
  FixedBufferAllocator other(storage);
  auto allocator = fixed.GetAllocator();
  auto persistent = allocator.AllocBytes(3, 1);
  ASSERT_TRUE(persistent);
  const auto initial = fixed.Used();
  for (int iteration = 0; iteration < 100; ++iteration) {
    auto outer = fixed.Mark();
    ASSERT_TRUE(outer);
    {
      auto a = Buffer<double>::CreateForOverwrite(allocator, 3, 64);
      ASSERT_TRUE(a);
      const auto middle = fixed.Used();
      auto inner = fixed.Mark();
      ASSERT_TRUE(inner);
      EXPECT_FALSE(fixed.Rewind(outer.Value()));
      EXPECT_FALSE(other.Rewind(inner.Value()));
      {
        auto b = Buffer<int>::CreateForOverwrite(allocator, 4, 256);
        ASSERT_TRUE(b);
        std::fill(b.Value().Span().begin(), b.Value().Span().end(), iteration);
        EXPECT_EQ(b.Value().Data()[3], iteration);
      }
      EXPECT_TRUE(fixed.Rewind(inner.Value()));
      EXPECT_EQ(fixed.Used(), middle);
      EXPECT_FALSE(fixed.Rewind(inner.Value()));
    }
    EXPECT_TRUE(fixed.Rewind(outer.Value()));
    EXPECT_EQ(fixed.Used(), initial);
    EXPECT_FALSE(fixed.Rewind(outer.Value()));
  }
  allocator.FreeBytes(persistent.Value(), 1);
  auto stale = fixed.Mark();
  ASSERT_TRUE(stale);
  fixed.Reset();
  auto fresh = fixed.Mark();
  ASSERT_TRUE(fresh);
  EXPECT_FALSE(fixed.Rewind(stale.Value()));
  EXPECT_TRUE(fixed.Rewind(fresh.Value()));
  EXPECT_EQ(fixed.Used(), 0);
}

TEST(ArenaAllocator, BackingCapacityIsObservedOnceAndRetainedSeparately) {
  BudgetAllocator upstream(SystemAllocator());
  ArenaAllocator arena(upstream.GetAllocator(), 256);
  {
    BudgetAllocator logical(arena.GetAllocator());
    auto value = Buffer<double>::Create(logical.GetAllocator(), 3);
    ASSERT_TRUE(value);
    EXPECT_EQ(logical.Stats().live_bytes, 24);
    EXPECT_EQ(arena.Capacity(), upstream.Stats().live_bytes);
    EXPECT_EQ(arena.PeakCapacity(), arena.Capacity());
    EXPECT_GT(arena.Capacity(), logical.Stats().live_bytes);
  }
  const auto reserved = arena.Capacity();
  arena.Reset();
  EXPECT_EQ(arena.Capacity(), reserved);
  EXPECT_EQ(arena.Used(), 0);
  arena.Reset(ArenaReset::kFreeAll);
  EXPECT_EQ(arena.Capacity(), 0);
  EXPECT_EQ(upstream.Stats().live_bytes, 0);
  EXPECT_EQ(arena.PeakCapacity(), reserved);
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
TEST(ArenaAllocator, AlignmentOverflowAndBufferLifetime) {
  BudgetAllocator backing(SystemAllocator(), 16384),
      persistent(SystemAllocator(), 1024);
  Buffer<AlignedValue> result;
  {
    ArenaAllocator arena(backing.GetAllocator(), 256);
    {
      auto temporary =
          Buffer<AlignedValue>::Create(arena.GetAllocator(), 1, 4096);
      ASSERT_TRUE(temporary);
      EXPECT_EQ(
          reinterpret_cast<std::uintptr_t>(temporary.Value().Data()) % 4096, 0);
      temporary.Value().Span()[0].value = 42;
      auto clone = temporary.Value().Clone(persistent.GetAllocator());
      ASSERT_TRUE(clone);
      result = std::move(clone).Value();
    }
    arena.Reset();
    auto allocator = arena.GetAllocator();
    EXPECT_FALSE(allocator.AllocBytes(kMaxAllocation, 4096));
    EXPECT_TRUE(allocator.AllocBytes(128));
  }
  EXPECT_EQ(result.Span()[0].value, 42);
  EXPECT_EQ(backing.Stats().live_bytes, 0);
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
TEST(BudgetAllocator, ConcurrentAdmissionAndCrossThreadRelease) {
  BudgetAllocator<true> shared(SystemAllocator(), 64);
  std::array<std::jthread, 4> workers;
  std::array<Buffer<double>, 4> buffers;
  std::barrier ready(4);
  std::atomic<int> successes{0}, denied{0};
  for (int i = 0; i < 4; ++i) {
    workers[i] = std::jthread([&, i] {
      ready.arrive_and_wait();
      auto result = Buffer<double>::Create(shared.GetAllocator(), 8);
      if (result) {
        ++successes;
        buffers[i] = std::move(result).Value();
      } else {
        ++denied;
      }
      ready.arrive_and_wait();
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(successes.load(), 1);
  EXPECT_EQ(denied.load(), 3);
  EXPECT_EQ(shared.Stats().live_bytes, 64);
  for (auto& buffer : buffers) {
    buffer = {};
  }
  EXPECT_EQ(shared.Stats().live_bytes, 0);
}
TEST(BudgetAllocator, ConcurrentAllocFreeStress) {
  BudgetAllocator<true> shared(SystemAllocator(), 4096);
  std::atomic<int> failures{0};
  std::array<std::jthread, 4> workers;
  for (auto& worker : workers) {
    worker = std::jthread([&] {
      for (int i = 0; i < 400; ++i) {
        auto result = Buffer<double>::Create(shared.GetAllocator(), 16);
        if (!result || shared.Stats().live_bytes > shared.Limit()) {
          ++failures;
        }
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(shared.Stats().allocations, 1600);
  EXPECT_EQ(shared.Stats().live_bytes, 0);
  EXPECT_EQ(shared.Stats().live_allocations, 0);
}
TEST(PmrResource, ZeroByteAndExceptionTranslationAtBoundary) {
  BudgetAllocator budget(SystemAllocator(), 1);
  PmrResource resource(budget.GetAllocator());
  auto* pointer = resource.allocate(0, 128);
  ASSERT_NE(pointer, nullptr);
  EXPECT_EQ(budget.Stats().live_bytes, 1);
  EXPECT_THROW((void)resource.allocate(1), std::bad_alloc);
  resource.deallocate(pointer, 0, 128);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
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
