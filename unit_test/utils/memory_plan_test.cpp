#include "utils/memory_plan.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {
using Complex = std::complex<double>;
static_assert(!std::is_move_constructible_v<ModuleResources<4>>);
static_assert(!std::is_copy_assignable_v<ModuleMemoryPlan<4>>);
static_assert(!std::is_constructible_v<
              ModuleResources<4>, ModuleMemoryPlan<4>&&, std::span<std::byte>>);

constexpr auto kPhaseRequests = std::array{
    ModuleMemorySlot::For<double>(3, 0, 4, MemoryPurpose::kPersistent, 8),
    ModuleMemorySlot::For<Complex>(2, 0, 1, MemoryPurpose::kPhase, 16),
    ModuleMemorySlot::For<int>(8, 1, 2, MemoryPurpose::kPhase, 16),
    ModuleMemorySlot::For<std::byte>(32, 2, 3, MemoryPurpose::kIo, 16)};
constexpr auto kPhasePlan = ModuleMemoryPlan<4>::Prepare(kPhaseRequests);
static_assert(kPhasePlan.Bytes() == 64);
static_assert(kPhasePlan.Layout().offsets ==
              std::array<std::size_t, 4>{0, 32, 32, 32});
static_assert(kPhasePlan.BudgetReport().logical_peak_bytes == 56);
static_assert(kPhasePlan.BudgetReport().purpose_peak_bytes[0] == 24);
static_assert(kPhasePlan.BudgetReport().purpose_peak_bytes[1] == 32);

TEST(TensorMemoryPlan, CompileTimeOffsetsAndRuntimeBudget) {
  constexpr auto sequence = MemoryFootprint{12, 36}.Then({8, 21}).Then({7, 23});
  static_assert(sequence.resident == 27 && sequence.peak == 43);
  sequence.Require(43);
  EXPECT_THROW(sequence.Require(42), ArrayError);
  EXPECT_THROW((void)sequence.Then({2, 1}), ArrayError);
  EXPECT_THROW((void)sequence.Then({0, kMaxAllocation}), ArrayError);
  constexpr auto plan = [] {
    TensorMemoryPlan<double, 2> result;
    result.Add(std::array<std::size_t, 2>{2, 3});
    result.Add(std::array<std::size_t, 2>{3, 4});
    return result;
  }();
  static_assert(plan.offsets[0] == 0 && plan.offsets[1] == 8);
  static_assert(plan.Bytes() == 160);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto invalid = plan;
  ++invalid.used;
  EXPECT_THROW((void)invalid.Allocate(budget.GetAllocator()), ArrayError);
  invalid = plan;
  invalid.offsets[1] = invalid.elements;
  EXPECT_THROW((void)invalid.Allocate(budget.GetAllocator()), ArrayError);
  invalid.offsets[1] = 1;
  EXPECT_THROW((void)invalid.Allocate(budget.GetAllocator()), ArrayError);
  EXPECT_EQ(budget.Stats().allocations, 0UZ);
  {
    auto created = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(created);
    auto& backing = created.Value();
    NDArray<double, 2> a(plan.Bind(backing.Span(), 0), {2, 3});
    NDArray<double, 2> b(plan.Bind(backing.Span(), 1), {3, 4});
    EXPECT_FALSE(a.Overlaps(b));
    auto transposed = a.TransposeView({1, 0});
    FillInto(a, 2.0);
    EXPECT_EQ(transposed.At({2, 1}), 2);
    EXPECT_EQ(budget.Stats().allocations, 1);
    EXPECT_FALSE(plan.Allocate(budget.GetAllocator()));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  EXPECT_EQ(budget.Stats().live_allocations, 0);
}

constexpr auto kUnorderedIntervals = std::array{
    ModuleMemorySlot::For<std::byte>(64, 0, 1, MemoryPurpose::kPhase, 8),
    ModuleMemorySlot::For<std::byte>(16, 0, 3, MemoryPurpose::kPhase, 8),
    ModuleMemorySlot::For<std::byte>(24, 1, 2, MemoryPurpose::kPhase, 8),
    ModuleMemorySlot::For<std::byte>(48, 2, 4, MemoryPurpose::kPhase, 16),
    ModuleMemorySlot::For<std::byte>(48, 1, 4, MemoryPurpose::kPhase, 32),
    ModuleMemorySlot::For<std::byte>(8, 3, 4, MemoryPurpose::kPhase, 8),
};
constexpr auto kUnorderedPlan =
    ModuleMemoryPlan<6>::Prepare(kUnorderedIntervals);
static_assert(kUnorderedPlan.Layout().offsets ==
              std::array<std::size_t, 6>{0, 64, 0, 0, 96, 48});
static_assert(kUnorderedPlan.Bytes() == 144);

TEST(ModuleMemoryPlan, MixedTypesBeginAndEndLifetimesWithoutUpstreamGrowth) {
  BudgetAllocator budget(SystemAllocator(), kPhasePlan.Bytes());
  auto backing = kPhasePlan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  const auto allocations = budget.Stats().allocations;
  for (int repeat = 0; repeat < 100; ++repeat) {
    ModuleResources resources(kPhasePlan, backing.Value().Span());
    EXPECT_THROW(resources.Get<double>(0), ArrayError);
    resources.BeginPhase(0);
    EXPECT_EQ(resources.Get<double>(0)[0], 0.);
    EXPECT_EQ(resources.Get<Complex>(1)[1], Complex());
    resources.Get<double>(0)[2] = 17.;
    resources.Get<Complex>(1)[1] = Complex(3., 5.);
    EXPECT_THROW(resources.Get<int>(1), ArrayError);
    EXPECT_THROW(resources.Get<int>(2), ArrayError);
    EXPECT_THROW(resources.BeginPhase(0), ArrayError);
    resources.BeginPhaseForOverwrite(1);
    auto integers = resources.Get<int>(2);
    std::fill(integers.begin(), integers.end(), repeat);
    EXPECT_EQ(integers[7], repeat);
    EXPECT_EQ(resources.Get<double>(0)[2], 17.);
    EXPECT_THROW(resources.Get<Complex>(1), ArrayError);
    resources.BeginPhase(2);
    auto bytes = resources.Get<std::byte>(3);
    EXPECT_EQ(bytes[31], std::byte{});
    bytes[31] = std::byte{71};
    resources.BeginPhase(3);
    EXPECT_EQ(resources.Get<double>(0)[2], 17.);
    EXPECT_THROW(resources.Get<std::byte>(3), ArrayError);
    resources.BeginPhase(4);
    EXPECT_THROW(resources.Get<double>(0), ArrayError);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(budget.Stats().live_bytes, kPhasePlan.Bytes());
}

TEST(ModuleMemoryPlan, InvalidRequestsAndAllocationFailureArePreflighted) {
  auto requests = kPhaseRequests;
  requests[0].last_phase = 0;
  EXPECT_THROW(ModuleMemoryPlan<4>::Prepare(requests), ArrayError);
  requests = kPhaseRequests;
  requests[1].alignment = 3;
  EXPECT_THROW(ModuleMemoryPlan<4>::Prepare(requests), ArrayError);
  requests = kPhaseRequests;
  requests[1].bytes = 1;
  EXPECT_THROW(ModuleMemoryPlan<4>::Prepare(requests), ArrayError);
  EXPECT_THROW(ModuleMemorySlot::For<double>(kMaxAllocation, 0, 1,
                                             MemoryPurpose::kPhase),
               ArrayError);
  EXPECT_THROW(kPhasePlan.Slot(4), ArrayError);
  BudgetAllocator denied(SystemAllocator(), kPhasePlan.Bytes() - 1);
  EXPECT_FALSE(kPhasePlan.Allocate(denied.GetAllocator()));
  EXPECT_EQ(denied.Stats().allocations, 0);
}

}  // namespace autoqc
