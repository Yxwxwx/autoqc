#include "utils/memory_plan.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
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
  constexpr auto plan = [] {
    TensorMemoryPlan<double, 2> result;
    result.Add(std::array<std::size_t, 2>{2, 3});
    result.Add(std::array<std::size_t, 2>{3, 4});
    return result;
  }();
  static_assert(plan.offsets[0] == 0 && plan.offsets[1] == 8);
  static_assert(plan.Bytes() == 160);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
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

TEST(TensorMemoryPlan, OverflowAndCapacityAreCheckedBeforeAllocation) {
  TensorMemoryPlan<double, 1> plan;
  EXPECT_THROW(plan.Add(std::array<std::size_t, 2>{kMaxAllocation, 2}),
               ArrayError);
  EXPECT_EQ(plan.used, 0);
  plan.Add(std::array<std::size_t, 1>{8});
  EXPECT_THROW(plan.Add(std::array<std::size_t, 1>{8}), ArrayError);
  std::array<double, 7> too_small;
  EXPECT_THROW(plan.Bind(too_small, 0), ArrayError);
}

TEST(TensorMemoryPlan, BindChecksFinalAddressAndEmptySlots) {
  TensorMemoryPlan<double, 2> plan;
  plan.Add(std::array<std::size_t, 1>{2});
  plan.Add(std::array<std::size_t, 1>{0});
  alignas(64) std::array<double, 32> storage{};
  EXPECT_EQ(plan.Bind(storage, 0).data(), storage.data());
  EXPECT_THROW(plan.Bind(std::span(storage).subspan(1), 0), ArrayError);
  EXPECT_TRUE(plan.Bind(std::span(storage).subspan(1), 1).empty());
  EXPECT_THROW(plan.Bind(storage, 2), ArrayError);
  TensorMemoryPlan<double, 1> empty;
  empty.Add(std::array<std::size_t, 1>{0});
  EXPECT_TRUE(empty.Bind({}, 0).empty());
  // Ordinary views only require C++ object alignment.
  NDArray<double, 2> ordinary(std::span{storage}.subspan(1), {2, 2});
  FillInto(ordinary, 3.);
  EXPECT_EQ(storage[1], 3.);
}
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

TEST(ModuleMemoryPlan, RuntimePrepareAndReuseDisabledDiagnostic) {
  auto requests = kPhaseRequests;
  requests[0] =
      ModuleMemorySlot::For<double>(5, 0, 4, MemoryPurpose::kPersistent, 8);
  const auto runtime = ModuleMemoryPlan<4>::Prepare(requests);
  const auto linear = ModuleMemoryPlan<4>::Prepare(requests, false);
  EXPECT_EQ(runtime.Bytes(), 80);
  EXPECT_EQ(linear.Bytes(), 144);
  EXPECT_FALSE(linear.ReusesStorage());
  EXPECT_EQ(linear.BudgetReport().plan_metadata_bytes, sizeof(linear));
  EXPECT_THROW(ModuleMemoryPlan<4>::Prepare(requests, true, 79), ArrayError);
  EXPECT_EQ(ModuleMemoryPlan<4>::Prepare(requests, true, 80).Bytes(), 80);
  requests[1].bytes = 0;
  EXPECT_EQ(runtime.Slot(1).bytes, 32);
}

TEST(ModuleMemoryPlan, SamePhaseProducerAndConsumerCannotOverlap) {
  constexpr auto plan = ModuleMemoryPlan<3>::Prepare(
      std::array{ModuleMemorySlot::For<double>(8, 0, 2, MemoryPurpose::kPhase),
                 ModuleMemorySlot::For<double>(8, 1, 3, MemoryPurpose::kPhase),
                 ModuleMemorySlot::For<int>(16, 2, 3, MemoryPurpose::kPhase)});
  static_assert(plan.Layout().offsets[0] != plan.Layout().offsets[1]);
  static_assert(plan.Layout().offsets[0] == plan.Layout().offsets[2]);
  static_assert(plan.Bytes() == 128);
  auto storage = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(storage);
  ModuleResources resources(plan, storage.Value().Span());
  resources.BeginPhase(0);
  std::fill(resources.Get<double>(0).begin(), resources.Get<double>(0).end(),
            9.);
  resources.BeginPhase(1);
  for (std::size_t i = 0; i < 8; ++i) {
    resources.Get<double>(1)[i] = 2 * resources.Get<double>(0)[i];
  }
  resources.BeginPhaseForOverwrite(2);
  std::fill(resources.Get<int>(2).begin(), resources.Get<int>(2).end(), 3);
  EXPECT_EQ(resources.Get<double>(1)[7], 18.);
}

TEST(ModuleMemoryPlan, MixedAlignmentCapacityAndZeroSlots) {
  constexpr auto plan = ModuleMemoryPlan<3>::Prepare(std::array{
      ModuleMemorySlot::For<int>(1, 0, 1, MemoryPurpose::kPhase, 4),
      ModuleMemorySlot::For<double>(1, 0, 1, MemoryPurpose::kPhase, 8),
      ModuleMemorySlot::For<std::byte>(1, 0, 1, MemoryPurpose::kPhase, 256)});
  static_assert(plan.Bytes() == 257);
  alignas(256) std::array<std::byte, 512> storage{};
  ModuleResources resources(plan, storage);
  resources.BeginPhase(0);
  EXPECT_EQ(
      reinterpret_cast<std::uintptr_t>(resources.Get<std::byte>(2).data()) %
          256,
      0);
  EXPECT_THROW((ModuleResources(plan, std::span(storage).subspan(8))),
               ArrayError);
  EXPECT_THROW((ModuleResources(plan, std::span(storage).first(256))),
               ArrayError);
  constexpr auto empty = ModuleMemoryPlan<1>::Prepare(std::array{
      ModuleMemorySlot::For<Complex>(0, 0, 1, MemoryPurpose::kPhase, 256)});
  static_assert(empty.Bytes() == 0);
  ModuleResources empty_resources(empty, {});
  empty_resources.BeginPhaseForOverwrite(0);
  EXPECT_TRUE(empty_resources.Get<Complex>(0).empty());
  constexpr auto none = ModuleMemoryPlan<0>::Prepare({});
  static_assert(none.Bytes() == 0);
  ModuleResources no_resources(none, {});
  no_resources.BeginPhase(0);
}

TEST(ModuleMemoryPlan, ReportsSeparateBackingFromPurposeAndWorkerAttribution) {
  constexpr auto plan = ModuleMemoryPlan<4>::Prepare(std::array{
      ModuleMemorySlot::For<double>(8, 0, 2, MemoryPurpose::kWorker, 64, 0),
      ModuleMemorySlot::For<double>(8, 0, 2, MemoryPurpose::kWorker, 64, 1),
      ModuleMemorySlot::For<int>(16, 2, 3, MemoryPurpose::kCommunication),
      ModuleMemorySlot::For<std::byte>(64, 2, 3, MemoryPurpose::kIo)});
  constexpr auto report = plan.BudgetReport();
  static_assert(report.backing_bytes == 128);
  static_assert(report.logical_peak_bytes == 128);
  static_assert(report.purpose_peak_bytes[2] == 128);
  static_assert(report.purpose_peak_bytes[3] == 64);
  static_assert(report.purpose_peak_bytes[4] == 64);
  static_assert(plan.WorkerPeakBytes(0) == 64 && plan.WorkerPeakBytes(1) == 64);
  static_assert(plan.WorkerPeakBytes(2) == 0);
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

TEST(ModuleMemoryPlan, ReuseCanFitWhenSummingAllPhasesWouldOverflow) {
  constexpr auto requests =
      std::array{ModuleMemorySlot::For<std::byte>(kMaxAllocation, 0, 1,
                                                  MemoryPurpose::kPhase, 1),
                 ModuleMemorySlot::For<std::byte>(kMaxAllocation, 1, 2,
                                                  MemoryPurpose::kPhase, 1)};
  constexpr auto plan = ModuleMemoryPlan<2>::Prepare(requests);
  static_assert(plan.Bytes() == kMaxAllocation);
  static_assert(plan.BudgetReport().logical_peak_bytes == kMaxAllocation);
  EXPECT_THROW(ModuleMemoryPlan<2>::Prepare(requests, false), ArrayError);
}

TEST(ModuleMemoryPlan, IntervalLayoutPropertyCoversFragmentationAndAlignment) {
  std::uint32_t seed = 71;
  const auto next = [&] {
    seed = seed * 1664525 + 1013904223;
    return seed;
  };
  for (int repeat = 0; repeat < 100; ++repeat) {
    std::array<ModuleMemorySlot, 24> requests{};
    for (auto& request : requests) {
      const auto first = next() % 8;
      const auto last = first + 1 + next() % 4;
      request = ModuleMemorySlot::For<std::byte>(
          next() % 129, first, last, MemoryPurpose::kPhase,
          std::size_t{1} << (next() % 9));
    }
    const auto plan = ModuleMemoryPlan<24>::Prepare(requests);
    const auto linear = ModuleMemoryPlan<24>::Prepare(requests, false);
    EXPECT_LE(plan.Bytes(), linear.Bytes());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      EXPECT_EQ(plan.Layout().offsets[i] % requests[i].alignment, 0);
      EXPECT_LE(plan.Layout().offsets[i] + requests[i].bytes, plan.Bytes());
      for (std::size_t j = 0; j < i; ++j) {
        if (!requests[i].bytes || !requests[j].bytes ||
            requests[i].first_phase >= requests[j].last_phase ||
            requests[j].first_phase >= requests[i].last_phase) {
          continue;
        }
        EXPECT_TRUE(plan.Layout().offsets[i] >=
                        plan.Layout().offsets[j] + requests[j].bytes ||
                    plan.Layout().offsets[j] >=
                        plan.Layout().offsets[i] + requests[i].bytes);
      }
    }
  }
}
}  // namespace autoqc
