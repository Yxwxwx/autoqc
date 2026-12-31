#ifndef AUTOQC_MEMORY_PLAN_HPP
#define AUTOQC_MEMORY_PLAN_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// A stage releases its scratch before the next stage starts. Retained output
// stays live, including during construction of the next output.
struct MemoryFootprint {
  std::size_t resident = 0, peak = 0;

  constexpr MemoryFootprint Then(MemoryFootprint next) const {
    ArrayRequire(resident <= peak && next.resident <= next.peak,
                 ArrayErrorCode::kLayout);
    return {ArraySizeAdd(resident, next.resident),
            std::max(peak, ArraySizeAdd(resident, next.peak))};
  }
  constexpr void Require(std::size_t available) const {
    ArrayRequire(resident <= peak && peak <= available,
                 ArrayErrorCode::kWorkspace);
  }
};

// capacity and offsets are constexpr when dimensions are known; the same plan
// accepts runtime basis dimensions. Payload allocation stays explicit/runtime.
template <AllocatorElement T, std::size_t slots>
struct TensorMemoryPlan {
  std::array<std::size_t, slots> offsets{}, counts{}, alignments{};
  std::size_t used = 0, elements = 0;
  constexpr std::size_t Add(std::span<const std::size_t> shape,
                            std::size_t alignment = kDefaultAlignment) {
    ArrayRequire(used < slots, ArrayErrorCode::kWorkspace);
    ArrayRequire(ValidAlignment(alignment), ArrayErrorCode::kLayout);
    alignment = std::max(alignment, alignof(T));
    const auto count = ArrayProduct(shape);
    const auto bytes = ArrayMultiply(elements, sizeof(T));
    const auto padding = (alignment - bytes % alignment) % alignment;
    ArrayRequire(padding % sizeof(T) == 0, ArrayErrorCode::kLayout);
    const auto offset = ArraySizeAdd(bytes, padding) / sizeof(T);
    const auto end = ArraySizeAdd(offset, count);
    (void)ArrayMultiply(end, sizeof(T));
    offsets[used] = offset;
    counts[used] = count;
    alignments[used] = alignment;
    elements = end;
    return used++;
  }
  constexpr std::size_t Bytes() const {
    return ArrayMultiply(elements, sizeof(T));
  }
  MemoryResult<Buffer<T>> Allocate(Allocator allocator) const {
    ArrayRequire(used <= slots, ArrayErrorCode::kBounds);
    std::size_t alignment = alignof(T);
    for (std::size_t slot = 0; slot < used; ++slot) {
      ArrayRequire(
          offsets[slot] <= elements && counts[slot] <= elements - offsets[slot],
          ArrayErrorCode::kBounds);
      ArrayRequire(
          ValidAlignment(alignments[slot]) && alignments[slot] >= alignof(T) &&
              (!counts[slot] ||
               ArrayMultiply(offsets[slot], sizeof(T)) % alignments[slot] == 0),
          ArrayErrorCode::kLayout);
      alignment = std::max(alignment, alignments[slot]);
    }
    return Buffer<T>::Create(allocator, elements, alignment);
  }
  std::span<T> Bind(std::span<T> storage, std::size_t slot) const {
    ArrayRequire(used <= slots && slot < used && storage.size() >= elements &&
                     offsets[slot] <= elements &&
                     counts[slot] <= elements - offsets[slot],
                 ArrayErrorCode::kBounds);
    const auto alignment = alignments[slot];
    ArrayRequire(ValidAlignment(alignment) && alignment >= alignof(T),
                 ArrayErrorCode::kLayout);
    ArrayRequire(counts[slot] == 0 || reinterpret_cast<std::uintptr_t>(
                                          storage.data() + offsets[slot]) %
                                              alignment ==
                                          0,
                 ArrayErrorCode::kWorkspace);
    return storage.subspan(offsets[slot], counts[slot]);
  }
};

enum class MemoryPurpose : std::uint8_t {
  kPersistent,
  kPhase,
  kWorker,
  kCommunication,
  kIo,
  kControl
};
enum class ModuleMemoryType : std::uint8_t { kReal, kComplex, kInteger, kByte };
template <class T>
concept ModuleMemoryElement =
    std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>> ||
    std::is_same_v<T, int> || std::is_same_v<T, std::byte>;
template <ModuleMemoryElement T>
constexpr ModuleMemoryType ModuleMemoryTypeOf() {
  if constexpr (std::is_same_v<T, double>) {
    return ModuleMemoryType::kReal;
  } else if constexpr (std::is_same_v<T, std::complex<double>>) {
    return ModuleMemoryType::kComplex;
  } else if constexpr (std::is_same_v<T, int>) {
    return ModuleMemoryType::kInteger;
  } else {
    return ModuleMemoryType::kByte;
  }
}

// Slots live throughout [first_phase,last_phase). A producer and its consumers
// in the same kernel must include that entire phase in both intervals.
struct ModuleMemorySlot {
  std::size_t bytes, alignment, first_phase, last_phase;
  MemoryPurpose purpose;
  ModuleMemoryType type;
  std::size_t worker = 0;

  template <ModuleMemoryElement T>
  static constexpr ModuleMemorySlot For(
      std::size_t count, std::size_t first_phase, std::size_t last_phase,
      MemoryPurpose purpose, std::size_t alignment = kDefaultAlignment,
      std::size_t worker = 0) {
    ArrayRequire(ValidAlignment(alignment), ArrayErrorCode::kLayout);
    return {ArrayMultiply(count, sizeof(T)),
            std::max(alignment, alignof(T)),
            first_phase,
            last_phase,
            purpose,
            ModuleMemoryTypeOf<T>(),
            worker};
  }
};

template <std::size_t slots>
class ModuleMemoryPlan {
 public:
  constexpr ModuleMemoryPlan(const ModuleMemoryPlan&) = default;
  constexpr ModuleMemoryPlan(ModuleMemoryPlan&&) = default;
  ModuleMemoryPlan& operator=(const ModuleMemoryPlan&) = delete;
  ModuleMemoryPlan& operator=(ModuleMemoryPlan&&) = delete;
  constexpr ~ModuleMemoryPlan() = default;
  static constexpr ModuleMemoryPlan Prepare(
      const std::array<ModuleMemorySlot, slots>& requests, bool reuse = true,
      std::size_t backing_limit = kMaxAllocation) {
    ModuleMemoryPlan plan(requests, reuse);
    std::array<std::size_t, slots> ordered{};
    std::size_t placed = 0;
    for (std::size_t i = 0; i < slots; ++i) {
      const auto& request = requests[i];
      const auto [size, alignment] = TypeLayout(request.type);
      ArrayRequire(request.first_phase < request.last_phase &&
                       request.purpose <= MemoryPurpose::kControl &&
                       request.bytes % size == 0 &&
                       request.alignment >= alignment,
                   ArrayErrorCode::kLayout);
      ArrayRequire(ValidAlignment(request.alignment), ArrayErrorCode::kLayout);
      std::size_t offset = reuse ? 0 : plan.layout_.elements;
      if (reuse && request.bytes) {
        // Visit physical intervals in address order. Once the current gap
        // fits, later intervals cannot overlap it.
        for (std::size_t j = 0; j < placed; ++j) {
          const auto index = ordered[j];
          const auto start = plan.layout_.offsets[index];
          if (start >= offset && start - offset >= request.bytes) {
            break;
          }
          const auto& prior = requests[index];
          if (request.first_phase < prior.last_phase &&
              prior.first_phase < request.last_phase) {
            const auto end = start + prior.bytes;
            if (offset < end) {
              offset = ArraySizeAdd(
                  end, (request.alignment - end % request.alignment) %
                           request.alignment);
            }
          }
        }
        auto* end = ordered.data() + placed;
        const auto pos =
            std::upper_bound(ordered.data(), end, offset,
                             [&](std::size_t at, std::size_t index) {
                               return at < plan.layout_.offsets[index];
                             });
        std::move_backward(pos, end, end + 1);
        *pos = i;
        ++placed;
      }
      const auto high_water = plan.layout_.elements;
      plan.layout_.elements = offset;
      plan.layout_.Add(std::array{request.bytes}, request.alignment);
      plan.layout_.elements = std::max(high_water, plan.layout_.elements);
    }
    ArrayRequire(plan.Bytes() <= backing_limit, ArrayErrorCode::kWorkspace);
    return plan;
  }

  constexpr const ModuleMemorySlot& Slot(std::size_t slot) const {
    ArrayRequire(slot < slots, ArrayErrorCode::kBounds);
    return requests_[slot];
  }
  constexpr const TensorMemoryPlan<std::byte, slots>& Layout() const {
    return layout_;
  }
  constexpr std::size_t Bytes() const {
    return layout_.Bytes();
  }
  constexpr bool ReusesStorage() const {
    return reuse_;
  }
  constexpr bool IsActive(std::size_t slot, std::size_t phase) const {
    return Slot(slot).first_phase <= phase && phase < Slot(slot).last_phase;
  }
  struct Report {
    std::size_t backing_bytes, plan_metadata_bytes, logical_peak_bytes;
    std::array<std::size_t, 6> purpose_peak_bytes;
  };
  constexpr Report BudgetReport() const {
    Report report{Bytes(), sizeof(*this), LogicalPeak({}, {}), {}};
    for (std::size_t purpose = 0; purpose < report.purpose_peak_bytes.size();
         ++purpose) {
      report.purpose_peak_bytes[purpose] =
          LogicalPeak(as<MemoryPurpose>(purpose), {});
    }
    return report;
  }
  constexpr std::size_t WorkerPeakBytes(std::size_t worker) const {
    return LogicalPeak(MemoryPurpose::kWorker, worker);
  }
  MemoryResult<Buffer<std::byte>> Allocate(Allocator allocator) const {
    std::size_t alignment = 1;
    for (const auto& request : requests_) {
      alignment = std::max(alignment, request.alignment);
    }
    return Buffer<std::byte>::CreateForOverwrite(allocator, Bytes(), alignment);
  }

 private:
  template <std::size_t>
  friend class ModuleResources;
  constexpr ModuleMemoryPlan(std::array<ModuleMemorySlot, slots> requests,
                             bool reuse)
      : requests_(requests), reuse_(reuse) {}
  static constexpr std::pair<std::size_t, std::size_t> TypeLayout(
      ModuleMemoryType type) {
    switch (type) {
      case ModuleMemoryType::kReal:
        return {sizeof(double), alignof(double)};
      case ModuleMemoryType::kComplex:
        return {sizeof(std::complex<double>), alignof(std::complex<double>)};
      case ModuleMemoryType::kInteger:
        return {sizeof(int), alignof(int)};
      case ModuleMemoryType::kByte:
        return {1, 1};
    }
    throw ArrayError(ArrayErrorCode::kLayout);
  }
  constexpr std::size_t LogicalPeak(std::optional<MemoryPurpose> purpose,
                                    std::optional<std::size_t> worker) const {
    std::size_t peak = 0;
    for (const auto& event : requests_) {
      std::size_t live = 0;
      for (const auto& request : requests_) {
        if ((!purpose || request.purpose == *purpose) &&
            (!worker || request.worker == *worker) &&
            request.first_phase <= event.first_phase &&
            event.first_phase < request.last_phase) {
          live = ArraySizeAdd(live, request.bytes);
        }
      }
      peak = std::max(peak, live);
    }
    return peak;
  }
  std::array<ModuleMemorySlot, slots> requests_;
  TensorMemoryPlan<std::byte, slots> layout_;
  bool reuse_;
};

// Borrows a frozen plan and byte backing, both of which must outlive this
// descriptor. Advancing phases requires all retiring views/consumers to end.
template <std::size_t slots>
class ModuleResources {
 public:
  ModuleResources(const ModuleMemoryPlan<slots>& plan,
                  std::span<std::byte> storage)
      : plan_(plan), storage_(storage) {
    ArrayRequire(storage.size() >= plan.Bytes(), ArrayErrorCode::kWorkspace);
    storage_ = storage.first(plan.Bytes());
    ArrayRequire(!ArrayRangesOverlap(storage_.data(), storage_.size(), &plan,
                                     sizeof(plan)) &&
                     !ArrayRangesOverlap(storage_.data(), storage_.size(), this,
                                         sizeof(*this)),
                 ArrayErrorCode::kAliasing);
    for (std::size_t slot = 0; slot < slots; ++slot) {
      (void)plan.Layout().Bind(storage_, slot);
    }
  }
  ModuleResources(const ModuleResources&) = delete;
  ModuleResources& operator=(const ModuleResources&) = delete;
  ModuleResources(ModuleMemoryPlan<slots>&&, std::span<std::byte>) = delete;
  ModuleResources(const ModuleMemoryPlan<slots>&&,
                  std::span<std::byte>) = delete;
  ~ModuleResources() {
    for (std::size_t slot = 0; slot < slots; ++slot) {
      if (active_[slot]) {
        Lifetime(slot, false, false);
      }
    }
  }
  void BeginPhase(std::size_t phase) {
    StartPhase(phase, false);
  }
  void BeginPhaseForOverwrite(std::size_t phase) {
    StartPhase(phase, true);
  }
  template <ModuleMemoryElement T>
  std::span<T> Get(std::size_t slot) const {
    const auto& request = plan_.Slot(slot);
    ArrayRequire(active_[slot] && request.type == ModuleMemoryTypeOf<T>(),
                 ArrayErrorCode::kLayout);
    if (request.bytes == 0) {
      return {};
    }
    auto* pointer = std::launder(
        reinterpret_cast<T*>(storage_.data() + plan_.Layout().offsets[slot]));
    return {pointer, request.bytes / sizeof(T)};
  }

 private:
  void StartPhase(std::size_t phase, bool overwrite) {
    ArrayRequire(!phase_ || phase > *phase_, ArrayErrorCode::kBounds);
    for (std::size_t slot = 0; slot < slots; ++slot) {
      if (active_[slot] && !plan_.IsActive(slot, phase)) {
        Lifetime(slot, false, false);
        active_[slot] = false;
      }
    }
    for (std::size_t slot = 0; slot < slots; ++slot) {
      if (!active_[slot] && plan_.IsActive(slot, phase)) {
        Lifetime(slot, true, overwrite);
        active_[slot] = true;
      }
    }
    phase_ = phase;
  }
  void Lifetime(std::size_t slot, bool start, bool overwrite) const noexcept {
    const auto& request = plan_.requests_[slot];
    if (!request.bytes) {
      return;
    }
    const auto action = [&]<class T>() {
      auto* pointer =
          reinterpret_cast<T*>(storage_.data() + plan_.Layout().offsets[slot]);
      const auto count = request.bytes / sizeof(T);
      if (!start) {
        std::destroy_n(std::launder(pointer), count);
      } else if (overwrite && std::is_trivially_default_constructible_v<T>) {
        std::uninitialized_default_construct_n(pointer, count);
      } else {
        std::uninitialized_value_construct_n(pointer, count);
      }
    };
    switch (request.type) {
      case ModuleMemoryType::kReal:
        action.template operator()<double>();
        break;
      case ModuleMemoryType::kComplex:
        action.template operator()<std::complex<double>>();
        break;
      case ModuleMemoryType::kInteger:
        action.template operator()<int>();
        break;
      case ModuleMemoryType::kByte:
        action.template operator()<std::byte>();
        break;
    }
  }
  const ModuleMemoryPlan<slots>& plan_;
  std::span<std::byte> storage_;
  std::array<bool, slots> active_{};
  std::optional<std::size_t> phase_;
};

}  // namespace autoqc
#endif  // AUTOQC_MEMORY_PLAN_HPP
