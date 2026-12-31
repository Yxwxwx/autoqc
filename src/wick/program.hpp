#ifndef AUTOQC_WICK_PROGRAM_HPP
#define AUTOQC_WICK_PROGRAM_HPP
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/autodiff.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/einsum.hpp"
#include "utils/einsum_response.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/contraction.hpp"
#include "wick/packed.hpp"
namespace autoqc {
enum class WickContractionMode : std::uint8_t { kValue, kDerivative };
enum class WickSampleLayout : std::uint8_t { kExcitation, kJointExchange };
enum class WickContractionState : std::uint8_t {
  kUninitialized,
  kReady,
  kDerivativeReady,
  kSamplesReady
};

template <std::size_t rank>
struct WickContractionSlot {
  std::size_t arity;
  std::array<std::pair<std::size_t, std::size_t>, rank> witnesses;
};
template <std::size_t axes>
struct WickContractionStep {
  std::array<std::size_t, 2> inputs, ranks;
  std::array<bool, 2> conjugates;
  std::size_t output, output_rank;
  std::array<int, axes> labels, free_labels;
  double real, imaginary;
  bool first;
};
// Storage lifetime and reads depend only on the emitted graph. Reverse mode
// retains both primals of each binary contraction.
template <class Data>
inline constexpr auto kWickSlotUses = [] {
  struct Uses {
    std::array<bool, Data::kSlots> read{}, derivative{};
    std::size_t end = 0;
  };
  Uses uses{.derivative = Data::retained};
  for (const auto& life : Data::lifetimes) {
    ArrayRequire(life.first < life.second, ArrayErrorCode::kExpression);
    uses.end = std::max(uses.end, life.second);
  }
  auto step = 0UZ;
  for (const auto& spec : Data::steps) {
    const auto valid = [&](std::size_t slot, std::size_t rank) {
      return slot < Data::kSlots && Data::slots[slot].arity == rank &&
             Data::lifetimes[slot].first <= step &&
             step < Data::lifetimes[slot].second;
    };
    ArrayRequire(spec.output > Data::kLeaves &&
                     valid(spec.output, spec.output_rank) &&
                     spec.ranks[0] <= Data::kAxes &&
                     spec.ranks[1] <= Data::kAxes - spec.ranks[0] &&
                     spec.output_rank <= spec.ranks[0] + spec.ranks[1],
                 ArrayErrorCode::kExpression);
    const bool binary = spec.inputs[1] != Data::kLeaves;
    for (auto p = 0UZ; p < (binary ? 2UZ : 1UZ); ++p) {
      const auto input = spec.inputs[p];
      ArrayRequire(valid(input, spec.ranks[p]), ArrayErrorCode::kExpression);
      uses.read[input] = true;
      if (binary) {
        uses.derivative[input] = true;
      }
    }
    ++step;
  }
  return uses;
}();

// A single worker owns all images of both swaps, including diagonals.
template <class T>
static void WickPairedPermutation(const T* x, T* y, std::size_t m,
                                  std::size_t n, std::array<std::size_t, 4> a,
                                  std::array<std::size_t, 4> b, int threads,
                                  double sign, bool first) {
  ForEachWorker(threads, [&](int worker, int team) {
    const auto write = [&](std::size_t off, T z0, T z1, T z2, T z3) {
      auto v = z0;
      if (!first) {
        v += y[off];
      }
      v -= z1;
      v -= z2;
      y[off] = v + z3;
    };
    for (auto id = as<std::size_t>(worker);
         id < PairCount(m, PairKind::kSymmetric); id += as<std::size_t>(team)) {
      const auto [i, j] = PairCoordinates(id, m, PairKind::kSymmetric);
      const auto u = i * a[0] + j * a[1], v = j * a[0] + i * a[1];
      const auto r = i * b[0] + j * b[1], s = j * b[0] + i * b[1];
      for (auto k = 0UZ; k < n; ++k) {
        for (auto l = 0UZ; l <= k; ++l) {
          const auto p = k * a[2] + l * a[3], q = l * a[2] + k * a[3];
          const auto h = k * b[2] + l * b[3], g = l * b[2] + k * b[3];
          const T x0 = sign * x[u + p], x1 = sign * x[u + q],
                  x2 = sign * x[v + p], x3 = sign * x[v + q];
          write(r + h, x0, x1, x2, x3);
          if (l < k) {
            write(r + g, x1, x0, x3, x2);
          }
          if (j < i) {
            write(s + h, x2, x3, x0, x1);
            if (l < k) {
              write(s + g, x3, x2, x1, x0);
            }
          }
        }
      }
    }
  });
}
// A real Wick coefficient stays real when permuting a complex tensor.
// Local and owner-computes plans must use the same scalar arithmetic.
template <class T>
static void WickExecuteValueInto(const EinsumPlan<T>& plan,
                                 std::span<const NDArray<const T>> inputs,
                                 NDArray<T> output, std::span<T> scratch,
                                 T coefficient, bool overwrite) {
  if constexpr (std::same_as<T, std::complex<double>>) {
    if (inputs.size() == 1 && coefficient.imag() == 0.) {
      plan.Execute(inputs, output, scratch, coefficient.real(),
                   overwrite ? 0. : 1.);
      return;
    }
  }
  plan.Execute(inputs, output, scratch, coefficient, overwrite ? T{} : T{1});
}

// A thread-confined binding of one compiled contraction sequence. Numeric
// storage is borrowed; metadata uses the explicit allocator. Ordinary Execute
// recomputes current inputs. Public outputs remain valid until the next call.
template <ModuleMemoryElement T, class Data>
class WickContractionWorkspace {
 public:
  using Input = NDArray<const T>;
  using Binding = WickContractionInput<T, Data::kRank>;
  using CanonicalSpec = WickCanonicalOutputSpec<Data::kRank>;
  using OutputMask = std::array<bool, Data::outputs.size()>;
  using LeafShapes = std::array<std::span<const std::size_t>, Data::kLeaves>;
  // No storage or strides are needed to place the dense intermediate slots.
  static constexpr auto DenseLayout(
      const LeafShapes& shapes,
      WickContractionMode mode = WickContractionMode::kValue,
      std::span<const bool> outputs = {}) {
    return LayoutFor(DenseCounts(shapes), mode, Dependencies(outputs));
  }
  // Assign whole outputs by operand traffic, including shared dependencies
  // on each consumer. first_work charges the first worker in scalar elements.
  static OutputMask PartitionOutputs(std::span<const Binding> inputs,
                                     int worker, int workers,
                                     double first_work = 0) {
    return PartitionOutputs(ShapesOf(inputs), worker, workers, first_work);
  }
  static constexpr OutputMask PartitionOutputs(const LeafShapes& shapes,
                                               int worker, int workers,
                                               double first_work = 0) {
    const auto counts = DenseCounts(shapes);
    constexpr auto n = Data::outputs.size();
    ArrayRequire(n && worker >= 0 && worker < workers && workers > 0,
                 ArrayErrorCode::kThread);
    ArrayRequire(std::isfinite(first_work) && first_work >= 0,
                 ArrayErrorCode::kNumeric);
    const auto size = [&](auto i) { return as<double>(counts[i]); };
    std::array<double, n> weights{}, loads{};
    std::array<std::size_t, n> order{};
    for (auto i = 0UZ; i < n; ++i) {
      OutputMask out{};
      out[i] = true;
      const auto live = Dependencies(out);
      for (const auto& step : Data::steps) {
        if (live[step.output]) {
          weights[i] +=
              size(step.inputs[0]) + size(step.inputs[1]) + size(step.output);
        }
      }
      order[i] = i;
    }
    std::ranges::sort(order, [&](auto a, auto b) {
      return weights[a] != weights[b] ? weights[a] > weights[b] : a < b;
    });
    OutputMask assigned{};
    loads[0] = first_work;
    auto team = std::span(loads).first(std::min(n, as<std::size_t>(workers)));
    for (auto i : order) {
      const auto pos = std::ranges::min_element(team);
      assigned[i] = pos - team.begin() == worker;
      *pos += weights[i];
    }
    return assigned;
  }
  bool HasOutput(std::size_t i) const {
    ArrayRequire(i < Data::outputs.size(), ArrayErrorCode::kBounds);
    return retained_[Data::outputs[i]];
  }
  static std::size_t ShadowElements(std::span<const Input> inputs) {
    const auto counts = DenseCounts(ShapesOf(inputs));
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      count = ArraySizeAdd(count, slot < Data::kLeaves
                                      ? inputs[slot].Storage().size()
                                      : counts[slot]);
    }
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  static constexpr auto ValueLayout(
      std::span<const Input> inputs,
      WickContractionMode mode = WickContractionMode::kValue) {
    return DenseLayout(ShapesOf(inputs), mode);
  }
  static auto ValueLayout(std::span<const Binding> inputs,
                          std::span<const CanonicalSpec> canonical_outputs = {},
                          std::size_t min_pack_intermediate_elems = 65536,
                          std::span<const bool> outputs = {}) {
    if (canonical_outputs.empty()) {
      return DenseLayout(ShapesOf(inputs), WickContractionMode::kValue,
                         outputs);
    }
    const auto info =
        AnalyzeSlots(inputs, canonical_outputs, min_pack_intermediate_elems);
    return LayoutFor(info.counts, WickContractionMode::kValue,
                     Dependencies(outputs));
  }
  static std::size_t ValueElements(
      std::span<const Binding> inputs,
      std::span<const CanonicalSpec> canonical_outputs = {},
      std::size_t min_pack_intermediate_elems = 65536,
      std::span<const bool> outputs = {}) {
    return ValueLayout(inputs, canonical_outputs, min_pack_intermediate_elems,
                       outputs)
               .Bytes() /
           sizeof(T);
  }
  static constexpr std::size_t ValueElements(
      std::span<const Input> inputs,
      WickContractionMode mode = WickContractionMode::kValue) {
    return ValueLayout(inputs, mode).Bytes() / sizeof(T);
  }
  WickContractionWorkspace(
      Allocator allocator, std::span<const Input> inputs, std::span<T> values,
      std::size_t workspace_limit, EinsumExecutionPolicy execution = {},
      WickContractionMode mode = WickContractionMode::kValue,
      WickSampleLayout sample_layout = WickSampleLayout::kExcitation)
      : values_(values),
        retained_(Retained(mode)),
        mode_(mode),
        sample_layout_(sample_layout),
        metadata_(allocator, 64UZ * 1024),
        policy_{.einsum = execution} {
    ArrayRequire(sample_layout <= WickSampleLayout::kJointExchange,
                 ArrayErrorCode::kLayout);
    Initialize(inputs, workspace_limit, execution, {});
  }
  // Non-affine sources currently provide primal values only. Derivative APIs
  // retain their original affine input and storage-adjoint contracts.
  WickContractionWorkspace(Allocator allocator, std::span<const Binding> inputs,
                           std::span<T> values, std::size_t workspace_limit,
                           EinsumExecutionPolicy execution = {})
      : WickContractionWorkspace(allocator, inputs, values, workspace_limit,
                                 WickExecutionPolicy{.einsum = execution}, {}) {
  }
  WickContractionWorkspace(
      Allocator allocator, std::span<const Binding> inputs, std::span<T> values,
      std::size_t workspace_limit, WickExecutionPolicy policy,
      std::span<const CanonicalSpec> canonical_outputs = {},
      std::span<const bool> outputs = {})
      : values_(values),
        retained_(Retained(WickContractionMode::kValue)),
        mode_(WickContractionMode::kValue),
        metadata_(allocator, 64UZ * 1024),
        policy_(policy) {
    ArrayRequire(Data::kSlots > Data::kLeaves, ArrayErrorCode::kLayout);
    packed_.emplace(metadata_.GetAllocator(), allocator);
    Initialize(inputs, workspace_limit, policy.einsum, canonical_outputs,
               outputs);
  }
  WickContractionWorkspace(const WickContractionWorkspace&) = delete;
  WickContractionWorkspace& operator=(const WickContractionWorkspace&) = delete;
  ~WickContractionWorkspace() = default;
  std::size_t WorkspaceElements() const {
    return scratch_;
  }
  std::size_t OperandCacheBytes() const noexcept {
    return packed_ ? packed_->expanded_bytes : 0UZ;
  }
  bool IsLeafExpanded(std::size_t leaf) const noexcept {
    return packed_ && leaf < Data::kLeaves && packed_->expanded_leaf[leaf];
  }
  bool IsCanonicalOutput(std::size_t output) const noexcept {
    return output < Data::outputs.size() &&
           canonical_root_[Data::outputs[output]];
  }
  std::span<const T> CanonicalOutput(std::size_t output) const {
    ArrayRequire(output < Data::outputs.size(), ArrayErrorCode::kBounds);
    const auto slot = Data::outputs[output];
    ArrayRequire(canonical_root_[slot] && retained_[slot] &&
                     state_ == WickContractionState::kReady,
                 ArrayErrorCode::kLayout);
    return values_.subspan(offsets_[slot], canonical_sizes_[slot]);
  }
  void MarkLeafModified(std::size_t leaf) noexcept {
    if (packed_ && leaf < Data::kLeaves) {
      packed_->expanded_valid[leaf] = false;
    }
  }
  void MarkAllLeavesModified() noexcept {
    if (packed_) {
      packed_->expanded_valid.fill(false);
    }
  }
  Input Slot(std::size_t slot) const {
    constexpr auto needed = DerivativeValues();
    ArrayRequire(slot < Data::kSlots && retained_[slot] &&
                     !canonical_root_[slot] && !packed_interm_[slot] &&
                     (state_ != WickContractionState::kSamplesReady ||
                      Root(slot) == Data::outputs.size()) &&
                     (state_ != WickContractionState::kDerivativeReady ||
                      slot < Data::kLeaves || needed[slot]),
                 ArrayErrorCode::kLayout);
    ArrayRequire(!packed_ || slot >= Data::kLeaves ||
                     !packed_->bindings[slot].IsPacked(),
                 ArrayErrorCode::kLayout);
    return View(slot);
  }
  Input Output(std::size_t output) const {
    ArrayRequire(output < Data::outputs.size(), ArrayErrorCode::kBounds);
    return Slot(Data::outputs[output]);
  }
  void Execute(std::span<T> scratch,
               WickExecutionProfile* profile = nullptr) const
    requires(!requires { Data::ExternalStep(0UZ); })
  {
    ExecuteValues<false>(scratch, profile);
  }
  // Only the last writes crossing from invariant to varying nodes need
  // storage. The ordinary value arena can still recycle every intermediate.
  class Repeat {
   public:
    explicit operator bool() const noexcept {
      return values_.Size() != 0;
    }
    void Reset() noexcept {
      ready_ = false;
    }

   private:
    friend class WickContractionWorkspace;
    enum class Step : std::uint8_t { kRun, kSkip, kSave };
    const WickContractionWorkspace* owner_ = nullptr;
    const WickContractionWorkspace* alternate_ = nullptr;
    std::span<const Step> steps_;
    // One-based offsets in values_. Zero denotes an ordinary arena slot.
    std::array<std::size_t, Data::kSlots> saved_{};
    Buffer<T> values_;
    bool ready_ = false;
  };

  // Both bindings must agree on invariant leaves. Reset before changing any
  // of them, even in-place. External maps may vary on every call.
  template <auto varies>
  Repeat PrepareRepeat(
      Allocator allocator, std::size_t budget,
      const WickContractionWorkspace* alternate = nullptr) const {
    using Step = typename Repeat::Step;
    static constexpr auto kSteps = [] {
      auto changed = Data::retained;
      for (auto i = 0UZ; i < Data::kLeaves; ++i) {
        changed[i] = varies(i);
      }
      changed[Data::kLeaves] = false;
      std::array<std::size_t, Data::kSlots> last{};
      std::array<Step, Data::steps.size()> out{};
      for (auto i = 0UZ; i < Data::steps.size(); ++i) {
        const auto& s = Data::steps[i];
        last[s.output] = i;
        if constexpr (requires { Data::ExternalStep(i); }) {
          changed[s.output] |= Data::ExternalStep(i);
        }
        changed[s.output] |= changed[s.inputs[0]] || changed[s.inputs[1]];
      }
      for (auto i = 0UZ; i < Data::steps.size(); ++i) {
        const auto& s = Data::steps[i];
        if (!changed[s.output]) {
          out[i] = Step::kSkip;
        }
        for (auto in : s.inputs) {
          if (in > Data::kLeaves && !changed[in]) {
            // A partial sum consumed before its last write cannot be reused.
            if (last[in] >= i || Data::steps[last[in]].output != in) {
              return decltype(out){};
            }
            if (changed[s.output]) {
              out[last[in]] = Step::kSave;
            }
          }
        }
      }
      return out;
    }();
    if ((std::ranges::find(live_, false) != live_.end()) ||
        (alternate && std::ranges::find(alternate->live_, false) !=
                          alternate->live_.end()) ||
        mode_ != WickContractionMode::kValue ||
        (alternate && alternate->mode_ != mode_)) {
      return {};
    }
    Repeat batch;
    std::size_t count = 0;
    for (auto i = 0UZ; i < kSteps.size(); ++i) {
      if (kSteps[i] == Step::kSave) {
        const auto slot = Data::steps[i].output;
        if (alternate &&
            !std::ranges::equal(Shape(slot), alternate->Shape(slot))) {
          return {};
        }
        const auto size = View(slot).Size();
        if (size > budget / sizeof(T) - count) {
          return {};
        }
        batch.saved_[slot] = count + 1;
        count += size;
      }
    }
    if (count) {
      auto buf = Buffer<T>::CreateForOverwrite(allocator, count);
      if (buf) {
        batch.owner_ = this;
        batch.alternate_ = alternate;
        batch.values_ = std::move(buf).Value();
        batch.steps_ = kSteps;
      }
    }
    return batch;
  }
  void Execute(std::span<T> scratch, Repeat& repeat) const
    requires(!requires { Data::ExternalStep(0UZ); })
  {
    ExecuteValues<false>(scratch, nullptr, nullptr, &repeat);
  }
  // A lowered unary node may consume a caller-owned tiled linear map. The
  // original program still determines its operands, coefficient and lifetime.
  template <class Apply>
  void ExecuteExternal(std::span<T> scratch, Apply&& apply,
                       Repeat* repeat = nullptr) const
    requires requires { Data::ExternalStep(0UZ); }
  {
    ExecuteValues<false>(scratch, nullptr, std::forward<Apply>(apply), repeat);
  }
  // Rebind leaf buffers with identical layout/domains/conjugation so compiled
  // einsum plans, panel descriptors, and lookup maps are reused across calls.
  // When `leaf_epochs` is empty, cached expanded leaves are unconditionally
  // invalidated so same-address in-place mutations are never stale. When
  // `leaf_epochs` is provided, a cached leaf is retained only if both its
  // storage pointer/size and caller epoch match.
  void RebindLeaves(std::span<const Binding> inputs,
                    std::span<const std::uint64_t> leaf_epochs = {}) {
    ArrayRequire(packed_.has_value() && inputs.size() == Data::kLeaves,
                 ArrayErrorCode::kLayout);
    ArrayRequire(leaf_epochs.empty() || leaf_epochs.size() == Data::kLeaves,
                 ArrayErrorCode::kShape);
    for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
      ArrayRequire(inputs[leaf].SameLayout(packed_->bindings[leaf]),
                   ArrayErrorCode::kLayout);
      const auto source = inputs[leaf].Storage();
      ArrayRequire(!ArrayRangesOverlap(values_.data(), values_.size_bytes(),
                                       source.data(), source.size_bytes()),
                   ArrayErrorCode::kAliasing);
      CheckExternalBacking(std::as_bytes(source));
      const bool same_backing =
          source.data() == packed_->bindings[leaf].Storage().data() &&
          source.size() == packed_->bindings[leaf].Storage().size() &&
          inputs[leaf].origin_ == packed_->bindings[leaf].origin_;
      packed_->bindings[leaf].RebindStorage(inputs[leaf]);
      if (packed_->expanded_leaf[leaf]) {
        const bool keep = !leaf_epochs.empty() && same_backing &&
                          packed_->has_explicit_epochs &&
                          leaf_epochs[leaf] == packed_->external_epochs[leaf];
        if (!keep) {
          packed_->expanded_valid[leaf] = false;
        }
        if (!leaf_epochs.empty()) {
          packed_->external_epochs[leaf] = leaf_epochs[leaf];
        }
      } else if (!packed_->bindings[leaf].IsPacked()) {
        bound_[leaf] = packed_->bindings[leaf].DenseView();
      }
    }
    packed_->has_explicit_epochs = !leaf_epochs.empty();
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      const auto& spec = Data::steps[step];
      if (!live_[spec.output]) {
        continue;
      }
      if (packed_->slot_sym_active[spec.output]) {
        const auto& rule = packed_->sym_rules[step];
        const auto& grp = packed_->bindings[spec.output].Symmetry().group;
        const auto sa = packed_->bindings[spec.inputs[0]].Symmetry().sector;
        const auto sb =
            (PortCount(step) == 2)
                ? packed_->bindings[spec.inputs[1]].Symmetry().sector
                : std::uint8_t{0};
        const auto new_sec = rule.EvalSector(grp, sa, sb);
        if (spec.first) {
          packed_->bindings[spec.output].SetSymmetrySector(new_sec);
        } else if (kWickSlotUses<Data>.read[spec.output]) {
          ArrayRequire(
              packed_->bindings[spec.output].Symmetry().sector == new_sec,
              ArrayErrorCode::kLayout);
        }
      }
      if (packed_->panels[step]) {
        packed_->panels[step]->Rebind(EffectiveBinding(spec.inputs[0]),
                                      PortCount(step) == 2
                                          ? EffectiveBinding(spec.inputs[1])
                                          : packed_->bindings[spec.inputs[1]]);
      }
    }
    state_ = WickContractionState::kUninitialized;
  }
  // Refresh binary operands only; uncomputed primal outputs become unavailable.
  void ExecuteDerivativeValues(std::span<T> scratch) const {
    ArrayRequire(HasDerivatives(), ArrayErrorCode::kLayout);
    ExecuteValues<true>(scratch);
  }

  // Samples the selected canonical coordinates without projecting summands.
  // Terminal sampling is ordered after the contributing local contractions,
  // which may use their prepared OpenMP schedule.
  bool CanSampleExcitations() const noexcept {
    return sampleable_;
  }
  std::size_t SampleElements(std::size_t root) const {
    ArrayRequire(sampleable_ && root < Data::outputs.size(),
                 ArrayErrorCode::kLayout);
    return sample_counts_[root];
  }
  void ExecuteExcitationSamplesInto(
      const std::array<std::span<T>, Data::outputs.size()>& outputs,
      std::span<T> scratch) const {
    ArrayRequire(sampleable_, ArrayErrorCode::kLayout);
    ArrayRequire(scratch.size() >= scratch_, ArrayErrorCode::kWorkspace);
    for (std::size_t root = 0; root < outputs.size(); ++root) {
      ArrayRequire(outputs[root].size() == sample_counts_[root],
                   ArrayErrorCode::kShape);
    }
    const auto descriptors = std::as_bytes(std::span(&outputs, 1));
    const auto check = [&](std::span<T> write) {
      (void)ArrayMultiply(write.size(), sizeof(T));
      CheckExternalBacking(std::as_bytes(write));
      ArrayRequire(!ArrayRangesOverlap(write.data(), write.size_bytes(),
                                       descriptors.data(), descriptors.size()),
                   ArrayErrorCode::kAliasing);
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        const auto storage =
            packed_ ? packed_->bindings[leaf].Storage() : View(leaf).Storage();
        ArrayRequire(!ArrayRangesOverlap(write.data(), write.size_bytes(),
                                         storage.data(), storage.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    };
    check(scratch);
    for (std::size_t root = 0; root < outputs.size(); ++root) {
      check(outputs[root]);
      ArrayRequire(
          !ArrayRangesOverlap(outputs[root].data(), outputs[root].size_bytes(),
                              scratch.data(), scratch.size_bytes()),
          ArrayErrorCode::kAliasing);
      for (std::size_t other = 0; other < root; ++other) {
        ArrayRequire(!ArrayRangesOverlap(
                         outputs[root].data(), outputs[root].size_bytes(),
                         outputs[other].data(), outputs[other].size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      ValidateStep(step, scratch);
    }
    state_ = WickContractionState::kUninitialized;
    values_[0] = T{1};
    for (const auto slot : Data::zero_outputs) {
      const auto root = Root(slot);
      const auto output =
          root == outputs.size() ? Mutable(slot).Storage() : outputs[root];
      std::fill(output.begin(), output.end(), T{});
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      const auto root = Root(Data::steps[step].output);
      if (root != outputs.size()) {
        SampleStep(step, outputs[root]);
      } else {
        ExecuteStep(step, scratch);
      }
    }
    state_ = WickContractionState::kSamplesReady;
  }

  bool HasDerivatives() const noexcept {
    return mode_ == WickContractionMode::kDerivative;
  }
  std::size_t ShadowElements() const {
    ArrayRequire(HasDerivatives(), ArrayErrorCode::kLayout);
    return shadow_count_;
  }
  std::size_t DerivativeWorkspaceElements() const {
    ArrayRequire(HasDerivatives(), ArrayErrorCode::kLayout);
    return ArraySizeAdd(std::max(scratch_, derivative_scratch_), temporary_);
  }
  template <class V>
  std::span<V> Shadow(std::span<V> bank, std::size_t slot) const {
    ArrayRequire(
        HasDerivatives() && bank.size() == shadow_count_ && slot < Data::kSlots,
        ArrayErrorCode::kWorkspace);
    return bank.subspan(shadow_offsets_[slot], View(slot).Storage().size());
  }
  // Caller initializes leaf directions. Every private tangent is overwritten.
  void JvpInto(std::span<T> directions, std::span<T> scratch) const
    requires DerivativeScalar<T>
  {
    CheckBank(directions, scratch);
    ValidateDerivative();
    Shadow(directions, Data::kLeaves)[0] = T{};
    for (const auto slot : Data::zero_outputs) {
      auto out = Shadow(directions, slot);
      std::fill(out.begin(), out.end(), T{});
    }
    auto work = scratch.subspan(temporary_);
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      const auto& spec = Data::steps[step];
      const auto ports = Ports(step);
      const std::array<std::span<const T>, 2> tangent{
          Shadow(directions, spec.inputs[0]),
          Shadow(directions, spec.inputs[1])};
      auto target = Shadow(directions, spec.output);
      auto temporary = scratch.first(target.size());
      EinsumJvpInto<T>(
          *plans_[step], std::span<const Input>(ports).first(PortCount(step)),
          std::span<const std::span<const T>>(tangent).first(PortCount(step)),
          temporary, work, Coefficient(step));
      for (std::size_t x = 0; x < target.size(); ++x) {
        target[x] = (spec.first ? T{} : target[x]) + temporary[x];
      }
    }
  }
  // Caller zeroes the bank and seeds root slots. Shared uses accumulate.
  void VjpInto(std::span<T> adjoints, std::span<T> scratch) const
    requires DerivativeScalar<T>
  {
    VjpInto<std::array<bool, 0>{}>(adjoints, scratch);
  }
  // A nonempty compile-time mask defines only its selected leaf cotangents;
  // all other bank entries remain scratch, including unselected leaves.
  template <auto active_leaves>
  void VjpInto(std::span<T> adjoints, std::span<T> scratch) const
    requires DerivativeScalar<T>
  {
    CheckBank(adjoints, scratch);
    ValidateDerivative();
    constexpr auto active = [] {
      std::array<bool, Data::kSlots> result{};
      if constexpr (active_leaves.size() == 0) {
        result.fill(true);
      } else {
        static_assert(active_leaves.size() == Data::kLeaves);
        for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
          result[leaf] = active_leaves[leaf];
        }
        for (const auto& producer : Data::steps) {
          result[producer.output] = result[producer.output] ||
                                    result[producer.inputs[0]] ||
                                    result[producer.inputs[1]];
        }
      }
      return result;
    }();
    auto work = scratch.subspan(temporary_);
    for (std::size_t step = Data::steps.size(); step-- > 0;) {
      const auto& spec = Data::steps[step];
      if constexpr (active_leaves.size() != 0) {
        if (!active[spec.inputs[0]] && !active[spec.inputs[1]]) {
          continue;
        }
      }
      const auto ports = Ports(step);
      const std::array<std::span<T>, 2> outputs{
          Shadow(adjoints, spec.inputs[0]), Shadow(adjoints, spec.inputs[1])};
      VjpStep(step, ports, Shadow(std::span<const T>(adjoints), spec.output),
              outputs, work,
              std::array{active[spec.inputs[0]], active[spec.inputs[1]]});
    }
  }
  // Includes changing seeds and both ordinary/directional intermediate bars.
  void VjpJvpInto(std::span<const T> directions, std::span<T> adjoints,
                  std::span<T> directional_adjoints, std::span<T> scratch) const
    requires DerivativeScalar<T>
  {
    CheckBank(directions, scratch);
    CheckBank(adjoints, scratch);
    CheckBank(directional_adjoints, scratch);
    for (const auto a : {std::span<const T>(adjoints),
                         std::span<const T>(directional_adjoints)}) {
      ArrayRequire(
          !ArrayRangesOverlap(a.data(), a.size_bytes(), directions.data(),
                              directions.size_bytes()),
          ArrayErrorCode::kAliasing);
    }
    ArrayRequire(!ArrayRangesOverlap(adjoints.data(), adjoints.size_bytes(),
                                     directional_adjoints.data(),
                                     directional_adjoints.size_bytes()),
                 ArrayErrorCode::kAliasing);
    ValidateDerivative();
    auto work = scratch.subspan(temporary_);
    for (std::size_t step = Data::steps.size(); step-- > 0;) {
      const auto& spec = Data::steps[step];
      const auto ports = Ports(step);
      const std::array<std::span<const T>, 2> tangent{
          Shadow(directions, spec.inputs[0]),
          Shadow(directions, spec.inputs[1])};
      const std::array<std::span<T>, 2> bars{Shadow(adjoints, spec.inputs[0]),
                                             Shadow(adjoints, spec.inputs[1])};
      const std::array<std::span<T>, 2> dbars{
          Shadow(directional_adjoints, spec.inputs[0]),
          Shadow(directional_adjoints, spec.inputs[1])};
      const auto seed = Shadow(std::span<const T>(adjoints), spec.output);
      const auto seed_direction =
          Shadow(std::span<const T>(directional_adjoints), spec.output);
      EinsumVjpJvpInto<T>(
          *plans_[step], std::span<const Input>(ports).first(PortCount(step)),
          std::span<const std::span<const T>>(tangent).first(PortCount(step)),
          seed, seed_direction,
          std::span<const std::span<T>>(dbars).first(PortCount(step)), work,
          Coefficient(step));
      EinsumVjpInto<T>(
          *plans_[step], std::span<const Input>(ports).first(PortCount(step)),
          seed, std::span<const std::span<T>>(bars).first(PortCount(step)),
          work, Coefficient(step));
    }
  }

  std::size_t MetadataBytes() const noexcept {
    return metadata_.Capacity();
  }
  void CheckExternalBacking(std::span<const std::byte> bytes) const {
    ArrayRequire(
        !ArrayRangesOverlap(bytes.data(), bytes.size(), this, sizeof(*this)) &&
            !ArrayRangesOverlap(bytes.data(), bytes.size(), values_.data(),
                                values_.size_bytes()) &&
            !metadata_.Overlaps(bytes),
        ArrayErrorCode::kAliasing);
    if (packed_) {
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        if (packed_->expanded_leaf[leaf]) {
          const auto exp = packed_->expanded_buffers[leaf].Span();
          ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size(),
                                           exp.data(), exp.size_bytes()),
                       ArrayErrorCode::kAliasing);
        }
      }
    }
  }

 private:
  struct SlotAnalysis {
    std::array<std::size_t, Data::kSlots> counts{};
    std::array<bool, Data::kSlots> is_canon{};
    std::array<bool, Data::kSlots> is_packed_interm{};
    std::array<std::size_t, Data::kSlots> packed_gcnt{};
    std::array<std::array<std::size_t, Data::kRank>, Data::kSlots>
        packed_shape{};
  };
  static constexpr bool IsBijectiveUnaryStep(std::size_t step) noexcept {
    const auto& spec = Data::steps[step];
    if (PortCount(step) != 1 || spec.ranks[0] != spec.output_rank ||
        spec.output_rank == 0) {
      return false;
    }
    for (std::size_t axis = 0; axis < spec.output_rank; ++axis) {
      std::size_t matches = 0;
      for (std::size_t at = 0; at < spec.output_rank; ++at) {
        matches += (spec.labels[axis] == spec.free_labels[at]);
        if (at != axis && spec.labels[axis] == spec.labels[at]) {
          return false;
        }
      }
      if (matches != 1) {
        return false;
      }
    }
    return true;
  }
  template <class Leaf>
  static SlotAnalysis AnalyzeSlots(
      std::span<const Leaf> inputs,
      std::span<const CanonicalSpec> canonical_outputs,
      std::size_t min_pack_intermediate_elems) {
    SlotAnalysis info{};
    const auto shapes = ShapesOf(inputs);
    info.counts = DenseCounts(shapes);
    if constexpr (std::is_same_v<Leaf, Binding>) {
      ArrayRequire(canonical_outputs.empty() ||
                       canonical_outputs.size() == Data::outputs.size(),
                   ArrayErrorCode::kShape);
      for (std::size_t r = 0; r < canonical_outputs.size(); ++r) {
        if (!canonical_outputs[r].IsCanonical()) {
          continue;
        }
        const auto slot = Data::outputs[r];
        ArrayRequire(slot > Data::kLeaves && Root(slot) == r,
                     ArrayErrorCode::kLayout);
        ArrayRequire(!kWickSlotUses<Data>.read[slot], ArrayErrorCode::kLayout);
        info.is_canon[slot] = true;
        const auto shape = SlotShape(shapes, slot);
        info.counts[slot] = canonical_outputs[r].ElementCount(
            std::span(shape).first(Data::slots[slot].arity));
      }
      if (!canonical_outputs.empty() && min_pack_intermediate_elems > 0) {
        std::array<std::size_t, Data::kSlots> writers{}, first_w{};
        std::array<bool, Data::kSlots> all_cons_canon_unary{};
        all_cons_canon_unary.fill(true);
        std::array<bool, Data::kSlots> has_consumer{};
        for (std::size_t step = 0; step < Data::steps.size(); ++step) {
          const auto& sp = Data::steps[step];
          if (writers[sp.output] == 0) {
            first_w[sp.output] = step;
          }
          ++writers[sp.output];
          const bool ok_u =
              IsBijectiveUnaryStep(step) && info.is_canon[sp.output];
          for (std::size_t p = 0; p < PortCount(step); ++p) {
            const auto in_s = sp.inputs[p];
            has_consumer[in_s] = true;
            if (!ok_u) {
              all_cons_canon_unary[in_s] = false;
            }
          }
        }
        for (std::size_t slot = Data::kLeaves + 1; slot < Data::kSlots;
             ++slot) {
          if (Root(slot) != Data::outputs.size() || writers[slot] != 1 ||
              !has_consumer[slot] || !all_cons_canon_unary[slot] ||
              info.counts[slot] < min_pack_intermediate_elems) {
            continue;
          }
          const auto prod = first_w[slot];
          const auto& sp = Data::steps[prod];
          if (!sp.first || sp.inputs[0] >= Data::kLeaves ||
              (PortCount(prod) == 2 && sp.inputs[1] >= Data::kLeaves)) {
            continue;
          }
          const auto& a = inputs[sp.inputs[0]];
          const auto& b =
              (PortCount(prod) == 2) ? inputs[sp.inputs[1]] : Binding{};
          const bool uses_panels =
              a.IsPacked() || (PortCount(prod) == 2 && b.IsPacked()) ||
              (PortCount(prod) == 2 &&
               WickContractionPanels<
                   T, Data::kRank>::HasSharedContractedReduction(sp, a, b));
          if (!uses_panels) {
            continue;
          }
          WickContractionPanels<T, Data::kRank> probe(
              sp, a, b, PortCount(prod), 64UZ << 20, EinsumExecutionPolicy{});
          std::array<std::size_t, Data::kRank> pg{}, ps{};
          std::size_t pgc = 0;
          if (probe.TryEnablePackedOutput(pg, pgc, ps)) {
            const auto pcount = ArrayProduct(std::span(ps).first(pgc));
            if (pcount < info.counts[slot]) {
              info.is_packed_interm[slot] = true;
              info.packed_gcnt[slot] = pgc;
              info.packed_shape[slot] = ps;
              info.counts[slot] = pcount;
            }
          }
        }
      }
    }
    return info;
  }
  static constexpr auto Dependencies(std::span<const bool> outputs) {
    std::array<bool, Data::kSlots> live{};
    if (outputs.empty()) {
      live.fill(true);
    } else {
      ArrayRequire(outputs.size() == Data::outputs.size(),
                   ArrayErrorCode::kShape);
      live[Data::kLeaves] = true;
      for (auto i = 0UZ; i < outputs.size(); ++i) {
        live[Data::outputs[i]] = outputs[i];
      }
      return WithDependencies(live);
    }
    return live;
  }
  static constexpr auto LayoutFor(
      const std::array<std::size_t, Data::kSlots>& counts,
      WickContractionMode mode, const std::array<bool, Data::kSlots>& live) {
    static_assert(ModuleMemoryElement<T>);
    const auto retained = Retained(mode);
    std::array<ModuleMemorySlot, Data::kSlots> requests{};
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      auto [first, last] = Data::lifetimes[slot];
      if (retained[slot]) {
        last = kWickSlotUses<Data>.end;
      }
      requests[slot] = ModuleMemorySlot::For<T>(
          slot < Data::kLeaves || !live[slot] ? 0 : counts[slot], first, last,
          MemoryPurpose::kPhase, alignof(T));
    }
    return ModuleMemoryPlan<Data::kSlots>::Prepare(requests);
  }
  template <class Leaf>
  void Initialize(std::span<const Leaf> inputs, std::size_t workspace_limit,
                  EinsumExecutionPolicy execution,
                  std::span<const CanonicalSpec> canonical_outputs,
                  std::span<const bool> outputs = {}) {
    live_ = Dependencies(outputs);
    for (auto i = 0UZ; i < outputs.size(); ++i) {
      retained_[Data::outputs[i]] = outputs[i];
    }
    const std::size_t min_pack = std::is_same_v<Leaf, Binding>
                                     ? policy_.min_pack_intermediate_elems
                                     : 0UZ;
    const auto info = AnalyzeSlots(inputs, canonical_outputs, min_pack);
    const auto layout = LayoutFor(info.counts, mode_, live_);
    ArrayRequire(values_.size() == layout.Bytes() / sizeof(T),
                 ArrayErrorCode::kWorkspace);
    for (const auto input : inputs) {
      ArrayRequire(!ArrayRangesOverlap(values_.data(), values_.size_bytes(),
                                       input.Storage().data(),
                                       input.Storage().size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    if constexpr (std::same_as<Leaf, Binding>) {
      packed_->bindings.resize(Data::kSlots);
      packed_->panels.resize(Data::steps.size());
      packed_->canon_unary.resize(Data::steps.size());
    }
    canonical_root_ = info.is_canon;
    packed_interm_ = info.is_packed_interm;
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      if (slot > Data::kLeaves && !live_[slot]) {
        retained_[slot] = false;
        continue;
      }
      const auto arity = Data::slots[slot].arity;
      payload_ranks_[slot] = arity;
      std::size_t size = 1;
      for (std::size_t axis = arity; axis-- > 0;) {
        const auto [leaf, at] = Data::slots[slot].witnesses[axis];
        shapes_[slot][axis] = inputs[leaf].shape()[at];
        ArrayRequire(
            size <= as<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()),
            ArrayErrorCode::kOverflow);
        strides_[slot][axis] = as<std::ptrdiff_t>(size);
        size = ArrayMultiply(size, shapes_[slot][axis]);
      }
      if (slot < Data::kLeaves) {
        if constexpr (std::is_same_v<Leaf, Binding>) {
          packed_->bindings[slot] = inputs[slot];
          if (inputs[slot].IsPacked()) {
            continue;
          }
        }
        const auto source = [&] {
          if constexpr (std::is_same_v<Leaf, Binding>) {
            return inputs[slot].DenseView();
          } else {
            return inputs[slot];
          }
        }();
        std::copy(source.strides().begin(), source.strides().end(),
                  strides_[slot].begin());
        bound_[slot].emplace(source.Storage(), Shape(slot), Strides(slot),
                             source.Origin(), source.IsConjugated());
      } else {
        offsets_[slot] = layout.Layout().offsets[slot] / sizeof(T);
        if (info.is_canon[slot]) {
          canonical_sizes_[slot] = info.counts[slot];
          payload_ranks_[slot] = 1;
          shapes_[slot][0] = info.counts[slot];
          strides_[slot][0] = 1;
          bound_[slot].emplace(
              values_.subspan(offsets_[slot], info.counts[slot]), Shape(slot),
              Strides(slot));
        } else if (info.is_packed_interm[slot]) {
          const auto gcnt = info.packed_gcnt[slot];
          payload_ranks_[slot] = gcnt;
          std::size_t st = 1;
          for (std::size_t g = gcnt; g-- > 0;) {
            shapes_[slot][g] = info.packed_shape[slot][g];
            strides_[slot][g] = as<std::ptrdiff_t>(st);
            st = ArrayMultiply(st, shapes_[slot][g]);
          }
          bound_[slot].emplace(values_.subspan(offsets_[slot], st), Shape(slot),
                               Strides(slot));
        } else {
          bound_[slot].emplace(values_.subspan(offsets_[slot], size),
                               Shape(slot), Strides(slot));
        }
      }
    }
    // Bounded cross-step dense expansion for repeatedly-read pair-packed
    // leaves (never exceeds policy_.operand_cache_bytes; gracefully falls back
    // to panels if the allocator budget rejects allocation).
    if constexpr (std::is_same_v<Leaf, Binding>) {
      if (policy_.operand_cache_bytes > 0) {
        std::array<std::size_t, Data::kLeaves> leaf_uses{};
        for (std::size_t step = 0; step < Data::steps.size(); ++step) {
          const auto& spec = Data::steps[step];
          if (!live_[spec.output]) {
            continue;
          }
          if (spec.inputs[0] < Data::kLeaves) {
            ++leaf_uses[spec.inputs[0]];
          }
          if (PortCount(step) == 2 && spec.inputs[1] < Data::kLeaves) {
            ++leaf_uses[spec.inputs[1]];
          }
        }
        std::size_t remaining = policy_.operand_cache_bytes;
        for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
          const auto& bnd = packed_->bindings[leaf];
          if (!bnd.IsPacked() || leaf_uses[leaf] < policy_.min_expand_uses) {
            continue;
          }
          const auto kind = bnd.PackingKind();
          if (kind != WickPackingKind::kJointPairs &&
              kind != WickPackingKind::kSplitPairs) {
            continue;
          }
          const std::size_t dense_elems = ArrayProduct(bnd.shape());
          if (dense_elems == 0 || dense_elems > remaining / sizeof(T)) {
            continue;
          }
          const std::size_t dense_bytes = dense_elems * sizeof(T);
          auto buf_res = Buffer<T>::CreateForOverwrite(packed_->leaf_allocator,
                                                       dense_elems);
          if (!buf_res) {
            continue;
          }
          packed_->expanded_buffers[leaf] = std::move(buf_res.Value());
          packed_->expanded_leaf[leaf] = true;
          packed_->expanded_valid[leaf] = false;
          packed_->expanded_bytes += dense_bytes;
          remaining -= dense_bytes;
          bound_[leaf].emplace(packed_->expanded_buffers[leaf].Span(),
                               Shape(leaf), Strides(leaf));
        }
      }
    }
    if (HasDerivatives()) {
      for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
        shadow_offsets_[slot] = shadow_count_;
        shadow_count_ = ArraySizeAdd(
            shadow_count_, slot < Data::kLeaves ? inputs[slot].Storage().size()
                                                : info.counts[slot]);
      }
      (void)ArrayMultiply(shadow_count_, sizeof(T));
    }
    if constexpr (std::is_same_v<Leaf, Binding>) {
      packed_->bindings[Data::kLeaves] =
          Binding::Dense(View(Data::kLeaves), {});
    }
    std::array<WickTensorSymmetry<Data::kRank>, Data::kSlots> slot_sym{};
    if constexpr (std::is_same_v<Leaf, Binding>) {
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        slot_sym[leaf] = inputs[leaf].Symmetry();
        packed_->slot_sym_active[leaf] = slot_sym[leaf].IsActive();
      }
      for (std::size_t step = 0; step < Data::steps.size(); ++step) {
        const auto& spec = Data::steps[step];
        const auto [derived, rule_raw] = WickDeriveStepSymmetry<Data::kRank>(
            spec, PortCount(step), slot_sym[spec.inputs[0]],
            slot_sym[spec.inputs[1]]);
        if (spec.first) {
          slot_sym[spec.output] = derived;
          packed_->sym_rules[step] = rule_raw;
          packed_->slot_sym_active[spec.output] = derived.IsActive();
        } else if (packed_->slot_sym_active[spec.output]) {
          auto rule = rule_raw;
          bool matched = false;
          if (derived.IsActive()) {
            if (derived.SameStructure(slot_sym[spec.output]) &&
                derived.sector == slot_sym[spec.output].sector) {
              matched = true;
            } else {
              const auto gd = derived.GlobalDual();
              if (gd.SameStructure(slot_sym[spec.output]) &&
                  gd.sector == slot_sym[spec.output].sector) {
                rule.flip_a = !rule.flip_a;
                rule.flip_b = !rule.flip_b;
                matched = true;
              }
            }
          }
          if (matched) {
            packed_->sym_rules[step] = rule;
          } else {
            packed_->slot_sym_active[spec.output] = false;
            slot_sym[spec.output] = {};
          }
        }
      }
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      const auto& spec = Data::steps[step];
      if (!live_[spec.output]) {
        continue;
      }
      (void)Coefficient(step);
      if constexpr (std::is_same_v<Leaf, Binding>) {
        ArrayRequire(
            spec.inputs[0] < Data::kSlots && spec.inputs[1] < Data::kSlots &&
                spec.output > Data::kLeaves && spec.output < Data::kSlots &&
                spec.output != spec.inputs[0] && spec.output != spec.inputs[1],
            ArrayErrorCode::kLayout);
        const auto a = EffectiveBinding(spec.inputs[0]);
        const auto b = PortCount(step) == 2 ? EffectiveBinding(spec.inputs[1])
                                            : packed_->bindings[spec.inputs[1]];
        const auto bind = [&](std::span<const IndexSpace> domains) {
          if (spec.first) {
            auto bnd = Binding::Dense(View(spec.output), domains);
            if (packed_->slot_sym_active[spec.output]) {
              bnd = bnd.WithSymmetry(slot_sym[spec.output]);
            }
            packed_->bindings[spec.output] = bnd;
          } else {
            ArrayRequire(std::ranges::equal(
                             packed_->bindings[spec.output].Domains(), domains),
                         ArrayErrorCode::kShape);
          }
        };
        const bool a_packed =
            a.IsPacked() && !(spec.inputs[0] < Data::kLeaves &&
                              packed_->expanded_leaf[spec.inputs[0]]);
        const bool b_packed = PortCount(step) == 2 && b.IsPacked() &&
                              !(spec.inputs[1] < Data::kLeaves &&
                                packed_->expanded_leaf[spec.inputs[1]]);
        if (info.is_canon[spec.output]) {
          if (IsBijectiveUnaryStep(step)) {
            std::pmr::polymorphic_allocator<
                WickCanonicalUnaryKernel<T, Data::kRank>>
                uowner(&packed_->resource);
            packed_->canon_unary[step] = uowner.template new_object<
                WickCanonicalUnaryKernel<T, Data::kRank>>(
                spec, a, canonical_outputs[Root(spec.output)], execution,
                &packed_->resource);
            continue;
          }
          WickContractionPanels<T, Data::kRank> panel(
              spec, a, b, PortCount(step), workspace_limit, execution,
              &packed_->resource);
          panel.SetCanonicalOutput(canonical_outputs[Root(spec.output)]);
          std::pmr::polymorphic_allocator<WickContractionPanels<T, Data::kRank>>
              owner(&packed_->resource);
          packed_->panels[step] =
              owner.template new_object<WickContractionPanels<T, Data::kRank>>(
                  std::move(panel));
          scratch_ =
              std::max(scratch_, packed_->panels[step]->WorkspaceElements());
          continue;
        }
        const bool has_sym =
            WickContractionPanels<T, Data::kRank>::IsBeneficialForSymmetry(
                spec, a, b, PortCount(step));
        const bool use_panels =
            info.is_packed_interm[spec.output] || a_packed || b_packed ||
            has_sym ||
            (PortCount(step) == 2 &&
             WickContractionPanels<
                 T, Data::kRank>::HasSharedContractedReduction(spec, a, b));
        if (use_panels) {
          WickContractionPanels<T, Data::kRank> panel(
              spec, a, b, PortCount(step), workspace_limit, execution,
              &packed_->resource);
          if (info.is_packed_interm[spec.output]) {
            std::array<std::size_t, Data::kRank> pg{}, ps{};
            std::size_t pgc = 0;
            ArrayRequire(panel.TryEnablePackedOutput(pg, pgc, ps),
                         ArrayErrorCode::kLayout);
            auto bnd = Binding::Packed(View(spec.output), panel.OutputDomains(),
                                       std::span(pg).first(pgc));
            if (packed_->slot_sym_active[spec.output]) {
              bnd = bnd.WithSymmetry(slot_sym[spec.output]);
            }
            packed_->bindings[spec.output] = bnd;
          } else {
            bind(panel.OutputDomains());
          }
          std::pmr::polymorphic_allocator<WickContractionPanels<T, Data::kRank>>
              owner(&packed_->resource);
          packed_->panels[step] =
              owner.template new_object<WickContractionPanels<T, Data::kRank>>(
                  std::move(panel));
          scratch_ =
              std::max(scratch_, packed_->panels[step]->WorkspaceElements());
          continue;
        }
        const auto domains = WickContractionPanels<T, Data::kRank>::DomainsFor(
            spec, a, b, PortCount(step));
        bind(std::span(domains).first(spec.output_rank));
      }
      auto ports = Ports(step);
      const auto count = PortCount(step);
      const auto axes = std::span(spec.labels);
      const std::array<std::span<const int>, 2> labels{
          axes.first(spec.ranks[0]),
          axes.subspan(spec.ranks[0], spec.ranks[1])};
      constexpr std::array order{std::pair{1UZ, 2UZ}};
      plans_[step].emplace(metadata_.GetAllocator(),
                           std::span(labels).first(count),
                           std::span(spec.free_labels).first(spec.output_rank),
                           std::span(order).first(count - 1),
                           std::span<const Input>(ports).first(count),
                           workspace_limit, execution, Strides(spec.output));
      scratch_ = std::max(scratch_, plans_[step]->WorkspaceElements());
      if constexpr (DerivativeScalar<T>) {
        if (HasDerivatives()) {
          derivative_scratch_ = std::max(
              derivative_scratch_,
              EinsumVjpJvpWorkspaceElements(
                  *plans_[step],
                  std::span<const Input>(ports).first(PortCount(step))));
          temporary_ = std::max(temporary_, View(spec.output).Size());
        }
      }
    }
    if constexpr (std::is_same_v<Leaf, Binding>) {
      auto left = std::min(workspace_limit, 4UZ * 1024 * 1024);
      for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
        if (packed_->bindings[slot].IsPacked()) {
          packed_->bindings[slot].PrepareMaps(packed_->maps, &packed_->resource,
                                              left);
        }
      }
    }
    sampleable_ = outputs.empty() && PrepareSamples();
  }
  static std::size_t Root(std::size_t slot) {
    for (std::size_t root = 0; root < Data::outputs.size(); ++root) {
      if (Data::outputs[root] == slot) {
        return root;
      }
    }
    return Data::outputs.size();
  }
  bool PrepareSamples() {
    for (std::size_t root = 0; root < Data::outputs.size(); ++root) {
      const auto slot = Data::outputs[root];
      const auto arity = Data::slots[slot].arity;
      if (slot <= Data::kLeaves || Root(slot) != root || arity % 2 ||
          canonical_root_[slot] ||
          (sample_layout_ == WickSampleLayout::kJointExchange && arity > 4)) {
        return false;
      }
      const auto rank = arity / 2;
      sample_counts_[root] = 1;
      if (!rank) {
        continue;
      }
      const auto no = shapes_[slot][0], nv = shapes_[slot][rank];
      for (std::size_t axis = 0; axis < rank; ++axis) {
        if (shapes_[slot][axis] != no || shapes_[slot][axis + rank] != nv) {
          return false;
        }
      }
      if (sample_layout_ == WickSampleLayout::kJointExchange && rank == 2) {
        sample_counts_[root] =
            PairCount(ArrayMultiply(no, nv), PairKind::kSymmetric);
      } else {
        sample_counts_[root] =
            no < rank || nv < rank
                ? 0
                : ArrayMultiply(WickCombinationCount(no, rank),
                                WickCombinationCount(nv, rank));
      }
      (void)ArrayMultiply(sample_counts_[root], sizeof(T));
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      const auto& spec = Data::steps[step];
      for (std::size_t port = 0; port < PortCount(step); ++port) {
        if (Root(spec.inputs[port]) != Data::outputs.size()) {
          return false;
        }
      }
      if (Root(spec.output) == Data::outputs.size()) {
        continue;
      }
      if (PortCount(step) != 1 || spec.ranks[0] != spec.output_rank) {
        return false;
      }
      for (std::size_t axis = 0; axis < spec.output_rank; ++axis) {
        std::size_t matches = 0;
        for (std::size_t at = 0; at < spec.output_rank; ++at) {
          matches += spec.labels[axis] == spec.free_labels[at];
          if (at != axis && spec.labels[axis] == spec.labels[at]) {
            return false;
          }
        }
        if (matches != 1) {
          return false;
        }
      }
    }
    return true;
  }
  void SampleStep(std::size_t step, std::span<T> output) const {
    if (packed_ && packed_->bindings[Data::steps[step].inputs[0]].IsPacked()) {
      SampleStepImpl<true>(step, output);
    } else {
      SampleStepImpl<false>(step, output);
    }
  }
  template <bool packed_source>
  void SampleStepImpl(std::size_t step, std::span<T> output) const {
    if (output.empty()) {
      return;
    }
    const auto& spec = Data::steps[step];
    const auto rank = spec.output_rank / 2;
    const auto source = [&] {
      if constexpr (packed_source) {
        return packed_->bindings[spec.inputs[0]];
      } else {
        return Ports(step)[0];
      }
    }();
    const auto alpha = Coefficient(step);
    if (alpha == T{}) {
      for (auto& target : output) {
        target = spec.first ? T{} : T{1} * target;
      }
      return;
    }
    std::array<std::ptrdiff_t, Data::kRank> strides{};
    std::array<std::size_t, Data::kRank> source_axes{};
    for (std::size_t axis = 0; axis < spec.output_rank; ++axis) {
      for (std::size_t at = 0; at < spec.output_rank; ++at) {
        if (spec.labels[axis] == spec.free_labels[at]) {
          if constexpr (packed_source) {
            source_axes[axis] = at;
          } else {
            strides[at] = source.strides()[axis];
          }
        }
      }
    }
    std::array<std::size_t, Data::kRank> coordinates{};
    if constexpr (!packed_source && Data::kRank >= 4) {
      if (sample_layout_ == WickSampleLayout::kJointExchange && rank == 2) {
        const auto no = shapes_[spec.output][0], nv = shapes_[spec.output][2];
        auto next = output.begin();
        for (std::size_t i = 0; i < no; ++i) {
          for (std::size_t a = 0; a < nv; ++a) {
            const auto row = as<std::ptrdiff_t>(i) * strides[0] +
                             as<std::ptrdiff_t>(a) * strides[2];
            for (std::size_t j = 0; j <= i; ++j) {
              const auto base = row + as<std::ptrdiff_t>(j) * strides[1];
              for (std::size_t b = 0; b < (j == i ? a + 1 : nv); ++b) {
                const auto value =
                    alpha *
                    source.Read(base + as<std::ptrdiff_t>(b) * strides[3]);
                *next = spec.first ? value : value + T{1} * *next;
                ++next;
              }
            }
          }
        }
        return;
      }
    }
    for (std::size_t axis = 0; axis < rank; ++axis) {
      coordinates[axis] = coordinates[axis + rank] = axis;
    }
    std::ptrdiff_t hole_offset = 0, particle_offset = 0;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      hole_offset += as<std::ptrdiff_t>(axis) * strides[axis];
      particle_offset += as<std::ptrdiff_t>(axis) * strides[axis + rank];
    }
    const auto initial_particle_offset = particle_offset;
    const auto advance = [&](std::size_t begin, std::size_t extent,
                             std::ptrdiff_t& offset) {
      for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto limit =
            axis + 1 == rank ? extent : coordinates[begin + axis + 1];
        if (coordinates[begin + axis] + 1 < limit) {
          ++coordinates[begin + axis];
          // Each coordinate update stays inside the validated affine view.
          offset += strides[begin + axis];
          for (std::size_t lower = 0; lower < axis; ++lower) {
            offset += (as<std::ptrdiff_t>(lower) -
                       as<std::ptrdiff_t>(coordinates[begin + lower])) *
                      strides[begin + lower];
            coordinates[begin + lower] = lower;
          }
          return true;
        }
      }
      return false;
    };
    for (auto& target : output) {
      const auto value = alpha * [&] {
        if constexpr (packed_source) {
          std::array<std::size_t, Data::kRank> input_coordinates{};
          for (std::size_t axis = 0; axis < spec.output_rank; ++axis) {
            input_coordinates[axis] = coordinates[source_axes[axis]];
          }
          const auto raw =
              source.Read(std::span(input_coordinates).first(spec.output_rank));
          return spec.conjugates[0] ? ArrayConjugate(raw) : raw;
        } else {
          return source.Read(hole_offset + particle_offset);
        }
      }();
      target = spec.first
                   ? value
                   : (alpha == T{} ? T{1} * target : value + T{1} * target);
      if (rank && !advance(rank, shapes_[spec.output][rank], particle_offset)) {
        for (std::size_t axis = 0; axis < rank; ++axis) {
          coordinates[axis + rank] = axis;
        }
        particle_offset = initial_particle_offset;
        (void)advance(0, shapes_[spec.output][0], hole_offset);
      }
    }
  }
  static constexpr auto DerivativeValues() {
    std::array<bool, Data::kSlots> needed{};
    for (const auto& step : Data::steps) {
      if (step.inputs[1] != Data::kLeaves) {
        for (const auto input : step.inputs) {
          needed[input] = true;
        }
      }
    }
    return WithDependencies(needed);
  }
  static constexpr auto WithDependencies(
      std::array<bool, Data::kSlots> needed) {
    for (std::size_t step = Data::steps.size(); step-- > 0;) {
      const auto& spec = Data::steps[step];
      if (needed[spec.output]) {
        for (const auto input : spec.inputs) {
          needed[input] = true;
        }
      }
    }
    return needed;
  }
  Binding EffectiveBinding(std::size_t slot) const {
    const auto& orig = packed_->bindings[slot];
    if (slot < Data::kLeaves && packed_->expanded_leaf[slot]) {
      auto dense = Binding::Dense(View(slot), orig.Domains());
      if (orig.HasSymmetry()) {
        dense = dense.WithSymmetry(orig.Symmetry());
      }
      return dense;
    }
    return orig;
  }
  void ValidateStep(std::size_t step, std::span<T> scratch) const {
    if (packed_ && packed_->canon_unary[step]) {
      return;
    }
    if (packed_ && packed_->panels[step]) {
      const auto& spec = Data::steps[step];
      packed_->panels[step]->Validate(EffectiveBinding(spec.inputs[0]),
                                      PortCount(step) == 2
                                          ? EffectiveBinding(spec.inputs[1])
                                          : packed_->bindings[spec.inputs[1]],
                                      Mutable(spec.output), scratch);
      return;
    }
    const auto ports = Ports(step);
    (void)plans_[step]->ValidateExecution(
        std::span<const Input>(ports).first(PortCount(step)),
        Mutable(Data::steps[step].output), scratch, Coefficient(step));
  }
  // Pairs exchanged by (1-P)(1-Q), in the order of the four actual
  // summands. Layout or equal dimensions alone cannot justify this shortcut.
  static consteval auto ExchangeAxes() {
    std::array<std::array<std::uint8_t, 4>, Data::steps.size()> groups{};
    for (auto i = 0UZ; i + 3 < Data::steps.size(); ++i) {
      const auto& s = Data::steps[i];
      if (s.inputs[1] != Data::kLeaves || s.ranks[0] != 4 ||
          s.output_rank != 4 || s.conjugates[0] || s.imaginary != 0 ||
          (s.real != 1 && s.real != -1 && s.real != .5 && s.real != -.5)) {
        continue;
      }
      bool valid = true;
      for (auto j = 0UZ; j < 4; ++j) {
        const auto& t = Data::steps[i + j];
        if (t.output != s.output || t.inputs != s.inputs ||
            t.ranks != s.ranks || t.output_rank != 4 || t.conjugates[0] ||
            t.imaginary != 0 ||
            t.real != (j == 1 || j == 2 ? -s.real : s.real) || (j && t.first) ||
            t.labels != s.labels) {
          valid = false;
        }
      }
      if (!valid || !IsBijectiveUnaryStep(i)) {
        continue;
      }
      // The second and third terms swap disjoint pairs. Verify the
      // combined term as well, even if all four axes have the same size.
      std::array<std::uint8_t, 4> order{0, 1, 2, 3};
      const auto mid =
          std::partition(order.begin(), order.end(), [&](auto axis) {
            return s.free_labels[axis] != Data::steps[i + 2].free_labels[axis];
          });
      if (mid != order.begin() + 2) {
        continue;
      }
      auto labels = s.free_labels;
      std::swap(labels[order[0]], labels[order[1]]);
      if (labels != Data::steps[i + 2].free_labels) {
        continue;
      }
      std::swap(labels[order[2]], labels[order[3]]);
      if (labels != Data::steps[i + 3].free_labels) {
        continue;
      }
      std::swap(labels[order[0]], labels[order[1]]);
      if (labels != Data::steps[i + 1].free_labels) {
        continue;
      }
      groups[i] = order;
      i += 3;
    }
    return groups;
  }
  // A scalar multiple of (1-P)(1-Q) remains odd in the last two
  // axes if one of the two swaps acts exactly on those axes.
  static consteval auto OddSpectators() {
    constexpr auto swaps = ExchangeAxes();
    std::array<bool, Data::steps.size()> odd{};
    for (auto i = 5UZ; i < odd.size(); ++i) {
      if (!Data::ExternalStep(i)) {
        continue;
      }
      const auto& axes = swaps[i - 5];
      const auto& exchange = Data::steps[i - 5];
      const auto& scale = Data::steps[i - 1];
      if (axes[0] == axes[1] || (axes[0] < 2) != (axes[1] < 2) ||
          !exchange.first || !scale.first ||
          scale.ranks != std::array{0UZ, 4UZ} || scale.output_rank != 4 ||
          scale.inputs[1] != exchange.output ||
          Data::steps[i].inputs[0] != scale.output) {
        continue;
      }
      odd[i] = true;
      for (auto k = 0UZ; k < 4; ++k) {
        odd[i] &=
            scale.labels[k] == as<int>(k) && scale.free_labels[k] == as<int>(k);
      }
    }
    return odd;
  }
  bool ExecuteExchange(std::size_t step) const {
    if constexpr (Data::kAxes >= 4 && Data::steps.size() >= 4 &&
                  (std::same_as<T, double> ||
                   std::same_as<T, std::complex<double>>)) {
      static constexpr auto kGroups = ExchangeAxes();
      const auto& axes = kGroups[step];
      if (axes[0] == axes[1] || mode_ != WickContractionMode::kValue) {
        return false;
      }
      for (auto i = step; i <= step + 3; ++i) {
        if (!plans_[i]) {
          return false;
        }
        if constexpr (requires { Data::ExternalStep(i); }) {
          if (Data::ExternalStep(i)) {
            return false;
          }
        }
      }
      const auto& s = Data::steps[step];
      const auto in = View(s.inputs[0]);
      if (in.Size() < 32768 || !in.IsContiguous() || in.IsConjugated()) {
        return false;
      }
      const auto out = Mutable(s.output);
      std::array<std::size_t, 4> a{}, b{};
      for (auto i = 0UZ; i < 4; ++i) {
        const auto j = axes[i];
        auto k = 0UZ;
        while (s.labels[k] != s.free_labels[j]) {
          ++k;
        }
        a[i] = as<std::size_t>(in.strides()[k]);
        b[i] = as<std::size_t>(out.strides()[j]);
      }
      const auto& policy = policy_.einsum;
      WickPairedPermutation(
          in.data(), out.data(), out.shape()[axes[0]], out.shape()[axes[2]], a,
          b,
          policy.threading == EinsumThreading::kSerial ? 1 : policy.max_threads,
          s.real, s.first);
      return true;
    }
    return false;
  }
  void ExecuteStep(std::size_t step, std::span<T> scratch,
                   WickExecutionProfile* profile = nullptr,
                   const Repeat* reuse = nullptr) const {
    WickStepProfile local_prof{};
    WickStepProfile* sp = nullptr;
    if (profile) {
      sp = (step < profile->per_step.size()) ? &profile->per_step[step]
                                             : &local_prof;
      sp->step_index = step;
    }
    if (packed_ && packed_->canon_unary[step]) {
      const auto& spec = Data::steps[step];
      const auto before = sp ? *sp : WickStepProfile{};
      const auto in_slot = spec.inputs[0];
      const auto dst =
          values_.subspan(offsets_[spec.output], canonical_sizes_[spec.output]);
      packed_->canon_unary[step]->Execute(EffectiveBinding(in_slot), dst,
                                          Coefficient(step),
                                          spec.first ? T{} : T{1}, sp);
      if (profile) {
        profile->einsum_steps += 1;
        profile->einsum_total_seconds +=
            (sp->total_seconds - before.total_seconds);
        profile->executed_sym_blocks +=
            (sp->executed_sym_blocks - before.executed_sym_blocks);
        profile->skipped_sym_blocks +=
            (sp->skipped_sym_blocks - before.skipped_sym_blocks);
      }
      return;
    }
    if (packed_ && packed_->panels[step]) {
      const auto& spec = Data::steps[step];
      const auto before = sp ? *sp : WickStepProfile{};
      packed_->panels[step]->Execute(
          EffectiveBinding(spec.inputs[0]),
          PortCount(step) == 2 ? EffectiveBinding(spec.inputs[1])
                               : packed_->bindings[spec.inputs[1]],
          Mutable(spec.output), scratch, Coefficient(step),
          spec.first ? T{} : T{1}, sp);
      if (profile) {
        profile->panel_steps += 1;
        if (sp->multiplicity > 1) {
          profile->k_reduced_steps += 1;
        }
        if (sp->has_free_groups) {
          profile->free_reduced_steps += 1;
        }
        profile->panel_total_seconds +=
            (sp->total_seconds - before.total_seconds);
        profile->decode_seconds += (sp->decode_seconds - before.decode_seconds);
        profile->pack_a_seconds += (sp->pack_a_seconds - before.pack_a_seconds);
        profile->pack_b_seconds += (sp->pack_b_seconds - before.pack_b_seconds);
        profile->gemm_seconds += (sp->gemm_seconds - before.gemm_seconds);
        profile->scatter_seconds +=
            (sp->scatter_seconds - before.scatter_seconds);
        profile->gemm_calls += (sp->gemm_calls - before.gemm_calls);
        profile->pack_a_elements +=
            (sp->pack_a_elements - before.pack_a_elements);
        profile->pack_b_elements +=
            (sp->pack_b_elements - before.pack_b_elements);
        profile->scatter_elements +=
            (sp->scatter_elements - before.scatter_elements);
        profile->executed_sym_blocks +=
            (sp->executed_sym_blocks - before.executed_sym_blocks);
        profile->skipped_sym_blocks +=
            (sp->skipped_sym_blocks - before.skipped_sym_blocks);
        profile->nominal_gemm_muls += as<std::uint64_t>(sp->batch_size) *
                                      sp->m_full * sp->n_full * sp->k_full;
        profile->actual_gemm_muls +=
            (sp->actual_gemm_muls - before.actual_gemm_muls);
      }
      return;
    }
    const auto ports = Ports(step, reuse);
    const auto& spec = Data::steps[step];
    const auto inputs = std::span<const Input>(ports).first(PortCount(step));
    const auto output = Mutable(spec.output);
    const auto execute = [&] {
      WickExecuteValueInto<T>(*plans_[step], inputs, output, scratch,
                              Coefficient(step), spec.first);
    };
    if (profile) {
      const Timer<> te;
      execute();
      const double dt = te.Elapsed().wall;
      sp->inputs = inputs.size();
      sp->output_rank = spec.output_rank;
      sp->used_panels = false;
      sp->total_seconds += dt;
      profile->einsum_steps += 1;
      profile->einsum_total_seconds += dt;
      return;
    }
    execute();
  }
  template <bool derivatives_only, class Apply = std::nullptr_t>
  void ExecuteValues(std::span<T> scratch,
                     WickExecutionProfile* profile = nullptr,
                     Apply&& external = nullptr,
                     Repeat* repeat = nullptr) const {
    using Step = typename Repeat::Step;
    if (repeat && !*repeat) {
      repeat = nullptr;
    }
    ArrayRequire(
        !repeat || this == repeat->owner_ || this == repeat->alternate_,
        ArrayErrorCode::kLayout);
    const bool reuse = repeat && std::exchange(repeat->ready_, false);
    auto saved = repeat ? repeat->values_.Span() : std::span<T>{};
    // Dense steps can read the saved data in place. Packed steps also use
    // their prepared panel bindings and need the original storage.
    const auto* pinned = reuse && !packed_ ? repeat : nullptr;
    const Timer<> val_timer;
    constexpr auto needed = DerivativeValues();
    ArrayRequire(scratch.size() >= scratch_, ArrayErrorCode::kWorkspace);
    CheckExternalBacking(std::as_bytes(scratch));
    if (packed_) {
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        const auto source = packed_->bindings[leaf].Storage();
        ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                         source.data(), source.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      if (live_[Data::steps[step].output]) {
        ValidateStep(step, scratch);
      }
    }
    if (profile) {
      profile->validate_seconds += val_timer.Elapsed().wall;
    }
    if (packed_) {
      const int expand_threads =
          (policy_.einsum.threading == EinsumThreading::kSerial)
              ? 1
              : policy_.einsum.max_threads;
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        if (!packed_->expanded_leaf[leaf]) {
          continue;
        }
        if (packed_->expanded_valid[leaf]) {
          if (profile) {
            ++profile->operand_cache_hits;
          }
        } else {
          const Timer<> t_exp;
          packed_->bindings[leaf].ExpandToDenseInto(
              packed_->expanded_buffers[leaf].Span(), expand_threads);
          packed_->expanded_valid[leaf] = true;
          if (profile) {
            profile->expand_seconds += t_exp.Elapsed().wall;
            ++profile->operand_cache_misses;
          }
        }
      }
    }
    // The private scalar has a real backing allocation and is not a leaf.
    state_ = WickContractionState::kUninitialized;
    values_[0] = T{1};
    for (const auto slot : Data::zero_outputs) {
      if (!live_[slot]) {
        continue;
      }
      if constexpr (derivatives_only) {
        if (!needed[slot]) {
          continue;
        }
      }
      const auto output = Mutable(slot).Storage();
      std::fill(output.begin(), output.end(), T{});
    }
    for (std::size_t step = 0; step < Data::steps.size(); ++step) {
      if (!live_[Data::steps[step].output]) {
        continue;
      }
      if constexpr (derivatives_only) {
        if (!needed[Data::steps[step].output]) {
          continue;
        }
      }
      if constexpr (!std::same_as<std::remove_cvref_t<Apply>, std::nullptr_t>) {
        if (Data::ExternalStep(step)) {
          const auto& spec = Data::steps[step];
          const auto in = View(spec.inputs[0], pinned);
          const auto out = Mutable(spec.output);
          const auto beta = spec.first ? T{} : T{1};
          if constexpr (std::invocable<Apply&, Input, NDArray<T>, T, T>) {
            external(in, out, Coefficient(step), beta);
          } else {
            static constexpr auto kOdd = OddSpectators();
            external(in, out, Coefficient(step), beta, kOdd[step]);
          }
          continue;
        }
      }
      if (!repeat && !profile && ExecuteExchange(step)) {
        step += 3;
        continue;
      }
      const auto action = repeat ? repeat->steps_[step] : Step::kRun;
      if (!reuse || action == Step::kRun) {
        ExecuteStep(step, scratch, profile, pinned);
      }
      if (!pinned && action == Step::kSave) {
        const auto block = Mutable(Data::steps[step].output).Storage();
        ArrayRequire(saved.size() >= block.size(), ArrayErrorCode::kWorkspace);
        if (reuse) {
          std::ranges::copy(saved.first(block.size()), block.begin());
        } else {
          std::ranges::copy(block, saved.begin());
        }
        saved = saved.subspan(block.size());
      }
    }
    if (repeat) {
      repeat->ready_ = true;
    }
    if (packed_ && !packed_->has_explicit_epochs) {
      packed_->expanded_valid.fill(false);
    }
    state_ = derivatives_only ? WickContractionState::kDerivativeReady
                              : WickContractionState::kReady;
  }
  static constexpr auto Retained(WickContractionMode mode) {
    ArrayRequire(
        mode == WickContractionMode::kValue ||
            (mode == WickContractionMode::kDerivative && DerivativeScalar<T>),
        ArrayErrorCode::kLayout);
    return mode == WickContractionMode::kDerivative
               ? kWickSlotUses<Data>.derivative
               : Data::retained;
  }
  template <class V>
  void CheckBank(std::span<V> bank, std::span<T> scratch) const {
    ArrayRequire(bank.size() == ShadowElements() &&
                     scratch.size() >= DerivativeWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    for (const auto bytes : {std::as_bytes(bank), std::as_bytes(scratch)}) {
      CheckExternalBacking(bytes);
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        const auto storage = View(leaf).Storage();
        ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size(),
                                         storage.data(), storage.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
    ArrayRequire(!ArrayRangesOverlap(bank.data(), bank.size_bytes(),
                                     scratch.data(), scratch.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  void ValidateDerivative() const
    requires DerivativeScalar<T>
  {
    ArrayRequire(
        HasDerivatives() && state_ != WickContractionState::kUninitialized,
        ArrayErrorCode::kLayout);
    // The constructor owns the leaf descriptors and plan layouts. CheckBank
    // checks both write ranges against the complete arena and object backing.
    // Only the actual thread/backend state can still change before execution.
    for (const auto& plan : plans_) {
      const EinsumDerivative<T, 0, 0> call{*plan, {}};
      call.ValidateBackend();
    }
  }
  // Outer preflight proves disjoint bank slices and immutable plan metadata.
  void VjpStep(std::size_t step, const std::array<Input, 2>& ports,
               std::span<const T> seed,
               const std::array<std::span<T>, 2>& outputs, std::span<T> work,
               std::array<bool, 2> active) const
    requires DerivativeScalar<T>
  {
    const auto& spec = Data::steps[step];
    const auto inputs = std::span<const Input>(ports).first(PortCount(step));
    const auto bars =
        std::span<const std::span<T>>(outputs).first(PortCount(step));
    const EinsumDerivative<T, 0, 0> call{*plans_[step], inputs};
    const auto alpha = Coefficient(step);
    // Unusual hand-written recipes retain the ordinary checked interface.
    if (spec.output <= Data::kLeaves || spec.output == spec.inputs[0] ||
        spec.output == spec.inputs[1]) {
      call.Vjp(seed, bars, work, alpha, &BlasGemm<T>);
      return;
    }
    if (seed.empty() || alpha == T{}) {
      return;
    }
    if (inputs.size() == 1 && plans_[step]->Steps() == 0 &&
        inputs[0].IsContiguous()) {
      if (active[0]) {
        call.template SeedOwnedUnaryRoot<Data::kRank>(seed, outputs[0], alpha);
      }
      return;
    }
    const auto nodes = inputs.size() + plans_[step]->Steps();
    const auto primal = call.Prefix(nodes),
               leaf = call.Prefix(inputs.size(), true);
    auto scratch = work.subspan(2 * primal + leaf);
    const auto no_direction = [](std::size_t) { return std::span<const T>{}; };
    call.template Forward<false>(work, scratch, no_direction, &BlasGemm<T>);
    std::fill(work.begin() + primal, work.begin() + 2 * primal + leaf, T{});
    // A compiled one/two-input path ends at its last node.
    call.SeedRoot(seed, call.Gradient(nodes - 1, work, primal, leaf), alpha);
    const auto read = [&](std::size_t i) { return call.Value(i, work); };
    const auto adjoint = [&](std::size_t i) {
      return call.Gradient(i, work, primal, leaf);
    };
    const auto activity = std::span<const bool>(active).first(inputs.size());
    if (inputs.size() == 2 && nodes == inputs.size() + 1) {
      call.template ReverseNode<true>(nodes - 1, read, adjoint(nodes - 1),
                                      adjoint, scratch, &BlasGemm<T>, activity);
    } else {
      for (auto at = nodes; at-- > inputs.size();) {
        call.ReverseNode(at, read, adjoint(at), adjoint, scratch, &BlasGemm<T>,
                         activity);
      }
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (!active[i]) {
        continue;
      }
      const auto source = adjoint(i);
      for (std::size_t at = 0; at < source.size(); ++at) {
        if (source[at] != T{}) {
          outputs[i][at] += source[at];
        }
      }
    }
  }
  Input View(std::size_t slot, const Repeat* repeat = nullptr) const {
    if (repeat && repeat->saved_[slot]) {
      return bound_[slot]->Rebind(repeat->values_.Span().subspan(
          repeat->saved_[slot] - 1, bound_[slot]->Size()));
    }
    return *bound_[slot];
  }
  static constexpr std::size_t PortCount(std::size_t step) {
    return Data::steps[step].inputs[1] == Data::kLeaves ? 1 : 2;
  }
  template <class Leaf>
  static constexpr LeafShapes ShapesOf(std::span<const Leaf> inputs) {
    ArrayRequire(inputs.size() == Data::kLeaves, ArrayErrorCode::kShape);
    LeafShapes shapes{};
    for (auto i = 0UZ; i < inputs.size(); ++i) {
      shapes[i] = inputs[i].shape();
    }
    return shapes;
  }
  static constexpr auto SlotShape(const LeafShapes& shapes, std::size_t i) {
    std::array<std::size_t, Data::kRank> shape{};
    const auto& slot = Data::slots[i];
    ArrayRequire(slot.arity <= Data::kRank, ArrayErrorCode::kShape);
    for (auto axis = 0UZ; axis < slot.arity; ++axis) {
      const auto [leaf, at] = slot.witnesses[axis];
      ArrayRequire(leaf < Data::kLeaves && at < shapes[leaf].size(),
                   ArrayErrorCode::kShape);
      shape[axis] = shapes[leaf][at];
    }
    return shape;
  }
  static constexpr auto DenseCounts(const LeafShapes& shapes) {
    std::array<std::size_t, Data::kSlots> counts{};
    for (auto i = 0UZ; i < Data::kSlots; ++i) {
      const auto shape = SlotShape(shapes, i);
      const auto axes = std::span(shape).first(Data::slots[i].arity);
      if (i < Data::kLeaves) {
        ArrayRequire(std::ranges::equal(shapes[i], axes),
                     ArrayErrorCode::kShape);
      }
      counts[i] = ArrayProduct(axes);
    }
    return counts;
  }
  std::span<const std::size_t> Shape(std::size_t slot) const {
    return std::span(shapes_[slot]).first(payload_ranks_[slot]);
  }
  std::span<const std::ptrdiff_t> Strides(std::size_t slot) const {
    return std::span(strides_[slot]).first(payload_ranks_[slot]);
  }
  NDArray<T> Mutable(std::size_t slot) const {
    return NDArray<T>(values_.subspan(offsets_[slot], bound_[slot]->Size()),
                      Shape(slot), Strides(slot));
  }
  std::array<Input, 2> Ports(std::size_t step,
                             const Repeat* repeat = nullptr) const {
    const auto& spec = Data::steps[step];
    auto a = View(spec.inputs[0], repeat), b = View(spec.inputs[1], repeat);
    return {spec.conjugates[0] ? a.Conjugate() : a,
            spec.conjugates[1] ? b.Conjugate() : b};
  }
  static T Coefficient(std::size_t step) {
    const auto& spec = Data::steps[step];
    if constexpr (std::is_arithmetic_v<T>) {
      ArrayRequire(spec.imaginary == 0, ArrayErrorCode::kExpression);
      return T(spec.real);
    } else {
      return T{spec.real, spec.imaginary};
    }
  }
  std::array<std::size_t, Data::outputs.size()> sample_counts_{};
  bool sampleable_ = false;
  std::span<T> values_;
  std::array<std::size_t, Data::kSlots> payload_ranks_{}, canonical_sizes_{};
  std::array<bool, Data::kSlots> canonical_root_{}, packed_interm_{};
  std::array<std::array<std::size_t, Data::kRank>, Data::kSlots> shapes_{};
  std::array<std::array<std::ptrdiff_t, Data::kRank>, Data::kSlots> strides_{};
  std::array<std::size_t, Data::kSlots> offsets_{}, shadow_offsets_{};
  std::array<std::optional<Input>, Data::kSlots> bound_{};
  std::array<bool, Data::kSlots> retained_{}, live_{};
  const WickContractionMode mode_;
  const WickSampleLayout sample_layout_ = WickSampleLayout::kExcitation;
  mutable WickContractionState state_ = WickContractionState::kUninitialized;
  ArenaAllocator metadata_;
  WickExecutionPolicy policy_{};
  struct PackedState {
    PackedState(Allocator meta_allocator, Allocator leaf_alloc)
        : resource(meta_allocator),
          leaf_allocator(leaf_alloc),
          bindings(&resource),
          maps(&resource),
          panels(&resource),
          canon_unary(&resource) {}
    PackedState(const PackedState&) = delete;
    PackedState& operator=(const PackedState&) = delete;
    ~PackedState() {
      std::pmr::polymorphic_allocator<WickContractionPanels<T, Data::kRank>>
          owner(&resource);
      for (auto* panel : panels) {
        if (panel) {
          owner.delete_object(panel);
        }
      }
      std::pmr::polymorphic_allocator<WickCanonicalUnaryKernel<T, Data::kRank>>
          uowner(&resource);
      for (auto* uk : canon_unary) {
        if (uk) {
          uowner.delete_object(uk);
        }
      }
    }
    PmrResource resource;
    Allocator leaf_allocator;
    std::pmr::vector<Binding> bindings;
    std::pmr::vector<typename Binding::GroupMap> maps;
    std::pmr::vector<WickContractionPanels<T, Data::kRank>*> panels;
    std::pmr::vector<WickCanonicalUnaryKernel<T, Data::kRank>*> canon_unary;
    mutable std::array<Buffer<T>, Data::kLeaves> expanded_buffers{};
    std::array<bool, Data::kLeaves> expanded_leaf{};
    mutable std::array<bool, Data::kLeaves> expanded_valid{};
    std::array<std::uint64_t, Data::kLeaves> external_epochs{};
    std::array<WickSymPropRule, Data::steps.size()> sym_rules{};
    std::array<bool, Data::kSlots> slot_sym_active{};
    std::size_t expanded_bytes = 0;
    bool has_explicit_epochs = false;
  };
  std::optional<PackedState> packed_;
  std::array<std::optional<EinsumPlan<T>>, Data::steps.size()> plans_{};
  std::size_t scratch_ = 0, shadow_count_ = 0, derivative_scratch_ = 0,
              temporary_ = 0;
};
// Frozen n-ary equation recipes. Labels and merge masks describe already
// selected numerical paths; no symbolic objects or path search survive here.
struct WickEquationInput {
  std::size_t binding;
  bool conjugates;
};
struct WickEquationStep {
  std::size_t first_input, inputs, first_label, first_order;
  double real, imaginary;
};

template <LapackScalar T, class Data>
class WickEquationPlan {
  // The RI recipes know their arity and order; only the strides and
  // extents vary. Bound short plans without inlining large CC expansions.
  static constexpr bool kFixed =
      Data::terms.size() == 1 && Data::uses.size() == Data::kMaxInputs &&
      Data::kMaxInputs <= 3 && Data::labels.size() <= 8;
  using Step = std::optional<EinsumPlan<T, kFixed ? Data::kMaxInputs : 0,
                                        kFixed ? Data::labels.size() : 0>>;
  using Steps =
      std::conditional_t<kFixed, std::array<Step, 1>, std::pmr::vector<Step>>;
  static constexpr bool kTiled = requires { Data::free_axes; };
  struct TileState {
    std::array<std::size_t, Data::kDomains> domains{};
    std::array<std::size_t, Data::output_domains.size()> origin{};
  };
  struct NoTileState {};

 public:
  using Input = NDArray<const T>;
  using Inputs = std::array<Input, Data::kBindings>;
  using Directions = std::array<std::span<const T>, Data::kBindings>;
  using Adjoints = std::array<std::span<T>, Data::kBindings>;
  static_assert(Data::kBindings > 0 && Data::kMaxInputs > 0 &&
                !Data::terms.empty());
  static_assert(Data::binding_ranks.size() == Data::kBindings);
  static_assert(!std::is_arithmetic_v<T> || !Data::kComplexCoefficients,
                "complex equation coefficient requires a complex scalar");
  static_assert(Data::output_labels.size() ==
                ArrayMultiply(Data::terms.size(), Data::output_domains.size()));

  // Shared static recipe capacity is separate from dynamic plan metadata and
  // numerical scratch. Higher-level admission accounts for it once per owner.
  static constexpr std::size_t StaticBytes() {
    std::size_t result = 0;
    for (const auto bytes :
         {sizeof(Data::binding_ranks), sizeof(Data::binding_domains),
          sizeof(Data::output_domains), sizeof(Data::uses),
          sizeof(Data::labels), sizeof(Data::output_labels),
          sizeof(Data::orders), sizeof(Data::terms)}) {
      result = ArraySizeAdd(result, bytes);
    }
    if constexpr (kTiled) {
      result = ArraySizeAdd(result, sizeof(Data::free_axes));
    }
    return result;
  }
  WickEquationPlan(Allocator allocator, const Inputs& inputs, NDArray<T> output,
                   std::size_t workspace_limit = kMaxAllocation,
                   EinsumExecutionPolicy execution = {})
    requires(!kTiled)
      : WickEquationPlan(allocator, inputs, output,
                         std::span<const std::size_t>{}, workspace_limit,
                         execution) {}
  WickEquationPlan(Allocator allocator, const Inputs& inputs, NDArray<T> output,
                   std::array<std::size_t, Data::output_domains.size()> origin,
                   std::size_t workspace_limit = kMaxAllocation,
                   EinsumExecutionPolicy execution = {})
    requires kTiled
      : WickEquationPlan(allocator, inputs, output,
                         std::span<const std::size_t>(origin), workspace_limit,
                         execution) {}

 private:
  WickEquationPlan(Allocator allocator, const Inputs& inputs, NDArray<T> output,
                   std::span<const std::size_t> origin,
                   std::size_t workspace_limit, EinsumExecutionPolicy execution)
      // Arena frees search blocks; scale capacity to keep their count bounded.
      : tile_([&] {
          const auto domains = ValidateBindings(inputs, output, origin);
          if constexpr (kTiled) {
            TileState state{.domains = domains};
            std::copy(origin.begin(), origin.end(), state.origin.begin());
            return state;
          } else {
            return NoTileState{};
          }
        }()),
        metadata_(allocator,
                  std::max(64UZ * 1024,
                           ArrayMultiply(Data::terms.size(), sizeof(Step)))),
        plan_resource_(metadata_.GetAllocator()),
        plans_([&]() -> Steps {
          if constexpr (kFixed) {
            return {};
          } else {
            return Steps(Data::terms.size(), &plan_resource_);
          }
        }()) {
    const auto origin_allocator = [&] {
      if constexpr (kFixed) {
        return nullptr;
      } else {
        return metadata_.GetAllocator();
      }
    }();
    for (std::size_t step = 0; step < Data::terms.size(); ++step) {
      const auto& spec = Data::terms[step];
      ArrayRequire(
          spec.inputs > 0 && spec.inputs <= Data::kMaxInputs &&
              spec.first_input <= Data::uses.size() &&
              spec.inputs <= Data::uses.size() - spec.first_input &&
              spec.first_order <= Data::orders.size() &&
              spec.inputs - 1 <= Data::orders.size() - spec.first_order,
          ArrayErrorCode::kExpression);
      (void)Coefficient(step);
      const auto selected = Select(step, inputs, origin, output.shape());
      const auto views = SelectedViews(selected).first(spec.inputs);
      std::array<std::span<const int>, Data::kMaxInputs> labels{};
      auto offset = spec.first_label;
      for (std::size_t i = 0; i < spec.inputs; ++i) {
        const auto rank = views[i].Rank();
        ArrayRequire(offset <= Data::labels.size() &&
                         rank <= Data::labels.size() - offset,
                     ArrayErrorCode::kExpression);
        labels[i] = std::span(Data::labels).subspan(offset, rank);
        offset += rank;
      }
      plans_[step].emplace(
          origin_allocator, std::span(labels).first(spec.inputs),
          std::span(Data::output_labels)
              .subspan(step * Data::output_domains.size(),
                       Data::output_domains.size()),
          std::span(Data::orders).subspan(spec.first_order, spec.inputs - 1),
          views, workspace_limit, execution, output.strides());
      workspace_ = std::max(workspace_, plans_[step]->WorkspaceElements());
    }
  }

 public:
  WickEquationPlan(const WickEquationPlan&) = delete;
  WickEquationPlan& operator=(const WickEquationPlan&) = delete;
  ~WickEquationPlan() = default;
  std::size_t WorkspaceElements() const {
    return workspace_;
  }
  std::size_t WorkspaceBytes() const {
    return ArrayMultiply(workspace_, sizeof(T));
  }
  std::size_t MetadataBytes() const noexcept {
    return metadata_.Capacity();
  }

  void Execute(const Inputs& inputs, NDArray<T> output, std::span<T> workspace,
               T alpha = T{1}, T beta = T{},
               std::span<const std::size_t> origin = {}) const {
    origin = Origin(origin);
    ValidateOutput(inputs, output, origin);
    ArrayRequire(workspace.size() >= workspace_, ArrayErrorCode::kWorkspace);
    workspace = workspace.first(workspace_);
    ArrayCheckScratch(workspace, output);
    for (const auto& input : inputs) {
      ArrayCheckScratch(workspace, input);
    }
    CheckWrite(workspace);
    CheckWrite(output.Storage());
    CheckOrigin(origin, workspace);
    CheckOrigin(origin, output.Storage());
    Each(
        inputs,
        [&](auto, const auto& plan, auto selected) {
          (void)plan.ValidateExecution(selected, output, workspace, alpha);
        },
        origin);
    if (alpha == T{}) {
      CopyInto(output, output, T{}, beta);
      return;
    }
    Each(
        inputs,
        [&](auto step, const auto& plan, auto selected) {
          plan.Execute(selected, output, workspace, alpha * Coefficient(step),
                       step ? T{1} : beta);
        },
        origin);
  }
  std::size_t JvpWorkspaceElements(const Inputs& inputs) const {
    return DerivativeWorkspace<Derivative::kJvp>(inputs);
  }
  std::size_t VjpWorkspaceElements(const Inputs& inputs) const {
    return DerivativeWorkspace<Derivative::kVjp>(inputs);
  }
  std::size_t VjpJvpWorkspaceElements(const Inputs& inputs) const {
    return DerivativeWorkspace<Derivative::kVjpJvp>(inputs);
  }
  void JvpInto(const Inputs& inputs, const Directions& directions,
               std::span<T> tangent, std::span<T> workspace,
               DerivativeGemm<T> gemm = &BlasGemm<T>,
               std::span<const std::size_t> origin = {}) const {
    origin = Origin(origin);
    const auto count = JvpWorkspaceElements(inputs);
    ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
    ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
    CheckPorts(inputs, directions);
    const auto shape = plans_[0]->OutputShape();
    ArrayRequire(tangent.size() == ArrayProduct(shape), ArrayErrorCode::kShape);
    std::array<std::ptrdiff_t, Data::output_domains.size()> strides{};
    ContiguousStrides(shape, strides);
    ValidateOutput(inputs, NDArray<T>(tangent, shape, strides), origin);
    const std::array writes{tangent, workspace};
    CheckEinsumDerivativeBuffers<T>(inputs, directions, writes,
                                    std::as_bytes(std::span(&directions, 1)));
    for (const auto write : writes) {
      CheckWrite(write);
      CheckOrigin(origin, write);
    }
    Each(
        inputs,
        [&](auto, const auto& plan, auto selected) {
          EinsumDerivative{plan, selected}.CheckBuffers(
              directions, writes, std::as_bytes(std::span(&directions, 1)));
        },
        origin);
    std::fill(tangent.begin(), tangent.end(), T{});
    const auto panel = workspace.first(tangent.size());
    const auto inner =
        workspace.subspan(tangent.size(), count - tangent.size());
    Each(
        inputs,
        [&](auto step, const auto& plan, auto selected) {
          const auto ports = Buffers(step, directions);
          EinsumJvpInto<T>(plan, selected,
                           std::span<const std::span<const T>>(ports).first(
                               Data::terms[step].inputs),
                           panel, inner, Coefficient(step), gemm);
          for (std::size_t i = 0; i < tangent.size(); ++i) {
            tangent[i] += panel[i];
          }
        },
        origin);
  }
  void VjpInto(const Inputs& inputs, std::span<const T> seed,
               const Adjoints& adjoints, std::span<T> workspace,
               DerivativeGemm<T> gemm = &BlasGemm<T>,
               std::span<const std::size_t> origin = {}) const {
    Reverse<false>(inputs, {}, seed, {}, adjoints, workspace, gemm,
                   Origin(origin));
  }
  // Adds only the directional pullback, matching the existing generated API.
  void VjpJvpInto(const Inputs& inputs, const Directions& directions,
                  std::span<const T> seed, std::span<const T> seed_direction,
                  const Adjoints& adjoints, std::span<T> workspace,
                  DerivativeGemm<T> gemm = &BlasGemm<T>,
                  std::span<const std::size_t> origin = {}) const {
    Reverse<true>(inputs, directions, seed, seed_direction, adjoints, workspace,
                  gemm, Origin(origin));
  }

 private:
  enum class Derivative : std::uint8_t { kJvp, kVjp, kVjpJvp };
  template <bool alias = true, class V>
  static auto ValidateBindings(const Inputs& inputs, NDArray<V> output,
                               std::span<const std::size_t> origin) {
    ArrayRequire(output.Rank() == Data::output_domains.size(),
                 ArrayErrorCode::kShape);
    ArrayRequire(origin.size() == (kTiled ? output.Rank() : 0),
                 ArrayErrorCode::kShape);
    std::array<std::size_t, Data::kDomains> dimensions{};
    std::array<bool, Data::kDomains> seen{};
    std::size_t offset = 0;
    for (std::size_t b = 0; b < inputs.size(); ++b) {
      ArrayRequire(inputs[b].Rank() == Data::binding_ranks[b],
                   ArrayErrorCode::kShape);
      if constexpr (alias) {
        ArrayCheckOutput(output, inputs[b]);
      }
      if constexpr (kTiled) {
        (void)Input(inputs[b].Storage(), inputs[b].shape(), inputs[b].strides(),
                    inputs[b].Origin(), inputs[b].IsConjugated());
      }
      for (const auto size : inputs[b].shape()) {
        ArrayRequire(offset < Data::binding_domains.size(),
                     ArrayErrorCode::kExpression);
        const auto domain = Data::binding_domains[offset++];
        ArrayRequire(domain < Data::kDomains, ArrayErrorCode::kExpression);
        if (seen[domain]) {
          ArrayRequire(size == dimensions[domain], ArrayErrorCode::kShape);
        } else {
          dimensions[domain] = size;
          seen[domain] = true;
        }
      }
    }
    ArrayRequire(offset == Data::binding_domains.size(),
                 ArrayErrorCode::kExpression);
    for (std::size_t axis = 0; axis < output.Rank(); ++axis) {
      const auto domain = Data::output_domains[axis];
      ArrayRequire(domain < Data::kDomains && seen[domain],
                   ArrayErrorCode::kExpression);
      if constexpr (kTiled) {
        ArrayRequire(
            origin[axis] <= dimensions[domain] &&
                output.shape()[axis] <= dimensions[domain] - origin[axis],
            ArrayErrorCode::kBounds);
      } else {
        ArrayRequire(output.shape()[axis] == dimensions[domain],
                     ArrayErrorCode::kShape);
      }
    }
    ArrayCheckOutput(output);
    return dimensions;
  }
  std::span<const std::size_t> Origin(
      std::span<const std::size_t> origin) const {
    if constexpr (kTiled) {
      return origin.empty() ? std::span<const std::size_t>(tile_.origin)
                            : origin;
    } else {
      ArrayRequire(origin.empty(), ArrayErrorCode::kShape);
      return {};
    }
  }
  template <bool alias = true, class V>
  void ValidateOutput(const Inputs& inputs, NDArray<V> output,
                      std::span<const std::size_t> origin) const {
    const auto dimensions = ValidateBindings<alias>(inputs, output, origin);
    if constexpr (kTiled) {
      ArrayRequire(
          dimensions == tile_.domains &&
              std::ranges::equal(output.shape(), plans_[0]->OutputShape()),
          ArrayErrorCode::kShape);
    }
  }
  static auto SelectedViews(const auto& selected) {
    if constexpr (kTiled) {
      return selected.Views();
    } else {
      return std::span<const Input>(selected);
    }
  }
  auto Select(std::size_t step, const Inputs& inputs,
              std::span<const std::size_t> origin,
              std::span<const std::size_t> shape) const {
    auto selected = [&]<std::size_t... i>(std::index_sequence<i...>) {
      return std::array{((void)i, inputs[0])...};
    }(std::make_index_sequence<Data::kMaxInputs>{});
    const auto& spec = Data::terms[step];
    for (std::size_t i = 0; i < spec.inputs; ++i) {
      const auto& use = Data::uses[spec.first_input + i];
      ArrayRequire(use.binding < inputs.size(), ArrayErrorCode::kExpression);
      selected[i] = use.conjugates ? inputs[use.binding].Conjugate()
                                   : inputs[use.binding];
    }
    if constexpr (kTiled) {
      static_assert(Data::free_axes.size() == Data::labels.size());
      std::size_t axes = 0;
      for (std::size_t i = 0; i < spec.inputs; ++i) {
        axes = ArraySizeAdd(axes, selected[i].Rank());
      }
      ArrayRequire(spec.first_label <= Data::free_axes.size() &&
                       axes <= Data::free_axes.size() - spec.first_label,
                   ArrayErrorCode::kExpression);
      return WickInputTile<T, Data::kMaxInputs, Data::kMaxAxes>(
          selected, std::span(Data::free_axes).subspan(spec.first_label, axes),
          origin, shape, spec.inputs);
    } else {
      return selected;
    }
  }
  template <class V>
  static auto Buffers(std::size_t step,
                      const std::array<std::span<V>, Data::kBindings>& ports) {
    std::array<std::span<V>, Data::kMaxInputs> selected{};
    const auto& spec = Data::terms[step];
    for (std::size_t i = 0; i < spec.inputs; ++i) {
      selected[i] = ports[Data::uses[spec.first_input + i].binding];
    }
    return selected;
  }
  template <class Function>
  void Each(const Inputs& inputs, Function&& function,
            std::span<const std::size_t> origin = {}) const {
    origin = Origin(origin);
    for (std::size_t step = 0; step < Data::terms.size(); ++step) {
      const auto selected =
          Select(step, inputs, origin, plans_[0]->OutputShape());
      function(step, *plans_[step],
               SelectedViews(selected).first(Data::terms[step].inputs));
    }
  }
  static T Coefficient(std::size_t step) {
    const auto& spec = Data::terms[step];
    if constexpr (std::is_arithmetic_v<T>) {
      ArrayRequire(spec.imaginary == 0, ArrayErrorCode::kExpression);
      return spec.real;
    } else {
      return {spec.real, spec.imaginary};
    }
  }
  void CheckWrite(std::span<T> output) const {
    const auto check = [&](const auto& array) {
      ArrayRequire(!ArrayRangesOverlap(
                       output.data(), output.size_bytes(), array.data(),
                       ArrayMultiply(array.size(), sizeof(*array.data()))),
                   ArrayErrorCode::kAliasing);
    };
    ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(), this,
                                     sizeof(*this)) &&
                     !metadata_.Overlaps(std::as_bytes(output)),
                 ArrayErrorCode::kAliasing);
    check(Data::binding_ranks);
    check(Data::binding_domains);
    check(Data::output_domains);
    check(Data::uses);
    check(Data::labels);
    check(Data::output_labels);
    check(Data::orders);
    check(Data::terms);
    if constexpr (kTiled) {
      check(Data::free_axes);
    }
  }
  static void CheckOrigin(std::span<const std::size_t> origin,
                          std::span<T> write) {
    if constexpr (kTiled) {
      ArrayRequire(!ArrayRangesOverlap(origin.data(), origin.size_bytes(),
                                       write.data(), write.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
  }
  template <class V>
  static void CheckPorts(
      const Inputs& inputs,
      const std::array<std::span<V>, Data::kBindings>& ports) {
    for (std::size_t b = 0; b < inputs.size(); ++b) {
      ArrayRequire(ports[b].size() == inputs[b].Storage().size(),
                   ArrayErrorCode::kShape);
    }
  }
  template <Derivative mode>
  std::size_t DerivativeWorkspace(const Inputs& inputs) const {
    std::size_t count = 0;
    Each(inputs, [&](auto, const auto& plan, auto selected) {
      if constexpr (mode == Derivative::kJvp) {
        count = std::max(count, EinsumJvpWorkspaceElements<T>(plan, selected));
      } else if constexpr (mode == Derivative::kVjp) {
        count = std::max(count, EinsumVjpWorkspaceElements<T>(plan, selected));
      } else {
        count =
            std::max(count, EinsumVjpJvpWorkspaceElements<T>(plan, selected));
      }
    });
    if constexpr (mode == Derivative::kJvp) {
      count = ArraySizeAdd(count, ArrayProduct(plans_[0]->OutputShape()));
    }
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  template <bool directional>
  void Reverse(const Inputs& inputs, const Directions& directions,
               std::span<const T> seed, std::span<const T> seed_direction,
               const Adjoints& adjoints, std::span<T> workspace,
               DerivativeGemm<T> gemm,
               std::span<const std::size_t> origin) const {
    const auto count = directional ? VjpJvpWorkspaceElements(inputs)
                                   : VjpWorkspaceElements(inputs);
    ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
    ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
    ArrayRequire(seed.size() == ArrayProduct(plans_[0]->OutputShape()),
                 ArrayErrorCode::kShape);
    CheckPorts(inputs, adjoints);
    if constexpr (directional) {
      CheckPorts(inputs, directions);
      ArrayRequire(seed_direction.size() == seed.size(),
                   ArrayErrorCode::kShape);
    }
    std::array<std::ptrdiff_t, Data::output_domains.size()> strides{};
    ContiguousStrides(plans_[0]->OutputShape(), strides);
    ValidateOutput<false>(
        inputs, NDArray<const T>(seed, plans_[0]->OutputShape(), strides),
        origin);
    std::array<std::span<T>, Data::kBindings + 1> writes{};
    std::copy(adjoints.begin(), adjoints.end(), writes.begin());
    writes.back() = workspace;
    if constexpr (directional) {
      CheckEinsumDerivativeBuffers<T>(inputs, directions, writes,
                                      std::as_bytes(std::span(&adjoints, 1)));
    }
    CheckEinsumDerivativeBuffers<T>(inputs, std::array{seed, seed_direction},
                                    writes,
                                    std::as_bytes(std::span(&directions, 1)));
    for (const auto write : writes) {
      CheckWrite(write);
      CheckOrigin(origin, write);
    }
    Each(
        inputs,
        [&](auto, const auto& plan, auto selected) {
          if constexpr (directional) {
            EinsumDerivative{plan, selected}.CheckBuffers(
                directions, writes, std::as_bytes(std::span(&adjoints, 1)));
          }
          EinsumDerivative{plan, selected}.CheckBuffers(
              std::array{seed, seed_direction}, writes,
              std::as_bytes(std::span(&directions, 1)));
        },
        origin);
    Each(
        inputs,
        [&](auto step, const auto& plan, auto selected) {
          const auto ports = Buffers(step, adjoints);
          const auto bars = std::span<const std::span<T>>(ports).first(
              Data::terms[step].inputs);
          if constexpr (directional) {
            const auto tangent = Buffers(step, directions);
            EinsumVjpJvpInto<T>(
                plan, selected,
                std::span<const std::span<const T>>(tangent).first(
                    Data::terms[step].inputs),
                seed, seed_direction, bars, workspace, Coefficient(step), gemm);
          } else {
            EinsumVjpInto<T>(plan, selected, seed, bars, workspace,
                             Coefficient(step), gemm);
          }
        },
        origin);
  }
  [[no_unique_address]] std::conditional_t<kTiled, TileState, NoTileState>
      tile_;
  ArenaAllocator metadata_;
  PmrResource plan_resource_;
  Steps plans_;
  std::size_t workspace_ = 0;
};

// Wick's optional pair parallelism budget is an estimate. Serial workspace
// admission remains with the contraction plan.
using WickTaskTeamPlan = TaskTeamPlan;

constexpr WickTaskTeamPlan WickComputeOuterWorkers(std::size_t tasks,
                                                   int threads,
                                                   std::size_t worker_limit,
                                                   std::size_t worker_bytes,
                                                   std::size_t available) {
  return TaskTeamPlan::Prepare(tasks, std::max(1, threads), worker_limit,
                               worker_bytes, std::max(worker_bytes, available));
}

template <class WorkerBody>
void WickParallelForTasks(std::size_t tasks, WickTaskTeamPlan plan,
                          WorkerBody&& body) {
  ParallelForTasks(tasks, plan, ConfiguredBlasCapabilities(),
                   std::forward<WorkerBody>(body));
}

}  // namespace autoqc
#endif
