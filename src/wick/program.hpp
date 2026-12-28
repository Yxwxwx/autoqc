#ifndef AUTOQC_WICK_PROGRAM_HPP
#define AUTOQC_WICK_PROGRAM_HPP
#include <algorithm>
#include <array>
#include <atomic>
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
#include "utils/cast.hpp"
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
  // Assign whole outputs by operand traffic, including shared dependencies
  // on each consumer. first_work charges the first worker in scalar elements.
  static OutputMask PartitionOutputs(std::span<const Binding> inputs,
                                     int worker, int workers,
                                     double first_work = 0) {
    CheckLeaves(inputs);
    constexpr auto n = Data::outputs.size();
    ArrayRequire(n && worker >= 0 && worker < workers && workers > 0,
                 ArrayErrorCode::kThread);
    ArrayRequire(std::isfinite(first_work) && first_work >= 0,
                 ArrayErrorCode::kNumeric);
    std::array<double, Data::kSlots> sizes{};
    for (auto i = 0UZ; i < Data::kSlots; ++i) {
      sizes[i] = as<double>(i < Data::kLeaves ? ArrayProduct(inputs[i].shape())
                                              : SlotElements(inputs, i));
    }
    std::array<double, n> weights{}, loads{};
    std::array<std::size_t, n> order{};
    for (auto i = 0UZ; i < n; ++i) {
      OutputMask out{};
      out[i] = true;
      const auto live = Dependencies(out);
      for (const auto& step : Data::steps) {
        if (live[step.output]) {
          weights[i] += sizes[step.inputs[0]] + sizes[step.inputs[1]] +
                        sizes[step.output];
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
    CheckLeaves(inputs);
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      count = ArraySizeAdd(count, SlotElements(inputs, slot));
    }
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  static auto ValueLayout(
      std::span<const Input> inputs,
      WickContractionMode mode = WickContractionMode::kValue) {
    return LayoutFor(inputs, mode, {}, 0);
  }
  static auto ValueLayout(std::span<const Binding> inputs,
                          std::span<const CanonicalSpec> canonical_outputs = {},
                          std::size_t min_pack_intermediate_elems = 65536,
                          std::span<const bool> outputs = {}) {
    return LayoutFor(inputs, WickContractionMode::kValue, canonical_outputs,
                     min_pack_intermediate_elems, outputs);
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
  static std::size_t ValueElements(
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
        metadata_(allocator, 64UZ * 1024) {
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
    packed_->bindings.resize(Data::kSlots);
    packed_->panels.resize(Data::steps.size());
    packed_->canon_unary.resize(Data::steps.size());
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
    static constexpr auto steps = [] {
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
    for (auto i = 0UZ; i < steps.size(); ++i) {
      if (steps[i] == Step::kSave) {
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
        batch.steps_ = steps;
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
        } else if (packed_->slot_is_read[spec.output]) {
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
    std::array<CanonicalSpec, Data::kSlots> canon_specs{};
    std::array<bool, Data::kSlots> is_packed_interm{};
    std::array<std::size_t, Data::kSlots> packed_gcnt{};
    std::array<std::array<std::size_t, Data::kRank>, Data::kSlots>
        packed_groups{}, packed_shape{};
  };
  static bool IsBijectiveUnaryStep(std::size_t step) noexcept {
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
    std::array<std::array<std::size_t, Data::kRank>, Data::kSlots> full_sh{};
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      std::size_t count = 1;
      for (std::size_t axis = 0; axis < Data::slots[slot].arity; ++axis) {
        const auto [leaf, at] = Data::slots[slot].witnesses[axis];
        full_sh[slot][axis] = inputs[leaf].shape()[at];
        count = ArrayMultiply(count, full_sh[slot][axis]);
      }
      info.counts[slot] = count;
    }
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
        // Ensure no step reads from a canonical root output slot.
        bool read_by_step = false;
        for (std::size_t step = 0; step < Data::steps.size(); ++step) {
          const auto& sp = Data::steps[step];
          if (sp.inputs[0] == slot ||
              (PortCount(step) == 2 && sp.inputs[1] == slot)) {
            read_by_step = true;
            break;
          }
        }
        ArrayRequire(!read_by_step, ArrayErrorCode::kLayout);
        info.is_canon[slot] = true;
        info.canon_specs[slot] = canonical_outputs[r];
        info.counts[slot] = canonical_outputs[r].ElementCount(
            std::span(full_sh[slot]).first(Data::slots[slot].arity));
      }
      if (min_pack_intermediate_elems > 0) {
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
              info.packed_groups[slot] = pg;
              info.packed_shape[slot] = ps;
              info.counts[slot] = pcount;
            }
          }
        }
      }
    }
    return info;
  }
  static auto Dependencies(std::span<const bool> outputs) {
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
  template <class Leaf>
  static auto LayoutFor(std::span<const Leaf> inputs, WickContractionMode mode,
                        std::span<const CanonicalSpec> canonical_outputs = {},
                        std::size_t min_pack_intermediate_elems = 0,
                        std::span<const bool> outputs = {}) {
    const auto live = Dependencies(outputs);
    static_assert(ModuleMemoryElement<T>);
    CheckLeaves(inputs);
    const auto info =
        AnalyzeSlots(inputs, canonical_outputs, min_pack_intermediate_elems);
    const auto retained = Retained(mode);
    std::size_t end = 0;
    for (const auto& life : Data::lifetimes) {
      end = std::max(end, life.second);
    }
    std::array<ModuleMemorySlot, Data::kSlots> requests{};
    for (std::size_t slot = 0; slot < Data::kSlots; ++slot) {
      auto [first, last] = Data::lifetimes[slot];
      if (retained[slot]) {
        last = end;
      }
      requests[slot] = ModuleMemorySlot::For<T>(
          slot < Data::kLeaves || !live[slot] ? 0 : info.counts[slot], first,
          last, MemoryPurpose::kPhase, alignof(T));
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
    const auto layout =
        LayoutFor(inputs, mode_, canonical_outputs, min_pack, outputs);
    ArrayRequire(values_.size() == layout.Bytes() / sizeof(T),
                 ArrayErrorCode::kWorkspace);
    for (const auto input : inputs) {
      ArrayRequire(!ArrayRangesOverlap(values_.data(), values_.size_bytes(),
                                       input.Storage().data(),
                                       input.Storage().size_bytes()),
                   ArrayErrorCode::kAliasing);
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
        shadow_count_ = ArraySizeAdd(shadow_count_, SlotElements(inputs, slot));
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
        packed_->slot_is_read[spec.inputs[0]] = true;
        if (PortCount(step) == 2) {
          packed_->slot_is_read[spec.inputs[1]] = true;
        }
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
                spec, a, info.canon_specs[spec.output], execution,
                &packed_->resource);
            continue;
          }
          WickContractionPanels<T, Data::kRank> panel(
              spec, a, b, PortCount(step), workspace_limit, execution,
              &packed_->resource);
          panel.SetCanonicalOutput(info.canon_specs[spec.output]);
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
      const auto width = spec.ranks[0] + spec.ranks[1];
      const bool prepared =
          [&]<std::size_t... axis>(std::index_sequence<axis...>) {
            return ((width == axis
                         ? (Prepare<axis>(step, metadata_.GetAllocator(), ports,
                                          workspace_limit, execution),
                            true)
                         : false) ||
                    ...);
          }(std::make_index_sequence<Data::kAxes + 1>{});
      ArrayRequire(prepared, ArrayErrorCode::kExpression);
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
  template <class Leaf>
  static std::size_t SlotElements(std::span<const Leaf> inputs,
                                  std::size_t slot) {
    if (slot < Data::kLeaves) {
      return inputs[slot].Storage().size();
    }
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < Data::slots[slot].arity; ++axis) {
      const auto [leaf, at] = Data::slots[slot].witnesses[axis];
      count = ArrayMultiply(count, inputs[leaf].shape()[at]);
    }
    return count;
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
      const double prev_total = sp ? sp->total_seconds : 0.0;
      const auto prev_es = sp ? sp->executed_sym_blocks : 0ULL;
      const auto prev_ss = sp ? sp->skipped_sym_blocks : 0ULL;
      const auto in_slot = spec.inputs[0];
      const auto dst =
          values_.subspan(offsets_[spec.output], canonical_sizes_[spec.output]);
      packed_->canon_unary[step]->Execute(EffectiveBinding(in_slot), dst,
                                          Coefficient(step),
                                          spec.first ? T{} : T{1}, sp);
      if (profile) {
        profile->einsum_steps += 1;
        profile->einsum_total_seconds += (sp->total_seconds - prev_total);
        profile->executed_sym_blocks += (sp->executed_sym_blocks - prev_es);
        profile->skipped_sym_blocks += (sp->skipped_sym_blocks - prev_ss);
      }
      return;
    }
    if (packed_ && packed_->panels[step]) {
      const auto& spec = Data::steps[step];
      const double prev_total = sp ? sp->total_seconds : 0.0;
      const double prev_dec = sp ? sp->decode_seconds : 0.0;
      const double prev_pa = sp ? sp->pack_a_seconds : 0.0;
      const double prev_pb = sp ? sp->pack_b_seconds : 0.0;
      const double prev_g = sp ? sp->gemm_seconds : 0.0;
      const double prev_sc = sp ? sp->scatter_seconds : 0.0;
      const auto prev_gc = sp ? sp->gemm_calls : 0ULL;
      const auto prev_pae = sp ? sp->pack_a_elements : 0ULL;
      const auto prev_pbe = sp ? sp->pack_b_elements : 0ULL;
      const auto prev_sce = sp ? sp->scatter_elements : 0ULL;
      const auto prev_es = sp ? sp->executed_sym_blocks : 0ULL;
      const auto prev_ss = sp ? sp->skipped_sym_blocks : 0ULL;
      const auto prev_am = sp ? sp->actual_gemm_muls : 0ULL;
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
        profile->panel_total_seconds += (sp->total_seconds - prev_total);
        profile->decode_seconds += (sp->decode_seconds - prev_dec);
        profile->pack_a_seconds += (sp->pack_a_seconds - prev_pa);
        profile->pack_b_seconds += (sp->pack_b_seconds - prev_pb);
        profile->gemm_seconds += (sp->gemm_seconds - prev_g);
        profile->scatter_seconds += (sp->scatter_seconds - prev_sc);
        profile->gemm_calls += (sp->gemm_calls - prev_gc);
        profile->pack_a_elements += (sp->pack_a_elements - prev_pae);
        profile->pack_b_elements += (sp->pack_b_elements - prev_pbe);
        profile->scatter_elements += (sp->scatter_elements - prev_sce);
        profile->executed_sym_blocks += (sp->executed_sym_blocks - prev_es);
        profile->skipped_sym_blocks += (sp->skipped_sym_blocks - prev_ss);
        profile->nominal_gemm_muls += as<std::uint64_t>(sp->batch_size) *
                                      sp->m_full * sp->n_full * sp->k_full;
        profile->actual_gemm_muls += (sp->actual_gemm_muls - prev_am);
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
          external(View(spec.inputs[0], pinned), Mutable(spec.output),
                   Coefficient(step), spec.first ? T{} : T{1});
          continue;
        }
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
  static auto Retained(WickContractionMode mode) {
    ArrayRequire(
        mode == WickContractionMode::kValue ||
            (mode == WickContractionMode::kDerivative && DerivativeScalar<T>),
        ArrayErrorCode::kLayout);
    auto result = Data::retained;
    if (mode == WickContractionMode::kDerivative) {
      for (const auto& step : Data::steps) {
        if (step.inputs[1] != Data::kLeaves) {
          for (const auto input : step.inputs) {
            result[input] = true;
          }
        }
      }
    }
    return result;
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
  static std::size_t PortCount(std::size_t step) {
    return Data::steps[step].inputs[1] == Data::kLeaves ? 1 : 2;
  }
  template <std::size_t axes, std::size_t n>
  void PreparePorts(std::size_t step, Allocator allocator,
                    const std::array<Input, 2>& ports, std::size_t limit,
                    EinsumExecutionPolicy execution) {
    const auto& spec = Data::steps[step];
    ArrayRequire(spec.output_rank <= axes, ArrayErrorCode::kExpression);
    StaticEinsumPath<T, n, axes> path;
    std::copy_n(spec.ranks.begin(), n, path.ranks.begin());
    path.output_rank = spec.output_rank;
    std::copy_n(spec.labels.begin(), axes, path.labels.begin());
    std::copy_n(spec.free_labels.begin(), spec.output_rank,
                path.output.begin());
    if constexpr (n == 2) {
      path.order[0] = {1, 2};
    }
    std::size_t at = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (const auto size : ports[i].shape()) {
        path.shapes[at++] = size;
      }
    }
    plans_[step].emplace(allocator, path,
                         std::span<const Input>(ports).first(n), limit,
                         execution, Strides(spec.output));
  }
  template <std::size_t axes>
  void Prepare(std::size_t step, Allocator allocator,
               const std::array<Input, 2>& ports, std::size_t limit,
               EinsumExecutionPolicy execution) {
    if (PortCount(step) == 1) {
      PreparePorts<axes, 1>(step, allocator, ports, limit, execution);
    } else {
      PreparePorts<axes, 2>(step, allocator, ports, limit, execution);
    }
  }
  template <class Leaf>
  static void CheckLeaves(std::span<const Leaf> inputs) {
    ArrayRequire(inputs.size() == Data::kLeaves, ArrayErrorCode::kShape);
    for (const auto& slot : Data::slots) {
      ArrayRequire(slot.arity <= Data::kRank, ArrayErrorCode::kShape);
      for (std::size_t axis = 0; axis < slot.arity; ++axis) {
        const auto [leaf, at] = slot.witnesses[axis];
        ArrayRequire(leaf < Data::kLeaves && at < Data::slots[leaf].arity,
                     ArrayErrorCode::kShape);
      }
    }
    for (std::size_t leaf = 0; leaf < inputs.size(); ++leaf) {
      ArrayRequire(inputs[leaf].Rank() == Data::slots[leaf].arity,
                   ArrayErrorCode::kShape);
      for (std::size_t axis = 0; axis < inputs[leaf].Rank(); ++axis) {
        const auto [other, at] = Data::slots[leaf].witnesses[axis];
        ArrayRequire(inputs[leaf].shape()[axis] == inputs[other].shape()[at],
                     ArrayErrorCode::kShape);
      }
    }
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
    std::array<bool, Data::kSlots> slot_is_read{};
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
        metadata_(
            allocator,
            std::max(64UZ * 1024,
                     ArrayMultiply(Data::terms.size(),
                                   sizeof(std::optional<EinsumPlan<T>>)))),
        plan_resource_(metadata_.GetAllocator()),
        plans_(Data::terms.size(), &plan_resource_) {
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
          metadata_.GetAllocator(), std::span(labels).first(spec.inputs),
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
          EinsumDerivative<T, 0, 0>{plan, selected}.CheckBuffers(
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
            EinsumDerivative<T, 0, 0>{plan, selected}.CheckBuffers(
                directions, writes, std::as_bytes(std::span(&adjoints, 1)));
          }
          EinsumDerivative<T, 0, 0>{plan, selected}.CheckBuffers(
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
  std::pmr::vector<std::optional<EinsumPlan<T>>> plans_;
  std::size_t workspace_ = 0;
};

// Method-neutral outer/inner thread partitioning for independent contraction
// tasks with explicit memory-budget admission and zero CPU oversubscription.
struct WickTaskTeamPlan {
  int outer_workers = 1;
  int inner_threads = 1;
};

inline WickTaskTeamPlan WickComputeOuterWorkers(
    std::size_t task_count, int max_threads, std::size_t max_concurrent_workers,
    std::size_t per_worker_bytes, std::size_t available_budget_bytes) noexcept {
  const int threads = std::max(1, max_threads);
  if (task_count <= 1 || threads <= 1 || max_concurrent_workers == 1) {
    return {1, threads};
  }
#ifdef _OPENMP
  if (omp_get_level() > 0) {
    return {1, 1};
  }
#else
  return {1, threads};
#endif
  std::size_t cap = std::min<std::size_t>(task_count, as<std::size_t>(threads));
  if (max_concurrent_workers > 0) {
    cap = std::min(cap, max_concurrent_workers);
  }
  if (per_worker_bytes > 0) {
    const std::size_t by_mem = available_budget_bytes / per_worker_bytes;
    cap = std::min(cap, std::max<std::size_t>(1, by_mem));
  }
  // Avoid starving cores when tight memory caps outer concurrency below half
  // the thread budget; prefer 1 outer worker with full inner parallelism.
  if (cap < 2 || (threads >= 4 && cap < as<std::size_t>((threads + 1) / 2))) {
    return {1, threads};
  }
  const int outer = as<int>(cap);
  const int inner = std::max(1, threads / outer);
  return {outer, inner};
}

// Execute `task_count` independent tasks across `plan.outer_workers` OpenMP
// workers. `worker_body(int worker_id, int outer_workers, EinsumExecutionPolicy
// inner_policy, auto&& next_task)` lets each worker construct private reusable
// workspaces once and dynamically claim task indices via `next_task()`.
template <class WorkerBody>
void WickParallelForTasks(std::size_t task_count, WickTaskTeamPlan plan,
                          WorkerBody&& worker_body) {
  if (task_count == 0) {
    return;
  }
  const int outer = std::max(1, plan.outer_workers);
  const int inner = std::max(1, plan.inner_threads);
  const EinsumExecutionPolicy inner_policy{
      inner, inner > 1 ? EinsumThreading::kAuto : EinsumThreading::kSerial};
  std::atomic<std::size_t> cursor{0};
  auto next_task = [&]() -> std::optional<std::size_t> {
    const auto idx = cursor.fetch_add(1, std::memory_order_relaxed);
    if (idx >= task_count) {
      return std::nullopt;
    }
    return idx;
  };
  if (outer <= 1) {
    worker_body(0, 1, inner_policy, next_task);
    return;
  }
  ForEachWorker(outer, [&](int tid, int team) {
    worker_body(tid, team, inner_policy, next_task);
  });
}

}  // namespace autoqc
#endif
