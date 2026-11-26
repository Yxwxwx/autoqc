#ifndef AUTOQC_WICK_DISTRIBUTED_HPP
#define AUTOQC_WICK_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/einsum.hpp"
#include "utils/einsum_response.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "wick/program.hpp"

namespace autoqc {

template <class T, std::size_t... ranks>
  requires LapackScalar<std::remove_const_t<T>>
using DistributedWickView =
    std::variant<GlobalArrayView<T, 2>, GlobalArrayView<T, 4>,
                 GlobalArrayView<T, ranks>...>;
template <LapackScalar T>
using DistributedWickInput = DistributedWickView<const T>;
template <LapackScalar T>
using DistributedWickAdjoint = DistributedWickView<T>;

// Input with an external, immutable tile reader for the current
// evaluation epoch. Layout identity is owned by the accompanying GA view.
template <LapackScalar T>
struct WickTileSource {
  std::size_t binding;
  std::uint64_t identity;
  const void* provider;
  void (*read)(const void*, std::size_t, std::span<T>);
};

enum class WickTileSinkPlacement : std::uint8_t { kOwner, kSource };

// Add a compact tile segment on its owner or where it was produced. The
// provider must not enter a collective. A failed evaluation leaves any already
// written segments invalid.
template <LapackScalar T>
struct WickTileSink {
  std::size_t binding;
  std::uint64_t identity;
  const void* provider;
  void (*add)(const void*, std::size_t, std::size_t, std::span<const T>);
  WickTileSinkPlacement placement = WickTileSinkPlacement::kOwner;
};

// A caller-supplied raw tile cache. Lazy caches reset between input epochs.
// Prepared caches retain their sealed keys and refresh after publication.
template <LapackScalar T>
class DistributedWickRemoteScratch {
 public:
  enum class Scope : std::uint8_t {
    kRemoteAndExternal,
    kExternalOnly,
    kPrepared
  };
  struct Key {
    std::uint64_t identity;
    std::size_t tile;
    bool conjugated;
    auto operator<=>(const Key&) const = default;
  };
  DistributedWickRemoteScratch(const ExecutionContext& context,
                               std::span<Key> keys, std::span<T> values,
                               std::size_t stride,
                               Scope scope = Scope::kRemoteAndExternal)
      : context_(context),
        keys_(keys),
        values_(values.first(
            std::min(values.size(), ArrayMultiply(keys.size(), stride)))),
        stride_(stride),
        scope_(scope) {
    ArrayRequire(ArrayMultiply(keys.size(), stride) <= values.size(),
                 ArrayErrorCode::kWorkspace);
    ArrayRequire(!ArrayRangesOverlap(keys_.data(), keys_.size_bytes(),
                                     values_.data(), values_.size_bytes()),
                 ArrayErrorCode::kAliasing);
    Reset();
  }
  void Reset() {
    std::ranges::fill(keys_, Key{});
    prepared_ = 0;
  }

  void Seal() {
    std::ranges::sort(keys_.first(prepared_));
  }
  bool HasPreparedTiles() const {
    return prepared_ != 0;
  }
  // The caller keeps these sources in the same read epoch while using the
  // prepared keys. Tiles beyond the supplied capacity remain ordinary reads.
  template <class Input>
  void PrepareFixed(std::span<const Input> inputs) {
    ArrayRequire(scope_ == Scope::kPrepared && prepared_ == 0,
                 ArrayErrorCode::kLayout);
    for (const auto& input : inputs) {
      if (prepared_ == keys_.size()) {
        break;
      }
      std::visit(
          [&](auto view) {
            if (view.IsBound()) {
              const auto count = view.Descriptor().TileCount();
              for (std::size_t id = 0; id < count && Add(view, id); ++id) {
              }
            }
          },
          input);
    }
    Seal();
    Refresh(inputs);
  }
  // The caller supplies a nonzero identity and a stable tile size per key
  // within an epoch. Reset before loading a new snapshot.
  template <class Load>
  void Read(Key key, std::span<T> destination, Load&& load) {
    if (keys_.empty() || destination.size() > stride_) {
      load(destination);
      return;
    }
    const auto lanes = std::min(4UZ, keys_.size());
    const auto hash = key.identity * 17 + key.tile * 104729 + key.conjugated;
    const auto group = (hash % (keys_.size() / lanes)) * lanes;
    auto slot = group + ((hash / (keys_.size() / lanes)) % lanes);
    for (auto i = group; i < group + lanes; ++i) {
      if (keys_[i] == key) {
        std::ranges::copy(values_.subspan(i * stride_, destination.size()),
                          destination.begin());
        return;
      }
      if (!keys_[i].identity) {
        slot = i;
      }
    }
    load(destination);
    std::ranges::copy(destination, values_.begin() + slot * stride_);
    keys_[slot] = key;
  }
  // Reload the compact payloads after the caller publishes the new inputs.
  template <class Input>
  void Refresh(std::span<const Input> inputs) {
#if defined(AUTOQC_USE_MPI)
    GlobalArrayReadBatch batch(context_);
    const auto keys = keys_.first(prepared_);
    for (const auto& input : inputs) {
      std::visit(
          [&](auto view) {
            if (!view.IsBound()) {
              return;
            }
            const auto& layout = view.Descriptor();
            for (auto it = std::ranges::lower_bound(keys, layout.Identity(), {},
                                                    &Key::identity);
                 it != keys.end() && it->identity == layout.Identity(); ++it) {
              if (it->conjugated != view.IsConjugated()) {
                continue;
              }
              auto values =
                  values_.subspan(std::size_t(it - keys.begin()) * stride_,
                                  ArrayProduct(layout.TileShape(it->tile)));
              if (!view.TryReadRemoteTile(it->tile, values, batch)) {
                view.ReadTileInto(it->tile, values);
              }
            }
          },
          input);
    }
    batch.Wait();
#else
    (void)inputs;
#endif
  }

 private:
  template <LapackScalar U, class Data, bool derivatives, std::size_t... ranks>
  friend class DistributedWickEquationPlan;

  template <class View>
  bool Add(View view, std::size_t tile) {
    ArrayRequire(scope_ == Scope::kPrepared, ArrayErrorCode::kLayout);
    if (prepared_ == keys_.size()) {
      return false;
    }
    const auto& layout = view.Descriptor();
    if (!layout.IsLocal(tile)) {
      const Key key{layout.Identity(), tile, view.IsConjugated()};
      const auto keys = keys_.first(prepared_);
      if (std::ranges::find(keys, key) == keys.end()) {
        ArrayRequire(ArrayProduct(layout.TileShape(tile)) <= stride_,
                     ArrayErrorCode::kWorkspace);
        keys_[prepared_++] = key;
      }
    }
    return true;
  }
  template <class View>
  std::span<const T> Prepared(View view, std::size_t tile,
                              std::size_t elements) const {
    const Key key{view.Descriptor().Identity(), tile, view.IsConjugated()};
    const auto keys = keys_.first(prepared_);
    const auto it = std::ranges::lower_bound(keys, key);
    return it != keys.end() && *it == key
               ? values_.subspan(std::size_t(it - keys.begin()) * stride_,
                                 elements)
               : std::span<const T>{};
  }

  template <class Array>
  void Check(const Array& array) const {
    ArrayRequire(&array.Context() == &context_, ArrayErrorCode::kLayout);
    array.CheckScratch(std::as_bytes(keys_));
    array.CheckScratch(std::as_bytes(values_));
  }
  const ExecutionContext& context_;
  std::span<Key> keys_;
  std::span<T> values_;
  std::size_t stride_;
  Scope scope_;
  std::size_t prepared_ = 0;
};

// Executes an AOT contraction recipe on regular, domain-aligned tiles. All
// output elements have one writer. A multi-rank caller publishes its inputs
// with GA read epochs and keeps the fields immutable during each evaluation.
template <LapackScalar T, class Data, bool derivatives = false,
          std::size_t... ranks>
class DistributedWickEquationPlan {
  static constexpr auto kRank = Data::output_domains.size();
  static constexpr auto kPortRank = std::max({4UZ, ranks...});
  static constexpr auto kLabels = kPortRank * Data::kMaxInputs;
  static constexpr auto kResult = (derivatives ? 2 : 1) * Data::kMaxInputs;
  static_assert(((ranks != 0 && ranks != 2 && ranks != 4) && ...));
  static_assert(kRank == 0 || kRank == 2 || kRank == 4 ||
                ((kRank == ranks) || ...));
  static_assert(Data::kBindings && Data::kMaxInputs && !Data::terms.empty());
  static_assert(!std::is_arithmetic_v<T> || !Data::kComplexCoefficients);
  static_assert(Data::binding_ranks.size() == Data::kBindings &&
                Data::output_labels.size() == Data::terms.size() * kRank);

  using Input = NDArray<const T>;
  using PanelKey = std::array<std::size_t, 2>;
  using PanelCache = std::array<PanelKey, Data::kMaxInputs>;
  static constexpr PanelKey kEmptyPanel{Data::kBindings, 0};
  struct PanelSlots {
    Buffer<PanelKey> keys;
    Buffer<T> values;
    std::size_t Bytes() const {
      return ArraySizeAdd(keys.Bytes(), values.Bytes());
    }
    static std::size_t Hash(PanelKey key) {
      return key[1] * 104729 + key[0] * 17;
    }
    std::size_t Slot(PanelKey key) const {
      return Hash(key) % keys.Size();
    }
  };
  enum class Operation : std::uint64_t {
    kPrepare = 0x5749434b44495354,
    kValue,
    kResidual,
    kResidualTiles,
    kPackedSeed,
    kPrepareDirectionalPullback,
    kSeedTiles
  };
  enum class Evaluation : std::uint8_t { kValue, kJvp, kVjp, kVjpJvp };
  enum class BindingRole : std::uint8_t { kPrimal, kDirection, kAdjoint };
  struct Domain {
    std::size_t size = 0, width = 1, count = 0;
    bool bound = false;
  };
  struct Port {
    std::size_t binding = 0, rank = 0, elements = 0;
    bool conjugated = false;
    const WickTileSource<T>* source = nullptr;
    std::array<std::size_t, kPortRank> shape{};
    std::array<std::ptrdiff_t, kPortRank> strides{};
    std::span<const int> labels;
  };
  struct Term {
    std::array<Port, Data::kMaxInputs> ports;
    std::array<std::size_t, kLabels> tile_counts{}, reductions{};
    std::size_t reduced = 0, rounds = 1, operands = 0, first_order = 0;
    std::span<const int> free_labels;
    T coefficient{};
    std::optional<EinsumPlan<T>> plan;
  };
  struct ResidualReuse {
    using Coordinates = std::array<std::size_t, kRank>;
    static constexpr std::size_t kMaxPoints = 32;
    struct Element {
      Coordinates local;
      std::size_t offset;
      T value{};
    };
    struct Tile {
      std::size_t id, first, last;
    };
    struct Task {
      std::size_t representative, input_tile, term, output;
      auto operator<=>(const Task&) const = default;
    };
    struct PointContraction {
      struct PackedLeaves {
        std::array<std::array<std::ptrdiff_t, kPortRank>, Data::kMaxInputs>
            strides{};
        std::array<std::size_t, Data::kMaxInputs + 1> offsets{};
      };
      std::array<std::array<std::size_t, kPortRank>, Data::kMaxInputs> shape;
      std::array<Coordinates, Data::kMaxInputs> strides{};
      std::optional<EinsumPlan<T>> plan;
      [[no_unique_address]] std::conditional_t<derivatives, PackedLeaves,
                                               std::monostate> packed;
    };

    ResidualReuse(Allocator allocator, std::size_t limit, std::uint64_t model)
        : budget(allocator, limit),
          resource(budget.GetAllocator()),
          elements(&resource),
          tiles(&resource),
          axes(&resource),
          tasks(&resource),
          identity(model) {}

    BudgetAllocator<> budget;
    PmrResource resource;
    std::pmr::vector<Element> elements;
    std::pmr::vector<Tile> tiles;
    std::pmr::vector<Coordinates> axes;
    std::pmr::vector<Task> tasks;
    std::optional<std::pmr::vector<PointContraction>> points;
    std::uint64_t identity;
  };

 public:
  using Inputs =
      std::array<DistributedWickView<const T, ranks...>, Data::kBindings>;
  // A default-constructed view marks an inactive source in a pullback.
  using Adjoints =
      std::array<DistributedWickView<T, ranks...>, Data::kBindings>;

  enum class Bindings : std::uint8_t { kAll, kStructuralZeros };

  DistributedWickEquationPlan(ExecutionContext& context, Allocator allocator,
                              const Inputs& inputs, std::size_t byte_limit,
                              EinsumExecutionPolicy execution = {},
                              std::span<const WickTileSource<T>> sources = {},
                              Bindings bindings = Bindings::kAll,
                              std::span<const std::size_t> local_shape = {})
      : context_(context),
        sources_(sources),
        bindings_(bindings),
        inputs_(inputs),
        execution_(execution),
        budget_(allocator, std::min(byte_limit, context.MemoryLimit())),
        resource_(budget_.GetAllocator()) {
    constexpr auto header = 5UZ;
    std::array<std::uint64_t, header + 3 * Data::kBindings> words{
        static_cast<std::uint64_t>(Operation::kPrepare), ArrayMpiTypeTag<T>(),
        RecipeIdentity(), derivatives, std::to_underlying(bindings_)};
    context_.Validate([&] {
      ArrayRequire(bindings_ <= Bindings::kStructuralZeros,
                   ArrayErrorCode::kLayout);
      ArrayRequire(execution.max_threads <= context_.ThreadLimit(),
                   ArrayErrorCode::kThread);
      CheckTileBindings(sources_, &WickTileSource<T>::read);
      std::size_t axis = 0;
      for (std::size_t slot = 0; slot < inputs_.size(); ++slot) {
        const auto rank = Data::binding_ranks[slot];
        ArrayRequire(rank == 2 || rank == 4 || ((rank == ranks) || ...),
                     ArrayErrorCode::kExpression);
        ArrayRequire(axis <= Data::binding_domains.size() &&
                         rank <= Data::binding_domains.size() - axis,
                     ArrayErrorCode::kExpression);
        std::visit(
            [&](auto view) {
              if (!view.IsBound() && bindings_ == Bindings::kStructuralZeros) {
                ArrayRequire(FindTileBinding(sources_, slot) == nullptr,
                             ArrayErrorCode::kLayout);
                for (auto d :
                     std::span(Data::binding_domains).subspan(axis, rank)) {
                  ArrayRequire(d < domains_.size(),
                               ArrayErrorCode::kExpression);
                }
                axis += rank;
                return;
              }
              const auto& array = view.Descriptor();
              ArrayRequire(
                  &array.Context() == &context_ &&
                      array.State() == GlobalArrayState::kComplete &&
                      array.Shape().size() == Data::binding_ranks[slot],
                  ArrayErrorCode::kLayout);
              const auto* source = FindTileBinding(sources_, slot);
              const bool external = source != nullptr;
              ArrayRequire(
                  array.HasPayload() != external &&
                      (!external || source->identity == array.Identity()),
                  ArrayErrorCode::kLayout);
              words[header + 3 * slot] = array.Identity();
              words[header + 3 * slot + 1] = view.IsConjugated();
              words[header + 3 * slot + 2] = external;
              for (std::size_t a = 0; a < array.Shape().size(); ++a) {
                ArrayRequire(axis < Data::binding_domains.size() &&
                                 Data::binding_domains[axis] < domains_.size(),
                             ArrayErrorCode::kExpression);
                auto& domain = domains_[Data::binding_domains[axis++]];
                const auto edges = array.Boundaries(a);
                if (!domain.bound) {
                  domain = {array.Shape()[a], edges.size() > 1 ? edges[1] : 1,
                            edges.size() - 1, true};
                }
                CheckAxis(domain, array.Shape()[a], edges);
              }
            },
            inputs_[slot]);
        axes_[slot + 1] = axis;
      }
      ArrayRequire(axis == Data::binding_domains.size(),
                   ArrayErrorCode::kExpression);
    });
    context_.MatchWords(words);
    context_.Validate([&] { Prepare(execution, local_shape); });
    identity_ = context_.NewIdentity();
    for (const auto& slot : inputs_) {
      std::visit(
          [](auto view) {
            if (view.IsBound()) {
              view.Descriptor().RetainBorrow();
            }
          },
          slot);
    }
    context_.RetainResource();
  }
  DistributedWickEquationPlan(const DistributedWickEquationPlan&) = delete;
  DistributedWickEquationPlan& operator=(const DistributedWickEquationPlan&) =
      delete;
  ~DistributedWickEquationPlan() {
    for (const auto& slot : inputs_) {
      std::visit(
          [](auto view) {
            if (view.IsBound()) {
              view.Descriptor().ReleaseBorrow();
            }
          },
          slot);
    }
    context_.ReleaseResource();
  }

  std::size_t MemoryBytes() const {
    return budget_.Stats().live_bytes;
  }
  bool UsesBinding(std::size_t binding) const {
    for (const auto& term : *terms_) {
      for (const auto& port : std::span(term.ports).first(term.operands)) {
        if (port.binding == binding) {
          return true;
        }
      }
    }
    return false;
  }
  std::size_t PanelBytes() const {
    return panels_.Bytes();
  }

  void AddRemoteInputs(DistributedWickRemoteScratch<T>& cache,
                       std::size_t first_binding) const
    requires(kRank == 0)
  {
    (void)AddRemoteInputs(cache, first_binding, {}, context_.Rank(),
                          context_.Size());
  }
  template <class U>
  void AddRemoteInputs(DistributedWickRemoteScratch<T>& cache,
                       std::size_t first_binding,
                       GlobalArrayView<U, kRank> output) const
    requires(kRank > 0)
  {
    const auto& layout = output.Descriptor();
    for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
      if (!AddRemoteInputs(cache, first_binding,
                           layout.Coordinates(layout.LocalTileId(i)), 0, 1)) {
        break;
      }
    }
  }

  // Local, optional preparation. Call after reserving all mandatory storage.
  // The first immutable_inputs bindings must not change during this plan's
  // lifetime. Other inputs are fetched afresh for each evaluation.
  std::size_t PrepareRemotePanelCache(std::size_t byte_limit,
                                      std::size_t immutable_inputs = 0) {
    context_.CheckThread();
    ArrayRequire(immutable_inputs <= inputs_.size(), ArrayErrorCode::kBounds);
    if (remote_.keys.Size()) {
      ArrayRequire(immutable_inputs == immutable_inputs_,
                   ArrayErrorCode::kLayout);
      return remote_.Bytes();
    }
    const auto bytes = PreparePanelSlots(remote_, byte_limit, pending_.Bytes(),
                                         immutable_inputs ? 512UZ : 32UZ);
    if (bytes) {
      immutable_inputs_ = immutable_inputs;
      const auto slots = remote_.keys.Size();
      if (immutable_inputs == inputs_.size() && !mixed_ready_) {
        immutable_slots_ = slots;
      } else if (immutable_inputs && slots > 1) {
        immutable_slots_ = slots - std::min(32UZ, slots / 2);
      }
      std::ranges::fill(remote_.keys.Span(), kEmptyPanel);
    }
    return bytes;
  }

  std::size_t PrepareCotangentBuffer(std::size_t byte_limit,
                                     std::size_t max_slots = 32)
    requires derivatives
  {
    return PreparePanelSlots(pending_, byte_limit, remote_.Bytes(), max_slots);
  }

  // Collective. If any rank lacks workspace, all ranks keep the RMA path.
  bool PrepareCotangentExchange(std::size_t byte_limit)
    requires derivatives
  {
#if defined(AUTOQC_USE_MPI)
    if (context_.Size() > 1 && !exchange_) {
      owned_exchange_.emplace(context_);
      if (owned_exchange_->Prepare(
              budget_.GetAllocator(), memory_.counts[kResult + 1],
              std::min(byte_limit, budget_.AvailableBytes()))) {
        exchange_ = &*owned_exchange_;
      } else {
        owned_exchange_.reset();
      }
    }
    return exchange_ != nullptr;
#else
    (void)byte_limit;
    return false;
#endif
  }

#if defined(AUTOQC_USE_MPI)
  // The prepared exchange must outlive its borrowers. Each evaluation drains
  // it before another equation may use it.
  void BindCotangentExchange(MpiPanelExchange<T>& exchange)
    requires derivatives
  {
    ArrayRequire(!exchange_ && exchange.ReadyFor(context_),
                 ArrayErrorCode::kLayout);
    exchange_ = &exchange;
  }
#endif

  // Optional collective preparation. The ordinary value/JVP/VJP path
  // keeps its original workspace. A failed admission leaves this plan intact.
  std::size_t PrepareDirectionalPullback(std::size_t byte_limit)
    requires derivatives
  {
    context_.MatchWords(std::array<std::uint64_t, 3>{
        std::to_underlying(Operation::kPrepareDirectionalPullback), identity_,
        mixed_ready_});
    if (mixed_ready_) {
      return mixed_.Bytes();
    }
    Buffer<T> storage;
    context_.Validate([&] {
      std::size_t workspace = 0;
      for (const auto& term : *terms_) {
        const auto views = Views(term);
        workspace = std::max(
            workspace, EinsumVjpJvpWorkspaceElements<T>(
                           *term.plan, std::span(views).first(term.operands)));
      }
      const auto count =
          ArraySizeAdd(memory_.offsets[Data::kMaxInputs], workspace);
      ArrayRequire(ArrayMultiply(count, sizeof(T)) <= byte_limit,
                   ArrayErrorCode::kWorkspace);
      auto buffer =
          Buffer<T>::CreateForOverwrite(budget_.GetAllocator(), count);
      ArrayRequire(bool(buffer), ArrayErrorCode::kWorkspace);
      storage = std::move(buffer).Value();
    });
    mixed_ = std::move(storage);
    mixed_ready_ = true;
    return mixed_.Bytes();
  }

  // An unbound direction denotes zero without allocating a distributed field.
  void ValidateDirections(const Inputs& tangent)
    requires derivatives
  {
    CheckBindings(tangent);
  }

  void ValidateAdjoints(const Adjoints& bars,
                        std::span<const WickTileSink<T>> sinks = {})
    requires derivatives
  {
    CheckBindings(bars, sinks);
  }

  void ValidateDirectionalPullback(
      const Inputs& tangent, const Adjoints& bars,
      std::span<const WickTileSource<T>> sources = {},
      std::span<const WickTileSink<T>> sinks = {})
    requires derivatives
  {
    CheckBindings(tangent, sources);
    CheckBindings(bars, sinks);
    CheckDirectionalPullback(tangent, bars);
  }

  T Value(DistributedWickRemoteScratch<T>* shared = nullptr)
    requires(kRank == 0)
  {
    return Scalar<Evaluation::kValue>(nullptr, nullptr, {}, shared);
  }
  T ValueJvp(const Inputs& directions,
             DistributedWickRemoteScratch<T>* shared = nullptr,
             std::span<const WickTileSource<T>> sources = {})
    requires(derivatives && kRank == 0)
  {
    return Scalar<Evaluation::kJvp>(&directions, nullptr, {}, shared, {}, {},
                                    sources);
  }
  void ValueVjpInto(T seed, const Adjoints& bars,
                    DistributedWickRemoteScratch<T>* shared = nullptr,
                    std::span<const WickTileSink<T>> sinks = {})
    requires(derivatives && kRank == 0)
  {
    (void)Scalar<Evaluation::kVjp>(nullptr, &bars, seed, shared, {}, sinks);
  }
  void ValueVjpJvpInto(T seed, T seed_direction, const Inputs& directions,
                       const Adjoints& adjoint_direction,
                       DistributedWickRemoteScratch<T>* shared = nullptr,
                       std::span<const WickTileSource<T>> sources = {},
                       std::span<const WickTileSink<T>> sinks = {})
    requires(derivatives && kRank == 0)
  {
    (void)Scalar<Evaluation::kVjpJvp>(&directions, &adjoint_direction, seed,
                                      shared, seed_direction, sinks, sources);
  }

  // With a selector, unselected output tiles keep their previous values.
  template <std::size_t rank, class Select = std::nullptr_t>
    requires(rank == kRank && rank != 0)
  void ResidualInto(GlobalArrayView<T, rank> output,
                    DistributedWickRemoteScratch<T>* shared = nullptr,
                    bool accumulate = false, const Select& select = nullptr) {
    Residual<Evaluation::kValue>(output, nullptr, nullptr, shared, nullptr,
                                 nullptr, accumulate, {}, select);
  }
  // The streamed sink for this model reads only the prepared representatives.
  // If preparation cannot fit, the ordinary full-tile stream is still valid.
  template <std::size_t rank, class SelectTile, class SelectElement>
    requires(rank == kRank && rank != 0)
  void PrepareResidualReuse(GlobalArrayView<const T, rank> model,
                            std::size_t bytes, const SelectTile& select_tile,
                            const SelectElement& select_element) {
    context_.CheckThread();
    const auto& dst = model.Descriptor();
    ArrayRequire(!reuse_ && &dst.Context() == &context_ &&
                     !model.IsConjugated() &&
                     dst.Distribution() != GlobalArrayDistribution::kReplicated,
                 ArrayErrorCode::kLayout);
    if (!bytes || exact_output_) {
      return;
    }
    for (std::size_t a = 0; a < rank; ++a) {
      CheckAxis(domains_[Data::output_domains[a]], dst.Shape()[a],
                dst.Boundaries(a));
    }
    // The optional scan is bounded even when the ambient grid is very sparse.
    constexpr std::size_t kMaxInspectedElements = 1UZ << 20;
    if (dst.LocalTileCount() > kMaxInspectedElements) {
      return;
    }
    try {
      auto& work = reuse_.emplace(budget_.GetAllocator(),
                                  std::min(bytes, budget_.AvailableBytes()),
                                  dst.Identity());
      std::size_t inspected = 0;
      for (std::size_t t = 0; t < dst.LocalTileCount(); ++t) {
        const auto id = dst.LocalTileId(t);
        if (!select_tile(model, id)) {
          continue;
        }
        const auto origin = dst.TileOrigin(id);
        const auto shape = dst.TileShape(id);
        const auto count = ArrayProduct(shape);
        if (count > kMaxInspectedElements - inspected) {
          reuse_.reset();
          return;
        }
        inspected += count;
        const auto first = work.elements.size();
        for (std::size_t i = 0; i < count; ++i) {
          auto at = origin;
          typename ResidualReuse::Coordinates local{};
          std::size_t n = i, offset = 0;
          for (std::size_t a = rank; a-- > 0;) {
            local[a] = n % shape[a];
            n /= shape[a];
            at[a] += local[a];
            offset += local[a] * static_cast<std::size_t>(output_strides_[a]);
          }
          if (select_element(at)) {
            work.elements.push_back({local, offset});
          }
        }
        if (first != work.elements.size()) {
          work.tiles.push_back({id, first, work.elements.size()});
        }
      }
      if (work.tiles.empty()) {
        return;
      }
      if (terms_->size() > work.budget.AvailableBytes() /
                               sizeof(typename ResidualReuse::Task) /
                               work.tiles.size()) {
        reuse_.reset();
        return;
      }
      PrepareReuseTasks(dst, work);
      if constexpr (kRank >= 8 && !std::is_arithmetic_v<T>) {
        PrepareReusePoints(work);
      }
    } catch (const std::bad_alloc&) {
      reuse_.reset();
    }
  }

  // The sink consumes the borrowed tile without entering a collective.
  // An opted-in prepared selection initializes only its documented elements.
  template <std::size_t rank, class Sink, class Select = std::nullptr_t>
    requires(rank == kRank && rank != 0)
  void ForEachResidualTile(GlobalArrayView<const T, rank> model, Sink&& sink,
                           DistributedWickRemoteScratch<T>* shared = nullptr,
                           const Select& select = nullptr,
                           bool use_prepared_selection = false) {
    Residual<Evaluation::kValue>(
        model, nullptr, nullptr, shared, std::forward<Sink>(sink), nullptr,
        false, {}, select, {}, {}, nullptr, use_prepared_selection);
  }
  template <std::size_t rank, class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualJvpInto(const Inputs& directions,
                       GlobalArrayView<T, rank> output, bool accumulate = false,
                       DistributedWickRemoteScratch<T>* shared = nullptr,
                       const Select& select = nullptr,
                       std::span<const WickTileSource<T>> sources = {}) {
    Residual<Evaluation::kJvp>(output, &directions, nullptr, shared, nullptr,
                               nullptr, accumulate, {}, select, sources);
  }
  // Read directions by tile and consume each owner-result tile in place.
  // A layout-only direction needs exactly one matching immutable source.
  // The model gives only the output layout. Callbacks keep all source data
  // immutable and must not enter a collective operation.
  template <std::size_t rank, class Sink, class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ForEachResidualJvpTile(const Inputs& directions,
                              std::span<const WickTileSource<T>> sources,
                              GlobalArrayView<const T, rank> model, Sink&& sink,
                              DistributedWickRemoteScratch<T>* shared = nullptr,
                              const Select& select = nullptr) {
    Residual<Evaluation::kJvp>(model, &directions, nullptr, shared,
                               std::forward<Sink>(sink), nullptr, false, {},
                               select, sources);
  }
  template <std::size_t rank>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpInto(GlobalArrayView<const T, rank> seed,
                       const Adjoints& bars) {
    Residual<Evaluation::kVjp>(seed, nullptr, &bars);
  }

  // The model supplies layout only. Seed data is in compact LocalTileId
  // order and may be borrowed directly from the solver's input vector.
  // An optional selector may omit tiles with structurally zero seeds.
  template <std::size_t rank, class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpInto(GlobalArrayView<const T, rank> model,
                       std::span<const T> local_seed, const Adjoints& bars,
                       DistributedWickRemoteScratch<T>* shared = nullptr,
                       std::span<const WickTileSink<T>> sinks = {},
                       const Select& select = nullptr) {
    Residual<Evaluation::kVjp>(model, nullptr, &bars, shared, nullptr,
                               &local_seed, false, {}, select, {}, sinks);
  }

  // Read one owner tile into the existing, possibly padded seed view.
  // With prepared selection, only the recorded coordinates may be nonzero.
  template <std::size_t rank, class Read, class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpFromTiles(GlobalArrayView<const T, rank> model,
                            const Adjoints& bars, const Read& read,
                            DistributedWickRemoteScratch<T>* shared = nullptr,
                            std::span<const WickTileSink<T>> sinks = {},
                            const Select& select = nullptr,
                            bool use_prepared_selection = false) {
    Residual<Evaluation::kVjp>(model, nullptr, &bars, shared, read, nullptr,
                               false, {}, select, {}, sinks, nullptr,
                               use_prepared_selection);
  }

  // Local seeds follow the layout's compact LocalTileId order. An empty
  // seed direction represents zero. Adds to the directional cotangents.
  template <std::size_t rank, class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpJvpInto(GlobalArrayView<const T, rank> model,
                          std::span<const T> seed,
                          std::span<const T> seed_direction,
                          const Inputs& directions,
                          const Adjoints& adjoint_direction,
                          DistributedWickRemoteScratch<T>* shared = nullptr,
                          std::span<const WickTileSource<T>> sources = {},
                          const Select& select = nullptr) {
    Residual<Evaluation::kVjpJvp>(model, &directions, &adjoint_direction,
                                  shared, nullptr, &seed, false, seed_direction,
                                  select, sources);
  }

  template <std::size_t rank, class Read>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpJvpFromTiles(
      GlobalArrayView<const T, rank> model, const Read& read,
      std::span<const T> seed_direction, const Inputs& directions,
      const Adjoints& bars, DistributedWickRemoteScratch<T>* shared,
      std::span<const WickTileSource<T>> sources = {}) {
    Residual<Evaluation::kVjpJvp>(
        model, &directions, &bars, shared,
        [&](std::size_t tile, NDArray<T> target) {
          if (target.IsContiguous()) {
            read(target.Storage().first(target.Size()));
          } else {
            const auto values = Edge(target.Size());
            read(values);
            CopyInto(NDArray<const T, rank>(values,
                                            model.Descriptor().TileShape(tile)),
                     target);
          }
        },
        nullptr, false, seed_direction, nullptr, sources);
  }

  // Both seed callbacks fill a borrowed owner tile, possibly with padding.
  template <std::size_t rank, class Read, class ReadDirection,
            class Select = std::nullptr_t>
    requires(derivatives && rank == kRank && rank != 0)
  void ResidualVjpJvpFromTiles(
      GlobalArrayView<const T, rank> model, const Inputs& directions,
      const Adjoints& bars, const Read& read,
      const ReadDirection& read_direction,
      std::span<const WickTileSource<T>> sources,
      std::span<const WickTileSink<T>> sinks,
      DistributedWickRemoteScratch<T>* shared = nullptr,
      const Select& select = nullptr) {
    Residual<Evaluation::kVjpJvp>(model, &directions, &bars, shared, read,
                                  nullptr, false, {}, select, sources, sinks,
                                  read_direction);
  }

 private:
  std::size_t PreparePanelSlots(PanelSlots& cache, std::size_t byte_limit,
                                std::size_t other_bytes,
                                std::size_t max_slots = 32) {
    context_.CheckThread();
    if ((context_.Size() == 1 && sources_.empty()) || cache.keys.Size()) {
      return cache.Bytes();
    }
    constexpr std::size_t kMaxBytes = 512UZ << 10;
    const auto stride = memory_.counts[kResult + 1];
    const auto slot_bytes =
        ArraySizeAdd(ArrayMultiply(stride, sizeof(T)), sizeof(PanelKey));
    const auto available = std::min(
        {budget_.AvailableBytes(), byte_limit, kMaxBytes - other_bytes});
    const auto slots = std::min(max_slots, available / slot_bytes);
    if (!stride || !slots) {
      return 0;
    }
    const auto a = budget_.GetAllocator();
    auto keys = Buffer<PanelKey>::CreateForOverwrite(a, slots);
    if (!keys) {
      return 0;
    }
    auto values =
        Buffer<T>::CreateForOverwrite(a, ArrayMultiply(slots, stride));
    if (!values) {
      return 0;
    }
    cache.keys = std::move(keys).Value();
    cache.values = std::move(values).Value();
    return ArrayMultiply(slots, slot_bytes);
  }

  struct Cotangents {
    const Adjoints* bars;
    std::span<const WickTileSink<T>> sinks;
    mutable std::exception_ptr failure;
  };
  struct RunState {
    const Inputs* directions;
    const Cotangents& cotangents;
    DistributedWickRemoteScratch<T>* shared;
    PanelCache primal = EmptyCache(), tangent = EmptyCache();
    std::span<const WickTileSource<T>> direction_sources{};
  };
  static PanelCache EmptyCache() {
    PanelCache cache;
    cache.fill(kEmptyPanel);
    return cache;
  }
  struct DeferredReads;
#if defined(AUTOQC_USE_MPI)
  struct DeferredReads {
    struct Entry {
      std::span<const T> panel;
      std::span<T> saved;
      PanelKey* slot;
      PanelKey key;
    };

    explicit DeferredReads(const ExecutionContext& context) : batch(context) {}

    void Wait() {
      if (!size) {
        return;
      }
      batch.Wait();
      for (const auto& entry : std::span(entries).first(size)) {
        if (entry.slot) {
          std::ranges::copy(entry.panel, entry.saved.begin());
          *entry.slot = entry.key;
        }
      }
      size = 0;
    }
    void WaitForPanel(const T* panel) {
      if (std::ranges::any_of(std::span(entries).first(size),
                              [panel](const auto& entry) {
                                return entry.panel.data() == panel;
                              })) {
        Wait();
      }
    }
    void WaitForSlot(const PanelKey* slot) {
      if (std::ranges::any_of(
              std::span(entries).first(size),
              [slot](const auto& entry) { return entry.slot == slot; })) {
        Wait();
      }
    }

    GlobalArrayReadBatch batch;
    std::array<Entry, 2 * Data::kMaxInputs> entries;
    std::size_t size = 0;
  };
#endif
  void CheckDirectionalPullback(const Inputs& directions,
                                const Adjoints& bars) {
    context_.Require(mixed_ready_, ArrayErrorCode::kWorkspace);
    context_.Validate([&] {
      for (const auto& bar : bars) {
        std::visit(
            [&](auto view) {
              if (view.IsBound()) {
                Disjoint(directions, view.Descriptor());
              }
            },
            bar);
      }
    });
  }
  template <Evaluation mode>
  T Scalar(const Inputs* directions, const Adjoints* bars, T seed,
           DistributedWickRemoteScratch<T>* shared = nullptr,
           T seed_direction = {}, std::span<const WickTileSink<T>> sinks = {},
           std::span<const WickTileSource<T>> direction_sources = {}) {
    constexpr bool reverse =
        mode == Evaluation::kVjp || mode == Evaluation::kVjpJvp;
    constexpr bool forward =
        mode == Evaluation::kJvp || mode == Evaluation::kVjpJvp;
    const auto bits = GlobalArrayScalarWords(seed);
    context_.MatchWords(std::array<std::uint64_t, 5>{
        static_cast<std::uint64_t>(Operation::kValue), identity_,
        static_cast<std::uint64_t>(mode), bits[0], bits[1]});
    if constexpr (mode == Evaluation::kVjpJvp) {
      context_.MatchWords(GlobalArrayScalarWords(seed_direction));
      CheckDirectionalPullback(*directions, *bars);
      memory_.Bind(panels_.Span(), kResult + 2)[0] = seed_direction;
    }
    context_.Validate([&] {
      CheckEpoch(inputs_);
      CheckSharedScratch(shared);
    });
    if constexpr (forward) {
      CheckBindings(*directions, direction_sources);
    }
    if constexpr (reverse) {
      CheckBindings(*bars, sinks);
      Result()[0] = seed;
    }
    const Cotangents cotangents{.bars = bars, .sinks = sinks, .failure = {}};
    RunPhase<reverse>(cotangents, [&] {
      std::ranges::fill(remote_.keys.Span().subspan(immutable_slots_),
                        kEmptyPanel);
      if constexpr (reverse) {
        std::ranges::fill(pending_.keys.Span(), kEmptyPanel);
      }
      RunState state{directions, cotangents, shared};
      state.direction_sources = direction_sources;
      Evaluate<mode>({}, static_cast<std::size_t>(context_.Rank()),
                     static_cast<std::size_t>(context_.Size()), state);
      if constexpr (reverse) {
        FlushCotangents(cotangents);
      }
    });
    if constexpr (reverse) {
      Publish(*bars);
      return T{};
    } else {
      return context_.Sum(Result()[0]);
    }
  }
  template <Evaluation mode, class V, std::size_t rank,
            class Sink = std::nullptr_t, class Select = std::nullptr_t,
            class ReadDirection = std::nullptr_t>
  void Residual(GlobalArrayView<V, rank> output, const Inputs* directions,
                const Adjoints* bars,
                DistributedWickRemoteScratch<T>* shared = nullptr,
                Sink&& sink = nullptr,
                const std::span<const T>* local_seed = nullptr,
                bool accumulate = false,
                std::span<const T> local_seed_direction = {},
                const Select& select = nullptr,
                std::span<const WickTileSource<T>> direction_sources = {},
                std::span<const WickTileSink<T>> sinks = {},
                const ReadDirection& read_direction = nullptr,
                [[maybe_unused]] bool use_prepared_selection = false) {
    constexpr bool reverse =
        mode == Evaluation::kVjp || mode == Evaluation::kVjpJvp;
    constexpr bool forward =
        mode == Evaluation::kJvp || mode == Evaluation::kVjpJvp;
    constexpr bool callback = !std::same_as<Sink, std::nullptr_t>;
    constexpr bool stream = callback && !reverse;
    constexpr bool read_seed = callback && reverse;
    context_.Validate([&] {
      CheckEpoch(inputs_);
      const auto& dst = output.Descriptor();
      CheckSharedScratch(shared);
      if (shared) {
        shared->Check(dst);
      }
      ArrayRequire(
          &dst.Context() == &context_ &&
              dst.State() == GlobalArrayState::kComplete &&
              dst.Distribution() != GlobalArrayDistribution::kReplicated &&
              (stream || read_seed || local_seed ||
               (dst.HasPayload() && !dst.RemoteAccessOpen())),
          ArrayErrorCode::kLayout);
      for (std::size_t a = 0; a < rank; ++a) {
        CheckAxis(domains_[Data::output_domains[a]], dst.Shape()[a],
                  dst.Boundaries(a));
      }
      if (exact_output_) {
        for (std::size_t i = 0; i < dst.LocalTileCount(); ++i) {
          ArrayRequire(dst.TileShape(dst.LocalTileId(i)) == output_shape_,
                       ArrayErrorCode::kLayout);
        }
      }
      if constexpr (!stream) {
        if constexpr (!reverse) {
          Disjoint(inputs_, dst);
          if constexpr (forward) {
            Disjoint(*directions, dst);
          }
        } else if (local_seed || !local_seed_direction.empty()) {
          std::size_t count = 0;
          if (dst.HasPayload()) {
            count = dst.LocalStorage().size();
          } else {
            for (std::size_t i = 0; i < dst.LocalTileCount(); ++i) {
              count = ArraySizeAdd(
                  count, ArrayProduct(dst.TileShape(dst.LocalTileId(i))));
            }
          }
          ArrayRequire(!output.IsConjugated() &&
                           (!local_seed || local_seed->size() == count) &&
                           (local_seed_direction.empty() ||
                            local_seed_direction.size() == count),
                       ArrayErrorCode::kShape);
          for (const auto& bar : *bars) {
            std::visit(
                [&](auto view) {
                  if (view.IsBound()) {
                    if (local_seed) {
                      view.Descriptor().CheckScratch(
                          std::as_bytes(*local_seed));
                    }
                    if constexpr (mode == Evaluation::kVjpJvp) {
                      view.Descriptor().CheckScratch(
                          std::as_bytes(local_seed_direction));
                    }
                  }
                },
                bar);
          }
        } else if constexpr (!read_seed) {
          Disjoint(*bars, dst);
        }
      }
      if constexpr (read_seed) {
        ArrayRequire(!output.IsConjugated(), ArrayErrorCode::kLayout);
        Disjoint(*bars, dst);
      }
    });
    const auto operation = stream       ? Operation::kResidualTiles
                           : read_seed  ? Operation::kSeedTiles
                           : local_seed ? Operation::kPackedSeed
                                        : Operation::kResidual;
    context_.MatchWords(std::array<std::uint64_t, 6>{
        static_cast<std::uint64_t>(operation), identity_,
        static_cast<std::uint64_t>(mode), output.Descriptor().Identity(),
        output.IsConjugated(), accumulate});
    if constexpr (forward) {
      CheckBindings(*directions, direction_sources);
    }
    if constexpr (reverse) {
      CheckBindings(*bars, sinks);
    }
    if constexpr (mode == Evaluation::kVjpJvp) {
      CheckDirectionalPullback(*directions, *bars);
    }
    const Cotangents cotangents{.bars = bars, .sinks = sinks, .failure = {}};
    RunPhase<reverse>(cotangents, [&] {
      const auto& dst = output.Descriptor();
      std::ranges::fill(remote_.keys.Span().subspan(immutable_slots_),
                        kEmptyPanel);
      if constexpr (reverse) {
        std::ranges::fill(pending_.keys.Span(), kEmptyPanel);
      }
      RunState state{directions, cotangents, shared};
      state.direction_sources = direction_sources;
      if constexpr (stream && mode == Evaluation::kValue && !derivatives) {
        if (use_prepared_selection && reuse_ &&
            reuse_->identity == dst.Identity()) {
          EvaluateReuse(dst, state, sink);
          return;
        }
      }
      if constexpr (read_seed && mode == Evaluation::kVjp) {
        if (use_prepared_selection && reuse_ &&
            reuse_->identity == dst.Identity()) {
          EvaluateReuseAdjoint(dst, state, sink);
          FlushCotangents(cotangents);
          return;
        }
      }
      std::size_t seed_offset = 0;
      for (std::size_t local = 0; local < dst.LocalTileCount(); ++local) {
        const auto tile = dst.LocalTileId(local);
        if constexpr (!reverse && !std::same_as<Select, std::nullptr_t>) {
          if constexpr (stream) {
            if (!select(tile)) {
              continue;
            }
          } else if (!select(output, tile)) {
            continue;
          }
        }
        if constexpr (reverse) {
          const auto shape = dst.TileShape(tile);
          const auto count = ArrayProduct(shape);
          const auto offset = seed_offset;
          seed_offset += count;
          if constexpr (!std::same_as<Select, std::nullptr_t>) {
            if (!select(output, tile)) {
              continue;
            }
          }
          std::ranges::fill(Result(), T{});
          const NDArray<T> target(Result(), shape, output_strides_);
          if constexpr (read_seed) {
            sink(tile, target);
          } else if (local_seed) {
            CopyInto(NDArray<const T, rank>(local_seed->subspan(offset, count),
                                            shape),
                     target);
          } else {
            const auto lease = output.LocalTile(tile);
            CopyInto(lease.View(), target);
          }
          if constexpr (mode == Evaluation::kVjpJvp) {
            auto direction = memory_.Bind(panels_.Span(), kResult + 2);
            std::ranges::fill(direction, T{});
            const NDArray<T> target_direction(direction, shape,
                                              output_strides_);
            if constexpr (!std::same_as<ReadDirection, std::nullptr_t>) {
              read_direction(tile, target_direction);
            } else if (!local_seed_direction.empty()) {
              CopyInto(NDArray<const T, rank>(
                           local_seed_direction.subspan(offset, count), shape),
                       target_direction);
            }
          }
        }
        Evaluate<mode>(dst.Coordinates(tile), 0, 1, state);
        if constexpr (stream) {
          sink(tile, Input(Result(), dst.TileShape(tile), output_strides_));
        } else if constexpr (!reverse) {
          auto lease = output.WriteLocalTile(tile);
          const auto tile = lease.View();
          const Input value(Result(), tile.shape(), output_strides_);
          if (accumulate) {
            for (std::size_t j = 0; j < tile.Size(); ++j) {
              tile.data()[j] += value.Read(value.LinearOffset(j));
            }
          } else {
            CopyInto(value, tile);
          }
        }
      }
      if constexpr (reverse) {
        FlushCotangents(cotangents);
      }
    });
    if constexpr (reverse) {
      Publish(*bars);
    }
  }
  void CheckSharedScratch(const DistributedWickRemoteScratch<T>* shared) const {
    if (!shared) {
      return;
    }
    for (const auto& input : inputs_) {
      std::visit(
          [&](auto view) {
            if (view.IsBound()) {
              shared->Check(view.Descriptor());
            }
          },
          input);
    }
  }
  static void Disjoint(const auto& slots, const auto& dst) {
    for (const auto& slot : slots) {
      std::visit(
          [&](auto view) {
            if (!view.IsBound()) {
              return;
            }
            const auto& src = view.Descriptor();
            ArrayRequire(src.Identity() != dst.Identity(),
                         ArrayErrorCode::kAliasing);
            if (dst.HasPayload()) {
              src.CheckScratch(std::as_bytes(dst.LocalStorage()));
            }
          },
          slot);
    }
  }
  template <class Slots, bool reverse = std::same_as<Slots, Adjoints>>
  void CheckBindings(
      const Slots& slots,
      std::span<
          const std::conditional_t<reverse, WickTileSink<T>, WickTileSource<T>>>
          external = {}) {
    std::array<std::uint64_t, Data::kBindings + (reverse ? 1 : 0)> identities{};
    context_.Validate([&] {
      if constexpr (reverse) {
        CheckTileBindings(external, &WickTileSink<T>::add);
        bool owner_sinks = false;
        for (const auto& sink : external) {
          ArrayRequire(sink.placement <= WickTileSinkPlacement::kSource,
                       ArrayErrorCode::kLayout);
          owner_sinks |= sink.placement == WickTileSinkPlacement::kOwner;
          identities.back() =
              (identities.back() ^
               (2 * (sink.binding + 1) + std::to_underlying(sink.placement))) *
              1099511628211ULL;
        }
#if defined(AUTOQC_USE_MPI)
        ArrayRequire(!owner_sinks || context_.Size() == 1 || exchange_,
                     ArrayErrorCode::kWorkspace);
#else
        (void)owner_sinks;
#endif
      } else {
        CheckTileBindings(external, &WickTileSource<T>::read);
      }
      CheckEpoch(slots,
                 reverse ? BindingRole::kAdjoint : BindingRole::kDirection,
                 !external.empty());
      for (std::size_t i = 0; i < slots.size(); ++i) {
        std::visit(
            [&](auto next) {
              const auto* tile_io = FindTileBinding(external, i);
              ArrayRequire(!tile_io || next.IsBound(), ArrayErrorCode::kLayout);
              if (bindings_ == Bindings::kStructuralZeros &&
                  !std::visit([](auto view) { return view.IsBound(); },
                              inputs_[i])) {
                ArrayRequire(!next.IsBound(), ArrayErrorCode::kLayout);
                return;
              }
              if (!next.IsBound()) {
                return;
              }
              const auto& dst = next.Descriptor();
              ArrayRequire(&dst.Context() == &context_ &&
                               dst.State() == GlobalArrayState::kComplete &&
                               dst.Shape().size() == Data::binding_ranks[i],
                           ArrayErrorCode::kLayout);
              ArrayRequire(
                  dst.HasPayload() == (tile_io == nullptr) &&
                      (!tile_io || tile_io->identity == dst.Identity()),
                  ArrayErrorCode::kLayout);
              for (std::size_t a = 0; a < dst.Shape().size(); ++a) {
                CheckAxis(domains_[Data::binding_domains[axes_[i] + a]],
                          dst.Shape()[a], dst.Boundaries(a));
              }
              identities[i] = dst.Identity();
              if constexpr (reverse) {
                Disjoint(inputs_, dst);
                Disjoint(std::span(slots).first(i), dst);
              } else {
                std::visit(
                    [&](auto input) {
                      ArrayRequire(next.IsConjugated() == input.IsConjugated(),
                                   ArrayErrorCode::kLayout);
                    },
                    inputs_[i]);
              }
            },
            slots[i]);
      }
    });
    context_.MatchWords(identities);
  }
  void Publish(const Adjoints& bars) {
    if (context_.Size() > 1) {
      for (const auto& bar : bars) {
        std::visit(
            [](auto view) {
              if (view.IsBound() && view.Descriptor().HasPayload()) {
                view.Sync();
              }
            },
            bar);
      }
    }
  }

 public:
  static constexpr std::uint64_t RecipeIdentity() {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&](std::uint64_t word) {
      hash = (hash ^ word) * 1099511628211ULL;
    };
    const auto numbers = [&](const auto& values) {
      add(values.size());
      for (const auto value : values) {
        add(value);
      }
    };
    numbers(Data::binding_ranks);
    numbers(Data::binding_domains);
    numbers(Data::output_domains);
    numbers(Data::labels);
    numbers(Data::output_labels);
    for (auto use : Data::uses) {
      add(use.binding);
      add(use.conjugates);
    }
    for (auto order : Data::orders) {
      add(order.first);
      add(order.second);
    }
    for (auto term : Data::terms) {
      add(term.first_input);
      add(term.inputs);
      add(term.first_label);
      add(term.first_order);
      add(std::bit_cast<std::uint64_t>(term.real));
      add(std::bit_cast<std::uint64_t>(term.imaginary));
    }
    return hash;
  }

 private:
  static void CheckAxis(Domain domain, std::size_t size,
                        std::span<const std::size_t> edges) {
    ArrayRequire(
        domain.bound && size == domain.size && edges.size() == domain.count + 1,
        ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < domain.count; ++i) {
      ArrayRequire(
          edges[i + 1] - edges[i] == std::min(domain.width, size - edges[i]),
          ArrayErrorCode::kLayout);
    }
  }
  template <class Binding, class Callback>
  static void CheckTileBindings(std::span<const Binding> bindings,
                                Callback Binding::* callback) {
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      const auto& entry = bindings[i];
      ArrayRequire(entry.binding < Data::kBindings && entry.provider &&
                       entry.*callback &&
                       (!i || bindings[i - 1].binding < entry.binding),
                   ArrayErrorCode::kLayout);
    }
  }
  template <class Binding>
  static const Binding* FindTileBinding(std::span<const Binding> bindings,
                                        std::size_t binding) {
    if (bindings.empty() || binding < bindings.front().binding) {
      return nullptr;
    }
    const auto match =
        std::ranges::lower_bound(bindings, binding, {}, &Binding::binding);
    return match != bindings.end() && match->binding == binding ? &*match
                                                                : nullptr;
  }
  void CheckEpoch(const auto& slots, BindingRole role = BindingRole::kPrimal,
                  bool external_bindings = false) const {
    const bool write = role == BindingRole::kAdjoint;
    for (const auto& slot : slots) {
      std::visit(
          [&](auto view) {
            if (!view.IsBound() && (role != BindingRole::kPrimal ||
                                    bindings_ == Bindings::kStructuralZeros)) {
              return;
            }
            const auto& array = view.Descriptor();
            const bool replicas =
                array.Distribution() == GlobalArrayDistribution::kReplicated;
            ArrayRequire(!write || !replicas, ArrayErrorCode::kLayout);
            const bool external = !array.HasPayload();
            ArrayRequire(
                !external || role == BindingRole::kPrimal || external_bindings,
                ArrayErrorCode::kLayout);
            ArrayRequire(external || context_.Size() == 1 || replicas ||
                             array.RemoteAccessOpen(),
                         ArrayErrorCode::kBackend);
          },
          slot);
    }
  }
  void PrepareReuseTasks(const auto& dst, ResidualReuse& work) const {
    using Coordinates = ResidualReuse::Coordinates;
    using Key =
        std::array<std::size_t, 1 + 2 * Data::kMaxInputs + kLabels + kRank>;
    std::pmr::map<Key, std::pair<std::size_t, Coordinates>> groups(
        &work.resource);
    work.axes.reserve(terms_->size());
    work.tasks.reserve(ArrayMultiply(terms_->size(), work.tiles.size()));
    for (std::size_t t = 0; t < terms_->size(); ++t) {
      const auto& term = (*terms_)[t];
      Key key{};
      std::size_t key_size = 0, next_label = 0;
      std::array<std::size_t, kLabels> normalized{};
      normalized.fill(kLabels);
      key[key_size++] = term.operands;
      for (const auto& port : std::span(term.ports).first(term.operands)) {
        key[key_size++] = port.binding;
        key[key_size++] = port.conjugated;
        for (const auto label : port.labels) {
          auto& value = normalized[label];
          if (value == kLabels) {
            value = next_label++;
          }
          key[key_size++] = value;
        }
      }
      Coordinates order{};
      for (std::size_t a = 0; a < kRank; ++a) {
        order[a] = normalized[term.free_labels[a]];
      }
      auto sorted = order;
      std::ranges::sort(sorted);
      std::ranges::copy(sorted, key.begin() + key_size);
      const auto* group = &groups.try_emplace(key, t, order).first->second;
      Coordinates axes{};
      for (std::size_t a = 0; a < kRank; ++a) {
        axes[a] =
            std::ranges::find(group->second, order[a]) - group->second.begin();
      }
      work.axes.push_back(axes);
      for (std::size_t output = 0; output < work.tiles.size(); ++output) {
        const auto at = dst.Coordinates(work.tiles[output].id);
        Coordinates source{};
        for (std::size_t a = 0; a < kRank; ++a) {
          source[axes[a]] = at[a];
        }
        work.tasks.push_back({group->first, dst.TileId(source), t, output});
      }
    }
    std::ranges::sort(work.tasks);
  }

  void PrepareReusePoints(ResidualReuse& work) {
    try {
      work.points.emplace(terms_->size(), &work.resource);
      typename ResidualReuse::Coordinates zero{};
      std::array<std::ptrdiff_t, kRank> strides;
      strides.fill(1);
      auto previous = terms_->size();
      for (const auto& task : work.tasks) {
        if (task.representative == previous) {
          continue;
        }
        previous = task.representative;
        const auto& term = (*terms_)[previous];
        auto& point = (*work.points)[previous];
        std::array<std::span<const int>, Data::kMaxInputs> labels{};
        for (std::size_t i = 0; i < term.operands; ++i) {
          const auto& port = term.ports[i];
          labels[i] = port.labels;
          point.shape[i] = port.shape;
          for (std::size_t axis = 0; axis < port.rank; ++axis) {
            const auto free =
                std::ranges::find(term.free_labels, port.labels[axis]);
            if (free != term.free_labels.end()) {
              point.shape[i][axis] = 1;
              point.strides[i][free - term.free_labels.begin()] +=
                  static_cast<std::size_t>(port.strides[axis]);
            }
          }
        }
        auto views = Views(term, &point, zero);
        if constexpr (derivatives) {
          for (std::size_t i = 0; i < term.operands; ++i) {
            const auto shape = views[i].shape();
            const auto count = views[i].Size();
            point.packed.offsets[i + 1] =
                ArraySizeAdd(point.packed.offsets[i], count);
            auto tight = std::span(point.packed.strides[i]).first(shape.size());
            ContiguousStrides(shape, tight);
            views[i] = Input(views[i].Storage().first(count), shape, tight);
          }
        }
        const auto inputs = std::span(views).first(term.operands);
        try {
          point.plan.emplace(work.budget.GetAllocator(),
                             std::span(labels).first(term.operands),
                             term.free_labels,
                             std::span(Data::orders)
                                 .subspan(term.first_order, term.operands - 1),
                             inputs, workspace_.Bytes(), execution_,
                             std::span<const std::ptrdiff_t>(strides));
          if constexpr (derivatives) {
            const auto count = ArraySizeAdd(
                ArrayMultiply(2, point.packed.offsets[term.operands]),
                EinsumVjpWorkspaceElements<T>(*point.plan, inputs));
            if (count > workspace_.Size()) {
              point.plan.reset();
            }
          }
        } catch (const ArrayError& error) {
          if (error.Code() != ArrayErrorCode::kWorkspace) {
            throw;
          }
        }
      }
    } catch (const std::bad_alloc&) {
      work.points.reset();
    }
  }

  void Prepare(EinsumExecutionPolicy execution,
               std::span<const std::size_t> local_shape) {
    ArrayRequire(
        local_shape.empty() || (!derivatives && local_shape.size() == kRank),
        ArrayErrorCode::kLayout);
    for (std::size_t a = 0; a < kRank; ++a) {
      ArrayRequire(Data::output_domains[a] < domains_.size() &&
                       domains_[Data::output_domains[a]].bound,
                   ArrayErrorCode::kExpression);
      const auto width = domains_[Data::output_domains[a]].width;
      output_shape_[a] = local_shape.empty() ? width : local_shape[a];
      ArrayRequire(output_shape_[a] > 0 && output_shape_[a] <= width,
                   ArrayErrorCode::kLayout);
      exact_output_ |= output_shape_[a] < width;
    }
    ContiguousStrides(output_shape_, output_strides_);
    std::array<std::size_t, Data::kMaxInputs> capacities{};
    const auto uses = [&](const WickEquationStep& spec) {
      ArrayRequire(
          spec.inputs && spec.inputs <= Data::kMaxInputs &&
              spec.first_input <= Data::uses.size() &&
              spec.inputs <= Data::uses.size() - spec.first_input &&
              spec.first_order <= Data::orders.size() &&
              spec.inputs - 1 <= Data::orders.size() - spec.first_order,
          ArrayErrorCode::kExpression);
      return std::span(Data::uses).subspan(spec.first_input, spec.inputs);
    };
    const auto present = [&](const WickEquationStep& spec) {
      bool enabled = true;
      for (const auto use : uses(spec)) {
        ArrayRequire(use.binding < inputs_.size(), ArrayErrorCode::kExpression);
        enabled &= std::visit([](auto view) { return view.IsBound(); },
                              inputs_[use.binding]);
      }
      return enabled;
    };
    const bool zeros = bindings_ == Bindings::kStructuralZeros;
    terms_.emplace(zeros ? std::ranges::count_if(Data::terms, present)
                         : Data::terms.size(),
                   &resource_);
    std::size_t next = 0;
    for (std::size_t t = 0; t < Data::terms.size(); ++t) {
      const auto spec = Data::terms[t];
      if (zeros && !present(spec)) {
        continue;
      }
      const auto ports = uses(spec);
      auto& term = (*terms_)[next++];
      term.operands = spec.inputs;
      term.first_order = spec.first_order;
      if constexpr (std::is_arithmetic_v<T>) {
        term.coefficient = spec.real;
      } else {
        term.coefficient = T(spec.real, spec.imaginary);
      }
      term.free_labels =
          std::span(Data::output_labels).subspan(t * kRank, kRank);
      std::array<bool, kLabels> assigned{};
      std::array<std::size_t, kLabels> label_domains{};
      std::size_t position = spec.first_label;
      for (std::size_t i = 0; i < spec.inputs; ++i) {
        auto& port = term.ports[i];
        const auto use = ports[i];
        ArrayRequire(use.binding < inputs_.size(), ArrayErrorCode::kExpression);
        port.binding = use.binding;
        port.source = FindTileBinding(sources_, use.binding);
        port.conjugated = use.conjugates;
        port.rank = Data::binding_ranks[port.binding];
        ArrayRequire(position <= Data::labels.size() &&
                         port.rank <= Data::labels.size() - position,
                     ArrayErrorCode::kExpression);
        port.labels = std::span(Data::labels).subspan(position, port.rank);
        position += port.rank;
        for (std::size_t a = 0; a < port.rank; ++a) {
          const auto d = Data::binding_domains[axes_[port.binding] + a];
          port.shape[a] = domains_[d].width;
          const auto id = static_cast<std::size_t>(port.labels[a]);
          ArrayRequire(id < kLabels, ArrayErrorCode::kExpression);
          ArrayRequire(!assigned[id] || label_domains[id] == d,
                       ArrayErrorCode::kExpression);
          assigned[id] = true;
          label_domains[id] = d;
          term.tile_counts[id] = domains_[d].count;
        }
        const auto shape = std::span(port.shape).first(port.rank);
        ContiguousStrides(shape, std::span(port.strides).first(port.rank));
        port.elements = ArrayProduct(shape);
        capacities[i] = std::max(capacities[i], port.elements);
        // Keep the cached panel's padded strides. Only trim the free indices
        // of the numerical contraction to the local output extent.
        if (exact_output_) {
          for (std::size_t a = 0; a < port.rank; ++a) {
            const auto at = std::ranges::find(term.free_labels, port.labels[a]);
            if (at != term.free_labels.end()) {
              port.shape[a] = output_shape_[at - term.free_labels.begin()];
            }
          }
        }
      }
      for (std::size_t a = 0; a < kRank; ++a) {
        const auto label = term.free_labels[a];
        ArrayRequire(static_cast<std::size_t>(label) < kLabels &&
                         assigned[label] &&
                         label_domains[label] == Data::output_domains[a],
                     ArrayErrorCode::kExpression);
        assigned[label] = false;
      }
      for (std::size_t label = 0; label < assigned.size(); ++label) {
        if (assigned[label]) {
          term.reductions[term.reduced++] = label;
          term.rounds = ArrayMultiply(term.rounds, term.tile_counts[label]);
        }
      }
    }
    for (const auto count : capacities) {
      memory_.Add(std::array{count});
    }
    if constexpr (derivatives) {
      for (const auto count : capacities) {
        memory_.Add(std::array{count});
      }
    }
    memory_.Add(output_shape_);
    memory_.Add(std::array{*std::ranges::max_element(capacities)});
    if constexpr (derivatives) {
      memory_.Add(output_shape_);
    }
    auto panels = memory_.Allocate(budget_.GetAllocator());
    ArrayRequire(bool(panels), ArrayErrorCode::kWorkspace);
    panels_ = std::move(panels).Value();
    std::size_t workspace = 0;
    for (auto& term : *terms_) {
      const auto values = Views(term);
      std::array<std::span<const int>, Data::kMaxInputs> labels{};
      for (std::size_t i = 0; i < term.operands; ++i) {
        labels[i] = term.ports[i].labels;
      }
      term.plan.emplace(
          budget_.GetAllocator(), std::span(labels).first(term.operands),
          term.free_labels,
          std::span(Data::orders).subspan(term.first_order, term.operands - 1),
          std::span(values).first(term.operands), budget_.AvailableBytes(),
          execution, std::span<const std::ptrdiff_t>(output_strides_));
      workspace = std::max(workspace, term.plan->WorkspaceElements());
      if constexpr (derivatives) {
        const auto inputs = std::span(values).first(term.operands);
        workspace = std::max(
            {workspace, EinsumJvpWorkspaceElements<T>(*term.plan, inputs),
             EinsumVjpWorkspaceElements<T>(*term.plan, inputs)});
      }
    }
    auto work =
        Buffer<T>::CreateForOverwrite(budget_.GetAllocator(), workspace);
    ArrayRequire(bool(work), ArrayErrorCode::kWorkspace);
    workspace_ = std::move(work).Value();
  }
  auto Views(const Term& term,
             const ResidualReuse::PointContraction* point = nullptr,
             const ResidualReuse::Coordinates& local = {}) {
    const auto one = [&](std::size_t i) {
      i = i < term.operands ? i : 0;
      const auto& p = term.ports[i];
      std::size_t origin = 0;
      if (point) {
        for (std::size_t axis = 0; axis < kRank; ++axis) {
          origin += local[axis] * point->strides[i][axis];
        }
      }
      return Input(Panel(i, p),
                   std::span(point ? point->shape[i] : p.shape).first(p.rank),
                   std::span(p.strides).first(p.rank), origin, p.conjugated);
    };
    return [&]<std::size_t... i>(std::index_sequence<i...>) {
      return std::array{one(i)...};
    }(std::make_index_sequence<Data::kMaxInputs>{});
  }
  template <class View>
  static std::size_t Tile(View view, const Port& port,
                          const std::array<std::size_t, kLabels>& index) {
    std::remove_cvref_t<decltype(view.Descriptor().Shape())> coords{};
    for (std::size_t a = 0; a < coords.size(); ++a) {
      coords[a] = index[port.labels[a]];
    }
    return view.Descriptor().TileId(coords);
  }
  static void SetWickReductionIndex(const Term& term, std::size_t linear,
                                    std::array<std::size_t, kLabels>& index) {
    for (std::size_t r = term.reduced; r != 0; --r) {
      const auto label = term.reductions[r - 1];
      index[label] = linear % term.tile_counts[label];
      linear /= term.tile_counts[label];
    }
  }
  bool AddRemoteInputs(DistributedWickRemoteScratch<T>& cache,
                       std::size_t first_binding,
                       std::array<std::size_t, kRank> free_index,
                       std::size_t first, std::size_t stride) const {
    for (const auto& term : *terms_) {
      std::array<std::size_t, kLabels> index{};
      for (std::size_t axis = 0; axis < kRank; ++axis) {
        index[term.free_labels[axis]] = free_index[axis];
      }
      for (const auto& port : std::span(term.ports).first(term.operands)) {
        if (port.binding < first_binding || port.source) {
          continue;
        }
        const bool has_room = std::visit(
            [&](auto view) {
              for (std::size_t i = first; i < term.rounds; i += stride) {
                SetWickReductionIndex(term, i, index);
                if (!cache.Add(view, Tile(view, port, index))) {
                  return false;
                }
              }
              return true;
            },
            inputs_[port.binding]);
        if (!has_room) {
          return false;
        }
      }
    }
    return true;
  }

  std::span<T> Panel(std::size_t slot, const Port& port) {
    return memory_.Bind(panels_.Span(), slot).first(port.elements);
  }
  std::span<T> Result() {
    return memory_.Bind(panels_.Span(), kResult);
  }
  std::span<T> Edge(std::size_t count) {
    return memory_.Bind(panels_.Span(), kResult + 1).first(count);
  }
  void Fetch(const Inputs& slots, std::size_t i, const Port& port,
             const std::array<std::size_t, kLabels>& index, PanelCache& cache,
             std::size_t first_panel,
             DistributedWickRemoteScratch<T>* shared = nullptr,
             [[maybe_unused]] DeferredReads* deferred = nullptr,
             const WickTileSource<T>* direction_source = nullptr) {
    const auto packed = Panel(first_panel + i, port);
    std::visit(
        [&](auto view) {
          const auto tile = Tile(view, port, index);
          const PanelKey key{port.binding, tile};
          if (cache[i] == key) {
            return;
          }
          const bool primal = first_panel == 0;
          const auto* source = primal ? port.source : direction_source;
          auto saved_panel = key;
          std::span<T> saved;
          PanelKey* saved_key = nullptr;
          if (context_.Size() > 1 || source) {
            const auto reuse = std::ranges::find(cache, key);
            if (reuse != cache.end()) {
              const auto peer = static_cast<std::size_t>(reuse - cache.begin());
              const auto values = Panel(first_panel + peer, port);
#if defined(AUTOQC_USE_MPI)
              if (deferred) {
                deferred->WaitForPanel(values.data());
              }
#endif
              std::ranges::copy(values, packed.begin());
              cache[i] = key;
              return;
            }
            const bool keep =
                primal && immutable_slots_ && key[0] < immutable_inputs_;
            const auto first = keep ? 0UZ : immutable_slots_;
            const auto count =
                (keep ? immutable_slots_ : remote_.keys.Size()) - first;
            if (count && (primal || deferred) &&
                (source || !view.Descriptor().IsLocal(tile))) {
              // Each evaluation invalidates this partition before using a
              // direction. Its keys must not collide with primal bindings.
              if (!primal) {
                saved_panel[0] += Data::kBindings + 1;
              }
              auto slot = first + PanelSlots::Hash(saved_panel) % count;
              if (remote_.keys.Span()[slot] != saved_panel) {
                // Keep colliding tiles when spare slots exist in this
                // partition.
                auto candidate = slot;
                for (std::size_t probe = 1; probe < std::min(4UZ, count);
                     ++probe) {
                  candidate =
                      candidate + 1 == first + count ? first : candidate + 1;
                  const auto entry = remote_.keys.Span()[candidate];
                  if (entry == saved_panel) {
                    slot = candidate;
                    break;
                  }
                  if (entry == kEmptyPanel &&
                      remote_.keys.Span()[slot] != kEmptyPanel) {
                    slot = candidate;
                  }
                }
              }
              saved_key = &remote_.keys.Span()[slot];
              saved = SlotValues(remote_, slot, port.elements);
#if defined(AUTOQC_USE_MPI)
              if (deferred) {
                deferred->WaitForSlot(saved_key);
              }
#endif
              if (*saved_key == saved_panel) {
                std::ranges::copy(saved, packed.begin());
                cache[i] = key;
                return;
              }
            }
          }
          const auto shape = view.Descriptor().TileShape(tile);
          const auto size = ArrayProduct(shape);
          using Scope = DistributedWickRemoteScratch<T>::Scope;
          const auto prepared = shared && shared->scope_ == Scope::kPrepared &&
                                        primal && !source &&
                                        !view.Descriptor().IsLocal(tile)
                                    ? shared->Prepared(view, tile, size)
                                    : std::span<const T>{};
#if defined(AUTOQC_USE_MPI)
          if (deferred && prepared.empty() && !source &&
              size == packed.size() &&
              (!shared || shared->scope_ != Scope::kRemoteAndExternal) &&
              view.TryReadRemoteTile(tile, packed, deferred->batch)) {
            deferred->entries[deferred->size++] = {packed, saved, saved_key,
                                                   saved_panel};
            cache[i] = key;
            return;
          }
#endif
          const auto load = [&](std::span<T> values) {
            if (source) {
              source->read(source->provider, tile, values);
              if constexpr (!std::is_arithmetic_v<T>) {
                if (view.IsConjugated()) {
                  for (auto& value : values) {
                    value = std::conj(value);
                  }
                }
              }
            } else {
              view.ReadTileInto(tile, values);
            }
          };
          const auto read = [&](std::span<T> values) {
            if (!prepared.empty()) {
              std::ranges::copy(prepared, values.begin());
            } else if (shared && shared->scope_ != Scope::kPrepared &&
                       (source || (shared->scope_ != Scope::kExternalOnly &&
                                   !view.Descriptor().IsLocal(tile)))) {
              shared->Read(
                  {view.Descriptor().Identity(), tile, view.IsConjugated()},
                  values, load);
            } else {
              load(values);
            }
          };
          if (size == packed.size()) {
            read(packed);
          } else {
            auto edge = Edge(size);
            read(edge);
            std::ranges::fill(packed, T{});
            constexpr auto rank = std::tuple_size_v<decltype(shape)>;
            CopyInto(NDArray<const T, rank>(edge, shape),
                     NDArray<T>(packed, shape,
                                std::span(port.strides).first(port.rank)));
          }
          cache[i] = key;
          if (saved_key) {
            std::ranges::copy(packed, saved.begin());
            *saved_key = saved_panel;
          }
        },
        slots[port.binding]);
  }
  std::span<T> SlotValues(PanelSlots& cache, std::size_t slot,
                          std::size_t count) {
    return cache.values.Span().subspan(slot * memory_.counts[kResult + 1],
                                       count);
  }
  static void AddOwnedCotangent(const Cotangents& target, auto view,
                                PanelKey key, std::size_t offset,
                                std::span<const T> values) {
    const auto& layout = view.Descriptor();
    const auto tile = key[1];
    if (!layout.HasPayload()) {
      if (!target.failure) {
        try {
          const auto* sink = FindTileBinding(target.sinks, key[0]);
          const auto count = ArrayProduct(layout.TileShape(tile));
          ArrayRequire(sink &&
                           (sink->placement == WickTileSinkPlacement::kSource ||
                            layout.IsLocal(tile)) &&
                           offset <= count && values.size() <= count - offset,
                       ArrayErrorCode::kBounds);
          sink->add(sink->provider, tile, offset, values);
        } catch (...) {
          // Keep draining MPI even when the destination can no longer write.
          target.failure = std::current_exception();
        }
      }
      return;
    }
    const auto lease = view.WriteLocalTile(tile);
    const auto storage = lease.View().Storage();
    ArrayRequire(
        offset <= storage.size() && values.size() <= storage.size() - offset,
        ArrayErrorCode::kBounds);
    const auto segment = storage.subspan(offset, values.size());
    std::ranges::transform(segment, values, segment.begin(), std::plus<T>{});
  }
#if defined(AUTOQC_USE_MPI)
  static auto CotangentReceiver(const Cotangents& target) {
    return [&target](const MpiPanelExchange<T>::Key& key, std::size_t offset,
                     std::span<const T> values) {
      ArrayRequire(key[0] < target.bars->size(), ArrayErrorCode::kBounds);
      std::visit(
          [&](auto view) {
            AddOwnedCotangent(target, view,
                              {static_cast<std::size_t>(key[0]),
                               static_cast<std::size_t>(key[1])},
                              offset, values);
          },
          (*target.bars)[key[0]]);
    };
  }
#endif
  template <bool reverse, class Work>
  void RunPhase(const Cotangents& target, const Work& work) {
    CollectivePhase(context_, [&] {
#if defined(AUTOQC_USE_MPI)
      if constexpr (reverse) {
        if (exchange_) {
          const auto receive = CotangentReceiver(target);
          try {
            work();
          } catch (...) {
            exchange_->Finish(receive);
            throw;
          }
          exchange_->Finish(receive);
          if (target.failure) {
            std::rethrow_exception(target.failure);
          }
          return;
        }
      }
#endif
      work();
      if constexpr (reverse) {
        if (target.failure) {
          std::rethrow_exception(target.failure);
        }
      }
    });
  }
  void SendCotangent(const Cotangents& target, auto view, PanelKey key,
                     std::span<const T> values) {
    if (!view.Descriptor().HasPayload() &&
        FindTileBinding(target.sinks, key[0])->placement ==
            WickTileSinkPlacement::kSource) {
      AddOwnedCotangent(target, view, key, 0, values);
      return;
    }
#if defined(AUTOQC_USE_MPI)
    if (exchange_) {
      const auto owner = view.Descriptor().Owner(key[1]);
      if (owner == context_.Rank()) {
        AddOwnedCotangent(target, view, key, 0, values);
      } else {
        exchange_->Send(owner, {key[0], key[1]}, values,
                        CotangentReceiver(target));
      }
      return;
    }
#endif
    if (view.Descriptor().HasPayload()) {
      view.AddTileFrom(key[1], values);
    } else {
      AddOwnedCotangent(target, view, key, 0, values);
    }
  }
  void FlushCotangent(const Cotangents& target, std::size_t slot) {
    auto& key = pending_.keys.Span()[slot];
    if (key == kEmptyPanel) {
      return;
    }
    std::visit(
        [&](auto view) {
          const auto count = ArrayProduct(view.Descriptor().TileShape(key[1]));
          SendCotangent(target, view, key, SlotValues(pending_, slot, count));
        },
        (*target.bars)[key[0]]);
    key = kEmptyPanel;
  }
  void FlushCotangents(const Cotangents& target) {
    for (std::size_t slot = 0; slot < pending_.keys.Size(); ++slot) {
      FlushCotangent(target, slot);
    }
  }
  template <class View>
  void AddCotangent(const Cotangents& output, View view, PanelKey key,
                    std::span<const T> values) {
    if (!pending_.keys.Size()) {
      SendCotangent(output, view, key, values);
      return;
    }
    auto slot = pending_.Slot(key);
    const auto keys = pending_.keys.Span();
    if (keys[slot] != key) {
      const auto next = (slot + 1) % keys.size();
      if (keys[next] == key ||
          (keys[slot] != kEmptyPanel && keys[next] == kEmptyPanel)) {
        slot = next;
      }
    }
    auto target = SlotValues(pending_, slot, values.size());
    if (pending_.keys.Span()[slot] == key) {
      std::ranges::transform(target, values, target.begin(), std::plus<T>{});
    } else {
      FlushCotangent(output, slot);
      std::ranges::copy(values, target.begin());
      pending_.keys.Span()[slot] = key;
    }
  }
  void Scatter(const Cotangents& target, const Port& port,
               const std::array<std::size_t, kLabels>& index,
               std::span<const T> packed) {
    const auto conjugated = std::visit(
        [](auto view) { return view.IsConjugated(); }, inputs_[port.binding]);
    std::visit(
        [&](auto view) {
          const auto tile = Tile(view, port, index);
          const auto shape = view.Descriptor().TileShape(tile);
          const auto size = ArrayProduct(shape);
          if (size == packed.size() && !conjugated) {
            AddCotangent(target, view, {port.binding, tile}, packed);
          } else {
            auto edge = Edge(size);
            PackRangeInto(
                Input(packed, shape, std::span(port.strides).first(port.rank),
                      0, conjugated),
                0, edge);
            AddCotangent(target, view, {port.binding, tile}, edge);
          }
        },
        (*target.bars)[port.binding]);
  }
  template <bool storage_order = false>
  std::span<const std::ptrdiff_t> AccumulateValueTerm(
      const Term& term, const std::array<std::size_t, kRank>& free_index,
      std::size_t first, std::size_t stride, T coefficient, NDArray<T> output,
      RunState& state, [[maybe_unused]] DeferredReads* reads) {
    std::array<std::size_t, kLabels> index{};
    for (std::size_t a = 0; a < kRank; ++a) {
      index[term.free_labels[a]] = free_index[a];
    }
    const auto views = Views(term);
    const auto operands = std::span(views).first(term.operands);
    const auto next = [&] {
      if (first >= term.rounds) {
        return false;
      }
      FetchValueRound(term, first, index, state, reads);
      first += stride;
      return true;
    };
    if constexpr (storage_order) {
      if (term.plan->Steps()) {
        return term.plan->ExecuteRepeatedInStorageOrder(
            operands, output.Storage(), workspace_.Span(), coefficient, T{1},
            next);
      }
    }
    if constexpr (kRank >= 8) {
      if (term.rounds - first > stride) {
        term.plan->AccumulateRepeated(operands, output, workspace_.Span(),
                                      coefficient, next);
        return output.strides();
      }
    }
    term.plan->ExecuteRepeated(operands, output, workspace_.Span(), coefficient,
                               T{1}, next);
    return output.strides();
  }

  void FetchValueRound(const Term& term, std::size_t round,
                       std::array<std::size_t, kLabels>& index, RunState& state,
                       DeferredReads* reads) {
    SetWickReductionIndex(term, round, index);
    for (std::size_t i = 0; i < term.operands; ++i) {
      Fetch(inputs_, i, term.ports[i], index, state.primal, 0, state.shared,
            reads);
    }
#if defined(AUTOQC_USE_MPI)
    if (reads) {
      reads->Wait();
    }
#endif
  }

  static bool PreferDenseContraction(std::size_t count,
                                     const EinsumPlan<T>& point,
                                     const EinsumPlan<T>& full) {
    // The small contractions give up the dense GEMM's batching and locality.
    return 8 * static_cast<long double>(count) *
               std::max<long double>(2, point.Operations()) >=
           full.Operations();
  }

  bool TryEvaluateReusePoints(
      ResidualReuse& work, std::span<const typename ResidualReuse::Task> tasks,
      const ResidualReuse::Coordinates& free_index, RunState& state,
      DeferredReads* reads) {
    if (!work.points) {
      return false;
    }
    const auto representative = tasks.front().representative;
    const auto& point = (*work.points)[representative];
    if (!point.plan) {
      return false;
    }
    const auto& term = (*terms_)[representative];
    std::size_t count = 0;
    for (const auto& task : tasks) {
      const auto& tile = work.tiles[task.output];
      count += tile.last - tile.first;
      if (count > ResidualReuse::kMaxPoints) {
        return false;
      }
    }
    if (PreferDenseContraction(count, *point.plan, *term.plan)) {
      return false;
    }
    struct Selected {
      ResidualReuse::Element* element;
      T coefficient, sum{};
      std::optional<std::array<Input, Data::kMaxInputs>> operands;
    };
    std::array<Selected, ResidualReuse::kMaxPoints> selected;
    std::size_t next = 0;
    for (const auto& task : tasks) {
      const auto& tile = work.tiles[task.output];
      for (std::size_t i = tile.first; i < tile.last; ++i) {
        auto& element = work.elements[i];
        auto& target = selected[next++];
        target.element = &element;
        target.coefficient = (*terms_)[task.term].coefficient;
        typename ResidualReuse::Coordinates local;
        const auto& axes = work.axes[task.term];
        for (std::size_t a = 0; a < kRank; ++a) {
          local[axes[a]] = element.local[a];
        }
        target.operands.emplace(Views(term, &point, local));
      }
    }
    std::array<std::size_t, kLabels> index{};
    for (std::size_t a = 0; a < kRank; ++a) {
      index[term.free_labels[a]] = free_index[a];
    }
    typename ResidualReuse::Coordinates shape;
    shape.fill(1);
    auto active = std::span(selected).first(count);
    for (std::size_t round = 0; round < term.rounds; ++round) {
      // Different coordinates on the same input tile share its fetched panels.
      FetchValueRound(term, round, index, state, reads);
      for (auto& target : active) {
        NDArray<T, kRank> sum(std::span(&target.sum, 1), shape);
        point.plan->Execute(std::span(*target.operands).first(term.operands),
                            sum, workspace_.Span(), T{1}, T{1});
      }
    }
    for (const auto& target : active) {
      target.element->value += target.coefficient * target.sum;
    }
    return true;
  }

  template <class Visit>
  static void ForEachResidualGroup(const ResidualReuse& work,
                                   const Visit& visit) {
    const auto pending =
        std::span<const typename ResidualReuse::Task>(work.tasks);
    for (std::size_t first = 0, last = 0; first < pending.size();
         first = last) {
      const auto& head = pending[first];
      last = first + 1;
      while (last < pending.size() &&
             pending[last].representative == head.representative &&
             pending[last].input_tile == head.input_tile) {
        ++last;
      }
      const auto tasks = pending.subspan(first, last - first);
      visit(tasks);
    }
  }

  void EvaluateReuseAdjoint(const auto& dst, RunState& state,
                            const auto& read_seed) {
    auto& work = *reuse_;
    auto output = Result();
    for (const auto& tile : work.tiles) {
      std::ranges::fill(output, T{});
      read_seed(tile.id,
                NDArray<T>(output, dst.TileShape(tile.id), output_strides_));
      for (auto& element : std::span(work.elements)
                               .subspan(tile.first, tile.last - tile.first)) {
        element.value = output[element.offset];
      }
    }
    DeferredReads* reads = nullptr;
#if defined(AUTOQC_USE_MPI)
    std::optional<DeferredReads> deferred;
    if (context_.NodeSize() < context_.Size()) {
      reads = &deferred.emplace(context_);
    }
#endif
    ForEachResidualGroup(work, [&](auto tasks) {
      const auto& head = tasks.front();
      const auto& term = (*terms_)[head.representative];
      std::array<bool, Data::kMaxInputs> active{};
      for (std::size_t i = 0; i < term.operands; ++i) {
        active[i] = std::visit([](auto view) { return view.IsBound(); },
                               (*state.cotangents.bars)[term.ports[i].binding]);
      }
      if (std::ranges::none_of(active, std::identity{})) {
        return;
      }
      using Coordinates = ResidualReuse::Coordinates;
      struct Selected {
        Coordinates local;
        T seed;
      };
      std::array<Selected, ResidualReuse::kMaxPoints> selected;
      const auto* point =
          work.points ? &(*work.points)[head.representative] : nullptr;
      bool use_points = point && point->plan.has_value();
      if (!use_points) {
        std::ranges::fill(output, T{});
      }
      std::size_t count = 0;
      const auto store = [&](const Selected& x) {
        std::size_t offset = 0;
        for (std::size_t a = 0; a < kRank; ++a) {
          offset += x.local[a] * static_cast<std::size_t>(output_strides_[a]);
        }
        output[offset] += x.seed;
      };
      for (const auto& task : tasks) {
        const auto& tile = work.tiles[task.output];
        const auto& axes = work.axes[task.term];
        const auto scale = ArrayConjugate((*terms_)[task.term].coefficient);
        for (const auto& element :
             std::span(work.elements)
                 .subspan(tile.first, tile.last - tile.first)) {
          if (element.value == T{}) {
            continue;
          }
          Selected x{.local = {}, .seed = scale * element.value};
          for (std::size_t a = 0; a < kRank; ++a) {
            x.local[axes[a]] = element.local[a];
          }
          if (use_points && count == selected.size()) {
            use_points = false;
            std::ranges::fill(output, T{});
            for (const auto& previous : selected) {
              store(previous);
            }
          }
          if (use_points) {
            selected[count++] = x;
          } else {
            store(x);
          }
        }
      }
      if (use_points) {
        if (!count) {
          return;
        }
        if (PreferDenseContraction(count, *point->plan, *term.plan)) {
          use_points = false;
          std::ranges::fill(output, T{});
          for (const auto& x : std::span(selected).first(count)) {
            store(x);
          }
        }
      }
      if (!use_points &&
          std::ranges::all_of(output, [](T x) { return x == T{}; })) {
        return;
      }
      std::array<std::span<T>, Data::kMaxInputs> ports{};
      for (std::size_t i = 0; i < term.operands; ++i) {
        if (active[i]) {
          ports[i] = Panel(Data::kMaxInputs + i, term.ports[i]);
        }
      }
      std::array<std::size_t, kLabels> index{};
      const auto free_index = dst.Coordinates(head.input_tile);
      for (std::size_t a = 0; a < kRank; ++a) {
        index[term.free_labels[a]] = free_index[a];
      }
      const auto mask = std::span<const bool>(active).first(term.operands);
      for (std::size_t round = 0; round < term.rounds; ++round) {
        FetchValueRound(term, round, index, state, reads);
        for (auto port : ports) {
          std::ranges::fill(port, T{});
        }
        if (use_points) {
          for (const auto& x : std::span(selected).first(count)) {
            PullPoint(term, *point, x.local, x.seed, ports, mask);
          }
        } else {
          const auto views = Views(term);
          EinsumVjpInto<T>(*term.plan, std::span(views).first(term.operands),
                           output, std::span(ports).first(term.operands), mask,
                           workspace_.Span());
        }
        for (std::size_t i = 0; i < term.operands; ++i) {
          if (active[i]) {
            Scatter(state.cotangents, term.ports[i], index, ports[i]);
          }
        }
      }
    });
  }

  void PullPoint(const Term& term, const ResidualReuse::PointContraction& point,
                 const ResidualReuse::Coordinates& coordinates, T seed,
                 const std::array<std::span<T>, Data::kMaxInputs>& ports,
                 std::span<const bool> active) {
    const auto views = Views(term, &point, coordinates);
    auto values = views;
    std::array<std::span<T>, Data::kMaxInputs> bars{};
    auto work = workspace_.Span();
    const auto elements = point.packed.offsets[term.operands];
    for (std::size_t i = 0; i < term.operands; ++i) {
      const auto at = point.packed.offsets[i];
      auto input = work.subspan(at, point.packed.offsets[i + 1] - at);
      PackRangeInto(views[i], 0, input);
      values[i] =
          Input(input, views[i].shape(),
                std::span(point.packed.strides[i]).first(views[i].Rank()));
      if (active[i]) {
        bars[i] = work.subspan(elements + at, input.size());
        std::ranges::fill(bars[i], T{});
      }
    }
    EinsumVjpInto<T>(*point.plan, std::span(values).first(term.operands),
                     std::span(&seed, 1), std::span(bars).first(term.operands),
                     active, work.subspan(2 * elements));
    for (std::size_t i = 0; i < term.operands; ++i) {
      if (active[i]) {
        const auto value = values[i];
        const auto view = views[i];
        CopyInto(
            Input(bars[i], value.shape(), value.strides(), 0,
                  view.IsConjugated()),
            NDArray<T>(ports[i], view.shape(), view.strides(), view.Origin()),
            T{1}, T{1});
      }
    }
  }

  void EvaluateReuse(const auto& dst, RunState& state, auto& sink) {
    auto& work = *reuse_;
    for (auto& element : work.elements) {
      element.value = T{};
    }
    DeferredReads* reads = nullptr;
#if defined(AUTOQC_USE_MPI)
    std::optional<DeferredReads> deferred;
    if (context_.NodeSize() < context_.Size()) {
      reads = &deferred.emplace(context_);
    }
#endif
    auto result = Result();
    const NDArray<T> output(result, output_shape_, output_strides_);
    ForEachResidualGroup(work, [&](auto tasks) {
      const auto& head = tasks.front();
      const auto free_index = dst.Coordinates(head.input_tile);
      if constexpr (kRank >= 8 && !std::is_arithmetic_v<T>) {
        if (TryEvaluateReusePoints(work, tasks, free_index, state, reads)) {
          return;
        }
      }
      std::ranges::fill(result, T{});
      const auto strides =
          AccumulateValueTerm<true>((*terms_)[head.representative], free_index,
                                    0, 1, T{1}, output, state, reads);
      for (const auto& task : tasks) {
        const auto& target = work.tiles[task.output];
        const auto& axes = work.axes[task.term];
        const auto coefficient = (*terms_)[task.term].coefficient;
        for (auto& element :
             std::span(work.elements)
                 .subspan(target.first, target.last - target.first)) {
          std::size_t source = 0;
          for (std::size_t a = 0; a < kRank; ++a) {
            source +=
                element.local[a] * static_cast<std::size_t>(strides[axes[a]]);
          }
          element.value += coefficient * result[source];
        }
      }
    });
    for (const auto& tile : work.tiles) {
      std::ranges::fill(result, T{});
      for (const auto& element :
           std::span(work.elements)
               .subspan(tile.first, tile.last - tile.first)) {
        result[element.offset] = element.value;
      }
      sink(tile.id, Input(result, dst.TileShape(tile.id), output_strides_));
    }
  }

  template <Evaluation mode>
  void Evaluate(std::array<std::size_t, kRank> free_index, std::size_t first,
                std::size_t stride, RunState& state) {
    constexpr bool reverse =
        mode == Evaluation::kVjp || mode == Evaluation::kVjpJvp;
    DeferredReads* reads = nullptr;
#if defined(AUTOQC_USE_MPI)
    std::optional<DeferredReads> deferred;
    if (context_.NodeSize() < context_.Size()) {
      reads = &deferred.emplace(context_);
    }
#endif
    const auto wait_reads = [&] {
#if defined(AUTOQC_USE_MPI)
      if (reads) {
        reads->Wait();
      }
#endif
    };
    auto result = Result();
    if constexpr (!reverse) {
      std::ranges::fill(result, T{});
    }
    const NDArray<T> output(result, output_shape_, output_strides_);
    for (const auto& term : *terms_) {
      if (first >= term.rounds) {
        continue;
      }
      if constexpr (mode == Evaluation::kValue) {
        AccumulateValueTerm(term, free_index, first, stride, term.coefficient,
                            output, state, reads);
        continue;
      }
      std::array<bool, Data::kMaxInputs> active{};
      if constexpr (reverse) {
        for (std::size_t i = 0; i < term.operands; ++i) {
          active[i] =
              std::visit([](auto view) { return view.IsBound(); },
                         (*state.cotangents.bars)[term.ports[i].binding]);
        }
        if (std::ranges::none_of(active, std::identity{})) {
          continue;
        }
      }
      std::size_t tangent_operand = term.operands;
      std::array<bool, Data::kMaxInputs> varying{};
      std::array<const WickTileSource<T>*, Data::kMaxInputs>
          direction_sources{};
      if constexpr (mode == Evaluation::kJvp || mode == Evaluation::kVjpJvp) {
        std::size_t count = 0;
        for (std::size_t operand = 0; operand < term.operands; ++operand) {
          varying[operand] =
              std::visit([](auto view) { return view.IsBound(); },
                         (*state.directions)[term.ports[operand].binding]);
          if (varying[operand]) {
            direction_sources[operand] = FindTileBinding(
                state.direction_sources, term.ports[operand].binding);
            tangent_operand = operand;
            ++count;
          }
        }
        if constexpr (mode == Evaluation::kJvp) {
          if (!count) {
            continue;
          }
        }
        if (mode != Evaluation::kJvp || count != 1) {
          tangent_operand = term.operands;
        }
      }
      std::array<std::size_t, kLabels> index{};
      for (std::size_t a = 0; a < kRank; ++a) {
        index[term.free_labels[a]] = free_index[a];
      }
      auto views = Views(term);
      if (tangent_operand != term.operands) {
        const auto& port = term.ports[tangent_operand];
        const auto input = views[tangent_operand];
        views[tangent_operand] =
            Input(Panel(Data::kMaxInputs + tangent_operand, port),
                  input.shape(), input.strides(), 0, input.IsConjugated());
      }
      const auto values = std::span(views).first(term.operands);
      const auto fetch = [&](std::size_t i) {
        SetWickReductionIndex(term, i, index);
        for (std::size_t operand = 0; operand < term.operands; ++operand) {
          if (operand == tangent_operand) {
            continue;
          }
          const auto& port = term.ports[operand];
          Fetch(inputs_, operand, port, index, state.primal, 0, state.shared,
                reads);
        }
      };
      for (std::size_t i = first; i < term.rounds; i += stride) {
        fetch(i);
        if (tangent_operand != term.operands) {
          // A multilinear term with one active occurrence is an ordinary
          // contraction.
          Fetch(*state.directions, tangent_operand, term.ports[tangent_operand],
                index, state.tangent, Data::kMaxInputs, nullptr, reads,
                direction_sources[tangent_operand]);
          wait_reads();
          term.plan->Execute(values, output, workspace_.Span(),
                             term.coefficient, T{1});
          continue;
        }
        if constexpr (mode == Evaluation::kJvp || mode == Evaluation::kVjpJvp) {
          std::array<std::span<const T>, Data::kMaxInputs> direction{};
          for (std::size_t operand = 0; operand < term.operands; ++operand) {
            const auto& port = term.ports[operand];
            const auto panel = Panel(Data::kMaxInputs + operand, port);
            if (varying[operand]) {
              Fetch(*state.directions, operand, port, index, state.tangent,
                    Data::kMaxInputs, nullptr, reads,
                    direction_sources[operand]);
            } else {
              std::ranges::fill(panel, T{});
              state.tangent[operand] = kEmptyPanel;
            }
            direction[operand] = panel;
          }
          wait_reads();
          const auto tangent = memory_.Bind(panels_.Span(), kResult + 2);
          const auto span = std::span(direction).first(term.operands);
          if constexpr (mode == Evaluation::kJvp) {
            EinsumJvpInto<T>(*term.plan, values, span, tangent,
                             workspace_.Span(), term.coefficient);
            for (std::size_t i = 0; i < result.size(); ++i) {
              result[i] += tangent[i];
            }
          } else {
            std::array<std::span<T>, Data::kMaxInputs> destination{};
            for (std::size_t operand = 0; operand < term.operands; ++operand) {
              destination[operand] = mixed_.Span().subspan(
                  memory_.offsets[operand], term.ports[operand].elements);
              std::ranges::fill(destination[operand], T{});
            }
            EinsumVjpJvpInto<T>(
                *term.plan, values, span, result, tangent,
                std::span(destination).first(term.operands),
                mixed_.Span().subspan(memory_.offsets[Data::kMaxInputs]),
                term.coefficient);
            for (std::size_t operand = 0; operand < term.operands; ++operand) {
              if (active[operand]) {
                Scatter(state.cotangents, term.ports[operand], index,
                        destination[operand]);
              }
            }
          }
        } else if constexpr (reverse) {
          wait_reads();
          std::array<std::span<T>, Data::kMaxInputs> ports{};
          for (std::size_t operand = 0; operand < term.operands; ++operand) {
            if (active[operand]) {
              ports[operand] =
                  Panel(Data::kMaxInputs + operand, term.ports[operand]);
              std::ranges::fill(ports[operand], T{});
            }
          }
          EinsumVjpInto<T>(*term.plan, values, result,
                           std::span(ports).first(term.operands),
                           std::span<const bool>(active).first(term.operands),
                           workspace_.Span(), term.coefficient);
          for (std::size_t operand = 0; operand < term.operands; ++operand) {
            if (active[operand]) {
              Scatter(state.cotangents, term.ports[operand], index,
                      ports[operand]);
            }
          }
        }
      }
    }
  }

  ExecutionContext& context_;
  std::span<const WickTileSource<T>> sources_;
  Bindings bindings_;
  Inputs inputs_;
  EinsumExecutionPolicy execution_;
  BudgetAllocator<> budget_;
  PmrResource resource_;
  std::array<Domain, Data::kDomains> domains_{};
  std::array<std::size_t, Data::kBindings + 1> axes_{};
  std::array<std::size_t, kRank> output_shape_{};
  std::array<std::ptrdiff_t, kRank> output_strides_{};
  std::optional<std::pmr::vector<Term>> terms_;
  std::optional<ResidualReuse> reuse_;
  TensorMemoryPlan<T, kResult + (derivatives ? 3 : 2)> memory_;
  Buffer<T> panels_, workspace_, mixed_;
  bool mixed_ready_ = false;
  PanelSlots remote_, pending_;
#if defined(AUTOQC_USE_MPI)
  std::optional<MpiPanelExchange<T>> owned_exchange_;
  MpiPanelExchange<T>* exchange_ = nullptr;
#endif
  std::size_t immutable_inputs_ = 0, immutable_slots_ = 0;
  std::uint64_t identity_ = 0;
  bool exact_output_ = false;
};

}  // namespace autoqc

#endif  // AUTOQC_WICK_DISTRIBUTED_HPP
