#ifndef AUTOQC_CC_HIERARCHY_HPP
#define AUTOQC_CC_HIERARCHY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/coupling.hpp"
#include "utils/einsum_response.hpp"
#include "utils/memory_plan.hpp"
#include "utils/resources.hpp"
#include "wick/program.hpp"

namespace autoqc {

// Resident full-index lowering, performed once per call, not per contraction.
// General q uses independent colex representatives; optional frozen PSA
// providers give native spatial E/k! coordinates and biorthogonal residuals.
// Fields are borrowed raw F/v occupation blocks (4+16), never cached by
// address.
template <class Provider, class... Couplings>
class CCResidualWorkspace {
 public:
  using T = Provider::Scalar;
  using PSACouplings = std::tuple<Couplings...>;
  static_assert(LapackScalar<T>);
  static constexpr std::size_t kBlocks = Provider::kRanks.size();
  static constexpr bool kPSA = sizeof...(Couplings) != 0;
  static constexpr bool kCanonicalTiles = [] {
    if constexpr (requires { Provider::kCanonicalTiles; }) {
      return Provider::kCanonicalTiles;
    } else {
      return false;
    }
  }();
  static_assert(kBlocks > 0 && (!kPSA || sizeof...(Couplings) == kBlocks));
  static constexpr std::size_t kAxes =
      std::max(4UZ, 2 * Provider::kRanks.back());
  static constexpr std::size_t kPorts = 20 + kBlocks;
  using Fields = std::array<NDArray<const T>, 20>;
  using FieldDirections = std::array<std::span<const T>, 20>;
  using FieldAdjoints = std::array<std::span<T>, 20>;
  static constexpr bool kSharedContractions =
      ModuleMemoryElement<T> && !kCanonicalTiles &&
      requires { typename Provider::ContractionData; };
  using SharedWorkspace = decltype([] {
    if constexpr (kSharedContractions) {
      return std::type_identity<
          WickContractionWorkspace<T, typename Provider::ContractionData>>{};
    } else {
      return std::type_identity<std::nullptr_t>{};
    }
  }())::type;
  bool UsesSharedContractions() const noexcept {
    return shared_ != nullptr;
  }
  bool UsesSharedDerivatives() const noexcept {
    if constexpr (kSharedContractions) {
      return shared_ && shared_->HasDerivatives();
    } else {
      return false;
    }
  }
  // Call after admitting the caller's results, Krylov and phase scratch.
  // Failure keeps the existing primal/direct binding intact.
  bool PrepareSharedDerivatives() {
    if constexpr (kSharedContractions) {
      if (mode_ == WickContractionMode::kDerivative &&
          !UsesSharedDerivatives()) {
        TryShared(WickContractionMode::kDerivative);
      }
    }
    return UsesSharedDerivatives();
  }

  CCResidualWorkspace(
      Allocator allocator, std::size_t occupied, std::size_t virtuals,
      const Fields& fields, std::size_t budget,
      EinsumExecutionPolicy execution = {},
      WickContractionMode mode = WickContractionMode::kDerivative)
    requires(!kPSA)
      : CCResidualWorkspace(allocator, occupied, virtuals, {}, fields, budget,
                            execution, mode) {}
  CCResidualWorkspace(
      Allocator allocator, std::array<std::size_t, 3> dov, const Fields& fields,
      std::size_t budget, EinsumExecutionPolicy execution = {},
      WickContractionMode mode = WickContractionMode::kDerivative)
    requires kPSA
      : CCResidualWorkspace(allocator,
                            ArraySizeAdd(ArrayMultiply(2, dov[0]), dov[1]),
                            ArraySizeAdd(dov[1], ArrayMultiply(2, dov[2])), dov,
                            fields, budget, execution, mode) {}
  CCResidualWorkspace(const CCResidualWorkspace&) = delete;
  CCResidualWorkspace& operator=(const CCResidualWorkspace&) = delete;
  CCResidualWorkspace(CCResidualWorkspace&&) = delete;
  CCResidualWorkspace& operator=(CCResidualWorkspace&&) = delete;
  ~CCResidualWorkspace() = default;

  std::size_t AmplitudeElements() const {
    return offsets_.back();
  }
  std::size_t BlockOffset(std::size_t block) const {
    ArrayRequire(block <= kBlocks, ArrayErrorCode::kBounds);
    return offsets_[block];
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  void CheckExternalBacking(std::span<const std::byte> bytes) const {
    CheckOwned(bytes);
  }

  // Correlation E; the caller adds the physical reference constant once.
  T ValueResidualInto(std::span<const T> q, std::span<T> residual) {
    Check(q, {}, std::array{residual});
    ArrayRequire(residual.size() == q.size(), ArrayErrorCode::kShape);
    Expand(q, 0);
    if constexpr (kSharedContractions) {
      if (shared_) {
        if constexpr (!kPSA) {
          if (shared_->CanSampleExcitations()) {
            std::array<std::span<T>, kBlocks + 1> outputs{};
            outputs[0] = energy_;
            EachBlock(
                [&]<std::size_t b> { outputs[b + 1] = Slice<b>(residual); });
            shared_->ExecuteExcitationSamplesInto(outputs, SharedScratch());
            return energy_[0];
          }
        }
        shared_->Execute(SharedScratch());
        EachBlock([&]<std::size_t b> {
          if (offsets_[b + 1] != offsets_[b]) {
            Select<b>(Slice<b>(residual), shared_->Output(b + 1).Storage());
          }
        });
        return shared_->Output(0).Storage()[0];
      }
    }
    EachPlan([&]<std::size_t p>(auto& plan) {
      if constexpr (p == 0) {
        plan.Execute(inputs_, Output<p>(), scratch_.Span());
      } else {
        EvaluatePanel<p - 1>(
            [&]([[maybe_unused]] auto panel, [[maybe_unused]] auto origin) {
              if constexpr (kCanonicalTiles) {
                plan.Execute(inputs_, Output<p>(), scratch_.Span(), T{1}, T{},
                             origin);
              } else {
                plan.Execute(inputs_, Output<p>(), scratch_.Span());
              }
            });
        Select<p - 1>(Slice<p - 1>(residual));
      }
    });
    return energy_[0];
  }

  T JvpInto(std::span<const T> q, std::span<const T> direction,
            const FieldDirections& fields, std::span<T> residual) {
    ArrayRequire(mode_ == WickContractionMode::kDerivative,
                 ArrayErrorCode::kWorkspace);
    const auto reads = Reads(direction, fields);
    Check(q, reads, std::array{residual}, std::as_bytes(std::span(&fields, 1)));
    CheckDirections(fields);
    ArrayRequire(direction.size() == q.size() && residual.size() == q.size(),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    Expand(direction, 1);
    const auto ports = Directions(fields);
    if constexpr (kSharedContractions) {
      if (UsesSharedDerivatives()) {
        shared_->ExecuteDerivativeValues(SharedScratch());
        SharedDirections(ports);
        shared_->JvpInto(SharedBank(0), SharedScratch());
        using Data = Provider::ContractionData;
        EachBlock([&]<std::size_t b> {
          if (offsets_[b + 1] != offsets_[b]) {
            Select<b>(Slice<b>(residual),
                      shared_->Shadow(SharedBank(0), Data::outputs[b + 1]));
          }
        });
        return shared_->Shadow(SharedBank(0), Data::outputs[0])[0];
      }
    }
    std::array<T, 1> energy{};
    EachPlan([&]<std::size_t p>(auto& plan) {
      if constexpr (p == 0) {
        plan.JvpInto(inputs_, ports, energy, scratch_.Span());
      } else {
        EvaluatePanel<p - 1>([&](auto panel, [[maybe_unused]] auto origin) {
          if constexpr (kCanonicalTiles) {
            plan.JvpInto(inputs_, ports, panel, scratch_.Span(), &BlasGemm<T>,
                         origin);
          } else {
            plan.JvpInto(inputs_, ports, panel, scratch_.Span());
          }
        });
        Select<p - 1>(Slice<p - 1>(residual));
      }
    });
    return energy[0];
  }
  // Real-inner-product adjoints add to all original storage buffers.
  void VjpInto(std::span<const T> q, T energy_seed,
               std::span<const T> residual_seed, std::span<T> qbar,
               const FieldAdjoints& fields) {
    Reverse<false>(q, {}, {}, energy_seed, T{}, residual_seed, {}, qbar,
                   fields);
  }
  void VjpJvpInto(std::span<const T> q, std::span<const T> direction,
                  const FieldDirections& field_direction, T energy_seed,
                  T energy_seed_direction, std::span<const T> residual_seed,
                  std::span<const T> residual_seed_direction, std::span<T> qbar,
                  const FieldAdjoints& fields) {
    Reverse<true>(q, direction, field_direction, energy_seed,
                  energy_seed_direction, residual_seed, residual_seed_direction,
                  qbar, fields);
  }

  // A Jacobi preconditioner, not an approximation to the generated residual.
  // PSA uses the mean physical alpha/beta diagonal in each spatial domain.
  void GapsInto(std::span<double> gaps) const {
    ArrayRequire(gaps.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(gaps));
    for (std::size_t p = 0; p < 20; ++p) {
      ArrayRequire(!ArrayRangesOverlap(gaps.data(), gaps.size_bytes(),
                                       inputs_[p].Storage().data(),
                                       inputs_[p].Storage().size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    const auto each = [&](auto&& use) {
      EachBlock([&]<std::size_t b> {
        const auto layout = Layout<b>();
        constexpr auto rank = Provider::kRanks[b];
        if constexpr (kPSA) {
          const auto eps = [&](std::size_t p, bool particle) {
            const auto [d, o, v] = dov_;
            if (particle && p >= o) {
              return .5 * std::real(inputs_[3].At({p - o, p - o}) +
                                    inputs_[3].At({v + p, v + p}));
            }
            if (!particle && p < d) {
              return .5 * std::real(inputs_[0].At({p, p}) +
                                    inputs_[0].At({d + o + p, d + o + p}));
            }
            const auto open = particle ? p : p - d;
            return .5 * std::real(inputs_[0].At({d + open, d + open}) +
                                  inputs_[3].At({v + open, v + open}));
          };
          std::get<b>(couplings_)
              ->ForEachCoordinate(
                  [&](std::size_t i, const auto& at, std::size_t) {
                    double gap = 0;
                    for (std::size_t a = 0; a < rank; ++a) {
                      gap += eps(at[rank + a], true) - eps(at[a], false);
                    }
                    use(offsets_[b] + i, gap);
                  });
        } else {
          for (std::size_t i = 0; i < layout.Elements(); ++i) {
            const auto at = layout.Coordinates(i);
            double gap = 0;
            for (std::size_t a = 0; a < rank; ++a) {
              gap += std::real(inputs_[3].At({at[rank + a], at[rank + a]}) -
                               inputs_[0].At({at[a], at[a]}));
            }
            use(offsets_[b] + i, gap);
          }
        }
      });
    };
    each([](std::size_t, double gap) {
      ArrayRequire(std::isfinite(gap) && gap != 0, ArrayErrorCode::kNumeric);
    });
    each([&](std::size_t i, double gap) { gaps[i] = gap; });
  }

 private:
  using Plans = Provider::Plans;
  using Inputs = std::array<NDArray<const T>, kPorts>;
  CCResidualWorkspace(Allocator allocator, std::size_t occupied,
                      std::size_t virtuals, std::array<std::size_t, 3> dov,
                      const Fields& fields, std::size_t budget,
                      EinsumExecutionPolicy execution, WickContractionMode mode)
      : phase_(allocator, Limit(budget)),
        no_(occupied),
        nv_(virtuals),
        dov_(dov),
        inputs_([&]<std::size_t... p>(std::index_sequence<p...>) {
          return Inputs{fields[p < 20 ? p : 0]...};
        }(std::make_index_sequence<kPorts>{})),
        execution_(execution),
        mode_(mode) {
    if constexpr (kCanonicalTiles) {
      std::fill(tile_shape_.begin(), tile_shape_.end(), 1);
      std::fill(tile_strides_.begin(), tile_strides_.end(), 1);
    }
    for (std::size_t p = 0; p < 20; ++p) {
      const auto arity = p < 4 ? 2UZ : 4UZ, mask = p < 4 ? p : p - 4;
      ArrayRequire(fields[p].Rank() == arity, ArrayErrorCode::kShape);
      for (std::size_t a = 0; a < arity; ++a) {
        shapes_[p][a] = mask & (1UZ << a) ? nv_ : no_;
        ArrayRequire(fields[p].shape()[a] == shapes_[p][a],
                     ArrayErrorCode::kShape);
        strides_[p][a] = fields[p].strides()[a];
      }
      inputs_[p] = NDArray<const T>(
          fields[p].Storage(), std::span(shapes_[p]).first(arity),
          std::span(strides_[p]).first(arity), fields[p].Origin(),
          fields[p].IsConjugated());
    }
    EachBlock([&]<std::size_t b> {
      const auto layout = Layout<b>();
      std::size_t count = layout.Elements();
      if constexpr (kPSA) {
        auto& coupling = std::get<b>(couplings_);
        static_assert(
            std::tuple_element_t<b, std::tuple<Couplings...>>::kRank ==
            Provider::kRanks[b]);
        coupling.emplace(phase_.GetAllocator(), dov[0], dov[1], dov[2],
                         phase_.Limit());
        count = coupling->Elements();
      }
      offsets_[b + 1] = ArraySizeAdd(offsets_[b], count);
      const auto shape = layout.Shape();
      std::copy(shape.begin(), shape.end(), shapes_[20 + b].begin());
      if (count) {
        ContiguousStrides(shape,
                          std::span(strides_[20 + b]).first(shape.size()));
        full_.Add(std::array{layout.FullElements()});
        largest_ =
            std::max(largest_, kCanonicalTiles ? 1UZ : layout.FullElements());
        canonical_ = std::max(canonical_, layout.Elements());
      } else {
        full_.Add(std::array{1UZ});
      }
    });
    constexpr auto alignment = kDefaultAlignment / sizeof(T);
    full_.elements = ArrayMultiply(
        ArraySizeAdd(full_.elements, alignment - 1) / alignment, alignment);
    const bool derivatives = mode_ == WickContractionMode::kDerivative;
    values_ = Allocate(ArrayMultiply(derivatives ? 3 : 1, full_.elements));
    panels_ = Allocate(ArraySizeAdd(
        ArrayMultiply(2, largest_),
        kPSA || kCanonicalTiles ? ArrayMultiply(2, canonical_) : 0));
    std::fill(values_.Span().begin(), values_.Span().end(), T{});
    EachBlock([&]<std::size_t b> {
      constexpr auto arity = 2 * Provider::kRanks[b];
      inputs_[20 + b] = NDArray<const T>(
          full_.Bind(Bank(0), b), std::span(shapes_[20 + b]).first(arity),
          std::span(strides_[20 + b]).first(arity));
    });
    plans_ = std::allocate_shared<Plans>(
        ResourceAllocator<Plans>(phase_.GetAllocator()));
    std::size_t scratch = 0;
    // Plan objects can be nonmovable; construct their optionals in place.
    [&]<std::size_t... p>(std::index_sequence<p...>) {
      (
          [&] {
            if constexpr (p > 0) {
              if (offsets_[p] == offsets_[p - 1]) {
                return;
              }
            }
            auto& plan = std::get<p>(*plans_);
            if constexpr (kCanonicalTiles) {
              constexpr auto arity = [] {
                if constexpr (p == 0) {
                  return 0UZ;
                } else {
                  return 2 * Provider::kRanks[p - 1];
                }
              }();
              plan.emplace(phase_.GetAllocator(), inputs_, Output<p>(),
                           std::array<std::size_t, arity>{}, phase_.Limit(),
                           execution);
            } else {
              plan.emplace(phase_.GetAllocator(), inputs_, Output<p>(),
                           phase_.Limit(), execution);
            }
            scratch = std::max(scratch, plan->WorkspaceElements());
            if (derivatives) {
              scratch = std::max({scratch, plan->JvpWorkspaceElements(inputs_),
                                  plan->VjpWorkspaceElements(inputs_),
                                  plan->VjpJvpWorkspaceElements(inputs_)});
            }
          }(),
          ...);
    }(std::make_index_sequence<kBlocks + 1>{});
    scratch_ = Allocate(scratch);
    if constexpr (kSharedContractions) {
      TryShared(WickContractionMode::kValue);
    }
  }
  void TryShared(WickContractionMode mode) {
    using Data = Provider::ContractionData;
    const auto leaves = [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{inputs_[Data::bindings[p]]...};
    }(std::make_index_sequence<Data::kLeaves>{});
    const auto count = SharedWorkspace::ValueElements(leaves, mode);
    if (ArrayMultiply(count, sizeof(T)) > phase_.AvailableBytes()) {
      return;
    }
    try {
      auto values = Allocate(count);
      auto shared = std::allocate_shared<SharedWorkspace>(
          ResourceAllocator<SharedWorkspace>(phase_.GetAllocator()),
          phase_.GetAllocator(), leaves, values.Span(), phase_.Limit(),
          execution_, mode);
      Buffer<T> derivatives;
      if (shared->HasDerivatives()) {
        derivatives =
            Allocate(ArraySizeAdd(ArrayMultiply(3, shared->ShadowElements()),
                                  shared->DerivativeWorkspaceElements()));
      } else if (shared->WorkspaceElements() > scratch_.Size()) {
        return;
      }
      shared_.reset();
      shared_values_ = std::move(values);
      shared_derivatives_ = std::move(derivatives);
      shared_ = std::move(shared);
    } catch (const std::bad_alloc&) {
      // An optional candidate never steals storage from an admitted binding.
      return;
    }
  }
  static std::size_t Limit(std::size_t budget) {
    ArrayRequire(budget >= sizeof(CCResidualWorkspace),
                 ArrayErrorCode::kWorkspace);
    return budget - sizeof(CCResidualWorkspace);
  }
  Buffer<T> Allocate(std::size_t count) {
    auto data = Buffer<T>::Create(phase_.GetAllocator(), count);
    if (!data) {
      throw std::bad_alloc();
    }
    return std::move(data).Value();
  }
  std::span<T> SharedBank(std::size_t bank) {
    const auto count = shared_->ShadowElements();
    return shared_derivatives_.Span().subspan(ArrayMultiply(bank, count),
                                              count);
  }
  std::span<T> SharedScratch() {
    if constexpr (kSharedContractions) {
      if (UsesSharedDerivatives()) {
        return shared_derivatives_.Span().subspan(
            ArrayMultiply(3, shared_->ShadowElements()));
      }
    }
    return scratch_.Span();
  }
  void SharedDirections(
      const std::array<std::span<const T>, kPorts>& directions) {
    using Data = Provider::ContractionData;
    for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
      const auto from = directions[Data::bindings[leaf]];
      const auto to = shared_->Shadow(SharedBank(0), leaf);
      if (from.empty()) {
        std::fill(to.begin(), to.end(), T{});
      } else {
        std::copy(from.begin(), from.end(), to.begin());
      }
    }
  }
  void SharedSeeds(std::size_t bank, T energy, std::span<const T> residual) {
    using Data = Provider::ContractionData;
    const auto target = SharedBank(bank);
    std::fill(target.begin(), target.end(), T{});
    shared_->Shadow(target, Data::outputs[0])[0] = energy;
    EachBlock([&]<std::size_t b> {
      if (offsets_[b + 1] != offsets_[b]) {
        const auto seed = Scatter<b>(Slice<b>(residual), 0);
        const auto output = shared_->Shadow(target, Data::outputs[b + 1]);
        std::copy(seed.begin(), seed.end(), output.begin());
      }
    });
  }
  template <bool directional>
  void SharedReverse(std::span<const T> q,
                     const std::array<std::span<const T>, kPorts>& directions,
                     T seed, T dseed, std::span<const T> rseed,
                     std::span<const T> drseed, std::span<T> qbar,
                     const FieldAdjoints& fields) {
    using Data = Provider::ContractionData;
    shared_->ExecuteDerivativeValues(SharedScratch());
    SharedSeeds(1, seed, rseed);
    if constexpr (directional) {
      SharedDirections(directions);
      shared_->JvpInto(SharedBank(0), SharedScratch());
      SharedSeeds(2, dseed, drseed);
      shared_->VjpJvpInto(SharedBank(0), SharedBank(1), SharedBank(2),
                          SharedScratch());
    } else {
      shared_->VjpInto(SharedBank(1), SharedScratch());
    }
    const auto source = SharedBank(directional ? 2 : 1);
    const auto targets = Adjoints(fields);
    for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
      const auto port = Data::bindings[leaf];
      const auto bar = shared_->Shadow(source, leaf);
      const auto out = targets[port];
      for (std::size_t i = 0; i < out.size(); ++i) {
        if (bar[i] != T{}) {
          out[i] += bar[i];
        }
      }
    }
    Pullback(q, qbar);
  }
  template <class F>
  static void EachBlock(F&& f) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (f.template operator()<b>(), ...);
    }(std::make_index_sequence<kBlocks>{});
  }
  template <class F>
  void EachPlan(F&& f) {
    [&]<std::size_t... p>(std::index_sequence<p...>) {
      (
          [&] {
            if constexpr (p > 0) {
              if (offsets_[p] == offsets_[p - 1]) {
                return;
              }
            }
            f.template operator()<p>(*std::get<p>(*plans_));
          }(),
          ...);
    }(std::make_index_sequence<kBlocks + 1>{});
  }
  template <std::size_t b>
  auto Layout() const {
    return WickExcitationLayout<Provider::kRanks[b]>(no_, nv_);
  }
  template <std::size_t b, class U>
  auto Slice(std::span<U> storage) const {
    return storage.subspan(offsets_[b], offsets_[b + 1] - offsets_[b]);
  }
  std::span<T> Bank(std::size_t bank) {
    return values_.Span().subspan(bank * full_.elements, full_.elements);
  }
  std::span<T> Panel(std::size_t panel) {
    return panels_.Span().subspan(panel * largest_, largest_);
  }
  std::span<T> Canonical(std::size_t panel) {
    return panels_.Span().subspan(2 * largest_ + panel * canonical_,
                                  canonical_);
  }
  template <std::size_t b>
  auto Full(std::size_t bank) {
    constexpr auto arity = 2 * Provider::kRanks[b];
    std::array<std::size_t, arity> shape{};
    std::array<std::ptrdiff_t, arity> strides{};
    std::copy_n(shapes_[20 + b].begin(), arity, shape.begin());
    std::copy_n(strides_[20 + b].begin(), arity, strides.begin());
    return NDArray<T, arity>(full_.Bind(Bank(bank), b), shape, strides);
  }
  template <std::size_t p>
  NDArray<T> Output() {
    if constexpr (p == 0) {
      return NDArray<T>(energy_, std::span<const std::size_t>{},
                        std::span<const std::ptrdiff_t>{});
    } else {
      constexpr auto arity = 2 * Provider::kRanks[p - 1];
      if constexpr (kCanonicalTiles) {
        return NDArray<T>(Panel(0).first(1),
                          std::span(tile_shape_).first(arity),
                          std::span(tile_strides_).first(arity));
      } else {
        return NDArray<T>(Panel(0).first(full_.counts[p - 1]),
                          std::span(shapes_[19 + p]).first(arity),
                          std::span(strides_[19 + p]).first(arity));
      }
    }
  }
  // Reuse immutable shape/stride plans at each canonical origin. Input T is
  // expanded once; no full residual or per-origin plan metadata is created.
  template <std::size_t b, class F>
  void EvaluatePanel(F&& execute) {
    if constexpr (kCanonicalTiles) {
      const auto layout = Layout<b>();
      const auto canonical = Canonical(0).first(layout.Elements());
      for (std::size_t i = 0; i < canonical.size(); ++i) {
        execute(Panel(0).first(1), layout.Coordinates(i));
        canonical[i] = Panel(0)[0];
      }
    } else {
      execute(Panel(0).first(full_.counts[b]), std::array<std::size_t, 0>{});
    }
  }
  void Expand(std::span<const T> q, std::size_t bank) {
    EachBlock([&]<std::size_t b> {
      if (offsets_[b] == offsets_[b + 1]) {
        return;
      }
      const auto layout = Layout<b>();
      std::span<const T> canonical = Slice<b>(q);
      if constexpr (kPSA) {
        const auto output = Canonical(0).first(layout.Elements());
        std::get<b>(couplings_)->template ExpandInto<T>(canonical, output);
        canonical = output;
      }
      layout.ExpandInto(NDArray<const T, 2>(canonical, layout.PackedShape()),
                        Full<b>(bank));
    });
  }
  template <std::size_t b>
  void Select(std::span<T> result, std::span<const T> shared_source = {}) {
    const auto layout = Layout<b>();
    if constexpr (kCanonicalTiles) {
      const auto canonical = Canonical(0).first(layout.Elements());
      if constexpr (kPSA) {
        std::get<b>(couplings_)->template ProjectInto<T>(canonical, result);
      } else {
        std::copy(canonical.begin(), canonical.end(), result.begin());
      }
      return;
    }
    constexpr auto arity = 2 * Provider::kRanks[b];
    const NDArray<const T, arity> source(
        shared_source.empty() ? Panel(0).first(full_.counts[b]) : shared_source,
        layout.Shape());
    if constexpr (kPSA) {
      const auto canonical = Canonical(0).first(layout.Elements());
      layout.SelectInto(source, NDArray<T, 2>(canonical, layout.PackedShape()));
      std::get<b>(couplings_)->template ProjectInto<T>(canonical, result);
    } else {
      layout.SelectInto(source, NDArray<T, 2>(result, layout.PackedShape()));
    }
  }
  template <std::size_t b>
  std::span<const T> Scatter(std::span<const T> seed, std::size_t panel) {
    const auto layout = Layout<b>();
    if constexpr (kPSA) {
      const auto canonical = Canonical(panel).first(layout.Elements());
      std::fill(canonical.begin(), canonical.end(), T{});
      std::get<b>(couplings_)->template ProjectVjpInto<T>(seed, canonical);
      seed = canonical;
    }
    if constexpr (kCanonicalTiles) {
      return seed;
    }
    const auto full = Panel(panel).first(full_.counts[b]);
    std::fill(full.begin(), full.end(), T{});
    layout.SelectVjpInto(Full<b>(0).AsConst(), seed, full);
    return full;
  }
  void Pullback(std::span<const T> q, std::span<T> qbar) {
    EachBlock([&]<std::size_t b> {
      if (offsets_[b] == offsets_[b + 1]) {
        return;
      }
      const auto layout = Layout<b>();
      if constexpr (kPSA) {
        const auto canonical = Canonical(0).first(layout.Elements());
        std::fill(canonical.begin(), canonical.end(), T{});
        const NDArray<const T, 2> dummy(Canonical(1).first(layout.Elements()),
                                        layout.PackedShape());
        layout.ExpandVjpInto(dummy, std::span<const T>(full_.Bind(Bank(2), b)),
                             canonical);
        std::get<b>(couplings_)
            ->template ExpandVjpInto<T>(canonical, Slice<b>(qbar));
      } else {
        layout.ExpandVjpInto(
            NDArray<const T, 2>(Slice<b>(q), layout.PackedShape()),
            std::span<const T>(full_.Bind(Bank(2), b)), Slice<b>(qbar));
      }
    });
  }
  auto Directions(const FieldDirections& fields) {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array<std::span<const T>, kPorts>{
          ([&]() -> std::span<const T> {
            if constexpr (p < 20) {
              return fields[p];
            } else {
              return full_.Bind(Bank(1), p - 20);
            }
          }())...};
    }(std::make_index_sequence<kPorts>{});
  }
  auto Adjoints(const FieldAdjoints& fields) {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array<std::span<T>, kPorts>{([&]() -> std::span<T> {
        if constexpr (p < 20) {
          return fields[p];
        } else {
          return full_.Bind(Bank(2), p - 20);
        }
      }())...};
    }(std::make_index_sequence<kPorts>{});
  }
  template <bool directional>
  void Reverse(std::span<const T> q, std::span<const T> direction,
               const FieldDirections& dfields, T seed, T dseed,
               std::span<const T> rseed, std::span<const T> drseed,
               std::span<T> qbar, const FieldAdjoints& fields) {
    ArrayRequire(mode_ == WickContractionMode::kDerivative,
                 ArrayErrorCode::kWorkspace);
    const auto reads = Reads(direction, dfields, rseed, drseed);
    const auto writes = [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{qbar, fields[p]...};
    }(std::make_index_sequence<20>{});
    Check(q, reads, writes, std::as_bytes(std::span(&fields, 1)));
    ArrayRequire(rseed.size() == q.size() && qbar.size() == q.size(),
                 ArrayErrorCode::kShape);
    for (std::size_t p = 0; p < 20; ++p) {
      ArrayRequire(fields[p].size() == inputs_[p].Storage().size(),
                   ArrayErrorCode::kShape);
    }
    if constexpr (directional) {
      ArrayRequire(direction.size() == q.size() && drseed.size() == q.size(),
                   ArrayErrorCode::kShape);
      CheckDirections(dfields);
      Check(q, {}, writes, std::as_bytes(std::span(&dfields, 1)));
    }
    Expand(q, 0);
    if constexpr (directional) {
      Expand(direction, 1);
    }
    std::fill(Bank(2).begin(), Bank(2).end(), T{});
    if constexpr (kSharedContractions) {
      if (UsesSharedDerivatives()) {
        SharedReverse<directional>(q, Directions(dfields), seed, dseed, rseed,
                                   drseed, qbar, fields);
        return;
      }
    }
    const auto bars = Adjoints(fields);
    const auto directions = Directions(dfields);
    const std::array<T, 1> eseed{seed}, deseed{dseed};
    EachPlan([&]<std::size_t p>(auto& plan) {
      if constexpr (p == 0) {
        if constexpr (directional) {
          plan.VjpJvpInto(inputs_, directions, eseed, deseed, bars,
                          scratch_.Span());
        } else {
          plan.VjpInto(inputs_, eseed, bars, scratch_.Span());
        }
      } else {
        const auto full_seed = Scatter<p - 1>(Slice<p - 1>(rseed), 0);
        const auto dfull_seed = [&] {
          if constexpr (directional) {
            return Scatter<p - 1>(Slice<p - 1>(drseed), 1);
          } else {
            return std::span<const T>{};
          }
        }();
        if constexpr (kCanonicalTiles) {
          const auto layout = Layout<p - 1>();
          for (std::size_t i = 0; i < full_seed.size(); ++i) {
            const auto origin = layout.Coordinates(i);
            if constexpr (directional) {
              plan.VjpJvpInto(inputs_, directions, full_seed.subspan(i, 1),
                              dfull_seed.subspan(i, 1), bars, scratch_.Span(),
                              &BlasGemm<T>, origin);
            } else {
              plan.VjpInto(inputs_, full_seed.subspan(i, 1), bars,
                           scratch_.Span(), &BlasGemm<T>, origin);
            }
          }
        } else if constexpr (directional) {
          plan.VjpJvpInto(inputs_, directions, full_seed, dfull_seed, bars,
                          scratch_.Span());
        } else {
          plan.VjpInto(inputs_, full_seed, bars, scratch_.Span());
        }
      }
    });
    Pullback(q, qbar);
  }
  template <class... Tail>
  static auto Reads(std::span<const T> direction, const FieldDirections& fields,
                    Tail... tail) {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{direction, fields[p]..., tail...};
    }(std::make_index_sequence<20>{});
  }
  void CheckDirections(const FieldDirections& fields) const {
    for (std::size_t p = 0; p < 20; ++p) {
      ArrayRequire(
          fields[p].empty() || fields[p].size() == inputs_[p].Storage().size(),
          ArrayErrorCode::kShape);
    }
  }
  void CheckOwned(std::span<const std::byte> bytes) const {
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {values_.Span().data(), values_.Bytes()},
          {panels_.Span().data(), panels_.Bytes()},
          {scratch_.Span().data(), scratch_.Bytes()},
          {shared_derivatives_.Span().data(), shared_derivatives_.Bytes()},
          {plans_.get(), sizeof(Plans)}}) {
      ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size_bytes(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
    if constexpr (kSharedContractions) {
      if (shared_) {
        shared_->CheckExternalBacking(bytes);
      }
    }
    if constexpr (kPSA) {
      EachBlock([&]<std::size_t b> {
        std::get<b>(couplings_)->CheckExternalBacking(bytes);
      });
    }
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes,
             std::span<const std::byte> control = {}) const {
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(q));
    for (auto read : reads) {
      CheckOwned(std::as_bytes(read));
    }
    for (auto write : writes) {
      CheckOwned(std::as_bytes(write));
      ArrayRequire(!ArrayRangesOverlap(write.data(), write.size_bytes(),
                                       q.data(), q.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    CheckEinsumDerivativeBuffers<T>(std::span(inputs_).first(20), reads, writes,
                                    control);
  }
  BudgetAllocator<> phase_;
  std::size_t no_, nv_, largest_ = 0, canonical_ = 0;
  std::array<std::size_t, 3> dov_{};
  std::array<std::array<std::size_t, kAxes>, kPorts> shapes_{};
  std::array<std::array<std::ptrdiff_t, kAxes>, kPorts> strides_{};
  [[no_unique_address]] std::array<std::size_t, kCanonicalTiles ? kAxes : 0>
      tile_shape_{};
  [[no_unique_address]] std::array<std::ptrdiff_t, kCanonicalTiles ? kAxes : 0>
      tile_strides_{};
  std::array<std::size_t, kBlocks + 1> offsets_{};
  TensorMemoryPlan<T, kBlocks> full_;
  Inputs inputs_;
  const EinsumExecutionPolicy execution_;
  const WickContractionMode mode_;
  Buffer<T> values_, panels_, scratch_;
  std::shared_ptr<Plans> plans_;
  Buffer<T> shared_values_, shared_derivatives_;
  std::shared_ptr<SharedWorkspace> shared_;
  [[no_unique_address]] std::tuple<
      std::optional<PSAExcitationLayout<Couplings>>...> couplings_;
  std::array<T, 1> energy_{};
};

}  // namespace autoqc

#endif  // AUTOQC_CC_HIERARCHY_HPP
