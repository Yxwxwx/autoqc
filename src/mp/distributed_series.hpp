#ifndef AUTOQC_MP_DISTRIBUTED_SERIES_HPP
#define AUTOQC_MP_DISTRIBUTED_SERIES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "mp/response.hpp"
#include "utils/solver.hpp"
#include "wick/distributed.hpp"

namespace autoqc {

// The compact, split AOT provider (autoqc_wick_codegen --mp-compact-order)
// supplies the very same source, diagonal-block action and moment recipes
// that its local executor consumes.
template <std::size_t order, LapackScalar T, class Provider,
          bool derivatives = false>
class DistributedMPSeriesPlan {
  static_assert(order >= 3 && order <= Provider::kPerturbationOrder);
  static_assert(!derivatives || MPSeriesDerivativeProfile<order, T>);
  static constexpr std::size_t kProviderBlocks =
      Provider::kAmplitudeOrders.size();
  static constexpr std::size_t kBlocks = (order / 2) * (order / 2 + 3) / 2;
  static constexpr std::size_t kWidth = order % 2 ? order / 2 : order / 2 - 1;
  static constexpr std::size_t kProviderWidth =
      Provider::kPerturbationOrder % 2 ? Provider::kPerturbationOrder / 2
                                       : Provider::kPerturbationOrder / 2 - 1;
  static constexpr std::size_t kOverlaps =
      (kWidth - 1) * kProviderWidth + std::min(kWidth, order - 2 - kWidth);
  using Ranks = std::make_index_sequence<Provider::kPerturbationOrder / 2 - 1>;

  template <class V, std::size_t... i>
  static auto Views(std::index_sequence<i...>)
      -> DistributedWickView<V, (6 + 2 * i)...>;
  template <class Data, std::size_t... i>
  static auto Distributed(WickEquationPlan<T, Data>*, std::index_sequence<i...>)
      -> std::optional<
          DistributedWickEquationPlan<T, Data, derivatives, (6 + 2 * i)...>>;
  template <class Source, std::size_t... i>
  static auto Plans(std::index_sequence<i...>)
      -> std::tuple<decltype(Distributed(
          static_cast<std::tuple_element_t<i, Source>::value_type*>(nullptr),
          Ranks{}))...>;

 public:
  using Inputs =
      std::array<decltype(Views<const T>(Ranks{})), 20 + kProviderBlocks>;
  using Adjoints =
      std::array<decltype(Views<T>(Ranks{})), 20 + kProviderBlocks>;
  using Residuals = std::array<decltype(Views<T>(Ranks{})), kBlocks>;
  using Seeds = std::array<decltype(Views<const T>(Ranks{})), kBlocks>;
  using Corrections = std::array<T, order + 1>;
  using Spectrum = std::array<std::span<const double>, 2>;
  using SpinLabels = std::array<std::span<const std::uint8_t>, 2>;
  using FieldDirections = std::array<typename Inputs::value_type, 20>;
  using FieldAdjoints = std::array<typename Adjoints::value_type, 20>;

  DistributedMPSeriesPlan(ExecutionContext& context, Allocator allocator,
                          const Inputs& inputs, std::size_t byte_limit,
                          EinsumExecutionPolicy execution = {},
                          std::span<const WickTileSource<T>> tile_sources = {})
      : context_(context),
        inputs_(inputs),
        budget_(allocator,
                Available(std::min(byte_limit, context.MemoryLimit()))) {
    context_.Validate([&] {
      ArrayRequire(std::min(byte_limit, context.MemoryLimit()) >= sizeof(*this),
                   ArrayErrorCode::kWorkspace);
      for (const auto& view : std::span(inputs).first(20)) {
        ArrayRequire(Bound(view), ArrayErrorCode::kLayout);
      }
      for (std::size_t b = kBlocks; b < kProviderBlocks; ++b) {
        ArrayRequire(!Bound(inputs[20 + b]), ArrayErrorCode::kLayout);
      }
    });
    const auto prepare = [&](auto& plan) {
      using Plan = std::remove_reference_t<decltype(plan)>::value_type;
      plan.emplace(context_, budget_.GetAllocator(), inputs,
                   budget_.AvailableBytes(), execution, tile_sources,
                   Plan::Bindings::kStructuralZeros);
    };
    std::array<std::uint64_t, kBlocks> active{};
    ForBlocks([&]<std::size_t b> { active[b] = Bound(inputs[20 + b]); });
    context_.MatchWords(active);
    ForBlocks([&]<std::size_t b> {
      if (active[b]) {
        prepare(std::get<b>(sources_));
        prepare(std::get<b>(actions_));
      }
    });
    ForMoments([&](std::size_t, auto& plan) { prepare(plan); });
  }

  static std::uint64_t RecipeIdentity() {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&]<class Tuple>(Tuple*) {
      [&]<std::size_t... i>(std::index_sequence<i...>) {
        ((hash =
              (hash ^
               std::tuple_element_t<i, Tuple>::value_type::RecipeIdentity()) *
              1099511628211ULL),
         ...);
      }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    };
    add(static_cast<decltype(sources_)*>(nullptr));
    add(static_cast<decltype(actions_)*>(nullptr));
    add(static_cast<decltype(fock_)*>(nullptr));
    add(static_cast<decltype(perturbation_)*>(nullptr));
    add(static_cast<decltype(overlap_)*>(nullptr));
    return hash;
  }

  std::size_t MemoryBytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }

  // All bound inputs are published, immutable and disjoint from residuals.
  // Only their tile descriptors are replicated. Results keep the same
  // full-index representation as the underlying AOT equations.
  Corrections ValueResidualInto(T reference, const Residuals& output) {
    Check(output, true);
    ForBlocks([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        const auto dst = std::get<GlobalArrayView<T, Rank(b)>>(output[b]);
        source->ResidualInto(dst);
        std::get<b>(actions_)->ResidualInto(dst, nullptr, true);
      }
    });
    Corrections corrections{};
    MPSeriesCorrectionsInto<order, T>(Moments(reference), corrections);
    return corrections;
  }

  // Solve the generated grade-triangular equations in a diagonal F0 frame.
  // Bind writable amplitudes to the plan's primal inputs. The owner divides
  // and writes each source tile in place. Optional 0/1 labels enforce spin.
  Corrections SolveCanonicalInto(T reference, const Spectrum& energies,
                                 const Residuals& amplitudes,
                                 const SpinLabels& spins = {}) {
    CheckCanonical(reference, energies, spins);
    context_.Validate([&] {
      ForBlocks([&]<std::size_t b> {
        const bool active = std::get<b>(sources_).has_value();
        ArrayRequire(active == Bound(amplitudes[b]), ArrayErrorCode::kLayout);
        if (active) {
          const auto* q =
              std::get_if<GlobalArrayView<T, Rank(b)>>(&amplitudes[b]);
          const auto& model =
              std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
          ArrayRequire(
              q && q->IsBound() && &q->Descriptor() == &model.Descriptor(),
              ArrayErrorCode::kLayout);
        }
      });
    });
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        const auto q = std::get<GlobalArrayView<T, Rank(b)>>(amplitudes[b]);
        SolveBlock<b>(energies, spins,
                      [&](std::size_t id, std::size_t, auto solve) {
                        const auto lease = q.WriteLocalTile(id);
                        solve(lease.View().Storage());
                      });
        if (q.Descriptor().RemoteAccessOpen()) {
          q.Sync();
        }
      }
    });
    Corrections result{};
    MPSeriesCorrectionsInto<order, T>(Moments(reference), result);
    return result;
  }

  // All ranks call stage(block, emit) once per active block, including empty
  // owners. Call emit(write) collectively, then publish the block before
  // returning. The local write(tile, values) consumes a borrowed compact tile.
  template <class Stage>
  Corrections SolveCanonicalTilesInto(
      T reference, const Spectrum& energies, std::span<T> tile, Stage&& stage,
      const SpinLabels& spins = {},
      DistributedWickRemoteScratch<T>* cache = nullptr) {
    CheckCanonical(reference, energies, spins, &tile);
    if (cache) {
      cache->Reset();
    }
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        stage(b, [&](auto&& write) {
          SolveBlock<b>(
              energies, spins,
              [&](std::size_t id, std::size_t size, auto solve) {
                const auto values = tile.first(size);
                solve(values);
                write(id, std::span<const T>(values));
              },
              cache);
        });
      }
    });
    Corrections result{};
    MPSeriesCorrectionsInto<order, T>(Moments(reference, cache), result);
    return result;
  }

  Corrections JvpInto(T reference, T reference_direction, const Inputs& tangent,
                      const Residuals& output)
    requires derivatives
  {
    Check(output, true, &tangent);
    std::get<0>(fock_)->ValidateDirections(tangent);
    ForBlocks([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        const auto dst = std::get<GlobalArrayView<T, Rank(b)>>(output[b]);
        source->ResidualJvpInto(tangent, dst);
        std::get<b>(actions_)->ResidualJvpInto(tangent, dst, true);
      }
    });
    return CorrectionJvp(reference, reference_direction, tangent);
  }

  // Differentiate a converged canonical-frame root. Tangent amplitudes and
  // residual work are distinct, caller-owned banks. Publish the former for
  // remote access, and leave the work bank closed. Both banks are overwritten.
  Corrections SolveResponseInto(T reference, T reference_direction,
                                const Spectrum& energies,
                                const FieldDirections& fields,
                                const Residuals& response,
                                const Residuals& work,
                                const SpinLabels& spins = {})
    requires derivatives
  {
    CheckCanonical(reference, energies, spins);
    Check(response, true, &fields, true);
    Check(work, true, &response);
    Check(work, false, &fields);
    context_.Require(SolverFinite(reference_direction),
                     ArrayErrorCode::kNumeric);
    context_.MatchWords(GlobalArrayScalarWords(reference_direction));
    Inputs tangent{};
    std::ranges::copy(fields, tangent.begin());
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        tangent[20 + b] =
            std::get<GlobalArrayView<T, Rank(b)>>(response[b]).AsConst();
      }
    });
    std::get<0>(fock_)->ValidateDirections(tangent);
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        const auto out = std::get<GlobalArrayView<T, Rank(b)>>(response[b]);
        Fill(context_, out, T{});
        if (out.Descriptor().RemoteAccessOpen()) {
          out.Sync();
        }
      }
    });
    ForBlocks([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        const auto out = std::get<GlobalArrayView<T, Rank(b)>>(response[b]);
        const auto rhs = std::get<GlobalArrayView<T, Rank(b)>>(work[b]);
        source->ResidualJvpInto(tangent, rhs);
        std::get<b>(actions_)->ResidualJvpInto(tangent, rhs, true);
        DivideInto(out, rhs.AsConst(), energies, spins);
      }
    });
    return CorrectionJvp(reference, reference_direction, tangent);
  }

  // Transpose the same triangular solve. Field adjoints are add-to.
  // The published lambda bank is zeroed, then overwritten with the residual
  // seeds in descending grade order. The reference-energy cotangent is
  // returned.
  T SolveAdjointInto(T reference, const Corrections& energy_seed,
                     const Spectrum& energies, const Residuals& lambda,
                     const FieldAdjoints& fields, const SpinLabels& spins = {})
    requires derivatives
  {
    CheckCanonical(reference, energies, spins);
    Check(lambda, true, &fields, true);
    Adjoints bars{};
    std::ranges::copy(fields, bars.begin());
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        bars[20 + b] = lambda[b];
      }
    });
    std::get<0>(fock_)->ValidateAdjoints(bars);
    const auto moment_bar = MomentCotangents(reference, energy_seed);
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        const auto out = std::get<GlobalArrayView<T, Rank(b)>>(lambda[b]);
        Fill(context_, out, T{});
        if (out.Descriptor().RemoteAccessOpen()) {
          out.Sync();
        }
      }
    });
    AccumulateMomentCotangents(moment_bar, bars);
    Adjoints physical{};
    std::ranges::copy(fields, physical.begin());
    ForBlocks<true>([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        const auto out = std::get<GlobalArrayView<T, Rank(b)>>(lambda[b]);
        DivideInto(out, out.AsConst(), energies, spins);
        bars[20 + b] = {};
        const auto model =
            std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
        const auto seed = out.Descriptor().LocalStorage();
        source->ResidualVjpInto(model, seed, bars);
        std::get<b>(actions_)->ResidualVjpInto(model, seed, physical);
      }
    });
    return moment_bar[0];
  }

  // Opt in before allocating execution banks. Preparations are idempotent;
  // if admission fails, already prepared recipes remain available for a retry.
  std::size_t PrepareAdjointResponse(std::size_t byte_limit)
    requires derivatives
  {
    std::size_t used = 0;
    const auto prepare = [&](auto& plan) {
      if (plan) {
        const auto room = byte_limit - std::min(byte_limit, used);
        const auto bytes = plan->PrepareDirectionalPullback(room);
        context_.Require(bytes <= room, ArrayErrorCode::kWorkspace);
        used = ArraySizeAdd(used, bytes);
      }
    };
    ForBlocks([&]<std::size_t b> {
      prepare(std::get<b>(sources_));
      prepare(std::get<b>(actions_));
    });
    ForMoments([&](std::size_t, auto& plan) { prepare(plan); });
    adjoint_response_ready_ = true;
    return used;
  }

  // Directional derivative of SolveAdjointInto, for a fixed logical energy
  // seed. The published response and lambda already solve the forward and
  // transpose equations at the base point. Overwrites lambda_direction,
  // adds to field_direction, and returns the reference cotangent direction.
  T SolveAdjointResponseInto(T reference, T reference_direction,
                             const Corrections& energy_seed,
                             const Spectrum& energies,
                             const FieldDirections& fields,
                             const Residuals& response, const Seeds& lambda,
                             const Residuals& lambda_direction,
                             const FieldAdjoints& field_direction,
                             const SpinLabels& spins = {})
    requires derivatives
  {
    return SolveAdjointResponse(
        reference, reference_direction, energy_seed, energies, fields, response,
        &lambda, lambda_direction, field_direction, spins, nullptr);
  }

  // Read owner-local Lambda in compact LocalTileId order. The callback takes
  // a block index, an element offset and a writable tile, and is noncollective.
  template <class Read>
  T SolveAdjointResponseFromTiles(T reference, T reference_direction,
                                  const Corrections& energy_seed,
                                  const Spectrum& energies,
                                  const FieldDirections& fields,
                                  const Residuals& response, const Read& read,
                                  const Residuals& lambda_direction,
                                  const FieldAdjoints& field_direction,
                                  const SpinLabels& spins = {})
    requires derivatives
  {
    return SolveAdjointResponse(reference, reference_direction, energy_seed,
                                energies, fields, response, nullptr,
                                lambda_direction, field_direction, spins, read);
  }

 private:
  template <class Read>
  T SolveAdjointResponse(T reference, T reference_direction,
                         const Corrections& energy_seed,
                         const Spectrum& energies,
                         const FieldDirections& fields,
                         const Residuals& response, const Seeds* lambda,
                         const Residuals& lambda_direction,
                         const FieldAdjoints& field_direction,
                         const SpinLabels& spins, const Read& read) {
    constexpr bool resident = std::same_as<Read, std::nullptr_t>;
    context_.Require(adjoint_response_ready_, ArrayErrorCode::kWorkspace);
    context_.MatchWords(std::array<std::uint64_t, 1>{resident});
    CheckCanonical(reference, energies, spins);
    Check(response, false, &field_direction, true);
    if constexpr (resident) {
      Check(*lambda, false, &field_direction, true);
    }
    Check(lambda_direction, true, &field_direction, true);
    Check(lambda_direction, false, &fields, true);
    Check(lambda_direction, false, &response, true);
    if constexpr (resident) {
      Check(lambda_direction, false, lambda, true);
    }
    context_.Require(SolverFinite(reference_direction),
                     ArrayErrorCode::kNumeric);
    context_.MatchWords(GlobalArrayScalarWords(reference_direction));
    CheckEnergySeed(energy_seed);

    Inputs tangent{};
    std::ranges::copy(fields, tangent.begin());
    Adjoints bars{}, physical{};
    std::ranges::copy(field_direction, bars.begin());
    std::ranges::copy(field_direction, physical.begin());
    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        tangent[20 + b] =
            std::get<GlobalArrayView<T, Rank(b)>>(response[b]).AsConst();
        bars[20 + b] = lambda_direction[b];
      }
    });
    std::get<0>(fock_)->ValidateDirectionalPullback(tangent, bars);

    MomentBuffer direction{};
    direction[0] = reference_direction;
    ForMoments([&](std::size_t i, auto& plan) {
      direction[i] = plan->ValueJvp(tangent);
    });
    MomentBuffer moment_bar{}, moment_bar_direction{};
    std::array<T, MPSeriesVjpJvpWorkspaceElements<order, T>()> scratch{};
    MPSeriesVjpJvpInto<order, T>(Moments(reference), direction, energy_seed,
                                 Corrections{}, moment_bar,
                                 moment_bar_direction, scratch);

    ForBlocks([&]<std::size_t b> {
      if (std::get<b>(sources_)) {
        const auto out =
            std::get<GlobalArrayView<T, Rank(b)>>(lambda_direction[b]);
        Fill(context_, out, T{});
        if (out.Descriptor().RemoteAccessOpen()) {
          out.Sync();
        }
      }
    });
    ForMoments([&](std::size_t i, auto& plan) {
      if (moment_bar[i] != T{} || moment_bar_direction[i] != T{}) {
        plan->ValueVjpJvpInto(moment_bar[i], moment_bar_direction[i], tangent,
                              bars);
      }
    });
    ForBlocks<true>([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        auto& action = std::get<b>(actions_);
        const auto model =
            std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
        // The F0 action contributes d(A*) lambda to this grade before division.
        if constexpr (resident) {
          const auto seed =
              std::get<GlobalArrayView<const T, Rank(b)>>((*lambda)[b])
                  .Descriptor()
                  .LocalStorage();
          source->ResidualVjpJvpInto(model, seed, {}, tangent, bars);
          action->ResidualVjpJvpInto(model, seed, {}, tangent, bars);
        } else {
          const auto apply = [&](auto& recipe) {
            std::size_t offset = 0;
            recipe->ResidualVjpJvpFromTiles(
                model,
                [&](std::span<T> values) {
                  read(b, offset, values);
                  offset += values.size();
                },
                {}, tangent, bars, nullptr);
          };
          apply(source);
          apply(action);
        }

        const auto out =
            std::get<GlobalArrayView<T, Rank(b)>>(lambda_direction[b]);
        DivideInto(out, out.AsConst(), energies, spins);
        bars[20 + b] = {};
        const auto delta = out.Descriptor().LocalStorage();
        source->ResidualVjpInto(model, delta, bars);
        action->ResidualVjpInto(model, delta, physical);
      }
    });
    return moment_bar_direction[0];
  }

 public:
  // Adds both residual and energy contributions once. The return value is
  // the cotangent of the scalar reference-energy input.
  T VjpInto(T reference, const Corrections& energy_seed, const Seeds& seed,
            const Adjoints& bars)
    requires derivatives
  {
    Check(seed, false, &bars);
    std::get<0>(fock_)->ValidateAdjoints(bars);
    const auto moment_bar = MomentCotangents(reference, energy_seed);
    ForBlocks([&]<std::size_t b> {
      if (auto& source = std::get<b>(sources_)) {
        const auto view = std::get<GlobalArrayView<const T, Rank(b)>>(seed[b]);
        source->ResidualVjpInto(view, bars);
        std::get<b>(actions_)->ResidualVjpInto(view, bars);
      }
    });
    AccumulateMomentCotangents(moment_bar, bars);
    return moment_bar[0];
  }

 private:
  template <std::size_t b, class Sink>
  void SolveBlock(const Spectrum& energies, const SpinLabels& spins,
                  Sink&& sink,
                  DistributedWickRemoteScratch<T>* cache = nullptr) {
    const auto model =
        std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
    const auto& layout = model.Descriptor();
    std::get<b>(sources_)->ForEachResidualTile(
        model,
        [&](std::size_t id, auto source) {
          const auto origin = layout.TileOrigin(id);
          const auto shape = layout.TileShape(id);
          sink(id, source.Size(), [&](std::span<T> output) {
            for (std::size_t l = 0; l < output.size(); ++l) {
              const auto gap = Gap(l, origin, shape, energies, spins);
              output[l] =
                  gap ? -source.Read(source.LinearOffset(l)) / T(*gap) : T{};
              ArrayRequire(SolverFinite(output[l]), ArrayErrorCode::kNumeric);
            }
          });
        },
        cache);
  }

  void CheckCanonical(T reference, const Spectrum& energies,
                      const SpinLabels& spins,
                      const std::span<T>* tile = nullptr) const {
    const auto energy = GlobalArrayScalarWords(reference);
    const bool spin_resolved = !spins[0].empty() || !spins[1].empty();
    std::uint64_t digest = 14695981039346656037ULL;
    const auto hash = [&](std::uint64_t bits) {
      digest = (digest ^ bits) * 1099511628211ULL;
    };
    context_.Validate([&] {
      ArrayRequire(SolverFinite(reference), ArrayErrorCode::kNumeric);
      hash(spin_resolved);
      if (tile) {
        for (const auto& input : inputs_) {
          std::visit(
              [&](auto view) {
                if (view.IsBound()) {
                  view.Descriptor().CheckScratch(std::as_bytes(*tile));
                }
              },
              input);
        }
      }
      for (std::size_t s = 0; s < 2; ++s) {
        if (tile) {
          ArrayRequire(
              !ArrayRangesOverlap(tile->data(), tile->size_bytes(),
                                  energies[s].data(),
                                  energies[s].size_bytes()) &&
                  !ArrayRangesOverlap(tile->data(), tile->size_bytes(),
                                      spins[s].data(), spins[s].size_bytes()),
              ArrayErrorCode::kAliasing);
        }
        const auto fock = std::get<GlobalArrayView<const T, 2>>(inputs_[3 * s]);
        const auto& layout = fock.Descriptor();
        const auto dim = layout.Shape()[0];
        ArrayRequire(energies[s].size() == dim &&
                         (!spin_resolved || spins[s].size() == dim),
                     ArrayErrorCode::kShape);
        hash(dim);
        for (const auto x : energies[s]) {
          ArrayRequire(std::isfinite(x), ArrayErrorCode::kNumeric);
          hash(GlobalArrayScalarWords(x)[0]);
        }
        for (const auto spin : spins[s]) {
          ArrayRequire(spin <= 1, ArrayErrorCode::kLayout);
          hash(spin);
        }
        for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
          const auto id = layout.LocalTileId(i);
          const auto origin = layout.TileOrigin(id);
          const auto lease = fock.LocalTile(id);
          const auto tile = lease.View();
          for (std::size_t p = 0; p < tile.shape()[0]; ++p) {
            for (std::size_t q = 0; q < tile.shape()[1]; ++q) {
              const auto value = origin[0] + p == origin[1] + q
                                     ? energies[s][origin[0] + p]
                                     : 0.;
              ArrayRequire(std::abs(tile.At({p, q}) - T(value)) <=
                               1e-12 * (1 + std::abs(value)),
                           ArrayErrorCode::kNumeric);
            }
          }
        }
      }
      ForBlocks([&]<std::size_t b> {
        if (const auto& source = std::get<b>(sources_)) {
          constexpr auto grade = Provider::kAmplitudeOrders[b][0];
          for (std::size_t p = 0; p < kProviderBlocks; ++p) {
            if (Provider::kAmplitudeOrders[p][0] >= grade) {
              ArrayRequire(!source->UsesBinding(20 + p),
                           ArrayErrorCode::kExpression);
            }
          }
          const auto model =
              std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
          ArrayRequire(!model.IsConjugated() &&
                           model.Descriptor().Distribution() !=
                               GlobalArrayDistribution::kReplicated &&
                           (model.Descriptor().HasPayload()
                                ? (context_.Size() == 1 ||
                                   model.Descriptor().RemoteAccessOpen())
                                : tile != nullptr),
                       ArrayErrorCode::kLayout);
          const auto& layout = model.Descriptor();
          for (std::size_t m = 0; m < layout.LocalTileCount(); ++m) {
            const auto id = layout.LocalTileId(m);
            const auto origin = layout.TileOrigin(id);
            const auto shape = layout.TileShape(id);
            const auto size = ArrayProduct(shape);
            ArrayRequire(!tile || tile->size() >= size,
                         ArrayErrorCode::kWorkspace);
            for (std::size_t l = 0; l < size; ++l) {
              const auto gap = Gap(l, origin, shape, energies, spins);
              ArrayRequire(!gap || (std::isfinite(*gap) && *gap != 0.),
                           ArrayErrorCode::kNumeric);
            }
          }
        }
      });
    });
    context_.MatchWords(std::array<std::uint64_t, 4>{energy[0], energy[1],
                                                     digest, tile != nullptr});
  }

  template <std::size_t rank>
  void DivideInto(GlobalArrayView<T, rank> output,
                  GlobalArrayView<const T, rank> rhs, const Spectrum& energies,
                  const SpinLabels& spins) {
    CollectivePhase(context_, [&] {
      const auto& layout = output.Descriptor();
      for (std::size_t m = 0; m < layout.LocalTileCount(); ++m) {
        const auto id = layout.LocalTileId(m);
        const auto origin = layout.TileOrigin(id);
        const auto shape = layout.TileShape(id);
        const auto lease = output.WriteLocalTile(id);
        const auto target = lease.View();
        const auto read = rhs.LocalTile(id);
        const auto source = read.View().data();
        for (std::size_t l = 0; l < target.Size(); ++l) {
          const auto gap = Gap(l, origin, shape, energies, spins);
          target.data()[l] = gap ? -source[l] / T(*gap) : T{};
          ArrayRequire(SolverFinite(target.data()[l]),
                       ArrayErrorCode::kNumeric);
        }
      }
    });
    if (output.Descriptor().RemoteAccessOpen()) {
      output.Sync();
    }
  }

  template <std::size_t dimensions>
  static std::optional<double> Gap(
      std::size_t linear, const std::array<std::size_t, dimensions>& origin,
      const std::array<std::size_t, dimensions>& shape,
      const Spectrum& energies, const SpinLabels& spins) {
    constexpr auto rank = dimensions / 2;
    std::array<std::size_t, dimensions> index;
    for (std::size_t i = dimensions; i-- > 0;) {
      index[i] = origin[i] + linear % shape[i];
      linear /= shape[i];
    }
    double gap = 0.;
    int spin_change = 0;
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (index[i] == index[j] || index[rank + i] == index[rank + j]) {
          return std::nullopt;
        }
      }
      gap += energies[1][index[rank + i]] - energies[0][index[i]];
      if (!spins[0].empty()) {
        spin_change += static_cast<int>(spins[1][index[rank + i]]) -
                       static_cast<int>(spins[0][index[i]]);
      }
    }
    return spin_change == 0 ? std::optional(gap) : std::nullopt;
  }

  static constexpr std::size_t Available(std::size_t bytes) {
    return bytes > sizeof(DistributedMPSeriesPlan)
               ? bytes - sizeof(DistributedMPSeriesPlan)
               : 0;
  }
  using MomentBuffer = std::array<T, MPSeriesMomentElements<order>()>;
  static constexpr std::size_t Rank(std::size_t b) {
    return 2 * Provider::kAmplitudeOrders[b][1];
  }
  static bool Bound(const auto& variant) {
    return std::visit([](auto view) { return view.IsBound(); }, variant);
  }
  template <bool reverse = false, class F>
  static void ForBlocks(F&& visit) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (visit.template operator()<(reverse ? kBlocks - 1 - b : b)>(), ...);
    }(std::make_index_sequence<kBlocks>{});
  }
  template <class F>
  void ForMoments(F&& f) {
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (f(1 + i, std::get<i>(fock_)), ...);
    }(std::make_index_sequence<order / 2>{});
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (f(1 + order / 2 + i, std::get<i>(perturbation_)), ...);
    }(std::make_index_sequence<(order - 1) / 2>{});
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (
          [&] {
            constexpr auto a = i / kProviderWidth, b = i % kProviderWidth;
            if constexpr (a < kWidth && b < kWidth && a + b + 2 <= order - 2) {
              f(1 + order / 2 + (order - 1) / 2 + a * kWidth + b,
                std::get<i>(overlap_));
            }
          }(),
          ...);
    }(std::make_index_sequence<kOverlaps>{});
  }
  MomentBuffer Moments(T reference,
                       DistributedWickRemoteScratch<T>* cache = nullptr) {
    context_.MatchWords(GlobalArrayScalarWords(reference));
    MomentBuffer result{};
    result[0] = reference;
    ForMoments(
        [&](std::size_t i, auto& plan) { result[i] = plan->Value(cache); });
    return result;
  }
  Corrections CorrectionJvp(T reference, T reference_direction,
                            const Inputs& tangent)
    requires derivatives
  {
    MomentBuffer direction{};
    direction[0] = reference_direction;
    ForMoments([&](std::size_t i, auto& plan) {
      direction[i] = plan->ValueJvp(tangent);
    });
    Corrections corrections{};
    std::array<T, MPSeriesJvpWorkspaceElements<order, T>()> scratch{};
    MPSeriesJvpInto<order, T>(Moments(reference), direction, corrections,
                              scratch);
    return corrections;
  }

  void CheckEnergySeed(const Corrections& energy_seed)
    requires derivatives
  {
    context_.Require(
        std::ranges::all_of(energy_seed, [](T x) { return SolverFinite(x); }),
        ArrayErrorCode::kNumeric);
    std::array<std::uint64_t, 2 * (order + 1)> words{};
    for (std::size_t i = 0; i < energy_seed.size(); ++i) {
      const auto bits = GlobalArrayScalarWords(energy_seed[i]);
      words[2 * i] = bits[0];
      words[2 * i + 1] = bits[1];
    }
    context_.MatchWords(words);
  }

  MomentBuffer MomentCotangents(T reference, const Corrections& energy_seed)
    requires derivatives
  {
    CheckEnergySeed(energy_seed);
    MomentBuffer moment_bar{};
    std::array<T, MPSeriesVjpWorkspaceElements<order, T>()> scratch{};
    MPSeriesVjpInto<order, T>(Moments(reference), energy_seed, moment_bar,
                              scratch);
    return moment_bar;
  }

  void AccumulateMomentCotangents(const MomentBuffer& moment_bar,
                                  const Adjoints& bars)
    requires derivatives
  {
    ForMoments([&](std::size_t i, auto& plan) {
      if (moment_bar[i] != T{}) {
        plan->ValueVjpInto(moment_bar[i], bars);
      }
    });
  }

  template <class Destination, class Bank = Inputs>
  void Check(const std::array<Destination, kBlocks>& output, bool write,
             const Bank* other = nullptr, bool published = false) const {
    context_.Validate([&] {
      const auto disjoint = [](auto view, const auto& ports) {
        const auto& dst = view.Descriptor();
        for (const auto& port : ports) {
          std::visit(
              [&](auto other) {
                if (other.IsBound()) {
                  const auto& src = other.Descriptor();
                  ArrayRequire(src.Identity() != dst.Identity(),
                               ArrayErrorCode::kAliasing);
                  src.CheckScratch(std::as_bytes(dst.LocalStorage()));
                }
              },
              port);
        }
      };
      ForBlocks([&]<std::size_t b> {
        const bool active = std::get<b>(sources_).has_value();
        ArrayRequire(active == Bound(output[b]), ArrayErrorCode::kLayout);
        if (active) {
          const auto* view = [&] {
            if constexpr (std::same_as<Destination,
                                       typename Residuals::value_type>) {
              return std::get_if<GlobalArrayView<T, Rank(b)>>(&output[b]);
            } else {
              return std::get_if<GlobalArrayView<const T, Rank(b)>>(&output[b]);
            }
          }();
          ArrayRequire(view && view->IsBound(), ArrayErrorCode::kLayout);
          const auto& layout = view->Descriptor();
          ArrayRequire(
              &layout.Context() == &context_ && layout.HasPayload() &&
                  layout.State() == GlobalArrayState::kComplete &&
                  (published ? context_.Size() == 1 || layout.RemoteAccessOpen()
                             : !layout.RemoteAccessOpen()) &&
                  !view->IsConjugated(),
              ArrayErrorCode::kLayout);
          const auto q =
              std::get<GlobalArrayView<const T, Rank(b)>>(inputs_[20 + b]);
          GlobalArrayMatchLayout(*view, q);
          ArrayRequire(
              layout.Distribution() != GlobalArrayDistribution::kReplicated,
              ArrayErrorCode::kLayout);
          if (write) {
            disjoint(*view, inputs_);
            disjoint(*view, std::span(output).first(b));
          }
          if (other) {
            disjoint(*view, *other);
          }
        }
      });
    });
  }

  ExecutionContext& context_;
  Inputs inputs_;
  BudgetAllocator<> budget_;
  bool adjoint_response_ready_ = false;
  decltype(Plans<typename Provider::SourcePlans>(
      std::make_index_sequence<kBlocks>{})) sources_;
  decltype(Plans<typename Provider::ActionPlans>(
      std::make_index_sequence<kBlocks>{})) actions_;
  decltype(Plans<typename Provider::FockPlans>(
      std::make_index_sequence<order / 2>{})) fock_;
  decltype(Plans<typename Provider::PerturbationPlans>(
      std::make_index_sequence<(order - 1) / 2>{})) perturbation_;
  decltype(Plans<typename Provider::OverlapPlans>(
      std::make_index_sequence<kOverlaps>{})) overlap_;
};

}  // namespace autoqc

#endif  // AUTOQC_MP_DISTRIBUTED_SERIES_HPP
