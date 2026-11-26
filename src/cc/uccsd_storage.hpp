#ifndef AUTOQC_CC_UCCSD_STORAGE_HPP
#define AUTOQC_CC_UCCSD_STORAGE_HPP

#if defined(AUTOQC_USE_HDF5)
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/cc.hpp"
#include "cc/iteration_storage.hpp"

namespace autoqc {

// Files belong to the call. Only a completed, closed generation can supply
// panels, and the final callback consumes it before the session is released.
template <LapackScalar T, class Room, class Respond, class Finish>
static void RunArchivedUCCSD(
    ScratchSession& parent, const MoleOwner& owner, BudgetAllocator<>& budget,
    Room&& room, std::array<DistributedWickInput<T>, 61> fields,
    const std::array<GlobalArraySpec<2>, 2>& singles_specs,
    const std::array<GlobalArraySpec<4>, 3>& doubles_specs,
    const std::array<std::size_t, 2>& no,
    const std::array<std::span<const double>, 2>& eps,
    const CCSDOptions& options, EinsumExecutionPolicy execution,
    CCSDReport& report, bool response,
    std::span<const DistributedWickInput<T>> seed, Respond&& respond,
    Finish&& finish) {
  auto& context = parent.Context();
  context.Require(seed.empty() || seed.size() == 5, ArrayErrorCode::kShape);
  const auto specs =
      std::tuple{singles_specs[0], singles_specs[1], doubles_specs[0],
                 doubles_specs[1], doubles_specs[2]};
  RunArchivedCC<T>(
      parent, owner, budget, room, "uccsd", fields, specs, 56, options, report,
      [&](const auto& models, const auto& store) {
        if (seed.empty()) {
          return;
        }
        CollectivePhase(context, [&] {
          std::size_t block = 0;
          const auto copy = [&](const auto& model) {
            const auto prior =
                std::get_if<decltype(model.Handle())>(&seed[block]);
            ArrayRequire(prior, ArrayErrorCode::kLayout);
            GlobalArrayMatchLayout(*prior, model.Handle());
            const auto& layout = prior->Descriptor();
            for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
              const auto tile = layout.LocalTileId(i);
              const auto lease = prior->LocalTile(tile);
              store(block, tile, lease.View().Storage());
            }
            ++block;
          };
          std::apply([&](const auto&... model) { (copy(model), ...); }, models);
        });
      },
      [&](const auto& inputs, auto sources, const auto& models, auto iterate) {
        const auto prepare = [&]<class Recipe>(std::type_identity<Recipe>) {
          return DistributedWickEquationPlan<T, Recipe>(
              context, budget.GetAllocator(), inputs, room(), execution,
              sources);
        };
        auto energy = prepare(
            std::type_identity<CompactUnrestrictedCCSDEnergyPlanRecipeData>{});
        auto pa = prepare(std::type_identity<
                          CompactUnrestrictedCCSDSinglesAlphaPlanRecipeData>{});
        auto pb = prepare(std::type_identity<
                          CompactUnrestrictedCCSDSinglesBetaPlanRecipeData>{});
        auto paa = prepare(std::type_identity<
                           CompactUnrestrictedCCSDDoublesAAPlanRecipeData>{});
        auto pab = prepare(std::type_identity<
                           CompactUnrestrictedCCSDDoublesABPlanRecipeData>{});
        auto pbb = prepare(std::type_identity<
                           CompactUnrestrictedCCSDDoublesBBPlanRecipeData>{});
        iterate(energy, [&](const auto& emit) {
          emit(pa, std::get<0>(models).Handle(), 0);
          emit(pb, std::get<1>(models).Handle(), 1);
          emit(paa, std::get<2>(models).Handle(), 2);
          emit(pab, std::get<3>(models).Handle(), 3);
          emit(pbb, std::get<4>(models).Handle(), 4);
        });
      },
      [&](std::size_t block, const auto& at) {
        if constexpr (std::tuple_size_v<std::remove_cvref_t<decltype(at)>> ==
                      4) {
          if (block != 3 && (at[0] == at[1] || at[2] == at[3])) {
            return std::optional<double>{};
          }
        }
        const auto [arity, virtuals, spins] =
            kUnrestrictedCCSDSlots[56 + block];
        double gap = 0.;
        for (std::size_t j = 0; j < arity; ++j) {
          const auto spin = (spins >> j) & 1UZ;
          const auto vir = (virtuals >> j) & 1UZ;
          gap += (vir ? 1. : -1.) * eps[spin][at[j] + vir * no[spin]];
        }
        return std::optional{gap};
      },
      response, std::forward<Respond>(respond),
      [&](const auto&, const auto& read) { finish(read); });
}

}  // namespace autoqc
#endif
#endif
