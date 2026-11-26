#ifndef AUTOQC_CC_DISTRIBUTED_HPP
#define AUTOQC_CC_DISTRIBUTED_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "utils/ga.hpp"
#include "utils/symmetry.hpp"

namespace autoqc {

// Canonical same-spin doubles particle ladder. T[(ij),(cd)] and
// W[(cd),(ab)] store unweighted values with i>j, c>d and a>b. Both
// contracted pairs change sign, so the full-index 1/2 is consumed by
// restricting the sum to c>d. The prepared plan takes no additional factor.
template <MpiArrayScalar T>
auto PrepareDistributedCCParticleLadder(
    ExecutionContext& context, Allocator allocator,
    GlobalArrayView<const T, 2> amplitudes,
    GlobalArrayView<const T, 2> interaction, GlobalArrayView<T, 2> residual,
    std::size_t occupied, std::size_t virtuals,
    std::array<std::size_t, 3> block = {64, 64, 64},
    std::size_t byte_limit = kMaxAllocation) {
  context.MatchWords(std::array<std::uint64_t, 2>{occupied, virtuals});
  context.Validate([&] {
    const auto holes = PairCount(occupied, PairKind::kAntisymmetric);
    const auto particles = PairCount(virtuals, PairKind::kAntisymmetric);
    ArrayRequire(
        amplitudes.Descriptor().Shape() == std::array{holes, particles} &&
            interaction.Descriptor().Shape() ==
                std::array{particles, particles} &&
            residual.Descriptor().Shape() == std::array{holes, particles},
        ArrayErrorCode::kShape);
  });
  return GlobalArrayGemmPlan<T, 2>(context, allocator, amplitudes, interaction,
                                   residual, block, byte_limit,
                                   GlobalArrayGemmSchedule::kOwnerRows);
}

// W[(ij),(kl)] acts on packed T[(kl),(ab)]. The occupied-pair restriction
// absorbs the full-index factor 1/2, as for the particle ladder.
template <MpiArrayScalar T>
auto PrepareDistributedCCHoleLadder(
    ExecutionContext& context, Allocator allocator,
    GlobalArrayView<const T, 2> amplitudes,
    GlobalArrayView<const T, 2> interaction, std::size_t occupied,
    std::size_t virtuals, std::array<std::size_t, 2> panel = {64, 128},
    std::size_t byte_limit = kMaxAllocation) {
  context.MatchWords(std::array<std::uint64_t, 2>{occupied, virtuals});
  context.Validate([&] {
    const auto holes = PairCount(occupied, PairKind::kAntisymmetric);
    const auto particles = PairCount(virtuals, PairKind::kAntisymmetric);
    ArrayRequire(
        amplitudes.Descriptor().Shape() == std::array{holes, particles} &&
            interaction.Descriptor().Shape() == std::array{holes, holes},
        ArrayErrorCode::kShape);
  });
  return GlobalArrayLeftMultiplyPlan<T>(context, allocator, interaction,
                                        amplitudes, panel, byte_limit);
}

// Canonical Fock gaps and the same-spin particle ladder form one linear
// doubles Jacobian contribution. Vectors use the prepared compact row order.
template <bool adjoint = false, MpiArrayScalar T>
void CCParticleLadderJacobianInto(
    GlobalArrayGemmPlan<T, 2>& ladder, std::span<const ArrayReal<T>> gaps,
    std::span<const std::type_identity_t<T>> input,
    std::span<std::type_identity_t<T>> output, T beta = T{}) {
  ladder.template OwnerRowsInto<adjoint>(input, output, T{1}, beta, gaps);
}

}  // namespace autoqc
#endif  // AUTOQC_CC_DISTRIBUTED_HPP
