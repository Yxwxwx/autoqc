#ifndef AUTOQC_AO2MO_HPP
#define AUTOQC_AO2MO_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>

#include "ao2mo/distributed.hpp"
#include "ao2mo/fitting.hpp"  // IWYU pragma: export
#include "ao2mo/plan.hpp"     // IWYU pragma: export
#include "mol/mole_builder.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"

namespace autoqc {

// Synchronous Mole-resource entry. Source/output/IO allocations already made
// through this Mole are counted by its owner; declare only additional live
// controlled storage and external library capacity here. The callback must
// not retain workspace views, and coordinates local failures before
// collectives.
template <AO2MOScalar T, AO2MOScalar... C, class Work>
void WithAO2MOStreamWorkspace(
    const Mole& molecule, ExecutionContext& context, AO2MODataVersion source,
    const std::array<AOFrame, 4>& frames, const AO2MORequest<C...>& request,
    bool resident_half, std::size_t additional_controlled_bytes,
    std::size_t external_bytes, Work&& work, std::size_t tile = 32,
    std::size_t panel_columns = 16, std::size_t row_tile = 32) {
  const auto owner = molecule.ResourceOwner();
  std::optional<decltype(owner->ReserveExternalBytes(0))> reservation;
  std::size_t limit = 0;
  context.Validate([&] {
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto process = AcquireDefaultResources();
    const auto used = process->Limit() - process->AvailableBytes();
    const auto ceiling =
        std::min(molecule.MaxMemoryBytes(), context.MemoryLimit());
    ArrayRequire(used <= ceiling, ArrayErrorCode::kWorkspace);
    limit = std::min(owner->AvailableBytes(), ceiling - used);
    reservation.emplace(owner->ReserveExternalBytes(
        ArraySizeAdd(additional_controlled_bytes, external_bytes)));
  });
  AO2MOStreamWorkspace<T> workspace(
      context, source, frames, request, molecule.GetAllocator(), limit,
      additional_controlled_bytes, external_bytes, tile, panel_columns,
      row_tile, resident_half);
  CollectivePhase(context, [&] { work(workspace); });
}

template <LapackScalar T>
class SCFResult;

// Retain the shared SCF payload, not a solver or its mutable scratch. Include
// the chosen SCF method before constructing this adapter; kernels need no SCF.
template <AO2MOScalar T>
class AO2MOReference {
 public:
  explicit AO2MOReference(SCFResult<T> result, AO2MODataVersion version)
      : result_(std::move(result)), version_(version) {
    ArrayRequire(version.revision != 0, ArrayErrorCode::kLayout);
  }
  AO2MOSelection<T> Select(std::span<const std::size_t> columns,
                           std::size_t channel = 0) const& {
    const auto full = result_.Coefficients(channel);
    const auto rank = result_.Report().rank;
    ArrayRequire(rank <= full.shape()[1], ArrayErrorCode::kShape);
    const NDArray<const T, 2> valid(full.Storage(), {full.shape()[0], rank},
                                    {full.strides()[0], full.strides()[1]},
                                    full.Origin(), full.IsConjugated());
    AO2MOSelection<T> selection{result_.Frame(), version_, valid, columns,
                                channel};
    selection.Validate(result_.Frame());
    return selection;
  }
  AO2MOSelection<T> Select(std::span<const std::size_t>,
                           std::size_t = 0) const&& = delete;

  // Scalar GHF rows are alpha then beta in one shared MO family. Return
  // spatial-AO component views without duplicating or gathering coefficients.
  std::array<AO2MOSelection<T>, 2> SelectScalarSpin(
      std::span<const std::size_t> columns) const& {
    const auto frame =
        MakeAOFrame(result_.Molecule().View(), AoRepresentation::kSpherical);
    ArrayRequire(result_.Frame() == MakeAOFrame(result_.Molecule().View(),
                                                AoRepresentation::kSpherical,
                                                AOFrameLayout::kSpinStacked),
                 ArrayErrorCode::kLayout);
    const auto full = result_.Coefficients();
    const auto rank = result_.Report().rank;
    ArrayRequire(full.shape()[0] == ArrayMultiply(frame.dimension, 2) &&
                     rank <= full.shape()[1],
                 ArrayErrorCode::kShape);
    const auto valid = full.SliceAxis(1, NDArraySlice::Range(0, rank));
    const auto select = [&](std::size_t spin) {
      const auto first = ArrayMultiply(spin, frame.dimension);
      AO2MOSelection<T> component{
          frame, version_,
          valid.SliceAxis(0, NDArraySlice::Range(
                                 first, ArraySizeAdd(first, frame.dimension))),
          columns, spin};
      component.Validate(frame);
      return component;
    };
    return {select(0), select(1)};
  }
  std::array<AO2MOSelection<T>, 2> SelectScalarSpin(
      std::span<const std::size_t>) const&& = delete;

 private:
  SCFResult<T> result_;
  AO2MODataVersion version_;
};

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_HPP
