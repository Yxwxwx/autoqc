#ifndef AUTOQC_WICK_INTEGRALS_HPP
#define AUTOQC_WICK_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>

#include "mol/gto.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// Preparation only. The continuation consumes a borrowed spatial S1 source
// synchronously; it must not retain it. No spin-stacked AO tensor is built.
// Return the known external payload reservation and unbounded-capacity flag.
template <LapackScalar T, class Consume>
std::pair<std::size_t, bool> WithCorrelatedAOERI(
    const SCFResult<T>& reference, GtoBackend backend,
    const ExecutionPolicy& execution, Allocator allocator,
    std::size_t byte_limit, Consume&& consume) {
  const auto& molecule = reference.Molecule();
  const auto owner = molecule.ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
  const auto frame =
      MakeAOFrame(molecule.View(), reference.Frame().representation);
  ArrayRequire(frame.representation <= AoRepresentation::kSpherical,
               ArrayErrorCode::kLayout);
  const auto n = frame.dimension, count = ArrayProduct(std::array{n, n, n, n});
  ArrayRequire(ArrayMultiply(count, sizeof(double)) <= byte_limit,
               ArrayErrorCode::kWorkspace);
  auto values = GtoAllocate<double>(allocator, count);
  NDArray<double, 4> source(values.Span(), {n, n, n, n});
  Runtime runtime(false);
  // Integral engines have no inner-BLAS phase; retain that policy for the
  // subsequent transformations, but prepare their AO source serially.
  auto integral_execution = execution;
  if (integral_execution.mode == ExecutionMode::kInnerBlas) {
    integral_execution.mode = ExecutionMode::kSerial;
  }
  ExecutionContext context(runtime, integral_execution);
  std::size_t external_bytes = 0;
  bool unbounded = false;
  {
    GtoRequest request(backend, GtoOperator::kCoulomb, frame.representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1, allocator,
                       std::min(byte_limit, owner->AvailableBytes()));
    const auto external = plan.ExternalMemory();
    const auto workers = execution.mode == ExecutionMode::kOuterParallel
                             ? as<std::size_t>(execution.max_threads)
                             : 1UZ;
    external_bytes =
        ArrayMultiply(workers, ArraySizeAdd(external.packing_payload_bytes,
                                            external.batch_payload_bytes));
    unbounded = external.unbounded_internal;
    auto reservation = owner->ReserveExternalBytes(external_bytes);
    plan.Into(molecule.View(), source.AsDynamic(), allocator, context);
  }
  const auto readonly = source.AsConst();
  static_assert(std::is_void_v<
                    std::invoke_result_t<Consume, decltype(readonly), AOFrame>>,
                "Only owned method data may survive the AO continuation");
  std::forward<Consume>(consume)(readonly, frame);
  context.Close();
  runtime.Shutdown();
  return {external_bytes, unbounded};
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_INTEGRALS_HPP
