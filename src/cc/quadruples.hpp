#ifndef AUTOQC_CC_QUADRUPLES_HPP
#define AUTOQC_CC_QUADRUPLES_HPP

#include <type_traits>

#include "cc/ccsdtq.hpp"
#include "cc/distributed_quadruples.hpp"
#include "cc/hierarchy_orbital.hpp"
#include "cc/psa4.hpp"

namespace autoqc {

// Keep the large rank4 provider out of ordinary CCSD/CCSDT includes.
template <class T>
struct CCHierarchyProfile<4, T> {
  using Kernels = CanonicalCCSDTQTileProvider<T>;
  using DistributedKernels = CCDistributedQuadruplesTileProvider<T>;
  template <bool psa>
  using Workspace = std::conditional_t<
      psa, CCResidualWorkspace<Kernels, PSARank1, PSARank2, PSARank3, PSARank4>,
      CCResidualWorkspace<Kernels>>;
};

template <class Reference>
  requires requires(const Reference& reference) { CC<4>(reference); }
auto CCSDTQ(const Reference& reference) {
  return CC<4>(reference);
}

}  // namespace autoqc
#endif  // AUTOQC_CC_QUADRUPLES_HPP
