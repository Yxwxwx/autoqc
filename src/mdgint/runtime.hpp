#ifndef AUTOQC_MDGINT_SRC_RUNTIME_HPP
#define AUTOQC_MDGINT_SRC_RUNTIME_HPP

#include <complex>
#include <type_traits>
#include <vector>

#include "mdgint.hpp"

namespace mdgint {

template <typename T>
struct IntegralKernels {
  std::vector<T> (*one)(Operator, const Shell&, const Shell&,
                        const std::vector<Nucleus>&, Accuracy);
  std::vector<T> (*two)(Operator, const Shell&, const Shell&, const Shell&,
                        const Shell&, Accuracy);
  std::vector<T> (*batch)(Operator, const ShellBatch&, Accuracy);
};
struct IntegralKernelTable {
  IntegralKernels<double> cartesian, spherical;
  IntegralKernels<std::complex<double>> spinor;
};
static_assert(std::is_standard_layout_v<IntegralKernelTable> &&
              std::is_trivially_copyable_v<IntegralKernelTable>);

}  // namespace mdgint
#endif
