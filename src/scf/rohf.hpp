#ifndef AUTOQC_SCF_ROHF_HPP
#define AUTOQC_SCF_ROHF_HPP

#include <cstddef>

#include "mol/mole_builder.hpp"
#include "scf/driver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

class ROHF final
    : public SCFReferenceDriver<ROHF, RohfWaveFunction, SpatialAo, double> {
 public:
  explicit ROHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  static constexpr std::size_t kIdentity = 3;
  ROHF& WithSpin(int spin) {
    return SetReferenceSpin(spin);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_ROHF_HPP
