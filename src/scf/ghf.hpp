#ifndef AUTOQC_SCF_GHF_HPP
#define AUTOQC_SCF_GHF_HPP

#include <complex>
#include <cstddef>

#include "mol/mole.hpp"
#include "scf/driver.hpp"
#include "scf/reference.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Spatial real AO integrals; spin orbitals are ordered alpha, then beta.
// K retains both off-diagonal density blocks, even for a general response.
class GHF final : public SCFReferenceDriver<GHF, GhfWaveFunction, SpatialAo,
                                            std::complex<double>> {
 public:
  explicit GHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  // Mix generated spatial guesses; core/user/projected densities are preserved.
  GHF& WithInitialSpinMixing(double strength) {
    return SetInitialSpinMixing(strength);
  }
  using SpinMixingOrbitals = SCFSpinMixingOrbitals;
  using RealToComplexOrbitals = SCFRealToComplexOrbitals<true>;

  static constexpr std::size_t kIdentity = 2;

  template <class T>
  static NDArray<T, 2> Block(NDArray<T, 2> matrix, std::size_t row,
                             std::size_t column) {
    return SpinorBlock(matrix, row, column);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_GHF_HPP
