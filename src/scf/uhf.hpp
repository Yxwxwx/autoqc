#ifndef AUTOQC_SCF_UHF_HPP
#define AUTOQC_SCF_UHF_HPP

#include <cstddef>
#include <numbers>
#include <span>
#include <utility>

#include "mol/mole.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

class UHF final
    : public SCFReferenceDriver<UHF, UhfWaveFunction, SpatialAo, double> {
 public:
  explicit UHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  // Opposite frontier rotations break spin symmetry in generated Sz=0 guesses.
  UHF& WithInitialSpinMixing(double angle = std::numbers::pi / 4) {
    return SetInitialSpinMixing(angle);
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<double> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<double, 2> scratch,
                      Diagonalize&& diagonalize) const {
    ReferenceOrbitals().UpdateOrbitals(state, filling, rank, initial, scratch,
                                       std::forward<Diagonalize>(diagonalize));
  }
  static constexpr std::size_t kIdentity = 1;
  UHF& WithSpin(int spin) {
    return SetReferenceSpin(spin);
  }
};

#if defined(AUTOQC_PRECOMPILED_SCF)
// Only the default Hamiltonian is precompiled; custom models stay templates.
extern template SCFResult<double> HartreeFock<UHF, double>::Run<
    NonrelativisticOneBody>(const NonrelativisticOneBody&) const;
extern template SCFResult<double>
HartreeFock<UHF, double>::Run<NonrelativisticOneBody>(
    ExecutionContext&, const NonrelativisticOneBody&) const;
#endif

}  // namespace autoqc
#endif  // AUTOQC_SCF_UHF_HPP
