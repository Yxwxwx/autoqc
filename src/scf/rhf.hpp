#ifndef AUTOQC_SCF_RHF_HPP
#define AUTOQC_SCF_RHF_HPP

#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "mol/mole.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/reference.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

class RHF final
    : public SCFReferenceDriver<RHF, RhfWaveFunction, SpatialAo, double> {
 public:
  explicit RHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  static constexpr std::size_t kIdentity = 0;
  RHF& WithSpin(int spin) {
    return SetReferenceSpin(spin);
  }
  using SpinBreakingResponse = SCFClosedShellSpinResponse;
  static JKReport SpinBreakingResponseInto(
      JKWorkspace<double, double>& jk, const AOFrame& frame,
      NDArray<const double, 2> delta_density, NDArray<double, 2> response) {
    return SCFClosedShellSpinResponseInto(jk, frame, delta_density, response);
  }
  template <LapackScalar T>
  static void FockInto(SCFStateView<T> state, NDArray<const T, 2> hcore,
                       std::span<const JKOutput<std::type_identity_t<T>>> jk,
                       std::span<std::type_identity_t<T>> effective) {
    SCFReferenceBinding<WaveFunctionType, CoulombRepresentation>::FockInto(
        state, hcore, jk, effective);
  }
};

// A single complex spatial orbital set with occupation two, still restricted.
class ComplexRHF final
    : public SCFReferenceDriver<ComplexRHF, RhfWaveFunction, SpatialAo,
                                std::complex<double>> {
 public:
  explicit ComplexRHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  static constexpr std::size_t kIdentity = 4;
  using HartreeFock::EmbedReference;
  template <class OneBody = NonrelativisticOneBody>
    requires(SCFSpatialReferenceModel<SCFSourceModelType<OneBody>> &&
             SCFSpatialReferenceModel<SCFTargetModelType<OneBody>>)
  SCFResult<Scalar> EmbedReference(const RHF& source,
                                   const SCFResult<double>& reference,
                                   const OneBody& hamiltonian = {}) const {
    return HartreeFock::template EmbedReference<RHF, OneBody>(source, reference,
                                                              hamiltonian);
  }
  using RealToComplexOrbitals = SCFRealToComplexOrbitals<false>;
};

#if defined(AUTOQC_PRECOMPILED_SCF)
// Only the default Hamiltonian is precompiled; custom models stay templates.
extern template SCFResult<double> HartreeFock<RHF, double>::Run<
    NonrelativisticOneBody>(const NonrelativisticOneBody&) const;
extern template SCFResult<double>
HartreeFock<RHF, double>::Run<NonrelativisticOneBody>(
    ExecutionContext&, const NonrelativisticOneBody&) const;
#endif

}  // namespace autoqc
#endif  // AUTOQC_SCF_RHF_HPP
