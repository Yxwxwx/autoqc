#ifndef AUTOQC_SCF_X2CHF_HPP
#define AUTOQC_SCF_X2CHF_HPP

#include <complex>
#include <cstddef>
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/smh.hpp"
#include "scf/x2camf.hpp"
#include "utils/allocator.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Unrestricted native 2C spinors; occupations are not Kramers paired.
class X2CHF final : public SCFReferenceDriver<X2CHF, GhfWaveFunction, Spinor2C,
                                              std::complex<double>> {
 public:
  static constexpr std::size_t kIdentity = 6;
  explicit X2CHF(const Mole& molecule) : SCFReferenceDriver(molecule) {}
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-unrestricted-native-2c-hf-v1");
    for (auto byte : Molecule().View().state_hash) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  template <class OneBody = X2CAMF<>>
  SCFResult<Scalar> Run(const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian);
  }
  template <class OneBody = X2CAMF<>>
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options = {},
                               const OneBody& hamiltonian = {},
                               std::size_t start_cycle = 3) const {
    CheckHamiltonian(hamiltonian);
    return HartreeFock::RunWithSMH(options, hamiltonian, start_cycle);
  }
  template <class Optimizer, class OneBody = X2CAMF<>,
            class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t>
  SCFResult<Scalar> RunWithOptimizer(
      const Optimizer& optimizer, const OneBody& hamiltonian = {},
      const Prepare& prepare = nullptr,
      WeightOptimizer&& weights = nullptr) const {
    CheckHamiltonian(hamiltonian);
    return HartreeFock::RunWithOptimizer(
        optimizer, hamiltonian, prepare,
        std::forward<WeightOptimizer>(weights));
  }
  template <class Prepare, class OneBody = X2CAMF<>>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare,
                              const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, prepare);
  }
  template <class WeightOptimizer, class OneBody = X2CAMF<>>
  SCFResult<Scalar> RunWithMixingOptimizer(
      WeightOptimizer& weights, const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, nullptr, weights);
  }
  template <class Restart, class OneBody = X2CAMF<>>
  X2CHF& WithRestart(const Restart& restart, const OneBody& hamiltonian = {}) {
    CheckHamiltonian(hamiltonian);
    return HartreeFock::WithRestart(restart, hamiltonian);
  }
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class Consume, class OneBody = X2CAMF<>>
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const OneBody& hamiltonian = {}) const {
    static_assert(channel == SCFStabilityChannel::kInternal);
    CheckHamiltonian(hamiltonian);
    return HartreeFock::template WithResponse<channel>(
        reference, std::forward<Consume>(consume), byte_limit, hamiltonian);
  }

 private:
  template <class OneBody>
  void CheckHamiltonian(const OneBody& hamiltonian) const {
    ArrayRequire(hamiltonian.MakeFrame(Molecule().View()) == Frame(),
                 ArrayErrorCode::kLayout);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CHF_HPP
