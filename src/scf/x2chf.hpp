#ifndef AUTOQC_SCF_X2CHF_HPP
#define AUTOQC_SCF_X2CHF_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "scf/driver.hpp"
#include "scf/x2camf.hpp"

namespace autoqc {

// Unrestricted native 2C spinors; occupations are not Kramers paired.
class X2CHF final : public HartreeFock<X2CHF, std::complex<double>> {
 public:
  using IntegralScalar = std::complex<double>;
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 6;
  explicit X2CHF(const Mole& molecule) : HartreeFock(molecule) {}
  static AOFrame MakeFrame(MoleView molecule) {
    return MakeAOFrame(molecule, AoRepresentation::kSpinor);
  }
  static AOFrame IntegralFrame(MoleView molecule) {
    return MakeFrame(molecule);
  }
  static constexpr GtoSymmetry IntegralStorage() {
    return GtoSymmetry::kS1;
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-unrestricted-native-2c-hf-v1");
    for (auto byte : Molecule().View().state_hash) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t) {
    ArrayRequire(electrons >= 0, ArrayErrorCode::kNumeric);
    return {SCFOccupation{static_cast<std::size_t>(electrons), 0, 1}};
  }
  template <class OneBody>
  AtomicPreparationReport PrepareOneBody(const Mole& owned, GtoRequest request,
                                         const OneBody& hamiltonian,
                                         NDArray<Scalar, 2> overlap,
                                         NDArray<Scalar, 2> hcore,
                                         NDArray<Scalar, 2> scratch,
                                         ExecutionContext& context) const {
    return HartreeFock::CollectPreparation([&] {
      return hamiltonian.Into(owned.View(), request, overlap, hcore, scratch,
                              owned.GetAllocator(), context,
                              owned.MaxMemoryBytes());
    });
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
