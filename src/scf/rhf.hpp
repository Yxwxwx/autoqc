#ifndef AUTOQC_SCF_RHF_HPP
#define AUTOQC_SCF_RHF_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include "scf/driver.hpp"

namespace autoqc {

class RHF final : public HartreeFock<RHF, double> {
 public:
  explicit RHF(const Mole& molecule) : HartreeFock(molecule) {}
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 0;
  RHF& WithSpin(int spin) {
    SetSpin(spin);
    return *this;
  }
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t spin) {
    ArrayRequire(spin == 0 && electrons >= 0 && electrons % 2 == 0,
                 ArrayErrorCode::kNumeric);
    return {SCFOccupation{static_cast<std::size_t>(electrons / 2), 0, 2}};
  }
  // RHF real spin-breaking chart: kappa_alpha=kappa, kappa_beta=-kappa.
  // delta_density is the occupation-2 chart variation; the total physical
  // density variation cancels. This is a Hessian response, not a trial Fock.
  static JKReport SpinBreakingResponseInto(
      JKWorkspace<double, double>& jk, const AOFrame& frame,
      NDArray<const double, 2> delta_density, NDArray<double, 2> response) {
    const std::array input{
        DensityView<double>{frame, delta_density, DensitySymmetry::kGeneral}};
    const std::array output{JKOutput<double>{{}, response}};
    auto report = GetJKInto(jk, input, output, false, true);
    CopyInto(response.AsConst(), response, -.5);
    return report;
  }
  // Borrows a prepared JK workspace for one synchronous response callback.
  class SpinBreakingResponse {
   public:
    SpinBreakingResponse(const AOFrame& frame, JKWorkspace<double, double>& jk)
        : frame_(frame), jk_(jk) {}
    void operator()(const AOFrame& actual, NDArray<const double, 3> density,
                    NDArray<double, 3> response) const {
      const auto n = frame_.dimension;
      const std::array shape{std::size_t{1}, n, n};
      ArrayRequire(actual == frame_ && !density.IsDistributed() &&
                       !response.IsDistributed(),
                   ArrayErrorCode::kLayout);
      ArrayRequire(std::ranges::equal(density.shape(), shape) &&
                       std::ranges::equal(response.shape(), shape),
                   ArrayErrorCode::kShape);
      ArrayRequire(response.IsContiguous(), ArrayErrorCode::kLayout);
      ArrayCheckOutput(response, density);
      SpinBreakingResponseInto(
          jk_, frame_, DensityBlock(density, 0),
          NDArray<double, 2>(
              response.Storage().subspan(response.Origin(), response.Size()),
              {n, n}));
    }
    void CoulombInto(NDArray<const double, 2> density,
                     NDArray<double, 2> output) const {
      const std::array input{
          DensityView<double>{frame_, density, DensitySymmetry::kGeneral}};
      const std::array result{JKOutput<double>{output, {}}};
      GetJKInto(jk_, input, result, true, false);
    }

   private:
    AOFrame frame_;
    JKWorkspace<double, double>& jk_;
  };
  template <LapackScalar T>
  static void FockInto(SCFStateView<T> state, NDArray<const T, 2> hcore,
                       std::span<const JKOutput<std::type_identity_t<T>>> jk,
                       std::span<std::type_identity_t<T>> effective) {
    auto fock = state.Fock(0);
    CopyInto(hcore, fock);
    CopyInto(jk[0].j, fock, T{1}, T{1});
    CopyInto(jk[0].k, fock, T{-.5}, T{1});
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }
};

struct SFX2C1ePolicy;

// A single complex spatial orbital set with occupation two, still restricted.
class ComplexRHF final : public HartreeFock<ComplexRHF, std::complex<double>> {
 public:
  explicit ComplexRHF(const Mole& molecule) : HartreeFock(molecule) {}
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 4;
  static auto Filling(std::int64_t electrons, std::int64_t spin) {
    return RHF::Filling(electrons, spin);
  }
  static void FockInto(SCFStateView<Scalar> state,
                       NDArray<const Scalar, 2> hcore,
                       std::span<const JKOutput<Scalar>> jk,
                       std::span<Scalar> effective) {
    RHF::FockInto(state, hcore, jk, effective);
  }
  template <class Build>
  static void OneBodyInto(Build&& build, const Mole& molecule,
                          NDArray<Scalar, 2> overlap, NDArray<Scalar, 2> hcore,
                          NDArray<Scalar, 2>) {
    const auto n = overlap.shape()[0], count = ArrayMultiply(n, n);
    auto values =
        GtoAllocate<double>(molecule.GetAllocator(), ArrayMultiply(3, count));
    const NDArray<double, 2> s(values.Span().first(count), {n, n});
    const NDArray<double, 2> h(values.Span().subspan(count, count), {n, n});
    build(s, h, NDArray<double, 2>(values.Span().subspan(2 * count), {n, n}));
    CopyInto(s, overlap);
    CopyInto(h, hcore);
  }
  template <class OneBody = NonrelativisticOneBody>
    requires(std::same_as<OneBody, NonrelativisticOneBody> ||
             std::derived_from<OneBody, SFX2C1ePolicy>)
  SCFResult<Scalar> EmbedReference(const RHF& source,
                                   const SCFResult<double>& reference,
                                   const OneBody& hamiltonian = {}) const {
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() == 1 && reference.Frame() == source.Frame() &&
            reference.Frame() == Frame() &&
            reference.Identity() == hamiltonian.Identity(source.Identity()) &&
            reference.Molecule().View().state_hash ==
                Molecule().View().state_hash,
        ArrayErrorCode::kLayout);
    return SCFResult<Scalar>(
        Molecule(), 1, Frame(), hamiltonian.Identity(Identity()),
        [&](const Mole&, auto overlap, auto hcore, auto state) {
          CopyInto(reference.Overlap(), overlap);
          CopyInto(reference.Hcore(), hcore);
          CopyInto(reference.Density(), state.Density(0));
          CopyInto(reference.Fock(), state.Fock(0));
          CopyInto(reference.Coefficients(), state.Coefficients(0));
          std::ranges::fill(state.occupations, 0.);
          std::ranges::fill(state.energies,
                            std::numeric_limits<double>::infinity());
          std::ranges::copy(reference.Occupations(), state.occupations.begin());
          std::ranges::copy(reference.Energies(), state.energies.begin());
          return reference.Report();
        });
  }
  struct RealToComplexOrbitals : SCFIndependentOrbitals {
    explicit RealToComplexOrbitals(const SCFResult<Scalar>& reference) {
      ArrayRequire(
          reference.Channels() == 1 &&
              reference.Frame().layout == AOFrameLayout::kNative &&
              reference.Frame().representation == AoRepresentation::kSpherical,
          ArrayErrorCode::kLayout);
      for (const auto& matrix :
           {reference.Coefficients(), reference.Density(), reference.Fock(),
            reference.Hcore(), reference.Overlap()})
        for (std::size_t i = 0; i < matrix.shape()[0]; ++i)
          for (std::size_t j = 0; j < matrix.shape()[1]; ++j)
            ArrayRequire(matrix.At({i, j}).imag() == 0,
                         ArrayErrorCode::kLayout);
      for (const auto occupation : reference.Occupations())
        ArrayRequire(occupation == 0 || occupation == 2,
                     ArrayErrorCode::kLayout);
    }
  };
};

}  // namespace autoqc
#endif
