#ifndef AUTOQC_SCF_GHF_HPP
#define AUTOQC_SCF_GHF_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "scf/driver.hpp"

namespace autoqc {

struct SFX2C1ePolicy;

// Spatial real AO integrals; spin orbitals are ordered alpha, then beta.
// K retains both off-diagonal density blocks, even for a general response.
class GHF final : public HartreeFock<GHF, std::complex<double>> {
 public:
  explicit GHF(const Mole& molecule) : HartreeFock(molecule) {}
  // Mix generated spatial guesses; core/user/projected densities are preserved.
  GHF& WithInitialSpinMixing(double strength) {
    ArrayRequire(std::isfinite(strength) && strength >= 0 && strength <= 1,
                 ArrayErrorCode::kNumeric);
    initial_spin_mixing_ = strength;
    return *this;
  }
  // Same determinant in a larger variational space; no SCF iteration or JK.
  template <class Method, class OneBody = NonrelativisticOneBody>
    requires(std::same_as<Method, UHF> &&
             (std::same_as<OneBody, NonrelativisticOneBody> ||
              std::derived_from<OneBody, SFX2C1ePolicy>))
  SCFResult<Scalar> EmbedReference(const Method& source,
                                   const SCFResult<double>& reference,
                                   const OneBody& hamiltonian = {}) const {
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() == 2 && reference.Frame() == source.Frame() &&
            reference.Identity() == hamiltonian.Identity(source.Identity()) &&
            reference.Molecule().View().state_hash ==
                Molecule().View().state_hash,
        ArrayErrorCode::kLayout);
    const auto n = reference.Frame().dimension;
    const auto rank = reference.Report().rank;
    ArrayRequire(rank <= n && Frame().dimension == ArrayMultiply(2, n),
                 ArrayErrorCode::kShape);
    return SCFResult<Scalar>(
        Molecule(), 1, Frame(), hamiltonian.Identity(Identity()),
        [&](const Mole&, auto overlap, auto hcore, auto state) {
          FillInto(overlap, Scalar{});
          FillInto(hcore, Scalar{});
          FillInto(state.Density(0), Scalar{});
          FillInto(state.Fock(0), Scalar{});
          FillInto(state.Coefficients(0), Scalar{});
          std::ranges::fill(state.occupations, 0.);
          std::ranges::fill(state.energies,
                            std::numeric_limits<double>::infinity());
          for (std::size_t spin = 0; spin < 2; ++spin) {
            CopyInto(reference.Overlap(), SpinorBlock(overlap, spin, spin));
            CopyInto(reference.Hcore(), SpinorBlock(hcore, spin, spin));
            CopyInto(reference.Density(spin),
                     SpinorBlock(state.Density(0), spin, spin));
            CopyInto(reference.Fock(spin),
                     SpinorBlock(state.Fock(0), spin, spin));
            // Interleave retained columns so removed metric directions stay
            // last.
            for (std::size_t j = 0; j < rank; ++j) {
              const auto column = 2 * j + spin;
              state.occupations[column] = reference.Occupations(spin)[j];
              state.energies[column] = reference.Energies(spin)[j];
              for (std::size_t i = 0; i < n; ++i)
                state.Coefficients(0).At({spin * n + i, column}) =
                    reference.Coefficients(spin).At({i, j});
            }
          }
          auto report = reference.Report();
          report.rank = ArrayMultiply(2, rank);
          return report;
        });
  }

  // Labels are proven by the exact spin support of interleaved columns.
  struct SpinMixingOrbitals : SCFIndependentOrbitals {
    explicit SpinMixingOrbitals(const SCFResult<Scalar>& reference) {
      const auto n = reference.Frame().dimension;
      ArrayRequire(reference.Channels() == 1 && n % 2 == 0 &&
                       reference.Report().rank % 2 == 0 &&
                       reference.Frame().layout == AOFrameLayout::kSpinStacked,
                   ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          if (j < reference.Report().rank && i / (n / 2) != j % 2)
            ArrayRequire(reference.Coefficients().At({i, j}) == Scalar{},
                         ArrayErrorCode::kLayout);
          if (i / (n / 2) != j / (n / 2))
            ArrayRequire(reference.Density().At({i, j}) == Scalar{} &&
                             reference.Fock().At({i, j}) == Scalar{},
                         ArrayErrorCode::kLayout);
        }
    }
    static bool SOSCFPair(std::size_t, std::size_t p, std::size_t q) {
      return p % 2 != q % 2;
    }
  };

  struct RealToComplexOrbitals : SpinMixingOrbitals {
    explicit RealToComplexOrbitals(const SCFResult<Scalar>& reference)
        : SpinMixingOrbitals(reference) {
      for (const auto& matrix :
           {reference.Coefficients(), reference.Density(), reference.Fock(),
            reference.Hcore(), reference.Overlap()})
        for (std::size_t i = 0; i < matrix.shape()[0]; ++i)
          for (std::size_t j = 0; j < matrix.shape()[1]; ++j)
            ArrayRequire(matrix.At({i, j}).imag() == 0,
                         ArrayErrorCode::kLayout);
    }
    static bool SOSCFPair(std::size_t, std::size_t p, std::size_t q) {
      return p % 2 == q % 2;
    }
  };

  static constexpr std::size_t kChannels = 1, kJKChannels = 4, kIdentity = 2;
  static AOFrame MakeFrame(MoleView molecule) {
    return MakeAOFrame(molecule, AoRepresentation::kSpherical,
                       AOFrameLayout::kSpinStacked);
  }
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t) {
    ArrayRequire(electrons >= 0, ArrayErrorCode::kNumeric);
    return {SCFOccupation{static_cast<std::size_t>(electrons), 0, 1}};
  }
  static NDArray<Scalar, 2> DensityBlock(SCFStateView<Scalar> state,
                                         std::size_t channel) {
    return SpinorBlock(state.Density(0), channel / 2, channel % 2);
  }
  static NDArray<const Scalar, 2> DensityBlock(NDArray<const Scalar, 3> density,
                                               std::size_t channel) {
    return SpinorBlock(HartreeFock::DensityBlock(density, 0), channel / 2,
                       channel % 2);
  }
  template <class Build>
  static void OneBodyInto(Build&& build, const Mole& molecule,
                          NDArray<Scalar, 2> overlap, NDArray<Scalar, 2> hcore,
                          NDArray<Scalar, 2>) {
    const auto m = overlap.shape()[0] / 2, count = ArrayMultiply(m, m);
    auto values =
        GtoAllocate<double>(molecule.GetAllocator(), ArrayMultiply(3, count));
    NDArray<double, 2> s(values.Span().first(count), {m, m});
    NDArray<double, 2> h(values.Span().subspan(count, count), {m, m});
    build(s, h, NDArray<double, 2>(values.Span().subspan(2 * count), {m, m}));
    std::ranges::fill(overlap.Storage(), Scalar{});
    std::ranges::fill(hcore.Storage(), Scalar{});
    for (std::size_t spin = 0; spin < 2; ++spin) {
      CopyInto(s, SpinorBlock(overlap, spin, spin));
      CopyInto(h, SpinorBlock(hcore, spin, spin));
    }
  }

  template <class T>
  static NDArray<T, 2> Block(NDArray<T, 2> matrix, std::size_t row,
                             std::size_t column) {
    return SpinorBlock(matrix, row, column);
  }

  static void FockInto(SCFStateView<Scalar> state,
                       NDArray<const Scalar, 2> hcore,
                       std::span<const JKOutput<Scalar>> jk,
                       std::span<Scalar> effective) {
    for (std::size_t a = 0; a < 2; ++a) {
      for (std::size_t b = 0; b < 2; ++b) {
        auto fock = SpinorBlock(state.Fock(0), a, b);
        CopyInto(SpinorBlock(hcore, a, b), fock);
        if (a == b) {
          CopyInto(jk[0].j, fock, Scalar{1}, Scalar{1});
          CopyInto(jk[3].j, fock, Scalar{1}, Scalar{1});
        }
        CopyInto(jk[2 * a + b].k, fock, Scalar{-1}, Scalar{1});
      }
    }
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }

 private:
  friend class HartreeFock<GHF, std::complex<double>>;
  // Built-in spatial guesses only; off-diagonal spin blocks do not contribute
  // to Tr(D*S). A physical determinant is formed after the first Fock.
  void MixInitialGuess(SCFStateView<Scalar> state) const {
    const auto half = state.frame.dimension / 2;
    auto density = state.Density(0);
    for (std::size_t i = 0; i < half; ++i) {
      const auto value = initial_spin_mixing_ * density.At({i, i});
      density.At({i, i + half}) = value;
      density.At({i + half, i}) = std::conj(value);
    }
  }
  double initial_spin_mixing_ = .05;
};

}  // namespace autoqc
#endif
