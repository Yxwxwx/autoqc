#ifndef AUTOQC_SCF_UHF_HPP
#define AUTOQC_SCF_UHF_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <utility>

#include "scf/driver.hpp"

namespace autoqc {

struct SFX2C1ePolicy;

class UHF final : public HartreeFock<UHF, double> {
 public:
  explicit UHF(const Mole& molecule) : HartreeFock(molecule) {}
  // Opposite frontier rotations break spin symmetry in generated Sz=0 guesses.
  UHF& WithInitialSpinMixing(double angle = std::numbers::pi / 4) {
    ArrayRequire(
        std::isfinite(angle) && angle >= 0 && angle <= std::numbers::pi / 4,
        ArrayErrorCode::kNumeric);
    ArrayRequire(angle == 0 || spin_ == 0, ArrayErrorCode::kLayout);
    initial_spin_mixing_ = angle;
    return *this;
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<double> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<double, 2> scratch,
                      Diagonalize&& diagonalize) const {
    const bool mix =
        initial && initial_spin_mixing_ != 0 && initial_density_.Size() == 0;
    if (mix) {
      ArrayRequire(state.channels == 2 && filling.size() == 2 &&
                       rank <= state.frame.dimension &&
                       filling[0].count == filling[1].count &&
                       filling[0].count <= rank && filling[0].first == 0 &&
                       filling[1].first == 0 && filling[0].weight == 1 &&
                       filling[1].weight == 1,
                   ArrayErrorCode::kLayout);
    }
    SCFIndependentOrbitals::UpdateOrbitals(
        state, filling, rank, initial, scratch,
        std::forward<Diagonalize>(diagonalize));
    if (!mix || filling[0].count == 0 || filling[0].count == rank) {
      return;
    }
    const auto occupied = filling[0].count - 1, unoccupied = filling[0].count;
    const double cosine = std::cos(initial_spin_mixing_),
                 sine = std::sin(initial_spin_mixing_);
    for (std::size_t h = 0; h < 2; ++h) {
      const auto coefficients = state.Coefficients(h);
      const double signed_sine = h == 0 ? sine : -sine;
      for (std::size_t i = 0; i < state.frame.dimension; ++i) {
        const double homo = coefficients.At({i, occupied}),
                     lumo = coefficients.At({i, unoccupied});
        coefficients.At({i, occupied}) = cosine * homo + signed_sine * lumo;
        coefficients.At({i, unoccupied}) = -signed_sine * homo + cosine * lumo;
      }
    }
  }
  // Release common spatial orbitals without changing the determinant.
  template <class Method, class OneBody = NonrelativisticOneBody>
    requires(std::same_as<Method, ROHF> &&
             (std::same_as<OneBody, NonrelativisticOneBody> ||
              std::derived_from<OneBody, SFX2C1ePolicy>))
  SCFResult<double> EmbedReference(const Method& source,
                                   const SCFResult<double>& reference,
                                   const OneBody& hamiltonian = {}) const {
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() == 2 && reference.Frame() == source.Frame() &&
            reference.Frame() == Frame() &&
            reference.Identity() == hamiltonian.Identity(source.Identity()) &&
            reference.Molecule().View().state_hash ==
                Molecule().View().state_hash,
        ArrayErrorCode::kLayout);
    const auto filling = Filling(Molecule().View().electrons, spin_);
    for (std::size_t h = 0; h < 2; ++h) {
      double count = 0;
      for (double value : reference.Occupations(h))
        count += value;
      ArrayRequire(count == static_cast<double>(filling[h].count),
                   ArrayErrorCode::kLayout);
    }
    return SCFResult<double>(
        Molecule(), 2, Frame(), hamiltonian.Identity(Identity()),
        [&](const Mole&, auto overlap, auto hcore, auto state) {
          CopyInto(reference.Overlap(), overlap);
          CopyInto(reference.Hcore(), hcore);
          std::ranges::fill(state.occupations, 0.);
          std::ranges::fill(state.energies,
                            std::numeric_limits<double>::infinity());
          for (std::size_t h = 0; h < 2; ++h) {
            CopyInto(reference.Density(h), state.Density(h));
            CopyInto(reference.Fock(h), state.Fock(h));
            CopyInto(reference.Coefficients(h), state.Coefficients(h));
            std::ranges::copy(
                reference.Occupations(h),
                state.occupations.begin() + h * Frame().dimension);
            std::ranges::copy(reference.Energies(h),
                              state.energies.begin() + h * Frame().dimension);
          }
          return reference.Report();
        });
  }
  static constexpr std::size_t kChannels = 2, kJKChannels = 2, kIdentity = 1;
  UHF& WithSpin(int spin) {
    ArrayRequire(spin == 0 || initial_spin_mixing_ == 0,
                 ArrayErrorCode::kLayout);
    SetSpin(spin);
    return *this;
  }

 private:
  double initial_spin_mixing_ = 0;
};

}  // namespace autoqc
#endif
