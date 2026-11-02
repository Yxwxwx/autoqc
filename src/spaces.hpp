#ifndef AUTOQC_SPACES_HPP
#define AUTOQC_SPACES_HPP

#include <cmath>
#include <complex>
#include <concepts>

#include "hamiltonian.hpp"
#include "mol/mole.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class R>
struct AoRepresentationTraits {
  static constexpr bool kValid = false;
};
template <>
struct AoRepresentationTraits<SpatialAo> {
  static constexpr bool kValid = true;
  using IntegralScalar = double;
  static constexpr auto kRepresentation = AoRepresentation::kSpherical;
  static constexpr auto kLayout = AOFrameLayout::kNative;
};
template <>
struct AoRepresentationTraits<Spinor2C> {
  static constexpr bool kValid = true;
  using IntegralScalar = std::complex<double>;
  static constexpr auto kRepresentation = AoRepresentation::kSpinor;
  static constexpr auto kLayout = AOFrameLayout::kNative;
};
template <>
struct AoRepresentationTraits<Rkb4C> : AoRepresentationTraits<Spinor2C> {
  static constexpr auto kLayout = AOFrameLayout::kRkb;
};

// An immutable scientific frame value; no matrix ownership or runtime lease.
// Construction checks representation/layout only. Validate(mol) checks source
// identity; neither operation certifies a metric, Hamiltonian or symmetry.
template <MatterSpecies Species, class R, class T>
  requires AoRepresentationTraits<R>::kValid &&
           (std::same_as<T, double> || std::same_as<T, std::complex<double>>) &&
           (std::same_as<R, SpatialAo> || std::same_as<T, std::complex<double>>)
class AoSpace {
 public:
  explicit AoSpace(AOFrame frame) : frame_(frame) {
    ArrayRequire(std::isfinite(frame.small_component_scale) &&
                     frame.small_component_scale > 0,
                 ArrayErrorCode::kLayout);
    if constexpr (std::same_as<R, SpatialAo>) {
      ArrayRequire(frame.representation <= AoRepresentation::kSpherical &&
                       (frame.layout == AOFrameLayout::kNative ||
                        (frame.layout == AOFrameLayout::kSpinStacked &&
                         frame.representation == AoRepresentation::kSpherical &&
                         frame.dimension % 2 == 0)) &&
                       frame.small_component_scale == 1,
                   ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(
          frame.representation == AoRepresentation::kSpinor &&
              frame.layout == AoRepresentationTraits<R>::kLayout &&
              frame.dimension % (std::same_as<R, Rkb4C> ? 4 : 2) == 0 &&
              (std::same_as<R, Rkb4C> || frame.small_component_scale == 1),
          ArrayErrorCode::kLayout);
    }
  }
  static AoSpace FromMolecule(MoleView molecule,
                              AoRepresentation representation =
                                  AoRepresentationTraits<R>::kRepresentation,
                              double small_component_scale = 1) {
    return AoSpace(MakeAOFrame(molecule, representation,
                               AoRepresentationTraits<R>::kLayout,
                               small_component_scale));
  }
  AOFrame Frame() const {
    return frame_;
  }
  void Validate(MoleView molecule) const {
    ArrayRequire(
        frame_ == MakeAOFrame(molecule, frame_.representation, frame_.layout,
                              frame_.small_component_scale),
        ArrayErrorCode::kLayout);
  }

 private:
  AOFrame frame_;
};

template <class S>
struct SpaceTraits {
  static constexpr bool kValid = false;
};
template <class S, class R, class T>
struct SpaceTraits<AoSpace<S, R, T>> {
  static constexpr bool kValid = true;
  using Species = S;
  using Representation = R;
  using Scalar = T;
};

template <class W, class Space>
consteval bool LocalSectorCompatible() {
  if constexpr (!requires {
                  requires ReferenceTraits<W>::kValid &&
                               SpaceTraits<Space>::kValid;
                  requires std::same_as<typename ReferenceTraits<W>::Species,
                                        typename SpaceTraits<Space>::Species>;
                }) {
    return false;
  } else {
    using C = typename ReferenceTraits<W>::Constraint;
    using R = typename SpaceTraits<Space>::Representation;
    using T = typename SpaceTraits<Space>::Scalar;
    if constexpr (std::same_as<C, GeneralSpinor>) {
      return std::same_as<T, std::complex<double>>;
    } else if constexpr (std::same_as<C, KramersPaired>) {
      return !std::same_as<R, SpatialAo>;
    } else {
      return std::same_as<R, SpatialAo>;
    }
  }
}

}  // namespace autoqc
#endif  // AUTOQC_SPACES_HPP
