#ifndef AUTOQC_WAVEFUNCTION_HPP
#define AUTOQC_WAVEFUNCTION_HPP

#include <concepts>
#include <tuple>

#include "hamiltonian.hpp"

namespace autoqc {

struct SlaterDeterminant {};
struct ClosedShell {};
struct CollinearUnrestricted {};
struct HighSpinRohf {};
struct GeneralSpinor {};
struct KramersPaired {};
struct SpinPolarized {};
struct SpatialAo {};
struct Spinor2C {};
struct Rkb4C {};

struct SpatialDeterminantBasis {};
struct SpinOrbitalDeterminantBasis {};
struct SpinorDeterminantBasis {};
struct SpinAdaptedCSFBasis {};
struct DoubleGroupCSFBasis {};
struct NoOccupationRestriction {};
template <class Basis>
struct FullCI {};

// Scientific descriptors own neither orbital coefficients nor solver state.
template <class Species, class Ansatz, class Constraint>
struct WaveFunction {};
template <class Constraint>
struct DeterminantClosure {};
template <class W>
struct ReferenceTraits {
  static constexpr bool kValid = false;
};
template <MatterSpecies S, class C>
  requires(std::same_as<C, ClosedShell> ||
           std::same_as<C, CollinearUnrestricted> ||
           std::same_as<C, HighSpinRohf> || std::same_as<C, GeneralSpinor> ||
           std::same_as<C, KramersPaired> || std::same_as<C, SpinPolarized>) &&
          (std::same_as<S, ElectronSpecies> || std::same_as<C, SpinPolarized>)
struct ReferenceTraits<WaveFunction<S, SlaterDeterminant, C>> {
  static constexpr bool kValid = true;
  using Species = S;
  using Constraint = C;
  using Closure = DeterminantClosure<C>;
  using Sectors = std::tuple<WaveFunction<S, SlaterDeterminant, C>>;
};
template <class... W>
struct ProductReference {};
template <class Sectors>
struct ProductReferenceTraits;
template <class... W>
struct ProductReferenceTraits<std::tuple<W...>> {
  static constexpr bool kValid =
      (ReferenceTraits<W>::kValid && ...) &&
      kDistinctSpecies<typename ReferenceTraits<W>::Species...>;
  using Species = std::tuple<typename ReferenceTraits<W>::Species...>;
  using Closure = std::tuple<typename ReferenceTraits<W>::Closure...>;
  using Sectors = std::tuple<W...>;
};
template <class... W>
  requires(sizeof...(W) > 0 && (ReferenceTraits<W>::kValid && ...))
struct ReferenceTraits<ProductReference<W...>>
    : ProductReferenceTraits<decltype(std::tuple_cat(
          std::declval<typename ReferenceTraits<W>::Sectors>()...))> {};
using RhfWaveFunction =
    WaveFunction<ElectronSpecies, SlaterDeterminant, ClosedShell>;
using UhfWaveFunction =
    WaveFunction<ElectronSpecies, SlaterDeterminant, CollinearUnrestricted>;
using RohfWaveFunction =
    WaveFunction<ElectronSpecies, SlaterDeterminant, HighSpinRohf>;
using GhfWaveFunction =
    WaveFunction<ElectronSpecies, SlaterDeterminant, GeneralSpinor>;
using KrWaveFunction =
    WaveFunction<ElectronSpecies, SlaterDeterminant, KramersPaired>;
using SpatialFCI =
    WaveFunction<ElectronSpecies, FullCI<SpatialDeterminantBasis>,
                 NoOccupationRestriction>;
using SpinCSFFCI = WaveFunction<ElectronSpecies, FullCI<SpinAdaptedCSFBasis>,
                                NoOccupationRestriction>;
using SpinOrbitalFCI =
    WaveFunction<ElectronSpecies, FullCI<SpinOrbitalDeterminantBasis>,
                 NoOccupationRestriction>;
using SpinorFCI = WaveFunction<ElectronSpecies, FullCI<SpinorDeterminantBasis>,
                               NoOccupationRestriction>;

}  // namespace autoqc
#endif  // AUTOQC_WAVEFUNCTION_HPP
