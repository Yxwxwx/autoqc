#ifndef AUTOQC_HAMILTONIAN_HPP
#define AUTOQC_HAMILTONIAN_HPP

#include <concepts>
#include <cstdint>
#include <tuple>
#include <utility>

namespace autoqc {

struct ElectronSpecies {};
struct ProtonSpecies {};
template <class S>
concept MatterSpecies =
    std::same_as<S, ElectronSpecies> || std::same_as<S, ProtonSpecies>;

template <class... S>
inline constexpr bool kDistinctSpecies = true;
template <class S, class... Rest>
inline constexpr bool kDistinctSpecies<S, Rest...> =
    ((!std::same_as<S, Rest>) && ...) && kDistinctSpecies<Rest...>;

struct NonrelativisticModel {};
struct DiracModelOptions {
  double light_speed = 137.03599967994;
};
template <DiracModelOptions options = DiracModelOptions{}>
struct DiracModel {
  static constexpr auto kOptions = options;
};
template <class Species, class Model>
struct OneBody {
  double scale = 1;
  [[no_unique_address]] Model model{};
};
struct ScalarEnergy {
  double value = 0;
};
struct ClampedNucleiEnergy {};

// Complete coefficient of positive 1/r; exchange follows from the reference
// closure, not an independently enabled physical exchange interaction.
enum class CoulombApproximation : std::uint8_t { kFull, kOmitSSSS };
template <class Species,
          CoulombApproximation approximation = CoulombApproximation::kFull>
struct SameSpeciesCoulomb {
  double scale = 1;
};
template <class S, class T>
struct CrossSpeciesCoulomb {
  double scale = 1;
};
// Complete magnetic operators, including the raw-kernel sign/normalization.
// Breit already includes its Gaunt contribution.
struct GauntInteraction {
  double scale = 1;
};
struct BreitInteraction {
  double scale = 1;
};
template <class T>
struct TermTraits {
  static constexpr bool kValid = false;
};
template <MatterSpecies S>
struct TermTraits<OneBody<S, NonrelativisticModel>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<S>;
};
template <DiracModelOptions options>
struct TermTraits<OneBody<ElectronSpecies, DiracModel<options>>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <>
struct TermTraits<ScalarEnergy> {
  static constexpr bool kValid = true;
  using Species = std::tuple<>;
};
template <>
struct TermTraits<ClampedNucleiEnergy> : TermTraits<ScalarEnergy> {};
template <MatterSpecies S, CoulombApproximation approximation>
  requires(approximation == CoulombApproximation::kFull ||
           approximation == CoulombApproximation::kOmitSSSS)
struct TermTraits<SameSpeciesCoulomb<S, approximation>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<S>;
};
template <MatterSpecies S, MatterSpecies T>
  requires(!std::same_as<S, T>)
struct TermTraits<CrossSpeciesCoulomb<S, T>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<S, T>;
};
template <>
struct TermTraits<GauntInteraction> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <>
struct TermTraits<BreitInteraction> : TermTraits<GauntInteraction> {};

// Terms may repeat. Visit by tuple position, never get<T>, and keep the bare
// operator independent of reference closures, SCF, backends and resources.
template <class... Terms>
struct Hamiltonian {
  std::tuple<Terms...> terms{};
  constexpr Hamiltonian() = default;
  constexpr explicit Hamiltonian(Terms... values)
    requires(sizeof...(Terms) > 0)
      : terms(std::move(values)...) {}
  template <class Visitor>
  constexpr void Visit(Visitor&& visitor) const {
    std::apply([&](const auto&... term) { (visitor(term), ...); }, terms);
  }
};
template <class... T>
Hamiltonian(T...) -> Hamiltonian<T...>;

}  // namespace autoqc
#endif  // AUTOQC_HAMILTONIAN_HPP
