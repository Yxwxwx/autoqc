#ifndef AUTOQC_SCF_DIRAC_HPP
#define AUTOQC_SCF_DIRAC_HPP

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "scf/iteration.hpp"
#include "scf/rkb.hpp"  // IWYU pragma: export

namespace autoqc {

// Physical RKB metric, electronic branch and occupations, shared by DHF and
// KRHF.
struct RkbSCFOrbitals : SCFIndependentOrbitals {
  using Complex = std::complex<double>;
  static void ValidateOptions(const SCFOptions& options) {
    options.Validate();
    // Mix Fock operators, not densities belonging to different projectors.
    ArrayRequire(options.damping == 0, ArrayErrorCode::kLayout);
  }
  static double ShiftWeight(SCFStateView<Complex> state,
                            std::span<const SCFOccupation>, std::size_t rank,
                            std::size_t, std::size_t column) {
    // The negative-energy sea is not an electronic virtual space.
    return column < rank / 2 ? 0. : 1 - state.occupations[column];
  }
  static bool SOSCFActive(std::size_t rank, std::size_t column) {
    return column >= rank / 2 && column < rank;
  }
  static NDArray<const Complex, 2> PrepareMetric(
      const SCFProblemView<Complex>& problem, NDArray<Complex, 2> scratch) {
    ArrayRequire(
        problem.frame.layout == AOFrameLayout::kRkb &&
            problem.frame.representation == AoRepresentation::kSpinor &&
            problem.frame.dimension % 2 == 0,
        ArrayErrorCode::kLayout);
    const auto n = problem.frame.dimension;
    const auto inverse = 1 / problem.frame.small_component_scale;
    ArrayRequire(std::isfinite(inverse) && inverse > 0,
                 ArrayErrorCode::kNumeric);
    for (std::size_t i = 0; i < n; ++i) {
      (void)MetricScale(problem.overlap, i);
    }
    // Normalize each AO before the relative rank test. Removing only 1/(2c)
    // leaves tight small-component primitives dominating the entire metric.
    for (std::size_t i = 0; i < n; ++i) {
      const auto scale = MetricScale(problem.overlap, i);
      for (std::size_t j = 0; j < n; ++j) {
        scratch.At({i, j}) = problem.overlap.At({i, j}) * scale *
                             MetricScale(problem.overlap, j);
      }
    }
    SCFCheckHermitian(scratch.AsConst());
    return scratch.AsConst();
  }
  static void FinishMetric(const SCFProblemView<Complex>& problem,
                           NDArray<Complex, 2> transform) {
    const auto n = problem.frame.dimension;
    for (std::size_t i = 0; i < n; ++i) {
      const auto scale = MetricScale(problem.overlap, i);
      for (std::size_t j = 0; j < transform.shape()[1]; ++j) {
        transform.At({i, j}) *= scale;
      }
    }
  }
  static double MetricScale(NDArray<const Complex, 2> overlap,
                            std::size_t row) {
    const auto diagonal = overlap.At({row, row});
    const auto value = std::real(diagonal);
    ArrayRequire(std::isfinite(value) && value > 0 &&
                     std::isfinite(std::imag(diagonal)) &&
                     std::abs(std::imag(diagonal)) <= 1e-11 * value,
                 ArrayErrorCode::kNumeric);
    return 1 / std::sqrt(value);
  }
  template <class Build>
  static SCFInitialization<Complex> Initialize(
      const SCFProblemView<Complex>& problem, SCFStateView<Complex> state,
      bool initial_density, Build&& build, std::span<Complex> effective) {
    if (initial_density) {
      // A supplied density is a guess for F[D], not an occupied sea state.
      // Regenerate occupations and D from that operator before SCF iteration.
      build(state, effective);
      SCFCheckHermitian(state.Fock(0).AsConst());
      return {state.Fock(0).AsConst(), false, 1};
    }
    return {problem.hcore, false, 0};
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<Complex> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool, NDArray<Complex, 2>,
                      Diagonalize&& diagonalize) const {
    ArrayRequire(state.channels == 1 && filling.size() == 1 && rank > 0 &&
                     rank % 2 == 0 && filling[0].count <= rank / 2,
                 ArrayErrorCode::kShape);
    diagonalize(0);
    const auto first = ElectronicFirst(state.energies.first(rank),
                                       .5 / state.frame.small_component_scale);
    std::ranges::fill(state.occupations, 0.);
    std::fill_n(state.occupations.begin() + static_cast<std::ptrdiff_t>(first),
                filling[0].count, 1.);
  }
  static std::size_t ElectronicFirst(std::span<const double> energies,
                                     double light_speed) {
    ArrayRequire(!energies.empty() && energies.size() % 2 == 0 &&
                     std::isfinite(light_speed) && light_speed > 0,
                 ArrayErrorCode::kNumeric);
    const auto boundary = -light_speed * light_speed;
    const auto first = energies.size() / 2;
    for (std::size_t i = 0; i < energies.size(); ++i) {
      ArrayRequire(std::isfinite(energies[i]) &&
                       (i == 0 || energies[i] >= energies[i - 1]),
                   ArrayErrorCode::kNumeric);
    }
    // Reject branch collapse rather than filling across the Dirac gap.
    ArrayRequire(std::isfinite(boundary) && energies[first - 1] < boundary &&
                     energies[first] > boundary,
                 ArrayErrorCode::kNumeric);
    return first;
  }

  static void ValidateFrame(const AOFrame& frame) {
    ArrayRequire(frame.representation == AoRepresentation::kSpinor &&
                     frame.layout == AOFrameLayout::kRkb &&
                     frame.dimension % 4 == 0,
                 ArrayErrorCode::kLayout);
  }
  static void ValidateRank(const AOFrame& frame, std::size_t rank) {
    // shortcut: paired RKB rank truncation needs balanced large/small maps.
    ArrayRequire(rank == frame.dimension, ArrayErrorCode::kLayout);
  }
};

// Four-component Hamiltonian choice, independent of restricted/unrestricted
// SCF.
inline BasisDigest DiracHamiltonianIdentity(DiracOptions options,
                                            const BasisDigest& method) {
  BasisHash hash;
  hash.Text("autoqc-dirac-hamiltonian-v1");
  for (auto byte : method) {
    hash.Byte(byte);
  }
  hash.Word(std::bit_cast<std::uint64_t>(options.light_speed));
  hash.Word(static_cast<std::uint64_t>(options.interaction));
  hash.Word(options.with_ssss);
  return hash.Finish();
}

// Physical interaction and RKB scale are fixed by the Hamiltonian type.
template <DiracOptions physical = DiracOptions{}>
struct DiracHamiltonian {
  static_assert(RkbHamiltonian<physical>::kTerms.count > 0);
  static constexpr auto kOptions = physical;
  static constexpr auto options = physical;
  AOFrame MakeFrame(MoleView molecule) const {
    return MakeAOFrame(molecule, AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                       options.SmallScale());
  }
  RkbSCFOrbitals Orbitals() const {
    return {};
  }
  BasisDigest Identity(const BasisDigest& method) const {
    return DiracHamiltonianIdentity(options, method);
  }
  void Into(MoleView molecule, GtoRequest request,
            NDArray<std::complex<double>, 2> overlap,
            NDArray<std::complex<double>, 2> hcore,
            NDArray<std::complex<double>, 2>, Allocator allocator,
            ExecutionContext& context, std::size_t limit) const {
    RkbOneBodyInto(molecule, request, options, overlap, hcore, allocator,
                   context, limit);
  }
  template <class Consume>
  decltype(auto) WithJK(const Mole& molecule, GtoRequest request,
                        JKAlgorithm algorithm, ExecutionContext& context,
                        std::size_t rhs, Consume&& consume,
                        std::size_t limit = kMaxAllocation) const {
    const RkbJKPlan plan(molecule.View(), request, algorithm,
                         RkbHamiltonian<physical>{}, molecule.GetAllocator(),
                         context, limit);
    RkbJKWorkspace workspace(plan, rhs, molecule.GetAllocator());
    return consume(plan.Frame(), workspace);
  }
};

}  // namespace autoqc
#endif
