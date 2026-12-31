#ifndef AUTOQC_CC_ITERATION_HPP
#define AUTOQC_CC_ITERATION_HPP

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class DistributedCCSDForm : std::uint8_t { kCanonical, kRestricted };

template <LapackScalar T, DistributedCCSDForm form>
class DistributedCCSDResult;
template <LapackScalar T>
using DistributedCanonicalCCSDResult =
    DistributedCCSDResult<T, DistributedCCSDForm::kCanonical>;
template <LapackScalar T>
using DistributedRestrictedCCSDResult =
    DistributedCCSDResult<T, DistributedCCSDForm::kRestricted>;

enum class CCAmplitudeStorage : std::uint8_t { kAuto, kHdf5 };
using UCCSDAmplitudeStorage = CCAmplitudeStorage;

struct CCSDOptions {
  std::size_t max_iterations = 80;
  double energy_tolerance = 1e-10, residual_tolerance = 1e-8;
  MixingOptions mixing;
  void Validate() const {
    ArrayRequire(max_iterations > 0, ArrayErrorCode::kBounds);
    ArrayRequire(std::isfinite(energy_tolerance) && energy_tolerance > 0 &&
                     std::isfinite(residual_tolerance) &&
                     residual_tolerance > 0,
                 ArrayErrorCode::kNumeric);
    mixing.Validate();
  }
};
struct CCSDReport {
  double reference_energy = 0, correlation_energy = 0, imaginary_energy = 0;
  double residual_norm = 0, energy_change = 0;
  std::size_t iterations = 0, occupied = 0, virtuals = 0, frozen_core = 0;
  // Public report fields retain the DIIS spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  std::size_t DIIS_extrapolations = 0, DIIS_fallbacks = 0;
  std::array<std::size_t, 2> spin_occupied{}, spin_virtuals{};
  std::size_t controlled_peak_upper_bound_bytes = 0, external_payload_bytes = 0;
  std::size_t hot_controlled_allocations = 0;
  bool streamed_residual = false, blocked_diis = false;
  bool archived_amplitudes = false;
  std::size_t amplitude_spill_bytes = 0, amplitude_reload_bytes = 0;
  double adjoint_residual_norm = 0, adjoint_highest_rank_norm = 0;
  std::size_t adjoint_workspace_vectors = 0, adjoint_workspace_bytes = 0;
  std::size_t adjoint_basis_spill_bytes = 0, adjoint_basis_reload_bytes = 0;
  std::size_t adjoint_rhs_spill_bytes = 0, adjoint_rhs_reload_bytes = 0;
  std::size_t diis_history_resident_bytes = 0, diis_history_spill_bytes = 0,
              diis_history_reload_bytes = 0;
  // Half-transform and packed vvvv payloads in the scratch path.
  std::size_t integral_resident_bytes = 0, integral_spill_bytes = 0;
  std::size_t integral_virtual_resident_bytes = 0;
  std::size_t integral_virtual_spill_bytes = 0,
              integral_virtual_reload_bytes = 0;
  SolverStatus status = SolverStatus::kIterationLimit;
  // BLAS/LAPACK internal workspace remains external to controlled capacity.
  bool unbounded_external = true, converged = false;
};

// The method supplies its physical E/R; DIIS history is solver state only.
template <bool staged, bool stream, LapackScalar T, class Mixing,
          class Evaluate>
static void CCSDIterate(std::span<T> amplitudes, std::span<T> residual,
                        std::span<T> candidate, std::span<const double> gaps,
                        const CCSDOptions& options,
                        const MixingOptions& mixing_options, Mixing& mixing,
                        CCSDReport& report, Evaluate&& evaluate) {
  const auto& space = mixing.States();
  const auto validate = [&](auto&& check) {
    if constexpr (requires { space.Context(); }) {
      space.Context().Validate(check);
    } else {
      check();
    }
  };
  const auto count = amplitudes.size();
  if constexpr (staged) {
    candidate = mixing.Candidate().Storage();
  }
  NDArray<T, 1> state, step, next;
  validate([&] {
    options.Validate();
    ArrayRequire(residual.size() == (stream ? 0 : count) &&
                     candidate.size() == count && gaps.size() == count,
                 ArrayErrorCode::kShape);
    state = NDArray<T, 1>(amplitudes, {count});
    step = NDArray<T, 1>(residual, {residual.size()});
    next = NDArray<T, 1>(candidate, {count});
    space.ValidateVector(state);
    ArrayCheckOutput(state, step, next);
    ArrayCheckOutput(step, next);
    ArrayCheckScratch(gaps, state, step, next);
    for (std::size_t p = 0; p < count; ++p) {
      ArrayRequire(
          SolverFinite(amplitudes[p]) && std::isfinite(gaps[p]) && gaps[p] != 0,
          ArrayErrorCode::kNumeric);
    }
  });
  report.converged = false;
  report.status = SolverStatus::kIterationLimit;
  report.DIIS_extrapolations = 0;
  report.DIIS_fallbacks = 0;
  MixingHistory history;
  T previous{};
  const BlasThreadScope threads(SolverThreads(mixing_options.execution));
  for (std::size_t iteration = 0;; ++iteration) {
    T energy{};
    double residual_norm = 0, update_norm = 0;
    std::size_t slot = 0;
    MixingHistory updated;
    if constexpr (stream) {
      std::tie(slot, updated) = AdvanceMixingHistory(mixing, history);
      std::tie(energy, residual_norm, update_norm) = evaluate(slot, candidate);
    } else {
      energy = evaluate();
    }
    validate([&] {
      ArrayRequire(SolverFinite(energy), ArrayErrorCode::kNumeric);
      for (const auto value : residual) {
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      }
    });
    if constexpr (!stream) {
      residual_norm = space.Norm(step);
    }
    report.iterations = iteration;
    report.correlation_energy = std::real(energy);
    report.imaginary_energy = std::imag(energy);
    report.energy_change = iteration ? std::abs(energy - previous) : 0;
    report.residual_norm = residual_norm;
    ArrayRequire(std::isfinite(report.residual_norm), ArrayErrorCode::kNumeric);
    if (report.residual_norm <= options.residual_tolerance &&
        (iteration == 0 || report.energy_change <= options.energy_tolerance)) {
      report.converged = true;
      report.status = SolverStatus::kConverged;
      break;
    }
    if (iteration == options.max_iterations) {
      break;
    }
    previous = energy;
    if constexpr (stream) {
      ArrayRequire(std::isfinite(update_norm) && SolverFiniteNorm(space, next),
                   ArrayErrorCode::kNumeric);
      mixing.StoreStagedState(slot);
      history = updated;
    } else {
      for (std::size_t p = 0; p < count; ++p) {
        residual[p] = -residual[p] / gaps[p];
        candidate[p] = amplitudes[p] + residual[p];
      }
      if constexpr (staged) {
        history = PushStagedMixingHistoryInto(mixing, history, step.AsConst());
      } else {
        history = PushMixingHistoryInto(mixing, history, next.AsConst(),
                                        step.AsConst());
      }
    }
    const auto fit = DIISInto(mixing, history, state, mixing_options);
    report.DIIS_extrapolations += fit.extrapolated;
    report.DIIS_fallbacks +=
        history.size >= mixing_options.minimum_history && !fit.extrapolated;
  }
}

template <LapackScalar T, class Mixing, class Evaluate>
void CCSDIterateInto(std::span<T> amplitudes, std::span<T> residual,
                     std::span<T> candidate, std::span<const double> gaps,
                     const CCSDOptions& options,
                     const MixingOptions& mixing_options, Mixing& mixing,
                     CCSDReport& report, Evaluate&& evaluate) {
  CCSDIterate<false, false>(amplitudes, residual, candidate, gaps, options,
                            mixing_options, mixing, report,
                            std::forward<Evaluate>(evaluate));
}

template <LapackScalar T, class Mixing, class Evaluate>
void CCSDIterateInto(std::span<T> amplitudes, std::span<T> residual,
                     std::span<const double> gaps, const CCSDOptions& options,
                     const MixingOptions& mixing_options, Mixing& mixing,
                     CCSDReport& report, Evaluate&& evaluate) {
  CCSDIterate<true, false>(amplitudes, residual, {}, gaps, options,
                           mixing_options, mixing, report,
                           std::forward<Evaluate>(evaluate));
}

template <LapackScalar T, class Mixing, class Evaluate>
static void CCSDIterateResidualTiles(std::span<T> amplitudes,
                                     std::span<const double> gaps,
                                     const CCSDOptions& options,
                                     const MixingOptions& mixing_options,
                                     Mixing& mixing, CCSDReport& report,
                                     Evaluate&& evaluate) {
  report.streamed_residual = true;
  CCSDIterate<true, true>(amplitudes, {}, {}, gaps, options, mixing_options,
                          mixing, report, std::forward<Evaluate>(evaluate));
}

}  // namespace autoqc

#endif  // AUTOQC_CC_ITERATION_HPP
