#ifndef AUTOQC_SCF_NEWTON_HPP
#define AUTOQC_SCF_NEWTON_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/collective.hpp"
#include "scf/composition.hpp"
#include "scf/dirac.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "scf/response.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/eigensolver.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Least-squares log10 gradient trend, or a fixed conventional-cycle limit.
struct SCFAutoOptions {
  std::size_t minimum_cycles = 20, window = 10, maximum_cycles = 32;
  double minimum_log_decrease = .05;
  void Validate() const {
    ArrayRequire(
        window >= 2 && maximum_cycles > 0 && minimum_cycles <= maximum_cycles,
        ArrayErrorCode::kShape);
    ArrayRequire(
        std::isfinite(minimum_log_decrease) && minimum_log_decrease >= 0,
        ArrayErrorCode::kNumeric);
  }
};

struct SCFAHOptions {
  AugmentedHessianOptions direction;
  std::size_t max_steps = 32, line_search_steps = 12, max_fock_calls = 128,
              max_hessian_calls = 2048;
  double start_gradient = .01;
  // Automatic uses orbital curvature except in the current fixed-RKB chart.
  std::optional<bool> orbital_preconditioner;
  std::optional<SCFAutoOptions> automatic;
  void Validate(std::size_t dimension) const {
    direction.Validate(dimension);
    if (automatic) {
      automatic->Validate();
    }
    ArrayRequire(max_steps && line_search_steps && max_fock_calls &&
                     max_hessian_calls >= 2,
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(start_gradient) && start_gradient > 0,
                 ArrayErrorCode::kNumeric);
  }
};

struct SCFTRAHOptions {
  TrustRegionDirectionOptions direction = [] {
    TrustRegionDirectionOptions value;
    value.radius = .4;
    return value;
  }();
  std::size_t max_steps = 128, retries = 12, max_fock_calls = 256,
              max_hessian_calls = 4096;
  double start_gradient = std::numeric_limits<double>::max();
  double minimum_radius = 1e-8, maximum_radius = 1, micro_gradient_factor = .1;
  std::optional<bool> orbital_preconditioner;
  std::optional<SCFAutoOptions> automatic;
  void Validate(std::size_t dimension) const {
    direction.Validate(dimension);
    if (automatic) {
      automatic->Validate();
    }
    ArrayRequire(
        max_steps && retries && max_fock_calls && max_hessian_calls >= 2,
        ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(start_gradient) && start_gradient > 0 &&
                     std::isfinite(minimum_radius) && minimum_radius > 0 &&
                     std::isfinite(maximum_radius) &&
                     maximum_radius >= minimum_radius &&
                     direction.radius >= minimum_radius &&
                     direction.radius <= maximum_radius &&
                     std::isfinite(micro_gradient_factor) &&
                     micro_gradient_factor >= 0 && micro_gradient_factor < 1,
                 ArrayErrorCode::kNumeric);
  }
};

struct SCFCIAHOptions {
  std::size_t max_steps = 64, max_micro_steps = 12, max_subspace = 24,
              keyframe_interval = 4, max_fock_calls = 256,
              max_hessian_calls = 4096;
  double start_gradient = std::numeric_limits<double>::max();
  double max_step = .05, residual_start = .5, keyframe_trust = 5;
  std::optional<bool> orbital_preconditioner;
  std::optional<SCFAutoOptions> automatic;
  void Validate(std::size_t) const {
    if (automatic) {
      automatic->Validate();
    }
    ArrayRequire(max_steps && max_micro_steps && max_subspace &&
                     keyframe_interval && max_fock_calls &&
                     max_hessian_calls >= 2,
                 ArrayErrorCode::kShape);
    for (double value :
         {start_gradient, max_step, residual_start, keyframe_trust}) {
      ArrayRequire(std::isfinite(value) && value > 0, ArrayErrorCode::kNumeric);
    }
    ArrayRequire(residual_start <= 1 && keyframe_trust >= 1,
                 ArrayErrorCode::kNumeric);
  }
};

// Prepared from a fixed orbital chart; only its physical base point changes.
// The caller supplies the same Hamiltonian's physical dF[dD] to driver.Run.
template <LapackScalar T, class Options, class Chart = SCFOrbitalChart>
class SCFNewtonWorkspace {
  static_assert(std::same_as<Options, SCFAHOptions> ||
                std::same_as<Options, SCFTRAHOptions> ||
                std::same_as<Options, SCFCIAHOptions>);
  struct ProgressPoint {
    std::size_t cycle;
    double gradient;
  };
  using SolverSpace =
      std::conditional_t<std::same_as<Options, SCFAHOptions>,
                         AugmentedHessianSpace<SCFCoordinateSpace<T, Chart>>,
                         SCFCoordinateSpace<T, Chart>>;

 public:
  using OrbitalChart = Chart;
  template <class Orbitals>
  SCFNewtonWorkspace(const SCFResult<T>& reference, const Orbitals& orbitals,
                     Allocator allocator, Options options = {},
                     std::size_t limit = kMaxAllocation)
      : SCFNewtonWorkspace(
            reference.Frame(), reference.Identity(), reference.Report().rank,
            reference.Channels(),
            [&](std::size_t h, std::size_t i) {
              return i < reference.Report().rank ? reference.Occupations(h)[i]
                                                 : 0.;
            },
            orbitals, allocator, options,
            std::min(limit, reference.Molecule().MaxMemoryBytes())) {
    response_.Rebase(reference);
  }
  template <class Occupation, class Orbitals>
  SCFNewtonWorkspace(const AOFrame& frame, const BasisDigest& identity,
                     std::size_t rank, std::size_t channels,
                     Occupation&& occupation, const Orbitals& orbitals,
                     Allocator allocator, Options options = {},
                     std::size_t limit = kMaxAllocation)
      : response_(frame, identity, rank, channels,
                  std::forward<Occupation>(occupation), orbitals, allocator,
                  limit - std::min(limit, sizeof(*this) - sizeof(response_))),
        space_(response_.Coordinates()),
        solver_space_(MakeSpace(space_)),
        options_(options),
        plan_(MakePlan(solver_space_, options)),
        n_(frame.dimension),
        channels_(channels) {
    const auto count = ArrayMultiply(channels_, ArrayMultiply(n_, n_));
    numeric_plan_.Add(std::array{ArrayMultiply(4, count)});
    numeric_plan_.Add(std::array{solver_space_.StorageElements(SeedColumns())});
    if constexpr (std::same_as<Options, SCFAHOptions>) {
      numeric_plan_.Add(std::array{solver_space_.StorageElements(1)});
    } else {
      numeric_plan_.Add(std::array<std::size_t, 1>{0});
    }
    numeric_plan_.Add(std::array{
        ArrayMultiply(std::same_as<Options, SCFCIAHOptions>
                          ? 7
                          : (std::same_as<Options, SCFAHOptions> ? 4 : 3),
                      response_.Coordinates())});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto numeric = numeric_plan_.Allocate(allocator);
    if (!numeric) {
      throw std::bad_alloc();
    }
    numeric_ = std::move(numeric.Value());
    if (options_.automatic) {
      progress_ = AllocateSolverBuffer<ProgressPoint>(
          allocator, options_.automatic->window);
    }
    if (UseOrbitalPreconditioner()) {
      diagonal_ = AllocateSolverBuffer<double>(allocator, DiagonalSize());
      if (diagonal_.Size()) {
        diagonal_.Span()[0] = 0;
      }
    }
    auto memory = plan_.Allocate(allocator);
    if (!memory) {
      throw std::bad_alloc();
    }
    backing_ = std::move(memory.Value());
    work_.emplace(plan_, solver_space_, backing_.Span());
    Reset();
  }
  ~SCFNewtonWorkspace() = default;
  SCFNewtonWorkspace(const SCFNewtonWorkspace&) = delete;
  SCFNewtonWorkspace& operator=(const SCFNewtonWorkspace&) = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(
            sizeof(*this),
            ArrayMultiply(options_.automatic ? options_.automatic->window : 0,
                          sizeof(ProgressPoint))),
        ArraySizeAdd(
            response_.Bytes() - sizeof(response_),
            ArraySizeAdd(ArraySizeAdd(plan_.Bytes(), numeric_plan_.Bytes()),
                         ArrayMultiply(DiagonalSize(), sizeof(double)))));
  }
  bool PreserveMixingHistoryOnReset() const {
    return options_.automatic.has_value() && !activated_;
  }
  void Reset() {
    disabled_ = false;
    steps_ = 0;
    progress_count_ = progress_next_ = 0;
    activated_ = false;
    if constexpr (std::same_as<Options, SCFTRAHOptions>) {
      radius_ = options_.direction.radius;
    }
  }
  template <class Orbitals>
  void Validate(const SCFProblemView<T>& problem, SCFStateView<T> state,
                const Orbitals& orbitals, const SCFOptions& options) const {
    ArrayRequire(!options.soscf && options.damping == 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(problem.frame == response_.Frame() &&
                     state.frame == response_.Frame() &&
                     state.channels == channels_,
                 ArrayErrorCode::kLayout);
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(
          orbitals.OrbitalGroup(h) == (response_.OrbitalGroups() == 1 ? 0 : h),
          ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      ArrayRequire(bool(orbitals.SOSCFActive(response_.Rank(), i)) ==
                       response_.Active(i),
                   ArrayErrorCode::kLayout);
    }
    for (auto region :
         {std::as_bytes(numeric_.Span()), std::as_bytes(backing_.Span()),
          std::as_bytes(diagonal_.Span()), std::as_bytes(progress_.Span()),
          std::as_bytes(std::span(this, 1))}) {
      ArrayCheckScratch(region, problem.overlap, problem.hcore);
      for (auto values : {state.density, state.fock, state.coefficients}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
      for (auto values : {state.energies, state.occupations}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  template <class Orbitals, class Build, class Density, class Energy,
            class Response>
  bool TryStep(SCFStateView<T> state, std::span<T> effective, std::size_t rank,
               const Orbitals&, Build&& build, Density&& density,
               Energy&& energy, SCFReport& report, double gradient_tolerance,
               Response&& response) {
    ArrayRequire(state.frame == response_.Frame() &&
                     state.channels == channels_ &&
                     state.density.size() == channels_ * n_ * n_ &&
                     state.fock.size() == state.density.size() &&
                     state.coefficients.size() == state.density.size() &&
                     effective.size() == state.density.size() &&
                     state.occupations.size() == channels_ * n_,
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    if (disabled_ || !Ready(report)) {
      return false;
    }
    const auto fallback = [&] {
      disabled_ = true;
      ++report.newton_fallbacks;
      return false;
    };
    if (steps_ >= options_.max_steps ||
        report.newton_trials >= options_.max_fock_calls ||
        report.newton_hessian_calls > options_.max_hessian_calls - 2) {
      return fallback();
    }
    const auto rebase = [&] {
      response_.Rebase(
          state.frame, response_.Identity(), rank,
          [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
          [&](std::size_t h) { return state.Density(h).AsConst(); },
          [&](std::size_t h) { return state.Fock(h).AsConst(); },
          [&](std::size_t h, std::size_t i) {
            return state.occupations[h * n_ + i];
          });
    };
    rebase();
    auto g = Vector(0);
    response_.GradientInto(g);
    report.newton_gradient_norm = space_.Norm(g);
    if (report.newton_gradient_norm <= gradient_tolerance) {
      return fallback();
    }
    if constexpr (std::same_as<Options, SCFCIAHOptions>) {
      return TryCoiterativeStep(state, effective, build, density, energy,
                                response, rebase, report, gradient_tolerance);
    } else if constexpr (std::same_as<Options, SCFTRAHOptions>) {
      return TryTrustStep(state, effective, build, density, energy, response,
                          rebase, report);
    } else {
      auto p = Vector(1), hp = Vector(2), trial_step = Vector(3);
      std::optional<DiagonalPreconditioner> head, tail;
      if (UseOrbitalPreconditioner()) {
        response_.OrbitalDiagonalInto(NDArray<double, 1>(
            diagonal_.Span().subspan(1), {response_.Coordinates()}));
        head.emplace(diagonal_.Span().first(1));
        tail.emplace(diagonal_.Span().subspan(1));
      }
      const auto precondition = [&](auto x, auto y, SolverStep step) {
        if (!UseOrbitalPreconditioner()) {
          solver_space_.Copy(x, y);
          return;
        }
        // Use the existing sign-preserving shifted denominator regularisation.
        (*head)(NDArray<const T, 1>(x.heads, {1}), NDArray<T, 1>(y.heads, {1}),
                step);
        (*tail)(x.vectors, y.vectors, step);
      };
      auto initial = solver_space_.Bind(Part(1), 2),
           trial = solver_space_.Bind(Part(2), 1);
      solver_space_.Fill(initial);
      initial.heads[0] = 1;
      space_.Copy(g, space_.Column(initial.vectors, 1));
      auto options = options_.direction;
      options.eigen.max_matvecs =
          std::min(options.eigen.max_matvecs,
                   options_.max_hessian_calls - report.newton_hessian_calls);
      const auto direction = [&] {
        const auto linearization = response_.Linearize(response);
        return AugmentedHessianDirectionInto(
            solver_space_, linearization, precondition, g.AsConst(),
            solver_space_.ReadOnly(initial), trial, hp, p, options, *work_);
      }();
      report.newton_hessian_calls += direction.hessian_calls;
      report.newton_denominator_corrections +=
          direction.eigen.solve.work.denominator_corrections;
      if (!direction.output_valid || direction.norm == 0) {
        return fallback();
      }
      SaveState(state, effective);
      const double energy_resolution = 16 *
                                       std::numeric_limits<double>::epsilon() *
                                       std::max(1., std::abs(report.energy));
      double length = 1;
      for (std::size_t attempt = 0;
           attempt < options_.line_search_steps &&
           report.newton_trials < options_.max_fock_calls;
           ++attempt) {
        double next_energy = 0;
        bool roundoff = false, gradient_progress = false;
        try {
          CopyInto(p.AsConst(), trial_step, T(length));
          response_.RotateInto(
              trial_step.AsConst(),
              NDArray<T, 3>(state.coefficients, {channels_, n_, n_}));
          for (std::size_t h = 0; h < channels_; ++h) {
            density(h);
          }
          ++report.exact_fock_calls;
          ++report.newton_trials;
          build(state, effective);
          next_energy = energy();
          roundoff = std::isfinite(next_energy) &&
                     std::abs(report.energy - next_energy) <= energy_resolution;
          if (roundoff) {
            // Rebinding ends this line search: accept gradient progress or
            // restore the original physical base before leaving the phase.
            rebase();
            response_.GradientInto(g);
            gradient_progress =
                space_.Norm(g) <= .5 * report.newton_gradient_norm;
          }
        } catch (...) {
          RestoreState(state, effective);
          rebase();
          throw;
        }
        if (gradient_progress ||
            (std::isfinite(next_energy) && !roundoff &&
             next_energy <=
                 report.energy +
                     1e-4 * length * direction.directional_derivative)) {
          report.newton_roundoff_steps += gradient_progress;
          report.newton_predicted_reduction =
              -length * direction.directional_derivative -
              .5 * length * length * direction.curvature;
          report.newton_actual_reduction = report.energy - next_energy;
          ++steps_;
          ++report.newton_steps;
          return true;
        }
        ++report.newton_rejected;
        // Neither energy nor the true orbital gradient resolves progress.
        if (roundoff) {
          break;
        }
        length *= .5;
      }
      RestoreState(state, effective);
      rebase();
      return fallback();
    }
  }

 private:
  bool Ready(SCFReport& report) {
    if (!options_.automatic) {
      return steps_ != 0 || report.gradient_norm <= options_.start_gradient;
    }
    if (activated_) {
      return true;
    }
    ArrayRequire(
        std::isfinite(report.gradient_norm) && report.gradient_norm > 0,
        ArrayErrorCode::kNumeric);
    const auto& policy = *options_.automatic;
    const auto points = progress_.Span();
    if (progress_count_) {
      const auto last =
          points[(progress_next_ + points.size() - 1) % points.size()].cycle;
      ArrayRequire(report.iterations >= last, ArrayErrorCode::kShape);
      if (report.iterations == last) {
        return false;
      }
    }
    points[progress_next_] = {report.iterations,
                              std::log10(report.gradient_norm)};
    progress_next_ = (progress_next_ + 1) % points.size();
    progress_count_ = std::min(progress_count_ + 1, points.size());
    bool slow = false;
    if (progress_count_ == points.size()) {
      double mean_x = 0, mean_y = 0, variance = 0, covariance = 0;
      for (const auto& point : points) {
        mean_x -= static_cast<double>(report.iterations - point.cycle);
        mean_y += point.gradient;
      }
      mean_x /= static_cast<double>(points.size());
      mean_y /= static_cast<double>(points.size());
      for (const auto& point : points) {
        const double x =
            -static_cast<double>(report.iterations - point.cycle) - mean_x;
        variance += x * x;
        covariance += x * (point.gradient - mean_y);
      }
      report.newton_log_gradient_slope = covariance / variance;
      slow = report.iterations >= policy.minimum_cycles &&
             report.newton_log_gradient_slope >= -policy.minimum_log_decrease;
    }
    const bool deadline = report.iterations >= policy.maximum_cycles;
    if (!slow && !deadline) {
      return false;
    }
    activated_ = true;
    ++report.newton_activations;
    report.newton_activation_cycle = report.iterations;
    report.newton_activation = deadline ? SCFNewtonActivation::kCycleLimit
                                        : SCFNewtonActivation::kSlowProgress;
    return true;
  }
  static auto MakeSpace(const SCFCoordinateSpace<T, Chart>& space) {
    if constexpr (std::same_as<Options, SCFAHOptions>) {
      return AugmentedHessianSpace(space);
    } else {
      return space;
    }
  }
  static auto MakePlan(const SolverSpace& space, const Options& options) {
    options.Validate(space.Dimension());
    if constexpr (std::same_as<Options, SCFAHOptions>) {
      return EigenWorkspace(space, options.direction.eigen);
    } else if constexpr (std::same_as<Options, SCFCIAHOptions>) {
      if (!space.Dimension()) {
        return SolverWorkspacePlan<SolverSpace>::Prepare(space, 0, 0);
      }
      return CoiterativeAHWorkspace(
          space, std::min(space.Dimension(), options.max_subspace));
    } else {
      return TrustRegionWorkspace(space, options.direction);
    }
  }
  std::size_t SeedColumns() const {
    if constexpr (std::same_as<Options, SCFAHOptions>) {
      return 2;
    } else if constexpr (std::same_as<Options, SCFCIAHOptions>) {
      return 0;
    } else {
      return std::min({static_cast<std::size_t>(2), space_.Dimension(),
                       options_.direction.max_subspace});
    }
  }
  void SaveState(SCFStateView<T> state, std::span<T> effective) {
    auto saved = Part(0);
    const auto count = state.density.size();
    std::ranges::copy(state.density, saved.begin());
    std::ranges::copy(state.fock, saved.begin() + count);
    std::ranges::copy(state.coefficients, saved.begin() + 2 * count);
    std::ranges::copy(effective, saved.begin() + 3 * count);
  }
  void RestoreState(SCFStateView<T> state, std::span<T> effective) {
    auto saved = Part(0);
    const auto count = state.density.size();
    std::copy_n(saved.begin(), count, state.density.begin());
    std::copy_n(saved.begin() + count, count, state.fock.begin());
    std::copy_n(saved.begin() + 2 * count, count, state.coefficients.begin());
    std::copy_n(saved.begin() + 3 * count, count, effective.begin());
  }
  static void CheckStateRegions(SCFStateView<T> state, std::span<T> effective) {
    const std::array regions{
        std::as_bytes(state.density),      std::as_bytes(state.fock),
        std::as_bytes(state.coefficients), std::as_bytes(effective),
        std::as_bytes(state.energies),     std::as_bytes(state.occupations)};
    for (std::size_t i = 0; i < regions.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!ArrayRangesOverlap(regions[i].data(), regions[i].size(),
                                         regions[j].data(), regions[j].size()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  template <class Build, class Density, class Energy, class Response,
            class Rebase>
  bool TryTrustStep(SCFStateView<T> state, std::span<T> effective, Build& build,
                    Density& density, Energy& energy, Response& response,
                    Rebase& rebase, SCFReport& report) {
    ArrayRequire(std::isfinite(report.energy), ArrayErrorCode::kNumeric);
    CheckStateRegions(state, effective);
    auto g = Vector(0), p = Vector(1), next_g = Vector(2);
    const auto fallback = [&] {
      disabled_ = true;
      ++report.newton_fallbacks;
      return false;
    };
    std::optional<DiagonalPreconditioner> diagonal;
    if (UseOrbitalPreconditioner()) {
      response_.OrbitalDiagonalInto(
          NDArray<double, 1>(diagonal_.Span(), {response_.Coordinates()}));
      diagonal.emplace(diagonal_.Span());
    }
    const auto precondition = [&](auto x, auto y, SolverStep step) {
      if (diagonal) {
        (*diagonal)(x, y, step);
      } else {
        space_.Copy(x, y);
      }
    };
    const auto columns = SeedColumns(), size = response_.Coordinates();
    auto initial = space_.Bind(Part(1), columns);
    space_.Fill(initial);
    std::size_t lowest = 0;
    if (diagonal) {
      for (std::size_t i = 1; i < size; ++i) {
        if (diagonal_.Span()[i] < diagonal_.Span()[lowest]) {
          lowest = i;
        }
      }
    }
    if (columns) {
      initial.At({lowest, 0}) = T(1);
    }
    if (columns > 1) {
      for (std::size_t i = 0; i < size; ++i) {
        T value(std::sin(static_cast<double>(i + 1)));
        if constexpr (!std::same_as<T, double>) {
          value += T(0, std::cos(static_cast<double>(i + 2)));
        }
        initial.At({i, 1}) = value;
      }
    }
    if constexpr (kSCFRealCoordinates<Chart>) {
      for (std::size_t k = 0; k < columns; ++k) {
        space_.Project(space_.Column(initial, k));
      }
    }
    SaveState(state, effective);
    const double resolution = 16 * std::numeric_limits<double>::epsilon() *
                              std::max(1., std::abs(report.energy));
    // shortcut: retries rebuild H-images; cache them if rejected trials
    // dominate.
    for (std::size_t attempt = 0;
         attempt < options_.retries &&
         report.newton_trials < options_.max_fock_calls &&
         radius_ >= options_.minimum_radius;
         ++attempt) {
      auto direction_options = options_.direction;
      direction_options.radius = radius_;
      direction_options.max_matvecs = std::min(
          direction_options.max_matvecs,
          options_.max_hessian_calls - std::min(options_.max_hessian_calls,
                                                report.newton_hessian_calls));
      direction_options.tolerance.absolute = std::max(
          direction_options.tolerance.absolute,
          options_.micro_gradient_factor * report.newton_gradient_norm);
      const auto direction = [&] {
        const auto linearization = response_.Linearize(response);
        return TrustRegionDirectionInto(space_, linearization, precondition,
                                        g.AsConst(), initial.AsConst(), p,
                                        direction_options, *work_);
      }();
      report.newton_hessian_calls += direction.solve.work.a_calls;
      report.newton_denominator_corrections +=
          direction.solve.work.denominator_corrections;
      report.trah_iterations += direction.solve.iterations;
      report.trah_restarts += direction.solve.restarts;
      report.trah_radius = radius_;
      if (!direction.solve.output_valid || direction.norm == 0 ||
          direction.predicted_reduction <= 0) {
        return fallback();
      }
      double next_energy = 0;
      bool roundoff = false, progress = false;
      try {
        response_.RotateInto(p.AsConst(), NDArray<T, 3>(state.coefficients,
                                                        {channels_, n_, n_}));
        for (std::size_t h = 0; h < channels_; ++h) {
          density(h);
        }
        ++report.exact_fock_calls;
        ++report.newton_trials;
        build(state, effective);
        next_energy = energy();
        roundoff = std::isfinite(next_energy) &&
                   std::abs(report.energy - next_energy) <= resolution;
        if (roundoff) {
          rebase();
          response_.GradientInto(next_g);
          progress = space_.Norm(next_g) <= .5 * report.newton_gradient_norm;
        }
      } catch (...) {
        RestoreState(state, effective);
        rebase();
        throw;
      }
      const double decrease = report.energy - next_energy;
      report.trah_ratio = roundoff ? std::numeric_limits<double>::quiet_NaN()
                                   : decrease / direction.predicted_reduction;
      const bool accepted =
          progress || (!roundoff && std::isfinite(next_energy) &&
                       std::isfinite(report.trah_ratio) && decrease > 0);
      if (!roundoff) {
        if (!accepted || report.trah_ratio <= .25) {
          radius_ *= .7;
        } else if (report.trah_ratio > .75) {
          radius_ = std::min(options_.maximum_radius, 1.2 * radius_);
        }
      }
      if (accepted) {
        report.newton_predicted_reduction = direction.predicted_reduction;
        report.newton_actual_reduction = decrease;
        report.newton_roundoff_steps += progress;
        ++steps_;
        ++report.newton_steps;
        return true;
      }
      ++report.newton_rejected;
      RestoreState(state, effective);
      if (roundoff) {
        rebase();
        return fallback();
      }
    }
    return fallback();
  }
  template <class Build, class Density, class Energy, class Response,
            class Rebase>
  bool TryCoiterativeStep(SCFStateView<T> state, std::span<T> effective,
                          Build& build, Density& density, Energy& energy,
                          Response& response, Rebase& rebase, SCFReport& report,
                          double gradient_tolerance) {
    ArrayRequire(std::isfinite(report.energy), ArrayErrorCode::kNumeric);
    CheckStateRegions(state, effective);
    const auto capacity = std::min(space_.Dimension(), options_.max_subspace);
    CoiterativeAHSubspace subspace(space_, *work_, capacity);
    auto g = Vector(0), p = Vector(1), hp = Vector(2), residual = Vector(3),
         accumulated = Vector(4), candidate = Vector(5), exact = Vector(6);
    space_.Fill(accumulated);
    std::optional<DiagonalPreconditioner> diagonal;
    if (UseOrbitalPreconditioner()) {
      response_.OrbitalDiagonalInto(
          NDArray<double, 1>(diagonal_.Span(), {response_.Coordinates()}));
      diagonal.emplace(diagonal_.Span());
    }
    std::optional<decltype(response_.Linearize(response))> linearization(
        response_.Linearize(response));
    const auto expand = [&](auto direction, double shift) {
      if (report.newton_hessian_calls >= options_.max_hessian_calls) {
        return false;
      }
      if (diagonal) {
        (*diagonal)(
            direction, candidate,
            SolverStep{0, shift, &report.newton_denominator_corrections});
      } else {
        space_.Copy(direction, candidate);
      }
      const auto added = subspace.Expand(candidate, [&](auto x, auto y) {
        ++report.newton_hessian_calls;
        (*linearization)(x, y);
      });
      return added.status == SolverStatus::kConverged && added.rank != 0;
    };
    SaveState(state, effective);
    bool accepted = false;
    double last_energy = report.energy, last_norm = report.newton_gradient_norm;
    double predicted = 0;
    const auto finish = [&] {
      RestoreState(state, effective);
      if (accepted) {
        ++steps_;
        ++report.newton_steps;
      } else {
        // A rejected local model gets one conventional step before rebasing.
        // TryStep still enforces the cumulative Fock/Hessian/step budgets.
        ++report.newton_fallbacks;
      }
      return accepted;
    };
    try {
      if (!expand(g.AsConst(), 0)) {
        return finish();
      }
      std::size_t micro = 0, since_keyframe = 0;
      while (micro < options_.max_micro_steps &&
             report.newton_trials < options_.max_fock_calls) {
        const double norm = space_.Norm(g);
        const auto direction = subspace.Step(g.AsConst(), p, hp, residual);
        if (!direction.output_valid || direction.norm == 0) {
          break;
        }
        // Refine the AH subspace only as far as needed for this micro step.
        if (direction.equation_residual >
                options_.residual_start * std::max(norm, gradient_tolerance) &&
            subspace.Columns() < capacity) {
          if (expand(residual.AsConst(), direction.eigenvalue)) {
            continue;
          }
          break;
        }
        const double scale = std::min(1., options_.max_step / direction.norm);
        space_.Scale(scale, p);
        space_.Scale(scale, hp);
        const double descent = space_.Dotc(g, p);
        if (!std::isfinite(descent) || descent >= 0) {
          break;
        }
        predicted -= descent + .5 * space_.Dotc(p, hp);
        space_.Axpy(1., p, accumulated);
        space_.Axpy(1., hp, g);
        ++micro;
        ++since_keyframe;
        ++report.ciah_micro_steps;
        const double model_norm = space_.Norm(g);
        const bool keyframe =
            since_keyframe >= options_.keyframe_interval ||
            micro == options_.max_micro_steps ||
            model_norm < last_norm / options_.keyframe_trust ||
            model_norm <= gradient_tolerance;
        if (!keyframe) {
          continue;
        }
        response_.RotateInto(
            accumulated.AsConst(),
            NDArray<T, 3>(state.coefficients, {channels_, n_, n_}));
        for (std::size_t h = 0; h < channels_; ++h) {
          density(h);
        }
        ++report.exact_fock_calls;
        ++report.newton_trials;
        ++report.ciah_keyframes;
        build(state, effective);
        const double next_energy = energy();
        response_.GradientAtInto(
            state.frame, accumulated.AsConst(),
            NDArray<const T, 3>(state.fock, {channels_, n_, n_}), exact);
        const double exact_norm = space_.Norm(exact);
        space_.Copy(exact, residual);
        space_.Axpy(-1., g, residual);
        report.ciah_gradient_correction = space_.Norm(residual);
        const double resolution = 16 * std::numeric_limits<double>::epsilon() *
                                  std::max(1., std::abs(last_energy));
        const bool roundoff = std::abs(last_energy - next_energy) <= resolution;
        const bool trusted =
            report.ciah_gradient_correction <=
                options_.keyframe_trust *
                    std::max(model_norm, gradient_tolerance) ||
            exact_norm <= options_.keyframe_trust * gradient_tolerance;
        if (!std::isfinite(next_energy) || !std::isfinite(exact_norm) ||
            !(roundoff ? exact_norm <= .5 * last_norm
                       : next_energy < last_energy)) {
          ++report.newton_rejected;
          break;
        }
        accepted = true;
        report.newton_roundoff_steps += roundoff;
        report.newton_predicted_reduction = predicted;
        report.newton_actual_reduction = report.energy - next_energy;
        last_energy = next_energy;
        last_norm = exact_norm;
        // Commit the latest physical keyframe, retaining the original H/chart.
        SaveState(state, effective);
        space_.Copy(exact, g);
        since_keyframe = 0;
        // A poor model does not invalidate an exact downhill keyframe. Keep
        // that physical point, but rebuild H before taking further micro steps.
        if (!trusted || exact_norm <= gradient_tolerance) {
          break;
        }
      }
    } catch (...) {
      linearization.reset();
      RestoreState(state, effective);
      rebase();
      throw;
    }
    return finish();
  }

  bool UseOrbitalPreconditioner() const {
    return options_.orbital_preconditioner.value_or(response_.Frame().layout !=
                                                    AOFrameLayout::kRkb);
  }
  std::size_t DiagonalSize() const {
    return UseOrbitalPreconditioner()
               ? ArraySizeAdd(response_.Coordinates(),
                              std::same_as<Options, SCFAHOptions> ? 1 : 0)
               : 0;
  }
  std::span<T> Part(std::size_t i) {
    return numeric_plan_.Bind(numeric_.Span(), i);
  }
  NDArray<T, 1> Vector(std::size_t i) {
    const auto size = response_.Coordinates();
    return {Part(3).subspan(i * size, size), {size}};
  }
  SCFResponseWorkspace<T, Chart> response_;
  SCFCoordinateSpace<T, Chart> space_;
  SolverSpace solver_space_;
  Options options_;
  SolverWorkspacePlan<decltype(solver_space_)> plan_;
  TensorMemoryPlan<T, 4> numeric_plan_;
  Buffer<T> numeric_;
  Buffer<double> diagonal_;
  Buffer<ProgressPoint> progress_;
  Buffer<std::byte> backing_;
  std::optional<SolverWorkspace<decltype(solver_space_)>> work_;
  std::size_t n_, channels_, steps_ = 0;
  std::size_t progress_count_ = 0, progress_next_ = 0;
  bool activated_ = false;
  bool disabled_ = false;
  double radius_ = 0;
};

template <LapackScalar T, class Chart = SCFOrbitalChart>
using SCFAHWorkspace = SCFNewtonWorkspace<T, SCFAHOptions, Chart>;
template <LapackScalar T, class Chart = SCFOrbitalChart>
using SCFTRAHWorkspace = SCFNewtonWorkspace<T, SCFTRAHOptions, Chart>;

// Method-owned preparation after metric rank and occupations are known.
struct SCFAH {
  SCFAHOptions options;
  static SCFAH Automatic(SCFAutoOptions policy = {}) {
    SCFAH result;
    result.options.automatic = policy;
    return result;
  }
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFAHWorkspace<T, SCFOrbitalChartFor<Orbitals>> workspace(
        state.frame, identity, rank, state.channels,
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * state.frame.dimension + i];
        },
        orbitals, allocator, options, limit);
    return iterate(&workspace);
  }
};

template <LapackScalar T, class Chart = SCFOrbitalChart>
using SCFCIAHWorkspace = SCFNewtonWorkspace<T, SCFCIAHOptions, Chart>;

struct SCFCIAH {
  SCFCIAHOptions options;
  static SCFCIAH Automatic(SCFAutoOptions policy = {}) {
    SCFCIAH result;
    result.options.automatic = policy;
    return result;
  }
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFCIAHWorkspace<T, SCFOrbitalChartFor<Orbitals>> workspace(
        state.frame, identity, rank, state.channels,
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * state.frame.dimension + i];
        },
        orbitals, allocator, options, limit);
    return iterate(&workspace);
  }
};

// Method-owned preparation after metric rank and occupations are known.
struct SCFTRAH {
  SCFTRAHOptions options;
  static SCFTRAH Automatic(SCFAutoOptions policy = {}) {
    SCFTRAH result;
    result.options.automatic = policy;
    return result;
  }
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFTRAHWorkspace<T, SCFOrbitalChartFor<Orbitals>> workspace(
        state.frame, identity, rank, state.channels,
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * state.frame.dimension + i];
        },
        orbitals, allocator, options, limit);
    return iterate(&workspace);
  }
};
// Conventional mixing -> SOSCF -> monitored TRAH, with no numerical kernels
// duplicated. Both orbital workspaces are admitted before iteration begins.
template <LapackScalar T>
class SCFAutoWorkspace {
 public:
  template <class Occupation, class Orbitals>
  SCFAutoWorkspace(const AOFrame& frame, const BasisDigest& identity,
                   std::size_t rank, std::size_t channels,
                   Occupation&& occupation, const Orbitals& orbitals,
                   Allocator allocator, SOSCFOptions soscf, SCFTRAHOptions trah,
                   std::size_t limit = kMaxAllocation)
      : options_(soscf),
        newton_(frame, identity, rank, channels, occupation, orbitals,
                allocator, CheckOptions(soscf, trah), limit),
        soscf_(frame.dimension, channels, allocator, soscf, orbitals,
               Remaining(limit)) {}
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this),
                        ArraySizeAdd(newton_.Bytes() - sizeof(newton_),
                                     soscf_.Bytes() - sizeof(soscf_)));
  }
  void Reset() {
    newton_.Reset();
    soscf_.Reset();
    soscf_started_ = false;
  }
  bool PreserveMixingHistoryOnReset() const {
    return !soscf_started_ && newton_.PreserveMixingHistoryOnReset();
  }
  template <class Orbitals>
  void Validate(const SCFProblemView<T>& problem, SCFStateView<T> state,
                const Orbitals& orbitals, const SCFOptions& options) const {
    newton_.Validate(problem, state, orbitals, options);
    soscf_.Validate(problem, state, orbitals, options_);
  }
  template <class State, class Orbitals, class Build, class Density,
            class Energy, class Report, class Response>
  bool TryStep(State state, std::span<T> effective, std::size_t rank,
               const Orbitals& orbitals, Build&& build, Density&& density,
               Energy&& energy, Report& report, double gradient_tolerance,
               Response&& response) {
    if (newton_.TryStep(state, effective, rank, orbitals, build, density,
                        energy, report, gradient_tolerance, response)) {
      return true;
    }
    // Once TRAH has activated, its failure falls back to conventional mixing.
    if (report.newton_activations || report.diis_kind != DIISKind::kCDIIS) {
      return false;
    }
    const auto starts = report.soscf_starts;
    const bool accepted =
        soscf_.TryStep(state, effective, rank, orbitals, build, density, energy,
                       report, gradient_tolerance);
    soscf_started_ |= report.soscf_starts != starts;
    return accepted;
  }

 private:
  static SCFTRAHOptions CheckOptions(const SOSCFOptions& soscf,
                                     SCFTRAHOptions trah) {
    soscf.Validate();
    ArrayRequire(trah.automatic.has_value(), ArrayErrorCode::kLayout);
    return trah;
  }
  std::size_t Remaining(std::size_t limit) const {
    const auto used = ArraySizeAdd(
        newton_.Bytes(), sizeof(*this) - sizeof(newton_) - sizeof(soscf_));
    ArrayRequire(used <= limit, ArrayErrorCode::kWorkspace);
    return limit - used;
  }
  SOSCFOptions options_;
  SCFTRAHWorkspace<T> newton_;
  SCFSOSCFWorkspace<T> soscf_;
  bool soscf_started_ = false;
};

struct SCFAuto {
  SOSCFOptions soscf;
  SCFTRAHOptions trah = SCFTRAH::Automatic().options;
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFAutoWorkspace<T> workspace(
        state.frame, identity, rank, state.channels,
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * state.frame.dimension + i];
        },
        orbitals, allocator, soscf, trah, limit);
    return iterate(&workspace);
  }
};

enum class SCFSpatialSymmetryDomain : std::uint8_t { kPreserve, kRelease };

enum class SCFStabilityStatus : std::uint8_t {
  kInconclusive,
  kNotStationary,
  kUnstable,
  kNoInstabilityFound,
  kDiracSaddle
};

struct SCFStabilityOptions {
  EigenSolverOptions eigen;
  double gradient_tolerance = 1e-6, curvature_tolerance = 1e-6;
  SCFStabilityChannel channel = SCFStabilityChannel::kInternal;
  SCFSpatialSymmetryDomain spatial_symmetry =
      SCFSpatialSymmetryDomain::kPreserve;
  SCFOrbitalDomain orbitals = SCFOrbitalDomain::kReference;
  EigenSolverOptions EigenOptions(std::size_t dimension) const {
    ArrayRequire(spatial_symmetry <= SCFSpatialSymmetryDomain::kRelease &&
                     orbitals <= SCFOrbitalDomain::kDiracStationarity,
                 ArrayErrorCode::kLayout);
    ArrayRequire(channel == SCFStabilityChannel::kInternal ||
                     channel == SCFStabilityChannel::kRHFSpinBreaking ||
                     channel == SCFStabilityChannel::kUHFSpinMixing ||
                     IsImaginaryStabilityChannel(channel),
                 ArrayErrorCode::kLayout);
    ArrayRequire(eigen.nroots > 0 && std::isfinite(gradient_tolerance) &&
                     gradient_tolerance >= 0 &&
                     std::isfinite(curvature_tolerance) &&
                     curvature_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    auto result = eigen;
    result.nroots = std::min(dimension, eigen.nroots);
    result.Validate(dimension);
    return result;
  }
};

struct SCFStabilityDomain {
  SCFOrbitalDomain orbitals = SCFOrbitalDomain::kReference;
  SCFStationarityClass stationarity = SCFStationarityClass::kCallerDefined;
  SCFResponseKind response = SCFResponseKind::kCallerDefined;
  std::uint64_t source_group_convention = 0, working_group_convention = 0;
  std::size_t rank = 0, active_orbitals = 0, real_coordinates = 0;
  BasisDigest electronic_frame{};
  bool constraints_verified = false, within_selected_symmetry = false,
       excludes_post_correction = false;
  bool allow_spatial_breaking = true, allow_spin_breaking = true,
       allow_time_reversal_breaking = true;
};

template <class Method, class Chart, class T>
SCFStabilityDomain SCFSelectedStabilityDomain(const SCFResult<T>& reference,
                                              SCFStabilityOptions options) {
  SCFStabilityDomain domain;
  using Constraint =
      typename ReferenceTraits<typename Method::WaveFunctionType>::Constraint;
  constexpr bool restricted = std::same_as<Constraint, ClosedShell> ||
                              std::same_as<Constraint, HighSpinRohf>;
  domain.constraints_verified = true;
  domain.excludes_post_correction = reference.Report().energy_corrected;
  domain.source_group_convention = reference.Report().point_group.convention;
  domain.working_group_convention =
      options.spatial_symmetry == SCFSpatialSymmetryDomain::kPreserve
          ? domain.source_group_convention
          : 0;
  domain.within_selected_symmetry = domain.working_group_convention != 0;
  domain.allow_spatial_breaking = !domain.within_selected_symmetry;
  domain.allow_spin_breaking =
      !restricted || options.channel == SCFStabilityChannel::kRHFSpinBreaking;
  bool real_paired = restricted && std::same_as<T, double>;
  if constexpr (std::same_as<Constraint, HighSpinRohf>) {
    real_paired = real_paired && std::ranges::equal(reference.Occupations(0),
                                                    reference.Occupations(1));
  }
  domain.allow_time_reversal_breaking =
      !kSCFTimeReversalCoordinates<Chart> &&
      (!real_paired ||
       options.channel == SCFStabilityChannel::kRHFSpinBreaking);
  return domain;
}

template <class Physical>
SCFStabilityDomain SCFPhysicalStabilityDomain(const Physical& physical,
                                              SCFResponseKind kind,
                                              SCFStabilityDomain domain = {}) {
  domain.orbitals = physical.OrbitalDomain();
  domain.stationarity = physical.StationarityClass();
  domain.response = kind;
  domain.electronic_frame = physical.ElectronicFrameIdentity();
  domain.active_orbitals = 0;
  domain.rank = physical.Rank();
  using Chart = typename Physical::OrbitalChart;
  domain.real_coordinates = physical.Coordinates();
  if constexpr (!std::same_as<typename Physical::Scalar, double> &&
                !kSCFRealCoordinates<Chart>) {
    domain.real_coordinates = ArrayMultiply(2, domain.real_coordinates);
  }
  for (std::size_t j = 0; j < physical.Frame().dimension; ++j) {
    domain.active_orbitals += physical.Active(j);
  }
  return domain;
}

struct SCFStabilityReport {
  SCFSpatialSymmetryDomain spatial_symmetry =
      SCFSpatialSymmetryDomain::kPreserve;
  SCFStabilityStatus status = SCFStabilityStatus::kInconclusive;
  EigenSolverReport eigen;
  EigenRootReport root{std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::quiet_NaN(),
                       0,
                       0,
                       SolverStatus::kPartial,
                       false};
  double gradient_norm = std::numeric_limits<double>::quiet_NaN();
  bool mode_valid = false;
  SCFStabilityChannel channel = SCFStabilityChannel::kInternal;
  SCFStabilityDomain domain;
  double dirac_sea_weight = 0;
};

inline auto SCFReportFields(SCFStabilityReport& r) {
  auto& e = r.eigen;
  auto& s = e.solve;
  auto& w = s.work;
  auto& t = s.timings;
  auto& d = r.domain;
  return std::tuple_cat(
      std::tie(r.spatial_symmetry, r.status, r.gradient_norm, r.mode_valid,
               r.channel, r.dirac_sea_weight, r.root.value, r.root.residual,
               r.root.scale, r.root.threshold, r.root.status, r.root.verified,
               e.termination, e.available_roots, e.converged_roots,
               e.hermitian_defect, e.backend_info,
               e.single_start_multiplicity_limited, s.status, s.profile,
               s.iterations, s.restarts, s.backing_bytes, s.result_bytes,
               s.metadata_bytes, s.capacity, s.last_verified_iteration,
               s.initial_residual, s.true_residual, s.estimated_residual,
               s.last_verified_residual, s.tolerance_scale, s.threshold,
               s.estimated_kind, s.final_verified, s.output_valid, w.a_calls,
               w.a_vectors, w.p_calls, w.p_vectors, w.b_calls, w.b_vectors,
               w.adjoint_calls, w.reductions, w.norms, w.verification_vectors,
               w.denominator_corrections, t.action, t.preconditioner,
               t.orthogonalization, t.projection, t.small_matrix, t.restart,
               t.verification, d.orbitals, d.stationarity, d.response,
               d.source_group_convention, d.working_group_convention, d.rank,
               d.active_orbitals, d.real_coordinates, d.constraints_verified,
               d.within_selected_symmetry, d.excludes_post_correction,
               d.allow_spatial_breaking, d.allow_spin_breaking,
               d.allow_time_reversal_breaking),
      std::apply([](auto&... word) { return std::tie(word...); },
                 d.electronic_frame));
}

// A displacement is not a converged SCF result or a stability certificate.
struct SCFStabilityStepOptions {
  std::size_t max_trials = 16;
  bool allow_gradient_descent = false;
  double max_step = .2, minimum_step = 1e-6, decrease_fraction = .1;
  void Validate() const {
    ArrayRequire(max_trials > 0, ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(max_step) && std::isfinite(minimum_step) &&
                     max_step >= minimum_step && minimum_step > 0 &&
                     std::isfinite(decrease_fraction) &&
                     decrease_fraction > 0 && decrease_fraction < 1,
                 ArrayErrorCode::kNumeric);
  }
};

struct SCFStabilityStepReport {
  SCFStabilityReport stability;
  bool accepted = false;
  std::size_t evaluations = 0;
  double energy = 0, step = 0;
  double directional_derivative = 0;
};

// Trial owns the physical rotation and exact energy evaluation; the caller
// restores its reference orbitals on rejection or an exception.
template <class Trial>
void BacktrackSCFStability(SCFStabilityStepReport& report,
                           SCFStabilityStepOptions options, Trial&& trial) {
  options.Validate();
  ArrayRequire(!report.accepted && report.evaluations == 0 &&
                   std::isfinite(report.energy),
               ArrayErrorCode::kNumeric);
  const bool first_order =
      options.allow_gradient_descent &&
      report.stability.status == SCFStabilityStatus::kNotStationary &&
      std::isfinite(report.directional_derivative) &&
      report.directional_derivative < 0;
  if (!first_order &&
      (report.stability.status != SCFStabilityStatus::kUnstable ||
       !report.stability.mode_valid)) {
    return;
  }
  const double reference_energy = report.energy;
  for (double length = options.max_step;
       length >= options.minimum_step &&
       report.evaluations < options.max_trials;
       length *= .5) {
    for (double sign : {1., -1.}) {
      if (first_order && sign < 0) {
        break;
      }
      if (report.evaluations == options.max_trials) {
        break;
      }
      ++report.evaluations;
      const double energy = trial(sign * length);
      const double required =
          options.decrease_fraction *
          (first_order ? -report.directional_derivative * length
                       : -.5 * report.stability.root.value * length * length);
      if (std::isfinite(energy) && energy < reference_energy &&
          reference_energy - energy >= required) {
        report.accepted = true;
        report.energy = energy;
        report.step = sign * length;
        return;
      }
    }
  }
}

// The imaginary tangent has one real degree of freedom per complex slot.
template <LapackScalar T, class Chart = SCFOrbitalChart>
class SCFStabilitySpace : public SCFCoordinateSpace<T, Chart> {
 public:
  SCFStabilitySpace(std::size_t size, SCFStabilityChannel channel)
      : SCFCoordinateSpace<T, Chart>(size),
        imaginary_(IsImaginaryStabilityChannel(channel)) {
    ArrayRequire(!imaginary_ ||
                     (!std::same_as<T, double> && !kSCFRealCoordinates<Chart>),
                 ArrayErrorCode::kLayout);
  }
  std::size_t Dimension() const {
    return imaginary_ ? this->StorageElements(1)
                      : SCFCoordinateSpace<T, Chart>::Dimension();
  }
  void Project(NDArray<T, 1> vector) const {
    if constexpr (kSCFRealCoordinates<Chart>) {
      SCFCoordinateSpace<T, Chart>::Project(vector);
    }
    if constexpr (!std::same_as<T, double>) {
      if (imaginary_) {
        for (std::size_t i = 0; i < vector.Size(); ++i) {
          const auto value = vector.At({i});
          ArrayRequire(
              std::isfinite(value.real()) && std::isfinite(value.imag()),
              ArrayErrorCode::kNumeric);
          vector.At({i}) = T(0, value.imag());
        }
      }
    }
  }

 private:
  bool imaginary_;
};

// Searches the supplied physical chart, not omitted external channels. A
// converged positive Ritz root cannot exclude an unsearched invariant space.
template <LapackScalar T, class DomainChart = SCFOrbitalChart>
class SCFStabilityWorkspace {
 public:
  SCFStabilityWorkspace(std::size_t coordinates, Allocator allocator,
                        SCFStabilityOptions options = {},
                        std::size_t limit = kMaxAllocation)
      : space_(coordinates, options.channel),
        options_(options),
        eigen_options_(options.EigenOptions(space_.Dimension())),
        plan_(EigenWorkspace(space_, eigen_options_)) {
    numeric_plan_.Add(std::array{
        space_.StorageElements(ArraySizeAdd(1, eigen_options_.nroots))});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto numeric = numeric_plan_.Allocate(allocator);
    auto backing = plan_.Allocate(allocator);
    if (!numeric || !backing) {
      throw std::bad_alloc();
    }
    numeric_ = std::move(numeric.Value());
    backing_ = std::move(backing.Value());
    values_ = AllocateSolverBuffer<double>(allocator, eigen_options_.nroots);
    roots_ =
        AllocateSolverBuffer<EigenRootReport>(allocator, eigen_options_.nroots);
    std::fill(roots_.Span().begin(), roots_.Span().end(),
              SCFStabilityReport{}.root);
    work_.emplace(plan_, space_, backing_.Span());
  }
  SCFStabilityWorkspace(std::size_t coordinates, Allocator allocator,
                        SCFStabilityOptions options, SCFStabilityDomain domain,
                        std::size_t limit = kMaxAllocation)
      : SCFStabilityWorkspace(coordinates, allocator, options, limit) {
    domain_ = domain;
  }
  ~SCFStabilityWorkspace() = default;
  SCFStabilityWorkspace(const SCFStabilityWorkspace&) = delete;
  SCFStabilityWorkspace& operator=(const SCFStabilityWorkspace&) = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(ArraySizeAdd(numeric_plan_.Bytes(), plan_.Bytes()),
                     ArrayMultiply(eigen_options_.nroots,
                                   sizeof(double) + sizeof(EigenRootReport))));
  }
  // Borrowed diagnostics, overwritten by the next analysis.
  std::span<const EigenRootReport> Roots() const& {
    return roots_.Span();
  }
  std::span<const EigenRootReport> Roots() const&& = delete;
  template <class Chart, class Response, class P = IdentityPreconditioner>
  SCFStabilityReport AnalyzeInto(SCFResponseWorkspace<T, Chart>& physical,
                                 Response&& response,
                                 NDArray<const T, 2> initial,
                                 NDArray<T, 1> mode, P&& preconditioner = {}) {
    const auto response_kind = SCFResponseKindOf(response);
    ArrayRequire(response_kind != SCFResponseKind::kFixedPointJacobian,
                 ArrayErrorCode::kLayout);
    ArrayRequire(physical.Coordinates() == space_.StorageElements(1),
                 ArrayErrorCode::kShape);
    space_.ValidateBlock(initial);
    space_.ValidateVector(mode);
    physical.ValidateVectorOutput(mode);
    ArrayRequire(kSCFRealCoordinates<DomainChart> == kSCFRealCoordinates<Chart>,
                 ArrayErrorCode::kLayout);
    if constexpr (kSCFRealCoordinates<DomainChart>) {
      for (std::size_t i = 0; i < initial.shape()[0]; ++i) {
        for (std::size_t j = 0; j < initial.shape()[1]; ++j) {
          ArrayRequire(std::imag(initial.At({i, j})) == 0,
                       ArrayErrorCode::kLayout);
        }
      }
    }
    if (IsImaginaryStabilityChannel(options_.channel)) {
      ArrayRequire(std::same_as<std::remove_cvref_t<P>, IdentityPreconditioner>,
                   ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < initial.shape()[0]; ++i) {
        for (std::size_t j = 0; j < initial.shape()[1]; ++j) {
          ArrayRequire(std::real(initial.At({i, j})) == 0,
                       ArrayErrorCode::kLayout);
        }
      }
    }
    ArrayRequire(!initial.Overlaps(mode), ArrayErrorCode::kAliasing);
    ArrayRequire(initial.shape()[1] <= std::min(space_.Dimension(),
                                                eigen_options_.max_subspace) &&
                     (initial.shape()[1] || !space_.Dimension()),
                 ArrayErrorCode::kShape);
    for (auto bytes :
         {std::as_bytes(numeric_.Span()), std::as_bytes(backing_.Span()),
          std::as_bytes(values_.Span()), std::as_bytes(roots_.Span()),
          std::as_bytes(std::span(this, 1)),
          std::as_bytes(std::span(&physical, 1))}) {
      ArrayCheckScratch(bytes, initial, mode);
    }
    const auto vectors = space_.Bind(numeric_plan_.Bind(numeric_.Span(), 0),
                                     ArraySizeAdd(1, eigen_options_.nroots));
    const auto gradient = space_.Column(vectors, 0);
    const auto trial = space_.Slice(vectors, 1, eigen_options_.nroots);
    ValidateSolverPreconditioner(preconditioner, space_, trial, *work_);
    // Cover gradient preparation as well as the nested eigensolve.
    const BlasThreadScope threads(SolverThreads(eigen_options_.execution));
    SCFStabilityReport report;
    report.domain =
        SCFPhysicalStabilityDomain(physical, response_kind, domain_);
    report.domain.real_coordinates = space_.Dimension();
    report.channel = options_.channel;
    report.spatial_symmetry = options_.spatial_symmetry;
    std::fill(roots_.Span().begin(), roots_.Span().end(), report.root);
    report.eigen.solve.output_valid = false;
    physical.GradientInto(gradient);
    report.gradient_norm = space_.Norm(gradient);
    if (!std::isfinite(report.gradient_norm)) {
      report.eigen.solve.status = SolverStatus::kNonfinite;
      return report;
    }
    if (report.gradient_norm > options_.gradient_tolerance) {
      report.status = SCFStabilityStatus::kNotStationary;
      return report;
    }
    const auto linearization = physical.Linearize(response);
    report.eigen = DavidsonInto(
        space_,
        [&](auto x, auto y) {
          linearization(x, y);
          space_.Project(y);
        },
        std::forward<P>(preconditioner), initial, values_.Span(), trial,
        roots_.Span(), eigen_options_, *work_);
    if (eigen_options_.nroots) {
      report.root = roots_.Span()[0];
    }
    const auto termination = report.eigen.termination;
    const bool normal_stop = termination == SolverStatus::kConverged ||
                             termination == SolverStatus::kIterationLimit ||
                             termination == SolverStatus::kStagnation ||
                             termination == SolverStatus::kBreakdown;
    // One verified negative direction suffices, even when higher roots lag.
    const bool negative =
        report.root.verified && report.root.value + report.root.residual <
                                    -options_.curvature_tolerance;
    if (!normal_stop || !report.eigen.solve.output_valid ||
        (space_.Dimension() && !report.root.verified) ||
        (report.eigen.solve.status != SolverStatus::kConverged && !negative)) {
      return report;
    }
    if (space_.Dimension()) {
      space_.Copy(space_.Column(trial, 0), mode);
      // The true residual bounds uncertainty in the normalized Rayleigh value.
      if (negative) {
        report.status = SCFStabilityStatus::kUnstable;
      } else if (report.root.value - report.root.residual >=
                 -options_.curvature_tolerance) {
        report.status = SCFStabilityStatus::kNoInstabilityFound;
      }
    } else {
      report.status = SCFStabilityStatus::kNoInstabilityFound;
    }
    report.mode_valid = true;
    if (physical.OrbitalDomain() == SCFOrbitalDomain::kDiracStationarity) {
      report.dirac_sea_weight = physical.DiracSeaWeight(mode.AsConst());
      if (negative && report.dirac_sea_weight > 1e-8) {
        report.status = SCFStabilityStatus::kDiracSaddle;
      }
    }
    if (response_kind == SCFResponseKind::kApproximateHessian) {
      report.status = SCFStabilityStatus::kInconclusive;
    }
    return report;
  }

  // Evaluate must synchronously return the true energy at the supplied
  // orbitals, with the same occupations/Hamiltonian, using caller-prepared
  // scratch. It must not rebase physical. On rejection/exception coefficients
  // are restored to the reference; callback-owned density/Fock scratch is not
  // transactional.
  template <class Chart, class Response, class Evaluate>
  SCFStabilityStepReport DescendInto(
      SCFResponseWorkspace<T, Chart>& physical, Response&& response,
      NDArray<const T, 2> initial, NDArray<T, 1> mode,
      NDArray<T, 3> coefficients, double reference_energy, Evaluate&& evaluate,
      SCFStabilityStepOptions options = {}) {
    ArrayRequire(physical.AllowsMinimumSearch(), ArrayErrorCode::kLayout);
    ArrayRequire(options_.channel == SCFStabilityChannel::kInternal ||
                     options_.channel == SCFStabilityChannel::kUHFSpinMixing ||
                     IsImaginaryStabilityChannel(options_.channel),
                 ArrayErrorCode::kLayout);
    options.Validate();
    ArrayRequire(!options.allow_gradient_descent ||
                     options_.channel == SCFStabilityChannel::kInternal,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(reference_energy), ArrayErrorCode::kNumeric);
    space_.ValidateVector(mode);
    ArrayCheckOutput(coefficients, initial, mode);
    for (auto bytes :
         {std::as_bytes(numeric_.Span()), std::as_bytes(backing_.Span()),
          std::as_bytes(values_.Span()), std::as_bytes(roots_.Span()),
          std::as_bytes(std::span(this, 1))}) {
      ArrayCheckScratch(bytes, coefficients, initial, mode);
    }
    const auto vectors = space_.Bind(numeric_plan_.Bind(numeric_.Span(), 0),
                                     ArraySizeAdd(1, eigen_options_.nroots));
    const auto step = space_.Column(vectors, 0);
    space_.Fill(step, 0.);
    physical.ValidateRotation(step.AsConst(), coefficients);
    SCFStabilityStepReport report;
    report.energy = reference_energy;
    report.stability = AnalyzeInto(physical, response, initial, mode);
    space_.Fill(step, 0.);
    physical.RotateInto(step.AsConst(), coefficients);
    const bool first_order =
        options.allow_gradient_descent &&
        report.stability.status == SCFStabilityStatus::kNotStationary;
    if (first_order) {
      physical.GradientInto(step);
      CopyInto(step.AsConst(), mode, T(-1 / report.stability.gradient_norm));
      report.directional_derivative = -report.stability.gradient_norm;
    }
    if (!first_order &&
        (report.stability.status != SCFStabilityStatus::kUnstable ||
         !report.stability.mode_valid)) {
      return report;
    }
    const auto restore = [&] {
      space_.Fill(step, 0.);
      physical.RotateInto(step.AsConst(), coefficients);
    };
    try {
      BacktrackSCFStability(report, options, [&](double length) {
        CopyInto(mode.AsConst(), step, T(length));
        physical.RotateInto(step.AsConst(), coefficients);
        return evaluate(coefficients.AsConst());
      });
    } catch (...) {
      restore();
      throw;
    }
    if (!report.accepted) {
      restore();
    }
    return report;
  }

 private:
  SCFStabilitySpace<T, DomainChart> space_;
  SCFStabilityOptions options_;
  SCFStabilityDomain domain_;
  EigenSolverOptions eigen_options_;
  SolverWorkspacePlan<decltype(space_)> plan_;
  TensorMemoryPlan<T, 1> numeric_plan_;
  Buffer<T> numeric_;
  Buffer<double> values_;
  Buffer<EigenRootReport> roots_;
  Buffer<std::byte> backing_;
  std::optional<SolverWorkspace<decltype(space_)>> work_;
};

// Shared scientific preparation for explicit stability backends. The borrowed
// physical chart and response are valid only during consume; available excludes
// their admitted storage. Decorators must match the reference Hamiltonian.
template <class Method, class Response, class Consume, class... OneBody>
auto WithSCFPhysicalChart(const Method& method,
                          const SCFResult<typename Method::Scalar>& reference,
                          Response&& response, std::size_t available,
                          Consume&& consume, SCFStabilityOptions options,
                          const OneBody&... hamiltonian) {
  using T = typename Method::Scalar;
  ArrayRequire(options.orbitals <= SCFOrbitalDomain::kDiracStationarity &&
                   (options.orbitals == SCFOrbitalDomain::kReference ||
                    (reference.Frame().layout == AOFrameLayout::kRkb &&
                     options.channel == SCFStabilityChannel::kInternal)),
               ArrayErrorCode::kLayout);
  (
      [&] {
        if constexpr (requires { hamiltonian.ValidateStability(options); }) {
          hamiltonian.ValidateStability(options);
        }
      }(),
      ...);

  const auto allocator = reference.Molecule().GetAllocator();
  const auto execute = [&](const auto& orbitals, std::size_t remaining) {
    SCFResponseWorkspace<T,
                         SCFOrbitalChartFor<std::decay_t<decltype(orbitals)>>>
        physical(reference, orbitals, options.orbitals, allocator, remaining);
    ArrayRequire(physical.Bytes() <= remaining, ArrayErrorCode::kWorkspace);
    return consume(physical, response, remaining - physical.Bytes());
  };
  if constexpr (sizeof...(OneBody) == 1 && (requires {
                  hamiltonian.WithOrbitals(reference.Molecule(), method,
                                           std::size_t{}, execute);
                } && ...)) {
    if (options.spatial_symmetry == SCFSpatialSymmetryDomain::kPreserve) {
      ArrayRequire(options.channel == SCFStabilityChannel::kInternal,
                   ArrayErrorCode::kLayout);
      const auto free = reference.Molecule().ResourceOwner()->AvailableBytes();
      const auto consume_orbitals = [&](const auto& orbitals,
                                        std::size_t bytes) {
        ArrayRequire(bytes <= available, ArrayErrorCode::kWorkspace);
        orbitals.PrepareReference(reference);
        return execute(orbitals, available - bytes);
      };
      if constexpr (requires { method.ReferenceOrbitals(); }) {
        const auto prepared = method.ReferenceOrbitals();
        if constexpr (requires {
                        method.WithOrbitals(reference.Molecule(),
                                            hamiltonian...,
                                            free - std::min(free, available),
                                            consume_orbitals, prepared);
                      }) {
          return method.WithOrbitals(reference.Molecule(), hamiltonian...,
                                     free - std::min(free, available),
                                     consume_orbitals, prepared);
        } else {
          return method.WithOrbitals(reference.Molecule(), hamiltonian...,
                                     free - std::min(free, available),
                                     consume_orbitals);
        }
      } else {
        return method.WithOrbitals(reference.Molecule(), hamiltonian...,
                                   free - std::min(free, available),
                                   consume_orbitals);
      }
    }
  } else {
    ArrayRequire(
        !reference.Report().point_group.active ||
            options.spatial_symmetry == SCFSpatialSymmetryDomain::kRelease,
        ArrayErrorCode::kLayout);
  }
  if (IsImaginaryStabilityChannel(options.channel)) {
    ArrayRequire(
        (SCFReferenceIs<Method, GeneralSpinor, SpatialAo, T>() &&
         options.channel == SCFStabilityChannel::kUHFRealToComplex) ||
            (SCFReferenceIs<Method, ClosedShell, SpatialAo, T>() &&
             options.channel == SCFStabilityChannel::kRHFRealToComplex),
        ArrayErrorCode::kLayout);
    if constexpr (SCFReferenceIs<Method, GeneralSpinor, SpatialAo,
                                 std::complex<double>>()) {
      return execute(SCFRealToComplexOrbitals<true>(reference), available);
    } else if constexpr (SCFReferenceIs<Method, ClosedShell, SpatialAo,
                                        std::complex<double>>()) {
      return execute(SCFRealToComplexOrbitals<false>(reference), available);
    } else {
      ArrayRequire(false, ArrayErrorCode::kLayout);
    }
  }
  if (options.channel == SCFStabilityChannel::kUHFSpinMixing) {
    if constexpr (SCFReferenceIs<Method, GeneralSpinor, SpatialAo,
                                 std::complex<double>>()) {
      return execute(SCFSpinMixingOrbitals(reference), available);
    } else {
      ArrayRequire(false, ArrayErrorCode::kLayout);
    }
  }
  if constexpr (std::same_as<SCFOrbitalChartFor<Method>,
                             SCFKramersOrbitalChart>) {
    static_assert(sizeof...(OneBody) == 1,
                  "KRHF requires its explicit Hamiltonian");
    const auto free = reference.Molecule().ResourceOwner()->AvailableBytes();
    return method.WithOrbitals(
        reference.Molecule(), hamiltonian..., free - std::min(free, available),
        [&](const auto& orbitals, std::size_t prepared_bytes) {
          ArrayRequire(prepared_bytes <= available, ArrayErrorCode::kWorkspace);
          return execute(orbitals, available - prepared_bytes);
        });
  } else if constexpr (requires { method.ReferenceOrbitals(); }) {
    return execute(method.ReferenceOrbitals(), available);
  } else {
    return execute(method, available);
  }
}

template <class Method, class Consume, class... OneBody>
auto WithSCFPhysicalResponse(
    const Method& method, const SCFResult<typename Method::Scalar>& reference,
    Consume&& consume, SCFStabilityOptions options, std::size_t limit,
    const OneBody&... hamiltonian) {
  const auto prepare = [&](auto&& response, std::size_t available) {
    return WithSCFPhysicalChart(method, reference, response, available,
                                std::forward<Consume>(consume), options,
                                hamiltonian...);
  };
  ArrayRequire(options.channel == SCFStabilityChannel::kInternal ||
                   options.channel == SCFStabilityChannel::kRHFSpinBreaking ||
                   options.channel == SCFStabilityChannel::kUHFSpinMixing ||
                   IsImaginaryStabilityChannel(options.channel),
               ArrayErrorCode::kLayout);
  ArrayRequire(options.spatial_symmetry <= SCFSpatialSymmetryDomain::kRelease,
               ArrayErrorCode::kLayout);
  if (options.channel == SCFStabilityChannel::kRHFSpinBreaking) {
    if constexpr (SCFReferenceIs<Method, ClosedShell, SpatialAo, double>() ||
                  requires { typename Method::SpinBreakingResponse; }) {
      return method
          .template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
              reference, prepare, limit, hamiltonian...);
    } else {
      ArrayRequire(false, ArrayErrorCode::kLayout);
    }
  }
  return method.WithResponse(reference, prepare, limit, hamiltonian...);
}

template <class Method, class Consume, class... OneBody>
void WithSCFPhysicalResponse(
    ExecutionContext& context, const Method& method,
    const SCFResult<typename Method::Scalar>& reference, Consume&& consume,
    SCFStabilityOptions options, std::size_t limit,
    const OneBody&... hamiltonian) {
  context.Validate([&] {
    ArrayRequire(
        options.channel <= SCFStabilityChannel::kRHFRealToComplex &&
            options.spatial_symmetry <= SCFSpatialSymmetryDomain::kRelease,
        ArrayErrorCode::kLayout);
    if constexpr (!(SCFReferenceIs<Method, ClosedShell, SpatialAo, double>() ||
                    requires { typename Method::SpinBreakingResponse; })) {
      ArrayRequire(options.channel != SCFStabilityChannel::kRHFSpinBreaking,
                   ArrayErrorCode::kLayout);
    }
  });
  const auto prepare = [&](const auto& response, std::size_t available) {
    WithSCFPhysicalChart(method, reference, response, available,
                         std::forward<Consume>(consume), options,
                         hamiltonian...);
  };
  if (options.channel == SCFStabilityChannel::kRHFSpinBreaking) {
    if constexpr (SCFReferenceIs<Method, ClosedShell, SpatialAo, double>() ||
                  requires { typename Method::SpinBreakingResponse; }) {
      method.template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
          context, reference, prepare, limit, hamiltonian...);
      return;
    }
  }
  method.WithResponse(context, reference, prepare, limit, hamiltonian...);
}

// Preserve the actual backend chart without making the binding an orbital
// policy. Its model and all prepared views are borrowed only through consume.
template <class H, class W, class Backend, class Model, class Consume>
auto WithSCFPhysicalResponse(
    const BoundElectronicSCF<H, W, Backend, Model>& method,
    const SCFResult<typename Backend::Scalar>& reference, Consume&& consume,
    SCFStabilityOptions options, std::size_t limit) {
  return method.WithPhysicalResponse(reference, std::forward<Consume>(consume),
                                     options, limit);
}

template <class H, class W, class Backend, class Model, class Consume>
void WithSCFPhysicalResponse(
    ExecutionContext& context,
    const BoundElectronicSCF<H, W, Backend, Model>& method,
    const SCFResult<typename Backend::Scalar>& reference, Consume&& consume,
    SCFStabilityOptions options, std::size_t limit) {
  method.WithPhysicalResponse(context, reference,
                              std::forward<Consume>(consume), options, limit);
}

// Value-only diagnostic. The expert AnalyzeInto API also publishes the mode.
template <class Method, class Physical, class Response, class Consume>
auto WithSCFStabilityWorkspace(
    const SCFResult<typename Method::Scalar>& reference, Physical& physical,
    Response&& response, std::size_t remaining, Consume&& consume,
    SCFStabilityOptions options) {
  using T = typename Method::Scalar;
  const auto allocator = reference.Molecule().GetAllocator();
  const auto size = physical.Coordinates();
  using Chart = SCFOrbitalChartFor<std::remove_cvref_t<decltype(physical)>>;
  SCFStabilitySpace<T, Chart> space(size, options.channel);
  const auto eigen = options.EigenOptions(space.Dimension());
  const auto columns =
      std::min({space.Dimension(), std::max(eigen.block_size, eigen.nroots),
                eigen.max_subspace});
  const auto count = space.StorageElements(ArraySizeAdd(columns, 1));
  const auto bytes = ArrayMultiply(count, sizeof(T));
  ArrayRequire(bytes <= remaining, ArrayErrorCode::kWorkspace);
  const auto domain =
      SCFSelectedStabilityDomain<Method, Chart>(reference, options);
  SCFStabilityWorkspace<T, Chart> stability(size, allocator, options, domain,
                                            remaining - bytes);
  auto storage = AllocateSolverBuffer<T>(allocator, count);
  const auto initial = space.Bind(storage.Span(), columns);
  const NDArray<T, 1> mode(
      storage.Span().subspan(space.StorageElements(columns)), {size});
  for (std::size_t k = 0; k < columns; ++k) {
    for (std::size_t i = 0; i < size; ++i) {
      T value{};
      if (columns == space.Dimension()) {
        if (k == i) {
          value = 1;
        }
        if constexpr (!std::same_as<T, double>) {
          if (k == size + i) {
            value = T(0, 1);
          }
        }
      } else {
        value =
            std::sin(static_cast<double>(i + 1) * static_cast<double>(k + 1));
        if constexpr (!std::same_as<T, double>) {
          value += T(0, std::cos(static_cast<double>(i + 2) *
                                 static_cast<double>(k + 1)));
        }
      }
      if constexpr (!std::same_as<T, double>) {
        if (IsImaginaryStabilityChannel(options.channel)) {
          value = T(0, std::real(value));
        }
      }
      initial.At({i, k}) = value;
    }
    space.Project(space.Column(initial, k));
  }
  return consume(physical, stability, response, initial.AsConst(), mode);
}

template <class Method, class Consume, class... OneBody>
auto WithSCFStability(const Method& method,
                      const SCFResult<typename Method::Scalar>& reference,
                      Consume&& consume, SCFStabilityOptions options,
                      std::size_t limit, const OneBody&... hamiltonian) {
  return WithSCFPhysicalResponse(
      method, reference,
      [&](auto& physical, auto&& response, std::size_t remaining) {
        return WithSCFStabilityWorkspace<Method>(
            reference, physical, response, remaining,
            std::forward<Consume>(consume), options);
      },
      options, limit, hamiltonian...);
}

template <class Method, class... OneBody>
SCFStabilityReport AnalyzeStability(
    const Method& method, const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options = {}, const OneBody&... hamiltonian) {
  return WithSCFStability(
      method, reference,
      [](auto& physical, auto& work, auto&& response, auto initial, auto mode) {
        return work.AnalyzeInto(physical, response, initial, mode);
      },
      options, kMaxAllocation, hamiltonian...);
}

// Collective diagnostic. Root selects the solver controls and publishes the
// field-wise report after every rank leaves the response service.
template <class Method, class... OneBody>
SCFStabilityReport AnalyzeStability(
    ExecutionContext& context, const Method& method,
    const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options = {}, const OneBody&... hamiltonian) {
  SCFStabilityReport report;
  WithSCFPhysicalResponse(
      context, method, reference,
      [&](auto& physical, const auto& response, std::size_t remaining) {
        report = WithSCFStabilityWorkspace<Method>(
            reference, physical, response, remaining,
            [](auto& p, auto& work, const auto& r, auto initial, auto mode) {
              return work.AnalyzeInto(p, r, initial, mode);
            },
            options);
      },
      options, kMaxAllocation, hamiltonian...);
  SCFReportWireFor<SCFStabilityReport> wire;
  CollectivePhase(context, [&] {
    if (context.Rank() == 0) {
      wire.Encode(report);
    }
  });
  context.Broadcast(std::span(wire.words), 0);
  context.Validate([&] { report = wire.Decode(); });
  return report;
}

// Owns a restart density and orbitals; the reference retains scientific
// metadata.
template <LapackScalar T>
struct SCFStabilityResult {
  SCFResult<T> reference;
  Buffer<T> coefficients, density;
  SCFStabilityStepReport step;
  std::size_t Channels() const {
    return step.stability.channel == SCFStabilityChannel::kRHFSpinBreaking
               ? 2
               : reference.Channels();
  }
  DensityView<T> Density(std::size_t channel = 0) const& {
    ArrayRequire(channel < Channels(), ArrayErrorCode::kBounds);
    const auto n = reference.Frame().dimension, square = ArrayMultiply(n, n);
    ArrayRequire(density.Size() == ArrayMultiply(Channels(), square),
                 ArrayErrorCode::kShape);
    return {reference.Frame(),
            NDArray<const T, 2>(
                density.Span().subspan(channel * square, square), {n, n}),
            DensitySymmetry::kHermitian};
  }
  DensityView<T> Density(std::size_t = 0) const&& = delete;
};

struct SCFStableOPTOptions {
  SCFStabilityOptions stability;
  SCFStabilityStepOptions step;
  std::size_t max_cycles = 10;
};
enum class SCFStableOPTStatus : std::uint8_t {
  kNoInstabilityFound,
  kInconclusive,
  kStepRejected,
  kSCFFailed,
  kIterationLimit
};
template <LapackScalar T>
struct SCFStableOPTResult {
  SCFResult<T> result;
  SCFStabilityReport stability;
  SCFReport last_scf;
  SCFStableOPTStatus status = SCFStableOPTStatus::kInconclusive;
  std::size_t cycles = 0, energy_evaluations = 0, exact_fock_calls = 0,
              hessian_calls = 0;
  std::optional<SCFStabilityReport> external_stability = std::nullopt;
  std::size_t external_jk_calls = 0;
  bool changed_method = false;
};

template <class Method, class WithStability, class... OneBody>
SCFStabilityResult<double> PrepareSpinBreakingRestartUsing(
    [[maybe_unused]] const Method& method, const SCFResult<double>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    std::size_t limit, WithStability&& with_stability,
    const OneBody&... hamiltonian) {
  step_options.Validate();
  ArrayRequire(options.channel == SCFStabilityChannel::kRHFSpinBreaking &&
                   reference.Channels() == 1,
               ArrayErrorCode::kLayout);
  const auto n = reference.Frame().dimension, rank = reference.Report().rank;
  std::size_t occupied = 0;
  for (const auto value : reference.Occupations()) {
    ArrayRequire(value == 0 || value == 2, ArrayErrorCode::kNumeric);
    occupied += value == 2;
  }
  const auto size = ArrayMultiply(occupied, rank - occupied);
  const auto square = ArrayMultiply(n, n), count = ArrayMultiply(2, square);
  const auto bytes = ArrayMultiply(ArraySizeAdd(ArrayMultiply(7, square), size),
                                   sizeof(double));
  ArrayRequire(ArraySizeAdd(bytes, reference.Bytes()) <= limit,
               ArrayErrorCode::kWorkspace);
  const auto allocator = reference.Molecule().GetAllocator();
  SCFStabilityResult<double> result{
      reference,
      AllocateSolverBuffer<double>(allocator, count),
      AllocateSolverBuffer<double>(allocator, count),
      {}};
  auto storage = AllocateSolverBuffer<double>(
      allocator, ArraySizeAdd(ArrayMultiply(3, square), size));
  const auto matrix = [&](std::size_t slot) {
    return NDArray<double, 2>(storage.Span().subspan(slot * square, square),
                              {n, n});
  };
  const auto sum = matrix(0), difference = matrix(1), potential = matrix(2);
  const NDArray<double, 1> step(storage.Span().subspan(3 * square), {size});
  const auto coefficients = [&](std::size_t channel) {
    return NDArray<double, 3>(
        result.coefficients.Span().subspan(channel * square, square),
        {1, n, n});
  };
  const auto make_density = [&] {
    for (std::size_t h = 0; h < 2; ++h) {
      const NDArray<const double, 2> c(coefficients(h).Storage(), {n, n});
      FillInto(sum, 0.);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < rank; ++j) {
          sum.At({i, j}) = c.At({i, j}) * (.5 * reference.Occupations()[j]);
        }
      }
      MatmulInto(
          sum, c.Adjoint(),
          NDArray<double, 2>(result.density.Span().subspan(h * square, square),
                             {n, n}));
    }
  };
  result.step = with_stability(
      [&](auto& physical, auto& work, auto&& response, auto initial,
          auto mode) {
        SCFStabilityStepReport report;
        if constexpr (requires {
                        response.CoulombInto(sum.AsConst(), potential);
                      }) {
          ArrayRequire(physical.Coordinates() == size, ArrayErrorCode::kShape);
          report.energy = reference.Report().VariationalEnergy();
          report.stability =
              work.AnalyzeInto(physical, response, initial, mode);
          const auto rotate = [&](double length) {
            if (length == 0) {
              FillInto(step, 0.);
            } else {
              CopyInto(mode.AsConst(), step, length);
            }
            physical.RotateInto(step.AsConst(), coefficients(0));
            CopyInto(step.AsConst(), step, -1.);
            physical.RotateInto(step.AsConst(), coefficients(1));
            make_density();
          };
          rotate(0);
          const auto trial = [&](double length) {
            rotate(length);
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                const double a = result.density.Span()[i * n + j],
                             b = result.density.Span()[square + i * n + j];
                sum.At({i, j}) = a + b;
                difference.At({i, j}) = a - b;
              }
            }
            double energy =
                SCFClassicalEnergy(reference.Molecule().View(), hamiltonian...);
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                energy += sum.At({i, j}) * reference.Hcore().At({j, i});
              }
            }
            const auto add = [&](auto density) {
              for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  energy += .5 * density.At({i, j}) * potential.At({j, i});
                }
              }
            };
            response.CoulombInto(sum.AsConst(), potential);
            add(sum);
            for (const auto density : {sum, difference}) {
              response(reference.Frame(),
                       NDArray<const double, 3>(density.Storage(), {1, n, n}),
                       NDArray<double, 3>(potential.Storage(), {1, n, n}));
              add(density);
            }
            return energy;
          };
          try {
            BacktrackSCFStability(report, step_options, trial);
          } catch (...) {
            rotate(0);
            throw;
          }
          if (!report.accepted) {
            rotate(0);
          }
        } else {
          ArrayRequire(false, ArrayErrorCode::kLayout);
        }
        return report;
      },
      limit - bytes);
  return result;
}

template <class Method, class WithStability, class... OneBody>
auto PrepareStabilityRestartUsing(
    const Method& method, const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    std::size_t limit, WithStability&& with_stability,
    const OneBody&... hamiltonian) {
  using T = typename Method::Scalar;
  if constexpr (SCFReferenceIs<Method, ClosedShell, SpatialAo, double>() ||
                requires { typename Method::SpinBreakingResponse; }) {
    if (options.channel == SCFStabilityChannel::kRHFSpinBreaking) {
      return PrepareSpinBreakingRestartUsing(method, reference, options,
                                             step_options, limit,
                                             with_stability, hamiltonian...);
    }
  }
  ArrayRequire(options.channel == SCFStabilityChannel::kInternal ||
                   options.channel == SCFStabilityChannel::kUHFSpinMixing ||
                   IsImaginaryStabilityChannel(options.channel),
               ArrayErrorCode::kLayout);
  step_options.Validate();
  const auto n = reference.Frame().dimension, channels = reference.Channels();
  const auto square = ArrayMultiply(n, n),
             count = ArrayMultiply(channels, square);
  const auto bytes = ArrayMultiply(ArrayMultiply(4, count), sizeof(T));
  ArrayRequire(ArraySizeAdd(bytes, reference.Bytes()) <= limit,
               ArrayErrorCode::kWorkspace);
  const auto allocator = reference.Molecule().GetAllocator();
  SCFStabilityResult<T> result{reference,
                               AllocateSolverBuffer<T>(allocator, count),
                               AllocateSolverBuffer<T>(allocator, count),
                               {}};
  auto scratch = AllocateSolverBuffer<T>(allocator, 2 * count);
  const NDArray<T, 3> c(result.coefficients.Span(), {channels, n, n});
  const NDArray<T, 3> d(result.density.Span(), {channels, n, n});
  const NDArray<T, 3> v(scratch.Span().first(count), {channels, n, n});
  const NDArray<T, 2> weighted(scratch.Span().subspan(count, square), {n, n});
  const auto density = [&](auto orbitals) {
    for (std::size_t h = 0; h < channels; ++h) {
      const NDArray<const T, 2> ch(
          orbitals.Storage().subspan(h * square, square), {n, n});
      FillInto(weighted, T{});
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < reference.Report().rank; ++j) {
          weighted.At({i, j}) = ch.At({i, j}) * reference.Occupations(h)[j];
        }
      }
      MatmulInto(
          weighted, ch.Adjoint(),
          NDArray<T, 2>(result.density.Span().subspan(h * square, square),
                        {n, n}));
    }
  };
  result.step = with_stability(
      [&](auto& physical, auto& work, auto&& response, auto initial,
          auto mode) {
        if (physical.OrbitalDomain() == SCFOrbitalDomain::kDiracStationarity) {
          SCFStabilityStepReport report;
          report.energy = reference.Report().VariationalEnergy();
          report.stability =
              work.AnalyzeInto(physical, response, initial, mode);
          for (std::size_t h = 0; h < channels; ++h) {
            CopyInto(reference.Coefficients(h),
                     NDArray<T, 2>(
                         result.coefficients.Span().subspan(h * square, square),
                         {n, n}));
          }
          return report;
        }
        return work.DescendInto(
            physical, response, initial, mode, c,
            reference.Report().VariationalEnergy(),
            [&](auto orbitals) {
              density(orbitals);
              response(reference.Frame(), d.AsConst(), v);
              double energy = SCFClassicalEnergy(reference.Molecule().View(),
                                                 hamiltonian...);
              for (std::size_t h = 0; h < channels; ++h) {
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < n; ++j) {
                    energy += std::real(d.At({h, j, i}) *
                                        (reference.Hcore().At({i, j}) +
                                         T(.5) * v.At({h, i, j})));
                  }
                }
              }
              return energy;
            },
            step_options);
      },
      limit - bytes);
  density(c.AsConst());
  return result;
}

template <class Method, class... OneBody>
auto PrepareStabilityRestart(
    const Method& method, const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    const OneBody&... hamiltonian) {
  const auto limit = std::min(reference.Molecule().MaxMemoryBytes(),
                              method.Molecule().MaxMemoryBytes());
  return PrepareStabilityRestartUsing(
      method, reference, options, step_options, limit,
      [&](auto&& consume, std::size_t available) {
        return WithSCFStability(method, reference,
                                std::forward<decltype(consume)>(consume),
                                options, available, hamiltonian...);
      },
      hamiltonian...);
}

template <class Method, class... OneBody>
SCFStabilityResult<double> PrepareSpinBreakingRestart(
    const Method& method, const SCFResult<double>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    const OneBody&... hamiltonian) {
  ArrayRequire(options.channel == SCFStabilityChannel::kRHFSpinBreaking,
               ArrayErrorCode::kLayout);
  return PrepareStabilityRestart(method, reference, options, step_options,
                                 hamiltonian...);
}

inline auto SCFReportFields(SCFStabilityStepReport& report) {
  return std::tuple_cat(
      SCFReportFields(report.stability),
      std::tie(report.accepted, report.evaluations, report.energy, report.step,
               report.directional_derivative));
}

template <LapackScalar T>
void PublishStabilityRestart(ExecutionContext& context,
                             const SCFResult<T>& reference,
                             std::optional<SCFStabilityResult<T>>& result,
                             std::size_t limit) {
  SCFReportWireFor<SCFStabilityStepReport> wire;
  CollectivePhase(context, [&] {
    if (context.Rank() == 0) {
      ArrayRequire(result.has_value(), ArrayErrorCode::kLayout);
      ArrayRequire(result->reference.Frame() == reference.Frame() &&
                       result->reference.Identity() == reference.Identity() &&
                       result->reference.Channels() == reference.Channels(),
                   ArrayErrorCode::kLayout);
      wire.Encode(result->step);
    }
  });
  context.Broadcast(std::span(wire.words), 0);
  context.Validate([&] {
    const auto step = wire.Decode();
    const auto channels =
        step.stability.channel == SCFStabilityChannel::kRHFSpinBreaking
            ? 2
            : reference.Channels();
    const auto count =
        ArrayMultiply(channels, ArrayMultiply(reference.Frame().dimension,
                                              reference.Frame().dimension));
    const auto bytes = ArrayMultiply(2 * sizeof(T), count);
    ArrayRequire(ArraySizeAdd(reference.Bytes(), bytes) <=
                     std::min({limit, reference.Molecule().MaxMemoryBytes(),
                               context.MemoryLimit()}),
                 ArrayErrorCode::kWorkspace);
    if (context.Rank() != 0) {
      const auto allocator = reference.Molecule().GetAllocator();
      result.emplace(SCFStabilityResult<T>{
          reference, AllocateSolverBuffer<T>(allocator, count),
          AllocateSolverBuffer<T>(allocator, count), step});
    }
    ArrayRequire(
        result->coefficients.Size() == count && result->density.Size() == count,
        ArrayErrorCode::kShape);
  });
  context.Broadcast(result->coefficients.Span(), 0);
  context.Broadcast(result->density.Span(), 0);
}

// Backtracking is root-local; peers receive admitted owning matrices only
// after every rank has left the response service.
template <class Method, class... OneBody>
auto PrepareStabilityRestart(
    ExecutionContext& context, const Method& method,
    const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    const OneBody&... hamiltonian) {
  using T = typename Method::Scalar;
  std::optional<SCFStabilityResult<T>> result;
  WithSCFPhysicalResponse(
      context, method, reference,
      [&](auto& physical, const auto& response, std::size_t available) {
        // The shared local algorithm deducts the reference from its limit.
        const auto limit = ArraySizeAdd(available, reference.Bytes());
        result.emplace(PrepareStabilityRestartUsing(
            method, reference, options, step_options, limit,
            [&](auto&& consume, std::size_t remaining) {
              ArrayRequire(reference.Bytes() <= remaining,
                           ArrayErrorCode::kWorkspace);
              return WithSCFStabilityWorkspace<Method>(
                  reference, physical, response, remaining - reference.Bytes(),
                  std::forward<decltype(consume)>(consume), options);
            },
            hamiltonian...));
      },
      options, kMaxAllocation, hamiltonian...);
  PublishStabilityRestart(context, reference, result,
                          method.Molecule().MaxMemoryBytes());
  return std::move(*result);
}

template <class Method, class... OneBody>
auto PrepareStabilityRestart(
    ExecutionContext* context, const Method& method,
    const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options, SCFStabilityStepOptions step_options,
    const OneBody&... hamiltonian) {
  if (context) {
    return PrepareStabilityRestart(*context, method, reference, options,
                                   step_options, hamiltonian...);
  }
  return PrepareStabilityRestart(method, reference, options, step_options,
                                 hamiltonian...);
}

template <class Method, class... OneBody>
SCFStabilityReport AnalyzeStability(
    ExecutionContext* context, const Method& method,
    const SCFResult<typename Method::Scalar>& reference,
    SCFStabilityOptions options, const OneBody&... hamiltonian) {
  if (context) {
    return AnalyzeStability(*context, method, reference, options,
                            hamiltonian...);
  }
  return AnalyzeStability(method, reference, options, hamiltonian...);
}

// Only these controls affect collective ordering; numerical eigensolver and
// backtracking controls are evaluated by root, as in AnalyzeStability(ctx).
inline void MatchSCFStableOPTControl(ExecutionContext* context,
                                     SCFStableOPTOptions options,
                                     bool conventional) {
  if (context) {
    const std::array<std::uint64_t, 6> words{
        options.max_cycles,
        options.step.allow_gradient_descent,
        static_cast<std::uint64_t>(options.stability.channel),
        static_cast<std::uint64_t>(options.stability.spatial_symmetry),
        static_cast<std::uint64_t>(options.stability.orbitals),
        conventional};
    context->MatchWords(words);
  }
}

template <class Derived, LapackScalar T>
auto HartreeFock<Derived, T>::Stability() const {
  return Stability(SCFStabilityOptions{});
}
template <class Derived, LapackScalar T>
template <class... OneBody>
auto HartreeFock<Derived, T>::Stability(SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  return PrepareStabilityRestart(static_cast<const Derived&>(*this),
                                 LatestResult(), options,
                                 SCFStabilityStepOptions{}, hamiltonian...);
}

template <class Derived, LapackScalar T>
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context) const {
  return Stability(context, SCFStabilityOptions{});
}
template <class Derived, LapackScalar T>
template <class... OneBody>
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context,
                                        SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  context.Validate([&] { (void)LatestResult(); });
  return PrepareStabilityRestart(context, static_cast<const Derived&>(*this),
                                 LatestResult(), options,
                                 SCFStabilityStepOptions{}, hamiltonian...);
}

template <class Derived, LapackScalar T>
auto HartreeFock<Derived, T>::StableOPT() {
  return StableOPT(SCFStableOPTOptions{});
}
template <class Derived, LapackScalar T>
template <class... OneBody>
auto HartreeFock<Derived, T>::StableOPT(SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) {
  return StableOPTObserved(nullptr, options, nullptr, hamiltonian...);
}
template <class Derived, LapackScalar T>
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context) {
  return StableOPT(context, SCFStableOPTOptions{});
}
template <class Derived, LapackScalar T>
template <class... OneBody>
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context,
                                        SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) {
  return StableOPTObserved(&context, options, nullptr, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Observe, class... OneBody>
auto HartreeFock<Derived, T>::StableOPTObserved(ExecutionContext* context,
                                                SCFStableOPTOptions options,
                                                const Observe& observe,
                                                const OneBody&... hamiltonian) {
  CollectivePhase(context, [&] {
    ArrayRequire(
        options.stability.orbitals != SCFOrbitalDomain::kDiracStationarity,
        ArrayErrorCode::kLayout);
    // Releasing the spatial constraint needs a new working-model binding.
    ArrayRequire(!LatestResult().Report().point_group.active ||
                     options.stability.spatial_symmetry ==
                         SCFSpatialSymmetryDomain::kPreserve,
                 ArrayErrorCode::kLayout);
    ArrayRequire(options.stability.channel == SCFStabilityChannel::kInternal ||
                     (SCFReferenceIs<Derived, GeneralSpinor, SpatialAo,
                                     std::complex<double>>() &&
                      (options.stability.channel ==
                           SCFStabilityChannel::kUHFSpinMixing ||
                       options.stability.channel ==
                           SCFStabilityChannel::kUHFRealToComplex)) ||
                     (SCFReferenceIs<Derived, ClosedShell, SpatialAo,
                                     std::complex<double>>() &&
                      options.stability.channel ==
                          SCFStabilityChannel::kRHFRealToComplex),
                 ArrayErrorCode::kLayout);
    options.step.Validate();
  });
  MatchSCFStableOPTControl(context, options,
                           options_.soscf || options_.damping != 0);
  auto& method = static_cast<Derived&>(*this);
  SCFStableOPTResult<T> report{
      LatestResult(), {}, {}, SCFStableOPTStatus::kInconclusive};
  // Restore the user's original guess; only an accepted result is published.
  auto original_density = std::move(initial_density_);
  const auto original_density_frame = initial_density_frame_;
  const auto original_guess = guess_density_;
  const auto original_restart = restart_identity_;
  const auto restore = [&] {
    initial_density_ = std::move(original_density);
    initial_density_frame_ = original_density_frame;
    guess_density_ = original_guess;
    restart_identity_ = original_restart;
    latest_result_ = report.result;
  };
  try {
    for (;;) {
      if (report.cycles == options.max_cycles) {
        report.stability = AnalyzeStability(context, method, report.result,
                                            options.stability, hamiltonian...);
        if constexpr (!std::same_as<Observe, std::nullptr_t>) {
          CollectivePhase(context, [&] { observe(report.stability); });
        }
        if (options.stability.channel != SCFStabilityChannel::kInternal ||
            (!report.external_stability &&
             options.stability.spatial_symmetry ==
                 SCFSpatialSymmetryDomain::kRelease)) {
          report.external_stability = report.stability;
        }
        report.hessian_calls += report.stability.eigen.solve.work.a_calls;
        if (report.stability.status ==
            SCFStabilityStatus::kNoInstabilityFound) {
          report.status = SCFStableOPTStatus::kNoInstabilityFound;
        } else if (report.stability.status == SCFStabilityStatus::kUnstable ||
                   (options.step.allow_gradient_descent &&
                    report.stability.status ==
                        SCFStabilityStatus::kNotStationary)) {
          report.status = SCFStableOPTStatus::kIterationLimit;
        }
        break;
      }

      auto candidate = PrepareStabilityRestart(context, method, report.result,
                                               options.stability, options.step,
                                               hamiltonian...);
      report.stability = candidate.step.stability;
      if constexpr (!std::same_as<Observe, std::nullptr_t>) {
        CollectivePhase(context, [&] { observe(report.stability); });
      }
      if (!report.external_stability &&
          options.stability.spatial_symmetry ==
              SCFSpatialSymmetryDomain::kRelease) {
        report.external_stability = report.stability;
      }
      if (options.stability.channel != SCFStabilityChannel::kInternal) {
        report.external_stability = report.stability;
      }
      report.hessian_calls += report.stability.eigen.solve.work.a_calls;
      report.energy_evaluations += candidate.step.evaluations;
      report.exact_fock_calls += candidate.step.evaluations;
      if (report.stability.status == SCFStabilityStatus::kNoInstabilityFound) {
        report.status = SCFStableOPTStatus::kNoInstabilityFound;
        break;
      }
      if (report.stability.status != SCFStabilityStatus::kUnstable &&
          !(options.step.allow_gradient_descent &&
            report.stability.status == SCFStabilityStatus::kNotStationary)) {
        break;
      }
      if (!candidate.step.accepted) {
        report.status = SCFStableOPTStatus::kStepRejected;
        break;
      }
      const auto n = report.result.Frame().dimension;
      std::array<DensityView<T>, 2> densities;
      for (std::size_t h = 0; h < report.result.Channels(); ++h) {
        densities[h] = {
            report.result.Frame(),
            NDArray<const T, 2>(
                candidate.density.Span().subspan(h * n * n, n * n), {n, n}),
            DensitySymmetry::kHermitian};
      }
      const auto initial = std::span(densities).first(report.result.Channels());
      CollectivePhase(context, [&] {
        if constexpr (requires {
                        method.WithInitialDensity(initial, hamiltonian...);
                      }) {
          method.WithInitialDensity(initial, hamiltonian...);
        } else {
          method.WithInitialDensity(initial);
        }
      });
      candidate.coefficients = {};
      candidate.density = {};
      const auto next = [&] {
        if (options_.soscf || options_.damping != 0) {
          if (context) {
            return method.Run(*context, hamiltonian...);
          }
          return method.Run(hamiltonian...);
        }
        // Roothaan/DIIS can return to the saddle that generated this mode.
        if (context) {
          return method.RunWithOptimizer(*context, SCFCIAH{}, hamiltonian...);
        }
        return method.RunWithOptimizer(SCFCIAH{}, hamiltonian...);
      }();
      ++report.cycles;
      report.last_scf = next.Report();
      report.exact_fock_calls += next.Report().exact_fock_calls;
      report.hessian_calls = ArraySizeAdd(report.hessian_calls,
                                          next.Report().newton_hessian_calls);
      if (!next.Report().converged ||
          next.Report().VariationalEnergy() >=
              report.result.Report().VariationalEnergy()) {
        report.status = SCFStableOPTStatus::kSCFFailed;
        break;
      }
      report.result = next;
      options.stability.channel = SCFStabilityChannel::kInternal;
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return report;
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::Stability(const Target& target) const {
  SCFStabilityOptions options;
  options.channel = SCFStabilityChannel::kRHFSpinBreaking;
  return Stability(target, options);
}
template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context,
                                        const Target& target) const {
  SCFStabilityOptions options;
  options.channel = SCFStabilityChannel::kRHFSpinBreaking;
  return Stability(context, target, options);
}
template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::Stability(const Target& target,
                                        SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  return StabilityTarget(nullptr, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context,
                                        const Target& target,
                                        SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  return StabilityTarget(&context, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StabilityTarget(
    ExecutionContext* context, const Target& target,
    SCFStabilityOptions options, const OneBody&... hamiltonian) const {
  CollectivePhase(context, [&] { (void)LatestResult(); });
  const auto& source = LatestResult();
  CollectivePhase(context, [&] {
    if ((!SCFPointGroupDefinition(SCFSourceModel(hamiltonian)).empty() ||
         ...)) {
      const bool target_has_symmetry =
          (!SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() ||
           ...);
      if (!target_has_symmetry) {
        options.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
      }
      ArrayRequire(
          !target_has_symmetry ||
              options.spatial_symmetry == SCFSpatialSymmetryDomain::kPreserve,
          ArrayErrorCode::kLayout);
    }
    ArrayRequire(options.channel == SCFStabilityChannel::kRHFSpinBreaking &&
                     target.Frame() == source.Frame() && target.spin_ == 0 &&
                     target.Molecule().View().state_hash ==
                         source.Molecule().View().state_hash,
                 ArrayErrorCode::kLayout);
  });
  return PrepareStabilityRestart(context, static_cast<const Derived&>(*this),
                                 source, options, SCFStabilityStepOptions{},
                                 SCFSourceModel(hamiltonian)...);
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StableOPT(Target& target) const {
  SCFStableOPTOptions options;
  options.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
  return StableOPT(target, options);
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context,
                                        Target& target) const {
  SCFStableOPTOptions options;
  options.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
  return StableOPT(context, target, options);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StableOPT(Target& target,
                                        SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) const {
  return StableOPTTarget(nullptr, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context,
                                        Target& target,
                                        SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) const {
  return StableOPTTarget(&context, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceTransitionFor<Derived, Target>() ==
           SCFReferenceTransition::kOppositeSpin)
auto HartreeFock<Derived, T>::StableOPTTarget(
    ExecutionContext* context, Target& target, SCFStableOPTOptions options,
    const OneBody&... hamiltonian) const {
  CollectivePhase(context, [&] { (void)LatestResult(); });
  const auto& source = LatestResult();
  const auto& method = static_cast<const Derived&>(*this);
  CollectivePhase(context, [&] {
    ArrayRequire(
        options.stability.orbitals != SCFOrbitalDomain::kDiracStationarity,
        ArrayErrorCode::kLayout);
    options.step.Validate();
    ArrayRequire(
        options.stability.channel == SCFStabilityChannel::kRHFSpinBreaking,
        ArrayErrorCode::kLayout);
    if ((!SCFPointGroupDefinition(SCFSourceModel(hamiltonian)).empty() ||
         ...)) {
      const bool target_has_symmetry =
          (!SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() ||
           ...);
      if (!target_has_symmetry) {
        options.stability.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
      }
      ArrayRequire(
          !target_has_symmetry || options.stability.spatial_symmetry ==
                                      SCFSpatialSymmetryDomain::kPreserve,
          ArrayErrorCode::kLayout);
    }
    ArrayRequire(target.Frame() == source.Frame() && target.spin_ == 0 &&
                     target.Molecule().View().state_hash ==
                         source.Molecule().View().state_hash,
                 ArrayErrorCode::kLayout);
  });
  MatchSCFStableOPTControl(
      context, options, target.options_.soscf || target.options_.damping != 0);
  SCFStableOPTResult<T> report{
      source, {}, {}, SCFStableOPTStatus::kInconclusive};
  if (options.max_cycles == 0) {
    report.stability =
        AnalyzeStability(context, method, source, options.stability,
                         SCFSourceModel(hamiltonian)...);
    report.external_stability = report.stability;
    report.hessian_calls = report.stability.eigen.solve.work.a_calls;
    if (report.stability.status == SCFStabilityStatus::kNoInstabilityFound) {
      report.status = SCFStableOPTStatus::kNoInstabilityFound;
    } else if (report.stability.status == SCFStabilityStatus::kUnstable) {
      report.status = SCFStableOPTStatus::kIterationLimit;
    }
    return report;
  }
  auto candidate =
      PrepareStabilityRestart(context, method, source, options.stability,
                              options.step, SCFSourceModel(hamiltonian)...);
  report.stability = candidate.step.stability;
  report.external_stability = report.stability;
  report.hessian_calls = report.stability.eigen.solve.work.a_calls;
  report.energy_evaluations = candidate.step.evaluations;
  report.external_jk_calls = ArrayMultiply(3, candidate.step.evaluations);
  if (report.stability.status == SCFStabilityStatus::kNoInstabilityFound) {
    report.status = SCFStableOPTStatus::kNoInstabilityFound;
    return report;
  }
  if (report.stability.status != SCFStabilityStatus::kUnstable) {
    return report;
  }
  if (!candidate.step.accepted) {
    report.status = SCFStableOPTStatus::kStepRejected;
    return report;
  }

  auto original_density = std::move(target.initial_density_);
  const auto original_density_frame = target.initial_density_frame_;
  const auto original_guess = target.guess_density_;
  const auto original_restart = target.restart_identity_;
  const auto original_result = target.latest_result_;
  const auto restore = [&] {
    target.initial_density_ = std::move(original_density);
    target.initial_density_frame_ = original_density_frame;
    target.guess_density_ = original_guess;
    target.restart_identity_ = original_restart;
    if (report.changed_method) {
      target.latest_result_ = report.result;
    } else {
      target.latest_result_ = original_result;
    }
  };
  try {
    const std::array densities{candidate.Density(0), candidate.Density(1)};
    CollectivePhase(context, [&] { target.WithInitialDensity(densities); });
    // The target now owns its initial density; release the extra candidate
    // matrices before preparing another SCF calculation.
    candidate.coefficients = {};
    candidate.density = {};
    const auto next = [&] {
      if (target.options_.soscf || target.options_.damping != 0) {
        if (context) {
          return target.Run(*context, SCFTargetModel(hamiltonian)...);
        }
        return target.Run(SCFTargetModel(hamiltonian)...);
      }
      if (context) {
        return target.RunWithOptimizer(*context, SCFCIAH{},
                                       SCFTargetModel(hamiltonian)...);
      }
      return target.RunWithOptimizer(SCFCIAH{}, SCFTargetModel(hamiltonian)...);
    }();
    report.cycles = 1;
    report.last_scf = next.Report();
    report.exact_fock_calls = next.Report().exact_fock_calls;
    report.hessian_calls =
        ArraySizeAdd(report.hessian_calls, next.Report().newton_hessian_calls);
    if (!next.Report().converged || next.Report().VariationalEnergy() >=
                                        source.Report().VariationalEnergy()) {
      report.status = SCFStableOPTStatus::kSCFFailed;
    } else {
      report.result = next;
      report.changed_method = true;
      auto remaining = options;
      remaining.stability.channel = SCFStabilityChannel::kInternal;
      --remaining.max_cycles;
      const auto internal = [&] {
        if (context) {
          return target.StableOPT(*context, remaining,
                                  SCFTargetModel(hamiltonian)...);
        }
        return target.StableOPT(remaining, SCFTargetModel(hamiltonian)...);
      }();
      report.result = internal.result;
      report.stability = internal.stability;
      report.status = internal.status;
      if (internal.cycles) {
        report.last_scf = internal.last_scf;
      }
      report.cycles = ArraySizeAdd(report.cycles, internal.cycles);
      report.energy_evaluations =
          ArraySizeAdd(report.energy_evaluations, internal.energy_evaluations);
      report.exact_fock_calls =
          ArraySizeAdd(report.exact_fock_calls, internal.exact_fock_calls);
      report.hessian_calls =
          ArraySizeAdd(report.hessian_calls, internal.hessian_calls);
    }
  } catch (...) {
    // The internal loop restores its last accepted result before throwing.
    if (report.changed_method) {
      report.result = target.LatestResult();
    }
    restore();
    throw;
  }
  restore();
  return report;
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceEmbedding<Derived, Target>())
auto HartreeFock<Derived, T>::Stability(const Target& target) const {
  SCFStabilityOptions options;
  if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                 SCFReferenceTransition::kComplexOrbitals)) {
    options.channel = SCFStabilityChannel::kRHFRealToComplex;
  }
  return Stability(target, options);
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceEmbedding<Derived, Target>())
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context,
                                        const Target& target) const {
  SCFStabilityOptions options;
  if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                 SCFReferenceTransition::kComplexOrbitals)) {
    options.channel = SCFStabilityChannel::kRHFRealToComplex;
  }
  return Stability(context, target, options);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::Stability(const Target& target,
                                        SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  return StabilityTarget(nullptr, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::Stability(ExecutionContext& context,
                                        const Target& target,
                                        SCFStabilityOptions options,
                                        const OneBody&... hamiltonian) const {
  return StabilityTarget(&context, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::StabilityTarget(
    ExecutionContext* context, const Target& target,
    SCFStabilityOptions options, const OneBody&... hamiltonian) const {
  CollectivePhase(context, [&] { (void)LatestResult(); });
  CollectivePhase(context, [&] {
    ArrayRequire(options.channel == SCFStabilityChannel::kInternal ||
                     options.channel == SCFStabilityChannel::kUHFSpinMixing ||
                     IsImaginaryStabilityChannel(options.channel),
                 ArrayErrorCode::kLayout);
    if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                   SCFReferenceTransition::kUnpaired)) {
      ArrayRequire(options.channel == SCFStabilityChannel::kInternal,
                   ArrayErrorCode::kLayout);
    }
    if ((!SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() ||
         ...)) {
      ArrayRequire(
          options.spatial_symmetry == SCFSpatialSymmetryDomain::kPreserve &&
              options.channel == SCFStabilityChannel::kInternal,
          ArrayErrorCode::kLayout);
    }
  });
  std::optional<SCFResult<typename Target::Scalar>> embedded_storage;
  CollectivePhase(context, [&] {
    embedded_storage.emplace(target.EmbedReference(
        static_cast<const Derived&>(*this), LatestResult(), hamiltonian...));
  });
  const auto& embedded = *embedded_storage;
  if ((!SCFPointGroupDefinition(SCFSourceModel(hamiltonian)).empty() || ...) &&
      (SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() && ...)) {
    options.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
  }
  SCFStabilityStepOptions step;
  auto result = [&] {
    if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                   SCFReferenceTransition::kIndependentOrbitals)) {
      step.allow_gradient_descent = true;
    }
    if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                   SCFReferenceTransition::kUnpaired) &&
                  std::derived_from<Target, RkbSCFOrbitals> &&
                  !(kSeparateSCFModels<OneBody> || ...)) {
      return PrepareStabilityRestart(context, target, embedded, options, step);
    } else {
      return PrepareStabilityRestart(context, target, embedded, options, step,
                                     SCFTargetModel(hamiltonian)...);
    }
  }();
  const auto source_group = LatestResult().Report().point_group.convention;
  result.step.stability.domain.source_group_convention = source_group;
  if (source_group &&
      source_group != result.step.stability.domain.working_group_convention) {
    result.step.stability.domain.allow_spatial_breaking = true;
  }
  return result;
}
template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceEmbedding<Derived, Target>())
auto HartreeFock<Derived, T>::StableOPT(Target& target) const {
  SCFStableOPTOptions options;
  if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                 SCFReferenceTransition::kComplexOrbitals)) {
    options.stability.channel = SCFStabilityChannel::kRHFRealToComplex;
  }
  return StableOPT(target, options);
}

template <class Derived, LapackScalar T>
template <class Target>
  requires(SCFReferenceEmbedding<Derived, Target>())
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context,
                                        Target& target) const {
  SCFStableOPTOptions options;
  if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                 SCFReferenceTransition::kComplexOrbitals)) {
    options.stability.channel = SCFStabilityChannel::kRHFRealToComplex;
  }
  return StableOPT(context, target, options);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::StableOPT(Target& target,
                                        SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) const {
  return StableOPTTarget(nullptr, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::StableOPT(ExecutionContext& context,
                                        Target& target,
                                        SCFStableOPTOptions options,
                                        const OneBody&... hamiltonian) const {
  return StableOPTTarget(&context, target, options, hamiltonian...);
}

template <class Derived, LapackScalar T>
template <class Target, class... OneBody>
  requires(SCFReferenceEmbedding<Derived, Target, sizeof...(OneBody) == 1>() ||
           (SCFConstraintRelease<Derived, Target, OneBody> || ...))
auto HartreeFock<Derived, T>::StableOPTTarget(
    ExecutionContext* context, Target& target, SCFStableOPTOptions options,
    const OneBody&... hamiltonian) const {
  CollectivePhase(context, [&] { (void)LatestResult(); });
  CollectivePhase(context, [&] {
    ArrayRequire(
        options.stability.orbitals != SCFOrbitalDomain::kDiracStationarity,
        ArrayErrorCode::kLayout);
    ArrayRequire(
        options.stability.channel == SCFStabilityChannel::kInternal ||
            options.stability.channel == SCFStabilityChannel::kUHFSpinMixing ||
            IsImaginaryStabilityChannel(options.stability.channel),
        ArrayErrorCode::kLayout);
    options.step.Validate();
    if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                   SCFReferenceTransition::kUnpaired)) {
      ArrayRequire(options.stability.channel == SCFStabilityChannel::kInternal,
                   ArrayErrorCode::kLayout);
    }
    if ((!SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() ||
         ...)) {
      ArrayRequire(
          options.stability.spatial_symmetry ==
                  SCFSpatialSymmetryDomain::kPreserve &&
              options.stability.channel == SCFStabilityChannel::kInternal,
          ArrayErrorCode::kLayout);
    }
  });
  const auto source_group = LatestResult().Report().point_group.convention;
  std::optional<SCFResult<typename Target::Scalar>> embedded_storage;
  CollectivePhase(context, [&] {
    embedded_storage.emplace(target.EmbedReference(
        static_cast<const Derived&>(*this), LatestResult(), hamiltonian...));
  });
  const auto& embedded = *embedded_storage;
  if ((!SCFPointGroupDefinition(SCFSourceModel(hamiltonian)).empty() || ...) &&
      (SCFPointGroupDefinition(SCFTargetModel(hamiltonian)).empty() && ...)) {
    options.stability.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
  }
  if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                 SCFReferenceTransition::kIndependentOrbitals)) {
    options.step.allow_gradient_descent = true;
  }
  auto& target_state =
      static_cast<HartreeFock<Target, typename Target::Scalar>&>(target);
  MatchSCFStableOPTControl(
      context, options,
      target_state.options_.soscf || target_state.options_.damping != 0);
  const auto original = target_state.latest_result_;
  target_state.latest_result_ = embedded;
  const auto accepted = [&] {
    return target.LatestResult().Density().StorageBegin() !=
           embedded.Density().StorageBegin();
  };
  std::optional<SCFStabilityReport> initial_stability;
  const bool changed_symmetry =
      ((SCFSymmetryModelIdentity(SCFSourceModel(hamiltonian)) !=
        SCFSymmetryModelIdentity(SCFTargetModel(hamiltonian))) ||
       ...);
  const auto observe = [&](const SCFStabilityReport& diagnosis) {
    if (changed_symmetry && !initial_stability) {
      initial_stability = diagnosis;
      initial_stability->domain.source_group_convention = source_group;
      if (source_group &&
          source_group != initial_stability->domain.working_group_convention) {
        initial_stability->domain.allow_spatial_breaking = true;
      }
    }
  };
  try {
    auto report = [&] {
      if constexpr ((SCFReferenceTransitionFor<Derived, Target>() ==
                     SCFReferenceTransition::kUnpaired) &&
                    std::derived_from<Target, RkbSCFOrbitals> &&
                    !(kSeparateSCFModels<OneBody> || ...)) {
        return target_state.StableOPTObserved(context, options, observe);
      } else {
        return target_state.StableOPTObserved(context, options, observe,
                                              SCFTargetModel(hamiltonian)...);
      }
    }();
    if (initial_stability) {
      report.external_stability = initial_stability;
    }
    report.changed_method = accepted();
    if (!report.changed_method) {
      target_state.latest_result_ = original;
    }
    return report;
  } catch (...) {
    // The shared loop restores the last accepted result and original guess.
    if (!accepted()) {
      target_state.latest_result_ = original;
    }
    throw;
  }
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_NEWTON_HPP
