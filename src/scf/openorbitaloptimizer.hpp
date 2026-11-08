#ifndef AUTOQC_SCF_OPENORBITALOPTIMIZER_HPP
#define AUTOQC_SCF_OPENORBITALOPTIMIZER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <openorbitaloptimizer/scfsolver.hpp>
#include <openorbitaloptimizer/types.hpp>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "scf/response.hpp"
#include "utils/msg.hpp"

namespace autoqc {

struct SCFOpenOrbitalOptimizerCapabilities {
  bool complex = true, frozen_no_pair = true;
  bool shared_spin_orbitals = false, kramers_chart = false;
  bool concurrent_calls = false, controlled_external_allocations = false;
};
constexpr SCFOpenOrbitalOptimizerCapabilities
OpenOrbitalOptimizerCapabilities() {
  return {};
}
struct SCFOpenOrbitalOptimizerOptions {
  std::size_t max_iterations = 64, max_fock_calls = 256, history = 8;
  std::size_t external_reserve_bytes = 16 * 1024 * 1024;
  void Validate() const {
    const auto maximum =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(max_iterations && max_iterations < maximum && max_fock_calls &&
                     max_fock_calls < maximum && history >= 2 &&
                     history < maximum && external_reserve_bytes,
                 ArrayErrorCode::kShape);
  }
  static void ValidateExecution() {
#if defined(_OPENMP)
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
  }
};
// Internal synchronous budget signal; other callback exceptions propagate.
struct SCFOpenOrbitalOptimizerLimit {};

template <LapackScalar T>
class SCFOpenOrbitalOptimizerWorkspace {
 public:
  using OrbitalChart = SCFOrbitalChart;
  template <class Occupation, class Orbitals>
  SCFOpenOrbitalOptimizerWorkspace(
      const AOFrame& frame, const BasisDigest& identity, std::size_t rank,
      std::size_t channels, Occupation&& occupation, const Orbitals& orbitals,
      Allocator allocator, SCFOpenOrbitalOptimizerOptions options = {},
      std::size_t limit = kMaxAllocation)
      : physical_(frame, identity, rank, channels,
                  std::forward<Occupation>(occupation), orbitals, allocator,
                  PhysicalLimit(options, limit)),
        options_(options),
        n_(frame.dimension),
        channels_(channels) {
    ArrayRequire(physical_.OrbitalGroups() == channels_,
                 ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < rank; ++i) {
      active_ += physical_.Active(i);
    }
    ArrayRequire(
        n_ <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        ArrayErrorCode::kOverflow);
    memory_.Add(std::array{
        ArrayMultiply(4, ArrayMultiply(channels_, ArrayMultiply(n_, n_)))});
    memory_.Add(
        std::array{ArrayMultiply(channels_, ArrayMultiply(n_, active_))});
    memory_.Add(std::array{ArrayMultiply(n_, active_)});
    memory_.Add(std::array{ArrayMultiply(active_, active_)});
    memory_.Add(std::array{physical_.Coordinates()});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    indices_ = AllocateSolverBuffer<std::size_t>(allocator, active_);
    occupations_ =
        AllocateSolverBuffer<double>(allocator, ArrayMultiply(channels_, n_));
    auto allocated = memory_.Allocate(allocator);
    if (!allocated) {
      throw std::bad_alloc();
    }
    storage_ = std::move(allocated.Value());
    std::size_t j = 0;
    for (std::size_t i = 0; i < rank; ++i) {
      if (physical_.Active(i)) {
        indices_.Span()[j++] = i;
      }
    }
  }
  std::size_t ControlledBytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(
            physical_.Bytes() - sizeof(physical_),
            ArraySizeAdd(
                memory_.Bytes(),
                ArraySizeAdd(ArrayMultiply(active_, sizeof(std::size_t)),
                             ArrayMultiply(ArrayMultiply(channels_, n_),
                                           sizeof(double))))));
  }
  std::size_t ExternalBytes() const {
    return physical_.Coordinates() ? options_.external_reserve_bytes : 0;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(ControlledBytes(), ExternalBytes());
  }
  void Reset() {
  }  // Per-Run disable/budget is deliberately not reset per cycle.
  template <class Orbitals>
  void Validate(const SCFProblemView<T>& problem, SCFStateView<T> state,
                const Orbitals& orbitals, const SCFOptions& options) const {
    options_.ValidateExecution();
    ArrayRequire(!options.soscf && options.damping == 0 &&
                     options.fock_damping == 0 && options.level_shift == 0 &&
                     problem.frame == physical_.Frame(),
                 ArrayErrorCode::kLayout);
    CheckState(state);
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(orbitals.OrbitalGroup(h) == h, ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      ArrayRequire(bool(orbitals.SOSCFActive(physical_.Rank(), i)) ==
                       physical_.Active(i),
                   ArrayErrorCode::kLayout);
    }
    if constexpr (requires {
                    orbitals.SOSCFPair(std::size_t{}, std::size_t{},
                                       std::size_t{});
                  }) {
      for (std::size_t h = 0; h < channels_; ++h) {
        for (std::size_t i = 0; i < active_; ++i) {
          for (std::size_t j = 0; j < i; ++j) {
            ArrayRequire(
                orbitals.SOSCFPair(h, indices_.Span()[i], indices_.Span()[j]),
                ArrayErrorCode::kLayout);
          }
        }
      }
    }
    CheckMemory(state, problem.overlap, problem.hcore);
  }
  template <class Orbitals, class Build, class Density, class Energy,
            class Response>
  bool TryStep(SCFStateView<T> state, std::span<T> effective, std::size_t rank,
               const Orbitals&, Build&& build, Density&& density,
               Energy&& energy, SCFReport& report, double tolerance,
               Response&&) {
    options_.ValidateExecution();
    const BlasThreadScope threads(1);
    CheckState(state);
    ArrayRequire(
        rank == physical_.Rank() && effective.size() == state.density.size(),
        ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(report.energy) && std::isfinite(tolerance) &&
                     tolerance > 0,
                 ArrayErrorCode::kNumeric);
    CheckMemory(state, NDArray<T, 1>(effective, {effective.size()}));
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
    if (disabled_) {
      return false;
    }
    const auto fallback = [&] {
      disabled_ = true;
      ++report.ooo_fallbacks;
      return false;
    };
    if (!physical_.Coordinates() ||
        report.ooo_fock_calls >= options_.max_fock_calls) {
      return fallback();
    }
    Rebase(state);
    const auto initial_norm = GradientNorm();
    if (initial_norm <= tolerance) {
      return fallback();
    }
    Save(state, effective);
    const auto restore = [&] { Restore(state, effective); };
    using Matrix = OpenOrbitalOptimizer::Matrix<T>;
    using Vector = OpenOrbitalOptimizer::Vector<double>;
    using Bundle = OpenOrbitalOptimizer::DensityMatrix<T, double>;
    // The following are the foreign API's required owning container types.
    // Their Eigen/STL allocations use the separately reserved external budget.
    OpenOrbitalOptimizer::IndexVector blocks(
        static_cast<typename Vector::Index>(channels_));
    Vector capacity(static_cast<typename Vector::Index>(channels_)),
        particles(static_cast<typename Vector::Index>(channels_));
    OpenOrbitalOptimizer::Orbitals<T> initial;
    OpenOrbitalOptimizer::OrbitalOccupations<double> filling;
    std::array<double, 2> weights{}, counts{};
    for (std::size_t h = 0; h < channels_; ++h) {
      blocks(static_cast<typename Vector::Index>(h)) = 1;
      capacity(static_cast<typename Vector::Index>(h)) = 0;
      Vector values(static_cast<typename Vector::Index>(active_));
      for (std::size_t j = 0; j < active_; ++j) {
        values(static_cast<typename Vector::Index>(j)) =
            occupations_.Span()[h * n_ + indices_.Span()[j]];
        capacity(static_cast<typename Vector::Index>(h)) =
            std::max(capacity(static_cast<typename Vector::Index>(h)),
                     values(static_cast<typename Vector::Index>(j)));
      }
      counts[h] = particles(static_cast<typename Vector::Index>(h)) =
          values.sum();
      // An empty spin channel still admits an orbital basis with capacity1.
      weights[h] = capacity(static_cast<typename Vector::Index>(h)) =
          std::max(1., capacity(static_cast<typename Vector::Index>(h)));
      initial.emplace_back(
          Matrix::Identity(static_cast<typename Matrix::Index>(active_),
                           static_cast<typename Matrix::Index>(active_)));
      filling.emplace_back(std::move(values));
    }
    std::exception_ptr callback_error;
    const auto load = [&](const Bundle& input, bool final) {
      ArrayRequire(
          input.first.size() == channels_ && input.second.size() == channels_,
          ArrayErrorCode::kShape);
      std::ranges::copy(occupations_.Span(), state.occupations.begin());
      for (std::size_t h = 0; h < channels_; ++h) {
        const auto& u = input.first[h];
        const auto& occ = input.second[h];
        ArrayRequire(
            u.rows() == static_cast<OpenOrbitalOptimizer::Index>(active_) &&
                u.cols() == u.rows() && occ.size() == u.rows(),
            ArrayErrorCode::kShape);
        ArrayRequire(u.allFinite() && occ.allFinite(),
                     ArrayErrorCode::kNumeric);
        if (final) {
          const Matrix gram = u.adjoint() * u;
          ArrayRequire((gram - Matrix::Identity(active_, active_))
                               .cwiseAbs()
                               .maxCoeff() <= 1e-9,
                       ArrayErrorCode::kNumeric);
        }
        double count = 0;
        for (std::size_t j = 0; j < active_; ++j) {
          const auto index = indices_.Span()[j];
          const double value = occ(static_cast<typename Vector::Index>(j));
          ArrayRequire(value >= -1e-10 && value <= weights[h] + 1e-10,
                       ArrayErrorCode::kNumeric);
          if (final) {
            ArrayRequire(
                std::abs(value - filling[h](static_cast<typename Vector::Index>(
                                     j))) <= 1e-10,
                ArrayErrorCode::kNumeric);
          }
          state.occupations[h * n_ + index] = value;
          count += value;
        }
        ArrayRequire(
            std::abs(count - counts[h]) <= 1e-9 * std::max(1., counts[h]),
            ArrayErrorCode::kNumeric);
        const NDArray<const T, 2> rotation(
            std::span<const T>(u.data(), active_ * active_), {active_, active_},
            {1, static_cast<std::ptrdiff_t>(active_)});
        MatmulInto(Base(h), rotation, Scratch());
        for (std::size_t i = 0; i < n_; ++i) {
          for (std::size_t j = 0; j < active_; ++j) {
            state.Coefficients(h).At({i, indices_.Span()[j]}) =
                Scratch().At({i, j});
          }
        }
        try {
          density(h);
        } catch (...) {
          callback_error = std::current_exception();
          throw;
        }
      }
    };
    const auto evaluate = [&] {
      if (report.ooo_fock_calls >= options_.max_fock_calls) {
        throw SCFOpenOrbitalOptimizerLimit{};
      }
      ++report.ooo_fock_calls;
      ++report.exact_fock_calls;
      try {
        build(state, effective);
        const auto value = energy();
        ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        return value;
      } catch (...) {
        callback_error = std::current_exception();
        throw;
      }
    };
    try {
      OpenOrbitalOptimizer::FockBuilder<T, double> builder =
          [&](const Bundle& input) {
            try {
              load(input, false);
              const double value = evaluate();
              OpenOrbitalOptimizer::FockMatrix<T> projected;
              for (std::size_t h = 0; h < channels_; ++h) {
                SCFCheckHermitian(state.Fock(h).AsConst());
                Matrix f(active_, active_);
                MatmulInto(state.Fock(h), Base(h), Scratch());
                NDArray<T, 2> output(std::span<T>(f.data(), active_ * active_),
                                     {active_, active_},
                                     {1, static_cast<std::ptrdiff_t>(active_)});
                MatmulInto(Base(h).Adjoint(), Scratch(), output,
                           memory_.Bind(storage_.Span(), 3));
                projected.emplace_back(std::move(f));
              }
              return OpenOrbitalOptimizer::FockBuilderReturn<T, double>{
                  value, std::move(projected)};
            } catch (...) {
              callback_error = std::current_exception();
              throw;
            }
          };
      OpenOrbitalOptimizer::SCFSolver<T, double> solver(
          blocks, capacity, particles, builder,
          channels_ == 1
              ? std::vector<std::string>{"AutoQC"}
              : std::vector<std::string>{"AutoQC alpha", "AutoQC beta"});
      solver.logger([&](int, const std::string& message) {
        try {
          msg::print("{}", message);
        } catch (...) {
          callback_error = std::current_exception();
          throw;
        }
      });
      solver.set("verbosity", 0);
      solver.set("maximum_iterations",
                 static_cast<int>(options_.max_iterations));
      solver.set("maximum_history_length", static_cast<int>(options_.history));
      solver.set("frozen_occupations", 1);
      solver.set(
          "convergence_threshold",
          tolerance / std::sqrt(static_cast<double>(active_ * channels_)));
      solver.set("methods", std::string("DIIS"));
      ++report.ooo_calls;
      solver.initialize_with_orbitals(initial, filling);
      solver.run();
      report.ooo_backend_converged = solver.converged();
      load({solver.get_orbitals(), solver.get_orbital_occupations()}, true);
      const auto final_energy = evaluate();
      Rebase(state);
      const auto norm = GradientNorm();
      const auto resolution = 16 * std::numeric_limits<double>::epsilon() *
                              std::max(1., std::abs(report.energy));
      const bool roundoff =
          std::abs(final_energy - report.energy) <= resolution;
      if ((!roundoff && final_energy >= report.energy) ||
          (roundoff && norm > .5 * initial_norm)) {
        restore();
        return fallback();
      }
      // Endpoints have the prescribed occupation values; do not silently
      // project a genuinely fractional foreign iterate into a determinant.
      ++report.ooo_steps;
      disabled_ = !report.ooo_backend_converged;
      report.ooo_fallbacks += disabled_;
      return true;
    } catch (const SCFOpenOrbitalOptimizerLimit&) {
      restore();
      return fallback();
    } catch (...) {
      restore();
      if (callback_error) {
        std::rethrow_exception(callback_error);
      }
      return fallback();
    }
  }

 private:
  static std::size_t PhysicalLimit(
      const SCFOpenOrbitalOptimizerOptions& options, std::size_t limit) {
    options.Validate();
    const auto fixed = sizeof(SCFOpenOrbitalOptimizerWorkspace) -
                       sizeof(SCFResponseWorkspace<T>);
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    return limit - fixed;
  }
  void CheckState(SCFStateView<T> state) const {
    const auto count = ArrayMultiply(channels_, ArrayMultiply(n_, n_));
    ArrayRequire(
        state.frame == physical_.Frame() && state.channels == channels_ &&
            state.density.size() == count && state.fock.size() == count &&
            state.coefficients.size() == count &&
            state.energies.size() == channels_ * n_ &&
            state.occupations.size() == channels_ * n_,
        ArrayErrorCode::kShape);
  }
  template <class... Arrays>
  void CheckMemory(SCFStateView<T> state, const Arrays&... arrays) const {
    const std::array regions{
        std::as_bytes(storage_.Span()), std::as_bytes(indices_.Span()),
        std::as_bytes(occupations_.Span()), std::as_bytes(std::span(this, 1))};
    for (auto region : regions) {
      ArrayCheckScratch(region, arrays...);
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
  void Rebase(SCFStateView<T> state) {
    physical_.Rebase(
        state.frame, physical_.Identity(), physical_.Rank(),
        [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
        [&](std::size_t h) { return state.Density(h).AsConst(); },
        [&](std::size_t h) { return state.Fock(h).AsConst(); },
        [&](std::size_t h, std::size_t i) {
          return state.occupations[h * n_ + i];
        });
  }
  double GradientNorm() {
    auto values = memory_.Bind(storage_.Span(), 4);
    const NDArray<T, 1> gradient(values, {values.size()});
    physical_.GradientInto(gradient);
    double result = 0;
    for (auto value : values) {
      result = std::hypot(result, std::abs(value));
    }
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
    return result;
  }
  void Save(SCFStateView<T> state, std::span<T> effective) {
    auto saved = memory_.Bind(storage_.Span(), 0);
    const auto count = state.density.size();
    std::ranges::copy(state.density, saved.begin());
    std::ranges::copy(state.fock, saved.begin() + count);
    std::ranges::copy(state.coefficients, saved.begin() + 2 * count);
    std::ranges::copy(effective, saved.begin() + 3 * count);
    std::ranges::copy(state.occupations, occupations_.Span().begin());
    for (std::size_t h = 0; h < channels_; ++h) {
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < active_; ++j) {
          Base(h).At({i, j}) =
              state.Coefficients(h).At({i, indices_.Span()[j]});
        }
      }
    }
  }
  void Restore(SCFStateView<T> state, std::span<T> effective) {
    const auto saved = memory_.Bind(storage_.Span(), 0);
    const auto count = state.density.size();
    std::copy_n(saved.begin(), count, state.density.begin());
    std::copy_n(saved.begin() + count, count, state.fock.begin());
    std::copy_n(saved.begin() + 2 * count, count, state.coefficients.begin());
    std::copy_n(saved.begin() + 3 * count, count, effective.begin());
    std::ranges::copy(occupations_.Span(), state.occupations.begin());
  }
  NDArray<T, 2> Base(std::size_t h) {
    return {memory_.Bind(storage_.Span(), 1)
                .subspan(h * n_ * active_, n_ * active_),
            {n_, active_}};
  }
  NDArray<T, 2> Scratch() {
    return {memory_.Bind(storage_.Span(), 2), {n_, active_}};
  }
  SCFResponseWorkspace<T> physical_;
  SCFOpenOrbitalOptimizerOptions options_;
  std::size_t n_, channels_, active_ = 0;
  TensorMemoryPlan<T, 5> memory_;
  Buffer<T> storage_;
  Buffer<std::size_t> indices_;
  Buffer<double> occupations_;
  bool disabled_ = false;
};

class SCFOpenOrbitalOptimizer {
 public:
  explicit SCFOpenOrbitalOptimizer(const Mole& molecule,
                                   SCFOpenOrbitalOptimizerOptions options = {})
      : owner_(molecule.ResourceOwner()), options_(options) {
    ArrayRequire(static_cast<bool>(owner_), ArrayErrorCode::kLayout);
    options_.Validate();
  }
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest& identity,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    options_.ValidateExecution();
    ArrayRequire(allocator == owner_->GetAllocator(), ArrayErrorCode::kLayout);
    // The foreign API rotates independent full matrices; no constrained lift.
    if constexpr (!std::same_as<SCFOrbitalChartFor<Orbitals>,
                                SCFOrbitalChart>) {
      ArrayRequire(false, ArrayErrorCode::kLayout);
      return {};
    } else {
      ArrayRequire(
          orbitals.OrbitalGroup(state.channels - 1) == state.channels - 1,
          ArrayErrorCode::kLayout);
      SCFOpenOrbitalOptimizerWorkspace<T> work(
          state.frame, identity, rank, state.channels,
          [&](std::size_t h, std::size_t i) {
            return state.occupations[h * state.frame.dimension + i];
          },
          orbitals, allocator, options_,
          std::min(limit, owner_->AvailableBytes()));
      return iterate(&work);
    }
  }

 private:
  std::shared_ptr<const MoleOwner> owner_;
  SCFOpenOrbitalOptimizerOptions options_;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_OPENORBITALOPTIMIZER_HPP
