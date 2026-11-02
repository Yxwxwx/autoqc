#ifndef AUTOQC_SCF_KDIIS_HPP
#define AUTOQC_SCF_KDIIS_HPP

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
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct SCFKDIISOptions {
  MixingOptions mixing = [] {
    MixingOptions value;
    value.history = 5;
    return value;
  }();
  std::size_t max_steps = 32;
  double max_step = .2, minimum_denominator = 1e-3;
  void Validate() const {
    mixing.Validate();
    ArrayRequire(max_steps > 0, ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(max_step) && max_step > 0 && max_step <= 1 &&
                     std::isfinite(minimum_denominator) &&
                     minimum_denominator > 0,
                 ArrayErrorCode::kNumeric);
  }
};

// Kollmar, IJQC 62, 617 (1997), Eqs. (83), (84), (89), (95), (98), (99).
// Physical Fock/occupations define the gradient and one-electron curvature;
// the effective ROHF Fock and canonical orbital energy gaps are not used.
template <LapackScalar T, class Chart = SCFOrbitalChart>
class SCFKDIISWorkspace {
 public:
  using OrbitalChart = Chart;
  template <class Orbitals>
  SCFKDIISWorkspace(SCFStateView<T> state, std::size_t rank,
                    const Orbitals& orbitals, Allocator allocator,
                    SCFKDIISOptions options = {},
                    std::size_t limit = kMaxAllocation)
      : frame_(state.frame),
        n_(frame_.dimension),
        rank_(rank),
        channels_(state.channels),
        groups_(ArraySizeAdd(
            orbitals.OrbitalGroup(channels_ ? channels_ - 1 : 0), 1)),
        pairs_(Chart::MaxCoordinates(n_)),
        capacity_(ArrayMultiply(groups_, pairs_)),
        options_(options),
        space_(capacity_),
        mixing_plan_(DIISWorkspace(space_, space_, options.mixing)) {
    static_assert(std::same_as<Chart, SCFOrbitalChartFor<Orbitals>>,
                  "KDIIS chart must match the orbital policy");
    if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
      static_assert(std::same_as<T, std::complex<double>>);
      ArrayRequire(channels_ == 1 && groups_ == 1 && rank_ % 2 == 0 &&
                       frame_.representation == AoRepresentation::kSpinor &&
                       orbitals.KramersOrder().size() == n_,
                   ArrayErrorCode::kLayout);
    }
    options_.Validate();
    ArrayRequire(n_ > 0 && rank_ <= n_ && channels_ > 0 && channels_ <= 2 &&
                     (groups_ == 1 || groups_ == channels_) &&
                     state.occupations.size() == channels_ * n_,
                 ArrayErrorCode::kShape);
    if constexpr (requires { orbitals.ValidateOptimizer(this); }) {
      orbitals.ValidateOptimizer(this);
    } else if constexpr (requires { orbitals.ValidateOptimizer(true); }) {
      orbitals.ValidateOptimizer(true);
    }
    const auto square = ArrayMultiply(n_, n_);
    numeric_plan_.Add(std::array{ArrayMultiply(channels_, square)});
    const auto chart_scratch = [&] {
      if constexpr (requires { Chart::MaxGradientWorkspaceElements(n_); }) {
        return Chart::MaxGradientWorkspaceElements(n_);
      } else {
        return std::size_t{};
      }
    }();
    numeric_plan_.Add(
        std::array{ArraySizeAdd(ArrayMultiply(4, square), chart_scratch)});
    numeric_plan_.Add(std::array{ArrayMultiply(3, capacity_)});
    numeric_plan_.Add(std::array{ArrayMultiply(channels_, square)});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = Take(numeric_plan_.Allocate(allocator));
    active_ = AllocateSolverBuffer<std::uint8_t>(allocator, n_);
    for (std::size_t g = 0; g < groups_; ++g) {
      if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
        charts_[g].emplace(n_, orbitals.KramersOrder(), allocator);
      } else {
        charts_[g].emplace(
            Chart::Reserve(n_, groups_ == 1 ? channels_ : 1, allocator));
      }
    }
    Rebind(state, orbitals);
    backing_ = Take(mixing_plan_.Allocate(allocator));
    mixing_.emplace(mixing_plan_, space_, space_, backing_.Span());
    Reset();
  }
  ~SCFKDIISWorkspace() = default;
  SCFKDIISWorkspace(const SCFKDIISWorkspace&) = delete;
  SCFKDIISWorkspace& operator=(const SCFKDIISWorkspace&) = delete;
  std::size_t Bytes() const {
    const auto chart_metadata = [&] {
      if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
        return Chart::ReservedMetadataBytes(n_, n_);
      } else if constexpr (requires {
                             Chart::ReservedMetadataBytes(n_, channels_);
                           }) {
        return ArrayMultiply(groups_, Chart::ReservedMetadataBytes(
                                          n_, groups_ == 1 ? channels_ : 1));
      } else {
        return ArraySizeAdd(
            ArrayMultiply(ArrayMultiply(channels_, n_), sizeof(double)),
            ArrayMultiply(capacity_, sizeof(SCFOrbitalChart::Pair)));
      }
    }();
    const auto metadata = ArraySizeAdd(chart_metadata, n_);
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(metadata, ArraySizeAdd(numeric_plan_.Bytes(),
                                            mixing_plan_.Bytes())));
  }
  void Reset() {
    history_ = {};
    steps_ = 0;
    disabled_ = false;
    rebind_ = true;
    space_.Fill(Vector(0));
  }
  template <class Orbitals>
  void Validate(const SCFProblemView<T>& problem, SCFStateView<T> state,
                const Orbitals& orbitals, const SCFOptions& options) const {
    // These controls act on a different iteration variable. Reject instead
    // of silently ignoring them during orbital updates.
    ArrayRequire(!options.soscf && options.damping == 0 &&
                     options.fock_damping == 0 && options.level_shift == 0 &&
                     options.diis == DIISKind::kCDIIS,
                 ArrayErrorCode::kLayout);
    ArrayRequire(problem.frame == frame_, ArrayErrorCode::kLayout);
    CheckState(state, orbitals, !rebind_);
    for (auto region : Regions()) {
      ArrayCheckScratch(region, problem.overlap, problem.hcore);
    }
    CheckMetadata(std::as_bytes(problem.overlap.Storage()));
    CheckMetadata(std::as_bytes(problem.hcore.Storage()));
  }
  template <class Orbitals, class Build, class Density, class Energy,
            class Response>
  bool TryStep(SCFStateView<T> state, std::span<T> effective, std::size_t rank,
               const Orbitals& orbitals, Build&& build, Density&& density,
               Energy&&, SCFReport& report, double gradient_tolerance,
               Response&&) {
    CheckState(state, orbitals, !rebind_);
    ArrayRequire(rank == rank_ && effective.size() == state.fock.size(),
                 ArrayErrorCode::kShape);
    for (auto region : Regions()) {
      ArrayRequire(
          !ArrayRangesOverlap(region.data(), region.size(), effective.data(),
                              effective.size_bytes()),
          ArrayErrorCode::kAliasing);
    }
    CheckMetadata(std::as_bytes(effective));
    for (auto values : StateRegions(state)) {
      ArrayRequire(
          !ArrayRangesOverlap(values.data(), values.size(), effective.data(),
                              effective.size_bytes()),
          ArrayErrorCode::kAliasing);
    }
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    if (rebind_) {
      Rebind(state, orbitals);
      rebind_ = false;
      CheckState(state, orbitals);
    }
    if (disabled_) {
      return false;
    }
    if (steps_ >= options_.max_steps) {
      disabled_ = true;
      ++report.kdiis_fallbacks;
      return false;
    }
    std::size_t coordinates = 0;
    for (std::size_t g = 0; g < groups_; ++g) {
      coordinates += charts_[g]->Coordinates();
    }
    if (coordinates == 0) {
      return false;
    }
    const BlasThreadScope threads(SolverThreads(options_.mixing.execution));
    auto theta = Vector(0), step = Vector(1), next = Vector(2);
    space_.Fill(step);
    double gradient_norm = 0;
    for (std::size_t h = 0; h < channels_; ++h) {
      SCFCheckHermitian(state.Fock(h).AsConst());
      MatmulInto(state.Fock(h), state.Coefficients(h), Scratch(0));
      MatmulInto(state.Coefficients(h).Adjoint(), Scratch(0), Fock(h));
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      if constexpr (requires { Chart::MaxGradientWorkspaceElements(n_); }) {
        charts_[g]->GradientInto(
            GroupFock(g).AsConst(), Coordinates(step, g).AsConst(),
            Coordinates(next, g), Part(1).subspan(4 * n_ * n_));
      }
      std::size_t k = g * pairs_;
      for (const auto& pair : charts_[g]->Pairs()) {
        const auto [p, q] = pair;
        T gradient{};
        double diagonal = 0;
        if constexpr (requires { Chart::MaxGradientWorkspaceElements(n_); }) {
          gradient = next.At({k});
          diagonal = charts_[g]->OrbitalCurvature(GroupFock(g).AsConst(),
                                                  k - g * pairs_);
        } else {
          for (std::size_t h = 0; h < GroupChannels(); ++h) {
            const auto weight =
                charts_[g]->Occupation(h, p) - charts_[g]->Occupation(h, q);
            const auto f = Fock(g + h);
            gradient += 2 * weight * f.At({q, p});
            diagonal += 2 * weight *
                        (std::real(f.At({q, q})) - std::real(f.At({p, p})));
          }
          if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
            const auto coordinate = k - g * pairs_;
            const auto other = charts_[g]->RotationPair(coordinate, 1);
            const auto f = Fock(g);
            const auto weight = charts_[g]->Occupation(0, other[0]) -
                                charts_[g]->Occupation(0, other[1]);
            gradient += Chart::PartnerCoordinate(
                coordinate, 2 * weight * f.At({other[1], other[0]}));
            diagonal += 2 * weight *
                        (std::real(f.At({other[1], other[1]})) -
                         std::real(f.At({other[0], other[0]})));
          }
        }
        ArrayRequire(SolverFinite(gradient) && std::isfinite(diagonal),
                     ArrayErrorCode::kNumeric);
        gradient_norm = std::hypot(gradient_norm, std::abs(gradient));
        // Kollmar (1996), p. 8210: replace negative denominators by a
        // positive value; small positive denominators need the same guard.
        if (diagonal < options_.minimum_denominator) {
          diagonal = options_.minimum_denominator;
          ++report.kdiis_denominator_corrections;
        }
        step.At({k++}) = -gradient / diagonal;
      }
    }
    report.kdiis_gradient_norm = gradient_norm;
    // A fixed electronic RKB chart may be stationary while the full DHF
    // residual still needs an electronic-branch update by the method.
    if (gradient_norm <= gradient_tolerance) {
      disabled_ = true;
      ++report.kdiis_fallbacks;
      return false;
    }
    history_ = PushMixingHistoryInto(*mixing_, history_, theta.AsConst(),
                                     step.AsConst());
    const auto fit = KDIISInto(*mixing_, history_, next, options_.mixing);
    ArrayRequire(fit.output_valid, ArrayErrorCode::kNumeric);
    space_.Copy(next, step);
    space_.Axpy(-1., theta, step);
    const auto norm = space_.Norm(step);
    ArrayRequire(std::isfinite(norm), ArrayErrorCode::kNumeric);
    if (norm > options_.max_step) {
      space_.Scale(options_.max_step / norm, step);
      space_.Copy(theta, next);
      space_.Axpy(1., step, next);
      history_ = {};
      ++report.kdiis_limited_steps;
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      Rotate(state.Coefficients(g).AsConst(), step, g, Staged(g));
      if (groups_ == 1 && channels_ == 2) {
        CopyInto(Staged(0).AsConst(), Staged(1));
      }
    }
    space_.Copy(next, theta);
    std::ranges::copy(Part(3), state.coefficients.begin());
    for (std::size_t h = 0; h < channels_; ++h) {
      density(h);
    }
    ++report.exact_fock_calls;
    build(state, effective);
    ++report.kdiis_steps;
    ++steps_;
    report.kdiis_extrapolations += fit.extrapolated;
    return true;
  }

 private:
  template <class Result>
  static auto Take(Result result) {
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result.Value());
  }
  std::size_t GroupChannels() const {
    return groups_ == 1 ? channels_ : 1;
  }
  auto Regions() const {
    return std::array{
        std::as_bytes(numeric_.Span()), std::as_bytes(backing_.Span()),
        std::as_bytes(active_.Span()), std::as_bytes(std::span(this, 1))};
  }
  static auto StateRegions(SCFStateView<T> state) {
    return std::array{std::as_bytes(state.density), std::as_bytes(state.fock),
                      std::as_bytes(state.coefficients),
                      std::as_bytes(state.energies),
                      std::as_bytes(state.occupations)};
  }
  template <class Orbitals>
  void CheckState(SCFStateView<T> state, const Orbitals& orbitals,
                  bool check_binding = true) const {
    ArrayRequire(state.frame == frame_ && state.channels == channels_ &&
                     state.coefficients.size() == channels_ * n_ * n_ &&
                     state.fock.size() == state.coefficients.size() &&
                     state.density.size() == state.fock.size() &&
                     state.occupations.size() == channels_ * n_ &&
                     state.energies.size() == state.occupations.size(),
                 ArrayErrorCode::kShape);
    const auto values = StateRegions(state);
    for (std::size_t i = 0; i < values.size(); ++i) {
      CheckMetadata(values[i]);
      for (auto region : Regions()) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values[i].data(), values[i].size()),
                     ArrayErrorCode::kAliasing);
      }
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!ArrayRangesOverlap(values[i].data(), values[i].size(),
                                         values[j].data(), values[j].size()),
                     ArrayErrorCode::kAliasing);
      }
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
        charts_[0]->ValidateBase(state.Coefficients(h).AsConst());
      }
      const auto g = orbitals.OrbitalGroup(h);
      ArrayRequire(g == (groups_ == 1 ? 0 : h), ArrayErrorCode::kLayout);
      for (std::size_t i = 0; check_binding && i < n_; ++i) {
        ArrayRequire(static_cast<bool>(active_.Span()[i]) ==
                         bool(orbitals.SOSCFActive(rank_, i)),
                     ArrayErrorCode::kLayout);
        ArrayRequire(state.occupations[h * n_ + i] ==
                         charts_[g]->Occupation(groups_ == 1 ? h : 0, i),
                     ArrayErrorCode::kLayout);
      }
    }
    if constexpr (requires { orbitals.SymmetryLabels(0); }) {
      ArrayRequire(!check_binding || domain_ == DomainIdentity(orbitals),
                   ArrayErrorCode::kLayout);
    }
    if (groups_ == 1 && channels_ == 2) {
      for (std::size_t i = 0; i < n_ * n_; ++i) {
        ArrayRequire(std::abs(state.coefficients[i] -
                              state.coefficients[n_ * n_ + i]) <= 1e-12,
                     ArrayErrorCode::kLayout);
      }
    }
  }
  template <class Orbitals>
  BasisDigest DomainIdentity(const Orbitals& orbitals) const {
    BasisHash hash;
    hash.Text("autoqc-kdiis-multiplet-domain-v1");
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto labels = orbitals.SymmetryLabels(g);
      hash.Word(g);
      hash.Word(labels.size());
      for (const auto& label : labels) {
        hash.Word(label.convention);
        hash.Word(label.irrep);
        hash.Word(label.row);
        hash.Word(label.copy);
      }
    }
    return hash.Finish();
  }
  template <class Orbitals>
  void Rebind(SCFStateView<T> state, const Orbitals& orbitals) {
    for (std::size_t i = 0; i < n_; ++i) {
      active_.Span()[i] = orbitals.SOSCFActive(rank_, i);
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      const NDArray<const double, 2> filling(
          state.occupations.subspan(g * n_, GroupChannels() * n_),
          {GroupChannels(), n_});
      const auto select = [&](std::size_t p, std::size_t q) {
        if constexpr (requires { orbitals.SOSCFPair(g, p, q); }) {
          return orbitals.SOSCFPair(g, p, q);
        } else {
          return true;
        }
      };
      if constexpr (requires { orbitals.SymmetryLabels(g); }) {
        charts_[g]->Reset(filling, orbitals.SymmetryLabels(g), active_.Span(),
                          select);
      } else {
        charts_[g]->Reset(filling, active_.Span(), select);
      }
    }
    if constexpr (requires { orbitals.SymmetryLabels(0); }) {
      domain_ = DomainIdentity(orbitals);
    }
  }
  void CheckMetadata(std::span<const std::byte> values) const {
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto check = [&](auto region) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size_bytes(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      };
      if constexpr (requires { charts_[g]->Storage(); }) {
        for (auto region : charts_[g]->Storage()) {
          check(region);
        }
      } else {
        check(std::as_bytes(charts_[g]->Pairs()));
      }
    }
  }
  NDArray<T, 3> GroupFock(std::size_t group) {
    return {Part(0).subspan(group * n_ * n_, GroupChannels() * n_ * n_),
            {GroupChannels(), n_, n_}};
  }
  NDArray<T, 1> Coordinates(NDArray<T, 1> v, std::size_t group) const {
    return v.SliceAxis(
        0, NDArraySlice::Range(group * pairs_,
                               group * pairs_ + charts_[group]->Coordinates()));
  }
  std::span<T> Part(std::size_t slot) {
    return numeric_plan_.Bind(numeric_.Span(), slot);
  }
  NDArray<T, 1> Vector(std::size_t i) {
    return {Part(2).subspan(i * capacity_, capacity_), {capacity_}};
  }
  NDArray<T, 2> Fock(std::size_t h) {
    return {Part(0).subspan(h * n_ * n_, n_ * n_), {n_, n_}};
  }
  NDArray<T, 2> Scratch(std::size_t i) {
    return {Part(1).subspan(i * n_ * n_, n_ * n_), {n_, n_}};
  }
  NDArray<T, 2> Staged(std::size_t h) {
    return {Part(3).subspan(h * n_ * n_, n_ * n_), {n_, n_}};
  }
  void Rotate(NDArray<const T, 2> c, NDArray<T, 1> step, std::size_t group,
              NDArray<T, 2> output) {
    auto generator = Scratch(0), unitary = Scratch(1), term = Scratch(2),
         temp = Scratch(3);
    FillInto(generator, T{});
    FillInto(unitary, T{});
    FillInto(term, T{});
    if constexpr (requires { Chart::MaxGradientWorkspaceElements(n_); }) {
      // The density derivative is [K,n]. Recover K using any channel with
      // nonzero occupation difference; this preserves every linked row/TR
      // phase.
      charts_[group]->DensityResponseAtOriginInto(
          Coordinates(step, group).AsConst(), GroupFock(group));
      for (std::size_t p = 0; p < n_; ++p) {
        for (std::size_t q = p + 1; q < n_; ++q) {
          for (std::size_t h = 0; h < GroupChannels(); ++h) {
            const auto weight = charts_[group]->Occupation(h, p) -
                                charts_[group]->Occupation(h, q);
            if (weight != 0) {
              const auto z = GroupFock(group).At({h, q, p}) / weight;
              generator.At({q, p}) = z;
              generator.At({p, q}) = -ArrayConjugate(z);
              break;
            }
          }
        }
      }
    } else {
      std::size_t k = group * pairs_;
      for (const auto& pair : charts_[group]->Pairs()) {
        const auto z = step.At({k++});
        generator.At({pair[1], pair[0]}) = z;
        generator.At({pair[0], pair[1]}) = -ArrayConjugate(z);
        if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
          const auto coordinate = k - 1 - group * pairs_;
          const auto other = charts_[group]->RotationPair(coordinate, 1);
          const auto partner = Chart::PartnerCoordinate(coordinate, z);
          generator.At({other[1], other[0]}) = partner;
          generator.At({other[0], other[1]}) = -std::conj(partner);
        }
      }
    }
    for (std::size_t i = 0; i < n_; ++i) {
      unitary.At({i, i}) = term.At({i, i}) = T{1};
    }
    // ||generator||_F <= 2 (sqrt(2) for independent pairs): the bounded
    // converged Taylor exponential avoids
    // diagonalization and the paper's quadratic truncation/Schmidt error.
    bool converged = false;
    for (int order = 1; order <= 32; ++order) {
      MatmulInto(term, generator, temp, {}, T(1. / order));
      std::swap(term, temp);
      CopyInto(term.AsConst(), unitary, T{1}, T{1});
      double norm = 0;
      for (const auto value : term.Storage()) {
        norm = std::hypot(norm, std::abs(value));
      }
      if (norm <= std::numeric_limits<double>::epsilon()) {
        converged = true;
        break;
      }
    }
    ArrayRequire(converged, ArrayErrorCode::kNumeric);
    MatmulInto(c, unitary, output);
    if constexpr (requires { Chart::MaxGradientWorkspaceElements(n_); }) {
      for (std::size_t j = 0; j < n_; ++j) {
        if (!active_.Span()[j]) {
          for (std::size_t i = 0; i < n_; ++i) {
            output.At({i, j}) = c.At({i, j});
          }
        }
      }
    }
  }
  AOFrame frame_;
  BasisDigest domain_{};
  std::size_t n_, rank_, channels_, groups_, pairs_, capacity_, steps_ = 0;
  SCFKDIISOptions options_;
  NDArraySpace<T, double> space_;
  MixingWorkspacePlan<NDArraySpace<T, double>, NDArraySpace<T, double>>
      mixing_plan_;
  TensorMemoryPlan<T, 4> numeric_plan_;
  Buffer<T> numeric_;
  Buffer<std::byte> backing_;
  Buffer<std::uint8_t> active_;
  std::array<std::optional<Chart>, 2> charts_;
  std::optional<
      MixingWorkspace<NDArraySpace<T, double>, NDArraySpace<T, double>>>
      mixing_;
  MixingHistory history_;
  bool disabled_ = false, rebind_ = true;
};

struct SCFKDIIS {
  SCFKDIISOptions options;
  template <LapackScalar T, class Orbitals, class Iterate>
  SCFReport operator()(SCFStateView<T> state, const BasisDigest&,
                       std::size_t rank, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit,
                       Iterate&& iterate) const {
    SCFKDIISWorkspace<T, SCFOrbitalChartFor<Orbitals>> workspace(
        state, rank, orbitals, allocator, options, limit);
    return iterate(&workspace);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_KDIIS_HPP
