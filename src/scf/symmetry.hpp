#ifndef AUTOQC_SCF_SYMMETRY_HPP
#define AUTOQC_SCF_SYMMETRY_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "mol/symmetry.hpp"
#include "scf/composition.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/iteration.hpp"
#include "scf/mean_field.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry_orbitals.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Registration proves covariance of the mathematical operator, not numerical
// invariance of a particular matrix/source. Actual S/h are checked separately.
template <class Term>
inline constexpr bool kPointGroupScalarTerm = [] {
  if constexpr (requires { TermTraits<Term>::kPointGroupScalar; }) {
    return TermTraits<Term>::kPointGroupScalar;
  } else {
    return false;
  }
}();
template <>
inline constexpr bool
    kPointGroupScalarTerm<OneBody<ElectronSpecies, NonrelativisticModel>> =
        true;
template <>
inline constexpr bool
    kPointGroupScalarTerm<SameSpeciesCoulomb<ElectronSpecies>> = true;
template <>
inline constexpr bool kPointGroupScalarTerm<ScalarEnergy> = true;
template <>
inline constexpr bool kPointGroupScalarTerm<ClampedNucleiEnergy> = true;

// Explicit caller-owned workspace. Initial SALCs/maps/labels are separate
// immutable payload; retained labels and sorting/active tables are writable.
template <class Group, class Antiunitary = NoTimeReversalReduction>
LapackWorkspaceSize SCFAdaptedOrbitalWorkspace(
    std::span<const SymmetryBasisLabel> labels) {
  const auto n = labels.size();
  const auto metric = [&] {
    if constexpr (std::same_as<Antiunitary, RequireTimeReversal>) {
      return SymmetryKramersMetricWorkspace<Group>(labels).controlled;
    } else {
      static_assert(std::same_as<Antiunitary, NoTimeReversalReduction>);
      return SymmetryMetricWorkspace<Group>(labels);
    }
  }();
  return ArrayLapackSize<std::complex<double>>(metric, ArrayMultiply(n, n),
                                               ArrayMultiply(2, n));
}

// One-channel native spinor/RKB policy for the first eight double groups.
// Physical metric/branch rules remain in the existing physical policy. The
// optional TR policy requires an actual, jointly gauged AO action and basis.
template <class Group, class Physical = SCFIndependentOrbitals,
          class Antiunitary = NoTimeReversalReduction>
class SCFAdaptedOrbitals : public Physical {
  static_assert(Group::kDoubleGroup);
  static_assert(std::same_as<Physical, SCFIndependentOrbitals> ||
                std::same_as<Physical, RkbSCFOrbitals>);
  using C = std::complex<double>;
  static constexpr bool kPaired =
      std::same_as<Antiunitary, RequireTimeReversal>;
  static_assert(kPaired || std::same_as<Antiunitary, NoTimeReversalReduction>);

 public:
  using OrbitalChart = SCFMultipletOrbitalChart<Group, Antiunitary>;
  using Theta = std::conditional_t<kPaired, MonomialAntiunitaryAction,
                                   NoTimeReversalReduction>;
  SCFAdaptedOrbitals(AOFrame frame, const MonomialGroupAction<Group>& action,
                     NDArray<const C, 2> salc,
                     std::span<const SymmetryBasisLabel> labels,
                     LapackWorkspace<C> workspace,
                     std::span<SymmetryBasisLabel> retained,
                     std::span<std::size_t> sorting,
                     std::span<std::uint8_t> active,
                     std::span<const std::size_t> occupations = {},
                     std::size_t limit = kMaxAllocation,
                     double tolerance = 1e-10, const Theta& theta = {})
      : frame_(frame),
        action_(action),
        salc_(salc),
        labels_(labels),
        workspace_(workspace),
        retained_(retained),
        sorting_(sorting),
        active_(active),
        occupations_(occupations),
        tolerance_(tolerance),
        theta_(theta) {
    const auto n = frame.dimension;
    ArrayRequire(n > 0 && action.Dimension() == n && labels.size() == n &&
                     retained.size() == n && sorting.size() == n &&
                     active.size() == n,
                 ArrayErrorCode::kShape);
    ArrayRequire(frame.representation == AoRepresentation::kSpinor,
                 ArrayErrorCode::kLayout);
    if constexpr (std::same_as<Physical, RkbSCFOrbitals>) {
      Physical::ValidateFrame(frame);
    } else {
      ArrayRequire(frame.layout == AOFrameLayout::kNative,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(std::isfinite(tolerance) && tolerance > 0 && tolerance < 1,
                 ArrayErrorCode::kNumeric);
    const auto needed = SCFAdaptedOrbitalWorkspace<Group, Antiunitary>(labels);
    ArrayLapackSpace(workspace, needed, salc);
    ArrayRequire(ArraySizeAdd(Bytes(), ExternalPayloadBytes()) <= limit,
                 ArrayErrorCode::kWorkspace);
    MonomialCheckMatrix(salc, n, n);
    ArrayRequire(
        occupations.empty() || occupations.size() == Group::kIrrepCount,
        ArrayErrorCode::kShape);
    dimension_ = Group::Dimension(labels.front().irrep);
    for (const auto& label : labels) {
      ArrayRequire(Group::CentralSign(label.irrep) == -1 &&
                       Group::Dimension(label.irrep) == dimension_,
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t p = 0; p < n; ++p) {
      ArrayRequire(action.Destinations(Group::kCentral)[p] == p &&
                       action.Phases(Group::kCentral)[p] == 2,
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t g = 0; g < occupations.size(); ++g) {
      ArrayRequire(occupations[g] % Group::Dimension(g) == 0 &&
                       (Group::CentralSign(g) == -1 || occupations[g] == 0),
                   ArrayErrorCode::kLayout);
      if constexpr (kPaired) {
        const auto dual = Group::Dual(g);
        ArrayRequire(dual == g ? occupations[g] % 2 == 0
                               : occupations[g] == occupations[dual],
                     ArrayErrorCode::kLayout);
      }
    }
    if constexpr (kPaired) {
      const auto offsets = SymmetryKramersOffsets<Group>(labels);
      for (std::size_t g = 0; g < occupations.size(); ++g) {
        ArrayRequire(occupations[g] <= offsets[g + 1] - offsets[g],
                     ArrayErrorCode::kShape);
      }
    }
    for (auto a : MutableStorage()) {
      ArrayCheckScratch(a, salc);
      for (auto b : {std::as_bytes(labels_), std::as_bytes(occupations_)}) {
        ArrayRequire(!ArrayRangesOverlap(a.data(), a.size_bytes(), b.data(),
                                         b.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
    const auto buffers = MutableStorage();
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      ArrayRequire(
          !ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(), this,
                              sizeof(*this)),
          ArrayErrorCode::kAliasing);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(
            !ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(),
                                buffers[j].data(), buffers[j].size_bytes()),
            ArrayErrorCode::kAliasing);
      }
      for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
        for (auto map : {std::as_bytes(action_.Destinations(g)),
                         std::as_bytes(action_.Phases(g))}) {
          ArrayRequire(
              !ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(),
                                  map.data(), map.size_bytes()),
              ArrayErrorCode::kAliasing);
        }
      }
      if constexpr (kPaired) {
        for (auto source : {std::as_bytes(theta_.Destinations()),
                            std::as_bytes(theta_.Phases())}) {
          ArrayRequire(
              !ArrayRangesOverlap(buffers[i].data(), buffers[i].size_bytes(),
                                  source.data(), source.size_bytes()),
              ArrayErrorCode::kAliasing);
        }
      }
    }
    ArrayRequire(
        SymmetryBasisCovarianceError(action_, salc_, labels_) <= tolerance_,
        ArrayErrorCode::kLayout);
    if constexpr (kPaired) {
      ArrayRequire(theta_.Dimension() == n && theta_.SquareSign() == -1 &&
                       theta_.CommutationError(action_) <= tolerance_ &&
                       SymmetryKramersPairingDefect<Group>(
                           theta_, salc_, labels_) <= tolerance_,
                   ArrayErrorCode::kLayout);
    }
    std::fill(active_.begin(), active_.end(), 0);
  }
  ~SCFAdaptedOrbitals() = default;
  SCFAdaptedOrbitals(const SCFAdaptedOrbitals&) = delete;
  SCFAdaptedOrbitals& operator=(const SCFAdaptedOrbitals&) = delete;
  template <class Steps>
  static void ValidateOptimizer(const Steps* steps) {
    if constexpr (!std::same_as<SCFOrbitalChartFor<Steps>, OrbitalChart>) {
      ArrayRequire(steps == nullptr, ArrayErrorCode::kLayout);
    }
  }
  std::size_t Bytes() const {
    std::size_t bytes = sizeof(*this);
    for (auto storage : MutableStorage()) {
      bytes = ArraySizeAdd(bytes, storage.size_bytes());
    }
    return bytes;
  }
  // Vendor workspace is separate from allocator-controlled caller buffers.
  std::size_t ExternalPayloadBytes() const {
    if constexpr (kPaired) {
      return SymmetryKramersEighWorkspace<Group>(labels_).external_bytes;
    } else {
      return 0;
    }
  }
  static std::size_t OrbitalGroup(std::size_t) {
    return 0;
  }
  std::span<const SymmetryBasisLabel> SymmetryLabels(std::size_t group) const {
    ArrayRequire(group == 0 && rank_ > 0, ArrayErrorCode::kBounds);
    return retained_.first(rank_);
  }
  void PrepareReference(const SCFResult<C>& reference) const {
    rank_ = 0;
    const auto rank = reference.Report().rank;
    ArrayRequire(reference.Frame() == frame_ && reference.Channels() == 1 &&
                     rank > 0 && rank <= frame_.dimension,
                 ArrayErrorCode::kLayout);
    if constexpr (requires { Physical::ValidateRank(frame_, rank); }) {
      Physical::ValidateRank(frame_, rank);
    }
    const auto snapshot = reference.PointGroupState();
    ArrayRequire(snapshot.IsDoubleGroup() &&
                     snapshot.Convention() == Group::kConvention &&
                     snapshot.RequiresTimeReversal() == kPaired,
                 ArrayErrorCode::kLayout);
    const auto request = snapshot.DoubleGroupRequest();
    ArrayRequire(request.matrix_tolerance == tolerance_ &&
                     request.occupations.has_value() == !occupations_.empty(),
                 ArrayErrorCode::kLayout);
    if (!occupations_.empty()) {
      ArrayRequire(
          std::ranges::equal(
              occupations_,
              std::span(*request.occupations).first(Group::kIrrepCount)),
          ArrayErrorCode::kLayout);
    }
    const auto digest = SCFDoubleGroupOrbitalIdentity(
        frame_.dimension, rank,
        [&](std::size_t) { return reference.Coefficients(); },
        [&](std::size_t, std::size_t j) { return reference.Occupations()[j]; },
        snapshot.Words(),
        [&](std::size_t j) {
          return snapshot.Words()[SCFPointGroupStorage::kHeaderWords + j];
        });
    ArrayRequire(std::ranges::equal(digest, snapshot.OrbitalIdentity()),
                 ArrayErrorCode::kLayout);
    snapshot.ValidateEnergies(reference.Energies().first(rank));
    for (auto matrix :
         {reference.Overlap(), reference.Hcore(), reference.Density(),
          reference.Fock(), reference.Coefficients()}) {
      CheckExternal(matrix);
    }
    metric_error_ = RequireInvariant(reference.Overlap());
    core_error_ = RequireInvariant(reference.Hcore());
    (void)RequireInvariant(reference.Density());
    (void)RequireInvariant(reference.Fock());
    std::array<std::size_t, Group::kIrrepCount> occupied{};
    std::size_t electrons = 0;
    for (std::size_t j = 0; j < rank; ++j) {
      retained_[j] = snapshot.Label(j);
      active_[j] = snapshot.Active(j);
      const auto filling = reference.Occupations()[j];
      ArrayRequire((filling == 0 || filling == 1) &&
                       (active_[j] || filling == 0) &&
                       filling == reference.Occupations()[j - retained_[j].row],
                   ArrayErrorCode::kLayout);
      if constexpr (kPaired) {
        ArrayRequire(
            filling ==
                reference.Occupations()[snapshot.KramersPartner(j).first],
            ArrayErrorCode::kLayout);
      }
      if (filling > 0) {
        ++occupied[retained_[j].irrep];
        ++electrons;
      }
    }
    ArrayRequire(
        electrons == reference.Molecule().View().electrons &&
            (!request.occupations ||
             std::ranges::equal(
                 occupied,
                 std::span(*request.occupations).first(Group::kIrrepCount))),
        ArrayErrorCode::kLayout);
    const auto coefficients =
        reference.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
    ArrayRequire(
        SymmetryBasisCovarianceError(action_, coefficients,
                                     retained_.first(rank)) <= tolerance_,
        ArrayErrorCode::kLayout);
    if constexpr (kPaired) {
      ArrayRequire(
          SymmetryKramersPairingDefect<Group>(
              theta_, coefficients, retained_.first(rank)) <= tolerance_,
          ArrayErrorCode::kLayout);
    }
    std::fill(active_.begin() + static_cast<std::ptrdiff_t>(rank),
              active_.end(), 0);
    rank_ = rank;
  }
  bool SOSCFActive(std::size_t rank, std::size_t column) const {
    ArrayRequire(rank == rank_ && column < frame_.dimension,
                 ArrayErrorCode::kShape);
    return active_[column] != 0;
  }
  bool SOSCFPair(std::size_t, std::size_t p, std::size_t q) const {
    ArrayRequire(p < rank_ && q < rank_, ArrayErrorCode::kBounds);
    return retained_[p].irrep == retained_[q].irrep &&
           retained_[p].row == retained_[q].row;
  }
  double ShiftWeight(SCFStateView<C> state,
                     std::span<const SCFOccupation> filling, std::size_t rank,
                     std::size_t channel, std::size_t p) const {
    ArrayRequire(
        channel == 0 && filling.size() == 1 && rank == rank_ && p < rank,
        ArrayErrorCode::kShape);
    return active_[p] ? 1 - state.occupations[p] / filling[0].weight : 0.;
  }
  void ValidateInitial(const SCFProblemView<C>& problem,
                       std::span<const SCFOccupation> filling,
                       SCFStateView<C> state, bool supplied, NDArray<C, 2> a,
                       NDArray<C, 2> b) const {
    rank_ = 0;
    CheckState(state);
    ArrayRequire(problem.frame == frame_ && state.frame == frame_ &&
                     state.channels == 1 && filling.size() == 1,
                 ArrayErrorCode::kLayout);
    CheckFilling(filling[0], frame_.dimension);
    CheckExternal(problem.overlap);
    CheckExternal(problem.hcore);
    CheckExternal(state.Density(0));
    CheckExternal(state.Fock(0));
    CheckExternal(state.Coefficients(0));
    CheckExternal(NDArray<double, 1>(state.energies, {frame_.dimension}));
    CheckExternal(NDArray<double, 1>(state.occupations, {frame_.dimension}));
    CheckExternal(a);
    CheckExternal(b);
    ArrayCheckOutput(state.Density(0), problem.overlap, problem.hcore,
                     state.Fock(0), state.Coefficients(0));
    ArrayCheckOutput(state.Fock(0), problem.overlap, problem.hcore,
                     state.Coefficients(0));
    ArrayCheckOutput(state.Coefficients(0), problem.overlap, problem.hcore);
    metric_error_ = RequireInvariant(problem.overlap);
    core_error_ = RequireInvariant(problem.hcore);
    Physical::ValidateInitial(problem, filling, state, supplied, a, b);
    if (supplied) {
      RequireInvariant(state.Density(0).AsConst());
    }
  }
  std::size_t Orthogonalize(const SCFProblemView<C>& problem,
                            NDArray<C, 2> output, double cutoff) const {
    rank_ = 0;
    ArrayRequire(problem.frame == frame_ && std::isfinite(cutoff) &&
                     cutoff > 0 && cutoff < 1,
                 ArrayErrorCode::kLayout);
    CheckExternal(output);
    CheckExternal(problem.overlap);
    CheckExternal(problem.hcore);
    metric_error_ = RequireInvariant(problem.overlap);
    core_error_ = RequireInvariant(problem.hcore);
    ArrayCheckOutput(output, problem.overlap, problem.hcore);
    const auto metric = Physical::PrepareMetric(problem, Matrix(0));
    WhiteningOptions options;
    options.relative_cutoff = cutoff;
    const auto spectrum = NDArray<double, 1>(
        workspace_.real.first(frame_.dimension), {frame_.dimension});
    const LapackWorkspace<C> work{workspace_.scalar.subspan(Square()),
                                  workspace_.real.subspan(2 * frame_.dimension),
                                  workspace_.integer};
    const auto report = [&] {
      if constexpr (kPaired) {
        return SymmetryKramersMetricInto(action_, theta_, salc_, labels_,
                                         metric, output, retained_, spectrum,
                                         work, options, tolerance_);
      } else {
        return SymmetryMetricInto(action_, salc_, labels_, metric, output,
                                  retained_, spectrum, work, options,
                                  tolerance_);
      }
    }();
    ArrayRequire(report.metric.status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    rank_ = report.metric.rank;
    if constexpr (requires { Physical::ValidateRank(frame_, rank_); }) {
      Physical::ValidateRank(frame_, rank_);
    }
    Physical::FinishMetric(problem,
                           output.SliceAxis(1, NDArraySlice::Range(0, rank_)));
    ArrayRequire(
        SymmetryBasisCovarianceError(
            action_,
            output.AsConst().SliceAxis(1, NDArraySlice::Range(0, rank_)),
            retained_.first(rank_)) <= tolerance_,
        ArrayErrorCode::kNumeric);
    RequirePairing(
        output.AsConst().SliceAxis(1, NDArraySlice::Range(0, rank_)));
    transform_ = output.AsConst().SliceAxis(1, NDArraySlice::Range(0, rank_));
    return rank_;
  }
  void Diagonalize(NDArray<const C, 2> fock, SCFStateView<C> state,
                   std::size_t channel, SCFOccupation filling,
                   NDArray<const C, 2> transform) const {
    CheckState(state);
    ArrayRequire(rank_ > 0 && channel == 0 && state.channels == 1 &&
                     state.frame == frame_ &&
                     transform.shape()[0] == frame_.dimension &&
                     transform.shape()[1] == rank_,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        transform.data() == transform_.data() &&
            std::ranges::equal(transform.strides(), transform_.strides()) &&
            transform.IsConjugated() == transform_.IsConjugated(),
        ArrayErrorCode::kLayout);
    CheckFilling(filling, rank_);
    CheckExternal(fock);
    CheckExternal(transform);
    CheckExternal(state.Coefficients(0));
    const auto n = frame_.dimension;
    ArrayRequire(state.energies.size() == n && state.occupations.size() == n,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(state.Coefficients(0), fock, transform);
    const auto energies = NDArray<double, 1>(state.energies, {n});
    const auto occupations = NDArray<double, 1>(state.occupations, {n});
    CheckExternal(energies);
    CheckExternal(occupations);
    ArrayCheckOutput(energies, fock, transform, state.Coefficients(0),
                     occupations);
    ArrayCheckOutput(occupations, fock, transform, state.Coefficients(0));
    RequireInvariant(fock);
    const auto product = Matrix(0, n, rank_),
               projected = Matrix(1, rank_, rank_),
               vectors = Matrix(2, rank_, rank_), rotated = Matrix(3, n, rank_);
    const auto pack = workspace_.scalar.subspan(4 * Square(), 2 * Square());
    MatmulInto(fock, transform, product, pack);
    MatmulInto(transform.Adjoint(), product, projected, pack);
    auto values =
        NDArray<double, 1>(workspace_.real.subspan(2 * n, rank_), {rank_});
    const LapackWorkspace<C> work{workspace_.scalar.subspan(7 * Square()),
                                  workspace_.real.subspan(3 * n),
                                  workspace_.integer};
    const auto result = [&] {
      if constexpr (kPaired) {
        return SymmetryKramersEighInto<Group>(projected.AsConst(),
                                              retained_.first(rank_), values,
                                              vectors, work, tolerance_);
      } else {
        return SymmetryEighInto<Group>(projected.AsConst(),
                                       retained_.first(rank_), values, vectors,
                                       work, tolerance_);
      }
    }();
    ArrayRequire(result.status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    MatmulInto(transform, vectors, rotated, pack);
    RequirePairing(rotated.AsConst());
    FillInto(state.Coefficients(0), C{});
    CopyInto(rotated,
             state.Coefficients(0).SliceAxis(1, NDArraySlice::Range(0, rank_)));
    std::fill(state.energies.begin(), state.energies.end(),
              std::numeric_limits<double>::infinity());
    for (std::size_t j = 0; j < rank_; ++j) {
      state.energies[j] = values.At({j});
    }
    std::ranges::fill(state.occupations, 0.);
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<C> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<C, 2> scratch,
                      Diagonalize&& diagonalize) const {
    CheckState(state);
    ArrayRequire(rank == rank_ && filling.size() == 1, ArrayErrorCode::kLayout);
    CheckFilling(filling[0], rank);
    Physical::UpdateOrbitals(
        state, filling, rank, initial, scratch, [&](std::size_t channel) {
          diagonalize(channel);
          Sort(state);
          std::ranges::fill(state.occupations, 0.);
          std::fill_n(state.occupations.data() + filling[0].first,
                      filling[0].count, filling[0].weight);
        });
    Restore(state);
    if (!occupations_.empty()) {
      std::array<std::size_t, Group::kIrrepCount> remaining{};
      std::copy(occupations_.begin(), occupations_.end(), remaining.begin());
      std::ranges::fill(state.occupations, 0.);
      if constexpr (kPaired) {
        const auto offsets =
            SymmetryKramersOffsets<Group>(retained_.first(rank_));
        for (std::size_t j = 0; j < rank_; ++j) {
          const auto partner = SymmetryKramersEigensolver<Group>::Partner(
                                   offsets, retained_.first(rank_), j)
                                   .first;
          auto& count = remaining[retained_[j].irrep];
          if (j < partner && active_[j] && count) {
            auto& other = remaining[retained_[partner].irrep];
            ArrayRequire(&count == &other ? count >= 2 : other > 0,
                         ArrayErrorCode::kShape);
            state.occupations[j] = state.occupations[partner] = 1.;
            --count;
            --other;
          }
        }
      } else {
        for (std::size_t j = 0; j < rank_; j += dimension_) {
          auto& count = remaining[retained_[j].irrep];
          if (active_[j] && count) {
            std::fill_n(state.occupations.data() + j, dimension_,
                        filling[0].weight);
            count -= dimension_;
          }
        }
      }
      for (auto count : remaining) {
        ArrayRequire(count == 0, ArrayErrorCode::kShape);
      }
    }
    for (std::size_t j = 0; j < rank_; ++j) {
      ArrayRequire(
          state.occupations[j] == state.occupations[j - retained_[j].row],
          ArrayErrorCode::kLayout);
    }
    if constexpr (kPaired) {
      const auto offsets =
          SymmetryKramersOffsets<Group>(retained_.first(rank_));
      for (std::size_t j = 0; j < rank_; ++j) {
        const auto partner = SymmetryKramersEigensolver<Group>::Partner(
                                 offsets, retained_.first(rank_), j)
                                 .first;
        ArrayRequire(state.occupations[j] == state.occupations[partner] &&
                         active_[j] == active_[partner],
                     ArrayErrorCode::kLayout);
      }
    }
  }

  void AnnotateReport(SCFReport& report, SCFStateView<C> state,
                      std::span<std::uint64_t> words) const {
    if (words.empty()) {
      return;
    }
    CheckState(state);
    const auto n = frame_.dimension;
    ArrayRequire(
        rank_ > 0 && report.rank == rank_ &&
            words.size() == SCFPointGroupStorage::Words(n, 1) &&
            words[0] == SCFPointGroupStorage::kDoubleMagic &&
            words[2] == Group::kConvention &&
            words[std::to_underlying(SCFPointGroupWord::kDimension)] == n &&
            words[std::to_underlying(SCFPointGroupWord::kChannels)] == 1 &&
            words[8] < 4 && static_cast<bool>(words[8] & 2U) == kPaired,
        ArrayErrorCode::kLayout);
    CheckExternal(NDArray<std::uint64_t, 1>(words, {words.size()}));
    ArrayCheckScratch(words, state.Density(0), state.Fock(0),
                      state.Coefficients(0),
                      NDArray<double, 1>(state.energies, {n}),
                      NDArray<double, 1>(state.occupations, {n}));
    DoubleGroupSCFRequest request;
    for (std::size_t i = 0; i < 3; ++i) {
      request.origin[i] = std::bit_cast<double>(words[3 + i]);
    }
    request.geometry_tolerance = std::bit_cast<double>(words[6]);
    request.matrix_tolerance = std::bit_cast<double>(words[7]);
    if (words[8] & 1U) {
      request.occupations.emplace();
      for (std::size_t g = 0; g < 10; ++g) {
        ArrayRequire(words[9 + g] <= std::numeric_limits<std::size_t>::max(),
                     ArrayErrorCode::kOverflow);
        (*request.occupations)[g] = static_cast<std::size_t>(words[9 + g]);
      }
    }
    bool matched = false;
    SCFVisitPointGroup(
        static_cast<PointGroup>(words[1]), [&]<PointGroup group>() {
          if constexpr (DoublePointGroupTable<group>::kConvention ==
                        Group::kConvention) {
            const auto expected =
                SCFDoubleGroupPackDefinition<group, Antiunitary>(request);
            ArrayRequire(
                std::ranges::equal(words.first(std::to_underlying(
                                       SCFPointGroupWord::kDimension)),
                                   std::span(expected).first(std::to_underlying(
                                       SCFPointGroupWord::kDimension))),
                ArrayErrorCode::kLayout);
            matched = true;
          }
        });
    ArrayRequire(matched, ArrayErrorCode::kLayout);
    const auto c = state.Coefficients(0).AsConst().SliceAxis(
        1, NDArraySlice::Range(0, rank_));
    ArrayRequire(SymmetryBasisCovarianceError(
                     action_, c, retained_.first(rank_)) <= tolerance_,
                 ArrayErrorCode::kLayout);
    RequirePairing(c);
    (void)RequireInvariant(state.Fock(0).AsConst());
    if constexpr (kPaired) {
      const auto offsets =
          SymmetryKramersOffsets<Group>(retained_.first(rank_));
      for (std::size_t j = 0; j < rank_; ++j) {
        const auto partner = SymmetryKramersEigensolver<Group>::Partner(
                                 offsets, retained_.first(rank_), j)
                                 .first;
        ArrayRequire(state.occupations[j] == state.occupations[partner] &&
                         active_[j] == active_[partner],
                     ArrayErrorCode::kLayout);
      }
    }
    std::array<std::size_t, 10> occupied{};
    for (std::size_t j = 0; j < rank_; ++j) {
      ArrayRequire(active_[j] <= 1, ArrayErrorCode::kLayout);
      (void)SCFEncodeDoubleGroupLabel(retained_[j], active_[j]);
      const auto filling = state.occupations[j];
      const auto light_speed = .5 / frame_.small_component_scale;
      ArrayRequire(std::isfinite(state.energies[j]) &&
                       static_cast<bool>(active_[j]) ==
                           (frame_.layout != AOFrameLayout::kRkb ||
                            state.energies[j] > -light_speed * light_speed),
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          (filling == 0 || filling == 1) && (active_[j] || filling == 0),
          ArrayErrorCode::kLayout);
      ArrayRequire(filling == state.occupations[j - retained_[j].row],
                   ArrayErrorCode::kLayout);
      if (filling > 0) {
        ++occupied[retained_[j].irrep];
      }
    }
    ArrayRequire(!request.occupations || occupied == *request.occupations,
                 ArrayErrorCode::kLayout);
    const auto digest = SCFDoubleGroupOrbitalIdentity(
        n, rank_, [&](std::size_t) { return state.Coefficients(0).AsConst(); },
        [&](std::size_t, std::size_t j) { return state.occupations[j]; }, words,
        [&](std::size_t j) {
          return SCFEncodeDoubleGroupLabel(retained_[j], active_[j]);
        });
    words[std::to_underlying(SCFPointGroupWord::kRank)] = rank_;
    std::ranges::copy(
        digest, words.begin() +
                    std::to_underlying(SCFPointGroupWord::kOrbitalIdentity));
    for (std::size_t j = 0; j < n; ++j) {
      words[SCFPointGroupStorage::kHeaderWords + j] =
          j < rank_ ? SCFEncodeDoubleGroupLabel(retained_[j], active_[j])
                    : SCFPointGroupStorage::kInvalidIrrep;
    }
    report.point_group = {true,
                          static_cast<PointGroup>(words[1]),
                          Group::kConvention,
                          metric_error_,
                          core_error_,
                          ArraySizeAdd(Bytes(), ExternalPayloadBytes())};
  }

 private:
  void CheckState(SCFStateView<C> state) const {
    const auto n = frame_.dimension;
    ArrayRequire(
        state.frame == frame_ && state.channels == 1 &&
            state.density.size() == Square() && state.fock.size() == Square() &&
            state.coefficients.size() == Square() &&
            state.energies.size() == n && state.occupations.size() == n,
        ArrayErrorCode::kShape);
  }
  std::size_t Square() const {
    return ArrayMultiply(frame_.dimension, frame_.dimension);
  }
  auto MutableStorage() const {
    return std::array<std::span<const std::byte>, 6>{
        std::as_bytes(workspace_.scalar),  std::as_bytes(workspace_.real),
        std::as_bytes(workspace_.integer), std::as_bytes(retained_),
        std::as_bytes(sorting_),           std::as_bytes(active_)};
  }
  template <class T, std::size_t rank>
  void CheckExternal(NDArray<T, rank> view) const {
    for (auto bytes : MutableStorage()) {
      ArrayCheckScratch(bytes, view);
    }
    ArrayCheckScratch(labels_, view);
    ArrayCheckScratch(occupations_, view);
    ArrayCheckScratch(std::span(this, 1), view);
    ArrayRequire(!view.Overlaps(salc_), ArrayErrorCode::kAliasing);
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      ArrayCheckScratch(action_.Destinations(g), view);
      ArrayCheckScratch(action_.Phases(g), view);
    }
    if constexpr (kPaired) {
      ArrayCheckScratch(theta_.Destinations(), view);
      ArrayCheckScratch(theta_.Phases(), view);
    }
  }
  double RequireInvariant(NDArray<const C, 2> matrix) const {
    const auto check = CheckSolverHermitian(matrix);
    double error = action_.InvarianceError(matrix);
    ArrayRequire(check.finite && check.defect <= tolerance_ * check.scale &&
                     error <= tolerance_ * check.scale,
                 ArrayErrorCode::kLayout);
    if constexpr (kPaired) {
      const auto reversal = theta_.InvarianceError(matrix);
      ArrayRequire(reversal <= tolerance_ * check.scale,
                   ArrayErrorCode::kLayout);
      error = std::max(error, reversal);
    }
    return error / std::max(1., check.scale);
  }
  void RequirePairing(NDArray<const C, 2> basis) const {
    if constexpr (kPaired) {
      ArrayRequire(SymmetryKramersPairingDefect<Group>(
                       theta_, basis, retained_.first(rank_)) <= tolerance_,
                   ArrayErrorCode::kNumeric);
    }
  }
  void CheckFilling(SCFOccupation filling, std::size_t rank) const {
    ArrayRequire(filling.weight == 1 && filling.first <= rank &&
                     filling.count <= rank - filling.first &&
                     filling.first % (kPaired ? 2 : dimension_) == 0 &&
                     filling.count % (kPaired ? 2 : dimension_) == 0,
                 ArrayErrorCode::kShape);
    if (!occupations_.empty()) {
      std::size_t total = 0;
      for (auto count : occupations_) {
        total = ArraySizeAdd(total, count);
      }
      ArrayRequire(total == filling.count, ArrayErrorCode::kShape);
    }
  }
  NDArray<C, 2> Matrix(std::size_t slot, std::size_t rows = 0,
                       std::size_t cols = 0) const {
    const auto n = frame_.dimension;
    return {workspace_.scalar.subspan(slot * Square(), Square()),
            {rows ? rows : n, cols ? cols : n}};
  }
  void Sort(SCFStateView<C> state) const {
    const auto n = frame_.dimension, stride = kPaired ? 2 : dimension_,
               copies = rank_ / stride;
    const auto offsets = [&] {
      if constexpr (kPaired) {
        return SymmetryKramersOffsets<Group>(retained_.first(rank_));
      } else {
        return std::array<std::size_t, 0>{};
      }
    }();
    if constexpr (kPaired) {
      std::size_t count = 0;
      for (std::size_t j = 0; j < rank_; ++j) {
        if (j < SymmetryKramersEigensolver<Group>::Partner(
                    offsets, retained_.first(rank_), j)
                    .first) {
          sorting_[count++] = j;
        }
      }
      ArrayRequire(count == copies, ArrayErrorCode::kLayout);
    } else {
      for (std::size_t k = 0; k < copies; ++k) {
        sorting_[k] = k * dimension_;
      }
    }
    std::sort(sorting_.begin(), sorting_.begin() + copies, [&](auto a, auto b) {
      return state.energies[a] < state.energies[b] ||
             (state.energies[a] == state.energies[b] && a < b);
    });
    // Expand backwards so the same n-entry table can hold roots and all rows.
    for (std::size_t k = copies; k-- > 0;) {
      const auto root = sorting_[k];
      for (std::size_t row = 0; row < stride; ++row) {
        if constexpr (kPaired) {
          sorting_[k * stride + row] =
              row ? SymmetryKramersEigensolver<Group>::Partner(
                        offsets, retained_.first(rank_), root)
                        .first
                  : root;
        } else {
          sorting_[k * stride + row] = root + row;
        }
      }
    }
    const auto temporary = Matrix(0, n, rank_);
    CopyInto(state.Coefficients(0).AsConst().SliceAxis(
                 1, NDArraySlice::Range(0, rank_)),
             temporary);
    std::copy_n(state.energies.begin(), rank_, workspace_.real.begin());
    for (std::size_t j = 0; j < rank_; ++j) {
      state.energies[j] = workspace_.real[sorting_[j]];
      for (std::size_t p = 0; p < n; ++p) {
        state.Coefficients(0).At({p, j}) = temporary.At({p, sorting_[j]});
      }
    }
  }
  void Restore(SCFStateView<C> state) const {
    const auto n = frame_.dimension;
    const auto temporary = Matrix(0, n, rank_);
    CopyInto(state.Coefficients(0).AsConst().SliceAxis(
                 1, NDArraySlice::Range(0, rank_)),
             temporary);
    std::copy_n(state.energies.begin(), rank_, workspace_.real.begin());
    std::copy_n(state.occupations.data(), rank_, workspace_.real.begin() + n);
    std::fill(active_.begin(), active_.end(), 0);
    for (std::size_t j = 0; j < rank_; ++j) {
      const auto canonical = sorting_[j];
      state.energies[canonical] = workspace_.real[j];
      state.occupations[canonical] = workspace_.real[n + j];
      active_[canonical] = Physical::SOSCFActive(rank_, j);
      for (std::size_t p = 0; p < n; ++p) {
        state.Coefficients(0).At({p, canonical}) = temporary.At({p, j});
      }
    }
  }
  AOFrame frame_;
  MonomialGroupAction<Group> action_;
  NDArray<const C, 2> salc_;
  mutable NDArray<const C, 2> transform_;
  std::span<const SymmetryBasisLabel> labels_;
  LapackWorkspace<C> workspace_;
  std::span<SymmetryBasisLabel> retained_;
  std::span<std::size_t> sorting_;
  std::span<std::uint8_t> active_;
  std::span<const std::size_t> occupations_;
  double tolerance_;
  [[no_unique_address]] Theta theta_;
  std::size_t dimension_ = 0;
  mutable std::size_t rank_ = 0;
  mutable double metric_error_ = 0, core_error_ = 0;
};

// Owns the molecular definition and every borrowed table/workspace used by its
// expert policy. Views stay valid until this nonmovable preparation is
// destroyed.
template <PointGroup group, class Physical = SCFIndependentOrbitals,
          class Antiunitary = NoTimeReversalReduction>
class SCFMolecularOrbitals {
  using Group = DoublePointGroupTable<group>;
  using C = std::complex<double>;
  static constexpr bool kPaired =
      std::same_as<Antiunitary, RequireTimeReversal>;

 public:
  using Policy = SCFAdaptedOrbitals<Group, Physical, Antiunitary>;
  SCFMolecularOrbitals(const Mole& molecule, AOFrame frame,
                       std::span<const std::size_t> occupations = {},
                       std::array<double, 3> origin = {},
                       double geometry_tolerance = 1e-9,
                       double matrix_tolerance = 1e-10,
                       std::size_t limit = kMaxAllocation)
      : limit_(Admission(molecule, frame, occupations, origin,
                         geometry_tolerance, matrix_tolerance, limit)),
        molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        molecule_bytes_(molecule_.LocalResourceBytes()),
        budget_(molecule_.GetAllocator(), Remaining(limit_, molecule_bytes_)),
        resource_(budget_.GetAllocator()),
        frame_(frame),
        labels_(&resource_) {
    const auto n = frame.dimension, square = ArrayMultiply(n, n);
    const auto count = ArrayMultiply(Group::kOrder, n);
    const auto maps = ArraySizeAdd(count, kPaired ? n : 0);
    if (!occupations.empty()) {
      occupations_.emplace();
      std::ranges::copy(occupations, occupations_->begin());
    }
    indices_.Add(std::array{maps});
    indices_.Add(std::array{n});
    bytes_.Add(std::array{maps});
    bytes_.Add(std::array{n});
    auto fixed = ArraySizeAdd(indices_.Bytes(), bytes_.Bytes());
    fixed =
        ArraySizeAdd(fixed, ArrayMultiply(2 * n, sizeof(SymmetryBasisLabel)));
    fixed = ArraySizeAdd(fixed, ArrayMultiply(square, sizeof(C)));
    CheckAdditional(fixed);
    const auto allocator = budget_.GetAllocator();
    index_ = GtoAllocate<std::size_t>(allocator, indices_.elements);
    byte_ = GtoAllocate<std::uint8_t>(allocator, bytes_.elements);
    labels_.resize(ArrayMultiply(2, n));
    basis_ = GtoAllocate<C>(allocator, square);
    auto destinations = indices_.Bind(index_.Span(), 0);
    auto phases = bytes_.Bind(byte_.Span(), 0);
    const auto basis = NDArray<C, 2>(basis_.Span(), {n, n});
    const auto labels = std::span(labels_).first(n);
    {
      const auto salc_size = MonomialSALCWorkspace<Group>(n);
      const auto centers =
          ArrayMultiply(Group::kBaseOrder, molecule_.View().centers.size());
      const auto index_count =
          std::max({centers, salc_size.index, kPaired ? n : 0});
      const auto scalar_count =
          kPaired ? std::max(salc_size.scalar,
                             ArraySizeAdd(ArrayMultiply(5, square),
                                          ArrayMultiply(3, n)))
                  : salc_size.scalar;
      CheckAdditional(
          ArraySizeAdd(ArrayMultiply(index_count, sizeof(std::size_t)),
                       ArrayMultiply(scalar_count, sizeof(C))));
      auto indices = GtoAllocate<std::size_t>(allocator, index_count);
      auto scalar = GtoAllocate<C>(allocator, scalar_count);
      action_.emplace(MolecularSpinorPointGroupActionInto<group>(
                          molecule_, frame_, destinations.first(count),
                          phases.first(count), indices.Span().first(centers),
                          origin, geometry_tolerance)
                          .action);
      MonomialSALCInto(*action_, basis, labels,
                       scalar.Span().first(salc_size.scalar),
                       indices.Span().first(salc_size.index));
      if constexpr (kPaired) {
        theta_.emplace(MolecularTimeReversalActionInto(
                           molecule_, frame_, destinations.subspan(count),
                           phases.subspan(count))
                           .action);
        const NDArray<C, 2> paired(scalar.Span().first(square), {n, n});
        const auto report = SymmetryKramersBasisInto(
            *action_, *theta_, basis.AsConst(), labels, paired,
            indices.Span().first(n), scalar.Span().subspan(square),
            matrix_tolerance);
        ArrayRequire(report.status == SolverStatus::kConverged,
                     ArrayErrorCode::kNumeric);
        CopyInto(paired, basis);
      }
    }
    const auto needed = SCFAdaptedOrbitalWorkspace<Group, Antiunitary>(labels);
    if constexpr (kPaired) {
      external_bytes_ =
          SymmetryKramersEighWorkspace<Group>(labels).external_bytes;
    }
    const auto numeric =
        ArraySizeAdd(ArrayMultiply(needed.scalar, sizeof(C)),
                     ArraySizeAdd(ArrayMultiply(needed.real, sizeof(double)),
                                  ArrayMultiply(needed.integer, sizeof(int))));
    CheckAdditional(ArraySizeAdd(numeric, external_bytes_));
    external_ =
        molecule_.ResourceOwner()->ReserveExternalBytes(external_bytes_);
    scalar_ = GtoAllocate<C>(allocator, needed.scalar);
    real_ = GtoAllocate<double>(allocator, needed.real);
    integer_ = GtoAllocate<int>(allocator, needed.integer);
    const auto theta = [&] {
      if constexpr (kPaired) {
        return *theta_;
      } else {
        return NoTimeReversalReduction{};
      }
    }();
    policy_.emplace(
        frame_, *action_, basis.AsConst(), labels,
        LapackWorkspace<C>{scalar_.Span(), real_.Span(), integer_.Span()},
        std::span(labels_).subspan(n), indices_.Bind(index_.Span(), 1),
        bytes_.Bind(byte_.Span(), 1),
        occupations_ ? std::span<const std::size_t>(*occupations_)
                     : std::span<const std::size_t>{},
        kMaxAllocation, matrix_tolerance, theta);
  }
  ~SCFMolecularOrbitals() = default;
  SCFMolecularOrbitals(const SCFMolecularOrbitals&) = delete;
  SCFMolecularOrbitals& operator=(const SCFMolecularOrbitals&) = delete;
  SCFMolecularOrbitals(SCFMolecularOrbitals&&) = delete;
  SCFMolecularOrbitals& operator=(SCFMolecularOrbitals&&) = delete;
  const Policy& View() const& {
    return *policy_;
  }
  const Policy& View() const&& = delete;
  const Mole& Molecule() const& {
    return molecule_;
  }
  const Mole& Molecule() const&& = delete;
  AOFrame Frame() const {
    return frame_;
  }
  const MonomialGroupAction<Group>& Action() const& {
    return *action_;
  }
  const MonomialGroupAction<Group>& Action() const&& = delete;
  const MonomialAntiunitaryAction& TimeReversal() const&
    requires kPaired
  {
    return *theta_;
  }
  const MonomialAntiunitaryAction& TimeReversal() const&& = delete;
  NDArray<const C, 2> Basis() const& {
    return {basis_.Span(), {frame_.dimension, frame_.dimension}};
  }
  NDArray<const C, 2> Basis() const&& = delete;
  std::span<const SymmetryBasisLabel> Labels() const& {
    return std::span(labels_).first(frame_.dimension);
  }
  std::span<const SymmetryBasisLabel> Labels() const&& = delete;
  // Actual controlled payload plus this object; shared MoleOwner/basis
  // excluded.
  std::size_t Bytes() const {
    return ArraySizeAdd(FixedBytes(), budget_.Stats().live_bytes);
  }
  std::size_t ExternalPayloadBytes() const {
    return external_bytes_;
  }
  std::size_t AdmittedBytes() const {
    return ArraySizeAdd(Bytes(), external_bytes_);
  }
  std::size_t PreparationBytes() const {
    return std::max(ArraySizeAdd(FixedBytes(), budget_.Stats().peak_bytes),
                    AdmittedBytes());
  }

 private:
  static std::size_t Admission(const Mole& molecule, AOFrame frame,
                               std::span<const std::size_t> occupations,
                               std::array<double, 3> origin,
                               double geometry_tolerance,
                               double matrix_tolerance, std::size_t limit) {
    ArrayRequire(static_cast<bool>(molecule.ResourceOwner()),
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        frame.representation == AoRepresentation::kSpinor &&
            frame.dimension > 0 &&
            frame == MakeAOFrame(molecule.View(), frame.representation,
                                 frame.layout, frame.small_component_scale),
        ArrayErrorCode::kLayout);
    if constexpr (std::same_as<Physical, RkbSCFOrbitals>) {
      Physical::ValidateFrame(frame);
    } else {
      ArrayRequire(frame.layout == AOFrameLayout::kNative,
                   ArrayErrorCode::kLayout);
    }
    PointGroupSCFRequest checks;
    checks.origin = origin;
    checks.geometry_tolerance = geometry_tolerance;
    checks.matrix_tolerance = matrix_tolerance;
    checks.Validate();
    ArrayRequire(matrix_tolerance < 1, ArrayErrorCode::kNumeric);
    ArrayRequire(
        occupations.empty() || occupations.size() == Group::kIrrepCount,
        ArrayErrorCode::kShape);
    std::size_t total = 0;
    for (std::size_t g = 0; g < occupations.size(); ++g) {
      ArrayRequire(occupations[g] % Group::Dimension(g) == 0 &&
                       (Group::CentralSign(g) == -1 || occupations[g] == 0),
                   ArrayErrorCode::kLayout);
      if constexpr (kPaired) {
        const auto dual = Group::Dual(g);
        ArrayRequire(dual == g ? occupations[g] % 2 == 0
                               : occupations[g] == occupations[dual],
                     ArrayErrorCode::kLayout);
      }
      total = ArraySizeAdd(total, occupations[g]);
    }
    ArrayRequire(total <= frame.dimension, ArrayErrorCode::kShape);
    const auto effective =
        std::min({limit, molecule.MaxMemoryBytes(),
                  molecule.ResourceOwner()->AvailableBytes()});
    const auto metadata =
        Mole::Plan(molecule.View().assignments, molecule.View().bases)
            .payload_bytes;
    ArrayRequire(
        ArraySizeAdd(sizeof(SCFMolecularOrbitals), metadata) <= effective,
        ArrayErrorCode::kWorkspace);
    return effective;
  }
  static std::size_t Remaining(std::size_t limit, std::size_t metadata) {
    const auto fixed = ArraySizeAdd(sizeof(SCFMolecularOrbitals), metadata);
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    return limit - fixed;
  }
  std::size_t FixedBytes() const {
    return ArraySizeAdd(sizeof(*this), molecule_bytes_);
  }
  void CheckAdditional(std::size_t bytes) const {
    ArrayRequire(
        ArraySizeAdd(budget_.Stats().live_bytes, bytes) <= budget_.Limit(),
        ArrayErrorCode::kWorkspace);
  }
  std::size_t limit_;
  Mole molecule_;
  decltype(std::declval<const MoleOwner&>().ReserveExternalBytes(0)) external_;
  std::size_t molecule_bytes_;
  mutable BudgetAllocator<> budget_;
  PmrResource resource_;
  AOFrame frame_;
  std::size_t external_bytes_ = 0;
  std::optional<std::array<std::size_t, Group::kIrrepCount>> occupations_;
  TensorMemoryPlan<std::size_t, 2> indices_;
  TensorMemoryPlan<std::uint8_t, 2> bytes_;
  Buffer<std::size_t> index_;
  Buffer<std::uint8_t> byte_;
  std::pmr::vector<SymmetryBasisLabel> labels_;
  Buffer<C> basis_, scalar_;
  Buffer<double> real_;
  Buffer<int> integer_;
  std::optional<MonomialGroupAction<Group>> action_;
  std::optional<MonomialAntiunitaryAction> theta_;
  std::optional<Policy> policy_;
};

template <class Backend>
class PointGroupSCFOrbitals : public SCFIndependentOrbitals {
 public:
  using T = typename Backend::Scalar;
  PointGroupSCFOrbitals(const Mole& mol, const Backend& backend,
                        PointGroup group, const PointGroupSCFRequest& request,
                        Allocator allocator, std::size_t limit = kMaxAllocation)
      : backend_(backend),
        request_(request),
        group_(group),
        frame_(MakeAOFrame(mol.View(), AoRepresentation::kSpherical)),
        n_(frame_.dimension),
        square_(ArrayMultiply(n_, n_)),
        lapack_(EighWorkspace<T>(n_)) {
    request_.Validate();
    ArrayRequire(n_ > 0 && Backend::kChannels <= 2, ArrayErrorCode::kShape);
    for (std::size_t h = Backend::kChannels; h < request_.occupations.size();
         ++h) {
      ArrayRequire(!request_.occupations[h], ArrayErrorCode::kShape);
    }
    SCFVisitPointGroup(group_, [&]<PointGroup g>() {
      using Table = PointGroupTable<g>;
      order_ = Table::kOrder;
      convention_ = Table::kConvention;
    });
    const auto map_count = ArrayMultiply(order_, n_);
    const auto centers = ArrayMultiply(order_, mol.View().centers.size());
    auto prep_bytes = ArrayMultiply(centers, sizeof(std::size_t));
    if constexpr (!std::same_as<T, double>) {
      prep_bytes =
          ArraySizeAdd(prep_bytes, ArrayMultiply(square_, sizeof(double)));
    }
    preparation_bytes_ = ArraySizeAdd(Bytes(), prep_bytes);
    ArrayRequire(preparation_bytes_ <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = AllocateSolverBuffer<T>(
        allocator, ArraySizeAdd(4 * square_, lapack_.scalar));
    real_ =
        AllocateSolverBuffer<double>(allocator, ArraySizeAdd(n_, lapack_.real));
    destination_ = AllocateSolverBuffer<std::size_t>(allocator, map_count);
    phase_ = AllocateSolverBuffer<std::int8_t>(allocator, map_count);
    labels_ =
        AllocateSolverBuffer<std::uint16_t>(allocator, ArrayMultiply(4, n_));
    sorting_ = AllocateSolverBuffer<std::size_t>(allocator, n_);
    auto center_scratch = AllocateSolverBuffer<std::size_t>(allocator, centers);
    const auto prepare = [&](NDArray<double, 2> salc) {
      SCFVisitPointGroup(group_, [&]<PointGroup g>() {
        const auto action = MolecularPointGroupActionInto<g>(
            mol, frame_.representation, destination_.Span(), phase_.Span(),
            center_scratch.Span(), request_.origin,
            request_.geometry_tolerance);
        action.action.SALCInto(salc, Labels(0));
      });
    };
    if constexpr (std::same_as<T, double>) {
      prepare(Matrix(0));
    } else {
      auto salc = AllocateSolverBuffer<double>(allocator, square_);
      prepare(NDArray<double, 2>(salc.Span(), {n_, n_}));
      CopyInto(NDArray<const double, 2>(salc.Span(), {n_, n_}), Matrix(0));
    }
    for (auto irrep : Labels(0)) {
      ArrayRequire(irrep < order_, ArrayErrorCode::kLayout);
      ++sizes_[irrep];
    }
    for (std::size_t i = 0; i < order_; ++i) {
      offsets_[i + 1] = ArraySizeAdd(offsets_[i], sizes_[i]);
    }
    ArrayRequire(offsets_[order_] == n_, ArrayErrorCode::kLayout);
  }
  std::size_t Bytes() const {
    auto bytes = ArraySizeAdd(
        sizeof(*this),
        ArrayMultiply(ArraySizeAdd(ArrayMultiply(4, square_), lapack_.scalar),
                      sizeof(T)));
    bytes = ArraySizeAdd(
        bytes, ArrayMultiply(ArraySizeAdd(n_, lapack_.real), sizeof(double)));
    bytes = ArraySizeAdd(
        bytes, ArrayMultiply(ArrayMultiply(order_, n_),
                             sizeof(std::size_t) + sizeof(std::int8_t)));
    return ArraySizeAdd(bytes, ArrayMultiply(n_, 4 * sizeof(std::uint16_t) +
                                                     sizeof(std::size_t)));
  }
  std::size_t PreparationBytes() const {
    return preparation_bytes_;
  }
  std::span<const std::uint16_t> Irreps(std::size_t channel) const {
    ArrayRequire(channel < Backend::kChannels && rank_ > 0,
                 ArrayErrorCode::kBounds);
    return Labels(2 + channel).first(rank_);
  }
  std::size_t OrbitalGroup(std::size_t channel) const {
    return backend_.OrbitalGroup(channel);
  }
  bool SOSCFPair(std::size_t channel, std::size_t p, std::size_t q) const {
    ArrayRequire(p < rank_ && q < rank_, ArrayErrorCode::kBounds);
    return Labels(2 + channel)[p] == Labels(2 + channel)[q];
  }
  void ValidateInitial(const SCFProblemView<T>& problem,
                       std::span<const SCFOccupation> filling,
                       SCFStateView<T> state, bool initial,
                       NDArray<T, 2> product, NDArray<T, 2> scratch) const {
    rank_ = 0;
    backend_.ValidateInitial(problem, filling, state, initial, product,
                             scratch);
    CheckProblem(problem);
    for (std::size_t h = 0; h < Backend::kChannels; ++h) {
      CheckOccupation(h, filling[h], sizes_);
      if (initial) {
        RequireInvariant(state.Density(h).AsConst());
      }
    }
    if constexpr (std::same_as<
                      typename ReferenceTraits<
                          typename Backend::WaveFunctionType>::Constraint,
                      HighSpinRohf>) {
      ArrayRequire(request_.occupations[0].has_value() ==
                       request_.occupations[1].has_value(),
                   ArrayErrorCode::kLayout);
    }
  }
  std::size_t Orthogonalize(const SCFProblemView<T>& problem,
                            NDArray<T, 2> output, double cutoff) const {
    rank_ = 0;
    CheckProblem(problem);
    CheckExternal(output);
    ArrayCheckOutput(output, problem.overlap, problem.hcore);
    ArrayRequire(output.shape()[0] == n_ && output.shape()[1] == n_ &&
                     std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
                 ArrayErrorCode::kShape);
    MatmulInto(problem.overlap, Matrix(0), Matrix(1));
    MatmulInto(Matrix(0).Adjoint(), Matrix(1), Matrix(2));
    FillInto(Matrix(3), T{});
    const auto values = real_.Span().first(n_);
    for (std::size_t g = 0; g < order_; ++g) {
      const auto count = sizes_[g], first = offsets_[g];
      if (count) {
        ArrayRequire(
            EighInto(Block(Matrix(2), first, count),
                     NDArray<double, 1>(values.subspan(first, count), {count}),
                     Block(Matrix(3), first, count), Lapack()) == 0,
            ArrayErrorCode::kBackend);
      }
    }
    const double largest = *std::max_element(values.begin(), values.end());
    ArrayRequire(std::isfinite(largest) && largest > 0,
                 ArrayErrorCode::kNumeric);
    for (const auto value : values) {
      ArrayRequire(std::isfinite(value) && value >= -cutoff * largest,
                   ArrayErrorCode::kNumeric);
    }
    MatmulInto(Matrix(0), Matrix(3), Matrix(1));
    FillInto(output, T{});
    retained_.fill(0);
    for (std::size_t i = 0; i < n_; ++i) {
      if (values[i] <= cutoff * largest) {
        continue;
      }
      for (std::size_t p = 0; p < n_; ++p) {
        output.At({p, rank_}) = Matrix(1).At({p, i}) / std::sqrt(values[i]);
      }
      Labels(1)[rank_++] = Labels(0)[i];
      ++retained_[Labels(0)[i]];
    }
    ArrayRequire(rank_ > 0, ArrayErrorCode::kNumeric);
    return rank_;
  }
  void Diagonalize(NDArray<const T, 2> fock, SCFStateView<T> state,
                   std::size_t channel, SCFOccupation filling,
                   NDArray<const T, 2> orthogonalizer) const {
    ArrayRequire(
        rank_ > 0 && channel < Backend::kChannels && state.frame == frame_,
        ArrayErrorCode::kLayout);
    CheckExternal(fock);
    CheckExternal(orthogonalizer);
    ArrayRequire(
        state.channels == Backend::kChannels &&
            state.coefficients.size() == Backend::kChannels * square_ &&
            state.energies.size() == Backend::kChannels * n_ &&
            state.occupations.size() == Backend::kChannels * n_,
        ArrayErrorCode::kShape);
    ArrayCheckOutput(state.Coefficients(channel), fock, orthogonalizer);
    CheckOccupation(channel, filling, retained_);
    const auto product = Matrix(1, n_, rank_),
               projected = Matrix(2, rank_, rank_),
               vectors = Matrix(3, rank_, rank_);
    MatmulInto(fock, orthogonalizer, product);
    MatmulInto(orthogonalizer.Adjoint(), product, projected);
    CheckOffBlock(projected, Labels(1).first(rank_));
    FillInto(vectors, T{});
    auto values = real_.Span().first(rank_);
    std::size_t first = 0;
    for (std::size_t g = 0; g < order_; ++g) {
      const auto count = retained_[g];
      if (count) {
        ArrayRequire(
            EighInto(Block(projected, first, count),
                     NDArray<double, 1>(values.subspan(first, count), {count}),
                     Block(vectors, first, count), Lapack()) == 0,
            ArrayErrorCode::kBackend);
      }
      first += count;
    }
    for (const auto value : values) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    }
    MatmulInto(orthogonalizer, vectors, product);
    auto coefficients = state.Coefficients(channel);
    CheckExternal(coefficients);
    FillInto(coefficients, T{});
    auto energies = state.energies.subspan(channel * n_, n_);
    std::ranges::fill(energies, std::numeric_limits<double>::infinity());
    std::ranges::fill(Labels(2 + channel),
                      std::numeric_limits<std::uint16_t>::max());
    for (std::size_t j = 0; j < rank_; ++j) {
      energies[j] = values[j];
      Labels(2 + channel)[j] = Labels(1)[j];
      for (std::size_t p = 0; p < n_; ++p) {
        coefficients.At({p, j}) = product.At({p, j});
      }
    }
    SetOccupation(state, channel, filling);
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<T> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<T, 2> scratch,
                      Diagonalize&& diagonalize) const {
    if constexpr (std::same_as<
                      typename ReferenceTraits<
                          typename Backend::WaveFunctionType>::Constraint,
                      HighSpinRohf>) {
      // ROHF's existing closed/open selection consumes energy-ordered columns.
      // Restore the fixed irrep order afterwards so prepared charts retain
      // their coordinate meaning when eigenvalues of different irreps cross.
      backend_.UpdateOrbitals(
          state, filling, rank, initial, scratch, [&](std::size_t channel) {
            diagonalize(channel);
            SortEnergies(state.energies.first(rank_));
            auto copy = Matrix(1, n_, rank_);
            auto coefficients = state.Coefficients(0);
            CopyInto(NDArray<const T, 2>(coefficients.Storage(), {n_, rank_},
                                         {coefficients.strides()[0],
                                          coefficients.strides()[1]}),
                     copy);
            std::copy_n(state.energies.begin(), rank_, real_.Span().begin());
            for (std::size_t j = 0; j < rank_; ++j) {
              state.energies[j] = real_.Span()[sorting_.Span()[j]];
              for (std::size_t p = 0; p < n_; ++p) {
                coefficients.At({p, j}) = copy.At({p, sorting_.Span()[j]});
              }
            }
          });
      for (std::size_t channel = 0; channel < state.channels; ++channel) {
        auto copy = Matrix(1, n_, rank_);
        auto coefficients = state.Coefficients(channel);
        CopyInto(NDArray<const T, 2>(
                     coefficients.Storage(), {n_, rank_},
                     {coefficients.strides()[0], coefficients.strides()[1]}),
                 copy);
        auto energies = state.energies.subspan(channel * n_, n_);
        std::copy_n(energies.begin(), rank_, real_.Span().begin());
        for (std::size_t j = 0; j < rank_; ++j) {
          energies[sorting_.Span()[j]] = real_.Span()[j];
          for (std::size_t p = 0; p < n_; ++p) {
            coefficients.At({p, sorting_.Span()[j]}) = copy.At({p, j});
          }
        }
        auto occupation = state.occupations.subspan(channel * n_, n_);
        std::copy_n(occupation.begin(), rank_, real_.Span().begin());
        for (std::size_t j = 0; j < rank_; ++j) {
          occupation[sorting_.Span()[j]] = real_.Span()[j];
        }
      }
      std::ranges::copy(Labels(2), Labels(3).begin());
      if (request_.occupations[0]) {
        const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
        const auto minor = 1 - major;
        for (std::size_t g = 0; g < order_; ++g) {
          ArrayRequire((*request_.occupations[minor])[g] <=
                           (*request_.occupations[major])[g],
                       ArrayErrorCode::kLayout);
        }
        SetOccupation(state, minor, filling[minor]);
        auto occupation = state.occupations.subspan(major * n_, n_);
        std::copy_n(state.occupations.data() + minor * n_, n_,
                    occupation.begin());
        const auto c = state.Coefficients(0);
        auto fc = Matrix(1, n_, rank_);
        if (!initial) {
          MatmulInto(state.Fock(major),
                     NDArray<const T, 2>(c.Storage(), {n_, rank_},
                                         {c.strides()[0], c.strides()[1]}),
                     fc);
        }
        for (std::size_t g = 0; g < order_; ++g) {
          auto needed = (*request_.occupations[major])[g] -
                        (*request_.occupations[minor])[g];
          while (needed--) {
            std::size_t best = rank_;
            double best_energy = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < rank_; ++i) {
              if (Labels(2)[i] != g || occupation[i] != 0) {
                continue;
              }
              double energy = state.energies[i];
              if (!initial) {
                energy = 0;
                for (std::size_t p = 0; p < n_; ++p) {
                  energy +=
                      std::real(ArrayConjugate(c.At({p, i})) * fc.At({p, i}));
                }
              }
              if (energy < best_energy) {
                best = i;
                best_energy = energy;
              }
            }
            ArrayRequire(best < rank_, ArrayErrorCode::kNumeric);
            occupation[best] = filling[major].weight;
          }
        }
      }
    } else {
      backend_.UpdateOrbitals(state, filling, rank, initial, scratch,
                              std::forward<Diagonalize>(diagonalize));
    }
  }
  void MergeErrors(SCFStateView<T> state, std::span<T> errors) const {
    backend_.MergeErrors(state, errors);
    for (std::size_t h = 0; h < Backend::kChannels; ++h) {
      const auto block = state.Matrix(errors, h);
      const NDArray<T, 2> error(block.Storage(), {rank_, rank_},
                                {block.strides()[0], block.strides()[1]});
      CheckOffBlock(error, Labels(1).first(rank_));
      for (std::size_t i = 0; i < rank_; ++i) {
        for (std::size_t j = 0; j < rank_; ++j) {
          if (Labels(1)[i] != Labels(1)[j]) {
            error.At({i, j}) = T{};
          }
        }
      }
    }
  }
  double ShiftWeight(SCFStateView<T> state,
                     std::span<const SCFOccupation> filling, std::size_t rank,
                     std::size_t channel, std::size_t i) const {
    return backend_.ShiftWeight(state, filling, rank, channel, i);
  }
  void PrepareReference(const SCFResult<T>& reference) const {
    rank_ = 0;
    CheckProblem(
        {reference.Frame(), reference.Overlap(), reference.Hcore(), 0});
    const auto rank = reference.Report().rank;
    ArrayRequire(
        rank > 0 && rank <= n_ && reference.Channels() == Backend::kChannels,
        ArrayErrorCode::kLayout);
    const auto snapshot = reference.PointGroupState();
    if (!snapshot.Empty()) {
      snapshot.RequireDefinition(SCFPointGroupPackDefinition(group_, request_));
    }
    for (std::size_t h = 0; h < reference.Channels(); ++h) {
      RequireInvariant(reference.Density(h));
      SCFVisitPointGroup(group_, [&]<PointGroup g>() {
        const SignedPointGroupAction<g> action(n_, destination_.Span(),
                                               phase_.Span());
        action.OrbitalIrrepsInto(reference.Coefficients(h).SliceAxis(
                                     1, NDArraySlice::Range(0, rank)),
                                 Labels(2 + h).first(rank),
                                 request_.matrix_tolerance);
      });
      if (!snapshot.Empty()) {
        ArrayRequire(
            std::ranges::equal(Labels(2 + h).first(rank), snapshot.Irreps(h)),
            ArrayErrorCode::kLayout);
      }
    }
    rank_ = rank;
  }
  void AnnotateReport(SCFReport& report, SCFStateView<T> state,
                      std::span<std::uint64_t> words = {}) const {
    for (std::size_t h = 0; h < state.channels; ++h) {
      RequireInvariant(state.Density(h).AsConst());
    }
    report.point_group = {true,          group_,      convention_,
                          metric_error_, core_error_, Bytes()};
    if (!words.empty()) {
      ArrayRequire(
          words.size() == SCFPointGroupStorage::Words(n_, state.channels) &&
              words[1] == static_cast<std::uint64_t>(group_) &&
              words[2] == convention_,
          ArrayErrorCode::kLayout);
      words[std::to_underlying(SCFPointGroupWord::kRank)] = rank_;
      const auto digest = SCFPointGroupOrbitalIdentity(
          n_, state.channels, rank_,
          [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
          [&](std::size_t h, std::size_t j) {
            return state.occupations[h * n_ + j];
          });
      std::ranges::copy(
          digest, words.begin() +
                      std::to_underlying(SCFPointGroupWord::kOrbitalIdentity));
      for (std::size_t h = 0; h < state.channels; ++h) {
        std::ranges::copy(
            Labels(2 + h),
            words.begin() + SCFPointGroupStorage::kHeaderWords + h * n_);
      }
    }
  }

 private:
  template <class U>
  void CheckExternal(NDArray<U, 2> matrix) const {
    ArrayCheckScratch(numeric_.Span(), matrix);
    ArrayCheckScratch(real_.Span(), matrix);
    ArrayCheckScratch(destination_.Span(), matrix);
    ArrayCheckScratch(phase_.Span(), matrix);
    ArrayCheckScratch(labels_.Span(), matrix);
    ArrayCheckScratch(sorting_.Span(), matrix);
    ArrayCheckScratch(std::span(this, 1), matrix);
  }
  double RequireInvariant(NDArray<const T, 2> matrix) const {
    CheckExternal(matrix);
    ArrayRequire(matrix.shape()[0] == n_ && matrix.shape()[1] == n_,
                 ArrayErrorCode::kShape);
    double scale = 1, error = 0;
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        ArrayRequire(SolverFinite(matrix.At({i, j})), ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(matrix.At({i, j})));
        for (std::size_t g = 0; g < order_; ++g) {
          error = std::max(
              error,
              std::abs(
                  matrix.At({i, j}) -
                  T(phase_.Span()[g * n_ + i] * phase_.Span()[g * n_ + j]) *
                      matrix.At({destination_.Span()[g * n_ + i],
                                 destination_.Span()[g * n_ + j]})));
        }
      }
    }
    ArrayRequire(
        std::isfinite(error) && error <= request_.matrix_tolerance * scale,
        ArrayErrorCode::kLayout);
    return error;
  }
  void CheckProblem(const SCFProblemView<T>& problem) const {
    ArrayRequire(problem.frame == frame_, ArrayErrorCode::kLayout);
    metric_error_ = RequireInvariant(problem.overlap);
    core_error_ = RequireInvariant(problem.hcore);
  }
  template <class U>
  void CheckOffBlock(NDArray<U, 2> matrix,
                     std::span<const std::uint16_t> labels) const {
    double scale = 1, error = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
      for (std::size_t j = 0; j < labels.size(); ++j) {
        ArrayRequire(SolverFinite(matrix.At({i, j})), ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(matrix.At({i, j})));
        if (labels[i] != labels[j]) {
          error = std::max(error, std::abs(matrix.At({i, j})));
        }
      }
    }
    ArrayRequire(error <= request_.matrix_tolerance * scale,
                 ArrayErrorCode::kLayout);
  }
  void CheckOccupation(std::size_t channel, SCFOccupation filling,
                       const std::array<std::size_t, 8>& capacities) const {
    if (!request_.occupations[channel]) {
      return;
    }
    ArrayRequire(filling.first == 0, ArrayErrorCode::kLayout);
    std::size_t total = 0;
    for (std::size_t g = 0; g < 8; ++g) {
      const auto count = (*request_.occupations[channel])[g];
      ArrayRequire((g < order_ || count == 0) && count <= capacities[g],
                   ArrayErrorCode::kShape);
      total = ArraySizeAdd(total, count);
    }
    ArrayRequire(total == filling.count, ArrayErrorCode::kShape);
  }
  void SetOccupation(SCFStateView<T> state, std::size_t channel,
                     SCFOccupation filling) const {
    auto occupation = state.occupations.subspan(channel * n_, n_);
    std::ranges::fill(occupation, 0.);
    if (!request_.occupations[channel]) {
      SortEnergies(state.energies.subspan(channel * n_, rank_));
      for (std::size_t j = filling.first; j < filling.first + filling.count;
           ++j) {
        occupation[sorting_.Span()[j]] = filling.weight;
      }
    } else {
      std::array<std::size_t, 8> selected{};
      for (std::size_t j = 0; j < rank_; ++j) {
        const auto g = Labels(2 + channel)[j];
        if (selected[g] < (*request_.occupations[channel])[g]) {
          occupation[j] = filling.weight;
          ++selected[g];
        }
      }
    }
  }
  void SortEnergies(std::span<const double> values) const {
    auto order = sorting_.Span().first(values.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return values[i] < values[j] || (values[i] == values[j] && i < j);
    });
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows = 0,
                       std::size_t cols = 0) const {
    return {numeric_.Span().subspan(slot * square_, square_),
            {rows ? rows : n_, cols ? cols : n_}};
  }
  template <class U>
  static NDArray<U, 2> Block(NDArray<U, 2> matrix, std::size_t first,
                             std::size_t count) {
    return {
        matrix.Storage(),
        {count, count},
        {matrix.strides()[0], matrix.strides()[1]},
        matrix.Origin() + first * (matrix.strides()[0] + matrix.strides()[1])};
  }
  std::span<std::uint16_t> Labels(std::size_t slot) const {
    return labels_.Span().subspan(slot * n_, n_);
  }
  LapackWorkspace<T> Lapack() const {
    return {numeric_.Span().subspan(4 * square_), real_.Span().subspan(n_), {}};
  }
  const Backend& backend_;
  PointGroupSCFRequest request_;
  PointGroup group_;
  AOFrame frame_;
  std::size_t n_, square_, order_ = 0, preparation_bytes_ = 0;
  std::uint64_t convention_ = 0;
  LapackWorkspaceSize lapack_;
  std::array<std::size_t, 8> sizes_{};
  std::array<std::size_t, 9> offsets_{};
  mutable std::array<std::size_t, 8> retained_{};
  mutable std::size_t rank_ = 0;
  mutable double metric_error_ = 0, core_error_ = 0;
  mutable Buffer<T> numeric_;
  mutable Buffer<double> real_;
  Buffer<std::size_t> destination_;
  mutable Buffer<std::size_t> sorting_;
  Buffer<std::int8_t> phase_;
  mutable Buffer<std::uint16_t> labels_;
};

template <class H, class W>
class PointGroupSCFModel
    : public ComposedElectronicHamiltonian<H, W, SpatialAo> {
 public:
  using Base = ComposedElectronicHamiltonian<H, W, SpatialAo>;
  PointGroupSCFModel(const H& h, PointGroup group) : Base(h), group_(group) {}
  void SetSymmetry(const PointGroupSCFRequest& request) {
    request.Validate();
    request_ = request;
  }
  auto SymmetryDefinition() const {
    return SCFPointGroupPackDefinition(group_, request_);
  }
  BasisDigest PhysicalIdentity(const BasisDigest& base) const {
    return Base::Identity(base);
  }
  BasisDigest SymmetryIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-symmetry-request-v1");
    for (auto word : SymmetryDefinition()) {
      hash.Word(word);
    }
    return hash.Finish();
  }
  template <class Model>
  void RequireReferenceTarget(const Model& model) const {
    SCFRequireSymmetryRestriction(SymmetryDefinition(),
                                  SCFPointGroupDefinition(model));
  }
  template <class Target, class U, class Model>
  auto ReleaseReference(const Target& target, const SCFResult<U>& reference,
                        const Model& model) const {
    ArrayRequire(reference.Report().energy_corrected ==
                     SCFHasEnergyCorrection(target, model),
                 ArrayErrorCode::kLayout);
    using Constraint =
        typename ReferenceTraits<typename Target::WaveFunctionType>::Constraint;
    const auto definition = SymmetryDefinition();
    const auto working = SCFPointGroupDefinition(model);
    if (!working.empty()) {
      return SCFRestrictSymmetryReference<typename Target::Scalar>(
          target.Molecule(), target.FrameFor(model),
          model.Identity(target.Identity()), reference, definition, working);
    }
    return SCFReleaseSymmetryReference<typename Target::Scalar, Constraint>(
        target.Molecule(), target.FrameFor(model),
        model.Identity(target.Identity()), reference, definition);
  }
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    hash.Text("autoqc-point-group-scf-v1");
    for (auto byte : Base::Identity(base)) {
      hash.Byte(byte);
    }
    hash.Word(static_cast<unsigned>(group_));
    SCFVisitPointGroup(group_, [&]<PointGroup g>() {
      hash.Word(PointGroupTable<g>::kConvention);
    });
    for (auto x : request_.origin) {
      hash.Word(std::bit_cast<std::uint64_t>(x));
    }
    hash.Word(std::bit_cast<std::uint64_t>(request_.geometry_tolerance));
    hash.Word(std::bit_cast<std::uint64_t>(request_.matrix_tolerance));
    for (const auto& row : request_.occupations) {
      hash.Word(row.has_value());
      if (row) {
        for (auto count : *row) {
          hash.Word(count);
        }
      }
    }
    return hash.Finish();
  }
  template <class Backend, class Consume>
  auto WithOrbitals(const Mole& owned, const Backend& backend,
                    std::size_t external, Consume&& consume) const {
    const auto available = std::min(owned.MaxMemoryBytes(),
                                    owned.ResourceOwner()->AvailableBytes());
    ArrayRequire(external <= available, ArrayErrorCode::kWorkspace);
    PointGroupSCFOrbitals<Backend> orbitals(owned, backend, group_, request_,
                                            owned.GetAllocator(),
                                            available - external);
    if constexpr (std::is_invocable_v<Consume, const decltype(orbitals)&,
                                      std::size_t>) {
      return consume(orbitals, orbitals.Bytes());
    } else {
      return consume(orbitals);
    }
  }
  template <class Backend, class Consume>
  auto WithReferenceOrbitals(const Mole& owned, const Backend& reference,
                             std::size_t external, Consume&& consume) const {
    return WithOrbitals(owned, reference, external,
                        std::forward<Consume>(consume));
  }

 private:
  PointGroup group_;
  PointGroupSCFRequest request_;
};

template <class... Terms, class W, PointGroup group, class Backend>
  requires(
      group != PointGroup::kC1 && ReferenceTraits<W>::kValid &&
      (std::same_as<typename ReferenceTraits<W>::Constraint, ClosedShell> ||
       std::same_as<typename ReferenceTraits<W>::Constraint,
                    CollinearUnrestricted> ||
       std::same_as<typename ReferenceTraits<W>::Constraint, HighSpinRohf>) &&
      ElectronicCompositionCompatible<W, Backend, Terms...>() &&
      (kPointGroupScalarTerm<Terms> && ...) &&
      std::same_as<typename Backend::CoulombRepresentation, SpatialAo>)
struct MethodBindingTraits<Hamiltonian<Terms...>, W,
                           SymmetrySpec<PointGroupTable<group>>, Backend> {
  static constexpr bool kValid = true;
  static auto Bind(const Hamiltonian<Terms...>& h, Backend& backend) {
    using H = Hamiltonian<Terms...>;
    using Model = PointGroupSCFModel<H, W>;
    return BoundElectronicSCF<H, W, Backend, Model>(Model(h, group), backend);
  }
};

// Shares the physical model and numerical driver. The group selects only the
// prepared orbital policy and owned result definition.
template <class Base, PointGroup group, class Antiunitary>
class DoubleGroupSCFModel : public Base {
  using G = DoublePointGroupTable<group>;
  static_assert(std::same_as<typename Base::Representation, Spinor2C> ||
                std::same_as<typename Base::Representation, Rkb4C>);
  using Physical =
      std::conditional_t<std::same_as<typename Base::Representation, Rkb4C>,
                         RkbSCFOrbitals, SCFIndependentOrbitals>;

 public:
  using SymmetryType = SymmetrySpec<G, NoSpinRestriction, Antiunitary>;
  static constexpr bool kSupportsSMH = true;
  explicit DoubleGroupSCFModel(Base physical) : Base(std::move(physical)) {}
  void SetSymmetry(const DoubleGroupSCFRequest& request) {
    (void)SCFDoubleGroupPackDefinition<group, Antiunitary>(request);
    request_ = request;
  }
  auto SymmetryDefinition() const {
    return SCFDoubleGroupPackDefinition<group, Antiunitary>(request_);
  }
  template <class Options>
  void ValidateStability(const Options& options) const {
    // shortcut: enable release when explicit working-group/gauge transition
    // preparation is wired; the preserved Hessian cannot certify that domain.
    ArrayRequire(options.spatial_symmetry ==
                         decltype(options.spatial_symmetry)::kPreserve &&
                     options.channel == decltype(options.channel)::kInternal,
                 ArrayErrorCode::kLayout);
  }
  BasisDigest PhysicalIdentity(const BasisDigest& base) const {
    return Base::Identity(base);
  }
  BasisDigest SymmetryIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-symmetry-request-v1");
    for (auto word : SymmetryDefinition()) {
      hash.Word(word);
    }
    return hash.Finish();
  }
  template <class Model>
  void RequireReferenceTarget(const Model& model) const {
    SCFRequireSymmetryRestriction(SymmetryDefinition(),
                                  SCFPointGroupDefinition(model));
  }
  template <class Target, class U, class Model>
  auto ReleaseReference(const Target& target, const SCFResult<U>& reference,
                        const Model& model) const {
    ArrayRequire(reference.Report().energy_corrected ==
                     SCFHasEnergyCorrection(target, model),
                 ArrayErrorCode::kLayout);
    using Constraint =
        typename ReferenceTraits<typename Target::WaveFunctionType>::Constraint;
    const auto definition = SymmetryDefinition();
    const auto working = SCFPointGroupDefinition(model);
    if (!working.empty()) {
      return SCFRestrictSymmetryReference<typename Target::Scalar>(
          target.Molecule(), target.FrameFor(model),
          model.Identity(target.Identity()), reference, definition, working);
    }
    return SCFReleaseSymmetryReference<typename Target::Scalar, Constraint>(
        target.Molecule(), target.FrameFor(model),
        model.Identity(target.Identity()), reference, definition);
  }
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    hash.Text("autoqc-double-group-scf-v1");
    for (auto byte : Base::Identity(base)) {
      hash.Byte(byte);
    }
    for (auto word : SymmetryDefinition()) {
      hash.Word(word);
    }
    return hash.Finish();
  }
  template <class Backend, class Consume>
  auto WithOrbitals(const Mole& owned, const Backend&, std::size_t external,
                    Consume&& consume) const {
    const auto owner = owned.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kLayout);
    const auto available =
        std::min(owned.MaxMemoryBytes(), owner->AvailableBytes());
    ArrayRequire(external <= available, ArrayErrorCode::kWorkspace);
    using Preparation = SCFMolecularOrbitals<group, Physical, Antiunitary>;
    const Preparation prepared(
        owned, this->MakeFrame(owned.View()),
        request_.occupations
            ? std::span<const std::size_t>(*request_.occupations)
                  .first(G::kIrrepCount)
            : std::span<const std::size_t>{},
        request_.origin, request_.geometry_tolerance, request_.matrix_tolerance,
        available - external);
    const auto validate_source = [&](NDArray<const std::complex<double>, 2> a) {
      const auto n = prepared.Action().Dimension();
      MonomialCheckMatrix(a, n, n);
      double scale = 1;
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          scale = std::max(scale, std::abs(a.At({p, q})));
        }
      }
      ArrayRequire(prepared.Action().InvarianceError(a) / scale <=
                       request_.matrix_tolerance,
                   ArrayErrorCode::kNumeric);
      if constexpr (std::same_as<Antiunitary, RequireTimeReversal>) {
        ArrayRequire(prepared.TimeReversal().InvarianceError(a) / scale <=
                         request_.matrix_tolerance,
                     ArrayErrorCode::kNumeric);
      }
    };
    // Frozen density and both RKB lift blocks must preserve the requested
    // space.
    if constexpr (requires { this->VisitSymmetrySources(validate_source); }) {
      this->VisitSymmetrySources(validate_source);
    }
    if constexpr (std::is_invocable_v<Consume,
                                      const typename Preparation::Policy&,
                                      std::size_t>) {
      return consume(prepared.View(), prepared.AdmittedBytes());
    } else {
      return consume(prepared.View());
    }
  }
  template <class Reference, class Consume>
  auto WithReferenceOrbitals(const Mole& owned, const Reference& reference,
                             std::size_t external, Consume&& consume) const {
    return WithOrbitals(owned, reference, external,
                        std::forward<Consume>(consume));
  }

 private:
  DoubleGroupSCFRequest request_;
};

template <class W, class Antiunitary>
consteval bool DoubleGroupSCFReferenceCompatible() {
  if constexpr (ReferenceTraits<W>::kValid &&
                requires { typename ReferenceTraits<W>::Constraint; } &&
                (std::same_as<Antiunitary, NoTimeReversalReduction> ||
                 std::same_as<Antiunitary, RequireTimeReversal>)) {
    using C = typename ReferenceTraits<W>::Constraint;
    return std::same_as<C, GeneralSpinor> ||
           (std::same_as<C, KramersPaired> &&
            std::same_as<Antiunitary, RequireTimeReversal>);
  } else {
    return false;
  }
}

template <class... Terms, class W, PointGroup group, class Antiunitary,
          class Backend>
  requires(DoubleGroupSCFReferenceCompatible<W, Antiunitary>() &&
           ElectronicCompositionCompatible<W, Backend, Terms...>() &&
           (kPointGroupScalarTerm<Terms> && ...) &&
           std::same_as<typename Backend::CoulombRepresentation, Spinor2C>)
struct MethodBindingTraits<
    Hamiltonian<Terms...>, W,
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, Antiunitary>,
    Backend> {
  static constexpr bool kValid = true;
  static auto Bind(const Hamiltonian<Terms...>& h, Backend& backend) {
    using H = Hamiltonian<Terms...>;
    using Base = ComposedElectronicHamiltonian<H, W, Spinor2C>;
    using Model = DoubleGroupSCFModel<Base, group, Antiunitary>;
    return BoundElectronicSCF<H, W, Backend, Model>(Model(Base(h)), backend);
  }
};

template <class... Terms, class W, PointGroup group, class Antiunitary,
          class Backend>
  requires(
      DoubleGroupSCFReferenceCompatible<W, Antiunitary>() &&
      DiracCompositionConfiguration<Hamiltonian<Terms...>>::kValid &&
      DiracCompositionBackend<Backend, W,
                              DiracCompositionConfiguration<
                                  Hamiltonian<Terms...>>::kOptions>::kValid &&
      requires(
          Backend& backend,
          const ComposedDiracHamiltonian<Hamiltonian<Terms...>, W>& model) {
        {
          backend.Run(model)
        } -> std::same_as<SCFResult<typename Backend::Scalar>>;
      })
struct MethodBindingTraits<
    Hamiltonian<Terms...>, W,
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, Antiunitary>,
    Backend> {
  static constexpr bool kValid = true;
  static auto Bind(const Hamiltonian<Terms...>& h, Backend& backend) {
    using H = Hamiltonian<Terms...>;
    using Base = ComposedDiracHamiltonian<H, W>;
    using Model = DoubleGroupSCFModel<Base, group, Antiunitary>;
    return BoundElectronicSCF<H, W, Backend, Model>(Model(Base(h)), backend);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_SYMMETRY_HPP
