#ifndef AUTOQC_ORBITALS_PREPARED_HPP
#define AUTOQC_ORBITALS_PREPARED_HPP

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "ci/orbital_frame.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "mol/selection.hpp"
#include "mol/symmetry.hpp"
#include "orbitals/atomic.hpp"
#include "orbitals/avas.hpp"
#include "orbitals/pm.hpp"
#include "orbitals/projection.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/double_group.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// The seed uses the full RKB basis. Its projection uses both components
// of the metric and the fixed electronic branch of the reference.
struct NoPairProjectedAtomic {
  AOFrame frame;
  NDArray<const std::complex<double>, 2> seed;
};

struct AVASAtomicTargetsView {
  BasisIdentity basis;
  std::span<const AtomicOrbitalLabel> labels;
};

// Source slots are preserved, so symmetry labels and the electronic projector
// remain attached to the same slots. The active list gives the CAS site order.
template <LapackScalar T>
class PreparedOrbitals {
 public:
  PreparedOrbitals(const SCFResult<T>& reference, NDArray<const T, 2> rotation,
                   std::span<const double> occupations,
                   std::span<const OrbitalPartitionRole> roles,
                   std::span<const double> weights, AVASSelectionReport report,
                   WhiteningReport target, std::size_t byte_limit,
                   std::optional<PMReport> localization = {},
                   std::optional<NoPairSpaceIdentity> no_pair = {},
                   AVASAtomicTargetsView atomic = {})
      : reference_(reference),
        report_(report),
        target_(target),
        localization_(localization),
        no_pair_(no_pair),
        atomic_basis_(atomic.basis),
        frame_(reference, rotation,
               FrameBudget(reference, roles, occupations, weights,
                           atomic.labels.size(), byte_limit),
               reference.Frame().layout == AOFrameLayout::kRkb
                   ? .5 / reference.Frame().small_component_scale
                   : 0.) {
    const auto rank = Rank(), square = ArrayMultiply(rank, rank);
    const auto alloc = reference_.Molecule().GetAllocator();
    values_ = AllocateSolverBuffer<T>(alloc, ArrayMultiply(2, square));
    columns_ = AllocateSolverBuffer<std::size_t>(alloc, rank);
    roles_ = AllocateSolverBuffer<OrbitalPartitionRole>(alloc, rank);
    diagnostics_ = AllocateSolverBuffer<double>(alloc, ArrayMultiply(2, rank));
    targets_ =
        AllocateSolverBuffer<AtomicOrbitalLabel>(alloc, atomic.labels.size());
    std::ranges::copy(atomic.labels, targets_.Span().begin());
    std::ranges::copy(roles, roles_.Span().begin());
    std::ranges::copy(weights, diagnostics_.Span().begin());
    const NDArray<T, 2> u(values_.Span().first(square), {rank, rank});
    const NDArray<T, 2> gamma(values_.Span().subspan(square), {rank, rank});
    CopyInto(rotation, u);
    {
      const auto occupied = as<std::size_t>(std::ranges::count_if(
          occupations, [](double value) { return value > 0.; }));
      auto weighted =
          AllocateSolverBuffer<T>(alloc, ArrayMultiply(occupied, rank));
      const NDArray<T, 2> cu(weighted.Span(), {occupied, rank});
      std::size_t next = 0;
      for (std::size_t p = 0; p < rank; ++p) {
        if (occupations[p] > 0.) {
          const auto scale = std::sqrt(occupations[p]);
          for (std::size_t j = 0; j < rank; ++j) {
            cu.At({next, j}) = scale * u.At({p, j});
          }
          ++next;
        }
      }
      MatmulInto(cu.Adjoint(), cu, gamma);
    }
    const auto energy = reference.Energies();
    for (std::size_t j = 0; j < rank; ++j) {
      const auto role = roles[j];
      if (role == OrbitalPartitionRole::kActive) {
        columns_.Span()[active_++] = j;
      } else if (role == OrbitalPartitionRole::kCore ||
                 role == OrbitalPartitionRole::kInactive) {
        columns_.Span()[rank - ++closed_] = j;
      }
      double expectation = 0;
      for (std::size_t i = 0; i < rank; ++i) {
        expectation += energy[i] * std::norm(u.At({i, j}));
      }
      diagnostics_.Span()[rank + j] = expectation;
    }
    std::ranges::reverse(columns_.Span().last(closed_));
    ArrayRequire(active_ == report_.active_orbitals, ArrayErrorCode::kLayout);
  }

  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  const CITrialOrbitals<T>& Trial() const& {
    return frame_;
  }
  const CITrialOrbitals<T>& Trial() const&& = delete;
  const AOFrame& Frame() const {
    return reference_.Frame();
  }
  std::size_t Rank() const {
    return reference_.Report().rank;
  }
  AVASSelectionReport Selection() const {
    return report_;
  }
  WhiteningReport TargetMetric() const {
    return target_;
  }
  std::optional<PMReport> Localization() const {
    return localization_;
  }
  std::optional<NoPairSpaceIdentity> NoPairIdentity() const {
    return no_pair_;
  }
  AVASAtomicTargetsView AtomicTargets() const& {
    return {atomic_basis_, targets_.Span()};
  }
  AVASAtomicTargetsView AtomicTargets() const&& = delete;
  std::size_t Bytes() const {
    auto bytes = ArraySizeAdd(sizeof(*this), frame_.Bytes());
    for (const auto value : {values_.Bytes(), columns_.Bytes(), roles_.Bytes(),
                             diagnostics_.Bytes(), targets_.Bytes()}) {
      bytes = ArraySizeAdd(bytes, value);
    }
    return bytes;
  }
  NDArray<const T, 2> Coefficients() const& {
    return frame_.Coefficients(reference_);
  }
  NDArray<const T, 2> Coefficients() const&& = delete;
  NDArray<const T, 2> Rotation() const& {
    return {values_.Span().first(Rank() * Rank()), {Rank(), Rank()}};
  }
  NDArray<const T, 2> Rotation() const&& = delete;
  // Gamma_pq = <a_q^dagger a_p>, so the AO density is C Gamma C^dagger.
  NDArray<const T, 2> Density() const& {
    return {values_.Span().subspan(Rank() * Rank()), {Rank(), Rank()}};
  }
  NDArray<const T, 2> Density() const&& = delete;
  std::span<const OrbitalPartitionRole> Roles() const& {
    return roles_.Span();
  }
  std::span<const OrbitalPartitionRole> Roles() const&& = delete;
  std::span<const double> SelectionWeights() const& {
    return diagnostics_.Span().first(Rank());
  }
  std::span<const double> SelectionWeights() const&& = delete;
  std::span<const double> EnergyExpectations() const& {
    return diagnostics_.Span().last(Rank());
  }
  std::span<const double> EnergyExpectations() const&& = delete;
  std::span<const std::size_t> ActiveOrbitals() const& {
    return columns_.Span().first(active_);
  }
  std::span<const std::size_t> ActiveOrbitals() const&& = delete;
  std::span<const std::size_t> InactiveOrbitals() const& {
    return columns_.Span().last(closed_);
  }
  std::span<const std::size_t> InactiveOrbitals() const&& = delete;

 private:
  static std::size_t FrameBudget(const SCFResult<T>& reference,
                                 std::span<const OrbitalPartitionRole> roles,
                                 std::span<const double> occupations,
                                 std::span<const double> weights,
                                 std::size_t atom_targets, std::size_t limit) {
    const auto rank = reference.Report().rank;
    ArrayRequire(roles.size() == rank && occupations.size() == rank &&
                     weights.size() == rank,
                 ArrayErrorCode::kShape);
    ArrayRequire(
        std::ranges::all_of(
            occupations,
            [](double value) { return std::isfinite(value) && value >= 0.; }),
        ArrayErrorCode::kNumeric);
    const auto occupied = as<std::size_t>(std::ranges::count_if(
        occupations, [](double value) { return value > 0.; }));
    const auto count =
        ArrayMultiply(ArraySizeAdd(ArrayMultiply(2, rank), occupied), rank);
    const auto overhead = ArraySizeAdd(
        ArraySizeAdd(sizeof(PreparedOrbitals),
                     ArrayMultiply(atom_targets, sizeof(AtomicOrbitalLabel))),
        ArraySizeAdd(ArrayMultiply(count, sizeof(T)),
                     ArrayMultiply(rank, sizeof(std::size_t) +
                                             sizeof(OrbitalPartitionRole) +
                                             2 * sizeof(double))));
    const auto& mol = reference.Molecule();
    limit = std::min(limit, mol.MaxMemoryBytes());
    ArrayRequire(
        overhead <= limit && overhead <= mol.ResourceOwner()->AvailableBytes(),
        ArrayErrorCode::kWorkspace);
    return limit - overhead;
  }

  SCFResult<T> reference_;
  AVASSelectionReport report_;
  WhiteningReport target_;
  std::optional<PMReport> localization_;
  std::optional<NoPairSpaceIdentity> no_pair_;
  BasisIdentity atomic_basis_;
  CITrialOrbitals<T> frame_;
  Buffer<T> values_;
  Buffer<std::size_t> columns_;
  Buffer<OrbitalPartitionRole> roles_;
  Buffer<double> diagnostics_;
  Buffer<AtomicOrbitalLabel> targets_;
  std::size_t active_ = 0, closed_ = 0;
};

template <class HF>
using AVASScalar = typename HF::Scalar;

// These labels and partner signs originate in the SCF common gauge.
class AVASDoubleGroupBlocks {
  using T = std::complex<double>;

 public:
  AVASDoubleGroupBlocks(SCFPointGroupStateView symmetry, Allocator allocator)
      : symmetry_(symmetry),
        resource_(allocator),
        labels_(&resource_),
        partners_(&resource_) {
    labels_.reserve(symmetry_.Rank());
    if (symmetry_.RequiresTimeReversal()) {
      partners_.reserve(symmetry_.Rank());
    }
    for (std::size_t i = 0; i < symmetry_.Rank(); ++i) {
      labels_.push_back(symmetry_.Label(i));
      if (symmetry_.RequiresTimeReversal()) {
        partners_.push_back(symmetry_.KramersPartner(i));
      }
    }
  }

  auto Related(std::size_t i) const {
    const auto base = i - labels_[i].row;
    if (partners_.empty()) {
      return std::array{base, i, i};
    }
    return std::array{base, partners_[i].first, partners_[base].first};
  }

  auto Label(std::size_t i) const {
    return labels_[i];
  }

  void ProjectPM(std::span<const std::size_t> slots,
                 std::span<const std::size_t> local, NDArray<const T, 2> source,
                 NDArray<T, 2> target) const {
    SCFVisitPointGroup(symmetry_.Group(), [&]<PointGroup point>() {
      using Group = DoublePointGroupTable<point>;
      const auto schur = [&](std::size_t i, std::size_t j) {
        const auto [p, q] = std::pair{labels_[i], labels_[j]};
        T value{};
        if (p.irrep == q.irrep && p.row == q.row) {
          const auto d = Group::Dimension(p.irrep);
          for (std::size_t r = 0; r < d; ++r) {
            value += source.At({local[i - p.row + r], local[j - q.row + r]});
          }
          value /= as<double>(d);
        }
        return value;
      };
      for (std::size_t p = 0; p < slots.size(); ++p) {
        for (std::size_t q = 0; q < slots.size(); ++q) {
          const auto i = slots[p], j = slots[q];
          auto value = schur(i, j);
          if (!partners_.empty()) {
            const auto [ip, a] = partners_[i];
            const auto [jp, b] = partners_[j];
            value = .5 * (value + as<double>(a * b) * std::conj(schur(ip, jp)));
          }
          target.At({p, q}) = value;
        }
      }
    });
  }

  double PMTimeReversalDefect(std::span<const std::size_t> slots,
                              std::span<const std::size_t> local,
                              NDArray<const T, 2> rotation) const {
    double defect = 0;
    if (!partners_.empty()) {
      for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto [ip, a] = partners_[slots[i]];
        for (std::size_t j = 0; j < slots.size(); ++j) {
          const auto [jp, b] = partners_[slots[j]];
          defect = std::max(
              defect,
              std::abs(rotation.At({local[ip], local[jp]}) -
                       as<double>(a * b) * std::conj(rotation.At({i, j}))));
        }
      }
    }
    return defect;
  }

  template <class Element>
  void Validate(const Element& value) const {
    constexpr double kTolerance = 1e-9;
    for (std::size_t i = 0; i < labels_.size(); ++i) {
      const auto p = labels_[i];
      for (std::size_t j = 0; j <= i; ++j) {
        const auto q = labels_[j];
        const auto actual = value(i, j);
        const auto expected = p.irrep == q.irrep && p.row == q.row
                                  ? value(i - p.row, j - q.row)
                                  : T{};
        ArrayRequire(std::abs(actual - expected) <= kTolerance,
                     ArrayErrorCode::kLayout);
        if (!partners_.empty()) {
          const auto [ip, sign_i] = partners_[i];
          const auto [jp, sign_j] = partners_[j];
          ArrayRequire(
              std::abs(value(ip, jp) - as<double>(sign_i * sign_j) *
                                           std::conj(actual)) <= kTolerance,
              ArrayErrorCode::kLayout);
        }
      }
    }
  }

  void Solve(std::span<const std::size_t> block, NDArray<const T, 2> matrix,
             NDArray<double, 1> values, NDArray<T, 2> vectors,
             Allocator allocator, std::size_t limit) const {
    BudgetAllocator budget(allocator, limit);
    PmrResource resource(budget.GetAllocator());
    std::pmr::vector<SymmetryBasisLabel> labels(&resource);
    labels.reserve(block.size());
    SCFVisitPointGroup(symmetry_.Group(), [&]<PointGroup point>() {
      using Group = DoublePointGroupTable<point>;
      std::array<std::size_t, Group::kIrrepCount> copies{};
      for (const auto i : block) {
        auto label = labels_[i];
        if (label.row == 0) {
          ++copies[label.irrep];
        }
        ArrayRequire(copies[label.irrep] > 0, ArrayErrorCode::kLayout);
        label.copy = copies[label.irrep] - 1;
        labels.push_back(label);
      }
      const bool paired = !partners_.empty();
      const auto size =
          paired
              ? SymmetryKramersEighWorkspace<Group>(labels)
              : KramersEigenWorkspaceSize{SymmetryEighWorkspace<Group>(labels)};
      ArrayRequire(size.Bytes() <= budget.Limit() - budget.Stats().live_bytes,
                   ArrayErrorCode::kWorkspace);
      auto scalar = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                            size.controlled.scalar);
      auto real = AllocateSolverBuffer<double>(budget.GetAllocator(),
                                               size.controlled.real);
      auto ints = AllocateSolverBuffer<int>(budget.GetAllocator(),
                                            size.controlled.integer);
      const LapackWorkspace<T> workspace{scalar.Span(), real.Span(),
                                         ints.Span()};
      const auto report = paired
                              ? SymmetryKramersEighInto<Group>(
                                    matrix, labels, values, vectors, workspace)
                              : SymmetryEighInto<Group>(matrix, labels, values,
                                                        vectors, workspace);
      ArrayRequire(report.status == SolverStatus::kConverged,
                   ArrayErrorCode::kNumeric);
    });
  }

 private:
  SCFPointGroupStateView symmetry_;
  PmrResource resource_;
  std::pmr::vector<SymmetryBasisLabel> labels_;
  std::pmr::vector<std::pair<std::size_t, int>> partners_;
};

template <class HF>
  requires(!std::same_as<typename HF::WaveFunctionType, UhfWaveFunction>)
auto AVASFromFactor(const HF& hf, const SCFResult<AVASScalar<HF>>& reference,
                    AOFrame frame, NDArray<const AVASScalar<HF>, 2> factor,
                    WhiteningReport target, AVASOptions options = {},
                    std::size_t byte_limit = kMaxAllocation,
                    std::span<const std::size_t> excluded = {},
                    std::optional<NoPairSpaceIdentity> no_pair = {},
                    AVASAtomicTargetsView atomic = {}) {
  using T = AVASScalar<HF>;
  constexpr bool rohf =
      std::same_as<typename HF::WaveFunctionType, RohfWaveFunction>;
  const auto& mol = reference.Molecule();
  const auto input = mol.View();
  const auto rank = reference.Report().rank, n = frame.dimension;
  const auto group = reference.PointGroupState();
  ArrayRequire(
      reference.Report().converged && frame == reference.Frame() &&
          target.status == SolverStatus::kConverged && target.rank > 0 &&
          factor.shape()[0] == target.rank &&
          hf.Molecule().View().state_hash == input.state_hash &&
          reference.Channels() == (rohf ? 2UZ : 1UZ) &&
          ((frame.layout == AOFrameLayout::kRkb) == no_pair.has_value()) &&
          (no_pair ? no_pair->hamiltonian == reference.Identity() &&
                         excluded.size() == rank / 2
                   : excluded.empty()) &&
          options.kramers <= KramersPolicy::kRequire &&
          (options.kramers != KramersPolicy::kRequire ||
           group.RequiresTimeReversal()),
      ArrayErrorCode::kLayout);
  constexpr std::size_t capacity = std::same_as<T, double> ? 2 : 1;
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator phase(mol.GetAllocator(), limit - reference.Bytes());
  const auto alloc = phase.GetAllocator();
  auto u = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rank, rank));
  auto occ = AllocateSolverBuffer<double>(alloc, rank);
  auto weights = AllocateSolverBuffer<double>(alloc, rank);
  auto roles = AllocateSolverBuffer<OrbitalPartitionRole>(alloc, rank);
  auto labels = AllocateSolverBuffer<std::size_t>(
      alloc, group.Empty() || group.IsDoubleGroup() ? 0 : rank);
  if (no_pair) {
    auto electronic = AllocateSolverBuffer<std::size_t>(alloc, rank / 2);
    RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(),
                                          .5 / frame.small_component_scale,
                                          electronic.Span());
    for (const auto i : excluded) {
      ArrayRequire(
          i < rank && !std::ranges::binary_search(electronic.Span(), i),
          ArrayErrorCode::kLayout);
    }
  }
  const auto c =
      reference.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
  for (std::size_t i = 0; i < rank; ++i) {
    occ.Span()[i] = reference.Occupations()[i];
    if constexpr (rohf) {
      occ.Span()[i] += reference.Occupations(1)[i];
    }
    if (labels.Size()) {
      labels.Span()[i] = as<std::size_t>(group.Irreps(0)[i]);
    }
  }
  {
    auto scratch = AllocateSolverBuffer<T>(
        alloc, ArraySizeAdd(ArrayMultiply(n, rank), ArrayMultiply(rank, rank)));
    const NDArray<T, 2> sc(scratch.Span().first(n * rank), {n, rank});
    const NDArray<T, 2> gram(scratch.Span().subspan(n * rank), {rank, rank});
    MatmulInto(reference.Overlap(), c, sc);
    MatmulInto(c.Adjoint(), sc, gram);
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        ArrayRequire(std::abs(gram.At({i, j}) - T(i == j)) <= 1e-9,
                     ArrayErrorCode::kNumeric);
      }
    }
    if (group.RequiresTimeReversal()) {
      auto density_sc = AllocateSolverBuffer<T>(alloc, ArrayMultiply(n, rank));
      const NDArray<T, 2> dsc(density_sc.Span(), {n, rank});
      MatmulInto(reference.Density(), sc, dsc);
      MatmulInto(sc.Adjoint(), dsc, gram);
      for (std::size_t i = 0; i < rank; ++i) {
        for (std::size_t j = 0; j < rank; ++j) {
          ArrayRequire(
              std::abs(gram.At({i, j}) - (i == j ? occ.Span()[i] : 0.)) <= 1e-8,
              ArrayErrorCode::kNumeric);
        }
      }
    }
  }
  const NDArray<T, 2> rotation(u.Span(), {rank, rank});
  const auto remaining = [&] {
    return phase.Limit() - phase.Stats().live_bytes;
  };
  const auto select = [&](const auto& adapter) {
    return SelectAVASInto<T>(
        factor, c, occ.Span(), reference.Energies(), capacity,
        as<std::size_t>(input.electrons), labels.Span(), excluded, rotation,
        weights.Span(), roles.Span(), alloc, options, remaining(), adapter);
  };
  const auto report = [&] {
    if constexpr (std::same_as<T, std::complex<double>>) {
      if (group.IsDoubleGroup()) {
        ArrayRequire(!group.RequiresTimeReversal() || target.rank % 2 == 0,
                     ArrayErrorCode::kLayout);
        group.ValidateOrbitals(
            mol,
            [&](std::size_t channel) {
              return reference.Coefficients(channel);
            },
            [&](std::size_t channel, std::size_t i) {
              return reference.Occupations(channel)[i];
            },
            alloc, remaining());
        const AVASDoubleGroupBlocks blocks(group, alloc);
        return select(blocks);
      }
    }
    return select(nullptr);
  }();
  return PreparedOrbitals<T>(
      reference, rotation.AsConst(), occ.Span(), roles.Span(), weights.Span(),
      report, target, limit - phase.Stats().live_bytes, {}, no_pair, atomic);
}

template <class HF>
  requires std::same_as<AVASScalar<HF>, std::complex<double>>
auto NoPairAVAS(const HF& hf, const SCFResult<std::complex<double>>& reference,
                NoPairProjectedAtomic target, AVASOptions options,
                std::size_t byte_limit, AVASAtomicTargetsView atomic) {
  using T = std::complex<double>;
  const auto frame = reference.Frame();
  const auto n = frame.dimension, count = n / 2;
  ArrayRequire(frame.layout == AOFrameLayout::kRkb && frame == target.frame &&
                   target.seed.shape()[0] == n,
               ArrayErrorCode::kLayout);
  const auto& mol = reference.Molecule();
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator phase(mol.GetAllocator(), limit - reference.Bytes());
  const auto alloc = phase.GetAllocator();
  auto payload = AllocateSolverBuffer<T>(alloc, ArrayMultiply(n, count));
  auto real = AllocateSolverBuffer<double>(alloc, n);
  auto columns = AllocateSolverBuffer<std::size_t>(alloc, n);
  const auto included = columns.Span().first(count);
  const auto excluded = columns.Span().last(count);
  const auto electronic = ElectronicOrbitalsInto(
      reference, {payload.Span(), {n, count}}, real.Span().first(count),
      real.Span().last(count), included);
  const auto space = electronic.NoPairSpace();
  std::size_t next = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::ranges::binary_search(included, i)) {
      excluded[next++] = i;
    }
  }
  const NoPairMetricProjector projector(
      space, reference.Overlap(), target.seed, alloc,
      phase.Limit() - phase.Stats().live_bytes, 1e-12, options.metric_cutoff);
  const auto rank = projector.Report().target_rank;
  ArrayRequire(rank > 0, ArrayErrorCode::kNumeric);
  return AVASFromFactor(hf, reference, frame, projector.Dual().Adjoint(),
                        WhiteningReport{.rank = rank}, options,
                        limit - phase.Stats().live_bytes, excluded,
                        space.identity, atomic);
}

template <class HF>
  requires std::same_as<AVASScalar<HF>, std::complex<double>>
auto AVAS(const HF& hf, const SCFResult<std::complex<double>>& reference,
          NoPairProjectedAtomic target, AVASOptions options = {},
          std::size_t byte_limit = kMaxAllocation) {
  return NoPairAVAS(hf, reference, target, options, byte_limit, {});
}

template <class HF>
  requires(!std::same_as<typename HF::WaveFunctionType, UhfWaveFunction>)
auto AVAS(const HF& hf, const SCFResult<AVASScalar<HF>>& reference,
          AOFrame frame, NDArray<const AVASScalar<HF>, 2> target_metric,
          NDArray<const AVASScalar<HF>, 2> cross_overlap,
          AVASOptions options = {}, std::size_t byte_limit = kMaxAllocation) {
  using T = AVASScalar<HF>;
  ArrayRequire(frame == reference.Frame() &&
                   frame.layout != AOFrameLayout::kRkb &&
                   cross_overlap.shape()[1] == frame.dimension,
               ArrayErrorCode::kLayout);
  const auto& mol = reference.Molecule();
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator phase(mol.GetAllocator(), limit - reference.Bytes());
  auto data =
      AllocateSolverBuffer<T>(phase.GetAllocator(), cross_overlap.Size());
  const NDArray<T, 2> factor(
      data.Span(), {cross_overlap.shape()[0], cross_overlap.shape()[1]});
  const auto target = AVASTargetFactorInto<T>(
      target_metric, cross_overlap, factor, phase.GetAllocator(),
      options.metric_cutoff, phase.Limit() - phase.Stats().live_bytes);
  const auto retained =
      factor.SliceAxis(0, NDArraySlice::Range(0, target.rank));
  return AVASFromFactor(hf, reference, frame, retained.AsConst(), target,
                        options, limit - phase.Stats().live_bytes);
}

constexpr GtoBackend DefaultAVASOverlapBackend() {
#if defined(AUTOQC_GTO_BACKEND)
  return kGtoBackend;
#else
  return GtoBackend::kMd;
#endif
}

inline void CheckAVASAtomicTargetClosure(
    const Mole& source, AoRepresentation representation,
    std::span<const AtomicOrbitalLabel> labels, SCFPointGroupStateView symmetry,
    Allocator allocator) {
  if (symmetry.Empty()) {
    return;
  }
  const auto n = source.NumAOs(representation), atoms = source.NumAtoms();
  auto selected = AllocateSolverBuffer<std::uint8_t>(allocator, n);
  for (const auto& label : labels) {
    selected.Span()[label.reference_ao] = 1;
  }
  const auto check = [&](std::span<const std::size_t> maps) {
    for (std::size_t off = 0; off < maps.size(); off += n) {
      for (const auto& label : labels) {
        ArrayRequire(selected.Span()[maps[off + label.reference_ao]] != 0,
                     ArrayErrorCode::kLayout);
      }
    }
  };
  SCFVisitPointGroup(symmetry.Group(), [&]<PointGroup point>() {
    constexpr auto order = PointGroupTable<point>::kOrder;
    auto centers = AllocateSolverBuffer<std::size_t>(
        allocator, ArrayMultiply(order, atoms));
    if (symmetry.IsDoubleGroup()) {
      const auto count = ArrayMultiply(DoublePointGroupTable<point>::kOrder, n);
      auto destinations = AllocateSolverBuffer<std::size_t>(allocator, count);
      auto phases = AllocateSolverBuffer<std::uint8_t>(allocator, count);
      const auto request = symmetry.DoubleGroupRequest();
      const auto frame = MakeAOFrame(source.View(), representation);
      (void)MolecularSpinorPointGroupActionInto<point>(
          source, frame, destinations.Span(), phases.Span(), centers.Span(),
          request.origin, request.geometry_tolerance);
      check(destinations.Span());
      if (symmetry.RequiresTimeReversal()) {
        (void)MolecularTimeReversalActionInto(source, frame,
                                              destinations.Span().first(n),
                                              phases.Span().first(n));
        check(destinations.Span().first(n));
      }
    } else {
      const auto count = ArrayMultiply(order, n);
      auto destinations = AllocateSolverBuffer<std::size_t>(allocator, count);
      auto phases = AllocateSolverBuffer<std::int8_t>(allocator, count);
      const auto request = symmetry.Request();
      (void)MolecularPointGroupActionInto<point>(
          source, representation, destinations.Span(), phases.Span(),
          centers.Span(), request.origin, request.geometry_tolerance);
      check(destinations.Span());
    }
  });
}

template <class HF>
  requires(!std::same_as<typename HF::WaveFunctionType, UhfWaveFunction>)
auto AVAS(const HF& hf, const SCFResult<AVASScalar<HF>>& reference,
          std::span<const AtomicOrbitalTarget> targets,
          AVASOptions options = {}, std::size_t byte_limit = kMaxAllocation,
          GtoBackend backend = DefaultAVASOverlapBackend()) {
  using T = AVASScalar<HF>;
  const auto& mol = reference.Molecule();
  const auto frame = reference.Frame();
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  const auto run = [&]<LapackScalar U>(bool lift) {
    GtoRequest request{backend, GtoOperator::kOverlap, frame.representation};
    if (backend == GtoBackend::kMd) {
      request.memory_mode = GtoMemoryMode::kAllowExternal;
    }
    const AtomicValenceSelector<U> selector(mol, request);
    return selector.WithTargetOverlaps(
        targets, limit - reference.Bytes(),
        [&](AOFrame atomic_frame, const Mole& source, auto labels,
            NDArray<const U, 2> metric, NDArray<const U, 2> cross,
            Allocator scratch, std::size_t remaining) {
          ArrayRequire(
              atomic_frame == MakeAOFrame(mol.View(), frame.representation),
              ArrayErrorCode::kLayout);
          BudgetAllocator phase(scratch, remaining);
          const auto alloc = phase.GetAllocator();
          CheckAVASAtomicTargetClosure(source, frame.representation, labels,
                                       reference.PointGroupState(), alloc);
          const auto m = cross.shape()[0], n = cross.shape()[1];
          const auto available = [&] {
            return phase.Limit() - phase.Stats().live_bytes;
          };
          const AVASAtomicTargetsView atomic{source.View().bases[0].identity,
                                             labels};
          if constexpr (std::same_as<U, std::complex<double>>) {
            if (frame.layout == AOFrameLayout::kRkb) {
              ArrayRequire(frame.dimension == ArrayMultiply(2, n),
                           ArrayErrorCode::kLayout);
              // A minimal spinor target lives in the large component. Lift
              // [S_LL^+ S_LT; 0] through the full electronic projector.
              auto seed = AllocateSolverBuffer<U>(
                  alloc, ArrayMultiply(frame.dimension, m));
              const NDArray<U, 2> a(seed.Span(), {frame.dimension, m});
              FillInto(a, U{});
              {
                const auto large = NDArraySlice::Range(0, n);
                const auto s =
                    reference.Overlap().SliceAxis(0, large).SliceAxis(1, large);
                auto unit = AllocateSolverBuffer<U>(alloc, ArrayMultiply(m, m));
                const NDArray<U, 2> identity(unit.Span(), {m, m});
                FillInto(identity, U{});
                for (auto j = 0UZ; j < m; ++j) {
                  identity.At({j, j}) = 1.;
                }
                OrbitalProjectionWorkspace<U> projection(n, m, m, alloc,
                                                         available());
                projection.Compute(s, cross.Adjoint(), identity.AsConst(),
                                   a.SliceAxis(0, large));
              }
              return NoPairAVAS(hf, reference, {frame, a.AsConst()}, options,
                                ArraySizeAdd(reference.Bytes(), available()),
                                atomic);
            }
          }
          auto data = AllocateSolverBuffer<U>(alloc, cross.Size());
          const NDArray<U, 2> f(data.Span(), {m, n});
          const auto report = AVASTargetFactorInto<U>(
              metric, cross, f, alloc, options.metric_cutoff, available());
          const auto kept = f.SliceAxis(0, NDArraySlice::Range(0, report.rank));
          const auto finish = [&](NDArray<const T, 2> factor) {
            auto target = report;
            target.rank = factor.shape()[0];
            return AVASFromFactor(hf, reference, frame, factor, target, options,
                                  ArraySizeAdd(reference.Bytes(), available()),
                                  {}, {}, atomic);
          };
          if constexpr (std::same_as<T, U>) {
            ArrayRequire(!lift && frame == atomic_frame,
                         ArrayErrorCode::kLayout);
            return finish(kept.AsConst());
          } else {
            ArrayRequire(lift && frame.layout == AOFrameLayout::kSpinStacked &&
                             frame.dimension == ArrayMultiply(2, n),
                         ArrayErrorCode::kLayout);
            const auto rows = ArrayMultiply(2, report.rank);
            auto lifted = AllocateSolverBuffer<T>(
                alloc, ArrayMultiply(rows, frame.dimension));
            const NDArray<T, 2> spin_factor(lifted.Span(),
                                            {rows, frame.dimension});
            FillInto(spin_factor, T{});
            for (std::size_t i = 0; i < report.rank; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                spin_factor.At({i, j}) = kept.At({i, j});
                spin_factor.At({report.rank + i, n + j}) = kept.At({i, j});
              }
            }
            return finish(spin_factor.AsConst());
          }
        });
  };
  if constexpr (std::same_as<T, std::complex<double>>) {
    if (frame.layout == AOFrameLayout::kSpinStacked) {
      return run.template operator()<double>(true);
    }
  }
  return run.template operator()<T>(false);
}

// "N 2p" selects a complete shell on every N center. The actual target
// binds to a scientific snapshot only after the SCF reference is known.
struct AVASLabel {
  static constexpr std::string_view kAngular = "spdfghiklmnoqrtuvwxyz";
  std::uint32_t element;
  std::size_t shell = 0, l;

  template <std::size_t n>
  explicit(false) consteval AVASLabel(const char (&text)[n])
      : AVASLabel(std::string_view{text, n - 1}) {
    ArrayRequire(text[n - 1] == '\0', ArrayErrorCode::kLayout);
  }
  explicit(false) constexpr AVASLabel(
      const std::convertible_to<std::string_view> auto& text) {
    const std::string_view label(text);
    const auto space = label.find(' ');
    ArrayRequire(space != std::string_view::npos && label.size() - space >= 3,
                 ArrayErrorCode::kLayout);
    element = ElementNumber(label.substr(0, space));
    l = kAngular.find(label.back());
    const auto last = label.data() + label.size() - 1;
    const auto parsed = std::from_chars(label.data() + space + 1, last, shell);
    ArrayRequire(element && l != std::string_view::npos && shell > l &&
                     parsed.ec == std::errc{} && parsed.ptr == last,
                 ArrayErrorCode::kLayout);
  }
  template <std::size_t atoms>
  constexpr std::size_t Count(const MoleSpec<atoms>& spec) const {
    auto count = 0UZ;
    for (auto i = 0UZ; i < atoms; ++i) {
      count += spec.Center(i).element == element;
    }
    ArrayRequire(count != 0, ArrayErrorCode::kBounds);
    return count;
  }
};

template <class Labels>
concept AVASLabelList =
    std::same_as<Labels, std::initializer_list<AVASLabel>> ||
    std::same_as<Labels, std::initializer_list<std::string_view>>;

template <class HF, AVASLabelList Labels = std::initializer_list<AVASLabel>>
  requires(!std::same_as<typename HF::WaveFunctionType, UhfWaveFunction>)
auto AVAS(const HF& hf, const SCFResult<AVASScalar<HF>>& reference,
          Labels labels, AVASOptions options = {},
          std::size_t byte_limit = kMaxAllocation,
          GtoBackend backend = DefaultAVASOverlapBackend()) {
  const auto& mol = reference.Molecule();
  const auto input = mol.View();
  std::array<std::size_t, 119> counts{};
  for (const auto center : input.assignments) {
    ArrayRequire(center.element < counts.size(), ArrayErrorCode::kBounds);
    ++counts[center.element];
  }
  std::size_t size = 0;
  for (const AVASLabel label : labels) {
    ArrayRequire(label.element && label.element < counts.size() &&
                     label.l < AVASLabel::kAngular.size() &&
                     label.shell > label.l,
                 ArrayErrorCode::kLayout);
    ArrayRequire(counts[label.element], ArrayErrorCode::kBounds);
    size = ArraySizeAdd(size, counts[label.element]);
  }
  const auto bytes = ArrayMultiply(size, sizeof(AtomicOrbitalTarget));
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
  PmrResource target_resource(mol.GetAllocator());
  std::pmr::vector<AtomicOrbitalTarget> targets(&target_resource);
  targets.reserve(size);
  for (const AVASLabel label : labels) {
    for (auto i = 0UZ; i < input.assignments.size(); ++i) {
      if (input.assignments[i].element == label.element) {
        targets.push_back({MakeCenterId(input, i), label.shell, label.l});
      }
    }
  }
  return AVAS(hf, reference, std::span<const AtomicOrbitalTarget>(targets),
              options, limit - bytes, backend);
}

template <class HF, AVASLabelList Labels = std::initializer_list<AVASLabel>>
  requires requires(const HF& hf) { hf.LatestResult(); }
auto AVAS(const HF& hf, Labels labels, AVASOptions options = {}) {
  const auto& reference = hf.LatestResult();
  ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
  return AVAS(hf, reference, labels, options);
}

template <LapackScalar T>
PreparedOrbitals<T> SplitPM(const PreparedOrbitals<T>& selected,
                            SplitPMOptions options = {},
                            std::span<const std::size_t> explicit_groups = {},
                            std::size_t byte_limit = kMaxAllocation) {
  const auto& reference = selected.Reference();
  const auto& mol = reference.Molecule();
  const auto frame = reference.Frame();
  const auto symmetry = reference.PointGroupState();
  const auto limit = std::min(byte_limit, mol.MaxMemoryBytes());
  const auto live = ArraySizeAdd(reference.Bytes(), selected.Bytes());
  const auto active = selected.ActiveOrbitals();
  const auto rank = selected.Rank(), n = frame.dimension, k = active.size();
  ArrayRequire(live <= limit, ArrayErrorCode::kWorkspace);
  ArrayRequire((!options.require_kramers || symmetry.RequiresTimeReversal()) &&
                   (explicit_groups.empty() || explicit_groups.size() == k),
               ArrayErrorCode::kLayout);
  BudgetAllocator phase(mol.GetAllocator(), limit - live);
  const auto alloc = phase.GetAllocator();
  auto total = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rank, rank));
  auto occupations = AllocateSolverBuffer<double>(alloc, rank);
  const NDArray<T, 2> rotation(total.Span(), {rank, rank});
  CopyInto(selected.Rotation(), rotation);
  for (std::size_t i = 0; i < rank; ++i) {
    occupations.Span()[i] = reference.Occupations()[i];
    if (reference.Channels() == 2) {
      occupations.Span()[i] += reference.Occupations(1)[i];
    }
  }
  PMReport report;
  {
    std::optional<AVASDoubleGroupBlocks> adapted;
    if (symmetry.IsDoubleGroup()) {
      adapted.emplace(symmetry, alloc);
    }
    auto groups = AllocateSolverBuffer<std::size_t>(alloc, k);
    auto order = AllocateSolverBuffer<std::size_t>(alloc, k);
    std::iota(order.Span().begin(), order.Span().end(), 0UZ);
    constexpr double capacity = std::same_as<T, double> ? 2. : 1.;
    const auto key = [&](std::size_t i) {
      const auto label = symmetry.Empty() || symmetry.IsDoubleGroup()
                             ? 0
                             : symmetry.Irreps(0)[active[i]];
      return std::pair{groups.Span()[i], label};
    };
    for (std::size_t i = 0; i < k; ++i) {
      const auto p = active[i];
      auto occupation = std::real(selected.Density().At({p, p}));
      if (symmetry.RequiresTimeReversal()) {
        const auto q = symmetry.KramersPartner(p).first;
        occupation =
            .5 * (occupation + std::real(selected.Density().At({q, q})));
      }
      groups.Span()[i] =
          !explicit_groups.empty() ? explicit_groups[i]
          : options.split
              ? PMSplitGroup(occupation, capacity, options.split_low,
                             options.split_high, options.split_units)
              : 0UZ;
    }
    if (adapted) {
      for (std::size_t i = 0; i < k; ++i) {
        for (const auto j : adapted->Related(active[i])) {
          const auto it = std::ranges::lower_bound(active, j);
          ArrayRequire(
              it != active.end() && *it == j &&
                  groups.Span()[as<std::size_t>(it - active.begin())] ==
                      groups.Span()[i],
              ArrayErrorCode::kLayout);
        }
      }
    }
    std::ranges::sort(order.Span(), [&](auto i, auto j) {
      return std::pair{key(i), i} < std::pair{key(j), j};
    });
    const auto molecule = mol.View();
    const auto atoms = molecule.centers.size();
    auto center = AllocateSolverBuffer<std::size_t>(alloc, n);
    const auto offsets =
        molecule.layout.ao_loc[as<std::size_t>(frame.representation)];
    const auto ao_count = offsets.back();
    ArrayRequire(
        n == ArrayMultiply(ao_count,
                           frame.layout == AOFrameLayout::kNative ? 1 : 2),
        ArrayErrorCode::kLayout);
    for (std::size_t r = 0; r < n; r += ao_count) {
      for (std::size_t a = 0; a < atoms; ++a) {
        const auto shells = molecule.layout.atom_shell_offsets;
        const auto begin = offsets[shells[a]], end = offsets[shells[a + 1]];
        std::ranges::fill(center.Span().subspan(r + begin, end - begin), a);
      }
    }
    report.converged = true;
    for (std::size_t start = 0; start < k;) {
      auto end = start + 1;
      const auto indices = order.Span();
      while (end < k && key(indices[start]) == key(indices[end])) {
        ++end;
      }
      const auto block = indices.subspan(start, end - start);
      const auto m = block.size();
      auto coefficients = AllocateSolverBuffer<T>(alloc, ArrayMultiply(n, m));
      auto populations = AllocateSolverBuffer<T>(
          alloc, ArrayMultiply(atoms, ArrayMultiply(m, m)));
      auto u = AllocateSolverBuffer<T>(alloc, ArrayMultiply(m, m));
      const NDArray<T, 2> c(coefficients.Span(), {n, m}),
          step(u.Span(), {m, m});
      const NDArray<T, 3> q(populations.Span(), {atoms, m, m});
      const auto source = selected.Coefficients();
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          c.At({i, j}) = source.At({i, active[block[j]]});
        }
      }
      PMPopulationsInto<T>(c.AsConst(), reference.Overlap(), center.Span(), q,
                           alloc, options.population,
                           phase.Limit() - phase.Stats().live_bytes);
      const auto localized = [&] {
        if constexpr (std::same_as<T, std::complex<double>>) {
          if (adapted) {
            auto slots = AllocateSolverBuffer<std::size_t>(alloc, m);
            auto local = AllocateSolverBuffer<std::size_t>(alloc, rank);
            std::ranges::fill(local.Span(), rank);
            for (std::size_t i = 0; i < m; ++i) {
              slots.Span()[i] = active[block[i]];
              local.Span()[slots.Span()[i]] = i;
            }
            const auto project = [&](auto source, auto target) {
              adapted->ProjectPM(slots.Span(), local.Span(), source, target);
            };
            auto result = ConstrainedPipekMezeyInto(
                q, step, project, alloc, options.solver,
                phase.Limit() - phase.Stats().live_bytes);
            result.kramers_defect = adapted->PMTimeReversalDefect(
                slots.Span(), local.Span(), step.AsConst());
            return result;
          }
        }
        return PipekMezeyInto(q, step, {}, options.solver);
      }();
      report.sweeps = std::max(report.sweeps, localized.sweeps);
      report.initial_objective += localized.initial_objective;
      report.objective += localized.objective;
      report.gradient_norm =
          std::hypot(report.gradient_norm, localized.gradient_norm);
      report.unitarity_defect =
          std::max(report.unitarity_defect, localized.unitarity_defect);
      report.kramers_defect =
          std::max(report.kramers_defect, localized.kramers_defect);
      report.converged &= localized.converged;
      const auto original = selected.Rotation();
      for (std::size_t i = 0; i < rank; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          T value{};
          for (std::size_t p = 0; p < m; ++p) {
            value += original.At({i, active[block[p]]}) * step.At({p, j});
          }
          rotation.At({i, active[block[j]]}) = value;
        }
      }
      start = end;
    }
  }
  return PreparedOrbitals<T>(
      reference, rotation.AsConst(), occupations.Span(), selected.Roles(),
      selected.SelectionWeights(), selected.Selection(),
      selected.TargetMetric(),
      limit - selected.Bytes() - phase.Stats().live_bytes, report,
      selected.NoPairIdentity(), selected.AtomicTargets());
}

template <LapackScalar T>
PreparedOrbitals<T> PM(
    const PreparedOrbitals<T>& selected,
    PopulationMethod population = PopulationMethod::kMulliken,
    PMOptions options = {}, std::size_t byte_limit = kMaxAllocation) {
  return SplitPM(selected,
                 {.population = population, .split = false, .solver = options},
                 {}, byte_limit);
}

}  // namespace autoqc
#endif  // AUTOQC_ORBITALS_PREPARED_HPP
