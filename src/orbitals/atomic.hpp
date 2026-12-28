#ifndef AUTOQC_ORBITALS_ATOMIC_HPP
#define AUTOQC_ORBITALS_ATOMIC_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "mol/selection.hpp"
#include "orbitals/projection.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"

namespace autoqc {

// n labels the ordered minimal atomic reference, not arbitrary molecular-basis
// contractions. angular is the native component index (real p: x,y,z).
struct AtomicOrbitalTarget {
  CenterId center;
  std::size_t n, l;
  std::optional<std::size_t> angular = std::nullopt;
  int kappa = 0;  // Spinor only; 0 selects both j blocks.
};
struct AtomicOrbitalLabel {
  CenterId center;
  std::size_t n, l, angular, reference_ao;
  int kappa, two_mj;
};

// Source and center_map borrow the scoped reference. A canonical union avoids
// duplicate columns regardless of request order; no molecular AO mask is used.
template <bool paired = false, class Consume>
static void ForEachMinimalAtomicTarget(
    MoleView parent, MoleView source, std::span<const std::size_t> center_map,
    AoRepresentation representation,
    std::span<const AtomicOrbitalTarget> targets, Consume&& consume) {
  const auto rep = as<std::size_t>(representation);
  ArrayRequire(center_map.size() == source.centers.size(),
               ArrayErrorCode::kShape);
  for (std::size_t center = 0; center < center_map.size(); ++center) {
    std::array<std::size_t, 25> radial{};
    for (auto j = source.layout.atom_shell_offsets[center];
         j < source.layout.atom_shell_offsets[center + 1]; ++j) {
      const auto instance = source.layout.shells[j];
      const auto shell =
          source.bases[instance.basis_slot].shells[instance.radial_shell];
      const auto angular = AngularSize(shell.l, representation);
      for (std::size_t c = 0; c < shell.nctr; ++c) {
        const auto n =
            ArraySizeAdd(shell.l + 1, ArraySizeAdd(radial[shell.l], c));
        for (std::size_t a = 0; a < angular; ++a) {
          AtomicOrbitalLabel label{
              MakeCenterId(parent, center_map[center]),       n, shell.l, a,
              source.layout.ao_loc[rep][j] + c * angular + a, 0, 0};
          if (representation == AoRepresentation::kSpinor) {
            const auto spinor = LabelSpinor(shell.l, a);
            label.kappa = spinor.kappa;
            label.two_mj = spinor.two_mj;
          }
          const bool selected =
              std::ranges::any_of(targets, [&](const auto& target) {
                if (target.center != label.center || target.n != n ||
                    target.l != label.l) {
                  return false;
                }
                bool angular_match = !target.angular || *target.angular == a;
                if constexpr (paired) {
                  angular_match =
                      angular_match ||
                      (target.angular &&
                       TimeReverseSpinor(shell.l, *target.angular).index == a);
                }
                return angular_match &&
                       (target.kappa == 0 || target.kappa == label.kappa);
              });
          if (selected) {
            consume(label);
          }
        }
      }
      radial[shell.l] = ArraySizeAdd(radial[shell.l], shell.nctr);
    }
  }
}

template <LapackScalar T>
class AtomicValenceSelector;

// Owns projected reference columns and their labels, not an SCF state or a
// complete AVAS selection. Native 1C and 2C; no implicit RKB/no-pair embedding.
template <LapackScalar T>
class AtomicSubspace {
 public:
  ~AtomicSubspace() = default;
  AtomicSubspace(const AtomicSubspace&) = delete;
  AtomicSubspace& operator=(const AtomicSubspace&) = delete;
  AOFrame Frame() const {
    return frame_;
  }
  BasisDigest Identity() const {
    return identity_;
  }
  BasisIdentity ReferenceIdentity() const {
    return reference_identity_;
  }
  WhiteningReport ProjectionReport() const {
    return report_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(
            metadata_bytes_,
            ArraySizeAdd(plan_.Bytes(),
                         ArrayMultiply(columns_, sizeof(AtomicOrbitalLabel)))));
  }
  NDArray<const T, 2> Coefficients() const& {
    return {data_.Span(), {frame_.dimension, columns_}};
  }
  NDArray<const T, 2> Coefficients() const&& = delete;
  std::span<const AtomicOrbitalLabel> Labels() const& {
    return labels_.Span();
  }
  std::span<const AtomicOrbitalLabel> Labels() const&& = delete;
  MetricProjector<T> Projector(AOFrame frame, NDArray<const T, 2> metric,
                               double metric_cutoff = 1e-12,
                               double target_cutoff = 1e-10) const {
    ArrayRequire(frame == frame_, ArrayErrorCode::kLayout);
    return MetricProjector<T>(molecule_, frame, metric, Coefficients(),
                              metric_cutoff, target_cutoff);
  }
  MetricProjector<T> KramersProjector(AOFrame frame, NDArray<const T, 2> metric,
                                      double metric_cutoff = 1e-12,
                                      double target_cutoff = 1e-10,
                                      double relative_tolerance = 1e-9) const
    requires std::is_same_v<T, std::complex<double>>
  {
    ArrayRequire(std::isfinite(relative_tolerance) && relative_tolerance >= 0 &&
                     relative_tolerance < 1,
                 ArrayErrorCode::kNumeric);
    auto projector = Projector(frame, metric, metric_cutoff, target_cutoff);
    const auto n = frame.dimension;
    const auto needed =
        KramersSubspaceWorkspace(n, projector.Report().target_rank);
    ArrayRequire(ArraySizeAdd(ArrayMultiply(n, sizeof(std::size_t)),
                              ArrayMultiply(needed, sizeof(T))) <=
                     molecule_.ResourceOwner()->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto order = GtoAllocate<std::size_t>(molecule_.GetAllocator(), n);
    auto scratch = GtoAllocate<T>(molecule_.GetAllocator(), needed);
    SpinorKramersOrderInto(molecule_.View(), order.Span());
    const auto report = KramersSubspaceDefect(order.Span(), projector.Basis(),
                                              projector.Dual(), scratch.Span());
    ArrayRequire(std::max({report.basis_defect, report.dual_defect,
                           report.duality_defect}) <= relative_tolerance,
                 ArrayErrorCode::kNumeric);
    return projector;
  }

 private:
  friend class AtomicValenceSelector<T>;
  AtomicSubspace(const Mole& molecule, AoRepresentation representation,
                 std::size_t limit)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        frame_(MakeAOFrame(molecule_.View(), representation)) {
    metadata_bytes_ =
        Mole::Plan(molecule_.View().assignments, molecule_.View().bases)
            .payload_bytes;
    plan_.Add(std::array{frame_.dimension, columns_});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    Identify();
  }
  template <bool paired>
  AtomicSubspace(const Mole& molecule, GtoRequest request, const Mole& source,
                 std::span<const std::size_t> center_map,
                 std::span<const AtomicOrbitalTarget> targets,
                 Allocator temporary, std::size_t available, double cutoff,
                 std::bool_constant<paired>)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        frame_(MakeAOFrame(molecule_.View(), request.representation)),
        reference_identity_(source.View().bases[0].identity) {
    const auto visit = [&](auto&& consume) {
      ForEachMinimalAtomicTarget<paired>(molecule_.View(), source.View(),
                                         center_map, request.representation,
                                         targets, consume);
    };
    visit([&](const auto&) { columns_ = ArraySizeAdd(columns_, 1); });
    ArrayRequire(columns_ != 0, ArrayErrorCode::kBounds);
    const auto n = frame_.dimension, m = source.NumAOs(request.representation);
    metadata_bytes_ =
        Mole::Plan(molecule_.View().assignments, molecule_.View().bases)
            .payload_bytes;
    plan_.Add(std::array{n, columns_});
    ArrayRequire(Bytes() <= available, ArrayErrorCode::kWorkspace);
    data_ = GtoAllocate<T>(molecule_.GetAllocator(), plan_.elements);
    labels_ =
        GtoAllocate<AtomicOrbitalLabel>(molecule_.GetAllocator(), columns_);
    std::size_t next = 0;
    visit([&](const auto& label) { labels_.Span()[next++] = label; });

    BudgetAllocator phase(temporary, available - Bytes());
    const auto remaining = [&] {
      return phase.Limit() - phase.Stats().live_bytes;
    };
    TensorMemoryPlan<T, 4> work_plan;
    for (auto shape :
         {std::array{n, n}, std::array{n, m}, std::array{n, columns_},
          std::array{columns_, columns_}}) {
      work_plan.Add(shape);
    }
    ArrayRequire(work_plan.Bytes() <= remaining(), ArrayErrorCode::kWorkspace);
    auto work = GtoAllocate<T>(phase.GetAllocator(), work_plan.elements);
    const NDArray<T, 2> metric(work_plan.Bind(work.Span(), 0), {n, n});
    const NDArray<T, 2> cross(work_plan.Bind(work.Span(), 1), {n, m});
    const NDArray<T, 2> selected(work_plan.Bind(work.Span(), 2), {n, columns_});
    const NDArray<T, 2> identity(work_plan.Bind(work.Span(), 3),
                                 {columns_, columns_});
    CrossOverlapInto(molecule_.View(), molecule_.View(), request, metric,
                     phase.GetAllocator(),
                     ArraySizeAdd(remaining(), metric.Size() * sizeof(T)));
    CrossOverlapInto(molecule_.View(), source.View(), request, cross,
                     phase.GetAllocator(),
                     ArraySizeAdd(remaining(), cross.Size() * sizeof(T)));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < columns_; ++j) {
        selected.At({i, j}) = cross.At({i, labels_.Span()[j].reference_ao});
      }
    }
    FillInto(identity, T{});
    for (std::size_t j = 0; j < columns_; ++j) {
      identity.At({j, j}) = T{1};
    }
    OrbitalProjectionWorkspace<T> projection(n, columns_, columns_,
                                             phase.GetAllocator(), remaining());
    report_ = projection.Compute(
        metric.AsConst(), selected.AsConst(), identity.AsConst(),
        NDArray<T, 2>(data_.Span(), {n, columns_}), false, cutoff);
    if constexpr (paired) {
      ValidateKramersColumns();
    }
    Identify();
  }
  void ValidateKramersColumns() const
    requires std::is_same_v<T, std::complex<double>>
  {
    const auto input = molecule_.View();
    const auto a = Coefficients();
    for (std::size_t j = 0; j < columns_; ++j) {
      const auto& label = labels_.Span()[j];
      const auto reversed =
          TimeReverseSpinor(as<std::uint32_t>(label.l), label.angular);
      const auto index =
          ArraySizeAdd(label.reference_ao - label.angular, reversed.index);
      const auto match = std::ranges::lower_bound(
          labels_.Span(), index, {}, &AtomicOrbitalLabel::reference_ao);
      ArrayRequire(match != labels_.Span().end() &&
                       match->reference_ao == index &&
                       match->center == label.center && match->n == label.n &&
                       match->l == label.l,
                   ArrayErrorCode::kLayout);
      const auto partner = as<std::size_t>(match - labels_.Span().begin());
      double scale = 0;
      for (std::size_t i = 0; i < frame_.dimension; ++i) {
        scale = std::max(
            {scale, std::abs(a.At({i, j})), std::abs(a.At({i, partner}))});
      }
      ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
      if (scale == 0) {
        continue;
      }
      for (std::size_t s = 0; s < input.layout.shells.size(); ++s) {
        const auto instance = input.layout.shells[s];
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        const auto angular = SpinorAngularSize(shell.l);
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          const auto offset = input.layout.ao_loc[2][s] + c * angular;
          for (std::size_t k = 0; k < angular; ++k) {
            const auto tr = TimeReverseSpinor(shell.l, k);
            const auto error = as<double>(tr.phase) *
                                   std::conj(a.At({offset + k, j})) / scale -
                               as<double>(reversed.phase) *
                                   a.At({offset + tr.index, partner}) / scale;
            ArrayRequire(std::abs(error) <= 1e-9, ArrayErrorCode::kNumeric);
          }
        }
      }
    }
  }
  void Identify() {
    BasisHash hash;
    hash.Text("autoqc-projected-minimal-atomic-subspace-v1");
    for (auto digest : {frame_.identity, reference_identity_.value_hash}) {
      for (auto byte : digest) {
        hash.Byte(byte);
      }
    }
    for (const auto& label : labels_.Span()) {
      hash.Word(label.center.index);
      hash.Word(label.n);
      hash.Word(label.l);
      hash.Word(label.angular);
      hash.Word(label.reference_ao);
    }
    for (const auto value : data_.Span()) {
      for (const double component : {std::real(value), std::imag(value)}) {
        hash.Word(
            std::bit_cast<std::uint64_t>(component == 0 ? 0. : component));
      }
    }
    identity_ = hash.Finish();
  }
  Mole molecule_;
  AOFrame frame_;
  std::size_t columns_ = 0, metadata_bytes_ = 0;
  BasisIdentity reference_identity_;
  BasisDigest identity_;
  WhiteningReport report_;
  TensorMemoryPlan<T, 1> plan_;
  Buffer<T> data_;
  Buffer<AtomicOrbitalLabel> labels_;
};

template <LapackScalar T = double>
class AtomicValenceSelector {
 public:
  static constexpr GtoRequest DefaultRequest() {
    return {GtoBackend::kLibcint, GtoOperator::kOverlap,
            std::is_same_v<T, double> ? AoRepresentation::kSpherical
                                      : AoRepresentation::kSpinor};
  }
  explicit AtomicValenceSelector(const Mole& molecule,
                                 GtoRequest request = DefaultRequest())
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        request_(request) {
    ArrayRequire(request.op == GtoOperator::kOverlap &&
                     request.derivative_order == 0 && request.components == 1 &&
                     request.representation <= AoRepresentation::kSpinor &&
                     (request.representation == AoRepresentation::kSpinor) ==
                         std::is_same_v<T, std::complex<double>>,
                 ArrayErrorCode::kLayout);
  }
  CenterId Center(std::size_t index) const {
    return MakeCenterId(molecule_.View(), index);
  }
  AtomicSubspace<T> Select(std::span<const AtomicOrbitalTarget> targets,
                           double cutoff = 1e-10,
                           std::size_t byte_limit = kMaxAllocation) const {
    return SelectImpl<false>(targets, cutoff, byte_limit);
  }
  AtomicSubspace<T> Select(std::initializer_list<AtomicOrbitalTarget> targets,
                           double cutoff = 1e-10,
                           std::size_t byte_limit = kMaxAllocation) const {
    return Select(std::span(targets.begin(), targets.size()), cutoff,
                  byte_limit);
  }
  AtomicSubspace<T> SelectKramers(std::span<const AtomicOrbitalTarget> targets,
                                  double cutoff = 1e-10,
                                  std::size_t byte_limit = kMaxAllocation) const
    requires std::is_same_v<T, std::complex<double>>
  {
    return SelectImpl<true>(targets, cutoff, byte_limit);
  }
  AtomicSubspace<T> SelectKramers(
      std::initializer_list<AtomicOrbitalTarget> targets, double cutoff = 1e-10,
      std::size_t byte_limit = kMaxAllocation) const
    requires std::is_same_v<T, std::complex<double>>
  {
    return SelectKramers(std::span(targets.begin(), targets.size()), cutoff,
                         byte_limit);
  }

  // Pass the original target Gram and target-to-working cross overlap to
  // consume. All views and the temporary allocator are scoped to the call.
  template <class Consume>
  decltype(auto) WithTargetOverlaps(
      std::span<const AtomicOrbitalTarget> targets, std::size_t byte_limit,
      Consume&& consume) const {
    return WithReference(
        targets, byte_limit,
        [&](const Mole& source, std::span<const std::size_t> map,
            Allocator temporary, std::size_t available) -> decltype(auto) {
          const auto visit = [&](auto&& action) {
            ForEachMinimalAtomicTarget(molecule_.View(), source.View(), map,
                                       request_.representation, targets,
                                       action);
          };
          std::size_t rank = 0;
          visit([&](const auto&) { rank = ArraySizeAdd(rank, 1); });
          ArrayRequire(rank > 0, ArrayErrorCode::kBounds);
          const auto n = molecule_.NumAOs(request_.representation);
          const auto m = source.NumAOs(request_.representation);
          BudgetAllocator phase(temporary, available);
          const auto alloc = phase.GetAllocator();
          const auto remaining = [&] {
            return phase.Limit() - phase.Stats().live_bytes;
          };
          auto labels = GtoAllocate<AtomicOrbitalLabel>(alloc, rank);
          std::size_t next = 0;
          visit([&](const auto& label) { labels.Span()[next++] = label; });
          auto metric_data = GtoAllocate<T>(alloc, ArrayMultiply(rank, rank));
          auto cross_data = GtoAllocate<T>(alloc, ArrayMultiply(rank, n));
          const NDArray<T, 2> metric(metric_data.Span(), {rank, rank});
          const NDArray<T, 2> cross(cross_data.Span(), {rank, n});
          {
            auto buffer = GtoAllocate<T>(alloc, ArrayMultiply(m, m));
            const NDArray<T, 2> raw(buffer.Span(), {m, m});
            CrossOverlapInto(source.View(), source.View(), request_, raw, alloc,
                             ArraySizeAdd(remaining(), buffer.Bytes()));
            for (std::size_t i = 0; i < rank; ++i) {
              for (std::size_t j = 0; j < rank; ++j) {
                metric.At({i, j}) = raw.At({labels.Span()[i].reference_ao,
                                            labels.Span()[j].reference_ao});
              }
            }
          }
          {
            auto buffer = GtoAllocate<T>(alloc, ArrayMultiply(m, n));
            const NDArray<T, 2> raw(buffer.Span(), {m, n});
            CrossOverlapInto(source.View(), molecule_.View(), request_, raw,
                             alloc, ArraySizeAdd(remaining(), buffer.Bytes()));
            for (std::size_t i = 0; i < rank; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                cross.At({i, j}) = raw.At({labels.Span()[i].reference_ao, j});
              }
            }
          }
          return consume(MakeAOFrame(molecule_.View(), request_.representation),
                         source,
                         std::span<const AtomicOrbitalLabel>(labels.Span()),
                         metric.AsConst(), cross.AsConst(), alloc, remaining());
        });
  }

 private:
  template <bool paired>
  AtomicSubspace<T> SelectImpl(std::span<const AtomicOrbitalTarget> targets,
                               double cutoff, std::size_t byte_limit) const {
    ArrayRequire(std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
                 ArrayErrorCode::kNumeric);
    const auto limit = std::min(byte_limit, molecule_.MaxMemoryBytes());
    ArrayRequire(sizeof(AtomicSubspace<T>) <= limit,
                 ArrayErrorCode::kWorkspace);
    if (targets.empty()) {
      return AtomicSubspace<T>(molecule_, request_.representation, limit);
    }
    return WithReference(
        targets, limit,
        [&](const Mole& source, std::span<const std::size_t> map,
            Allocator temporary, std::size_t available) {
          return AtomicSubspace<T>(molecule_, request_, source, map, targets,
                                   temporary, available, cutoff,
                                   std::bool_constant<paired>{});
        });
  }

  template <class Consume>
  decltype(auto) WithReference(std::span<const AtomicOrbitalTarget> targets,
                               std::size_t byte_limit,
                               Consume&& consume) const {
    const auto input = molecule_.View();
    ArrayRequire(!targets.empty(), ArrayErrorCode::kShape);
    for (const auto& target : targets) {
      ArrayRequire(target.center.molecule == input.state_hash,
                   ArrayErrorCode::kLayout);
      ArrayRequire(target.center.index < input.centers.size(),
                   ArrayErrorCode::kBounds);
      const auto z = input.assignments[target.center.index].element;
      ArrayRequire(z > 0 && z < kAtomicReferences.size() && target.l < 4,
                   ArrayErrorCode::kBackend);
      ArrayRequire(target.n > target.l &&
                       target.n - target.l - 1 <
                           kAtomicReferences[z].minao_columns[target.l].size(),
                   ArrayErrorCode::kBounds);
      const auto angular = AngularSize(target.l, request_.representation);
      ArrayRequire(!target.angular || *target.angular < angular,
                   ArrayErrorCode::kBounds);
      ArrayRequire(target.kappa == 0 ||
                       (request_.representation == AoRepresentation::kSpinor &&
                        (target.kappa == -as<int>(target.l) - 1 ||
                         (target.l > 0 && target.kappa == as<int>(target.l)))),
                   ArrayErrorCode::kLayout);
      if (target.angular && target.kappa != 0) {
        ArrayRequire(
            LabelSpinor(as<std::uint32_t>(target.l), *target.angular).kappa ==
                target.kappa,
            ArrayErrorCode::kLayout);
      }
    }
    const auto limit = std::min(byte_limit, molecule_.MaxMemoryBytes());
    BudgetAllocator phase(molecule_.GetAllocator(), limit);
    std::size_t count = 0;
    const auto selected = [&](std::size_t i) {
      return std::ranges::any_of(
          targets, [&](const auto& t) { return t.center.index == i; });
    };
    for (std::size_t i = 0; i < input.centers.size(); ++i) {
      count += selected(i);
    }
    auto indices = GtoAllocate<std::size_t>(phase.GetAllocator(), count);
    count = 0;
    for (std::size_t i = 0; i < input.centers.size(); ++i) {
      if (selected(i)) {
        indices.Span()[count++] = i;
      }
    }
    return WithMinimalAtomicReference(
        molecule_, indices.Span(), phase.GetAllocator(),
        limit - phase.Stats().live_bytes, std::forward<Consume>(consume));
  }
  Mole molecule_;
  GtoRequest request_;
};

}  // namespace autoqc
#endif  // AUTOQC_ORBITALS_ATOMIC_HPP
