#ifndef AUTOQC_SCF_SYMMETRY_ORBITALS_HPP
#define AUTOQC_SCF_SYMMETRY_ORBITALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"

namespace autoqc {

// The public Method tags are incomplete here to keep numerical charts
// independent of Hamiltonian and wavefunction definitions.
struct NoTimeReversalReduction;
struct RequireTimeReversal;

// Isometric copy coordinates: one z expands to z/sqrt(d) on every row pair.
// Full-row gradients/Hv are pulled back by the same linear map. The existing
// ordered chart supplies derivatives; labels do not certify the physical base
// or impose a TR gauge. Callers must provide a validated adapted orbital basis.
template <class Group, class Antiunitary = NoTimeReversalReduction>
class SCFMultipletOrbitalChart {
  static_assert(std::same_as<Antiunitary, NoTimeReversalReduction> ||
                std::same_as<Antiunitary, RequireTimeReversal>);
  static constexpr bool kPaired =
      std::same_as<Antiunitary, RequireTimeReversal>;

 public:
  static constexpr bool kTimeReversal = kPaired;
  using GroupType = Group;
  using Pair = SCFOrbitalChart::Pair;
  static constexpr bool kRealCoordinates = [] {
    if constexpr (kPaired) {
      static_assert(Group::kDoubleGroup);
      return Group::Dimension(Group::kBaseOrder) == 2;
    } else {
      return false;
    }
  }();
  template <class Select = std::nullptr_t>
  SCFMultipletOrbitalChart(NDArray<const double, 2> occupations,
                           std::span<const SymmetryBasisLabel> labels,
                           Allocator allocator,
                           std::span<const std::uint8_t> active = {},
                           std::size_t limit = kMaxAllocation,
                           Select select = nullptr)
      : SCFMultipletOrbitalChart(
            Prepare(occupations, labels, active, limit, select), occupations,
            labels, allocator, active, select) {}

  // A prepared MCSCF chart distinguishes three partitions by their tags.
  static SCFMultipletOrbitalChart FromPartitions(
      NDArray<const double, 2> tags, std::span<const SymmetryBasisLabel> labels,
      Allocator allocator, std::span<const std::uint8_t> active,
      std::size_t limit) {
    return SCFMultipletOrbitalChart(
        Prepare<true>(tags, labels, active, limit, nullptr), tags, labels,
        allocator, active, nullptr);
  }

  static std::size_t MaxCoordinates(std::size_t orbitals) {
    if constexpr (kPaired) {
      ArrayRequire(orbitals % 2 == 0, ArrayErrorCode::kShape);
      ArrayRequire(orbitals <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
      const auto pairs = orbitals / 2;
      const auto count = ArrayMultiply(pairs / 2, pairs - pairs / 2);
      return Group::Dimension(Group::kBaseOrder) == 1 &&
                     Group::Dual(Group::kBaseOrder) == Group::kBaseOrder
                 ? ArrayMultiply(2, count)
                 : count;
    } else {
      return SCFOrbitalChart::MaxCoordinates(orbitals);
    }
  }
  static std::size_t ReservedMetadataBytes(std::size_t orbitals,
                                           std::size_t channels) {
    if constexpr (kPaired) {
      ArrayRequire(channels == 1, ArrayErrorCode::kLayout);
    }
    return Metadata(orbitals, channels, FullCapacity(orbitals),
                    MaxCoordinates(orbitals));
  }
  static std::size_t MaxGradientWorkspaceElements(std::size_t orbitals) {
    return ArraySizeAdd(
        ArrayMultiply(2, ArrayMultiply(orbitals, orbitals)),
        ArrayMultiply(kPaired ? 7 : 4, MaxCoordinates(orbitals)));
  }
  static SCFMultipletOrbitalChart Reserve(std::size_t orbitals,
                                          std::size_t channels,
                                          Allocator allocator,
                                          std::size_t limit = kMaxAllocation) {
    ArrayRequire(
        ArraySizeAdd(sizeof(SCFMultipletOrbitalChart),
                     ReservedMetadataBytes(orbitals, channels)) <= limit,
        ArrayErrorCode::kWorkspace);
    return SCFMultipletOrbitalChart(orbitals, channels, allocator);
  }
  template <class Select = std::nullptr_t>
  void Reset(NDArray<const double, 2> occupations,
             std::span<const SymmetryBasisLabel> labels,
             std::span<const std::uint8_t> active = {},
             Select select = nullptr) {
    const auto plan =
        Prepare(occupations, labels, active, kMaxAllocation, select);
    ArrayRequire(occupations.shape()[0] == Channels() &&
                     occupations.shape()[1] == Orbitals(),
                 ArrayErrorCode::kShape);
    ArrayRequire(plan.full <= links_.Size() && plan.reduced <= pairs_.Size(),
                 ArrayErrorCode::kWorkspace);
    for (auto bytes : Storage()) {
      ArrayCheckScratch(bytes, occupations);
      for (auto input : {std::as_bytes(labels), std::as_bytes(active)}) {
        ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size_bytes(),
                                         input.data(), input.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
    full_.Reset(occupations, active, Selection(labels, select));
    Bind(labels);
  }
  std::size_t Orbitals() const {
    return full_.Orbitals();
  }
  std::size_t Channels() const {
    return full_.Channels();
  }
  std::size_t Coordinates() const {
    return coordinates_;
  }
  std::span<const Pair> Pairs() const& {
    return pairs_.Span().first(coordinates_);
  }
  std::span<const Pair> Pairs() const&& = delete;
  double Occupation(std::size_t channel, std::size_t orbital) const {
    return full_.Occupation(channel, orbital);
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        full_.MetadataBytes(),
        ArraySizeAdd(links_.Span().size_bytes(),
                     ArraySizeAdd(pairs_.Span().size_bytes(),
                                  ArraySizeAdd(dimensions_.Span().size_bytes(),
                                               scales_.Span().size_bytes()))));
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), MetadataBytes());
  }
  auto Storage() const& {
    return std::array<std::span<const std::byte>, 7>{
        std::as_bytes(full_.occupations_.Span()),
        std::as_bytes(full_.pairs_.Span()),
        std::as_bytes(links_.Span()),
        std::as_bytes(pairs_.Span()),
        std::as_bytes(dimensions_.Span()),
        std::as_bytes(scales_.Span()),
        std::as_bytes(std::span(this, 1))};
  }
  auto Storage() const&& = delete;
  std::size_t GradientWorkspaceElements() const {
    return ArraySizeAdd(full_.GradientWorkspaceElements(), ExtraScratch());
  }
  std::size_t HessianWorkspaceElements() const {
    return ArraySizeAdd(full_.HessianWorkspaceElements(), ExtraScratch());
  }
  std::size_t RotationMembers(std::size_t k) const {
    ArrayRequire(k < coordinates_, ArrayErrorCode::kBounds);
    return dimensions_.Span()[k];
  }
  Pair RotationPair(std::size_t k, std::size_t row) const {
    ArrayRequire(row < RotationMembers(k), ArrayErrorCode::kBounds);
    if constexpr (kPaired) {
      return full_.Pairs()[2 * k + row];
    } else {
      const auto pair = pairs_.Span()[k];
      return {pair[0] + row, pair[1] + row};
    }
  }
  template <LapackScalar T>
  T RotationValue(std::size_t k, std::size_t member, T value) const {
    ArrayRequire(member < RotationMembers(k) && SolverFinite(value),
                 ArrayErrorCode::kLayout);
    if constexpr (kRealCoordinates) {
      ArrayRequire(std::imag(value) == 0, ArrayErrorCode::kLayout);
    }
    if constexpr (kPaired) {
      return Transform(2 * k + member, value) * scales_.Span()[k];
    } else {
      return value * scales_.Span()[k];
    }
  }
  template <LapackScalar T>
  double OrbitalCurvature(NDArray<const T, 3> fock, std::size_t k) const {
    ArrayRequire(fock.shape()[0] == Channels() &&
                     fock.shape()[1] == Orbitals() &&
                     fock.shape()[2] == Orbitals(),
                 ArrayErrorCode::kShape);
    double value = 0;
    for (std::size_t row = 0; row < RotationMembers(k); ++row) {
      const auto [p, q] = RotationPair(k, row);
      for (std::size_t h = 0; h < Channels(); ++h) {
        const auto a = fock.At({h, p, p}), b = fock.At({h, q, q});
        ArrayRequire(SolverFinite(a) && SolverFinite(b),
                     ArrayErrorCode::kNumeric);
        value += 2 * (Occupation(h, p) - Occupation(h, q)) *
                 (std::real(b) - std::real(a)) / double(RotationMembers(k));
      }
    }
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    return value;
  }

  template <LapackScalar T>
  void RotateInto(NDArray<const T, 2> base, NDArray<const T, 1> x,
                  NDArray<T, 2> output) const {
    CheckCoordinates(x);
    ArrayRequire(base.shape()[1] == Orbitals() &&
                     std::ranges::equal(output.shape(), base.shape()),
                 ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, base, x);
    for (std::size_t i = 0; i < base.Size(); ++i) {
      ArrayRequire(SolverFinite(base.Read(base.LinearOffset(i))),
                   ArrayErrorCode::kNumeric);
    }
    CopyInto(base, output);
    for (std::size_t k = 0; k < full_.Coordinates(); ++k) {
      const auto reduced = Coordinate(k);
      SCFOrbitalChart::RotatePair(
          output, full_.Pairs()[k],
          Transform(k, x.At({reduced})) * scales_.Span()[reduced]);
    }
  }

  std::size_t RotateJvpWorkspaceElements(std::size_t rows) const {
    return ArraySizeAdd(ArrayMultiply(2, full_.Coordinates()),
                        full_.RotateJvpWorkspaceElements(rows));
  }
  std::size_t RotateVjpWorkspaceElements(std::size_t rows) const {
    return ArraySizeAdd(ExtraScratch(), full_.RotateVjpWorkspaceElements(rows));
  }
  std::size_t RotateVjpJvpWorkspaceElements(std::size_t rows) const {
    return ArraySizeAdd(ArraySizeAdd(ExtraScratch(), full_.Coordinates()),
                        full_.RotateVjpJvpWorkspaceElements(rows));
  }

  template <LapackScalar T>
  void RotateJvpInto(NDArray<const T, 2> base, NDArray<const T, 1> x,
                     std::span<const std::type_identity_t<T>> direction,
                     NDArray<T, 2> output,
                     std::span<std::type_identity_t<T>> scratch) const {
    CheckCoordinates(x);
    ArrayRequire(direction.size() == x.Storage().size(),
                 ArrayErrorCode::kShape);
    const auto d = x.Rebind(direction, x.Origin());
    CheckCoordinates(d);
    CheckWritable(output);
    ArrayCheckOutput(output, base, x, d);
    scratch = CheckScratch(scratch, RotateJvpWorkspaceElements(base.shape()[0]),
                           base, x, d, output);
    const auto n = full_.Coordinates();
    const NDArray<T, 1> fx(scratch.first(n), {n}),
        dx(scratch.subspan(n, n), {n});
    Expand(x, fx);
    Expand(d, dx);
    full_.RotateJvpInto(base, fx.AsConst(), dx.Storage(), output,
                        scratch.subspan(2 * n));
  }

  template <LapackScalar T>
  void RotateVjpInto(NDArray<const T, 2> base, NDArray<const T, 1> x,
                     NDArray<const T, 2> seed,
                     std::span<std::type_identity_t<T>> adjoint,
                     std::span<std::type_identity_t<T>> scratch) const {
    RotatePullback<false>(base, x, seed, {}, {}, adjoint, scratch);
  }

  template <LapackScalar T>
  void RotateVjpJvpInto(NDArray<const T, 2> base, NDArray<const T, 1> x,
                        std::span<const std::type_identity_t<T>> direction,
                        NDArray<const T, 2> seed,
                        NDArray<const T, 2> seed_direction,
                        std::span<std::type_identity_t<T>> adjoint,
                        std::span<std::type_identity_t<T>> scratch) const {
    ArrayRequire(direction.size() == x.Storage().size(),
                 ArrayErrorCode::kShape);
    RotatePullback<true>(base, x, seed, x.Rebind(direction, x.Origin()),
                         seed_direction, adjoint, scratch);
  }
  template <LapackScalar T>
  void GradientInto(NDArray<const T, 3> fock, NDArray<const T, 1> x,
                    NDArray<T, 1> output,
                    std::span<std::type_identity_t<T>> scratch) const {
    const bool origin = CheckCoordinates(x);
    CheckOutput(output);
    ArrayCheckOutput(output, fock, x);
    scratch =
        CheckScratch(scratch, GradientWorkspaceElements(), fock, x, output);
    const auto count = full_.Coordinates();
    const NDArray<T, 1> expanded(scratch.first(count), {count}),
        gradient(scratch.subspan(count, count), {count});
    if (origin) {
      full_.CheckPhysicalMatrix(fock);
      for (std::size_t k = 0; k < count; ++k) {
        const auto [p, q] = full_.Pairs()[k];
        T value{};
        for (std::size_t h = 0; h < Channels(); ++h) {
          // Preserve the ordered chart's two-sided derivative when F has
          // tolerated Hermitian roundoff.
          value +=
              T{2} * (Occupation(h, p) * fock.At({h, q, p}) -
                      Occupation(h, q) * ArrayConjugate(fock.At({h, p, q})));
        }
        gradient.At({k}) = value;
      }
      Publish(gradient.AsConst(), scratch.subspan(2 * count, coordinates_),
              output);
      return;
    }
    Expand(x, expanded);
    full_.GradientInto(fock, expanded.AsConst(), gradient,
                       scratch.subspan(2 * count + coordinates_));
    Publish(gradient.AsConst(), scratch.subspan(2 * count, coordinates_),
            output);
  }
  template <LapackScalar T>
  void DensityResponseAtOriginInto(NDArray<const T, 1> x,
                                   NDArray<T, 3> output) const {
    CheckCoordinates(x);
    ArrayRequire(output.shape()[0] == Channels() &&
                     output.shape()[1] == Orbitals() &&
                     output.shape()[2] == Orbitals(),
                 ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, x);
    for (std::size_t h = 0; h < Channels(); ++h) {
      for (std::size_t k = 0; k < full_.Coordinates(); ++k) {
        const auto [p, q] = full_.Pairs()[k];
        const auto reduced = Coordinate(k);
        ArrayRequire(SolverFinite(Transform(k, x.At({reduced})) *
                                  scales_.Span()[reduced] *
                                  (Occupation(h, p) - Occupation(h, q))),
                     ArrayErrorCode::kNumeric);
      }
    }
    FillInto(output, T{});
    for (std::size_t h = 0; h < Channels(); ++h) {
      for (std::size_t k = 0; k < full_.Coordinates(); ++k) {
        const auto [p, q] = full_.Pairs()[k];
        const auto reduced = Coordinate(k);
        const T value = Transform(k, x.At({reduced})) *
                        scales_.Span()[reduced] *
                        (Occupation(h, p) - Occupation(h, q));
        output.At({h, q, p}) = value;
        output.At({h, p, q}) = ArrayConjugate(value);
      }
    }
  }
  template <LapackScalar T>
  void HessianAtOriginInto(NDArray<const T, 3> fock,
                           NDArray<const T, 3> response, NDArray<const T, 1> x,
                           NDArray<T, 1> output,
                           std::span<std::type_identity_t<T>> scratch) const {
    CheckCoordinates(x);
    CheckOutput(output);
    ArrayCheckOutput(output, fock, response, x);
    scratch = CheckScratch(scratch, HessianWorkspaceElements(), fock, response,
                           x, output);
    const auto count = full_.Coordinates();
    const NDArray<T, 1> expanded(scratch.first(count), {count}),
        hessian(scratch.subspan(count, count), {count});
    Expand(x, expanded);
    full_.HessianAtOriginInto(fock, response, expanded.AsConst(), hessian,
                              scratch.subspan(2 * count + coordinates_));
    Publish(hessian.AsConst(), scratch.subspan(2 * count, coordinates_),
            output);
  }

 private:
  template <bool jvp, LapackScalar T>
  void RotatePullback(NDArray<const T, 2> base, NDArray<const T, 1> x,
                      NDArray<const T, 2> seed, NDArray<const T, 1> d,
                      NDArray<const T, 2> seed_direction, std::span<T> adjoint,
                      std::span<T> scratch) const {
    CheckCoordinates(x);
    if constexpr (jvp) {
      CheckCoordinates(d);
    }
    ArrayRequire(adjoint.size() == x.Storage().size(), ArrayErrorCode::kShape);
    ArrayRequire(!x.IsConjugated(), ArrayErrorCode::kLayout);
    const NDArray<T, 1> output(adjoint, {x.Size()}, {x.strides()[0]},
                               x.Origin());
    CheckOutput(output);
    ArrayCheckOutput(output, base, x, seed, d, seed_direction);
    const auto rows = base.shape()[0];
    scratch = CheckScratch(scratch,
                           jvp ? RotateVjpJvpWorkspaceElements(rows)
                               : RotateVjpWorkspaceElements(rows),
                           base, x, seed, d, seed_direction, output);
    const auto n = full_.Coordinates();
    const NDArray<T, 1> fx(scratch.first(n), {n});
    auto gradient = scratch.subspan(n, n);
    std::ranges::fill(gradient, T{});
    Expand(x, fx);
    auto work = scratch.subspan(ExtraScratch());
    if constexpr (jvp) {
      const NDArray<T, 1> dx(work.first(n), {n});
      Expand(d, dx);
      full_.RotateVjpJvpInto(base, fx.AsConst(), dx.Storage(), seed,
                             seed_direction, gradient, work.subspan(n));
    } else {
      full_.RotateVjpInto(base, fx.AsConst(), seed, gradient, work);
    }
    Publish(NDArray<const T, 1>(gradient, {n}),
            scratch.subspan(2 * n, coordinates_), output, T{1});
  }

  struct Plan {
    std::size_t full = 0, reduced = 0;
  };
  static std::size_t Metadata(std::size_t n, std::size_t channels,
                              std::size_t full, std::size_t reduced) {
    return ArraySizeAdd(
        ArrayMultiply(ArrayMultiply(n, channels), sizeof(double)),
        ArraySizeAdd(ArrayMultiply(full, sizeof(Pair) + sizeof(std::size_t)),
                     ArrayMultiply(reduced, sizeof(Pair) + sizeof(std::size_t) +
                                                sizeof(double))));
  }
  template <class Select>
  static auto Selection(std::span<const SymmetryBasisLabel> labels,
                        Select select) {
    return [labels, select](std::size_t p, std::size_t q) {
      (void)select;
      if (q >= labels.size() || p >= labels.size() ||
          labels[p].irrep != labels[q].irrep ||
          labels[p].row != labels[q].row) {
        return false;
      }
      if constexpr (!std::same_as<Select, std::nullptr_t>) {
        return select(p, q);
      }
      return true;
    };
  }
  template <bool partitions = false, class Select>
  static Plan Prepare(NDArray<const double, 2> occupations,
                      std::span<const SymmetryBasisLabel> labels,
                      std::span<const std::uint8_t> active, std::size_t limit,
                      Select select) {
    CheckSymmetryBasisLabels<Group>(labels);
    const auto n = occupations.shape()[1], channels = occupations.shape()[0];
    ArrayRequire(channels > 0 && n <= BlasCapabilities::kIntegerLimit &&
                     channels <= BlasCapabilities::kIntegerLimit &&
                     labels.size() <= n &&
                     (active.empty() || active.size() == n),
                 ArrayErrorCode::kShape);
    const auto selected = Selection(labels, select);
    for (auto flag : active) {
      ArrayRequire(flag <= 1, ArrayErrorCode::kNumeric);
    }
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t p = 0; p < n; ++p) {
        const auto value = occupations.At({h, p});
        ArrayRequire(value == 0 || value == 1 || value == 2,
                     ArrayErrorCode::kNumeric);
        if (p < labels.size()) {
          ArrayRequire(value == occupations.At({h, p - labels[p].row}),
                       ArrayErrorCode::kLayout);
        } else {
          ArrayRequire(value == 0, ArrayErrorCode::kLayout);
        }
      }
    }
    if constexpr (kPaired) {
      ArrayRequire(channels == 1 && n % 2 == 0, ArrayErrorCode::kLayout);
      const auto offsets = SymmetryKramersOffsets<Group>(labels);
      for (std::size_t p = 0; p < labels.size(); ++p) {
        const auto [partner, sign] =
            SymmetryKramersEigensolver<Group>::Partner(offsets, labels, p);
        (void)sign;
        ArrayRequire(
            (partitions || occupations.At({0, p}) <= 1) &&
                occupations.At({0, p}) == occupations.At({0, partner}) &&
                (active.empty() || active[p] == active[partner]),
            ArrayErrorCode::kLayout);
        for (std::size_t q = p + 1; q < labels.size(); ++q) {
          const auto other =
              SymmetryKramersEigensolver<Group>::Partner(offsets, labels, q)
                  .first;
          ArrayRequire(selected(p, q) == selected(std::min(partner, other),
                                                  std::max(partner, other)),
                       ArrayErrorCode::kLayout);
        }
      }
    }
    Plan plan;
    for (std::size_t p = 0; p < labels.size(); ++p) {
      if (!active.empty()) {
        ArrayRequire(active[p] == active[p - labels[p].row],
                     ArrayErrorCode::kLayout);
      }
      if (labels[p].row) {
        continue;
      }
      const auto d = Group::Dimension(labels[p].irrep);
      for (std::size_t q = p + d; q < labels.size(); ++q) {
        if (labels[q].row || labels[p].irrep != labels[q].irrep) {
          continue;
        }
        const bool permitted = selected(p, q);
        for (unsigned row = 1; row < d; ++row) {
          ArrayRequire(selected(p + row, q + row) == permitted,
                       ArrayErrorCode::kLayout);
        }
        bool differs = false;
        for (std::size_t h = 0; h < channels; ++h) {
          differs |= occupations.At({h, p}) != occupations.At({h, q});
        }
        if (permitted && differs &&
            (active.empty() || (active[p] && active[q]))) {
          plan.full = ArraySizeAdd(plan.full, d);
          plan.reduced = ArraySizeAdd(plan.reduced, 1);
        }
      }
    }
    if constexpr (kPaired) {
      ArrayRequire(plan.full % 2 == 0, ArrayErrorCode::kLayout);
      plan.reduced = plan.full / 2;
      (void)ArrayMultiply(4, plan.reduced);
    }
    ArrayRequire(
        ArraySizeAdd(sizeof(SCFMultipletOrbitalChart),
                     Metadata(n, channels, plan.full, plan.reduced)) <= limit,
        ArrayErrorCode::kWorkspace);
    return plan;
  }
  template <class Select>
  SCFMultipletOrbitalChart(Plan plan, NDArray<const double, 2> occupations,
                           std::span<const SymmetryBasisLabel> labels,
                           Allocator allocator,
                           std::span<const std::uint8_t> active, Select select)
      : full_(occupations, allocator, active, kMaxAllocation,
              Selection(labels, select)),
        links_(AllocateSolverBuffer<std::size_t>(allocator, plan.full)),
        pairs_(AllocateSolverBuffer<Pair>(allocator, plan.reduced)),
        dimensions_(AllocateSolverBuffer<std::size_t>(allocator, plan.reduced)),
        scales_(AllocateSolverBuffer<double>(allocator, plan.reduced)) {
    Bind(labels);
  }
  SCFMultipletOrbitalChart(std::size_t n, std::size_t channels,
                           Allocator allocator)
      : full_(ReserveFull(n, channels, allocator)),
        links_(AllocateSolverBuffer<std::size_t>(allocator, FullCapacity(n))),
        pairs_(AllocateSolverBuffer<Pair>(allocator, MaxCoordinates(n))),
        dimensions_(
            AllocateSolverBuffer<std::size_t>(allocator, MaxCoordinates(n))),
        scales_(AllocateSolverBuffer<double>(allocator, MaxCoordinates(n))) {}
  static std::size_t FullCapacity(std::size_t n) {
    return ArrayMultiply(kPaired ? 2 : 1, MaxCoordinates(n));
  }
  static SCFOrbitalChart ReserveFull(std::size_t n, std::size_t channels,
                                     Allocator allocator) {
    if constexpr (kPaired) {
      return SCFOrbitalChart(n, channels, FullCapacity(n), allocator,
                             kMaxAllocation);
    } else {
      return SCFOrbitalChart::Reserve(n, channels, allocator);
    }
  }
  void Bind(std::span<const SymmetryBasisLabel> labels) {
    coordinates_ = 0;
    const auto full = full_.Pairs();
    ArrayRequire(full.size() <= links_.Size(), ArrayErrorCode::kWorkspace);
    if constexpr (kPaired) {
      const auto offsets = SymmetryKramersOffsets<Group>(labels);
      const auto partner = [&](Pair pair) {
        const auto p = SymmetryKramersEigensolver<Group>::Partner(
            offsets, labels, pair[0]);
        const auto q = SymmetryKramersEigensolver<Group>::Partner(
            offsets, labels, pair[1]);
        ArrayRequire(p.first < q.first, ArrayErrorCode::kLayout);
        return Pair{p.first, q.first};
      };
      for (const auto pair : full) {
        if (pair < partner(pair)) {
          ArrayRequire(coordinates_ < pairs_.Size(),
                       ArrayErrorCode::kWorkspace);
          pairs_.Span()[coordinates_++] = pair;
        }
      }
      ArrayRequire(2 * coordinates_ == full.size(), ArrayErrorCode::kLayout);
      // Complete each commuting partner pair before the next coordinate;
      // interleaving independent Givens rotations would break finite TR.
      for (std::size_t k = 0; k < coordinates_; ++k) {
        const auto pair = pairs_.Span()[k];
        const auto p = SymmetryKramersEigensolver<Group>::Partner(
            offsets, labels, pair[0]);
        const auto q = SymmetryKramersEigensolver<Group>::Partner(
            offsets, labels, pair[1]);
        full_.pairs_.Span()[2 * k] = pair;
        full_.pairs_.Span()[2 * k + 1] = partner(pair);
        links_.Span()[2 * k] = 4 * k;
        links_.Span()[2 * k + 1] = 4 * k + (p.second == q.second ? 1 : 3);
        dimensions_.Span()[k] = 2;
        scales_.Span()[k] = 1 / std::sqrt(2.);
      }
      bound_ = true;
      return;
    }
    for (std::size_t k = 0; k < full.size(); ++k) {
      const auto pair = full[k];
      const auto row = labels[pair[0]].row;
      if (!row) {
        ArrayRequire(coordinates_ < pairs_.Size(), ArrayErrorCode::kWorkspace);
        links_.Span()[k] = coordinates_;
        pairs_.Span()[coordinates_] = pair;
        dimensions_.Span()[coordinates_] =
            Group::Dimension(labels[pair[0]].irrep);
        scales_.Span()[coordinates_] =
            1 / std::sqrt(as<double>(dimensions_.Span()[coordinates_]));
        ++coordinates_;
      } else {
        const Pair root{pair[0] - row, pair[1] - row};
        const auto found = std::lower_bound(full.data(), full.data() + k, root);
        ArrayRequire(found != full.data() + k && *found == root,
                     ArrayErrorCode::kLayout);
        links_.Span()[k] = links_.Span()[found - full.data()];
      }
    }
    bound_ = true;
  }
  template <class View>
  void CheckWritable(View output) const {
    ArrayRequire(!output.IsConjugated() && output.IsNonOverlapping(),
                 ArrayErrorCode::kLayout);
    for (auto bytes : Storage()) {
      ArrayCheckScratch(bytes, output);
    }
  }
  template <class T>
  void CheckOutput(NDArray<T, 1> output) const {
    ArrayRequire(output.Size() == coordinates_, ArrayErrorCode::kShape);
    CheckWritable(output);
  }
  template <class T>
  bool CheckCoordinates(NDArray<const T, 1> x) const {
    static_assert(!kPaired || std::same_as<T, std::complex<double>>);
    ArrayRequire(bound_ && x.Size() == coordinates_, ArrayErrorCode::kShape);
    bool origin = true;
    for (std::size_t k = 0; k < coordinates_; ++k) {
      ArrayRequire(
          SolverFinite(x.At({k})) && std::isfinite(std::abs(x.At({k}))),
          ArrayErrorCode::kNumeric);
      origin &= x.At({k}) == T{};
      if constexpr (kRealCoordinates) {
        ArrayRequire(std::imag(x.At({k})) == 0, ArrayErrorCode::kLayout);
      }
    }
    return origin;
  }
  std::size_t ExtraScratch() const {
    return ArraySizeAdd(ArrayMultiply(2, full_.Coordinates()), coordinates_);
  }
  template <class T, class... Views>
  std::span<T> CheckScratch(std::span<T> scratch, std::size_t count,
                            const Views&... views) const {
    ArrayRequire(scratch.size() >= count, ArrayErrorCode::kWorkspace);
    scratch = scratch.first(count);
    CheckWritable(NDArray<T, 1>(scratch, {count}));
    ArrayCheckScratch(scratch, views...);
    return scratch;
  }
  template <class T>
  void Expand(NDArray<const T, 1> x, NDArray<T, 1> expanded) const {
    for (std::size_t k = 0; k < full_.Coordinates(); ++k) {
      const auto reduced = Coordinate(k);
      expanded.At({k}) =
          Transform(k, x.At({reduced})) * scales_.Span()[reduced];
    }
  }
  template <class T>
  void Publish(NDArray<const T, 1> expanded, std::span<T> stage,
               NDArray<T, 1> output, T beta = T{}) const {
    std::fill(stage.begin(), stage.end(), T{});
    for (std::size_t k = 0; k < full_.Coordinates(); ++k) {
      const auto reduced = Coordinate(k);
      stage[reduced] +=
          scales_.Span()[reduced] * Transform(k, expanded.At({k}));
    }
    if constexpr (kRealCoordinates) {
      for (auto& value : stage) {
        value = T(std::real(value));
      }
    }
    for (const auto value : stage) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    CopyInto(NDArray<const T, 1>(stage, {coordinates_}), output, T{1}, beta);
  }
  std::size_t Coordinate(std::size_t k) const {
    if constexpr (kPaired) {
      return links_.Span()[k] / 4;
    } else {
      return links_.Span()[k];
    }
  }
  template <class T>
  T Transform(std::size_t k, T value) const {
    if constexpr (kPaired) {
      const auto mode = links_.Span()[k] % 4;
      if (mode & 1) {
        value = ArrayConjugate(value);
      }
      if (mode & 2) {
        value = -value;
      }
    }
    return value;
  }
  SCFOrbitalChart full_;
  Buffer<std::size_t> links_;
  Buffer<Pair> pairs_;
  Buffer<std::size_t> dimensions_;
  Buffer<double> scales_;
  std::size_t coordinates_ = 0;
  bool bound_ = false;
};

template <class Group>
using SCFJointOrbitalChart =
    SCFMultipletOrbitalChart<Group, RequireTimeReversal>;

}  // namespace autoqc

#endif  // AUTOQC_SCF_SYMMETRY_ORBITALS_HPP
