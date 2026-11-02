#ifndef AUTOQC_MOL_SYSTEM_HPP
#define AUTOQC_MOL_SYSTEM_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <utility>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <MatterSpecies S>
inline constexpr double kSpeciesCharge =
    std::same_as<S, ElectronSpecies> ? -1. : 1.;

// Borrowed basis definition; the Mole itself, not just its basis owner, must
// outlive use. Particle count never comes from the basis Mole's electron count.
template <MatterSpecies S>
class SpeciesSpec {
 public:
  using Species = S;
  SpeciesSpec(const Mole& basis, std::size_t particles, double mass,
              AoRepresentation representation = AoRepresentation::kSpherical)
      : basis_(&basis),
        particles_(particles),
        mass_(mass),
        space_(AoSpace<S, SpatialAo, double>::FromMolecule(basis.View(),
                                                           representation)) {
    ArrayRequire(representation <= AoRepresentation::kSpherical &&
                     space_.Frame().dimension > 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(mass) && mass > 0 && std::isfinite(1 / mass),
                 ArrayErrorCode::kNumeric);
    const auto capacity = ArrayMultiply(
        space_.Frame().dimension, std::same_as<S, ElectronSpecies> ? 2 : 1);
    ArrayRequire(particles <= capacity, ArrayErrorCode::kShape);
  }
  SpeciesSpec(const Mole&&, std::size_t, double,
              AoRepresentation = AoRepresentation::kSpherical) = delete;
  const Mole& Basis() const {
    return *basis_;
  }
  auto Space() const {
    return space_;
  }
  AOFrame Frame() const {
    return space_.Frame();
  }
  std::size_t Particles() const {
    return particles_;
  }
  double Mass() const {
    return mass_;
  }
  static constexpr double Charge() {
    return kSpeciesCharge<S>;
  }
  BasisDigest Identity() const {
    BasisHash hash;
    hash.Text(std::same_as<S, ElectronSpecies> ? "electron-species-v1"
                                               : "proton-species-v1");
    for (auto b : Frame().identity) {
      hash.Byte(b);
    }
    hash.Word(particles_);
    hash.Word(std::bit_cast<std::uint64_t>(mass_));
    return hash.Finish();
  }

 private:
  const Mole* basis_;
  std::size_t particles_;
  double mass_;
  AoSpace<S, SpatialAo, double> space_;
};

// Explicit classical charges. Borrowed centers/indices must stay immutable and
// alive through preparation. No basis center is implicitly a potential source.
class ClassicalSources {
 public:
  ClassicalSources() = default;
  explicit ClassicalSources(std::span<const NuclearCenter> centers)
      : centers_(centers) {
    Validate();
  }
  ClassicalSources(const Mole& definition, std::span<const std::size_t> indices)
      : centers_(definition.View().centers),
        indices_(indices),
        selected_(true) {
    Validate();
  }
  ClassicalSources(const Mole&&, std::span<const std::size_t>) = delete;
  std::size_t Size() const {
    return selected_ ? indices_.size() : centers_.size();
  }
  const NuclearCenter& At(std::size_t i) const {
    ArrayRequire(i < Size(), ArrayErrorCode::kBounds);
    const auto index = selected_ ? indices_[i] : i;
    ArrayRequire(index < centers_.size(), ArrayErrorCode::kBounds);
    return centers_[index];
  }
  double Energy() const {
    double result = 0;
    for (std::size_t i = 0; i < Size(); ++i) {
      const auto& a = At(i);
      for (std::size_t j = 0; j < i; ++j) {
        const auto& b = At(j);
        const auto r = std::hypot(a.position[0] - b.position[0],
                                  a.position[1] - b.position[1],
                                  a.position[2] - b.position[2]);
        ArrayRequire(r > 0 && std::isfinite(r), ArrayErrorCode::kNumeric);
        result += static_cast<double>(a.charge) * b.charge / r;
      }
    }
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
    return result;
  }
  template <class T, std::size_t rank>
  void CheckOutput(NDArray<T, rank> output) const {
    ArrayCheckScratch(centers_, output);
    ArrayCheckScratch(indices_, output);
    ArrayCheckScratch(std::span(this, 1), output);
  }
  BasisDigest Identity() const {
    BasisHash hash;
    hash.Text("explicit-classical-sources-v1");
    hash.Word(Size());
    for (std::size_t i = 0; i < Size(); ++i) {
      const auto& source = At(i);
      hash.Word(source.charge);
      hash.Word(static_cast<std::uint64_t>(source.model));
      hash.Word(std::bit_cast<std::uint64_t>(source.zeta));
      for (auto x : source.position) {
        hash.Word(std::bit_cast<std::uint64_t>(x));
      }
    }
    return hash.Finish();
  }

 private:
  void Validate() const {
    for (std::size_t i = 0; i < Size(); ++i) {
      const auto& c = At(i);
      ArrayRequire(
          c.charge > 0 && c.charge <= 118 &&
              c.model <= NuclearModel::kGaussian && std::isfinite(c.zeta) &&
              (c.model == NuclearModel::kPoint ? c.zeta == 0 : c.zeta > 0),
          ArrayErrorCode::kNumeric);
      for (auto x : c.position) {
        ArrayRequire(std::isfinite(x), ArrayErrorCode::kNumeric);
      }
      if (selected_) {
        for (std::size_t j = 0; j < i; ++j) {
          ArrayRequire(indices_[i] != indices_[j], ArrayErrorCode::kLayout);
        }
      }
    }
    (void)Energy();
  }
  std::span<const NuclearCenter> centers_;
  std::span<const std::size_t> indices_;
  bool selected_ = false;
};

template <class... Specs>
  requires(sizeof...(Specs) > 0 &&
           (MatterSpecies<typename Specs::Species> && ...) &&
           kDistinctSpecies<typename Specs::Species...>)
class PhysicalSystem {
 public:
  explicit PhysicalSystem(ClassicalSources sources, Specs... species)
      : sources_(sources), species_(species...) {}
  template <std::size_t i>
  const auto& Sector() const {
    return std::get<i>(species_);
  }
  ClassicalSources Sources() const {
    return sources_;
  }
  auto Spaces() const {
    return std::apply([](const auto&... s) { return std::tuple{s.Space()...}; },
                      species_);
  }
  BasisDigest Identity() const {
    BasisHash hash;
    hash.Text("physical-species-system-v1");
    for (auto b : sources_.Identity()) {
      hash.Byte(b);
    }
    std::apply(
        [&](const auto&... s) {
          (
              [&] {
                for (auto b : s.Identity()) {
                  hash.Byte(b);
                }
              }(),
              ...);
        },
        species_);
    return hash.Finish();
  }

 private:
  ClassicalSources sources_;
  std::tuple<Specs...> species_;
};
template <class... S>
PhysicalSystem(ClassicalSources, S...) -> PhysicalSystem<S...>;

// Scalar real shell assembly with bounded batch scratch. Explicit tasks are
// preparation metadata (O(product of shell counts)), charged to the allocator.
// Preflight failures preserve output; a backend failure invalidates it.
inline void GtoAxesInto(GtoRequest request, std::span<const MoleView> inputs,
                        std::span<const std::size_t> slots,
                        NDArray<double> output, Allocator allocator,
                        std::size_t byte_limit) {
  const auto rank = GtoRank(request.op);
  ArrayRequire((rank == 2 || rank == 4) && slots.size() == rank &&
                   output.Rank() == rank && request.components == 1 &&
                   request.representation <= AoRepresentation::kSpherical &&
                   !output.IsDistributed() && !output.IsConjugated() &&
                   output.IsContiguous(ArrayOrder::kRowMajor),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(output);
  ArrayCheckScratch(inputs, output);
  ArrayCheckScratch(slots, output);
  const auto rep = static_cast<std::size_t>(request.representation);
  std::array<std::size_t, 4> counts{};
  std::size_t tasks_count = 1;
  for (std::size_t a = 0; a < rank; ++a) {
    ArrayRequire(slots[a] < inputs.size(), ArrayErrorCode::kBounds);
    const auto& input = inputs[slots[a]];
    ArrayRequire(output.shape()[a] == input.layout.counts.nao[rep],
                 ArrayErrorCode::kShape);
    counts[a] = input.layout.shells.size();
    tasks_count = ArrayMultiply(tasks_count, counts[a]);
  }
  for (const auto& input : inputs) {
    ArrayRequire(IdentifyMole(input).state == input.state_hash,
                 ArrayErrorCode::kLayout);
    CheckGtoMoleculeOutput(input, output);
  }
  if (tasks_count == 0) {
    FillInto(output, 0.);
    return;
  }
  ArrayRequire(ArrayMultiply(tasks_count, sizeof(GtoTask)) <= byte_limit,
               ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, byte_limit);
  auto tasks = GtoAllocate<GtoTask>(budget.GetAllocator(), tasks_count);
  for (std::size_t i = 0; i < tasks_count; ++i) {
    std::size_t value = i;
    for (std::size_t a = rank; a-- > 0;) {
      tasks.Span()[i].axes[a] = {slots[a], value % counts[a]};
      value /= counts[a];
    }
  }
  const GtoPlan plan(request, inputs, tasks.Span(), budget.GetAllocator(),
                     byte_limit);
  GtoEngine engine(plan, inputs, budget.GetAllocator());
  std::size_t largest = 0;
  for (std::size_t i = 0; i < tasks_count; ++i) {
    largest = std::max(largest, ArrayProduct(plan.Shape(i)));
  }
  const auto cell_bytes = ArrayMultiply(largest, sizeof(double));
  ArrayRequire(budget.Stats().live_bytes <= byte_limit && cell_bytes > 0,
               ArrayErrorCode::kWorkspace);
  const auto batch =
      std::min(GtoEngine::kBatchLimit,
               (byte_limit - budget.Stats().live_bytes) / cell_bytes);
  ArrayRequire(batch > 0, ArrayErrorCode::kWorkspace);
  auto scratch =
      GtoAllocate<double>(budget.GetAllocator(), ArrayMultiply(batch, largest));
  const std::array<std::size_t, 1> empty_shape{0};
  const std::array<std::ptrdiff_t, 1> empty_strides{1};
  auto blocks = [&]<std::size_t... i>(std::index_sequence<i...>) {
    return std::array{(static_cast<void>(i),
                       NDArray<double>({}, empty_shape, empty_strides))...};
  }(std::make_index_sequence<GtoEngine::kBatchLimit>{});
  for (std::size_t first = 0; first < tasks_count; first += batch) {
    const auto size = std::min(batch, tasks_count - first);
    std::array<std::array<std::ptrdiff_t, 4>, GtoEngine::kBatchLimit> strides{};
    for (std::size_t i = 0; i < size; ++i) {
      const auto shape = plan.Shape(first + i);
      ContiguousStrides(shape, std::span(strides[i]).first(rank),
                        ArrayOrder::kRowMajor);
      blocks[i] = NDArray<double>(
          scratch.Span().subspan(i * largest, ArrayProduct(shape)), shape,
          std::span(strides[i]).first(rank));
    }
    engine.ComputeBatch(inputs, first, std::span(blocks).first(size));
    for (std::size_t i = 0; i < size; ++i) {
      std::ptrdiff_t origin = static_cast<std::ptrdiff_t>(output.Origin());
      for (std::size_t a = 0; a < rank; ++a) {
        const auto shell = tasks.Span()[first + i].axes[a];
        const auto offset = inputs[shell.slot].layout.ao_loc[rep][shell.shell];
        origin = ArrayAdd(
            origin, ArrayStrideProduct(static_cast<std::ptrdiff_t>(offset),
                                       output.strides()[a]));
      }
      const NDArray<double> target(output.Storage(), plan.Shape(first + i),
                                   output.strides(),
                                   static_cast<std::size_t>(origin));
      CopyInto(blocks[i].AsConst(), target);
    }
  }
}

template <MatterSpecies S>
void SpeciesOneBodyInto(const SpeciesSpec<S>& species, ClassicalSources sources,
                        GtoRequest request, NDArray<double, 2> overlap,
                        NDArray<double, 2> hcore, NDArray<double, 2> scratch,
                        Allocator allocator, ExecutionContext& context,
                        std::size_t byte_limit) {
  const auto frame = species.Frame();
  for (auto out : {overlap, hcore, scratch}) {
    ArrayRequire(!out.IsDistributed() &&
                     out.IsContiguous(ArrayOrder::kRowMajor) &&
                     !out.IsConjugated() && out.shape()[0] == frame.dimension &&
                     out.shape()[1] == frame.dimension,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(out);
    ArrayCheckScratch(std::span(&species, 1), out);
    CheckGtoMoleculeOutput(species.Basis().View(), out);
    sources.CheckOutput(out);
  }
  ArrayCheckOutput(overlap, hcore, scratch);
  ArrayCheckOutput(hcore, scratch);
  ArrayRequire(request.representation == frame.representation,
               ArrayErrorCode::kLayout);
  (void)sources.Identity();
  (void)sources.Energy();
  BudgetAllocator budget(allocator, byte_limit);
  const auto origin = budget.GetAllocator();
  const auto n = frame.dimension, elements = ArrayMultiply(n, n);
  ArrayRequire(
      ArrayMultiply(ArrayMultiply(2, elements), sizeof(double)) <= byte_limit,
      ArrayErrorCode::kWorkspace);
  auto staged = GtoAllocate<double>(origin, ArrayMultiply(2, elements));
  const NDArray<double, 2> staged_s(staged.Span().first(elements), {n, n}),
      staged_h(staged.Span().subspan(elements), {n, n});
  auto assignments = GtoAllocate<CenterBasis>(origin, sources.Size());
  auto centers = GtoAllocate<NuclearCenter>(origin, sources.Size());
  std::int64_t charge = 0;
  for (std::size_t i = 0; i < sources.Size(); ++i) {
    const auto& c = sources.At(i);
    assignments.Span()[i] = {c.charge, kNoBasis};
    centers.Span()[i] = c;
    ArrayRequire(charge <= std::numeric_limits<std::int64_t>::max() - c.charge,
                 ArrayErrorCode::kOverflow);
    charge += c.charge;
  }
  std::optional<Mole> potential;
  if (sources.Size()) {
    potential.emplace(assignments.Span(), std::span<const BasisView>{},
                      centers.Span(), charge, LengthUnit::kBohr, origin,
                      species.Basis().MaxMemory());
  }
  const auto remaining = [&] { return byte_limit - budget.Stats().live_bytes; };
  // Validate the optional source layout before any numerical output is changed.
  request.nuclear_slot = 0;
  request.op = GtoOperator::kOverlap;
  {
    const GtoPlan plan(request, species.Basis().View(), GtoSymmetry::kS1,
                       origin, remaining());
    plan.Into(species.Basis().View(), staged_s.AsDynamic(), origin, context);
  }
  request.op = GtoOperator::kKinetic;
  {
    const GtoPlan plan(request, species.Basis().View(), GtoSymmetry::kS1,
                       origin, remaining());
    plan.Into(species.Basis().View(), staged_h.AsDynamic(), origin, context);
  }
  CopyInto(staged_h.AsConst(), staged_h, 1 / species.Mass());
  if (potential) {
    request.op = GtoOperator::kNuclear;
    request.nuclear_slot = 1;
    const std::array inputs{species.Basis().View(), potential->View()};
    const std::array<std::size_t, 2> axes{0, 0};
    GtoAxesInto(request, inputs, axes, scratch.AsDynamic(), origin,
                remaining());
    CopyInto(scratch.AsConst(), staged_h, -species.Charge(), 1.);
  }
  for (const auto value : staged.Span()) {
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
  }
  CopyInto(staged_s.AsConst(), overlap);
  CopyInto(staged_h.AsConst(), hcore);
}

template <MatterSpecies S, MatterSpecies T>
  requires(!std::same_as<S, T>)
void CrossSpeciesIntegralsInto(const SpeciesSpec<S>& s, const SpeciesSpec<T>& t,
                               GtoRequest request, NDArray<double, 4> eri,
                               Allocator allocator, std::size_t byte_limit) {
  ArrayRequire(s.Frame().representation == t.Frame().representation &&
                   request.representation == s.Frame().representation,
               ArrayErrorCode::kLayout);
  ArrayCheckScratch(std::span(&s, 1), eri);
  ArrayCheckScratch(std::span(&t, 1), eri);
  request.op = GtoOperator::kCoulomb;
  const std::array inputs{s.Basis().View(), t.Basis().View()};
  const std::array<std::size_t, 4> axes{0, 0, 1, 1};
  GtoAxesInto(request, inputs, axes, eri.AsDynamic(), allocator, byte_limit);
}

}  // namespace autoqc
#endif  // AUTOQC_MOL_SYSTEM_HPP
