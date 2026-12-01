#ifndef AUTOQC_WICK_ORBITAL_HPP
#define AUTOQC_WICK_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/response.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "wick/integrals.hpp"
#include "wick/orbital_kernels.hpp"
#include "wick/reference.hpp"

namespace autoqc {

// Resident, synchronous orbital-trial workspace. AO ERI is borrowed and must
// outlive this object; the public continuation below supplies that lifetime.
// Every update/derivative recomputes current values; getters never evaluate.
// An instance is not reentrant. Source is immutable, unscaled spatial Coulomb
// data for the reference frame; raw-source callers guarantee that provenance.
template <class Reference>
class CorrelatedOrbitalWorkspace {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  static_assert(std::same_as<W, RhfWaveFunction> ||
                std::same_as<W, RohfWaveFunction> ||
                std::same_as<W, UhfWaveFunction> ||
                std::same_as<W, GhfWaveFunction>);
  static constexpr std::size_t kCoefficientSets =
      std::same_as<W, UhfWaveFunction> ? 2 : 1;
  static constexpr std::size_t kFockChannels =
      std::same_as<W, UhfWaveFunction> || std::same_as<W, RohfWaveFunction> ? 2
                                                                            : 1;
  static constexpr std::size_t kCoulombBlocks =
      std::same_as<W, UhfWaveFunction> ? 3 : 1;
  using Coefficients = std::array<NDArray<const T, 2>, kCoefficientSets>;
  using Directions = std::array<std::span<const T>, kCoefficientSets>;
  using Adjoints = std::array<std::span<T>, kCoefficientSets>;

  CorrelatedOrbitalWorkspace(Reference reference,
                             NDArray<const double, 4> source, AOFrame frame,
                             const EinsumExecutionPolicy& execution = {})
      : reference_(std::move(reference)),
        phase_(reference_.SCF().Molecule().GetAllocator(),
               ResourceLimit(reference_)),
        source_(source),
        frame_(frame),
        frames_{frame, frame, frame, frame},
        execution_(execution),
        rank_(reference_.SCF().Report().rank),
        matrix_shape_{rank_, rank_},
        matrix_strides_{as<std::ptrdiff_t>(rank_), 1},
        tensor_shape_{rank_, rank_, rank_, rank_},
        occupation_shape_{rank_} {
    reference_.Validate();
    const auto& scf = reference_.SCF();
    ArrayRequire(scf.Channels() == kFockChannels &&
                     frame_.representation <= AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    const auto expected =
        MakeAOFrame(scf.Molecule().View(), frame_.representation);
    ArrayRequire(
        frame_ == expected &&
            scf.Frame() == MakeAOFrame(scf.Molecule().View(),
                                       frame_.representation,
                                       std::same_as<W, GhfWaveFunction>
                                           ? AOFrameLayout::kSpinStacked
                                           : AOFrameLayout::kNative),
        ArrayErrorCode::kLayout);
    for (auto size : source_.shape()) {
      ArrayRequire(size == frame.dimension, ArrayErrorCode::kShape);
    }
    (void)ArrayMultiply(source_.Storage().size(), sizeof(double));
    ContiguousStrides(tensor_shape_, tensor_strides_);
    cross_strides_ = {tensor_strides_[2], tensor_strides_[3],
                      tensor_strides_[0], tensor_strides_[1]};
    const auto core = scf.Hcore();
    std::ranges::copy(core.shape(), core_shape_.begin());
    std::ranges::copy(core.strides(), core_strides_.begin());
    columns_ = Allocate<std::size_t>(rank_);
    for (std::size_t i = 0; i < rank_; ++i) {
      columns_.Span()[i] = i;
    }
    occupations_ = Allocate<T>(ArrayMultiply(kFockChannels, rank_));
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      for (std::size_t i = 0; i < rank_; ++i) {
        const auto n = scf.Occupations(s)[i];
        ArrayRequire(n == 0 || n == (std::same_as<W, RhfWaveFunction> ? 2 : 1),
                     ArrayErrorCode::kLayout);
        occupations_.Span()[s * rank_ + i] = T(n);
      }
    }
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto a = scf.Coefficients(0), b = scf.Coefficients(1);
      for (std::size_t i = 0; i < a.shape()[0]; ++i) {
        for (std::size_t j = 0; j < rank_; ++j) {
          ArrayRequire(std::abs(a.At({i, j}) - b.At({i, j})) <= 1e-12,
                       ArrayErrorCode::kLayout);
        }
      }
    }
    for (std::size_t s = 0; s < kCoefficientSets + kFockChannels; ++s) {
      memory_.Add(matrix_shape_, alignof(T));
    }
    for (std::size_t s = 0; s < kCoulombBlocks; ++s) {
      memory_.Add(tensor_shape_, alignof(T));
    }
    memory_.Add(std::array{1UZ}, alignof(T));
    values_ = Allocate<T>(memory_.elements);
    zero_ = Allocate<T>(std::max(core.Storage().size(), rank_));
    std::fill(zero_.Span().begin(), zero_.Span().end(), T{});
    const auto model = reference_.HamiltonianModel();
    scale_ = model.CoulombScale();
    classical_[0] = T(model.ClassicalEnergy(scf.Molecule().View()));
    ArrayRequire(
        std::isfinite(scale_) && std::isfinite(std::real(classical_[0])),
        ArrayErrorCode::kNumeric);
    const auto c = BaseCoefficients();
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      one_body_[s].emplace(phase_.GetAllocator(), OneBodyInputs(c, s),
                           Matrix(values_.Span(), s), kMaxAllocation,
                           execution_);
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      if constexpr (std::same_as<W, GhfWaveFunction>) {
        transforms_[b].emplace(frames_, Components(c)[0], phase_.GetAllocator(),
                               AvailableBytes());
      } else {
        transforms_[b].emplace(frames_, Request(c, b), phase_.GetAllocator(),
                               AvailableBytes());
      }
    }
    std::size_t scratch =
        std::same_as<W, GhfWaveFunction> ? ArrayProduct(tensor_shape_) : 0;
    for (const auto& plan : one_body_) {
      scratch = std::max(scratch, plan->WorkspaceElements());
    }
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      fock_[s].emplace(phase_.GetAllocator(), FockInputs(values_.Span(), s),
                       Matrix(values_.Span(), kCoefficientSets + s),
                       kMaxAllocation, execution_);
      energies_[s].emplace(
          phase_.GetAllocator(), EnergyInputs(values_.Span(), s),
          EnergyOutput(values_.Span()), kMaxAllocation, execution_);
      scratch = std::max({scratch, fock_[s]->WorkspaceElements(),
                          energies_[s]->WorkspaceElements()});
    }
    value_scratch_ = Allocate<T>(scratch);
    Update(c);
  }
  CorrelatedOrbitalWorkspace(const CorrelatedOrbitalWorkspace&) = delete;
  CorrelatedOrbitalWorkspace& operator=(const CorrelatedOrbitalWorkspace&) =
      delete;
  CorrelatedOrbitalWorkspace(CorrelatedOrbitalWorkspace&&) = delete;
  CorrelatedOrbitalWorkspace& operator=(CorrelatedOrbitalWorkspace&&) = delete;
  ~CorrelatedOrbitalWorkspace() = default;

  Coefficients BaseCoefficients() const& {
    return [&]<std::size_t... s>(std::index_sequence<s...>) {
      return Coefficients{reference_.SCF().Coefficients(s).SliceAxis(
          1, NDArraySlice::Range(0, rank_))...};
    }(std::make_index_sequence<kCoefficientSets>{});
  }
  Coefficients BaseCoefficients() const&& = delete;
  const Reference& ReferenceState() const& {
    return reference_;
  }
  const Reference& ReferenceState() const&& = delete;
  std::size_t Revision() const {
    return epoch_;
  }
  std::size_t ReferenceEnergyOffset() const {
    return memory_.offsets[kSlots - 1];
  }
  std::size_t ValueElements() const {
    return memory_.elements;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  std::span<const T> Values() const& {
    return values_.Span();
  }
  std::span<const T> Values() const&& = delete;
  NDArray<const T> OneBody(std::span<const T> data,
                           std::size_t set = 0) const& {
    ArrayRequire(set < kCoefficientSets, ArrayErrorCode::kBounds);
    return Matrix(data, set);
  }
  NDArray<const T> Fock(std::span<const T> data, std::size_t spin = 0) const& {
    ArrayRequire(spin < kFockChannels, ArrayErrorCode::kBounds);
    return Matrix(data, kCoefficientSets + spin);
  }
  NDArray<const T> Coulomb(std::span<const T> data,
                           std::size_t block = 0) const& {
    ArrayRequire(block < kCoulombBlocks, ArrayErrorCode::kBounds);
    return Tensor(data, block);
  }
  NDArray<const T> OneBody(std::span<const T>,
                           std::size_t = 0) const&& = delete;
  NDArray<const T> Fock(std::span<const T>, std::size_t = 0) const&& = delete;
  NDArray<const T> Coulomb(std::span<const T>,
                           std::size_t = 0) const&& = delete;
  T ReferenceEnergy(std::span<const T> data) const {
    return Field(data, kSlots - 1)[0];
  }

  // Layout/origin/full Storage must match preparation. Values may change at
  // every call; an ambient C direction need not be an orthonormal orbital set.
  void Update(const Coefficients& c) {
    CheckCall(c, {}, {});
    UpdateChecked(c);
  }
  std::size_t JvpWorkspaceElements() const {
    return DerivativeWorkspace(false);
  }
  std::size_t VjpWorkspaceElements() const {
    return ArraySizeAdd(ReversePrefix(), DerivativeWorkspace(true));
  }
  std::size_t VjpJvpWorkspaceElements() const {
    const auto count = ArraySizeAdd(
        ArraySizeAdd(ArrayMultiply(2, ValueElements()), ReversePrefix()),
        std::max({JvpWorkspaceElements(), DerivativeWorkspace(true),
                  DerivativeWorkspace<true>(true)}));
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  void JvpInto(const Coefficients& c, const Directions& directions,
               std::span<T> tangent, std::span<T> scratch) {
    ArrayRequire(tangent.size() == ValueElements(), ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= JvpWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      ArrayRequire(directions[s].size() == c[s].Storage().size(),
                   ArrayErrorCode::kShape);
    }
    CheckCall(c, directions, std::array{tangent, scratch});
    UpdateChecked(c);
    std::fill(tangent.begin(), tangent.end(), T{});
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      one_body_[s]->JvpInto(
          OneBodyInputs(c, s),
          std::array{Zero(Core().Storage().size()), directions[s]},
          Field(tangent, s), scratch);
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      auto out = Field(tangent, kCoefficientSets + kFockChannels + b);
      if constexpr (std::same_as<W, GhfWaveFunction>) {
        const std::array<std::span<const T>, 4> d{directions[0], directions[0],
                                                  directions[0], directions[0]};
        AO2MOJvpInto(source_, frame_, Components(c), {}, std::array{d, d}, out,
                     scratch);
      } else {
        const auto l = Left(b), r = Right(b);
        AO2MOJvpInto(source_, frames_, Request(c, b), {},
                     std::array{directions[l], directions[l], directions[r],
                                directions[r]},
                     out, scratch);
      }
      for (auto& x : out) {
        x *= T(scale_);
      }
    }
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      const auto in = FockInputs(values_.Span(), s);
      const auto ports = FockDirections(tangent, s);
      fock_[s]->JvpInto(in, ports, Field(tangent, kCoefficientSets + s),
                        scratch);
      std::array<T, 1> part{};
      energies_[s]->JvpInto(
          EnergyInputs(values_.Span(), s),
          std::array{Zero(1), Field<const T>(tangent, Set(s)),
                     Field<const T>(tangent, kCoefficientSets + s),
                     Zero(rank_)},
          part, scratch);
      Field(tangent, kSlots - 1)[0] += part[0];
    }
  }
  void VjpInto(const Coefficients& c, std::span<const T> seed,
               const Adjoints& adjoints, std::span<T> scratch) {
    ArrayRequire(seed.size() == ValueElements(), ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= VjpWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      ArrayRequire(adjoints[s].size() == c[s].Storage().size(),
                   ArrayErrorCode::kShape);
    }
    std::array<std::span<T>, kCoefficientSets + 1> writes{};
    std::copy(adjoints.begin(), adjoints.end(), writes.begin());
    writes.back() = scratch;
    CheckCall(c, std::array{seed}, writes);
    UpdateChecked(c);
    const auto bars = scratch.first(ValueElements());
    std::copy(seed.begin(), seed.end(), bars.begin());
    const auto discard =
        scratch.subspan(ValueElements(), ReversePrefix() - ValueElements());
    std::fill(discard.begin(), discard.end(), T{});
    const auto core_bar = discard.first(Core().Storage().size()),
               n_bar = discard.subspan(core_bar.size(), rank_),
               classical_bar = discard.last(1);
    const auto inner = scratch.subspan(ReversePrefix());
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      energies_[s]->VjpInto(
          EnergyInputs(values_.Span(), s), Field(seed, kSlots - 1),
          std::array{classical_bar, Field(bars, Set(s)),
                     Field(bars, kCoefficientSets + s), n_bar},
          inner);
    }
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      if constexpr (kFockChannels == 2) {
        fock_[s]->VjpInto(
            FockInputs(values_.Span(), s),
            Field<const T>(bars, kCoefficientSets + s),
            std::array{
                Field(bars, Set(s)),
                Field(bars, kCoefficientSets + kFockChannels + Self(s)), n_bar,
                Field(bars, kCoefficientSets + kFockChannels + Cross()), n_bar},
            inner);
      } else {
        fock_[s]->VjpInto(
            FockInputs(values_.Span(), s),
            Field<const T>(bars, kCoefficientSets + s),
            std::array{Field(bars, 0),
                       Field(bars, kCoefficientSets + kFockChannels), n_bar},
            inner);
      }
    }
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      one_body_[s]->VjpInto(OneBodyInputs(c, s), Field<const T>(bars, s),
                            std::array{core_bar, adjoints[s]}, inner);
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      const auto bar = Field(bars, kCoefficientSets + kFockChannels + b);
      for (auto& x : bar) {
        x *= T(scale_);
      }
      if constexpr (std::same_as<W, GhfWaveFunction>) {
        const std::array<std::span<T>, 4> d{adjoints[0], adjoints[0],
                                            adjoints[0], adjoints[0]};
        AO2MOVjpInto<T>(source_, frame_, Components(c), bar, {},
                        std::array{d, d}, inner);
      } else {
        const auto l = Left(b), r = Right(b);
        AO2MOVjpInto<double, T>(
            source_, frames_, Request(c, b), bar, {},
            std::array{adjoints[l], adjoints[l], adjoints[r], adjoints[r]},
            inner);
      }
    }
  }

  // Exact directional pullback of all physical fields, including the changing
  // field seed. Fixed AO/core/occupations; JvpInto refreshes the physical
  // epoch.
  void VjpJvpInto(const Coefficients& c, const Directions& directions,
                  std::span<const T> seed, std::span<const T> seed_direction,
                  const Adjoints& adjoints, std::span<T> scratch) {
    const auto count = ValueElements();
    ArrayRequire(seed.size() == count && seed_direction.size() == count,
                 ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= VjpJvpWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    std::array<std::span<const T>, kCoefficientSets + 2> reads{};
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      ArrayRequire(directions[s].size() == c[s].Storage().size() &&
                       adjoints[s].size() == c[s].Storage().size(),
                   ArrayErrorCode::kShape);
      reads[s] = directions[s];
    }
    reads[kCoefficientSets] = seed;
    reads[kCoefficientSets + 1] = seed_direction;
    std::array<std::span<T>, kCoefficientSets + 1> writes{};
    std::copy(adjoints.begin(), adjoints.end(), writes.begin());
    writes.back() = scratch;
    CheckCall(c, reads, writes);
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      const auto d = c[s].Rebind(directions[s], c[s].Origin());
      for (std::size_t i = 0; i < d.Size(); ++i) {
        ArrayRequire(std::isfinite(std::real(d.Read(d.LinearOffset(i)))) &&
                         std::isfinite(std::imag(d.Read(d.LinearOffset(i)))),
                     ArrayErrorCode::kNumeric);
      }
    }
    const auto tangent = scratch.first(count),
               bars = scratch.subspan(count, count),
               dbars = scratch.subspan(2 * count, count);
    const auto discard = scratch.subspan(3 * count, ReversePrefix() - count);
    const auto inner =
        scratch.subspan(ArraySizeAdd(2 * count, ReversePrefix()));
    JvpInto(c, directions, tangent, inner);
    std::copy(seed.begin(), seed.end(), bars.begin());
    std::copy(seed_direction.begin(), seed_direction.end(), dbars.begin());
    std::fill(discard.begin(), discard.end(), T{});
    const auto core_bar = discard.first(Core().Storage().size()),
               n_bar = discard.subspan(core_bar.size(), rank_),
               classical_bar = discard.last(1);
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      const auto in = EnergyInputs(values_.Span(), s);
      const auto d = std::array{Zero(1), Field<const T>(tangent, Set(s)),
                                Field<const T>(tangent, kCoefficientSets + s),
                                Zero(rank_)};
      energies_[s]->VjpInto(
          in, Field(seed, kSlots - 1),
          std::array{classical_bar, Field(bars, Set(s)),
                     Field(bars, kCoefficientSets + s), n_bar},
          inner);
      energies_[s]->VjpJvpInto(
          in, d, Field(seed, kSlots - 1), Field(seed_direction, kSlots - 1),
          std::array{classical_bar, Field(dbars, Set(s)),
                     Field(dbars, kCoefficientSets + s), n_bar},
          inner);
    }
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      const auto in = FockInputs(values_.Span(), s);
      const auto d = FockDirections(tangent, s);
      const auto ports = [&](std::span<T> data) {
        if constexpr (kFockChannels == 2) {
          return std::array{
              Field(data, Set(s)),
              Field(data, kCoefficientSets + kFockChannels + Self(s)), n_bar,
              Field(data, kCoefficientSets + kFockChannels + Cross()), n_bar};
        } else {
          return std::array{Field(data, 0),
                            Field(data, kCoefficientSets + kFockChannels),
                            n_bar};
        }
      };
      fock_[s]->VjpInto(in, Field<const T>(bars, kCoefficientSets + s),
                        ports(bars), inner);
      fock_[s]->VjpJvpInto(in, d, Field<const T>(bars, kCoefficientSets + s),
                           Field<const T>(dbars, kCoefficientSets + s),
                           ports(dbars), inner);
    }
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      one_body_[s]->VjpJvpInto(
          OneBodyInputs(c, s),
          std::array{Zero(Core().Storage().size()), directions[s]},
          Field<const T>(bars, s), Field<const T>(dbars, s),
          std::array{core_bar, adjoints[s]}, inner);
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      const auto slot = kCoefficientSets + kFockChannels + b;
      const auto g = Field(bars, slot), dg = Field(dbars, slot);
      for (auto values : {g, dg}) {
        for (auto& x : values) {
          x *= T(scale_);
        }
      }
      if constexpr (std::same_as<W, GhfWaveFunction>) {
        const std::array<std::span<const T>, 4> d{directions[0], directions[0],
                                                  directions[0], directions[0]};
        const std::array<std::span<T>, 4> bar{adjoints[0], adjoints[0],
                                              adjoints[0], adjoints[0]};
        AO2MOVjpJvpInto<T>(source_, frame_, Components(c), {}, std::array{d, d},
                           g, dg, {}, std::array{bar, bar}, inner);
      } else {
        const auto l = Left(b), r = Right(b);
        AO2MOVjpJvpInto<double, T>(
            source_, frames_, Request(c, b), {},
            std::array{directions[l], directions[l], directions[r],
                       directions[r]},
            g, dg, {},
            std::array{adjoints[l], adjoints[l], adjoints[r], adjoints[r]},
            inner);
      }
    }
  }

 private:
  static std::size_t ResourceLimit(const Reference& reference) {
    reference.Validate();
    const auto owner = reference.SCF().Molecule().ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    return owner->AvailableBytes();
  }
  static constexpr std::size_t kSlots =
      kCoefficientSets + kFockChannels + kCoulombBlocks + 1;
  using FockPlan =
      std::conditional_t<kFockChannels == 2, CorrelatedCollinearFockPlan<T>,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            CorrelatedClosedFockPlan<T>,
                                            CorrelatedSpinFockPlan<T>>>;
  template <class V>
  Buffer<V> Allocate(std::size_t n) {
    auto result = Buffer<V>::Create(phase_.GetAllocator(), n);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  std::size_t AvailableBytes() const {
    return reference_.SCF().Molecule().ResourceOwner()->AvailableBytes();
  }
  static constexpr std::size_t Set(std::size_t s) {
    return kCoefficientSets == 2 ? s : 0;
  }
  static constexpr std::size_t Left(std::size_t b) {
    return kCoefficientSets == 2 && b == 2 ? 1 : 0;
  }
  static constexpr std::size_t Right(std::size_t b) {
    return kCoefficientSets == 2 && b ? 1 : 0;
  }
  static constexpr std::size_t Self(std::size_t s) {
    return kCoulombBlocks == 3 ? 2 * s : 0;
  }
  static constexpr std::size_t Cross() {
    return kCoulombBlocks == 3 ? 1 : 0;
  }
  template <class V>
  std::span<V> Field(std::span<V> data, std::size_t slot) const {
    ArrayRequire(data.size() == ValueElements() && slot < kSlots,
                 ArrayErrorCode::kShape);
    return data.subspan(memory_.offsets[slot], memory_.counts[slot]);
  }
  template <class V>
  NDArray<V> Matrix(std::span<V> data, std::size_t slot) const {
    return {Field(data, slot), matrix_shape_, matrix_strides_};
  }
  template <class V>
  NDArray<V> Tensor(std::span<V> data, std::size_t block,
                    bool transpose = false) const {
    return {Field(data, kCoefficientSets + kFockChannels + block),
            tensor_shape_, transpose ? cross_strides_ : tensor_strides_};
  }
  NDArray<const T> Core() const {
    const auto h = reference_.SCF().Hcore();
    return {h.Storage(), core_shape_, core_strides_, h.Origin(),
            h.IsConjugated()};
  }
  NDArray<const T> Occupation(std::size_t s) const {
    return {occupations_.Span().subspan(s * rank_, rank_), occupation_shape_,
            occupation_strides_};
  }
  std::span<const T> Zero(std::size_t n) const {
    return zero_.Span().first(n);
  }
  NDArray<T> EnergyOutput(std::span<T> data) const {
    return {Field(data, kSlots - 1), {}, {}};
  }
  auto OneBodyInputs(const Coefficients& c, std::size_t s) const {
    return std::array{Core(), c[s].AsDynamic()};
  }
  auto FockInputs(std::span<const T> data, std::size_t s) const {
    if constexpr (kFockChannels == 2) {
      return std::array{Matrix(data, Set(s)), Tensor(data, Self(s)),
                        Occupation(s), Tensor(data, Cross(), s == 1),
                        Occupation(1 - s)};
    } else {
      return std::array{Matrix(data, 0), Tensor(data, 0), Occupation(0)};
    }
  }
  auto FockDirections(std::span<const T> data, std::size_t s) const {
    if constexpr (kFockChannels == 2) {
      return std::array{
          Field(data, Set(s)),
          Field(data, kCoefficientSets + kFockChannels + Self(s)), Zero(rank_),
          Field(data, kCoefficientSets + kFockChannels + Cross()), Zero(rank_)};
    } else {
      return std::array{Field(data, 0),
                        Field(data, kCoefficientSets + kFockChannels),
                        Zero(rank_)};
    }
  }
  auto EnergyInputs(std::span<const T> data, std::size_t s) const {
    return std::array{
        NDArray<const T>(std::span(classical_).subspan(s, 1), {}, {}),
        Matrix(data, Set(s)), Matrix(data, kCoefficientSets + s),
        Occupation(s)};
  }
  auto Request(const Coefficients& c, std::size_t b) const {
    const auto l = Left(b), r = Right(b);
    const AO2MODataVersion version{reference_.SCF().Identity(),
                                   std::max(1UZ, epoch_)};
    const AO2MOSelection<T> a{frame_, version, c[l], columns_.Span(), l},
        d{frame_, version, c[r], columns_.Span(), r};
    return GeneralAO2MO(a, a, d, d);
  }
  auto Components(const Coefficients& c) const {
    const auto make = [&](std::size_t s) {
      const auto first = ArrayMultiply(s, frame_.dimension);
      const AO2MOSelection<T> a{
          frame_,
          {reference_.SCF().Identity(), std::max(1UZ, epoch_)},
          c[0].SliceAxis(0,
                         NDArraySlice::Range(first, first + frame_.dimension)),
          columns_.Span(),
          s};
      return GeneralAO2MO(a, a, a, a);
    };
    return std::array{make(0), make(1)};
  }
  void UpdateChecked(const Coefficients& c) {
    epoch_ = ArraySizeAdd(epoch_, 1);
    const auto scratch = value_scratch_.Span();
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      one_body_[s]->Execute(OneBodyInputs(c, s), Matrix(values_.Span(), s),
                            scratch);
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      const auto g = Tensor(values_.Span(), b);
      const NDArray<T, 4> out(g.Storage(), tensor_shape_);
      if constexpr (std::same_as<W, GhfWaveFunction>) {
        transforms_[b]->ExecuteInto(source_, Components(c), out, scratch,
                                    execution_);
      } else {
        transforms_[b]->ExecuteInto(source_, Request(c, b), out, execution_);
      }
      for (auto& x : g.Storage()) {
        x *= T(scale_);
      }
    }
    Field(values_.Span(), kSlots - 1)[0] = T{};
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      fock_[s]->Execute(FockInputs(values_.Span(), s),
                        Matrix(values_.Span(), kCoefficientSets + s), scratch);
      std::array<T, 1> e{};
      energies_[s]->Execute(EnergyInputs(values_.Span(), s),
                            NDArray<T>(e, {}, {}), scratch);
      Field(values_.Span(), kSlots - 1)[0] += e[0];
    }
  }
  std::size_t ReversePrefix() const {
    return ArraySizeAdd(ValueElements(), ArraySizeAdd(Core().Storage().size(),
                                                      ArraySizeAdd(rank_, 1)));
  }
  template <bool directional = false>
  std::size_t DerivativeWorkspace(bool reverse) const {
    const auto c = BaseCoefficients();
    std::size_t count = 0;
    const auto query = [&](const auto& p, const auto& in) {
      if constexpr (directional) {
        return p.VjpJvpWorkspaceElements(in);
      } else {
        return reverse ? p.VjpWorkspaceElements(in)
                       : p.JvpWorkspaceElements(in);
      }
    };
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      count = std::max(count, query(*one_body_[s], OneBodyInputs(c, s)));
    }
    for (std::size_t s = 0; s < kFockChannels; ++s) {
      count = std::max({count, query(*fock_[s], FockInputs(values_.Span(), s)),
                        query(*energies_[s], EnergyInputs(values_.Span(), s))});
    }
    for (std::size_t b = 0; b < kCoulombBlocks; ++b) {
      if constexpr (directional && std::same_as<W, GhfWaveFunction>) {
        count = std::max(count, AO2MOVjpJvpWorkspaceElements(source_, frame_,
                                                             Components(c)));
      } else if constexpr (directional) {
        count = std::max(count, AO2MOVjpJvpWorkspaceElements(source_, frames_,
                                                             Request(c, b)));
      } else if constexpr (std::same_as<W, GhfWaveFunction>) {
        count = std::max(count, reverse ? AO2MOVjpWorkspaceElements(
                                              source_, frame_, Components(c))
                                        : AO2MOJvpWorkspaceElements(
                                              source_, frame_, Components(c)));
      } else {
        count = std::max(count, reverse ? AO2MOVjpWorkspaceElements(
                                              source_, frames_, Request(c, b))
                                        : AO2MOJvpWorkspaceElements(
                                              source_, frames_, Request(c, b)));
      }
    }
    return count;
  }
  void CheckCall(const Coefficients& c,
                 std::span<const std::span<const T>> reads,
                 std::span<const std::span<T>> writes) const {
    reference_.Validate();
    const auto base = BaseCoefficients();
    const auto overlap = [](auto out, const void* p, std::size_t n) {
      ArrayRequire(
          !ArrayRangesOverlap(
              out.data(),
              ArrayMultiply(out.size(),
                            sizeof(typename decltype(out)::element_type)),
              p, n),
          ArrayErrorCode::kAliasing);
    };
    const auto check_write = [&](auto out) {
      overlap(out, this, sizeof(*this));
      overlap(out, &c, sizeof(c));
      overlap(out, source_.Storage().data(), source_.Storage().size_bytes());
      overlap(out, Core().Storage().data(), Core().Storage().size_bytes());
      overlap(out, occupations_.Span().data(), occupations_.Bytes());
      overlap(out, columns_.Span().data(), columns_.Bytes());
      overlap(out, zero_.Span().data(), zero_.Bytes());
      overlap(out, reads.data(), reads.size_bytes());
      overlap(out, writes.data(), writes.size_bytes());
      for (const auto& v : c) {
        overlap(out, v.Storage().data(), v.Storage().size_bytes());
      }
      for (auto in : reads) {
        overlap(out, in.data(), in.size_bytes());
      }
    };
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      const auto v = c[s];
      ArrayRequire(std::ranges::equal(v.shape(), base[s].shape()) &&
                       std::ranges::equal(v.strides(), base[s].strides()) &&
                       v.Origin() == base[s].Origin() &&
                       v.Storage().size() == base[s].Storage().size() &&
                       v.IsConjugated() == base[s].IsConjugated(),
                   ArrayErrorCode::kLayout);
      for (std::size_t k = 0; k < v.Size(); ++k) {
        const auto x = v.Read(v.LinearOffset(k));
        ArrayRequire(std::isfinite(std::real(x)) && std::isfinite(std::imag(x)),
                     ArrayErrorCode::kNumeric);
      }
    }
    check_write(values_.Span());
    check_write(value_scratch_.Span());
    for (std::size_t i = 0; i < writes.size(); ++i) {
      check_write(writes[i]);
      overlap(writes[i], values_.Span().data(), values_.Bytes());
      overlap(writes[i], value_scratch_.Span().data(), value_scratch_.Bytes());
      for (std::size_t j = 0; j < i; ++j) {
        overlap(writes[i], writes[j].data(), writes[j].size_bytes());
      }
    }
  }

  Reference reference_;
  BudgetAllocator<> phase_;
  NDArray<const double, 4> source_;
  AOFrame frame_;
  std::array<AOFrame, 4> frames_;
  EinsumExecutionPolicy execution_;
  std::size_t rank_, epoch_ = 0;
  std::array<std::size_t, 2> matrix_shape_, core_shape_{};
  std::array<std::ptrdiff_t, 2> matrix_strides_, core_strides_{};
  std::array<std::size_t, 4> tensor_shape_;
  std::array<std::ptrdiff_t, 4> tensor_strides_{}, cross_strides_{};
  std::array<std::size_t, 1> occupation_shape_;
  std::array<std::ptrdiff_t, 1> occupation_strides_{1};
  TensorMemoryPlan<T, kSlots> memory_;
  Buffer<std::size_t> columns_;
  Buffer<T> values_, occupations_, zero_, value_scratch_;
  std::array<T, kFockChannels> classical_{};
  double scale_ = 1;
  std::array<std::optional<CorrelatedOneBodyPlan<T>>, kCoefficientSets>
      one_body_;
  std::array<std::optional<AO2MODenseWorkspace<T>>, kCoulombBlocks> transforms_;
  std::array<std::optional<FockPlan>, kFockChannels> fock_;
  std::array<std::optional<CorrelatedReferenceEnergyPlan<T>>, kFockChannels>
      energies_;
};

// Prepared general-spin F/v packing and its true storage transpose. The
// method owns/validates mode selections and nonoverlapping field banks.
template <bool reverse, class Physical, class U>
void CorrelatedOrbitalFieldsInto(
    Physical& physical, std::span<U> fields,
    std::span<const std::array<std::size_t, 2>> modes, std::size_t occupied,
    const TensorMemoryPlan<typename Physical::T, 20>& memory,
    const std::array<std::array<std::size_t, 4>, 20>& shapes,
    std::span<typename Physical::T> packed) {
  using T = Physical::T;
  using W = Physical::W;
  constexpr auto kSpins = std::same_as<W, GhfWaveFunction> ? 1UZ : 2UZ;
  ArrayRequire(fields.size() == physical.ValueElements() &&
                   packed.size() >= memory.elements && memory.used == 20 &&
                   occupied <= modes.size(),
               ArrayErrorCode::kShape);
  const auto visit = [&](std::size_t target, auto view, const auto& at,
                         int sign) {
    const auto index = view.data() - fields.data() + view.Offset(at);
    ArrayRequire(!view.IsConjugated() && index >= 0 &&
                     as<std::size_t>(index) < fields.size(),
                 ArrayErrorCode::kLayout);
    if constexpr (reverse) {
      fields[index] += T(sign) * packed[target];
    } else {
      packed[target] += T(sign) * fields[index];
    }
  };
  const auto coulomb = [&](std::size_t target, auto at, int sign) {
    if constexpr (kSpins == 2) {
      if (at[0][0] != at[1][0] || at[2][0] != at[3][0]) {
        return;
      }
    }
    const auto left = at[0][0], right = at[2][0];
    std::size_t block = 0;
    if constexpr (std::same_as<W, UhfWaveFunction>) {
      block = left + right;
      if (left == 1 && right == 0) {
        std::swap(at[0], at[2]);
        std::swap(at[1], at[3]);
      }
    }
    visit(target, physical.Coulomb(fields, block),
          std::array{at[0][1], at[1][1], at[2][1], at[3][1]}, sign);
  };
  if constexpr (!reverse) {
    std::fill(packed.begin(), packed.end(), T{});
  }
  for (std::size_t p = 0; p < 20; ++p) {
    const auto arity = p < 4 ? 2UZ : 4UZ, mask = p < 4 ? p : p - 4;
    for (std::size_t i = 0; i < memory.counts[p]; ++i) {
      auto code = i;
      std::array<std::array<std::size_t, 2>, 4> at{};
      for (auto a = arity; a-- > 0;) {
        at[a] = modes[code % shapes[p][a] + (mask & (1UZ << a) ? occupied : 0)];
        code /= shapes[p][a];
      }
      const auto target = memory.offsets[p] + i;
      if (arity == 2) {
        if (at[0][0] == at[1][0]) {
          const auto channel = Physical::kFockChannels == 1 ? 0 : at[0][0];
          visit(target, physical.Fock(fields, channel),
                std::array{at[0][1], at[1][1]}, 1);
        }
      } else {
        coulomb(target, std::array{at[0], at[2], at[1], at[3]}, 1);
        coulomb(target, std::array{at[0], at[3], at[1], at[2]}, -1);
      }
    }
  }
}

template <class Reference, class Consume>
auto WithCorrelatedOrbitalWorkspace(const Reference& reference,
                                    GtoBackend backend,
                                    const ExecutionPolicy& execution,
                                    Consume&& consume) {
  reference.Validate();
  const auto& molecule = reference.SCF().Molecule();
  const EinsumExecutionPolicy local{
      execution.max_threads,
      execution.mode == ExecutionMode::kSerial      ? EinsumThreading::kSerial
      : execution.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                    : EinsumThreading::kAuto,
      execution.blas};
  return WithCorrelatedAOERI(
      reference.SCF(), backend, execution, molecule.GetAllocator(),
      molecule.ResourceOwner()->AvailableBytes(), [&](auto source, auto frame) {
        CorrelatedOrbitalWorkspace workspace(reference, source, frame, local);
        static_assert(
            std::is_void_v<std::invoke_result_t<Consume, decltype(workspace)&>>,
            "Only owned results may survive the orbital continuation");
        consume(workspace);
      });
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_ORBITAL_HPP
